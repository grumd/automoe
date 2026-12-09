// Startup HostProfile probe and online A/B tuners (ARCHITECTURE.md section 6).
// ShareTuner, CutoffTuner, and Probe algorithms derived from Lowtide (https://github.com/freetoken/lowtide)
// at commit 8e714fc, file python/freetoken/engine/autotune.py, Apache-2.0 license.

#include "runtime/tuner.h"

#include "base/log.h"
#include "base/time.h"
#include "gpu/memory.h"
#include "gpu/stream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace am {

namespace {

double median_of(std::vector<double> v) {
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// First layer of the dominant quant layout (most MoE layers, avoiding layer-0 precision outliers).
int dominant_moe_layer(const ExpertStore& store, size_t& out_mean_expert_bytes) {
    struct LayoutKey {
        QuantType g, u, gu, d;
        int64_t n_in, n_out;
        bool operator==(const LayoutKey&) const = default;
    };
    struct Group {
        LayoutKey key;
        int first_layer = -1;
        int count = 0;
    };
    std::vector<Group> groups;
    size_t total_expert_bytes = 0;
    size_t total_experts = 0;

    for (int l = 0; l < store.layer_end(); ++l) {
        if (!store.has_layer(l))
            continue;
        const ExpertStore::LayerBanks& b = store.host_banks(l);
        const size_t e_bytes = (b.gate.data ? b.gate.matrix_bytes : 0) + (b.up.data ? b.up.matrix_bytes : 0) +
                               (b.gate_up.data ? b.gate_up.matrix_bytes : 0) + b.down.matrix_bytes;
        total_expert_bytes += e_bytes * size_t(b.down.n_matrices);
        total_experts += size_t(b.down.n_matrices);

        const LayoutKey k{b.gate.type, b.up.type, b.gate_up.type, b.down.type, b.down.n_in, b.down.n_out};
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& g) { return g.key == k; });
        if (it == groups.end())
            groups.push_back({k, l, 1});
        else
            ++it->count;
    }
    out_mean_expert_bytes = total_experts > 0 ? total_expert_bytes / total_experts : 0;
    int best_layer = -1;
    int best_count = -1;
    for (const Group& g : groups) {
        if (g.count > best_count) {
            best_count = g.count;
            best_layer = g.first_layer;
        }
    }
    return best_layer;
}

} // namespace

Result<HostProfile> probe_host(const ExpertStore& store, CpuMoePool& cpu_pool, int device, const CpuInfo& cpu,
                               double min_h2d_s, double max_h2d_s) {
    HostProfile prof;
    prof.physical_cores = std::max(1, int(cpu.physical_core_cpus.size()));
    prof.cpu_workers = cpu_pool.n_threads();
    prof.cpu_isa = cpu_pool.isa();

    const int layer = dominant_moe_layer(store, prof.mean_expert_bytes);
    if (layer < 0 || prof.mean_expert_bytes == 0)
        return make_error("probe_host: ExpertStore has no MoE layers");

    gpu::set_device(device);
    const gpu::DeviceInfo& dinfo = gpu::current_device_info();
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(gpu::Event t0, gpu::Event::create(device, /*timing=*/true));
    AM_TRY(gpu::Event t1, gpu::Event::create(device, /*timing=*/true));

    // 1. H2D probe: copy 8 mean-size experts until the PCIe link wakes and the last 8 timings agree within 10%.
    constexpr int kCopyExperts = 8;
    const size_t copy_bytes = std::max<size_t>(prof.mean_expert_bytes * kCopyExperts, 4096);
    AM_TRY(gpu::PinnedBuffer h_src, gpu::PinnedBuffer::create(copy_bytes));
    AM_TRY(gpu::DeviceBuffer d_dst, gpu::DeviceBuffer::create(device, copy_bytes));
    std::fill_n(static_cast<uint8_t*>(h_src.host()), copy_bytes, uint8_t(0x5A));

    std::deque<double> last8;
    const Stopwatch h2d_sw;
    while (true) {
        t0.record(stream);
        gpu::copy_async(d_dst.data(), h_src.host(), copy_bytes, stream);
        t1.record(stream);
        t1.sync();
        const double us_per_exp = double(t1.elapsed_ms_since(t0)) * 1000.0 / double(kCopyExperts);
        last8.push_back(us_per_exp);
        if (last8.size() > 8)
            last8.pop_front();
        const double elapsed_s = h2d_sw.elapsed_ms() * 1e-3;
        if (elapsed_s >= max_h2d_s)
            break;
        if (elapsed_s >= min_h2d_s && last8.size() >= (min_h2d_s > 0.0 ? 8u : 3u)) {
            const auto [mn, mx] = std::minmax_element(last8.begin(), last8.end());
            if (*mx < 1.1 * (*mn))
                break;
        }
    }
    prof.fetch_us = *std::min_element(last8.begin(), last8.end());
    prof.h2d_gb_s = prof.fetch_us > 0.0 ? (double(prof.mean_expert_bytes) / (prof.fetch_us * 1e3)) : 0.0;
    prof.pcie = gpu::read_link_now(dinfo.pci_bus_id);

    // 2. CPU probe: run dominant pool layer with top_k fresh experts at 1 and 32 tokens (rotating across experts).
    const ExpertStore::LayerBanks& b = store.host_banks(layer);
    const int n_expert = int(b.down.n_matrices);
    const int top_k = b.top_k;
    const int64_t H = b.down.n_out;
    const int many = 32;
    std::vector<float> x(size_t(many) * size_t(H), 0.01f);
    std::vector<float> y(size_t(many) * size_t(H), 0.0f);
    std::vector<float> w(size_t(many) * size_t(top_k), 1.0f / float(top_k));
    std::vector<int32_t> ids(size_t(many) * size_t(top_k), 0);

    int cursor = 0;
    auto measure_cpu_us = [&](int tokens) {
        double best = std::numeric_limits<double>::infinity();
        for (int rep = 0; rep < 3; ++rep) {
            for (int t = 0; t < tokens; ++t) {
                for (int j = 0; j < top_k; ++j)
                    ids[size_t(t * top_k + j)] = (cursor + j) % n_expert;
            }
            cursor = (cursor + top_k) % n_expert;
            const Stopwatch sw;
            cpu_pool.run_layer_sync(layer, x.data(), ids.data(), w.data(), tokens, y.data());
            const double us_per_exp = sw.elapsed_ms() * 1000.0 / double(top_k);
            best = std::min(best, us_per_exp);
        }
        return best;
    };

    const double one_us = measure_cpu_us(1);
    const double many_us = measure_cpu_us(many);
    const size_t layer_exp_bytes = (b.gate.data ? b.gate.matrix_bytes : 0) + (b.up.data ? b.up.matrix_bytes : 0) +
                                   (b.gate_up.data ? b.gate_up.matrix_bytes : 0) + b.down.matrix_bytes;
    prof.cpu_us = one_us;
    prof.cpu_token_us = std::max((many_us - one_us) / double(many - 1), 1e-3);
    prof.cpu_gb_s = one_us > 0.0 ? (double(layer_exp_bytes) / (one_us * 1e3)) : 0.0;

    // 3. Concurrent CPU + H2D probe: measure both running simultaneously.
    double conc_h2d_us = prof.fetch_us;
    double conc_cpu_us = prof.cpu_us;
    {
        std::thread cpu_t([&] {
            const Stopwatch sw;
            for (int r = 0; r < 4; ++r) {
                for (int j = 0; j < top_k; ++j)
                    ids[size_t(j)] = (cursor + r * top_k + j) % n_expert;
                cpu_pool.run_layer_sync(layer, x.data(), ids.data(), w.data(), 1, y.data());
            }
            conc_cpu_us = sw.elapsed_ms() * 1000.0 / double(4 * top_k);
        });
        t0.record(stream);
        for (int r = 0; r < 4; ++r)
            gpu::copy_async(d_dst.data(), h_src.host(), copy_bytes, stream);
        t1.record(stream);
        t1.sync();
        cpu_t.join();
        conc_h2d_us = double(t1.elapsed_ms_since(t0)) * 1000.0 / double(4 * kCopyExperts);
    }
    prof.concurrent_h2d_gb_s = conc_h2d_us > 0.0 ? (double(prof.mean_expert_bytes) / (conc_h2d_us * 1e3)) : 0.0;
    prof.concurrent_cpu_gb_s = conc_cpu_us > 0.0 ? (double(layer_exp_bytes) / (conc_cpu_us * 1e3)) : 0.0;
    return prof;
}

TunedParams derive_initial_params(const HostProfile& profile, double cache_residency, int n_expert, int top_k) {
    TunedParams out;
    out.cpu_workers = profile.cpu_workers;
    const double denom = profile.cpu_us + profile.fetch_us;
    const double balanced = denom > 0.0 ? (profile.cpu_us / denom) : 0.25;

    // High VRAM cache residency or no usable CPU pool: miss rate is low so plain decode and GPU-only routed
    // prefill start ahead; ShareTuner and CutoffTuner still probe alternatives online. The 0.85 knee is
    // measured: plain won by ~9% at 94% residency and hybrid by +3.5% at 66%, so seeding
    // hybrid below the knee is recoverable by the tuner's plain arm while seeding off above the old 70%
    // cutoff left a non-fitting ~72% config (2x 10 GB) unprobed forever.
    if (cache_residency >= 0.85 || profile.cpu_workers <= 0 || profile.cpu_gb_s <= 0.0 || profile.cpu_us <= 0.0) {
        out.decode_share = std::nullopt;
        out.routed_share = std::nullopt;
        out.stream_cutoff = 2048;
    } else {
        const int idx = ShareTuner::snap(float(balanced));
        out.decode_share =
            (idx == ShareTuner::kPlainIndex) ? std::nullopt : std::optional<float>(ShareTuner::kLadder[size_t(idx)]);
        const double rshare = std::clamp(balanced, 0.15, 0.65);
        out.routed_share = float(rshare);

        // Lowtide Probe::cutoff(): tokens where CPU's share of misses matches fetching every miss.
        const double tokens_per_exp =
            (profile.fetch_us / std::max(1.0 - rshare, 0.05) - profile.cpu_us + profile.cpu_token_us) /
            std::max(profile.cpu_token_us, 1e-3);
        const double raw_cutoff = std::max(tokens_per_exp, 1.0) * double(n_expert) / double(std::max(top_k, 1));
        const int clamped = int(std::clamp(raw_cutoff, 512.0, 2048.0));
        out.stream_cutoff = std::max(512, (clamped / 128) * 128);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// ShareTuner (Lowtide engine/autotune.py:30-110)

int ShareTuner::snap(std::optional<float> share) {
    if (!share.has_value())
        return kPlainIndex;
    const double target = std::max(double(*share), 1e-3);
    int best = 0;
    double best_dist = std::numeric_limits<double>::infinity();
    for (int i = 0; i < int(kLadder.size()); ++i) {
        const double d = std::abs(std::log(double(kLadder[size_t(i)]) / target));
        if (d < best_dist) {
            best_dist = d;
            best = i;
        }
    }
    return best;
}

ShareTuner::ShareTuner(int start_index) : cur_(std::clamp(start_index, 0, kPlainIndex)) {
    step_buf_.reserve(size_t(kBlockSteps));
    start_search();
}

void ShareTuner::start_search(int step_dir) {
    tries_.clear();
    auto push_unique = [&](int idx) {
        if (idx < 0 || idx > kPlainIndex || idx == cur_)
            return;
        if (std::find(tries_.begin(), tries_.end(), idx) == tries_.end())
            tries_.push_back(idx);
    };
    if (cur_ == kPlainIndex) {
        // Leaving plain: probe mid-ladder shares as well as 0.50 so a slow 0.50 cannot trap the search on plain.
        push_unique(2);
        push_unique(1);
        push_unique(3);
    } else if (step_dir != 0) {
        push_unique(cur_ + step_dir);
        push_unique(kPlainIndex);
    } else {
        push_unique(cur_ + 1);
        push_unique(cur_ - 1);
        push_unique(kPlainIndex);
    }
    next_candidate();
}

void ShareTuner::next_candidate() {
    if (!tries_.empty()) {
        cand_ = tries_.front();
        tries_.erase(tries_.begin());
    } else {
        cand_ = -1;
    }
    cur_blocks_.clear();
    cand_blocks_.clear();
    idle_steps_ = 0;
}

std::optional<float> ShareTuner::arm() const {
    int idx = cur_;
    if (cand_ >= 0) {
        const size_t pos = cur_blocks_.size() + cand_blocks_.size();
        if (pos < kPattern.size() && kPattern[pos] == 1)
            idx = cand_;
    }
    return idx == kPlainIndex ? std::nullopt : std::optional<float>(kLadder[size_t(idx)]);
}

std::optional<float> ShareTuner::current() const {
    return cur_ == kPlainIndex ? std::nullopt : std::optional<float>(kLadder[size_t(cur_)]);
}

bool ShareTuner::observe_step(double ms) {
    step_buf_.push_back(ms);
    if (int(step_buf_.size()) < kBlockSteps)
        return false;
    const double med = median_of(step_buf_);
    step_buf_.clear();
    return block_done(med);
}

bool ShareTuner::block_done(double median_ms) {
    if (cand_ < 0) {
        idle_steps_ += kBlockSteps;
        if (idle_steps_ >= wait_steps_) {
            wait_steps_ = std::min(2 * wait_steps_, 8 * kRecheckSteps);
            start_search();
        }
        return false;
    }
    const size_t pos = cur_blocks_.size() + cand_blocks_.size();
    if (kPattern[pos] == 0)
        cur_blocks_.push_back(median_ms);
    else
        cand_blocks_.push_back(median_ms);

    // Fast-fail if candidate's first block is > 1.2x slower than current's first block.
    if (!cur_blocks_.empty() && !cand_blocks_.empty() && cand_blocks_[0] > kRejectRatio * cur_blocks_[0]) {
        next_candidate();
        return false;
    }
    if (cur_blocks_.size() + cand_blocks_.size() < kPattern.size())
        return false;

    const double cur_avg = std::accumulate(cur_blocks_.begin(), cur_blocks_.end(), 0.0) / double(cur_blocks_.size());
    const double cand_avg =
        std::accumulate(cand_blocks_.begin(), cand_blocks_.end(), 0.0) / double(cand_blocks_.size());
    if (cand_avg < cur_avg) {
        const int dir = cand_ > cur_ ? 1 : -1;
        cur_ = cand_;
        wait_steps_ = kRecheckSteps;
        start_search(dir);
        return true;
    }
    next_candidate();
    return false;
}

void ShareTuner::on_cache_resized() {
    step_buf_.clear();
    wait_steps_ = kRecheckSteps;
    start_search();
}

// ---------------------------------------------------------------------------------------------------------------------
// CutoffTuner (Lowtide engine/autotune.py:113-187)

CutoffTuner::CutoffTuner(int initial_cutoff, int lo, int hi)
    : cutoff_(std::clamp(initial_cutoff, lo, hi)), lo_(lo), hi_(hi) {}

std::vector<CutoffTuner::Point> CutoffTuner::recent_points(bool routed) const {
    const auto& dq = routed ? routed_pts_ : streamed_pts_;
    std::vector<Point> out;
    for (const Point& p : dq) {
        if (double(p.tokens) >= double(cutoff_) / 4.0)
            out.push_back(p);
    }
    return out;
}

std::optional<CutoffTuner::Line> CutoffTuner::fit_line(bool routed) const {
    const auto pts = recent_points(routed);
    if (pts.size() < 2)
        return std::nullopt;
    int mn = pts[0].tokens, mx = pts[0].tokens;
    for (const Point& p : pts) {
        mn = std::min(mn, p.tokens);
        mx = std::max(mx, p.tokens);
    }
    if (double(mx) < 1.5 * double(mn))
        return std::nullopt;
    const double n = double(pts.size());
    double mt = 0.0, mm = 0.0;
    for (const Point& p : pts) {
        mt += double(p.tokens);
        mm += p.ms;
    }
    mt /= n;
    mm /= n;
    double num = 0.0, den = 0.0;
    for (const Point& p : pts) {
        const double dt = double(p.tokens) - mt;
        num += dt * (p.ms - mm);
        den += dt * dt;
    }
    if (den <= 0.0)
        return std::nullopt;
    const double slope = num / den;
    return Line{.intercept = mm - slope * mt, .slope = slope};
}

bool CutoffTuner::use_routed(int tokens) {
    if (tokens > cutoff_)
        return !fit_line(true).has_value() && double(tokens) <= double(cutoff_) * 1.5;
    if (fit_line(false).has_value() || double(tokens) <= double(cutoff_) / 2.0)
        return true;
    flip_ = !flip_;
    return flip_;
}

bool CutoffTuner::observe_chunk(int tokens, bool routed, double ms) {
    if (tokens <= 0)
        return false;
    bool& warm = routed ? warm_routed_ : warm_streamed_;
    if (!warm) {
        warm = true;
        return false;
    }
    auto& dq = routed ? routed_pts_ : streamed_pts_;
    dq.push_back({tokens, ms});
    if (dq.size() > kWindow)
        dq.pop_front();

    auto r = fit_line(true);
    auto s = fit_line(false);
    bool up_only = false;
    Point r_max{};
    const auto r_pts = recent_points(true);
    if (!r.has_value() && !r_pts.empty()) {
        r_max = *std::max_element(r_pts.begin(), r_pts.end(),
                                  [](const Point& a, const Point& b) { return a.tokens < b.tokens; });
        r = Line{.intercept = 0.0, .slope = r_max.ms / double(r_max.tokens)};
        up_only = true;
    }
    if (!s.has_value()) {
        const auto s_pts = recent_points(false);
        const Point* nearest = nullptr;
        for (const Point& p : s_pts) {
            if (p.tokens <= 2 * cutoff_ && (nearest == nullptr || p.tokens < nearest->tokens))
                nearest = &p;
        }
        if (nearest != nullptr)
            s = Line{.intercept = nearest->ms, .slope = 0.0};
    }
    if (!r.has_value() || !s.has_value())
        return false;

    const double gap = s->intercept - r->intercept;
    const double steeper = r->slope - s->slope;
    double target = 0.0;
    if (steeper > 0.0)
        target = gap / steeper;
    else
        target = gap > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;

    if (up_only && r_max.ms < s->intercept + s->slope * double(r_max.tokens))
        target = std::max(target, double(cutoff_));

    int top_r = 0;
    for (const Point& p : r_pts)
        top_r = std::max(top_r, p.tokens);
    if (target > double(cutoff_))
        target = std::min(target, std::max(double(cutoff_), 2.0 * double(top_r)));

    const double stepped = std::clamp(target, double(cutoff_) / kMaxStep, double(cutoff_) * kMaxStep);
    const int next = int(std::lround(std::clamp(stepped, double(lo_), double(hi_)) / 128.0)) * 128;
    const int bounded = std::clamp(next, lo_, hi_);
    if (std::abs(bounded - cutoff_) < 0.05 * double(cutoff_))
        return false;
    cutoff_ = bounded;
    return true;
}

} // namespace am
