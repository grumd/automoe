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

Result<H2dProbe> probe_h2d(const ExpertStore& store, int device, double min_h2d_s, double max_h2d_s) {
    H2dProbe out;
    const int layer = dominant_moe_layer(store, out.mean_expert_bytes);
    if (layer < 0 || out.mean_expert_bytes == 0)
        return make_error("probe_h2d: ExpertStore has no MoE layers");

    gpu::set_device(device);
    const gpu::DeviceInfo& dinfo = gpu::current_device_info();
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(gpu::Event t0, gpu::Event::create(device, /*timing=*/true));
    AM_TRY(gpu::Event t1, gpu::Event::create(device, /*timing=*/true));

    constexpr int kCopyExperts = 8;
    const size_t copy_bytes = std::max<size_t>(out.mean_expert_bytes * kCopyExperts, 4096);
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
    out.fetch_us = *std::min_element(last8.begin(), last8.end());
    out.h2d_gb_s = out.fetch_us > 0.0 ? (double(out.mean_expert_bytes) / (out.fetch_us * 1e3)) : 0.0;
    out.pcie = gpu::read_link_now(dinfo.pci_bus_id);
    return out;
}

std::vector<std::vector<int>> partition_cpu_lanes(const CpuInfo& cpu, std::span<const double> weights) {
    std::vector<std::vector<int>> lanes(weights.size());
    std::vector<size_t> eligible;
    for (size_t r = 0; r < weights.size(); ++r)
        if (weights[r] > 0.0)
            eligible.push_back(r);
    const int phys = int(cpu.physical_core_cpus.size());
    if (eligible.empty() || phys < 2)
        return lanes;

    if (eligible.size() == 1) {
        const size_t r = eligible[0];
        lanes[r].reserve(size_t(phys - 1));
        for (int idx = 1; idx < phys; ++idx)
            lanes[r].push_back(cpu.physical_core_cpus[size_t(idx)]);
        return lanes;
    }

    // Two eligible ranks: normally keep physical core 0 for the engine thread and split the rest proportionally
    // to weights (e.g. uncached_bytes / h2d_gb_s). When SMT is available and reserving core 0 would leave a physical
    // core idle across symmetric TP ranks (e.g. 8 cores / 16 threads -> 3+3 instead of 4+4), use all physical cores
    // and place core 0 as the last helper slot.
    const size_t r0 = eligible[0];
    const size_t r1 = eligible[1];
    const bool use_all_phys = cpu.logical_cpus > phys && phys >= 4 && (phys - 1) / 2 < phys / 2;
    const int total = use_all_phys ? phys : (phys - 1);
    if (total < 2)
        return lanes;
    const double sum_w = weights[r0] + weights[r1];
    const double frac0 = sum_w > 0.0 ? (weights[r0] / sum_w) : 0.5;
    const int n0 = std::clamp(int(std::llround(frac0 * double(total))), 1, total - 1);
    const int n1 = total - n0;

    lanes[r0].reserve(size_t(n0));
    lanes[r1].reserve(size_t(n1));
    for (int k = 0; k < n0; ++k)
        lanes[r0].push_back(cpu.physical_core_cpus[size_t(1 + k)]);
    for (int k = 0; k < n1; ++k) {
        const int idx = 1 + n0 + k;
        if (idx < phys)
            lanes[r1].push_back(cpu.physical_core_cpus[size_t(idx)]);
        else if (use_all_phys && idx == phys)
            lanes[r1].push_back(cpu.physical_core_cpus[0]);
    }
    return lanes;
}

Result<HostProfile> probe_host(const ExpertStore& store, CpuMoePool& cpu_pool, int device, const CpuInfo& cpu,
                               double min_h2d_s, double max_h2d_s, const H2dProbe* premeasured_h2d) {
    HostProfile prof;
    prof.physical_cores = std::max(1, int(cpu.physical_core_cpus.size()));
    prof.cpu_workers = cpu_pool.n_threads();
    prof.cpu_isa = cpu_pool.isa();

    const int layer = dominant_moe_layer(store, prof.mean_expert_bytes);
    if (layer < 0 || prof.mean_expert_bytes == 0)
        return make_error("probe_host: ExpertStore has no MoE layers");

    // 1. H2D probe (reuse pre-measured result when available).
    if (premeasured_h2d != nullptr && premeasured_h2d->fetch_us > 0.0) {
        prof.fetch_us = premeasured_h2d->fetch_us;
        prof.h2d_gb_s = premeasured_h2d->h2d_gb_s;
        prof.pcie = premeasured_h2d->pcie;
    } else {
        AM_TRY(const H2dProbe h2d, probe_h2d(store, device, min_h2d_s, max_h2d_s));
        prof.fetch_us = h2d.fetch_us;
        prof.h2d_gb_s = h2d.h2d_gb_s;
        prof.pcie = h2d.pcie;
    }

    gpu::set_device(device);
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(gpu::Event t0, gpu::Event::create(device, /*timing=*/true));
    AM_TRY(gpu::Event t1, gpu::Event::create(device, /*timing=*/true));

    constexpr int kCopyExperts = 8;
    const size_t copy_bytes = std::max<size_t>(prof.mean_expert_bytes * kCopyExperts, 4096);
    AM_TRY(gpu::PinnedBuffer h_src, gpu::PinnedBuffer::create(copy_bytes));
    AM_TRY(gpu::DeviceBuffer d_dst, gpu::DeviceBuffer::create(device, copy_bytes));
    std::fill_n(static_cast<uint8_t*>(h_src.host()), copy_bytes, uint8_t(0x5A));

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
    auto run_cpu_rep = [&](int tokens) {
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < top_k; ++j)
                ids[size_t(t * top_k + j)] = (cursor + j) % n_expert;
        }
        cursor = (cursor + top_k) % n_expert;
        const Stopwatch sw;
        cpu_pool.run_layer_sync(layer, x.data(), ids.data(), w.data(), tokens, y.data());
        return sw.elapsed_ms() * 1000.0 / double(top_k);
    };
    // Warm worker threads and CPU boost clocks before timing so restarts do not capture cold-wake variance.
    for (int w_rep = 0; w_rep < 2; ++w_rep)
        (void)run_cpu_rep(1);

    auto measure_cpu_us = [&](int tokens, double& service_us) {
        std::vector<double> samples;
        std::vector<double> service_samples;
        samples.reserve(5);
        service_samples.reserve(5);
        for (int rep = 0; rep < 5; ++rep) {
            const CpuMoeTiming sv_t0 = cpu_pool.timing();
            samples.push_back(run_cpu_rep(tokens));
            const CpuMoeTiming sv_t1 = cpu_pool.timing();
            service_samples.push_back(double(sv_t1.service_ns - sv_t0.service_ns) * 1e-3 / double(top_k));
        }
        service_us = median_of(std::move(service_samples));
        return median_of(std::move(samples));
    };

    double one_service_us = 0.0;
    double many_service_us = 0.0;
    const double one_us = measure_cpu_us(1, one_service_us);
    const double many_us = measure_cpu_us(many, many_service_us);
    (void)many_service_us;
    const size_t layer_exp_bytes = (b.gate.data ? b.gate.matrix_bytes : 0) + (b.up.data ? b.up.matrix_bytes : 0) +
                                   (b.gate_up.data ? b.gate_up.matrix_bytes : 0) + b.down.matrix_bytes;
    prof.cpu_us = one_us;
    prof.cpu_service_us = one_service_us;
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
    // Probe traffic is not inference traffic: leave MoeCacheStats CPU timing counters at zero.
    cpu_pool.reset_timing();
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
        out.stream_cutoff = 4096;
    } else {
        // Two-phase decode splits current-step misses between CPU and PCIe+GPU: balanced = cpu_us / (cpu_us + fetch_us)
        // equalizes both branches, and ShareTuner refines the split online.
        const int idx = ShareTuner::snap(float(balanced));
        out.decode_share =
            (idx == ShareTuner::kPlainIndex) ? std::nullopt : std::optional<float>(ShareTuner::kLadder[size_t(idx)]);
        out.routed_share =
            balanced >= 0.85 ? std::nullopt : std::optional<float>(float(std::clamp(balanced, 0.15, 0.85)));

        // Derive stream_cutoff from the measured cpu_us(m) vs fetch_us crossover where routed CPU offload saturates
        // to GPU-only (balanced >= 0.85 -> cpu_us_m >= (0.85 / 0.15) * fetch_us). Above that token count, routed
        // prefill loses its CPU-overlap advantage and nearly all experts are active, so double-buffered miss-only DMA
        // streaming wins. CutoffTuner refines this online.
        double raw_cutoff = 0.0;
        if (profile.cpu_token_us > 0.0 && profile.fetch_us > 0.0 && n_expert > 0 && top_k > 0) {
            constexpr double kGpuOnlyRatio = 0.85 / 0.15;
            const double target_cpu_us = kGpuOnlyRatio * profile.fetch_us;
            const double m_sat = 1.0 + std::max(0.0, (target_cpu_us - profile.cpu_us) / profile.cpu_token_us);
            raw_cutoff = m_sat * double(n_expert) / double(top_k);
        } else {
            const double miss_frac = std::max(1.0 - std::clamp(cache_residency, 0.0, 1.0), 0.25);
            raw_cutoff = 2048.0 / miss_frac;
        }
        const int clamped = int(std::clamp(raw_cutoff, 512.0, 8192.0));
        out.stream_cutoff = std::max(512, (clamped / 128) * 128);
    }
    return out;
}

std::optional<float> derive_routed_share(const HostProfile& profile, double cache_residency, int n_tokens,
                                         int n_expert, int top_k, int n_embd) {
    if (cache_residency >= 0.85 || profile.cpu_workers <= 0 || profile.cpu_gb_s <= 0.0 || profile.cpu_us <= 0.0 ||
        profile.fetch_us <= 0.0 || n_tokens <= 0 || n_expert <= 0 || top_k <= 0)
        return std::nullopt;

    const double routes = double(n_tokens) * double(top_k);
    const double active = double(n_expert) * (1.0 - std::exp(-routes / double(n_expert)));
    const double m = active > 0.0 ? std::max(1.0, routes / active) : 1.0;
    const double cpu_us_m = profile.cpu_us + std::max(0.0, m - 1.0) * std::max(0.0, profile.cpu_token_us);
    const double balanced = cpu_us_m / (cpu_us_m + profile.fetch_us);
    // When CPU would take <= 15% of misses, activation round-trip + host sync overhead outweigh the savings.
    if (balanced >= 0.85)
        return std::nullopt;
    const double rshare = std::clamp(balanced, 0.15, 0.85);

    if (n_embd > 0 && profile.mean_expert_bytes > 0) {
        const double miss = std::max(1.0, active * (1.0 - std::clamp(cache_residency, 0.0, 1.0)));
        const double saved_weight_bytes = (1.0 - rshare) * miss * double(profile.mean_expert_bytes);
        const double act_bytes = 2.0 * double(n_tokens) * double(n_embd) * double(sizeof(float));
        // Activation transfer (single-CTA x D2H + cpu_out H2D) must stay well below saved expert weight H2D,
        // otherwise CPU offload is net-negative on PCIe traffic and CPU compute bottlenecks large chunks.
        if (saved_weight_bytes <= 2.0 * act_bytes)
            return std::nullopt;
    }
    return float(rshare);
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
        // Leaving plain: probe low-to-mid ladder shares so a slow 0.50 cannot trap the search on plain.
        push_unique(2); // 0.25
        push_unique(1); // 0.12
        push_unique(0); // 0.06
    } else if (step_dir != 0) {
        push_unique(cur_ + step_dir);
        // Stepping down toward lower fetch share means fetching is hurting: skip testing plain mid-descent,
        // but still check plain once at the bottom of the ladder (cur_ == 0) or when stepping up.
        if (step_dir > 0 || cur_ == 0)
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
    const double threshold = (cand_ == kPlainIndex) ? (cur_avg * kPlainWinMargin) : cur_avg;
    if (cand_avg < threshold) {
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
    // Filter against fixed lo_/2 (not mutable cutoff_/4) so moving cutoff_ cannot toggle points in/out of the fit
    // and induce a limit cycle.
    const double min_tokens = double(lo_) / 2.0;
    for (const Point& p : dq) {
        if (double(p.tokens) >= min_tokens)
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

const CutoffTuner::Point* CutoffTuner::nearest_point(bool routed, int tokens) const {
    const auto& dq = routed ? routed_pts_ : streamed_pts_;
    const Point* best = nullptr;
    double best_ratio = std::numeric_limits<double>::infinity();
    for (const Point& p : dq) {
        const int lo = std::min(p.tokens, tokens);
        const int hi = std::max(p.tokens, tokens);
        const double ratio = double(hi) / double(std::max(lo, 1));
        if (ratio <= 1.5 && ratio < best_ratio) {
            best_ratio = ratio;
            best = &p;
        }
    }
    return best;
}

bool CutoffTuner::has_point_near(bool routed, int tokens) const {
    return nearest_point(routed, tokens) != nullptr;
}

bool CutoffTuner::use_routed(int tokens) {
    if (tokens <= 0)
        return true;
    if (tokens <= cutoff_) {
        // Never probe streamed on small chunks or before the first warmup chunk has settled.
        if (!warm_ || double(tokens) <= double(cutoff_) / 2.0)
            return true;
        // Probe streamed at most once in an unmeasured size band (no endless flip oscillation).
        if (!has_point_near(false, tokens))
            return false;
        return true;
    }
    // Above cutoff: follow streamed by default, and only probe routed once per unmeasured size band within 2x of
    // cutoff_ (symmetric with cutoff_/2 below) so very large chunks (e.g. 32k) never probe synchronous routed.
    if (tokens <= hi_ && tokens <= 2 * cutoff_ && has_point_near(false, tokens) && !has_point_near(true, tokens))
        return true;
    return false;
}

bool CutoffTuner::observe_chunk(int tokens, bool routed, double ms) {
    // Ignore tiny leftover/tail chunks (< lo_/2): they are excluded from line fitting anyway, and recording them
    // would evict real size bands from kWindow and trigger spurious cutoff_ steps on cached-prefix decode turns.
    if (tokens < lo_ / 2)
        return false;
    // Discard the very first chunk observation (whether routed or streamed) to absorb cold startup page faults /
    // first-touch host RAM; record subsequent probes (including routed probes after streamed warmup) on the first try
    // so we never discard a probe and repeat the slower path.
    if (!warm_) {
        warm_ = true;
        return false;
    }
    auto& dq = routed ? routed_pts_ : streamed_pts_;
    auto robust_ms = [](const std::deque<double>& s) {
        if (s.size() == 1)
            return s[0];
        if (s.size() == 2)
            return std::min(s[0], s[1]); // reject a single positive OS/scheduling jitter spike
        return median_of(std::vector<double>(s.begin(), s.end()));
    };
    auto existing = std::find_if(dq.begin(), dq.end(), [&](const Point& p) {
        const int lo = std::min(p.tokens, tokens);
        const int hi = std::max(p.tokens, tokens);
        return double(hi) <= 1.05 * double(lo);
    });
    if (existing != dq.end()) {
        existing->tokens = tokens;
        existing->samples.push_back(ms);
        if (existing->samples.size() > 5)
            existing->samples.pop_front();
        existing->ms = robust_ms(existing->samples);
    } else {
        dq.push_back(Point{.tokens = tokens, .ms = ms, .samples = {ms}});
        if (dq.size() > kWindow)
            dq.pop_front();
    }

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
        if (nearest == nullptr && !s_pts.empty()) {
            for (const Point& p : s_pts) {
                if (nearest == nullptr || p.tokens < nearest->tokens)
                    nearest = &p;
            }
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

    double step_lo = double(cutoff_) / kMaxStep;
    double step_hi = double(cutoff_) * kMaxStep;
    // Direct head-to-head measurement near `tokens`: allow cutoff_ to cross `tokens` immediately instead of crawling
    // in 1.5x steps (which would keep re-running the losing path at `tokens`).
    const Point* r_near = nearest_point(true, tokens);
    const Point* s_near = nearest_point(false, tokens);
    if (r_near != nullptr && s_near != nullptr) {
        const double r_rate = r_near->ms / double(r_near->tokens);
        const double s_rate = s_near->ms / double(s_near->tokens);
        if (r_rate * 1.05 < s_rate && tokens > cutoff_)
            step_hi = std::max(step_hi, double(tokens));
        else if (s_rate * 1.05 < r_rate && tokens <= cutoff_)
            step_lo = std::min(step_lo, double(std::max(lo_, tokens - 128)));
    }

    const double stepped = std::clamp(target, step_lo, step_hi);
    const int next = int(std::lround(std::clamp(stepped, double(lo_), double(hi_)) / 128.0)) * 128;
    const int bounded = std::clamp(next, lo_, hi_);
    if (std::abs(bounded - cutoff_) < 0.05 * double(cutoff_))
        return false;
    cutoff_ = bounded;
    return true;
}

} // namespace am
