#include "runtime/cpu_moe.h"

#include "base/log.h"
#include "kernels/cpu_quant.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace am {

namespace {

// The host form of kernels::glu: dst[r] = act(gate[r]) * up[r], with the device code's float expressions and
// ggml_swiglu_clamp semantics (positive clamp only on Silu). NaN clamping follows std::min/std::clamp here and
// fminf/fmaxf on the device, as in upstream ggml's CPU and CUDA paths.
template <kernels::GluAct act>
void glu_rows(const float* gate, const float* up, float* dst, int64_t rows, float clamp) {
    for (int64_t r = 0; r < rows; ++r) {
        float g = gate[r];
        if constexpr (act == kernels::GluAct::Silu) {
            float u = up[r];
            if (clamp > 0.0f) {
                g = std::min(g, clamp);
                u = std::clamp(u, -clamp, clamp);
            }
            dst[r] = (g / (1.0f + std::exp(-g))) * u;
        } else {
            constexpr float kGeluCoefA = 0.044715f;
            constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
            dst[r] = (0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * g * (1.0f + kGeluCoefA * g * g)))) * up[r];
        }
    }
}

// Host forms of kernels::UnaryAct, matching the device expressions.
template <kernels::UnaryAct act>
void unary_rows(const float* src, float* dst, int64_t rows) {
    for (int64_t r = 0; r < rows; ++r) {
        const float x = src[r];
        if constexpr (act == kernels::UnaryAct::ClampedSqrRelu) {
            const float t = std::max(16.0f * std::tanh(x * (1.0f / 16.0f)), 0.0f);
            dst[r] = t * t;
        } else {
            static_assert(act == kernels::UnaryAct::ClampedSqrRelu, "unsupported UnaryAct");
        }
    }
}

constexpr int64_t kHotWindowNs = 50'000'000;           // 50 ms hot spin after last task (ARCHITECTURE.md 2)
constexpr int64_t kWatchdogTimeoutNs = 10'000'000'000; // 10 s hung-CPU watchdog (ARCHITECTURE.md 9)

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct ExpertGroup {
    int expert = 0;
    int count = 0;
    int offset = 0; // start into flat route_tok / route_weight / x_ptrs arrays
};

} // namespace

struct CpuMoePool::Impl {
    const ExpertStore* store = nullptr;
    int n_threads = 1;
    int max_tokens = 1;
    int max_top_k = 1;
    int64_t max_embd = 0;
    int64_t max_ff = 0;
    std::vector<int> core_ids;

    // Cumulative spin-pool service timing (atomic so stats may be read from the engine thread while a step runs).
    std::atomic<uint64_t> timing_calls{0};
    std::atomic<uint64_t> timing_routes{0};
    std::atomic<uint64_t> timing_service_ns{0};

    // Bound mailboxes and per-layer done doorbells (protected by bind_mu when changing, read lock-free when active).
    std::mutex bind_mu;
    std::atomic<kernels::ExpertCpuMailbox*> mailbox{nullptr};
    std::atomic<kernels::ExpertCpuMailbox*> prefill_mailbox{nullptr};
    std::vector<const gpu::Doorbell*> done_dbs;

    // Worker synchronization (Dekker seq_cst pair on hot_until_ns/work_gen vs sleeping_count prevents lost wakeups).
    std::atomic<bool> stop{false};
    std::atomic<int> sleeping_count{0};
    std::atomic<int64_t> hot_until_ns{0};
    std::atomic<uint32_t> wake_gen{0};

    // Per-phase dispatch from coordinator (worker 0) to helper workers (1..n_threads-1).
    struct PhaseWork {
        int layer = 0;
        int n_tokens = 0;
        int phase = 0; // 1 = gate/up+silu, 2 = down+accumulate
        float* out = nullptr;
    };
    PhaseWork current_work{};
    std::atomic<uint64_t> work_gen{0};
    std::atomic<int> phase_done{0};

    // Synchronous call request (serialized by sync_mu).
    std::mutex sync_mu;
    std::atomic<bool> sync_pending{false};
    struct SyncReq {
        int layer = 0;
        const float* x = nullptr;
        const int32_t* cpu_ids = nullptr;
        const float* cpu_weights = nullptr;
        int n_tokens = 0;
        float* out = nullptr;
    } sync_req{};
    std::atomic<uint32_t> sync_done_gen{0};

    // Pre-allocated scratch for grouping and intermediate activations (reused every layer, no allocations on hot path).
    std::vector<int> expert_counts;
    std::vector<int> expert_offsets;
    std::vector<ExpertGroup> groups;
    std::vector<int> route_tok;
    std::vector<float> route_weight;
    std::vector<const float*> x_ptrs;
    std::vector<float> inter_buf; // [max_routes * max_ff]
    std::vector<std::vector<float>> thread_gate;
    std::vector<std::vector<float>> thread_up;
    std::vector<std::vector<float>> thread_down;
    std::vector<std::vector<const float*>> thread_g_ptrs;

    // Watchdog and eager-prefill host completion state.
    std::atomic<uint64_t> active_step_seq{0}; // non-zero only during graphed/doorbell decode steps
    std::atomic<bool> prefill_active{false};  // keeps workers hot during eager prefill without arming decode watchdog
    std::atomic<int64_t> last_progress_ns{0}; // refreshed at begin_step and per completed decode layer
    std::atomic<uint64_t> prefill_done_req{0}; // packed (step_seq << 16) | layer, or UINT64_MAX on shutdown
    std::mutex wd_mu;
    std::condition_variable wd_cv;

    std::vector<std::thread> workers;
    std::thread watchdog;

    void ring_all_done_dbs(uint64_t seq) noexcept {
        if (seq == 0)
            return;
        std::lock_guard b_lock(bind_mu);
        for (const gpu::Doorbell* db : done_dbs) {
            if (db != nullptr)
                db->cpu_ring(seq);
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_seq_cst);
        prefill_done_req.store(UINT64_MAX, std::memory_order_seq_cst);
        prefill_done_req.notify_all();
        wake_gen.fetch_add(1, std::memory_order_release);
        wake_gen.notify_all();
        work_gen.fetch_add(1, std::memory_order_release);
        for (auto& w : workers) {
            if (w.joinable())
                w.join();
        }
        ring_all_done_dbs(active_step_seq.load(std::memory_order_acquire));
        {
            std::lock_guard lock(wd_mu);
            wd_cv.notify_all();
        }
        if (watchdog.joinable())
            watchdog.join();
    }

    void wake_all() {
        hot_until_ns.store(now_ns() + kHotWindowNs, std::memory_order_seq_cst);
        if (sleeping_count.load(std::memory_order_seq_cst) > 0) {
            wake_gen.fetch_add(1, std::memory_order_seq_cst);
            wake_gen.notify_all();
        }
    }

    void run_phase(int layer, int n_tokens, int phase, float* out) {
        current_work = {.layer = layer, .n_tokens = n_tokens, .phase = phase, .out = out};
        if (n_threads > 1) {
            phase_done.store(0, std::memory_order_relaxed);
            work_gen.fetch_add(1, std::memory_order_seq_cst);
            // If any helper is sleeping, wake it (seq_cst pairs with helper_loop's sleeping_count increment).
            if (sleeping_count.load(std::memory_order_seq_cst) > 0) {
                wake_gen.fetch_add(1, std::memory_order_seq_cst);
                wake_gen.notify_all();
            }
            execute_phase(0);
            while (phase_done.load(std::memory_order_acquire) < n_threads - 1)
                cpu_pause();
        } else {
            execute_phase(0);
        }
    }

    void execute_phase(int tid) {
        const PhaseWork w = current_work;
        const ExpertStore::LayerBanks& b = store->host_banks(w.layer);
        const int64_t H = b.down.n_out;
        const int64_t I = b.down.n_in;

        if (w.phase == 1) {
            const int64_t i0 = (I * tid) / n_threads;
            const int64_t i1 = (I * (tid + 1)) / n_threads;
            const int64_t rows = i1 - i0;
            if (rows <= 0)
                return;
            float* gbuf = thread_gate[size_t(tid)].data();
            float* ubuf = thread_up[size_t(tid)].data();

            for (const ExpertGroup& g : groups) {
                const int nt = g.count;
                const float* const* xp = x_ptrs.data() + g.offset;
                if (b.ungated) {
                    const uint8_t* up = static_cast<const uint8_t*>(b.up.data) + uint64_t(g.expert) * b.up.matrix_bytes;
                    kernels::cpu_quant_gemm(b.up.type, up, b.up.row_bytes, H, i0, i1, xp, nt, gbuf, rows);
                    if (b.host_scales[1] != nullptr) {
                        const float s = b.host_scales[1][g.expert];
                        for (int64_t j = 0; j < int64_t(nt) * rows; ++j)
                            gbuf[j] *= s;
                    }
                    for (int k = 0; k < nt; ++k) {
                        float* dst = inter_buf.data() + int64_t(g.offset + k) * I + i0;
                        const float* gs = gbuf + int64_t(k) * rows;
                        switch (b.unary_act) {
                        case kernels::UnaryAct::ClampedSqrRelu:
                            unary_rows<kernels::UnaryAct::ClampedSqrRelu>(gs, dst, rows);
                            break;
                        }
                    }
                    continue;
                }
                if (b.gate_up.data != nullptr) {
                    const uint8_t* ep =
                        static_cast<const uint8_t*>(b.gate_up.data) + uint64_t(g.expert) * b.gate_up.matrix_bytes;
                    kernels::cpu_quant_gemm(b.gate_up.type, ep, b.gate_up.row_bytes, H, i0, i1, xp, nt, gbuf, rows);
                    kernels::cpu_quant_gemm(b.gate_up.type, ep, b.gate_up.row_bytes, H, I + i0, I + i1, xp, nt, ubuf,
                                            rows);
                    if (b.host_scales[2] != nullptr) {
                        const float s = b.host_scales[2][g.expert];
                        for (int64_t j = 0; j < int64_t(nt) * rows; ++j) {
                            gbuf[j] *= s;
                            ubuf[j] *= s;
                        }
                    }
                } else {
                    const uint8_t* gp =
                        static_cast<const uint8_t*>(b.gate.data) + uint64_t(g.expert) * b.gate.matrix_bytes;
                    const uint8_t* up = static_cast<const uint8_t*>(b.up.data) + uint64_t(g.expert) * b.up.matrix_bytes;
                    kernels::cpu_quant_gemm(b.gate.type, gp, b.gate.row_bytes, H, i0, i1, xp, nt, gbuf, rows);
                    kernels::cpu_quant_gemm(b.up.type, up, b.up.row_bytes, H, i0, i1, xp, nt, ubuf, rows);
                    if (b.host_scales[0] != nullptr) {
                        const float s = b.host_scales[0][g.expert];
                        for (int64_t j = 0; j < int64_t(nt) * rows; ++j)
                            gbuf[j] *= s;
                    }
                    if (b.host_scales[1] != nullptr) {
                        const float s = b.host_scales[1][g.expert];
                        for (int64_t j = 0; j < int64_t(nt) * rows; ++j)
                            ubuf[j] *= s;
                    }
                }
                for (int k = 0; k < nt; ++k) {
                    float* dst = inter_buf.data() + int64_t(g.offset + k) * I + i0;
                    const float* gs = gbuf + int64_t(k) * rows;
                    const float* us = ubuf + int64_t(k) * rows;
                    switch (b.act) {
                    case kernels::GluAct::Silu:
                        glu_rows<kernels::GluAct::Silu>(gs, us, dst, rows, b.glu_clamp);
                        break;
                    case kernels::GluAct::GeluTanh:
                        glu_rows<kernels::GluAct::GeluTanh>(gs, us, dst, rows, b.glu_clamp);
                        break;
                    }
                }
            }
        } else {
            // Align hidden row slices to 16 floats (64 B cache line) so workers never false-share output writes.
            constexpr int64_t kAlign = 16;
            const int64_t blocks = (H + kAlign - 1) / kAlign;
            const int64_t h0 = std::min(H, ((blocks * tid) / n_threads) * kAlign);
            const int64_t h1 = std::min(H, ((blocks * (tid + 1)) / n_threads) * kAlign);
            const int64_t rows = h1 - h0;
            if (rows <= 0)
                return;

            for (int t = 0; t < w.n_tokens; ++t)
                std::memset(w.out + int64_t(t) * H + h0, 0, size_t(rows) * sizeof(float));

            float* dbuf = thread_down[size_t(tid)].data();
            const float** g_ptrs = thread_g_ptrs[size_t(tid)].data();

            for (const ExpertGroup& g : groups) {
                const int nt = g.count;
                for (int k = 0; k < nt; ++k)
                    g_ptrs[size_t(k)] = inter_buf.data() + int64_t(g.offset + k) * I;

                const uint8_t* dp = static_cast<const uint8_t*>(b.down.data) + uint64_t(g.expert) * b.down.matrix_bytes;
                kernels::cpu_quant_gemm(b.down.type, dp, b.down.row_bytes, I, h0, h1, g_ptrs, nt, dbuf, rows);

                const float down_scale = b.host_scales[3] != nullptr ? b.host_scales[3][g.expert] : 1.0f;
                for (int k = 0; k < nt; ++k) {
                    const int tok = route_tok[size_t(g.offset + k)];
                    const float wt = route_weight[size_t(g.offset + k)] * down_scale;
                    float* dst = w.out + int64_t(tok) * H + h0;
                    const float* src = dbuf + int64_t(k) * rows;
                    for (int64_t r = 0; r < rows; ++r)
                        dst[r] += wt * src[r];
                }
            }
        }
    }

    void ensure_scratch_tokens(int n_tokens) {
        if (n_tokens <= max_tokens)
            return;
        max_tokens = n_tokens;
        const size_t max_routes = size_t(max_tokens) * size_t(max_top_k);
        inter_buf.resize(max_routes * size_t(max_ff));
        for (int t = 0; t < n_threads; ++t) {
            const size_t i_rows = size_t((max_ff + n_threads - 1) / n_threads);
            const size_t h_rows = size_t((max_embd + n_threads - 1) / n_threads + 16);
            thread_gate[size_t(t)].resize(size_t(max_tokens) * i_rows);
            thread_up[size_t(t)].resize(size_t(max_tokens) * i_rows);
            thread_down[size_t(t)].resize(size_t(max_tokens) * h_rows);
            thread_g_ptrs[size_t(t)].resize(size_t(max_tokens));
        }
    }

    int compute_layer(int layer, const float* x, const int32_t* cpu_ids, const float* cpu_weights, int n_tokens,
                      float* out) {
        ensure_scratch_tokens(n_tokens);
        const ExpertStore::LayerBanks& b = store->host_banks(layer);
        const int top_k = b.top_k;
        const int n_expert = int(b.down.n_matrices);
        const int64_t H = b.down.n_out;
        const int n_routes = n_tokens * top_k;

        expert_counts.assign(size_t(n_expert), 0);
        int active_routes = 0;
        for (int r = 0; r < n_routes; ++r) {
            const int e = cpu_ids[r];
            if (e >= 0) {
                ++expert_counts[size_t(e)];
                ++active_routes;
            }
        }
        if (active_routes == 0) {
            std::memset(out, 0, size_t(n_tokens) * size_t(H) * sizeof(float));
            return 0;
        }

        groups.clear();
        for (int e = 0; e < n_expert; ++e) {
            if (expert_counts[size_t(e)] > 0)
                groups.push_back({.expert = e, .count = expert_counts[size_t(e)], .offset = 0});
        }
        // Larger groups first so multi-token weight reuse runs first (prior-art.md section 10).
        std::sort(groups.begin(), groups.end(), [](const ExpertGroup& a, const ExpertGroup& b_g) {
            return a.count != b_g.count ? a.count > b_g.count : a.expert < b_g.expert;
        });

        expert_offsets.assign(size_t(n_expert), 0);
        int off = 0;
        for (ExpertGroup& g : groups) {
            g.offset = off;
            expert_offsets[size_t(g.expert)] = off;
            off += g.count;
        }

        route_tok.resize(size_t(active_routes));
        route_weight.resize(size_t(active_routes));
        x_ptrs.resize(size_t(active_routes));
        for (int r = 0; r < n_routes; ++r) {
            const int e = cpu_ids[r];
            if (e < 0)
                continue;
            const int idx = expert_offsets[size_t(e)]++;
            const int tok = r / top_k;
            route_tok[size_t(idx)] = tok;
            route_weight[size_t(idx)] = cpu_weights[r];
            x_ptrs[size_t(idx)] = x + int64_t(tok) * H;
        }

        run_phase(layer, n_tokens, 1, out);
        run_phase(layer, n_tokens, 2, out);
        return active_routes;
    }

    void coordinator_loop() {
        if (!core_ids.empty())
            (void)pin_current_thread(core_ids[0]);
        // Guarantee any active decode step's GPU doorbells are released if the coordinator exits.
        struct CoordinatorExitGuard {
            Impl* self;
            ~CoordinatorExitGuard() noexcept {
                self->ring_all_done_dbs(self->active_step_seq.load(std::memory_order_acquire));
            }
        } exit_guard{this};

        struct DoorbellGuard {
            const gpu::Doorbell* db;
            uint64_t seq;
            bool rung = false;
            void ring() noexcept {
                if (!rung && db != nullptr) {
                    db->cpu_ring(seq);
                    rung = true;
                }
            }
            ~DoorbellGuard() noexcept { ring(); }
        };

        uint64_t last_req = 0;
        uint64_t last_prefill_req = 0;

        auto poll_decode_mailbox = [&](kernels::ExpertCpuMailbox* mb, uint64_t& last) -> bool {
            if (mb == nullptr)
                return false;
            const uint64_t req = std::atomic_ref<uint64_t>(mb->req).load(std::memory_order_acquire);
            if (req == 0 || req == last)
                return false;
            last = req;
            const uint64_t step_seq = req >> 16;
            const int layer = int(req & 0xFFFFu);
            const gpu::Doorbell* db = (layer >= 0 && size_t(layer) < done_dbs.size()) ? done_dbs[size_t(layer)] : nullptr;
            DoorbellGuard db_guard{db, step_seq};
            const int nt = mb->n_tokens;
            const int64_t t_start = now_ns();
            hot_until_ns.store(t_start + kHotWindowNs, std::memory_order_release);
            last_progress_ns.store(t_start, std::memory_order_release);
            if (mb->cpu_count > 0 && nt > 0) {
                const int active_routes =
                    compute_layer(layer, mb->x_pinned, mb->cpu_ids, mb->cpu_weights, nt, mb->cpu_out);
                const int64_t t_end = now_ns();
                timing_calls.fetch_add(1, std::memory_order_relaxed);
                timing_routes.fetch_add(uint64_t(active_routes), std::memory_order_relaxed);
                timing_service_ns.fetch_add(uint64_t(t_end - t_start), std::memory_order_relaxed);
                hot_until_ns.store(t_end + kHotWindowNs, std::memory_order_release);
            }
            db_guard.ring();
            last_progress_ns.store(now_ns(), std::memory_order_release);
            return true;
        };

        auto poll_prefill_mailbox = [&](kernels::ExpertCpuMailbox* mb, uint64_t& last) -> bool {
            if (mb == nullptr)
                return false;
            const uint64_t req = std::atomic_ref<uint64_t>(mb->req).load(std::memory_order_acquire);
            if (req == 0 || req == last)
                return false;
            last = req;
            const int layer = int(req & 0xFFFFu);
            const int nt = mb->n_tokens;
            const int64_t t_start = now_ns();
            hot_until_ns.store(t_start + kHotWindowNs, std::memory_order_release);
            if (mb->cpu_count > 0 && nt > 0) {
                const int active_routes =
                    compute_layer(layer, mb->x_pinned, mb->cpu_ids, mb->cpu_weights, nt, mb->cpu_out);
                const int64_t t_end = now_ns();
                timing_calls.fetch_add(1, std::memory_order_relaxed);
                timing_routes.fetch_add(uint64_t(active_routes), std::memory_order_relaxed);
                timing_service_ns.fetch_add(uint64_t(t_end - t_start), std::memory_order_relaxed);
                hot_until_ns.store(t_end + kHotWindowNs, std::memory_order_release);
            }
            prefill_done_req.store(req, std::memory_order_release);
            prefill_done_req.notify_all();
            return true;
        };

        while (!stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            if (poll_decode_mailbox(mailbox.load(std::memory_order_acquire), last_req))
                did_work = true;
            if (poll_prefill_mailbox(prefill_mailbox.load(std::memory_order_acquire), last_prefill_req))
                did_work = true;

            // Check synchronous host request (layer < 0 is a no-op barrier used by bind_mailbox).
            if (sync_pending.load(std::memory_order_acquire)) {
                if (sync_req.layer >= 0) {
                    hot_until_ns.store(now_ns() + kHotWindowNs, std::memory_order_release);
                    const int64_t service_t0 = now_ns();
                    const int active_routes = compute_layer(sync_req.layer, sync_req.x, sync_req.cpu_ids,
                                                            sync_req.cpu_weights, sync_req.n_tokens, sync_req.out);
                    const int64_t service_ns = now_ns() - service_t0;
                    timing_calls.fetch_add(1, std::memory_order_relaxed);
                    timing_routes.fetch_add(uint64_t(active_routes), std::memory_order_relaxed);
                    timing_service_ns.fetch_add(uint64_t(service_ns), std::memory_order_relaxed);
                } else if (sync_req.layer == -1) {
                    last_req = 0; // reset on decode mailbox rebind
                } else if (sync_req.layer == -2) {
                    last_prefill_req = 0; // reset on prefill mailbox rebind
                    prefill_done_req.store(0, std::memory_order_release);
                }
                sync_pending.store(false, std::memory_order_release);
                sync_done_gen.fetch_add(1, std::memory_order_release);
                sync_done_gen.notify_one();
                did_work = true;
            }

            if (did_work)
                continue;

            if (active_step_seq.load(std::memory_order_acquire) != 0 ||
                prefill_active.load(std::memory_order_acquire) ||
                now_ns() < hot_until_ns.load(std::memory_order_acquire)) {
                cpu_pause();
                continue;
            }

            // Transition to futex sleep with Dekker seq_cst re-check.
            const uint32_t seen = wake_gen.load(std::memory_order_seq_cst);
            sleeping_count.fetch_add(1, std::memory_order_seq_cst);
            auto has_pending = [](const kernels::ExpertCpuMailbox* mb, uint64_t last) {
                if (mb == nullptr)
                    return false;
                const uint64_t r =
                    std::atomic_ref<uint64_t>(const_cast<uint64_t&>(mb->req)).load(std::memory_order_acquire);
                return r != 0 && r != last;
            };
            const bool has_req = has_pending(mailbox.load(std::memory_order_acquire), last_req) ||
                                 has_pending(prefill_mailbox.load(std::memory_order_acquire), last_prefill_req);
            if (!stop.load(std::memory_order_seq_cst) && !has_req && !sync_pending.load(std::memory_order_seq_cst) &&
                active_step_seq.load(std::memory_order_seq_cst) == 0 &&
                !prefill_active.load(std::memory_order_seq_cst) &&
                now_ns() >= hot_until_ns.load(std::memory_order_seq_cst)) {
                wake_gen.wait(seen, std::memory_order_acquire);
            }
            sleeping_count.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    void helper_loop(int tid) {
        if (size_t(tid) < core_ids.size())
            (void)pin_current_thread(core_ids[size_t(tid)]);
        uint64_t seen_work = 0;

        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t g = work_gen.load(std::memory_order_acquire);
            if (g != seen_work) {
                seen_work = g;
                if (stop.load(std::memory_order_acquire))
                    break;
                execute_phase(tid);
                phase_done.fetch_add(1, std::memory_order_release);
                continue;
            }
            if (active_step_seq.load(std::memory_order_acquire) != 0 ||
                prefill_active.load(std::memory_order_acquire) ||
                now_ns() < hot_until_ns.load(std::memory_order_acquire)) {
                cpu_pause();
                continue;
            }
            const uint32_t seen_wake = wake_gen.load(std::memory_order_seq_cst);
            sleeping_count.fetch_add(1, std::memory_order_seq_cst);
            if (!stop.load(std::memory_order_seq_cst) && work_gen.load(std::memory_order_seq_cst) == seen_work &&
                active_step_seq.load(std::memory_order_seq_cst) == 0 &&
                !prefill_active.load(std::memory_order_seq_cst) &&
                now_ns() >= hot_until_ns.load(std::memory_order_seq_cst)) {
                wake_gen.wait(seen_wake, std::memory_order_acquire);
            }
            sleeping_count.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    void watchdog_loop() {
        std::unique_lock lock(wd_mu);
        while (!stop.load(std::memory_order_acquire)) {
            wd_cv.wait_for(lock, std::chrono::milliseconds(250));
            if (stop.load(std::memory_order_acquire))
                break;
            const uint64_t seq = active_step_seq.load(std::memory_order_acquire);
            if (seq == 0)
                continue;
            const int64_t elapsed = now_ns() - last_progress_ns.load(std::memory_order_acquire);
            if (elapsed > kWatchdogTimeoutNs) {
                const auto* dmb = mailbox.load(std::memory_order_acquire);
                const uint64_t dreq =
                    dmb ? std::atomic_ref<uint64_t>(const_cast<uint64_t&>(dmb->req)).load(std::memory_order_acquire)
                        : 0;
                log_error(
                    "CpuMoePool watchdog: decode step {} stalled for {:.2f} s without layer progress "
                    "(decode req={:#x} layer={} nt={} cpu={}); unblocking GPU doorbells and aborting",
                    seq, double(elapsed) / 1e9, dreq, dreq & 0xFFFFu, dmb ? dmb->n_tokens : -1,
                    dmb ? dmb->cpu_count : -1);
                ring_all_done_dbs(seq);
                fatal("CpuMoePool watchdog timeout on decode step {}", seq);
            }
        }
    }
};

CpuMoePool::CpuMoePool(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CpuMoePool::CpuMoePool(CpuMoePool&&) noexcept = default;
CpuMoePool& CpuMoePool::operator=(CpuMoePool&&) noexcept = default;
CpuMoePool::~CpuMoePool() = default;

Result<CpuMoePool> CpuMoePool::create(const ExpertStore& store, const CpuInfo& cpu, int n_threads, int max_tokens,
                                      std::span<const int> cores) {
    if (max_tokens < 1)
        return make_error("CpuMoePool::create: max_tokens {} must be >= 1", max_tokens);

    int max_top_k = 1;
    int max_expert = 1;
    int64_t max_embd = 0;
    int64_t max_ff = 0;
    for (int l = 0; l < store.layer_end(); ++l) {
        if (!store.has_layer(l))
            continue;
        const ExpertStore::LayerBanks& b = store.host_banks(l);
        if (b.ungated) {
            if (!kernels::cpu_supports(b.up.type))
                return make_error("CpuMoePool::create: unsupported CPU quant type for layer {} up", l);
        } else if (b.gate_up.data != nullptr) {
            if (!kernels::cpu_supports(b.gate_up.type))
                return make_error("CpuMoePool::create: unsupported CPU quant type for layer {} gate_up", l);
        } else {
            if (!kernels::cpu_supports(b.gate.type) || !kernels::cpu_supports(b.up.type))
                return make_error("CpuMoePool::create: unsupported CPU quant type for layer {} gate/up", l);
        }
        if (!kernels::cpu_supports(b.down.type))
            return make_error("CpuMoePool::create: unsupported CPU quant type for layer {} down", l);
        max_top_k = std::max(max_top_k, b.top_k);
        max_expert = std::max(max_expert, int(b.down.n_matrices));
        max_embd = std::max(max_embd, b.down.n_out);
        max_ff = std::max(max_ff, b.down.n_in);
    }

    const int phys = std::max(1, int(cpu.physical_core_cpus.size()));
    const int chosen = !cores.empty() ? (n_threads > 0 ? std::min(n_threads, int(cores.size())) : int(cores.size()))
                                      : (n_threads > 0 ? std::min(n_threads, phys) : std::max(1, phys - 1));

    auto impl = std::make_unique<Impl>();
    impl->store = &store;
    impl->n_threads = chosen;
    impl->max_tokens = max_tokens;
    impl->max_top_k = max_top_k;
    impl->max_embd = max_embd;
    impl->max_ff = max_ff;

    if (!cores.empty()) {
        // The caller owns the partition (e.g. one lane per TP rank); copy the chosen prefix so it may free its set.
        impl->core_ids.assign(cores.begin(), cores.begin() + chosen);
    } else if (!cpu.physical_core_cpus.empty()) {
        // Assign physical cores from the back so core 0 stays free for the engine thread.
        impl->core_ids.reserve(size_t(chosen));
        for (int i = 0; i < chosen; ++i) {
            const size_t idx = cpu.physical_core_cpus.size() - 1 - size_t(i);
            impl->core_ids.push_back(cpu.physical_core_cpus[idx]);
        }
    }

    const size_t max_routes = size_t(max_tokens) * size_t(max_top_k);
    impl->expert_counts.reserve(size_t(max_expert));
    impl->expert_offsets.reserve(size_t(max_expert));
    impl->groups.reserve(size_t(max_expert));
    impl->route_tok.reserve(max_routes);
    impl->route_weight.reserve(max_routes);
    impl->x_ptrs.reserve(max_routes);
    impl->inter_buf.resize(max_routes * size_t(max_ff));
    impl->thread_gate.resize(size_t(chosen));
    impl->thread_up.resize(size_t(chosen));
    impl->thread_down.resize(size_t(chosen));
    impl->thread_g_ptrs.resize(size_t(chosen));
    for (int t = 0; t < chosen; ++t) {
        const size_t i_rows = size_t((max_ff + chosen - 1) / chosen);
        const size_t h_rows = size_t((max_embd + chosen - 1) / chosen + 16);
        impl->thread_gate[size_t(t)].resize(size_t(max_tokens) * i_rows);
        impl->thread_up[size_t(t)].resize(size_t(max_tokens) * i_rows);
        impl->thread_down[size_t(t)].resize(size_t(max_tokens) * h_rows);
        impl->thread_g_ptrs[size_t(t)].resize(size_t(max_tokens));
    }

    impl->workers.reserve(size_t(chosen));
    impl->workers.emplace_back([p = impl.get()] { p->coordinator_loop(); });
    for (int t = 1; t < chosen; ++t)
        impl->workers.emplace_back([p = impl.get(), t] { p->helper_loop(t); });
    impl->watchdog = std::thread([p = impl.get()] { p->watchdog_loop(); });

    log_info("cpu moe pool: {} workers, {}, max {} tokens", chosen, cpu_isa_name(kernels::cpu_quant_isa()), max_tokens);
    return CpuMoePool(std::move(impl));
}

int CpuMoePool::n_threads() const {
    return impl_->n_threads;
}

std::span<const int> CpuMoePool::cores() const {
    return impl_->core_ids;
}

CpuIsa CpuMoePool::isa() const {
    return kernels::cpu_quant_isa();
}

void CpuMoePool::bind_mailbox(kernels::ExpertCpuMailbox* mailbox, std::span<const gpu::Doorbell* const> done_dbs) {
    {
        std::lock_guard lock(impl_->bind_mu);
        impl_->mailbox.store(nullptr, std::memory_order_release);
    }
    // Wait for coordinator_loop to pass a barrier so it cannot touch a previously bound mailbox being destroyed.
    {
        std::lock_guard slock(impl_->sync_mu);
        const uint32_t before = impl_->sync_done_gen.load(std::memory_order_acquire);
        impl_->sync_req = {.layer = -1};
        impl_->sync_pending.store(true, std::memory_order_release);
        impl_->wake_all();
        impl_->sync_done_gen.wait(before, std::memory_order_acquire);
    }
    std::lock_guard lock(impl_->bind_mu);
    impl_->done_dbs.assign(done_dbs.begin(), done_dbs.end());
    impl_->mailbox.store(mailbox, std::memory_order_release);
}

void CpuMoePool::bind_prefill_mailbox(kernels::ExpertCpuMailbox* mailbox) {
    {
        std::lock_guard lock(impl_->bind_mu);
        impl_->prefill_mailbox.store(nullptr, std::memory_order_release);
    }
    {
        std::lock_guard slock(impl_->sync_mu);
        const uint32_t before = impl_->sync_done_gen.load(std::memory_order_acquire);
        impl_->sync_req = {.layer = -2};
        impl_->sync_pending.store(true, std::memory_order_release);
        impl_->wake_all();
        impl_->sync_done_gen.wait(before, std::memory_order_acquire);
    }
    std::lock_guard lock(impl_->bind_mu);
    impl_->prefill_mailbox.store(mailbox, std::memory_order_release);
}

void CpuMoePool::begin_step(uint64_t step_seq) {
    impl_->last_progress_ns.store(now_ns(), std::memory_order_release);
    impl_->active_step_seq.store(step_seq, std::memory_order_seq_cst);
    impl_->wake_all();
}

void CpuMoePool::begin_prefill_step() {
    impl_->prefill_active.store(true, std::memory_order_seq_cst);
    impl_->wake_all();
}

void CpuMoePool::wait_prefill_layer(uint64_t step_seq, int layer) {
    const uint64_t target = (step_seq << 16) | uint64_t(layer & 0xFFFF);
    while (true) {
        const uint64_t cur = impl_->prefill_done_req.load(std::memory_order_acquire);
        if (cur == target || impl_->stop.load(std::memory_order_acquire))
            return;
        impl_->prefill_done_req.wait(cur, std::memory_order_acquire);
    }
}

void CpuMoePool::end_step() {
    impl_->hot_until_ns.store(now_ns() + kHotWindowNs, std::memory_order_release);
    impl_->active_step_seq.store(0, std::memory_order_release);
    impl_->prefill_active.store(false, std::memory_order_release);
}

void CpuMoePool::run_layer_sync(int layer, const float* x, const int32_t* cpu_ids, const float* cpu_weights,
                                int n_tokens, float* out) {
    if (n_tokens <= 0)
        return;
    std::lock_guard lock(impl_->sync_mu);
    const uint32_t before = impl_->sync_done_gen.load(std::memory_order_acquire);
    impl_->sync_req = {
        .layer = layer, .x = x, .cpu_ids = cpu_ids, .cpu_weights = cpu_weights, .n_tokens = n_tokens, .out = out};
    impl_->sync_pending.store(true, std::memory_order_release);
    impl_->wake_all();
    impl_->sync_done_gen.wait(before, std::memory_order_acquire);
}

CpuMoeTiming CpuMoePool::timing() const {
    CpuMoeTiming t;
    t.calls = impl_->timing_calls.load(std::memory_order_relaxed);
    t.routes = impl_->timing_routes.load(std::memory_order_relaxed);
    t.service_ns = impl_->timing_service_ns.load(std::memory_order_relaxed);
    return t;
}

void CpuMoePool::reset_timing() {
    impl_->timing_calls.store(0, std::memory_order_relaxed);
    impl_->timing_routes.store(0, std::memory_order_relaxed);
    impl_->timing_service_ns.store(0, std::memory_order_relaxed);
}

} // namespace am
