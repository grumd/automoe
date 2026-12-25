#pragma once

#include "base/cpu.h"
#include "base/result.h"
#include "gpu/doorbell.h"
#include "kernels/expert_cache.h"
#include "runtime/moe.h"

#include <cstdint>
#include <memory>
#include <span>

namespace am {

// Lightweight cumulative CPU-side timing of the spin-pool's layer service (measured around compute_layer, so it is
// visible without GPU tracing); used to tune the hybrid decode DMA-vs-CPU miss split.
struct CpuMoeTiming {
    uint64_t calls = 0;
    uint64_t routes = 0;     // active (non-negative) CPU routes computed
    uint64_t service_ns = 0; // wall time inside compute_layer
    double us_per_call() const {
        return calls > 0 ? double(service_ns) * 1e-3 / double(calls) : 0.0;
    }
    double us_per_route() const {
        return routes > 0 ? double(service_ns) * 1e-3 / double(routes) : 0.0;
    }
};

// Pinned physical-core CPU worker pool for hybrid MoE execution (ARCHITECTURE.md sections 2, 5, 9).
// Workers spin during an active step and for a 50 ms hot window after, then sleep on std::atomic::wait until
// woken. Graphed decode uses GPU memop doorbells (`done_dbs`) guarded by a per-layer 10 s watchdog; eager prefill
// uses host-side `wait_prefill_layer()` with no GPU doorbell wait and no step watchdog.
class CpuMoePool {
public:
    // Creates a pool over `store`'s pinned host expert banks. `store` must outlive the pool.
    // `n_threads <= 0` chooses max(1, physical_cores - 1), leaving one physical core for the engine thread.
    // `cores` is the explicit set of physical core ids the pool may pin (copied); with a non-empty set,
    // `n_threads <= 0` uses the whole set and a positive `n_threads` is clamped to the set size. An empty
    // set keeps the default above (workers pinned from the back of the physical cores, core 0 free).
    static Result<CpuMoePool> create(const ExpertStore& store, const CpuInfo& cpu, int n_threads, int max_tokens,
                                     std::span<const int> cores = {});
    CpuMoePool(CpuMoePool&&) noexcept;
    CpuMoePool& operator=(CpuMoePool&&) noexcept;
    ~CpuMoePool();

    int n_threads() const;
    // The physical core ids the workers are pinned to, in worker order (coordinator first); empty when the
    // host reports no physical cores.
    std::span<const int> cores() const;
    CpuIsa isa() const;

    // Binds the mapped-pinned mailbox and per-layer done doorbells for GPU-driven hybrid decode steps.
    // Pass nullptr to unbind before destroying the mailbox or doorbells.
    void bind_mailbox(kernels::ExpertCpuMailbox* mailbox, std::span<const gpu::Doorbell* const> done_dbs);
    // Binds an optional second mapped-pinned mailbox for eager hybrid prefill (host-waited via wait_prefill_layer,
    // never touches `done_dbs`).
    void bind_prefill_mailbox(kernels::ExpertCpuMailbox* mailbox);

    // Wakes sleeping workers (no syscall when already hot) and arms the per-layer 10 s decode watchdog for `step_seq`.
    void begin_step(uint64_t step_seq);
    // Wakes sleeping workers and keeps them hot during an eager prefill step without arming the decode watchdog.
    void begin_prefill_step();
    // Blocks the calling host thread (no busy-spin) until `prefill_mailbox` finishes `(step_seq, layer)` or shutdown.
    void wait_prefill_layer(uint64_t step_seq, int layer);
    // Disarms the decode watchdog and clears active prefill spin once the step completes.
    void end_step();

    // Synchronous CPU execution of one layer's CPU-assigned routes (used by unit tests, routed prefill, and probes).
    // `cpu_ids` [n_tokens * top_k] has expert id or -1; `cpu_weights` [n_tokens * top_k]; `x` [n_tokens, n_embd];
    // writes fp32 weighted sum into `out` [n_tokens, n_embd].
    void run_layer_sync(int layer, const float* x, const int32_t* cpu_ids, const float* cpu_weights, int n_tokens,
                        float* out);
    // Cumulative spin-pool compute timing (mailbox-driven decode/routed calls and run_layer_sync calls).
    CpuMoeTiming timing() const;
    void reset_timing();

private:
    struct Impl;
    explicit CpuMoePool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
