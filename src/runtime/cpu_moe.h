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

// Pinned physical-core CPU worker pool for hybrid MoE execution (ARCHITECTURE.md sections 2, 5, 9).
// Workers spin during an active step and for a 50 ms hot window after, then sleep on std::atomic::wait until
// wake_for_step(). A background watchdog rings all bound doorbells and aborts if a GPU step stalls > 10 s.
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
    // Binds an optional second mapped-pinned mailbox for eager hybrid routed prefill (shares `done_dbs`).
    void bind_prefill_mailbox(kernels::ExpertCpuMailbox* mailbox);

    // Wakes sleeping workers (no syscall when already hot) and arms the 10 s watchdog for `step_seq`.
    void begin_step(uint64_t step_seq);
    // Disarms the watchdog once the GPU step completes.
    void end_step();

    // Synchronous CPU execution of one layer's CPU-assigned routes (used by unit tests, routed prefill, and probes).
    // `cpu_ids` [n_tokens * top_k] has expert id or -1; `cpu_weights` [n_tokens * top_k]; `x` [n_tokens, n_embd];
    // writes fp32 weighted sum into `out` [n_tokens, n_embd].
    void run_layer_sync(int layer, const float* x, const int32_t* cpu_ids, const float* cpu_weights, int n_tokens,
                        float* out);

private:
    struct Impl;
    explicit CpuMoePool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
