#pragma once

#include "base/cpu.h"
#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "kernels/activations.h"
#include "kernels/kernels.h"

#include <array>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace am {

class CpuMoePool;

// What a model tells the runtime about one MoE layer's routed experts. The runtime knows MoE FFNs
// (gate, up, down, an activation), never the model around them.
struct MoeLayerDesc {
    int layer = 0;
    int n_expert = 0;
    int top_k = 0;
    // Either gate and up as separate banks, or one fused gate_up bank (GGUF files use both forms).
    // An ungated FFN sets ungated = true and provides up (projection to the hidden width) and down, with gate and
    // gate_up null; up then feeds down through the unary activation unary_act.
    const TensorInfo* gate = nullptr;
    const TensorInfo* up = nullptr;
    const TensorInfo* gate_up = nullptr;
    const TensorInfo* down = nullptr;
    // Optional per-expert F32 output scales (the GGUF .scale): [n_expert], or [1] for all.
    const TensorInfo* gate_scale = nullptr;
    const TensorInfo* up_scale = nullptr;
    const TensorInfo* gate_up_scale = nullptr;
    const TensorInfo* down_scale = nullptr;
    // The activation on the gate half: act(gate) * up feeds down (SwiGLU unless the model says otherwise).
    kernels::GluAct act = kernels::GluAct::Silu;
    // Upstream ggml_swiglu_clamp limit for the routed experts' SwiGLU; 0.0f disables it, and a positive value is
    // only valid on gated Silu layers.
    float glu_clamp = 0.0f;
    bool ungated = false;
    kernels::UnaryAct unary_act = kernels::UnaryAct::ClampedSqrRelu;
};

// Where every routed expert's bytes live: either pinned in host RAM (default when experts don't all stay in VRAM),
// or metadata-only (describe()) for direct GGUF->VRAM upload when 100% of experts stay resident in VRAM.
class ExpertStore {
public:
    // Validates `layers` and records bank layouts without allocating pinned RAM. The GGUF tensors in `layers` must
    // stay mapped until pin() or upload_to_vram() completes.
    static Result<ExpertStore> describe(std::span<const MoeLayerDesc> layers, int tp_rank = 0, int tp_size = 1);
    // Copies every bank of `layers` from the GGUF mmap into one pinned buffer, on one I/O thread per physical
    // core of `cpu`. Fails before allocating when the banks don't fit `ram_budget_bytes` (total RAM minus the
    // --keep-free-ram-mib reserve), capped by MemAvailable. When `tp_size > 1`, slices each expert's
    // intermediate width (gate/up rows, down columns) to `tp_rank`'s shard.
    static Result<ExpertStore> load(std::span<const MoeLayerDesc> layers, const CpuInfo& cpu,
                                    uint64_t ram_budget_bytes, int tp_rank = 0, int tp_size = 1);
    ExpertStore(ExpertStore&&) noexcept;
    ExpertStore& operator=(ExpertStore&&) noexcept;
    ~ExpertStore();

    // Pins and copies a describe()-created store into host RAM. No-op if already pinned.
    Status pin(const CpuInfo& cpu, uint64_t ram_budget_bytes);
    // Streams all expert banks from the mmap'd GGUF directly into per-layer VRAM slot destinations using a small
    // reusable pinned staging buffer (0 persistent host RAM). Each entry is {layer, {gate, up, gate_up, down} dsts}.
    Status upload_to_vram(int device, std::span<const std::pair<int, std::array<void*, 4>>> layer_dsts,
                          const CpuInfo& cpu, cudaStream_t stream) const;

    struct LayerBanks {
        int top_k = 0;
        kernels::GluAct act = kernels::GluAct::Silu; // MoeLayerDesc::act
        float glu_clamp = 0.0f;                      // MoeLayerDesc::glu_clamp
        bool ungated = false;                        // MoeLayerDesc::ungated
        kernels::UnaryAct unary_act = kernels::UnaryAct::ClampedSqrRelu;
        kernels::BankView gate, up, gate_up, down; // views into pinned host memory (data == nullptr if not pinned)
        // Per-expert output scales of gate, up, gate_up, down; empty when absent. In host memory like the banks, and
        // so not in their BankView::scales, which GPU matmuls read.
        std::array<std::vector<float>, 4> scales;
    };
    bool is_pinned() const;
    bool has_layer(int layer) const;
    int layer_end() const;                         // one past the highest layer index (0 when empty)
    const LayerBanks& host_banks(int layer) const; // calls fatal() for a layer that has no banks
    size_t bytes() const;                          // total expert bytes (alignment padding included)
    size_t pinned_bytes() const;                   // pinned host RAM held (0 when VRAM-resident)

private:
    struct Impl;
    explicit ExpertStore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// What the expert cache counted since create(), for logs and benchmarks.
struct MoeCacheStats {
    struct Pool {
        std::string layout; // gate/up/down (or gate_up/down) quant types
        int slots = 0;
        int experts = 0; // the pool's layers x n_expert
    };
    struct Layer {
        int pool = -1;       // -1: not a MoE layer
        uint64_t calls = 0;  // run() calls with tokens
        uint64_t active = 0; // distinct experts routed, summed over calls
        uint64_t misses = 0; // of those, the ones fetched into a slot
    };
    std::vector<Pool> pools;
    std::vector<Layer> layers; // indexed by model layer
    // Cumulative spin-pool service timing of the attached CPU pool (zeros without one).
    uint64_t cpu_calls = 0;
    uint64_t cpu_routes = 0;
    uint64_t cpu_service_ns = 0;
};

// Computes one MoE layer's routed experts, wherever they live:
//   out[t] = sum_j topk_weights[t, j] * down_e(act(gate_e(x[t])) * up_e(x[t])),  e = topk_ids[t, j]
//          + sigmoid(shared_gate_logits[t * shared_gate_stride]) * shared_out[t]  (when shared_out != nullptr)
// Gated layers use act (kernels::GluAct); ungated layers use down_e(unary_act(up_e(x[t]))). Either is the same on
// every path: cache slots, streamed prefill and the CPU pool.
// Experts are computed from a fixed-size VRAM cache (ARCHITECTURE.md section 4). There is one slot pool per
// expert layout; each call classifies its routes on the GPU, fetches the misses from the ExpertStore's pinned banks
// into least recently used slots, then multiplies on the slots. No host sync, so run() is graph-capturable.
// An optional CPU pool takes a share; callers don't change. `store` must outlive the MoeExecutor.
class MoeExecutor {
public:
    // Default token threshold above which prefill switches from routed cache fetch (with demotion) to double-buffered
    // layer streaming (when the streaming double buffer is mapped). CutoffTuner tunes this online.
    static constexpr int kDefaultStreamCutoff = 512;

    // Fixed-size standalone executor (owns a private ChunkPool). Reserves each pool's floor slots and splits extra
    // bytes proportionally by remaining uncached expert bytes, rounded down to whole slots (at most one per expert).
    // Fails when cache_bytes is below the sum of pool floors.
    static Result<MoeExecutor> create(ExpertStore& store, int device, int max_tokens, size_t cache_bytes);
    // Elastic executor backed by `pool`: reserves VA for `max_cache_bytes` and maps `initial_cache_bytes`. Fixed
    // decode scratch covers `max_decode_tokens` (so decode CUDA graphs never move); when `max_prefill_tokens > 0`,
    // reserves elastic VirtualBuffers for prefill scratch and the 2-layer streaming double buffer (initially 0 mapped).
    // `pool` must outlive the MoeExecutor.
    static Result<MoeExecutor> create(ExpertStore& store, gpu::ChunkPool& pool, int max_decode_tokens,
                                      size_t max_cache_bytes, size_t initial_cache_bytes, int max_prefill_tokens = 0,
                                      const CpuInfo* upload_cpu = nullptr, bool populate_vram = true);
    // The smallest cache_bytes that create() or resize() accepts for `store`.
    static size_t cache_floor_bytes(const ExpertStore& store);
    // The fixed DeviceBuffer bytes (tables, counters, decode scratch) for `max_decode_tokens` and `max_cache_bytes`;
    // SIZE_MAX on error.
    static size_t scratch_bytes_for(const ExpertStore& store, int max_decode_tokens, size_t max_cache_bytes);
    // Exact ChunkPool chunks needed for the slot arrays at `target_cache_bytes`; SIZE_MAX if below floor.
    static size_t cache_chunks_for(const ExpertStore& store, size_t target_cache_bytes, size_t chunk_bytes);
    // Exact ChunkPool chunks needed for prefill scratch at `max_tokens` (0 if <= max_decode_tokens) plus the 2-layer
    // streaming double buffer if `need_stream_buf`; SIZE_MAX on error.
    static size_t prefill_chunks_for(const ExpertStore& store, int max_decode_tokens, int max_tokens,
                                     size_t max_cache_bytes, bool need_stream_buf, size_t chunk_bytes);
    MoeExecutor(MoeExecutor&&) noexcept;
    MoeExecutor& operator=(MoeExecutor&&) noexcept;
    ~MoeExecutor();

    int max_tokens() const;
    size_t cache_bytes() const;          // logical VRAM of the currently live slots
    size_t max_cache_bytes() const;      // logical VRAM of the VA-reserved max slots
    size_t mapped_cache_bytes() const;   // physical bytes mapped in the expert cache VirtualBuffers
    size_t mapped_prefill_bytes() const; // physical bytes mapped in the prefill scratch + streaming VirtualBuffers
    size_t scratch_bytes() const;        // fixed VRAM of the slot tables, counters and decode scratch

    // Exact ChunkPool chunks needed if resized to `target_cache_bytes` (clamped to max_slots); SIZE_MAX if below floor.
    size_t chunks_needed_for(size_t target_cache_bytes) const;
    // Exact ChunkPool chunks needed for prefill scratch at `max_tokens` + 2-layer double buffer if `need_stream_buf`.
    size_t prefill_chunks_for(int max_tokens, bool need_stream_buf) const;
    // Grows or shrinks the expert cache between fenced steps on `stream`. Shrinking moves hot experts from retired
    // slots into colder surviving slots, fences `stream`, then unmaps retired chunks. Fails if below floor or if
    // ChunkPool lacks chunks on grow (rolling back on error).
    Status resize(size_t target_cache_bytes, cudaStream_t stream);
    // Maps elastic prefill scratch for `max_tokens` and the 2-layer streaming double buffer if `need_stream_buf`, or
    // (0, false) to release all prefill chunks back to ChunkPool. Caller must fence the compute stream before
    // shrinking.
    Status resize_prefill(int max_tokens, bool need_stream_buf);

    // Optional hybrid GPU+CPU offload. `pool` must outlive the MoeExecutor (or be detached via nullptr
    // before destruction). Allocates the fixed mapped-pinned mailbox and per-layer done doorbells once.
    Status attach_cpu_pool(CpuMoePool* pool);
    // Updates the device-resident decode fetch share (in [0, 1]) between steps without re-capturing CUDA graphs.
    void set_decode_fetch_share(float share, cudaStream_t stream);
    // Updates the device-resident routed-prefill fetch share (in [0, 1]) and whether routed prefill uses CPU.
    void set_routed_fetch_share(float share, cudaStream_t stream);
    void set_routed_use_cpu(bool use_cpu);
    // Token threshold above which prefill switches from routed to double-buffered streaming.
    void set_stream_cutoff(int cutoff);
    int stream_cutoff() const;
    // Forces double-buffered streaming on the next prefill step (e.g. when CutoffTuner probes streamed below cutoff).
    void set_prefill_streamed(bool streamed);
    // Two-chunk prefill pipeline: take the routed path (no streaming double buffer) and serialise MoE calls across the
    // two streams. Set around the pipelined step only.
    void set_prefill_pipeline(bool pipeline);
    // Selects whether decode steps (n_tokens <= max_decode_tokens) enqueue the CPU-split arm or plain arm.
    void set_decode_use_cpu(bool use_cpu);
    // Prepares the CPU mailbox(es) for a decode step (`step_seq` >= 1) and arms the decode watchdog if `use_cpu`.
    void begin_decode_step(uint64_t step_seq, bool use_cpu);
    // Prepares the prefill CPU mailbox for an eager prefill step (`step_seq` >= 1) and wakes workers if `use_cpu`
    // without arming the decode watchdog. Routed-prefill CPU offload activates only while a CPU step bracket is open.
    // Bracket a prefill step before run_on_ranks: wakes CpuMoePool and pre-sizes the prefill CPU mailbox so
    // MoeExecutor::run() never synchronizes a stream mid-collective.
    void begin_prefill_step(uint64_t step_seq, bool use_cpu, int n_tokens = 0, cudaStream_t stream = nullptr);
    // Disarms the CPU pool watchdog / active prefill spin and closes the active CPU-offload step bracket.
    void end_decode_step();

    // Optional forward-pass brackets for double-buffered streamed prefill: begin_prefill fences the copy stream behind
    // `stream` and starts prefetching the first MoE layer while layer 0's attention runs; end_prefill closes the pass.
    // Both are no-ops for decode / on-demand / routed steps.
    void begin_prefill(int64_t n_tokens, cudaStream_t stream);
    void end_prefill(cudaStream_t stream);

    // Active union span prefill: the model computes routing for the whole span layer by layer and passes the per-expert
    // route counts. At begin, the expert-cache residency snapshot is taken; select_active_span_layer picks the
    // CPU-offloaded experts from the active misses (using the host cost model), and launch_active_span_layer fetches
    // only the remaining active missing experts into the stream buffer and marks the buffer ready for that layer's
    // run() calls. ensure_span_cpu_mailbox validates the CPU dispatcher and allocates the prefill mailbox before the
    // fetch is launched; prepare_span_cpu_layer then copies the full-span latent input into the mailbox, dispatches the
    // CPU pool for the CPU routes and blanks them in topk_ids_host so the GPU skips them.
    void set_span_cpu_cost(double cpu_us_per_expert, double cpu_us_per_route, double fetch_us_per_expert);
    // Returns true when the active-union streamed span path is engaged; false leaves the executor on its normal
    // per-call path (no route staging or host sync is needed).
    bool begin_active_span_prefill(int64_t span_tokens, cudaStream_t stream);
    // Selects the CPU experts for one layer from its active missing experts (fills cpu_experts_out and returns the
    // number selected).
    int select_active_span_layer(int layer, const int32_t* route_counts, int n_expert, uint8_t* cpu_experts_out);
    // Validates the CPU dispatcher and ensures the pinned prefill mailbox can hold `n_tokens`; call before
    // launch_active_span_layer so a failed CPU setup can fall back to fetching every active expert.
    Status ensure_span_cpu_mailbox(int layer, int n_tokens, cudaStream_t stream);
    // Launches the copy-stream fetch of this layer's active non-CPU missing experts and records its ready event.
    // Fences the copy stream behind `stream` so a previous layer's run() kernels finish reading buffer 0 first.
    void launch_active_span_layer(int layer, const int32_t* route_counts, int n_expert, const uint8_t* cpu_experts,
                                  cudaStream_t stream);
    // Copies the latent input and dispatches the CPU pool; returns false if no valid CPU layer/mailbox/routes.
    bool prepare_span_cpu_layer(int layer, int n_tokens, const float* latent_in, int32_t* topk_ids_host,
                                const float* topk_weights_host, const uint8_t* cpu_experts, cudaStream_t stream);
    void end_active_span_prefill(cudaStream_t stream);

    // Optional forward-pass brackets for overlapping hybrid decode background cache promotion across layers.
    // CUDA-graph capturable: begin_decode_forward enables cross-layer overlap and end_decode_forward joins
    // the background fetch stream back onto `stream` before graph capture ends.
    void begin_decode_forward(cudaStream_t stream);
    void end_decode_forward(cudaStream_t stream);

    // Optional two-phase decode overlap: when can_prepare_decode() is true, prepare_decode() runs
    // expert_cache_classify and forks miss fetches onto fetch_stream (and rings the CPU doorbell in hybrid mode)
    // ahead of run(). The matching run() skips classify/fetch and joins before matmul (plain mode) or waits on
    // the CPU doorbell before combine (hybrid mode). CUDA-graph capturable.
    bool can_prepare_decode(int layer, int64_t n_tokens) const;
    void prepare_decode(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights,
                        int64_t n_tokens, cudaStream_t stream);

    void run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
             float* out, cudaStream_t stream, const float* shared_out = nullptr,
             const float* shared_gate_logits = nullptr, int64_t shared_gate_stride = 0,
             kernels::Q8_1Activations* xq = nullptr, int64_t cpu_token_offset = 0);

    // Copies the counters back after the work queued on `stream`, and syncs it. Not for the hot path.
    MoeCacheStats stats(cudaStream_t stream) const;

private:
    struct Impl;
    explicit MoeExecutor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
