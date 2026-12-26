#pragma once

// Expert cache kernels: classify one MoE call's routes against a slot pool, then copy the misses into their slots.
// The tables are runtime data (MoeExecutor); these functions only read and write them on the device, so a call is
// capturable in a CUDA graph. Design from Lowtide's _ensure_experts_split_kernel (moe/offload_kernels.py:773-873) and
// fast_index_copy (kernel/csrc/jit/fast_index_copy.cuh); no code copied.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Cache replacement policy for an expert slot pool.
enum class EvictionPolicy : uint8_t {
    Lru = 0,     // Pure LRU (optimal at high residency >= 65% where the working set fits mostly in VRAM).
    LfuGate = 1, // Decaying-LFU + admission gate + non-evicting overflow slots (low-residency hybrid decode).
};

// One slot pool's tables in device memory. A key names an expert of the pool: pool_layer * n_expert + expert.
struct ExpertCacheTables {
    int32_t* slot_of = nullptr;       // [n_pool_layers * n_expert]: the slot holding a key, or -1
    int32_t* owner = nullptr;         // [max_slots]: the key held by a slot, or -1 when empty
    uint64_t* usage = nullptr;        // [max_slots]: the step (or packed heat|step) of a slot's last use, 0 when empty
    uint64_t* step = nullptr;         // [1]: the number of classify calls on this pool
    const int32_t* n_slots = nullptr; // [1]: live slot count in device memory (>= n_active per call)
    // Optional hybrid-split state (allocated when CPU offload is attached, nullptr otherwise):
    uint64_t* last_seen_step = nullptr;   // [n_pool_layers * n_expert]: last step (or packed heat|step) per expert
    uint32_t* fetch_credit_q16 = nullptr; // [n_pool_layers]: carried Q16 fractional fetch credit across steps
    const int32_t* policy = nullptr;      // [1] in VRAM (EvictionPolicy); nullptr defaults to Lru
};

// Mapped pinned mailbox shared by the GPU classify kernel and CpuMoePool. Fixed address for CUDA graph capture.
struct alignas(64) ExpertCpuMailbox {
    alignas(64) uint64_t step_seq = 0; // written by engine thread before step launch
    alignas(64) uint64_t req = 0; // GPU writes (step_seq << 16) | layer after __threadfence_system() when cpu_count > 0
    int32_t n_tokens = 0;
    int32_t cpu_count = 0;        // distinct CPU-routed misses for the current layer (0 = GPU fast-path)
    int32_t* cpu_ids = nullptr;   // [max_tokens * top_k] mapped pinned: expert id for CPU routes, else -1
    float* cpu_weights = nullptr; // [max_tokens * top_k] mapped pinned: routing weight per route
    float* x_pinned = nullptr;    // [max_tokens * n_embd] mapped pinned: fp32 activations copied when cpu_count > 0
    float* cpu_out = nullptr;     // [max_tokens * n_embd] mapped pinned: fp32 weighted sum written by CPU workers
};

// Optional hybrid GPU+CPU split parameters for expert_cache_classify.
struct ExpertSplitParams {
    const uint32_t* fetch_share_q16 = nullptr; // [1] in VRAM, range [0, 65536]; patchable between graph replays
    ExpertCpuMailbox* mailbox = nullptr;       // mapped pinned mailbox
    uint64_t* done_doorbell_ptr = nullptr; // mapped pinned doorbell for decode (nullptr = host-waited eager prefill)
    const float* x = nullptr;              // [n_tokens, n_embd] device activations
    const float* topk_weights = nullptr;   // [n_tokens * top_k] device routing weights
    int n_tokens = 0;
    int n_embd = 0;
    int layer = 0; // model layer id packed into mailbox->req
    // false (decode): carried Q16 fetch credit, misses ranked by recency (last_seen_step desc).
    // true (routed prefill): rounded share of this call's misses, ranked by route frequency desc (does not touch
    // credit).
    bool rank_by_frequency = false;
    // Optional two-phase decode split outputs (both non-null together when decode splits misses between CPU and
    // PCIe+GPU): hit_slot_ids receives pre-existing GPU hits (-1 for all misses), miss_slot_ids receives newly
    // fetched misses (-1 for hits and CPU routes), while slot_ids receives all GPU routes (hits + fetched misses)
    // for moe_combine. When null, single-phase split writes all GPU routes to slot_ids.
    int32_t* hit_slot_ids = nullptr;
    int32_t* miss_slot_ids = nullptr;
};

// What a classify call leaves for the fetch: experts[i] (a row of the layer's banks) goes into slots[i], i < *count.
struct ExpertFetchList {
    int32_t* slots = nullptr;
    int32_t* experts = nullptr;
    int32_t* count = nullptr;
};

// Usage stamp written to newly fetched slots when demote=true (routed prefill). Empty slots have usage 0;
// normal decode steps stamp >= 2 (*step is initialized to 1), so demoted slots are evicted right after empty slots.
constexpr uint64_t kPrefillUsage = 1;

// Classifies the n_routes route ids of one call to pool layer `pool_layer` (ids < 0 are inactive, others below
// n_expert):
// - increments *step (at least 2) and stamps the slots of hits with it (when demote=true, hits preserve their
//   existing usage while remaining protected from self-eviction during the call);
// - when `split == nullptr`, every miss is fetched in expert order; when `split != nullptr`, carried Q16 credit
//   picks `n_fetch` misses with the highest prior `last_seen_step` to fetch into LRU victim slots and routes the
//   remaining `n_cpu = n_miss - n_fetch` misses to the CPU via `split->mailbox` (or rings `done_doorbell_ptr`
//   directly on the GPU when `n_cpu == 0`);
// - each fetched miss takes the least recently used slot whose stamp is below this call's (ties: the lowest slot),
//   so a call never evicts its own routes; when demote=true, newly fetched miss slots are stamped with kPrefillUsage;
// - writes slot_ids[r], the slot of route r (-1 if inactive or CPU-routed), and the fetch list;
// - adds the call, its distinct active experts and its misses to stats[0], stats[1], stats[2].
// The pool must hold at least n_active distinct experts per classify call (enforced by the floor and caller slicing),
// so every fetched miss finds a victim without evicting a hit of the current call. One block.
void expert_cache_classify(const ExpertCacheTables& tables, int pool_layer, int n_expert, const int32_t* ids,
                           int n_routes, int32_t* slot_ids, const ExpertFetchList& fetch, uint64_t* stats,
                           cudaStream_t stream, bool demote = false, const ExpertSplitParams* split = nullptr);

// One matrix of every expert (gate, up, gate_up or down): expert e at src + e * bytes, slot s at dst + s * bytes.
struct ExpertMatrixCopy {
    const void* src = nullptr; // device-readable: mapped pinned host memory or VRAM
    void* dst = nullptr;
    uint64_t bytes = 0;
};
constexpr int kMaxExpertMatrices = 3;

// Copies each expert on the fetch list into its slot, all n_matrices (<= kMaxExpertMatrices) matrices, with 16-byte
// loads: src, dst and bytes must be 16-byte multiples (checked). The grid of n_blocks is fixed at launch, and the
// blocks loop over however many fetches the classify call wrote.
//
// The fetch list is device-resident and decode steps are captured in CUDA graphs, so host-enqueued cudaMemcpyAsync
// DMA copies (which need host-known per-expert indices) cannot replace this kernel without a host sync or graph
// re-capture. Measured in isolation the kernel already matches cudaMemcpyAsync on the PCIe H2D link; it stays the
// graph-capturable implementation.
void expert_cache_fetch(const ExpertMatrixCopy* matrices, int n_matrices, const ExpertFetchList& fetch, int n_blocks,
                        cudaStream_t stream);

// Maximum experts supported by mask_expert_ids (passed as a bitmask kernel argument with zero H2D DMA).
constexpr int kMaxMaskExperts = 1024;

// Blanks ids[r] to -1 in place wherever 0 <= ids[r] < n_expert and cpu_experts[ids[r]] != 0.
// Packs cpu_experts into a kernel argument so it launches on the compute stream without touching the H2D copy engine.
void mask_expert_ids(int32_t* ids, int64_t n_routes, const uint8_t* cpu_experts, int n_expert, cudaStream_t stream);

} // namespace am::kernels
