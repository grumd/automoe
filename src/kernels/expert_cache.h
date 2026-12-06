#pragma once

// Expert cache kernels: classify one MoE call's routes against a slot pool, then copy the misses into their slots.
// The tables are runtime data (MoeExecutor); these functions only read and write them on the device, so a call is
// capturable in a CUDA graph. Design from Lowtide's _ensure_experts_split_kernel (moe/offload_kernels.py:773-873) and
// fast_index_copy (kernel/csrc/jit/fast_index_copy.cuh); no code copied.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// One slot pool's tables in device memory. A key names an expert of the pool: pool_layer * n_expert + expert.
struct ExpertCacheTables {
    int32_t* slot_of = nullptr;       // [n_pool_layers * n_expert]: the slot holding a key, or -1
    int32_t* owner = nullptr;         // [max_slots]: the key held by a slot, or -1 when empty
    uint64_t* usage = nullptr;        // [max_slots]: the step of a slot's last use, 0 when never used
    uint64_t* step = nullptr;         // [1]: the number of classify calls on this pool
    const int32_t* n_slots = nullptr; // [1]: live slot count in device memory (>= n_expert)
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
// - each miss, in expert order, takes the least recently used slot whose stamp is below this call's (ties: the lowest
//   slot), so a call never evicts its own routes; the slot's old key becomes absent; when demote=true, newly fetched
//   miss slots are stamped with kPrefillUsage at the end of the call;
// - writes slot_ids[r], the slot of route r (-1 if inactive), and the fetch list;
// - adds the call, its distinct active experts and its misses to stats[0], stats[1], stats[2].
// The pool must hold at least n_expert slots (the cache floor), so every miss finds a victim. One block.
void expert_cache_classify(const ExpertCacheTables& tables, int pool_layer, int n_expert, const int32_t* ids,
                           int n_routes, int32_t* slot_ids, const ExpertFetchList& fetch, uint64_t* stats,
                           cudaStream_t stream, bool demote = false);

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
void expert_cache_fetch(const ExpertMatrixCopy* matrices, int n_matrices, const ExpertFetchList& fetch, int n_blocks,
                        cudaStream_t stream);

// One matrix of every expert for streamed layer load: cached experts copy D2D from cache_slots + slot * bytes,
// uncached experts copy H2D from host_src + e * bytes, both into dst + e * bytes.
struct ExpertStreamMatrix {
    const void* host_src = nullptr;    // mapped pinned host memory
    const void* cache_slots = nullptr; // VRAM expert cache slot array
    void* dst = nullptr;               // VRAM staging buffer [n_expert, bytes]
    uint64_t bytes = 0;                // matrix_bytes (16-byte multiple)
};

// Loads all n_expert experts of pool layer `pool_layer` into the staging buffer `dst`, reading `slot_of` on the GPU:
// cached experts (slot >= 0) copy D2D from `cache_slots`, misses copy H2D from `host_src`. Does not mutate the cache.
void expert_cache_stream_load(const ExpertStreamMatrix* matrices, int n_matrices, const int32_t* slot_of,
                              int pool_layer, int n_expert, int n_blocks, cudaStream_t stream);

} // namespace am::kernels
