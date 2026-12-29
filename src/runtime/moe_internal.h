#pragma once

#include "base/log.h"
#include "gguf/quant.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/expert_cache.h"
#include "kernels/kernels.h"
#include "runtime/cpu_moe.h"
#include "runtime/moe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace am {

namespace moe_detail {

constexpr size_t kAlignBytes = 256;
// Cap MoE call scratch at 16384 tokens (larger 32k chunks split into 2 passes): avoids extra MMQ weight re-reads on
// <=16k chunks while saving ~2.6 GiB of VRAM so 32k solo chunks fit in elastic VRAM on 20 GB GPUs.
constexpr int kMaxMoeCallTokens = 16384;

inline double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

inline size_t checked_mul(size_t a, size_t b, const char* what) {
    size_t r = 0;
    if (__builtin_mul_overflow(a, b, &r))
        fatal("MoeExecutor: {} overflows ({} x {})", what, a, b);
    return r;
}

inline size_t ceil_div(size_t a, size_t b) {
    return a == 0 ? 0 : (a - 1) / b + 1;
}

// Carves 256-byte aligned pieces out of one allocation.
struct Carver {
    size_t total = 0;
    size_t take(size_t bytes) {
        const size_t off = total;
        if (bytes > SIZE_MAX - kAlignBytes || __builtin_add_overflow(off, bytes + kAlignBytes - 1, &total))
            fatal("MoeExecutor: a buffer size overflows ({} + {})", off, bytes);
        total = total / kAlignBytes * kAlignBytes;
        return off;
    }
};

// A matrix kind's shape, which with the others decides the pool an expert layer goes to.
struct MatrixShape {
    bool present = false;
    QuantType type = QuantType::F32;
    int64_t n_in = 0;
    int64_t n_out = 0;
    uint64_t row_bytes = 0;
    uint64_t matrix_bytes = 0;
    bool operator==(const MatrixShape&) const = default;
};

// The zeroed bytes a buffer keeps after its last matrix of this shape (kernels::matmul_tail_bytes).
inline uint64_t tail_bytes(const MatrixShape& s) {
    return s.present ? kernels::matmul_tail_bytes(s.type, s.n_in) : 0;
}

// Bytes of an array of n matrices of shape s, with the tail.
inline size_t matrix_array_bytes(size_t n, const MatrixShape& s) {
    return checked_mul(n, s.matrix_bytes, "a matrix array") + tail_bytes(s);
}

inline MatrixShape shape_of(const kernels::BankView& b) {
    return {b.matrix_bytes > 0, b.type, b.n_in, b.n_out, b.row_bytes, b.matrix_bytes};
}

// The matrices of one slot, in a fixed order: gate, up, gate_up, down. Absent ones have no data.
inline std::array<const kernels::BankView*, 4> matrices(const ExpertStore::LayerBanks& b) {
    return {&b.gate, &b.up, &b.gate_up, &b.down};
}

// Layers with the same expert layout share a pool of slots.
struct PoolPlan {
    std::array<MatrixShape, 4> shapes;
    int n_expert = 0;
    int max_top_k = 1;
    std::vector<int> layers;
    uint64_t slot_bytes = 0;
    std::string layout;
};

// Per-call activation and workspace scratch layout (used for both fixed decode scratch and elastic prefill scratch).
struct CallScratchLayout {
    size_t gate = 0, up = 0, act = 0, routed = 0, ids = 0, hit_ids = 0, miss_ids = 0, x_q8_1 = 0, x_q8_1_bytes = 0,
           ws = 0, ws_bytes = 0, total = 0;
};

struct CallScratch {
    float* gate_buf = nullptr;
    float* up_buf = nullptr; // also serves as the second half of gate_up when fused; gate_buf holds [2 * n_ff]
    float* act_buf = nullptr;
    float* routed_buf = nullptr;
    int32_t* slot_ids = nullptr;
    int32_t* hit_slot_ids = nullptr;
    int32_t* miss_slot_ids = nullptr;
    void* x_q8_1 = nullptr;
    size_t x_q8_1_bytes = 0;
    void* ws = nullptr;
    size_t ws_bytes = 0;
};

// Fixed DeviceBuffer layout: slot tables (sized for max_slots), counters, fetch list, and fixed decode scratch.
// Slot matrix arrays, prefill scratch, and the 2-layer streaming double buffer live in VirtualBuffers.
struct ScratchLayout {
    struct Pool {
        int max_slots = 0;
        size_t slot_of = 0, owner = 0, usage = 0, step = 0, n_slots = 0, policy = 0;
        size_t last_seen_step = 0, fetch_credit_q16 = 0;
        size_t scales = 0; // [layers][4 matrices][n_expert] floats
    };
    std::vector<moe_detail::PoolPlan> plans;
    std::vector<Pool> pools;
    size_t stats = 0;
    size_t fetch_share_q16 = 0;
    size_t routed_fetch_share_q16 = 0;
    size_t tables_end = 0; // everything before this is zeroed at init
    size_t fetch_slots = 0, fetch_experts = 0, fetch_count = 0;
    size_t decode_base = 0;
    CallScratchLayout decode;
    size_t total = 0;
};

std::vector<PoolPlan> plan_pools(const ExpertStore& store);
size_t mul_div(size_t a, size_t b, size_t c);
int pool_floor_slots(const PoolPlan& p);
size_t pool_floor_bytes(const PoolPlan& p);
size_t cache_floor_from_plans(const std::vector<PoolPlan>& plans);
std::string layer_ranges(const std::vector<int>& layers);
Result<std::vector<int>> split_pool_slots(const std::vector<PoolPlan>& plans, size_t cache_bytes,
                                          const std::vector<int>* max_slots_cap = nullptr);
size_t chunks_for_slots(const std::vector<PoolPlan>& plans, const std::vector<int>& slots, size_t chunk_bytes);
CallScratch bind_call_scratch(std::byte* base, const CallScratchLayout& lay);
Result<CallScratchLayout> plan_call_scratch(const ExpertStore& store, const std::vector<PoolPlan>& plans,
                                            const std::vector<int>& max_slots, int max_tokens,
                                            bool alias_routed = true);
std::pair<std::array<size_t, 4>, size_t> plan_stream_layer(const PoolPlan& plan);
size_t max_stream_layer_bytes(const std::vector<PoolPlan>& plans);
Result<ScratchLayout> plan_scratch_layout(const ExpertStore& store, int max_decode_tokens, size_t max_cache_bytes);

} // namespace moe_detail

struct MoeExecutor::Impl {
    struct Pool {
        std::string layout;
        int n_expert = 0;
        int n_layers = 0;
        int max_slots = 0;
        int n_slots = 0;
        uint64_t slot_bytes = 0;
        std::array<std::optional<gpu::VirtualBuffer>, 4> vbufs;
        std::array<kernels::BankView, 4> slots{}; // gate, up, gate_up, down over the VirtualBuffers
        std::array<size_t, 4> stream_offsets{};   // per-matrix byte offset within one streaming layer buffer
        kernels::ExpertCacheTables tables;
        int32_t* n_slots_dev = nullptr;    // device storage for tables.n_slots
        int32_t* policy_dev = nullptr;     // device storage for tables.policy
        kernels::EvictionPolicy policy = kernels::EvictionPolicy::Lru;
        int32_t* stream_slot_of = nullptr; // pinned host snapshot of tables.slot_of for DMA prefill streaming
        int32_t* stream_owner = nullptr;   // pinned host snapshot of tables.owner for free-slot reuse
        uint64_t* stream_usage = nullptr;  // pinned host snapshot of tables.usage to preserve decode hotness
        std::vector<int32_t> stream_free_slots;
        size_t stream_free_cursor = 0;
        std::vector<int32_t> stream_layer_resident;
        bool stream_dirty = false;
    };
    struct Layer {
        int pool = -1;
        int pool_layer = 0;
        int moe_ordinal = -1;    // 0 .. moe_layers.size() - 1
        int next_moe_layer = -1; // next MoE layer in forward order, or -1 for the last MoE layer
        std::array<kernels::ExpertMatrixCopy, kernels::kMaxExpertMatrices> copies{};
        int n_copies = 0;
        // Per-expert output scales in VRAM (gate, up, gate_up, down; nullptr when absent): every block of a matmul
        // reads one, which over PCIe costs more than the block's weights.
        std::array<const float*, 4> scales{};
    };

    const ExpertStore* store = nullptr;
    int device = 0;
    int max_decode_tokens = 0;
    int max_prefill_tokens = 0;
    int mapped_prefill_tokens = 0;
    bool stream_buf_mapped = false;
    int stream_cutoff = MoeExecutor::kDefaultStreamCutoff;
    size_t stream_layer_bytes = 0;
    int fetch_blocks = 0;
    // Declaration order matters: VirtualBuffers (pools, prefill_scratch_vb, stream_vb) must be destroyed before
    // owned_pool, and copy_stream must be synced before unmapping/destroying stream_vb or pools.
    std::optional<gpu::ChunkPool> owned_pool;
    gpu::ChunkPool* chunk_pool = nullptr;
    size_t chunk_bytes = 0;
    std::vector<moe_detail::PoolPlan> plans;
    std::vector<Pool> pools;
    std::vector<Layer> layers; // indexed by model layer
    std::vector<int> moe_layers;
    std::optional<gpu::DeviceBuffer> memory;
    std::optional<gpu::VirtualBuffer> prefill_scratch_vb;
    std::optional<gpu::VirtualBuffer> stream_vb;
    std::optional<gpu::PinnedBuffer> stream_host_buf;
    std::optional<gpu::DeviceBuffer> stream_offsets_dev_buf;
    int64_t* stream_offsets_host = nullptr; // [moe_layers.size() * 4 * stream_max_expert] byte offsets from stage_base
    int64_t* stream_offsets_dev = nullptr;  // device copy of stream_offsets_host
    int stream_max_expert = 0;
    std::vector<int> stream_layer_buf; // buf_idx (0/1) currently populated in stream_offsets_host per moe_ordinal, or -1
    std::vector<uint8_t> stream_layer_uploaded; // 1 once stream_offsets_dev slice is uploaded in current pass
    std::vector<std::pair<int32_t, int32_t>> stream_admitted; // scratch (expert, slot) pairs admitted during load
    bool stream_snapshot_valid = false;
    bool stream_bracketed = false; // true inside begin_prefill/end_prefill or begin_active_span_prefill/end_*
    std::optional<gpu::Stream> copy_stream;
    std::optional<gpu::Stream> fetch_stream; // background stream for hybrid decode async cache promotion
    std::optional<gpu::Event> classify_done;
    std::optional<gpu::Event> fetch_done;
    bool decode_async_bracket = false;
    bool fetch_pending = false;
    int prepared_layer = -1;
    int64_t prepared_n_tokens = 0;
    bool prepared_use_cpu = false;
    bool prepared_two_phase = false;
    bool policy_locked = false;
    std::array<std::optional<gpu::Event>, 2> buf_ready;
    std::array<std::optional<gpu::Event>, 2> buf_done;
    std::optional<gpu::Event> prefill_fence;
    std::optional<gpu::Event> serial_event; // chains MoE calls across the two pipelined chunk streams
    size_t cache_bytes = 0;
    size_t max_cache_bytes = 0;
    uint64_t* stats = nullptr; // [layers.size()][3]
    kernels::ExpertFetchList fetch;
    moe_detail::CallScratch decode_scratch;
    moe_detail::CallScratch prefill_scratch;

    // Active double-buffered streaming state across layers of one forward pass.
    bool force_streamed = false;
    bool force_routed = false;  // the two-chunk prefill pipeline: never use the streaming double buffer
    bool prefill_serial = false; // serialise run() calls across the two pipeline streams
    bool stream_active = false;
    int stream_prefetched_layer = -1;
    int stream_prefetched_buf = 0;
    std::array<bool, 2> buf_done_recorded = {false, false};

    // Active union span streaming state and host cost model for CPU offload selection.
    bool active_span_stream = false;
    int active_span_layer = -1;
    bool active_ready_waited = false;
    int active_cpu_layer = -1;
    bool active_cpu_dispatched = false;
    double span_cpu_us_per_expert = 0.0;
    double span_cpu_us_per_route = 0.0;
    double span_fetch_us_per_expert = 0.0;
    std::vector<std::pair<double, int>> span_cpu_candidates;
    std::vector<uint8_t> span_fetch_mask;

    // Hybrid CPU offload state (optional, attached via attach_cpu_pool).
    CpuMoePool* cpu_pool = nullptr;
    std::optional<gpu::PinnedBuffer> cpu_io_buf;
    kernels::ExpertCpuMailbox* mailbox = nullptr;
    std::optional<gpu::PinnedBuffer> prefill_cpu_io_buf;
    kernels::ExpertCpuMailbox* prefill_mailbox = nullptr;
    int prefill_cpu_tokens = 0;
    std::vector<std::optional<gpu::Doorbell>> done_dbs;
    std::vector<uint64_t> routed_cpu_layer_seq; // per layer: step_seq that last consumed the routed CPU mailbox
    uint32_t* fetch_share_q16 = nullptr;
    uint32_t* routed_fetch_share_q16 = nullptr;
    bool decode_use_cpu = false;
    bool routed_use_cpu = true;
    bool step_cpu_active = false; // true only between begin_decode_step(seq, true) and end_decode_step()
    uint64_t decode_step_seq = 1;

    ~Impl() {
        if (cpu_pool != nullptr) {
            cpu_pool->bind_prefill_mailbox(nullptr);
            cpu_pool->bind_mailbox(nullptr, {});
        }
        if (fetch_stream)
            fetch_stream->sync();
        if (copy_stream)
            copy_stream->sync();
    }


    Status ensure_prefill_mailbox(int n_tokens, cudaStream_t stream);

    std::vector<int> max_slots_vec() const {
        std::vector<int> v;
        v.reserve(pools.size());
        for (const Pool& p : pools)
            v.push_back(p.max_slots);
        return v;
    }

    void update_cache_bytes() {
        size_t sum = 0;
        for (const Pool& p : pools)
            sum += size_t(p.n_slots) * size_t(p.slot_bytes);
        cache_bytes = sum;
    }


    void snapshot_slot_of(cudaStream_t stream);
    void commit_stream_cache(cudaStream_t stream);
    void build_layer_ptrs(int layer_idx, int buf_idx);
    void launch_stream_load(int layer_idx, int buf_idx, const uint8_t* fetch_mask = nullptr);

    void run_streamed(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
                      float* out, cudaStream_t stream, const float* shared_out, const float* shared_gate_logits,
                      int64_t shared_gate_stride, kernels::Q8_1Activations* xq, const moe_detail::CallScratch& sc);
    void run_staged_compute(int layer, int buf_idx, const float* x, const int32_t* topk_ids, const float* topk_weights,
                            int64_t n_tokens, float* out, cudaStream_t stream, const float* shared_out,
                            const float* shared_gate_logits, int64_t shared_gate_stride,
                            kernels::Q8_1Activations* xq, const moe_detail::CallScratch& sc,
                            int64_t cpu_token_offset = 0, bool span_cpu = false);
    void run_active_span_layer(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights,
                               int64_t n_tokens, float* out, cudaStream_t stream, const float* shared_out,
                               const float* shared_gate_logits, int64_t shared_gate_stride,
                               kernels::Q8_1Activations* xq, const moe_detail::CallScratch& sc, int64_t cpu_token_offset);

    static Result<std::unique_ptr<Impl>> create(ExpertStore& store, std::optional<gpu::ChunkPool> owned_pool,
                                                gpu::ChunkPool* chunk_pool, int max_decode_tokens,
                                                size_t max_cache_bytes, size_t initial_cache_bytes,
                                                int max_prefill_tokens, const CpuInfo* upload_cpu = nullptr,
                                                bool populate_vram = true);
};

} // namespace am
