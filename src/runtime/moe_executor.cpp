#include "base/log.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/expert_cache.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "runtime/cpu_moe.h"
#include "runtime/moe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace am {

namespace {

constexpr size_t kAlignBytes = 256;

double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

size_t checked_mul(size_t a, size_t b, const char* what) {
    size_t r = 0;
    if (__builtin_mul_overflow(a, b, &r))
        fatal("MoeExecutor: {} overflows ({} x {})", what, a, b);
    return r;
}

size_t ceil_div(size_t a, size_t b) {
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

MatrixShape shape_of(const kernels::BankView& b) {
    return {b.data != nullptr, b.type, b.n_in, b.n_out, b.row_bytes, b.matrix_bytes};
}

// The matrices of one slot, in a fixed order: gate, up, gate_up, down. Absent ones have no data.
std::array<const kernels::BankView*, 4> matrices(const ExpertStore::LayerBanks& b) {
    return {&b.gate, &b.up, &b.gate_up, &b.down};
}

// Layers with the same expert layout share a pool of slots (ARCHITECTURE.md section 4).
struct PoolPlan {
    std::array<MatrixShape, 4> shapes;
    int n_expert = 0;
    std::vector<int> layers;
    uint64_t slot_bytes = 0;
    std::string layout;
};

std::vector<PoolPlan> plan_pools(const ExpertStore& store) {
    std::vector<PoolPlan> pools;
    for (int l = 0; l < store.layer_end(); ++l) {
        if (!store.has_layer(l))
            continue;
        const ExpertStore::LayerBanks& b = store.host_banks(l);
        PoolPlan p;
        p.n_expert = int(b.down.n_matrices);
        const auto m = matrices(b);
        for (size_t i = 0; i < m.size(); ++i) {
            p.shapes[i] = shape_of(*m[i]);
            if (m[i]->data == nullptr)
                continue;
            p.slot_bytes += m[i]->matrix_bytes;
            p.layout += std::format("{}{}", p.layout.empty() ? "" : "/", quant_info(m[i]->type)->name);
        }
        auto it = std::find_if(pools.begin(), pools.end(),
                               [&](const PoolPlan& q) { return q.shapes == p.shapes && q.n_expert == p.n_expert; });
        if (it == pools.end())
            it = pools.insert(pools.end(), std::move(p));
        it->layers.push_back(l);
    }
    return pools;
}

// floor(a * b / c) without forming a * b.
size_t mul_div(size_t a, size_t b, size_t c) {
    return checked_mul(a / c, b, "the pool split") + (a % c) * b / c;
}

// The bytes a pool needs for one layer's experts, and the cache_bytes that gives it that much after the split.
size_t pool_floor_bytes(const PoolPlan& p) {
    return checked_mul(size_t(p.n_expert), p.slot_bytes, "the cache floor");
}

size_t cache_floor_from_plans(const std::vector<PoolPlan>& plans) {
    size_t floor = 0;
    for (const PoolPlan& p : plans)
        floor += pool_floor_bytes(p);
    return floor;
}

std::string layer_ranges(const std::vector<int>& layers) {
    std::string s;
    for (size_t i = 0; i < layers.size();) {
        size_t j = i;
        while (j + 1 < layers.size() && layers[j + 1] == layers[j] + 1)
            ++j;
        s += std::format("{}{}", s.empty() ? "" : ",",
                         i == j ? std::format("{}", layers[i]) : std::format("{}-{}", layers[i], layers[j]));
        i = j + 1;
    }
    return s;
}

// Reserves each pool's 1-layer floor (n_expert slots), then splits any remaining budget proportionally
// by each pool's remaining uncached layers, rounded down to whole slots and clamped to [n_expert, cap].
Result<std::vector<int>> split_pool_slots(const std::vector<PoolPlan>& plans, size_t cache_bytes,
                                          const std::vector<int>* max_slots_cap = nullptr) {
    const size_t floor_total = cache_floor_from_plans(plans);
    if (cache_bytes < floor_total) {
        return make_error("MoeExecutor: an expert cache of {} B is below the floor ({} B across {} pools)", cache_bytes,
                          floor_total, plans.size());
    }
    size_t rem_layers = 0;
    for (const PoolPlan& p : plans)
        rem_layers += p.layers.size() > 1 ? (p.layers.size() - 1) : 0;
    const size_t extra_bytes = cache_bytes - floor_total;

    std::vector<int> out;
    out.reserve(plans.size());
    for (size_t pi = 0; pi < plans.size(); ++pi) {
        const PoolPlan& plan = plans[pi];
        const size_t experts = checked_mul(plan.layers.size(), size_t(plan.n_expert), "the pool's expert count");
        if (experts > size_t(std::numeric_limits<int32_t>::max()))
            return make_error("MoeExecutor: pool {} has {} experts, more than int32 keys hold", plan.layout, experts);
        const size_t cap = max_slots_cap ? std::min(size_t((*max_slots_cap)[pi]), experts) : experts;
        const size_t pool_rem = plan.layers.size() > 1 ? (plan.layers.size() - 1) : 0;
        const size_t extra_slots =
            (rem_layers > 0 && pool_rem > 0) ? (mul_div(extra_bytes, pool_rem, rem_layers) / plan.slot_bytes) : 0;
        const size_t slots = std::min(size_t(plan.n_expert) + extra_slots, cap);
        out.push_back(int(slots));
    }
    return out;
}

size_t chunks_for_slots(const std::vector<PoolPlan>& plans, const std::vector<int>& slots, size_t chunk_bytes) {
    size_t total = 0;
    for (size_t pi = 0; pi < plans.size(); ++pi) {
        for (const MatrixShape& sh : plans[pi].shapes) {
            if (!sh.present)
                continue;
            const size_t bytes = checked_mul(size_t(slots[pi]), sh.matrix_bytes, "a slot array");
            total += ceil_div(bytes, chunk_bytes);
        }
    }
    return total;
}

// Per-call activation and workspace scratch layout (used for both fixed decode scratch and elastic prefill scratch).
struct CallScratchLayout {
    size_t gate = 0, up = 0, act = 0, routed = 0, ids = 0, ws = 0, ws_bytes = 0, total = 0;
};

struct CallScratch {
    float* gate_buf = nullptr;
    float* up_buf = nullptr; // also serves as the second half of gate_up when fused; gate_buf holds [2 * n_ff]
    float* act_buf = nullptr;
    float* routed_buf = nullptr;
    int32_t* slot_ids = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
};

CallScratch bind_call_scratch(std::byte* base, const CallScratchLayout& lay) {
    return {
        .gate_buf = reinterpret_cast<float*>(base + lay.gate),
        .up_buf = reinterpret_cast<float*>(base + lay.up),
        .act_buf = reinterpret_cast<float*>(base + lay.act),
        .routed_buf = reinterpret_cast<float*>(base + lay.routed),
        .slot_ids = reinterpret_cast<int32_t*>(base + lay.ids),
        .ws = base + lay.ws,
        .ws_bytes = lay.ws_bytes,
    };
}

Result<CallScratchLayout> plan_call_scratch(const ExpertStore& store, const std::vector<PoolPlan>& plans,
                                            const std::vector<int>& max_slots, int max_tokens) {
    if (max_tokens <= 0)
        return make_error("MoeExecutor: max_tokens ({}) must be positive", max_tokens);
    size_t max_half_gu_bytes = 0;
    size_t max_routed_bytes = 0;
    size_t max_routes = 0;
    size_t ws_bytes = 0;
    for (size_t pi = 0; pi < plans.size(); ++pi) {
        const PoolPlan& plan = plans[pi];
        const int n_slots = max_slots[pi];
        for (int l : plan.layers) {
            const ExpertStore::LayerBanks& b = store.host_banks(l);
            const size_t n_rows = checked_mul(size_t(max_tokens), size_t(b.top_k), "the route count");
            const size_t n_ff = size_t(b.down.n_in);
            max_half_gu_bytes = std::max(max_half_gu_bytes, checked_mul(n_rows, n_ff * sizeof(float), "gate_buf"));
            max_routed_bytes =
                std::max(max_routed_bytes, checked_mul(n_rows, size_t(b.down.n_out) * sizeof(float), "routed_buf"));
            max_routes = std::max(max_routes, n_rows);
            for (const kernels::BankView* v : {&b.gate, &b.up, &b.gate_up}) {
                if (v->data != nullptr)
                    ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(
                                                      v->type, v->n_in, n_slots, plan.n_expert, max_tokens, b.top_k));
            }
            ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(b.down.type, b.down.n_in, n_slots,
                                                                              plan.n_expert, int64_t(n_rows), 1));
        }
    }
    if (max_routes > size_t(std::numeric_limits<int32_t>::max()))
        return make_error("MoeExecutor: {} routes per call exceed int32", max_routes);

    CallScratchLayout lay;
    Carver carve;
    // gate_buf and up_buf are contiguous: fused gate_up writes [n_rows, 2 * n_ff] starting at gate_buf.
    lay.gate = carve.take(max_half_gu_bytes);
    lay.up = carve.take(max_half_gu_bytes);
    lay.act = carve.take(max_half_gu_bytes);
    lay.routed = carve.take(max_routed_bytes);
    lay.ids = carve.take(max_routes * sizeof(int32_t));
    lay.ws_bytes = std::max(ws_bytes, kAlignBytes);
    lay.ws = carve.take(lay.ws_bytes);
    lay.total = carve.total;
    return lay;
}

// Per-matrix offsets and total bytes for one full layer in the streaming double buffer.
std::pair<std::array<size_t, 4>, size_t> plan_stream_layer(const PoolPlan& plan) {
    Carver carve;
    std::array<size_t, 4> offsets{};
    for (size_t i = 0; i < plan.shapes.size(); ++i) {
        if (!plan.shapes[i].present)
            continue;
        offsets[i] = carve.take(checked_mul(size_t(plan.n_expert), plan.shapes[i].matrix_bytes, "a stream buffer"));
    }
    return {offsets, carve.total};
}

size_t max_stream_layer_bytes(const std::vector<PoolPlan>& plans) {
    size_t best = 0;
    for (const PoolPlan& p : plans)
        best = std::max(best, plan_stream_layer(p).second);
    return best;
}

// Fixed DeviceBuffer layout: slot tables (sized for max_slots), counters, fetch list, and fixed decode scratch.
// Slot matrix arrays, prefill scratch, and the 2-layer streaming double buffer live in VirtualBuffers.
struct ScratchLayout {
    struct Pool {
        int max_slots = 0;
        size_t slot_of = 0, owner = 0, usage = 0, step = 0, n_slots = 0;
        size_t last_seen_step = 0, fetch_credit_q16 = 0;
    };
    std::vector<PoolPlan> plans;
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

Result<ScratchLayout> plan_scratch_layout(const ExpertStore& store, int max_decode_tokens, size_t max_cache_bytes) {
    if (max_decode_tokens <= 0)
        return make_error("MoeExecutor::create: max_tokens ({}) must be positive", max_decode_tokens);
    ScratchLayout lay;
    lay.plans = plan_pools(store);
    if (lay.plans.empty())
        return make_error("MoeExecutor::create: ExpertStore has no layers");
    AM_TRY(const std::vector<int> max_slots, split_pool_slots(lay.plans, max_cache_bytes));
    AM_TRY(lay.decode, plan_call_scratch(store, lay.plans, max_slots, max_decode_tokens));

    Carver carve;
    size_t max_expert = 0;
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        ScratchLayout::Pool& pool = lay.pools.emplace_back();
        pool.max_slots = max_slots[pi];
        max_expert = std::max(max_expert, size_t(lay.plans[pi].n_expert));
        const size_t keys = lay.plans[pi].layers.size() * size_t(lay.plans[pi].n_expert);
        pool.slot_of = carve.take(keys * sizeof(int32_t));
        pool.owner = carve.take(size_t(pool.max_slots) * sizeof(int32_t));
        pool.usage = carve.take(size_t(pool.max_slots) * sizeof(uint64_t));
        pool.step = carve.take(sizeof(uint64_t));
        pool.n_slots = carve.take(sizeof(int32_t));
        pool.last_seen_step = carve.take(keys * sizeof(uint64_t));
        pool.fetch_credit_q16 = carve.take(lay.plans[pi].layers.size() * sizeof(uint32_t));
    }
    lay.stats = carve.take(checked_mul(size_t(store.layer_end()), 3 * sizeof(uint64_t), "the counters"));
    lay.fetch_share_q16 = carve.take(sizeof(uint32_t));
    lay.routed_fetch_share_q16 = carve.take(sizeof(uint32_t));
    lay.tables_end = carve.total;

    // Fetch list holds up to n_expert entries (covers both decode and routed prefill).
    lay.fetch_slots = carve.take(max_expert * sizeof(int32_t));
    lay.fetch_experts = carve.take(max_expert * sizeof(int32_t));
    lay.fetch_count = carve.take(sizeof(int32_t));
    lay.decode_base = carve.take(lay.decode.total);
    lay.total = carve.total;
    return lay;
}

} // namespace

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
        int32_t* n_slots_dev = nullptr; // device storage for tables.n_slots
    };
    struct Layer {
        int pool = -1;
        int pool_layer = 0;
        int next_moe_layer = -1; // next MoE layer in forward order, or -1 for the last MoE layer
        std::array<kernels::ExpertMatrixCopy, kernels::kMaxExpertMatrices> copies{};
        int n_copies = 0;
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
    std::vector<PoolPlan> plans;
    std::vector<Pool> pools;
    std::vector<Layer> layers; // indexed by model layer
    std::vector<int> moe_layers;
    std::optional<gpu::DeviceBuffer> memory;
    std::optional<gpu::VirtualBuffer> prefill_scratch_vb;
    std::optional<gpu::VirtualBuffer> stream_vb;
    std::optional<gpu::Stream> copy_stream;
    std::array<std::optional<gpu::Event>, 2> buf_ready;
    std::array<std::optional<gpu::Event>, 2> buf_done;
    std::optional<gpu::Event> prefill_fence;
    std::optional<gpu::Event> serial_event; // chains MoE calls across the two pipelined chunk streams
    size_t cache_bytes = 0;
    size_t max_cache_bytes = 0;
    uint64_t* stats = nullptr; // [layers.size()][3]
    kernels::ExpertFetchList fetch;
    CallScratch decode_scratch;
    CallScratch prefill_scratch;

    // Active double-buffered streaming state across layers of one forward pass.
    bool force_streamed = false;
    bool force_routed = false;  // the two-chunk prefill pipeline: never use the streaming double buffer
    bool prefill_serial = false; // serialise run() calls across the two pipeline streams
    bool stream_active = false;
    int stream_prefetched_layer = -1;
    int stream_prefetched_buf = 0;
    std::array<bool, 2> buf_done_recorded = {false, false};

    // Hybrid CPU offload state (optional, attached via attach_cpu_pool).
    CpuMoePool* cpu_pool = nullptr;
    std::optional<gpu::PinnedBuffer> cpu_io_buf;
    kernels::ExpertCpuMailbox* mailbox = nullptr;
    std::optional<gpu::PinnedBuffer> prefill_cpu_io_buf;
    kernels::ExpertCpuMailbox* prefill_mailbox = nullptr;
    int prefill_cpu_tokens = 0;
    std::vector<std::optional<gpu::Doorbell>> done_dbs;
    uint32_t* fetch_share_q16 = nullptr;
    uint32_t* routed_fetch_share_q16 = nullptr;
    bool decode_use_cpu = false;
    bool routed_use_cpu = true;
    uint64_t decode_step_seq = 1;

    ~Impl() {
        if (cpu_pool != nullptr) {
            cpu_pool->bind_prefill_mailbox(nullptr);
            cpu_pool->bind_mailbox(nullptr, {});
        }
        if (copy_stream)
            copy_stream->sync();
    }

    Status ensure_prefill_mailbox(int n_tokens, cudaStream_t stream) {
        if (n_tokens <= prefill_cpu_tokens && prefill_mailbox != nullptr)
            return {};
        if (prefill_cpu_io_buf.has_value())
            gpu::sync_stream(stream);
        int max_top_k = 1;
        int64_t max_embd = 0;
        for (int l : moe_layers) {
            const ExpertStore::LayerBanks& b = store->host_banks(l);
            max_top_k = std::max(max_top_k, b.top_k);
            max_embd = std::max(max_embd, b.down.n_out);
        }
        const int cap = std::max(n_tokens, prefill_cpu_tokens);
        const size_t max_routes = size_t(cap) * size_t(max_top_k);
        const size_t max_act = size_t(cap) * size_t(max_embd);

        Carver c;
        const size_t mb_off = c.take(sizeof(kernels::ExpertCpuMailbox));
        const size_t ids_off = c.take(max_routes * sizeof(int32_t));
        const size_t w_off = c.take(max_routes * sizeof(float));
        const size_t x_off = c.take(max_act * sizeof(float));
        const size_t out_off = c.take(max_act * sizeof(float));

        AM_TRY(auto buf, gpu::PinnedBuffer::create(c.total));
        std::memset(buf.host(), 0, c.total);
        auto* base = static_cast<std::byte*>(buf.host());
        auto* mb = new (base + mb_off) kernels::ExpertCpuMailbox{};
        mb->cpu_ids = reinterpret_cast<int32_t*>(base + ids_off);
        mb->cpu_weights = reinterpret_cast<float*>(base + w_off);
        mb->x_pinned = reinterpret_cast<float*>(base + x_off);
        mb->cpu_out = reinterpret_cast<float*>(base + out_off);
        mb->step_seq = decode_step_seq;

        if (cpu_pool != nullptr)
            cpu_pool->bind_prefill_mailbox(nullptr);
        prefill_cpu_io_buf.emplace(std::move(buf));
        prefill_mailbox = mb;
        prefill_cpu_tokens = cap;
        if (cpu_pool != nullptr)
            cpu_pool->bind_prefill_mailbox(prefill_mailbox);
        return {};
    }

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

    void launch_stream_load(int layer_idx, int buf_idx) {
        const Layer& l = layers[size_t(layer_idx)];
        const Pool& pool = pools[size_t(l.pool)];
        const auto lm = matrices(store->host_banks(layer_idx));
        auto* buf_base = static_cast<std::byte*>(stream_vb->data()) + size_t(buf_idx) * stream_layer_bytes;
        std::array<kernels::ExpertStreamMatrix, kernels::kMaxExpertMatrices> sm{};
        int n_mat = 0;
        for (size_t i = 0; i < lm.size(); ++i) {
            if (lm[i]->data == nullptr)
                continue;
            sm[size_t(n_mat++)] = {.host_src = lm[i]->data,
                                   .cache_slots = pool.slots[i].data,
                                   .dst = buf_base + pool.stream_offsets[i],
                                   .bytes = lm[i]->matrix_bytes};
        }
        kernels::expert_cache_stream_load(sm.data(), n_mat, pool.tables.slot_of, l.pool_layer, pool.n_expert,
                                          fetch_blocks, copy_stream->get());
    }

    static Result<std::unique_ptr<Impl>> create(ExpertStore& store, std::optional<gpu::ChunkPool> owned_pool,
                                                gpu::ChunkPool* chunk_pool, int max_decode_tokens,
                                                size_t max_cache_bytes, size_t initial_cache_bytes,
                                                int max_prefill_tokens);
};

Result<std::unique_ptr<MoeExecutor::Impl>> MoeExecutor::Impl::create(ExpertStore& store,
                                                                     std::optional<gpu::ChunkPool> owned_pool,
                                                                     gpu::ChunkPool* chunk_pool, int max_decode_tokens,
                                                                     size_t max_cache_bytes, size_t initial_cache_bytes,
                                                                     int max_prefill_tokens) {
    if (max_prefill_tokens < 0)
        return make_error("MoeExecutor::create: max_prefill_tokens ({}) must be non-negative", max_prefill_tokens);
    const int device = owned_pool ? owned_pool->device() : chunk_pool->device();
    AM_TRY(const ScratchLayout lay, plan_scratch_layout(store, max_decode_tokens, max_cache_bytes));
    std::vector<int> max_slots;
    max_slots.reserve(lay.pools.size());
    for (const ScratchLayout::Pool& p : lay.pools)
        max_slots.push_back(p.max_slots);
    AM_TRY(const std::vector<int> init_slots, split_pool_slots(lay.plans, initial_cache_bytes, &max_slots));

    size_t prefill_scratch_va_bytes = 0;
    if (max_prefill_tokens > max_decode_tokens) {
        AM_TRY(const CallScratchLayout p_lay, plan_call_scratch(store, lay.plans, max_slots, max_prefill_tokens));
        prefill_scratch_va_bytes = p_lay.total;
    }
    const size_t stream_layer = max_stream_layer_bytes(lay.plans);

    gpu::set_device(device);
    auto impl = std::make_unique<Impl>();
    impl->store = &store;
    impl->device = device;
    impl->max_decode_tokens = max_decode_tokens;
    impl->max_prefill_tokens = max_prefill_tokens;
    impl->stream_layer_bytes = stream_layer;
    impl->owned_pool = std::move(owned_pool);
    impl->chunk_pool = impl->owned_pool ? &*impl->owned_pool : chunk_pool;
    impl->chunk_bytes = impl->chunk_pool->chunk_bytes();
    impl->plans = lay.plans;
    impl->layers.resize(size_t(store.layer_end()));

    // Verify chunk availability before mapping any VirtualBuffer.
    const size_t needed_chunks = chunks_for_slots(lay.plans, init_slots, impl->chunk_bytes);
    if (needed_chunks > impl->chunk_pool->free_chunks())
        return make_error("MoeExecutor::create: initial cache needs {} chunks ({:.2f} GiB), pool has {} free",
                          needed_chunks, gib(needed_chunks * impl->chunk_bytes), impl->chunk_pool->free_chunks());

    AM_TRY(gpu::DeviceBuffer mem, gpu::DeviceBuffer::create(device, lay.total));
    auto* base = static_cast<std::byte*>(mem.data());

    AM_TRY(const gpu::Stream init, gpu::Stream::create(device));
    gpu::memset_async(base, 0, lay.tables_end, init);

    impl->pools.reserve(lay.plans.size());
    size_t max_bytes_sum = 0;
    const uint64_t init_step = kernels::kPrefillUsage;
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const PoolPlan& plan = lay.plans[pi];
        const ScratchLayout::Pool& off = lay.pools[pi];
        MoeExecutor::Impl::Pool& pool = impl->pools.emplace_back();
        pool.layout = plan.layout;
        pool.n_expert = plan.n_expert;
        pool.n_layers = int(plan.layers.size());
        pool.max_slots = off.max_slots;
        pool.n_slots = init_slots[pi];
        pool.slot_bytes = plan.slot_bytes;
        pool.stream_offsets = plan_stream_layer(plan).first;
        max_bytes_sum += size_t(pool.max_slots) * size_t(pool.slot_bytes);

        const auto m = matrices(store.host_banks(plan.layers[0]));
        std::array<void*, 4> slot_data{};
        for (size_t i = 0; i < m.size(); ++i) {
            if (m[i]->data == nullptr)
                continue;
            const size_t max_mat_bytes = checked_mul(size_t(pool.max_slots), m[i]->matrix_bytes, "a slot array");
            const size_t init_mat_bytes = checked_mul(size_t(pool.n_slots), m[i]->matrix_bytes, "a slot array");
            AM_TRY(auto vb, gpu::VirtualBuffer::reserve(*impl->chunk_pool, max_mat_bytes, {device}));
            AM_CHECK(vb.resize(init_mat_bytes));
            slot_data[i] = vb.data();
            pool.vbufs[i].emplace(std::move(vb));
            pool.slots[i] = *m[i];
            pool.slots[i].data = slot_data[i];
            pool.slots[i].n_matrices = pool.max_slots;
        }

        const size_t keys = size_t(pool.n_layers) * size_t(pool.n_expert);
        pool.n_slots_dev = reinterpret_cast<int32_t*>(base + off.n_slots);
        pool.tables = {reinterpret_cast<int32_t*>(base + off.slot_of),
                       reinterpret_cast<int32_t*>(base + off.owner),
                       reinterpret_cast<uint64_t*>(base + off.usage),
                       reinterpret_cast<uint64_t*>(base + off.step),
                       pool.n_slots_dev,
                       reinterpret_cast<uint64_t*>(base + off.last_seen_step),
                       reinterpret_cast<uint32_t*>(base + off.fetch_credit_q16)};
        gpu::memset_async(pool.tables.slot_of, 0xff, keys * sizeof(int32_t), init);
        gpu::memset_async(pool.tables.owner, 0xff, size_t(pool.max_slots) * sizeof(int32_t), init);
        // Initialize *step = kPrefillUsage (1) so decode steps stamp >= 2, above demoted prefill fetches.
        gpu::copy_async(pool.tables.step, &init_step, sizeof(uint64_t), init);
        static_assert(sizeof(pool.n_slots) == sizeof(int32_t));
        gpu::copy_async(pool.n_slots_dev, &pool.n_slots, sizeof(int32_t), init);

        for (size_t k = 0; k < plan.layers.size(); ++k) {
            MoeExecutor::Impl::Layer& layer = impl->layers[size_t(plan.layers[k])];
            layer.pool = int(pi);
            layer.pool_layer = int(k);
            const auto lm = matrices(store.host_banks(plan.layers[k]));
            for (size_t i = 0; i < lm.size(); ++i) {
                if (lm[i]->data != nullptr)
                    layer.copies[size_t(layer.n_copies++)] = {lm[i]->data, slot_data[i], lm[i]->matrix_bytes};
            }
        }
    }
    init.sync();

    // Ordered list of MoE layers and per-layer next pointer for N+1 streamed prefetch.
    for (int l = 0; l < store.layer_end(); ++l) {
        if (store.has_layer(l))
            impl->moe_layers.push_back(l);
    }
    for (size_t i = 0; i + 1 < impl->moe_layers.size(); ++i)
        impl->layers[size_t(impl->moe_layers[i])].next_moe_layer = impl->moe_layers[i + 1];

    // Reserve elastic VirtualBuffers for prefill scratch and the 2-layer streaming double buffer (0 mapped initially).
    if (prefill_scratch_va_bytes > 0) {
        AM_TRY(auto vb, gpu::VirtualBuffer::reserve(*impl->chunk_pool, prefill_scratch_va_bytes, {device}));
        impl->prefill_scratch_vb.emplace(std::move(vb));
    }
    if (max_prefill_tokens > 0 && stream_layer > 0) {
        const size_t double_bytes = checked_mul(size_t(2), stream_layer, "the streaming double buffer");
        AM_TRY(auto vb, gpu::VirtualBuffer::reserve(*impl->chunk_pool, double_bytes, {device}));
        impl->stream_vb.emplace(std::move(vb));
        AM_TRY(auto cs, gpu::Stream::create(device));
        impl->copy_stream.emplace(std::move(cs));
        for (int b = 0; b < 2; ++b) {
            AM_TRY(auto r, gpu::Event::create(device, /*timing=*/false));
            AM_TRY(auto d, gpu::Event::create(device, /*timing=*/false));
            impl->buf_ready[size_t(b)].emplace(std::move(r));
            impl->buf_done[size_t(b)].emplace(std::move(d));
        }
        AM_TRY(auto f, gpu::Event::create(device, /*timing=*/false));
        impl->prefill_fence.emplace(std::move(f));
        AM_TRY(auto se, gpu::Event::create(device, /*timing=*/false));
        impl->serial_event.emplace(std::move(se));
    }

    impl->max_cache_bytes = max_bytes_sum;
    impl->update_cache_bytes();
    impl->stats = reinterpret_cast<uint64_t*>(base + lay.stats);
    impl->fetch_share_q16 = reinterpret_cast<uint32_t*>(base + lay.fetch_share_q16);
    impl->routed_fetch_share_q16 = reinterpret_cast<uint32_t*>(base + lay.routed_fetch_share_q16);
    {
        const uint32_t default_q16 = 16384u; // 0.25 default decode fetch share
        const uint32_t routed_q16 = 22938u;  // 0.35 default routed prefill fetch share (Lowtide docs/cli.md:124)
        gpu::copy_async(impl->fetch_share_q16, &default_q16, sizeof(default_q16), init);
        gpu::copy_async(impl->routed_fetch_share_q16, &routed_q16, sizeof(routed_q16), init);
        init.sync();
    }
    impl->fetch = {reinterpret_cast<int32_t*>(base + lay.fetch_slots),
                   reinterpret_cast<int32_t*>(base + lay.fetch_experts),
                   reinterpret_cast<int32_t*>(base + lay.fetch_count)};
    impl->decode_scratch = bind_call_scratch(base + lay.decode_base, lay.decode);
    impl->memory.emplace(std::move(mem));

    // A lone miss needs many blocks in flight to approach the link rate (>= 34 blocks of 256 threads on
    // PCIe 4.0 x8), so every SM gets one; the blocks share whatever the call misses.
    impl->fetch_blocks = gpu::current_device_info().sm_count;

    log_info("expert cache: {} B ({:.2f} GiB) requested, {} B ({:.2f} GiB) in {} pools ({:.2f} GiB mapped), split by "
             "layer count; floor {} B ({:.2f} GiB); fixed tables and decode scratch {:.0f} MiB",
             initial_cache_bytes, gib(initial_cache_bytes), impl->cache_bytes, gib(impl->cache_bytes), lay.plans.size(),
             gib(needed_chunks * impl->chunk_bytes), cache_floor_from_plans(lay.plans),
             gib(cache_floor_from_plans(lay.plans)), double(lay.total) / double(1 << 20));
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const MoeExecutor::Impl::Pool& pool = impl->pools[pi];
        const size_t experts = size_t(pool.n_layers) * size_t(pool.n_expert);
        log_info("expert cache: pool {}: layers {}, {} slots (max {}) x {} B = {:.2f} GiB, {:.1f}% of its {} experts",
                 pool.layout, layer_ranges(lay.plans[pi].layers), pool.n_slots, pool.max_slots,
                 lay.plans[pi].slot_bytes, gib(uint64_t(pool.n_slots) * lay.plans[pi].slot_bytes),
                 100.0 * double(pool.n_slots) / double(experts), experts);
    }
    log_info("expert cache: misses are fetched by {} blocks of 256 threads, one per SM (from the device); "
             "streamed prefill cutoff {} tokens (2-layer double buffer {:.0f} MiB elastic)",
             impl->fetch_blocks, impl->stream_cutoff, double(2 * stream_layer) / double(1 << 20));
    return impl;
}

size_t MoeExecutor::cache_floor_bytes(const ExpertStore& store) {
    return cache_floor_from_plans(plan_pools(store));
}

size_t MoeExecutor::scratch_bytes_for(const ExpertStore& store, int max_decode_tokens, size_t max_cache_bytes) {
    const Result<ScratchLayout> lay = plan_scratch_layout(store, max_decode_tokens, max_cache_bytes);
    return lay ? lay.value().total : SIZE_MAX;
}

size_t MoeExecutor::cache_chunks_for(const ExpertStore& store, size_t target_cache_bytes, size_t chunk_bytes) {
    if (chunk_bytes == 0)
        return SIZE_MAX;
    const std::vector<PoolPlan> plans = plan_pools(store);
    if (plans.empty())
        return SIZE_MAX;
    const Result<std::vector<int>> slots = split_pool_slots(plans, target_cache_bytes);
    if (!slots)
        return SIZE_MAX;
    return chunks_for_slots(plans, slots.value(), chunk_bytes);
}

size_t MoeExecutor::prefill_chunks_for(const ExpertStore& store, int max_decode_tokens, int max_tokens,
                                       size_t max_cache_bytes, bool need_stream_buf, size_t chunk_bytes) {
    if (chunk_bytes == 0 || max_tokens < 0)
        return SIZE_MAX;
    if (max_tokens == 0 && !need_stream_buf)
        return 0;
    const std::vector<PoolPlan> plans = plan_pools(store);
    if (plans.empty())
        return SIZE_MAX;
    const Result<std::vector<int>> max_slots = split_pool_slots(plans, max_cache_bytes);
    if (!max_slots)
        return SIZE_MAX;
    size_t chunks = 0;
    if (max_tokens > max_decode_tokens) {
        const Result<CallScratchLayout> lay = plan_call_scratch(store, plans, max_slots.value(), max_tokens);
        if (!lay)
            return SIZE_MAX;
        chunks += ceil_div(lay.value().total, chunk_bytes);
    }
    if (need_stream_buf)
        chunks += ceil_div(checked_mul(size_t(2), max_stream_layer_bytes(plans), "stream buffer"), chunk_bytes);
    return chunks;
}

Result<MoeExecutor> MoeExecutor::create(ExpertStore& store, int device, int max_tokens, size_t cache_bytes) {
    const std::vector<PoolPlan> plans = plan_pools(store);
    if (plans.empty())
        return make_error("MoeExecutor::create: ExpertStore has no layers");
    AM_TRY(const std::vector<int> slots, split_pool_slots(plans, cache_bytes));
    AM_TRY(const auto devices, gpu::list_devices());
    if (device < 0 || device >= int(devices.size()))
        return make_error("MoeExecutor::create: device {} doesn't exist ({} visible)", device, devices.size());
    const size_t gran = devices[size_t(device)].vram_granularity;
    const size_t chunks = chunks_for_slots(plans, slots, gran);
    AM_TRY(auto own, gpu::ChunkPool::create(device, checked_mul(std::max<size_t>(1, chunks), gran, "private pool")));
    AM_TRY(auto impl, Impl::create(store, std::move(own), nullptr, max_tokens, cache_bytes, cache_bytes, 0));
    return MoeExecutor(std::move(impl));
}

Result<MoeExecutor> MoeExecutor::create(ExpertStore& store, gpu::ChunkPool& pool, int max_decode_tokens,
                                        size_t max_cache_bytes, size_t initial_cache_bytes, int max_prefill_tokens) {
    AM_TRY(auto impl, Impl::create(store, std::nullopt, &pool, max_decode_tokens, max_cache_bytes, initial_cache_bytes,
                                   max_prefill_tokens));
    return MoeExecutor(std::move(impl));
}

MoeExecutor::MoeExecutor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MoeExecutor::MoeExecutor(MoeExecutor&&) noexcept = default;
MoeExecutor& MoeExecutor::operator=(MoeExecutor&&) noexcept = default;
MoeExecutor::~MoeExecutor() = default;

int MoeExecutor::max_tokens() const {
    return std::max(impl_->max_decode_tokens, impl_->mapped_prefill_tokens);
}

size_t MoeExecutor::cache_bytes() const {
    return impl_->cache_bytes;
}

size_t MoeExecutor::max_cache_bytes() const {
    return impl_->max_cache_bytes;
}

size_t MoeExecutor::mapped_cache_bytes() const {
    size_t sum = 0;
    for (const Impl::Pool& p : impl_->pools)
        for (const auto& vb : p.vbufs)
            if (vb)
                sum += vb->mapped_bytes();
    return sum;
}

size_t MoeExecutor::mapped_prefill_bytes() const {
    size_t sum = 0;
    if (impl_->prefill_scratch_vb)
        sum += impl_->prefill_scratch_vb->mapped_bytes();
    if (impl_->stream_vb)
        sum += impl_->stream_vb->mapped_bytes();
    return sum;
}

size_t MoeExecutor::scratch_bytes() const {
    return impl_->memory->bytes();
}

size_t MoeExecutor::chunks_needed_for(size_t target_cache_bytes) const {
    const std::vector<int> max_slots = impl_->max_slots_vec();
    const Result<std::vector<int>> slots = split_pool_slots(impl_->plans, target_cache_bytes, &max_slots);
    if (!slots)
        return SIZE_MAX;
    return chunks_for_slots(impl_->plans, slots.value(), impl_->chunk_bytes);
}

size_t MoeExecutor::prefill_chunks_for(int max_tokens, bool need_stream_buf) const {
    if (max_tokens < 0)
        return SIZE_MAX;
    if (max_tokens == 0 && !need_stream_buf)
        return 0;
    if (max_tokens > impl_->max_prefill_tokens && max_tokens > impl_->max_decode_tokens)
        return SIZE_MAX;
    if (need_stream_buf && !impl_->stream_vb)
        return SIZE_MAX;
    size_t chunks = 0;
    if (max_tokens > impl_->max_decode_tokens) {
        const Result<CallScratchLayout> lay =
            plan_call_scratch(*impl_->store, impl_->plans, impl_->max_slots_vec(), max_tokens);
        if (!lay)
            return SIZE_MAX;
        chunks += ceil_div(lay.value().total, impl_->chunk_bytes);
    }
    if (need_stream_buf)
        chunks += ceil_div(2 * impl_->stream_layer_bytes, impl_->chunk_bytes);
    return chunks;
}

Status MoeExecutor::resize_prefill(int max_tokens, bool need_stream_buf) {
    if (max_tokens < 0)
        return make_error("MoeExecutor::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (max_tokens > impl_->max_decode_tokens && max_tokens > impl_->max_prefill_tokens)
        return make_error("MoeExecutor::resize_prefill: max_tokens ({}) exceeds VA limit ({})", max_tokens,
                          impl_->max_prefill_tokens);
    if (need_stream_buf && !impl_->stream_vb)
        return make_error("MoeExecutor::resize_prefill: streaming double buffer was not reserved");

    gpu::set_device(impl_->device);
    // Always fence copy_stream before unmapping or changing prefill buffers.
    if (impl_->copy_stream)
        impl_->copy_stream->sync();
    impl_->stream_active = false;
    impl_->stream_prefetched_layer = -1;
    impl_->buf_done_recorded = {false, false};

    const size_t new_stream_bytes = need_stream_buf ? 2 * impl_->stream_layer_bytes : 0;
    CallScratchLayout new_lay{};
    size_t new_scratch_bytes = 0;
    if (max_tokens > impl_->max_decode_tokens) {
        AM_TRY(new_lay, plan_call_scratch(*impl_->store, impl_->plans, impl_->max_slots_vec(), max_tokens));
        new_scratch_bytes = new_lay.total;
    }

    // Shrink first so freed chunks are immediately available if the other buffer is growing.
    const size_t old_stream_bytes = impl_->stream_vb ? impl_->stream_vb->mapped_bytes() : 0;
    const size_t old_scratch_bytes = impl_->prefill_scratch_vb ? impl_->prefill_scratch_vb->mapped_bytes() : 0;
    if (impl_->stream_vb && new_stream_bytes < old_stream_bytes) {
        AM_CHECK(impl_->stream_vb->resize(new_stream_bytes));
        impl_->stream_buf_mapped = new_stream_bytes > 0;
    }
    if (impl_->prefill_scratch_vb && new_scratch_bytes < old_scratch_bytes) {
        AM_CHECK(impl_->prefill_scratch_vb->resize(new_scratch_bytes));
        if (new_scratch_bytes == 0) {
            impl_->prefill_scratch = {};
            impl_->mapped_prefill_tokens = 0;
        }
    }

    // Grow any buffers that need more chunks, rolling back on error.
    if (impl_->prefill_scratch_vb && new_scratch_bytes > impl_->prefill_scratch_vb->mapped_bytes()) {
        const Status st = impl_->prefill_scratch_vb->resize(new_scratch_bytes);
        if (!st)
            return st;
    }
    if (impl_->stream_vb && new_stream_bytes > impl_->stream_vb->mapped_bytes()) {
        const Status st = impl_->stream_vb->resize(new_stream_bytes);
        if (!st) {
            if (impl_->prefill_scratch_vb)
                (void)impl_->prefill_scratch_vb->resize(old_scratch_bytes);
            return st;
        }
    }

    if (new_scratch_bytes > 0) {
        impl_->prefill_scratch = bind_call_scratch(static_cast<std::byte*>(impl_->prefill_scratch_vb->data()), new_lay);
        impl_->mapped_prefill_tokens = max_tokens;
    } else {
        impl_->prefill_scratch = {};
        impl_->mapped_prefill_tokens = 0;
    }
    impl_->stream_buf_mapped = need_stream_buf;
    return {};
}

Status MoeExecutor::resize(size_t target_cache_bytes, cudaStream_t stream) {
    const std::vector<int> max_slots = impl_->max_slots_vec();
    AM_TRY(const std::vector<int> new_slots, split_pool_slots(impl_->plans, target_cache_bytes, &max_slots));

    bool any_change = false;
    size_t cur_chunks = 0;
    for (size_t pi = 0; pi < impl_->pools.size(); ++pi) {
        if (new_slots[pi] != impl_->pools[pi].n_slots)
            any_change = true;
        for (const auto& vb : impl_->pools[pi].vbufs)
            if (vb)
                cur_chunks += vb->mapped_bytes() / impl_->chunk_bytes;
    }
    if (!any_change)
        return {};

    const size_t dst_chunks = chunks_for_slots(impl_->plans, new_slots, impl_->chunk_bytes);
    if (dst_chunks > cur_chunks && dst_chunks - cur_chunks > impl_->chunk_pool->free_chunks())
        return make_error("MoeExecutor::resize({}): needs {} more chunks, pool has {} free", target_cache_bytes,
                          dst_chunks - cur_chunks, impl_->chunk_pool->free_chunks());

    gpu::set_device(impl_->device);
    if (impl_->copy_stream)
        impl_->copy_stream->sync();

    // 1. Shrink pools first (hot-first compaction, fenced before unmap) so freed chunks are available to any grow.
    for (size_t pi = 0; pi < impl_->pools.size(); ++pi) {
        Impl::Pool& p = impl_->pools[pi];
        const int old_s = p.n_slots;
        const int new_s = new_slots[pi];
        if (new_s >= old_s)
            continue;

        const size_t keys = size_t(p.n_layers) * size_t(p.n_expert);
        std::vector<int32_t> slot_of(keys);
        std::vector<int32_t> owner(static_cast<size_t>(old_s));
        std::vector<uint64_t> usage(static_cast<size_t>(old_s));
        gpu::copy_async(slot_of.data(), p.tables.slot_of, keys * sizeof(int32_t), stream);
        gpu::copy_async(owner.data(), p.tables.owner, size_t(old_s) * sizeof(int32_t), stream);
        gpu::copy_async(usage.data(), p.tables.usage, size_t(old_s) * sizeof(uint64_t), stream);
        gpu::sync_stream(stream);

        // Retired occupied slots sorted hottest first (descending usage).
        std::vector<int> retired;
        retired.reserve(size_t(old_s - new_s));
        for (int s = new_s; s < old_s; ++s)
            if (owner[size_t(s)] >= 0)
                retired.push_back(s);
        std::ranges::sort(retired, [&](int a, int b) {
            return usage[size_t(a)] != usage[size_t(b)] ? usage[size_t(a)] > usage[size_t(b)] : a < b;
        });

        // Surviving slots sorted coldest first (empty slots first, then ascending usage).
        std::vector<int> surviving(static_cast<size_t>(new_s));
        std::iota(surviving.begin(), surviving.end(), 0);
        std::ranges::sort(surviving, [&](int a, int b) {
            const bool occ_a = owner[size_t(a)] >= 0;
            const bool occ_b = owner[size_t(b)] >= 0;
            if (occ_a != occ_b)
                return !occ_a;
            return usage[size_t(a)] != usage[size_t(b)] ? usage[size_t(a)] < usage[size_t(b)] : a < b;
        });

        const size_t pairs = std::min(retired.size(), surviving.size());
        for (size_t i = 0; i < pairs; ++i) {
            const int r = retired[i];
            const int d = surviving[i];
            if (owner[size_t(d)] >= 0 && usage[size_t(r)] <= usage[size_t(d)])
                break;
            for (size_t mi = 0; mi < p.slots.size(); ++mi) {
                if (!p.vbufs[mi])
                    continue;
                const size_t mb = p.slots[mi].matrix_bytes;
                auto* base = static_cast<std::byte*>(p.vbufs[mi]->data());
                gpu::copy_async(base + size_t(d) * mb, base + size_t(r) * mb, mb, stream);
            }
            if (owner[size_t(d)] >= 0)
                slot_of[size_t(owner[size_t(d)])] = -1;
            const int32_t key = owner[size_t(r)];
            owner[size_t(d)] = key;
            usage[size_t(d)] = usage[size_t(r)];
            slot_of[size_t(key)] = d;
            owner[size_t(r)] = -1;
            usage[size_t(r)] = 0;
        }
        // Any remaining retired slots are evicted.
        for (int s = new_s; s < old_s; ++s) {
            if (owner[size_t(s)] >= 0) {
                slot_of[size_t(owner[size_t(s)])] = -1;
                owner[size_t(s)] = -1;
                usage[size_t(s)] = 0;
            }
        }

        const int32_t ns = new_s;
        gpu::copy_async(p.tables.slot_of, slot_of.data(), keys * sizeof(int32_t), stream);
        gpu::copy_async(p.tables.owner, owner.data(), size_t(old_s) * sizeof(int32_t), stream);
        gpu::copy_async(p.tables.usage, usage.data(), size_t(old_s) * sizeof(uint64_t), stream);
        gpu::copy_async(p.n_slots_dev, &ns, sizeof(ns), stream);
        // Host-side fence before cuMemUnmap (ARCHITECTURE.md 4).
        gpu::sync_stream(stream);

        for (size_t mi = 0; mi < p.vbufs.size(); ++mi) {
            if (p.vbufs[mi])
                AM_CHECK(p.vbufs[mi]->resize(size_t(new_s) * p.slots[mi].matrix_bytes));
        }
        p.n_slots = new_s;
    }

    // 2. Grow pools (roll back mapped VirtualBuffers on error).
    struct Grown {
        size_t pi;
        size_t mi;
        size_t old_bytes;
    };
    std::vector<Grown> grown;
    bool any_grew = false;
    for (size_t pi = 0; pi < impl_->pools.size(); ++pi) {
        Impl::Pool& p = impl_->pools[pi];
        const int old_s = p.n_slots;
        const int new_s = new_slots[pi];
        if (new_s <= old_s)
            continue;
        for (size_t mi = 0; mi < p.vbufs.size(); ++mi) {
            if (!p.vbufs[mi])
                continue;
            const size_t old_bytes = size_t(old_s) * p.slots[mi].matrix_bytes;
            const Status st = p.vbufs[mi]->resize(size_t(new_s) * p.slots[mi].matrix_bytes);
            if (!st) {
                for (const Grown& g : grown)
                    (void)impl_->pools[g.pi].vbufs[g.mi]->resize(g.old_bytes);
                return st.error();
            }
            grown.push_back({pi, mi, old_bytes});
        }
        any_grew = true;
    }
    if (any_grew) {
        for (size_t pi = 0; pi < impl_->pools.size(); ++pi) {
            Impl::Pool& p = impl_->pools[pi];
            const int old_s = p.n_slots;
            const int new_s = new_slots[pi];
            if (new_s <= old_s)
                continue;
            const size_t added = size_t(new_s - old_s);
            gpu::memset_async(p.tables.owner + old_s, 0xff, added * sizeof(int32_t), stream);
            gpu::memset_async(p.tables.usage + old_s, 0, added * sizeof(uint64_t), stream);
            p.n_slots = new_s;
            gpu::copy_async(p.n_slots_dev, &p.n_slots, sizeof(int32_t), stream);
        }
        gpu::sync_stream(stream);
    }

    impl_->update_cache_bytes();
    return {};
}

Status MoeExecutor::attach_cpu_pool(CpuMoePool* pool) {
    if (impl_->cpu_pool != nullptr) {
        impl_->cpu_pool->bind_prefill_mailbox(nullptr);
        impl_->cpu_pool->bind_mailbox(nullptr, {});
        impl_->cpu_pool = nullptr;
    }
    if (pool == nullptr) {
        impl_->decode_use_cpu = false;
        impl_->routed_use_cpu = false;
        return {};
    }

    if (!impl_->cpu_io_buf) {
        int max_top_k = 1;
        int64_t max_embd = 0;
        for (int l : impl_->moe_layers) {
            const ExpertStore::LayerBanks& b = impl_->store->host_banks(l);
            max_top_k = std::max(max_top_k, b.top_k);
            max_embd = std::max(max_embd, b.down.n_out);
        }
        const size_t max_routes = size_t(impl_->max_decode_tokens) * size_t(max_top_k);
        const size_t max_act = size_t(impl_->max_decode_tokens) * size_t(max_embd);

        Carver c;
        const size_t mb_off = c.take(sizeof(kernels::ExpertCpuMailbox));
        const size_t ids_off = c.take(max_routes * sizeof(int32_t));
        const size_t w_off = c.take(max_routes * sizeof(float));
        const size_t x_off = c.take(max_act * sizeof(float));
        const size_t out_off = c.take(max_act * sizeof(float));

        AM_TRY(auto buf, gpu::PinnedBuffer::create(c.total));
        std::memset(buf.host(), 0, c.total);
        auto* base = static_cast<std::byte*>(buf.host());
        auto* mb = new (base + mb_off) kernels::ExpertCpuMailbox{};
        mb->cpu_ids = reinterpret_cast<int32_t*>(base + ids_off);
        mb->cpu_weights = reinterpret_cast<float*>(base + w_off);
        mb->x_pinned = reinterpret_cast<float*>(base + x_off);
        mb->cpu_out = reinterpret_cast<float*>(base + out_off);

        impl_->cpu_io_buf.emplace(std::move(buf));
        impl_->mailbox = mb;

        impl_->done_dbs.resize(impl_->layers.size());
        for (int l : impl_->moe_layers) {
            AM_TRY(auto db, gpu::Doorbell::create());
            impl_->done_dbs[size_t(l)].emplace(std::move(db));
        }
    }

    std::vector<const gpu::Doorbell*> db_ptrs(impl_->done_dbs.size(), nullptr);
    for (size_t l = 0; l < impl_->done_dbs.size(); ++l) {
        if (impl_->done_dbs[l])
            db_ptrs[l] = &*impl_->done_dbs[l];
    }
    pool->bind_mailbox(impl_->mailbox, db_ptrs);
    if (impl_->prefill_mailbox != nullptr)
        pool->bind_prefill_mailbox(impl_->prefill_mailbox);
    impl_->cpu_pool = pool;
    return {};
}

void MoeExecutor::set_decode_fetch_share(float share, cudaStream_t stream) {
    const float clamped = std::clamp(share, 0.0f, 1.0f);
    const uint32_t q16 = uint32_t(std::lround(double(clamped) * 65536.0));
    gpu::copy_async(impl_->fetch_share_q16, &q16, sizeof(q16), stream);
}

void MoeExecutor::set_routed_fetch_share(float share, cudaStream_t stream) {
    const float clamped = std::clamp(share, 0.0f, 1.0f);
    const uint32_t q16 = uint32_t(std::lround(double(clamped) * 65536.0));
    gpu::copy_async(impl_->routed_fetch_share_q16, &q16, sizeof(q16), stream);
}

void MoeExecutor::set_routed_use_cpu(bool use_cpu) {
    impl_->routed_use_cpu = use_cpu;
}

void MoeExecutor::set_stream_cutoff(int cutoff) {
    impl_->stream_cutoff = std::max(1, cutoff);
}

int MoeExecutor::stream_cutoff() const {
    return impl_->stream_cutoff;
}

void MoeExecutor::set_prefill_streamed(bool streamed) {
    impl_->force_streamed = streamed;
}

void MoeExecutor::set_prefill_pipeline(bool pipeline) {
    impl_->force_routed = pipeline;
    impl_->prefill_serial = pipeline;
}

void MoeExecutor::set_decode_use_cpu(bool use_cpu) {
    impl_->decode_use_cpu = use_cpu && impl_->cpu_pool != nullptr;
}

void MoeExecutor::begin_decode_step(uint64_t step_seq, bool use_cpu) {
    impl_->decode_step_seq = step_seq;
    if (impl_->mailbox != nullptr)
        impl_->mailbox->step_seq = step_seq;
    if (impl_->prefill_mailbox != nullptr)
        impl_->prefill_mailbox->step_seq = step_seq;
    if (use_cpu && impl_->cpu_pool != nullptr)
        impl_->cpu_pool->begin_step(step_seq);
}

void MoeExecutor::end_decode_step() {
    if (impl_->cpu_pool != nullptr)
        impl_->cpu_pool->end_step();
}

void MoeExecutor::begin_prefill(int64_t n_tokens, cudaStream_t stream) {
    if (impl_->force_routed)
        return;
    const bool use_streamed = impl_->stream_buf_mapped && (impl_->force_streamed || n_tokens > impl_->stream_cutoff);
    if (!use_streamed || impl_->moe_layers.empty())
        return;
    impl_->prefill_fence->record(stream);
    impl_->prefill_fence->make_wait(*impl_->copy_stream);
    const int first = impl_->moe_layers.front();
    impl_->launch_stream_load(first, 0);
    impl_->buf_ready[0]->record(*impl_->copy_stream);
    impl_->stream_active = true;
    impl_->stream_prefetched_layer = first;
    impl_->stream_prefetched_buf = 0;
    impl_->buf_done_recorded = {false, false};
}

void MoeExecutor::end_prefill(cudaStream_t stream) {
    if (!impl_->stream_active)
        return;
    if (impl_->stream_prefetched_layer >= 0)
        impl_->buf_ready[size_t(impl_->stream_prefetched_buf)]->make_wait(stream);
    impl_->stream_active = false;
    impl_->stream_prefetched_layer = -1;
    impl_->buf_done_recorded = {false, false};
}

void MoeExecutor::run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
                      float* out, cudaStream_t stream, const float* shared_out, const float* shared_gate_logits,
                      int64_t shared_gate_stride, kernels::Q8_1Activations* xq) {
    if (n_tokens == 0)
        return;
    const int limit = max_tokens();
    if (n_tokens < 0 || n_tokens > limit)
        fatal("MoeExecutor::run: n_tokens {} out of range [0, {}]", n_tokens, limit);
    // The serialisation event must cover every exit, so an early return here cannot drop it.
    struct SerialRecord {
        bool active;
        gpu::Event* event;
        cudaStream_t stream;
        ~SerialRecord() {
            if (active)
                event->record(stream);
        }
    } serial{impl_->prefill_serial && impl_->serial_event.has_value(),
             impl_->serial_event ? &*impl_->serial_event : nullptr, stream};
    if (serial.active) {
        // One MoE call at a time: the two pipeline chunks share the prefill scratch and the cache tables.
        impl_->serial_event->make_wait(stream);
    }

    const CallScratch& sc = n_tokens <= impl_->max_decode_tokens ? impl_->decode_scratch : impl_->prefill_scratch;
    const ExpertStore::LayerBanks& b = impl_->store->host_banks(layer);
    const Impl::Layer& l = impl_->layers[size_t(layer)];
    const Impl::Pool& pool = impl_->pools[size_t(l.pool)];
    const int top_k = b.top_k;
    const int64_t n_rows = n_tokens * top_k;
    const int64_t n_ff = b.down.n_in;
    const int64_t n_embd = b.down.n_out;
    const kernels::Workspace ws{sc.ws, sc.ws_bytes};

    // Gate and up both read x, and a caller that already quantized it for the shared expert lets them share that
    // q8_1 instead of quantizing x twice (the routed layouts other than mmvq depend on the ids and are not shared).
    const auto gate_up_mm = [&](const kernels::BankView& bank, const int32_t* ids, float* dst) {
        if (xq != nullptr)
            kernels::matmul_ids(bank, pool.n_expert, *xq, ids, n_tokens, top_k, dst, ws, stream);
        else
            kernels::matmul_ids(bank, pool.n_expert, x, ids, n_tokens, top_k, dst, ws, stream);
    };

    // Path 3: Streamed double-buffered prefill (N+1 prefetch on copy_stream with hit-D2D + H2D misses).
    // Never mutates the decode expert cache tables.
    if (!impl_->force_routed && impl_->stream_buf_mapped &&
        (impl_->force_streamed || n_tokens > impl_->stream_cutoff)) {
        int cur = 0;
        if (impl_->stream_active && impl_->stream_prefetched_layer == layer) {
            cur = impl_->stream_prefetched_buf;
        } else {
            impl_->prefill_fence->record(stream);
            impl_->prefill_fence->make_wait(*impl_->copy_stream);
            impl_->launch_stream_load(layer, 0);
            impl_->buf_ready[0]->record(*impl_->copy_stream);
            impl_->stream_active = true;
            impl_->buf_done_recorded = {false, false};
            cur = 0;
        }

        impl_->buf_ready[size_t(cur)]->make_wait(stream);

        const int next_l = l.next_moe_layer;
        if (next_l >= 0) {
            const int next_buf = 1 - cur;
            if (impl_->buf_done_recorded[size_t(next_buf)])
                impl_->buf_done[size_t(next_buf)]->make_wait(*impl_->copy_stream);
            impl_->launch_stream_load(next_l, next_buf);
            impl_->buf_ready[size_t(next_buf)]->record(*impl_->copy_stream);
            impl_->stream_prefetched_layer = next_l;
            impl_->stream_prefetched_buf = next_buf;
        } else {
            impl_->stream_prefetched_layer = -1;
        }

        auto* buf_base = static_cast<std::byte*>(impl_->stream_vb->data()) + size_t(cur) * impl_->stream_layer_bytes;
        const auto stage_bank = [&](const kernels::BankView& host_view, size_t idx) {
            kernels::BankView v = host_view;
            if (v.data != nullptr) {
                v.data = buf_base + pool.stream_offsets[idx];
                v.n_matrices = pool.n_expert;
            }
            return v;
        };
        const kernels::BankView gate = stage_bank(b.gate, 0);
        const kernels::BankView up = stage_bank(b.up, 1);
        const kernels::BankView gate_up = stage_bank(b.gate_up, 2);
        const kernels::BankView down = stage_bank(b.down, 3);

        if (gate_up.data != nullptr) {
            gate_up_mm(gate_up, topk_ids, sc.gate_buf);
            kernels::swiglu(sc.gate_buf, sc.act_buf, n_rows, n_ff, stream);
        } else {
            gate_up_mm(gate, topk_ids, sc.gate_buf);
            gate_up_mm(up, topk_ids, sc.up_buf);
            kernels::swiglu(sc.gate_buf, sc.up_buf, sc.act_buf, n_rows, n_ff, stream);
        }
        kernels::matmul_ids(down, pool.n_expert, sc.act_buf, topk_ids, n_rows, 1, sc.routed_buf, ws, stream);
        impl_->buf_done[size_t(cur)]->record(stream);
        impl_->buf_done_recorded[size_t(cur)] = true;
        kernels::moe_combine(sc.routed_buf, topk_weights, topk_ids, shared_out, shared_gate_logits, shared_gate_stride,
                             out, n_tokens, top_k, n_embd, stream);
        return;
    }

    // Path 1 (on-demand: n_rows < n_expert, demote=false) and Path 2 (routed prefill: n_rows >= n_expert, demote=true).
    const bool demote = n_rows >= pool.n_expert;
    const bool has_db = impl_->cpu_pool != nullptr && size_t(layer) < impl_->done_dbs.size() &&
                        impl_->done_dbs[size_t(layer)].has_value();
    const bool decode_cpu =
        !demote && impl_->decode_use_cpu && has_db && n_tokens <= impl_->max_decode_tokens && impl_->mailbox != nullptr;
    const bool routed_cpu = demote && impl_->routed_use_cpu && has_db;
    const bool use_cpu = decode_cpu || routed_cpu;
    kernels::ExpertCpuMailbox* active_mb = nullptr;
    if (decode_cpu) {
        active_mb = impl_->mailbox;
    } else if (routed_cpu) {
        if (Status st = impl_->ensure_prefill_mailbox(int(n_tokens), stream); !st)
            fatal("MoeExecutor::run: failed to allocate prefill CPU mailbox: {}", st.error().message);
        impl_->prefill_mailbox->step_seq = impl_->decode_step_seq;
        active_mb = impl_->prefill_mailbox;
    }
    const auto& [gate, up, gate_up, down] = pool.slots;
    const int32_t* ids = sc.slot_ids;

    kernels::ExpertSplitParams split{};
    if (use_cpu) {
        split = {
            .fetch_share_q16 = routed_cpu ? impl_->routed_fetch_share_q16 : impl_->fetch_share_q16,
            .mailbox = active_mb,
            .done_doorbell_ptr = impl_->done_dbs[size_t(layer)]->ptr(),
            .x = x,
            .topk_weights = topk_weights,
            .n_tokens = int(n_tokens),
            .n_embd = int(n_embd),
            .layer = layer,
            .rank_by_frequency = routed_cpu,
        };
    }

    kernels::expert_cache_classify(pool.tables, l.pool_layer, pool.n_expert, topk_ids, int(n_rows), sc.slot_ids,
                                   impl_->fetch, impl_->stats + size_t(layer) * 3, stream, demote,
                                   use_cpu ? &split : nullptr);
    kernels::expert_cache_fetch(l.copies.data(), l.n_copies, impl_->fetch, impl_->fetch_blocks, stream);

    if (gate_up.data != nullptr) {
        gate_up_mm(gate_up, ids, sc.gate_buf);
        kernels::swiglu(sc.gate_buf, sc.act_buf, n_rows, n_ff, stream);
    } else {
        gate_up_mm(gate, ids, sc.gate_buf);
        gate_up_mm(up, ids, sc.up_buf);
        kernels::swiglu(sc.gate_buf, sc.up_buf, sc.act_buf, n_rows, n_ff, stream);
    }
    kernels::matmul_ids(down, pool.n_expert, sc.act_buf, ids, n_rows, 1, sc.routed_buf, ws, stream);
    if (use_cpu) {
        impl_->done_dbs[size_t(layer)]->gpu_wait(stream, impl_->decode_step_seq);
        kernels::moe_combine(sc.routed_buf, topk_weights, ids, shared_out, shared_gate_logits, shared_gate_stride, out,
                             n_tokens, top_k, n_embd, stream, active_mb->cpu_out, &active_mb->cpu_count);
    } else {
        kernels::moe_combine(sc.routed_buf, topk_weights, topk_ids, shared_out, shared_gate_logits, shared_gate_stride,
                             out, n_tokens, top_k, n_embd, stream);
    }
}

MoeCacheStats MoeExecutor::stats(cudaStream_t stream) const {
    std::vector<uint64_t> counters(impl_->layers.size() * 3);
    gpu::copy_async(counters.data(), impl_->stats, counters.size() * sizeof(uint64_t), stream);
    gpu::sync_stream(stream);
    MoeCacheStats s;
    for (const Impl::Pool& p : impl_->pools)
        s.pools.push_back({p.layout, p.n_slots, p.n_layers * p.n_expert});
    for (size_t l = 0; l < impl_->layers.size(); ++l)
        s.layers.push_back({impl_->layers[l].pool, counters[l * 3], counters[l * 3 + 1], counters[l * 3 + 2]});
    return s;
}

} // namespace am
