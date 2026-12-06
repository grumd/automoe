#include "base/log.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/expert_cache.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "runtime/moe.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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

size_t total_layers(const std::vector<PoolPlan>& pools) {
    size_t n = 0;
    for (const PoolPlan& p : pools)
        n += p.layers.size();
    return n;
}

// floor(a * b / c) without forming a * b.
size_t mul_div(size_t a, size_t b, size_t c) {
    return checked_mul(a / c, b, "the pool split") + (a % c) * b / c;
}

// The bytes a pool needs for one layer's experts, and the cache_bytes that gives it that much after the split.
size_t pool_floor_bytes(const PoolPlan& p) {
    return checked_mul(size_t(p.n_expert), p.slot_bytes, "the cache floor");
}

size_t cache_floor_for(const PoolPlan& p, size_t n_layers) {
    const size_t need = checked_mul(pool_floor_bytes(p), n_layers, "the cache floor");
    return (need + p.layers.size() - 1) / p.layers.size();
}

size_t cache_floor_from_plans(const std::vector<PoolPlan>& plans) {
    const size_t n_layers = total_layers(plans);
    size_t floor = 0;
    for (const PoolPlan& p : plans)
        floor = std::max(floor, cache_floor_for(p, n_layers));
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

// Splits `cache_bytes` between pools by layer count, rounded down to whole slots, clamped to [n_expert, cap].
Result<std::vector<int>> split_pool_slots(const std::vector<PoolPlan>& plans, size_t cache_bytes,
                                          const std::vector<int>* max_slots_cap = nullptr) {
    const size_t n_layers = total_layers(plans);
    std::vector<int> out;
    out.reserve(plans.size());
    for (size_t pi = 0; pi < plans.size(); ++pi) {
        const PoolPlan& plan = plans[pi];
        const size_t experts = checked_mul(plan.layers.size(), size_t(plan.n_expert), "the pool's expert count");
        if (experts > size_t(std::numeric_limits<int32_t>::max()))
            return make_error("MoeExecutor: pool {} has {} experts, more than int32 keys hold", plan.layout, experts);
        const size_t cap = max_slots_cap ? std::min(size_t((*max_slots_cap)[pi]), experts) : experts;
        const size_t slots = std::min(mul_div(cache_bytes, plan.layers.size(), n_layers) / plan.slot_bytes, cap);
        if (slots < size_t(plan.n_expert))
            return make_error("MoeExecutor: an expert cache of {} B is below the floor: pool {} (layers {}) "
                              "gets {} slots but needs {} ({} B, one layer's experts); the cache needs at least {} B",
                              cache_bytes, plan.layout, layer_ranges(plan.layers), slots, plan.n_expert,
                              pool_floor_bytes(plan), cache_floor_from_plans(plans));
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

// Fixed DeviceBuffer layout: slot tables (sized for max_slots), counters, and per-call scratch.
// Slot matrix arrays themselves live in per-matrix VirtualBuffers.
struct ScratchLayout {
    struct Pool {
        int max_slots = 0;
        size_t slot_of = 0, owner = 0, usage = 0, step = 0, n_slots = 0;
    };
    std::vector<PoolPlan> plans;
    std::vector<Pool> pools;
    size_t stats = 0;
    size_t tables_end = 0; // everything before this is zeroed at init
    size_t gate = 0, up = 0, act = 0, routed = 0, ids = 0, fetch_slots = 0, fetch_experts = 0, fetch_count = 0;
    size_t ws = 0, ws_bytes = 0;
    size_t total = 0;
};

Result<ScratchLayout> plan_scratch_layout(const ExpertStore& store, int max_tokens, size_t max_cache_bytes) {
    if (max_tokens <= 0)
        return make_error("MoeExecutor::create: max_tokens ({}) must be positive", max_tokens);
    ScratchLayout lay;
    lay.plans = plan_pools(store);
    if (lay.plans.empty())
        return make_error("MoeExecutor::create: ExpertStore has no layers");
    AM_TRY(const std::vector<int> max_slots, split_pool_slots(lay.plans, max_cache_bytes));

    Carver carve;
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        ScratchLayout::Pool& pool = lay.pools.emplace_back();
        pool.max_slots = max_slots[pi];
        const size_t keys = lay.plans[pi].layers.size() * size_t(lay.plans[pi].n_expert);
        pool.slot_of = carve.take(keys * sizeof(int32_t));
        pool.owner = carve.take(size_t(pool.max_slots) * sizeof(int32_t));
        pool.usage = carve.take(size_t(pool.max_slots) * sizeof(uint64_t));
        pool.step = carve.take(sizeof(uint64_t));
        pool.n_slots = carve.take(sizeof(int32_t));
    }
    lay.stats = carve.take(checked_mul(size_t(store.layer_end()), 3 * sizeof(uint64_t), "the counters"));
    lay.tables_end = carve.total;

    // Per-call scratch: expert activations, the slot ids, the fetch list and the matmul workspace.
    size_t max_half_gu_bytes = 0;
    size_t max_routed_bytes = 0;
    size_t max_routes = 0;
    size_t max_expert = 0;
    size_t ws_bytes = 0;
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const PoolPlan& plan = lay.plans[pi];
        const int n_slots = lay.pools[pi].max_slots;
        for (int l : plan.layers) {
            const ExpertStore::LayerBanks& b = store.host_banks(l);
            const size_t n_rows = checked_mul(size_t(max_tokens), size_t(b.top_k), "the route count");
            const size_t n_ff = size_t(b.down.n_in);
            max_half_gu_bytes = std::max(max_half_gu_bytes, checked_mul(n_rows, n_ff * sizeof(float), "gate_buf"));
            max_routed_bytes =
                std::max(max_routed_bytes, checked_mul(n_rows, size_t(b.down.n_out) * sizeof(float), "routed_buf"));
            max_routes = std::max(max_routes, n_rows);
            max_expert = std::max(max_expert, size_t(plan.n_expert));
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
        return make_error("MoeExecutor::create: {} routes per call exceed int32", max_routes);
    const size_t max_fetch = std::min(max_expert, max_routes);

    // gate_buf and up_buf are contiguous: fused gate_up writes [n_rows, 2 * n_ff] starting at gate_buf.
    lay.gate = carve.take(max_half_gu_bytes);
    lay.up = carve.take(max_half_gu_bytes);
    lay.act = carve.take(max_half_gu_bytes);
    lay.routed = carve.take(max_routed_bytes);
    lay.ids = carve.take(max_routes * sizeof(int32_t));
    lay.fetch_slots = carve.take(max_fetch * sizeof(int32_t));
    lay.fetch_experts = carve.take(max_fetch * sizeof(int32_t));
    lay.fetch_count = carve.take(sizeof(int32_t));
    lay.ws_bytes = std::max(ws_bytes, kAlignBytes);
    lay.ws = carve.take(lay.ws_bytes);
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
        kernels::ExpertCacheTables tables;
        int32_t* n_slots_dev = nullptr; // device storage for tables.n_slots
    };
    struct Layer {
        int pool = -1;
        int pool_layer = 0;
        std::array<kernels::ExpertMatrixCopy, kernels::kMaxExpertMatrices> copies{};
        int n_copies = 0;
    };

    const ExpertStore* store = nullptr;
    int device = 0;
    int max_tokens = 0;
    int fetch_blocks = 0;
    // Declaration order matters: pools (holding VirtualBuffers) must be destroyed before owned_pool.
    std::optional<gpu::ChunkPool> owned_pool;
    gpu::ChunkPool* chunk_pool = nullptr;
    size_t chunk_bytes = 0;
    std::vector<PoolPlan> plans;
    std::vector<Pool> pools;
    std::vector<Layer> layers; // indexed by model layer
    std::optional<gpu::DeviceBuffer> memory;
    size_t cache_bytes = 0;
    size_t max_cache_bytes = 0;
    uint64_t* stats = nullptr; // [layers.size()][3]
    float* gate_buf = nullptr;
    float* up_buf = nullptr; // also serves as the second half of gate_up when fused; gate_buf holds [2 * n_ff]
    float* act_buf = nullptr;
    float* routed_buf = nullptr;
    int32_t* slot_ids = nullptr;
    kernels::ExpertFetchList fetch;
    void* ws = nullptr;
    size_t ws_bytes = 0;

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

    static Result<std::unique_ptr<Impl>> create(ExpertStore& store, std::optional<gpu::ChunkPool> owned_pool,
                                                gpu::ChunkPool* chunk_pool, int max_tokens, size_t max_cache_bytes,
                                                size_t initial_cache_bytes);
};

Result<std::unique_ptr<MoeExecutor::Impl>>
MoeExecutor::Impl::create(ExpertStore& store, std::optional<gpu::ChunkPool> owned_pool, gpu::ChunkPool* chunk_pool,
                          int max_tokens, size_t max_cache_bytes, size_t initial_cache_bytes) {
    const int device = owned_pool ? owned_pool->device() : chunk_pool->device();
    AM_TRY(const ScratchLayout lay, plan_scratch_layout(store, max_tokens, max_cache_bytes));
    std::vector<int> max_slots;
    max_slots.reserve(lay.pools.size());
    for (const ScratchLayout::Pool& p : lay.pools)
        max_slots.push_back(p.max_slots);
    AM_TRY(const std::vector<int> init_slots, split_pool_slots(lay.plans, initial_cache_bytes, &max_slots));

    gpu::set_device(device);
    auto impl = std::make_unique<Impl>();
    impl->store = &store;
    impl->device = device;
    impl->max_tokens = max_tokens;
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
        pool.tables = {reinterpret_cast<int32_t*>(base + off.slot_of), reinterpret_cast<int32_t*>(base + off.owner),
                       reinterpret_cast<uint64_t*>(base + off.usage), reinterpret_cast<uint64_t*>(base + off.step),
                       pool.n_slots_dev};
        gpu::memset_async(pool.tables.slot_of, 0xff, keys * sizeof(int32_t), init);
        gpu::memset_async(pool.tables.owner, 0xff, size_t(pool.max_slots) * sizeof(int32_t), init);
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

    impl->max_cache_bytes = max_bytes_sum;
    impl->update_cache_bytes();
    impl->stats = reinterpret_cast<uint64_t*>(base + lay.stats);
    impl->gate_buf = reinterpret_cast<float*>(base + lay.gate);
    impl->up_buf = reinterpret_cast<float*>(base + lay.up);
    impl->act_buf = reinterpret_cast<float*>(base + lay.act);
    impl->routed_buf = reinterpret_cast<float*>(base + lay.routed);
    impl->slot_ids = reinterpret_cast<int32_t*>(base + lay.ids);
    impl->fetch = {reinterpret_cast<int32_t*>(base + lay.fetch_slots),
                   reinterpret_cast<int32_t*>(base + lay.fetch_experts),
                   reinterpret_cast<int32_t*>(base + lay.fetch_count)};
    impl->ws = base + lay.ws;
    impl->ws_bytes = lay.ws_bytes;
    impl->memory.emplace(std::move(mem));

    // A lone miss needs many blocks in flight to approach the link rate (>= 34 blocks of 256 threads on
    // PCIe 4.0 x8), so every SM gets one; the blocks share whatever the call misses.
    impl->fetch_blocks = gpu::current_device_info().sm_count;

    log_info("expert cache: {} B ({:.2f} GiB) requested, {} B ({:.2f} GiB) in {} pools ({:.2f} GiB mapped), split by "
             "layer count; floor {} B ({:.2f} GiB); tables and scratch {:.0f} MiB",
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
    log_info("expert cache: misses are fetched by {} blocks of 256 threads, one per SM (from the device)",
             impl->fetch_blocks);
    return impl;
}

size_t MoeExecutor::cache_floor_bytes(const ExpertStore& store) {
    return cache_floor_from_plans(plan_pools(store));
}

size_t MoeExecutor::scratch_bytes_for(const ExpertStore& store, int max_tokens, size_t max_cache_bytes) {
    const Result<ScratchLayout> lay = plan_scratch_layout(store, max_tokens, max_cache_bytes);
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
    AM_TRY(auto impl, Impl::create(store, std::move(own), nullptr, max_tokens, cache_bytes, cache_bytes));
    return MoeExecutor(std::move(impl));
}

Result<MoeExecutor> MoeExecutor::create(ExpertStore& store, gpu::ChunkPool& pool, int max_tokens,
                                        size_t max_cache_bytes, size_t initial_cache_bytes) {
    AM_TRY(auto impl, Impl::create(store, std::nullopt, &pool, max_tokens, max_cache_bytes, initial_cache_bytes));
    return MoeExecutor(std::move(impl));
}

MoeExecutor::MoeExecutor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MoeExecutor::MoeExecutor(MoeExecutor&&) noexcept = default;
MoeExecutor& MoeExecutor::operator=(MoeExecutor&&) noexcept = default;
MoeExecutor::~MoeExecutor() = default;

int MoeExecutor::max_tokens() const {
    return impl_->max_tokens;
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

void MoeExecutor::run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
                      float* out, cudaStream_t stream, const float* shared_out, const float* shared_gate_logits,
                      int64_t shared_gate_stride) {
    if (n_tokens == 0)
        return;
    if (n_tokens < 0 || n_tokens > impl_->max_tokens)
        fatal("MoeExecutor::run: n_tokens {} out of range [0, {}]", n_tokens, impl_->max_tokens);

    const ExpertStore::LayerBanks& b = impl_->store->host_banks(layer);
    const Impl::Layer& l = impl_->layers[size_t(layer)];
    const Impl::Pool& pool = impl_->pools[size_t(l.pool)];
    const auto& [gate, up, gate_up, down] = pool.slots;
    const int top_k = b.top_k;
    const int64_t n_rows = n_tokens * top_k;
    const int64_t n_ff = b.down.n_in;
    const int64_t n_embd = b.down.n_out;
    const kernels::Workspace ws{impl_->ws, impl_->ws_bytes};
    const int32_t* ids = impl_->slot_ids;

    kernels::expert_cache_classify(pool.tables, l.pool_layer, pool.n_expert, topk_ids, int(n_rows), impl_->slot_ids,
                                   impl_->fetch, impl_->stats + size_t(layer) * 3, stream);
    kernels::expert_cache_fetch(l.copies.data(), l.n_copies, impl_->fetch, impl_->fetch_blocks, stream);

    if (gate_up.data != nullptr) {
        kernels::matmul_ids(gate_up, pool.n_expert, x, ids, n_tokens, top_k, impl_->gate_buf, ws, stream);
        kernels::swiglu(impl_->gate_buf, impl_->act_buf, n_rows, n_ff, stream);
    } else {
        kernels::matmul_ids(gate, pool.n_expert, x, ids, n_tokens, top_k, impl_->gate_buf, ws, stream);
        kernels::matmul_ids(up, pool.n_expert, x, ids, n_tokens, top_k, impl_->up_buf, ws, stream);
        kernels::swiglu(impl_->gate_buf, impl_->up_buf, impl_->act_buf, n_rows, n_ff, stream);
    }
    kernels::matmul_ids(down, pool.n_expert, impl_->act_buf, ids, n_rows, 1, impl_->routed_buf, ws, stream);
    kernels::moe_combine(impl_->routed_buf, topk_weights, topk_ids, shared_out, shared_gate_logits, shared_gate_stride,
                         out, n_tokens, top_k, n_embd, stream);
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
