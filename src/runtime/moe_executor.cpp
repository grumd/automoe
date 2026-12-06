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

// Where everything of one executor goes in its single allocation: the slot arrays (the cache), then the slot tables and
// counters, then the per-call scratch. One allocation, so the driver rounds it up once.
struct Layout {
    struct Pool {
        int n_slots = 0;
        std::array<size_t, 4> slots{}; // gate, up, gate_up, down slot arrays
        size_t slot_of = 0, owner = 0, usage = 0, step = 0;
    };
    std::vector<PoolPlan> plans;
    std::vector<Pool> pools;
    size_t cache_end = 0; // the slot arrays end here
    size_t stats = 0;
    size_t gate = 0, up = 0, act = 0, routed = 0, ids = 0, fetch_slots = 0, fetch_experts = 0, fetch_count = 0;
    size_t ws = 0, ws_bytes = 0;
    size_t total = 0;
};

Result<Layout> plan_layout(const ExpertStore& store, int max_tokens, size_t cache_bytes) {
    if (max_tokens <= 0)
        return make_error("MoeExecutor::create: max_tokens ({}) must be positive", max_tokens);
    Layout lay;
    lay.plans = plan_pools(store);
    if (lay.plans.empty())
        return make_error("MoeExecutor::create: ExpertStore has no layers");
    const size_t n_layers = total_layers(lay.plans);

    // Slots per pool: its share of cache_bytes by layer count, no more than its experts, no fewer than one layer's.
    Carver carve;
    for (const PoolPlan& plan : lay.plans) {
        const size_t experts = checked_mul(plan.layers.size(), size_t(plan.n_expert), "the pool's expert count");
        if (experts > size_t(std::numeric_limits<int32_t>::max()))
            return make_error("MoeExecutor::create: pool {} has {} experts, more than int32 keys hold", plan.layout,
                              experts);
        const size_t slots = std::min(mul_div(cache_bytes, plan.layers.size(), n_layers) / plan.slot_bytes, experts);
        if (slots < size_t(plan.n_expert))
            return make_error("MoeExecutor::create: an expert cache of {} B is below the floor: pool {} (layers {}) "
                              "gets {} slots but needs {} ({} B, one layer's experts); the cache needs at least {} B",
                              cache_bytes, plan.layout, layer_ranges(plan.layers), slots, plan.n_expert,
                              pool_floor_bytes(plan), MoeExecutor::cache_floor_bytes(store));
        Layout::Pool& pool = lay.pools.emplace_back();
        pool.n_slots = int(slots);
        // One array per matrix kind, so each is a BankView over the slots.
        for (size_t i = 0; i < plan.shapes.size(); ++i) {
            if (plan.shapes[i].present)
                pool.slots[i] = carve.take(checked_mul(slots, plan.shapes[i].matrix_bytes, "a slot array"));
        }
    }
    lay.cache_end = carve.total;

    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        Layout::Pool& pool = lay.pools[pi];
        const size_t keys = lay.plans[pi].layers.size() * size_t(lay.plans[pi].n_expert);
        pool.slot_of = carve.take(keys * sizeof(int32_t));
        pool.owner = carve.take(size_t(pool.n_slots) * sizeof(int32_t));
        pool.usage = carve.take(size_t(pool.n_slots) * sizeof(uint64_t));
        pool.step = carve.take(sizeof(uint64_t));
    }
    lay.stats = carve.take(checked_mul(size_t(store.layer_end()), 3 * sizeof(uint64_t), "the counters"));

    // Per-call scratch: expert activations, the slot ids, the fetch list and the matmul workspace.
    size_t max_half_gu_bytes = 0;
    size_t max_routed_bytes = 0;
    size_t max_routes = 0;
    size_t max_expert = 0;
    size_t ws_bytes = 0;
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const PoolPlan& plan = lay.plans[pi];
        const int n_slots = lay.pools[pi].n_slots;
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
        int n_slots = 0;
        std::array<kernels::BankView, 4> slots{}; // gate, up, gate_up, down over the slot arrays
        kernels::ExpertCacheTables tables;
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
    std::vector<Pool> pools;
    std::vector<Layer> layers; // indexed by model layer
    std::optional<gpu::DeviceBuffer> memory;
    size_t cache_bytes = 0;
    uint64_t* stats = nullptr; // [layers.size()][3]
    float* gate_buf = nullptr;
    float* up_buf = nullptr; // also serves as the second half of gate_up when fused; gate_buf holds [2 * n_ff]
    float* act_buf = nullptr;
    float* routed_buf = nullptr;
    int32_t* slot_ids = nullptr;
    kernels::ExpertFetchList fetch;
    void* ws = nullptr;
    size_t ws_bytes = 0;
};

size_t MoeExecutor::cache_floor_bytes(const ExpertStore& store) {
    const std::vector<PoolPlan> pools = plan_pools(store);
    size_t floor = 0;
    for (const PoolPlan& p : pools)
        floor = std::max(floor, cache_floor_for(p, total_layers(pools)));
    return floor;
}

size_t MoeExecutor::device_bytes(const ExpertStore& store, int max_tokens, size_t cache_bytes) {
    const Result<Layout> lay = plan_layout(store, max_tokens, cache_bytes);
    return lay ? lay.value().total : SIZE_MAX;
}

Result<MoeExecutor> MoeExecutor::create(ExpertStore& store, int device, int max_tokens, size_t cache_bytes) {
    AM_TRY(const Layout lay, plan_layout(store, max_tokens, cache_bytes));
    gpu::set_device(device);
    auto impl = std::make_unique<Impl>();
    impl->store = &store;
    impl->device = device;
    impl->max_tokens = max_tokens;
    impl->layers.resize(size_t(store.layer_end()));
    AM_TRY(gpu::DeviceBuffer mem, gpu::DeviceBuffer::create(device, lay.total));
    auto* base = static_cast<std::byte*>(mem.data());

    // Slots and tables are zeroed once: stale bytes past a slot's end can become NaN scales in MMQ tails
    // (ARCHITECTURE.md section 4). Tables start -1 (absent, empty); usage, steps and counters 0.
    AM_TRY(const gpu::Stream init, gpu::Stream::create(device));
    gpu::memset_async(base, 0, lay.gate, init);
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const PoolPlan& plan = lay.plans[pi];
        const Layout::Pool& off = lay.pools[pi];
        Impl::Pool& pool = impl->pools.emplace_back();
        pool.layout = plan.layout;
        pool.n_expert = plan.n_expert;
        pool.n_layers = int(plan.layers.size());
        pool.n_slots = off.n_slots;
        const auto m = matrices(store.host_banks(plan.layers[0]));
        std::array<void*, 4> slot_data{};
        for (size_t i = 0; i < m.size(); ++i) {
            if (m[i]->data == nullptr)
                continue;
            slot_data[i] = base + off.slots[i];
            pool.slots[i] = *m[i];
            pool.slots[i].data = slot_data[i];
            pool.slots[i].n_matrices = pool.n_slots;
        }
        const size_t keys = size_t(pool.n_layers) * size_t(pool.n_expert);
        pool.tables = {reinterpret_cast<int32_t*>(base + off.slot_of), reinterpret_cast<int32_t*>(base + off.owner),
                       reinterpret_cast<uint64_t*>(base + off.usage), reinterpret_cast<uint64_t*>(base + off.step),
                       pool.n_slots};
        gpu::memset_async(pool.tables.slot_of, 0xff, keys * sizeof(int32_t), init);
        gpu::memset_async(pool.tables.owner, 0xff, size_t(pool.n_slots) * sizeof(int32_t), init);

        for (size_t k = 0; k < plan.layers.size(); ++k) {
            Impl::Layer& layer = impl->layers[size_t(plan.layers[k])];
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
    impl->cache_bytes = lay.cache_end;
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

    log_info("expert cache: {} B ({:.2f} GiB) requested, {} B ({:.2f} GiB) in {} pools, split by layer count; floor {} "
             "B ({:.2f} GiB); tables and scratch {:.0f} MiB",
             cache_bytes, gib(cache_bytes), lay.cache_end, gib(lay.cache_end), lay.plans.size(),
             cache_floor_bytes(store), gib(cache_floor_bytes(store)),
             double(lay.total - lay.cache_end) / double(1 << 20));
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const Impl::Pool& pool = impl->pools[pi];
        const size_t experts = size_t(pool.n_layers) * size_t(pool.n_expert);
        log_info("expert cache: pool {}: layers {}, {} slots x {} B = {:.2f} GiB, {:.1f}% of its {} experts",
                 pool.layout, layer_ranges(lay.plans[pi].layers), pool.n_slots, lay.plans[pi].slot_bytes,
                 gib(uint64_t(pool.n_slots) * lay.plans[pi].slot_bytes), 100.0 * double(pool.n_slots) / double(experts),
                 experts);
    }
    log_info("expert cache: misses are fetched by {} blocks of 256 threads, one per SM (from the device)",
             impl->fetch_blocks);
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

size_t MoeExecutor::scratch_bytes() const {
    return impl_->memory->bytes() - impl_->cache_bytes;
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
