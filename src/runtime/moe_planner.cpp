#include "runtime/moe_internal.h"

#include <algorithm>
#include <format>
#include <limits>

namespace am {

namespace moe_detail {

std::vector<PoolPlan> plan_pools(const ExpertStore& store) {
    std::vector<PoolPlan> pools;
    for (int l = 0; l < store.layer_end(); ++l) {
        if (!store.has_layer(l))
            continue;
        const ExpertStore::LayerBanks& b = store.host_banks(l);
        PoolPlan p;
        p.n_expert = int(b.down.n_matrices);
        p.max_top_k = std::max(1, b.top_k);
        const auto m = matrices(b);
        for (size_t i = 0; i < m.size(); ++i) {
            p.shapes[i] = shape_of(*m[i]);
            if (m[i]->matrix_bytes == 0)
                continue;
            p.slot_bytes += m[i]->matrix_bytes;
            p.layout += std::format("{}{}", p.layout.empty() ? "" : "/", quant_info(m[i]->type)->name);
        }
        auto it = std::find_if(pools.begin(), pools.end(),
                               [&](const PoolPlan& q) { return q.shapes == p.shapes && q.n_expert == p.n_expert; });
        if (it == pools.end())
            it = pools.insert(pools.end(), std::move(p));
        it->layers.push_back(l);
        it->max_top_k = std::max(it->max_top_k, std::max(1, b.top_k));
    }
    return pools;
}

// floor(a * b / c) using exact 128-bit intermediate arithmetic.
size_t mul_div(size_t a, size_t b, size_t c) {
    if (c == 0)
        fatal("MoeExecutor: pool split division by zero ({} x {} / 0)", a, b);
    __extension__ using u128 = unsigned __int128;
    const u128 q = (u128(a) * u128(b)) / u128(c);
    if (q > std::numeric_limits<size_t>::max())
        fatal("MoeExecutor: pool split overflows size_t ({} x {} / {})", a, b, c);
    return size_t(q);
}

// Minimum slots per pool: covers any single small decode/verify call (W <= 8) without slicing while avoiding
// pinning a full layer per quant pool on mixed-quant models.
int pool_floor_slots(const PoolPlan& p) {
    return std::min(p.n_expert, std::max(64, p.max_top_k * 8));
}

size_t pool_floor_bytes(const PoolPlan& p) {
    return checked_mul(size_t(pool_floor_slots(p)), p.slot_bytes, "the cache floor");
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

// Reserves each pool's floor slots, then splits any remaining budget proportionally by each pool's remaining
// uncached expert bytes ((cap - floor_slots) * slot_bytes), rounded down to whole slots and clamped to [floor, cap].
Result<std::vector<int>> split_pool_slots(const std::vector<PoolPlan>& plans, size_t cache_bytes,
                                          const std::vector<int>* max_slots_cap) {
    const size_t floor_total = cache_floor_from_plans(plans);
    if (cache_bytes < floor_total) {
        return make_error("MoeExecutor: an expert cache of {} B is below the floor ({} B across {} pools)", cache_bytes,
                          floor_total, plans.size());
    }
    const size_t n = plans.size();
    std::vector<int> out(n, 0);
    std::vector<size_t> caps(n, 0);
    std::vector<size_t> uncached_bytes(n, 0);
    size_t total_rem = 0;

    for (size_t pi = 0; pi < n; ++pi) {
        const PoolPlan& plan = plans[pi];
        const size_t experts = checked_mul(plan.layers.size(), size_t(plan.n_expert), "the pool's expert count");
        if (experts > size_t(std::numeric_limits<int32_t>::max()))
            return make_error("MoeExecutor: pool {} has {} experts, more than int32 keys hold", plan.layout, experts);
        const size_t cap = max_slots_cap ? std::min(size_t((*max_slots_cap)[pi]), experts) : experts;
        const size_t floor_s = std::min(size_t(pool_floor_slots(plan)), cap);
        out[pi] = int(floor_s);
        caps[pi] = cap;
        uncached_bytes[pi] = cap > floor_s ? checked_mul(cap - floor_s, size_t(plan.slot_bytes), "uncached bytes") : 0;
        if (__builtin_add_overflow(total_rem, uncached_bytes[pi], &total_rem))
            return make_error("MoeExecutor: total uncached expert bytes overflow size_t");
    }

    const size_t extra_bytes = cache_bytes - floor_total;
    if (total_rem > 0 && extra_bytes > 0) {
        for (size_t pi = 0; pi < n; ++pi) {
            if (uncached_bytes[pi] == 0)
                continue;
            const size_t share_bytes =
                extra_bytes >= total_rem ? uncached_bytes[pi] : mul_div(extra_bytes, uncached_bytes[pi], total_rem);
            const size_t add = std::min(share_bytes / size_t(plans[pi].slot_bytes), caps[pi] - size_t(out[pi]));
            out[pi] += int(add);
        }
    }
    return out;
}

size_t chunks_for_slots(const std::vector<PoolPlan>& plans, const std::vector<int>& slots, size_t chunk_bytes) {
    size_t total = 0;
    for (size_t pi = 0; pi < plans.size(); ++pi) {
        for (const MatrixShape& sh : plans[pi].shapes) {
            if (!sh.present)
                continue;
            total += ceil_div(matrix_array_bytes(size_t(slots[pi]), sh), chunk_bytes);
        }
    }
    return total;
}


CallScratch bind_call_scratch(std::byte* base, const CallScratchLayout& lay) {
    return {
        .gate_buf = reinterpret_cast<float*>(base + lay.gate),
        .up_buf = reinterpret_cast<float*>(base + lay.up),
        .act_buf = reinterpret_cast<float*>(base + lay.act),
        .routed_buf = reinterpret_cast<float*>(base + lay.routed),
        .slot_ids = reinterpret_cast<int32_t*>(base + lay.ids),
        .hit_slot_ids = reinterpret_cast<int32_t*>(base + lay.hit_ids),
        .miss_slot_ids = reinterpret_cast<int32_t*>(base + lay.miss_ids),
        .x_q8_1 = base + lay.x_q8_1,
        .x_q8_1_bytes = lay.x_q8_1_bytes,
        .ws = base + lay.ws,
        .ws_bytes = lay.ws_bytes,
    };
}

Result<CallScratchLayout> plan_call_scratch(const ExpertStore& store, const std::vector<PoolPlan>& plans,
                                            const std::vector<int>& max_slots, int max_tokens, bool alias_routed) {
    if (max_tokens <= 0)
        return make_error("MoeExecutor: max_tokens ({}) must be positive", max_tokens);
    const int eff_tokens = std::min(max_tokens, kMaxMoeCallTokens);
    size_t max_half_gu_bytes = 0;
    size_t max_routed_bytes = 0;
    size_t max_routes = 0;
    size_t x_q8_1_bytes = 0;
    size_t ws_bytes = 0;
    bool needs_second_gu_half = false;
    for (size_t pi = 0; pi < plans.size(); ++pi) {
        const PoolPlan& plan = plans[pi];
        // Streamed prefill uses plan.n_expert matrices, while cached runs use max_slots[pi].
        const int n_matrices = std::max(max_slots[pi], plan.n_expert);
        for (int l : plan.layers) {
            const ExpertStore::LayerBanks& b = store.host_banks(l);
            if (!b.ungated)
                needs_second_gu_half = true;
            const size_t n_rows = checked_mul(size_t(eff_tokens), size_t(b.top_k), "the route count");
            const size_t n_ff = size_t(b.down.n_in);
            max_half_gu_bytes = std::max(max_half_gu_bytes, checked_mul(n_rows, n_ff * sizeof(float), "gate_buf"));
            max_routed_bytes =
                std::max(max_routed_bytes, checked_mul(n_rows, size_t(b.down.n_out) * sizeof(float), "routed_buf"));
            max_routes = std::max(max_routes, n_rows);
            for (const kernels::BankView* v : {&b.gate, &b.up, &b.gate_up}) {
                if (v->matrix_bytes > 0) {
                    x_q8_1_bytes = std::max(x_q8_1_bytes, kernels::q8_1_bytes(v->n_in, eff_tokens));
                    ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(
                                                      v->type, v->n_in, n_matrices, plan.n_expert, eff_tokens, b.top_k));
                }
            }
            ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(b.down.type, b.down.n_in, n_matrices,
                                                                              plan.n_expert, eff_tokens, b.top_k,
                                                                              true));
        }
    }
    if (max_routes > size_t(std::numeric_limits<int32_t>::max()))
        return make_error("MoeExecutor: {} routes per call exceed int32", max_routes);

    CallScratchLayout lay;
    Carver carve;
    // gate_buf and up_buf are contiguous (fused gate_up writes [n_rows, 2 * n_ff] starting at gate_buf) and die before
    // down projection writes routed_buf, so routed_buf aliases the same region. An all-ungated model only needs one
    // half (up feeds the activation directly).
    const size_t half_gu_aligned = ceil_div(max_half_gu_bytes, kAlignBytes) * kAlignBytes;
    const size_t gu_halves = needs_second_gu_half ? size_t(2) : size_t(1);
    const size_t gu_bytes = checked_mul(gu_halves, half_gu_aligned, "gate_up");
    if (alias_routed) {
        lay.gate = carve.take(std::max(gu_bytes, max_routed_bytes));
        lay.up = needs_second_gu_half ? lay.gate + half_gu_aligned : lay.gate;
        lay.routed = lay.gate;
    } else {
        // Two-phase decode keeps Phase 0 routed_buf alive while Phase 1 runs gate/up on fetched misses.
        lay.gate = carve.take(gu_bytes);
        lay.up = needs_second_gu_half ? lay.gate + half_gu_aligned : lay.gate;
        lay.routed = carve.take(max_routed_bytes);
    }
    lay.act = carve.take(max_half_gu_bytes);
    lay.ids = carve.take(max_routes * sizeof(int32_t));
    lay.hit_ids = carve.take(max_routes * sizeof(int32_t));
    lay.miss_ids = carve.take(max_routes * sizeof(int32_t));
    lay.x_q8_1_bytes = std::max(x_q8_1_bytes, kAlignBytes);
    lay.x_q8_1 = carve.take(lay.x_q8_1_bytes);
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
        offsets[i] = carve.take(matrix_array_bytes(size_t(plan.n_expert), plan.shapes[i]));
    }
    return {offsets, carve.total};
}

size_t max_stream_layer_bytes(const std::vector<PoolPlan>& plans) {
    size_t best = 0;
    for (const PoolPlan& p : plans)
        best = std::max(best, plan_stream_layer(p).second);
    return best;
}


Result<ScratchLayout> plan_scratch_layout(const ExpertStore& store, int max_decode_tokens, size_t max_cache_bytes) {
    if (max_decode_tokens <= 0)
        return make_error("MoeExecutor::create: max_tokens ({}) must be positive", max_decode_tokens);
    ScratchLayout lay;
    lay.plans = plan_pools(store);
    if (lay.plans.empty())
        return make_error("MoeExecutor::create: ExpertStore has no layers");
    AM_TRY(const std::vector<int> max_slots, split_pool_slots(lay.plans, max_cache_bytes));
    AM_TRY(lay.decode, plan_call_scratch(store, lay.plans, max_slots, max_decode_tokens, /*alias_routed=*/false));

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
        pool.policy = carve.take(sizeof(int32_t));
        pool.last_seen_step = carve.take(keys * sizeof(uint64_t));
        pool.fetch_credit_q16 = carve.take(lay.plans[pi].layers.size() * sizeof(uint32_t));
        pool.scales = carve.take(4 * keys * sizeof(float));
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


} // namespace moe_detail

using namespace moe_detail;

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


} // namespace am
