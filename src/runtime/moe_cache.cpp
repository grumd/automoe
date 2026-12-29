#include "gpu/device.h"
#include "runtime/moe_internal.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <numeric>
#include <utility>

namespace am {

using namespace moe_detail;

namespace {

// Low-residency pools (< 65%) benefit from frequency-gated admission + non-evicting overflow slots;
// high-residency pools (>= 65%, e.g. Qwen4) stay on pure LRU.
constexpr double kLfuResidencyThreshold = 0.65;

kernels::EvictionPolicy select_eviction_policy(int n_slots, int n_layers, int n_expert) {
    const double total = double(std::max(1, n_layers)) * double(std::max(1, n_expert));
    return (double(n_slots) / total) < kLfuResidencyThreshold ? kernels::EvictionPolicy::LfuGate
                                                              : kernels::EvictionPolicy::Lru;
}

} // namespace

Result<std::unique_ptr<MoeExecutor::Impl>> MoeExecutor::Impl::create(ExpertStore& store,
                                                                     std::optional<gpu::ChunkPool> owned_pool,
                                                                     gpu::ChunkPool* chunk_pool, int max_decode_tokens,
                                                                     size_t max_cache_bytes, size_t initial_cache_bytes,
                                                                     int max_prefill_tokens, const CpuInfo* upload_cpu,
                                                                     bool populate_vram) {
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
    const bool vram_resident = !store.is_pinned();
    std::vector<std::pair<int, std::array<void*, 4>>> upload_dsts;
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

        const size_t keys = size_t(pool.n_layers) * size_t(pool.n_expert);
        if (vram_resident && populate_vram && size_t(pool.n_slots) != keys)
            return make_error("MoeExecutor::create: VRAM-resident pool {} needs {} slots for 100% residency, got {}",
                              pool.layout, keys, pool.n_slots);

        const auto m = matrices(store.host_banks(plan.layers[0]));
        std::array<void*, 4> slot_data{};
        for (size_t i = 0; i < m.size(); ++i) {
            if (m[i]->matrix_bytes == 0)
                continue;
            // Each slot array keeps its matrices' zero tail after the last slot; the rest of a freshly mapped
            // chunk is zero and a slot only ever holds an expert of the array's type, so every matrix's tail
            // decodes to finite values (kernels.h).
            const size_t max_mat_bytes = matrix_array_bytes(size_t(pool.max_slots), shape_of(*m[i]));
            const size_t init_mat_bytes = matrix_array_bytes(size_t(pool.n_slots), shape_of(*m[i]));
            AM_TRY(auto vb, gpu::VirtualBuffer::reserve(*impl->chunk_pool, max_mat_bytes, {device}));
            AM_CHECK(vb.resize(init_mat_bytes));
            if (vram_resident && !populate_vram) {
                gpu::memset_async(vb.data(), 0, init_mat_bytes, init);
            } else if (vram_resident && populate_vram) {
                const size_t data_bytes = size_t(pool.n_slots) * m[i]->matrix_bytes;
                if (init_mat_bytes > data_bytes)
                    gpu::memset_async(static_cast<std::byte*>(vb.data()) + data_bytes, 0, init_mat_bytes - data_bytes,
                                      init);
            }
            slot_data[i] = vb.data();
            pool.vbufs[i].emplace(std::move(vb));
            pool.slots[i] = *m[i];
            pool.slots[i].data = slot_data[i];
            pool.slots[i].n_matrices = pool.max_slots;
        }

        pool.n_slots_dev = reinterpret_cast<int32_t*>(base + off.n_slots);
        pool.policy_dev = reinterpret_cast<int32_t*>(base + off.policy);
        pool.policy = select_eviction_policy(pool.n_slots, pool.n_layers, pool.n_expert);
        pool.tables = {reinterpret_cast<int32_t*>(base + off.slot_of),
                       reinterpret_cast<int32_t*>(base + off.owner),
                       reinterpret_cast<uint64_t*>(base + off.usage),
                       reinterpret_cast<uint64_t*>(base + off.step),
                       pool.n_slots_dev,
                       reinterpret_cast<uint64_t*>(base + off.last_seen_step),
                       reinterpret_cast<uint32_t*>(base + off.fetch_credit_q16),
                       pool.policy_dev};
        if (vram_resident) {
            std::vector<int32_t> slot_of(keys);
            for (size_t s = 0; s < keys; ++s)
                slot_of[s] = int32_t(s % size_t(pool.n_slots));
            std::vector<int32_t> owner(size_t(pool.n_slots));
            std::iota(owner.begin(), owner.end(), 0);
            std::vector<uint64_t> usage(size_t(pool.n_slots), 1);
            gpu::copy_async(pool.tables.slot_of, slot_of.data(), keys * sizeof(int32_t), init);
            gpu::copy_async(pool.tables.owner, owner.data(), size_t(pool.n_slots) * sizeof(int32_t), init);
            gpu::copy_async(pool.tables.usage, usage.data(), size_t(pool.n_slots) * sizeof(uint64_t), init);
            init.sync();
        } else {
            gpu::memset_async(pool.tables.slot_of, 0xff, keys * sizeof(int32_t), init);
            gpu::memset_async(pool.tables.owner, 0xff, size_t(pool.max_slots) * sizeof(int32_t), init);
        }
        // Initialize *step = kPrefillUsage (1) so decode steps stamp >= 2, above demoted prefill fetches.
        gpu::copy_async(pool.tables.step, &init_step, sizeof(uint64_t), init);
        static_assert(sizeof(pool.n_slots) == sizeof(int32_t));
        gpu::copy_async(pool.n_slots_dev, &pool.n_slots, sizeof(int32_t), init);
        const int32_t pol_i32 = int32_t(pool.policy);
        gpu::copy_async(pool.policy_dev, &pol_i32, sizeof(int32_t), init);

        for (size_t k = 0; k < plan.layers.size(); ++k) {
            MoeExecutor::Impl::Layer& layer = impl->layers[size_t(plan.layers[k])];
            layer.pool = int(pi);
            layer.pool_layer = int(k);
            const ExpertStore::LayerBanks& banks = store.host_banks(plan.layers[k]);
            const auto lm = matrices(banks);
            std::array<void*, 4> layer_dst{};
            for (size_t i = 0; i < lm.size(); ++i) {
                if (lm[i]->matrix_bytes == 0)
                    continue;
                if (lm[i]->data != nullptr)
                    layer.copies[size_t(layer.n_copies++)] = {lm[i]->data, slot_data[i], lm[i]->matrix_bytes};
                if (banks.host_scales[i] != nullptr) {
                    const size_t n = size_t(pool.n_expert);
                    float* scales = reinterpret_cast<float*>(base + off.scales) + (4 * k + i) * n;
                    gpu::copy_async(scales, banks.host_scales[i], n * sizeof(float), init);
                    layer.scales[i] = scales;
                }
                if (vram_resident && populate_vram)
                    layer_dst[i] = static_cast<std::byte*>(slot_data[i]) +
                                   size_t(k) * size_t(pool.n_expert) * lm[i]->matrix_bytes;
            }
            if (vram_resident && populate_vram)
                upload_dsts.emplace_back(plan.layers[k], layer_dst);
        }
    }
    init.sync();
    if (vram_resident && populate_vram) {
        const CpuInfo fallback_cpu = upload_cpu ? *upload_cpu : detect_cpu();
        AM_CHECK(store.upload_to_vram(device, upload_dsts, fallback_cpu, init.get()));
    }

    // Ordered list of MoE layers and per-layer next pointer for N+1 streamed prefetch.
    for (int l = 0; l < store.layer_end(); ++l) {
        if (store.has_layer(l)) {
            impl->layers[size_t(l)].moe_ordinal = int(impl->moe_layers.size());
            impl->moe_layers.push_back(l);
        }
    }
    for (size_t i = 0; i + 1 < impl->moe_layers.size(); ++i)
        impl->layers[size_t(impl->moe_layers[i])].next_moe_layer = impl->moe_layers[i + 1];

    // Reserve elastic VirtualBuffers for prefill scratch and the 2-layer streaming double buffer (0 mapped initially).
    if (prefill_scratch_va_bytes > 0) {
        AM_TRY(auto vb, gpu::VirtualBuffer::reserve(*impl->chunk_pool, prefill_scratch_va_bytes, {device}));
        impl->prefill_scratch_vb.emplace(std::move(vb));
    }
    if (max_prefill_tokens > 0) {
        AM_TRY(auto se, gpu::Event::create(device, /*timing=*/false));
        impl->serial_event.emplace(std::move(se));
    }
    if (store.is_pinned()) {
        AM_TRY(auto fs, gpu::Stream::create(device));
        AM_TRY(auto cd, gpu::Event::create(device, /*timing=*/false));
        AM_TRY(auto fd, gpu::Event::create(device, /*timing=*/false));
        impl->fetch_stream.emplace(std::move(fs));
        impl->classify_done.emplace(std::move(cd));
        impl->fetch_done.emplace(std::move(fd));
    }
    if (store.is_pinned() && max_prefill_tokens > 0 && stream_layer > 0) {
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

        // Pinned host snapshot of slot_of/owner/usage + per-layer expert pointer tables for miss-only DMA streaming.
        Carver host_carve;
        std::vector<size_t> slot_of_offs(impl->pools.size());
        std::vector<size_t> owner_offs(impl->pools.size());
        std::vector<size_t> usage_offs(impl->pools.size());
        int max_e = 0;
        for (size_t pi = 0; pi < impl->pools.size(); ++pi) {
            const Pool& p = impl->pools[pi];
            max_e = std::max(max_e, p.n_expert);
            slot_of_offs[pi] = host_carve.take(size_t(p.n_layers) * size_t(p.n_expert) * sizeof(int32_t));
            owner_offs[pi] = host_carve.take(size_t(p.max_slots) * sizeof(int32_t));
            usage_offs[pi] = host_carve.take(size_t(p.max_slots) * sizeof(uint64_t));
        }
        impl->stream_max_expert = max_e;
        const size_t total_offs = checked_mul(impl->moe_layers.size() * size_t(4), size_t(max_e), "stream offsets");
        const size_t offs_bytes = checked_mul(total_offs, sizeof(int64_t), "stream offsets bytes");
        const size_t offs_off = host_carve.take(offs_bytes);
        AM_TRY(auto hbuf, gpu::PinnedBuffer::create(host_carve.total));
        auto* hbase = static_cast<std::byte*>(hbuf.host());
        for (size_t pi = 0; pi < impl->pools.size(); ++pi) {
            impl->pools[pi].stream_slot_of = reinterpret_cast<int32_t*>(hbase + slot_of_offs[pi]);
            impl->pools[pi].stream_owner = reinterpret_cast<int32_t*>(hbase + owner_offs[pi]);
            impl->pools[pi].stream_usage = reinterpret_cast<uint64_t*>(hbase + usage_offs[pi]);
        }
        impl->stream_offsets_host = reinterpret_cast<int64_t*>(hbase + offs_off);
        impl->stream_host_buf.emplace(std::move(hbuf));

        AM_TRY(auto dbuf, gpu::DeviceBuffer::create(device, offs_bytes));
        impl->stream_offsets_dev = reinterpret_cast<int64_t*>(dbuf.data());
        impl->stream_offsets_dev_buf.emplace(std::move(dbuf));
        impl->stream_layer_buf.assign(impl->moe_layers.size(), -1);
        impl->stream_layer_uploaded.assign(impl->moe_layers.size(), 0);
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

    log_info("expert cache: {:.2f} GiB requested / {:.2f} GiB actual in {} pools ({:.2f} GiB mapped), floor {:.2f} "
             "GiB, tables/scratch {:.0f} MiB",
             gib(initial_cache_bytes), gib(impl->cache_bytes), lay.plans.size(), gib(needed_chunks * impl->chunk_bytes),
             gib(cache_floor_from_plans(lay.plans)), double(lay.total) / double(1 << 20));
    for (size_t pi = 0; pi < lay.plans.size(); ++pi) {
        const MoeExecutor::Impl::Pool& pool = impl->pools[pi];
        const size_t experts = size_t(pool.n_layers) * size_t(pool.n_expert);
        log_info("expert cache: pool {}: layers {}, {} slots (max {}) x {} B = {:.2f} GiB, {:.1f}% of its {} experts",
                 pool.layout, layer_ranges(lay.plans[pi].layers), pool.n_slots, pool.max_slots,
                 lay.plans[pi].slot_bytes, gib(uint64_t(pool.n_slots) * lay.plans[pi].slot_bytes),
                 100.0 * double(pool.n_slots) / double(experts), experts);
    }
    return impl;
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
                                        size_t max_cache_bytes, size_t initial_cache_bytes, int max_prefill_tokens,
                                        const CpuInfo* upload_cpu, bool populate_vram) {
    AM_TRY(auto impl, Impl::create(store, std::nullopt, &pool, max_decode_tokens, max_cache_bytes, initial_cache_bytes,
                                   max_prefill_tokens, upload_cpu, populate_vram));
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


Status MoeExecutor::resize_prefill(int max_tokens, bool need_stream_buf) {
    if (max_tokens < 0)
        return make_error("MoeExecutor::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (max_tokens > impl_->max_decode_tokens && max_tokens > impl_->max_prefill_tokens)
        return make_error("MoeExecutor::resize_prefill: max_tokens ({}) exceeds VA limit ({})", max_tokens,
                          impl_->max_prefill_tokens);
    if (need_stream_buf && !impl_->stream_vb)
        return make_error("MoeExecutor::resize_prefill: streaming double buffer was not reserved");

    gpu::set_device(impl_->device);
    // Always fence copy_stream and fetch_stream before unmapping or changing prefill buffers.
    if (impl_->fetch_stream)
        impl_->fetch_stream->sync();
    impl_->fetch_pending = false;
    impl_->prepared_layer = -1;
    if (impl_->copy_stream)
        impl_->copy_stream->sync();
    impl_->stream_active = false;
    impl_->stream_snapshot_valid = false;
    impl_->stream_bracketed = false;
    impl_->active_span_stream = false;
    impl_->active_span_layer = -1;
    impl_->active_ready_waited = false;
    impl_->active_cpu_layer = -1;
    impl_->active_cpu_dispatched = false;
    std::fill(impl_->stream_layer_buf.begin(), impl_->stream_layer_buf.end(), -1);
    std::fill(impl_->stream_layer_uploaded.begin(), impl_->stream_layer_uploaded.end(), uint8_t(0));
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
    if (!impl_->store->is_pinned())
        return make_error("MoeExecutor::resize: cannot resize VRAM-resident experts without a pinned ExpertStore");

    const size_t dst_chunks = chunks_for_slots(impl_->plans, new_slots, impl_->chunk_bytes);
    if (dst_chunks > cur_chunks && dst_chunks - cur_chunks > impl_->chunk_pool->free_chunks())
        return make_error("MoeExecutor::resize({}): needs {} more chunks, pool has {} free", target_cache_bytes,
                          dst_chunks - cur_chunks, impl_->chunk_pool->free_chunks());

    gpu::set_device(impl_->device);
    if (impl_->fetch_stream)
        impl_->fetch_stream->sync();
    impl_->fetch_pending = false;
    impl_->prepared_layer = -1;
    if (impl_->copy_stream)
        impl_->copy_stream->sync();
    impl_->stream_snapshot_valid = false;
    impl_->stream_bracketed = false;
    impl_->active_span_stream = false;
    impl_->active_span_layer = -1;
    impl_->active_ready_waited = false;
    impl_->active_cpu_layer = -1;
    impl_->active_cpu_dispatched = false;
    std::fill(impl_->stream_layer_buf.begin(), impl_->stream_layer_buf.end(), -1);
    std::fill(impl_->stream_layer_uploaded.begin(), impl_->stream_layer_uploaded.end(), uint8_t(0));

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
                AM_CHECK(p.vbufs[mi]->resize(matrix_array_bytes(size_t(new_s), shape_of(p.slots[mi]))));
        }
        p.n_slots = new_s;
        if (!impl_->policy_locked) {
            const kernels::EvictionPolicy new_pol = select_eviction_policy(p.n_slots, p.n_layers, p.n_expert);
            if (new_pol != p.policy) {
                p.policy = new_pol;
                const int32_t pol_i32 = int32_t(new_pol);
                gpu::copy_async(p.policy_dev, &pol_i32, sizeof(int32_t), stream);
                gpu::sync_stream(stream);
            }
        }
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
            const size_t old_bytes = matrix_array_bytes(size_t(old_s), shape_of(p.slots[mi]));
            const Status st = p.vbufs[mi]->resize(matrix_array_bytes(size_t(new_s), shape_of(p.slots[mi])));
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
            if (!impl_->policy_locked) {
                const kernels::EvictionPolicy new_pol = select_eviction_policy(p.n_slots, p.n_layers, p.n_expert);
                if (new_pol != p.policy) {
                    p.policy = new_pol;
                    const int32_t pol_i32 = int32_t(new_pol);
                    gpu::copy_async(p.policy_dev, &pol_i32, sizeof(int32_t), stream);
                }
            }
        }
        gpu::sync_stream(stream);
    }

    impl_->update_cache_bytes();
    return {};
}


} // namespace am
