#include "gpu/device.h"
#include "kernels/activations.h"
#include "kernels/moe_combine.h"
#include "runtime/moe_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace am {

using namespace moe_detail;

Status MoeExecutor::Impl::ensure_prefill_mailbox(int n_tokens, cudaStream_t stream) {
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


Status MoeExecutor::attach_cpu_pool(CpuMoePool* pool) {
    if (impl_->cpu_pool != nullptr) {
        impl_->cpu_pool->bind_prefill_mailbox(nullptr);
        impl_->cpu_pool->bind_mailbox(nullptr, {});
        impl_->cpu_pool = nullptr;
    }
    if (pool == nullptr) {
        impl_->decode_use_cpu = false;
        impl_->routed_use_cpu = false;
        impl_->step_cpu_active = false;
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


void MoeExecutor::set_decode_use_cpu(bool use_cpu) {
    impl_->decode_use_cpu = use_cpu && impl_->cpu_pool != nullptr;
}

void MoeExecutor::begin_decode_step(uint64_t step_seq, bool use_cpu) {
    impl_->decode_step_seq = step_seq;
    impl_->step_cpu_active = use_cpu && impl_->cpu_pool != nullptr;
    if (impl_->mailbox != nullptr)
        impl_->mailbox->step_seq = step_seq;
    if (impl_->prefill_mailbox != nullptr)
        impl_->prefill_mailbox->step_seq = step_seq;
    if (impl_->step_cpu_active)
        impl_->cpu_pool->begin_step(step_seq);
}

void MoeExecutor::end_decode_step() {
    impl_->step_cpu_active = false;
    if (impl_->cpu_pool != nullptr)
        impl_->cpu_pool->end_step();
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
        impl_->run_streamed(layer, x, topk_ids, topk_weights, n_tokens, out, stream, shared_out, shared_gate_logits,
                            shared_gate_stride, xq, sc);
        return;
    }

    // Path 1 (on-demand: n_rows < n_expert, demote=false) and Path 2 (routed prefill: n_rows >= n_expert, demote=true).
    const bool demote = n_rows >= pool.n_expert;
    const bool has_db = impl_->cpu_pool != nullptr && size_t(layer) < impl_->done_dbs.size() &&
                        impl_->done_dbs[size_t(layer)].has_value();
    const bool decode_cpu =
        !demote && impl_->decode_use_cpu && has_db && n_tokens <= impl_->max_decode_tokens && impl_->mailbox != nullptr;
    // Routed CPU offload requires an active begin_decode_step(..., true) bracket so CpuMoePool and its watchdog are
    // armed, and a single pass per layer (not the two-half prefill pipeline, which runs each layer twice per step_seq).
    const bool routed_cpu =
        demote && impl_->routed_use_cpu && impl_->step_cpu_active && !impl_->prefill_serial && has_db;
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
    if (l.n_copies > 0)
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
