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
    impl_->routed_cpu_layer_seq.assign(impl_->layers.size(), 0);
    if (impl_->mailbox != nullptr)
        impl_->mailbox->step_seq = step_seq;
    if (impl_->prefill_mailbox != nullptr)
        impl_->prefill_mailbox->step_seq = step_seq;
    if (impl_->step_cpu_active)
        impl_->cpu_pool->begin_step(step_seq);
}

void MoeExecutor::begin_prefill_step(uint64_t step_seq, bool use_cpu, int n_tokens, cudaStream_t stream) {
    impl_->decode_step_seq = step_seq;
    impl_->step_cpu_active = use_cpu && impl_->cpu_pool != nullptr;
    impl_->routed_cpu_layer_seq.assign(impl_->layers.size(), 0);
    if (impl_->step_cpu_active && n_tokens > 0) {
        if (Status st = impl_->ensure_prefill_mailbox(std::min(n_tokens, kMaxMoeCallTokens), stream); !st)
            fatal("MoeExecutor::begin_prefill_step: failed to allocate prefill CPU mailbox: {}", st.error().message);
    }
    if (impl_->prefill_mailbox != nullptr)
        impl_->prefill_mailbox->step_seq = step_seq;
    if (impl_->step_cpu_active)
        impl_->cpu_pool->begin_prefill_step();
}

void MoeExecutor::end_decode_step() {
    impl_->step_cpu_active = false;
    impl_->prepared_layer = -1;
    if (impl_->fetch_pending && impl_->fetch_stream) {
        impl_->fetch_stream->sync();
        impl_->fetch_pending = false;
    }
    if (impl_->cpu_pool != nullptr)
        impl_->cpu_pool->end_step();
}

void MoeExecutor::begin_decode_forward(cudaStream_t stream) {
    impl_->prepared_layer = -1;
    if (impl_->fetch_pending) {
        impl_->fetch_done->make_wait(stream);
        impl_->fetch_pending = false;
    }
    impl_->decode_async_bracket = true;
}

void MoeExecutor::end_decode_forward(cudaStream_t stream) {
    impl_->prepared_layer = -1;
    if (impl_->fetch_pending) {
        impl_->fetch_done->make_wait(stream);
        impl_->fetch_pending = false;
    }
    impl_->decode_async_bracket = false;
}

bool MoeExecutor::can_prepare_decode(int layer, int64_t n_tokens) const {
    if (n_tokens <= 0 || n_tokens > impl_->max_decode_tokens || n_tokens > kMaxMoeCallTokens)
        return false;
    if (layer < 0 || size_t(layer) >= impl_->layers.size())
        return false;
    const Impl::Layer& l = impl_->layers[size_t(layer)];
    if (l.pool < 0 || !impl_->store->has_layer(layer))
        return false;
    if (impl_->active_span_stream || impl_->stream_active || impl_->prefill_serial)
        return false;
    if (!impl_->fetch_stream.has_value())
        return false;
    const bool will_stream = !impl_->force_routed && impl_->stream_buf_mapped &&
                             (impl_->force_streamed || n_tokens > impl_->stream_cutoff);
    if (will_stream)
        return false;
    const Impl::Pool& pool = impl_->pools[size_t(l.pool)];
    const int top_k = impl_->store->host_banks(layer).top_k;
    const int64_t routes = n_tokens * int64_t(top_k);
    return routes < pool.n_expert && routes <= pool.n_slots;
}

void MoeExecutor::prepare_decode(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights,
                                 int64_t n_tokens, cudaStream_t stream) {
    if (!can_prepare_decode(layer, n_tokens))
        fatal("MoeExecutor::prepare_decode: layer {} with n_tokens {} is not eligible for decode overlap", layer,
              n_tokens);
    impl_->policy_locked = true;
    // Join any prior background fetch before mutating impl_->fetch.
    if (impl_->fetch_pending) {
        impl_->fetch_done->make_wait(stream);
        impl_->fetch_pending = false;
    }
    const CallScratch& sc = impl_->decode_scratch;
    const ExpertStore::LayerBanks& b = impl_->store->host_banks(layer);
    const Impl::Layer& l = impl_->layers[size_t(layer)];
    const Impl::Pool& pool = impl_->pools[size_t(l.pool)];
    const int64_t n_rows = n_tokens * b.top_k;
    const int64_t n_embd = b.down.n_out;
    const bool has_db = impl_->cpu_pool != nullptr && size_t(layer) < impl_->done_dbs.size() &&
                        impl_->done_dbs[size_t(layer)].has_value();
    const bool decode_cpu = impl_->decode_use_cpu && has_db && impl_->mailbox != nullptr;
    const bool two_phase = decode_cpu && l.n_copies > 0;

    kernels::ExpertSplitParams split{};
    if (decode_cpu) {
        split = {
            .fetch_share_q16 = impl_->fetch_share_q16,
            .mailbox = impl_->mailbox,
            .done_doorbell_ptr = impl_->done_dbs[size_t(layer)]->ptr(),
            .x = x,
            .topk_weights = topk_weights,
            .n_tokens = int(n_tokens),
            .n_embd = int(n_embd),
            .layer = layer,
            .rank_by_frequency = false,
            .hit_slot_ids = two_phase ? sc.hit_slot_ids : nullptr,
            .miss_slot_ids = two_phase ? sc.miss_slot_ids : nullptr,
        };
    }

    kernels::expert_cache_classify(pool.tables, l.pool_layer, pool.n_expert, topk_ids, int(n_rows), sc.slot_ids,
                                   impl_->fetch, impl_->stats + size_t(layer) * 3, stream, /*demote=*/false,
                                   decode_cpu ? &split : nullptr);
    if (l.n_copies > 0) {
        impl_->classify_done->record(stream);
        impl_->classify_done->make_wait(*impl_->fetch_stream);
        // Limit side-stream CTAs so concurrent mixer/shared-expert/Phase-0 kernels keep SMs while PCIe stays saturated.
        const int async_blocks = decode_cpu ? std::min(8, impl_->fetch_blocks) : std::min(32, impl_->fetch_blocks);
        kernels::expert_cache_fetch(l.copies.data(), l.n_copies, impl_->fetch, async_blocks,
                                    impl_->fetch_stream->get());
        impl_->fetch_done->record(*impl_->fetch_stream);
        impl_->fetch_pending = true;
    }

    impl_->prepared_layer = layer;
    impl_->prepared_n_tokens = n_tokens;
    impl_->prepared_use_cpu = decode_cpu;
    impl_->prepared_two_phase = two_phase;
}

void MoeExecutor::run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
                      float* out, cudaStream_t stream, const float* shared_out, const float* shared_gate_logits,
                      int64_t shared_gate_stride, kernels::Q8_1Activations* xq, int64_t cpu_token_offset) {
    if (n_tokens == 0)
        return;
    impl_->policy_locked = true;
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

    // Path 3: Streamed double-buffered prefill (N+1 prefetch on copy_stream with miss-only H2D DMA).
    // Never mutates the decode expert cache tables.
    // Active union span: the model's per-span routing prepass selected the experts fetched for this layer.
    if (impl_->active_span_stream && impl_->active_span_layer == layer) {
        impl_->run_active_span_layer(layer, x, topk_ids, topk_weights, n_tokens, out, stream, shared_out,
                                     shared_gate_logits, shared_gate_stride, xq, sc, cpu_token_offset);
        return;
    }
    if (!impl_->force_routed && impl_->stream_buf_mapped &&
        (impl_->force_streamed || n_tokens > impl_->stream_cutoff)) {
        impl_->run_streamed(layer, x, topk_ids, topk_weights, n_tokens, out, stream, shared_out, shared_gate_logits,
                            shared_gate_stride, xq, sc);
        return;
    }

    // Path 1 (on-demand: n_rows < n_expert, demote=false) and Path 2 (routed prefill: n_rows >= n_expert, demote=true).
    const bool is_prepared = impl_->prepared_layer == layer;
    if (is_prepared) {
        if (n_tokens != impl_->prepared_n_tokens)
            fatal("MoeExecutor::run: prepared layer {} has n_tokens {}, got {}", layer, impl_->prepared_n_tokens,
                  n_tokens);
        impl_->prepared_layer = -1;
    } else {
        impl_->prepared_layer = -1;
        if (impl_->fetch_pending) {
            impl_->fetch_done->make_wait(stream);
            impl_->fetch_pending = false;
        }
    }
    // Slice calls whose routes exceed live pool slots so every classify call satisfies n_active <= n_slots.
    // VRAM-resident pools (including warm-up temp_moe) pre-map all experts with 0 misses, so no slicing or demotion.
    const bool vram_resident = !impl_->store->is_pinned();
    const int64_t slice_cap = (!vram_resident && pool.n_slots < pool.n_expert)
                                  ? std::max<int64_t>(1, int64_t(pool.n_slots) / top_k)
                                  : int64_t(kMaxMoeCallTokens);
    const bool demote = (is_prepared || vram_resident) ? false : (n_rows > pool.n_slots || n_rows >= pool.n_expert);
    const bool has_db = impl_->cpu_pool != nullptr && size_t(layer) < impl_->done_dbs.size() &&
                        impl_->done_dbs[size_t(layer)].has_value();
    const bool decode_cpu = is_prepared ? impl_->prepared_use_cpu
                                        : (!demote && impl_->decode_use_cpu && has_db &&
                                           n_tokens <= impl_->max_decode_tokens && impl_->mailbox != nullptr);
    // Routed CPU offload requires an active begin_prefill_step / begin_decode_step(..., true) bracket so CpuMoePool
    // workers are awake, and one call per (step_seq, layer): callers that run multiple sub-chunks of the same layer
    // in one step leave the mailbox already consumed for later sub-chunks, so those run GPU-only instead of reusing
    // stale cpu_out. Multi-slice calls also stay GPU-only because slices share one mailbox sequence value.
    bool routed_cpu = false;
    if (!is_prepared && demote) {
        if (impl_->routed_cpu_layer_seq.size() < impl_->layers.size())
            impl_->routed_cpu_layer_seq.resize(impl_->layers.size(), 0);
        const bool routed_cpu_seen =
            layer >= 0 && size_t(layer) < impl_->routed_cpu_layer_seq.size() &&
            impl_->routed_cpu_layer_seq[size_t(layer)] == impl_->decode_step_seq;
        routed_cpu = impl_->routed_use_cpu && impl_->step_cpu_active && !impl_->prefill_serial &&
                     impl_->cpu_pool != nullptr && n_tokens <= slice_cap && n_tokens <= kMaxMoeCallTokens &&
                     !routed_cpu_seen;
    }
    const bool use_cpu = decode_cpu || routed_cpu;
    kernels::ExpertCpuMailbox* active_mb = nullptr;
    if (decode_cpu) {
        active_mb = impl_->mailbox;
    } else if (routed_cpu) {
        if (Status st = impl_->ensure_prefill_mailbox(int(n_tokens), stream); !st)
            fatal("MoeExecutor::run: failed to allocate prefill CPU mailbox: {}", st.error().message);
        impl_->prefill_mailbox->step_seq = impl_->decode_step_seq;
        active_mb = impl_->prefill_mailbox;
        if (layer >= 0)
            impl_->routed_cpu_layer_seq[size_t(layer)] = impl_->decode_step_seq;
    }
    const auto& [gate, up, gate_up, down] = pool.slots;
    const int32_t* ids = sc.slot_ids;
    const bool two_phase = is_prepared ? impl_->prepared_two_phase
                                       : (decode_cpu && impl_->fetch_stream.has_value() && l.n_copies > 0);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += slice_cap) {
        const int64_t nt = std::min<int64_t>(slice_cap, n_tokens - t0);
        const int64_t nr = nt * top_k;
        const float* x_t = x + t0 * n_embd;
        const int32_t* ids_t = topk_ids + t0 * top_k;
        const float* w_t = topk_weights + t0 * top_k;
        float* out_t = out + t0 * n_embd;
        const float* sh_t = shared_out != nullptr ? shared_out + t0 * n_embd : nullptr;
        const float* sgl_t = shared_gate_logits != nullptr ? shared_gate_logits + t0 * shared_gate_stride : nullptr;
        const bool reuse_xq = xq != nullptr && t0 == 0 && nt == n_tokens;
        // Share one q8_1 copy of x_t across gate+up (and Phase 0 + Phase 1 in two-phase decode) when no caller xq is
        // passed.
        kernels::Q8_1Activations local_xq(x_t, sc.x_q8_1, sc.x_q8_1_bytes);
        kernels::Q8_1Activations* active_xq = reuse_xq ? xq : (sc.x_q8_1 != nullptr ? &local_xq : nullptr);

        const auto slice_gate_up_mm = [&](const kernels::BankView& bank, const int32_t* slot_ids_ptr, float* dst) {
            if (active_xq != nullptr)
                kernels::matmul_ids(bank, pool.n_expert, *active_xq, slot_ids_ptr, nt, top_k, dst, ws, stream);
            else
                kernels::matmul_ids(bank, pool.n_expert, x_t, slot_ids_ptr, nt, top_k, dst, ws, stream);
        };

        const auto with_scales = [&](kernels::BankView slot_view, size_t part) {
            slot_view.scales = l.scales[part];
            slot_view.scale_ids = l.scales[part] != nullptr ? ids_t : nullptr;
            return slot_view;
        };
        const kernels::BankView gate_s = with_scales(gate, 0);
        const kernels::BankView up_s = with_scales(up, 1);
        const kernels::BankView gate_up_s = with_scales(gate_up, 2);
        const kernels::BankView down_s = with_scales(down, 3);

        const auto run_expert_mlp = [&](const int32_t* route_slots) {
            if (b.ungated) {
                slice_gate_up_mm(up_s, route_slots, sc.gate_buf);
                kernels::unary_act(b.unary_act, sc.gate_buf, sc.act_buf, nr * n_ff, stream);
            } else if (gate_up.data != nullptr) {
                slice_gate_up_mm(gate_up_s, route_slots, sc.gate_buf);
                kernels::glu(b.act, sc.gate_buf, sc.act_buf, nr, n_ff, stream, b.glu_clamp);
            } else {
                slice_gate_up_mm(gate_s, route_slots, sc.gate_buf);
                slice_gate_up_mm(up_s, route_slots, sc.up_buf);
                kernels::glu(b.act, sc.gate_buf, sc.up_buf, sc.act_buf, nr, n_ff, stream, b.glu_clamp);
            }
            kernels::matmul_ids(down_s, pool.n_expert, sc.act_buf, route_slots, nt, top_k, sc.routed_buf, ws, stream,
                                true);
        };

        if (is_prepared) {
            if (!two_phase && impl_->fetch_pending) {
                impl_->fetch_done->make_wait(stream);
                impl_->fetch_pending = false;
            }
        } else {
            kernels::ExpertSplitParams split{};
            if (use_cpu) {
                split = {
                    .fetch_share_q16 = routed_cpu ? impl_->routed_fetch_share_q16 : impl_->fetch_share_q16,
                    .mailbox = active_mb,
                    .done_doorbell_ptr = decode_cpu ? impl_->done_dbs[size_t(layer)]->ptr() : nullptr,
                    .x = x_t,
                    .topk_weights = w_t,
                    .n_tokens = int(nt),
                    .n_embd = int(n_embd),
                    .layer = layer,
                    .rank_by_frequency = routed_cpu,
                    .hit_slot_ids = two_phase ? sc.hit_slot_ids : nullptr,
                    .miss_slot_ids = two_phase ? sc.miss_slot_ids : nullptr,
                };
            }

            kernels::expert_cache_classify(pool.tables, l.pool_layer, pool.n_expert, ids_t, int(nr), sc.slot_ids,
                                           impl_->fetch, impl_->stats + size_t(layer) * 3, stream, demote,
                                           use_cpu ? &split : nullptr);
            if (l.n_copies > 0) {
                if (two_phase) {
                    // Fetch GPU-assigned misses on fetch_stream while Phase 0 runs pre-existing hits on GPU and CPU
                    // computes the remaining misses in parallel.
                    impl_->classify_done->record(stream);
                    impl_->classify_done->make_wait(*impl_->fetch_stream);
                    const int async_blocks = std::min(8, impl_->fetch_blocks);
                    kernels::expert_cache_fetch(l.copies.data(), l.n_copies, impl_->fetch, async_blocks,
                                                impl_->fetch_stream->get());
                    impl_->fetch_done->record(*impl_->fetch_stream);
                    impl_->fetch_pending = true;
                } else {
                    kernels::expert_cache_fetch(l.copies.data(), l.n_copies, impl_->fetch, impl_->fetch_blocks, stream);
                }
            }
        }

        if (two_phase) {
            run_expert_mlp(sc.hit_slot_ids);
            if (impl_->fetch_pending) {
                impl_->fetch_done->make_wait(stream);
                impl_->fetch_pending = false;
            }
            run_expert_mlp(sc.miss_slot_ids);
        } else {
            run_expert_mlp(ids);
        }
        if (use_cpu) {
            if (decode_cpu)
                impl_->done_dbs[size_t(layer)]->gpu_wait(stream, impl_->decode_step_seq);
            else
                impl_->cpu_pool->wait_prefill_layer(impl_->decode_step_seq, layer);
            kernels::moe_combine(sc.routed_buf, w_t, ids, sh_t, sgl_t, shared_gate_stride, out_t, nt, top_k, n_embd,
                                 stream, active_mb->cpu_out, &active_mb->cpu_count);
        } else {
            kernels::moe_combine(sc.routed_buf, w_t, ids_t, sh_t, sgl_t, shared_gate_stride, out_t, nt, top_k, n_embd,
                                 stream);
        }
    }
    if (impl_->fetch_pending && !impl_->decode_async_bracket) {
        impl_->fetch_done->make_wait(stream);
        impl_->fetch_pending = false;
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
    if (impl_->cpu_pool != nullptr) {
        const CpuMoeTiming t = impl_->cpu_pool->timing();
        s.cpu_calls = t.calls;
        s.cpu_routes = t.routes;
        s.cpu_service_ns = t.service_ns;
    }
    return s;
}

} // namespace am
