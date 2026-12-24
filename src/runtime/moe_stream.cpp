#include "kernels/activations.h"
#include "kernels/moe_combine.h"
#include "runtime/moe_internal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

namespace am {

using namespace moe_detail;

void MoeExecutor::Impl::snapshot_slot_of(cudaStream_t stream) {
    prefill_fence->record(stream);
    prefill_fence->make_wait(*copy_stream);
    for (Pool& pool : pools) {
        const size_t keys = size_t(pool.n_layers) * size_t(pool.n_expert);
        gpu::copy_async(pool.stream_slot_of, pool.tables.slot_of, keys * sizeof(int32_t), *copy_stream);
        gpu::copy_async(pool.stream_owner, pool.tables.owner, size_t(pool.n_slots) * sizeof(int32_t), *copy_stream);
        gpu::copy_async(pool.stream_usage, pool.tables.usage, size_t(pool.n_slots) * sizeof(uint64_t), *copy_stream);
    }
    copy_stream->sync();
    for (Pool& pool : pools) {
        pool.stream_free_slots.clear();
        pool.stream_free_cursor = 0;
        pool.stream_dirty = false;
        for (int s = 0; s < pool.n_slots; ++s) {
            if (pool.stream_owner[s] < 0)
                pool.stream_free_slots.push_back(s);
        }
        pool.stream_layer_resident.assign(size_t(pool.n_layers), 0);
        for (int pl = 0; pl < pool.n_layers; ++pl) {
            const int32_t* ls = pool.stream_slot_of + size_t(pl) * size_t(pool.n_expert);
            int cnt = 0;
            for (int e = 0; e < pool.n_expert; ++e)
                cnt += (ls[e] >= 0) ? 1 : 0;
            pool.stream_layer_resident[size_t(pl)] = cnt;
        }
    }
    stream_snapshot_valid = true;
    std::fill(stream_layer_buf.begin(), stream_layer_buf.end(), -1);
    std::fill(stream_layer_uploaded.begin(), stream_layer_uploaded.end(), uint8_t(0));
}

void MoeExecutor::Impl::commit_stream_cache(cudaStream_t stream) {
    bool any_dirty = false;
    for (const Pool& pool : pools)
        any_dirty |= pool.stream_dirty;
    if (!any_dirty)
        return;
    // Queue table publishes on copy_stream after all direct-to-slot expert DMAs so decode sees weights and tables
    // together once `stream` waits on prefill_fence.
    for (Pool& pool : pools) {
        if (!pool.stream_dirty)
            continue;
        const size_t keys = size_t(pool.n_layers) * size_t(pool.n_expert);
        gpu::copy_async(pool.tables.slot_of, pool.stream_slot_of, keys * sizeof(int32_t), *copy_stream);
        gpu::copy_async(pool.tables.owner, pool.stream_owner, size_t(pool.n_slots) * sizeof(int32_t), *copy_stream);
        gpu::copy_async(pool.tables.usage, pool.stream_usage, size_t(pool.n_slots) * sizeof(uint64_t), *copy_stream);
        pool.stream_dirty = false;
    }
    prefill_fence->record(*copy_stream);
    prefill_fence->make_wait(stream);
}

void MoeExecutor::Impl::build_layer_ptrs(int layer_idx, int buf_idx) {
    const Layer& l = layers[size_t(layer_idx)];
    const Pool& pool = pools[size_t(l.pool)];
    const auto lm = matrices(store->host_banks(layer_idx));
    auto* buf_base = static_cast<std::byte*>(stream_vb->data()) + size_t(buf_idx) * stream_layer_bytes;
    const int32_t* layer_slots = pool.stream_slot_of + size_t(l.pool_layer) * size_t(pool.n_expert);
    const size_t layer_stride = size_t(4) * size_t(stream_max_expert);
    int64_t* dst_layer = stream_offsets_host + size_t(l.moe_ordinal) * layer_stride;
    for (size_t i = 0; i < lm.size(); ++i) {
        if (lm[i]->data == nullptr)
            continue;
        const auto* cache_base = static_cast<const char*>(pool.slots[i].data);
        const auto* stage_base = reinterpret_cast<const char*>(buf_base + pool.stream_offsets[i]);
        const int64_t cache_delta = cache_base - stage_base;
        const int64_t mb = int64_t(lm[i]->matrix_bytes);
        int64_t* dst_mat = dst_layer + i * size_t(stream_max_expert);
        for (int e = 0; e < pool.n_expert; ++e) {
            const int32_t s = layer_slots[e];
            dst_mat[e] = s >= 0 ? (cache_delta + int64_t(s) * mb) : (int64_t(e) * mb);
        }
    }
    stream_layer_buf[size_t(l.moe_ordinal)] = buf_idx;
}

void MoeExecutor::Impl::launch_stream_load(int layer_idx, int buf_idx, const uint8_t* fetch_mask) {
    const Layer& l = layers[size_t(layer_idx)];
    Pool& pool = pools[size_t(l.pool)];
    const auto lm = matrices(store->host_banks(layer_idx));
    auto* buf_base = static_cast<std::byte*>(stream_vb->data()) + size_t(buf_idx) * stream_layer_bytes;
    int32_t* layer_slots = pool.stream_slot_of + size_t(l.pool_layer) * size_t(pool.n_expert);
    const size_t ord = size_t(l.moe_ordinal);
    const size_t layer_stride = size_t(4) * size_t(stream_max_expert);

    // Admit missed experts directly into free (owner < 0) expert_cache slots during bracketed streamed/span prefill,
    // capped at each layer's fair share so residency stays balanced across layers and coalesces remaining DMA runs.
    // Newly admitted slots are stamped kPrefillUsage (never evicting decode-warmed slots or touching stats counters).
    stream_admitted.clear();
    if (stream_bracketed && pool.stream_free_cursor < pool.stream_free_slots.size()) {
        const int fair_cap = (pool.n_slots + pool.n_layers - 1) / pool.n_layers;
        int& resident = pool.stream_layer_resident[size_t(l.pool_layer)];
        int budget = std::max(0, fair_cap - resident);
        const int32_t key_base = l.pool_layer * pool.n_expert;
        for (int e = 0; e < pool.n_expert && budget > 0 && pool.stream_free_cursor < pool.stream_free_slots.size();
             ++e) {
            if (layer_slots[e] >= 0 || (fetch_mask != nullptr && fetch_mask[e] == 0))
                continue;
            const int32_t s = pool.stream_free_slots[pool.stream_free_cursor++];
            layer_slots[e] = s;
            pool.stream_owner[s] = key_base + e;
            pool.stream_usage[s] = kernels::kPrefillUsage;
            pool.stream_dirty = true;
            ++resident;
            --budget;
            stream_admitted.emplace_back(e, s);
        }
    }

    const bool buf_changed = stream_layer_buf[ord] != buf_idx;
    if (buf_changed) {
        // Fallback when called outside sequential begin_prefill() order: sync before mutating host offset slice.
        copy_stream->sync();
        build_layer_ptrs(layer_idx, buf_idx);
        stream_layer_uploaded[ord] = 0;
    } else if (!stream_admitted.empty()) {
        build_layer_ptrs(layer_idx, buf_idx);
        stream_layer_uploaded[ord] = 0;
    }
    if (!stream_layer_uploaded[ord]) {
        gpu::copy_async(stream_offsets_dev + ord * layer_stride, stream_offsets_host + ord * layer_stride,
                        layer_stride * sizeof(int64_t), *copy_stream);
        stream_layer_uploaded[ord] = 1;
    }

    // Coalesce contiguous (expert, slot) runs admitted directly into pool.slots (exact matrix_bytes, preserving slot
    // tails and neighbouring occupied slots).
    if (!stream_admitted.empty()) {
        for (size_t i = 0; i < lm.size(); ++i) {
            if (lm[i]->data == nullptr)
                continue;
            const auto* host_base = static_cast<const std::byte*>(lm[i]->data);
            auto* slot_base = static_cast<std::byte*>(pool.vbufs[i]->data());
            const uint64_t mb = lm[i]->matrix_bytes;
            size_t a0 = 0;
            while (a0 < stream_admitted.size()) {
                size_t a1 = a0 + 1;
                while (a1 < stream_admitted.size() && stream_admitted[a1].first == stream_admitted[a1 - 1].first + 1 &&
                       stream_admitted[a1].second == stream_admitted[a1 - 1].second + 1) {
                    ++a1;
                }
                const int e0 = stream_admitted[a0].first;
                const int s0 = stream_admitted[a0].second;
                const size_t run_bytes = (a1 - a0) * size_t(mb);
                gpu::copy_async(slot_base + size_t(s0) * mb, host_base + size_t(e0) * mb, run_bytes, *copy_stream);
                a0 = a1;
            }
        }
    }

    // Coalesce contiguous runs of remaining missed experts into async H2D DMA copies to the streaming buffer.
    for (size_t i = 0; i < lm.size(); ++i) {
        if (lm[i]->data == nullptr)
            continue;
        const auto* host_base = static_cast<const std::byte*>(lm[i]->data);
        auto* stage_base = buf_base + pool.stream_offsets[i];
        const uint64_t mb = lm[i]->matrix_bytes;
        const uint64_t tail = kernels::matmul_tail_bytes(lm[i]->type, lm[i]->n_in);
        int e = 0;
        while (e < pool.n_expert) {
            while (e < pool.n_expert && (layer_slots[e] >= 0 || (fetch_mask != nullptr && fetch_mask[e] == 0)))
                ++e;
            if (e >= pool.n_expert)
                break;
            const int e0 = e;
            while (e < pool.n_expert && layer_slots[e] < 0 && (fetch_mask == nullptr || fetch_mask[e] != 0))
                ++e;
            // The copy runs on over the matmuls' tail (kernels.h): the start of the next expert, which is cached
            // and so never read from here, or the host bank's zero tail. Without it the bytes after the run would be
            // whatever an earlier layer, maybe of another type, left in the buffer.
            const size_t run_bytes = size_t(e - e0) * size_t(mb) + size_t(tail);
            gpu::copy_async(stage_base + size_t(e0) * mb, host_base + size_t(e0) * mb, run_bytes, *copy_stream);
        }
    }
}

void MoeExecutor::Impl::run_staged_compute(int layer, int buf_idx, const float* x, const int32_t* topk_ids,
                                           const float* topk_weights, int64_t n_tokens, float* out,
                                           cudaStream_t stream, const float* shared_out,
                                           const float* shared_gate_logits, int64_t shared_gate_stride,
                                           kernels::Q8_1Activations* xq, const CallScratch& sc,
                                           int64_t cpu_token_offset, bool span_cpu) {
    const ExpertStore::LayerBanks& b = store->host_banks(layer);
    const Layer& l = layers[size_t(layer)];
    const Pool& pool = pools[size_t(l.pool)];
    const int top_k = b.top_k;
    const int64_t n_ff = b.down.n_in;
    const int64_t n_embd = b.down.n_out;
    const kernels::Workspace ws{sc.ws, sc.ws_bytes};

    auto* buf_base = static_cast<std::byte*>(stream_vb->data()) + size_t(buf_idx) * stream_layer_bytes;
    const size_t layer_stride = size_t(4) * size_t(stream_max_expert);
    const int64_t* layer_offs = stream_offsets_dev + size_t(l.moe_ordinal) * layer_stride;
    const auto stage_bank = [&](const kernels::BankView& host_view, size_t idx) {
        kernels::BankView v = host_view;
        if (v.data != nullptr) {
            v.data = buf_base + pool.stream_offsets[idx];
            v.offsets = layer_offs + idx * size_t(stream_max_expert);
            v.n_matrices = pool.n_expert;
        }
        return v;
    };
    const kernels::BankView gate = stage_bank(b.gate, 0);
    const kernels::BankView up = stage_bank(b.up, 1);
    const kernels::BankView gate_up = stage_bank(b.gate_up, 2);
    const kernels::BankView down = stage_bank(b.down, 3);

    // Sub-batch large prefills in kMaxMoeCallTokens slices so MoE scratch stays compact while reusing the staged
    // experts once per layer.
    for (int64_t t0 = 0; t0 < n_tokens; t0 += kMaxMoeCallTokens) {
        const int64_t nt = std::min<int64_t>(kMaxMoeCallTokens, n_tokens - t0);
        const int64_t nr = nt * top_k;
        const float* x_t = x + t0 * n_embd;
        const int32_t* ids_t = topk_ids + t0 * top_k;
        const float* w_t = topk_weights + t0 * top_k;
        float* out_t = out + t0 * n_embd;
        const float* sh_t = shared_out != nullptr ? shared_out + t0 * n_embd : nullptr;
        const float* sgl_t = shared_gate_logits != nullptr ? shared_gate_logits + t0 * shared_gate_stride : nullptr;
        const bool reuse_xq = xq != nullptr && t0 == 0 && nt == n_tokens;

        const auto gate_up_mm = [&](const kernels::BankView& bank, const int32_t* ids, float* dst) {
            if (reuse_xq)
                kernels::matmul_ids(bank, pool.n_expert, *xq, ids, nt, top_k, dst, ws, stream);
            else
                kernels::matmul_ids(bank, pool.n_expert, x_t, ids, nt, top_k, dst, ws, stream);
        };

        if (b.ungated) {
            gate_up_mm(up, ids_t, sc.gate_buf);
            kernels::unary_act(b.unary_act, sc.gate_buf, sc.act_buf, nr * n_ff, stream);
        } else if (gate_up.data != nullptr) {
            gate_up_mm(gate_up, ids_t, sc.gate_buf);
            kernels::glu(b.act, sc.gate_buf, sc.act_buf, nr, n_ff, stream, b.glu_clamp);
        } else {
            gate_up_mm(gate, ids_t, sc.gate_buf);
            gate_up_mm(up, ids_t, sc.up_buf);
            kernels::glu(b.act, sc.gate_buf, sc.up_buf, sc.act_buf, nr, n_ff, stream, b.glu_clamp);
        }
        kernels::matmul_ids(down, pool.n_expert, sc.act_buf, ids_t, nt, top_k, sc.routed_buf, ws, stream, true);
        const float* cpu_out = nullptr;
        const int32_t* cpu_count = nullptr;
        if (span_cpu && prefill_mailbox != nullptr && size_t(layer) < done_dbs.size() && done_dbs[size_t(layer)]) {
            done_dbs[size_t(layer)]->gpu_wait(stream, decode_step_seq);
            cpu_out = prefill_mailbox->cpu_out + (cpu_token_offset + t0) * n_embd;
            cpu_count = &prefill_mailbox->cpu_count;
        }
        kernels::moe_combine(sc.routed_buf, w_t, ids_t, sh_t, sgl_t, shared_gate_stride, out_t, nt, top_k, n_embd,
                             stream, cpu_out, cpu_count);
    }
}

void MoeExecutor::Impl::run_streamed(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights,
                                     int64_t n_tokens, float* out, cudaStream_t stream, const float* shared_out,
                                     const float* shared_gate_logits, int64_t shared_gate_stride,
                                     kernels::Q8_1Activations* xq, const CallScratch& sc) {
    const Layer& l = layers[size_t(layer)];

    int cur = 0;
    if (stream_active && stream_prefetched_layer == layer) {
        cur = stream_prefetched_buf;
    } else {
        if (!stream_active || !stream_snapshot_valid) {
            snapshot_slot_of(stream);
        } else {
            prefill_fence->record(stream);
            prefill_fence->make_wait(*copy_stream);
        }
        launch_stream_load(layer, 0);
        buf_ready[0]->record(*copy_stream);
        stream_active = true;
        buf_done_recorded = {false, false};
        cur = 0;
    }

    buf_ready[size_t(cur)]->make_wait(stream);

    const int next_l = l.next_moe_layer;
    if (next_l >= 0) {
        const int next_buf = 1 - cur;
        if (buf_done_recorded[size_t(next_buf)])
            buf_done[size_t(next_buf)]->make_wait(*copy_stream);
        launch_stream_load(next_l, next_buf);
        buf_ready[size_t(next_buf)]->record(*copy_stream);
        stream_prefetched_layer = next_l;
        stream_prefetched_buf = next_buf;
    } else {
        stream_prefetched_layer = -1;
    }

    run_staged_compute(layer, cur, x, topk_ids, topk_weights, n_tokens, out, stream, shared_out, shared_gate_logits,
                       shared_gate_stride, xq, sc, 0, false);
    buf_done[size_t(cur)]->record(stream);
    buf_done_recorded[size_t(cur)] = true;
}

void MoeExecutor::Impl::run_active_span_layer(int layer, const float* x, const int32_t* topk_ids,
                                              const float* topk_weights, int64_t n_tokens, float* out,
                                              cudaStream_t stream, const float* shared_out,
                                              const float* shared_gate_logits, int64_t shared_gate_stride,
                                              kernels::Q8_1Activations* xq, const CallScratch& sc,
                                              int64_t cpu_token_offset) {
    if (!active_ready_waited) {
        buf_ready[0]->make_wait(stream);
        active_ready_waited = true;
    }
    const bool span_cpu = active_cpu_layer == layer && active_cpu_dispatched;
    run_staged_compute(layer, 0, x, topk_ids, topk_weights, n_tokens, out, stream, shared_out, shared_gate_logits,
                       shared_gate_stride, xq, sc, cpu_token_offset, span_cpu);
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

void MoeExecutor::begin_prefill(int64_t n_tokens, cudaStream_t stream) {
    if (impl_->force_routed)
        return;
    const bool use_streamed = impl_->stream_buf_mapped && (impl_->force_streamed || n_tokens > impl_->stream_cutoff);
    if (!use_streamed || impl_->moe_layers.empty())
        return;
    impl_->snapshot_slot_of(stream);
    for (size_t k = 0; k < impl_->moe_layers.size(); ++k)
        impl_->build_layer_ptrs(impl_->moe_layers[k], int(k & 1));
    impl_->stream_bracketed = true;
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
    impl_->commit_stream_cache(stream);
    impl_->stream_active = false;
    impl_->stream_bracketed = false;
    impl_->stream_snapshot_valid = false;
    impl_->stream_prefetched_layer = -1;
    impl_->buf_done_recorded = {false, false};
}

void MoeExecutor::set_span_cpu_cost(double cpu_us_per_expert, double cpu_us_per_route, double fetch_us_per_expert) {
    impl_->span_cpu_us_per_expert = std::max(0.0, cpu_us_per_expert);
    impl_->span_cpu_us_per_route = std::max(0.0, cpu_us_per_route);
    impl_->span_fetch_us_per_expert = std::max(0.0, fetch_us_per_expert);
}

bool MoeExecutor::begin_active_span_prefill(int64_t span_tokens, cudaStream_t stream) {
    if (impl_->force_routed)
        return false;
    const bool use_streamed =
        impl_->stream_buf_mapped && (impl_->force_streamed || span_tokens > impl_->stream_cutoff);
    if (!use_streamed || impl_->moe_layers.empty())
        return false;
    impl_->snapshot_slot_of(stream);
    for (size_t k = 0; k < impl_->moe_layers.size(); ++k)
        impl_->build_layer_ptrs(impl_->moe_layers[k], 0);
    impl_->stream_bracketed = true;
    impl_->active_span_stream = true;
    impl_->active_span_layer = -1;
    impl_->active_ready_waited = false;
    impl_->active_cpu_layer = -1;
    impl_->active_cpu_dispatched = false;
    return true;
}

int MoeExecutor::select_active_span_layer(int layer, const int32_t* route_counts, int n_expert,
                                           uint8_t* cpu_experts_out) {
    if (layer < 0 || size_t(layer) >= impl_->layers.size() || size_t(layer) >= size_t(impl_->store->layer_end())) {
        log_error("MoeExecutor::select_active_span_layer: layer {} out of range", layer);
        return 0;
    }
    for (int e = 0; e < n_expert; ++e)
        cpu_experts_out[e] = 0;
    impl_->active_cpu_layer = -1;
    impl_->active_cpu_dispatched = false;
    if (!impl_->active_span_stream)
        return 0;
    const Impl::Layer& l = impl_->layers[size_t(layer)];
    if (l.pool < 0 || size_t(l.pool) >= impl_->pools.size()) {
        log_error("MoeExecutor::select_active_span_layer: layer {} is not a MoE layer", layer);
        return 0;
    }
    Impl::Pool& pool = impl_->pools[size_t(l.pool)];
    if (pool.n_expert != n_expert) {
        log_error("MoeExecutor::select_active_span_layer: layer {} has {} experts, got {}", layer, pool.n_expert,
                  n_expert);
        return 0;
    }
    const int32_t* layer_slots = pool.stream_slot_of + size_t(l.pool_layer) * size_t(pool.n_expert);
    int64_t n_missing = 0;
    for (int e = 0; e < n_expert; ++e) {
        if (route_counts[e] > 0 && layer_slots[e] < 0)
            ++n_missing;
    }
    // Pick CPU experts among the active missing experts, cheapest route count first, while offloading still lowers
    // max(remaining H2D copy, CPU compute). This naturally keeps low-route experts and leaves heavy experts on GPU.
    const bool cpu_dispatchable = impl_->decode_step_seq != 0 && size_t(layer) < impl_->done_dbs.size() &&
                                  impl_->done_dbs[size_t(layer)].has_value();
    const bool have_cost = impl_->cpu_pool != nullptr && impl_->routed_use_cpu && cpu_dispatchable &&
                           impl_->span_fetch_us_per_expert > 0.0 && impl_->span_cpu_us_per_expert > 0.0;
    double cpu_total = 0.0;
    if (have_cost && n_missing > 0) {
        auto& cand = impl_->span_cpu_candidates;
        cand.clear();
        cand.reserve(size_t(n_missing));
        for (int e = 0; e < n_expert; ++e) {
            if (route_counts[e] <= 0 || layer_slots[e] >= 0)
                continue;
            const double cost =
                impl_->span_cpu_us_per_expert + double(route_counts[e]) * impl_->span_cpu_us_per_route;
            cand.emplace_back(cost, e);
        }
        std::sort(cand.begin(), cand.end());
        double copy_remaining = double(n_missing) * impl_->span_fetch_us_per_expert;
        for (const auto& [cost, e] : cand) {
            // An expert whose CPU work dwarfs its H2D fetch is only worth avoiding when copy dominates; cap the
            // per-expert ratio so compute-bound spans keep every expert on the GPU.
            if (cost > impl_->span_fetch_us_per_expert * 6.0)
                break;
            const double new_copy = copy_remaining - impl_->span_fetch_us_per_expert;
            const double new_cpu = cpu_total + cost;
            const double old_wall = std::max(copy_remaining, cpu_total);
            const double new_wall = std::max(new_copy, new_cpu);
            if (new_wall >= old_wall)
                break;
            cpu_experts_out[e] = 1;
            copy_remaining = new_copy;
            cpu_total = new_cpu;
        }
    }
    int n_cpu = 0;
    for (int e = 0; e < n_expert; ++e)
        n_cpu += cpu_experts_out[e] != 0 ? 1 : 0;
    return n_cpu;
}

Status MoeExecutor::ensure_span_cpu_mailbox(int layer, int n_tokens, cudaStream_t stream) {
    if (!impl_->active_span_stream)
        return make_error("MoeExecutor::ensure_span_cpu_mailbox: no active span prefill");
    if (impl_->cpu_pool == nullptr)
        return make_error("MoeExecutor::ensure_span_cpu_mailbox: no CPU pool attached");
    if (n_tokens <= 0)
        return make_error("MoeExecutor::ensure_span_cpu_mailbox: n_tokens {} must be positive", n_tokens);
    if (impl_->decode_step_seq == 0)
        return make_error("MoeExecutor::ensure_span_cpu_mailbox: needs a positive step sequence");
    if (layer < 0 || size_t(layer) >= impl_->done_dbs.size() || !impl_->done_dbs[size_t(layer)])
        return make_error("MoeExecutor::ensure_span_cpu_mailbox: layer {} has no doorbell", layer);
    return impl_->ensure_prefill_mailbox(n_tokens, stream);
}

void MoeExecutor::launch_active_span_layer(int layer, const int32_t* route_counts, int n_expert,
                                           const uint8_t* cpu_experts, cudaStream_t stream) {
    if (!impl_->active_span_stream) {
        impl_->active_span_layer = -1;
        return;
    }
    if (layer < 0 || size_t(layer) >= impl_->layers.size() || size_t(layer) >= size_t(impl_->store->layer_end())) {
        log_error("MoeExecutor::launch_active_span_layer: layer {} out of range", layer);
        impl_->active_span_layer = -1;
        return;
    }
    const int pool_idx = impl_->layers[size_t(layer)].pool;
    if (pool_idx < 0 || size_t(pool_idx) >= impl_->pools.size()) {
        log_error("MoeExecutor::launch_active_span_layer: layer {} is not a MoE layer", layer);
        impl_->active_span_layer = -1;
        return;
    }
    const Impl::Pool& pool = impl_->pools[size_t(pool_idx)];
    if (pool.n_expert != n_expert) {
        log_error("MoeExecutor::launch_active_span_layer: layer {} has {} experts, got {}", layer, pool.n_expert,
                  n_expert);
        impl_->active_span_layer = -1;
        return;
    }
    // The single stream buffer is reused by every span layer; finish the previous layer's reads before copy_stream
    // overwrites it. Callers may omit a host sync between layers, so order the streams explicitly.
    if (impl_->active_span_layer >= 0) {
        impl_->prefill_fence->record(stream);
        impl_->prefill_fence->make_wait(*impl_->copy_stream);
    }
    auto& fetch_mask = impl_->span_fetch_mask;
    fetch_mask.assign(size_t(n_expert), 0);
    for (int e = 0; e < n_expert; ++e)
        fetch_mask[size_t(e)] = (route_counts[e] > 0 && cpu_experts[e] == 0) ? 1 : 0;
    impl_->launch_stream_load(layer, 0, fetch_mask.data());
    impl_->buf_ready[0]->record(*impl_->copy_stream);
    impl_->active_span_layer = layer;
    impl_->active_ready_waited = false;
}

bool MoeExecutor::prepare_span_cpu_layer(int layer, int n_tokens, const float* latent_in, int32_t* topk_ids_host,
                                         const float* topk_weights_host, const uint8_t* cpu_experts,
                                         cudaStream_t stream) {
    if (!impl_->active_span_stream || impl_->cpu_pool == nullptr || n_tokens <= 0)
        return false;
    if (impl_->decode_step_seq == 0 || layer < 0 || size_t(layer) >= impl_->done_dbs.size() ||
        !impl_->done_dbs[size_t(layer)])
        return false;
    const ExpertStore::LayerBanks& b = impl_->store->host_banks(layer);
    const int top_k = b.top_k;
    const int n_expert = int(b.down.n_matrices);
    const int64_t n_embd = b.down.n_out;
    int64_t n_routes = int64_t(n_tokens) * int64_t(top_k);
    int64_t n_cpu_routes = 0;
    for (int64_t r = 0; r < n_routes; ++r) {
        const int32_t e = topk_ids_host[r];
        if (e >= 0 && e < n_expert && cpu_experts[size_t(e)] != 0)
            ++n_cpu_routes;
    }
    if (n_cpu_routes == 0)
        return false;
    if (Status st = impl_->ensure_prefill_mailbox(n_tokens, stream); !st) {
        log_error("MoeExecutor::prepare_span_cpu_layer: failed to allocate prefill CPU mailbox: {}", st.error().message);
        return false;
    }
    kernels::ExpertCpuMailbox* mb = impl_->prefill_mailbox;
    gpu::copy_async(mb->x_pinned, latent_in, size_t(n_tokens) * size_t(n_embd) * sizeof(float), stream);
    gpu::sync_stream(stream);
    for (int64_t r = 0; r < n_routes; ++r) {
        const int32_t e = topk_ids_host[r];
        if (e >= 0 && e < n_expert && cpu_experts[size_t(e)] != 0) {
            mb->cpu_ids[r] = e;
            mb->cpu_weights[r] = topk_weights_host[r];
            topk_ids_host[r] = -1;
        } else {
            mb->cpu_ids[r] = -1;
            mb->cpu_weights[r] = topk_weights_host[r];
        }
    }
    mb->n_tokens = n_tokens;
    mb->cpu_count = int32_t(n_cpu_routes);
    mb->step_seq = impl_->decode_step_seq;
    if (!impl_->step_cpu_active) {
        impl_->step_cpu_active = true;
        impl_->cpu_pool->begin_step(impl_->decode_step_seq);
    }
    const uint64_t req = (impl_->decode_step_seq << 16) | uint64_t(layer & 0xFFFF);
    std::atomic_ref<uint64_t>(mb->req).store(req, std::memory_order_release);
    impl_->active_cpu_layer = layer;
    impl_->active_cpu_dispatched = true;
    return true;
}

void MoeExecutor::end_active_span_prefill(cudaStream_t stream) {
    if (!impl_->active_span_stream)
        return;
    // If a layer was launched but never consumed by run(), join its in-flight fetch to the caller's stream.
    if (impl_->active_span_layer >= 0 && !impl_->active_ready_waited && impl_->buf_ready[0])
        impl_->buf_ready[0]->make_wait(stream);
    impl_->commit_stream_cache(stream);
    impl_->active_span_stream = false;
    impl_->stream_bracketed = false;
    impl_->active_span_layer = -1;
    impl_->active_ready_waited = false;
    impl_->active_cpu_layer = -1;
    impl_->active_cpu_dispatched = false;
    impl_->stream_snapshot_valid = false;
}

} // namespace am
