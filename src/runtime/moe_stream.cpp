#include "kernels/activations.h"
#include "kernels/moe_combine.h"
#include "runtime/moe_internal.h"

#include <algorithm>

namespace am {

using namespace moe_detail;

void MoeExecutor::Impl::snapshot_slot_of(cudaStream_t stream) {
    prefill_fence->record(stream);
    prefill_fence->make_wait(*copy_stream);
    for (Pool& pool : pools) {
        const size_t keys = size_t(pool.n_layers) * size_t(pool.n_expert);
        gpu::copy_async(pool.stream_slot_of, pool.tables.slot_of, keys * sizeof(int32_t), *copy_stream);
    }
    copy_stream->sync();
    stream_snapshot_valid = true;
    std::fill(stream_layer_buf.begin(), stream_layer_buf.end(), -1);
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

void MoeExecutor::Impl::launch_stream_load(int layer_idx, int buf_idx) {
    const Layer& l = layers[size_t(layer_idx)];
    const Pool& pool = pools[size_t(l.pool)];
    const auto lm = matrices(store->host_banks(layer_idx));
    auto* buf_base = static_cast<std::byte*>(stream_vb->data()) + size_t(buf_idx) * stream_layer_bytes;
    const int32_t* layer_slots = pool.stream_slot_of + size_t(l.pool_layer) * size_t(pool.n_expert);

    if (stream_layer_buf[size_t(l.moe_ordinal)] != buf_idx) {
        // Fallback when called outside sequential begin_prefill() order: sync before mutating host offset slice.
        copy_stream->sync();
        build_layer_ptrs(layer_idx, buf_idx);
        const size_t layer_stride = size_t(4) * size_t(stream_max_expert);
        gpu::copy_async(stream_offsets_dev + size_t(l.moe_ordinal) * layer_stride,
                        stream_offsets_host + size_t(l.moe_ordinal) * layer_stride, layer_stride * sizeof(int64_t),
                        *copy_stream);
    }

    // Coalesce contiguous runs of missed experts into async H2D DMA copies; resident experts stay in pool.slots.
    for (size_t i = 0; i < lm.size(); ++i) {
        if (lm[i]->data == nullptr)
            continue;
        const auto* host_base = static_cast<const std::byte*>(lm[i]->data);
        auto* stage_base = buf_base + pool.stream_offsets[i];
        const uint64_t mb = lm[i]->matrix_bytes;
        const uint64_t tail = kernels::matmul_tail_bytes(lm[i]->type, lm[i]->n_in);
        int e = 0;
        while (e < pool.n_expert) {
            while (e < pool.n_expert && layer_slots[e] >= 0)
                ++e;
            if (e >= pool.n_expert)
                break;
            const int e0 = e;
            while (e < pool.n_expert && layer_slots[e] < 0)
                ++e;
            // The copy runs on over the matmuls' tail (kernels.h): the start of the next expert, which is cached
            // and so never read from here, or the host bank's zero tail. Without it the bytes after the run would be
            // whatever an earlier layer, maybe of another type, left in the buffer.
            const size_t run_bytes = size_t(e - e0) * size_t(mb) + size_t(tail);
            gpu::copy_async(stage_base + size_t(e0) * mb, host_base + size_t(e0) * mb, run_bytes, *copy_stream);
        }
    }
}

void MoeExecutor::Impl::run_streamed(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights,
                                     int64_t n_tokens, float* out, cudaStream_t stream, const float* shared_out,
                                     const float* shared_gate_logits, int64_t shared_gate_stride,
                                     kernels::Q8_1Activations* xq, const CallScratch& sc) {
    const ExpertStore::LayerBanks& b = store->host_banks(layer);
    const Layer& l = layers[size_t(layer)];
    const Pool& pool = pools[size_t(l.pool)];
    const int top_k = b.top_k;
    const int64_t n_ff = b.down.n_in;
    const int64_t n_embd = b.down.n_out;
    const kernels::Workspace ws{sc.ws, sc.ws_bytes};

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

    auto* buf_base = static_cast<std::byte*>(stream_vb->data()) + size_t(cur) * stream_layer_bytes;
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
            kernels::glu(b.act, sc.gate_buf, sc.act_buf, nr, n_ff, stream);
        } else {
            gate_up_mm(gate, ids_t, sc.gate_buf);
            gate_up_mm(up, ids_t, sc.up_buf);
            kernels::glu(b.act, sc.gate_buf, sc.up_buf, sc.act_buf, nr, n_ff, stream);
        }
        kernels::matmul_ids(down, pool.n_expert, sc.act_buf, ids_t, nr, 1, sc.routed_buf, ws, stream);
        kernels::moe_combine(sc.routed_buf, w_t, ids_t, sh_t, sgl_t, shared_gate_stride, out_t, nt, top_k, n_embd,
                             stream);
    }
    buf_done[size_t(cur)]->record(stream);
    buf_done_recorded[size_t(cur)] = true;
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
    const size_t total_offs = impl_->moe_layers.size() * size_t(4) * size_t(impl_->stream_max_expert);
    gpu::copy_async(impl_->stream_offsets_dev, impl_->stream_offsets_host, total_offs * sizeof(int64_t),
                    *impl_->copy_stream);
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
    impl_->stream_snapshot_valid = false;
    impl_->stream_prefetched_layer = -1;
    impl_->buf_done_recorded = {false, false};
}

} // namespace am
