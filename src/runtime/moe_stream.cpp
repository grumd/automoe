#include "kernels/activations.h"
#include "kernels/moe_combine.h"
#include "runtime/moe_internal.h"

namespace am {

using namespace moe_detail;

void MoeExecutor::Impl::launch_stream_load(int layer_idx, int buf_idx) {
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


void MoeExecutor::Impl::run_streamed(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights,
                                     int64_t n_tokens, float* out, cudaStream_t stream, const float* shared_out,
                                     const float* shared_gate_logits, int64_t shared_gate_stride,
                                     kernels::Q8_1Activations* xq, const CallScratch& sc) {
    const ExpertStore::LayerBanks& b = store->host_banks(layer);
    const Layer& l = layers[size_t(layer)];
    const Pool& pool = pools[size_t(l.pool)];
    const int top_k = b.top_k;
    const int64_t n_rows = n_tokens * top_k;
    const int64_t n_ff = b.down.n_in;
    const int64_t n_embd = b.down.n_out;
    const kernels::Workspace ws{sc.ws, sc.ws_bytes};

    const auto gate_up_mm = [&](const kernels::BankView& bank, const int32_t* ids, float* dst) {
        if (xq != nullptr)
            kernels::matmul_ids(bank, pool.n_expert, *xq, ids, n_tokens, top_k, dst, ws, stream);
        else
            kernels::matmul_ids(bank, pool.n_expert, x, ids, n_tokens, top_k, dst, ws, stream);
    };

    int cur = 0;
    if (stream_active && stream_prefetched_layer == layer) {
        cur = stream_prefetched_buf;
    } else {
        prefill_fence->record(stream);
        prefill_fence->make_wait(*copy_stream);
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
    buf_done[size_t(cur)]->record(stream);
    buf_done_recorded[size_t(cur)] = true;
    kernels::moe_combine(sc.routed_buf, topk_weights, topk_ids, shared_out, shared_gate_logits, shared_gate_stride, out,
                         n_tokens, top_k, n_embd, stream);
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


} // namespace am
