#include "model/qwen4/qwen4_internal.h"

namespace am {

using namespace qwen4_detail;

Result<const float*> Qwen4::Impl::enqueue_pipelined(const StepShape& shape, const ModelRuntime& rt,
                                                    cudaStream_t stream) {
    StepScratch& s = scratch;
    if (shape.n_seqs != 1 || s.prefill_split_tokens <= 0 ||
        shape.n_seq_tokens != 2 * s.prefill_split_tokens)
        return make_error("Qwen4::enqueue_pipelined: step ({} seqs, {} tokens) does not fit the split buffers ({} per "
                          "half)",
                          shape.n_seqs, shape.n_seq_tokens, s.prefill_split_tokens);
    if (shape.position_table)
        return make_error("Qwen4::enqueue_pipelined: a position table cannot use the two-chunk prefill pipeline");
    if (rt.stream_b == nullptr || rt.tp == nullptr || rt.tp_b == nullptr)
        return make_error("Qwen4::enqueue_pipelined: TP=2 needs a second stream and communicator");
    const Qwen4Config& c = config;
    const Qwen4Weights& w = weights;
    const int64_t half = s.prefill_split_tokens;
    if (s.layer_events.size() < size_t(c.n_layer) || !s.pipeline_done)
        return make_error("Qwen4::enqueue_pipelined: pipeline events were not reserved");
    const StepBuffers& ba = s.prefill_split[0];
    const StepBuffers& bb = s.prefill_split[1];
    const cudaStream_t stream_b = rt.stream_b;

    StepShape sa = shape;
    sa.n_seq_tokens = int(half);
    StepShape sb = shape;
    sb.n_seq_tokens = int(half);
    const int64_t snap = shape.snapshot_slot >= 0 ? shape.snapshot_tokens : -1;
    sa.snapshot_slot = snap > 0 && snap <= half ? shape.snapshot_slot : -1;
    sa.snapshot_tokens = sa.snapshot_slot >= 0 ? snap : -1;
    sb.snapshot_slot = snap > half ? shape.snapshot_slot : -1;
    sb.snapshot_tokens = sb.snapshot_slot >= 0 ? snap - half : -1;

    StepMeta ma = upload_meta(ba, sa, stream);
    StepMeta mb = upload_meta(bb, sb, stream_b);

    // Per-layer constants: mixer indices, whether the mixer itself consumes a pre-normalized residual, and the norm
    // fused into the previous layer's combine.
    std::vector<int> gdn_of(size_t(c.n_layer)), qsa_of(size_t(c.n_layer)), ple_of(size_t(c.n_layer));
    std::vector<const float*> next_gamma(size_t(c.n_layer));
    std::vector<bool> have_pre_norm(size_t(c.n_layer));
    int gdn = 0, qsa = 0, ple = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        gdn_of[size_t(il)] = gdn;
        qsa_of[size_t(il)] = qsa;
        ple_of[size_t(il)] = ple;
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn)
            ++gdn;
        else
            ++qsa;
        if (c.layers[size_t(il)].ple)
            ++ple;
        have_pre_norm[size_t(il)] = il > 0 && !c.layers[size_t(il)].ple;
        if (il + 1 < c.n_layer)
            next_gamma[size_t(il)] =
                c.layers[size_t(il + 1)].ple ? nullptr : w.layers[size_t(il + 1)].hc_attn.norm.f32();
        else
            next_gamma[size_t(il)] = w.global.output_hc_norm.f32();
    }

    ModelRuntime ra = rt;
    ra.stream_b = nullptr;
    ra.tp_b = nullptr;
    ModelRuntime rb = rt;
    rb.stream_b = nullptr;
    rb.tp = rt.tp_b;
    rb.tp_b = nullptr;
    if (rt.ple_prefetched_raw != nullptr) {
        const size_t half_ple = size_t(half) * size_t(c.ple_n_heads()) * size_t(s.ple_row_bytes);
        rb.ple_prefetched_raw = static_cast<const std::byte*>(rt.ple_prefetched_raw) + half_ple;
    }

    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, ma.d_tokens,
                      half, ba.x, stream);
    kernels::hc_init(ba.x, ba.residual, c.n_embd, c.hc_count, half, stream);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, mb.d_tokens,
                      half, bb.x, stream_b);
    kernels::hc_init(bb.x, bb.residual, c.n_embd, c.hc_count, half, stream_b);

    // The taps of the whole step keep its last window; each pipeline half writes the tail of its own rows that falls
    // inside that window, at its place in the scratch.
    const int64_t tap_keep0 = tap_buf ? std::max<int64_t>(0, 2 * half - tap_window) : 0;
    const auto run_one = [&](const StepBuffers& b, const StepMeta& meta, const ModelRuntime& r, cudaStream_t st,
                             int il, int64_t global_start, int stage_slot) {
        const int tap = tap_buf && il < int(tap_of_layer.size()) ? tap_of_layer[size_t(il)] : -1;
        if (tap >= 0) {
            const int64_t begin = std::max(tap_keep0, global_start);
            const int64_t end = global_start + meta.T;
            if (begin < end)
                pending_tap = {tap, end - begin, begin - tap_keep0};
        }
        if (c.layers[size_t(il)].ple)
            run_ple(b, il, ple_of[size_t(il)], r, meta, b.residual, st, nullptr);
        run_layer(b, il, c.layers[size_t(il)], w.layers[size_t(il)], gdn_of[size_t(il)], qsa_of[size_t(il)], r, meta,
                  b.residual, have_pre_norm[size_t(il)], next_gamma[size_t(il)], st, nullptr, nullptr, nullptr,
                  stage_slot, /*tier_stage_slots=*/2);
    };

    if (rt.moe != nullptr) {
        rt.moe->set_prefill_pipeline(true);
        // begin/end_prefill are no-ops while the pipeline is active (force_routed, no streaming double buffer), but
        // call them so the executor's per-pass contract is the same as the eager path.
        rt.moe->begin_prefill(half, stream);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        run_one(ba, ma, ra, stream, il, 0, /*stage_slot=*/0);
        s.layer_events[size_t(il)].record(stream);
        if (il >= 1) {
            s.layer_events[size_t(il - 1)].make_wait(stream_b);
            run_one(bb, mb, rb, stream_b, il - 1, half, /*stage_slot=*/1);
        }
    }
    s.layer_events[size_t(c.n_layer - 1)].make_wait(stream_b);
    run_one(bb, mb, rb, stream_b, c.n_layer - 1, half, /*stage_slot=*/1);
    if (rt.moe != nullptr)
        rt.moe->end_prefill(stream_b);
    const float* logits =
        run_head(bb, mb, bb.residual, /*have_pre_norm=*/true, w.global.output_hc_norm, w.global.output_hc_down,
                 w.global.output_hc_up, &rb, stream_b, nullptr);
    s.pipeline_done->record(stream_b);
    s.pipeline_done->make_wait(stream);
    ++s.pipelined_steps;
    if (rt.moe != nullptr)
        rt.moe->set_prefill_pipeline(false);
    // residual_ptr() stays the chunk-wide start (A's half) so MTP's after_prefill reads the whole chunk.
    last_residual_dev = ba.residual;
    return logits;
}


Status Qwen4::resize_prefill(int max_tokens, bool split) {
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    if (max_tokens < 0)
        return make_error("Qwen4::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (split && (max_tokens % 2 != 0 || max_tokens < 2))
        return make_error("Qwen4::resize_prefill: split needs an even token count, got {}", max_tokens);
    if (max_tokens <= s.limits.max_tokens) {
        if (s.prefill_device && s.prefill_device->mapped_bytes() > 0)
            AM_CHECK(s.prefill_device->resize(0));
        s.prefill_mapped_tokens = 0;
        s.prefill_split_tokens = 0;
        s.prefill_b = {};
        s.prefill_split = {};
        return {};
    }
    if (!s.prefill_device || max_tokens > s.prefill_max_limits.max_tokens)
        return make_error("Qwen4::resize_prefill: max_tokens ({}) exceeds elastic limit ({})", max_tokens,
                          s.prefill_max_limits.max_tokens);
    const int half = split ? max_tokens / 2 : 0;
    if (max_tokens == s.prefill_mapped_tokens && (split ? half == s.prefill_split_tokens : s.prefill_split_tokens == 0))
        return {};

    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = split ? half : max_tokens;
    const bool reuse_pf_logits = cur.max_logit_rows <= s.limits.max_logit_rows;
    const size_t ws = compute_step_ws(m.config, m.weights, cur);
    const size_t hc_dim = size_t(m.config.hc_count) * size_t(m.config.n_embd);
    // The two halves share one contiguous [max_tokens, hc, n_embd] residual so MTP's after_prefill can read the whole
    // chunk unchanged. Each half writes its own range; the residual is not carved inside the half layouts.
    const size_t shared_residual = split ? align_up(size_t(max_tokens) * hc_dim * sizeof(float), kScratchAlign) : 0;
    StepBuffers a;
    StepBuffers b;
    AM_TRY(const auto sizes_a, layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, nullptr, nullptr, a,
                                                   /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab,
                                                   reuse_pf_logits, m.weights.has_mtp, /*omit_residual=*/split));
    size_t va_bytes = sizes_a.first;
    if (split) {
        AM_TRY(const auto sizes_b,
               layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, nullptr, nullptr, b,
                                   /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                   m.weights.has_mtp, /*omit_residual=*/true));
        va_bytes = shared_residual + align_up(sizes_a.first, kScratchAlign) + sizes_b.first;
    }
    AM_CHECK(s.prefill_device->resize(va_bytes));
    auto* base = static_cast<std::byte*>(s.prefill_device->data());
    std::byte* a_base = split ? base + shared_residual : base;
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, a_base, nullptr, a,
                                 /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                 m.weights.has_mtp, /*omit_residual=*/split));
    if (split)
        a.residual = reinterpret_cast<float*>(base);
    if (reuse_pf_logits)
        a.logits = s.b.logits;
    if (!split) {
        a.meta_host = s.b.meta_host;
        a.ple_raw = s.b.ple_raw;
        a.ple_iota = s.b.ple_iota;
        s.prefill_b = a;
        s.prefill_split = {};
        s.prefill_split_tokens = 0;
        s.prefill_mapped_tokens = max_tokens;
        return {};
    }

    std::byte* b_base = a_base + align_up(sizes_a.first, kScratchAlign);
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, b_base, nullptr, b,
                                 /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                 m.weights.has_mtp, /*omit_residual=*/true));
    b.residual = a.residual + size_t(half) * hc_dim;
    if (reuse_pf_logits)
        b.logits = s.b.logits;
    if (!s.pipeline_meta_host)
        return make_error("Qwen4::resize_prefill: no pipeline metadata staging was reserved");
    auto* meta = static_cast<std::byte*>(s.pipeline_meta_host->host());
    const size_t meta_bytes = a.meta_bytes;
    if (s.pipeline_meta_host->bytes() < 2 * meta_bytes)
        return make_error("Qwen4::resize_prefill: pipeline metadata staging is too small");
    a.meta_host = meta;
    b.meta_host = meta + meta_bytes;
    a.ple_raw = s.b.ple_raw;
    b.ple_raw = s.b.ple_raw;
    if (s.b.ple_raw != nullptr) {
        const size_t half_ple = size_t(half) * size_t(m.config.ple_n_heads()) * size_t(s.ple_row_bytes);
        b.ple_raw = static_cast<std::byte*>(s.b.ple_raw) + half_ple;
    }
    a.ple_iota = s.b.ple_iota;
    b.ple_iota = s.b.ple_iota;
    s.prefill_split = {a, b};
    s.prefill_split_tokens = half;
    s.prefill_b = {};
    s.prefill_mapped_tokens = max_tokens;
    return {};
}


} // namespace am
