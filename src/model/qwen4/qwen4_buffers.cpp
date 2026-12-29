#include "model/qwen4/qwen4_internal.h"

namespace am {

namespace qwen4_detail {

size_t compute_max_matmul_ws(const Qwen4Config& c, const Qwen4Weights& w, int64_t T) {
    size_t ws = 0;
    auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor == nullptr)
            return;
        const QuantType t = dw.tensor->type;
        ws = std::max(ws, kernels::matmul_workspace_bytes(t, dw.view().n_in, n_tok));
    };
    consider(w.global.output, T);
    consider(w.global.output_hc_down, T);
    consider(w.global.output_hc_up, T);
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights& lw = w.layers[size_t(il)];
        consider(lw.hc_attn.down_inject, T);
        consider(lw.hc_attn.down, T);
        consider(lw.hc_attn.inject, T);
        consider(lw.hc_attn.up, T);
        consider(lw.hc_ffn.down_inject, T);
        consider(lw.hc_ffn.down, T);
        consider(lw.hc_ffn.inject, T);
        consider(lw.hc_ffn.up, T);
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn) {
            consider(lw.gdn.qkv_gate, T);
            consider(lw.gdn.qkv, T);
            consider(lw.gdn.gate, T);
            consider(lw.gdn.beta_alpha, T);
            consider(lw.gdn.beta, T);
            consider(lw.gdn.alpha, T);
            consider(lw.gdn.out, T);
        } else {
            consider(lw.qsa.q, T);
            consider(lw.qsa.k, T);
            consider(lw.qsa.v, T);
            consider(lw.qsa.out, T);
            consider(lw.qsa.index_q, T);
            consider(lw.qsa.index_k, T);
        }
        if (c.layers[size_t(il)].ple) {
            consider(lw.ple.key, T);
            consider(lw.ple.value, T);
        }
        if (lw.is_moe) {
            consider(lw.ffn.shared_gate, T);
            consider(lw.ffn.shared_up, T);
            consider(lw.ffn.shared_down, T);
        } else {
            consider(lw.dense_ffn.gate, T);
            consider(lw.dense_ffn.up, T);
            consider(lw.dense_ffn.down, T);
        }
    }
    if (w.has_mtp) {
        consider(w.mtp.eh_proj, T * c.hc_count);
        consider(w.mtp.hc_head_down, T);
        consider(w.mtp.hc_head_up, T);
        const LayerWeights& lw = w.mtp.layer;
        consider(lw.hc_attn.down_inject, T);
        consider(lw.hc_attn.down, T);
        consider(lw.hc_attn.inject, T);
        consider(lw.hc_attn.up, T);
        consider(lw.hc_ffn.down_inject, T);
        consider(lw.hc_ffn.down, T);
        consider(lw.hc_ffn.inject, T);
        consider(lw.hc_ffn.up, T);
        consider(lw.qsa.q, T);
        consider(lw.qsa.k, T);
        consider(lw.qsa.v, T);
        consider(lw.qsa.out, T);
        consider(lw.qsa.index_q, T);
        consider(lw.qsa.index_k, T);
        if (lw.is_moe) {
            consider(lw.ffn.shared_gate, T);
            consider(lw.ffn.shared_up, T);
            consider(lw.ffn.shared_down, T);
        } else {
            consider(lw.dense_ffn.gate, T);
            consider(lw.dense_ffn.up, T);
            consider(lw.dense_ffn.down, T);
        }
    }
    return ws;
}

// The shared workspace for every step within `L`. The QSA attend split count falls as T grows and the indexer's
// scoring rows are capped, so neither is largest at the largest step: both are maximized over their ranges.
size_t compute_step_ws(const Qwen4Config& c, const Qwen4Weights& w, const StepLimits& L) {
    const bool has_qsa = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Qsa; });
    const int64_t n_sel_max = int64_t(c.index_top_k) + c.index_compress_ratio - 1;
    size_t ws = compute_max_matmul_ws(c, w, L.max_tokens);
    for (int64_t t = 1; t <= L.max_tokens; ++t) {
        if (has_qsa)
            ws = std::max(ws, kernels::qsa_attend_workspace_bytes(t, c.n_head, c.n_head_kv, c.head_dim, n_sel_max));
    }
    if (has_qsa) {
        ws = std::max(ws, kernels::qsa_indexer_workspace_bytes(L.max_tokens, L.max_context, c.index_compress_ratio,
                                                               c.index_top_k));
    }
    const bool has_gdn = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Gdn; });
    if (has_gdn) {
        ws = std::max(ws, kernels::gdn_prefill_workspace_bytes(1, L.max_tokens, c.ssm_n_v_head, c.ssm_state));
    }
    return align_up(std::max(ws, kScratchAlign), kScratchAlign);
}

// Metadata for a step of T tokens and n_seqs sequences with page_stride pages each; SIZE_MAX when it overflows.
// The layout is fixed (cells and the four position sections always exist) so a captured shape's pointers stay valid.
size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, int32_t** tok, int32_t** cells,
                   int32_t** pos, int32_t** pool_pos, int32_t** seq, int32_t** slot, int32_t** pt) {
    Carver cv(base);
    size_t pt_count = 0;
    const bool overflow = __builtin_mul_overflow(size_t(n_seqs), size_t(page_stride), &pt_count);
    *tok = cv.take<int32_t>(size_t(T));
    *cells = cv.take<int32_t>(size_t(T));
    *pos = cv.take<int32_t>(size_t(4 * T));
    *pool_pos = cv.take<int32_t>(size_t(4 * T));
    *seq = cv.take<int32_t>(size_t(T));
    *slot = cv.take<int32_t>(size_t(n_seqs));
    *pt = cv.take<int32_t>(pt_count);
    return overflow || cv.failed() ? SIZE_MAX : cv.used();
}

// Carves the device buffers (dev) and pinned host buffers (host) for `L` into `b`; with null bases it only measures.
// `ple_iota_tokens`: -1 uses L.max_tokens, 0 omits ple_iota (for elastic prefill buffers sharing fixed ple_iota),
// >0 sizes ple_iota for that many tokens. Returns {device bytes, host bytes}, or an error when a size overflows.
Result<std::pair<size_t, size_t>> layout_step_buffers(const Qwen4Config& c, const StepLimits& L, int64_t max_pages,
                                                      uint64_t ple_row_bytes, size_t ws_bytes, std::byte* dev,
                                                      std::byte* host, StepBuffers& b, int64_t ple_iota_tokens,
                                                      int tp_rank, int tp_size, int64_t local_vocab,
                                                      bool reuse_fixed_logits, bool has_mtp, bool omit_residual) {
    const size_t T = size_t(L.max_tokens);
    const size_t hc_dim = size_t(c.hc_count) * size_t(c.n_embd);
    const size_t key_dim = size_t(c.ssm_n_k_head) * size_t(c.ssm_state);
    const size_t value_dim = size_t(c.ssm_inner);
    const size_t conv_dim = 2 * key_dim + value_dim;
    const size_t qkvz_dim = conv_dim + value_dim;
    const size_t q_dim = size_t(c.n_head) * size_t(c.head_dim);
    const size_t kv_dim = size_t(c.n_head_kv) * size_t(c.head_dim);
    const size_t idx_q_dim = size_t(c.index_n_head) * size_t(c.index_head_dim);
    const size_t n_sel_max = size_t(c.index_top_k) + size_t(c.index_compress_ratio) - 1;
    const bool has_ple = std::ranges::any_of(c.layers, &LayerConfig::ple);
    const bool has_gdn = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Gdn; });
    const bool has_qsa = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Qsa; });
    const size_t iota_tok = ple_iota_tokens < 0 ? T : size_t(ple_iota_tokens);
    const size_t ple_ids = T * size_t(c.ple_n_heads());
    const size_t ple_iota_ids = iota_tok * size_t(c.ple_n_heads());

    Carver cv(dev);
    if (!omit_residual) // the two-chunk pipeline carves one chunk-wide residual outside the half layouts
        b.residual = cv.take<float>(T * hc_dim);
    b.xn = cv.take<float>(T * hc_dim);
    b.x = cv.take<float>(T * size_t(c.n_embd));
    b.blk_out = cv.take<float>(T * size_t(c.n_embd));
    b.hc_down_inj = cv.take<float>(T * size_t(c.hc_rank + c.hc_count));
    b.hc_lo = cv.take<float>(T * size_t(c.hc_rank));
    b.hc_gate = cv.take<float>(T * hc_dim);
    b.router_all = cv.take<float>(T * size_t(c.n_expert + 1));
    b.topk_ids = cv.take<int32_t>(T * size_t(c.n_expert_used));
    b.topk_weights = cv.take<float>(T * size_t(c.n_expert_used));
    const size_t ffn_width = size_t(std::max(c.shared_ffn, c.dense_ffn));
    b.sh_gate = cv.take<float>(T * ffn_width);
    b.sh_up = cv.take<float>(T * ffn_width);
    b.sh_act = cv.take<float>(T * ffn_width);
    b.sh_out = cv.take<float>(T * size_t(c.n_embd));

    std::byte* mixer_base = dev ? dev + cv.used() : nullptr;
    size_t max_mixer = 0;
    bool failed = false;
    if (has_ple) {
        Carver mp(mixer_base);
        b.ple_embd = mp.take<float>(T * size_t(c.ple_n_heads()) * size_t(c.ple_head_dim));
        b.ple_key = mp.take<float>(T * hc_dim);
        b.ple_val = mp.take<float>(T * size_t(c.n_embd));
        b.ple_qry = mp.take<float>(T * hc_dim);
        b.ple_gated = mp.take<float>(T * hc_dim);
        b.ple_conv_in = mp.take<float>(T * hc_dim);
        max_mixer = std::max(max_mixer, mp.used());
        failed = failed || mp.failed();
    }
    if (has_gdn) {
        Carver mg(mixer_base);
        b.gdn_qkvz = mg.take<float>(T * qkvz_dim);
        b.gdn_ba = mg.take<float>(T * 2 * size_t(c.ssm_n_v_head));
        b.gdn_beta = mg.take<float>(T * size_t(c.ssm_n_v_head));
        b.gdn_g = mg.take<float>(T * size_t(c.ssm_n_v_head));
        b.gdn_conv = mg.take<float>(T * conv_dim);
        b.gdn_q = mg.take<float>(T * key_dim);
        b.gdn_k = mg.take<float>(T * key_dim);
        b.gdn_out = mg.take<float>(T * value_dim);
        b.gdn_normed = mg.take<float>(T * value_dim);
        max_mixer = std::max(max_mixer, mg.used());
        failed = failed || mg.failed();
    }
    if (has_qsa) {
        Carver mq(mixer_base);
        b.qsa_qg = mq.take<float>(T * 2 * q_dim);
        b.qsa_q = mq.take<float>(T * q_dim);
        b.qsa_k = mq.take<float>(T * kv_dim);
        b.qsa_v = mq.take<float>(T * kv_dim);
        b.qsa_idx_q = mq.take<float>(T * idx_q_dim);
        b.qsa_idx_k_raw = mq.take<float>(T * size_t(c.index_head_dim));
        b.qsa_sel_pos = mq.take<int32_t>(T * n_sel_max);
        b.qsa_sel_cnt = mq.take<int32_t>(T);
        b.qsa_attn_out = mq.take<float>(T * q_dim);
        max_mixer = std::max(max_mixer, mq.used());
        failed = failed || mq.failed();
    }
    if (has_mtp) {
        Carver mm(mixer_base);
        b.mtp_eh = mm.take<float>(T * hc_dim * 2);
        max_mixer = std::max(max_mixer, mm.used());
        failed = failed || mm.failed();
    }
    cv.take_bytes(max_mixer);
    b.ws = cv.take_bytes(ws_bytes);
    b.ws_bytes = ws_bytes;
    b.lm_in = cv.take<float>(size_t(L.max_logit_rows) * size_t(c.n_embd));
    b.logits = (!reuse_fixed_logits && (tp_size == 1 || tp_rank == 0))
                   ? cv.take<float>(size_t(L.max_logit_rows) * size_t(c.n_vocab))
                   : nullptr;
    b.local_logits = (tp_size > 1) ? cv.take<float>(size_t(L.max_logit_rows) * size_t(local_vocab)) : nullptr;
    int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool_pos = nullptr, *seq = nullptr, *slot = nullptr,
            *pt = nullptr;
    b.meta_bytes =
        layout_meta(nullptr, L.max_tokens, L.max_seqs, max_pages, &tok, &cells, &pos, &pool_pos, &seq, &slot, &pt);
    failed = failed || b.meta_bytes == SIZE_MAX;
    b.meta_dev = static_cast<std::byte*>(cv.take_bytes(b.meta_bytes));
    b.ple_iota = (has_ple && ple_iota_ids > 0) ? cv.take<int32_t>(ple_iota_ids) : nullptr;
    // Last, so the other buffers keep the addresses they had before they existed. xn and tmp only hold a producer's
    // fused copy (decode/verify widths). x keeps the shared copy for every width: at prefill the fused producer is
    // off, but the first consumer still quantizes it into this buffer and the rest reuse it, as before.
    b.q8_1_rows = std::min<int64_t>(int64_t(T), kernels::q8_1_shared_max_tokens());
    const int64_t q8_1_tmp_n_in = std::max({int64_t(c.ssm_inner), int64_t(c.n_embd), int64_t(c.shared_ffn),
                                            int64_t(c.dense_ffn), int64_t(c.hc_rank), int64_t(c.n_head) * c.head_dim});
    const auto layout_q8_1 = [&](StepBuffers::Q8_1Copy& dst, int64_t n_in, int64_t rows) {
        dst.n_in = n_in;
        dst.bytes = kernels::q8_1_bytes(n_in, rows);
        dst.data = cv.take_bytes(dst.bytes);
    };
    layout_q8_1(b.q8_1_xn, hc_dim, b.q8_1_rows);
    layout_q8_1(b.q8_1_x, c.n_embd, int64_t(T));
    layout_q8_1(b.q8_1_tmp, q8_1_tmp_n_in, b.q8_1_rows);

    Carver ch(host);
    b.meta_host = static_cast<std::byte*>(ch.take_bytes(b.meta_bytes));
    size_t raw_bytes = 0;
    failed = failed || (has_ple && __builtin_mul_overflow(ple_ids, size_t(ple_row_bytes), &raw_bytes));
    b.ple_raw = has_ple ? ch.take_bytes(raw_bytes) : nullptr;

    if (failed || cv.failed() || ch.failed())
        return make_error("Qwen4::reserve: step buffers for {} tokens, {} sequences and context {} overflow size_t",
                          L.max_tokens, L.max_seqs, L.max_context);
    return std::pair{cv.used(), ch.used()};
}

Status check_limits(const StepLimits& L) {
    if (L.max_tokens <= 0 || L.max_seqs <= 0 || L.max_context <= 0 || L.max_logit_rows <= 0 || L.page_tokens <= 0)
        return make_error("Qwen4::reserve: every step limit must be positive (tokens {}, seqs {}, context {}, logit "
                          "rows {}, page tokens {})",
                          L.max_tokens, L.max_seqs, L.max_context, L.max_logit_rows, L.page_tokens);
    if (L.max_seqs > L.max_tokens || L.max_logit_rows > L.max_tokens)
        return make_error("Qwen4::reserve: {} sequences or {} logit rows can't exceed {} tokens per step", L.max_seqs,
                          L.max_logit_rows, L.max_tokens);
    if (L.max_context > std::numeric_limits<int32_t>::max())
        return make_error("Qwen4::reserve: context {} doesn't fit the int32 positions", L.max_context);
    return {};
}


} // namespace qwen4_detail

using namespace qwen4_detail;

Result<const StepBuffers*> Qwen4::Impl::select_buffers(const StepShape& shape, bool need_logits) const {
    const StepLimits& lim = scratch.limits;
    if (lim.max_tokens == 0)
        return make_error("Qwen4::forward: reserve() was not called");
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    const int64_t n_out = shape.all_logits ? T : shape.n_seqs;
    if (shape.n_seqs <= 0 || shape.n_seq_tokens <= 0 || shape.max_context <= 0)
        return make_error("Qwen4::forward: a step needs sequences, tokens and context ({}, {}, {})", shape.n_seqs,
                          shape.n_seq_tokens, shape.max_context);
    if (T <= lim.max_tokens && shape.n_seqs <= lim.max_seqs && shape.max_context <= lim.max_context &&
        (!need_logits || n_out <= lim.max_logit_rows))
        return &scratch.b;
    const StepLimits& plim = scratch.prefill_max_limits;
    const auto fits_prefill = [&](int64_t cap) {
        return cap > 0 && T <= cap && shape.n_seqs <= plim.max_seqs && shape.max_context <= plim.max_context &&
               (!need_logits || n_out <= plim.max_logit_rows);
    };
    // While the split buffers are mapped there is no full-size prefill set. A step of at most one half runs eagerly
    // on the first set, and the exact solo 2*half shape is enqueued on both sets by enqueue_pipelined(). Every other
    // shape that fits the mapped limits is rejected here: there is no buffer set to serve it.
    if (scratch.prefill_split_tokens > 0 && fits_prefill(scratch.prefill_mapped_tokens)) {
        if (T <= scratch.prefill_split_tokens)
            return &scratch.prefill_split[0];
        if (T == 2 * scratch.prefill_split_tokens && shape.n_seqs == 1) {
            if (shape.position_table)
                return make_error("Qwen4::forward: a position table cannot use the two-chunk prefill pipeline");
            return static_cast<const StepBuffers*>(nullptr);
        }
        return make_error("Qwen4::forward: the split prefill buffers serve at most {} tokens, or their exact solo {} "
                          "shape with one sequence; this step has {} tokens and {} sequences",
                          scratch.prefill_split_tokens, 2 * scratch.prefill_split_tokens, T, shape.n_seqs);
    }
    if (scratch.prefill_mapped_tokens > 0 && fits_prefill(scratch.prefill_mapped_tokens))
        return &scratch.prefill_b;
    return make_error("Qwen4::forward: the step ({} tokens, {} sequences, context {}, {} logit rows) exceeds the "
                      "reserved limits (decode {}, {}, {}, {}; mapped prefill {})",
                      T, shape.n_seqs, shape.max_context, need_logits ? n_out : 0, lim.max_tokens, lim.max_seqs,
                      lim.max_context, lim.max_logit_rows, scratch.prefill_mapped_tokens);
}

// Validates `plan` (and, with `rt`, its runtime), waits for the previous step's staging fence, then writes the
// metadata and, with `rt`, the PLE rows into the pinned staging.

size_t Qwen4::step_bytes(const StepLimits& limits) const {
    if (!check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits);
    auto sizes =
        layout_step_buffers(impl_->config, limits, max_pages_of(limits), ple_row_bytes_of(impl_->weights), ws, nullptr,
                            nullptr, b, -1, impl_->tp_rank, impl_->tp_size, impl_->local_vocab, false,
                            impl_->weights.has_mtp);
    return sizes ? sizes.value().first : SIZE_MAX;
}

size_t Qwen4::prefill_fixed_bytes(int max_prefill_tokens) const {
    const Qwen4Config& c = impl_->config;
    if (max_prefill_tokens <= 0 || !std::ranges::any_of(c.layers, &LayerConfig::ple))
        return 0;
    return align_up(size_t(max_prefill_tokens) * size_t(c.ple_n_heads()) * sizeof(int32_t), kScratchAlign);
}

size_t Qwen4::prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split) const {
    if (chunk_bytes == 0 || !check_limits(limits).ok())
        return SIZE_MAX;
    StepLimits cur = limits;
    size_t shared_residual_bytes = 0;
    if (split) {
        if (cur.max_tokens < 2 || cur.max_tokens % 2 != 0)
            return SIZE_MAX;
        const size_t hc_dim = size_t(impl_->config.hc_count) * size_t(impl_->config.n_embd);
        shared_residual_bytes =
            align_up(size_t(limits.max_tokens) * hc_dim * sizeof(float), kScratchAlign); // both halves, contiguous
        cur.max_tokens /= 2;
    }
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, cur);
    const bool reuse_fixed_logits =
        impl_->scratch.limits.max_tokens == 0 || cur.max_logit_rows <= impl_->scratch.limits.max_logit_rows;
    auto sizes = layout_step_buffers(impl_->config, cur, max_pages_of(limits), ple_row_bytes_of(impl_->weights), ws,
                                     nullptr, nullptr, b, /*ple_iota_tokens=*/0, impl_->tp_rank, impl_->tp_size,
                                     impl_->local_vocab, reuse_fixed_logits, impl_->weights.has_mtp, split);
    if (!sizes)
        return SIZE_MAX;
    size_t bytes = sizes.value().first;
    if (split) {
        if (bytes > (SIZE_MAX - shared_residual_bytes) / 2)
            return SIZE_MAX;
        bytes = shared_residual_bytes + 2 * bytes;
    }
    return bytes == 0 ? 0 : (bytes - 1) / chunk_bytes + 1;
}

size_t Qwen4::prefill_chunks_for(int max_tokens, bool split) const {
    const StepScratch& s = impl_->scratch;
    if (max_tokens < 0)
        return SIZE_MAX;
    if (max_tokens <= s.limits.max_tokens)
        return 0;
    if (s.prefill_max_limits.max_tokens == 0 || max_tokens > s.prefill_max_limits.max_tokens ||
        s.prefill_chunk_bytes == 0)
        return SIZE_MAX;
    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = max_tokens;
    cur.max_logit_rows = std::min(cur.max_logit_rows, max_tokens);
    return prefill_chunks_for(cur, s.prefill_chunk_bytes, split);
}

size_t Qwen4::mapped_prefill_bytes() const {
    return impl_->scratch.prefill_device ? impl_->scratch.prefill_device->mapped_bytes() : 0;
}

int64_t Qwen4::prefill_step_capacity() const {
    const StepScratch& s = impl_->scratch;
    return std::max<int64_t>(s.limits.max_tokens, s.prefill_split_tokens > 0 ? s.prefill_split_tokens
                                                                               : s.prefill_mapped_tokens);
}

bool Qwen4::pipeline_capable(int64_t n, int64_t min_tokens) const {
    const Impl& m = *impl_;
    // Legality and profitability only. Two equal contiguous halves need an even token count and TP=2 (the second
    // stream and communicator); `min_tokens` is the chunk length at which the first chunk's fill and the last
    // chunk's drain are known to be paid for by the hidden reduces. Which kernel launch decompositions differ
    // between the two halves is a quality question measured against KLD, not a scheduling gate.
    return m.tp_size == 2 && n > 0 && n % 2 == 0 && n >= min_tokens;
}

size_t Qwen4::fixed_step_bytes() const {
    return impl_->scratch.device ? impl_->scratch.device->bytes() : 0;
}

void Qwen4::release_elastic() {
    StepScratch& s = impl_->scratch;
    if (s.host_staging_pending) {
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_split_tokens = 0;
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
}

Status Qwen4::reserve(const StepLimits& limits) {
    AM_CHECK(check_limits(limits));
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    if (s.host_staging_pending) { // the old buffers may still be in use
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }
    const int64_t max_pages = max_pages_of(limits);
    const uint64_t ple_row_bytes = ple_row_bytes_of(m.weights);
    const size_t ws = compute_step_ws(m.config, m.weights, limits);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, limits, max_pages, ple_row_bytes, ws, nullptr, nullptr, b,
                                                 -1, m.tp_rank, m.tp_size, m.local_vocab, false, m.weights.has_mtp));

    // Free the old reservation first, so the two never coexist.
    s.limits = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_split_tokens = 0;
    s.device.reset();
    s.host.reset();
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(sizes.second));
    AM_CHECK(layout_step_buffers(m.config, limits, max_pages, ple_row_bytes, ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), b, -1, m.tp_rank, m.tp_size, m.local_vocab,
                                 false, m.weights.has_mtp));
    if (b.ple_iota != nullptr) {
        std::vector<int32_t> iota(size_t(limits.max_tokens) * size_t(m.config.ple_n_heads()));
        std::iota(iota.begin(), iota.end(), 0);
        AM_TRY(const gpu::Stream stream, gpu::Stream::create(m.device));
        gpu::copy_async(b.ple_iota, iota.data(), iota.size() * sizeof(int32_t), stream);
        stream.sync();
    }
    if (!s.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.host_staging_done.emplace(std::move(ev));
    }
    s.device.emplace(std::move(dev));
    s.host.emplace(std::move(host));
    s.b = b;
    s.max_pages = max_pages;
    s.ple_row_bytes = ple_row_bytes;
    if (m.ple_io)
        m.ple_io->reserve(limits.max_tokens);
    s.limits = limits;
    return {};
}

Status Qwen4::reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                              const StepLimits& max_prefill_limits) {
    AM_CHECK(check_limits(decode_limits));
    AM_CHECK(check_limits(max_prefill_limits));
    if (decode_limits.page_tokens != max_prefill_limits.page_tokens)
        return make_error("Qwen4::reserve_elastic: decode page_tokens ({}) != prefill page_tokens ({})",
                          decode_limits.page_tokens, max_prefill_limits.page_tokens);
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    if (s.host_staging_pending) {
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }

    const int64_t max_pages = std::max(max_pages_of(decode_limits), max_pages_of(max_prefill_limits));
    const uint64_t ple_row_bytes = ple_row_bytes_of(m.weights);
    const int64_t max_tok = std::max(decode_limits.max_tokens, max_prefill_limits.max_tokens);
    const bool reuse_pf_logits = max_prefill_limits.max_logit_rows <= decode_limits.max_logit_rows;
    const size_t dec_ws = compute_step_ws(m.config, m.weights, decode_limits);
    StepBuffers dec_b;
    AM_TRY(const auto dec_sizes,
           layout_step_buffers(m.config, decode_limits, max_pages, ple_row_bytes, dec_ws, nullptr, nullptr, dec_b,
                               /*ple_iota_tokens=*/max_tok, m.tp_rank, m.tp_size, m.local_vocab, false,
                               m.weights.has_mtp));

    size_t prefill_va_bytes = 0;
    size_t prefill_host_bytes = 0;
    size_t split_meta_bytes = 0;
    if (max_prefill_limits.max_tokens > decode_limits.max_tokens) {
        const size_t pf_ws = compute_step_ws(m.config, m.weights, max_prefill_limits);
        StepBuffers pf_b;
        AM_TRY(const auto pf_sizes,
               layout_step_buffers(m.config, max_prefill_limits, max_pages, ple_row_bytes, pf_ws, nullptr, nullptr,
                                   pf_b, /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                   m.weights.has_mtp));
        prefill_va_bytes = pf_sizes.first;
        prefill_host_bytes = pf_sizes.second;
        // The two-chunk pipeline maps two half-size buffer sets and one chunk-wide residual instead of one full-size
        // set, so `--spec mtp` can read the whole chunk's residual contiguously in after_prefill.
        if (m.tp_size == 2 && max_prefill_limits.max_tokens >= 256) {
            StepLimits half = max_prefill_limits;
            half.max_tokens /= 2;
            const size_t hc_dim = size_t(m.config.hc_count) * size_t(m.config.n_embd);
            const size_t shared_residual =
                align_up(size_t(max_prefill_limits.max_tokens) * hc_dim * sizeof(float), kScratchAlign);
            const size_t half_ws = compute_step_ws(m.config, m.weights, half);
            StepBuffers hb;
            AM_TRY(const auto half_sizes,
                   layout_step_buffers(m.config, half, max_pages, ple_row_bytes, half_ws, nullptr, nullptr, hb,
                                       /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                       m.weights.has_mtp, /*omit_residual=*/true));
            const size_t split_va =
                shared_residual + align_up(half_sizes.first, kScratchAlign) + align_up(half_sizes.first, kScratchAlign);
            prefill_va_bytes = std::max(prefill_va_bytes, split_va);
            int32_t *a, *b2, *c2, *d2, *e2, *f2, *g2;
            split_meta_bytes =
                layout_meta(nullptr, half.max_tokens, half.max_seqs, max_pages, &a, &b2, &c2, &d2, &e2, &f2, &g2);
        }
    }

    const size_t host_bytes = std::max(dec_sizes.second, prefill_host_bytes);

    s.limits = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_split_tokens = 0;
    s.device.reset();
    s.host.reset();

    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, dec_sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    AM_CHECK(layout_step_buffers(m.config, decode_limits, max_pages, ple_row_bytes, dec_ws,
                                 static_cast<std::byte*>(dev.data()), static_cast<std::byte*>(host.host()), dec_b,
                                 /*ple_iota_tokens=*/max_tok, m.tp_rank, m.tp_size, m.local_vocab, false,
                                 m.weights.has_mtp));
    // Re-carve host pointers so meta_host and ple_raw cover the larger of decode and prefill staging.
    {
        const size_t max_meta = std::max(dec_b.meta_bytes, [&]() {
            int32_t *a, *b2, *c2, *d2, *e2, *f2, *g2;
            return layout_meta(nullptr, max_prefill_limits.max_tokens, max_prefill_limits.max_seqs, max_pages, &a,
                               &b2, &c2, &d2, &e2, &f2, &g2);
        }());
        Carver ch(static_cast<std::byte*>(host.host()));
        dec_b.meta_host = static_cast<std::byte*>(ch.take_bytes(max_meta));
        const bool has_ple = std::ranges::any_of(m.config.layers, &LayerConfig::ple);
        size_t raw_bytes = 0;
        if (has_ple &&
            __builtin_mul_overflow(size_t(max_tok) * size_t(m.config.ple_n_heads()), size_t(ple_row_bytes), &raw_bytes))
            return make_error("Qwen4::reserve_elastic: PLE host staging overflows");
        dec_b.ple_raw = has_ple ? ch.take_bytes(raw_bytes) : nullptr;
        if (ch.failed())
            return make_error("Qwen4::reserve_elastic: host staging overflows");
        if (ch.used() > host.bytes()) {
            // Reallocate host staging to exact combined size if decode had more seqs and prefill had more tokens.
            AM_TRY(host, gpu::PinnedBuffer::create(ch.used()));
            Carver ch2(static_cast<std::byte*>(host.host()));
            dec_b.meta_host = static_cast<std::byte*>(ch2.take_bytes(max_meta));
            dec_b.ple_raw = has_ple ? ch2.take_bytes(raw_bytes) : nullptr;
            if (ch2.failed())
                return make_error("Qwen4::reserve_elastic: host staging overflows");
        }
    }
    if (dec_b.ple_iota != nullptr) {
        std::vector<int32_t> iota(size_t(max_tok) * size_t(m.config.ple_n_heads()));
        std::iota(iota.begin(), iota.end(), 0);
        AM_TRY(const gpu::Stream stream, gpu::Stream::create(m.device));
        gpu::copy_async(dec_b.ple_iota, iota.data(), iota.size() * sizeof(int32_t), stream);
        stream.sync();
    }
    if (prefill_va_bytes > 0) {
        AM_TRY(gpu::VirtualBuffer vb, gpu::VirtualBuffer::reserve(pool, prefill_va_bytes, {m.device}));
        s.prefill_device.emplace(std::move(vb));
    }
    if (!s.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.host_staging_done.emplace(std::move(ev));
    }
    s.device.emplace(std::move(dev));
    s.host.emplace(std::move(host));
    s.b = dec_b;
    s.max_pages = max_pages;
    s.ple_row_bytes = ple_row_bytes;
    if (m.ple_io)
        m.ple_io->reserve(int(max_tok));
    s.limits = decode_limits;
    s.prefill_max_limits = max_prefill_limits;
    s.prefill_mapped_tokens = 0;
    s.prefill_split_tokens = 0;
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_chunk_bytes = pool.chunk_bytes();
    if (m.tp_size == 2) {
        if (split_meta_bytes > 0) {
            AM_TRY(gpu::PinnedBuffer meta, gpu::PinnedBuffer::create(2 * split_meta_bytes));
            s.pipeline_meta_host.emplace(std::move(meta));
        }
        s.layer_events.clear();
        s.layer_events.reserve(size_t(m.config.n_layer));
        for (int i = 0; i < m.config.n_layer; ++i) {
            AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
            s.layer_events.emplace_back(std::move(ev));
        }
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.pipeline_done.emplace(std::move(ev));
    }
    return {};
}


} // namespace am
