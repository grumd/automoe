#include "gpu/device.h"
#include "kernels/arch/dsa.h"
#include "model/nemochonk/nemochonk_internal.h"

#include <algorithm>
#include <limits>

namespace am {

namespace nemochonk_detail {

size_t compute_step_ws(const NemochonkConfig& c, const NemochonkWeights& w, const StepLimits& L) {
    size_t ws = Carver::kAlign;
    // Span prefill runs layer activations in sub-chunks, so workspace scales with the sub-chunk, not the span.
    // Activation buffers keep at least one full sub-chunk so a non-span step up to the sub-chunk size also fits.
    const int64_t act_tokens = std::min<int64_t>(L.max_tokens, kSpanSubchunkTokens);
    const int64_t lm_tokens = std::max<int64_t>(act_tokens, std::min<int64_t>(L.max_logit_rows, kSpanSubchunkTokens));
    const auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor == nullptr)
            return;
        ws = std::max(ws, kernels::matmul_workspace_bytes(dw.tensor->type, dw.view().n_in, n_tok));
    };
    consider(w.global.output, lm_tokens);
    const auto consider_layer = [&](const NemochonkLayerWeights& lw) {
        for (const DenseWeight* dw :
             {&lw.gdp.q,          &lw.gdp.k,       &lw.gdp.v,           &lw.gdp.out,        &lw.gdp.gate,
              &lw.gdp.alpha,      &lw.gdp.beta,    &lw.mqa.q,           &lw.mqa.k,          &lw.mqa.v,
              &lw.mqa.out,        &lw.mqa.index_q, &lw.mqa.index_k,     &lw.mqa.index_proj, &lw.dense_ffn.up,
              &lw.dense_ffn.down, &lw.moe.router,  &lw.moe.latent_down, &lw.moe.latent_up,  &lw.moe.shared_up,
              &lw.moe.shared_down})
            consider(*dw, act_tokens);
    };
    for (const NemochonkLayerWeights& lw : w.layers)
        consider_layer(lw);
    if (w.has_mtp) {
        consider(w.mtp.eh_proj, act_tokens);
        consider(w.mtp.output, lm_tokens);
        consider_layer(w.mtp.layer);
    }

    const bool has_sparse = c.n_sparse_layers() > 0 || w.has_mtp;
    if (has_sparse) {
        for (int64_t t = 1; t <= act_tokens; ++t)
            ws = std::max(ws, kernels::dsa_attend_workspace_bytes(t, c.n_head, c.n_head_kv, c.head_dim, c.index_top_k));
        // Split-KV T==1 decode selection uses a context-sized L2 score buffer; TP=2 decode reserves its fixed
        // merge exchange buffer before it so the two never alias.
        const size_t tp_merge_ws = kernels::dsa_indexer_tp_merge_workspace_bytes(c.index_top_k);
        const size_t select_ws = kernels::dsa_indexer_select_workspace_bytes(L.max_context);
        ws = std::max(ws, tp_merge_ws + select_ws);
    }
    return (ws + Carver::kAlign - 1) / Carver::kAlign * Carver::kAlign;
}

size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, int32_t** tokens, int32_t** cells,
                   int32_t** seq_ids, int32_t** slot_ids, int32_t** page_table) {
    Carver cv(base);
    size_t pt_count = 0;
    const bool overflow = __builtin_mul_overflow(size_t(n_seqs), size_t(page_stride), &pt_count);
    *tokens = cv.take<int32_t>(size_t(T));
    *cells = cv.take<int32_t>(size_t(T));
    *seq_ids = cv.take<int32_t>(size_t(T));
    *slot_ids = cv.take<int32_t>(size_t(n_seqs));
    *page_table = cv.take<int32_t>(pt_count);
    return overflow || cv.failed() ? SIZE_MAX : cv.used();
}

Result<std::pair<size_t, size_t>> layout_step_buffers(const NemochonkConfig& c, const StepLimits& L, int64_t max_pages,
                                                      size_t ws_bytes, std::byte* dev, std::byte* host, StepBuffers& b,
                                                      bool reuse_fixed_logits, int tp_rank, int tp_size,
                                                      int64_t local_vocab) {
    bool overflow = false;
    const auto mul = [&](size_t a, size_t d) {
        size_t r = 0;
        if (__builtin_mul_overflow(a, d, &r)) {
            overflow = true;
            return size_t(0);
        }
        return r;
    };
    const size_t T_span = size_t(L.max_tokens);
    const size_t T = std::min<size_t>(T_span, size_t(kSpanSubchunkTokens));
    const size_t E = size_t(c.n_embd);
    const size_t S = size_t(c.n_stream);
    const size_t conv_dim = size_t(c.gdp_conv_dim());
    const size_t gdp_tmp_width =
        size_t(std::max({int64_t(c.gdp_q_dim()), c.gdp_k_dim(), c.gdp_v_dim(), int64_t(c.ssm_inner)}));
    const size_t n_v_heads = size_t(c.ssm_n_v_head);
    const size_t ffn_width = size_t(std::max(c.dense_ffn, c.expert_ffn));
    const size_t latent = size_t(std::max(0, c.moe_latent));
    const bool overlap_moe = L.max_tokens <= 64;

    Carver cv(dev);
    b.residual = cv.take<float>(mul(mul(T_span, S), E));
    const bool span = T_span >= size_t(kSpanMinTokens);
    b.head_h = span ? cv.take<float>(mul(T_span, E)) : nullptr;
    b.span_latent = (span && c.moe_latent > 0) ? cv.take<float>(mul(T_span, latent)) : nullptr;
    b.span_topk_ids = span ? cv.take<int32_t>(mul(T_span, size_t(c.n_expert_used))) : nullptr;
    b.span_topk_weights = span ? cv.take<float>(mul(T_span, size_t(c.n_expert_used))) : nullptr;
    b.xn = cv.take<float>(mul(T, E));
    b.x = cv.take<float>(mul(T, E));
    b.shortcut = cv.take<float>(mul(T, E));
    b.blk_out = cv.take<float>(mul(T, E));
    // Keep decode/verify routing outputs outside shared scratch so pre-attention MoE overlaps the mixer.
    b.can_overlap_moe = overlap_moe;
    if (overlap_moe) {
        b.moe_latent_in = cv.take<float>(mul(T, latent));
        b.topk_ids = cv.take<int32_t>(mul(T, size_t(c.n_expert_used)));
        b.topk_weights = cv.take<float>(mul(T, size_t(c.n_expert_used)));
    }

    const auto layout_gdp = [&](std::byte* base) -> size_t {
        Carver cc(base);
        b.gdp_qkv = cc.take<float>(mul(T, conv_dim));
        b.gdp_conv = cc.take<float>(mul(T, conv_dim));
        b.gdp_tmp = cc.take<float>(mul(T, gdp_tmp_width));
        b.gdp_alpha = cc.take<float>(mul(T, n_v_heads));
        b.gdp_beta_logit = cc.take<float>(mul(mul(T, n_v_heads), size_t(c.gdp_householder)));
        b.gdp_g = cc.take<float>(mul(T, n_v_heads));
        b.gdp_beta = cc.take<float>(mul(mul(T, n_v_heads), size_t(c.gdp_householder)));
        b.gdp_rec = b.gdp_qkv;
        return cc.failed() ? SIZE_MAX : cc.used();
    };
    const auto layout_mqa = [&](std::byte* base) -> size_t {
        Carver cc(base);
        b.mqa_q = cc.take<float>(mul(T, size_t(c.mqa_q_dim())));
        b.mqa_k = cc.take<float>(mul(T, size_t(c.mqa_kv_dim())));
        b.mqa_v = cc.take<float>(mul(T, size_t(c.mqa_kv_dim())));
        b.mqa_attn = cc.take<float>(mul(T, size_t(c.mqa_q_dim())));
        b.idx_q_in = cc.take<float>(mul(T, E));
        b.idx_q = cc.take<float>(mul(T, size_t(c.index_q_dim())));
        b.idx_k_raw = cc.take<float>(mul(T, size_t(c.index_head_dim)));
        b.idx_weights = cc.take<float>(mul(T, size_t(c.index_n_head)));
        b.sel_pos = cc.take<int32_t>(mul(T, size_t(c.index_top_k)));
        b.sel_cnt = cc.take<int32_t>(T);
        return cc.failed() ? SIZE_MAX : cc.used();
    };
    const auto layout_ffn = [&](std::byte* base) -> size_t {
        Carver cc(base);
        b.ffn_tmp = cc.take<float>(mul(T, ffn_width));
        if (!overlap_moe)
            b.moe_latent_in = cc.take<float>(mul(T, latent));
        b.moe_latent_out = cc.take<float>(mul(T, latent));
        b.router_logits = cc.take<float>(mul(T, size_t(c.n_expert)));
        if (!overlap_moe) {
            b.topk_ids = cc.take<int32_t>(mul(T, size_t(c.n_expert_used)));
            b.topk_weights = cc.take<float>(mul(T, size_t(c.n_expert_used)));
        }
        return cc.failed() ? SIZE_MAX : cc.used();
    };

    const size_t gdp_bytes = layout_gdp(nullptr);
    const size_t mqa_bytes = layout_mqa(nullptr);
    const size_t ffn_bytes = layout_ffn(nullptr);
    const size_t mtp_bytes = mul(mul(T, size_t(2) * E), sizeof(float));
    size_t scratch_bytes = std::max({gdp_bytes, mqa_bytes, ffn_bytes, mtp_bytes});
    if (scratch_bytes == SIZE_MAX || overflow)
        return make_error("Nemochonk::reserve: step buffers for {} tokens, {} sequences and context {} overflow size_t",
                          L.max_tokens, L.max_seqs, L.max_context);
    scratch_bytes = (scratch_bytes + Carver::kAlign - 1) / Carver::kAlign * Carver::kAlign;
    b.scratch = static_cast<std::byte*>(cv.take_bytes(scratch_bytes));
    b.scratch_bytes = scratch_bytes;
    if (dev != nullptr) {
        // Carve every branch from the same shared base; only one branch is live at a time.
        layout_gdp(b.scratch);
        layout_mqa(b.scratch);
        layout_ffn(b.scratch);
        b.mtp_eh = reinterpret_cast<float*>(b.scratch);
    } else {
        b.head_h = nullptr;
        b.span_latent = nullptr;
        b.span_topk_ids = nullptr;
        b.span_topk_weights = nullptr;
        b.gdp_qkv = b.gdp_conv = b.gdp_tmp = b.gdp_alpha = b.gdp_beta_logit = b.gdp_g = b.gdp_beta = b.gdp_rec =
            nullptr;
        b.mqa_q = b.mqa_k = b.mqa_v = b.mqa_attn = nullptr;
        b.idx_q_in = b.idx_q = b.idx_k_raw = b.idx_weights = nullptr;
        b.sel_pos = nullptr;
        b.sel_cnt = nullptr;
        b.can_overlap_moe = false;
        b.ffn_tmp = b.moe_latent_in = b.moe_latent_out = b.router_logits = b.topk_weights = nullptr;
        b.topk_ids = nullptr;
        b.mtp_eh = nullptr;
    }

    b.ws = cv.take_bytes(ws_bytes);
    b.ws_bytes = ws_bytes;
    b.lm_in = cv.take<float>(mul(size_t(L.max_logit_rows), E));
    b.logits = (!reuse_fixed_logits && (tp_size == 1 || tp_rank == 0))
                   ? cv.take<float>(mul(size_t(L.max_logit_rows), size_t(c.n_vocab)))
                   : nullptr;
    b.local_logits =
        (tp_size > 1) ? cv.take<float>(mul(size_t(L.max_logit_rows), size_t(local_vocab))) : nullptr;
    int32_t *tok = nullptr, *cells = nullptr, *seq = nullptr, *slot = nullptr, *pt = nullptr;
    b.meta_bytes = layout_meta(nullptr, L.max_tokens, L.max_seqs, max_pages, &tok, &cells, &seq, &slot, &pt);
    if (b.meta_bytes == SIZE_MAX)
        overflow = true;
    b.meta_dev = static_cast<std::byte*>(cv.take_bytes(b.meta_bytes == SIZE_MAX ? 0 : b.meta_bytes));

    Carver ch(host);
    b.meta_host = static_cast<std::byte*>(ch.take_bytes(b.meta_bytes == SIZE_MAX ? 0 : b.meta_bytes));

    if (overflow || cv.failed() || ch.failed() || gdp_bytes == SIZE_MAX || mqa_bytes == SIZE_MAX ||
        ffn_bytes == SIZE_MAX || mtp_bytes == SIZE_MAX)
        return make_error("Nemochonk::reserve: step buffers for {} tokens, {} sequences and context {} overflow size_t",
                          L.max_tokens, L.max_seqs, L.max_context);
    return std::pair{cv.used(), ch.used()};
}

Status check_limits(const StepLimits& L) {
    if (L.max_tokens <= 0 || L.max_seqs <= 0 || L.max_context <= 0 || L.max_logit_rows <= 0 || L.page_tokens <= 0)
        return make_error("Nemochonk::reserve: every step limit must be positive (tokens {}, seqs {}, context {}, "
                          "logit rows {}, page tokens {})",
                          L.max_tokens, L.max_seqs, L.max_context, L.max_logit_rows, L.page_tokens);
    if (L.max_seqs > L.max_tokens || L.max_logit_rows > L.max_tokens)
        return make_error("Nemochonk::reserve: {} sequences or {} logit rows can't exceed {} tokens per step",
                          L.max_seqs, L.max_logit_rows, L.max_tokens);
    if (L.max_context > std::numeric_limits<int32_t>::max())
        return make_error("Nemochonk::reserve: context {} doesn't fit the int32 positions", L.max_context);
    return {};
}

} // namespace nemochonk_detail

using namespace nemochonk_detail;

Result<const StepBuffers*> Nemochonk::Impl::select_buffers(const StepShape& shape, bool need_logits) const {
    const StepLimits& lim = scratch.limits;
    if (lim.max_tokens == 0)
        return make_error("Nemochonk::forward: reserve() was not called");
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    const int64_t n_out = shape.all_logits ? T : shape.n_seqs;
    if (shape.n_seqs <= 0 || shape.n_seq_tokens <= 0 || shape.max_context <= 0)
        return make_error("Nemochonk::forward: a step needs sequences, tokens and context ({}, {}, {})", shape.n_seqs,
                          shape.n_seq_tokens, shape.max_context);
    if (T <= lim.max_tokens && shape.n_seqs <= lim.max_seqs && shape.max_context <= lim.max_context &&
        (!need_logits || n_out <= lim.max_logit_rows))
        return &scratch.b;
    const StepLimits& plim = scratch.prefill_max_limits;
    if (scratch.prefill_mapped_tokens > 0 && T <= scratch.prefill_mapped_tokens && shape.n_seqs <= plim.max_seqs &&
        shape.max_context <= plim.max_context && (!need_logits || n_out <= plim.max_logit_rows))
        return &scratch.prefill_b;
    return make_error("Nemochonk::forward: the step ({} tokens, {} sequences, context {}, {} logit rows) exceeds the "
                      "reserved limits (decode {}, {}, {}, {}; mapped prefill {})",
                      T, shape.n_seqs, shape.max_context, need_logits ? n_out : 0, lim.max_tokens, lim.max_seqs,
                      lim.max_context, lim.max_logit_rows, scratch.prefill_mapped_tokens);
}

size_t Nemochonk::step_bytes(const StepLimits& limits) const {
    if (!check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits);
    auto sizes = layout_step_buffers(impl_->config, limits, max_pages_of(limits), ws, nullptr, nullptr, b, false,
                                     impl_->tp_rank, impl_->tp_size, impl_->local_vocab);
    return sizes ? sizes.value().first : SIZE_MAX;
}

size_t Nemochonk::prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split) const {
    if (split || chunk_bytes == 0 || !check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits);
    const bool reuse_fixed_logits =
        impl_->scratch.limits.max_tokens == 0 || limits.max_logit_rows <= impl_->scratch.limits.max_logit_rows;
    auto sizes = layout_step_buffers(impl_->config, limits, max_pages_of(limits), ws, nullptr, nullptr, b,
                                     reuse_fixed_logits, impl_->tp_rank, impl_->tp_size, impl_->local_vocab);
    if (!sizes)
        return SIZE_MAX;
    const size_t bytes = sizes.value().first;
    return bytes == 0 ? 0 : (bytes - 1) / chunk_bytes + 1;
}

int Nemochonk::prefill_moe_tokens(int tokens) const {
    return tokens <= 0 ? tokens : int(span_subchunk_size(tokens));
}

size_t Nemochonk::prefill_chunks_for(int max_tokens, bool split) const {
    const StepScratch& s = impl_->scratch;
    if (max_tokens < 0 || split)
        return SIZE_MAX;
    if (max_tokens <= s.limits.max_tokens)
        return 0;
    if (s.prefill_max_limits.max_tokens == 0 || max_tokens > s.prefill_max_limits.max_tokens ||
        s.prefill_chunk_bytes == 0)
        return SIZE_MAX;
    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = max_tokens;
    cur.max_logit_rows = std::min(cur.max_logit_rows, max_tokens);
    return prefill_chunks_for(cur, s.prefill_chunk_bytes, false);
}

size_t Nemochonk::mapped_prefill_bytes() const {
    return impl_->scratch.prefill_device ? impl_->scratch.prefill_device->mapped_bytes() : 0;
}

int64_t Nemochonk::prefill_step_capacity() const {
    const StepScratch& s = impl_->scratch;
    // One forward call (e.g. the MTP post-prefill pass) must match the balanced activation sub-chunk size used
    // to size MoeExecutor scratch, on both the fixed reserve and the currently mapped span prefill buffers.
    const int64_t fixed_usable = span_subchunk_size(s.limits.max_tokens);
    const int64_t mapped_usable = span_subchunk_size(s.prefill_mapped_tokens);
    return std::max<int64_t>(fixed_usable, mapped_usable);
}

bool Nemochonk::pipeline_capable(int64_t n_tokens, int64_t min_tokens) const {
    (void)n_tokens;
    (void)min_tokens;
    return false;
}

size_t Nemochonk::fixed_step_bytes() const {
    return impl_->scratch.device ? impl_->scratch.device->bytes() : 0;
}

namespace {

void wait_staging(StepScratch& s) {
    if (s.host_staging_pending) {
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }
}

void clear_reservation(StepScratch& s) {
    s.limits = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
    s.prefill_device.reset();
    s.prefill_b = {};
    s.device.reset();
    s.host.reset();
    s.span_route_host.reset();
    s.span_route_tokens = 0;
}


} // namespace

void Nemochonk::release_elastic() {
    StepScratch& s = impl_->scratch;
    wait_staging(s);
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
}

Status Nemochonk::reserve(const StepLimits& limits) {
    AM_CHECK(check_limits(limits));
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    wait_staging(s);
    const int64_t max_pages = max_pages_of(limits);
    const size_t ws = compute_step_ws(m.config, m.weights, limits);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, limits, max_pages, ws, nullptr, nullptr, b, false,
                                                 m.tp_rank, m.tp_size, m.local_vocab));
    clear_reservation(s);
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(sizes.second));
    const size_t route_host_bytes = size_t(limits.max_tokens) * size_t(std::max(1, m.config.n_expert_used)) *
                                    (sizeof(int32_t) + sizeof(float));
    AM_TRY(gpu::PinnedBuffer route_host, gpu::PinnedBuffer::create(route_host_bytes));
    AM_CHECK(layout_step_buffers(m.config, limits, max_pages, ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), b, false, m.tp_rank, m.tp_size,
                                 m.local_vocab));
    if (!s.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.host_staging_done.emplace(std::move(ev));
    }
    s.device.emplace(std::move(dev));
    s.host.emplace(std::move(host));
    s.span_route_host.emplace(std::move(route_host));
    s.span_route_tokens = limits.max_tokens;
    s.b = b;
    s.max_pages = max_pages;
    s.limits = limits;
    return {};
}

Status Nemochonk::reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                                  const StepLimits& max_prefill_limits) {
    AM_CHECK(check_limits(decode_limits));
    AM_CHECK(check_limits(max_prefill_limits));
    if (decode_limits.page_tokens != max_prefill_limits.page_tokens)
        return make_error("Nemochonk::reserve_elastic: decode page_tokens ({}) != prefill page_tokens ({})",
                          decode_limits.page_tokens, max_prefill_limits.page_tokens);
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    wait_staging(s);

    const int64_t max_pages = std::max(max_pages_of(decode_limits), max_pages_of(max_prefill_limits));
    const size_t dec_ws = compute_step_ws(m.config, m.weights, decode_limits);
    StepBuffers dec_b;
    AM_TRY(const auto dec_sizes,
           layout_step_buffers(m.config, decode_limits, max_pages, dec_ws, nullptr, nullptr, dec_b, false, m.tp_rank,
                               m.tp_size, m.local_vocab));
    size_t prefill_va_bytes = 0;
    if (max_prefill_limits.max_tokens > decode_limits.max_tokens) {
        StepBuffers pf_b;
        const bool reuse_logits = max_prefill_limits.max_logit_rows <= decode_limits.max_logit_rows;
        AM_TRY(const auto pf_sizes, layout_step_buffers(m.config, max_prefill_limits, max_pages,
                                                        compute_step_ws(m.config, m.weights, max_prefill_limits),
                                                        nullptr, nullptr, pf_b, reuse_logits, m.tp_rank, m.tp_size,
                                                        m.local_vocab));
        prefill_va_bytes = pf_sizes.first;
    }
    int32_t *tok = nullptr, *cells = nullptr, *seq = nullptr, *slot = nullptr, *pt = nullptr;
    const size_t pf_meta_bytes = layout_meta(nullptr, max_prefill_limits.max_tokens, max_prefill_limits.max_seqs,
                                             max_pages, &tok, &cells, &seq, &slot, &pt);
    if (pf_meta_bytes == SIZE_MAX)
        return make_error("Nemochonk::reserve_elastic: prefill metadata overflows");
    const size_t host_bytes = std::max(dec_sizes.second, pf_meta_bytes);

    clear_reservation(s);
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, dec_sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    const int64_t route_tokens = std::max(max_prefill_limits.max_tokens, decode_limits.max_tokens);
    const size_t route_host_bytes = size_t(route_tokens) * size_t(std::max(1, m.config.n_expert_used)) *
                                    (sizeof(int32_t) + sizeof(float));
    AM_TRY(gpu::PinnedBuffer route_host, gpu::PinnedBuffer::create(route_host_bytes));
    AM_CHECK(layout_step_buffers(m.config, decode_limits, max_pages, dec_ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), dec_b, false, m.tp_rank, m.tp_size,
                                 m.local_vocab));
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
    s.span_route_host.emplace(std::move(route_host));
    s.span_route_tokens = route_tokens;
    s.b = dec_b;
    s.max_pages = max_pages;
    s.limits = decode_limits;
    s.prefill_max_limits = max_prefill_limits;
    s.prefill_chunk_bytes = pool.chunk_bytes();
    return {};
}

Status Nemochonk::resize_prefill(int max_tokens, bool split) {
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    if (max_tokens < 0)
        return make_error("Nemochonk::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (split)
        return make_error("Nemochonk::resize_prefill: the two-chunk prefill pipeline is not supported");
    if (max_tokens <= s.limits.max_tokens) {
        if (s.prefill_device && s.prefill_device->mapped_bytes() > 0)
            AM_CHECK(s.prefill_device->resize(0));
        s.prefill_mapped_tokens = 0;
        s.prefill_b = {};
        return {};
    }
    if (!s.prefill_device || max_tokens > s.prefill_max_limits.max_tokens)
        return make_error("Nemochonk::resize_prefill: max_tokens ({}) exceeds elastic limit ({})", max_tokens,
                          s.prefill_max_limits.max_tokens);
    if (max_tokens == s.prefill_mapped_tokens)
        return {};
    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = max_tokens;
    cur.max_logit_rows = std::min(cur.max_logit_rows, max_tokens);
    const bool reuse_logits = cur.max_logit_rows <= s.limits.max_logit_rows;
    const size_t ws = compute_step_ws(m.config, m.weights, cur);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, cur, s.max_pages, ws, nullptr, nullptr, b, reuse_logits,
                                                 m.tp_rank, m.tp_size, m.local_vocab));
    AM_CHECK(s.prefill_device->resize(sizes.first));
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, ws, static_cast<std::byte*>(s.prefill_device->data()),
                                 nullptr, b, reuse_logits, m.tp_rank, m.tp_size, m.local_vocab));
    if (reuse_logits)
        b.logits = s.b.logits;
    b.meta_host = s.b.meta_host;
    s.prefill_b = b;
    s.prefill_mapped_tokens = max_tokens;
    return {};
}

} // namespace am
