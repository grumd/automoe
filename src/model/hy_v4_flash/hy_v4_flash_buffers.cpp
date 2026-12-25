#include "model/hy_v4_flash/hy_v4_flash_internal.h"

namespace am {

namespace hy_v4_flash_detail {

size_t dfly_tap_buffer_bytes(const HyV4FlashConfig& c, int n_dfly_layers, int max_rows) {
    if (n_dfly_layers <= 0 || max_rows <= 0)
        return 0;
    Carver cv(nullptr);
    cv.take<float>(size_t(max_rows) * size_t(c.n_embd));
    cv.take<int32_t>(size_t(n_dfly_layers) * size_t(max_rows) * size_t(c.indexer_top_k));
    return cv.failed() ? SIZE_MAX : cv.used();
}

Status allocate_dfly_tap(int device, const HyV4FlashConfig& c, DflyTapState& tap, int max_rows) {
    if (!tap.enabled)
        return {};
    const size_t bytes = dfly_tap_buffer_bytes(c, tap.n_layers, max_rows);
    if (bytes == SIZE_MAX)
        return make_error("HyV4Flash::reserve: DFly tap buffer overflows size_t");
    AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(device, bytes));
    Carver cv(static_cast<std::byte*>(buf.data()));
    tap.hidden = cv.take<float>(size_t(max_rows) * size_t(c.n_embd));
    tap.topk = cv.take<int32_t>(size_t(tap.n_layers) * size_t(max_rows) * size_t(c.indexer_top_k));
    tap.max_rows = max_rows;
    tap.buf.emplace(std::move(buf));
    return {};
}

size_t compute_max_matmul_ws(const HyV4FlashConfig& c, const HyV4FlashWeights& w, int64_t T) {
    size_t ws = 0;
    auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor == nullptr)
            return;
        ws = std::max(ws, kernels::matmul_workspace_bytes(dw.tensor->type, dw.view().n_in, n_tok));
    };
    consider(w.global.output, T);
    consider(w.global.hc_head_fn, T);
    for (int il = 0; il < c.n_layer; ++il) {
        const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
        const HyV4FlashLayerWeights& lw = w.layers[size_t(il)];
        consider(lw.wq_a, T);
        consider(lw.wq_b, T);
        consider(lw.wkv_a_mqa, T);
        consider(lw.wo, T);
        consider(lw.wqkv_gate, T);
        consider(lw.hc_attn_fn, T);
        consider(lw.hc_ffn_fn, T);
        if (lc.has_indexer) {
            consider(lw.indexer.attn_k, T);
            consider(lw.indexer.kpool_value, T);
            consider(lw.indexer.kpool_gate, T);
            consider(lw.indexer.attn_q_b, T);
            consider(lw.indexer.proj, T);
        }
        if (lc.engram_index >= 0)
            consider(lw.engram.kv, T);
        if (il < c.n_layer_dense_lead) {
            consider(lw.dense_ffn.gate, T);
            consider(lw.dense_ffn.up, T);
            consider(lw.dense_ffn.down, T);
        } else {
            consider(lw.moe.gate_inp, T);
            consider(lw.moe.routed_down, T);
            consider(lw.moe.routed_up, T);
            consider(lw.moe.gate_shexp, T);
            consider(lw.moe.up_shexp, T);
            consider(lw.moe.down_shexp, T);
        }
    }
    return ws;
}

size_t compute_step_ws(const HyV4FlashConfig& c, const HyV4FlashWeights& w, const StepLimits& L, int tp_size) {
    size_t ws = compute_max_matmul_ws(c, w, L.max_tokens);

    int max_head_swa = 0;
    int max_head_sparse = 0;
    bool has_indexer = false;
    for (const HyV4FlashLayerConfig& lc : c.layers) {
        const int local_head = lc.n_head / tp_size;
        if (lc.is_swa)
            max_head_swa = std::max(max_head_swa, local_head);
        else
            max_head_sparse = std::max(max_head_sparse, local_head);
        has_indexer = has_indexer || lc.has_indexer;
    }

    if (has_indexer) {
        const size_t tp_merge_ws =
            tp_size > 1 ? kernels::mla_indexer_tp_merge_workspace_bytes(c.indexer_top_k, c.indexer_kpool) : 0;
        const int64_t idx_decode_cap = std::min<int64_t>(L.max_tokens, 8);
        for (int64_t t = 1; t <= idx_decode_cap; ++t) {
            const size_t sel_ws = kernels::mla_indexer_select_workspace_bytes(
                t, L.max_context, L.page_tokens, c.indexer_kpool, c.indexer_top_k, c.indexer_kpool_select_tail);
            ws = std::max(ws, (t == 1 ? tp_merge_ws : 0) + sel_ws);
        }
        ws = std::max(ws, kernels::mla_indexer_select_workspace_bytes(L.max_tokens, L.max_context, L.page_tokens,
                                                                      c.indexer_kpool, c.indexer_top_k,
                                                                      c.indexer_kpool_select_tail));
    }

    const int max_head = std::max(max_head_swa, max_head_sparse);
    if (max_head > 0) {
        ws = std::max(ws, kernels::mla_project_workspace_bytes(max_head, c.head_dim_qk_nope(), c.kv_lora_rank));
        ws = std::max(ws, kernels::mla_project_workspace_bytes(max_head, c.kv_lora_rank, c.head_dim_v));
    }

    for (int64_t t = 1; t <= L.max_tokens; ++t) {
        if (max_head_swa > 0)
            ws = std::max(ws, kernels::mla_attend_swa_workspace_bytes(t, max_head_swa, L.max_context, c.window));
        if (max_head_sparse > 0)
            ws = std::max(ws, kernels::mla_attend_sparse_workspace_bytes(t, max_head_sparse, c.indexer_top_k));
    }

    return align_up(std::max(ws, kScratchAlign), kScratchAlign);
}

size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, size_t n_tables, MetaLayout& out) {
    Carver cv(base);
    size_t pt_count = 0;
    const bool overflow = __builtin_mul_overflow(size_t(n_seqs), size_t(page_stride), &pt_count);
    out.tokens = cv.take<int32_t>(size_t(T));
    out.cells = cv.take<int32_t>(size_t(T));
    out.pos = cv.take<int32_t>(size_t(4) * size_t(T));
    out.pool_pos = cv.take<int32_t>(size_t(4) * size_t(T));
    out.seq_ids = cv.take<int32_t>(size_t(T));
    out.page_tables = {};
    for (size_t t = 0; t < n_tables; ++t)
        out.page_tables[t] = cv.take<int32_t>(pt_count);
    return overflow || cv.failed() ? SIZE_MAX : cv.used();
}

Result<std::pair<size_t, size_t>> layout_step_buffers(const HyV4FlashConfig& c, const StepLimits& L, int64_t max_pages,
                                                      uint64_t engram_row_bytes, size_t ws_bytes, std::byte* dev,
                                                      std::byte* host, StepBuffers& b, int64_t engram_iota_tokens,
                                                      bool reuse_fixed_logits, int tp_rank, int tp_size,
                                                      int64_t local_vocab) {
    const size_t T = size_t(L.max_tokens);
    const size_t E = size_t(c.n_embd);
    const size_t hc = size_t(c.hc_count);
    const size_t hc_dim = hc * E;
    const size_t n_engram = size_t(c.n_engram_modules());
    const bool has_engram = n_engram > 0 && c.engram_n_heads() > 0;
    const size_t n_cols = size_t(c.engram_n_heads());
    const size_t iota_tok = engram_iota_tokens < 0 ? T : size_t(engram_iota_tokens);
    const size_t engram_iota_ids = iota_tok * n_cols;

    int max_head = 0;
    int max_ffn_width = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
        max_head = std::max(max_head, lc.n_head / tp_size);
        if (il < c.n_layer_dense_lead)
            max_ffn_width = std::max(max_ffn_width, lc.n_ff / tp_size);
        else if (c.n_expert_shared > 0)
            max_ffn_width = std::max(max_ffn_width, (lc.n_ff_exp * c.n_expert_shared) / tp_size);
    }

    Carver cv(dev);
    b.residual = cv.take<float>(T * hc_dim);
    b.xn = cv.take<float>(T * hc_dim);
    b.x = cv.take<float>(T * E);
    b.blk_out = cv.take<float>(T * E);
    b.hc_mixes = cv.take<float>(T * 2 * hc);
    b.hc_post = cv.take<float>(T * hc);

    // Stage-union region: Engram, MLA, and FFN/MoE never overlap within a layer.
    std::byte* stage_base = dev ? dev + cv.used() : nullptr;
    size_t max_stage = 0;
    bool failed = false;

    if (has_engram) {
        Carver me(stage_base);
        b.engram_rows = me.take<float>(T * n_cols * size_t(c.ple_head_dim));
        b.engram_valid = me.take<float>(T * n_cols);
        b.engram_normed = me.take<float>(T * n_cols * size_t(c.ple_head_dim));
        b.engram_kv = me.take<float>(T * (hc + 1) * E);
        max_stage = std::max(max_stage, me.used());
        failed = failed || me.failed();
    }

    {
        Carver mm(stage_base);
        const size_t mh = size_t(max_head);
        const size_t kv_k_dim = size_t(c.kv_head_dim_k());
        b.mla_q_resid = mm.take<float>(T * size_t(c.q_lora_rank));
        b.mla_q_b = mm.take<float>(T * mh * size_t(c.head_dim_k));
        b.mla_q_nope = mm.take<float>(T * mh * size_t(c.head_dim_qk_nope()));
        b.mla_q_pe = mm.take<float>(T * mh * size_t(c.n_rot));
        b.mla_kv_a = mm.take<float>(T * kv_k_dim);
        b.mla_kv_cmpr = mm.take<float>(T * size_t(c.kv_lora_rank));
        b.mla_k_pe = mm.take<float>(T * size_t(c.n_rot));
        b.mla_q_cur = mm.take<float>(T * mh * kv_k_dim);
        b.mla_attn_latent = mm.take<float>(T * mh * size_t(c.kv_lora_rank));
        b.mla_gate = mm.take<float>(T * mh * size_t(c.head_dim_v));
        b.mla_attn_gated = mm.take<float>(T * mh * size_t(c.head_dim_v));
        b.idx_q = mm.take<float>(T * size_t(c.indexer_n_head) * size_t(c.indexer_head_size));
        b.idx_k = mm.take<float>(T * size_t(c.indexer_head_size));
        b.idx_iv = mm.take<float>(T * size_t(c.indexer_head_size));
        b.idx_ig = mm.take<float>(T * size_t(c.indexer_head_size));
        b.idx_weights = mm.take<float>(T * size_t(c.indexer_n_head));
        b.mla_sel_pos = mm.take<int32_t>(T * size_t(c.indexer_top_k));
        b.mla_sel_cnt = mm.take<int32_t>(T);
        max_stage = std::max(max_stage, mm.used());
        failed = failed || mm.failed();
    }

    {
        Carver mf(stage_base);
        if (max_ffn_width > 0) {
            b.ffn_gate = mf.take<float>(T * size_t(max_ffn_width));
            b.ffn_up = mf.take<float>(T * size_t(max_ffn_width));
            b.ffn_act = mf.take<float>(T * size_t(max_ffn_width));
        }
        b.sh_out = mf.take<float>(T * E);
        b.router_logits = mf.take<float>(T * size_t(c.n_expert));
        b.topk_ids = mf.take<int32_t>(T * size_t(c.n_expert_used));
        b.topk_weights = mf.take<float>(T * size_t(c.n_expert_used));
        if (c.n_expert_latent > 0) {
            b.moe_latent_in = mf.take<float>(T * size_t(c.n_expert_latent));
            b.moe_latent_out = mf.take<float>(T * size_t(c.n_expert_latent));
        }
        max_stage = std::max(max_stage, mf.used());
        failed = failed || mf.failed();
    }

    cv.take_bytes(max_stage);
    b.ws = cv.take_bytes(ws_bytes);
    b.ws_bytes = ws_bytes;
    b.lm_in = cv.take<float>(size_t(L.max_logit_rows) * E);
    b.logits = (!reuse_fixed_logits && (tp_size == 1 || tp_rank == 0))
                   ? cv.take<float>(size_t(L.max_logit_rows) * size_t(c.n_vocab))
                   : nullptr;
    b.local_logits = (tp_size > 1) ? cv.take<float>(size_t(L.max_logit_rows) * size_t(local_vocab)) : nullptr;

    MetaLayout ml;
    b.meta_bytes = layout_meta(nullptr, L.max_tokens, L.max_seqs, max_pages, 2, ml);
    failed = failed || b.meta_bytes == SIZE_MAX;
    b.meta_dev = static_cast<std::byte*>(cv.take_bytes(b.meta_bytes));
    b.engram_iota = (has_engram && engram_iota_ids > 0) ? cv.take<int32_t>(engram_iota_ids) : nullptr;

    Carver ch(host);
    b.meta_host = static_cast<std::byte*>(ch.take_bytes(b.meta_bytes));
    const bool host_engram = has_engram && tp_rank == 0;
    size_t engram_total_ids = 0;
    size_t raw_bytes = 0;
    if (host_engram) {
        failed = failed || __builtin_mul_overflow(n_engram, T * n_cols, &engram_total_ids);
        failed = failed || __builtin_mul_overflow(engram_total_ids, size_t(engram_row_bytes), &raw_bytes);
    }
    b.engram_raw = host_engram ? ch.take_bytes(raw_bytes) : nullptr;
    b.engram_valid_host = host_engram ? ch.take<float>(engram_total_ids) : nullptr;

    if (failed || cv.failed() || ch.failed())
        return make_error("HyV4Flash::reserve: step buffers for {} tokens, {} sequences and context {} overflow size_t",
                          L.max_tokens, L.max_seqs, L.max_context);
    return std::pair{cv.used(), ch.used()};
}

Status check_limits(const StepLimits& L) {
    if (L.max_tokens <= 0 || L.max_seqs <= 0 || L.max_context <= 0 || L.max_logit_rows <= 0 || L.page_tokens <= 0)
        return make_error("HyV4Flash::reserve: every step limit must be positive (tokens {}, seqs {}, context {}, "
                          "logit rows {}, page tokens {})",
                          L.max_tokens, L.max_seqs, L.max_context, L.max_logit_rows, L.page_tokens);
    if (L.max_seqs > L.max_tokens || L.max_logit_rows > L.max_tokens)
        return make_error("HyV4Flash::reserve: {} sequences or {} logit rows can't exceed {} tokens per step",
                          L.max_seqs, L.max_logit_rows, L.max_tokens);
    if (L.max_context > std::numeric_limits<int32_t>::max())
        return make_error("HyV4Flash::reserve: context {} doesn't fit the int32 positions", L.max_context);
    return {};
}

} // namespace hy_v4_flash_detail

using namespace hy_v4_flash_detail;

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
}

} // namespace

Result<const StepBuffers*> HyV4Flash::Impl::select_buffers(const StepShape& shape, bool need_logits) const {
    const StepLimits& lim = scratch.limits;
    if (lim.max_tokens == 0)
        return make_error("HyV4Flash::forward: reserve() was not called");
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    const int64_t n_out = shape.all_logits ? T : shape.n_seqs;
    if (shape.n_seqs <= 0 || shape.n_seq_tokens <= 0 || shape.max_context <= 0)
        return make_error("HyV4Flash::forward: a step needs sequences, tokens and context ({}, {}, {})", shape.n_seqs,
                          shape.n_seq_tokens, shape.max_context);
    if (T <= lim.max_tokens && shape.n_seqs <= lim.max_seqs && shape.max_context <= lim.max_context &&
        (!need_logits || n_out <= lim.max_logit_rows))
        return &scratch.b;
    const StepLimits& plim = scratch.prefill_max_limits;
    if (scratch.prefill_mapped_tokens > 0 && T <= scratch.prefill_mapped_tokens && shape.n_seqs <= plim.max_seqs &&
        shape.max_context <= plim.max_context && (!need_logits || n_out <= plim.max_logit_rows))
        return &scratch.prefill_b;
    return make_error("HyV4Flash::forward: the step ({} tokens, {} sequences, context {}, {} logit rows) exceeds the "
                      "reserved limits (decode {}, {}, {}, {}; mapped prefill {})",
                      T, shape.n_seqs, shape.max_context, need_logits ? n_out : 0, lim.max_tokens, lim.max_seqs,
                      lim.max_context, lim.max_logit_rows, scratch.prefill_mapped_tokens);
}

size_t HyV4Flash::step_bytes(const StepLimits& limits) const {
    if (!check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits, impl_->tp_size);
    auto sizes =
        layout_step_buffers(impl_->config, limits, max_pages_of(limits), engram_row_bytes_of(impl_->weights), ws,
                            nullptr, nullptr, b, -1, false, impl_->tp_rank, impl_->tp_size, impl_->local_vocab);
    if (!sizes)
        return SIZE_MAX;
    size_t total = sizes.value().first;
    if (impl_->dfly_tap.enabled) {
        const size_t tap_b = dfly_tap_buffer_bytes(impl_->config, impl_->dfly_tap.n_layers, limits.max_tokens);
        if (tap_b == SIZE_MAX || __builtin_add_overflow(total, tap_b, &total))
            return SIZE_MAX;
    }
    return total;
}

size_t HyV4Flash::prefill_fixed_bytes(int max_prefill_tokens) const {
    const HyV4FlashConfig& c = impl_->config;
    if (max_prefill_tokens <= 0 || c.n_engram_modules() == 0 || c.engram_n_heads() == 0)
        return 0;
    return align_up(size_t(max_prefill_tokens) * size_t(c.engram_n_heads()) * sizeof(int32_t), kScratchAlign);
}

size_t HyV4Flash::prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split) const {
    if (split || chunk_bytes == 0 || !check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits, impl_->tp_size);
    const bool reuse_fixed_logits =
        impl_->scratch.limits.max_tokens == 0 || limits.max_logit_rows <= impl_->scratch.limits.max_logit_rows;
    auto sizes = layout_step_buffers(impl_->config, limits, max_pages_of(limits), engram_row_bytes_of(impl_->weights),
                                     ws, nullptr, nullptr, b, /*engram_iota_tokens=*/0, reuse_fixed_logits,
                                     impl_->tp_rank, impl_->tp_size, impl_->local_vocab);
    if (!sizes)
        return SIZE_MAX;
    const size_t bytes = sizes.value().first;
    return bytes == 0 ? 0 : (bytes - 1) / chunk_bytes + 1;
}

size_t HyV4Flash::prefill_chunks_for(int max_tokens, bool split) const {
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

size_t HyV4Flash::mapped_prefill_bytes() const {
    return impl_->scratch.prefill_device ? impl_->scratch.prefill_device->mapped_bytes() : 0;
}

int64_t HyV4Flash::prefill_step_capacity() const {
    const StepScratch& s = impl_->scratch;
    return std::max<int64_t>(s.limits.max_tokens, s.prefill_mapped_tokens);
}

bool HyV4Flash::pipeline_capable(int64_t n_tokens, int64_t min_tokens) const {
    (void)n_tokens;
    (void)min_tokens;
    return false;
}

size_t HyV4Flash::fixed_step_bytes() const {
    return (impl_->scratch.device ? impl_->scratch.device->bytes() : 0) + dfly_tap_bytes();
}

void HyV4Flash::release_elastic() {
    StepScratch& s = impl_->scratch;
    wait_staging(s);
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
}

Status HyV4Flash::reserve(const StepLimits& limits) {
    AM_CHECK(check_limits(limits));
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    wait_staging(s);

    const int64_t max_pages = max_pages_of(limits);
    const uint64_t engram_rb = engram_row_bytes_of(m.weights);
    const size_t ws = compute_step_ws(m.config, m.weights, limits, m.tp_size);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, limits, max_pages, engram_rb, ws, nullptr, nullptr, b, -1,
                                                 false, m.tp_rank, m.tp_size, m.local_vocab));

    clear_reservation(s);
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(sizes.second));
    AM_CHECK(layout_step_buffers(m.config, limits, max_pages, engram_rb, ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), b, -1, false, m.tp_rank, m.tp_size,
                                 m.local_vocab));
    if (b.engram_iota != nullptr) {
        std::vector<int32_t> iota(size_t(limits.max_tokens) * size_t(m.config.engram_n_heads()));
        std::iota(iota.begin(), iota.end(), 0);
        AM_TRY(const gpu::Stream stream, gpu::Stream::create(m.device));
        gpu::copy_async(b.engram_iota, iota.data(), iota.size() * sizeof(int32_t), stream);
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
    s.engram_row_bytes = engram_rb;
    if (m.engram_io)
        m.engram_io->reserve(limits.max_tokens);
    AM_CHECK(allocate_dfly_tap(m.device, m.config, m.dfly_tap, limits.max_tokens));
    s.limits = limits;
    return {};
}

Status HyV4Flash::reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                                  const StepLimits& max_prefill_limits) {
    AM_CHECK(check_limits(decode_limits));
    AM_CHECK(check_limits(max_prefill_limits));
    if (decode_limits.page_tokens != max_prefill_limits.page_tokens)
        return make_error("HyV4Flash::reserve_elastic: decode page_tokens ({}) != prefill page_tokens ({})",
                          decode_limits.page_tokens, max_prefill_limits.page_tokens);
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    wait_staging(s);

    const int64_t max_pages = std::max(max_pages_of(decode_limits), max_pages_of(max_prefill_limits));
    const uint64_t engram_rb = engram_row_bytes_of(m.weights);
    const int64_t max_tok = std::max(decode_limits.max_tokens, max_prefill_limits.max_tokens);
    const bool reuse_pf_logits = max_prefill_limits.max_logit_rows <= decode_limits.max_logit_rows;
    const size_t dec_ws = compute_step_ws(m.config, m.weights, decode_limits, m.tp_size);
    StepBuffers dec_b;
    AM_TRY(const auto dec_sizes,
           layout_step_buffers(m.config, decode_limits, max_pages, engram_rb, dec_ws, nullptr, nullptr, dec_b,
                               /*engram_iota_tokens=*/max_tok, false, m.tp_rank, m.tp_size, m.local_vocab));

    size_t prefill_va_bytes = 0;
    size_t prefill_host_bytes = 0;
    if (max_prefill_limits.max_tokens > decode_limits.max_tokens) {
        const size_t pf_ws = compute_step_ws(m.config, m.weights, max_prefill_limits, m.tp_size);
        StepBuffers pf_b;
        AM_TRY(const auto pf_sizes,
               layout_step_buffers(m.config, max_prefill_limits, max_pages, engram_rb, pf_ws, nullptr, nullptr, pf_b,
                                   /*engram_iota_tokens=*/0, reuse_pf_logits, m.tp_rank, m.tp_size, m.local_vocab));
        prefill_va_bytes = pf_sizes.first;
        prefill_host_bytes = pf_sizes.second;
    }

    const size_t host_bytes = std::max(dec_sizes.second, prefill_host_bytes);

    clear_reservation(s);
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, dec_sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    AM_CHECK(layout_step_buffers(m.config, decode_limits, max_pages, engram_rb, dec_ws,
                                 static_cast<std::byte*>(dev.data()), static_cast<std::byte*>(host.host()), dec_b,
                                 /*engram_iota_tokens=*/max_tok, false, m.tp_rank, m.tp_size, m.local_vocab));

    // Re-carve host staging pointers to cover the larger of decode and prefill limits.
    {
        MetaLayout ml;
        const size_t pf_meta =
            layout_meta(nullptr, max_prefill_limits.max_tokens, max_prefill_limits.max_seqs, max_pages, 2, ml);
        if (pf_meta == SIZE_MAX)
            return make_error("HyV4Flash::reserve_elastic: prefill metadata overflows");
        const size_t max_meta = std::max(dec_b.meta_bytes, pf_meta);
        const bool has_engram = m.tp_rank == 0 && m.config.n_engram_modules() > 0 && m.config.engram_n_heads() > 0;
        size_t engram_total_ids = 0;
        size_t raw_bytes = 0;
        if (has_engram) {
            if (__builtin_mul_overflow(size_t(m.config.n_engram_modules()),
                                       size_t(max_tok) * size_t(m.config.engram_n_heads()), &engram_total_ids) ||
                __builtin_mul_overflow(engram_total_ids, size_t(engram_rb), &raw_bytes))
                return make_error("HyV4Flash::reserve_elastic: Engram host staging overflows");
        }
        auto carve_host = [&](std::byte* base) {
            Carver ch(base);
            dec_b.meta_host = static_cast<std::byte*>(ch.take_bytes(max_meta));
            dec_b.engram_raw = has_engram ? ch.take_bytes(raw_bytes) : nullptr;
            dec_b.engram_valid_host = has_engram ? ch.take<float>(engram_total_ids) : nullptr;
            return ch;
        };
        Carver ch = carve_host(static_cast<std::byte*>(host.host()));
        if (ch.failed())
            return make_error("HyV4Flash::reserve_elastic: host staging overflows");
        if (ch.used() > host.bytes()) {
            AM_TRY(host, gpu::PinnedBuffer::create(ch.used()));
            Carver ch2 = carve_host(static_cast<std::byte*>(host.host()));
            if (ch2.failed())
                return make_error("HyV4Flash::reserve_elastic: host staging overflows");
        }
    }

    if (dec_b.engram_iota != nullptr) {
        std::vector<int32_t> iota(size_t(max_tok) * size_t(m.config.engram_n_heads()));
        std::iota(iota.begin(), iota.end(), 0);
        AM_TRY(const gpu::Stream stream, gpu::Stream::create(m.device));
        gpu::copy_async(dec_b.engram_iota, iota.data(), iota.size() * sizeof(int32_t), stream);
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
    s.engram_row_bytes = engram_rb;
    if (m.engram_io)
        m.engram_io->reserve(int(max_tok));
    AM_CHECK(allocate_dfly_tap(m.device, m.config, m.dfly_tap, decode_limits.max_tokens));
    s.limits = decode_limits;
    s.prefill_max_limits = max_prefill_limits;
    s.prefill_chunk_bytes = pool.chunk_bytes();
    return {};
}

Status HyV4Flash::resize_prefill(int max_tokens, bool split) {
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    if (max_tokens < 0)
        return make_error("HyV4Flash::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (split)
        return make_error("HyV4Flash::resize_prefill: the two-chunk prefill pipeline needs TP=2");
    if (max_tokens <= s.limits.max_tokens) {
        if (s.prefill_device && s.prefill_device->mapped_bytes() > 0)
            AM_CHECK(s.prefill_device->resize(0));
        s.prefill_mapped_tokens = 0;
        s.prefill_b = {};
        return {};
    }
    if (!s.prefill_device || max_tokens > s.prefill_max_limits.max_tokens)
        return make_error("HyV4Flash::resize_prefill: max_tokens ({}) exceeds elastic limit ({})", max_tokens,
                          s.prefill_max_limits.max_tokens);
    if (max_tokens == s.prefill_mapped_tokens)
        return {};

    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = max_tokens;
    cur.max_logit_rows = std::min(cur.max_logit_rows, max_tokens);
    const bool reuse_logits = cur.max_logit_rows <= s.limits.max_logit_rows;
    const size_t ws = compute_step_ws(m.config, m.weights, cur, m.tp_size);
    StepBuffers b;
    AM_TRY(const auto sizes,
           layout_step_buffers(m.config, cur, s.max_pages, s.engram_row_bytes, ws, nullptr, nullptr, b,
                               /*engram_iota_tokens=*/0, reuse_logits, m.tp_rank, m.tp_size, m.local_vocab));
    AM_CHECK(s.prefill_device->resize(sizes.first));
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, s.engram_row_bytes, ws,
                                 static_cast<std::byte*>(s.prefill_device->data()), nullptr, b,
                                 /*engram_iota_tokens=*/0, reuse_logits, m.tp_rank, m.tp_size, m.local_vocab));
    if (reuse_logits)
        b.logits = s.b.logits;
    b.engram_iota = s.b.engram_iota;
    b.meta_host = s.b.meta_host;
    b.engram_raw = s.b.engram_raw;
    b.engram_valid_host = s.b.engram_valid_host;
    s.prefill_b = b;
    s.prefill_mapped_tokens = max_tokens;
    return {};
}

} // namespace am
