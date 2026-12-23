#include "gpu/device.h"
#include "kernels/attention.h"
#include "model/carver.h"
#include "model/gemma4/gemma4_internal.h"

#include <algorithm>
#include <limits>

namespace am {

namespace gemma4_detail {

size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, size_t n_tables, MetaLayout& out) {
    Carver cv(base);
    size_t pt_count = 0;
    const bool overflow = __builtin_mul_overflow(size_t(n_seqs), size_t(page_stride), &pt_count);
    out.tokens = cv.take<int32_t>(size_t(T));
    out.cells = cv.take<int32_t>(size_t(T));
    out.pos = cv.take<int32_t>(size_t(T));
    out.seq_ids = cv.take<int32_t>(size_t(T));
    for (size_t t = 0; t < 2; ++t)
        out.page_tables[t] = t < n_tables ? cv.take<int32_t>(pt_count) : nullptr;
    return overflow || cv.failed() ? SIZE_MAX : cv.used();
}

// The shared workspace for every step within `L`: the dense matmuls at the largest step, and the attention context
// split, which is largest at small steps, over every width.
size_t compute_step_ws(const Gemma4Config& c, const Gemma4Weights& w, const StepLimits& L) {
    size_t ws = Carver::kAlign;
    const auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor != nullptr)
            ws = std::max(ws, kernels::matmul_workspace_bytes(dw.tensor->type, dw.view().n_in, n_tok));
    };
    consider(w.global.lm_head(), L.max_logit_rows);
    consider(w.global.lm_head(), L.max_tokens);
    for (const Gemma4LayerWeights& lw : w.layers) {
        for (const DenseWeight* dw : {&lw.q, &lw.k, &lw.v, &lw.out, &lw.ffn_gate, &lw.ffn_up, &lw.ffn_down, &lw.router})
            consider(*dw, L.max_tokens);
    }
    for (const bool sliding : {false, true}) {
        const Gemma4Attention& a = sliding ? c.sliding : c.global;
        const int count = sliding ? c.n_sliding_layers() : c.n_global_layers();
        if (count == 0)
            continue;
        const kernels::PagedKv kv{.page_tokens = L.page_tokens, .n_kv_heads = a.n_head_kv, .head_dim = a.head_dim};
        for (int64_t t = 1; t <= L.max_tokens; ++t)
            ws = std::max(ws, kernels::attend_workspace_bytes(t, c.n_head, kv, L.max_context, sliding ? c.window : 0));
    }
    return (ws + Carver::kAlign - 1) / Carver::kAlign * Carver::kAlign;
}

Result<std::pair<size_t, size_t>> layout_step_buffers(const Gemma4Config& c, const StepLimits& L, int64_t max_pages,
                                                      size_t ws_bytes, std::byte* dev, std::byte* host, StepBuffers& b,
                                                      bool reuse_fixed_logits) {
    const size_t T = size_t(L.max_tokens);
    const size_t E = size_t(c.n_embd);
    const size_t q_dim = size_t(c.n_head) * size_t(std::max(c.global.head_dim, c.sliding.head_dim));
    const size_t kv_dim = std::max(size_t(c.global.n_head_kv) * size_t(c.global.head_dim),
                                   size_t(c.sliding.n_head_kv) * size_t(c.sliding.head_dim));
    const size_t n_tables = c.kv_layout(L.page_tokens).size();

    Carver cv(dev);
    b.residual = cv.take<float>(T * E);
    b.xn = cv.take<float>(T * E);
    b.blk = cv.take<float>(T * E);
    b.mlp = cv.take<float>(T * E);
    b.moe = cv.take<float>(T * E);

    std::byte* shared = dev != nullptr ? dev + cv.used() : nullptr;
    Carver attn(shared);
    b.q = attn.take<float>(T * q_dim);
    b.k = attn.take<float>(T * kv_dim);
    b.v = attn.take<float>(T * kv_dim);
    b.attn = attn.take<float>(T * q_dim);
    Carver mlp(shared);
    b.mlp_gate = mlp.take<float>(T * size_t(c.dense_ffn));
    b.mlp_up = mlp.take<float>(T * size_t(c.dense_ffn));
    cv.take_bytes(std::max(attn.used(), mlp.used()));

    b.router_logits = cv.take<float>(T * size_t(c.n_expert));
    b.topk_ids = cv.take<int32_t>(T * size_t(c.n_expert_used));
    b.topk_weights = cv.take<float>(T * size_t(c.n_expert_used));
    b.ws = cv.take_bytes(ws_bytes);
    b.ws_bytes = ws_bytes;
    b.lm_in = cv.take<float>(size_t(L.max_logit_rows) * E);
    b.logits = reuse_fixed_logits ? nullptr : cv.take<float>(size_t(L.max_logit_rows) * size_t(c.n_vocab));
    MetaLayout ml;
    b.meta_bytes = layout_meta(nullptr, L.max_tokens, L.max_seqs, max_pages, n_tables, ml);
    const bool meta_failed = b.meta_bytes == SIZE_MAX;
    b.meta_dev = static_cast<std::byte*>(cv.take_bytes(meta_failed ? 0 : b.meta_bytes));
    b.q8_1_rows = std::min<int64_t>(int64_t(T), kernels::q8_1_shared_max_tokens());
    b.q8_1_xn_bytes = kernels::q8_1_bytes(c.n_embd, int64_t(T));
    b.q8_1_xn = cv.take_bytes(b.q8_1_xn_bytes);
    b.q8_1_tmp_bytes = kernels::q8_1_bytes(c.dense_ffn, b.q8_1_rows);
    b.q8_1_tmp = cv.take_bytes(b.q8_1_tmp_bytes);

    Carver ch(host);
    b.meta_host = static_cast<std::byte*>(ch.take_bytes(meta_failed ? 0 : b.meta_bytes));

    if (meta_failed || cv.failed() || attn.failed() || mlp.failed() || ch.failed())
        return make_error("Gemma4::reserve: step buffers for {} tokens, {} sequences and context {} overflow size_t",
                          L.max_tokens, L.max_seqs, L.max_context);
    return std::pair{cv.used(), ch.used()};
}

Status check_limits(const StepLimits& L) {
    if (L.max_tokens <= 0 || L.max_seqs <= 0 || L.max_context <= 0 || L.max_logit_rows <= 0 || L.page_tokens <= 0)
        return make_error("Gemma4::reserve: every step limit must be positive (tokens {}, seqs {}, context {}, logit "
                          "rows {}, page tokens {})",
                          L.max_tokens, L.max_seqs, L.max_context, L.max_logit_rows, L.page_tokens);
    if (L.max_seqs > L.max_tokens || L.max_logit_rows > L.max_tokens)
        return make_error("Gemma4::reserve: {} sequences or {} logit rows can't exceed {} tokens per step", L.max_seqs,
                          L.max_logit_rows, L.max_tokens);
    if (L.max_context > std::numeric_limits<int32_t>::max())
        return make_error("Gemma4::reserve: context {} doesn't fit the int32 positions", L.max_context);
    return {};
}

} // namespace gemma4_detail

using namespace gemma4_detail;

Result<const StepBuffers*> Gemma4::Impl::select_buffers(const StepShape& shape, bool need_logits) const {
    const StepLimits& lim = scratch.limits;
    if (lim.max_tokens == 0)
        return make_error("Gemma4::forward: reserve() was not called");
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    const int64_t n_out = shape.all_logits ? T : shape.n_seqs;
    if (shape.n_seqs <= 0 || shape.n_seq_tokens <= 0 || shape.max_context <= 0)
        return make_error("Gemma4::forward: a step needs sequences, tokens and context ({}, {}, {})", shape.n_seqs,
                          shape.n_seq_tokens, shape.max_context);
    if (T <= lim.max_tokens && shape.n_seqs <= lim.max_seqs && shape.max_context <= lim.max_context &&
        (!need_logits || n_out <= lim.max_logit_rows))
        return &scratch.b;
    const StepLimits& plim = scratch.prefill_max_limits;
    if (scratch.prefill_mapped_tokens > 0 && T <= scratch.prefill_mapped_tokens && shape.n_seqs <= plim.max_seqs &&
        shape.max_context <= plim.max_context && (!need_logits || n_out <= plim.max_logit_rows))
        return &scratch.prefill_b;
    return make_error("Gemma4::forward: the step ({} tokens, {} sequences, context {}, {} logit rows) exceeds the "
                      "reserved limits (decode {}, {}, {}, {}; mapped prefill {})",
                      T, shape.n_seqs, shape.max_context, need_logits ? n_out : 0, lim.max_tokens, lim.max_seqs,
                      lim.max_context, lim.max_logit_rows, scratch.prefill_mapped_tokens);
}

size_t Gemma4::step_bytes(const StepLimits& limits) const {
    if (!check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits);
    auto sizes = layout_step_buffers(impl_->config, limits, max_pages_of(limits), ws, nullptr, nullptr, b, false);
    return sizes ? sizes.value().first : SIZE_MAX;
}

size_t Gemma4::prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split) const {
    if (split || chunk_bytes == 0 || !check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits);
    const bool reuse_fixed_logits =
        impl_->scratch.limits.max_tokens == 0 || limits.max_logit_rows <= impl_->scratch.limits.max_logit_rows;
    auto sizes = layout_step_buffers(impl_->config, limits, max_pages_of(limits), ws, nullptr, nullptr, b,
                                     reuse_fixed_logits);
    if (!sizes)
        return SIZE_MAX;
    const size_t bytes = sizes.value().first;
    return bytes == 0 ? 0 : (bytes - 1) / chunk_bytes + 1;
}

size_t Gemma4::prefill_chunks_for(int max_tokens, bool split) const {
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

size_t Gemma4::mapped_prefill_bytes() const {
    return impl_->scratch.prefill_device ? impl_->scratch.prefill_device->mapped_bytes() : 0;
}

int64_t Gemma4::prefill_step_capacity() const {
    const StepScratch& s = impl_->scratch;
    return std::max<int64_t>(s.limits.max_tokens, s.prefill_mapped_tokens);
}

bool Gemma4::pipeline_capable(int64_t n_tokens, int64_t min_tokens) const {
    (void)n_tokens;
    (void)min_tokens;
    return false;
}

size_t Gemma4::fixed_step_bytes() const {
    return impl_->scratch.device ? impl_->scratch.device->bytes() : 0;
}

namespace {

void wait_staging(StepScratch& s) {
    if (s.host_staging_pending) { // the old buffers may still be in use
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

void Gemma4::release_elastic() {
    StepScratch& s = impl_->scratch;
    wait_staging(s);
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
}

Status Gemma4::reserve(const StepLimits& limits) {
    AM_CHECK(check_limits(limits));
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    wait_staging(s);
    const int64_t max_pages = max_pages_of(limits);
    const size_t ws = compute_step_ws(m.config, m.weights, limits);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, limits, max_pages, ws, nullptr, nullptr, b, false));
    clear_reservation(s); // free the old reservation first, so the two never coexist
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(sizes.second));
    AM_CHECK(layout_step_buffers(m.config, limits, max_pages, ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), b, false));
    if (!s.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.host_staging_done.emplace(std::move(ev));
    }
    s.device.emplace(std::move(dev));
    s.host.emplace(std::move(host));
    s.b = b;
    s.max_pages = max_pages;
    s.limits = limits;
    return {};
}

Status Gemma4::reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                               const StepLimits& max_prefill_limits) {
    AM_CHECK(check_limits(decode_limits));
    AM_CHECK(check_limits(max_prefill_limits));
    if (decode_limits.page_tokens != max_prefill_limits.page_tokens)
        return make_error("Gemma4::reserve_elastic: decode page_tokens ({}) != prefill page_tokens ({})",
                          decode_limits.page_tokens, max_prefill_limits.page_tokens);
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    wait_staging(s);

    const int64_t max_pages = std::max(max_pages_of(decode_limits), max_pages_of(max_prefill_limits));
    const size_t n_tables = m.config.kv_layout(decode_limits.page_tokens).size();
    const size_t dec_ws = compute_step_ws(m.config, m.weights, decode_limits);
    StepBuffers dec_b;
    AM_TRY(const auto dec_sizes,
           layout_step_buffers(m.config, decode_limits, max_pages, dec_ws, nullptr, nullptr, dec_b, false));
    size_t prefill_va_bytes = 0;
    if (max_prefill_limits.max_tokens > decode_limits.max_tokens) {
        StepBuffers pf_b;
        const bool reuse_logits = max_prefill_limits.max_logit_rows <= decode_limits.max_logit_rows;
        AM_TRY(const auto pf_sizes, layout_step_buffers(m.config, max_prefill_limits, max_pages,
                                                        compute_step_ws(m.config, m.weights, max_prefill_limits),
                                                        nullptr, nullptr, pf_b, reuse_logits));
        prefill_va_bytes = pf_sizes.first;
    }
    // One pinned staging serves both sets: the larger of their metadata.
    MetaLayout ml;
    const size_t pf_meta =
        layout_meta(nullptr, max_prefill_limits.max_tokens, max_prefill_limits.max_seqs, max_pages, n_tables, ml);
    if (pf_meta == SIZE_MAX)
        return make_error("Gemma4::reserve_elastic: prefill metadata overflows");
    const size_t host_bytes = std::max(dec_sizes.second, pf_meta);

    clear_reservation(s);
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, dec_sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    AM_CHECK(layout_step_buffers(m.config, decode_limits, max_pages, dec_ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), dec_b, false));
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
    s.limits = decode_limits;
    s.prefill_max_limits = max_prefill_limits;
    s.prefill_chunk_bytes = pool.chunk_bytes();
    return {};
}

Status Gemma4::resize_prefill(int max_tokens, bool split) {
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    if (max_tokens < 0)
        return make_error("Gemma4::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (split)
        return make_error("Gemma4::resize_prefill: the two-chunk prefill pipeline needs TP=2");
    if (max_tokens <= s.limits.max_tokens) {
        if (s.prefill_device && s.prefill_device->mapped_bytes() > 0)
            AM_CHECK(s.prefill_device->resize(0));
        s.prefill_mapped_tokens = 0;
        s.prefill_b = {};
        return {};
    }
    if (!s.prefill_device || max_tokens > s.prefill_max_limits.max_tokens)
        return make_error("Gemma4::resize_prefill: max_tokens ({}) exceeds elastic limit ({})", max_tokens,
                          s.prefill_max_limits.max_tokens);
    if (max_tokens == s.prefill_mapped_tokens)
        return {};

    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = max_tokens;
    cur.max_logit_rows = std::min(cur.max_logit_rows, max_tokens);
    const bool reuse_logits = cur.max_logit_rows <= s.limits.max_logit_rows;
    const size_t ws = compute_step_ws(m.config, m.weights, cur);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, cur, s.max_pages, ws, nullptr, nullptr, b, reuse_logits));
    AM_CHECK(s.prefill_device->resize(sizes.first));
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, ws, static_cast<std::byte*>(s.prefill_device->data()),
                                 nullptr, b, reuse_logits));
    if (reuse_logits)
        b.logits = s.b.logits;
    b.meta_host = s.b.meta_host;
    s.prefill_b = b;
    s.prefill_mapped_tokens = max_tokens;
    return {};
}

} // namespace am
