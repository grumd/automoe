#include "base/log.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "kernels/expert_cache.h"
#include "kernels/kernels.h"
#include "kernels/arch/wide_residual.h"
#include "kernels/norm.h"
#include "kernels/router.h"
#include "model/nemochonk/nemochonk_internal.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <limits>

namespace am {

using namespace nemochonk_detail;

Status Nemochonk::Impl::check_runtime(const ModelRuntime& rt, int64_t T) const {
    if (tp_size > 1 && rt.tp == nullptr)
        return make_error("Nemochonk::forward: TP={} needs ModelRuntime::tp", tp_size);
    if (tp_size == 1 && rt.tp != nullptr)
        return make_error("Nemochonk::forward: single-GPU model got a tensor-parallel communicator");
    if (rt.kv.size() != spec.kv.size())
        return make_error("Nemochonk::forward: ModelRuntime needs {} KV pool(s), got {}", spec.kv.size(), rt.kv.size());
    if (spec.kv.size() != 1)
        return make_error("Nemochonk::forward: expected one KV table, model has {}", spec.kv.size());
    const KvGeometry& got = rt.kv[0].geometry();
    if (got.page_tokens != scratch.limits.page_tokens)
        return make_error("Nemochonk::forward: KvPool pages hold {} tokens, but reserve() was given {}",
                          got.page_tokens, scratch.limits.page_tokens);
    const KvGeometry want = config.kv_geometry(got.page_tokens, weights.has_mtp, got.kv_type);
    if (got != want)
        return make_error("Nemochonk::forward: KvPool geometry does not match NemoChonkConfig");
    if (rt.states == nullptr)
        return make_error("Nemochonk::forward: ModelRuntime needs StateSlots for the GDP recurrent state");
    if (rt.states->layout() != config.state_layout())
        return make_error("Nemochonk::forward: StateSlots layout does not match NemoChonkConfig");
    const bool need_moe = !weights.moe.empty();
    if (need_moe && rt.moe == nullptr)
        return make_error("Nemochonk::forward: ModelRuntime needs the MoE executor");
    const int64_t moe_call_tokens = span_subchunk_size(T);
    if (need_moe && moe_call_tokens > rt.moe->max_tokens())
        return make_error("Nemochonk::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", moe_call_tokens,
                          rt.moe->max_tokens());
    return {};
}

Result<StepShape> Nemochonk::Impl::stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits) {
    const NemochonkConfig& c = config;
    if (scratch.limits.max_tokens == 0)
        return make_error("Nemochonk::forward: reserve() was not called");
    if (plan.tokens.empty())
        return make_error("Nemochonk::forward: plan.tokens is empty");
    if (plan.seqs.empty())
        return make_error("Nemochonk::forward: plan.seqs is empty");
    scratch.image_copies.clear();

    const int64_t T = int64_t(plan.tokens.size());
    const int64_t n_seqs = int64_t(plan.seqs.size());
    const int64_t n_seq_tokens = int64_t(plan.seqs[0].n_tokens);
    if (n_seq_tokens <= 0)
        return make_error("Nemochonk::forward: seq 0 has non-positive n_tokens ({})", n_seq_tokens);
    if (T >= kSpanMinTokens) {
        if (n_seqs != 1 || n_seq_tokens != T)
            return make_error("Nemochonk::forward: span prefill of {} tokens needs one sequence", T);
        if (plan.all_logits)
            return make_error("Nemochonk::forward: span prefill does not support all_logits");
    }
    for (int64_t t = 0; t < T; ++t)
        if (plan.tokens[size_t(t)] < 0 || plan.tokens[size_t(t)] >= c.n_vocab)
            return make_error("Nemochonk::forward: token[{}] = {} out of vocab range [0, {})", t,
                              plan.tokens[size_t(t)], c.n_vocab);

    int64_t max_context = 0;
    int64_t max_position = 0;
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.n_tokens != n_seq_tokens)
            return make_error("Nemochonk::forward: ragged multi-sequence step (seq {} has {} tokens, seq 0 has {})",
                              s_idx, sl.n_tokens, n_seq_tokens);
        if (sl.first_token != s_idx * n_seq_tokens)
            return make_error("Nemochonk::forward: seq {} first_token {} != expected {}", s_idx, sl.first_token,
                              s_idx * n_seq_tokens);
        if (sl.start_pos < 0)
            return make_error("Nemochonk::forward: seq {} has negative start_pos {}", s_idx, sl.start_pos);
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        if (start_tok < 0)
            return make_error("Nemochonk::forward: seq {} has negative start_tok {}", s_idx, start_tok);
        if (!sl.positions.empty()) {
            if (sl.positions.size() != size_t(4 * n_seq_tokens))
                return make_error("Nemochonk::forward: seq {} positions need 4 values per token", s_idx);
            for (int32_t v : sl.positions) {
                if (v < 0)
                    return make_error("Nemochonk::forward: seq {} has negative position {}", s_idx, v);
                max_position = std::max(max_position, int64_t(v) + 1);
            }
        } else {
            max_position = std::max(max_position, sl.start_pos + sl.n_tokens);
        }
        if (!sl.images.empty()) {
            const int64_t image_start = start_tok;
            const int64_t image_end = image_start + sl.n_tokens;
            for (size_t k = 0; k < sl.images.size(); ++k) {
                const ImageSlice& image = sl.images[k];
                if (image.cells.empty() || image.embeddings[size_t(tp_rank)] == nullptr)
                    return make_error("Nemochonk::forward: seq {} image {} has {} cells on rank {} (null embeddings)",
                                      s_idx, k, image.cells.size(), tp_rank);
                if (k > 0 && image.cells.front() <= sl.images[k - 1].cells.back())
                    return make_error("Nemochonk::forward: seq {} images {} and {} overlap", s_idx, k - 1, k);
                int64_t run_src = 0, run_dst = 0, run_rows = 0;
                const auto flush = [&] {
                    if (run_rows > 0)
                        scratch.image_copies.push_back({.dst_row = run_dst,
                                                        .src_row = run_src,
                                                        .n_rows = run_rows,
                                                        .embeddings = image.embeddings[size_t(tp_rank)]});
                    run_rows = 0;
                };
                for (size_t row = 0; row < image.cells.size(); ++row) {
                    const int64_t cell = image.cells[row];
                    if (cell < 0 || (row > 0 && cell <= image.cells[row - 1]))
                        return make_error("Nemochonk::forward: seq {} image {} cells must be non-negative and strictly "
                                          "increasing (cell {} at row {})",
                                          s_idx, k, cell, row);
                    if (cell >= image_start && cell < image_end) {
                        const int64_t dst_row = sl.first_token + (cell - image_start);
                        if (run_rows > 0 && dst_row == run_dst + run_rows) {
                            ++run_rows;
                        } else {
                            flush();
                            run_src = int64_t(row);
                            run_dst = dst_row;
                            run_rows = 1;
                        }
                    } else {
                        flush();
                    }
                }
                flush();
            }
        }
        max_context = std::max(max_context, start_tok + sl.n_tokens);
        if (sl.kv_pages.size() > spec.kv.size())
            return make_error("Nemochonk::forward: seq {} has {} KV page tables, the model has {}", s_idx,
                              sl.kv_pages.size(), spec.kv.size());
        if (!sl.kv_pages.empty() && int64_t(sl.kv_pages[0].size()) > scratch.max_pages)
            return make_error("Nemochonk::forward: seq {} has {} pages in KV table 0, reserved max_pages is {}", s_idx,
                              sl.kv_pages[0].size(), scratch.max_pages);
    }
    if (n_seqs * n_seq_tokens != T)
        return make_error("Nemochonk::forward: sum of seq n_tokens ({}) != plan.tokens.size() ({})",
                          n_seqs * n_seq_tokens, T);
    if (max_position > int64_t(std::numeric_limits<int32_t>::max()))
        return make_error("Nemochonk::forward: position bound {} does not fit int32", max_position);

    StepShape shape{.n_seqs = int(n_seqs),
                    .n_seq_tokens = int(n_seq_tokens),
                    .max_context = max_context,
                    .all_logits = plan.all_logits,
                    .position_table = false,
                    .max_position = max_position};
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.snapshot_slot < 0 && sl.snapshot_tok < 0)
            continue;
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        const int64_t at = sl.snapshot_tok - start_tok;
        if (n_seqs != 1 || at <= 0 || at > n_seq_tokens || sl.snapshot_slot < 0 || sl.snapshot_slot == sl.state_slot ||
            (rt != nullptr && (rt->states == nullptr || sl.snapshot_slot >= rt->states->n_slots())))
            return make_error(
                "Nemochonk::forward: a snapshot at cell {} into slot {} needs one sequence with the cell in "
                "({}, {}], a positive offset into the chunk, and another valid slot",
                sl.snapshot_tok, sl.snapshot_slot, start_tok, start_tok + n_seq_tokens);
        shape.snapshot_slot = sl.snapshot_slot;
        shape.snapshot_tokens = at;
    }

    AM_TRY(const StepBuffers* sbuf, select_buffers(shape, need_logits));

    if (rt != nullptr) {
        AM_CHECK(check_runtime(*rt, T));
        const int64_t page_tokens = scratch.limits.page_tokens;
        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            if (sl.state_slot < 0 || sl.state_slot >= rt->states->n_slots())
                return make_error("Nemochonk::forward: seq {} state_slot {} out of range [0, {})", s_idx, sl.state_slot,
                                  rt->states->n_slots());
            if (sl.kv_pages.size() != spec.kv.size())
                return make_error("Nemochonk::forward: seq {} has {} KV page tables, the model has {}", s_idx,
                                  sl.kv_pages.size(), spec.kv.size());
            const int64_t end_tok = (sl.start_tok < 0 ? sl.start_pos : sl.start_tok) + sl.n_tokens;
            const int64_t need = (end_tok + page_tokens - 1) / page_tokens;
            const std::span<const int32_t> pages = sl.kv_pages[0];
            if (int64_t(pages.size()) < need)
                return make_error("Nemochonk::forward: seq {} has {} KV pages, need {} for end cell {}", s_idx,
                                  pages.size(), need, end_tok);
            for (int64_t p = 0; p < need; ++p)
                if (pages[size_t(p)] < 0 || pages[size_t(p)] >= rt->kv[0].n_pages())
                    return make_error("Nemochonk::forward: seq {} kv_pages[0][{}] = {} out of range [0, {})", s_idx, p,
                                      pages[size_t(p)], rt->kv[0].n_pages());
        }
    }

    if (scratch.host_staging_pending) {
        scratch.host_staging_done->sync();
        scratch.host_staging_pending = false;
    }

    int32_t *h_tok = nullptr, *h_cells = nullptr, *h_seq = nullptr, *h_slot = nullptr, *h_pt = nullptr;
    const int64_t stride = scratch.max_pages;
    layout_meta(sbuf->meta_host, T, n_seqs, stride, &h_tok, &h_cells, &h_seq, &h_slot, &h_pt);
    std::memcpy(h_tok, plan.tokens.data(), size_t(T) * sizeof(int32_t));
    std::fill_n(h_pt, size_t(n_seqs * stride), int32_t(0));
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        h_slot[s_idx] = sl.state_slot;
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            h_cells[t] = int32_t(start_tok + j);
            h_seq[t] = int32_t(s_idx);
        }
        if (!sl.kv_pages.empty()) {
            const std::span<const int32_t> pages = sl.kv_pages[0];
            std::memcpy(h_pt + s_idx * stride, pages.data(), pages.size() * sizeof(int32_t));
        }
    }
    return shape;
}

StepMeta Nemochonk::Impl::upload_meta(const StepBuffers& b, const StepShape& shape, cudaStream_t stream) const {
    StepMeta meta;
    meta.n_seqs = shape.n_seqs;
    meta.n_seq_tokens = shape.n_seq_tokens;
    meta.T = meta.n_seqs * meta.n_seq_tokens;
    meta.max_context = shape.max_context;
    meta.page_table_stride = scratch.max_pages;
    meta.n_out = shape.all_logits ? meta.T : meta.n_seqs;
    meta.all_logits = shape.all_logits;
    meta.snapshot_slot = shape.snapshot_slot;
    meta.snapshot_tokens = shape.snapshot_tokens;
    int32_t *tok = nullptr, *cells = nullptr, *seq = nullptr, *slot = nullptr, *pt = nullptr;
    const size_t bytes =
        layout_meta(b.meta_dev, meta.T, meta.n_seqs, meta.page_table_stride, &tok, &cells, &seq, &slot, &pt);
    gpu::copy_async(b.meta_dev, b.meta_host, bytes, stream);
    meta.d_tokens = tok;
    meta.d_cells = cells;
    meta.d_seq_ids = seq;
    meta.d_slot_ids = slot;
    meta.d_page_table = pt;
    return meta;
}

namespace {

Result<std::optional<ActivationDumper>> open_dumper(const char* dump_dir, const StepBuffers& b, const StepMeta& meta,
                                                    int64_t max_pages) {
    if (dump_dir == nullptr)
        return std::optional<ActivationDumper>{};
    int32_t *tok = nullptr, *cells = nullptr, *seq = nullptr, *slot = nullptr, *pt = nullptr;
    layout_meta(b.meta_host, meta.T, meta.n_seqs, max_pages, &tok, &cells, &seq, &slot, &pt);
    AM_TRY(ActivationDumper d, ActivationDumper::open(dump_dir, meta.T, std::span(tok, size_t(meta.T))));
    return std::optional<ActivationDumper>(std::move(d));
}

} // namespace

Nemochonk::Nemochonk(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Nemochonk::Nemochonk(Nemochonk&&) noexcept = default;
Nemochonk& Nemochonk::operator=(Nemochonk&&) noexcept = default;
Nemochonk::~Nemochonk() = default;

const ModelSpec& Nemochonk::spec() const {
    return impl_->spec;
}

const NemochonkConfig& Nemochonk::config() const {
    return impl_->config;
}

const NemochonkWeights& Nemochonk::weights() const {
    return impl_->weights;
}

int Nemochonk::n_layers() const {
    return impl_->config.n_layer;
}

bool Nemochonk::has_mtp() const {
    return impl_->weights.has_mtp;
}

std::span<const MoeLayerDesc> Nemochonk::moe_layers() const {
    return impl_->weights.moe;
}

size_t Nemochonk::dense_bytes() const {
    return impl_->arena->total_bytes() + (impl_->hc_diag ? impl_->hc_diag->bytes() : 0) +
           (impl_->vision ? impl_->vision->vram_bytes() : 0);
}

nemochonk::vision::Model* Nemochonk::vision() {
    return impl_->vision ? &*impl_->vision : nullptr;
}

const nemochonk::vision::Model* Nemochonk::vision() const {
    return impl_->vision ? &*impl_->vision : nullptr;
}

size_t Nemochonk::vision_max_image_tokens() const {
    return impl_->vision ? size_t(impl_->vision->config().max_image_tokens()) : 0;
}

Result<const float*> Nemochonk::encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                                  const TpComm* tp) {
    if (!impl_->vision)
        return make_error("encode_image_copy: no vision projector is loaded on this rank");
    return impl_->vision->encode_image_copy(image, dst, stream, tp);
}

float* Nemochonk::logits_ptr() const {
    return impl_->scratch.b.logits;
}

const float* Nemochonk::residual_ptr() const {
    return impl_->last_residual_dev;
}

const float* Nemochonk::h_nextn_ptr() const {
    return impl_->last_h_nextn_dev;
}

const float* Nemochonk::decode_h_ptr() const {
    return impl_->scratch.b.x;
}

int64_t Nemochonk::reserved_max_context() const {
    return impl_->scratch.limits.max_context;
}

Result<const float*> Nemochonk::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                        const char* dump_dir) {
    AM_TRY(const StepShape shape, prepare(plan, rt));
    auto logits = enqueue(shape, rt, stream, dump_dir);
    fence_staging(stream);
    return logits;
}

Result<StepShape> Nemochonk::prepare(const StepPlan& plan, const ModelRuntime& rt) {
    return impl_->stage(plan, &rt, /*need_logits=*/true);
}

namespace {

struct SpanPart {
    int64_t t0 = 0;
    int64_t n = 0;
};

// Splits `T` into the fewest near-equal parts of at most kSpanSubchunkTokens so a tail token never runs a tiny
// activation sub-chunk of its own.
std::vector<SpanPart> span_parts(int64_t T) {
    const int64_t n_parts = std::max<int64_t>(1, (T + kSpanSubchunkTokens - 1) / kSpanSubchunkTokens);
    const int64_t base = T / n_parts;
    const int64_t rem = T % n_parts;
    std::vector<SpanPart> parts;
    parts.reserve(size_t(n_parts));
    int64_t t0 = 0;
    for (int64_t p = 0; p < n_parts; ++p) {
        const int64_t n = base + (p < rem ? 1 : 0);
        parts.push_back({.t0 = t0, .n = n});
        t0 += n;
    }
    return parts;
}

StepMeta part_meta(const StepMeta& full, const SpanPart& part) {
    StepMeta m = full;
    m.T = part.n;
    m.n_seq_tokens = part.n;
    m.d_tokens = full.d_tokens + part.t0;
    m.d_cells = full.d_cells + part.t0;
    m.d_seq_ids = full.d_seq_ids + part.t0;
    m.max_context = full.max_context - (full.T - (part.t0 + part.n));
    if (full.snapshot_slot >= 0) {
        const int64_t at = full.snapshot_tokens;
        if (at > part.t0 && at <= part.t0 + part.n) {
            m.snapshot_slot = full.snapshot_slot;
            m.snapshot_tokens = at - part.t0;
        } else {
            m.snapshot_slot = -1;
            m.snapshot_tokens = -1;
        }
    }
    return m;
}

} // namespace

Result<const float*> Nemochonk::enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                        const char* dump_dir) {
    Impl& m = *impl_;
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, /*need_logits=*/true));
    AM_CHECK(m.check_runtime(rt, T));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    if (T >= kSpanMinTokens) {
        if (dump_dir != nullptr)
            return make_error("Nemochonk::enqueue: activation dumps are not supported for span prefill");
        return m.enqueue_span(shape, b, meta, rt, stream);
    }
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, b, meta, m.scratch.max_pages));
    ActivationDumper* dump = dumper ? &*dumper : nullptr;

    AM_CHECK(m.embed(b, meta, stream, dump));
    if (rt.moe != nullptr) {
        rt.moe->begin_prefill(T, stream);
        rt.moe->begin_decode_forward(stream);
    }
    int gdp_idx = 0;
    int sparse_idx = 0;
    for (int il = 0; il < m.config.n_layer; ++il) {
        AM_CHECK(m.run_layer(b, il, gdp_idx, sparse_idx, sparse_idx == 0, rt, meta, stream, dump));
        if (m.config.layers[size_t(il)].mixer == NemochonkMixerKind::Gdp)
            ++gdp_idx;
        else
            ++sparse_idx;
    }
    if (rt.moe != nullptr) {
        rt.moe->end_decode_forward(stream);
        rt.moe->end_prefill(stream);
    }
    m.last_residual_dev = b.residual;
    return m.run_head(b, meta, &rt, stream, dump);
}

Result<const float*> Nemochonk::Impl::enqueue_span(const StepShape& shape, const StepBuffers& b, const StepMeta& full,
                                                   const ModelRuntime& rt, cudaStream_t stream) {
    const NemochonkConfig& c = config;
    const int64_t T = full.T;
    (void)shape;
    const std::vector<SpanPart> parts = span_parts(T);
    const int64_t E = c.n_embd;
    const int64_t S = c.n_stream;
    const int64_t top_k = c.n_expert_used;
    const int64_t latent = c.moe_latent;
    const DenseWeight& emb = weights.global.token_embd;
    const uint64_t emb_rb = row_bytes(*quant_info(emb.tensor->type), E);
    const kernels::Workspace ws{b.ws, b.ws_bytes};

    struct ActiveSpanGuard {
        MoeExecutor* moe = nullptr;
        cudaStream_t stream = nullptr;
        ~ActiveSpanGuard() {
            if (moe != nullptr)
                moe->end_active_span_prefill(stream);
        }
    } span_guard;
    bool span_stream_active = false;
    if (rt.moe != nullptr) {
        span_stream_active = rt.moe->begin_active_span_prefill(T, stream);
        if (span_stream_active) {
            span_guard.moe = rt.moe;
            span_guard.stream = stream;
        }
    }

    // Embeddings and wide-residual stream init, one activation sub-chunk at a time into the full-span residual.
    for (const SpanPart& part : parts) {
        kernels::get_rows(emb.tensor->type, emb.data, emb_rb, E, full.d_tokens + part.t0, part.n, b.x, stream);
        for (const StepScratch::ImageCopy& copy : scratch.image_copies) {
            const int64_t lo = std::max(copy.dst_row, part.t0);
            const int64_t hi = std::min(copy.dst_row + copy.n_rows, part.t0 + part.n);
            if (lo >= hi)
                continue;
            if (lo < 0 || hi > T || copy.src_row + (lo - copy.dst_row) < 0)
                return make_error("Nemochonk::forward: image copy rows [{}, {}) -> [{}, {}) outside the step",
                                  copy.src_row, copy.src_row + copy.n_rows, copy.dst_row, copy.dst_row + copy.n_rows);
            gpu::copy_async(b.x + (lo - part.t0) * E,
                            copy.embeddings + (copy.src_row + (lo - copy.dst_row)) * E,
                            size_t(hi - lo) * size_t(E) * sizeof(float), stream);
        }
        kernels::wide_residual_init(b.x, b.residual + part.t0 * S * E, E, S, part.n, stream);
    }

    std::vector<int32_t> route_counts;
    std::vector<uint8_t> cpu_experts;
    if (rt.moe != nullptr && span_stream_active) {
        route_counts.resize(size_t(c.n_expert));
        cpu_experts.resize(size_t(c.n_expert));
    }

    int gdp_idx = 0;
    int sparse_idx = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const NemochonkLayerConfig& lc = c.layers[size_t(il)];
        const bool is_moe = lc.ffn == NemochonkFfnKind::Moe;
        if (!is_moe) {
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                const SpanPart& part = parts[pi];
                StepBuffers bs = b;
                bs.residual = b.residual + part.t0 * S * E;
                const StepMeta ms = part_meta(full, part);
                AM_CHECK(run_layer(bs, il, gdp_idx, sparse_idx, sparse_idx == 0 && pi == 0, rt, ms, stream, nullptr));
            }
        } else {
            const NemochonkLayerWeights& lw = weights.layers[size_t(il)];
            // Phase A: route and project the whole span from the pre-attention residual before any layer output
            // overwrites it. This gives the exact union of experts for the layer and the latent routed input.
            for (const SpanPart& part : parts) {
                kernels::wide_residual_read_norm(b.residual + part.t0 * S * E, lw.hc_moe_read.f32(),
                                                 lw.moe.pre_exp_norm.f32(), c.rms_eps, b.shortcut, E, S, part.n,
                                                 stream);
                kernels::matmul(lw.moe.router.view(), b.shortcut, b.router_logits, part.n, ws, stream);
                kernels::router_sigmoid_topk(
                    b.router_logits, lw.moe.probs_bias.f32(), b.span_topk_ids + part.t0 * top_k,
                    b.span_topk_weights + part.t0 * top_k, part.n, c.n_expert, c.n_expert_used, 0,
                    c.router_bias_space, c.expert_scale, stream);
                kernels::matmul(lw.moe.latent_down.view(), b.shortcut, b.span_latent + part.t0 * latent, part.n, ws,
                                stream);
            }
            if (rt.moe != nullptr && span_stream_active && tp_size > 1) {
                // Host-reading routes per layer would block enqueue behind the other rank's all-reduces. Fetch each
                // layer's full missing expert set instead (still once per span); CPU offload stays single-GPU.
                std::fill(route_counts.begin(), route_counts.end(), 1);
                std::fill(cpu_experts.begin(), cpu_experts.end(), uint8_t(0));
                rt.moe->launch_active_span_layer(il, route_counts.data(), c.n_expert, cpu_experts.data(), stream);
            } else if (rt.moe != nullptr && span_stream_active) {
                if (!scratch.span_route_host || scratch.span_route_tokens < T)
                    return make_error("Nemochonk::forward: span prefill routing host staging is too small");
                auto* host_ids = static_cast<int32_t*>(scratch.span_route_host->host());
                auto* host_weights = reinterpret_cast<float*>(host_ids + scratch.span_route_tokens * top_k);
                const size_t route_id_bytes = size_t(T * top_k) * sizeof(int32_t);
                const size_t route_weight_bytes = size_t(T * top_k) * sizeof(float);
                // Hybrid CPU+GPU hiding helps short, copy-bound spans; longer spans are compute-bound and keep the
                // CPU pool out of the critical path (avoiding its span-sized host scratch).
                const bool allow_cpu = parts.size() <= 2;
                gpu::copy_async(host_ids, b.span_topk_ids, route_id_bytes, stream);
                if (allow_cpu)
                    gpu::copy_async(host_weights, b.span_topk_weights, route_weight_bytes, stream);
                gpu::sync_stream(stream);
                std::fill(route_counts.begin(), route_counts.end(), 0);
                for (int64_t r = 0; r < T * top_k; ++r) {
                    const int32_t e = host_ids[r];
                    if (e >= 0 && e < c.n_expert)
                        ++route_counts[size_t(e)];
                }
                std::fill(cpu_experts.begin(), cpu_experts.end(), uint8_t(0));
                bool cpu_mailbox_ready = false;
                if (allow_cpu) {
                    (void)rt.moe->select_active_span_layer(il, route_counts.data(), c.n_expert, cpu_experts.data());
                    const bool any_cpu = std::any_of(cpu_experts.begin(), cpu_experts.end(),
                                                     [](uint8_t v) { return v != 0; });
                    if (any_cpu) {
                        if (Status st = rt.moe->ensure_span_cpu_mailbox(il, int(T), stream); st) {
                            // Start the expert fetch before the latent D2H copy so PCIe H2D overlaps that copy.
                            rt.moe->launch_active_span_layer(il, route_counts.data(), c.n_expert, cpu_experts.data(),
                                                             stream);
                            cpu_mailbox_ready = true;
                        } else {
                            log_error("Nemochonk::forward: span CPU layer {} fallback to GPU: {}", il,
                                      st.error().message);
                            std::fill(cpu_experts.begin(), cpu_experts.end(), uint8_t(0));
                        }
                    }
                }
                if (!cpu_mailbox_ready) {
                    rt.moe->launch_active_span_layer(il, route_counts.data(), c.n_expert, cpu_experts.data(), stream);
                } else {
                    if (!rt.moe->prepare_span_cpu_layer(il, int(T), b.span_latent, host_ids, host_weights,
                                                       cpu_experts.data(), stream))
                        return make_error("Nemochonk::forward: span CPU layer {} failed after mailbox reservation",
                                          il);
                    // Blank CPU-assigned routes in place on GPU via kernel argument (no H2D copy behind expert DMA).
                    kernels::mask_expert_ids(b.span_topk_ids, T * top_k, cpu_experts.data(), c.n_expert, stream);
                }
            }
            // Phase B+C1: mixers and shared experts per sub-chunk (overlapped with the expert fetch). The mixer's
            // residual write and the shared FFN's read norm are fused within the mixer call.
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                const SpanPart& part = parts[pi];
                StepBuffers bs = b;
                bs.residual = b.residual + part.t0 * S * E;
                const StepMeta ms = part_meta(full, part);
                AM_CHECK(run_layer_span_mixer(bs, il, gdp_idx, sparse_idx, sparse_idx == 0 && pi == 0, rt, ms,
                                              stream));
                AM_CHECK(run_layer_span_shared(bs, il, ms, part.t0, stream));
            }
            // Phase C2: routed MoE and the residual write once the layer's experts are staged.
            for (const SpanPart& part : parts) {
                StepBuffers bs = b;
                bs.residual = b.residual + part.t0 * S * E;
                const StepMeta ms = part_meta(full, part);
                AM_CHECK(run_layer_span_moe(bs, il, ms, part.t0, b.span_latent + part.t0 * latent,
                                            b.span_topk_ids + part.t0 * top_k,
                                            b.span_topk_weights + part.t0 * top_k, rt, stream));
            }
        }
        if (lc.mixer == NemochonkMixerKind::Gdp)
            ++gdp_idx;
        else
            ++sparse_idx;
    }
    if (span_guard.moe != nullptr) {
        span_guard.moe->end_active_span_prefill(stream);
        span_guard.moe = nullptr;
    }
    last_residual_dev = b.residual;
    return run_head_span(b, full, &rt, stream);
}

void Nemochonk::fence_staging(cudaStream_t stream) {
    StepScratch& s = impl_->scratch;
    if (!s.host_staging_done)
        return;
    s.host_staging_done->record(stream);
    s.host_staging_pending = true;
}

Result<StepShape> Nemochonk::prepare_mtp(const StepPlan& plan, const ModelRuntime& rt, bool need_logits) {
    Impl& m = *impl_;
    if (!m.weights.has_mtp)
        return make_error("Nemochonk::prepare_mtp: model was not loaded with MTP weights");
    AM_TRY(const StepShape shape, m.stage(plan, &rt, need_logits));
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    if (T > kSpanSubchunkTokens)
        return make_error("Nemochonk::prepare_mtp: {} tokens exceeds the activation sub-chunk {}", T,
                          kSpanSubchunkTokens);
    if (rt.moe != nullptr && T > rt.moe->max_tokens())
        return make_error("Nemochonk::prepare_mtp: {} tokens exceeds MoeExecutor::max_tokens ({})", T,
                          rt.moe->max_tokens());
    return shape;
}

Result<const float*> Nemochonk::enqueue_mtp(const StepShape& shape, const float* h_dev, const ModelRuntime& rt,
                                            cudaStream_t stream, bool need_logits, float* h_out_dev) {
    Impl& m = *impl_;
    if (!m.weights.has_mtp)
        return make_error("Nemochonk::enqueue_mtp: model was not loaded with MTP weights");
    if (h_dev == nullptr)
        return make_error("Nemochonk::enqueue_mtp: h_dev is null");
    const NemochonkConfig& c = m.config;
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    if (T > kSpanSubchunkTokens)
        return make_error("Nemochonk::enqueue_mtp: {} tokens exceeds the activation sub-chunk {}", T,
                          kSpanSubchunkTokens);
    if (rt.moe != nullptr && T > rt.moe->max_tokens())
        return make_error("Nemochonk::enqueue_mtp: {} tokens exceeds MoeExecutor::max_tokens ({})", T,
                          rt.moe->max_tokens());
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, need_logits));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    const int64_t E = c.n_embd;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const NemochonkMtpWeights& mtp = m.weights.mtp;
    const NemochonkLayerWeights& lw = mtp.layer;

    // h -> hnorm first: h_dev may alias b.x (the target's final normed readout from the previous step).
    kernels::rms_norm(h_dev, mtp.hnorm.f32(), b.xn, T, E, 1, c.rms_eps, stream);
    // e -> enorm, concat [e | h] -> eh_proj.
    const DenseWeight& embd = m.weights.global.token_embd;
    kernels::get_rows(embd.tensor->type, embd.data, row_bytes(*quant_info(embd.tensor->type), E), E, meta.d_tokens, T,
                      b.x, stream);
    kernels::rms_norm(b.x, mtp.enorm.f32(), b.x, T, E, 1, c.rms_eps, stream);
    AM_CHECK(gpu::copy_2d_async(b.mtp_eh, size_t(2 * E) * sizeof(float), b.x, size_t(E) * sizeof(float),
                                size_t(E) * sizeof(float), size_t(T), stream));
    AM_CHECK(gpu::copy_2d_async(b.mtp_eh + E, size_t(2 * E) * sizeof(float), b.xn, size_t(E) * sizeof(float),
                                size_t(E) * sizeof(float), size_t(T), stream));
    kernels::matmul(mtp.eh_proj.view(), b.mtp_eh, b.x, T, ws, stream);

    // Single-residual-stream SparseMQA + MoE block.
    const bool has_shortcut = lw.moe.pre_exp_norm.tensor != nullptr;
    bool pre_routed = false;
    if (has_shortcut) {
        kernels::rms_norm(b.x, lw.moe.pre_exp_norm.f32(), b.shortcut, T, E, 1, c.rms_eps, stream);
        if (b.can_overlap_moe && rt.moe != nullptr && rt.moe->can_prepare_decode(c.n_layer, T)) {
            kernels::matmul(lw.moe.router.view(), b.shortcut, b.router_logits, T, ws, stream);
            kernels::matmul(lw.moe.latent_down.view(), b.shortcut, b.moe_latent_in, T, ws, stream);
            kernels::router_sigmoid_topk(b.router_logits, lw.moe.probs_bias.f32(), b.topk_ids, b.topk_weights, T,
                                         c.n_expert, c.n_expert_used, 0, c.router_bias_space, c.expert_scale, stream);
            rt.moe->prepare_decode(c.n_layer, b.moe_latent_in, b.topk_ids, b.topk_weights, T, stream);
            pre_routed = true;
        }
    }
    kernels::rms_norm(b.x, lw.attn_norm.f32(), b.xn, T, E, 1, c.rms_eps, stream);
    AM_CHECK(
        m.run_mqa(lw.mqa, b, rt, meta, c.n_sparse_layers(), /*reset_tier_cache=*/true, stream));
    if (m.tp_size > 1) {
        if (rt.tp == nullptr)
            return make_error("Nemochonk::enqueue_mtp: TP={} needs ModelRuntime::tp", m.tp_size);
        rt.tp->all_reduce_f32(m.tp_rank, b.blk_out, T * E, stream);
    }
    kernels::add_inplace(b.x, b.blk_out, T * E, stream);
    kernels::rms_norm(b.x, lw.ffn_norm.f32(), b.xn, T, E, 1, c.rms_eps, stream);
    const float* routed_input = has_shortcut ? b.shortcut : b.xn;
    AM_CHECK(
        m.run_moe(lw.moe, c.n_layer, b, T, b.xn, routed_input, rt, stream, nullptr, nullptr, nullptr, pre_routed));
    if (m.tp_size > 1) {
        if (rt.tp == nullptr)
            return make_error("Nemochonk::enqueue_mtp: TP={} needs ModelRuntime::tp", m.tp_size);
        rt.tp->all_reduce_f32(m.tp_rank, b.shortcut, T * E, stream);
    }
    // residual + (routed + shared)
    kernels::add_inplace(b.blk_out, b.shortcut, T * E, stream);
    kernels::add_inplace(b.x, b.blk_out, T * E, stream);

    if (need_logits || h_out_dev != nullptr)
        kernels::rms_norm(b.x, mtp.shared_head_norm.f32(), b.xn, T, E, 1, c.rms_eps, stream);
    if (h_out_dev != nullptr && h_out_dev != b.xn)
        gpu::copy_async(h_out_dev, b.xn, size_t(T) * size_t(E) * sizeof(float), stream);

    const float* logits = nullptr;
    if (need_logits) {
        const float* lm_in = b.xn;
        int64_t n_out = T;
        if (!meta.all_logits) {
            n_out = meta.n_seqs;
            if (meta.n_seqs > 1) {
                for (int64_t s = 0; s < meta.n_seqs; ++s) {
                    const int64_t last_t = (s + 1) * meta.n_seq_tokens - 1;
                    gpu::copy_async(b.lm_in + s * E, b.xn + last_t * E, size_t(E) * sizeof(float), stream);
                }
                lm_in = b.lm_in;
            } else {
                lm_in = b.xn + (T - 1) * E;
            }
        }
        const DenseWeight* head = mtp.output.tensor != nullptr ? &mtp.output : nullptr;
        logits = m.lm_head(b, lm_in, n_out, &rt, stream, head);
    }
    return logits;
}

Result<const float*> Nemochonk::mtp_forward(const StepPlan& plan, const float* h_dev, const ModelRuntime& rt,
                                            cudaStream_t stream, bool need_logits, float* h_out_dev) {
    if (h_dev == nullptr)
        return make_error("Nemochonk::mtp_forward: h_dev is null");
    AM_TRY(const StepShape shape, prepare_mtp(plan, rt, need_logits));
    auto logits = enqueue_mtp(shape, h_dev, rt, stream, need_logits, h_out_dev);
    fence_staging(stream);
    return logits;
}

Status Nemochonk::forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                         cudaStream_t stream, int32_t* router_ids_out, float* router_weights_out,
                                         const char* dump_dir) {
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.config.n_layer)
        return make_error("Nemochonk::forward_layer_for_test: layer {} is outside [0, {})", layer, m.config.n_layer);
    if (residual_dev == nullptr)
        return make_error("Nemochonk::forward_layer_for_test: residual_dev is null");
    AM_TRY(const StepShape shape, m.stage(plan, &rt, /*need_logits=*/false));
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, false));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, b, meta, m.scratch.max_pages));
    const size_t bytes = size_t(meta.T) * size_t(m.config.n_stream) * size_t(m.config.n_embd) * sizeof(float);
    gpu::copy_async(b.residual, residual_dev, bytes, stream);
    int gdp_idx = 0;
    int sparse_idx = 0;
    for (int i = 0; i < layer; ++i) {
        if (m.config.layers[size_t(i)].mixer == NemochonkMixerKind::Gdp)
            ++gdp_idx;
        else
            ++sparse_idx;
    }
    AM_CHECK(m.run_layer(b, layer, gdp_idx, sparse_idx, /*reset_tier_cache=*/true, rt, meta, stream,
                         dumper ? &*dumper : nullptr, router_ids_out, router_weights_out));
    gpu::copy_async(residual_dev, b.residual, bytes, stream);
    fence_staging(stream);
    gpu::sync_stream(stream);
    return {};
}

Result<const float*> Nemochonk::forward_head_for_test(const StepPlan& plan, const float* residual_dev,
                                                      cudaStream_t stream) {
    Impl& m = *impl_;
    if (residual_dev == nullptr)
        return make_error("Nemochonk::forward_head_for_test: residual_dev is null");
    if (m.tp_size > 1)
        return make_error("Nemochonk::forward_head_for_test: TP={} needs ModelRuntime::tp (run forward() with both "
                          "ranks)",
                          m.tp_size);
    AM_TRY(const StepShape shape, m.stage(plan, nullptr, /*need_logits=*/true));
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, true));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    const size_t bytes = size_t(meta.T) * size_t(m.config.n_stream) * size_t(m.config.n_embd) * sizeof(float);
    gpu::copy_async(b.residual, residual_dev, bytes, stream);
    const float* logits = m.run_head(b, meta, nullptr, stream, nullptr);
    fence_staging(stream);
    return logits;
}

} // namespace am
