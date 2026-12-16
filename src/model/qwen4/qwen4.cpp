#include "model/qwen4/qwen4_internal.h"

namespace am {

using namespace qwen4_detail;

Result<StepShape> Qwen4::Impl::stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits, bool skip_ple) {
    const Qwen4Config& c = config;
    if (scratch.limits.max_tokens == 0)
        return make_error("Qwen4::forward: reserve() was not called");
    if (plan.tokens.empty())
        return make_error("Qwen4::forward: plan.tokens is empty");
    if (plan.seqs.empty())
        return make_error("Qwen4::forward: plan.seqs is empty");
    scratch.image_copies.clear();

    const int64_t T = int64_t(plan.tokens.size());
    const int64_t n_seqs = int64_t(plan.seqs.size());
    const int64_t n_seq_tokens = int64_t(plan.seqs[0].n_tokens);
    if (n_seq_tokens <= 0)
        return make_error("Qwen4::forward: seq 0 has non-positive n_tokens ({})", n_seq_tokens);

    for (int64_t t = 0; t < T; ++t) {
        if (plan.tokens[size_t(t)] < 0 || plan.tokens[size_t(t)] >= c.n_vocab)
            return make_error("Qwen4::forward: token[{}] = {} out of vocab range [0, {})", t, plan.tokens[size_t(t)],
                              c.n_vocab);
    }

    int64_t max_context = 0;
    int64_t max_position = 0;
    int64_t page_table_stride = 1;
    bool position_table = false;
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.n_tokens != n_seq_tokens)
            return make_error("Qwen4::forward: ragged multi-sequence step (seq {} has {} tokens, seq 0 has {})", s_idx,
                              sl.n_tokens, n_seq_tokens);
        if (sl.first_token != s_idx * n_seq_tokens)
            return make_error("Qwen4::forward: seq {} first_token {} != expected {}", s_idx, sl.first_token,
                              s_idx * n_seq_tokens);
        if (sl.start_pos < 0)
            return make_error("Qwen4::forward: seq {} has negative start_pos {}", s_idx, sl.start_pos);
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        if (start_tok < 0)
            return make_error("Qwen4::forward: seq {} has negative start_tok {}", s_idx, start_tok);
        // Per-slice: a step may mix image-like sequences (a table) with text ones (cell == position). Any table
        // makes the step rotate with IMROPE; text slices then stage equal sections and stay bit-identical.
        if (!sl.positions.empty()) {
            if (sl.positions.size() != size_t(4 * n_seq_tokens) ||
                (!sl.pool_positions.empty() && sl.pool_positions.size() != sl.positions.size()))
                return make_error("Qwen4::forward: seq {} positions need 4 values per token and pool positions "
                                  "either none or the same count",
                                  s_idx);
            position_table = true;
            for (int32_t v : sl.positions)
                max_position = std::max(max_position, int64_t(v) + 1);
        } else {
            if (!sl.pool_positions.empty())
                return make_error("Qwen4::forward: seq {} has pool positions without a position table", s_idx);
            max_position = std::max(max_position, sl.start_pos + sl.n_tokens);
        }
        if (!sl.images.empty()) {
            if (sl.positions.empty())
                return make_error("Qwen4::forward: seq {} has image embeddings without a position table", s_idx);
            const int64_t image_start = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
            const int64_t image_end = image_start + sl.n_tokens;
            for (size_t k = 0; k < sl.images.size(); ++k) {
                const ImageSlice& image = sl.images[k];
                if (image.n_tokens <= 0 || image.first_token < 0 || image.embeddings[size_t(tp_rank)] == nullptr)
                    return make_error("Qwen4::forward: seq {} image {} has {} rows at cell {} on rank {} (null "
                                      "embeddings)",
                                      s_idx, k, image.n_tokens, image.first_token, tp_rank);
                if (k > 0 && sl.images[k - 1].first_token + sl.images[k - 1].n_tokens > image.first_token)
                    return make_error("Qwen4::forward: seq {} images {} and {} overlap", s_idx, k - 1, k);
                const int64_t begin = std::max(image.first_token, image_start);
                const int64_t stop = std::min(image.first_token + image.n_tokens, image_end);
                if (begin < stop)
                    scratch.image_copies.push_back({.dst_row = sl.first_token + (begin - image_start),
                                                    .src_row = begin - image.first_token,
                                                    .n_rows = stop - begin,
                                                    .embeddings = image.embeddings[size_t(tp_rank)]});
            }
        }
        max_context = std::max(max_context, start_tok + sl.n_tokens);
        page_table_stride = std::max(page_table_stride, int64_t(sl.kv_pages.size()));
    }
    if (n_seqs * n_seq_tokens != T)
        return make_error("Qwen4::forward: sum of seq n_tokens ({}) != plan.tokens.size() ({})", n_seqs * n_seq_tokens,
                          T);
    if (max_position > int64_t(std::numeric_limits<int32_t>::max()))
        return make_error("Qwen4::forward: position bound {} does not fit int32", max_position);
    const StepLimits& lim = scratch.limits;
    StepShape shape{.n_seqs = int(n_seqs),
                    .n_seq_tokens = int(n_seq_tokens),
                    .max_context = max_context,
                    .all_logits = plan.all_logits,
                    .position_table = position_table,
                    .max_position = max_position};
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.snapshot_slot < 0 && sl.snapshot_tok < 0)
            continue;
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        const int64_t at = sl.snapshot_tok - start_tok;
        if (n_seqs != 1 || at <= 0 || at > n_seq_tokens || sl.snapshot_slot < 0 || sl.snapshot_slot == sl.state_slot ||
            (rt != nullptr && sl.snapshot_slot >= rt->states->n_slots()))
            return make_error(
                "Qwen4::forward: a snapshot at cell {} into slot {} needs one sequence with the cell in "
                "({}, {}), a positive offset into the chunk, and another valid slot",
                sl.snapshot_tok, sl.snapshot_slot, start_tok, start_tok + n_seq_tokens);
        shape.snapshot_slot = sl.snapshot_slot;
        shape.snapshot_tokens = at;
    }
    if (page_table_stride > scratch.max_pages)
        return make_error("Qwen4::forward: step needs {} KV pages, reserved max_pages is {}", page_table_stride,
                          scratch.max_pages);
    AM_TRY(const StepBuffers* sbuf, select_buffers(shape, need_logits));
    // The step's metadata and PLE staging live in the buffer set it will run on: the decode set, the single prefill
    // set, or (for a step that fits one half of the pipeline) that half. A 2*half pipeline step selects no single set;
    // its two halves' staging is written below.
    std::byte* meta_host = sbuf != nullptr ? sbuf->meta_host : scratch.b.meta_host;
    void* ple_raw = sbuf != nullptr ? sbuf->ple_raw : scratch.b.ple_raw;

    const bool has_ple = !skip_ple && std::ranges::any_of(c.layers, &LayerConfig::ple);
    const bool need_moe = !weights.moe.empty();
    if (rt != nullptr) {
        if ((need_moe && rt->moe == nullptr) || rt->kv == nullptr || rt->states == nullptr)
            return make_error("Qwen4::forward: ModelRuntime requires non-null kv, states, and (for MoE) moe");
        if (need_moe && T > rt->moe->max_tokens())
            return make_error("Qwen4::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", T,
                              rt->moe->max_tokens());

        const KvGeometry& kvg = rt->kv->geometry();
        if (kvg.page_tokens != lim.page_tokens)
            return make_error("Qwen4::forward: KvPool pages hold {} tokens, but reserve() was given {}",
                              kvg.page_tokens, lim.page_tokens);
        const KvGeometry want_kv = c.kv_geometry(kvg.page_tokens, weights.has_mtp);
        if (kvg.n_attn_layers != want_kv.n_attn_layers || kvg.n_kv_heads != want_kv.n_kv_heads ||
            kvg.head_dim != want_kv.head_dim || kvg.idx_dim != want_kv.idx_dim ||
            kvg.compress_ratio != want_kv.compress_ratio)
            return make_error("Qwen4::forward: KvPool geometry does not match Qwen4Config");

        if (rt->states->layout() != c.state_layout())
            return make_error("Qwen4::forward: StateSlots layout does not match Qwen4Config");

        if (has_ple && rt->ple_rows == nullptr && rt->ple_prefetched_raw == nullptr)
            return make_error("Qwen4::forward: model has PLE layers but rt.ple_rows is null");
        if (has_ple && rt->ple_rows != nullptr && rt->ple_rows->row_bytes() != scratch.ple_row_bytes)
            return make_error("Qwen4::forward: rt.ple_rows reads {} B rows, the PLE table has {} B rows",
                              rt->ple_rows->row_bytes(), scratch.ple_row_bytes);

        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            if (sl.state_slot < 0 || sl.state_slot >= rt->states->n_slots())
                return make_error("Qwen4::forward: seq {} state_slot {} out of range [0, {})", s_idx, sl.state_slot,
                                  rt->states->n_slots());
            const int64_t end_tok = (sl.start_tok < 0 ? sl.start_pos : sl.start_tok) + sl.n_tokens;
            const int64_t need_pages = (end_tok + kvg.page_tokens - 1) / kvg.page_tokens;
            if (int64_t(sl.kv_pages.size()) < need_pages)
                return make_error("Qwen4::forward: seq {} has {} KV pages, need {} for end cell {}", s_idx,
                                  sl.kv_pages.size(), need_pages, end_tok);
            for (int64_t p = 0; p < need_pages; ++p) {
                if (sl.kv_pages[size_t(p)] < 0 || sl.kv_pages[size_t(p)] >= rt->kv->n_pages())
                    return make_error("Qwen4::forward: seq {} kv_pages[{}] = {} out of range [0, {})", s_idx, p,
                                      sl.kv_pages[size_t(p)], rt->kv->n_pages());
            }
        }
    }

    // Wait for the previous step's async use of the pinned staging buffers before overwriting them.
    if (scratch.host_staging_pending) {
        scratch.host_staging_done->sync();
        scratch.host_staging_pending = false;
    }

    // The metadata (tokens, cells, positions, seq ids, slot ids, page table) in the layout of its shape, with the
    // reserved page table width so that layout depends on the shape only. Text writes cell == position everywhere.
    int32_t *h_tok = nullptr, *h_cells = nullptr, *h_pos = nullptr, *h_pool = nullptr, *h_seq = nullptr,
            *h_slot = nullptr, *h_pt = nullptr;
    const int64_t pt_stride = scratch.max_pages;
    layout_meta(meta_host, T, n_seqs, pt_stride, &h_tok, &h_cells, &h_pos, &h_pool, &h_seq, &h_slot, &h_pt);
    std::memcpy(h_tok, plan.tokens.data(), size_t(T) * sizeof(int32_t));
    std::fill_n(h_pt, size_t(n_seqs * pt_stride), int32_t(0));
    const int compress_ratio = std::max(1, c.index_compress_ratio);
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        h_slot[s_idx] = sl.state_slot;
        const bool derive_pool = sl.pool_positions.empty() && sl.seq != nullptr;
        const std::span<const int32_t> pool = sl.pool_positions.empty() ? sl.positions : sl.pool_positions;
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            h_cells[t] = int32_t(start_tok + j);
            h_seq[t] = int32_t(s_idx);
            if (!sl.positions.empty()) {
                const std::array<int32_t, 4> b4 =
                    derive_pool ? block_first_pos4(*sl.seq, start_tok + j, compress_ratio)
                                : std::array<int32_t, 4>{pool[size_t(4 * j)], pool[size_t(4 * j + 1)],
                                                         pool[size_t(4 * j + 2)], pool[size_t(4 * j + 3)]};
                for (int sec = 0; sec < 4; ++sec) {
                    h_pos[sec * T + t] = sl.positions[size_t(4 * j + sec)];
                    h_pool[sec * T + t] = b4[size_t(sec)];
                }
            } else {
                for (int sec = 0; sec < 4; ++sec) {
                    h_pos[sec * T + t] = int32_t(sl.start_pos + j);
                    h_pool[sec * T + t] = int32_t(sl.start_pos + j);
                }
            }
        }
        if (!sl.kv_pages.empty())
            std::memcpy(h_pt + s_idx * pt_stride, sl.kv_pages.data(), sl.kv_pages.size() * sizeof(int32_t));
    }

    // The PLE rows of every token, read from disk; PLE layers read them from the pinned staging (or a
    // caller-provided read-ahead buffer).
    if (rt != nullptr && has_ple && rt->ple_prefetched_raw == nullptr) {
        const PleHashConfig hcfg{
            .ngram_size = c.ple_ngram,
            .heads_per_ngram = c.ple_heads_per_ngram,
            .eos_token_id = c.ple_eos_token,
            .multipliers = c.ple_multipliers,
            .head_vocab_sizes = c.ple_head_vocab,
            .head_offsets = c.ple_head_offsets,
        };
        const int64_t n_heads = c.ple_n_heads();
        scratch.ple_row_ids.resize(size_t(T * n_heads));
        scratch.ple_prev.resize(size_t(c.ple_ngram - 1));
        for (const SeqSlice& sl : plan.seqs) {
            const auto tok_span = plan.tokens.subspan(size_t(sl.first_token), size_t(sl.n_tokens));
            const auto row_span =
                std::span(scratch.ple_row_ids).subspan(size_t(sl.first_token * n_heads), size_t(sl.n_tokens * n_heads));
            const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
            const std::span<const int32_t> prev =
                sl.ple_prev_tokens.empty() ? ple_predecessors(sl.seq, start_tok, scratch.ple_prev) : sl.ple_prev_tokens;
            AM_CHECK(am::ple_hash_tokens(hcfg, tok_span, prev, row_span));
        }
        if (rt->ple_ready != nullptr) {
            AM_CHECK(rt->ple_rows->start_async(scratch.ple_row_ids, ple_raw, rt->ple_ready, rt->ple_wait_seq));
        } else {
            AM_CHECK(rt->ple_rows->gather(scratch.ple_row_ids, ple_raw));
        }
    }

    // Two-chunk prefill: stage each half's metadata into its own staging area. The PLE rows stay one full-chunk
    // buffer (each half's StepBuffers points at its own offset). A position table is prefill-only and the pipeline is
    // disabled for it, so these halves are always text (cell == position).
    const int64_t half = scratch.prefill_split_tokens;
    if (half > 0 && n_seqs == 1 && T == 2 * half && !position_table) {
        const SeqSlice& sl = plan.seqs[0];
        const int64_t split_pt_stride = scratch.max_pages;
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        for (int i = 0; i < 2; ++i) {
            int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool = nullptr, *seq = nullptr, *slot = nullptr,
                    *pt = nullptr;
            layout_meta(scratch.prefill_split[size_t(i)].meta_host, half, 1, split_pt_stride, &tok, &cells, &pos, &pool,
                        &seq, &slot, &pt);
            std::memcpy(tok, plan.tokens.data() + size_t(i) * size_t(half), size_t(half) * sizeof(int32_t));
            std::fill_n(pt, size_t(split_pt_stride), int32_t(0));
            for (int64_t j = 0; j < half; ++j) {
                cells[j] = int32_t(start_tok + int64_t(i) * half + j);
                for (int sec = 0; sec < 4; ++sec) {
                    pos[sec * half + j] = int32_t(sl.start_pos + int64_t(i) * half + j);
                    pool[sec * half + j] = int32_t(sl.start_pos + int64_t(i) * half + j);
                }
                seq[j] = 0;
            }
            slot[0] = sl.state_slot;
            if (!sl.kv_pages.empty())
                std::memcpy(pt, sl.kv_pages.data(), sl.kv_pages.size() * sizeof(int32_t));
        }
    }
    return shape;
}

// Enqueues the copy of the staged metadata; its layout follows from the shape alone.
StepMeta Qwen4::Impl::upload_meta(const StepBuffers& b, const StepShape& shape, cudaStream_t stream) {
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
    meta.mrope = shape.position_table;
    int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool = nullptr, *seq = nullptr, *slot = nullptr,
            *pt = nullptr;
    const size_t bytes =
        layout_meta(b.meta_dev, meta.T, meta.n_seqs, meta.page_table_stride, &tok, &cells, &pos, &pool, &seq, &slot,
                    &pt);
    gpu::copy_async(b.meta_dev, b.meta_host, bytes, stream);
    meta.d_tokens = tok;
    meta.d_cells = cells;
    for (int sec = 0; sec < 4; ++sec) {
        meta.d_pos[sec] = pos + sec * meta.T;
        meta.d_pool_pos[sec] = pool + sec * meta.T;
    }
    meta.d_seq_ids = seq;
    meta.d_slot_ids = slot;
    meta.d_page_table = pt;
    return meta;
}


Qwen4::Qwen4(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen4::Qwen4(Qwen4&&) noexcept = default;
Qwen4& Qwen4::operator=(Qwen4&&) noexcept = default;
Qwen4::~Qwen4() = default;

const ModelSpec& Qwen4::spec() const {
    return impl_->spec;
}

const Qwen4Config& Qwen4::config() const {
    return impl_->config;
}

const Qwen4Weights& Qwen4::weights() const {
    return impl_->weights;
}

int Qwen4::n_layers() const {
    return impl_->config.n_layer;
}

bool Qwen4::has_mtp() const {
    return impl_->weights.has_mtp;
}

std::span<const MoeLayerDesc> Qwen4::moe_layers() const {
    return impl_->weights.moe;
}

size_t Qwen4::dense_bytes() const {
    return impl_->arena->bytes() + (impl_->vision ? impl_->vision->vram_bytes() : 0) + impl_->tap_bytes();
}

bool Qwen4::has_vision() const {
    return impl_->vision.has_value();
}

vision::Model* Qwen4::vision() {
    return impl_->vision ? &*impl_->vision : nullptr;
}

const vision::Model* Qwen4::vision() const {
    return impl_->vision ? &*impl_->vision : nullptr;
}

size_t Qwen4::vision_max_image_tokens() const {
    return impl_->vision ? size_t(vision::kMaxImageTokens) : 0;
}

Result<const float*> Qwen4::encode_image(const vision::Preprocessed& image, cudaStream_t stream, const TpComm* tp) {
    if (!impl_->vision)
        return make_error("encode_image: no vision projector is loaded on this rank");
    return impl_->vision->encode(image, stream, nullptr, tp);
}

Result<const float*> Qwen4::encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                              const TpComm* tp) {
    if (image.image_tokens() <= 0)
        return make_error("encode_image_copy: image has an empty token grid");
    AM_TRY(const float* embeddings, encode_image(image, stream, tp));
    const size_t n = size_t(image.image_tokens()) * size_t(impl_->config.n_embd);
    gpu::copy_async(dst, embeddings, n * sizeof(float), stream);
    // The next encode overwrites the tower's single pinned image/position staging buffer; wait until this step's
    // host-to-device copy has read it.
    gpu::sync_stream(stream);
    return dst;
}

Status Qwen4::enable_dflash_taps(std::span<const int32_t> layers, int window) {
    Impl& m = *impl_;
    if (window <= 0)
        return make_error("Qwen4::enable_dflash_taps: window {} must be positive", window);
    if (layers.empty())
        return make_error("Qwen4::enable_dflash_taps: no tapped layers");
    int32_t prev = -1;
    for (int32_t il : layers) {
        if (il < 0 || il >= m.config.n_layer)
            return make_error("Qwen4::enable_dflash_taps: layer {} is outside [0, {})", il, m.config.n_layer);
        if (il <= prev)
            return make_error("Qwen4::enable_dflash_taps: layers must be strictly increasing ({} after {})", il, prev);
        prev = il;
    }
    if (m.scratch.device || m.scratch.limits.max_tokens != 0)
        return make_error("Qwen4::enable_dflash_taps: call it before reserve()");
    m.tap_layers.assign(layers.begin(), layers.end());
    m.tap_of_layer.assign(size_t(m.config.n_layer), -1);
    for (size_t k = 0; k < m.tap_layers.size(); ++k)
        m.tap_of_layer[size_t(m.tap_layers[k])] = int(k);
    m.tap_window = window;
    m.tap_buf.reset();
    if (m.tp_rank == 0) {
        const uint64_t elems = uint64_t(window) * uint64_t(m.tap_layers.size()) * uint64_t(m.config.n_embd);
        if (elems > SIZE_MAX / sizeof(float))
            return make_error("Qwen4::enable_dflash_taps: {} x {} x {} floats overflow", window, m.tap_layers.size(),
                              m.config.n_embd);
        AM_TRY(gpu::DeviceBuffer tap, gpu::DeviceBuffer::create(m.device, size_t(elems) * sizeof(float)));
        m.tap_buf.emplace(std::move(tap));
        log_info("dflash taps: {} layers x {} rows x {}, {:.1f} MiB on rank 0", m.tap_layers.size(), window,
                 m.config.n_embd, double(m.tap_bytes()) / (1024.0 * 1024.0));
    }
    return {};
}

const float* Qwen4::dflash_taps() const {
    return impl_->tap_buf ? static_cast<const float*>(impl_->tap_buf->data()) : nullptr;
}

size_t Qwen4::dflash_bytes() const {
    return impl_->tap_bytes();
}

void Qwen4::embed_tokens(const int32_t* ids_dev, float* out, int n_tokens, cudaStream_t stream) const {
    if (ids_dev == nullptr || out == nullptr || n_tokens <= 0)
        return;
    gpu::set_device(impl_->device);
    const Qwen4Config& c = impl_->config;
    const DenseWeight& e = impl_->weights.global.token_embd;
    const uint64_t row_b = row_bytes(*quant_info(e.tensor->type), c.n_embd);
    kernels::get_rows(e.tensor->type, e.data, row_b, c.n_embd, ids_dev, n_tokens, out, stream);
}

Result<const float*> Qwen4::project_logits(const float* h, int n_tokens, const ModelRuntime& rt,
                                           cudaStream_t stream) {
    Impl& m = *impl_;
    gpu::set_device(m.device);
    if (n_tokens <= 0)
        return make_error("Qwen4::project_logits: {} rows", n_tokens);
    if (m.scratch.limits.max_tokens == 0)
        return make_error("Qwen4::project_logits: reserve() was not called");
    if (n_tokens > m.scratch.limits.max_logit_rows)
        return make_error("Qwen4::project_logits: {} rows exceed the {} reserved logit rows", n_tokens,
                          m.scratch.limits.max_logit_rows);
    const Qwen4Config& c = m.config;
    const DenseWeight& out = m.weights.global.output;
    const kernels::Workspace ws{m.scratch.b.ws, m.scratch.b.ws_bytes};

    if (m.tp_size == 1) {
        if (m.scratch.b.logits == nullptr)
            return make_error("Qwen4::project_logits: no full logits buffer was reserved");
        kernels::matmul(out.view(), h, m.scratch.b.logits, n_tokens, ws, stream);
        return static_cast<const float*>(m.scratch.b.logits);
    }

    if (rt.tp == nullptr)
        return make_error("Qwen4::project_logits: TP=2 needs rt.tp");
    if (m.scratch.b.local_logits == nullptr)
        return make_error("Qwen4::project_logits: no local logits buffer was reserved");
    if (m.tp_rank == 0 && (m.scratch.b.logits == nullptr || rt.tp->rank0_logits() == nullptr ||
                           static_cast<float*>(m.scratch.b.logits) != rt.tp->rank0_logits()))
        return make_error("Qwen4::project_logits: TpComm does not write rank 0's logits buffer");
    AM_TRY(const void* shared_h, rt.tp->broadcast(m.tp_rank, m.tp_rank == 0 ? h : nullptr,
                                                  size_t(n_tokens) * size_t(c.n_embd) * sizeof(float), stream));
    const auto* local_h = static_cast<const float*>(shared_h);
    kernels::matmul(out.view(), local_h, m.scratch.b.local_logits, n_tokens, ws, stream);
    rt.tp->gather_logits_f32(m.tp_rank, m.scratch.b.local_logits, n_tokens, m.local_vocab, m.vocab_offset, c.n_vocab,
                             stream);
    // The gather leaves rank 1's slice in rank 0's buffer behind a stream-side wait; rank 0 cannot host-sync here
    // because rank 1's call is enqueued next by the same host thread. The caller syncs after driving both ranks.
    return m.tp_rank == 0 ? static_cast<const float*>(m.scratch.b.logits)
                          : static_cast<const float*>(m.scratch.b.local_logits);
}

float* Qwen4::logits_ptr() const {
    return impl_->scratch.b.logits;
}

void* Qwen4::ple_raw_ptr() const {
    return impl_->scratch.b.ple_raw;
}

const TensorInfo* Qwen4::ple_table_tensor() const {
    return impl_->weights.global.ple_table;
}

int64_t Qwen4::ple_n_heads() const {
    return impl_->config.ple_n_heads();
}

bool Qwen4::has_ple() const {
    return std::ranges::any_of(impl_->config.layers, &LayerConfig::ple);
}

Status Qwen4::ple_hash_tokens(const SequenceView& seq, int64_t first_cell, int n, std::span<int64_t> row_ids) const {
    const Qwen4Config& c = impl_->config;
    const PleHashConfig hcfg{
        .ngram_size = c.ple_ngram,
        .heads_per_ngram = c.ple_heads_per_ngram,
        .eos_token_id = c.ple_eos_token,
        .multipliers = c.ple_multipliers,
        .head_vocab_sizes = c.ple_head_vocab,
        .head_offsets = c.ple_head_offsets,
    };
    if (first_cell < 0 || n < 0 || first_cell + n > int64_t(seq.tokens.size()))
        return make_error("Qwen4::ple_hash_tokens: cells [{}, {}) are outside the {}-cell history", first_cell,
                          first_cell + n, seq.tokens.size());
    std::vector<int32_t> prev(size_t(std::max(0, c.ple_ngram - 1)));
    return am::ple_hash_tokens(hcfg, seq.tokens.subspan(size_t(first_cell), size_t(n)),
                               ple_predecessors(&seq, first_cell, prev), row_ids);
}

const float* Qwen4::residual_ptr() const {
    return impl_->last_residual_dev;
}

const float* Qwen4::decode_residual_ptr() const {
    return impl_->scratch.b.residual;
}

uint64_t Qwen4::pipelined_steps_for_test() const {
    return impl_->scratch.pipelined_steps;
}


Result<const float*> Qwen4::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                    const char* dump_dir) {
    AM_TRY(const StepShape shape, prepare(plan, rt));
    auto logits = enqueue(shape, rt, stream, dump_dir);
    fence_staging(stream); // even after a failed enqueue: what it did enqueue may read the staging
    return logits;
}

Result<StepShape> Qwen4::prepare(const StepPlan& plan, const ModelRuntime& rt) {
    return impl_->stage(plan, &rt, /*need_logits=*/true);
}

Result<const float*> Qwen4::enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                    const char* dump_dir) {
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, /*need_logits=*/true));
    const bool need_moe = !impl_->weights.moe.empty();
    if ((need_moe && rt.moe == nullptr) || rt.kv == nullptr || rt.states == nullptr)
        return make_error("Qwen4::forward: ModelRuntime requires non-null kv, states, and (for MoE) moe");
    gpu::set_device(impl_->device);
    if (s_ptr == nullptr) {
        // The full two-half pipeline shape: only the two-stream path can serve it.
        if (rt.stream_b == nullptr || rt.tp == nullptr || rt.tp_b == nullptr)
            return make_error("Qwen4::forward: the two-half prefill shape needs a second stream and TP=2 communicator");
        if (dump_dir != nullptr)
            return make_error("Qwen4::forward: activation dumps run the unpipelined schedule");
        return impl_->enqueue_pipelined(shape, rt, stream);
    }
    const StepBuffers& s = *s_ptr;
    const StepMeta meta = impl_->upload_meta(s, shape, stream);

    std::optional<ActivationDumper> dumper;
    if (dump_dir != nullptr) {
        int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool = nullptr, *seq = nullptr, *slot = nullptr,
                *pt = nullptr;
        layout_meta(s.meta_host, meta.T, meta.n_seqs, meta.page_table_stride, &tok, &cells, &pos, &pool, &seq, &slot,
                    &pt);
        AM_TRY(ActivationDumper d, ActivationDumper::open(dump_dir, meta.T, std::span(tok, size_t(meta.T))));
        dumper.emplace(std::move(d));
    }
    ActivationDumper* dump_ptr = dumper ? &*dumper : nullptr;

    const Qwen4Config& c = impl_->config;
    const Qwen4Weights& w = impl_->weights;

    // 1. Token embeddings -> HC init
    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, meta.d_tokens,
                      meta.T, s.x, stream);
    if (!impl_->scratch.image_copies.empty()) {
        // Image tokens take the tower's embeddings instead of the token-embedding table rows, which were just
        // gathered for every cell (the image_pad ids only feed PLE hashing). Each copy stays on the device.
        if (dump_ptr != nullptr)
            dump_ptr->write_f32("model.input_embed_tokens", s.x, {c.n_embd, meta.T, 1, 1}, stream);
        for (const auto& copy : impl_->scratch.image_copies) {
            if (copy.dst_row < 0 || copy.dst_row + copy.n_rows > meta.T || copy.src_row < 0)
                return make_error("Qwen4::forward: image copy rows [{}, {}) -> [{}, {}) outside the step", copy.src_row,
                                  copy.src_row + copy.n_rows, copy.dst_row, copy.dst_row + copy.n_rows);
            gpu::copy_async(s.x + copy.dst_row * c.n_embd, copy.embeddings + copy.src_row * c.n_embd,
                            size_t(copy.n_rows * c.n_embd) * sizeof(float), stream);
        }
    }
    if (dump_ptr != nullptr)
        dump_ptr->write_f32("model.input_embed", s.x, {c.n_embd, meta.T, 1, 1}, stream);

    kernels::hc_init(s.x, s.residual, c.n_embd, c.hc_count, meta.T, stream);
    if (dump_ptr != nullptr)
        dump_ptr->write_f32("hc_init", s.residual, {c.n_embd, c.hc_count, meta.T, 1}, stream);

    // 2. Trunk layers 0 .. n_layer - 1 (start N+1 MoE layer prefetch for streamed prefills before layer 0)
    if (rt.moe != nullptr) {
        rt.moe->begin_prefill(meta.T, stream);
        rt.moe->begin_decode_forward(stream);
    }
    const int64_t tap_keep = impl_->tap_buf ? std::min<int64_t>(meta.T, impl_->tap_window) : 0;
    bool have_pre_norm = false;
    int gdn_idx = 0;
    int qsa_idx = 0;
    int ple_idx = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerConfig& lc = c.layers[size_t(il)];
        const int tap =
            impl_->tap_buf && il < int(impl_->tap_of_layer.size()) ? impl_->tap_of_layer[size_t(il)] : -1;
        // run_layer captures the tap from its attention input (after this block's PLE and HC mix). A step longer than
        // the window keeps only its tail; the dump carries those rows.
        if (tap >= 0)
            impl_->pending_tap = {tap, tap_keep, 0};
        if (lc.ple) {
            impl_->run_ple(s, il, ple_idx, rt, meta, s.residual, stream, dump_ptr);
            ++ple_idx;
            have_pre_norm = false;
        }

        const float* next_gamma = nullptr;
        if (il + 1 < c.n_layer) {
            if (!c.layers[size_t(il + 1)].ple)
                next_gamma = w.layers[size_t(il + 1)].hc_attn.norm.f32();
        } else {
            next_gamma = w.global.output_hc_norm.f32();
        }

        impl_->run_layer(s, il, lc, w.layers[size_t(il)], gdn_idx, qsa_idx, rt, meta, s.residual, have_pre_norm,
                         next_gamma, stream, dump_ptr, nullptr, nullptr);
        if (tap >= 0 && dump_ptr != nullptr)
            AM_CHECK(dump_ptr->write_f32_strided(
                std::format("layer_inp-{}", il),
                static_cast<const float*>(impl_->tap_buf->data()) + int64_t(tap) * c.n_embd,
                int64_t(impl_->tap_dim()), {c.n_embd, tap_keep, 1, 1}, stream));
        have_pre_norm = next_gamma != nullptr;
        if (lc.mixer == MixerKind::Gdn)
            ++gdn_idx;
        else
            ++qsa_idx;
    }
    if (rt.moe != nullptr) {
        rt.moe->end_decode_forward(stream);
        rt.moe->end_prefill(stream);
    }
    impl_->last_residual_dev = s.residual;

    // 3. Final HC mix + LM head
    return impl_->run_head(s, meta, s.residual, have_pre_norm, w.global.output_hc_norm, w.global.output_hc_down,
                           w.global.output_hc_up, &rt, stream, dump_ptr);
}

void Qwen4::fence_staging(cudaStream_t stream) {
    StepScratch& s = impl_->scratch;
    if (!s.host_staging_done) // never reserved, so nothing was staged
        return;
    s.host_staging_done->record(stream);
    s.host_staging_pending = true;
}

Result<const float*> Qwen4::mtp_forward(const StepPlan& plan, const float* h_dev, const ModelRuntime& rt,
                                        cudaStream_t stream, bool need_logits, float* h_out_dev) {
    if (!impl_->weights.has_mtp)
        return make_error("Qwen4::mtp_forward: model was not loaded with MTP weights");
    if (h_dev == nullptr)
        return make_error("Qwen4::mtp_forward: h_dev is null");
    if ((!impl_->weights.moe.empty() && rt.moe == nullptr) || rt.kv == nullptr || rt.states == nullptr)
        return make_error("Qwen4::mtp_forward: ModelRuntime requires non-null kv, states, and (for MoE) moe");

    AM_TRY(const StepShape shape, impl_->stage(plan, &rt, need_logits, /*skip_ple=*/true));
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, need_logits));
    if (s_ptr == nullptr)
        return make_error("Qwen4::mtp_forward: the two-half pipeline shape is not an MTP draft step");
    gpu::set_device(impl_->device);
    const StepBuffers& s = *s_ptr;
    const StepMeta meta = impl_->upload_meta(s, shape, stream);

    const Qwen4Config& c = impl_->config;
    const Qwen4Weights& w = impl_->weights;
    const MtpWeights& mtp = w.mtp;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const kernels::Workspace ws{s.ws, s.ws_bytes};

    // 1. Token embedding -> enorm; trunk/prev-draft residual -> hnorm; concat [e_norm ; h_norm] -> eh_proj
    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, meta.d_tokens, T,
                      s.x, stream);
    kernels::rms_norm(s.x, mtp.enorm.f32(), s.blk_out, T, c.n_embd, 1, c.rms_eps, stream);
    kernels::rms_norm(h_dev, mtp.hnorm.f32(), s.xn, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::mtp_concat_eh(s.blk_out, s.xn, s.mtp_eh, c.n_embd, hc, T, stream);
    kernels::matmul(mtp.eh_proj.view(), s.mtp_eh, s.residual, T * hc, ws, stream);

    // 2. Single MTP QSA + MoE layer (blk.<n_layer>, QSA slab index = n_trunk_qsa)
    int n_trunk_qsa = 0;
    for (const LayerConfig& lc : c.layers)
        n_trunk_qsa += lc.mixer == MixerKind::Qsa ? 1 : 0;
    const LayerConfig mtp_lc = mtp_layer_config(c.n_expert > 0 ? FfnKind::Moe : FfnKind::Dense);
    const float* next_gamma = need_logits ? mtp.hc_head_norm.f32() : nullptr;
    impl_->run_layer(s, c.n_layer, mtp_lc, mtp.layer, /*gdn_idx=*/0, n_trunk_qsa, rt, meta, s.residual,
                     /*have_pre_norm=*/false, next_gamma, stream, nullptr, nullptr, nullptr);

    if (h_out_dev != nullptr && h_out_dev != s.residual) {
        gpu::copy_async(h_out_dev, s.residual, size_t(T) * size_t(hc) * size_t(c.n_embd) * sizeof(float), stream);
    }

    const float* logits = nullptr;
    if (need_logits) {
        logits = impl_->run_head(s, meta, s.residual, /*have_pre_norm=*/true, mtp.hc_head_norm, mtp.hc_head_down,
                                 mtp.hc_head_up, &rt, stream, nullptr);
    }
    fence_staging(stream);
    return logits;
}

Status Qwen4::forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                     cudaStream_t stream, int32_t* router_ids_out, float* router_weights_out) {
    const Qwen4Config& c = impl_->config;
    if (layer < 0 || layer >= c.n_layer)
        return make_error("Qwen4::forward_layer_for_test: layer {} out of range [0, {})", layer, c.n_layer);
    if (residual_dev == nullptr)
        return make_error("Qwen4::forward_layer_for_test: residual_dev is null");

    AM_TRY(const StepShape shape, impl_->stage(plan, &rt, /*need_logits=*/false));
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, /*need_logits=*/false));
    if (s_ptr == nullptr)
        return make_error("Qwen4::forward_layer_for_test: the two-half pipeline shape is not a single-layer step");
    gpu::set_device(impl_->device);
    const StepMeta meta = impl_->upload_meta(*s_ptr, shape, stream);

    int gdn_idx = 0;
    int qsa_idx = 0;
    int ple_idx = 0;
    for (int i = 0; i < layer; ++i) {
        if (c.layers[size_t(i)].mixer == MixerKind::Gdn)
            ++gdn_idx;
        else
            ++qsa_idx;
        if (c.layers[size_t(i)].ple)
            ++ple_idx;
    }

    if (c.layers[size_t(layer)].ple)
        impl_->run_ple(*s_ptr, layer, ple_idx, rt, meta, residual_dev, stream, nullptr);

    impl_->run_layer(*s_ptr, layer, c.layers[size_t(layer)], impl_->weights.layers[size_t(layer)], gdn_idx, qsa_idx, rt,
                     meta, residual_dev, /*have_pre_norm=*/false, /*next_norm_gamma=*/nullptr, stream, nullptr,
                     router_ids_out, router_weights_out);
    fence_staging(stream);
    return {};
}

Result<const float*> Qwen4::forward_head_for_test(const StepPlan& plan, const float* residual_dev,
                                                  cudaStream_t stream) {
    if (residual_dev == nullptr)
        return make_error("Qwen4::forward_head_for_test: residual_dev is null");
    AM_TRY(const StepShape shape, impl_->stage(plan, nullptr, /*need_logits=*/true));
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, /*need_logits=*/true));
    if (s_ptr == nullptr)
        return make_error("Qwen4::forward_head_for_test: the two-half pipeline shape is not a single-head step");
    gpu::set_device(impl_->device);
    const StepMeta meta = impl_->upload_meta(*s_ptr, shape, stream);
    const GlobalWeights& gw = impl_->weights.global;
    const float* logits =
        impl_->run_head(*s_ptr, meta, residual_dev, /*have_pre_norm=*/false, gw.output_hc_norm, gw.output_hc_down,
                        gw.output_hc_up, nullptr, stream, nullptr);
    fence_staging(stream);
    return logits;
}


} // namespace am
