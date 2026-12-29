#include "model/qwen4/qwen4_internal.h"

namespace am {

using namespace qwen4_detail;

namespace {

// Qwen4 has one KV page table (ModelSpec::kv): every QSA layer and the MTP head's.
std::span<const int32_t> page_table(const SeqSlice& sl) {
    return sl.kv_pages.empty() ? std::span<const int32_t>{} : sl.kv_pages[0];
}

} // namespace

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
            if (sl.positions.size() != size_t(4 * n_seq_tokens))
                return make_error("Qwen4::forward: seq {} positions need 4 values per token", s_idx);
            position_table = true;
            for (int32_t v : sl.positions)
                max_position = std::max(max_position, int64_t(v) + 1);
        } else {
            max_position = std::max(max_position, sl.start_pos + sl.n_tokens);
        }
        if (!sl.images.empty()) {
            if (sl.positions.empty())
                return make_error("Qwen4::forward: seq {} has image embeddings without a position table", s_idx);
            const int64_t image_start = start_tok;
            const int64_t image_end = image_start + sl.n_tokens;
            for (size_t k = 0; k < sl.images.size(); ++k) {
                const ImageSlice& image = sl.images[k];
                if (image.cells.empty() || image.embeddings[size_t(tp_rank)] == nullptr)
                    return make_error("Qwen4::forward: seq {} image {} has {} cells on rank {} (null embeddings)", s_idx,
                                      k, image.cells.size(), tp_rank);
                if (k > 0 && image.cells.front() <= sl.images[k - 1].cells.back())
                    return make_error("Qwen4::forward: seq {} images {} and {} overlap", s_idx, k - 1, k);
                // Validate the cells are prompt cell indices in strictly increasing order, then coalesce consecutive
                // cells inside this step into one copy: a contiguous image stays one copy, a row-break image one
                // copy per row.
                int64_t run_src = 0;
                int64_t run_dst = 0;
                int64_t run_rows = 0;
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
                        return make_error("Qwen4::forward: seq {} image {} cells must be non-negative and strictly "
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
        page_table_stride = std::max(page_table_stride, int64_t(page_table(sl).size()));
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
        if ((need_moe && rt->moe == nullptr) || rt->kv.size() != 1 || rt->states == nullptr)
            return make_error("Qwen4::forward: ModelRuntime requires one KV pool, states, and (for MoE) moe");
        if (need_moe && T > rt->moe->max_tokens())
            return make_error("Qwen4::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", T,
                              rt->moe->max_tokens());

        const KvGeometry& kvg = rt->kv[0].geometry();
        if (kvg.page_tokens != lim.page_tokens)
            return make_error("Qwen4::forward: KvPool pages hold {} tokens, but reserve() was given {}",
                              kvg.page_tokens, lim.page_tokens);
        const KvGeometry want_kv = c.kv_geometry(kvg.page_tokens, weights.has_mtp);
        if (kvg.groups != want_kv.groups || kvg.block_tokens != want_kv.block_tokens)
            return make_error("Qwen4::forward: KvPool geometry does not match Qwen4Config");

        if (rt->states->layout() != c.state_layout())
            return make_error("Qwen4::forward: StateSlots layout does not match Qwen4Config");

        if (has_ple && ple_owner() == nullptr)
            return make_error("Qwen4::forward: TP rank {} has PLE layers but no PLE rows (read_step_inputs_from)",
                              tp_rank);

        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            if (sl.state_slot < 0 || sl.state_slot >= rt->states->n_slots())
                return make_error("Qwen4::forward: seq {} state_slot {} out of range [0, {})", s_idx, sl.state_slot,
                                  rt->states->n_slots());
            const int64_t end_tok = (sl.start_tok < 0 ? sl.start_pos : sl.start_tok) + sl.n_tokens;
            const int64_t need_pages = (end_tok + kvg.page_tokens - 1) / kvg.page_tokens;
            const std::span<const int32_t> pages = page_table(sl);
            if (sl.kv_pages.size() > 1)
                return make_error("Qwen4::forward: seq {} has {} KV page tables, Qwen4 has one", s_idx,
                                  sl.kv_pages.size());
            if (int64_t(pages.size()) < need_pages)
                return make_error("Qwen4::forward: seq {} has {} KV pages, need {} for end cell {}", s_idx,
                                  pages.size(), need_pages, end_tok);
            for (int64_t p = 0; p < need_pages; ++p) {
                if (pages[size_t(p)] < 0 || pages[size_t(p)] >= rt->kv[0].n_pages())
                    return make_error("Qwen4::forward: seq {} kv_pages[0][{}] = {} out of range [0, {})", s_idx, p,
                                      pages[size_t(p)], rt->kv[0].n_pages());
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
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            h_cells[t] = int32_t(start_tok + j);
            h_seq[t] = int32_t(s_idx);
            if (!sl.positions.empty()) {
                // A table also stages, per token, the position of its indexer block's first cell, which
                // qsa_pool_keys rotates the completed block with. Without history: the token's own position.
                const std::span<const int32_t> p4 = sl.positions.subspan(size_t(4 * j), 4);
                const std::array<int32_t, 4> b4 = sl.seq != nullptr
                                                      ? block_first_pos4(*sl.seq, start_tok + j, compress_ratio)
                                                      : std::array<int32_t, 4>{p4[0], p4[1], p4[2], p4[3]};
                for (int sec = 0; sec < 4; ++sec) {
                    h_pos[sec * T + t] = p4[size_t(sec)];
                    h_pool[sec * T + t] = b4[size_t(sec)];
                }
            } else {
                for (int sec = 0; sec < 4; ++sec) {
                    h_pos[sec * T + t] = int32_t(sl.start_pos + j);
                    h_pool[sec * T + t] = int32_t(sl.start_pos + j);
                }
            }
        }
        if (const std::span<const int32_t> pages = page_table(sl); !pages.empty())
            std::memcpy(h_pt + s_idx * pt_stride, pages.data(), pages.size() * sizeof(int32_t));
    }

    // The PLE rows of every token: rank 0 consumes the read-ahead that matches this step, or reads them from disk into
    // the pinned staging; another rank reads rank 0's buffers and reports rank 0's choice.
    if (rt != nullptr && has_ple) {
        if (ple_io) {
            // The engine awaits every read before the step; a direct caller may not have.
            if (Status st = ple_io->await(kPleDrainTimeout); !st)
                log_warn("Qwen4: PLE read failed, the step reads its own rows: {}", st.error().message);
            shape.staging_set = ple_io->take_ahead(plan);
            if (shape.staging_set == 0)
                AM_CHECK(ple_io->read(plan, ple_raw, rt->step_seq));
        } else {
            shape.staging_set = ple_peer->ple_io->current_set();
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
            if (const std::span<const int32_t> pages = page_table(sl); !pages.empty())
                std::memcpy(pt, pages.data(), pages.size() * sizeof(int32_t));
        }
    }
    return shape;
}

Status Qwen4::Impl::check_staging_set(const StepShape& shape) const {
    if (shape.staging_set == 0)
        return {};
    const Impl* owner = ple_owner();
    if (owner == nullptr || owner->ple_io->ahead_rows(shape.staging_set) == nullptr)
        return make_error("Qwen4::enqueue: staging set {} holds no PLE rows", shape.staging_set);
    return {};
}

// Enqueues the copy of the staged metadata; its layout follows from the shape alone. The PLE source is resolved here,
// at enqueue or capture time, because reserve_elastic() moves the staging.
StepMeta Qwen4::Impl::upload_meta(const StepBuffers& b, const StepShape& shape, uint64_t step_seq,
                                  cudaStream_t stream) {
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
    meta.ple_src = b.ple_raw;
    if (const Impl* owner = ple_owner(); owner != nullptr && b.ple_raw != nullptr) {
        // b's rows start at this offset into its rank's staging: 0, or one pipeline half.
        const size_t offset = size_t(static_cast<const std::byte*>(b.ple_raw) -
                                     static_cast<const std::byte*>(scratch.b.ple_raw));
        const void* base = shape.staging_set == 0 ? owner->scratch.b.ple_raw
                                                  : owner->ple_io->ahead_rows(shape.staging_set);
        meta.ple_src = static_cast<const std::byte*>(base) + offset;
        if (step_seq > 0 && shape.staging_set == 0) {
            meta.ple_wait = &owner->ple_io->doorbell();
            meta.ple_wait_seq = step_seq;
        }
    }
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
    return impl_->arena->total_bytes() + (impl_->vision ? impl_->vision->vram_bytes() : 0) + impl_->tap_bytes();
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
    kernels::get_rows(e.tensor->type, e.data, row_b, c.n_embd, ids_dev, n_tokens, out, stream, e.scale);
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

Status Qwen4::read_step_inputs_from(const Qwen4& rank0) {
    Impl& m = *impl_;
    const Impl& peer = *rank0.impl_;
    if (m.tp_rank == 0 || peer.tp_rank != 0)
        return make_error("Qwen4::read_step_inputs_from: TP rank {} cannot read rank {}'s inputs", m.tp_rank,
                          peer.tp_rank);
    if (!std::ranges::any_of(m.config.layers, &LayerConfig::ple))
        return {};
    if (!peer.ple_io)
        return make_error("Qwen4::read_step_inputs_from: rank 0 has no PLE rows");
    // This rank's first PLE layer waits on rank 0's doorbell.
    AM_CHECK(gpu::probe_memops(m.device));
    m.ple_peer = &peer;
    return {};
}

Status Qwen4::await_io(std::chrono::milliseconds timeout) {
    return impl_->ple_io ? impl_->ple_io->await(timeout) : Status{};
}

void Qwen4::prefetch(const StepLookahead& next) {
    const StepScratch& s = impl_->scratch;
    if (impl_->ple_io)
        impl_->ple_io->prefetch(next, std::max(s.limits.max_tokens, s.prefill_max_limits.max_tokens));
}

uint64_t Qwen4::lookahead_hits() const {
    return impl_->ple_io ? impl_->ple_io->hits() : 0;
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
    AM_CHECK(impl_->check_staging_set(shape));
    const bool need_moe = !impl_->weights.moe.empty();
    if ((need_moe && rt.moe == nullptr) || rt.kv.size() != 1 || rt.states == nullptr)
        return make_error("Qwen4::forward: ModelRuntime requires one KV pool, states, and (for MoE) moe");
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
    const StepMeta meta = impl_->upload_meta(s, shape, rt.step_seq, stream);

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
                      meta.T, s.x, stream, w.global.token_embd.scale);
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

int64_t Qwen4::reserved_max_context() const {
    return impl_->scratch.limits.max_context;
}

Result<StepShape> Qwen4::prepare_mtp(const StepPlan& plan, const ModelRuntime& rt, bool need_logits) {
    if (!impl_->weights.has_mtp)
        return make_error("Qwen4::prepare_mtp: model was not loaded with MTP weights");
    if ((!impl_->weights.moe.empty() && rt.moe == nullptr) || rt.kv.size() != 1 || rt.states == nullptr)
        return make_error("Qwen4::prepare_mtp: ModelRuntime requires one KV pool, states, and (for MoE) moe");
    return impl_->stage(plan, &rt, need_logits, /*skip_ple=*/true);
}

Result<const float*> Qwen4::enqueue_mtp(const StepShape& shape, const float* h_dev, const ModelRuntime& rt,
                                        cudaStream_t stream, bool need_logits, float* h_out_dev) {
    if (!impl_->weights.has_mtp)
        return make_error("Qwen4::enqueue_mtp: model was not loaded with MTP weights");
    if (h_dev == nullptr)
        return make_error("Qwen4::enqueue_mtp: h_dev is null");
    if ((!impl_->weights.moe.empty() && rt.moe == nullptr) || rt.kv.size() != 1 || rt.states == nullptr)
        return make_error("Qwen4::enqueue_mtp: ModelRuntime requires one KV pool, states, and (for MoE) moe");

    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, need_logits));
    if (s_ptr == nullptr)
        return make_error("Qwen4::enqueue_mtp: the two-half pipeline shape is not an MTP draft step");
    gpu::set_device(impl_->device);
    const StepBuffers& s = *s_ptr;
    const StepMeta meta = impl_->upload_meta(s, shape, /*step_seq=*/0, stream);

    const Qwen4Config& c = impl_->config;
    const Qwen4Weights& w = impl_->weights;
    const MtpWeights& mtp = w.mtp;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const kernels::Workspace ws{s.ws, s.ws_bytes};

    // 1. Token embedding -> enorm; trunk/prev-draft residual -> hnorm; concat [e_norm ; h_norm] -> eh_proj
    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, meta.d_tokens, T,
                      s.x, stream, w.global.token_embd.scale);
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
    return logits;
}

Result<const float*> Qwen4::mtp_forward(const StepPlan& plan, const float* h_dev, const ModelRuntime& rt,
                                        cudaStream_t stream, bool need_logits, float* h_out_dev) {
    AM_TRY(const StepShape shape, prepare_mtp(plan, rt, need_logits));
    auto logits = enqueue_mtp(shape, h_dev, rt, stream, need_logits, h_out_dev);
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
    const StepMeta meta = impl_->upload_meta(*s_ptr, shape, rt.step_seq, stream);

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
    const StepMeta meta = impl_->upload_meta(*s_ptr, shape, /*step_seq=*/0, stream);
    const GlobalWeights& gw = impl_->weights.global;
    const float* logits =
        impl_->run_head(*s_ptr, meta, residual_dev, /*have_pre_norm=*/false, gw.output_hc_norm, gw.output_hc_down,
                        gw.output_hc_up, nullptr, stream, nullptr);
    fence_staging(stream);
    return logits;
}


} // namespace am
