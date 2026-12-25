#include "model/hy_v4_flash/hy_v4_flash_internal.h"

namespace am {

using namespace hy_v4_flash_detail;

namespace {

std::array<int32_t, 4> block_first_pos4(const SequenceView& seq, int64_t cell, int kpool) {
    return seq.pos4((cell / kpool) * kpool);
}

Result<std::optional<ActivationDumper>> open_dumper(const char* dump_dir, const StepBuffers& b, const StepMeta& meta,
                                                    size_t n_tables) {
    if (dump_dir == nullptr)
        return std::optional<ActivationDumper>{};
    MetaLayout ml;
    layout_meta(b.meta_host, meta.T, meta.n_seqs, meta.page_table_stride, n_tables, ml);
    AM_TRY(ActivationDumper d, ActivationDumper::open(dump_dir, meta.T, std::span(ml.tokens, size_t(meta.T))));
    return std::optional<ActivationDumper>(std::move(d));
}

} // namespace

Status HyV4Flash::Impl::check_runtime(const ModelRuntime& rt) const {
    const bool need_moe = !weights.moe.empty();
    if ((need_moe && rt.moe == nullptr) || rt.kv.size() != spec.kv.size())
        return make_error("HyV4Flash::forward: ModelRuntime needs {} KV pools (one per page table) and (for MoE) moe",
                          spec.kv.size());
    if (tp_size > 1 && (rt.tp == nullptr || rt.tp->world_size() != tp_size))
        return make_error("HyV4Flash::forward: TP={} needs ModelRuntime::tp with world_size {}", tp_size, tp_size);
    if (tp_size == 1 && rt.tp != nullptr)
        return make_error("HyV4Flash::forward: TP=1 model received a TpComm");
    for (size_t t = 0; t < spec.kv.size(); ++t) {
        if (rt.kv[t].geometry() != spec.kv[t])
            return make_error("HyV4Flash::forward: KvPool {} geometry does not match HyV4FlashConfig", t);
    }
    return {};
}

Status HyV4Flash::Impl::check_staging_set(const StepShape& shape) const {
    if (shape.staging_set == 0)
        return {};
    const Impl* owner = engram_owner();
    if (owner == nullptr || owner->engram_io->ahead_rows(shape.staging_set) == nullptr ||
        owner->engram_io->ahead_valid(shape.staging_set) == nullptr)
        return make_error("HyV4Flash::enqueue: staging set {} holds no Engram rows", shape.staging_set);
    return {};
}

Result<StepShape> HyV4Flash::Impl::stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits,
                                         bool skip_engram) {
    const HyV4FlashConfig& c = config;
    if (scratch.limits.max_tokens == 0)
        return make_error("HyV4Flash::forward: reserve() was not called");
    if (plan.tokens.empty() || plan.seqs.empty())
        return make_error("HyV4Flash::forward: a step needs tokens and sequences");
    scratch.image_copies.clear();

    const int64_t T = int64_t(plan.tokens.size());
    const int64_t n_seqs = int64_t(plan.seqs.size());
    const int64_t n_seq_tokens = plan.seqs[0].n_tokens;
    if (n_seq_tokens <= 0)
        return make_error("HyV4Flash::forward: seq 0 has non-positive n_tokens ({})", n_seq_tokens);
    if (n_seqs * n_seq_tokens != T)
        return make_error("HyV4Flash::forward: sum of seq n_tokens ({}) != plan.tokens.size() ({})",
                          n_seqs * n_seq_tokens, T);
    for (int64_t t = 0; t < T; ++t)
        if (plan.tokens[size_t(t)] < 0 || plan.tokens[size_t(t)] >= c.n_vocab)
            return make_error("HyV4Flash::forward: token[{}] = {} out of vocab range [0, {})", t,
                              plan.tokens[size_t(t)], c.n_vocab);

    const size_t n_tables = spec.kv.size();
    int64_t max_context = 0;
    int64_t max_position = 0;
    bool position_table = false;
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.n_tokens != n_seq_tokens)
            return make_error("HyV4Flash::forward: ragged multi-sequence step (seq {} has {} tokens, seq 0 has {})",
                              s_idx, sl.n_tokens, n_seq_tokens);
        if (sl.first_token != s_idx * n_seq_tokens)
            return make_error("HyV4Flash::forward: seq {} first_token {} != expected {}", s_idx, sl.first_token,
                              s_idx * n_seq_tokens);
        if (sl.snapshot_slot >= 0 || sl.snapshot_tok >= 0)
            return make_error("HyV4Flash::forward: seq {} asks for a state snapshot, but Hy4.1-flash has no recurrent "
                              "state",
                              s_idx);
        if (sl.start_pos < 0)
            return make_error("HyV4Flash::forward: seq {} has negative start_pos {}", s_idx, sl.start_pos);
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        if (start_tok < 0)
            return make_error("HyV4Flash::forward: seq {} has negative start_tok {}", s_idx, start_tok);
        if (!sl.positions.empty()) {
            if (sl.positions.size() != size_t(4 * n_seq_tokens))
                return make_error("HyV4Flash::forward: seq {} positions need 4 values per token", s_idx);
            position_table = true;
            for (int32_t v : sl.positions)
                max_position = std::max(max_position, int64_t(v) + 1);
        } else {
            max_position = std::max(max_position, sl.start_pos + sl.n_tokens);
        }
        if (!sl.images.empty()) {
            if (sl.positions.empty())
                return make_error("HyV4Flash::forward: seq {} has image embeddings without a position table", s_idx);
            const int64_t image_start = start_tok;
            const int64_t image_end = image_start + sl.n_tokens;
            for (size_t k = 0; k < sl.images.size(); ++k) {
                const ImageSlice& image = sl.images[k];
                if (image.cells.empty() || image.embeddings[size_t(tp_rank)] == nullptr)
                    return make_error("HyV4Flash::forward: seq {} image {} has {} cells on rank {} (null embeddings)",
                                      s_idx, k, image.cells.size(), tp_rank);
                if (k > 0 && image.cells.front() <= sl.images[k - 1].cells.back())
                    return make_error("HyV4Flash::forward: seq {} images {} and {} overlap", s_idx, k - 1, k);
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
                        return make_error("HyV4Flash::forward: seq {} image {} cells must be non-negative and strictly "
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
        if (rt != nullptr) {
            if (sl.kv_pages.size() != n_tables)
                return make_error("HyV4Flash::forward: seq {} has {} KV page tables, the model has {}", s_idx,
                                  sl.kv_pages.size(), n_tables);
            for (size_t t = 0; t < n_tables; ++t)
                if (int64_t(sl.kv_pages[t].size()) > scratch.max_pages)
                    return make_error(
                        "HyV4Flash::forward: seq {} has {} pages in KV table {}, reserved max_pages is {}", s_idx,
                        sl.kv_pages[t].size(), t, scratch.max_pages);
        }
    }
    if (max_position > int64_t(std::numeric_limits<int32_t>::max()))
        return make_error("HyV4Flash::forward: position bound {} does not fit int32", max_position);

    StepShape shape{.n_seqs = int(n_seqs),
                    .n_seq_tokens = int(n_seq_tokens),
                    .max_context = max_context,
                    .all_logits = plan.all_logits,
                    .position_table = position_table,
                    .max_position = max_position};
    AM_TRY(const StepBuffers* sbuf, select_buffers(shape, need_logits));

    if (rt != nullptr) {
        AM_CHECK(check_runtime(*rt));
        if (!weights.moe.empty() && T > rt->moe->max_tokens())
            return make_error("HyV4Flash::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", T,
                              rt->moe->max_tokens());
        const int page_tokens = scratch.limits.page_tokens;
        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            const int64_t end_tok = (sl.start_tok < 0 ? sl.start_pos : sl.start_tok) + sl.n_tokens;
            const int64_t need = (end_tok + page_tokens - 1) / page_tokens;
            for (size_t t = 0; t < n_tables; ++t) {
                const std::span<const int32_t> pages = sl.kv_pages[t];
                const int window = spec.kv[t].window;
                const int64_t first =
                    window > 0 ? std::max<int64_t>(0, (end_tok - sl.n_tokens - window + 1)) / page_tokens : 0;
                if (int64_t(pages.size()) < need)
                    return make_error("HyV4Flash::forward: seq {} has {} pages in KV table {}, need {} for end cell {}",
                                      s_idx, pages.size(), t, need, end_tok);
                for (int64_t p = first; p < need; ++p)
                    if (pages[size_t(p)] < 0 || pages[size_t(p)] >= rt->kv[t].n_pages())
                        return make_error("HyV4Flash::forward: seq {} kv_pages[{}][{}] = {} out of range [0, {})",
                                          s_idx, t, p, pages[size_t(p)], rt->kv[t].n_pages());
            }
        }
    }

    if (scratch.host_staging_pending) {
        scratch.host_staging_done->sync();
        scratch.host_staging_pending = false;
    }

    MetaLayout ml;
    const int64_t stride = scratch.max_pages;
    layout_meta(sbuf->meta_host, T, n_seqs, stride, n_tables, ml);
    std::memcpy(ml.tokens, plan.tokens.data(), size_t(T) * sizeof(int32_t));
    for (size_t t = 0; t < n_tables; ++t)
        std::fill_n(ml.page_tables[t], size_t(n_seqs * stride), int32_t(0));
    const int kpool = std::max(1, c.indexer_kpool);
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            ml.cells[t] = int32_t(start_tok + j);
            ml.seq_ids[t] = int32_t(s_idx);
            if (!sl.positions.empty()) {
                const std::span<const int32_t> p4 = sl.positions.subspan(size_t(4 * j), 4);
                const std::array<int32_t, 4> b4 = sl.seq != nullptr
                                                      ? block_first_pos4(*sl.seq, start_tok + j, kpool)
                                                      : std::array<int32_t, 4>{p4[0], p4[1], p4[2], p4[3]};
                for (int sec = 0; sec < 3; ++sec) {
                    ml.pos[sec * T + t] = p4[size_t(sec)];
                    ml.pool_pos[sec * T + t] = b4[size_t(sec)];
                }
                // With rope_sections {12, 10, 10, 0}, plane 3 carries t (matching llama.cpp's [t, y, x, t] layout).
                ml.pos[3 * T + t] = c.rope_sections[3] > 0 ? p4[3] : p4[0];
                ml.pool_pos[3 * T + t] = c.rope_sections[3] > 0 ? b4[3] : b4[0];
            } else {
                for (int sec = 0; sec < 4; ++sec) {
                    ml.pos[sec * T + t] = int32_t(sl.start_pos + j);
                    ml.pool_pos[sec * T + t] = int32_t(sl.start_pos + j);
                }
            }
        }
        if (rt != nullptr) {
            for (size_t t = 0; t < n_tables; ++t) {
                const std::span<const int32_t> pages = sl.kv_pages[t];
                for (size_t p = 0; p < pages.size(); ++p)
                    ml.page_tables[t][s_idx * stride + int64_t(p)] = std::max(pages[p], int32_t(0));
            }
        }
    }

    const bool has_engram = !skip_engram && c.n_engram_modules() > 0 && c.engram_n_heads() > 0;
    if (rt != nullptr && has_engram) {
        if (engram_owner() == nullptr)
            return make_error("HyV4Flash::forward: TP rank {} has Engram layers but no Engram rows "
                              "(read_step_inputs_from)",
                              tp_rank);
        if (engram_io) {
            if (Status st = engram_io->await(kEngramDrainTimeout); !st)
                log_warn("HyV4Flash: Engram read failed, the step reads its own rows: {}", st.error().message);
            shape.staging_set = engram_io->take_ahead(plan);
            if (shape.staging_set == 0)
                AM_CHECK(engram_io->read(plan, sbuf->engram_raw, sbuf->engram_valid_host, rt->step_seq));
        } else {
            shape.staging_set = engram_peer->engram_io->current_set();
        }
    }
    return shape;
}

StepMeta HyV4Flash::Impl::upload_meta(const StepBuffers& b, const StepShape& shape, uint64_t step_seq,
                                      cudaStream_t stream) const {
    StepMeta meta;
    meta.n_seqs = shape.n_seqs;
    meta.n_seq_tokens = shape.n_seq_tokens;
    meta.T = meta.n_seqs * meta.n_seq_tokens;
    meta.max_context = shape.max_context;
    meta.page_table_stride = scratch.max_pages;
    meta.n_out = shape.all_logits ? meta.T : meta.n_seqs;
    meta.all_logits = shape.all_logits;
    meta.mrope = shape.position_table;

    MetaLayout ml;
    const size_t bytes = layout_meta(b.meta_dev, meta.T, meta.n_seqs, meta.page_table_stride, spec.kv.size(), ml);
    gpu::copy_async(b.meta_dev, b.meta_host, bytes, stream);
    meta.d_tokens = ml.tokens;
    meta.d_cells = ml.cells;
    meta.d_pos = ml.pos;
    meta.d_pool_pos = ml.pool_pos;
    meta.d_seq_ids = ml.seq_ids;
    meta.d_page_tables[0] = ml.page_tables[0];
    meta.d_page_tables[1] = ml.page_tables[1];

    if (const Impl* owner = engram_owner(); owner != nullptr && owner->scratch.b.engram_raw != nullptr) {
        meta.engram_raw_src =
            shape.staging_set == 0 ? owner->scratch.b.engram_raw : owner->engram_io->ahead_rows(shape.staging_set);
        meta.engram_valid_src = shape.staging_set == 0 ? owner->scratch.b.engram_valid_host
                                                       : owner->engram_io->ahead_valid(shape.staging_set);
        if (step_seq > 0 && shape.staging_set == 0) {
            meta.engram_wait = &owner->engram_io->doorbell();
            meta.engram_wait_seq = step_seq;
        }
    }
    return meta;
}

HyV4Flash::HyV4Flash(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HyV4Flash::HyV4Flash(HyV4Flash&&) noexcept = default;
HyV4Flash& HyV4Flash::operator=(HyV4Flash&&) noexcept = default;
HyV4Flash::~HyV4Flash() = default;

const ModelSpec& HyV4Flash::spec() const {
    return impl_->spec;
}
const HyV4FlashConfig& HyV4Flash::config() const {
    return impl_->config;
}
const HyV4FlashWeights& HyV4Flash::weights() const {
    return impl_->weights;
}
int HyV4Flash::n_layers() const {
    return impl_->config.n_layer;
}
std::span<const MoeLayerDesc> HyV4Flash::moe_layers() const {
    return impl_->weights.moe;
}
size_t HyV4Flash::dense_bytes() const {
    return impl_->arena->total_bytes() + (impl_->vision ? impl_->vision->vram_bytes() : 0);
}
hy_v4_flash::vision::Model* HyV4Flash::vision() {
    return impl_->vision ? &*impl_->vision : nullptr;
}
const hy_v4_flash::vision::Model* HyV4Flash::vision() const {
    return impl_->vision ? &*impl_->vision : nullptr;
}
size_t HyV4Flash::vision_max_image_tokens() const {
    return impl_->vision ? size_t(impl_->vision->config().max_output_tokens()) : 0;
}
Result<const float*> HyV4Flash::encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                                  const TpComm* tp) {
    if (!impl_->vision)
        return make_error("encode_image_copy: no vision projector is loaded on this rank");
    return impl_->vision->encode_image_copy(image, dst, stream, tp);
}
float* HyV4Flash::logits_ptr() const {
    return impl_->scratch.b.logits;
}
const float* HyV4Flash::residual_ptr() const {
    return impl_->last_residual_dev;
}

Status HyV4Flash::enable_dfly_taps(std::span<const int> index_layers) {
    Impl& m = *impl_;
    if (index_layers.empty())
        return make_error("HyV4Flash::enable_dfly_taps: index_layers is empty");
    if (m.scratch.limits.max_tokens > 0)
        return make_error("HyV4Flash::enable_dfly_taps: must be called before reserve()");
    std::vector<std::vector<int>> slots(size_t(m.config.n_layer));
    for (size_t i = 0; i < index_layers.size(); ++i) {
        const int il = index_layers[i];
        if (il < 0 || il >= m.config.n_layer || !m.config.layers[size_t(il)].has_indexer)
            return make_error("HyV4Flash::enable_dfly_taps: layer {} is not an indexer layer", il);
        slots[size_t(il)].push_back(int(i));
    }
    m.dfly_tap.enabled = true;
    m.dfly_tap.n_layers = int(index_layers.size());
    m.dfly_tap.slots_by_layer = std::move(slots);
    return {};
}

DflyTapView HyV4Flash::dfly_taps() const {
    const DflyTapState& t = impl_->dfly_tap;
    return DflyTapView{
        .hidden = t.hidden,
        .topk = t.topk,
        .max_rows = t.max_rows,
        .n_layers = t.n_layers,
        .top_k = impl_->config.indexer_top_k,
    };
}

size_t HyV4Flash::dfly_tap_bytes() const {
    return impl_->dfly_tap.buf ? impl_->dfly_tap.buf->bytes() : 0;
}

int64_t HyV4Flash::local_vocab() const {
    return impl_->local_vocab;
}

int64_t HyV4Flash::vocab_offset() const {
    return impl_->vocab_offset;
}

int HyV4Flash::tp_rank() const {
    return impl_->tp_rank;
}

int HyV4Flash::tp_size() const {
    return impl_->tp_size;
}

Status HyV4Flash::read_step_inputs_from(const HyV4Flash& rank0) {
    Impl& m = *impl_;
    const Impl& peer = *rank0.impl_;
    if (m.tp_rank == 0 || peer.tp_rank != 0)
        return make_error("HyV4Flash::read_step_inputs_from: TP rank {} cannot read rank {}'s inputs", m.tp_rank,
                          peer.tp_rank);
    if (m.config.n_engram_modules() == 0 || m.config.engram_n_heads() == 0)
        return {};
    if (!peer.engram_io)
        return make_error("HyV4Flash::read_step_inputs_from: rank 0 has no Engram rows");
    // This rank's first Engram layer waits on rank 0's doorbell.
    AM_CHECK(gpu::probe_memops(m.device));
    m.engram_peer = &peer;
    return {};
}

Status HyV4Flash::await_io(std::chrono::milliseconds timeout) {
    return impl_->engram_io ? impl_->engram_io->await(timeout) : Status{};
}

void HyV4Flash::prefetch(const StepLookahead& next) {
    const StepScratch& s = impl_->scratch;
    if (impl_->engram_io)
        impl_->engram_io->prefetch(next, std::max(s.limits.max_tokens, s.prefill_max_limits.max_tokens));
}

uint64_t HyV4Flash::lookahead_hits() const {
    return impl_->engram_io ? impl_->engram_io->hits() : 0;
}

Result<const float*> HyV4Flash::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                        const char* dump_dir) {
    AM_TRY(const StepShape shape, prepare(plan, rt));
    auto logits = enqueue(shape, rt, stream, dump_dir);
    fence_staging(stream);
    return logits;
}

Result<StepShape> HyV4Flash::prepare(const StepPlan& plan, const ModelRuntime& rt) {
    return impl_->stage(plan, &rt, /*need_logits=*/true);
}

Result<const float*> HyV4Flash::enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                        const char* dump_dir) {
    Impl& m = *impl_;
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, /*need_logits=*/true));
    AM_CHECK(m.check_staging_set(shape));
    AM_CHECK(m.check_runtime(rt));
    gpu::set_device(m.device);

    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, rt.step_seq, stream);
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, b, meta, m.spec.kv.size()));
    ActivationDumper* dump = dumper ? &*dumper : nullptr;

    AM_CHECK(m.embed(b, meta, stream, dump));
    if (rt.moe != nullptr) {
        rt.moe->begin_prefill(meta.T, stream);
        rt.moe->begin_decode_forward(stream);
    }

    const HyV4FlashConfig& c = m.config;
    bool have_pre_norm = false;
    for (int il = 0; il < c.n_layer; ++il) {
        const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
        if (lc.engram_index >= 0) {
            m.run_engram(b, il, lc.engram_index, meta, b.residual, stream, dump);
            have_pre_norm = false;
        }
        // Fuse flat RMSNorm of updated residual unless the next layer has Engram (which mutates residual first).
        const bool want_next_norm = (il + 1 == c.n_layer) || (c.layers[size_t(il + 1)].engram_index < 0);
        AM_CHECK(
            m.run_layer(b, il, rt, meta, b.residual, have_pre_norm, want_next_norm, stream, dump, nullptr, nullptr));
        have_pre_norm = want_next_norm;
    }

    if (rt.moe != nullptr) {
        rt.moe->end_decode_forward(stream);
        rt.moe->end_prefill(stream);
    }
    m.last_residual_dev = b.residual;
    return m.run_head(b, meta, b.residual, have_pre_norm, &rt, stream, dump);
}

void HyV4Flash::fence_staging(cudaStream_t stream) {
    StepScratch& s = impl_->scratch;
    if (!s.host_staging_done)
        return;
    s.host_staging_done->record(stream);
    s.host_staging_pending = true;
}

Status HyV4Flash::forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                         cudaStream_t stream, int32_t* router_ids_out, float* router_weights_out,
                                         const char* dump_dir) {
    Impl& m = *impl_;
    const HyV4FlashConfig& c = m.config;
    if (layer < 0 || layer >= c.n_layer)
        return make_error("HyV4Flash::forward_layer_for_test: layer {} out of range [0, {})", layer, c.n_layer);
    if (residual_dev == nullptr)
        return make_error("HyV4Flash::forward_layer_for_test: residual_dev is null");

    AM_TRY(const StepShape shape, m.stage(plan, &rt, /*need_logits=*/false));
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, /*need_logits=*/false));
    AM_CHECK(m.check_staging_set(shape));
    gpu::set_device(m.device);

    const StepMeta meta = m.upload_meta(*sbuf, shape, rt.step_seq, stream);
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, *sbuf, meta, m.spec.kv.size()));
    ActivationDumper* dump = dumper ? &*dumper : nullptr;

    const HyV4FlashLayerConfig& lc = c.layers[size_t(layer)];
    if (lc.engram_index >= 0)
        m.run_engram(*sbuf, layer, lc.engram_index, meta, residual_dev, stream, dump);
    AM_CHECK(m.run_layer(*sbuf, layer, rt, meta, residual_dev, /*have_pre_norm=*/false, /*want_next_norm=*/false,
                         stream, dump, router_ids_out, router_weights_out));
    fence_staging(stream);
    return {};
}

Result<const float*> HyV4Flash::forward_head_for_test(const StepPlan& plan, const float* residual_dev,
                                                      cudaStream_t stream, const char* dump_dir) {
    Impl& m = *impl_;
    if (m.tp_size > 1)
        return make_error("HyV4Flash::forward_head_for_test: only supported for TP=1");
    if (residual_dev == nullptr)
        return make_error("HyV4Flash::forward_head_for_test: residual_dev is null");

    AM_TRY(const StepShape shape, m.stage(plan, nullptr, /*need_logits=*/true, /*skip_engram=*/true));
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, /*need_logits=*/true));
    gpu::set_device(m.device);

    const StepMeta meta = m.upload_meta(*sbuf, shape, /*step_seq=*/0, stream);
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, *sbuf, meta, m.spec.kv.size()));
    ActivationDumper* dump = dumper ? &*dumper : nullptr;

    const float* logits = m.run_head(*sbuf, meta, residual_dev, /*have_pre_norm=*/false, nullptr, stream, dump);
    fence_staging(stream);
    return logits;
}

} // namespace am
