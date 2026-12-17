#include "gpu/device.h"
#include "model/gemma4/gemma4_internal.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace am {

using namespace gemma4_detail;

Status Gemma4::Impl::check_runtime(const ModelRuntime& rt) const {
    if (rt.moe == nullptr || rt.kv.size() != spec.kv.size())
        return make_error("Gemma4::forward: ModelRuntime needs the MoE executor and {} KV pools (one per page table), "
                          "got {}",
                          spec.kv.size(), rt.kv.size());
    if (rt.tp != nullptr)
        return make_error("Gemma4::forward: tensor parallelism is not supported");
    for (size_t t = 0; t < spec.kv.size(); ++t) {
        const KvGeometry& got = rt.kv[t].geometry();
        if (got != spec.kv[t])
            return make_error("Gemma4::forward: KvPool {} geometry does not match the model's KV layout", t);
    }
    return {};
}

Result<StepShape> Gemma4::Impl::stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits) {
    const Gemma4Config& c = config;
    if (scratch.limits.max_tokens == 0)
        return make_error("Gemma4::forward: reserve() was not called");
    if (plan.tokens.empty() || plan.seqs.empty())
        return make_error("Gemma4::forward: a step needs tokens and sequences");
    const int64_t T = int64_t(plan.tokens.size());
    const int64_t n_seqs = int64_t(plan.seqs.size());
    const int64_t n_seq_tokens = plan.seqs[0].n_tokens;
    if (n_seq_tokens <= 0)
        return make_error("Gemma4::forward: seq 0 has non-positive n_tokens ({})", n_seq_tokens);
    if (n_seqs * n_seq_tokens != T)
        return make_error("Gemma4::forward: sum of seq n_tokens ({}) != plan.tokens.size() ({})", n_seqs * n_seq_tokens,
                          T);
    for (int64_t t = 0; t < T; ++t)
        if (plan.tokens[size_t(t)] < 0 || plan.tokens[size_t(t)] >= c.n_vocab)
            return make_error("Gemma4::forward: token[{}] = {} out of vocab range [0, {})", t, plan.tokens[size_t(t)],
                              c.n_vocab);

    const size_t n_tables = spec.kv.size();
    int64_t max_context = 0;
    int64_t max_position = 0;
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.n_tokens != n_seq_tokens)
            return make_error("Gemma4::forward: ragged multi-sequence step (seq {} has {} tokens, seq 0 has {})", s_idx,
                              sl.n_tokens, n_seq_tokens);
        if (sl.first_token != s_idx * n_seq_tokens)
            return make_error("Gemma4::forward: seq {} first_token {} != expected {}", s_idx, sl.first_token,
                              s_idx * n_seq_tokens);
        if (!sl.positions.empty() || !sl.images.empty())
            return make_error("Gemma4::forward: seq {} has a position table or image embeddings: Gemma 4 is text only",
                              s_idx);
        if (sl.snapshot_slot >= 0 || sl.snapshot_tok >= 0)
            return make_error("Gemma4::forward: seq {} asks for a state snapshot, but Gemma 4 has no recurrent state",
                              s_idx);
        if (sl.start_pos < 0)
            return make_error("Gemma4::forward: seq {} has negative start_pos {}", s_idx, sl.start_pos);
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        max_context = std::max(max_context, start_tok + sl.n_tokens);
        max_position = std::max(max_position, sl.start_pos + sl.n_tokens);
        if (sl.kv_pages.size() != n_tables)
            return make_error("Gemma4::forward: seq {} has {} KV page tables, the model has {}", s_idx,
                              sl.kv_pages.size(), n_tables);
        for (size_t t = 0; t < n_tables; ++t)
            if (int64_t(sl.kv_pages[t].size()) > scratch.max_pages)
                return make_error("Gemma4::forward: seq {} has {} pages in KV table {}, reserved max_pages is {}",
                                  s_idx, sl.kv_pages[t].size(), t, scratch.max_pages);
    }
    if (max_position > int64_t(std::numeric_limits<int32_t>::max()))
        return make_error("Gemma4::forward: position bound {} does not fit int32", max_position);
    const StepShape shape{.n_seqs = int(n_seqs),
                          .n_seq_tokens = int(n_seq_tokens),
                          .max_context = max_context,
                          .all_logits = plan.all_logits,
                          .max_position = max_position};
    AM_TRY(const StepBuffers* sbuf, select_buffers(shape, need_logits));

    if (rt != nullptr) {
        AM_CHECK(check_runtime(*rt));
        if (T > rt->moe->max_tokens())
            return make_error("Gemma4::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", T,
                              rt->moe->max_tokens());
        const int page_tokens = scratch.limits.page_tokens;
        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            const int64_t end_tok = (sl.start_tok < 0 ? sl.start_pos : sl.start_tok) + sl.n_tokens;
            const int64_t need = (end_tok + page_tokens - 1) / page_tokens;
            for (size_t t = 0; t < n_tables; ++t) {
                const std::span<const int32_t> pages = sl.kv_pages[t];
                // A sliding table only reads the window's pages; the engine still keeps every page (kv_pages.h).
                const int window = spec.kv[t].window;
                const int64_t first =
                    window > 0 ? std::max<int64_t>(0, (end_tok - sl.n_tokens - window + 1)) / page_tokens : 0;
                if (int64_t(pages.size()) < need)
                    return make_error("Gemma4::forward: seq {} has {} pages in KV table {}, need {} for end cell {}",
                                      s_idx, pages.size(), t, need, end_tok);
                for (int64_t p = first; p < need; ++p)
                    if (pages[size_t(p)] < 0 || pages[size_t(p)] >= rt->kv[t].n_pages())
                        return make_error("Gemma4::forward: seq {} kv_pages[{}][{}] = {} out of range [0, {})", s_idx,
                                          t, p, pages[size_t(p)], rt->kv[t].n_pages());
            }
        }
    }

    // Wait for the previous step's async use of the pinned staging before overwriting it.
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
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            ml.cells[t] = int32_t(start_tok + j);
            ml.pos[t] = int32_t(sl.start_pos + j);
            ml.seq_ids[t] = int32_t(s_idx);
        }
        for (size_t t = 0; t < n_tables; ++t) {
            const std::span<const int32_t> pages = sl.kv_pages[t];
            // Pages a sliding table already dropped may be negative; attend never reads them.
            for (size_t p = 0; p < pages.size(); ++p)
                ml.page_tables[t][s_idx * stride + int64_t(p)] = std::max(pages[p], int32_t(0));
        }
    }
    return shape;
}

StepMeta Gemma4::Impl::upload_meta(const StepBuffers& b, const StepShape& shape, cudaStream_t stream) const {
    StepMeta meta;
    meta.n_seqs = shape.n_seqs;
    meta.n_seq_tokens = shape.n_seq_tokens;
    meta.T = meta.n_seqs * meta.n_seq_tokens;
    meta.max_context = shape.max_context;
    meta.page_table_stride = scratch.max_pages;
    meta.n_out = shape.all_logits ? meta.T : meta.n_seqs;
    meta.all_logits = shape.all_logits;
    MetaLayout ml;
    const size_t bytes = layout_meta(b.meta_dev, meta.T, meta.n_seqs, meta.page_table_stride, spec.kv.size(), ml);
    gpu::copy_async(b.meta_dev, b.meta_host, bytes, stream);
    meta.d_tokens = ml.tokens;
    meta.d_cells = ml.cells;
    meta.d_pos = ml.pos;
    meta.d_seq_ids = ml.seq_ids;
    meta.d_page_tables[0] = ml.page_tables[0];
    meta.d_page_tables[1] = ml.page_tables[1];
    return meta;
}

Gemma4::Gemma4(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Gemma4::Gemma4(Gemma4&&) noexcept = default;
Gemma4& Gemma4::operator=(Gemma4&&) noexcept = default;
Gemma4::~Gemma4() = default;

const ModelSpec& Gemma4::spec() const {
    return impl_->spec;
}
const Gemma4Config& Gemma4::config() const {
    return impl_->config;
}
const Gemma4Weights& Gemma4::weights() const {
    return impl_->weights;
}
std::span<const MoeLayerDesc> Gemma4::moe_layers() const {
    return impl_->weights.moe;
}
size_t Gemma4::dense_bytes() const {
    return impl_->arena->total_bytes();
}
float* Gemma4::logits_ptr() const {
    return impl_->scratch.b.logits;
}
const float* Gemma4::residual_ptr() const {
    return impl_->last_residual_dev;
}

Result<const float*> Gemma4::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                     const char* dump_dir) {
    AM_TRY(const StepShape shape, prepare(plan, rt));
    auto logits = enqueue(shape, rt, stream, dump_dir);
    fence_staging(stream); // even after a failed enqueue: what it did enqueue may read the staging
    return logits;
}

Result<StepShape> Gemma4::prepare(const StepPlan& plan, const ModelRuntime& rt) {
    return impl_->stage(plan, &rt, /*need_logits=*/true);
}

namespace {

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

Result<const float*> Gemma4::enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                     const char* dump_dir) {
    Impl& m = *impl_;
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, /*need_logits=*/true));
    AM_CHECK(m.check_runtime(rt));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, b, meta, m.spec.kv.size()));
    ActivationDumper* dump = dumper ? &*dumper : nullptr;

    m.embed(b, meta, stream, dump);
    rt.moe->begin_prefill(meta.T, stream);
    rt.moe->begin_decode_forward(stream);
    for (int il = 0; il < m.config.n_layer; ++il)
        m.run_layer(b, il, rt, meta, stream, dump);
    rt.moe->end_decode_forward(stream);
    rt.moe->end_prefill(stream);
    m.last_residual_dev = b.residual;
    return m.run_head(b, meta, stream, dump);
}

void Gemma4::fence_staging(cudaStream_t stream) {
    StepScratch& s = impl_->scratch;
    if (!s.host_staging_done) // never reserved, so nothing was staged
        return;
    s.host_staging_done->record(stream);
    s.host_staging_pending = true;
}

Status Gemma4::forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                      cudaStream_t stream, int32_t* router_ids_out, float* router_weights_out,
                                      const char* dump_dir) {
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.config.n_layer)
        return make_error("Gemma4::forward_layer_for_test: layer {} is outside [0, {})", layer, m.config.n_layer);
    AM_TRY(const StepShape shape, m.stage(plan, &rt, /*need_logits=*/false));
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, false));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    AM_TRY(std::optional<ActivationDumper> dumper, open_dumper(dump_dir, b, meta, m.spec.kv.size()));
    const size_t bytes = size_t(meta.T) * size_t(m.config.n_embd) * sizeof(float);
    gpu::copy_async(b.residual, residual_dev, bytes, stream);
    m.run_layer(b, layer, rt, meta, stream, dumper ? &*dumper : nullptr, router_ids_out, router_weights_out);
    gpu::copy_async(residual_dev, b.residual, bytes, stream);
    fence_staging(stream);
    gpu::sync_stream(stream);
    return {};
}

Result<const float*> Gemma4::forward_head_for_test(const StepPlan& plan, const float* residual_dev,
                                                   cudaStream_t stream) {
    Impl& m = *impl_;
    AM_TRY(const StepShape shape, m.stage(plan, nullptr, /*need_logits=*/true));
    AM_TRY(const StepBuffers* sbuf, m.select_buffers(shape, true));
    gpu::set_device(m.device);
    const StepBuffers& b = *sbuf;
    const StepMeta meta = m.upload_meta(b, shape, stream);
    gpu::copy_async(b.residual, residual_dev, size_t(meta.T) * size_t(m.config.n_embd) * sizeof(float), stream);
    const float* logits = m.run_head(b, meta, stream, nullptr);
    fence_staging(stream);
    return logits;
}

} // namespace am
