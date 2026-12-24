#include "model/nemochonk/mtp_draft.h"

#include "gpu/device.h"
#include "kernels/sampler.h"

#include <algorithm>
#include <format>
#include <thread>
#include <utility>

namespace am::nemochonk {

Result<std::unique_ptr<MtpDraft>> MtpDraft::create(std::vector<Rank> ranks, const DraftConfig& cfg) {
    if (ranks.empty() || ranks.size() > 2)
        return make_error("MtpDraft::create: expected 1 or 2 ranks, got {}", ranks.size());
    if (cfg.n_max < 1 || cfg.n_max > 3)
        return make_error("--spec-mtp-n-max {}: expected an integer in [1, 3]", cfg.n_max);
    for (size_t r = 0; r < ranks.size(); ++r) {
        const Rank& rank = ranks[r];
        if (rank.model == nullptr)
            return make_error("MtpDraft::create: a rank has no model");
        if (!rank.model->has_mtp())
            return make_error("--spec mtp: rank {} has no MTP block (nextn.* tensors)", r);
    }
    if (!(cfg.p_min >= 0.0f && cfg.p_min <= 1.0f))
        return make_error("--spec-mtp-p-min {}: expected a float in [0, 1]", cfg.p_min);
    auto out = std::unique_ptr<MtpDraft>(new MtpDraft());
    const NemochonkConfig& c = ranks[0].model->config();
    out->models_ = std::move(ranks);
    out->h_embd_ = c.n_embd;
    out->max_drafts_ = cfg.n_max;
    out->p_min_ = cfg.p_min;
    out->n_cand_ = std::min(kernels::kDraftCandidates, c.n_vocab);
    out->n_vocab_ = c.n_vocab;
    return out;
}

MtpDraft::~MtpDraft() = default;

std::string MtpDraft::config_text() const {
    return std::format("k={}", max_drafts_);
}

DraftRequirements MtpDraft::requirements() const {
    return {.max_drafts = max_drafts_, .verify = VerifyMode::Chain};
}

Status MtpDraft::bind(const BoundTarget& target) {
    if (target.streams.size() != models_.size())
        return make_error("MtpDraft::bind: {} streams for {} ranks", target.streams.size(), models_.size());
    if (target.max_seqs < 1)
        return make_error("MtpDraft::bind: max_seqs {} must be positive", target.max_seqs);
    if (target.max_step_tokens < 1)
        return make_error("MtpDraft::bind: max_step_tokens {} must be positive", target.max_step_tokens);
    const int max_seqs = target.max_seqs;
    short_tokens_ = target.max_step_tokens;
    shared_rounds_ = target.shared_rounds;
    slots_.assign(size_t(max_seqs), {});
    const size_t h_bytes = size_t(h_embd_) * sizeof(float);
    ranks_.clear();
    ranks_.reserve(models_.size());
    for (size_t r = 0; r < models_.size(); ++r) {
        const Rank& rank = models_[r];
        gpu::Stream& stream = *target.streams[r];
        gpu::set_device(rank.device);
        AM_TRY(gpu::DeviceBuffer seq_h, gpu::DeviceBuffer::create(rank.device, size_t(max_seqs) * h_bytes));
        AM_TRY(gpu::DeviceBuffer prev_h, gpu::DeviceBuffer::create(rank.device, size_t(max_seqs) * h_bytes));
        AM_TRY(gpu::DeviceBuffer draft_in_h, gpu::DeviceBuffer::create(rank.device, h_bytes));
        AM_TRY(gpu::DeviceBuffer draft_h, gpu::DeviceBuffer::create(rank.device, h_bytes));
        AM_TRY(gpu::DeviceBuffer zero_h, gpu::DeviceBuffer::create(rank.device, h_bytes));
        AM_TRY(gpu::DeviceBuffer short_h, gpu::DeviceBuffer::create(rank.device, size_t(short_tokens_) * h_bytes));
        gpu::memset_async(zero_h.data(), 0, h_bytes, stream);
        stream.sync();
        ranks_.push_back({.rank = rank,
                          .stream = &stream,
                          .seq_h = std::move(seq_h),
                          .prev_h = std::move(prev_h),
                          .draft_in_h = std::move(draft_in_h),
                          .draft_h = std::move(draft_h),
                          .zero_h = std::move(zero_h),
                          .short_h = std::move(short_h),
                          .graphs = {}});
    }
    graph_key_ = {};
    graph_buckets_.clear();
    AM_TRY(gpu::PinnedBuffer draft_id, gpu::PinnedBuffer::create(sizeof(int32_t)));
    draft_id_.emplace(std::move(draft_id));
    AM_TRY(gpu::PinnedBuffer draft_p, gpu::PinnedBuffer::create(sizeof(float)));
    draft_p_.emplace(std::move(draft_p));
    AM_TRY(gpu::PinnedBuffer draft_params, gpu::PinnedBuffer::create(sizeof(kernels::SamplingParams)));
    draft_params_.emplace(std::move(draft_params));
    const size_t n_cand = size_t(n_cand_);
    AM_TRY(gpu::PinnedBuffer draft_cands,
           gpu::PinnedBuffer::create(size_t(max_drafts_) * n_cand * (sizeof(int32_t) + sizeof(float))));
    cand_ids_ = static_cast<int32_t*>(draft_cands.host());
    cand_q_ = reinterpret_cast<float*>(cand_ids_ + size_t(max_drafts_) * n_cand);
    draft_cands_.emplace(std::move(draft_cands));
    AM_TRY(gpu::PinnedBuffer step_cands, gpu::PinnedBuffer::create(n_cand * (sizeof(int32_t) + sizeof(float))));
    step_cand_ids_host_ = static_cast<const int32_t*>(step_cands.host());
    step_cand_q_host_ = reinterpret_cast<const float*>(step_cand_ids_host_ + n_cand);
    step_cand_ids_dev_ = static_cast<int32_t*>(step_cands.device_ptr());
    step_cand_q_dev_ = reinterpret_cast<float*>(step_cand_ids_dev_ + n_cand);
    step_cands_.emplace(std::move(step_cands));
    AM_TRY(gpu::DeviceBuffer draft_ws,
           gpu::DeviceBuffer::create(models_[0].device, kernels::draft_sample_workspace_bytes(1, n_vocab_)));
    draft_ws_.emplace(std::move(draft_ws));
    drafted_.reserve(size_t(max_drafts_));
    return {};
}

Status MtpDraft::warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts) {
    // Prefill warms the MTP block's dense MMQ (T > 8) while the prefill workspace is mapped; decode warms MMVQ
    // (T = 1) and the draft sampler.
    const bool prefill = phase == WarmPhase::Prefill;
    const int n = prefill ? std::min(in.max_tokens, 32) : 1;
    StepPlan mp;
    mp.tokens = in.tokens.first(size_t(n));
    // NemoChonk's one KV page table: the warm step is at most one page long.
    const std::span<const int32_t> first_page = in.kv_pages[0].first(1);
    mp.seqs = {
        {.state_slot = 0, .first_token = 0, .n_tokens = n, .start_pos = 0, .kv_pages = KvPageTables(&first_page, 1)}};
    return warm(mp, /*zero_h=*/!prefill, /*need_logits=*/!prefill, /*write_draft_h=*/!prefill, rts);
}

Status MtpDraft::on_admit(int seq, int64_t cached_cells) {
    if (!valid(seq))
        return make_error("MtpDraft: draft slot {} is outside [0, {})", seq, slots_.size());
    slots_[size_t(seq)] = {.kv_len = cached_cells};
    return {};
}

void MtpDraft::on_finish(int seq) {
    if (valid(seq))
        slots_[size_t(seq)] = {};
}

Status MtpDraft::on_target_step(const TargetStep& step) {
    switch (step.kind) {
    case TargetStep::Kind::Prefill:
        return after_prefill(step.seq, *step.plan, step.cell, step.n_tokens, step.rts);
    case TargetStep::Kind::Decode:
        if (step.batch_rows > 1) {
            invalidate(step.seq);
        } else if (shared_rounds_ && ready(step.seq)) {
            return after_plain(step.seq, step.cell, step.pos, step.tokens, step.kv_pages, step.state_slot, step.rts);
        } else {
            after_decode(step.seq, step.rts);
        }
        return {};
    case TargetStep::Kind::Accepted:
        return {}; // the replay reads the committed target
    case TargetStep::Kind::Verify:
        return after_verify(step.seq, step.n_accepted, step.cell, step.pos, step.tokens, step.drafts,
                            /*replay=*/step.source != this, step.kv_pages, step.state_slot, step.rts);
    }
    return {};
}

Proposal MtpDraft::propose(const DraftQuery& query, const DraftStaging& staging) {
    if (!ready(query.seq))
        return {.n = 0, .outcome = DraftOutcome::NotReady};
    const int k = std::min(max_drafts_, query.max_k);
    if (k < 1)
        return {};
    const KvPageTables pages = query.map_cells(query.n_done + k + 1);
    if (pages.empty())
        return {};
    if (!draft(query.seq, query.n_done, query.next_pos, k, query.tokens, pages, query.state_slot, query.sampling,
               drafted_, query.rts))
        return {.n = 0, .outcome = DraftOutcome::Failed};
    if (drafted_.empty())
        return {.n = 0, .outcome = DraftOutcome::Gated};
    const int n = int(drafted_.size());
    for (int j = 0; j < n; ++j) {
        const size_t row = size_t(j) * size_t(n_cand_);
        stage_draft(staging, j, drafted_[size_t(j)], cand_ids_ + row, cand_q_ + row, n_cand_);
    }
    return {.n = n, .outcome = DraftOutcome::Proposed};
}

void MtpDraft::invalidate(int slot) {
    if (!valid(slot))
        return;
    slots_[size_t(slot)].has_h = false;
    slots_[size_t(slot)].has_prev = false;
}

void MtpDraft::sync_graph_key(std::span<const ModelRuntime> rts) {
    GraphKey key;
    key.max_context = models_[0].model->reserved_max_context();
    key.has_p_min = p_min_ > 0.0f;
    key.n_ranks = ranks_.size();
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const KvPool& kv = rts[r].kv[0];
        key.k_base[r] = kv.is_tiered() ? kv.tier_host_id() : kv.k_base(0);
        key.tier_k_base[r] = kv.is_tiered() ? kv.tier_k_vram(0) : nullptr;
        key.side_raw_base[r] = kv.side_raw_base(0);
        key.moe[r] = rts[r].moe;
        key.tp[r] = rts[r].tp;
        key.states[r] = rts[r].states;
    }
    if (key == graph_key_)
        return;
    graph_key_ = key;
    graph_buckets_.clear();
    if (key.max_context > kShortGraphContext)
        graph_buckets_.push_back(kShortGraphContext);
    if (key.max_context > 0)
        graph_buckets_.push_back(key.max_context);
    for (RankState& rk : ranks_) {
        rk.graphs.clear();
        rk.graphs.resize(graph_buckets_.size());
    }
}

Status MtpDraft::ensure_graph(size_t bucket_idx, bool need_logits, std::span<const ModelRuntime> rts) {
    StepShape bucket_shape{};
    bucket_shape.n_seqs = 1;
    bucket_shape.n_seq_tokens = 1;
    bucket_shape.max_context = graph_buckets_[bucket_idx];
    bucket_shape.all_logits = false;
    bucket_shape.position_table = false;
    bucket_shape.max_position = graph_buckets_[bucket_idx];
    float* const p_dev = p_min_ > 0.0f ? static_cast<float*>(draft_p_->device_ptr()) : nullptr;
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        std::optional<gpu::Graph>& slot = need_logits ? rk.graphs[bucket_idx].draft : rk.graphs[bucket_idx].catchup;
        if (slot.has_value())
            continue;
        gpu::set_device(rk.rank.device);
        gpu::Graph::begin_capture(*rk.stream);
        auto enqueued = rk.rank.model->enqueue_mtp(bucket_shape, static_cast<const float*>(rk.draft_in_h.data()),
                                                   rts[r], rk.stream->get(), need_logits,
                                                   need_logits ? static_cast<float*>(rk.draft_h.data()) : nullptr);
        if (enqueued && r == 0 && need_logits) {
            kernels::sample_draft(enqueued.value(), 1, n_vocab_,
                                  static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                                  static_cast<int32_t*>(draft_id_->device_ptr()), p_dev, step_cand_ids_dev_,
                                  step_cand_q_dev_, n_cand_, draft_ws_->data(), draft_ws_->bytes(), rk.stream->get());
        }
        Result<gpu::Graph> captured = gpu::Graph::end_capture(*rk.stream);
        if (!enqueued)
            return enqueued.error();
        if (!captured)
            return captured.error();
        slot.emplace(std::move(captured).value());
    }
    return {};
}

Status MtpDraft::run_step(const StepPlan& plan, std::span<const float*> h_in, bool need_logits, bool write_draft_h,
                          int32_t* out_token, const SampleTarget* sample, std::span<const ModelRuntime> rts,
                          bool allow_graph) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::run_step: {} runtimes for {} ranks", rts.size(), ranks_.size());
    if (h_in.size() != ranks_.size())
        return make_error("MtpDraft::run_step: {} h inputs for {} ranks", h_in.size(), ranks_.size());
    for (const ModelRuntime& rt : rts)
        if (rt.moe == nullptr || rt.kv.empty() || rt.states == nullptr)
            return make_error("MtpDraft::run_step: a runtime has no kv, states or moe");
    if (sample != nullptr && (sample->params == nullptr || sample->cand_ids == nullptr || sample->cand_q == nullptr))
        return make_error("MtpDraft::run_step: a sample target is missing params or candidate buffers");

    // The MTP block's MoE runs through the target's executors on the GPU-resident cache path; CPU offload and
    // streamed prefill brackets belong to target steps, not to draft interleaving.
    std::array<StepShape, 2> shapes{};
    bool graph_eligible = allow_graph && plan.tokens.size() == 1 && plan.seqs.size() == 1 &&
                          plan.seqs[0].n_tokens == 1 && !plan.all_logits &&
                          (!need_logits || (out_token != nullptr && sample != nullptr &&
                                            sample->params == draft_params_->device_ptr() &&
                                            (sample->p == nullptr || sample->p == draft_p_->device_ptr()) &&
                                            (sample->p != nullptr) == (p_min_ > 0.0f)));
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        rts[r].moe->set_decode_use_cpu(false);
        rts[r].moe->set_prefill_streamed(false);
        AM_TRY(shapes[r], rk.rank.model->prepare_mtp(plan, rts[r], need_logits));
        if (shapes[r].position_table || shapes[r].staging_set != 0)
            graph_eligible = false;
    }

    const int64_t reserved_ctx = models_[0].model->reserved_max_context();
    if (graph_eligible && reserved_ctx > 0 && shapes[0].max_context <= reserved_ctx) {
        sync_graph_key(rts);
        const size_t bucket_idx =
            (graph_buckets_.size() > 1 && shapes[0].max_context > graph_buckets_[0]) ? size_t(1) : size_t(0);
        AM_CHECK(ensure_graph(bucket_idx, need_logits, rts));
        const size_t h_bytes = size_t(h_embd_) * sizeof(float);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            if (h_in[r] != rk.draft_in_h.data())
                gpu::copy_async(rk.draft_in_h.data(), h_in[r], h_bytes, *rk.stream);
            gpu::Graph& graph = need_logits ? *rk.graphs[bucket_idx].draft : *rk.graphs[bucket_idx].catchup;
            graph.launch(*rk.stream, 1);
            rk.rank.model->fence_staging(rk.stream->get());
        }
        if (need_logits && out_token != nullptr) {
            for (RankState& rk : ranks_)
                rk.stream->sync();
            *out_token = *static_cast<const int32_t*>(draft_id_->host());
            std::copy_n(step_cand_ids_host_, size_t(n_cand_), sample->cand_ids);
            std::copy_n(step_cand_q_host_, size_t(n_cand_), sample->cand_q);
        }
        return {};
    }

    // Eager fallback (T > 1 after_prefill, position tables, non-zero staging set, or greedy sample == nullptr).
    // On TP=2, run both ranks concurrently: MoeExecutor::run_streamed can sync a copy stream behind all_reduce_f32.
    auto launch_eager = [&](size_t r) -> Status {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        float* h_out = write_draft_h ? static_cast<float*>(rk.draft_h.data()) : nullptr;
        auto logits = rk.rank.model->enqueue_mtp(shapes[r], h_in[r], rts[r], rk.stream->get(), need_logits, h_out);
        if (!logits) {
            rk.rank.model->fence_staging(rk.stream->get());
            return logits.error();
        }
        if (r == 0 && need_logits && out_token != nullptr) {
            auto* id = static_cast<int32_t*>(draft_id_->device_ptr());
            if (sample != nullptr)
                kernels::sample_draft(logits.value(), 1, n_vocab_, sample->params, id, sample->p, sample->cand_ids,
                                      sample->cand_q, n_cand_, draft_ws_->data(), draft_ws_->bytes(), rk.stream->get());
            else
                kernels::sample_greedy(logits.value(), 1, n_vocab_, id, rk.stream->get());
        }
        rk.rank.model->fence_staging(rk.stream->get());
        return {};
    };
    Status first_err;
    if (ranks_.size() == 2) {
        Status st1;
        std::thread t1([&] { st1 = launch_eager(1); });
        first_err = launch_eager(0);
        t1.join();
        if (first_err.ok() && !st1.ok())
            first_err = std::move(st1);
    } else {
        first_err = launch_eager(0);
    }
    if (need_logits && out_token != nullptr)
        for (RankState& rk : ranks_)
            rk.stream->sync();
    AM_CHECK(first_err);
    if (need_logits && out_token != nullptr)
        *out_token = *static_cast<const int32_t*>(draft_id_->host());
    return {};
}

Status MtpDraft::after_prefill(int slot, const StepPlan& chunk, int64_t start, int n,
                               std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return make_error("MtpDraft::after_prefill: slot {} or {} runtimes for {} ranks", slot, rts.size(),
                          ranks_.size());
    if (n < 1 || chunk.tokens.size() != size_t(n) || chunk.seqs.size() != 1 || chunk.seqs[0].n_tokens != n)
        return make_error("MtpDraft::after_prefill: chunk shape ({} sequences, {} tokens) != one sequence of {}",
                          chunk.seqs.size(), chunk.tokens.size(), n);

    const size_t h_bytes = size_t(h_embd_) * sizeof(float);
    const bool had_h = slots_[size_t(slot)].has_h;
    std::vector<const float*> h_first(ranks_.size());
    std::vector<const float*> h_rest(ranks_.size());
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* target_h = rk.rank.model->h_nextn_ptr();
        if (target_h == nullptr)
            return make_error("MtpDraft::after_prefill: rank {} has no trunk hidden buffer", r);
        if (had_h)
            gpu::copy_async(rk.draft_h.data(), h(r, slot), h_bytes, *rk.stream);
        h_first[r] = (start > 0 && had_h) ? static_cast<const float*>(rk.draft_h.data())
                                          : static_cast<const float*>(rk.zero_h.data());
        if (n >= 2)
            gpu::copy_async(prev_h(r, slot), target_h + size_t(n - 2) * size_t(h_embd_), h_bytes, *rk.stream);
        else if (had_h)
            gpu::copy_async(prev_h(r, slot), rk.draft_h.data(), h_bytes, *rk.stream);
        gpu::copy_async(h(r, slot), target_h + size_t(n - 1) * size_t(h_embd_), h_bytes, *rk.stream);
        if (n > 1) {
            if (n <= short_tokens_) {
                gpu::copy_async(rk.short_h.data(), target_h, size_t(n - 1) * h_bytes, *rk.stream);
                h_rest[r] = static_cast<const float*>(rk.short_h.data());
            } else {
                h_rest[r] = target_h;
            }
        }
    }

    // The trunk chunk's cells and positions: text has one equal position per cell; a position table (image-like
    // prefill) is sliced with each piece, and each piece carries the trunk's history.
    const SeqSlice& src = chunk.seqs[0];
    const int64_t start_tok = src.start_tok < 0 ? start : src.start_tok;
    const auto pos_at = [&](int64_t off) {
        return src.positions.empty() ? src.start_pos + off : int64_t(src.positions[size_t(4 * off)]);
    };
    const auto positions_for = [&](int64_t off, int64_t len) {
        return src.positions.empty() ? std::span<const int32_t>{}
                                     : src.positions.subspan(size_t(4 * off), size_t(4 * len));
    };
    StepPlan p1;
    p1.tokens = chunk.tokens.first(1);
    p1.seqs = {{.state_slot = src.state_slot,
                .first_token = 0,
                .n_tokens = 1,
                .start_pos = pos_at(0),
                .start_tok = start_tok,
                .positions = positions_for(0, 1),
                .kv_pages = src.kv_pages,
                .seq = src.seq}};
    AM_CHECK(run_step(p1, h_first, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));

    if (n > 1) {
        // One post-prefill pass per the largest step the model's currently mapped buffers can serve.
        const int64_t capacity = std::max<int64_t>(1, ranks_[0].rank.model->prefill_step_capacity());
        for (int64_t off = 1; off < n;) {
            const int64_t len = std::min(capacity, n - off);
            StepPlan p2;
            p2.tokens = chunk.tokens.subspan(size_t(off), size_t(len));
            p2.seqs = {{.state_slot = src.state_slot,
                        .first_token = 0,
                        .n_tokens = int(len),
                        .start_pos = pos_at(off),
                        .start_tok = start_tok + off,
                        .positions = positions_for(off, len),
                        .kv_pages = src.kv_pages,
                        .seq = src.seq}};
            std::vector<const float*> h_piece(ranks_.size());
            for (size_t r = 0; r < ranks_.size(); ++r)
                h_piece[r] = h_rest[r] + size_t(off - 1) * size_t(h_embd_);
            AM_CHECK(run_step(p2, h_piece, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));
            off += len;
        }
    }

    Slot& st = slots_[size_t(slot)];
    st.kv_len = start_tok + n;
    st.has_h = true;
    st.has_prev = (n >= 2 || had_h);
    return {};
}

void MtpDraft::after_decode(int slot, std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return;
    Slot& st = slots_[size_t(slot)];
    const size_t h_bytes = size_t(h_embd_) * sizeof(float);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* target_h = rk.rank.model->decode_h_ptr();
        if (target_h == nullptr)
            return;
        if (st.has_h)
            gpu::copy_async(prev_h(r, slot), h(r, slot), h_bytes, *rk.stream);
        gpu::copy_async(h(r, slot), target_h, h_bytes, *rk.stream);
    }
    st.has_prev = st.has_h;
    st.has_h = true;
}

Status MtpDraft::after_plain(int slot, int64_t p, int64_t pos, std::span<const int32_t> tokens, KvPageTables pages,
                             int state_slot, std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return make_error("MtpDraft::after_plain: slot {} or {} runtimes for {} ranks", slot, rts.size(),
                          ranks_.size());
    Slot& st = slots_[size_t(slot)];
    const size_t h_bytes = size_t(h_embd_) * sizeof(float);
    // Preserve the trunk hidden at cell p before an MTP step overwrites the shared fixed decode buffers.
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* target_h = rk.rank.model->decode_h_ptr();
        if (target_h == nullptr)
            return make_error("MtpDraft::after_plain: rank {} has no trunk hidden buffer", r);
        gpu::copy_async(rk.short_h.data(), target_h, h_bytes, *rk.stream);
    }
    // A verify round that accepted every draft leaves the chain one position short (the last committed token has no
    // MTP KV yet); catch that up first, exactly as draft() does, then run the plain step's own token.
    if (st.has_h && st.has_prev && p >= 1 && st.kv_len + 1 == p) {
        const int32_t prev = tokens[size_t(p - 1)];
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r)
            h_in[r] = prev_h(r, slot);
        StepPlan sp;
        sp.tokens = std::span(&prev, 1);
        sp.seqs = {{.state_slot = state_slot,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = pos - 1,
                    .start_tok = p - 1,
                    .kv_pages = pages}};
        const Status caught = run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
        if (!caught.ok())
            return caught;
        st.kv_len = p;
    }
    if (st.has_h && st.kv_len == p) {
        // h(slot) is the hidden at p-1, the input the trunk's own step for this token used.
        const int32_t token = tokens[size_t(p)];
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r)
            h_in[r] = h(r, slot);
        StepPlan sp;
        sp.tokens = std::span(&token, 1);
        sp.seqs = {{.state_slot = state_slot,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = pos,
                    .start_tok = p,
                    .kv_pages = pages}};
        const Status stp = run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
        if (!stp.ok())
            return stp;
        st.kv_len = p + 1;
    }
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        if (st.has_h)
            gpu::copy_async(prev_h(r, slot), h(r, slot), h_bytes, *rk.stream);
        gpu::copy_async(h(r, slot), static_cast<const float*>(rk.short_h.data()), h_bytes, *rk.stream);
    }
    st.has_prev = st.has_h;
    st.has_h = true;
    return {};
}

Status MtpDraft::after_verify(int slot, int L, int64_t C, int64_t pos, std::span<const int32_t> tokens,
                              std::span<const int32_t> drafts, bool replay, KvPageTables pages, int state_slot,
                              std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return make_error("MtpDraft::after_verify: slot {} or {} runtimes for {} ranks", slot, rts.size(),
                          ranks_.size());
    if (L < 1 || L > short_tokens_ || size_t(L) > tokens.size())
        return make_error("MtpDraft::after_verify: committed {} tokens from cell {} out of range", L, C);
    Slot& st = slots_[size_t(slot)];
    const int64_t n_done = C + L;
    const size_t h_bytes = size_t(h_embd_) * sizeof(float);

    // Save the commit rows of the target hidden while the fixed decode buffer still holds them: MTP steps below
    // reuse that buffer.
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* target_h = rk.rank.model->decode_h_ptr();
        if (target_h == nullptr)
            return make_error("MtpDraft::after_verify: rank {} has no trunk hidden buffer", r);
        gpu::copy_async(rk.short_h.data(), target_h, size_t(L) * h_bytes, *rk.stream);
    }

    // Another drafter's round (n-gram) commits tokens the MTP block never saw. Replay them through the MTP block
    // BEFORE the hidden history moves, so its sparse-MQA KV ends exactly at n_done instead of leaving the drafter
    // behind for the rest of the request: token C is fed the stored h (the hidden at C-1), token C+i (i >= 1) the
    // verify window's final hidden row i-1. `kv_len == C` means the chain was in sync when the window started; a chain
    // that is already behind cannot be rebuilt from this window, and the caller then keeps paying plain steps.
    if (replay && st.has_h && st.has_prev && st.kv_len + 1 == C) {
        // A one-position deficit: the token at C-1 and the hidden before it are still available.
        const int32_t tok = tokens[size_t(C - 1)];
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r)
            h_in[r] = prev_h(r, slot);
        StepPlan sp;
        sp.tokens = std::span(&tok, 1);
        sp.seqs = {{.state_slot = state_slot,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = pos - 1,
                    .start_tok = C - 1,
                    .kv_pages = pages}};
        const Status caught = run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
        if (!caught.ok())
            return make_error("MtpDraft::after_verify: one-token catch-up at {} failed: {}", C - 1,
                              caught.error().message);
        st.kv_len = C;
    }
    if (replay && st.has_h && st.kv_len == C) {
        for (int64_t p = C; p < n_done; ++p) {
            const int32_t tok = p == C ? tokens[size_t(C)] : drafts[size_t(p - C - 1)];
            std::vector<const float*> h_in(ranks_.size());
            for (size_t r = 0; r < ranks_.size(); ++r) {
                RankState& rk = ranks_[r];
                h_in[r] = p == C ? h(r, slot)
                                 : static_cast<const float*>(rk.short_h.data()) + size_t(p - C - 1) * size_t(h_embd_);
            }
            StepPlan sp;
            sp.tokens = std::span(&tok, 1);
            sp.seqs = {{.state_slot = state_slot,
                        .first_token = 0,
                        .n_tokens = 1,
                        .start_pos = pos + (p - C),
                        .start_tok = p,
                        .kv_pages = pages}};
            const Status synced =
                run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
            if (!synced.ok())
                return make_error("MtpDraft::after_verify: n-gram sync at {} failed: {}", p, synced.error().message);
            st.kv_len = p + 1;
        }
    }

    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* rows = static_cast<const float*>(rk.short_h.data());
        if (L >= 2)
            gpu::copy_async(prev_h(r, slot), rows + size_t(L - 2) * size_t(h_embd_), h_bytes, *rk.stream);
        else if (st.has_h)
            gpu::copy_async(prev_h(r, slot), h(r, slot), h_bytes, *rk.stream);
        gpu::copy_async(h(r, slot), rows + size_t(L - 1) * size_t(h_embd_), h_bytes, *rk.stream);
    }
    st.has_prev = (L >= 2 || st.has_h);
    st.has_h = true;
    if (st.kv_len > n_done)
        st.kv_len = n_done;
    return {};
}

bool MtpDraft::draft(int slot, int64_t n_done, int64_t next_pos, int k, std::span<const int32_t> tokens,
                     KvPageTables pages, int state_slot, const kernels::SamplingParams& sampling,
                     std::vector<int32_t>& out, std::span<const ModelRuntime> rts) {
    out.clear();
    const float p_min = p_min_;
    if (!valid(slot) || !valid_rts(rts) || k < 1 || k > max_drafts_ || n_done < 1 || size_t(n_done) >= tokens.size())
        return false;
    Slot& st = slots_[size_t(slot)];

    // If the previous round accepted every draft (or ran a plain/n-gram step), catch up one MTP KV position.
    if (st.kv_len == n_done - 1 && st.has_prev) {
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r)
            h_in[r] = prev_h(r, slot);
        StepPlan cp;
        cp.tokens = tokens.subspan(size_t(n_done - 1), 1);
        cp.seqs = {{.state_slot = state_slot,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = next_pos - 1,
                    .start_tok = n_done - 1,
                    .kv_pages = pages}};
        if (run_step(cp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts).ok())
            st.kv_len = n_done;
    }
    if (st.kv_len != n_done)
        return false;

    for (int j = 0; j < k; ++j) {
        const int32_t tok = (j == 0) ? tokens[size_t(n_done)] : out[size_t(j - 1)];
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r)
            h_in[r] = (j == 0) ? h(r, slot) : static_cast<const float*>(ranks_[r].draft_h.data());
        StepPlan dp;
        dp.tokens = std::span(&tok, 1);
        dp.seqs = {{.state_slot = state_slot,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = next_pos + j,
                    .start_tok = n_done + j,
                    .kv_pages = pages}};
        auto* params = static_cast<kernels::SamplingParams*>(draft_params_->host());
        *params = sampling;
        params->step += uint64_t(j);
        SampleTarget sample{.params = static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                            .p = p_min > 0.0f ? static_cast<float*>(draft_p_->device_ptr()) : nullptr,
                            .cand_ids = cand_ids_ + size_t(j) * size_t(n_cand_),
                            .cand_q = cand_q_ + size_t(j) * size_t(n_cand_)};
        int32_t next_tok = 0;
        if (!run_step(dp, h_in, /*need_logits=*/true, /*write_draft_h=*/j + 1 < k, &next_tok, &sample, rts).ok()) {
            out.clear();
            return false;
        }
        st.kv_len = n_done + j + 1;
        // The MTP KV for this position stays valid even when the proposal is dropped.
        if (p_min > 0.0f && *static_cast<const float*>(draft_p_->host()) < p_min)
            break;
        out.push_back(next_tok);
    }
    return true;
}

Status MtpDraft::warm(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                      std::span<const ModelRuntime> rts) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::warm: {} runtimes for {} ranks", rts.size(), ranks_.size());
    std::vector<const float*> h_in(ranks_.size());
    for (size_t r = 0; r < ranks_.size(); ++r) {
        h_in[r] = zero_h ? static_cast<const float*>(ranks_[r].zero_h.data()) : ranks_[r].rank.model->h_nextn_ptr();
        if (h_in[r] == nullptr)
            return make_error("MtpDraft::warm: rank {} has no warm trunk hidden", r);
    }
    int32_t sampled = 0;
    if (!need_logits)
        return run_step(plan, h_in, /*need_logits=*/false, write_draft_h, nullptr, nullptr, rts,
                        /*allow_graph=*/false);
    auto* params = static_cast<kernels::SamplingParams*>(draft_params_->host());
    *params = kernels::SamplingParams{.temperature = 0.0f};
    const SampleTarget sample{.params = static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                              .cand_ids = cand_ids_,
                              .cand_q = cand_q_};
    return run_step(plan, h_in, /*need_logits=*/true, write_draft_h, &sampled, &sample, rts,
                    /*allow_graph=*/false);
}

} // namespace am::nemochonk
