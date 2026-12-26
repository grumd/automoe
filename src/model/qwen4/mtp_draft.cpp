#include "model/qwen4/mtp_draft.h"

#include "gpu/device.h"
#include "kernels/sampler.h"

#include <algorithm>
#include <format>
#include <thread>
#include <utility>

namespace am {

Result<std::unique_ptr<MtpDraft>> MtpDraft::create(std::vector<Rank> ranks, const DraftConfig& cfg) {
    if (ranks.empty() || ranks.size() > 2)
        return make_error("MtpDraft::create: expected 1 or 2 ranks, got {}", ranks.size());
    if (cfg.n_max < 1 || cfg.n_max > 8)
        return make_error("--spec mtp: {} drafts per round, expected 1..8", cfg.n_max);
    for (const Rank& r : ranks)
        if (r.model == nullptr)
            return make_error("MtpDraft::create: a rank has no model");
    if (!ranks[0].model->has_mtp())
        return make_error("--spec mtp: this checkpoint has no MTP block (nextn.* tensors)");
    auto out = std::unique_ptr<MtpDraft>(new MtpDraft());
    const Qwen4Config& c = ranks[0].model->config();
    out->models_ = std::move(ranks);
    out->hc_dim_ = int(size_t(c.hc_count) * size_t(c.n_embd));
    out->max_drafts_ = cfg.n_max;
    out->p_min_ = cfg.p_min;
    out->n_cand_ = std::min(kernels::kDraftCandidates, int(c.n_vocab));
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
    max_seqs_ = target.max_seqs;
    short_tokens_ = target.max_step_tokens;
    shared_rounds_ = target.shared_rounds;
    slots_.assign(size_t(max_seqs_), {});
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);
    ranks_.clear();
    ranks_.reserve(models_.size());
    for (size_t r = 0; r < models_.size(); ++r) {
        const Rank& rank = models_[r];
        gpu::Stream& stream = *target.streams[r];
        gpu::set_device(rank.device);
        AM_TRY(gpu::DeviceBuffer seq_h, gpu::DeviceBuffer::create(rank.device, size_t(max_seqs_) * h_bytes));
        AM_TRY(gpu::DeviceBuffer prev_h, gpu::DeviceBuffer::create(rank.device, size_t(max_seqs_) * h_bytes));
        AM_TRY(gpu::DeviceBuffer draft_in_h, gpu::DeviceBuffer::create(rank.device, size_t(max_seqs_) * h_bytes));
        AM_TRY(gpu::DeviceBuffer draft_h, gpu::DeviceBuffer::create(rank.device, size_t(max_seqs_) * h_bytes));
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
    AM_TRY(gpu::PinnedBuffer draft_id, gpu::PinnedBuffer::create(size_t(max_seqs_) * sizeof(int32_t)));
    draft_id_.emplace(std::move(draft_id));
    AM_TRY(gpu::PinnedBuffer draft_p, gpu::PinnedBuffer::create(size_t(max_seqs_) * sizeof(float)));
    draft_p_.emplace(std::move(draft_p));
    AM_TRY(gpu::PinnedBuffer draft_params,
           gpu::PinnedBuffer::create(size_t(max_seqs_) * sizeof(kernels::SamplingParams)));
    draft_params_.emplace(std::move(draft_params));
    const size_t n_cand = size_t(max_seqs_) * size_t(n_cand_);
    AM_TRY(gpu::PinnedBuffer step_cands, gpu::PinnedBuffer::create(n_cand * (sizeof(int32_t) + sizeof(float))));
    step_cand_ids_host_ = static_cast<const int32_t*>(step_cands.host());
    step_cand_q_host_ = reinterpret_cast<const float*>(step_cand_ids_host_ + n_cand);
    step_cand_ids_dev_ = static_cast<int32_t*>(step_cands.device_ptr());
    step_cand_q_dev_ = reinterpret_cast<float*>(step_cand_ids_dev_ + n_cand);
    step_cands_.emplace(std::move(step_cands));
    AM_TRY(gpu::DeviceBuffer draft_ws,
           gpu::DeviceBuffer::create(models_[0].device, kernels::draft_sample_workspace_bytes(max_seqs_, n_vocab_)));
    draft_ws_.emplace(std::move(draft_ws));
    return {};
}

Status MtpDraft::warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts) {
    // Prefill warms the MTP block's dense MMQ (T > 8) while the prefill workspace is mapped; decode warms MMVQ
    // (T = 1) and the draft sampler.
    const bool prefill = phase == WarmPhase::Prefill;
    const int n = prefill ? std::min(in.max_tokens, 32) : 1;
    StepPlan mp;
    mp.tokens = in.tokens.first(size_t(n));
    const std::span<const int32_t> first_page = in.kv_pages[0].first(1);
    mp.seqs = {{.state_slot = 0,
                .first_token = 0,
                .n_tokens = n,
                .start_pos = 0,
                .kv_pages = KvPageTables(&first_page, 1)}};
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
    return on_target_step_batch(std::span(&step, 1));
}

Status MtpDraft::on_target_step_batch(std::span<const TargetStep> steps) {
    if (steps.empty())
        return {};
    switch (steps.front().kind) {
    case TargetStep::Kind::Prefill:
        for (const TargetStep& step : steps)
            AM_CHECK(after_prefill(step.seq, *step.plan, step.cell, step.n_tokens, step.rts));
        return {};
    case TargetStep::Kind::Decode:
        return after_decode_batch(steps);
    case TargetStep::Kind::Accepted:
        return {}; // replay reads the committed target in Verify
    case TargetStep::Kind::Verify:
        return after_verify_batch(steps);
    }
    return {};
}

Proposal MtpDraft::propose(const DraftQuery& query, const DraftStaging& staging) {
    Proposal out{};
    propose_batch(std::span(&query, 1), std::span(&staging, 1), std::span(&out, 1));
    return out;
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
        key.side_pool_base[r] = kv.side_pool_base(0);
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
        rk.graphs.resize(size_t(max_seqs_) * graph_buckets_.size());
    }
}

Status MtpDraft::ensure_graph(int n_seqs, size_t bucket_idx, bool need_logits, std::span<const ModelRuntime> rts) {
    StepShape bucket_shape{};
    bucket_shape.n_seqs = n_seqs;
    bucket_shape.n_seq_tokens = 1;
    bucket_shape.max_context = graph_buckets_[bucket_idx];
    bucket_shape.all_logits = false;
    bucket_shape.position_table = false;
    bucket_shape.max_position = graph_buckets_[bucket_idx];
    float* const p_dev = p_min_ > 0.0f ? static_cast<float*>(draft_p_->device_ptr()) : nullptr;
    const size_t gidx = size_t(n_seqs - 1) * graph_buckets_.size() + bucket_idx;
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        std::optional<gpu::Graph>& slot = need_logits ? rk.graphs[gidx].draft : rk.graphs[gidx].catchup;
        if (slot.has_value())
            continue;
        gpu::set_device(rk.rank.device);
        gpu::Graph::begin_capture(*rk.stream);
        auto enqueued = rk.rank.model->enqueue_mtp(bucket_shape, static_cast<const float*>(rk.draft_in_h.data()),
                                                   rts[r], rk.stream->get(), need_logits,
                                                   need_logits ? static_cast<float*>(rk.draft_h.data()) : nullptr);
        if (enqueued && r == 0 && need_logits) {
            kernels::sample_draft(enqueued.value(), n_seqs, n_vocab_,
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
                          int32_t* out_tokens, const SampleTarget* sample, std::span<const ModelRuntime> rts,
                          bool allow_graph) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::run_step: {} runtimes for {} ranks", rts.size(), ranks_.size());
    if (h_in.size() != ranks_.size())
        return make_error("MtpDraft::run_step: {} h inputs for {} ranks", h_in.size(), ranks_.size());
    const bool need_moe = !ranks_[0].rank.model->spec().moe_layers.empty();
    for (const ModelRuntime& rt : rts)
        if ((need_moe && rt.moe == nullptr) || rt.kv.empty() || rt.states == nullptr)
            return make_error("MtpDraft::run_step: a runtime has no kv, states or (for MoE) moe");
    if (sample != nullptr && (sample->params == nullptr || sample->cand_ids == nullptr || sample->cand_q == nullptr))
        return make_error("MtpDraft::run_step: a sample target is missing params or candidate buffers");

    const int n_seqs = int(plan.seqs.size());
    const bool uniform_one = n_seqs >= 1 && n_seqs <= max_seqs_ && int(plan.tokens.size()) == n_seqs &&
                             !plan.all_logits &&
                             std::ranges::all_of(plan.seqs, [](const SeqSlice& s) { return s.n_tokens == 1; });
    bool graph_eligible = allow_graph && uniform_one &&
                          (!need_logits || (out_tokens != nullptr && sample != nullptr &&
                                            sample->params == draft_params_->device_ptr() &&
                                            sample->cand_ids == step_cand_ids_dev_ &&
                                            sample->cand_q == step_cand_q_dev_ &&
                                            (sample->p == nullptr || sample->p == draft_p_->device_ptr()) &&
                                            (sample->p != nullptr) == (p_min_ > 0.0f)));

    std::array<StepShape, 2> shapes{};
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        if (rts[r].moe != nullptr) {
            rts[r].moe->set_decode_use_cpu(false);
            rts[r].moe->set_prefill_streamed(false);
        }
        AM_TRY(shapes[r], rk.rank.model->prepare_mtp(plan, rts[r], need_logits));
        if (shapes[r].position_table || shapes[r].staging_set != 0)
            graph_eligible = false;
    }

    const int64_t reserved_ctx = models_[0].model->reserved_max_context();
    if (graph_eligible && reserved_ctx > 0 && shapes[0].max_context <= reserved_ctx) {
        sync_graph_key(rts);
        const size_t bucket_idx =
            (graph_buckets_.size() > 1 && shapes[0].max_context > graph_buckets_[0]) ? size_t(1) : size_t(0);
        AM_CHECK(ensure_graph(n_seqs, bucket_idx, need_logits, rts));
        const size_t h_bytes = size_t(n_seqs) * size_t(hc_dim_) * sizeof(float);
        const size_t gidx = size_t(n_seqs - 1) * graph_buckets_.size() + bucket_idx;
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            if (h_in[r] != rk.draft_in_h.data())
                gpu::copy_async(rk.draft_in_h.data(), h_in[r], h_bytes, *rk.stream);
            gpu::Graph& graph = need_logits ? *rk.graphs[gidx].draft : *rk.graphs[gidx].catchup;
            graph.launch(*rk.stream, 1);
            rk.rank.model->fence_staging(rk.stream->get());
        }
        if (need_logits && out_tokens != nullptr) {
            for (RankState& rk : ranks_)
                rk.stream->sync();
            std::copy_n(static_cast<const int32_t*>(draft_id_->host()), size_t(n_seqs), out_tokens);
        }
        return {};
    }

    auto launch = [&](size_t r) -> Status {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        float* h_out = write_draft_h ? static_cast<float*>(rk.draft_h.data()) : nullptr;
        auto logits = rk.rank.model->enqueue_mtp(shapes[r], h_in[r], rts[r], rk.stream->get(), need_logits, h_out);
        if (!logits) {
            rk.rank.model->fence_staging(rk.stream->get());
            return logits.error();
        }
        if (r == 0 && need_logits && out_tokens != nullptr) {
            auto* id = static_cast<int32_t*>(draft_id_->device_ptr());
            if (sample != nullptr)
                kernels::sample_draft(logits.value(), n_seqs, n_vocab_, sample->params, id, sample->p, sample->cand_ids,
                                      sample->cand_q, n_cand_, draft_ws_->data(), draft_ws_->bytes(), rk.stream->get());
            else
                kernels::sample_greedy(logits.value(), n_seqs, n_vocab_, id, rk.stream->get());
        }
        rk.rank.model->fence_staging(rk.stream->get());
        return {};
    };
    Status st0;
    if (ranks_.size() == 2) {
        Status st1;
        std::thread t1([&] { st1 = launch(1); });
        st0 = launch(0);
        t1.join();
        if (st0.ok() && !st1.ok())
            st0 = std::move(st1);
    } else {
        st0 = launch(0);
    }
    if (need_logits && out_tokens != nullptr)
        for (RankState& rk : ranks_)
            rk.stream->sync();
    AM_CHECK(st0);
    if (need_logits && out_tokens != nullptr)
        std::copy_n(static_cast<const int32_t*>(draft_id_->host()), size_t(n_seqs), out_tokens);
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

    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);
    const bool had_h = slots_[size_t(slot)].has_h;
    std::vector<const float*> h_first(ranks_.size());
    std::vector<const float*> h_rest(ranks_.size());
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* res = rk.rank.model->residual_ptr();
        if (had_h)
            gpu::copy_async(rk.draft_h.data(), h(r, slot), h_bytes, *rk.stream);
        h_first[r] = (start > 0 && had_h) ? static_cast<const float*>(rk.draft_h.data())
                                          : static_cast<const float*>(rk.zero_h.data());
        if (n >= 2)
            gpu::copy_async(prev_h(r, slot), res + size_t(n - 2) * hc_dim_, h_bytes, *rk.stream);
        else if (had_h)
            gpu::copy_async(prev_h(r, slot), rk.draft_h.data(), h_bytes, *rk.stream);
        gpu::copy_async(h(r, slot), res + size_t(n - 1) * hc_dim_, h_bytes, *rk.stream);
        if (n > 1) {
            if (n <= short_tokens_) {
                gpu::copy_async(rk.short_h.data(), res, size_t(n - 1) * h_bytes, *rk.stream);
                h_rest[r] = static_cast<const float*>(rk.short_h.data());
            } else {
                h_rest[r] = res;
            }
        }
    }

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
                h_piece[r] = h_rest[r] + size_t(off - 1) * size_t(hc_dim_);
            AM_CHECK(run_step(p2, h_piece, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts,
                              /*allow_graph=*/false));
            off += len;
        }
    }

    Slot& st = slots_[size_t(slot)];
    st.kv_len = start_tok + n;
    st.has_h = true;
    st.has_prev = (n >= 2 || had_h);
    return {};
}

Status MtpDraft::after_decode_batch(std::span<const TargetStep> steps) {
    const std::span<const ModelRuntime> rts = steps.front().rts;
    if (!valid_rts(rts))
        return make_error("MtpDraft::after_decode_batch: {} runtimes for {} ranks", rts.size(), ranks_.size());
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);

    // Preserve the trunk residuals before any MTP step overwrites the shared fixed decode residual buffer.
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* base = rk.rank.model->decode_residual_ptr();
        auto* dst = static_cast<float*>(rk.short_h.data());
        for (size_t i = 0; i < steps.size(); ++i)
            gpu::copy_async(dst + i * size_t(hc_dim_), base + size_t(steps[i].row) * size_t(hc_dim_), h_bytes,
                            *rk.stream);
    }

    // 1. Batched catch-up for any sequence 1 token behind (kv_len + 1 == cell).
    std::vector<size_t> catch_idx;
    for (size_t i = 0; i < steps.size(); ++i) {
        const TargetStep& s = steps[i];
        if (!valid(s.seq))
            continue;
        const Slot& st = slots_[size_t(s.seq)];
        if (st.has_h && st.has_prev && s.cell >= 1 && st.kv_len + 1 == s.cell)
            catch_idx.push_back(i);
    }
    if (!catch_idx.empty()) {
        std::vector<int32_t> toks;
        toks.reserve(catch_idx.size());
        StepPlan sp;
        sp.seqs.reserve(catch_idx.size());
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            auto* dst = static_cast<float*>(rk.draft_in_h.data());
            for (size_t m = 0; m < catch_idx.size(); ++m)
                gpu::copy_async(dst + m * size_t(hc_dim_), prev_h(r, steps[catch_idx[m]].seq), h_bytes, *rk.stream);
            h_in[r] = dst;
        }
        for (size_t m = 0; m < catch_idx.size(); ++m) {
            const TargetStep& s = steps[catch_idx[m]];
            toks.push_back(s.tokens[size_t(s.cell - 1)]);
            sp.seqs.push_back({.state_slot = s.state_slot,
                               .first_token = int(m),
                               .n_tokens = 1,
                               .start_pos = s.pos - 1,
                               .start_tok = s.cell - 1,
                               .kv_pages = s.kv_pages});
        }
        sp.tokens = toks;
        AM_CHECK(run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));
        for (size_t idx : catch_idx)
            slots_[size_t(steps[idx].seq)].kv_len = steps[idx].cell;
    }

    // 2. Batched 1-token MTP advance for any sequence with kv_len == cell (keeps MTP KV synced across plain steps).
    std::vector<size_t> adv_idx;
    for (size_t i = 0; i < steps.size(); ++i) {
        const TargetStep& s = steps[i];
        if (!valid(s.seq))
            continue;
        const Slot& st = slots_[size_t(s.seq)];
        if (st.has_h && st.kv_len == s.cell)
            adv_idx.push_back(i);
    }
    if (!adv_idx.empty()) {
        std::vector<int32_t> toks;
        toks.reserve(adv_idx.size());
        StepPlan sp;
        sp.seqs.reserve(adv_idx.size());
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            auto* dst = static_cast<float*>(rk.draft_in_h.data());
            for (size_t m = 0; m < adv_idx.size(); ++m)
                gpu::copy_async(dst + m * size_t(hc_dim_), h(r, steps[adv_idx[m]].seq), h_bytes, *rk.stream);
            h_in[r] = dst;
        }
        for (size_t m = 0; m < adv_idx.size(); ++m) {
            const TargetStep& s = steps[adv_idx[m]];
            toks.push_back(s.tokens[size_t(s.cell)]);
            sp.seqs.push_back({.state_slot = s.state_slot,
                               .first_token = int(m),
                               .n_tokens = 1,
                               .start_pos = s.pos,
                               .start_tok = s.cell,
                               .kv_pages = s.kv_pages});
        }
        sp.tokens = toks;
        AM_CHECK(run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));
        for (size_t idx : adv_idx)
            slots_[size_t(steps[idx].seq)].kv_len = steps[idx].cell + 1;
    }

    // 3. Move residual history forward for every sequence in the batch from the preserved snapshot in short_h.
    for (size_t i = 0; i < steps.size(); ++i) {
        const TargetStep& s = steps[i];
        if (!valid(s.seq))
            continue;
        Slot& st = slots_[size_t(s.seq)];
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            const float* res = static_cast<const float*>(rk.short_h.data()) + i * size_t(hc_dim_);
            if (st.has_h)
                gpu::copy_async(prev_h(r, s.seq), h(r, s.seq), h_bytes, *rk.stream);
            gpu::copy_async(h(r, s.seq), res, h_bytes, *rk.stream);
        }
        st.has_prev = st.has_h;
        st.has_h = true;
    }
    return {};
}

Status MtpDraft::after_verify_batch(std::span<const TargetStep> steps) {
    const std::span<const ModelRuntime> rts = steps.front().rts;
    if (!valid_rts(rts))
        return make_error("MtpDraft::after_verify_batch: {} runtimes for {} ranks", rts.size(), ranks_.size());
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);

    const bool any_replay = std::ranges::any_of(steps, [this](const TargetStep& s) {
        return valid(s.seq) && s.source != this;
    });
    if (any_replay) {
        // Snapshot the verify window residuals before replay's MTP steps overwrite decode_residual_ptr().
        const int total_rows = steps.front().batch_rows * steps.front().n_tokens;
        if (total_rows > short_tokens_)
            return make_error("MtpDraft::after_verify_batch: {} verify rows exceed short_h ({})", total_rows,
                              short_tokens_);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            gpu::copy_async(rk.short_h.data(), rk.rank.model->decode_residual_ptr(), size_t(total_rows) * h_bytes,
                            *rk.stream);
        }
    }
    const auto res_base = [&](size_t r) -> const float* {
        return any_replay ? static_cast<const float*>(ranks_[r].short_h.data())
                          : ranks_[r].rank.model->decode_residual_ptr();
    };

    // 1. Replay tokens committed by another drafter (n-gram) or a padded 0-draft slot BEFORE residual history moves.
    for (const TargetStep& s : steps) {
        if (!valid(s.seq))
            continue;
        const bool replay = s.source != this;
        if (!replay)
            continue;
        Slot& st = slots_[size_t(s.seq)];
        const int64_t C = s.cell;
        const int L = s.n_accepted;
        const int64_t n_done = C + L;
        if (st.has_h && st.has_prev && C >= 1 && st.kv_len + 1 == C) {
            const int32_t tok = s.tokens[size_t(C - 1)];
            std::vector<const float*> h_in(ranks_.size());
            for (size_t r = 0; r < ranks_.size(); ++r)
                h_in[r] = prev_h(r, s.seq);
            StepPlan sp;
            sp.tokens = std::span(&tok, 1);
            sp.seqs = {{.state_slot = s.state_slot,
                        .first_token = 0,
                        .n_tokens = 1,
                        .start_pos = s.pos - 1,
                        .start_tok = C - 1,
                        .kv_pages = s.kv_pages}};
            AM_CHECK(run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));
            st.kv_len = C;
        }
        if (st.has_h && st.kv_len == C) {
            const size_t row_off = size_t(s.row) * size_t(s.n_tokens) * size_t(hc_dim_);
            for (int64_t p = C; p < n_done; ++p) {
                const int32_t tok = p == C ? s.tokens[size_t(C)] : s.drafts[size_t(p - C - 1)];
                std::vector<const float*> h_in(ranks_.size());
                for (size_t r = 0; r < ranks_.size(); ++r) {
                    const float* seq_res = res_base(r) + row_off;
                    h_in[r] = p == C ? h(r, s.seq) : seq_res + size_t(p - C - 1) * size_t(hc_dim_);
                }
                StepPlan sp;
                sp.tokens = std::span(&tok, 1);
                sp.seqs = {{.state_slot = s.state_slot,
                            .first_token = 0,
                            .n_tokens = 1,
                            .start_pos = s.pos + (p - C),
                            .start_tok = p,
                            .kv_pages = s.kv_pages}};
                AM_CHECK(run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));
                st.kv_len = p + 1;
            }
        }
    }

    // 2. Copy each sequence's committed residuals from its verify window [row * W .. row * W + L - 1].
    for (const TargetStep& s : steps) {
        if (!valid(s.seq))
            continue;
        Slot& st = slots_[size_t(s.seq)];
        const int L = s.n_accepted;
        const int64_t n_done = s.cell + L;
        const size_t row_off = size_t(s.row) * size_t(s.n_tokens) * size_t(hc_dim_);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            const float* seq_res = res_base(r) + row_off;
            if (L >= 2)
                gpu::copy_async(prev_h(r, s.seq), seq_res + size_t(L - 2) * size_t(hc_dim_), h_bytes, *rk.stream);
            else if (st.has_h)
                gpu::copy_async(prev_h(r, s.seq), h(r, s.seq), h_bytes, *rk.stream);
            gpu::copy_async(h(r, s.seq), seq_res + size_t(L - 1) * size_t(hc_dim_), h_bytes, *rk.stream);
        }
        st.has_prev = (L >= 2 || st.has_h);
        st.has_h = true;
        if (st.kv_len > n_done)
            st.kv_len = n_done;
    }
    return {};
}

void MtpDraft::propose_batch(std::span<const DraftQuery> queries, std::span<const DraftStaging> stagings,
                             std::span<Proposal> out) {
    const size_t n = queries.size();
    for (size_t i = 0; i < n; ++i)
        out[i] = {};
    if (n == 0)
        return;

    const std::span<const ModelRuntime> rts = queries.front().rts;
    if (!valid_rts(rts)) {
        for (size_t i = 0; i < n; ++i)
            out[i] = {.n = 0, .outcome = DraftOutcome::Failed};
        return;
    }

    std::vector<size_t> ready_idx;
    std::vector<int> want_k(n, 0);
    std::vector<KvPageTables> seq_pages(n);
    ready_idx.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const DraftQuery& q = queries[i];
        if (!ready(q.seq)) {
            out[i] = {.n = 0, .outcome = DraftOutcome::NotReady};
            continue;
        }
        const int k = std::min(max_drafts_, q.max_k);
        if (k < 1 || q.n_done < 1 || size_t(q.n_done) >= q.tokens.size())
            continue;
        const KvPageTables pages = q.map_cells(q.n_done + k + 1);
        if (pages.empty())
            continue;
        want_k[i] = k;
        seq_pages[i] = pages;
        ready_idx.push_back(i);
    }
    if (ready_idx.empty())
        return;

    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);

    // 1. Batched 1-token catch-up for sequences whose previous verify accepted every draft (kv_len == n_done - 1).
    std::vector<size_t> catch_idx;
    for (size_t idx : ready_idx) {
        const DraftQuery& q = queries[idx];
        const Slot& st = slots_[size_t(q.seq)];
        if (st.kv_len == q.n_done - 1 && st.has_prev)
            catch_idx.push_back(idx);
    }
    if (!catch_idx.empty()) {
        std::vector<int32_t> toks;
        toks.reserve(catch_idx.size());
        StepPlan cp;
        cp.seqs.reserve(catch_idx.size());
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            auto* dst = static_cast<float*>(rk.draft_in_h.data());
            for (size_t m = 0; m < catch_idx.size(); ++m)
                gpu::copy_async(dst + m * size_t(hc_dim_), prev_h(r, queries[catch_idx[m]].seq), h_bytes, *rk.stream);
            h_in[r] = dst;
        }
        for (size_t m = 0; m < catch_idx.size(); ++m) {
            const size_t idx = catch_idx[m];
            const DraftQuery& q = queries[idx];
            toks.push_back(q.tokens[size_t(q.n_done - 1)]);
            cp.seqs.push_back({.state_slot = q.state_slot,
                               .first_token = int(m),
                               .n_tokens = 1,
                               .start_pos = q.next_pos - 1,
                               .start_tok = q.n_done - 1,
                               .kv_pages = seq_pages[idx]});
        }
        cp.tokens = toks;
        if (run_step(cp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts).ok()) {
            for (size_t idx : catch_idx)
                slots_[size_t(queries[idx].seq)].kv_len = queries[idx].n_done;
        }
    }

    // 2. Collect sequences whose MTP KV is synced at n_done.
    std::vector<size_t> active;
    active.reserve(ready_idx.size());
    int max_k_batch = 0;
    for (size_t idx : ready_idx) {
        const DraftQuery& q = queries[idx];
        if (slots_[size_t(q.seq)].kv_len != q.n_done) {
            out[idx] = {.n = 0, .outcome = DraftOutcome::Failed};
            continue;
        }
        active.push_back(idx);
        max_k_batch = std::max(max_k_batch, want_k[idx]);
    }
    if (active.empty())
        return;

    std::vector<std::vector<int32_t>> drafted(n);
    std::vector<int> prev_row(n, -1);
    std::vector<size_t> still_active = active;
    std::vector<size_t> step_seqs;
    std::vector<size_t> next_active;
    std::vector<int32_t> step_toks;
    std::vector<int32_t> sampled_toks;
    const float p_min = p_min_;
    auto* params_host = static_cast<kernels::SamplingParams*>(draft_params_->host());
    const auto* probs_host = static_cast<const float*>(draft_p_->host());

    for (int j = 0; j < max_k_batch && !still_active.empty(); ++j) {
        step_seqs.clear();
        for (size_t idx : still_active)
            if (j < want_k[idx])
                step_seqs.push_back(idx);
        if (step_seqs.empty())
            break;

        const size_t M = step_seqs.size();
        std::vector<const float*> h_in(ranks_.size());
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RankState& rk = ranks_[r];
            gpu::set_device(rk.rank.device);
            auto* dst = static_cast<float*>(rk.draft_in_h.data());
            const auto* src_draft = static_cast<const float*>(rk.draft_h.data());
            for (size_t m = 0; m < M; ++m) {
                const size_t idx = step_seqs[m];
                const float* src = (j == 0) ? h(r, queries[idx].seq) : src_draft + size_t(prev_row[idx]) * size_t(hc_dim_);
                gpu::copy_async(dst + m * size_t(hc_dim_), src, h_bytes, *rk.stream);
            }
            h_in[r] = dst;
        }

        step_toks.resize(M);
        StepPlan dp;
        dp.seqs.reserve(M);
        for (size_t m = 0; m < M; ++m) {
            const size_t idx = step_seqs[m];
            const DraftQuery& q = queries[idx];
            step_toks[m] = (j == 0) ? q.tokens[size_t(q.n_done)] : drafted[idx].back();
            dp.seqs.push_back({.state_slot = q.state_slot,
                               .first_token = int(m),
                               .n_tokens = 1,
                               .start_pos = q.next_pos + j,
                               .start_tok = q.n_done + j,
                               .kv_pages = seq_pages[idx]});
            params_host[m] = q.sampling;
            params_host[m].step += uint64_t(j);
        }
        dp.tokens = step_toks;

        const SampleTarget sample{.params = static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                                  .p = p_min > 0.0f ? static_cast<float*>(draft_p_->device_ptr()) : nullptr,
                                  .cand_ids = step_cand_ids_dev_,
                                  .cand_q = step_cand_q_dev_};
        sampled_toks.resize(M);
        const bool need_h_out = (j + 1 < max_k_batch);
        if (!run_step(dp, h_in, /*need_logits=*/true, need_h_out, sampled_toks.data(), &sample, rts).ok()) {
            for (size_t idx : active)
                out[idx] = {.n = 0, .outcome = DraftOutcome::Failed};
            return;
        }

        next_active.clear();
        for (size_t m = 0; m < M; ++m) {
            const size_t idx = step_seqs[m];
            const DraftQuery& q = queries[idx];
            slots_[size_t(q.seq)].kv_len = q.n_done + j + 1;
            prev_row[idx] = int(m);
            if (p_min > 0.0f && probs_host[m] < p_min)
                continue;
            const int32_t tok = sampled_toks[m];
            drafted[idx].push_back(tok);
            const size_t cand_off = m * size_t(n_cand_);
            stage_draft(stagings[idx], j, tok, step_cand_ids_host_ + cand_off, step_cand_q_host_ + cand_off, n_cand_);
            next_active.push_back(idx);
        }
        still_active.swap(next_active);
    }

    for (size_t idx : active) {
        if (drafted[idx].empty())
            out[idx] = {.n = 0, .outcome = DraftOutcome::Gated};
        else
            out[idx] = {.n = int(drafted[idx].size()), .outcome = DraftOutcome::Proposed};
    }
}

Status MtpDraft::warm(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                      std::span<const ModelRuntime> rts) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::warm: {} runtimes for {} ranks", rts.size(), ranks_.size());
    std::vector<const float*> h_in(ranks_.size());
    for (size_t r = 0; r < ranks_.size(); ++r)
        h_in[r] = zero_h ? static_cast<const float*>(ranks_[r].zero_h.data()) : ranks_[r].rank.model->residual_ptr();
    int32_t sampled = 0;
    if (!need_logits)
        return run_step(plan, h_in, /*need_logits=*/false, write_draft_h, nullptr, nullptr, rts, /*allow_graph=*/false);
    auto* params = static_cast<kernels::SamplingParams*>(draft_params_->host());
    *params = kernels::SamplingParams{.temperature = 0.0f};
    const SampleTarget sample{.params = static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                              .cand_ids = step_cand_ids_dev_,
                              .cand_q = step_cand_q_dev_};
    return run_step(plan, h_in, /*need_logits=*/true, write_draft_h, &sampled, &sample, rts, /*allow_graph=*/false);
}

} // namespace am
