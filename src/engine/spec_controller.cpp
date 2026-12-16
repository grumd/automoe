#include "engine/engine_internal.h"

#include "model/qwen4/mtp_draft.h"
#include "model/qwen4/qwen4.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace am {

using namespace engine_detail;

namespace engine_detail {

struct SpecState {
    std::optional<MtpDraft> mtp;
};

void SpecStateDeleter::operator()(SpecState* p) const {
    delete p;
}

} // namespace engine_detail

Status Engine::Impl::init_mtp_drafter(int cap, int decode_max_tok) {
    if (!use_mtp)
        return {};
    if (!spec)
        spec.reset(new SpecState());
    std::vector<MtpDraft::Rank> views;
    views.reserve(ranks.size());
    for (Rank& rk : ranks) {
        auto* q4 = dynamic_cast<Qwen4*>(rk.model.get());
        if (q4 == nullptr)
            return make_error("--spec mtp: loaded model does not support Qwen4 MTP drafting");
        views.push_back({.model = q4, .stream = &*rk.stream, .device = rk.device});
    }
    AM_TRY(MtpDraft draft, MtpDraft::create(std::move(views), cap, decode_max_tok, std::max(1, mtp_k)));
    spec->mtp.emplace(std::move(draft));
    return {};
}

Status Engine::Impl::mtp_warm_up_prefill(const StepPlan& mp) {
    if (!use_mtp || !spec || !spec->mtp)
        return {};
    return spec->mtp->warm_up(mp, /*zero_h=*/false, /*need_logits=*/false, /*write_draft_h=*/false, draft_runtimes());
}

Status Engine::Impl::mtp_warm_up_decode(const StepPlan& mp) {
    if (!use_mtp || !spec || !spec->mtp)
        return {};
    return spec->mtp->warm_up(mp, /*zero_h=*/true, /*need_logits=*/true, /*write_draft_h=*/true, draft_runtimes());
}

Status Engine::Impl::mtp_after_prefill(Sequence& s, const StepPlan& plan_arg, int64_t start, int n) {
    if (!use_mtp || s.mtp_slot < 0 || !spec || !spec->mtp)
        return {};
    std::vector<ModelRuntime> rts = draft_runtimes();
    return spec->mtp->after_prefill(s.mtp_slot, plan_arg, start, n, rts);
}

void Engine::Impl::mtp_after_decode(Sequence& s) {
    if (use_mtp && s.mtp_slot >= 0 && spec && spec->mtp)
        spec->mtp->invalidate(s.mtp_slot);
}

void Engine::Impl::spec_on_admit(Sequence& s, int cached_tokens) {
    s.spec_stats = spec_stats.fresh();
    if (use_mtp && s.cache_this_request && spec && spec->mtp)
        s.mtp_slot = spec->mtp->acquire(cached_tokens);
    if (s.cache_this_request)
        s.draft_slot = drafts.admit(cached_tokens);
}

void Engine::Impl::spec_on_finish(Sequence& s) {
    if (spec && spec->mtp && s.mtp_slot >= 0) {
        spec->mtp->release(s.mtp_slot);
        s.mtp_slot = -1;
    }
    drafts.finish(s.draft_slot);
    s.draft_slot = -1;
}

Result<int> Engine::Impl::run_verify_step(Sequence& s, std::span<const int32_t> window, double& out_ms) {
    const int W = int(window.size()) + 1;
    step_tokens.clear();
    step_tokens.push_back(s.tokens[size_t(s.n_done)]);
    step_tokens.insert(step_tokens.end(), window.begin(), window.end());
    // A table request stages every verify cell's position and the block-first tuple for its indexer block. Text
    // (empty prompt_positions) keeps the old path: no table, rope_neox, null pool positions.
    std::vector<int32_t> positions;
    std::vector<int32_t> pool_positions;
    if (!s.prompt_positions.empty()) {
        const int ratio = std::max(1, r0().model->spec().kv.compress_ratio);
        positions.resize(size_t(4 * W));
        pool_positions.resize(size_t(4 * W));
        for (int j = 0; j < W; ++j) {
            const int64_t cell = s.n_done + j;
            const auto p4 = s.pos4_of_cell(cell);
            const auto b4 = s.pos4_of_cell((cell / ratio) * ratio);
            std::copy(p4.begin(), p4.end(), positions.begin() + 4 * j);
            std::copy(b4.begin(), b4.end(), pool_positions.begin() + 4 * j);
        }
    }
    step_prev.resize(size_t(n_prev));
    step_plan.tokens = step_tokens;
    step_plan.all_logits = true;
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = W,
                       .start_pos = s.next_pos,
                       .start_tok = s.n_done,
                       .positions = positions,
                       .pool_positions = pool_positions,
                       .kv_pages = s.pages,
                       .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data())}};

    const bool async_ple = ple_rows.has_value();
    if (async_ple) {
        if (Status st = drain_ple_ahead(); !st)
            log_warn("engine: PLE read-ahead drain failed: {}", st.error().message);
    }
    const Stopwatch sw;
    const uint64_t seq = ++ple_seq;
    const uint64_t wait_seq = async_ple ? seq : 0;
    std::vector<ModelRuntime> rts;
    rts.reserve(ranks.size());
    StepShape shape{};
    for (size_t r = 0; r < ranks.size(); ++r) {
        rts.push_back(runtime(r, wait_seq, nullptr, /*verify=*/true));
        AM_TRY(const StepShape sh, ranks[r].model->prepare(step_plan, rts[r]));
        if (r == 0)
            shape = sh;
    }
    params_host[0] = sampling_of(s);
    spec_slot_host[0] = s.slot;

    const bool active_tuner = has_cpu_pools() && tune_decode.load(std::memory_order_acquire) && dump_dir.empty();
    float chosen_share = decode_share_cfg.load(std::memory_order_acquire);
    if (active_tuner) {
        const std::optional<float> arm = share_tuner_for(1, W).arm();
        chosen_share = arm.has_value() ? *arm : -1.0f;
    }
    const bool use_cpu = has_cpu_pools() && chosen_share >= 0.0f && dump_dir.empty();
    if (has_moe()) {
        for (Rank& rk : ranks)
            rk.moe->set_prefill_streamed(false);
        if (use_cpu && chosen_share != applied_decode_share) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.moe->set_decode_fetch_share(chosen_share, rk.stream->get());
            }
            applied_decode_share = chosen_share;
        }
        for (Rank& rk : ranks)
            rk.moe->begin_decode_step(seq, use_cpu);
    }

    Status enqueued;
    // A table verify step runs eagerly: the captured graph has pool_pos null and would rotate at a cell.
    const bool graphed =
        use_graphs && W >= 2 && W <= verify_max_w && !r0().verify_graphs.empty() && !shape.position_table;
    if (graphed) {
        const size_t bucket = graph_bucket_for(shape);
        launch_graph_ranks(seq, [&](size_t r) -> gpu::Graph& {
            Rank& rk = ranks[r];
            return (use_cpu && !rk.verify_split_graphs.empty()) ? rk.verify_split_graphs[size_t(W - 2)][bucket]
                                                                : rk.verify_graphs[size_t(W - 2)][bucket];
        });
    } else {
        const StepShape launch_shape = shape.position_table ? shape : verify_shape(W, plan.max_context);
        enqueued = launch_eager_ranks(launch_shape, use_cpu,
                                      [&](size_t r, const StepShape& sh) { return enqueue_verify(r, sh, rts[r]); });
    }
    record_step_done();
    Status ple_io;
    if (async_ple)
        ple_io = ple_rows->wait_async(kPleWatchdogTimeout);
    sync_step_done();
    AM_CHECK(enqueued);
    AM_CHECK(ple_io);

    const int L = std::clamp(spec_n_acc_host[0], 1, W);
    if (ranks.size() == 2 && ranks[1].states && ranks[1].verify_scratch) {
        Rank& r1 = ranks[1];
        gpu::set_device(r1.device);
        const int32_t pair[2] = {s.slot, L};
        auto* dev_pair = static_cast<int32_t*>(r1.spec_commit->data());
        gpu::copy_async(dev_pair, pair, sizeof(pair), *r1.stream);
        r1.states->commit(dev_pair, dev_pair + 1, 1, W, *r1.verify_scratch, *r1.stream);
        r1.stream->sync();
    }
    out_ms = sw.elapsed_ms();
    if (active_tuner) {
        ShareTuner& st = share_tuner_for(1, W);
        if (st.observe_step(out_ms)) {
            const auto cur = st.current();
            log_info("autotune: verify (W={}) -> {}", W,
                     cur ? std::format("split share {:.2f}", *cur) : std::string("plain (GPU-only)"));
        }
    }
    return L;
}

void Engine::Impl::spec_decode_single(Sequence& s) {
    const int rem_gen = s.request.max_tokens - s.n_generated;
    const int rem_ctx = plan.max_context - int(s.n_done) - 1;
    const int max_k = std::min({verify_max_w - 1, rem_gen - 1, rem_ctx});

    // The drafter that proposes writes its rows straight into the verify staging.
    const DraftStaging staging = draft_staging();
    int n_drafts = 0;
    int source = -1; // s.spec_stats.by_drafter index of the drafter that staged the drafts
    int ngram_match = 0;
    const auto stats_of = [&](int index) -> DraftStats& { return s.spec_stats.by_drafter[size_t(index)]; };

    if (use_ngram && max_k >= 1) {
        const Stopwatch draft_sw;
        SuffixDrafter::Proposal prop = s.drafter.propose(max_k);
        const int nk = draft_policy.choose(int(prop.drafts.size()), prop.match_len);
        if (nk > 0) {
            for (int j = 0; j < nk; ++j)
                stage_one_hot(staging, j, prop.drafts[size_t(j)]);
            n_drafts = nk;
            source = stats_ngram;
            ngram_match = prop.match_len;
        }
        stats_of(stats_ngram).draft_ms += draft_sw.elapsed_ms();
    }
    const bool from_ngram = source >= 0 && source == stats_ngram;

    const Stopwatch round_sw;
    std::vector<ModelRuntime> rts;
    if ((use_mtp && s.mtp_slot >= 0) || s.draft_slot >= 0)
        rts = draft_runtimes();
    MtpDraft::Proposal proposal;
    if (n_drafts == 0 && use_mtp && s.mtp_slot >= 0 && max_k >= 1 && spec && spec->mtp) {
        DraftStats& ds = stats_of(stats_mtp);
        if (!spec->mtp->ready(s.mtp_slot)) {
            ++ds.not_ready;
        } else {
            const int mk = std::min(mtp_k, max_k);
            if (grow_pages(s, s.n_done + mk + 1)) {
                const Stopwatch draft_sw;
                const bool drafted = spec->mtp->draft(s.mtp_slot, s.n_done, s.next_pos, mk, s.tokens, s.pages, s.slot,
                                                      sampling_of(s), mtp_p_min, proposal, rts);
                ds.draft_ms += draft_sw.elapsed_ms();
                if (drafted && proposal.tokens.empty()) {
                    ++ds.gated;
                } else if (drafted) {
                    n_drafts = int(proposal.tokens.size());
                    for (int j = 0; j < n_drafts; ++j) {
                        const size_t row = size_t(j) * size_t(proposal.n_cand);
                        stage_draft(staging, j, proposal.tokens[size_t(j)], proposal.cand_ids + row,
                                    proposal.cand_q + row, proposal.n_cand);
                    }
                    source = stats_mtp;
                } else {
                    ++ds.failed;
                }
            }
        }
    }
    const Drafter* family_source = nullptr;
    if (n_drafts == 0 && s.draft_slot >= 0) {
        const DraftQuery query{.seq = s.draft_slot,
                               .state_slot = s.slot,
                               .n_done = s.n_done,
                               .next_pos = s.next_pos,
                               .max_k = max_k,
                               .tokens = s.tokens,
                               .sampling = sampling_of(s),
                               .rts = rts,
                               .map_cells = [&](int64_t end) {
                                   return grow_pages(s, end) ? std::span<const int32_t>(s.pages)
                                                             : std::span<const int32_t>{};
                               }};
        const DraftArbiter::Round round = drafts.propose(query, staging, s.spec_stats);
        if (round.n > 0) {
            n_drafts = round.n;
            source = round.stats_index;
            family_source = round.source;
        }
    }

    const std::span<const int32_t> window(staging.tokens, size_t(n_drafts));
    if (window.empty()) {
        // Plain W = 1 decode step.
        ++s.spec_stats.plain;
        step_tokens.assign(1, s.tokens[size_t(s.n_done)]);
        step_prev.resize(size_t(n_prev));
        step_params.assign(1, sampling_of(s));
        step_plan.all_logits = false;
        step_plan.tokens = step_tokens;
        step_plan.seqs = {{.state_slot = s.slot,
                           .first_token = 0,
                           .n_tokens = 1,
                           .start_pos = s.next_pos,
                           .start_tok = s.n_done,
                           .kv_pages = s.pages,
                           .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data())}};
        auto ids = run_step(step_plan, step_params, /*decode=*/true, plan.max_context);
        if (!ids) {
            log_error("engine: decode step failed: {}", ids.error().message);
            finish(s, FinishReason::Error, ids.error().message);
            return;
        }
        drafts.after_step({.kind = TargetStep::Kind::Decode,
                           .seq = s.draft_slot,
                           .state_slot = s.slot,
                           .cell = s.n_done,
                           .pos = s.next_pos,
                           .n_tokens = 1,
                           .tokens = s.tokens,
                           .kv_pages = s.pages,
                           .rts = rts});
        if (use_mtp && s.mtp_slot >= 0 && spec && spec->mtp) {
            if (use_ngram && spec->mtp->ready(s.mtp_slot)) {
                const Status synced =
                    spec->mtp->after_plain(s.mtp_slot, s.n_done, s.next_pos, s.tokens, s.pages, s.slot, rts);
                if (!synced)
                    log_warn("engine: MTP plain-step sync failed: {}", synced.error().message);
            } else {
                spec->mtp->after_decode(s.mtp_slot, rts);
            }
        }
        note_decode(s, 1, round_sw.elapsed_ms());
        ++s.n_done;
        s.next_pos = s.pos4_of_cell(s.n_done)[0];
        take_token(s, ids.value()[0]);
        return;
    }

    const int W = int(window.size()) + 1;
    if (!grow_pages(s, s.n_done + W)) {
        finish(s, FinishReason::Length);
        return;
    }
    double verify_ms = 0.0;
    auto res = run_verify_step(s, window, verify_ms);
    if (!res) {
        log_error("engine: verify step failed: {}", res.error().message);
        finish(s, FinishReason::Error, res.error().message);
        return;
    }
    const int L = res.value();
    const int64_t C = s.n_done;
    const int64_t verify_pos = s.next_pos; // position of the window's first token, cell C
    s.n_done += L;
    s.next_pos = s.pos4_of_cell(s.n_done)[0];
    // Roll back any excess tail KV pages allocated for rejected draft positions.
    const int keep_pages = pages_for(s.n_done);
    while (int(s.pages.size()) > keep_pages) {
        release_kv_page(s.pages.back());
        s.pages.pop_back();
    }
    drafts.after_step({.kind = TargetStep::Kind::Verify,
                       .seq = s.draft_slot,
                       .state_slot = s.slot,
                       .cell = C,
                       .pos = verify_pos,
                       .n_tokens = W,
                       .n_accepted = L,
                       .drafts = window,
                       .source = family_source,
                       .tokens = s.tokens,
                       .kv_pages = s.pages,
                       .rts = rts});
    if (use_mtp && s.mtp_slot >= 0 && spec && spec->mtp) {
        if (Status st = spec->mtp->after_verify(s.mtp_slot, L, C, verify_pos, s.tokens, window, from_ngram, s.pages,
                                                s.slot, rts);
            !st)
            log_warn("engine: MTP verify update failed: {}", st.error().message);
    }

    DraftStats& ds = stats_of(source);
    ++ds.rounds;
    ds.drafts += uint64_t(W - 1);
    ds.accepted += uint64_t(L - 1);
    ds.verify_ms += verify_ms;
    for (int i = 0; i < L - 1 && i < kMaxDraftWidth; ++i)
        ++ds.accepted_at[size_t(i)];
    const double round_ms = round_sw.elapsed_ms();
    if (use_ngram) {
        draft_policy.observe_cost(W, round_ms);
        if (from_ngram)
            draft_policy.observe_round(W - 1, L - 1, ngram_match);
    }
    note_decode(s, L, round_ms);

    for (int j = 0; j < L && !s.done; ++j)
        take_token(s, spec_out_tokens_host[j]);
}


} // namespace am
