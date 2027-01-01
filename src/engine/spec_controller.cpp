#include "engine/engine_internal.h"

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

void Engine::Impl::spec_on_admit(Sequence& s, int cached_tokens) {
    s.spec_stats = spec_stats.fresh();
    if (s.cache_this_request)
        s.draft_slot = drafts.admit(cached_tokens);
}

void Engine::Impl::spec_on_finish(Sequence& s) {
    drafts.finish(s.draft_slot);
    s.draft_slot = -1;
}

Result<std::vector<int>> Engine::Impl::run_verify_batch(std::span<Sequence* const> batch, int W,
                                                        std::span<const int> seq_draft_counts,
                                                        const std::function<void(std::span<const int>)>& on_accepted,
                                                        double& out_ms) {
    const int n_seqs = int(batch.size());
    const int g = W - 1;
    step_tokens.clear();
    step_tokens.reserve(size_t(n_seqs) * size_t(W));
    step_views.resize(size_t(n_seqs));
    step_plan.all_logits = true;
    step_plan.seqs.clear();
    step_plan.seqs.reserve(size_t(n_seqs));

    for (int i = 0; i < n_seqs; ++i) {
        const Sequence& s = *batch[size_t(i)];
        const int32_t root_tok = s.tokens[size_t(s.n_done)];
        step_tokens.push_back(root_tok);
        const int n_i = std::min(seq_draft_counts[size_t(i)], g);
        for (int j = 0; j < g; ++j) {
            const int32_t d = spec_drafts_host[size_t(i) * size_t(g) + size_t(j)];
            // Padded slots (j >= n_i) carry draft_id == -1 in spec_drafts_host so the sampler rejects them at j = n_i,
            // while step_tokens keeps a valid vocab token id for the trunk embedding lookup.
            step_tokens.push_back((j < n_i && d >= 0) ? d : root_tok);
        }
        step_views[size_t(i)] = s.view();
        step_plan.seqs.push_back({.state_slot = s.slot,
                                  .first_token = i * W,
                                  .n_tokens = W,
                                  .start_pos = s.next_pos,
                                  .start_tok = s.n_done,
                                  .kv_pages = s.pages.spans(),
                                  .seq = &step_views[size_t(i)]});
        params_host[i] = sampling_of(s);
        spec_slot_host[i] = s.slot;
    }
    step_plan.tokens = step_tokens;

    await_step_io();
    const Stopwatch sw;
    const uint64_t seq = ++step_seq;
    std::vector<ModelRuntime> rts;
    rts.reserve(ranks.size());
    StepShape shape{};
    for (size_t r = 0; r < ranks.size(); ++r) {
        rts.push_back(runtime(r, seq, /*verify=*/true));
        AM_TRY(const StepShape sh, ranks[r].model->prepare(step_plan, rts[r]));
        if (r == 0)
            shape = sh;
    }

    const bool active_tuner = has_cpu_pools() && tune_decode.load(std::memory_order_acquire) && dump_dir.empty();
    const float locked_share = decode_share_cfg.load(std::memory_order_acquire);
    const std::optional<float> tuner_arm = active_tuner ? share_tuner_for(n_seqs, W).arm() : std::nullopt;
    std::array<bool, kernels::kMaxTpRanks> use_cpu_rank{};
    if (has_moe()) {
        for (size_t r = 0; r < ranks.size(); ++r) {
            Rank& rk = ranks[r];
            float rank_share = locked_share;
            if (active_tuner) {
                if (decode_tuner_rank < 0 || decode_tuner_rank == int(r))
                    rank_share = tuner_arm.has_value() ? *tuner_arm : -1.0f;
                else
                    rank_share = rk.seeded_decode_share.value_or(-1.0f);
            }
            const bool use_cpu_r = rank_has_cpu_pool(r) && rank_share >= 0.0f && dump_dir.empty();
            use_cpu_rank[r] = use_cpu_r;
            rk.moe->set_prefill_streamed(false);
            if (use_cpu_r && rank_share != rk.applied_decode_share) {
                gpu::set_device(rk.device);
                rk.moe->set_decode_fetch_share(rank_share, rk.stream->get());
                rk.applied_decode_share = rank_share;
            }
            rk.moe->begin_decode_step(seq, use_cpu_r);
        }
    }

    Status enqueued;
    const bool graphed = use_graphs && n_seqs >= 1 && n_seqs <= plan.max_seqs && W >= 2 && W <= verify_max_w &&
                         !r0().verify_graphs.empty() && !shape.position_table && shape.staging_set == 0;
    if (graphed) {
        const size_t bucket = graph_bucket_for(shape);
        const size_t gidx = verify_graph_index(n_seqs, W, bucket);
        launch_graph_ranks(seq, [&](size_t r) -> gpu::Graph& {
            Rank& rk = ranks[r];
            return (use_cpu_rank[r] && !rk.verify_split_graphs.empty()) ? rk.verify_split_graphs[gidx]
                                                                        : rk.verify_graphs[gidx];
        });
    } else {
        StepShape launch_shape = shape.position_table ? shape : verify_shape(n_seqs, W, plan.max_context);
        launch_shape.staging_set = shape.staging_set;
        enqueued = launch_eager_ranks(
            launch_shape, std::span<const bool>(use_cpu_rank.data(), ranks.size()),
            [&](size_t r, const StepShape& sh) { return enqueue_model(r, sh, nullptr, rts[r]); });
        if (enqueued.ok()) {
            gpu::set_device(r0().device);
            enqueue_verify_accept_rank0(last_logits, launch_shape);
        }
    }
    record_step_done();
    const Status io = await_enqueued_io();
    sync_step_done();
    AM_CHECK(enqueued);
    AM_CHECK(io);

    std::vector<int> accepted(size_t(n_seqs), 1);
    for (int i = 0; i < n_seqs; ++i) {
        const int max_l = std::min(seq_draft_counts[size_t(i)], g) + 1;
        accepted[size_t(i)] = std::clamp(spec_n_acc_host[i], 1, max_l);
    }
    on_accepted(accepted);
    if (ranks.size() > 1) {
        std::vector<int32_t> commit_buf(size_t(2 * n_seqs));
        for (int i = 0; i < n_seqs; ++i) {
            commit_buf[size_t(i)] = batch[size_t(i)]->slot;
            commit_buf[size_t(n_seqs + i)] = accepted[size_t(i)];
        }
        for (size_t r = 1; r < ranks.size(); ++r) {
            Rank& rk = ranks[r];
            if (!rk.states || !rk.verify_scratch)
                continue;
            gpu::set_device(rk.device);
            auto* dev_buf = static_cast<int32_t*>(rk.spec_commit->data());
            gpu::copy_async(dev_buf, commit_buf.data(), commit_buf.size() * sizeof(int32_t), *rk.stream);
            rk.states->commit(dev_buf, dev_buf + n_seqs, n_seqs, W, *rk.verify_scratch, *rk.stream);
            rk.stream->sync();
        }
    }
    out_ms = sw.elapsed_ms();
    if (active_tuner) {
        ShareTuner& st = share_tuner_for(n_seqs, W);
        if (st.observe_step(out_ms)) {
            const auto cur = st.current();
            log_info("autotune: verify (B={}, W={}) -> {}", n_seqs, W,
                     cur ? std::format("split share {:.2f}", *cur) : std::string("plain (GPU-only)"));
        }
    }
    return accepted;
}

void Engine::Impl::spec_decode_batch(std::span<Sequence* const> batch) {
    const int n_seqs = int(batch.size());
    const int max_drafts = verify_max_w - 1;
    const int n_cand = std::min(kernels::kDraftCandidates, int(n_vocab));

    std::vector<ModelRuntime> rts = draft_runtimes();
    std::vector<int32_t> stage_toks(size_t(n_seqs) * size_t(max_drafts), -1);
    std::vector<int32_t> stage_cids(size_t(n_seqs) * size_t(max_drafts) * size_t(n_cand), -1);
    std::vector<float> stage_cq(size_t(n_seqs) * size_t(max_drafts) * size_t(n_cand), 0.0f);
    const size_t n_seqs_sz = size_t(n_seqs);
    std::vector<DraftStaging> stagings(n_seqs_sz);
    std::vector<DraftQuery> queries(n_seqs_sz);
    std::vector<SpecStats*> stats_ptrs(n_seqs_sz);

    for (int i = 0; i < n_seqs; ++i) {
        Sequence& s = *batch[size_t(i)];
        const int rem_gen = s.request.max_tokens - s.n_generated;
        const int rem_ctx = plan.max_context - int(s.n_done) - 1;
        const int max_k = std::min({max_drafts, rem_gen - 1, rem_ctx});
        stagings[size_t(i)] = {
            .tokens = stage_toks.data() + size_t(i) * size_t(max_drafts),
            .cand_ids = stage_cids.data() + size_t(i) * size_t(max_drafts) * size_t(n_cand),
            .cand_q = stage_cq.data() + size_t(i) * size_t(max_drafts) * size_t(n_cand),
            .n_cand = n_cand,
        };
        queries[size_t(i)] = {.seq = s.draft_slot,
                              .state_slot = s.slot,
                              .n_done = s.n_done,
                              .next_pos = s.next_pos,
                              .max_k = max_k,
                              .tokens = s.tokens,
                              .sampling = sampling_of(s),
                              .rts = rts,
                              .map_cells = [this, &s](int64_t end) {
                                  return grow_pages(s, end) ? s.pages.spans() : KvPageTables{};
                              }};
        stats_ptrs[size_t(i)] = &s.spec_stats;
    }

    const std::vector<DraftArbiter::Round> rounds = drafts.propose_batch(queries, stagings, stats_ptrs);

    int max_n = 0;
    for (const DraftArbiter::Round& r : rounds)
        max_n = std::max(max_n, r.n);

    // Ensure every sequence can fit the verify window [n_done, n_done + W) in KV; shrink W if VRAM/context is tight.
    int W = max_n + 1;
    while (W > 1) {
        bool all_fit = true;
        for (int i = 0; i < n_seqs; ++i) {
            if (!grow_pages(*batch[size_t(i)], batch[size_t(i)]->n_done + W)) {
                all_fit = false;
                break;
            }
        }
        if (all_fit)
            break;
        --W;
    }

    if (W <= 1) {
        // Plain W = 1 batched decode step.
        step_tokens.clear();
        step_views.resize(size_t(n_seqs));
        step_params.clear();
        step_plan.all_logits = false;
        step_plan.seqs.clear();
        for (int i = 0; i < n_seqs; ++i) {
            Sequence& s = *batch[size_t(i)];
            ++s.spec_stats.plain;
            step_tokens.push_back(s.tokens[size_t(s.n_done)]);
            step_params.push_back(sampling_of(s));
            step_views[size_t(i)] = s.view();
            step_plan.seqs.push_back({.state_slot = s.slot,
                                      .first_token = i,
                                      .n_tokens = 1,
                                      .start_pos = s.next_pos,
                                      .start_tok = s.n_done,
                                      .kv_pages = s.pages.spans(),
                                      .seq = &step_views[size_t(i)]});
        }
        step_plan.tokens = step_tokens;
        auto ids = run_step(step_plan, step_params, /*decode=*/true, plan.max_context);
        if (!ids) {
            log_error("engine: decode step failed: {}", ids.error().message);
            for (Sequence* s : batch)
                finish(*s, FinishReason::Error, ids.error().message);
            return;
        }
        std::vector<TargetStep> steps;
        steps.reserve(size_t(n_seqs));
        for (int i = 0; i < n_seqs; ++i) {
            const Sequence& s = *batch[size_t(i)];
            steps.push_back({.kind = TargetStep::Kind::Decode,
                             .seq = s.draft_slot,
                             .state_slot = s.slot,
                             .cell = s.n_done,
                             .pos = s.next_pos,
                             .n_tokens = 1,
                             .row = i,
                             .batch_rows = n_seqs,
                             .tokens = s.tokens,
                             .kv_pages = s.pages.spans(),
                             .rts = rts});
        }
        drafts.after_step_batch(steps);
        for (int i = 0; i < n_seqs; ++i) {
            Sequence& s = *batch[size_t(i)];
            note_decode(s, 1, rounds[size_t(i)].clock.elapsed_ms());
            ++s.n_done;
            s.next_pos = s.pos4_of_cell(s.n_done)[0];
            reclaim_kv_pages(s);
            take_token(s, ids.value()[size_t(i)]);
        }
        return;
    }

    const int g = W - 1;
    std::vector<int> seq_draft_counts(size_t(n_seqs), 0);
    // Pack per-sequence proposals into the contiguous [n_seqs, g] staging buffers, padding shorter sequences with -1.
    for (int i = 0; i < n_seqs; ++i) {
        const int n_i = std::min(rounds[size_t(i)].n, g);
        seq_draft_counts[size_t(i)] = n_i;
        int32_t* dst_tok = spec_drafts_host + size_t(i) * size_t(g);
        int32_t* dst_cid = spec_cand_ids_host + size_t(i) * size_t(g) * size_t(n_cand);
        float* dst_cq = spec_cand_q_host + size_t(i) * size_t(g) * size_t(n_cand);
        const DraftStaging& src = stagings[size_t(i)];
        if (n_i > 0) {
            std::copy_n(src.tokens, size_t(n_i), dst_tok);
            std::copy_n(src.cand_ids, size_t(n_i) * size_t(n_cand), dst_cid);
            std::copy_n(src.cand_q, size_t(n_i) * size_t(n_cand), dst_cq);
        }
        if (n_i < g) {
            std::fill(dst_tok + n_i, dst_tok + g, -1);
            std::fill(dst_cid + size_t(n_i) * size_t(n_cand), dst_cid + size_t(g) * size_t(n_cand), -1);
            std::fill(dst_cq + size_t(n_i) * size_t(n_cand), dst_cq + size_t(g) * size_t(n_cand), 0.0f);
        }
    }

    std::vector<TargetStep> steps(n_seqs_sz);
    for (int i = 0; i < n_seqs; ++i) {
        const Sequence& s = *batch[size_t(i)];
        const int n_i = seq_draft_counts[size_t(i)];
        steps[size_t(i)] = {
            .kind = TargetStep::Kind::Accepted,
            .seq = s.draft_slot,
            .state_slot = s.slot,
            .cell = s.n_done,
            .pos = s.next_pos,
            .n_tokens = W,
            .row = i,
            .batch_rows = n_seqs,
            .drafts = std::span<const int32_t>(spec_drafts_host + size_t(i) * size_t(g), size_t(n_i)),
            .source = rounds[size_t(i)].source,
            .tokens = s.tokens,
            .rts = rts,
        };
    }

    double verify_ms = 0.0;
    auto res = run_verify_batch(
        batch, W, seq_draft_counts,
        [&](std::span<const int> accepted) {
            for (int i = 0; i < n_seqs; ++i)
                steps[size_t(i)].n_accepted = accepted[size_t(i)];
            drafts.after_step_batch(steps);
        },
        verify_ms);
    if (!res) {
        log_error("engine: verify step failed: {}", res.error().message);
        for (Sequence* s : batch)
            finish(*s, FinishReason::Error, res.error().message);
        return;
    }

    const std::vector<int>& Ls = res.value();
    for (int i = 0; i < n_seqs; ++i) {
        Sequence& s = *batch[size_t(i)];
        const int L = Ls[size_t(i)];
        s.n_done += L;
        s.next_pos = s.pos4_of_cell(s.n_done)[0];
        // Roll back any excess tail KV pages allocated for rejected draft positions.
        s.pages.trim(kv_layout, s.n_done, [&](size_t t, int32_t page) { release_kv_page(t, page); });
        steps[size_t(i)].kind = TargetStep::Kind::Verify;
        steps[size_t(i)].kv_pages = s.pages.spans();
    }
    drafts.after_step_batch(steps);

    for (int i = 0; i < n_seqs; ++i) {
        Sequence& s = *batch[size_t(i)];
        const int L = Ls[size_t(i)];
        reclaim_kv_pages(s);
        note_decode(s, L, drafts.end_round(rounds[size_t(i)], W, L, verify_ms, s.spec_stats, n_seqs));
        for (int j = 0; j < L && !s.done; ++j)
            take_token(s, spec_out_tokens_host[size_t(i) * size_t(W) + size_t(j)]);
    }
}

} // namespace am
