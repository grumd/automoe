#include "engine/engine_internal.h"

#include "model/qwen4/dflash_draft.h"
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
    DflashConfig dflash_config;
    std::optional<DflashDraft> dflash_draft;
    std::optional<DflashModel> dflash;
    std::optional<MtpDraft> mtp;
};

void SpecStateDeleter::operator()(SpecState* p) const {
    delete p;
}

} // namespace engine_detail

Status Engine::Impl::init_dflash_draft(const GgufModel& model, const DraftConfig& cfg) {
    if (!spec)
        spec.reset(new SpecState());
    const GgufModel& dflash_gguf = *cfg.model;
    const ModelSpec& sp = r0().model->spec();
    // The draft is its own GGUF: load it after the target, validate it against the target's tables,
    // then enable the target taps it consumes. Tap scratch joins dense_bytes(), so this happens before reserve.
    AM_TRY(DflashDraft loaded, DflashDraft::load(dflash_gguf));
    const DflashConfig dc = loaded.config();
    if (dc.n_embd != sp.n_embd)
        return make_error("--draft-model: the draft's embedding width {} differs from the target's {}", dc.n_embd,
                          sp.n_embd);
    if (dc.n_vocab != n_vocab)
        return make_error("--draft-model: the draft vocabulary {} differs from the target's {}", dc.n_vocab, n_vocab);
    const int n_layer = r0().model->n_layers();
    for (int layer : dc.target_layers)
        if (layer >= n_layer)
            return make_error("--draft-model: target tap {} is outside the target's {} blocks", layer, n_layer);
    if (dc.selector_top_k > kernels::kDraftCandidates)
        return make_error("--draft-model: selector top-k {} exceeds the {}-candidate verify staging", dc.selector_top_k,
                          kernels::kDraftCandidates);
    AM_TRY(std::vector<std::string> target_tokens, model.strs("tokenizer.ggml.tokens"));
    AM_TRY(std::vector<std::string> draft_tokens, dflash_gguf.strs("tokenizer.ggml.tokens"));
    if (target_tokens != draft_tokens) {
        size_t at = 0;
        while (at < target_tokens.size() && at < draft_tokens.size() && target_tokens[at] == draft_tokens[at])
            ++at;
        return make_error("--draft-model: the draft tokenizer differs from the target's ({} vs {} tokens, first "
                          "difference at {})",
                          draft_tokens.size(), target_tokens.size(), at);
    }
    AM_CHECK(r0().model->enable_dflash_taps(dc.target_layers, dc.n_swa));
    use_dflash = true;
    dflash_k = cfg.n_max;
    dflash_p_min = cfg.p_min;
    dflash_block_size = dc.block_size;
    dflash_n_swa = dc.n_swa;
    spec->dflash_config = dc;
    spec->dflash_draft.emplace(std::move(loaded));
    log_info("dflash: {} blocks, {} taps, block {} (mask {}), selector top-k {}, window {}; p_min {:.2f}, k {}",
             dc.n_layer, dc.target_layers.size(), dc.block_size, dc.mask_token, dc.selector_top_k, dc.n_swa,
             dflash_p_min, dflash_k);
    return {};
}

Status Engine::Impl::init_dflash_model(int max_seqs) {
    if (!use_dflash || !spec || !spec->dflash_draft)
        return {};
    // The draft's weights, ring and scratch are fixed VRAM on rank 0, allocated before the pool and before the
    // sequence-cap fit test so both see the cost. It is sized for the configured cap; a lowered cap just leaves
    // the extra ring slots unused. The tap scratch is already part of dense_bytes().
    gpu::set_device(device);
    const int inject_rows = std::min(dflash_n_swa, std::max(1, prefill_max_tokens));
    AM_TRY(DflashModel dm,
           DflashModel::create(*spec->dflash_draft,
                               {.device = device, .max_seqs = max_seqs, .max_inject_rows = inject_rows}));
    const uint64_t weights = dm.weight_bytes();
    const uint64_t ring = dm.ring_bytes();
    const uint64_t scratch = dm.scratch_bytes();
    plan.dflash = weights + ring + scratch;
    spec->dflash.emplace(std::move(dm));
    log_info("dflash: fixed {:.1f} MiB on GPU {} (weights {:.1f}, ring {:.1f} for up to {} sequences, scratch "
             "{:.1f}); target taps {:.1f} MiB in dense; the elastic pool and sequence cap are sized after both",
             mib(int64_t(plan.dflash)), device, mib(int64_t(weights)), mib(int64_t(ring)), max_seqs,
             mib(int64_t(scratch)), mib(int64_t(r0().model->dflash_bytes())));
    return {};
}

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

Status Engine::Impl::init_dflash_head() {
    if (!use_dflash || !spec || !spec->dflash)
        return {};
    auto* r0_q4 = dynamic_cast<Qwen4*>(ranks[0].model.get());
    if (r0_q4 == nullptr)
        return make_error("--spec dflash: loaded model does not support Qwen4 DFlash head");
    Qwen4* peer = nullptr;
    if (ranks.size() > 1) {
        peer = dynamic_cast<Qwen4*>(ranks[1].model.get());
        if (peer == nullptr)
            return make_error("--spec dflash: rank 1 model does not support Qwen4 DFlash head");
    }
    // The draft's selector reads the target's fixed logits buffer and TP gather, so the head is bound once the
    // permanent model is reserved and the communicator has rank 0's logits address.
    ModelRuntime head_rt = runtime(0);
    ModelRuntime peer_rt = ranks.size() > 1 ? runtime(1) : ModelRuntime{};
    cudaStream_t peer_stream = ranks.size() > 1 ? ranks[1].stream->get() : nullptr;
    AM_TRY(DflashHead head, DflashHead::create(*r0_q4, head_rt, dflash_block_size, n_vocab, peer, peer_rt, peer_stream,
                                               device));
    spec->dflash->set_head(std::move(head));
    return {};
}

Status Engine::Impl::mtp_warm_up_prefill(const StepPlan& mp) {
    if (!use_mtp || !spec || !spec->mtp)
        return {};
    return spec->mtp->warm_up(mp, /*zero_h=*/false, /*need_logits=*/false, /*write_draft_h=*/false, mtp_runtimes());
}

Status Engine::Impl::mtp_warm_up_decode(const StepPlan& mp) {
    if (!use_mtp || !spec || !spec->mtp)
        return {};
    return spec->mtp->warm_up(mp, /*zero_h=*/true, /*need_logits=*/true, /*write_draft_h=*/true, mtp_runtimes());
}

Status Engine::Impl::mtp_after_prefill(Sequence& s, const StepPlan& plan_arg, int64_t start, int n) {
    if (!use_mtp || s.mtp_slot < 0 || !spec || !spec->mtp)
        return {};
    std::vector<ModelRuntime> rts = mtp_runtimes();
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
    if (use_dflash && s.cache_this_request && !free_dflash_slots.empty() && spec && spec->dflash) {
        // A prefix-cache hit starts the ring cold at P: the first after_step's gap sets valid_from = P. There are no
        // draft KV snapshots, so the output stays exact and only the acceptance is lower.
        s.dflash_slot = free_dflash_slots.back();
        free_dflash_slots.pop_back();
        gpu::set_device(device);
        if (Status st = spec->dflash->reset_slot(s.dflash_slot, r0().stream->get()); !st) {
            log_warn("engine: DFlash slot reset failed: {}", st.error().message);
            release_dflash_slot(s);
        }
    }
}

void Engine::Impl::spec_on_finish(Sequence& s) {
    if (spec && spec->mtp && s.mtp_slot >= 0) {
        spec->mtp->release(s.mtp_slot);
        s.mtp_slot = -1;
    }
    release_dflash_slot(s);
}

Result<int> Engine::Impl::run_verify_step(Sequence& s, std::span<const int32_t> drafts,
                                          const ProposalCandidates* proposal, double& out_ms) {
    const int W = int(drafts.size()) + 1;
    const int n_cand = std::min(kernels::kDraftCandidates, int(n_vocab));
    step_tokens.clear();
    step_tokens.push_back(s.tokens[size_t(s.n_done)]);
    step_tokens.insert(step_tokens.end(), drafts.begin(), drafts.end());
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
    std::copy(drafts.begin(), drafts.end(), spec_drafts_host);
    spec_slot_host[0] = s.slot;
    if (proposal != nullptr) {
        if (proposal->n_tokens != W - 1 || proposal->cand_ids == nullptr || proposal->cand_q == nullptr ||
            proposal->n_cand != n_cand) {
            return make_error("engine: proposal shape ({}, {} candidates) != verify width {} with {}",
                              proposal->n_tokens, proposal->n_cand, W, n_cand);
        }
        std::copy(proposal->cand_ids, proposal->cand_ids + size_t(W - 1) * size_t(n_cand), spec_cand_ids_host);
        std::copy(proposal->cand_q, proposal->cand_q + size_t(W - 1) * size_t(n_cand), spec_cand_q_host);
    } else {
        // N-gram (and any point-mass) drafts: q is one-hot on the draft token.
        for (int j = 0; j < W - 1; ++j) {
            for (int c = 0; c < n_cand; ++c) {
                const size_t at = size_t(j) * size_t(n_cand) + size_t(c);
                spec_cand_ids_host[at] = c == 0 ? drafts[size_t(j)] : -1;
                spec_cand_q_host[at] = c == 0 ? 1.0f : 0.0f;
            }
        }
    }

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
    // Only the committed prefix of the window enters the draft ring: the rejected draft rows were injected by the
    // target's forward but must never be draft context.
    if (Status st = dflash_after_step(s, s.n_done, L, 0); !st)
        log_warn("engine: DFlash tap injection after verify failed: {}", st.error().message);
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

Status Engine::Impl::dflash_after_step(Sequence& s, int64_t pos0, int n, int64_t first_row) {
    if (!use_dflash || s.dflash_slot < 0 || n <= 0 || !spec || !spec->dflash)
        return {};
    gpu::set_device(device);
    return spec->dflash->after_step(s.dflash_slot, pos0, n, first_row, r0().model->dflash_taps(), r0().stream->get());
}

void Engine::Impl::release_dflash_slot(Sequence& s) {
    if (s.dflash_slot >= 0) {
        free_dflash_slots.push_back(s.dflash_slot);
        s.dflash_slot = -1;
    }
}

void Engine::Impl::spec_decode_single(Sequence& s) {
    const int rem_gen = s.request.max_tokens - s.n_generated;
    const int rem_ctx = plan.max_context - int(s.n_done) - 1;
    const int max_k = std::min({verify_max_w - 1, rem_gen - 1, rem_ctx});

    std::vector<int32_t> drafts;
    int source = -1; // s.spec_stats.by_drafter index of the drafter that drafted `drafts`
    int ngram_match = 0;
    const auto stats_of = [&](int index) -> DraftStats& { return s.spec_stats.by_drafter[size_t(index)]; };

    if (use_ngram && max_k >= 1) {
        const Stopwatch draft_sw;
        SuffixDrafter::Proposal prop = s.drafter.propose(max_k);
        const int nk = draft_policy.choose(int(prop.drafts.size()), prop.match_len);
        if (nk > 0) {
            drafts.assign(prop.drafts.begin(), prop.drafts.begin() + nk);
            source = stats_ngram;
            ngram_match = prop.match_len;
        }
        stats_of(stats_ngram).draft_ms += draft_sw.elapsed_ms();
    }
    const bool from_ngram = source >= 0 && source == stats_ngram;

    const Stopwatch round_sw;
    std::vector<ModelRuntime> mtp_rts;
    if (use_mtp && s.mtp_slot >= 0)
        mtp_rts = mtp_runtimes();
    MtpDraft::Proposal proposal;
    ProposalCandidates proposal_view;
    const ProposalCandidates* proposal_ptr = nullptr;
    // DFlash rows the verify path stages: one slot per proposal row, padded to the verify candidate width.
    std::vector<int32_t> dflash_cand_ids;
    std::vector<float> dflash_cand_q;
    if (drafts.empty() && use_mtp && s.mtp_slot >= 0 && max_k >= 1 && spec && spec->mtp) {
        DraftStats& ds = stats_of(stats_mtp);
        if (!spec->mtp->ready(s.mtp_slot)) {
            ++ds.not_ready;
        } else {
            const int mk = std::min(mtp_k, max_k);
            if (grow_pages(s, s.n_done + mk + 1)) {
                const Stopwatch draft_sw;
                const bool drafted = spec->mtp->draft(s.mtp_slot, s.n_done, s.next_pos, mk, s.tokens, s.pages, s.slot,
                                                      sampling_of(s), mtp_p_min, proposal, mtp_rts);
                ds.draft_ms += draft_sw.elapsed_ms();
                if (drafted) {
                    drafts = proposal.tokens;
                    if (proposal.tokens.empty())
                        ++ds.gated;
                    else
                        source = stats_mtp;
                    proposal_view = {int(proposal.tokens.size()), proposal.cand_ids, proposal.cand_q, proposal.n_cand};
                    proposal_ptr = &proposal_view;
                } else {
                    ++ds.failed;
                }
            }
        }
    }
    if (drafts.empty() && use_dflash && s.dflash_slot >= 0 && max_k >= 1 && spec && spec->dflash) {
        const int dk = std::min({dflash_k, max_k, dflash_block_size - 1});
        if (grow_pages(s, s.n_done + dk + 1)) {
            DraftStats& ds = stats_of(stats_dflash);
            DflashProposal dp;
            gpu::set_device(device);
            const Stopwatch draft_sw;
            const Status st = spec->dflash->draft(s.dflash_slot, s.n_done, s.tokens[size_t(s.n_done)], dk,
                                                  sampling_of(s), dflash_p_min, dp, r0().stream->get());
            ds.draft_ms += draft_sw.elapsed_ms();
            if (!st) {
                log_warn("engine: DFlash draft failed: {}", st.error().message);
                ++ds.failed;
            } else if (dp.tokens.empty()) {
                ++ds.gated;
            } else {
                drafts = dp.tokens;
                source = stats_dflash;
                const int n_cand = std::min(kernels::kDraftCandidates, int(n_vocab));
                const int top_k = int(dp.cand_ids.size() / dp.tokens.size());
                dflash_cand_ids.assign(size_t(drafts.size()) * size_t(n_cand), -1);
                dflash_cand_q.assign(size_t(drafts.size()) * size_t(n_cand), 0.0f);
                for (size_t j = 0; j < drafts.size(); ++j)
                    for (int c = 0; c < top_k && c < n_cand; ++c) {
                        dflash_cand_ids[j * size_t(n_cand) + size_t(c)] =
                            dp.cand_ids[j * size_t(top_k) + size_t(c)];
                        dflash_cand_q[j * size_t(n_cand) + size_t(c)] = dp.cand_q[j * size_t(top_k) + size_t(c)];
                    }
                proposal_view = {int(drafts.size()), dflash_cand_ids.data(), dflash_cand_q.data(), n_cand};
                proposal_ptr = &proposal_view;
            }
        }
    }

    if (drafts.empty()) {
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
        if (Status st = dflash_after_step(s, s.n_done, 1, 0); !st)
            log_warn("engine: DFlash tap injection after decode failed: {}", st.error().message);
        if (use_mtp && s.mtp_slot >= 0 && spec && spec->mtp) {
            if (use_ngram && spec->mtp->ready(s.mtp_slot)) {
                const Status synced =
                    spec->mtp->after_plain(s.mtp_slot, s.n_done, s.next_pos, s.tokens, s.pages, s.slot, mtp_rts);
                if (!synced)
                    log_warn("engine: MTP plain-step sync failed: {}", synced.error().message);
            } else {
                spec->mtp->after_decode(s.mtp_slot, mtp_rts);
            }
        }
        note_decode(s, 1, round_sw.elapsed_ms());
        ++s.n_done;
        s.next_pos = s.pos4_of_cell(s.n_done)[0];
        take_token(s, ids.value()[0]);
        return;
    }

    const int W = int(drafts.size()) + 1;
    if (!grow_pages(s, s.n_done + W)) {
        finish(s, FinishReason::Length);
        return;
    }
    double verify_ms = 0.0;
    auto res = run_verify_step(s, drafts, proposal_ptr, verify_ms);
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
    if (use_mtp && s.mtp_slot >= 0 && spec && spec->mtp) {
        if (Status st = spec->mtp->after_verify(s.mtp_slot, L, C, verify_pos, s.tokens, drafts, from_ngram, s.pages,
                                                s.slot, mtp_rts);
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
