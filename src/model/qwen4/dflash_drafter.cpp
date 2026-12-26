#include "model/qwen4/dflash_drafter.h"

#include "base/log.h"
#include "gpu/device.h"

#include <algorithm>
#include <format>
#include <utility>
#include <vector>

namespace am {

namespace {

double mib(uint64_t bytes) {
    return double(bytes) / double(1ull << 20);
}

} // namespace

Result<std::unique_ptr<DflashDrafter>> DflashDrafter::create(const GgufModel& target_gguf, const DraftConfig& cfg,
                                                             Qwen4& target, Qwen4* peer, int device) {
    const GgufModel& gguf = *cfg.model;
    const ModelSpec& sp = target.spec();
    // The draft is its own GGUF: validate it against the target's tables, then enable the target taps it consumes.
    AM_TRY(DflashDraft loaded, DflashDraft::load(gguf));
    const DflashConfig dc = loaded.config();
    if (dc.n_embd != sp.n_embd)
        return make_error("dflash: the draft's embedding width {} differs from the target's {}", dc.n_embd,
                          sp.n_embd);
    if (dc.n_vocab != sp.n_vocab)
        return make_error("dflash: the draft vocabulary {} differs from the target's {}", dc.n_vocab,
                          sp.n_vocab);
    const int n_layer = target.n_layers();
    for (int layer : dc.target_layers)
        if (layer >= n_layer)
            return make_error("dflash: target tap {} is outside the target's {} blocks", layer, n_layer);
    if (dc.selector_top_k > kernels::kDraftCandidates)
        return make_error("dflash: selector top-k {} exceeds the {}-candidate verify staging", dc.selector_top_k,
                          kernels::kDraftCandidates);
    AM_TRY(std::vector<std::string> target_tokens, target_gguf.strs("tokenizer.ggml.tokens"));
    AM_TRY(std::vector<std::string> draft_tokens, gguf.strs("tokenizer.ggml.tokens"));
    if (target_tokens != draft_tokens) {
        size_t at = 0;
        while (at < target_tokens.size() && at < draft_tokens.size() && target_tokens[at] == draft_tokens[at])
            ++at;
        return make_error("dflash: the draft tokenizer differs from the target's ({} vs {} tokens, first "
                          "difference at {})",
                          draft_tokens.size(), target_tokens.size(), at);
    }
    AM_CHECK(target.enable_dflash_taps(dc.target_layers, dc.n_swa));
    log_info("dflash: {} blocks, {} taps, block {} (mask {}), selector top-k {}, window {}; p_min {:.2f}, k {}",
             dc.n_layer, dc.target_layers.size(), dc.block_size, dc.mask_token, dc.selector_top_k, dc.n_swa, cfg.p_min,
             cfg.n_max);
    return std::unique_ptr<DflashDrafter>(new DflashDrafter(std::move(loaded), target, peer, device, cfg));
}

DflashDrafter::DflashDrafter(DflashDraft draft, Qwen4& target, Qwen4* peer, int device, const DraftConfig& cfg)
    : draft_(std::move(draft)), target_(&target), peer_(peer), device_(device), n_max_(cfg.n_max), p_min_(cfg.p_min) {}

int DflashDrafter::max_drafts() const {
    return std::min(n_max_, draft_.config().block_size - 1);
}

std::string DflashDrafter::config_text() const {
    return std::format("k={}, p_min={:.2f}, rank 0", n_max_, p_min_);
}

DraftRequirements DflashDrafter::requirements() const {
    const DflashConfig& c = draft_.config();
    // The block always projects its whole block through the target's LM head, even when fewer rows are proposed,
    // and in TP=2 rank 1's half of the head reads those fp32 hidden rows from the broadcast slot.
    return {.max_drafts = max_drafts(),
            .verify = VerifyMode::Block,
            .min_logit_rows = c.block_size,
            .peer_broadcast_bytes = size_t(c.block_size) * size_t(c.n_embd) * sizeof(float)};
}

Result<size_t> DflashDrafter::reserve_fixed(const DraftCapacity& cap) {
    // The weights, ring and scratch are fixed VRAM on rank 0, sized for the requested cap; a lowered cap just leaves
    // the extra ring slots unused. The tap scratch is already part of the target's dense bytes.
    gpu::set_device(device_);
    const int inject_rows = std::min(draft_.config().n_swa, std::max(1, cap.max_prefill_tokens));
    AM_TRY(DflashModel dm,
           DflashModel::create(draft_, {.device = device_, .max_seqs = cap.max_seqs, .max_inject_rows = inject_rows}));
    const uint64_t weights = dm.weight_bytes();
    const uint64_t ring = dm.ring_bytes();
    const uint64_t scratch = dm.scratch_bytes();
    const uint64_t total = weights + ring + scratch;
    model_.emplace(std::move(dm));
    log_info("dflash: fixed {:.1f} MiB on GPU {} (weights {:.1f}, ring {:.1f} for up to {} sequences, scratch "
             "{:.1f}); target taps {:.1f} MiB in dense; the elastic pool and sequence cap are sized after both",
             mib(total), device_, mib(weights), mib(ring), cap.max_seqs, mib(scratch), mib(target_->dflash_bytes()));
    return size_t(total);
}

Status DflashDrafter::bind(const BoundTarget& target) {
    if (!model_)
        return make_error("dflash: bind() before reserve_fixed()");
    if (target.streams.size() != (peer_ != nullptr ? 2u : 1u))
        return make_error("dflash: {} streams for {} ranks", target.streams.size(), peer_ != nullptr ? 2 : 1);
    stream_ = target.streams[0];
    // The head reads only the communicator from its runtime (the fixed logits buffers and the TP gather).
    const ModelRuntime rt{.tp = target.tp};
    cudaStream_t peer_stream = peer_ != nullptr ? target.streams[1]->get() : nullptr;
    AM_TRY(DflashHead head, DflashHead::create(*target_, rt, draft_.config().block_size, target_->spec().n_vocab,
                                               peer_, rt, peer_stream, device_));
    model_->set_head(std::move(head));
    return {};
}

Status DflashDrafter::on_admit(int seq, int64_t cached_cells) {
    // A prefix-cache hit starts the ring cold at P: the first after_step's gap sets valid_from = P. There are no draft
    // KV snapshots, so the output stays exact and only the acceptance is lower.
    (void)cached_cells;
    gpu::set_device(device_);
    return model_->reset_slot(seq, stream_->get());
}

Status DflashDrafter::on_target_step(const TargetStep& step) {
    int64_t pos0 = step.cell;
    int n = 0;
    int64_t first_row = 0;
    switch (step.kind) {
    case TargetStep::Kind::Prefill: {
        // The tap scratch keeps the step's last min(T, window) rows at row 0, for eager and pipelined prefill alike.
        n = std::min(step.n_tokens, draft_.config().n_swa);
        pos0 = step.cell + step.n_tokens - n;
        break;
    }
    case TargetStep::Kind::Decode:
        // One tap row per step token in plan order: the sequence's row is its batch index.
        n = 1;
        first_row = step.row;
        break;
    case TargetStep::Kind::Accepted:
        // Only the committed prefix of the window enters the ring: the rejected rows must never be draft context.
        // It reads rank 0's taps and writes only the ring, so it overlaps the target's rank-1 commit.
        n = step.n_accepted;
        first_row = int64_t(step.row) * int64_t(step.n_tokens);
        break;
    case TargetStep::Kind::Verify:
        break;
    }
    if (n <= 0)
        return {};
    gpu::set_device(device_);
    return model_->after_step(step.seq, pos0, n, first_row, target_->dflash_taps(), stream_->get());
}

Proposal DflashDrafter::propose(const DraftQuery& query, const DraftStaging& staging) {
    const int k = std::min(max_drafts(), query.max_k);
    if (k < 1 || query.map_cells(query.n_done + k + 1).empty())
        return {};
    gpu::set_device(device_);
    DflashProposal dp;
    const Status st = model_->draft(query.seq, query.n_done, query.tokens[size_t(query.n_done)], k, query.sampling,
                                    p_min_, dp, stream_->get());
    if (!st) {
        log_warn("dflash: draft failed: {}", st.error().message);
        return {.n = 0, .outcome = DraftOutcome::Failed};
    }
    if (dp.tokens.empty())
        return {.n = 0, .outcome = DraftOutcome::Gated};
    // The selector's top-k rows, padded to the verify candidate width.
    const int n = int(dp.tokens.size());
    const int top_k = int(dp.cand_ids.size() / dp.tokens.size());
    for (int j = 0; j < n; ++j) {
        const size_t row = size_t(j) * size_t(top_k);
        stage_draft(staging, j, dp.tokens[size_t(j)], dp.cand_ids.data() + row, dp.cand_q.data() + row, top_k);
    }
    return {.n = n, .outcome = DraftOutcome::Proposed};
}

} // namespace am
