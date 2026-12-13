#include "model/qwen4/mtp_draft.h"

#include "gpu/device.h"
#include "kernels/sampler.h"

#include <algorithm>
#include <thread>
#include <utility>

namespace am {

Result<MtpDraft> MtpDraft::create(std::vector<Rank> ranks, int max_seqs, int short_tokens, int max_drafts) {
    if (ranks.empty() || ranks.size() > 2)
        return make_error("MtpDraft::create: expected 1 or 2 ranks, got {}", ranks.size());
    if (max_seqs < 1 || max_seqs > 64)
        return make_error("MtpDraft::create: max_seqs {} outside [1, 64]", max_seqs);
    if (short_tokens < 1)
        return make_error("MtpDraft::create: short_tokens {} must be positive", short_tokens);
    if (max_drafts < 1 || max_drafts > 8)
        return make_error("MtpDraft::create: max_drafts {} outside [1, 8]", max_drafts);
    for (const Rank& r : ranks)
        if (r.model == nullptr || r.stream == nullptr)
            return make_error("MtpDraft::create: a rank has no model or stream");
    const Qwen4Config& c = ranks[0].model->config();
    if (!ranks[0].model->has_mtp())
        return make_error("MtpDraft::create: the model was not loaded with MTP weights");

    MtpDraft out;
    out.hc_dim_ = int(size_t(c.hc_count) * size_t(c.n_embd));
    out.short_tokens_ = short_tokens;
    out.max_drafts_ = max_drafts;
    out.n_cand_ = std::min(kernels::kDraftCandidates, int(c.n_vocab));
    out.n_vocab_ = c.n_vocab;
    out.slots_.resize(size_t(max_seqs));
    const size_t h_bytes = size_t(out.hc_dim_) * sizeof(float);
    out.ranks_.reserve(ranks.size());
    for (Rank& r : ranks) {
        gpu::set_device(r.device);
        AM_TRY(gpu::DeviceBuffer seq_h, gpu::DeviceBuffer::create(r.device, size_t(max_seqs) * h_bytes));
        AM_TRY(gpu::DeviceBuffer prev_h, gpu::DeviceBuffer::create(r.device, size_t(max_seqs) * h_bytes));
        AM_TRY(gpu::DeviceBuffer draft_h, gpu::DeviceBuffer::create(r.device, h_bytes));
        AM_TRY(gpu::DeviceBuffer zero_h, gpu::DeviceBuffer::create(r.device, h_bytes));
        AM_TRY(gpu::DeviceBuffer short_h, gpu::DeviceBuffer::create(r.device, size_t(short_tokens) * h_bytes));
        gpu::memset_async(zero_h.data(), 0, h_bytes, *r.stream);
        r.stream->sync();
        out.ranks_.push_back({.rank = r,
                              .seq_h = std::move(seq_h),
                              .prev_h = std::move(prev_h),
                              .draft_h = std::move(draft_h),
                              .zero_h = std::move(zero_h),
                              .short_h = std::move(short_h)});
    }
    AM_TRY(gpu::PinnedBuffer draft_id, gpu::PinnedBuffer::create(sizeof(int32_t)));
    out.draft_id_.emplace(std::move(draft_id));
    AM_TRY(gpu::PinnedBuffer draft_p, gpu::PinnedBuffer::create(sizeof(float)));
    out.draft_p_.emplace(std::move(draft_p));
    AM_TRY(gpu::PinnedBuffer draft_params, gpu::PinnedBuffer::create(sizeof(kernels::SamplingParams)));
    out.draft_params_.emplace(std::move(draft_params));
    const size_t n_cand = size_t(out.n_cand_);
    AM_TRY(gpu::PinnedBuffer draft_cands,
           gpu::PinnedBuffer::create(size_t(max_drafts) * n_cand * (sizeof(int32_t) + sizeof(float))));
    out.cand_ids_ = static_cast<int32_t*>(draft_cands.host());
    out.cand_q_ = reinterpret_cast<float*>(out.cand_ids_ + size_t(max_drafts) * n_cand);
    out.draft_cands_.emplace(std::move(draft_cands));
    AM_TRY(gpu::DeviceBuffer draft_ws,
           gpu::DeviceBuffer::create(ranks[0].device, kernels::draft_sample_workspace_bytes(1, c.n_vocab)));
    out.draft_ws_.emplace(std::move(draft_ws));
    return out;
}

MtpDraft::MtpDraft(MtpDraft&&) noexcept = default;
MtpDraft& MtpDraft::operator=(MtpDraft&&) noexcept = default;
MtpDraft::~MtpDraft() = default;

int MtpDraft::acquire(int64_t kv_len) {
    for (int i = 0; i < int(slots_.size()); ++i) {
        if ((used_ & (uint64_t(1) << i)) == 0) {
            used_ |= uint64_t(1) << i;
            slots_[size_t(i)] = {.kv_len = kv_len};
            return i;
        }
    }
    return -1;
}

void MtpDraft::release(int slot) {
    if (!valid(slot))
        return;
    used_ &= ~(uint64_t(1) << slot);
    slots_[size_t(slot)] = {};
}

bool MtpDraft::ready(int slot) const {
    return valid(slot) && slots_[size_t(slot)].has_h;
}

void MtpDraft::invalidate(int slot) {
    if (!valid(slot))
        return;
    slots_[size_t(slot)].has_h = false;
    slots_[size_t(slot)].has_prev = false;
}

Status MtpDraft::run_step(const StepPlan& plan, std::span<const float*> h_in, bool need_logits, bool write_draft_h,
                          int32_t* out_token, const SampleTarget* sample, std::span<const ModelRuntime> rts) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::run_step: {} runtimes for {} ranks", rts.size(), ranks_.size());
    if (h_in.size() != ranks_.size())
        return make_error("MtpDraft::run_step: {} h inputs for {} ranks", h_in.size(), ranks_.size());
    const bool need_moe = !ranks_[0].rank.model->spec().moe_layers.empty();
    for (const ModelRuntime& rt : rts)
        if ((need_moe && rt.moe == nullptr) || rt.kv == nullptr || rt.states == nullptr)
            return make_error("MtpDraft::run_step: a runtime has no kv, states or (for MoE) moe");
    if (sample != nullptr && (sample->params == nullptr || sample->cand_ids == nullptr || sample->cand_q == nullptr))
        return make_error("MtpDraft::run_step: a sample target is missing params or candidate buffers");
    auto launch = [&](size_t r) -> Status {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        if (rts[r].moe != nullptr) {
            rts[r].moe->set_decode_use_cpu(false);
            rts[r].moe->set_prefill_streamed(false);
        }
        float* h_out = write_draft_h ? static_cast<float*>(rk.draft_h.data()) : nullptr;
        AM_TRY(const float* logits,
               rk.rank.model->mtp_forward(plan, h_in[r], rts[r], rk.rank.stream->get(), need_logits, h_out));
        if (r == 0 && need_logits && out_token != nullptr) {
            auto* id = static_cast<int32_t*>(draft_id_->device_ptr());
            if (sample != nullptr)
                kernels::sample_draft(logits, 1, n_vocab_, sample->params, id, sample->p, sample->cand_ids,
                                      sample->cand_q, n_cand_, draft_ws_->data(), draft_ws_->bytes(),
                                      rk.rank.stream->get());
            else
                kernels::sample_greedy(logits, 1, n_vocab_, id, rk.rank.stream->get());
        }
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
    // Only a sampled token is read back on the host. The no-logits steps (prefill population, catch-ups, the
    // n-gram resync replay) leave their output for the next launch on the same stream, so syncing them only
    // drains the pipeline and keeps the host idle.
    if (need_logits && out_token != nullptr)
        for (RankState& rk : ranks_)
            rk.rank.stream->sync();
    AM_CHECK(st0);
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

    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);
    const bool had_h = slots_[size_t(slot)].has_h;
    std::vector<const float*> h_first(ranks_.size());
    std::vector<const float*> h_rest(ranks_.size());
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* res = rk.rank.model->residual_ptr();
        if (had_h)
            gpu::copy_async(rk.draft_h.data(), h(r, slot), h_bytes, *rk.rank.stream);
        h_first[r] = (start > 0 && had_h) ? static_cast<const float*>(rk.draft_h.data())
                                          : static_cast<const float*>(rk.zero_h.data());
        if (n >= 2)
            gpu::copy_async(prev_h(r, slot), res + size_t(n - 2) * hc_dim_, h_bytes, *rk.rank.stream);
        else if (had_h)
            gpu::copy_async(prev_h(r, slot), rk.draft_h.data(), h_bytes, *rk.rank.stream);
        gpu::copy_async(h(r, slot), res + size_t(n - 1) * hc_dim_, h_bytes, *rk.rank.stream);
        if (n > 1) {
            if (n <= short_tokens_) {
                gpu::copy_async(rk.short_h.data(), res, size_t(n - 1) * h_bytes, *rk.rank.stream);
                h_rest[r] = static_cast<const float*>(rk.short_h.data());
            } else {
                h_rest[r] = res;
            }
        }
    }

    // The trunk chunk's cells and positions: text has one equal position per cell; a position table (image-like
    // prefill) is sliced with each piece.
    const SeqSlice& src = chunk.seqs[0];
    const int64_t start_tok = src.start_tok < 0 ? start : src.start_tok;
    const auto pos_at = [&](int64_t off) {
        return src.positions.empty() ? src.start_pos + off : int64_t(src.positions[size_t(4 * off)]);
    };
    const auto positions_for = [&](int64_t off, int64_t len) {
        return src.positions.empty() ? std::span<const int32_t>{}
                                     : src.positions.subspan(size_t(4 * off), size_t(4 * len));
    };
    const auto pool_for = [&](int64_t off, int64_t len) {
        return src.pool_positions.empty() ? std::span<const int32_t>{}
                                          : src.pool_positions.subspan(size_t(4 * off), size_t(4 * len));
    };
    StepPlan p1;
    p1.tokens = chunk.tokens.first(1);
    p1.seqs = {{.state_slot = src.state_slot,
                .first_token = 0,
                .n_tokens = 1,
                .start_pos = pos_at(0),
                .start_tok = start_tok,
                .positions = positions_for(0, 1),
                .pool_positions = pool_for(0, 1),
                .kv_pages = src.kv_pages,
                .ple_prev_tokens = {}}};
    AM_CHECK(run_step(p1, h_first, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts));

    if (n > 1) {
        // One post-prefill pass per the largest step the model's currently mapped buffers can serve. Without the
        // two-chunk trunk pipeline that is the whole chunk (`n - 1`), exactly as before; with it the trunk ran as two
        // halves, so the MTP block runs one half-sized pass per half. The chunk residual is contiguous in both cases.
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
                        .pool_positions = pool_for(off, len),
                        .kv_pages = src.kv_pages,
                        .ple_prev_tokens = {}}};
            std::vector<const float*> h_piece(ranks_.size());
            for (size_t r = 0; r < ranks_.size(); ++r)
                h_piece[r] = h_rest[r] + size_t(off - 1) * size_t(hc_dim_);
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
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        if (st.has_h)
            gpu::copy_async(prev_h(r, slot), h(r, slot), h_bytes, *rk.rank.stream);
        gpu::copy_async(h(r, slot), rk.rank.model->decode_residual_ptr(), h_bytes, *rk.rank.stream);
    }
    st.has_prev = st.has_h;
    st.has_h = true;
}

Status MtpDraft::after_plain(int slot, int64_t p, int64_t pos, std::span<const int32_t> tokens,
                             std::span<const int32_t> pages, int state_slot, std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return make_error("MtpDraft::after_plain: slot {} or {} runtimes for {} ranks", slot, rts.size(),
                          ranks_.size());
    Slot& st = slots_[size_t(slot)];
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
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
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
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
        const Status stp = run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
        if (!stp.ok())
            return stp;
        st.kv_len = p + 1;
    }
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        if (st.has_h)
            gpu::copy_async(prev_h(r, slot), h(r, slot), h_bytes, *rk.rank.stream);
        gpu::copy_async(h(r, slot), rk.rank.model->decode_residual_ptr(), h_bytes, *rk.rank.stream);
    }
    st.has_prev = st.has_h;
    st.has_h = true;
    return {};
}

Status MtpDraft::after_verify(int slot, int L, int64_t C, int64_t pos, std::span<const int32_t> tokens,
                              std::span<const int32_t> drafts, bool from_ngram, std::span<const int32_t> pages,
                              int state_slot, std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return make_error("MtpDraft::after_verify: slot {} or {} runtimes for {} ranks", slot, rts.size(),
                          ranks_.size());
    Slot& st = slots_[size_t(slot)];
    const int64_t n_done = C + L;
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);

    // An n-gram round commits tokens the MTP block never saw. Replay them through the MTP block BEFORE the residual
    // history moves, so its QSA KV ends exactly at n_done instead of leaving the drafter behind for the rest of the
    // request: token C is fed the stored h (the hidden at C-1), token C+i (i >= 1) the verify window's
    // final residual row i-1. `kv_len == C` means the chain was in sync when the window started; a chain that is
    // already behind cannot be rebuilt from this window, and the caller then keeps paying plain steps.
    if (from_ngram && st.has_h && st.has_prev && st.kv_len + 1 == C) {
        // A one-position deficit (one plain step since the last round, before after_plain existed or after a step
        // that could not draft): the token at C-1 and the hidden before it are still available.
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
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
        const Status caught = run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
        if (!caught.ok())
            return make_error("MtpDraft::after_verify: one-token catch-up at {} failed: {}", C - 1, caught.error().message);
        st.kv_len = C;
    }
    if (from_ngram && st.has_h && st.kv_len == C) {
        for (int64_t p = C; p < n_done; ++p) {
            const int32_t tok = p == C ? tokens[size_t(C)] : drafts[size_t(p - C - 1)];
            std::vector<const float*> h_in(ranks_.size());
            for (size_t r = 0; r < ranks_.size(); ++r) {
                RankState& rk = ranks_[r];
                gpu::set_device(rk.rank.device);
                const float* res = rk.rank.model->decode_residual_ptr();
                h_in[r] = p == C ? h(r, slot) : res + size_t(p - C - 1) * hc_dim_;
            }
            StepPlan sp;
            sp.tokens = std::span(&tok, 1);
            sp.seqs = {{.state_slot = state_slot,
                        .first_token = 0,
                        .n_tokens = 1,
                        .start_pos = pos + (p - C),
                        .start_tok = p,
                        .kv_pages = pages,
                        .ple_prev_tokens = {}}};
            const Status synced = run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts);
            if (!synced.ok())
                return make_error("MtpDraft::after_verify: n-gram sync at {} failed: {}", p, synced.error().message);
            st.kv_len = p + 1;
        }
    }

    for (size_t r = 0; r < ranks_.size(); ++r) {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        const float* res = rk.rank.model->decode_residual_ptr();
        if (L >= 2)
            gpu::copy_async(prev_h(r, slot), res + size_t(L - 2) * hc_dim_, h_bytes, *rk.rank.stream);
        else if (st.has_h)
            gpu::copy_async(prev_h(r, slot), h(r, slot), h_bytes, *rk.rank.stream);
        gpu::copy_async(h(r, slot), res + size_t(L - 1) * hc_dim_, h_bytes, *rk.rank.stream);
    }
    st.has_prev = (L >= 2 || st.has_h);
    st.has_h = true;
    if (st.kv_len > n_done)
        st.kv_len = n_done;
    return {};
}

bool MtpDraft::draft(int slot, int64_t n_done, int64_t next_pos, int k, std::span<const int32_t> tokens,
                     std::span<const int32_t> pages, int state_slot, const kernels::SamplingParams& sampling,
                     float p_min, Proposal& out, std::span<const ModelRuntime> rts) {
    out = {};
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
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
        if (run_step(cp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, nullptr, rts).ok())
            st.kv_len = n_done;
    }
    if (st.kv_len != n_done)
        return false;

    for (int j = 0; j < k; ++j) {
        const int32_t tok = (j == 0) ? tokens[size_t(n_done)] : out.tokens[size_t(j - 1)];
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
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
        auto* params = static_cast<kernels::SamplingParams*>(draft_params_->host());
        *params = sampling;
        params->step += uint64_t(j);
        SampleTarget sample{.params = static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                            .p = p_min > 0.0f ? static_cast<float*>(draft_p_->device_ptr()) : nullptr,
                            .cand_ids = cand_ids_ + size_t(j) * size_t(n_cand_),
                            .cand_q = cand_q_ + size_t(j) * size_t(n_cand_)};
        int32_t next_tok = 0;
        if (!run_step(dp, h_in, /*need_logits=*/true, /*write_draft_h=*/j + 1 < k, &next_tok, &sample, rts).ok()) {
            out = {};
            return false;
        }
        st.kv_len = n_done + j + 1;
        // The MTP KV for this position stays valid even when the proposal is dropped.
        if (p_min > 0.0f && *static_cast<const float*>(draft_p_->host()) < p_min) {
            ++out.gated;
            break;
        }
        out.tokens.push_back(next_tok);
    }
    out.cand_ids = cand_ids_;
    out.cand_q = cand_q_;
    out.n_cand = n_cand_;
    return true;
}

Status MtpDraft::warm_up(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                         std::span<const ModelRuntime> rts) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::warm_up: {} runtimes for {} ranks", rts.size(), ranks_.size());
    std::vector<const float*> h_in(ranks_.size());
    for (size_t r = 0; r < ranks_.size(); ++r)
        h_in[r] = zero_h ? static_cast<const float*>(ranks_[r].zero_h.data()) : ranks_[r].rank.model->residual_ptr();
    int32_t sampled = 0;
    if (!need_logits)
        return run_step(plan, h_in, /*need_logits=*/false, write_draft_h, nullptr, nullptr, rts);
    auto* params = static_cast<kernels::SamplingParams*>(draft_params_->host());
    *params = kernels::SamplingParams{.temperature = 0.0f};
    const SampleTarget sample{.params = static_cast<const kernels::SamplingParams*>(draft_params_->device_ptr()),
                              .cand_ids = cand_ids_,
                              .cand_q = cand_q_};
    return run_step(plan, h_in, /*need_logits=*/true, write_draft_h, &sampled, &sample, rts);
}

} // namespace am
