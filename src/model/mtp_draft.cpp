#include "model/mtp_draft.h"

#include "gpu/device.h"
#include "kernels/sampler.h"

#include <thread>
#include <utility>

namespace am {

Result<MtpDraft> MtpDraft::create(std::vector<Rank> ranks, int max_seqs, int short_tokens) {
    if (ranks.empty() || ranks.size() > 2)
        return make_error("MtpDraft::create: expected 1 or 2 ranks, got {}", ranks.size());
    if (max_seqs < 1 || max_seqs > 64)
        return make_error("MtpDraft::create: max_seqs {} outside [1, 64]", max_seqs);
    if (short_tokens < 1)
        return make_error("MtpDraft::create: short_tokens {} must be positive", short_tokens);
    for (const Rank& r : ranks)
        if (r.model == nullptr || r.stream == nullptr)
            return make_error("MtpDraft::create: a rank has no model or stream");
    const Qwen4Config& c = ranks[0].model->config();
    if (!ranks[0].model->has_mtp())
        return make_error("MtpDraft::create: the model was not loaded with MTP weights");

    MtpDraft out;
    out.hc_dim_ = int(size_t(c.hc_count) * size_t(c.n_embd));
    out.short_tokens_ = short_tokens;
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
                          int32_t* out_token, std::span<const ModelRuntime> rts) {
    if (!valid_rts(rts))
        return make_error("MtpDraft::run_step: {} runtimes for {} ranks", rts.size(), ranks_.size());
    if (h_in.size() != ranks_.size())
        return make_error("MtpDraft::run_step: {} h inputs for {} ranks", h_in.size(), ranks_.size());
    for (const ModelRuntime& rt : rts)
        if (rt.moe == nullptr || rt.kv == nullptr || rt.states == nullptr)
            return make_error("MtpDraft::run_step: a runtime has no moe, kv or states");
    auto launch = [&](size_t r) -> Status {
        RankState& rk = ranks_[r];
        gpu::set_device(rk.rank.device);
        rts[r].moe->set_decode_use_cpu(false);
        rts[r].moe->set_prefill_streamed(false);
        float* h_out = write_draft_h ? static_cast<float*>(rk.draft_h.data()) : nullptr;
        AM_TRY(const float* logits,
               rk.rank.model->mtp_forward(plan, h_in[r], rts[r], rk.rank.stream->get(), need_logits, h_out));
        if (r == 0 && need_logits && out_token != nullptr)
            kernels::sample_greedy(logits, 1, n_vocab_, static_cast<int32_t*>(draft_id_->device_ptr()),
                                   rk.rank.stream->get());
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

    StepPlan p1;
    p1.tokens = chunk.tokens.first(1);
    p1.seqs = {{.state_slot = chunk.seqs[0].state_slot,
                .first_token = 0,
                .n_tokens = 1,
                .start_pos = start,
                .kv_pages = chunk.seqs[0].kv_pages,
                .ple_prev_tokens = {}}};
    AM_CHECK(run_step(p1, h_first, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, rts));

    if (n > 1) {
        StepPlan p2;
        p2.tokens = chunk.tokens.subspan(1);
        p2.seqs = {{.state_slot = chunk.seqs[0].state_slot,
                    .first_token = 0,
                    .n_tokens = n - 1,
                    .start_pos = start + 1,
                    .kv_pages = chunk.seqs[0].kv_pages,
                    .ple_prev_tokens = {}}};
        AM_CHECK(run_step(p2, h_rest, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, rts));
    }

    Slot& st = slots_[size_t(slot)];
    st.kv_len = start + n;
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

Status MtpDraft::after_verify(int slot, int L, int64_t C, std::span<const int32_t> tokens,
                              std::span<const int32_t> drafts, bool from_ngram, std::span<const int32_t> pages,
                              int state_slot, std::span<const ModelRuntime> rts) {
    if (!valid(slot) || !valid_rts(rts))
        return make_error("MtpDraft::after_verify: slot {} or {} runtimes for {} ranks", slot, rts.size(),
                          ranks_.size());
    Slot& st = slots_[size_t(slot)];
    const int64_t n_done = C + L;
    const size_t h_bytes = size_t(hc_dim_) * sizeof(float);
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
    if (from_ngram && st.kv_len < n_done) {
        // Sync the MTP KV for the tokens the n-gram round committed, so MTP stays ready for the next round.
        const int64_t n_sync = n_done - st.kv_len;
        if (n_sync > 0 && n_sync <= L) {
            std::vector<int32_t> sync_toks;
            sync_toks.reserve(size_t(n_sync));
            for (int64_t p = st.kv_len; p < n_done; ++p)
                sync_toks.push_back(p == C ? tokens[size_t(C)] : drafts[size_t(p - C - 1)]);
            // Token C uses the old h (now in prev_h when L == 1); skip the multi-token sync if L > 1.
            if (st.kv_len == C && n_sync == 1 && st.has_prev) {
                std::vector<const float*> h_in(ranks_.size());
                for (size_t r = 0; r < ranks_.size(); ++r)
                    h_in[r] = prev_h(r, slot);
                StepPlan sp;
                sp.tokens = sync_toks;
                sp.seqs = {{.state_slot = state_slot,
                            .first_token = 0,
                            .n_tokens = 1,
                            .start_pos = C,
                            .kv_pages = pages,
                            .ple_prev_tokens = {}}};
                if (run_step(sp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, rts).ok())
                    st.kv_len = C + 1;
            }
        }
    }
    return {};
}

bool MtpDraft::draft(int slot, int64_t n_done, int k, std::span<const int32_t> tokens, std::span<const int32_t> pages,
                     int state_slot, std::vector<int32_t>& out, std::span<const ModelRuntime> rts) {
    out.clear();
    if (!valid(slot) || !valid_rts(rts) || k < 1 || n_done < 1 || size_t(n_done) >= tokens.size())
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
                    .start_pos = n_done - 1,
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
        if (run_step(cp, h_in, /*need_logits=*/false, /*write_draft_h=*/false, nullptr, rts).ok())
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
                    .start_pos = n_done + j,
                    .kv_pages = pages,
                    .ple_prev_tokens = {}}};
        int32_t next_tok = 0;
        if (!run_step(dp, h_in, /*need_logits=*/true, /*write_draft_h=*/j + 1 < k, &next_tok, rts).ok()) {
            out.clear();
            return false;
        }
        out.push_back(next_tok);
        st.kv_len = n_done + j + 1;
    }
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
    return run_step(plan, h_in, need_logits, write_draft_h, need_logits ? &sampled : nullptr, rts);
}

} // namespace am
