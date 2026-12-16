#include "model/qwen4/ple_io.h"

#include "base/log.h"
#include "model/qwen4/step_history.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace am::qwen4_detail {

Result<std::unique_ptr<PleIo>> PleIo::open(const TensorInfo& table, const std::string& path, const PleHashConfig& hash,
                                           int device, int io_threads) {
    AM_CHECK(gpu::probe_memops(device));
    std::unique_ptr<PleIo> io(new PleIo());
    io->hash_ = hash;
    io->n_heads_ = hash.n_heads();
    AM_TRY(gpu::Doorbell db, gpu::Doorbell::create());
    io->ready_.emplace(std::move(db));
    io->prev_.resize(size_t(std::max(0, hash.ngram_size - 1)));
    AM_TRY(RowStore rows, RowStore::open(table, path, io_threads));
    io->row_bytes_ = rows.row_bytes();
    io->rows_.emplace(std::move(rows));
    return io;
}

const void* PleIo::ahead_rows(int set) const {
    if (set < 1 || set > int(ahead_buf_.size()) || !ahead_buf_[size_t(set - 1)])
        return nullptr;
    return ahead_buf_[size_t(set - 1)]->host();
}

int PleIo::take_ahead(const StepPlan& plan) {
    cur_buf_ = -1;
    if (!ahead_.valid || ahead_.in_flight || plan.seqs.size() != 1)
        return 0;
    const SeqSlice& sl = plan.seqs[0];
    const int64_t first_cell = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
    if (sl.seq == nullptr || sl.seq->id != ahead_.seq_id || first_cell != ahead_.first_cell || sl.n_tokens != ahead_.n)
        return 0;
    ahead_.valid = false;
    cur_buf_ = ahead_.buf;
    hits_.fetch_add(1, std::memory_order_relaxed);
    return cur_buf_ + 1;
}

Status PleIo::read(const StepPlan& plan, void* dst, uint64_t step_seq) {
    row_ids_.resize(plan.tokens.size() * size_t(n_heads_));
    for (const SeqSlice& sl : plan.seqs) {
        const auto tokens = plan.tokens.subspan(size_t(sl.first_token), size_t(sl.n_tokens));
        const auto rows = std::span(row_ids_).subspan(size_t(sl.first_token) * size_t(n_heads_),
                                                      size_t(sl.n_tokens) * size_t(n_heads_));
        const int64_t first_cell = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        AM_CHECK(ple_hash_tokens(hash_, tokens, ple_predecessors(sl.seq, first_cell, prev_), rows));
    }
    if (step_seq == 0)
        return rows_->gather(row_ids_, dst);
    AM_CHECK(rows_->start_async(row_ids_, dst, &*ready_, step_seq));
    in_flight_ = true;
    return {};
}

Status PleIo::await(std::chrono::milliseconds timeout) {
    if (!in_flight_)
        return {};
    in_flight_ = false;
    Status st = rows_->wait_async(timeout);
    if (!st && ahead_.in_flight)
        ahead_.valid = false;
    ahead_.in_flight = false;
    return st;
}

void PleIo::prefetch(const StepLookahead& next, int max_tokens) {
    const SequenceView* seq = next.seq;
    if (seq == nullptr || next.n_tokens <= 0 || next.n_tokens > max_tokens || next.first_cell < 0 ||
        next.first_cell + next.n_tokens > int64_t(seq->tokens.size()) || in_flight_)
        return;
    ahead_.valid = false; // replaced below, and its buffer may be reallocated
    const int buf = cur_buf_ >= 0 ? 1 - cur_buf_ : 0;
    const size_t need_bytes = size_t(max_tokens) * size_t(n_heads_) * size_t(row_bytes_);
    std::optional<gpu::PinnedBuffer>& dst = ahead_buf_[size_t(buf)];
    if (!dst || dst->bytes() < need_bytes) {
        dst.reset();
        auto created = gpu::PinnedBuffer::create(need_bytes);
        if (!created) {
            log_warn("Qwen4: PLE read-ahead buffer allocation ({:.1f} MiB) failed: {}",
                     double(need_bytes) / double(1 << 20), created.error().message);
            return;
        }
        dst.emplace(std::move(created).value());
    }
    std::vector<int64_t> rows(size_t(next.n_tokens) * size_t(n_heads_));
    const auto tokens = seq->tokens.subspan(size_t(next.first_cell), size_t(next.n_tokens));
    if (Status st = ple_hash_tokens(hash_, tokens, ple_predecessors(seq, next.first_cell, prev_), rows); !st) {
        log_warn("Qwen4: PLE read-ahead hash failed: {}", st.error().message);
        return;
    }
    if (Status st = rows_->start_async(std::move(rows), dst->host()); !st) {
        log_warn("Qwen4: PLE read-ahead start failed: {}", st.error().message);
        return;
    }
    in_flight_ = true;
    ahead_ = {.valid = true,
              .in_flight = true,
              .seq_id = seq->id,
              .first_cell = next.first_cell,
              .n = next.n_tokens,
              .buf = buf};
}

} // namespace am::qwen4_detail
