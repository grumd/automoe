#include "model/hy_v4_flash/engram_io.h"

#include "base/log.h"
#include "model/hy_v4_flash/engram_hash.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace am::hy_v4_flash_detail {

namespace {

constexpr size_t kAheadAlign = 256;

size_t align_up(size_t n, size_t align) {
    return ((n + align - 1) / align) * align;
}

std::span<const int32_t> engram_predecessors(const SequenceView* seq, int64_t first_cell, std::span<int32_t> out) {
    if (seq == nullptr || first_cell == 0 || out.empty())
        return {};
    const int64_t n = int64_t(out.size());
    for (int64_t k = 0; k < n; ++k)
        out[size_t(k)] = seq->token(first_cell - n + k);
    return out;
}

} // namespace

Result<std::unique_ptr<EngramIo>> EngramIo::open(const TensorInfo& table, const std::string& path,
                                                 const HyV4FlashConfig& cfg, int device, int io_threads) {
    AM_CHECK(gpu::probe_memops(device));
    std::unique_ptr<EngramIo> io(new EngramIo());
    io->cfg_ = cfg;
    io->n_engram_ = cfg.n_engram_modules();
    io->n_cols_ = cfg.engram_n_heads();
    AM_TRY(gpu::Doorbell db, gpu::Doorbell::create());
    io->ready_.emplace(std::move(db));
    io->prev_.resize(size_t(std::max(0, cfg.ple_ngram_size - 1)));
    AM_TRY(RowStore rows, RowStore::open(table, path, io_threads));
    io->row_bytes_ = rows.row_bytes();
    io->rows_.emplace(std::move(rows));
    return io;
}

const void* EngramIo::ahead_rows(int set) const {
    if (set < 1 || set > int(ahead_buf_.size()) || !ahead_buf_[size_t(set - 1)])
        return nullptr;
    return ahead_buf_[size_t(set - 1)]->host();
}

const float* EngramIo::ahead_valid(int set) const {
    if (set < 1 || set > int(ahead_buf_.size()) || !ahead_buf_[size_t(set - 1)])
        return nullptr;
    const auto* base = static_cast<const std::byte*>(ahead_buf_[size_t(set - 1)]->host());
    return reinterpret_cast<const float*>(base + ahead_valid_off_[size_t(set - 1)]);
}

void EngramIo::reserve(int max_tokens) {
    const size_t t = size_t(std::max(0, max_tokens));
    const size_t per_mod = t * size_t(n_cols_);
    row_ids_.reserve(size_t(n_engram_) * per_mod);
    tmp_ids_.reserve(per_mod);
    tmp_pos_.reserve(t);
    tmp_is_embd_.reserve(t);
}

int EngramIo::take_ahead(const StepPlan& plan) {
    cur_buf_ = -1;
    if (!ahead_.valid || ahead_.in_flight || plan.seqs.size() != 1)
        return 0;
    const SeqSlice& sl = plan.seqs[0];
    if (!sl.images.empty())
        return 0;
    const int64_t first_cell = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
    if (sl.seq == nullptr || sl.seq->id != ahead_.seq_id || first_cell != ahead_.first_cell || sl.n_tokens != ahead_.n)
        return 0;
    ahead_.valid = false;
    cur_buf_ = ahead_.buf;
    hits_.fetch_add(1, std::memory_order_relaxed);
    return cur_buf_ + 1;
}

Status EngramIo::read(const StepPlan& plan, void* raw_dst, float* valid_dst, uint64_t step_seq) {
    const size_t T = plan.tokens.size();
    const size_t per_mod = T * size_t(n_cols_);
    row_ids_.resize(size_t(n_engram_) * per_mod);
    for (int m = 0; m < int(n_engram_); ++m) {
        int64_t* mod_row_ids = row_ids_.data() + size_t(m) * per_mod;
        float* mod_valid = valid_dst + size_t(m) * per_mod;
        for (const SeqSlice& sl : plan.seqs) {
            const auto tokens = plan.tokens.subspan(size_t(sl.first_token), size_t(sl.n_tokens));
            const size_t slice_elems = size_t(sl.n_tokens) * size_t(n_cols_);
            tmp_ids_.resize(slice_elems);
            tmp_pos_.resize(size_t(sl.n_tokens));
            const int64_t first_cell = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
            for (int j = 0; j < sl.n_tokens; ++j)
                tmp_pos_[size_t(j)] = first_cell + j;
            std::span<const uint8_t> is_embd_span;
            if (!sl.images.empty()) {
                tmp_is_embd_.assign(size_t(sl.n_tokens), 0);
                const int64_t end_cell = first_cell + sl.n_tokens;
                for (const ImageSlice& img : sl.images) {
                    for (int32_t cell : img.cells) {
                        if (cell >= first_cell && cell < end_cell)
                            tmp_is_embd_[size_t(cell - first_cell)] = 1;
                    }
                }
                is_embd_span = tmp_is_embd_;
            }
            const auto valid_span = std::span(mod_valid + size_t(sl.first_token) * size_t(n_cols_), slice_elems);
            AM_CHECK(engram_hash_tokens(cfg_, m, tokens, engram_predecessors(sl.seq, first_cell, prev_), tmp_pos_,
                                        tmp_ids_, valid_span, is_embd_span));
            int64_t* dst_ids = mod_row_ids + size_t(sl.first_token) * size_t(n_cols_);
            for (size_t i = 0; i < slice_elems; ++i)
                dst_ids[i] = int64_t(tmp_ids_[i]);
        }
    }
    if (step_seq == 0)
        return rows_->gather(row_ids_, raw_dst);
    AM_CHECK(rows_->start_async(row_ids_, raw_dst, &*ready_, step_seq));
    in_flight_ = true;
    return {};
}

Status EngramIo::await(std::chrono::milliseconds timeout) {
    if (!in_flight_)
        return {};
    in_flight_ = false;
    Status st = rows_->wait_async(timeout);
    if (!st && ahead_.in_flight)
        ahead_.valid = false;
    ahead_.in_flight = false;
    return st;
}

void EngramIo::prefetch(const StepLookahead& next, int max_tokens) {
    const SequenceView* seq = next.seq;
    if (seq == nullptr || next.n_tokens <= 0 || next.n_tokens > max_tokens || next.first_cell < 0 ||
        next.first_cell + next.n_tokens > int64_t(seq->tokens.size()) || in_flight_)
        return;
    ahead_.valid = false; // replaced below, and its buffer may be reallocated
    const int buf = cur_buf_ >= 0 ? 1 - cur_buf_ : 0;
    const size_t total_max_rows = size_t(n_engram_) * size_t(max_tokens) * size_t(n_cols_);
    const size_t raw_bytes = align_up(total_max_rows * size_t(row_bytes_), kAheadAlign);
    const size_t valid_bytes = align_up(total_max_rows * sizeof(float), kAheadAlign);
    const size_t need_bytes = raw_bytes + valid_bytes;
    std::optional<gpu::PinnedBuffer>& dst = ahead_buf_[size_t(buf)];
    if (!dst || dst->bytes() < need_bytes) {
        dst.reset();
        auto created = gpu::PinnedBuffer::create(need_bytes);
        if (!created) {
            log_warn("HyV4Flash: Engram read-ahead buffer allocation ({:.1f} MiB) failed: {}",
                     double(need_bytes) / double(1 << 20), created.error().message);
            return;
        }
        dst.emplace(std::move(created).value());
    }
    ahead_valid_off_[size_t(buf)] = raw_bytes;
    auto* valid_base = reinterpret_cast<float*>(static_cast<std::byte*>(dst->host()) + raw_bytes);

    const size_t n_tok = size_t(next.n_tokens);
    const size_t per_mod = n_tok * size_t(n_cols_);
    std::vector<int64_t> rows(size_t(n_engram_) * per_mod);
    std::vector<int32_t> ids(per_mod);
    std::vector<int64_t> pos(n_tok);
    for (size_t j = 0; j < n_tok; ++j)
        pos[j] = next.first_cell + int64_t(j);
    const auto tokens = seq->tokens.subspan(size_t(next.first_cell), n_tok);
    const auto pred = engram_predecessors(seq, next.first_cell, prev_);
    for (int m = 0; m < int(n_engram_); ++m) {
        const auto valid_span = std::span(valid_base + size_t(m) * per_mod, per_mod);
        if (Status st = engram_hash_tokens(cfg_, m, tokens, pred, pos, ids, valid_span); !st) {
            log_warn("HyV4Flash: Engram read-ahead hash failed: {}", st.error().message);
            return;
        }
        int64_t* mod_rows = rows.data() + size_t(m) * per_mod;
        for (size_t i = 0; i < per_mod; ++i)
            mod_rows[i] = int64_t(ids[i]);
    }
    if (Status st = rows_->start_async(std::move(rows), dst->host()); !st) {
        log_warn("HyV4Flash: Engram read-ahead start failed: {}", st.error().message);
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

} // namespace am::hy_v4_flash_detail
