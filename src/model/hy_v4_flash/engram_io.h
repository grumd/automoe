#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"
#include "model/model.h"
#include "runtime/row_store.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace am::hy_v4_flash_detail {

// Bounds a drain inside prepare(), for callers that did not await_io() first (the engine always does).
inline constexpr std::chrono::milliseconds kEngramDrainTimeout = std::chrono::seconds(10);

// Disk-backed Engram lookup rows for Hy4.1-flash's shared per_layer_token_embd.weight table.
// Each step's rows (module-major [n_engram][T][n_cols]) and per-token validity masks (module-major
// [n_engram][T][n_cols] F32) go into pinned staging: asynchronously when the step has a doorbell sequence (the first
// Engram layer waits on the doorbell), else with a blocking gather. A prefetch() reads the next prefill chunk's rows
// and validity masks into one of two read-ahead buffers while the GPU finishes the current chunk; that chunk's
// prepare() consumes them as staging set 1 + buffer.
class EngramIo {
public:
    // Probes stream memops on `device` (the first Engram layer waits on the doorbell) and opens the table in `path`.
    static Result<std::unique_ptr<EngramIo>> open(const TensorInfo& table, const std::string& path,
                                                  const HyV4FlashConfig& cfg, int device, int io_threads);
    EngramIo(const EngramIo&) = delete;
    EngramIo& operator=(const EngramIo&) = delete;
    ~EngramIo() = default;

    uint64_t row_bytes() const { return row_bytes_; }
    const gpu::Doorbell& doorbell() const { return *ready_; }
    // The raw rows and F32 valid masks of staging set `set` >= 1 (a read-ahead buffer), null when not allocated.
    const void* ahead_rows(int set) const;
    const float* ahead_valid(int set) const;
    int current_set() const { return cur_buf_ + 1; }
    uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }

    // Sizes the host scratch for steps of up to `max_tokens` tokens, so steps do not allocate.
    void reserve(int max_tokens);

    // Consumes the read-ahead when `plan` is exactly it (one sequence: its id, first cell and length) and returns its
    // staging set; else returns 0 and keeps the record, which a later chunk may still match.
    int take_ahead(const StepPlan& plan);
    // Hashes every slice of `plan` for every Engram module, writes module-major F32 validity into `valid_dst`, and
    // reads the raw rows module-major into `raw_dst`: asynchronously, ringing the doorbell with `step_seq`, when
    // step_seq > 0; else blocking.
    Status read(const StepPlan& plan, void* raw_dst, float* valid_dst, uint64_t step_seq);
    // Waits for the read in flight, if any. A failed read-ahead is dropped, so its chunk reads its own rows.
    Status await(std::chrono::milliseconds timeout);
    // Starts reading `next`'s rows into the read-ahead buffer the current step does not read. Chunks over
    // `max_tokens` (the largest step the buffers serve) are not prefetched. Never blocks; failures only log.
    void prefetch(const StepLookahead& next, int max_tokens);

private:
    EngramIo() = default;
    struct Ahead {
        bool valid = false;
        bool in_flight = false;
        uint64_t seq_id = 0;
        int64_t first_cell = 0;
        int n = 0;
        int buf = 0;
    };

    HyV4FlashConfig cfg_;
    int64_t n_engram_ = 0;
    int64_t n_cols_ = 0;
    uint64_t row_bytes_ = 0;
    std::optional<gpu::Doorbell> ready_;
    std::array<std::optional<gpu::PinnedBuffer>, 2> ahead_buf_;
    std::array<size_t, 2> ahead_valid_off_{0, 0};
    Ahead ahead_;
    int cur_buf_ = -1;       // the read-ahead buffer the current step reads, -1 for the fixed staging
    bool in_flight_ = false; // an async read (the step's or the read-ahead) not awaited yet
    std::atomic<uint64_t> hits_{0};
    std::vector<int64_t> row_ids_;
    std::vector<int32_t> tmp_ids_;
    std::vector<int64_t> tmp_pos_;
    std::vector<uint8_t> tmp_is_embd_;
    std::vector<int32_t> prev_;
    // Last: destroyed first, so ~RowStore() joins the I/O workers before the buffers and the doorbell go.
    std::optional<RowStore> rows_;
};

} // namespace am::hy_v4_flash_detail
