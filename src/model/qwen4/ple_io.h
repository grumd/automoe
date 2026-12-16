#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "model/model.h"
#include "model/qwen4/ple_hash.h"
#include "runtime/row_store.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace am::qwen4_detail {

// Bounds a drain inside prepare(), for callers that did not await_io() first (the engine always does).
inline constexpr std::chrono::milliseconds kPleDrainTimeout = std::chrono::seconds(10);

// The PLE rows of Qwen4's table, which stays on disk. Rank 0 owns it; other ranks read its pinned buffers over PCIe.
// Each step's rows go to the step's pinned staging: asynchronously when the step has a doorbell sequence (the first PLE
// layer waits on the doorbell), else with a blocking gather. A prefetch() reads the next prefill chunk's rows into one
// of two read-ahead buffers while the GPU finishes the current chunk; that chunk's prepare() consumes them as staging
// set 1 + buffer.
class PleIo {
public:
    // Probes stream memops on `device` (its PLE layer waits on the doorbell) and opens the table in `path`.
    static Result<std::unique_ptr<PleIo>> open(const TensorInfo& table, const std::string& path,
                                               const PleHashConfig& hash, int device, int io_threads);
    PleIo(const PleIo&) = delete;
    PleIo& operator=(const PleIo&) = delete;
    ~PleIo() = default;

    uint64_t row_bytes() const { return row_bytes_; }
    const gpu::Doorbell& doorbell() const { return *ready_; }
    // The rows of staging set `set` >= 1 (a read-ahead buffer), null when that buffer was never allocated.
    const void* ahead_rows(int set) const;
    // The staging set the last prepare() reported: 1 + the consumed read-ahead buffer, or 0 for the fixed staging.
    int current_set() const { return cur_buf_ + 1; }
    uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
    // Sizes the host row-id scratch for steps of up to `max_tokens` tokens, so steps do not allocate.
    void reserve(int max_tokens) { row_ids_.reserve(size_t(max_tokens) * size_t(n_heads_)); }

    // Consumes the read-ahead when `plan` is exactly it (one sequence: its id, first cell and length) and returns its
    // staging set; else returns 0 and keeps the record, which a later chunk may still match.
    int take_ahead(const StepPlan& plan);
    // Hashes every slice of `plan` and reads its rows token-major into `dst`: asynchronously, ringing the doorbell
    // with `step_seq`, when step_seq > 0; else blocking.
    Status read(const StepPlan& plan, void* dst, uint64_t step_seq);
    // Waits for the read in flight, if any. A failed read-ahead is dropped, so its chunk reads its own rows.
    Status await(std::chrono::milliseconds timeout);
    // Starts reading `next`'s rows into the read-ahead buffer the current step does not read. Chunks over
    // `max_tokens` (the largest step the buffers serve) are not prefetched. Never blocks; failures only log.
    void prefetch(const StepLookahead& next, int max_tokens);

private:
    PleIo() = default;
    struct Ahead {
        bool valid = false;
        bool in_flight = false;
        uint64_t seq_id = 0;
        int64_t first_cell = 0;
        int n = 0;
        int buf = 0;
    };

    PleHashConfig hash_;
    int64_t n_heads_ = 0;
    uint64_t row_bytes_ = 0;
    std::optional<gpu::Doorbell> ready_;
    std::array<std::optional<gpu::PinnedBuffer>, 2> ahead_buf_;
    Ahead ahead_;
    int cur_buf_ = -1;       // the read-ahead buffer the current step reads, -1 for the fixed staging
    bool in_flight_ = false; // an async read (the step's or the read-ahead) not awaited yet
    std::atomic<uint64_t> hits_{0};
    std::vector<int64_t> row_ids_;
    std::vector<int32_t> prev_;
    // Last: destroyed first, so ~RowStore() joins the I/O workers before the buffers and the doorbell go.
    std::optional<RowStore> rows_;
};

} // namespace am::qwen4_detail
