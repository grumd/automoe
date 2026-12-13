#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/doorbell.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace am {

// Reads rows of a large GGUF tensor that stays on disk into pinned memory.
class RowStore {
public:
    static Result<RowStore> open(const TensorInfo& tensor, const std::string& path, int io_threads);
    RowStore(RowStore&&) noexcept;
    RowStore& operator=(RowStore&&) noexcept;
    ~RowStore();

    uint64_t row_bytes() const;
    int64_t n_rows() const;
    // Blocking gather of rows[i] into dst + i * row_bytes().
    Status gather(std::span<const int64_t> rows, void* dst) const;
    // Asynchronous gather on the I/O worker pool (at most one in flight at a time). Validates `rows` and `dst`
    // upfront; returns immediately while workers read into `dst`. When all reads finish (or fail), rings
    // `doorbell->cpu_ring(ring_value)` if `doorbell != nullptr` so a waiting GPU stream never hangs.
    Status start_async(std::vector<int64_t> rows, void* dst, const gpu::Doorbell* doorbell = nullptr,
                       uint64_t ring_value = 0) const;
    // Waits up to `timeout` for the in-flight async gather (no-op if none). On timeout (watchdog), rings `doorbell`
    // if set so the GPU stream unblocks, logs an error, and returns an error Status.
    Status wait_async(std::chrono::milliseconds timeout = std::chrono::seconds(10)) const;
    // Injects a fixed sleep on async I/O workers before pread, for deterministic watchdog tests.
    void set_io_delay_for_test(std::chrono::milliseconds delay) const;

private:
    struct Impl;
    explicit RowStore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
