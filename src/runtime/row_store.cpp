// Disk-backed row store for large GGUF tables (PLE).
// Design derived from Lowtide (row_store_ext.cpp, Apache-2.0): pread worker pool into caller-provided
// (pinned) memory with per-gather row deduplication, never faulting the GgufModel mmap.
// Uses buffered pread + POSIX_FADV_RANDOM (a benchmark showed identical cold latency to
// O_DIRECT and ~80x faster warm prefill on repeated prompts).

#include "base/log.h"
#include "gguf/quant.h"
#include "runtime/state.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace am {

namespace {

int pread_exact(int fd, uint8_t* buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        const ssize_t got = ::pread(fd, buf + done, n - done, off_t(off + done));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            return errno != 0 ? errno : EIO;
        }
        if (got == 0)
            return -1;
        done += size_t(got);
    }
    return 0;
}

Status validate_rows(std::span<const int64_t> rows, void* dst, int64_t nr, uint64_t rb, const char* fn) {
    if (rows.empty())
        return {};
    if (dst == nullptr)
        return make_error("{}: dst is null for {} rows", fn, rows.size());

    size_t total_dst_bytes = 0;
    if (__builtin_mul_overflow(rows.size(), size_t(rb), &total_dst_bytes))
        return make_error("{}: output byte size overflow", fn);

    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= nr)
            return make_error("{}: row {} at index {} out of range [0, {})", fn, rows[i], i, nr);
    }
    return {};
}

// Deduplicate repeated row ids within one gather: read each unique row once into its first destination
// slot, then copy to any duplicate slots after I/O finishes.
void dedupe_rows(std::span<const int64_t> rows, std::vector<std::pair<int64_t, size_t>>& unique_reads,
                 std::vector<std::pair<size_t, size_t>>& dup_copies) {
    unique_reads.clear();
    dup_copies.clear();
    unique_reads.reserve(rows.size());

    if (rows.size() <= 64) {
        for (size_t i = 0; i < rows.size(); ++i) {
            const int64_t r = rows[i];
            bool found = false;
            for (const auto& [ur, first_slot] : unique_reads) {
                if (ur == r) {
                    dup_copies.emplace_back(i, first_slot);
                    found = true;
                    break;
                }
            }
            if (!found)
                unique_reads.emplace_back(r, i);
        }
    } else {
        std::unordered_map<int64_t, size_t> seen;
        seen.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            auto [it, inserted] = seen.emplace(rows[i], i);
            if (inserted)
                unique_reads.emplace_back(rows[i], i);
            else
                dup_copies.emplace_back(i, it->second);
        }
    }
}

Status status_from_rc(int rc, const char* fn) {
    if (rc < 0)
        return make_error("{}: unexpected EOF during pread", fn);
    if (rc > 0)
        return make_error("{}: pread failed: {}", fn, std::strerror(rc));
    return {};
}

} // namespace

struct RowStore::Impl {
    int fd = -1;
    uint64_t file_offset = 0;
    uint64_t row_bytes = 0;
    int64_t n_rows = 0;

    mutable std::mutex gather_mu;
    mutable std::mutex pool_mu;
    mutable std::condition_variable work_cv;
    mutable std::condition_variable done_cv;
    std::vector<std::thread> workers;

    mutable uint64_t generation = 0;
    mutable bool stop = false;
    mutable size_t active_workers = 0;
    mutable bool job_is_async = false;

    mutable const std::pair<int64_t, size_t>* job_reads = nullptr;
    mutable size_t job_n_reads = 0;
    mutable uint8_t* job_dst = nullptr;
    mutable std::atomic<size_t> job_next{0};
    mutable std::atomic<int> job_err{0};

    // Async job state (protected by pool_mu).
    mutable std::vector<std::pair<int64_t, size_t>> async_unique_reads;
    mutable std::vector<std::pair<size_t, size_t>> async_dup_copies;
    mutable bool async_pending = false;
    mutable bool async_done = false;
    mutable bool async_timed_out = false;
    mutable const gpu::Doorbell* async_doorbell = nullptr;
    mutable uint64_t async_ring_value = 0;
    mutable Status async_status;
    mutable std::chrono::milliseconds test_delay{0};

    Impl(int fd_in, uint64_t off, uint64_t rb, int64_t nr) : fd(fd_in), file_offset(off), row_bytes(rb), n_rows(nr) {}

    void start_workers(int io_threads) {
        const int n_workers = std::max(1, io_threads);
        workers.reserve(size_t(n_workers));
        for (int i = 0; i < n_workers; ++i)
            workers.emplace_back([this] { worker_loop(); });
    }

    ~Impl() {
        {
            std::unique_lock<std::mutex> lk(pool_mu);
            done_cv.wait(lk, [&] { return active_workers == 0; });
            stop = true;
        }
        work_cv.notify_all();
        for (auto& t : workers)
            t.join();
        if (fd >= 0)
            ::close(fd);
    }

    void run_reads() const {
        for (;;) {
            if (job_err.load(std::memory_order_relaxed) != 0)
                return;
            const size_t idx = job_next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= job_n_reads)
                return;
            const auto [row_id, dst_slot] = job_reads[idx];
            const uint64_t off = file_offset + uint64_t(row_id) * row_bytes;
            uint8_t* out = job_dst + dst_slot * size_t(row_bytes);
            const int rc = pread_exact(fd, out, size_t(row_bytes), off);
            if (rc != 0) {
                int expected = 0;
                job_err.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
                return;
            }
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        for (;;) {
            std::chrono::milliseconds delay{0};
            bool is_async = false;
            {
                std::unique_lock<std::mutex> lk(pool_mu);
                work_cv.wait(lk, [&] { return stop || generation != my_gen; });
                if (stop)
                    return;
                my_gen = generation;
                is_async = job_is_async;
                delay = is_async ? test_delay : std::chrono::milliseconds{0};
            }
            if (delay.count() > 0)
                std::this_thread::sleep_for(delay);
            run_reads();
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                if (--active_workers == 0) {
                    if (is_async) {
                        const int rc = job_err.load(std::memory_order_relaxed);
                        if (rc == 0 && !async_timed_out) {
                            for (const auto& [dst_slot, src_slot] : async_dup_copies) {
                                std::memcpy(job_dst + dst_slot * size_t(row_bytes),
                                            job_dst + src_slot * size_t(row_bytes), size_t(row_bytes));
                            }
                        }
                        async_status = status_from_rc(rc, "RowStore::start_async");
                        if (async_doorbell != nullptr) {
                            async_doorbell->cpu_ring(async_ring_value);
                            async_doorbell = nullptr;
                        }
                        job_reads = nullptr;
                        job_n_reads = 0;
                        job_dst = nullptr;
                        async_done = true;
                    }
                    done_cv.notify_all();
                }
            }
        }
    }
};

RowStore::RowStore(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
RowStore::RowStore(RowStore&&) noexcept = default;
RowStore& RowStore::operator=(RowStore&&) noexcept = default;
RowStore::~RowStore() = default;

Result<RowStore> RowStore::open(const TensorInfo& tensor, const std::string& path, int io_threads) {
    if (io_threads <= 0)
        return make_error("RowStore::open: io_threads ({}) must be positive", io_threads);
    if (tensor.n_dims < 2 || tensor.ne[0] <= 0 || tensor.ne[1] <= 0 || tensor.ne[2] != 1 || tensor.ne[3] != 1)
        return make_error("RowStore::open: tensor '{}' must be a non-empty 2D table", tensor.name);

    const QuantInfo* qi = quant_info(tensor.type);
    if (qi == nullptr)
        return make_error("RowStore::open: unknown quant type for tensor '{}'", tensor.name);
    if (tensor.ne[0] % qi->block_elems != 0)
        return make_error("RowStore::open: tensor '{}' row length {} is not a multiple of block size {}", tensor.name,
                          tensor.ne[0], qi->block_elems);

    const uint64_t rb = am::row_bytes(*qi, tensor.ne[0]);
    if (rb == 0 || rb > size_t(std::numeric_limits<ssize_t>::max()))
        return make_error("RowStore::open: invalid row_bytes ({}) for tensor '{}'", rb, tensor.name);

    const int64_t nr = tensor.ne[1];
    uint64_t extent_bytes = 0;
    uint64_t end_offset = 0;
    if (__builtin_mul_overflow(uint64_t(nr), rb, &extent_bytes) ||
        __builtin_add_overflow(tensor.file_offset, extent_bytes, &end_offset) ||
        end_offset > uint64_t(std::numeric_limits<off_t>::max())) {
        return make_error("RowStore::open: tensor '{}' byte extent overflows", tensor.name);
    }
    if (tensor.bytes != 0 && tensor.bytes < extent_bytes)
        return make_error("RowStore::open: tensor '{}' bytes ({}) < expected ({})", tensor.name, tensor.bytes,
                          extent_bytes);

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return make_error("RowStore::open: failed to open '{}': {}", path, std::strerror(errno));

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        return make_error("RowStore::open: fstat '{}' failed: {}", path, std::strerror(e));
    }
    if (st.st_size < 0 || uint64_t(st.st_size) < end_offset) {
        ::close(fd);
        return make_error("RowStore::open: tensor '{}' extent [{}, {}) exceeds file '{}' size {}", tensor.name,
                          tensor.file_offset, end_offset, path, st.st_size);
    }

    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    auto impl = std::make_unique<Impl>(fd, tensor.file_offset, rb, nr);
    impl->start_workers(io_threads);
    return RowStore(std::move(impl));
}

uint64_t RowStore::row_bytes() const {
    return impl_->row_bytes;
}

int64_t RowStore::n_rows() const {
    return impl_->n_rows;
}

Status RowStore::gather(std::span<const int64_t> rows, void* dst) const {
    if (rows.empty())
        return {};
    AM_CHECK(validate_rows(rows, dst, impl_->n_rows, impl_->row_bytes, "RowStore::gather"));

    std::vector<std::pair<int64_t, size_t>> unique_reads;
    std::vector<std::pair<size_t, size_t>> dup_copies;
    dedupe_rows(rows, unique_reads, dup_copies);

    auto* dst_bytes = static_cast<uint8_t*>(dst);
    int rc = 0;
    {
        std::lock_guard<std::mutex> gather_lk(impl_->gather_mu);
        std::unique_lock<std::mutex> lk(impl_->pool_mu);
        if (impl_->async_pending || impl_->active_workers > 0)
            return make_error("RowStore::gather: an async gather is in flight");

        impl_->job_reads = unique_reads.data();
        impl_->job_n_reads = unique_reads.size();
        impl_->job_dst = dst_bytes;
        impl_->job_next.store(0, std::memory_order_relaxed);
        impl_->job_err.store(0, std::memory_order_relaxed);
        impl_->job_is_async = false;

        if (impl_->workers.size() <= 1 || unique_reads.size() <= 1) {
            impl_->active_workers = 1;
            lk.unlock();
            impl_->run_reads();
            lk.lock();
            impl_->active_workers = 0;
            impl_->done_cv.notify_all();
        } else {
            impl_->active_workers = impl_->workers.size();
            ++impl_->generation;
            lk.unlock();
            impl_->work_cv.notify_all();
            lk.lock();
            impl_->done_cv.wait(lk, [&] { return impl_->active_workers == 0; });
        }
        rc = impl_->job_err.load(std::memory_order_relaxed);
        impl_->job_reads = nullptr;
        impl_->job_n_reads = 0;
        impl_->job_dst = nullptr;
    }

    AM_CHECK(status_from_rc(rc, "RowStore::gather"));

    const uint64_t rb = impl_->row_bytes;
    for (const auto& [dst_slot, src_slot] : dup_copies)
        std::memcpy(dst_bytes + dst_slot * size_t(rb), dst_bytes + src_slot * size_t(rb), size_t(rb));
    return {};
}

Status RowStore::start_async(std::vector<int64_t> rows, void* dst, const gpu::Doorbell* doorbell,
                             uint64_t ring_value) const {
    AM_CHECK(validate_rows(rows, dst, impl_->n_rows, impl_->row_bytes, "RowStore::start_async"));

    if (rows.empty()) {
        std::unique_lock<std::mutex> lk(impl_->pool_mu);
        if (impl_->async_pending || impl_->active_workers > 0)
            return make_error("RowStore::start_async: an async gather is already in flight");
        lk.unlock();
        if (doorbell != nullptr)
            doorbell->cpu_ring(ring_value);
        return {};
    }

    std::vector<std::pair<int64_t, size_t>> unique_reads;
    std::vector<std::pair<size_t, size_t>> dup_copies;
    dedupe_rows(rows, unique_reads, dup_copies);

    {
        std::lock_guard<std::mutex> lk(impl_->pool_mu);
        if (impl_->async_pending || impl_->active_workers > 0)
            return make_error("RowStore::start_async: an async gather is already in flight");

        impl_->async_unique_reads = std::move(unique_reads);
        impl_->async_dup_copies = std::move(dup_copies);
        impl_->job_reads = impl_->async_unique_reads.data();
        impl_->job_n_reads = impl_->async_unique_reads.size();
        impl_->job_dst = static_cast<uint8_t*>(dst);
        impl_->job_next.store(0, std::memory_order_relaxed);
        impl_->job_err.store(0, std::memory_order_relaxed);
        impl_->job_is_async = true;
        impl_->async_pending = true;
        impl_->async_done = false;
        impl_->async_timed_out = false;
        impl_->async_doorbell = doorbell;
        impl_->async_ring_value = ring_value;
        impl_->async_status = {};
        impl_->active_workers = impl_->workers.size();
        ++impl_->generation;
    }
    impl_->work_cv.notify_all();
    return {};
}

Status RowStore::wait_async(std::chrono::milliseconds timeout) const {
    std::unique_lock<std::mutex> lk(impl_->pool_mu);
    if (!impl_->async_pending)
        return {};
    const bool finished = impl_->done_cv.wait_for(lk, timeout, [&] { return impl_->async_done; });
    if (!finished) {
        impl_->async_timed_out = true;
        int expected = 0;
        impl_->job_err.compare_exchange_strong(expected, ETIMEDOUT, std::memory_order_relaxed);
        if (impl_->async_doorbell != nullptr) {
            impl_->async_doorbell->cpu_ring(impl_->async_ring_value);
            impl_->async_doorbell = nullptr;
        }
        impl_->async_pending = false;
        log_error("RowStore: async gather timed out after {} ms (watchdog tripped)", timeout.count());
        return make_error("RowStore::wait_async: async gather timed out after {} ms", timeout.count());
    }
    impl_->async_pending = false;
    return std::move(impl_->async_status);
}

void RowStore::set_io_delay_for_test(std::chrono::milliseconds delay) const {
    std::lock_guard<std::mutex> lk(impl_->pool_mu);
    impl_->test_delay = delay;
}

} // namespace am
