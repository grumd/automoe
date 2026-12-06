// Disk-backed row store for large GGUF tables (PLE).
// Design derived from Lowtide (row_store_ext.cpp, Apache-2.0): pread worker pool into caller-provided
// (pinned) memory with per-gather row deduplication, never faulting the GgufModel mmap.
// Uses buffered pread + POSIX_FADV_RANDOM (a benchmark showed identical cold latency to
// O_DIRECT and ~80x faster warm prefill on repeated prompts).

#include "gguf/quant.h"
#include "runtime/state.h"

#include <atomic>
#include <cerrno>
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
    std::vector<std::thread> helpers;

    mutable uint64_t generation = 0;
    mutable bool stop = false;
    mutable size_t active_helpers = 0;

    mutable const std::pair<int64_t, size_t>* job_reads = nullptr;
    mutable size_t job_n_reads = 0;
    mutable uint8_t* job_dst = nullptr;
    mutable std::atomic<size_t> job_next{0};
    mutable std::atomic<int> job_err{0};

    Impl(int fd_in, uint64_t off, uint64_t rb, int64_t nr, int io_threads)
        : fd(fd_in), file_offset(off), row_bytes(rb), n_rows(nr) {
        const int n_helpers = io_threads - 1;
        helpers.reserve(size_t(n_helpers));
        for (int i = 0; i < n_helpers; ++i)
            helpers.emplace_back([this] { worker_loop(); });
    }

    ~Impl() {
        if (!helpers.empty()) {
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                stop = true;
            }
            work_cv.notify_all();
            for (auto& t : helpers)
                t.join();
        }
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
            {
                std::unique_lock<std::mutex> lk(pool_mu);
                work_cv.wait(lk, [&] { return stop || generation != my_gen; });
                if (stop)
                    return;
                my_gen = generation;
            }
            run_reads();
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                if (--active_helpers == 0)
                    done_cv.notify_one();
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

    return RowStore(std::make_unique<Impl>(fd, tensor.file_offset, rb, nr, io_threads));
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
    if (dst == nullptr)
        return make_error("RowStore::gather: dst is null for {} rows", rows.size());

    const int64_t nr = impl_->n_rows;
    const uint64_t rb = impl_->row_bytes;

    size_t total_dst_bytes = 0;
    if (__builtin_mul_overflow(rows.size(), size_t(rb), &total_dst_bytes))
        return make_error("RowStore::gather: output byte size overflow");

    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= nr)
            return make_error("RowStore::gather: row {} at index {} out of range [0, {})", rows[i], i, nr);
    }

    // Deduplicate repeated row ids within this gather: read each unique row once into its first destination
    // slot, then copy to any duplicate slots after I/O finishes.
    std::vector<std::pair<int64_t, size_t>> unique_reads;
    std::vector<std::pair<size_t, size_t>> dup_copies;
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

    auto* dst_bytes = static_cast<uint8_t*>(dst);
    int rc = 0;
    {
        std::lock_guard<std::mutex> gather_lk(impl_->gather_mu);
        impl_->job_reads = unique_reads.data();
        impl_->job_n_reads = unique_reads.size();
        impl_->job_dst = dst_bytes;
        impl_->job_next.store(0, std::memory_order_relaxed);
        impl_->job_err.store(0, std::memory_order_relaxed);

        if (impl_->helpers.empty() || unique_reads.size() <= 1) {
            impl_->run_reads();
        } else {
            {
                std::lock_guard<std::mutex> lk(impl_->pool_mu);
                impl_->active_helpers = impl_->helpers.size();
                ++impl_->generation;
            }
            impl_->work_cv.notify_all();
            impl_->run_reads();
            {
                std::unique_lock<std::mutex> lk(impl_->pool_mu);
                impl_->done_cv.wait(lk, [&] { return impl_->active_helpers == 0; });
            }
        }
        rc = impl_->job_err.load(std::memory_order_relaxed);
        impl_->job_reads = nullptr;
        impl_->job_n_reads = 0;
        impl_->job_dst = nullptr;
    }

    if (rc < 0)
        return make_error("RowStore::gather: unexpected EOF during pread");
    if (rc > 0)
        return make_error("RowStore::gather: pread failed: {}", std::strerror(rc));

    for (const auto& [dst_slot, src_slot] : dup_copies) {
        std::memcpy(dst_bytes + dst_slot * size_t(rb), dst_bytes + src_slot * size_t(rb), size_t(rb));
    }
    return {};
}

} // namespace am
