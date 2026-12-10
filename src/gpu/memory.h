#pragma once

#include "base/result.h"
#include "gpu/stream.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace am::gpu {

// Plain device allocation for memory that never resizes (dense weights). Not for the hot path.
class DeviceBuffer {
public:
    static Result<DeviceBuffer> create(int device, size_t bytes);
    DeviceBuffer(DeviceBuffer&&) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&&) noexcept;
    ~DeviceBuffer();

    void* data() const { return data_; }
    size_t bytes() const { return bytes_; }

private:
    DeviceBuffer(void* p, size_t n, int device) : data_(p), bytes_(n), device_(device) {}
    void* data_ = nullptr;
    size_t bytes_ = 0;
    int device_ = -1;
};

// Pinned host memory, mapped into every device's address space (zero-copy readable by kernels).
class PinnedBuffer {
public:
    static Result<PinnedBuffer> create(size_t bytes);
    PinnedBuffer(PinnedBuffer&&) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&&) noexcept;
    ~PinnedBuffer();

    void* host() const { return host_; }
    void* device_ptr() const { return host_; } // unified addressing: the same pointer works in kernels
    size_t bytes() const { return bytes_; }

private:
    PinnedBuffer(void* p, size_t n) : host_(p), bytes_(n) {}
    void* host_ = nullptr;
    size_t bytes_ = 0;
};

// Unified addressing: host, pinned and device pointers of any device, in any direction.
void copy_async(void* dst, const void* src, size_t bytes, const Stream& stream);
void copy_async(void* dst, const void* src, size_t bytes, cudaStream_t stream);
// Rows of `width` bytes between row strides `dst_pitch` and `src_pitch` (bytes). Returns the CUDA error instead of
// aborting, so a dump path can fail its step rather than write a stale buffer.
Status copy_2d_async(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t height,
                     cudaStream_t stream);
void memset_async(void* dst, int value, size_t bytes, const Stream& stream);
void memset_async(void* dst, int value, size_t bytes, cudaStream_t stream);

// All physical VRAM chunks of one device, created and pre-touched once at startup. At run time
// chunks are only mapped and unmapped (~40 us per 2 MiB vs ~100 us with create/release).
// The pool must outlive every VirtualBuffer that uses it.
class ChunkPool {
public:
    // `bytes` is rounded down to whole chunks of the device's VMM granularity.
    static Result<ChunkPool> create(int device, size_t bytes);
    ChunkPool(ChunkPool&&) noexcept;
    ChunkPool& operator=(ChunkPool&&) noexcept;
    ~ChunkPool();

    int device() const;
    size_t chunk_bytes() const;
    size_t total_chunks() const;
    size_t free_chunks() const;

private:
    friend class VirtualBuffer;
    struct Impl;
    explicit ChunkPool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// A fixed virtual address range whose mapped prefix grows and shrinks by chunks from a ChunkPool.
// data() never changes, so captured graphs stay valid across resizes (measured).
class VirtualBuffer {
public:
    // `access_devices` are granted access after every remap (peers must be re-granted). They must
    // include the pool's device, and every other one must have P2P access to it.
    static Result<VirtualBuffer> reserve(ChunkPool& pool, size_t max_bytes, std::vector<int> access_devices);
    VirtualBuffer(VirtualBuffer&&) noexcept;
    VirtualBuffer& operator=(VirtualBuffer&&) noexcept;
    ~VirtualBuffer();

    void* data() const;
    size_t max_bytes() const;
    size_t mapped_bytes() const;

    // Maps or unmaps chunks so that at least `bytes` (rounded up to chunks) are mapped. Newly mapped chunks are
    // zeroed before returning so recycled chunks never leak stale bytes (ARCHITECTURE.md 4). Shrinking requires
    // that no stream on any device can still touch the unmapped range: an unfenced unmap kills the process (measured).
    // The engine guarantees this by resizing only between fenced steps. Fails without changing anything when
    // `bytes` exceeds max_bytes() or the pool runs out of chunks; CUDA errors are fatal.
    Status resize(size_t bytes);

private:
    struct Impl;
    explicit VirtualBuffer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

Status enable_peer_access(int device, int peer);
void copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t bytes, const Stream& stream);
void copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t bytes, cudaStream_t stream);

} // namespace am::gpu
