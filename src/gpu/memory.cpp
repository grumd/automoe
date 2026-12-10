#include "gpu/memory.h"

#include "base/log.h"
#include "gpu/cuda_check.h"
#include "gpu/device.h"

#include <algorithm>
#include <utility>

namespace am::gpu {

Result<DeviceBuffer> DeviceBuffer::create(int device, size_t bytes) {
    AM_CHECK(detail::init());
    detail::DeviceGuard guard(device);
    void* p = nullptr;
    AM_CUDA_TRY(cudaMalloc(&p, bytes));
    return DeviceBuffer(p, bytes, device);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      device_(std::exchange(other.device_, -1)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(bytes_, other.bytes_);
    std::swap(device_, other.device_);
    return *this;
}

DeviceBuffer::~DeviceBuffer() {
    if (data_ != nullptr) {
        detail::DeviceGuard guard(device_);
        AM_CUDA(cudaFree(data_));
    }
}

Result<PinnedBuffer> PinnedBuffer::create(size_t bytes) {
    AM_CHECK(detail::init());
    void* p = nullptr;
    AM_CUDA_TRY(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    return PinnedBuffer(p, bytes);
}

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
    : host_(std::exchange(other.host_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    std::swap(host_, other.host_);
    std::swap(bytes_, other.bytes_);
    return *this;
}

PinnedBuffer::~PinnedBuffer() {
    if (host_ != nullptr)
        AM_CUDA(cudaFreeHost(host_));
}

void copy_async(void* dst, const void* src, size_t bytes, const Stream& stream) {
    AM_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream.get()));
}

void copy_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    AM_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream));
}

Status copy_2d_async(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t height,
                     cudaStream_t stream) {
    AM_CUDA_TRY(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, height, cudaMemcpyDefault, stream));
    return {};
}

void memset_async(void* dst, int value, size_t bytes, const Stream& stream) {
    AM_CUDA(cudaMemsetAsync(dst, value, bytes, stream.get()));
}

void memset_async(void* dst, int value, size_t bytes, cudaStream_t stream) {
    AM_CUDA(cudaMemsetAsync(dst, value, bytes, stream));
}

struct ChunkPool::Impl {
    int device = -1;
    size_t chunk_bytes = 0;
    std::vector<CUmemGenericAllocationHandle> all;
    std::vector<CUmemGenericAllocationHandle> free;

    ~Impl() {
        // A VirtualBuffer still maps chunks: releasing them would leave it pointing at freed memory.
        if (free.size() != all.size())
            fatal("ChunkPool of device {} destroyed with {} chunks still mapped", device, all.size() - free.size());
        for (CUmemGenericAllocationHandle h : all)
            AM_CUDA(cuMemRelease(h));
    }
};

namespace {

CUmemAllocationProp chunk_prop(int device) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

CUmemAccessDesc access_desc(int device) {
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return desc;
}

} // namespace

Result<ChunkPool> ChunkPool::create(int device, size_t bytes) {
    AM_CHECK(detail::init());
    detail::DeviceGuard guard(device);
    CUmemAllocationProp prop = chunk_prop(device);
    auto impl = std::make_unique<Impl>();
    impl->device = device;
    AM_CUDA_TRY(cuMemGetAllocationGranularity(&impl->chunk_bytes, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    size_t chunks = bytes / impl->chunk_bytes;
    if (chunks == 0)
        return make_error("ChunkPool: {} bytes is less than one chunk ({} bytes) on device {}", bytes,
                          impl->chunk_bytes, device);
    for (size_t i = 0; i < chunks; ++i) {
        CUmemGenericAllocationHandle h{};
        AM_CUDA_TRY(cuMemCreate(&h, impl->chunk_bytes, &prop, 0));
        impl->all.push_back(h);
        impl->free.push_back(h);
    }

    // The first cuMemSetAccess on a fresh chunk scrubs it (~53 us per 2 MiB): pay that here, not at run time.
    CUdeviceptr va = 0;
    size_t total = chunks * impl->chunk_bytes;
    AM_CUDA_TRY(cuMemAddressReserve(&va, total, impl->chunk_bytes, 0, 0));
    for (size_t i = 0; i < chunks; ++i)
        AM_CUDA(cuMemMap(va + i * impl->chunk_bytes, impl->chunk_bytes, 0, impl->all[i], 0));
    CUmemAccessDesc desc = access_desc(device);
    AM_CUDA(cuMemSetAccess(va, total, &desc, 1));
    for (size_t i = 0; i < chunks; ++i)
        AM_CUDA(cuMemUnmap(va + i * impl->chunk_bytes, impl->chunk_bytes));
    AM_CUDA(cuMemAddressFree(va, total));
    return ChunkPool(std::move(impl));
}

ChunkPool::ChunkPool(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ChunkPool::ChunkPool(ChunkPool&&) noexcept = default;
ChunkPool& ChunkPool::operator=(ChunkPool&&) noexcept = default;
ChunkPool::~ChunkPool() = default;

int ChunkPool::device() const {
    return impl_->device;
}
size_t ChunkPool::chunk_bytes() const {
    return impl_->chunk_bytes;
}
size_t ChunkPool::total_chunks() const {
    return impl_->all.size();
}
size_t ChunkPool::free_chunks() const {
    return impl_->free.size();
}

struct VirtualBuffer::Impl {
    ChunkPool::Impl* pool = nullptr; // the pool's Impl does not move when the ChunkPool does
    CUdeviceptr va = 0;
    size_t max_chunks = 0;
    std::vector<CUmemGenericAllocationHandle> mapped; // mapped[i] backs chunk i
    std::vector<CUmemAccessDesc> access;

    CUdeviceptr chunk_va(size_t i) const { return va + i * pool->chunk_bytes; }

    // CUDA errors are fatal here: a half-done remap can't be rolled back safely.
    void map_to(size_t chunks) {
        detail::DeviceGuard guard(pool->device);
        size_t have = mapped.size();
        if (chunks > have) {
            for (size_t i = have; i < chunks; ++i) {
                CUmemGenericAllocationHandle h = pool->free.back();
                pool->free.pop_back();
                AM_CUDA(cuMemMap(chunk_va(i), pool->chunk_bytes, 0, h, 0));
                mapped.push_back(h);
            }
            // Access belongs to the mapping: every device is granted it again after a remap (measured).
            const size_t added = (chunks - have) * pool->chunk_bytes;
            AM_CUDA(cuMemSetAccess(chunk_va(have), added, access.data(), access.size()));
            // Recycled chunks may hold stale bytes from another region (ARCHITECTURE.md 4). cuMemsetD8 is async on
            // stream 0 for device memory, so sync stream 0 before returning so non-blocking streams see zeroes and
            // an immediate unmap cannot race with the memset.
            AM_CUDA(cuMemsetD8(chunk_va(have), 0, added));
            AM_CUDA(cuStreamSynchronize(nullptr));
        }
        while (mapped.size() > chunks) {
            AM_CUDA(cuMemUnmap(chunk_va(mapped.size() - 1), pool->chunk_bytes));
            pool->free.push_back(mapped.back());
            mapped.pop_back();
        }
    }

    ~Impl() {
        if (va == 0)
            return;
        map_to(0);
        AM_CUDA(cuMemAddressFree(va, max_chunks * pool->chunk_bytes));
    }
};

Result<VirtualBuffer> VirtualBuffer::reserve(ChunkPool& pool, size_t max_bytes, std::vector<int> access_devices) {
    ChunkPool::Impl* p = pool.impl_.get();
    if (std::ranges::find(access_devices, p->device) == access_devices.end())
        return make_error("VirtualBuffer: access_devices must include the pool's device {}", p->device);
    for (int d : access_devices)
        if (d != p->device && !can_access_peer(d, p->device))
            return make_error("VirtualBuffer: device {} has no P2P access to device {}", d, p->device);

    auto impl = std::make_unique<Impl>();
    impl->pool = p;
    impl->max_chunks = (max_bytes + p->chunk_bytes - 1) / p->chunk_bytes;
    if (impl->max_chunks == 0)
        return make_error("VirtualBuffer: max_bytes is 0");
    for (int d : access_devices)
        impl->access.push_back(access_desc(d));
    detail::DeviceGuard guard(p->device);
    AM_CUDA_TRY(cuMemAddressReserve(&impl->va, impl->max_chunks * p->chunk_bytes, p->chunk_bytes, 0, 0));
    return VirtualBuffer(std::move(impl));
}

VirtualBuffer::VirtualBuffer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VirtualBuffer::VirtualBuffer(VirtualBuffer&&) noexcept = default;
VirtualBuffer& VirtualBuffer::operator=(VirtualBuffer&&) noexcept = default;
VirtualBuffer::~VirtualBuffer() = default;

void* VirtualBuffer::data() const {
    return reinterpret_cast<void*>(impl_->va);
}
size_t VirtualBuffer::max_bytes() const {
    return impl_->max_chunks * impl_->pool->chunk_bytes;
}
size_t VirtualBuffer::mapped_bytes() const {
    return impl_->mapped.size() * impl_->pool->chunk_bytes;
}

Status VirtualBuffer::resize(size_t bytes) {
    ChunkPool::Impl* pool = impl_->pool;
    size_t chunks = (bytes + pool->chunk_bytes - 1) / pool->chunk_bytes;
    if (chunks > impl_->max_chunks)
        return make_error("VirtualBuffer::resize({}): more than max_bytes {}", bytes, max_bytes());
    if (chunks > impl_->mapped.size() && chunks - impl_->mapped.size() > pool->free.size())
        return make_error("VirtualBuffer::resize({}): needs {} more chunks, device {}'s pool has {} free", bytes,
                          chunks - impl_->mapped.size(), pool->device, pool->free.size());
    impl_->map_to(chunks);
    return {};
}

Status enable_peer_access(int device, int peer) {
    AM_CHECK(detail::init());
    if (!can_access_peer(device, peer))
        return make_error("device {} has no P2P access to device {}", device, peer);
    detail::DeviceGuard guard(device);
    cudaError_t err = cudaDeviceEnablePeerAccess(peer, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError(); // the runtime records it as the last error too
        return {};
    }
    AM_CUDA_TRY(err);
    return {};
}

void copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t bytes, const Stream& stream) {
    AM_CUDA(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream.get()));
}

void copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t bytes, cudaStream_t stream) {
    AM_CUDA(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream));
}

} // namespace am::gpu
