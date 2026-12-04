#include "gpu/doorbell.h"

#include "gpu/cuda_check.h"

#include <atomic>
#include <immintrin.h>
#include <new>
#include <utility>

namespace am::gpu {

Result<Doorbell> Doorbell::create() {
    AM_CHECK(detail::init());
    void* p = nullptr;
    // Mapped pinned memory: the device pointer equals the host pointer (unified addressing). cudaHostAlloc
    // suballocates small sizes, so ask for a whole cache line to keep the counter's line to itself.
    AM_CUDA_TRY(
        cudaHostAlloc(&p, std::hardware_destructive_interference_size, cudaHostAllocMapped | cudaHostAllocPortable));
    auto* counter = static_cast<uint64_t*>(p);
    std::atomic_ref<uint64_t>(*counter).store(0, std::memory_order_release);
    return Doorbell(counter);
}

Doorbell::Doorbell(Doorbell&& other) noexcept : counter_(std::exchange(other.counter_, nullptr)) {}

Doorbell& Doorbell::operator=(Doorbell&& other) noexcept {
    std::swap(counter_, other.counter_);
    return *this;
}

Doorbell::~Doorbell() {
    if (counter_ != nullptr)
        AM_CUDA(cudaFreeHost(counter_));
}

void Doorbell::gpu_ring(const Stream& stream, uint64_t value) const {
    // Flags 0: the write carries a memory barrier, so earlier work on the stream is visible before the ring.
    AM_CUDA(cuStreamWriteValue64(stream.get(), reinterpret_cast<CUdeviceptr>(counter_), value, 0));
}

void Doorbell::gpu_wait(const Stream& stream, uint64_t value) const {
    AM_CUDA(
        cuStreamWaitValue64(stream.get(), reinterpret_cast<CUdeviceptr>(counter_), value, CU_STREAM_WAIT_VALUE_GEQ));
}

void Doorbell::cpu_ring(uint64_t value) const {
    std::atomic_ref<uint64_t>(*counter_).store(value, std::memory_order_release);
}

void Doorbell::cpu_wait(uint64_t value) const {
    while (load() < value)
        _mm_pause();
}

uint64_t Doorbell::load() const {
    return std::atomic_ref<uint64_t>(*counter_).load(std::memory_order_acquire);
}

} // namespace am::gpu
