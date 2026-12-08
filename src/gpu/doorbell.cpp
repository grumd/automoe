#include "gpu/doorbell.h"

#include "gpu/cuda_check.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <sys/mman.h>
#include <unistd.h>
#include <thread>
#include <utility>

namespace am::gpu {

namespace {
// One page per doorbell: its own registration, and the counter's cache line to itself.
size_t counter_bytes() {
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? size_t(page) : 4096;
}
} // namespace

Result<Doorbell> Doorbell::create() {
    AM_CHECK(detail::init());
    // Mapped pinned memory: the device pointer equals the host pointer (unified addressing). A whole page of our own
    // is registered rather than a cudaHostAlloc suballocation: a suballocated chunk is not the base of a registration,
    // and the stream memory operations reject it (cudaHostGetDevicePointer and cuStreamWaitValue64 return
    // CUDA_ERROR_INVALID_VALUE when the chunk was carved from another device's pinned pool). Registering the page
    // keeps the counter's line to itself as well.
    const size_t bytes = counter_bytes();
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        return make_error("gpu::Doorbell::create: mmap: {}", std::strerror(errno));
    if (const cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        detail::failed(e)) {
        munmap(p, bytes);
        return detail::error(e, "cudaHostRegister");
    }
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
    if (counter_ != nullptr) {
        // cudaHostUnregister is the teardown barrier the blocking cudaFreeHost used to provide: it waits for in-flight
        // device accesses to the page before the page is unmapped.
        AM_CUDA(cudaHostUnregister(counter_));
        munmap(counter_, counter_bytes());
    }
}

void Doorbell::gpu_ring(const Stream& stream, uint64_t value) const {
    gpu_ring(stream.get(), value);
}

void Doorbell::gpu_ring(cudaStream_t stream, uint64_t value) const {
    // Flags 0: the write carries a memory barrier, so earlier work on the stream is visible before the ring.
    AM_CUDA(cuStreamWriteValue64(stream, reinterpret_cast<CUdeviceptr>(counter_), value, 0));
}

void Doorbell::gpu_wait(const Stream& stream, uint64_t value) const {
    gpu_wait(stream.get(), value);
}

void Doorbell::gpu_wait(cudaStream_t stream, uint64_t value) const {
    AM_CUDA(cuStreamWaitValue64(stream, reinterpret_cast<CUdeviceptr>(counter_), value, CU_STREAM_WAIT_VALUE_GEQ));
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

Status probe_memops(int device) {
    AM_CHECK(detail::init());
    AM_TRY(Stream stream, Stream::create(device));
    AM_TRY(Event done, Event::create(device, /*timing=*/false));
    AM_TRY(Doorbell db, Doorbell::create());

    detail::DeviceGuard guard(device);
    const auto ptr = reinterpret_cast<CUdeviceptr>(db.counter_);
    if (const CUresult rc = cuStreamWaitValue64(stream.get(), ptr, 1, CU_STREAM_WAIT_VALUE_GEQ); detail::failed(rc)) {
        return make_error("gpu::probe_memops: CUDA stream memops (wait) not supported on device {}: {}", device,
                          detail::error(rc, "cuStreamWaitValue64").message);
    }
    if (const CUresult rc = cuStreamWriteValue64(stream.get(), ptr, 2, 0); detail::failed(rc)) {
        db.cpu_ring(1);
        stream.sync();
        return make_error("gpu::probe_memops: CUDA stream memops (write) not supported on device {}: {}", device,
                          detail::error(rc, "cuStreamWriteValue64").message);
    }
    done.record(stream);
    db.cpu_ring(1);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!done.done()) {
        if (std::chrono::steady_clock::now() >= deadline)
            return make_error("gpu::probe_memops: stream memop wait timed out on device {}", device);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (db.load() != 2) {
        return make_error("gpu::probe_memops: expected doorbell value 2 after memop write on device {}, got {}", device,
                          db.load());
    }
    return {};
}

} // namespace am::gpu
