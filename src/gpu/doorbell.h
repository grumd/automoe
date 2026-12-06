#pragma once

#include "base/result.h"
#include "gpu/stream.h"

#include <cstdint>

namespace am::gpu {

// A monotonically increasing 64-bit counter in mapped pinned memory, rung and awaited by GPU streams
// (stream memops) and CPU threads (plain atomics). Values are step sequence numbers, starting at 1:
// a wait for `v` passes once the counter is >= v. Inside a graph capture the value is a placeholder
// that Graph::launch patches to the step's sequence number.
class Doorbell {
public:
    static Result<Doorbell> create();
    Doorbell(Doorbell&&) noexcept;
    Doorbell& operator=(Doorbell&&) noexcept;
    ~Doorbell();

    void gpu_ring(const Stream& stream, uint64_t value) const;
    void gpu_ring(cudaStream_t stream, uint64_t value) const;
    void gpu_wait(const Stream& stream, uint64_t value) const;
    void gpu_wait(cudaStream_t stream, uint64_t value) const;

    void cpu_ring(uint64_t value) const;
    void cpu_wait(uint64_t value) const; // spins with pause: callers sleep on a futex between steps instead
    uint64_t load() const;
    // Mapped pinned pointer (identical on host and device under unified addressing), for GPU-side fast-path rings.
    uint64_t* ptr() const { return counter_; }

private:
    friend Status probe_memops(int device);
    explicit Doorbell(uint64_t* counter) : counter_(counter) {}
    uint64_t* counter_ = nullptr;
};

// Functional probe verifying CUDA stream memory operations (wait + write) on `device` at startup (ARCHITECTURE.md 9).
Status probe_memops(int device);

} // namespace am::gpu
