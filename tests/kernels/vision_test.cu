// Test-only helper for the vision attention kernel: leave -inf/NaN in the dynamic shared memory of every SM.

#include <cstddef>
#include <cuda_runtime.h>

namespace {

// The no-opt-in shared memory limit: as much as any of the attention kernel's key tiles, so the pattern covers
// whatever it stages.
constexpr int kPoisonFloats = 48 * 1024 / int(sizeof(float));

__global__ void poison_shared_kernel() {
    extern __shared__ float smem[];
    for (int i = int(threadIdx.x); i < kPoisonFloats; i += int(blockDim.x))
        smem[i] = (i & 1) ? __int_as_float(0xff800000) : __int_as_float(0x7fc00000); // -inf, NaN
}

} // namespace

void poison_vision_shared(int blocks, cudaStream_t stream) {
    poison_shared_kernel<<<blocks, 256, size_t(kPoisonFloats) * sizeof(float), stream>>>();
}