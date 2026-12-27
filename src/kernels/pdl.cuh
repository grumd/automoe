#pragma once

// Programmatic Dependent Launch (PDL) helpers for Hopper+ (sm_90+ / sm_120).
// Overlaps the launch and prologue of a dependent kernel with the execution of its predecessor in the same stream.
// Small producer kernels call pdl_trigger() at entry (or before epilogue reductions) to allow the next kernel's grid
// to launch concurrently; dependent kernels call pdl_wait() before reading any global memory written by the prior
// kernel (pdl_wait blocks until the primary grid has exited and flushed its memory writes).

#include "base/log.h"
#include "gpu/device.h"

#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <utility>

namespace am::kernels {

static __device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool pdl_enabled() {
    static const bool env_off = [] {
        const char* env = std::getenv("AUTOMOE_PDL");
        return env != nullptr && std::strcmp(env, "0") == 0;
    }();
    return !env_off && gpu::current_device_info().cc_major >= 9;
}

template <typename Kernel, typename... Args>
inline void launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args) {
    if (!pdl_enabled()) {
        kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
        return;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;
    if (const cudaError_t err = cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...); err != cudaSuccess) {
        gpu::check_last_error("launch_pdl");
        fatal("launch_pdl: cudaLaunchKernelEx failed ({})", int(err));
    }
}

} // namespace am::kernels
