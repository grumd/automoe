#pragma once

// Internal to the gpu module: error handling, one-time CUDA setup and the current-device guard.

#include "base/result.h"

#include <cuda.h>
#include <cuda_runtime.h>

namespace am::gpu::detail {

// Any CUDA error on the hot path is fatal (ARCHITECTURE.md section 9).
void check(cudaError_t err, const char* what);
void check(CUresult err, const char* what);

// For creation functions, which return the error instead. Clears the runtime's last error, so a failed
// allocation isn't reported again by a later check_last_error().
Error error(cudaError_t err, const char* what);
Error error(CUresult err, const char* what);

inline bool failed(cudaError_t err) {
    return err != cudaSuccess;
}
inline bool failed(CUresult err) {
    return err != CUDA_SUCCESS;
}

// Forces eager module loading before the first CUDA call and initializes the driver. Every entry point that
// can make the process's first CUDA call runs it; later calls return the cached result.
Status init();

// Makes `device` current and restores the previous device on scope exit.
class DeviceGuard {
public:
    explicit DeviceGuard(int device);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int prev_ = -1;
    int device_ = -1;
};

} // namespace am::gpu::detail

#define AM_CUDA(call) ::am::gpu::detail::check((call), #call)

// Returns the error of a failed CUDA call from a function returning Result or Status.
#define AM_CUDA_TRY(call)                                                                                              \
    do {                                                                                                               \
        if (auto am_cuda_err_ = (call); ::am::gpu::detail::failed(am_cuda_err_))                                       \
            return ::am::gpu::detail::error(am_cuda_err_, #call);                                                      \
    } while (0)
