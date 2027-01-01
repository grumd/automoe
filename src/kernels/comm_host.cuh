#pragma once

// Internal device-side helpers for host-backed (mapped pinned memory) collective kernels.
// Uses only plain single-writer stores and PTX system-scope 64-bit release/acquire flags (SM 7.0+):
// zero PCIe host atomics (works on motherboards without PCIe AtomicOps) and zero L1/L2 stale-cache reads.

#include "kernels/comm.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace am::kernels {

__device__ __forceinline__ void comm_st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t comm_ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float comm_ld_cv_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float4 comm_ld_cv_f32x4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint64_t* comm_host_flag(uint64_t* flags_base, int rank, int block) {
    return flags_base + (int64_t(rank) * kHostLlMaxBlocks + block) * kHostFlagStrideU64;
}

__device__ __forceinline__ const uint64_t* comm_host_flag(const uint64_t* flags_base, int rank, int block) {
    return flags_base + (int64_t(rank) * kHostLlMaxBlocks + block) * kHostFlagStrideU64;
}

__device__ __forceinline__ void comm_host_wait_flag(const uint64_t* flag_ptr, uint64_t want) {
    while (comm_ld_acquire_sys_u64(flag_ptr) < want) {
        __nanosleep(32);
    }
}

// Single-CTA exact-FP32 all-reduce of `x[0..n_elems)` through mapped pinned host memory.
// Shares the same buffer/flag layout and `seq_dev` counter as comm_allreduce_f32_host so 1-CTA fused kernels
// (rms_norm_allreduce_f32_host) and multi-CTA standalone kernels interleave freely without races.
template <int block_size, bool vec>
__device__ __forceinline__ void comm_host_ll_allreduce_cta(float* __restrict__ x, int64_t n_elems, int rank,
                                                           int world_size, uint64_t* seq_dev, float* host_data,
                                                           uint64_t* host_flags, int64_t slot_stride) {
    const uint64_t seq = *seq_dev + 1;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    float* my_buf = host_data + (int64_t(rank) * 2 + slot) * slot_stride;

    if constexpr (vec) {
        const int64_t n4 = n_elems / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* my4 = reinterpret_cast<float4*>(my_buf);
        for (int64_t i4 = threadIdx.x; i4 < n4; i4 += block_size)
            my4[i4] = x4[i4];
        for (int64_t i = n4 * 4 + threadIdx.x; i < n_elems; i += block_size)
            my_buf[i] = x[i];
    } else {
        for (int64_t i = threadIdx.x; i < n_elems; i += block_size)
            my_buf[i] = x[i];
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        comm_st_release_sys_u64(comm_host_flag(host_flags, rank, 0), seq);
        for (int r = 0; r < world_size; ++r) {
            if (r != rank)
                comm_host_wait_flag(comm_host_flag(host_flags, r, 0), seq);
        }
    }
    __syncthreads();

    if constexpr (vec) {
        const int64_t n4 = n_elems / 4;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int64_t i4 = threadIdx.x; i4 < n4; i4 += block_size) {
            const float4 self = x4[i4];
            float4 acc = (rank == 0) ? self
                                     : comm_ld_cv_f32x4(reinterpret_cast<const float4*>(
                                                            host_data + slot * slot_stride) +
                                                        i4);
            for (int r = 1; r < world_size; ++r) {
                const float4 v = (r == rank) ? self
                                             : comm_ld_cv_f32x4(reinterpret_cast<const float4*>(
                                                                    host_data + (int64_t(r) * 2 + slot) * slot_stride) +
                                                                i4);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            x4[i4] = acc;
        }
        for (int64_t i = n4 * 4 + threadIdx.x; i < n_elems; i += block_size) {
            const float self = x[i];
            float acc = (rank == 0) ? self : comm_ld_cv_f32(host_data + slot * slot_stride + i);
            for (int r = 1; r < world_size; ++r) {
                const float v =
                    (r == rank) ? self : comm_ld_cv_f32(host_data + (int64_t(r) * 2 + slot) * slot_stride + i);
                acc += v;
            }
            x[i] = acc;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_elems; i += block_size) {
            const float self = x[i];
            float acc = (rank == 0) ? self : comm_ld_cv_f32(host_data + slot * slot_stride + i);
            for (int r = 1; r < world_size; ++r) {
                const float v =
                    (r == rank) ? self : comm_ld_cv_f32(host_data + (int64_t(r) * 2 + slot) * slot_stride + i);
                acc += v;
            }
            x[i] = acc;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0)
        *seq_dev = seq;
}

} // namespace am::kernels
