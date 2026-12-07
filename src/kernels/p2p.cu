// Two-rank P2P all-reduce and gather kernels.
//
// The 1-CTA LL protocol (p2p_allreduce_f32_ll) is adapted from Lowtide (https://github.com/freetoken-ai/lowtide)
// at commit 8e714fc, file python/freetoken/kernel/csrc/jit/p2p_allreduce.cuh. Apache-2.0 license.

#include "gpu/device.h"
#include "kernels/p2p.h"

#include <algorithm>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kLlThreads = 512;
constexpr int kCopyThreads = 256;

// Never emits flag 0 (which is the initial zeroed inbox state) even after uint32 wraparound.
__device__ __forceinline__ uint32_t seq_to_flag(uint64_t seq) {
    const uint32_t f = static_cast<uint32_t>(seq);
    return f == 0u ? 1u : f;
}

__global__ void __launch_bounds__(kLlThreads) k_p2p_allreduce_f32_ll(float* __restrict__ x, int64_t n_elems,
                                                                     uint64_t* seq_dev, const uint2* my_lines,
                                                                     uint2* peer_lines, int64_t slot_lines) {
    const uint64_t seq = *seq_dev + 1;
    const uint32_t flag = seq_to_flag(seq);
    const int64_t off = static_cast<int64_t>(seq & 1u) * slot_lines;

    for (int64_t i = threadIdx.x; i < n_elems; i += kLlThreads) {
        const uint32_t bits = __float_as_uint(x[i]);
        asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_lines + off + i), "r"(bits), "r"(flag)
                     : "memory");
    }
    for (int64_t i = threadIdx.x; i < n_elems; i += kLlThreads) {
        uint32_t d, f;
        do {
            asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                         : "=r"(d), "=r"(f)
                         : "l"(my_lines + off + i)
                         : "memory");
        } while (f != flag);
        // a + b == b + a in IEEE-754 fp32, so both ranks store bit-identical sums.
        x[i] = x[i] + __uint_as_float(d);
    }
    __syncthreads();
    if (threadIdx.x == 0)
        *seq_dev = seq;
}

__global__ void k_p2p_copy_to_stage(const float* __restrict__ src, float* __restrict__ peer_stage, int64_t n_elems,
                                    int64_t stage_elems, const uint64_t* seq_dev) {
    const int64_t slot = static_cast<int64_t>((*seq_dev + 1) & 1u);
    float* dst = peer_stage + slot * stage_elems;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n_elems / 4;
    if (idx < n4 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(src)[idx];
    } else if (idx < n4) {
        const int64_t base = idx * 4;
        dst[base + 0] = src[base + 0];
        dst[base + 1] = src[base + 1];
        dst[base + 2] = src[base + 2];
        dst[base + 3] = src[base + 3];
    }
    if (idx == 0) {
        for (int64_t i = n4 * 4; i < n_elems; ++i)
            dst[i] = src[i];
    }
}

__global__ void k_p2p_barrier(uint64_t* seq_dev, const uint2* my_flag, uint2* peer_flag) {
    const uint64_t seq = *seq_dev + 1;
    const uint32_t flag = seq_to_flag(seq);
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    __threadfence_system();
    const uint32_t zero = 0u;
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_flag + slot), "r"(zero), "r"(flag) : "memory");
    uint32_t f;
    do {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(f) : "l"(&(my_flag + slot)->y) : "memory");
    } while (f != flag);
    __threadfence_system();
    *seq_dev = seq;
}

__global__ void k_p2p_add_from_stage(float* __restrict__ x, const float* __restrict__ my_stage, int64_t n_elems,
                                     int64_t stage_elems, const uint64_t* seq_dev) {
    const int64_t slot = static_cast<int64_t>((*seq_dev) & 1u);
    const float* src = my_stage + slot * stage_elems;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n_elems / 4;
    if (idx < n4 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        float4 a = reinterpret_cast<const float4*>(x)[idx];
        const float4 b = reinterpret_cast<const float4*>(src)[idx];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        reinterpret_cast<float4*>(x)[idx] = a;
    } else if (idx < n4) {
        const int64_t base = idx * 4;
        x[base + 0] += src[base + 0];
        x[base + 1] += src[base + 1];
        x[base + 2] += src[base + 2];
        x[base + 3] += src[base + 3];
    }
    if (idx == 0) {
        for (int64_t i = n4 * 4; i < n_elems; ++i)
            x[i] += src[i];
    }
}

__global__ void k_p2p_copy_rows_f32(float* __restrict__ dst, int64_t dst_stride, const float* __restrict__ src,
                                    int64_t src_stride, int64_t n_rows, int64_t row_elems) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows)
        return;
    float* drow = dst + row * dst_stride;
    const float* srow = src + row * src_stride;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = row_elems / 4;
    if (idx < n4 && (reinterpret_cast<uintptr_t>(drow) & 15) == 0 && (reinterpret_cast<uintptr_t>(srow) & 15) == 0) {
        reinterpret_cast<float4*>(drow)[idx] = reinterpret_cast<const float4*>(srow)[idx];
    } else if (idx < n4) {
        const int64_t base = idx * 4;
        drow[base + 0] = srow[base + 0];
        drow[base + 1] = srow[base + 1];
        drow[base + 2] = srow[base + 2];
        drow[base + 3] = srow[base + 3];
    }
    if (idx == 0) {
        for (int64_t i = n4 * 4; i < row_elems; ++i)
            drow[i] = srow[i];
    }
}

__global__ void k_p2p_signal(uint64_t* seq_dev, uint2* peer_flag) {
    const uint64_t seq = *seq_dev + 1;
    const uint32_t flag = seq_to_flag(seq);
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    __threadfence_system();
    const uint32_t zero = 0u;
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_flag + slot), "r"(zero), "r"(flag) : "memory");
    *seq_dev = seq;
}

__global__ void k_p2p_wait(uint64_t* seq_dev, const uint2* my_flag) {
    const uint64_t seq = *seq_dev + 1;
    const uint32_t flag = seq_to_flag(seq);
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    uint32_t f;
    do {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(f) : "l"(&(my_flag + slot)->y) : "memory");
    } while (f != flag);
    __threadfence_system();
    *seq_dev = seq;
}

} // namespace

void p2p_allreduce_f32_ll(float* x, int64_t n_elems, uint64_t* seq_dev, const uint2* my_lines, uint2* peer_lines,
                          int64_t slot_lines, cudaStream_t stream) {
    if (n_elems <= 0)
        return;
    k_p2p_allreduce_f32_ll<<<1, kLlThreads, 0, stream>>>(x, n_elems, seq_dev, my_lines, peer_lines, slot_lines);
    gpu::check_last_error("p2p_allreduce_f32_ll");
}

void p2p_allreduce_f32_staged(float* x, int64_t n_elems, uint64_t* seq_dev, float* my_stage, float* peer_stage,
                              int64_t stage_elems, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream) {
    for (int64_t off = 0; off < n_elems; off += stage_elems) {
        const int64_t chunk = std::min(stage_elems, n_elems - off);
        const int64_t n4 = std::max<int64_t>(1, chunk / 4);
        const int blocks = int((n4 + kCopyThreads - 1) / kCopyThreads);
        k_p2p_copy_to_stage<<<blocks, kCopyThreads, 0, stream>>>(x + off, peer_stage, chunk, stage_elems, seq_dev);
        k_p2p_barrier<<<1, 1, 0, stream>>>(seq_dev, my_flag, peer_flag);
        k_p2p_add_from_stage<<<blocks, kCopyThreads, 0, stream>>>(x + off, my_stage, chunk, stage_elems, seq_dev);
    }
    gpu::check_last_error("p2p_allreduce_f32_staged");
}

void p2p_copy_rows_f32(float* dst, int64_t dst_stride, const float* src, int64_t src_stride, int64_t n_rows,
                       int64_t row_elems, cudaStream_t stream) {
    if (n_rows <= 0 || row_elems <= 0)
        return;
    const int64_t n4 = std::max<int64_t>(1, row_elems / 4);
    const dim3 grid(unsigned((n4 + kCopyThreads - 1) / kCopyThreads), unsigned(n_rows));
    k_p2p_copy_rows_f32<<<grid, kCopyThreads, 0, stream>>>(dst, dst_stride, src, src_stride, n_rows, row_elems);
    gpu::check_last_error("p2p_copy_rows_f32");
}

void p2p_signal(uint64_t* seq_dev, uint2* peer_flag, cudaStream_t stream) {
    k_p2p_signal<<<1, 1, 0, stream>>>(seq_dev, peer_flag);
    gpu::check_last_error("p2p_signal");
}

void p2p_wait(uint64_t* seq_dev, const uint2* my_flag, cudaStream_t stream) {
    k_p2p_wait<<<1, 1, 0, stream>>>(seq_dev, my_flag);
    gpu::check_last_error("p2p_wait");
}

} // namespace am::kernels
