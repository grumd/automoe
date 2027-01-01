// Multi-GPU collective kernels (direct P2P and mapped-pinned host transports).
//
// The 1-CTA P2P LL protocol (comm_allreduce_f32_p2p_ll) is adapted from Lowtide
// (https://github.com/freetoken-ai/lowtide) at commit 8e714fc, file
// python/freetoken/kernel/csrc/jit/p2p_allreduce.cuh. Apache-2.0 license.

#include "gpu/device.h"
#include "kernels/comm.h"
#include "kernels/comm_host.cuh"
#include "kernels/p2p_ll.cuh"

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>

namespace am::kernels {

namespace {

constexpr int kLlThreads = 512;
constexpr int kCopyThreads = 256;

// Never emits flag 0 (which is the initial zeroed inbox state) even after uint32 wraparound.
__device__ __forceinline__ uint32_t seq_to_flag(uint64_t seq) {
    const uint32_t f = static_cast<uint32_t>(seq);
    return f == 0u ? 1u : f;
}

// --- Direct P2P kernels ---

__global__ void __launch_bounds__(kLlThreads) k_comm_allreduce_f32_p2p_ll(float* __restrict__ x, int64_t n_elems,
                                                                          uint64_t* seq_dev, const uint2* my_lines,
                                                                          uint2* peer_lines, int64_t slot_lines) {
    const P2pLlCall c = p2p_ll_begin(seq_dev, slot_lines);
    for (int64_t i = threadIdx.x; i < n_elems; i += kLlThreads)
        p2p_ll_store(peer_lines, c.off + i, __float_as_uint(x[i]), c.flag);
    for (int64_t i = threadIdx.x; i < n_elems; i += kLlThreads) {
        // a + b == b + a in IEEE-754 fp32, so both ranks store bit-identical sums.
        x[i] = x[i] + p2p_ll_wait_value(my_lines, c.off + i, c.flag);
    }
    p2p_ll_end(seq_dev, c.seq);
}

__global__ void k_comm_narrow_f32_to_f16_vec(float* __restrict__ x, __half* __restrict__ dst, int64_t n_elems) {
    constexpr float kHalfMax = 65504.0f;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n_elems / 4;
    if (idx < n4) {
        const float4 v = reinterpret_cast<const float4*>(x)[idx];
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -kHalfMax), kHalfMax),
                                             fminf(fmaxf(v.y, -kHalfMax), kHalfMax));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -kHalfMax), kHalfMax),
                                             fminf(fmaxf(v.w, -kHalfMax), kHalfMax));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(dst)[idx] = packed;
        // Round `x` in place to the exact same FP16 values sent over the wire so all ranks compute bit-identical
        // f32(h0) + f32(h1) == f32(h1) + f32(h0) sums.
        const float2 r0 = __half22float2(h0);
        const float2 r1 = __half22float2(h1);
        reinterpret_cast<float4*>(x)[idx] = make_float4(r0.x, r0.y, r1.x, r1.y);
    } else if (idx == n4) {
        for (int64_t i = n4 * 4; i < n_elems; ++i) {
            const __half h = __float2half_rn(fminf(fmaxf(x[i], -kHalfMax), kHalfMax));
            dst[i] = h;
            x[i] = __half2float(h);
        }
    }
}

__global__ void k_comm_narrow_f32_to_f16_scalar(float* __restrict__ x, __half* __restrict__ dst, int64_t n_elems) {
    constexpr float kHalfMax = 65504.0f;
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        const __half h = __float2half_rn(fminf(fmaxf(x[i], -kHalfMax), kHalfMax));
        dst[i] = h;
        x[i] = __half2float(h);
    }
}

__global__ void k_comm_add_f16_inplace_vec(float* __restrict__ x, const __half* __restrict__ peer, int64_t n_elems) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n_elems / 4;
    if (idx < n4) {
        float4 v = reinterpret_cast<const float4*>(x)[idx];
        const uint2 raw = reinterpret_cast<const uint2*>(peer)[idx];
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v.x += p0.x;
        v.y += p0.y;
        v.z += p1.x;
        v.w += p1.y;
        reinterpret_cast<float4*>(x)[idx] = v;
    } else if (idx == n4) {
        for (int64_t i = n4 * 4; i < n_elems; ++i)
            x[i] += __half2float(peer[i]);
    }
}

__global__ void k_comm_add_f16_inplace_scalar(float* __restrict__ x, const __half* __restrict__ peer,
                                              int64_t n_elems) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems)
        x[i] += __half2float(peer[i]);
}

__global__ void k_comm_barrier_p2p(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag) {
    __threadfence_system();
    const uint32_t zero = 0u;
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_flag + slot), "r"(zero), "r"(flag) : "memory");
    uint32_t f;
    do {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(f) : "l"(&(my_flag + slot)->y) : "memory");
    } while (f != flag);
    __threadfence_system();
}

__global__ void k_comm_wait_add_f32_p2p(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag,
                                        float* __restrict__ x, const float* __restrict__ stage, int64_t n_elems) {
    if (threadIdx.x == 0) {
        // Every block signals the same flag value after its stream-ordered copy; idempotent, and no block waits on
        // another block's scheduling (avoids any block-0 scheduling dependency across the two ranks).
        __threadfence_system();
        const uint32_t zero = 0u;
        asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_flag + slot), "r"(zero), "r"(flag)
                     : "memory");
        uint32_t f;
        do {
            asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(f) : "l"(&(my_flag + slot)->y) : "memory");
        } while (f != flag);
        __threadfence_system();
    }
    __syncthreads();
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_elems;
         i += int64_t(blockDim.x) * gridDim.x)
        x[i] += stage[i];
}

__global__ void k_comm_copy_rows_f32(float* __restrict__ dst, int64_t dst_stride, const float* __restrict__ src,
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

__global__ void k_comm_signal_p2p(uint64_t* seq_dev, uint2* peer_flag) {
    const uint64_t seq = *seq_dev + 1;
    const uint32_t flag = seq_to_flag(seq);
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    __threadfence_system();
    const uint32_t zero = 0u;
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_flag + slot), "r"(zero), "r"(flag) : "memory");
    *seq_dev = seq;
}

__global__ void k_comm_wait_p2p(uint64_t* seq_dev, const uint2* my_flag) {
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

__global__ void k_comm_barrier_p2p_dev(uint64_t* seq_dev, const uint2* my_flag, uint2* peer_flag) {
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

// --- Host-backed (mapped pinned memory) kernels ---

template <bool vec>
__global__ void __launch_bounds__(kLlThreads)
    k_comm_allreduce_f32_host(float* __restrict__ x, int64_t n_elems, int rank, int world_size, uint64_t* seq_dev,
                              uint32_t* cta_done, float* host_data, uint64_t* host_flags, int64_t slot_stride) {
    const uint64_t seq = *seq_dev + 1;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const int b = int(blockIdx.x);
    const int n_blocks = int(gridDim.x);
    float* my_buf = host_data + (int64_t(rank) * 2 + slot) * slot_stride;

    if constexpr (vec) {
        const int64_t n4 = n_elems / 4;
        const int64_t chunk4 = (n4 + n_blocks - 1) / n_blocks;
        const int64_t lo4 = int64_t(b) * chunk4;
        const int64_t hi4 = lo4 + chunk4 < n4 ? lo4 + chunk4 : n4;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* my4 = reinterpret_cast<float4*>(my_buf);
        for (int64_t i4 = lo4 + threadIdx.x; i4 < hi4; i4 += kLlThreads)
            my4[i4] = x4[i4];
        if (b == n_blocks - 1) {
            for (int64_t i = n4 * 4 + threadIdx.x; i < n_elems; i += kLlThreads)
                my_buf[i] = x[i];
        }
    } else {
        const int64_t chunk = (n_elems + n_blocks - 1) / n_blocks;
        const int64_t lo = int64_t(b) * chunk;
        const int64_t hi = lo + chunk < n_elems ? lo + chunk : n_elems;
        for (int64_t i = lo + threadIdx.x; i < hi; i += kLlThreads)
            my_buf[i] = x[i];
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        comm_st_release_sys_u64(comm_host_flag(host_flags, rank, b), seq);
        for (int r = 0; r < world_size; ++r) {
            if (r != rank)
                comm_host_wait_flag(comm_host_flag(host_flags, r, b), seq);
        }
    }
    __syncthreads();

    if constexpr (vec) {
        const int64_t n4 = n_elems / 4;
        const int64_t chunk4 = (n4 + n_blocks - 1) / n_blocks;
        const int64_t lo4 = int64_t(b) * chunk4;
        const int64_t hi4 = lo4 + chunk4 < n4 ? lo4 + chunk4 : n4;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int64_t i4 = lo4 + threadIdx.x; i4 < hi4; i4 += kLlThreads) {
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
        if (b == n_blocks - 1) {
            for (int64_t i = n4 * 4 + threadIdx.x; i < n_elems; i += kLlThreads) {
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
    } else {
        const int64_t chunk = (n_elems + n_blocks - 1) / n_blocks;
        const int64_t lo = int64_t(b) * chunk;
        const int64_t hi = lo + chunk < n_elems ? lo + chunk : n_elems;
        for (int64_t i = lo + threadIdx.x; i < hi; i += kLlThreads) {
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
    if (threadIdx.x == 0) {
        if (n_blocks == 1) {
            *seq_dev = seq;
        } else if (atomicAdd(cta_done, 1u) == static_cast<unsigned>(n_blocks - 1)) {
            *cta_done = 0u;
            *seq_dev = seq;
        }
    }
}

__global__ void k_comm_signal_host(uint64_t* seq_dev, uint64_t* flag_ptr) {
    const uint64_t seq = *seq_dev + 1;
    __threadfence_system();
    comm_st_release_sys_u64(flag_ptr, seq);
    *seq_dev = seq;
}

__global__ void k_comm_wait_host(uint64_t* seq_dev, const uint64_t* flag_ptr, bool prior_seq) {
    const uint64_t seq = *seq_dev + 1;
    const uint64_t want = prior_seq ? (seq - 1) : seq;
    if (want > 0)
        comm_host_wait_flag(flag_ptr, want);
    *seq_dev = seq;
}

__global__ void k_comm_signal_all_host(uint64_t* seq_dev, uint64_t* flags_base, int my_rank, int world_size) {
    const uint64_t seq = *seq_dev + 1;
    __threadfence_system();
    for (int r = 0; r < world_size; ++r) {
        if (r != my_rank)
            comm_st_release_sys_u64(flags_base + int64_t(r) * kHostFlagStrideU64, seq);
    }
    *seq_dev = seq;
}

__global__ void k_comm_wait_all_host(uint64_t* seq_dev, const uint64_t* flags_base, int my_rank, int world_size,
                                     bool prior_seq) {
    const uint64_t seq = *seq_dev + 1;
    const uint64_t want = prior_seq ? (seq - 1) : seq;
    if (want > 0) {
        for (int r = 0; r < world_size; ++r) {
            if (r != my_rank)
                comm_host_wait_flag(flags_base + int64_t(r) * kHostFlagStrideU64, want);
        }
    }
    *seq_dev = seq;
}

__global__ void k_comm_barrier_host_dev(uint64_t* seq_dev, uint64_t* flags_base, int my_rank, int world_size) {
    const uint64_t seq = *seq_dev + 1;
    __threadfence_system();
    comm_st_release_sys_u64(flags_base + int64_t(my_rank) * kHostFlagStrideU64, seq);
    for (int r = 0; r < world_size; ++r) {
        if (r != my_rank)
            comm_host_wait_flag(flags_base + int64_t(r) * kHostFlagStrideU64, seq);
    }
    *seq_dev = seq;
}

__global__ void k_comm_stage_barrier_host(uint64_t seq, uint64_t* flags_base, int my_rank, int world_size) {
    __threadfence_system();
    comm_st_release_sys_u64(flags_base + int64_t(my_rank) * kHostFlagStrideU64, seq);
    for (int r = 0; r < world_size; ++r) {
        if (r != my_rank)
            comm_host_wait_flag(flags_base + int64_t(r) * kHostFlagStrideU64, seq);
    }
}

} // namespace

void comm_allreduce_f32_p2p_ll(float* x, int64_t n_elems, uint64_t* seq_dev, const uint2* my_lines, uint2* peer_lines,
                               int64_t slot_lines, cudaStream_t stream) {
    if (n_elems <= 0)
        return;
    k_comm_allreduce_f32_p2p_ll<<<1, kLlThreads, 0, stream>>>(x, n_elems, seq_dev, my_lines, peer_lines, slot_lines);
    gpu::check_last_error("comm_allreduce_f32_p2p_ll");
}

void comm_narrow_f32_to_f16(float* x, uint16_t* dst, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0)
        return;
    auto* dst_h = reinterpret_cast<__half*>(dst);
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0);
    if (aligned && n_elems >= 4) {
        const int64_t work = n_elems / 4 + ((n_elems & 3) != 0 ? 1 : 0);
        const int64_t blocks = (work + kCopyThreads - 1) / kCopyThreads;
        k_comm_narrow_f32_to_f16_vec<<<unsigned(blocks), kCopyThreads, 0, stream>>>(x, dst_h, n_elems);
    } else {
        const int64_t blocks = (n_elems + kCopyThreads - 1) / kCopyThreads;
        k_comm_narrow_f32_to_f16_scalar<<<unsigned(blocks), kCopyThreads, 0, stream>>>(x, dst_h, n_elems);
    }
    gpu::check_last_error("comm_narrow_f32_to_f16");
}

void comm_add_f16_inplace(float* x, const uint16_t* peer_f16, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0)
        return;
    const auto* peer_h = reinterpret_cast<const __half*>(peer_f16);
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(peer_f16) & 7u) == 0);
    if (aligned && n_elems >= 4) {
        const int64_t work = n_elems / 4 + ((n_elems & 3) != 0 ? 1 : 0);
        const int64_t blocks = (work + kCopyThreads - 1) / kCopyThreads;
        k_comm_add_f16_inplace_vec<<<unsigned(blocks), kCopyThreads, 0, stream>>>(x, peer_h, n_elems);
    } else {
        const int64_t blocks = (n_elems + kCopyThreads - 1) / kCopyThreads;
        k_comm_add_f16_inplace_scalar<<<unsigned(blocks), kCopyThreads, 0, stream>>>(x, peer_h, n_elems);
    }
    gpu::check_last_error("comm_add_f16_inplace");
}

void comm_stage_barrier_p2p(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream) {
    k_comm_barrier_p2p<<<1, 1, 0, stream>>>(flag, slot, my_flag, peer_flag);
    gpu::check_last_error("comm_stage_barrier_p2p");
}

void comm_stage_wait_add_f32_p2p(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag, float* x,
                                 const float* stage, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0)
        return;
    constexpr int kThreads = 512;
    const int64_t blocks = std::min<int64_t>(1024, (n_elems + kThreads - 1) / kThreads);
    k_comm_wait_add_f32_p2p<<<unsigned(std::max<int64_t>(1, blocks)), kThreads, 0, stream>>>(
        flag, slot, my_flag, peer_flag, x, stage, n_elems);
    gpu::check_last_error("comm_stage_wait_add_f32_p2p");
}

void comm_copy_rows_f32(float* dst, int64_t dst_stride, const float* src, int64_t src_stride, int64_t n_rows,
                        int64_t row_elems, cudaStream_t stream) {
    if (n_rows <= 0 || row_elems <= 0)
        return;
    const int64_t n4 = std::max<int64_t>(1, row_elems / 4);
    const dim3 grid(unsigned((n4 + kCopyThreads - 1) / kCopyThreads), unsigned(n_rows));
    k_comm_copy_rows_f32<<<grid, kCopyThreads, 0, stream>>>(dst, dst_stride, src, src_stride, n_rows, row_elems);
    gpu::check_last_error("comm_copy_rows_f32");
}

void comm_signal_p2p(uint64_t* seq_dev, uint2* peer_flag, cudaStream_t stream) {
    k_comm_signal_p2p<<<1, 1, 0, stream>>>(seq_dev, peer_flag);
    gpu::check_last_error("comm_signal_p2p");
}

void comm_wait_p2p(uint64_t* seq_dev, const uint2* my_flag, cudaStream_t stream) {
    k_comm_wait_p2p<<<1, 1, 0, stream>>>(seq_dev, my_flag);
    gpu::check_last_error("comm_wait_p2p");
}

void comm_barrier_p2p(uint64_t* seq_dev, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream) {
    k_comm_barrier_p2p_dev<<<1, 1, 0, stream>>>(seq_dev, my_flag, peer_flag);
    gpu::check_last_error("comm_barrier_p2p");
}

void comm_allreduce_f32_host(float* x, int64_t n_elems, int rank, int world_size, uint64_t* seq_dev,
                             uint32_t* cta_done, float* host_data, uint64_t* host_flags, int64_t slot_stride,
                             cudaStream_t stream) {
    if (n_elems <= 0)
        return;
    const int blocks = host_ll_blocks(n_elems);
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(host_data) & 15u) == 0) && ((slot_stride & 3) == 0);
    if (aligned) {
        k_comm_allreduce_f32_host<true><<<unsigned(blocks), kLlThreads, 0, stream>>>(
            x, n_elems, rank, world_size, seq_dev, cta_done, host_data, host_flags, slot_stride);
    } else {
        k_comm_allreduce_f32_host<false><<<unsigned(blocks), kLlThreads, 0, stream>>>(
            x, n_elems, rank, world_size, seq_dev, cta_done, host_data, host_flags, slot_stride);
    }
    gpu::check_last_error("comm_allreduce_f32_host");
}

void comm_signal_host(uint64_t* seq_dev, uint64_t* flag_ptr, cudaStream_t stream) {
    k_comm_signal_host<<<1, 1, 0, stream>>>(seq_dev, flag_ptr);
    gpu::check_last_error("comm_signal_host");
}

void comm_wait_host(uint64_t* seq_dev, const uint64_t* flag_ptr, bool prior_seq, cudaStream_t stream) {
    k_comm_wait_host<<<1, 1, 0, stream>>>(seq_dev, flag_ptr, prior_seq);
    gpu::check_last_error("comm_wait_host");
}

void comm_signal_all_host(uint64_t* seq_dev, uint64_t* flags_base, int my_rank, int world_size, cudaStream_t stream) {
    k_comm_signal_all_host<<<1, 1, 0, stream>>>(seq_dev, flags_base, my_rank, world_size);
    gpu::check_last_error("comm_signal_all_host");
}

void comm_wait_all_host(uint64_t* seq_dev, const uint64_t* flags_base, int my_rank, int world_size, bool prior_seq,
                        cudaStream_t stream) {
    k_comm_wait_all_host<<<1, 1, 0, stream>>>(seq_dev, flags_base, my_rank, world_size, prior_seq);
    gpu::check_last_error("comm_wait_all_host");
}

void comm_barrier_host(uint64_t* seq_dev, uint64_t* flags_base, int my_rank, int world_size, cudaStream_t stream) {
    k_comm_barrier_host_dev<<<1, 1, 0, stream>>>(seq_dev, flags_base, my_rank, world_size);
    gpu::check_last_error("comm_barrier_host");
}

void comm_stage_barrier_host(uint64_t seq, uint64_t* flags_base, int my_rank, int world_size, cudaStream_t stream) {
    k_comm_stage_barrier_host<<<1, 1, 0, stream>>>(seq, flags_base, my_rank, world_size);
    gpu::check_last_error("comm_stage_barrier_host");
}

} // namespace am::kernels
