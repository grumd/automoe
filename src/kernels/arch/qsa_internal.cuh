#pragma once

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/qsa.h"
#include "kernels/quant/common.cuh"

#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>

namespace am::kernels::qsa_detail {

constexpr int kAppendBlockSize = 256;
constexpr int kPoolMaxBlockSize = 256;
constexpr int kRadixBlockSize = 256;
constexpr int kAttendTileK = 16;
constexpr int kAttendBlockSize = 256; // 8 warps = up to 8 Q heads per KV head
constexpr int kAttendWarps = kAttendBlockSize / WARP_SIZE;
constexpr int kAttendMaxSplits = 64;
constexpr int kTcMmaHeads = 8; // Q heads in one m16n8k16 n-tile: a KV group's heads, padded to 8
constexpr int kTcTileK = 32;   // cells per tile in the Ampere+ tensor-core attention kernel
constexpr int kTcWarps = 4;    // 4 active warps (128 threads/CTA) across QK^T, softmax, and PV
constexpr int kTcBlockSize = kTcWarps * WARP_SIZE;
constexpr size_t kWorkspaceAlign = 256;
constexpr size_t kMaxIndexerWorkspaceBytes = size_t(128) << 20;

inline size_t align_up(size_t n, size_t align) {
    return (n + align - 1) / align * align;
}

__device__ __forceinline__ int64_t min_i64(int64_t a, int64_t b) {
    return a < b ? a : b;
}

__device__ __forceinline__ int64_t max_i64(int64_t a, int64_t b) {
    return a > b ? a : b;
}

__device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ bool is_neg_inf_or_nan(float v) {
    const uint32_t bits = __float_as_uint(v);
    return bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

// IEEE-754 fp32 -> monotone uint32_t; 0 is reserved for dead/masked entries (-inf or NaN).
__device__ __forceinline__ uint32_t float_to_monotone(float v) {
    const uint32_t bits = __float_as_uint(v);
    if (bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u)
        return 0u;
    const uint32_t key = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return key == 0u ? 1u : key;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ uint32_t warp_inclusive_scan_u32(uint32_t v) {
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, offset);
        if (lane >= offset)
            v += n;
    }
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. qsa_append_kv

} // namespace am::kernels::qsa_detail
