// Native NVFP4 (UE4M3-scaled E2M1 nibbles, 36 bytes per 64 values) dense and routed matmuls.
//
// Each 36-byte super-block holds 4 UE4M3 scales (one per 16-value sub-block) followed by 32 bytes of nibbles
// (8 bytes per sub-block: low nibbles are elements 0..7, high nibbles are elements 8..15). Since 36 = 9 * 4, every
// block and row in a 4-byte-aligned buffer is naturally word-aligned.
//
// Small batches use 4 threads per output row (one thread per 16-element sub-block) with exact FP32 activations.
// Larger batches decode weights into a 64-row x 128-token tile of shared BF16 (sm_80+, zero activation overflow risk,
// exact for E2M1 * UE4M3) or FP16 (sm_75) and run m16n8k16 tensor-core MMA with FP32 accumulation.

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"
#include "kernels/quant/nvfp4.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <vector>

#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#endif

namespace am::kernels {

namespace {

constexpr int kQk = 64;
constexpr int kSubQk = 16;
constexpr int kBlockBytes = 36;
constexpr int kTcK = 32; // half of one 64-value NVFP4 block (2 sub-blocks) per TC pipeline stage
constexpr int kTcRows = 64;
constexpr int kTcPairs = 128;
constexpr int kTcPitch = 40; // 16-bit elems per shared row: 32 + 8 padding avoids ldmatrix bank conflicts
constexpr int kTcWarps = 8;
constexpr int kTcStages = 2;
constexpr int kSmallTile = 16;         // output rows per small-batch block (64 threads)
constexpr int kSmallGroupMaxRows = 4;  // max routes sharing one matrix load in small-W dedup
constexpr int kSmallDedupMinRows = 12; // skip grouping overhead on W=1 decode (top_k <= 12)
static_assert(kNvfp4RoutedSmallMaxRows == 128, "small grouping kernel assumes 128 max rows");

struct alignas(16) Nvfp4SmallGroup {
    int32_t matrix_id;
    int32_t count;
    uint16_t rows[kSmallGroupMaxRows];
};
static_assert(sizeof(Nvfp4SmallGroup) == 16);

__host__ __device__ constexpr int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

void check_nvfp4_rows(const char* what, int64_t n_in, uint64_t row_bytes, uint64_t matrix_bytes) {
    if (n_in <= 0 || n_in % kQk != 0)
        fatal("{}: NVFP4 n_in {} is not a positive multiple of {}", what, n_in, kQk);
    if (row_bytes % kBlockBytes != 0 || row_bytes < uint64_t(n_in / kQk) * uint64_t(kBlockBytes))
        fatal("{}: NVFP4 row_bytes {} is not a whole number of 36-byte blocks covering n_in {}", what, row_bytes, n_in);
    if (matrix_bytes % kBlockBytes != 0)
        fatal("{}: NVFP4 matrix_bytes {} is not a whole number of 36-byte blocks", what, matrix_bytes);
}

// UE4M3 (7-bit unsigned FP8 E4M3, bias 7) to its real FP32 scale. 0x00 and NaN (0x7F / 0xFF) decode to 0.0f.
__device__ __forceinline__ float nvfp4_scale_f32(unsigned x) {
    x &= 0x7fu;
    const unsigned exp = x >> 3;
    const unsigned man = x & 7u;
    const float sub = float(man) * (1.0f / 512.0f);
    const float norm = __uint_as_float(((exp + 120u) << 23) | (man << 20));
    return x == 0x7fu ? 0.0f : (exp == 0u ? sub : norm);
}

// Four E2M1 codes (one per byte of `codes` from bit `shift`) as two BF16 pairs. Every E2M1 value is exact in BF16;
// pair_of widens a BF16 pair to FP32 by moving its bits in place.
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // Low and high bytes of BF16 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned low = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | ((codes & 0x08080808u) << 4);
    a = __byte_perm(low, high, 0x5140);
    b = __byte_perm(low, high, 0x7362);
}

__device__ __forceinline__ float2 pair_of(unsigned bits) {
    return {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
}

// Four E2M1 codes as two FP16 pairs. Every E2M1 value's FP16 low byte is zero, so only the high byte is looked up.
__device__ __forceinline__ void codes_half(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    const unsigned high = __byte_perm(0x3E3C3800u, 0x46444240u, pick) | ((codes & 0x08080808u) << 4);
    a = __byte_perm(0, high, 0x5040);
    b = __byte_perm(0, high, 0x7060);
}

// ---------------------------------------------------------------------------------------------------------------------
// Small-batch fp32 kernels

// One 36-byte NVFP4 block (64 values): the 4 threads of a row each own one 16-element sub-block (`quarter` in 0..3).
// Thread 0 loads the 4-byte scale word and broadcasts it; each thread loads its 2 uint32 nibble words (8 bytes).
template <int NT, bool Aligned4>
__device__ __forceinline__ void nvfp4_small_block(const uint8_t* __restrict__ blk, int block_idx,
                                                  const float* const (&xr)[NT], int quarter, int row_lane0,
                                                  float (&acc)[NT]) {
    unsigned d_word = 0u;
    unsigned q0 = 0u;
    unsigned q1 = 0u;
    if constexpr (Aligned4) {
        const unsigned* wp = reinterpret_cast<const unsigned*>(blk);
        if (quarter == 0)
            d_word = __ldg(wp);
        d_word = __shfl_sync(0xffffffff, d_word, row_lane0);
        q0 = __ldg(wp + 1 + 2 * quarter);
        q1 = __ldg(wp + 2 + 2 * quarter);
    } else {
        auto load_u32_any = [](const uint8_t* p) -> unsigned {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            const unsigned* a = reinterpret_cast<const unsigned*>(addr & ~uintptr_t(3));
            const unsigned shift = 8u * (unsigned(addr) & 3u);
            if (shift == 0u)
                return __ldg(a);
            return __funnelshift_rc(__ldg(a), __ldg(a + 1), shift);
        };
        if (quarter == 0)
            d_word = load_u32_any(blk);
        d_word = __shfl_sync(0xffffffff, d_word, row_lane0);
        q0 = load_u32_any(blk + 4 + 8 * quarter);
        q1 = load_u32_any(blk + 8 + 8 * quarter);
    }

    const float scale = nvfp4_scale_f32((d_word >> (8 * quarter)) & 0xffu);
    const int64_t xoff = int64_t(block_idx) * kQk + quarter * kSubQk;
    float block_sum[NT] = {};

    const unsigned qs[2] = {q0, q1};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned a, b;
            codes_bf16(qs[w], 4 * half, a, b);
            const float2 p = pair_of(a), q = pair_of(b);
            const int64_t off = xoff + 8 * half + 4 * w;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(xr[t] + off));
                block_sum[t] = __fmaf_rn(p.x, v.x, block_sum[t]);
                block_sum[t] = __fmaf_rn(p.y, v.y, block_sum[t]);
                block_sum[t] = __fmaf_rn(q.x, v.z, block_sum[t]);
                block_sum[t] = __fmaf_rn(q.y, v.w, block_sum[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = __fmaf_rn(scale, block_sum[t], acc[t]);
}

template <int NT>
__device__ __forceinline__ void nvfp4_small_partial(const uint8_t* __restrict__ wrow, int b_begin, int b_end,
                                                    const float* const (&xr)[NT], int quarter, int row_lane0,
                                                    bool aligned4, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = 0.0f;
    if (aligned4) {
        for (int b = b_begin; b < b_end; ++b)
            nvfp4_small_block<NT, true>(wrow + uint64_t(b) * kBlockBytes, b, xr, quarter, row_lane0, acc);
    } else {
        for (int b = b_begin; b < b_end; ++b)
            nvfp4_small_block<NT, false>(wrow + uint64_t(b) * kBlockBytes, b, xr, quarter, row_lane0, acc);
    }
}

template <int NT>
__device__ __forceinline__ void nvfp4_small_reduce(const float (&acc)[NT], float (&out)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float sum = acc[t];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        out[t] = sum;
    }
}

template <int NT, int kSplit>
__global__ void __launch_bounds__((kSmallTile * 4) * kSplit)
    k_nvfp4_dense_small(const uint8_t* __restrict__ weights, uint64_t row_bytes, int64_t n_in, int64_t n_out,
                        const float* __restrict__ x, float* __restrict__ y, float out_scale) {
    static_assert(kSplit == 1 || kSplit == 2 || kSplit == 4, "bad K split");
    constexpr int kGroupThreads = kSmallTile * 4;
    const int tid = int(threadIdx.x);
    const int local_tid = tid & (kGroupThreads - 1);
    const int row_local = local_tid >> 2;
    const int row_idx = int(blockIdx.x) * kSmallTile + row_local;
    const bool row_valid = row_idx < n_out;
    const int row = row_valid ? row_idx : int(n_out) - 1;
    const int quarter = local_tid & 3;
    const int row_lane0 = local_tid & 28;
    const uint8_t* wrow = weights + uint64_t(row) * row_bytes;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(weights) | row_bytes) & 3u) == 0;
    const float* xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xr[t] = x + int64_t(t) * n_in;
    const int nb = int(n_in / kQk);
    if constexpr (kSplit == 1) {
        float acc[NT], out[NT];
        nvfp4_small_partial<NT>(wrow, 0, nb, xr, quarter, row_lane0, aligned4, acc);
        nvfp4_small_reduce<NT>(acc, out);
        if (row_valid && quarter == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                y[int64_t(t) * n_out + row_idx] = out[t] * out_scale;
        }
    } else {
        __shared__ float partial[kSplit][kSmallTile][4][NT];
        const int group = tid / kGroupThreads;
        const int chunk = nb / kSplit;
        const int b_begin = group * chunk;
        const int b_end = (group + 1 == kSplit) ? nb : b_begin + chunk;
        float acc[NT];
        nvfp4_small_partial<NT>(wrow, b_begin, b_end, xr, quarter, row_lane0, aligned4, acc);
#pragma unroll
        for (int t = 0; t < NT; ++t)
            partial[group][row_local][quarter][t] = acc[t];
        __syncthreads();
        if (group != 0)
            return;
        float sum[NT], out[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = partial[0][row_local][quarter][t];
#pragma unroll
            for (int g = 1; g < kSplit; ++g)
                s += partial[g][row_local][quarter][t];
            sum[t] = s;
        }
        nvfp4_small_reduce<NT>(sum, out);
        if (row_valid && quarter == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                y[int64_t(t) * n_out + row_idx] = out[t] * out_scale;
        }
    }
}

template <int kSplit>
__global__ void __launch_bounds__((kSmallTile * 4) * kSplit)
    k_nvfp4_routed_small(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets, uint64_t row_bytes,
                         uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const float* __restrict__ x,
                         const int32_t* __restrict__ ids, const float* __restrict__ scales,
                         const int32_t* __restrict__ scale_ids, int64_t n_rows, int n_routes, float* __restrict__ y) {
    static_assert(kSplit == 1 || kSplit == 2, "bad K split");
    const int64_t r = int64_t(blockIdx.y);
    if (r >= n_rows)
        return;
    const int32_t m = ids[r];
    if (m < 0)
        return;
    constexpr int kGroupThreads = kSmallTile * 4;
    const int tid = int(threadIdx.x);
    const int local_tid = tid & (kGroupThreads - 1);
    const int row_local = local_tid >> 2;
    const int row_idx = int(blockIdx.x) * kSmallTile + row_local;
    const bool row_valid = row_idx < n_out;
    const int row = row_valid ? row_idx : int(n_out) - 1;
    const int quarter = local_tid & 3;
    const int row_lane0 = local_tid & 28;
    const uint8_t* mat = data + (offsets != nullptr ? offsets[m] : int64_t(m) * int64_t(matrix_bytes));
    const uint8_t* wrow = mat + uint64_t(row) * row_bytes;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(mat) | row_bytes) & 3u) == 0;
    const float* xr[1] = {x + int64_t(r / n_routes) * n_in};
    const int nb = int(n_in / kQk);
    const float out_scale = scales != nullptr ? scales[scale_ids != nullptr ? scale_ids[r] : m] : 1.0f;
    if constexpr (kSplit == 1) {
        float acc[1], out[1];
        nvfp4_small_partial<1>(wrow, 0, nb, xr, quarter, row_lane0, aligned4, acc);
        nvfp4_small_reduce<1>(acc, out);
        if (row_valid && quarter == 0)
            y[r * n_out + row_idx] = out[0] * out_scale;
    } else {
        __shared__ float partial[kSplit][kSmallTile][4];
        const int group = tid / kGroupThreads;
        const int mid = nb / 2;
        const int b_begin = group == 0 ? 0 : mid;
        const int b_end = group == 0 ? mid : nb;
        float acc[1];
        nvfp4_small_partial<1>(wrow, b_begin, b_end, xr, quarter, row_lane0, aligned4, acc);
        partial[group][row_local][quarter] = acc[0];
        __syncthreads();
        if (group != 0)
            return;
        float sum = partial[0][row_local][quarter] + partial[1][row_local][quarter];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        if (row_valid && quarter == 0)
            y[r * n_out + row_idx] = sum * out_scale;
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    k_nvfp4_routed_small_group(const int32_t* __restrict__ ids, int n_rows, Nvfp4SmallGroup* __restrict__ groups,
                               int32_t* __restrict__ n_groups) {
    static_assert(kThreads == 32 || kThreads == 128);
    __shared__ int32_t s_ids[kThreads];
    __shared__ int32_t s_warp_off[kThreads / 32];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t m = tid < n_rows ? ids[tid] : -1;
    s_ids[tid] = m;
    if constexpr (kThreads == 32)
        __syncwarp();
    else
        __syncthreads();

    int rank = 0;
    if (m >= 0) {
        for (int j = 0; j < tid; ++j)
            rank += (s_ids[j] == m);
    }
    const bool is_head = m >= 0 && (rank & (kSmallGroupMaxRows - 1)) == 0;
    const unsigned mask = __ballot_sync(0xffffffff, is_head);
    int g_idx = 0;
    if constexpr (kThreads == 32) {
        if (tid == 0)
            *n_groups = __popc(mask);
        g_idx = __popc(mask & ((1u << lane) - 1u));
    } else {
        if (lane == 0)
            s_warp_off[warp] = __popc(mask);
        __syncthreads();
        int total = 0;
        int warp_base = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp)
                warp_base += s_warp_off[w];
            total += s_warp_off[w];
        }
        if (tid == 0)
            *n_groups = total;
        g_idx = warp_base + __popc(mask & ((1u << lane) - 1u));
    }

    if (is_head) {
        Nvfp4SmallGroup g;
        g.matrix_id = m;
        g.rows[0] = uint16_t(tid);
        int cnt = 1;
        for (int j = tid + 1; j < n_rows && cnt < kSmallGroupMaxRows; ++j) {
            if (s_ids[j] == m)
                g.rows[cnt++] = uint16_t(j);
        }
        g.count = cnt;
        for (int k = cnt; k < kSmallGroupMaxRows; ++k)
            g.rows[k] = 0;
        groups[g_idx] = g;
    }
}

template <int NT, bool AlignedFull>
__device__ __forceinline__ void nvfp4_grouped_eval(const uint8_t* __restrict__ wrow, int nb,
                                                   const float* __restrict__ x, const Nvfp4SmallGroup& g, int n_routes,
                                                   int64_t n_in, int64_t n_out, int row_idx, bool row_valid,
                                                   int quarter, int row_lane0, bool aligned4,
                                                   const float* __restrict__ scales,
                                                   const int32_t* __restrict__ scale_ids, float* __restrict__ y) {
    const float* xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xr[t] = x + int64_t(n_routes == 1 ? int(g.rows[t]) : int(g.rows[t] / n_routes)) * n_in;
    float acc[NT], out[NT];
    if constexpr (AlignedFull) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            acc[t] = 0.0f;
        for (int b = 0; b < nb; ++b)
            nvfp4_small_block<NT, true>(wrow + uint64_t(b) * kBlockBytes, b, xr, quarter, row_lane0, acc);
    } else {
        nvfp4_small_partial<NT>(wrow, 0, nb, xr, quarter, row_lane0, aligned4, acc);
    }
    nvfp4_small_reduce<NT>(acc, out);
    if (row_valid && quarter == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int32_t route = int32_t(g.rows[t]);
            const float sc = scales != nullptr ? scales[scale_ids != nullptr ? scale_ids[route] : g.matrix_id] : 1.0f;
            y[int64_t(route) * n_out + row_idx] = out[t] * sc;
        }
    }
}

template <bool AlignedFull>
__global__ void __launch_bounds__(kSmallTile * 4)
    k_nvfp4_routed_grouped_small(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets,
                                 uint64_t row_bytes, uint64_t matrix_bytes, int64_t n_in, int64_t n_out,
                                 const float* __restrict__ x, const Nvfp4SmallGroup* __restrict__ groups,
                                 const int32_t* __restrict__ n_groups, const float* __restrict__ scales,
                                 const int32_t* __restrict__ scale_ids, int n_routes, float* __restrict__ y) {
    if (int(blockIdx.y) >= *n_groups)
        return;
    const Nvfp4SmallGroup g = groups[blockIdx.y];
    const int tid = int(threadIdx.x);
    const int row_idx = int(blockIdx.x) * kSmallTile + (tid >> 2);
    const bool row_valid = row_idx < n_out;
    const int row = row_valid ? row_idx : int(n_out) - 1;
    const int quarter = tid & 3;
    const int row_lane0 = tid & 28;
    const uint8_t* mat =
        data + (offsets != nullptr ? offsets[g.matrix_id] : int64_t(g.matrix_id) * int64_t(matrix_bytes));
    const uint8_t* wrow = mat + uint64_t(row) * row_bytes;
    const bool aligned4 = AlignedFull || (((reinterpret_cast<uintptr_t>(mat) | row_bytes) & 3u) == 0);
    const int nb = int(n_in / kQk);
    switch (g.count) {
    case 1:
        nvfp4_grouped_eval<1, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, scales, scale_ids, y);
        break;
    case 2:
        nvfp4_grouped_eval<2, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, scales, scale_ids, y);
        break;
    case 3:
        nvfp4_grouped_eval<3, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, scales, scale_ids, y);
        break;
    default:
        nvfp4_grouped_eval<4, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, scales, scale_ids, y);
        break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensor-core tiles: clamped FP16 m16n8k16 with FP32 accumulation (Turing..Blackwell).
// Every E2M1 * UE4M3 product fits exactly in FP16 ([2^-10, 2688], <= 5 mantissa bits); FP16 gives 10-bit activation
// mantissa (8x higher precision than BF16) at identical Tensor Core throughput, and clamping x to [-65504, 65504]
// prevents any FP16 overflow on outlier activations.

using TcElem = __half;
using TcPair = __half2;

__device__ __forceinline__ float clamp_f16(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

struct HalfBlockCodes {
    unsigned codes = 0;
    unsigned scale = 0;
};

// Fetches one thread's 4-byte nibble word and 1-byte UE4M3 scale for half-step `step` (32 K-elements = 2 sub-blocks).
// `quarter` in 0..3: (quarter >> 1) selects which of the 2 sub-blocks, (quarter & 1) selects word 0 or 1 of that
// sub-block.
__device__ __forceinline__ void fetch_half_block(HalfBlockCodes& c, const uint8_t* __restrict__ wrow, int step,
                                                 int quarter) {
    const int blk_idx = step >> 1;
    const int half_idx = step & 1;
    const int sub = half_idx * 2 + (quarter >> 1);
    const uint8_t* blk = wrow + uint64_t(blk_idx) * kBlockBytes;
    c.scale = __ldg(blk + sub);
    const uint8_t* qptr = blk + 4 + sub * 8 + (quarter & 1) * 4;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(qptr);
    if ((addr & 3u) == 0u) {
        c.codes = __ldg(reinterpret_cast<const unsigned*>(addr));
    } else {
        const unsigned* a = reinterpret_cast<const unsigned*>(addr & ~uintptr_t(3));
        c.codes = __funnelshift_rc(__ldg(a), __ldg(a + 1), 8u * (unsigned(addr) & 3u));
    }
}

__device__ __forceinline__ unsigned tc_pair_scale(unsigned bits, TcPair s) {
    const TcPair v = *reinterpret_cast<const TcPair*>(&bits);
    const TcPair r = __hmul2(v, s);
    return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ void unpack_half_block(const HalfBlockCodes& c, int quarter, TcElem* __restrict__ ws,
                                                  int own) {
    unsigned lo_a, lo_b, hi_a, hi_b;
    codes_half(c.codes, 0, lo_a, lo_b);
    codes_half(c.codes, 4, hi_a, hi_b);
    const __half sh = __float2half(nvfp4_scale_f32(c.scale));
    const TcPair s2 = __halves2half2(sh, sh);
    const int sub_base = (quarter >> 1) * 4;
    const int word_off = quarter & 1;
    uint2* row = reinterpret_cast<uint2*>(ws + own * kTcPitch);
    row[sub_base + word_off] = make_uint2(tc_pair_scale(lo_a, s2), tc_pair_scale(lo_b, s2));
    row[sub_base + 2 + word_off] = make_uint2(tc_pair_scale(hi_a, s2), tc_pair_scale(hi_b, s2));
}

__device__ __forceinline__ void load_act_step(float4 (&v)[4], const float* const (&src)[4], int col) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
        v[p] = src[p] != nullptr ? *reinterpret_cast<const float4*>(src[p] + col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ void store_act_step(const float4 (&v)[4], TcElem* __restrict__ xs, int act_row,
                                               int act_chunk) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float4 a = v[p];
        const TcPair h0 = __floats2half2_rn(clamp_f16(a.x), clamp_f16(a.y));
        const TcPair h1 = __floats2half2_rn(clamp_f16(a.z), clamp_f16(a.w));
        uint2* row = reinterpret_cast<uint2*>(xs + (act_row + 32 * p) * kTcPitch);
        row[act_chunk] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
}

template <int kNPerWarp>
__device__ __forceinline__ void nvfp4_tc_step(const TcElem* __restrict__ ws, const TcElem* __restrict__ xs,
                                              mma::tile<16, 8, float> (&acc)[2][kNPerWarp], int wm, int wn) {
#pragma unroll
    for (int kk = 0; kk < kTcK; kk += 16) {
        mma::tile<16, 8, TcPair> a[2];
        mma::tile<8, 8, TcPair> b[kNPerWarp];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            mma::load_ldmatrix(a[m], reinterpret_cast<const TcPair*>(ws + (32 * wm + 16 * m) * kTcPitch + kk),
                               kTcPitch / 2);
#pragma unroll
        for (int n = 0; n < kNPerWarp; ++n)
            mma::load_ldmatrix(
                b[n], reinterpret_cast<const TcPair*>(xs + (8 * kNPerWarp * wn + 8 * n) * kTcPitch + kk), kTcPitch / 2);
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < kNPerWarp; ++n)
                mma::mma(acc[m][n], a[m], b[n]);
    }
}

// Narrow 64 output-row x 32 token-row tile (4 warps = 128 threads, 15 KiB shared memory) for medium dense batches
// (9..64 tokens) and sparse MoE prefill where each expert receives <= 48 routes on average.
constexpr int kTcNarrowPairs = 32;
constexpr int kTcNarrowWarps = 4;

struct NarrowHalfBlock {
    unsigned q0 = 0;
    unsigned q1 = 0;
    unsigned scale = 0;
};

__device__ __forceinline__ void fetch_narrow_subblock(NarrowHalfBlock& c, const uint8_t* __restrict__ wrow, int step,
                                                      int sub_in_half) {
    const int blk_idx = step >> 1;
    const int sub = (step & 1) * 2 + sub_in_half;
    const uint8_t* blk = wrow + uint64_t(blk_idx) * kBlockBytes;
    c.scale = __ldg(blk + sub);
    const uint8_t* qptr = blk + 4 + sub * 8;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(qptr);
    if ((addr & 3u) == 0u) {
        const unsigned* wp = reinterpret_cast<const unsigned*>(addr);
        c.q0 = __ldg(wp);
        c.q1 = __ldg(wp + 1);
    } else {
        const unsigned* a = reinterpret_cast<const unsigned*>(addr & ~uintptr_t(3));
        const unsigned sh = 8u * (unsigned(addr) & 3u);
        const unsigned w0 = __ldg(a), w1 = __ldg(a + 1), w2 = __ldg(a + 2);
        c.q0 = __funnelshift_rc(w0, w1, sh);
        c.q1 = __funnelshift_rc(w1, w2, sh);
    }
}

__device__ __forceinline__ void unpack_narrow_subblock(const NarrowHalfBlock& c, int sub_in_half,
                                                       TcElem* __restrict__ ws, int own) {
    unsigned lo0_a, lo0_b, hi0_a, hi0_b, lo1_a, lo1_b, hi1_a, hi1_b;
    codes_half(c.q0, 0, lo0_a, lo0_b);
    codes_half(c.q0, 4, hi0_a, hi0_b);
    codes_half(c.q1, 0, lo1_a, lo1_b);
    codes_half(c.q1, 4, hi1_a, hi1_b);
    const __half sh = __float2half(nvfp4_scale_f32(c.scale));
    const TcPair s2 = __halves2half2(sh, sh);
    const int base = sub_in_half * 4;
    uint2* row = reinterpret_cast<uint2*>(ws + own * kTcPitch);
    row[base + 0] = make_uint2(tc_pair_scale(lo0_a, s2), tc_pair_scale(lo0_b, s2));
    row[base + 1] = make_uint2(tc_pair_scale(lo1_a, s2), tc_pair_scale(lo1_b, s2));
    row[base + 2] = make_uint2(tc_pair_scale(hi0_a, s2), tc_pair_scale(hi0_b, s2));
    row[base + 3] = make_uint2(tc_pair_scale(hi1_a, s2), tc_pair_scale(hi1_b, s2));
}

template <bool Routed>
__device__ __forceinline__ void
nvfp4_tc_narrow_tile(const uint8_t* __restrict__ mat, uint64_t row_bytes, int64_t n_in, int64_t n_out,
                     int64_t n_tokens, const float* __restrict__ x, const int32_t* __restrict__ entries, int n_routes,
                     int64_t start, int64_t end, int64_t t0, int o0, float out_scale, float* __restrict__ y,
                     TcElem (&ws)[kTcStages][kTcRows * kTcPitch], TcElem (&xs)[kTcStages][kTcNarrowPairs * kTcPitch]) {
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int wm = warp & 1;
    const int wn = warp >> 1;
    const int own = tid >> 1;
    const int sub_in_half = tid & 1;
    const int act_row = tid >> 3;   // 0..15
    const int act_chunk = tid & 7;  // 0..7 (4 floats each = 32 floats)
    const int nsteps = int(n_in / kTcK);
    const int64_t rows_left = n_out - int64_t(o0);
    const int valid_rows = int(rows_left < int64_t(kTcRows) ? rows_left : int64_t(kTcRows));
    const uint8_t* wrow = mat + uint64_t(o0 + min(own, valid_rows - 1)) * row_bytes;

    const float* xsrc[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int pidx = act_row + 16 * p;
        if constexpr (Routed) {
            xsrc[p] = start + pidx < end ? x + int64_t(entries[start + pidx] / n_routes) * n_in : nullptr;
        } else {
            const int64_t t = t0 + pidx;
            xsrc[p] = t < n_tokens ? x + t * n_in : nullptr;
        }
    }

    auto load_act2 = [&](float4 (&v)[2], int col) {
#pragma unroll
        for (int p = 0; p < 2; ++p)
            v[p] = xsrc[p] != nullptr ? *reinterpret_cast<const float4*>(xsrc[p] + col)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto store_act2 = [&](const float4 (&v)[2], TcElem* __restrict__ dst) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float4 a = v[p];
            const TcPair h0 = __floats2half2_rn(clamp_f16(a.x), clamp_f16(a.y));
            const TcPair h1 = __floats2half2_rn(clamp_f16(a.z), clamp_f16(a.w));
            uint2* row = reinterpret_cast<uint2*>(dst + (act_row + 16 * p) * kTcPitch);
            row[act_chunk] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
    };

    NarrowHalfBlock ce, co;
    fetch_narrow_subblock(ce, wrow, 0, sub_in_half);
    if (nsteps > 1)
        fetch_narrow_subblock(co, wrow, 1, sub_in_half);
    unpack_narrow_subblock(ce, sub_in_half, ws[0], own);
    if (nsteps > 2)
        fetch_narrow_subblock(ce, wrow, 2, sub_in_half);
    float4 xv[2];
    load_act2(xv, act_chunk * 4);
    store_act2(xv, xs[0]);
    __syncthreads();

    mma::tile<16, 8, float> acc[2][2];
    auto advance = [&](NarrowHalfBlock& cnext, int step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int next = step + 1;
        const bool has_next = next < nsteps;
        float4 xn[2];
        if (has_next) {
            load_act2(xn, next * kTcK + act_chunk * 4);
            unpack_narrow_subblock(cnext, sub_in_half, ws[nxt], own);
            if (next + 2 < nsteps)
                fetch_narrow_subblock(cnext, wrow, next + 2, sub_in_half);
        }
        nvfp4_tc_step<2>(ws[cur], xs[cur], acc, wm, wn);
        if (has_next)
            store_act2(xn, xs[nxt]);
        __syncthreads();
    };
    for (int step = 0; step < nsteps; step += 2) {
        advance(co, step);
        if (step + 1 < nsteps)
            advance(ce, step + 1);
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = o0 + 32 * wm + 16 * m + mma::tile<16, 8, float>::get_i(l);
                if (o >= n_out)
                    continue;
                const int p = 16 * wn + 8 * n + mma::tile<16, 8, float>::get_j(l);
                if constexpr (Routed) {
                    if (start + p < end) {
                        const int32_t route = entries[start + p];
                        y[int64_t(route) * n_out + o] = acc[m][n].x[l] * out_scale;
                    }
                } else {
                    const int64_t t = t0 + p;
                    if (t < n_tokens)
                        y[t * n_out + o] = acc[m][n].x[l] * out_scale;
                }
            }
        }
    }
    if constexpr (Routed) {
        (void)n_tokens;
        (void)t0;
    } else {
        (void)entries;
        (void)n_routes;
        (void)start;
        (void)end;
    }
}

template <bool Routed>
__global__ void __launch_bounds__(kTcNarrowWarps * 32, 4)
    k_nvfp4_tc_narrow(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets_mat, uint64_t row_bytes,
                      uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const float* __restrict__ x, int64_t n_routes,
                      int64_t n_tokens, float dense_scale, const float* __restrict__ scales,
                      const int32_t* __restrict__ scale_ids, float* __restrict__ y, const int32_t* __restrict__ offsets,
                      const int32_t* __restrict__ entries, const int32_t* __restrict__ used,
                      const int32_t* __restrict__ n_used_ptr) {
    __shared__ __align__(16) TcElem ws[kTcStages][kTcRows * kTcPitch];
    __shared__ __align__(16) TcElem xs[kTcStages][kTcNarrowPairs * kTcPitch];
    const int o0 = int(blockIdx.x) * kTcRows;
    if constexpr (Routed) {
        const int n_used = *n_used_ptr;
        for (int ui = int(blockIdx.y); ui < n_used; ui += int(gridDim.y)) {
            const int m = used[ui];
            const int begin = offsets[m];
            const int end = offsets[m + 1];
            if (begin >= end)
                continue;
            const int32_t s_id = scale_ids != nullptr ? scale_ids[entries[begin]] : m;
            const float out_scale = scales != nullptr ? scales[s_id] : 1.0f;
            const uint8_t* mat = data + (offsets_mat != nullptr ? offsets_mat[m] : int64_t(m) * int64_t(matrix_bytes));
            for (int start = begin; start < end; start += kTcNarrowPairs)
                nvfp4_tc_narrow_tile<true>(mat, row_bytes, n_in, n_out, 0, x, entries, int(n_routes), start, end, 0, o0,
                                           out_scale, y, ws, xs);
        }
        (void)n_tokens;
        (void)dense_scale;
    } else {
        const int64_t t0 = int64_t(blockIdx.y) * kTcNarrowPairs;
        nvfp4_tc_narrow_tile<false>(data, row_bytes, n_in, n_out, n_tokens, x, nullptr, 0, 0, 0, t0, o0, dense_scale, y,
                                    ws, xs);
        (void)offsets_mat;
        (void)matrix_bytes;
        (void)n_routes;
        (void)scales;
        (void)scale_ids;
        (void)offsets;
        (void)entries;
        (void)used;
        (void)n_used_ptr;
    }
}

template <bool Routed>
__device__ __forceinline__ void
nvfp4_tc_tile(const uint8_t* __restrict__ mat, uint64_t row_bytes, int64_t n_in, int64_t n_out, int64_t n_tokens,
              const float* __restrict__ x, const int32_t* __restrict__ entries, int n_routes, int64_t start,
              int64_t end, int64_t t0, int o0, float out_scale, float* __restrict__ y,
              TcElem (&ws)[kTcStages][kTcRows * kTcPitch], TcElem (&xs)[kTcStages][kTcPairs * kTcPitch]) {
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int wm = warp & 1;
    const int wn = warp >> 1;
    const int own = tid >> 2;
    const int quarter = tid & 3;
    const int act_row = tid >> 3;
    const int act_chunk = tid & 7;
    const int nsteps = int(n_in / kTcK);
    const int64_t rows_left = n_out - int64_t(o0);
    const int valid_rows = int(rows_left < int64_t(kTcRows) ? rows_left : int64_t(kTcRows));
    const uint8_t* wrow = mat + uint64_t(o0 + min(own, valid_rows - 1)) * row_bytes;

    const float* xsrc[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int pidx = act_row + 32 * p;
        if constexpr (Routed) {
            xsrc[p] = start + pidx < end ? x + int64_t(entries[start + pidx] / n_routes) * n_in : nullptr;
        } else {
            const int64_t t = t0 + pidx;
            xsrc[p] = t < n_tokens ? x + t * n_in : nullptr;
        }
    }

    HalfBlockCodes ce, co;
    fetch_half_block(ce, wrow, 0, quarter);
    if (nsteps > 1)
        fetch_half_block(co, wrow, 1, quarter);
    unpack_half_block(ce, quarter, ws[0], own);
    if (nsteps > 2)
        fetch_half_block(ce, wrow, 2, quarter);
    float4 xv[4];
    load_act_step(xv, xsrc, act_chunk * 4);
    store_act_step(xv, xs[0], act_row, act_chunk);
    __syncthreads();

    mma::tile<16, 8, float> acc[2][4];
    auto advance = [&](HalfBlockCodes& cnext, int step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int next = step + 1;
        const bool has_next = next < nsteps;
        float4 xn[4];
        if (has_next) {
            load_act_step(xn, xsrc, next * kTcK + act_chunk * 4);
            unpack_half_block(cnext, quarter, ws[nxt], own);
            if (next + 2 < nsteps)
                fetch_half_block(cnext, wrow, next + 2, quarter);
        }
        nvfp4_tc_step<4>(ws[cur], xs[cur], acc, wm, wn);
        if (has_next)
            store_act_step(xn, xs[nxt], act_row, act_chunk);
        __syncthreads();
    };
    for (int step = 0; step < nsteps; step += 2) {
        advance(co, step);
        if (step + 1 < nsteps)
            advance(ce, step + 1);
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = o0 + 32 * wm + 16 * m + mma::tile<16, 8, float>::get_i(l);
                if (o >= n_out)
                    continue;
                const int p = 32 * wn + 8 * n + mma::tile<16, 8, float>::get_j(l);
                if constexpr (Routed) {
                    if (start + p < end) {
                        const int32_t route = entries[start + p];
                        y[int64_t(route) * n_out + o] = acc[m][n].x[l] * out_scale;
                    }
                } else {
                    const int64_t t = t0 + p;
                    if (t < n_tokens)
                        y[t * n_out + o] = acc[m][n].x[l] * out_scale;
                }
            }
        }
    }
    if constexpr (Routed) {
        (void)n_tokens;
        (void)t0;
    } else {
        (void)entries;
        (void)n_routes;
        (void)start;
        (void)end;
    }
}

template <bool Routed>
__global__ void __launch_bounds__(kTcWarps * 32, 2)
    k_nvfp4_tc(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets_mat, uint64_t row_bytes,
               uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const float* __restrict__ x, int64_t n_routes,
               int64_t n_tokens, float dense_scale, const float* __restrict__ scales,
               const int32_t* __restrict__ scale_ids, float* __restrict__ y, const int32_t* __restrict__ offsets,
               const int32_t* __restrict__ entries, const int32_t* __restrict__ used,
               const int32_t* __restrict__ n_used_ptr) {
    __shared__ __align__(16) TcElem ws[kTcStages][kTcRows * kTcPitch];
    __shared__ __align__(16) TcElem xs[kTcStages][kTcPairs * kTcPitch];
    const int o0 = int(blockIdx.x) * kTcRows;
    if constexpr (Routed) {
        const int n_used = *n_used_ptr;
        for (int ui = int(blockIdx.y); ui < n_used; ui += int(gridDim.y)) {
            const int m = used[ui];
            const int begin = offsets[m];
            const int end = offsets[m + 1];
            if (begin >= end)
                continue;
            const int32_t s_id = scale_ids != nullptr ? scale_ids[entries[begin]] : m;
            const float out_scale = scales != nullptr ? scales[s_id] : 1.0f;
            const uint8_t* mat = data + (offsets_mat != nullptr ? offsets_mat[m] : int64_t(m) * int64_t(matrix_bytes));
            for (int start = begin; start < end; start += kTcPairs)
                nvfp4_tc_tile<true>(mat, row_bytes, n_in, n_out, 0, x, entries, int(n_routes), start, end, 0, o0,
                                    out_scale, y, ws, xs);
        }
        (void)n_tokens;
        (void)dense_scale;
    } else {
        const int64_t t0 = int64_t(blockIdx.y) * kTcPairs;
        nvfp4_tc_tile<false>(data, row_bytes, n_in, n_out, n_tokens, x, nullptr, 0, 0, 0, t0, o0, dense_scale, y, ws,
                             xs);
        (void)offsets_mat;
        (void)matrix_bytes;
        (void)n_routes;
        (void)scales;
        (void)scale_ids;
        (void)offsets;
        (void)entries;
        (void)used;
        (void)n_used_ptr;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Routed prefill: count/scatter (token, route) rows by matrix id, then a matrix-major tensor-core GEMM.

struct RoutedWorkspace {
    size_t counts = 0;
    size_t offsets = 0;
    size_t cursor = 0;
    size_t used = 0;
    size_t n_used = 0;
    size_t entries = 0;
    size_t total = 0;
};

size_t align256(size_t v) {
    return (v + 255) / 256 * 256;
}

RoutedWorkspace routed_layout(int64_t n_matrices, int64_t n_rows) {
    RoutedWorkspace w;
    const size_t nm = size_t(n_matrices);
    const size_t nr = size_t(n_rows);
    size_t off = 0;
    auto take = [&](size_t* field, size_t bytes) {
        *field = off;
        off += align256(bytes);
    };
    take(&w.counts, nm * sizeof(int32_t));
    take(&w.offsets, (nm + 1) * sizeof(int32_t));
    take(&w.cursor, nm * sizeof(int32_t));
    take(&w.used, nm * sizeof(int32_t));
    take(&w.n_used, sizeof(int32_t));
    take(&w.entries, nr * sizeof(int32_t));
    w.total = off;
    return w;
}

__global__ void k_nvfp4_zero_counts(int32_t* __restrict__ counts, int n_matrices) {
    for (int m = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); m < n_matrices;
         m += int(blockDim.x) * int(gridDim.x))
        counts[m] = 0;
}

__global__ void k_nvfp4_count_routes(int32_t* __restrict__ counts, const int32_t* __restrict__ ids, int64_t n_rows) {
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < n_rows; r += int64_t(blockDim.x) * gridDim.x) {
        const int32_t m = ids[r];
        if (m >= 0)
            atomicAdd(&counts[m], 1);
    }
}

__global__ void k_nvfp4_scan(const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
                             int32_t* __restrict__ cursor, int32_t* __restrict__ used, int32_t* __restrict__ n_used,
                             int n_matrices) {
    __shared__ int32_t chunk_sum[256];
    const int tid = int(threadIdx.x);
    const int nthreads = int(blockDim.x);
    const int chunk = (n_matrices + nthreads - 1) / nthreads;
    const int begin = tid * chunk;
    const int end = min(n_matrices, begin + chunk);
    int32_t sum = 0;
    for (int m = begin; m < end; ++m)
        sum += counts[m];
    chunk_sum[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        int32_t total = 0;
        for (int t = 0; t < nthreads; ++t) {
            const int32_t v = chunk_sum[t];
            chunk_sum[t] = total;
            total += v;
        }
        offsets[n_matrices] = total;
        *n_used = 0;
    }
    __syncthreads();
    int32_t run = chunk_sum[tid];
    for (int m = begin; m < end; ++m) {
        offsets[m] = run;
        cursor[m] = run;
        if (counts[m] > 0) {
            const int pos = atomicAdd(n_used, 1);
            used[pos] = m;
        }
        run += counts[m];
    }
}

__global__ void k_nvfp4_scatter(int32_t* __restrict__ cursor, const int32_t* __restrict__ ids,
                                int32_t* __restrict__ entries, int64_t n_rows) {
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < n_rows; r += int64_t(blockDim.x) * gridDim.x) {
        const int32_t m = ids[r];
        if (m >= 0) {
            const int pos = atomicAdd(&cursor[m], 1);
            entries[pos] = int32_t(r);
        }
    }
}

std::mutex g_tc_occ_mutex;
std::vector<int> g_tc_blocks_per_sm;
std::vector<int> g_native_fp4_avail;
std::atomic<bool> g_native_fp4_enabled{false};

__global__ void k_nvfp4_probe_native(int* out) {
#if AM_BLACKWELL_FP4_MMA
    *out = 1;
#else
    *out = 0;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Opt-in Blackwell (sm_120+) native W4A4 NVFP4 tensor-core GEMM (m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3).
// Pre-quantizes FP32 activations once per matmul into 16-element UE4M3 + E2M1 sub-blocks matching block_nvfp4's
// split-half nibble layout (zero shared memory, zero barriers), then processes 4 K-steps (256 elements) per
// __syncthreads() using 64x32 (4-warp narrow) or 64x128 (8-warp wide) tiles.

#if AM_BLACKWELL_FP4_MMA
constexpr int kFp4K = 64;
#endif

// Grid: (ceil_div(n_in, 256), n_tokens), Block: 256 threads (8 warps = 8 x 32 elems = 4 K-steps of 64).
// Zero shared memory and zero __syncthreads(): each warp handles 32 elements (2 sub-blocks of 16) independently.
__global__ void k_nvfp4_quantize_x(const float* __restrict__ x, int64_t n_in, int64_t n_steps, float inv_col_scale,
                                   uint32_t* __restrict__ xq_qs, uint16_t* __restrict__ xq_sc16) {
#if AM_BLACKWELL_FP4_MMA
    const int64_t t = blockIdx.y;
    const int warp = int(threadIdx.x) >> 5; // 0..7 (each warp = 32 elems = half of a 64-elem K-step)
    const int lane = int(threadIdx.x) & 31; // 0..31
    const int64_t half_step = int64_t(blockIdx.x) * 8 + warp;
    const int64_t step = half_step >> 1;
    if (step >= n_steps)
        return;
    const int half = int(half_step & 1); // 0 -> sub-blocks 0,1; 1 -> sub-blocks 2,3
    const int sub_in_warp = lane >> 4;   // 0 or 1
    const int idx = lane & 15;           // 0..15
    const int base = sub_in_warp * 16;

    const float v = __ldg(x + t * n_in + half_step * 32 + lane);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

    const float raw_scale = (amax * inv_col_scale) * (1.0f / 6.0f);
    uint8_t fp8_code = 0;
    if (raw_scale > 0.0f) {
        const __nv_fp8_e4m3 sf(raw_scale);
        fp8_code = sf.__x < 0x7fu ? sf.__x : uint8_t(0x7eu);
    }
    const float sub_scale = nvfp4_scale_f32(fp8_code);
    const float s = sub_scale > 0.0f ? (inv_col_scale / sub_scale) : 0.0f;
    const float sv = v * s;

    const int pair = idx & 3;
    const float v0 = __shfl_sync(0xffffffff, sv, base + pair * 2 + 0);
    const float v1 = __shfl_sync(0xffffffff, sv, base + pair * 2 + 8);
    const float v2 = __shfl_sync(0xffffffff, sv, base + pair * 2 + 1);
    const float v3 = __shfl_sync(0xffffffff, sv, base + pair * 2 + 9);
    const __nv_fp4x4_e2m1 p(make_float4(v0, v1, v2, v3));
    const uint16_t h = *reinterpret_cast<const uint16_t*>(&p);
    const uint32_t other = __shfl_xor_sync(0xffffffff, uint32_t(h), 1);

    if (idx < 4 && (idx & 1) == 0) {
        const int sub = half * 2 + sub_in_warp;
        xq_qs[(t * n_steps + step) * 8 + sub * 2 + (idx >> 1)] = uint32_t(h) | (other << 16);
    }

    const uint32_t sc_other = __shfl_xor_sync(0xffffffff, uint32_t(fp8_code), 16);
    if (lane == 0)
        xq_sc16[(t * n_steps + step) * 2 + half] = uint16_t(uint32_t(fp8_code) | (sc_other << 8));
#else
    (void)x, (void)n_in, (void)n_steps, (void)inv_col_scale, (void)xq_qs, (void)xq_sc16;
    NO_DEVICE_CODE;
#endif
}

template <bool Routed, int kTileN, int kWarps, int kStepBlocks>
__device__ __forceinline__ void
nvfp4_tc_fp4_tile(const uint8_t* __restrict__ mat, uint64_t row_bytes, int64_t n_in, int64_t n_out, int64_t n_tokens,
                  const uint32_t* __restrict__ xq_qs, const uint32_t* __restrict__ xq_sc,
                  const int32_t* __restrict__ entries, int n_routes, int64_t start, int64_t end, int64_t t0, int o0,
                  float total_scale, float* __restrict__ y, uint32_t (&ws_qs)[kTcRows * (kStepBlocks * 8 + 4)],
                  uint32_t (&ws_sc)[kTcRows * kStepBlocks], uint32_t (&xs_qs)[kTileN * (kStepBlocks * 8 + 4)],
                  uint32_t (&xs_sc)[kTileN * kStepBlocks]) {
#if AM_BLACKWELL_FP4_MMA
    static_assert(kWarps == 4 || kWarps == 8);
    static_assert(kTileN == 16 || kTileN == 32 || kTileN == 128);
    static_assert(kStepBlocks == 4);
    constexpr int kStride = kStepBlocks * 8 + 4;
    constexpr int kThreads = kWarps * 32;
    constexpr int kWarpsM = (kTileN == 16) ? 4 : 2;
    constexpr int kWarpsN = kWarps / kWarpsM;
    constexpr int kWarpM = (kTcRows / 16) / kWarpsM; // 1 for 64x16, 2 for 64x32/128
    constexpr int kWarpN = (kTileN / 8) / kWarpsN;   // 2 for 64x16/32, 4 for 64x128
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int wm = warp & (kWarpsM - 1);
    const int wn = warp / kWarpsM;
    const int nb = int(n_in / kFp4K);
    const int64_t rows_left = n_out - int64_t(o0);
    const int valid_rows = int(rows_left < int64_t(kTcRows) ? rows_left : int64_t(kTcRows));

    const int tidx_a = (lane >> 2) + (lane & 1) * 8;
    const int tidx_b = lane >> 2;

    mma::tile<16, 8, float> acc[kWarpM][kWarpN];

    for (int step0 = 0; step0 < nb; step0 += kStepBlocks) {
        // Load 64 weight rows x kStepBlocks blocks. Each block is 36 bytes = 9 uint32 (always 4-byte aligned).
#pragma unroll
        for (int idx = tid; idx < kTcRows * kStepBlocks; idx += kThreads) {
            const int own = idx / kStepBlocks;
            const int bk = idx & (kStepBlocks - 1);
            const int s = step0 + bk;
            uint32_t* dst = &ws_qs[own * kStride + bk * 8];
            if (s < nb) {
                const uint32_t* blk = reinterpret_cast<const uint32_t*>(
                    mat + uint64_t(o0 + min(own, valid_rows - 1)) * row_bytes + uint64_t(s) * kBlockBytes);
                ws_sc[own * kStepBlocks + bk] = __ldg(blk);
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    dst[w] = __ldg(blk + 1 + w);
            } else {
                ws_sc[own * kStepBlocks + bk] = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    dst[w] = 0u;
            }
        }

        // Load kTileN token rows x kStepBlocks blocks using 128-bit uint4 loads (2 uint4 per 64-elem block).
        constexpr int kXChunks = kTileN * kStepBlocks * 2;
#pragma unroll
        for (int idx = tid; idx < kXChunks; idx += kThreads) {
            const int arow = idx / (kStepBlocks * 2);
            const int bk = (idx >> 1) & (kStepBlocks - 1);
            const int half = idx & 1;
            const int s = step0 + bk;
            int64_t tok = -1;
            if constexpr (Routed) {
                if (start + arow < end)
                    tok = int64_t(entries[start + arow] / n_routes);
            } else {
                if (t0 + arow < n_tokens)
                    tok = t0 + arow;
            }
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc = 0u;
            if (tok >= 0 && s < nb) {
                qv = __ldg(reinterpret_cast<const uint4*>(xq_qs + (tok * int64_t(nb) + s) * 8 + half * 4));
                if (half == 0)
                    sc = __ldg(xq_sc + tok * int64_t(nb) + s);
            }
            *reinterpret_cast<uint4*>(&xs_qs[arow * kStride + bk * 8 + half * 4]) = qv;
            if (half == 0)
                xs_sc[arow * kStepBlocks + bk] = sc;
        }

        __syncthreads();

#pragma unroll
        for (int bk = 0; bk < kStepBlocks; ++bk) {
            mma::tile<16, 8, int> a[kWarpM];
            mma::tile<8, 8, int> b[kWarpN];
            uint32_t scale_a[kWarpM];
            uint32_t scale_b[kWarpN];
#pragma unroll
            for (int m = 0; m < kWarpM; ++m) {
                mma::load_ldmatrix(a[m],
                                   reinterpret_cast<const int*>(&ws_qs[(kWarpM * 16 * wm + 16 * m) * kStride + bk * 8]),
                                   kStride);
                scale_a[m] = ws_sc[(kWarpM * 16 * wm + 16 * m + tidx_a) * kStepBlocks + bk];
            }
#pragma unroll
            for (int n = 0; n < kWarpN; ++n) {
                mma::load_generic(b[n],
                                  reinterpret_cast<const int*>(&xs_qs[(kWarpN * 8 * wn + 8 * n) * kStride + bk * 8]),
                                  kStride);
                scale_b[n] = xs_sc[(kWarpN * 8 * wn + 8 * n + tidx_b) * kStepBlocks + bk];
            }
#pragma unroll
            for (int m = 0; m < kWarpM; ++m)
#pragma unroll
                for (int n = 0; n < kWarpN; ++n)
                    mma::mma_nvfp4(acc[m][n], a[m], b[n], scale_a[m], scale_b[n]);
        }

        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < kWarpM; ++m) {
#pragma unroll
        for (int n = 0; n < kWarpN; ++n) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = o0 + kWarpM * 16 * wm + 16 * m + mma::tile<16, 8, float>::get_i(l);
                if (o >= n_out)
                    continue;
                const int p = kWarpN * 8 * wn + 8 * n + mma::tile<16, 8, float>::get_j(l);
                if constexpr (Routed) {
                    if (start + p < end) {
                        const int32_t route = entries[start + p];
                        y[int64_t(route) * n_out + o] = acc[m][n].x[l] * total_scale;
                    }
                } else {
                    const int64_t t = t0 + p;
                    if (t < n_tokens)
                        y[t * n_out + o] = acc[m][n].x[l] * total_scale;
                }
            }
        }
    }
#else
    (void)mat, (void)row_bytes, (void)n_in, (void)n_out, (void)n_tokens, (void)xq_qs, (void)xq_sc, (void)entries,
        (void)n_routes, (void)start, (void)end, (void)t0, (void)o0, (void)total_scale, (void)y, (void)ws_qs,
        (void)ws_sc, (void)xs_qs, (void)xs_sc;
    NO_DEVICE_CODE;
#endif
}

template <bool Routed, int kTileN, int kWarps, int kStepBlocks>
__global__ void __launch_bounds__(kWarps * 32, 2)
    k_nvfp4_tc_fp4(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets_mat, uint64_t row_bytes,
                   uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const uint32_t* __restrict__ xq_qs,
                   const uint32_t* __restrict__ xq_sc, int64_t n_routes, int64_t n_tokens, float dense_total_scale,
                   const float* __restrict__ scales, const int32_t* __restrict__ scale_ids, float* __restrict__ y,
                   const int32_t* __restrict__ offsets, const int32_t* __restrict__ entries,
                   const int32_t* __restrict__ used, const int32_t* __restrict__ n_used_ptr) {
    constexpr int kStride = kStepBlocks * 8 + 4;
    __shared__ __align__(16) uint32_t ws_qs[kTcRows * kStride];
    __shared__ __align__(16) uint32_t ws_sc[kTcRows * kStepBlocks];
    __shared__ __align__(16) uint32_t xs_qs[kTileN * kStride];
    __shared__ __align__(16) uint32_t xs_sc[kTileN * kStepBlocks];
    if constexpr (Routed) {
        const int o0 = int(blockIdx.x) * kTcRows;
        const int n_used = *n_used_ptr;
        for (int ui = int(blockIdx.y); ui < n_used; ui += int(gridDim.y)) {
            const int m = used[ui];
            const int begin = offsets[m];
            const int end = offsets[m + 1];
            if (begin >= end)
                continue;
            const int32_t s_id = scale_ids != nullptr ? scale_ids[entries[begin]] : m;
            const float out_scale = scales != nullptr ? scales[s_id] : 1.0f;
            const uint8_t* mat = data + (offsets_mat != nullptr ? offsets_mat[m] : int64_t(m) * int64_t(matrix_bytes));
            for (int start = begin; start < end; start += kTileN)
                nvfp4_tc_fp4_tile<true, kTileN, kWarps, kStepBlocks>(mat, row_bytes, n_in, n_out, 0, xq_qs, xq_sc,
                                                                     entries, int(n_routes), start, end, 0, o0,
                                                                     out_scale, y, ws_qs, ws_sc, xs_qs, xs_sc);
        }
        (void)n_tokens;
        (void)dense_total_scale;
    } else {
        // 8-wide M-tile swizzle keeps weight rows and activation rows warm in L2 on large dense GEMMs.
        constexpr int kSwizzle = 8;
        const int num_m = int(gridDim.x);
        const int num_n = int(gridDim.y);
        const int linear = int(blockIdx.y) * num_m + int(blockIdx.x);
        const int group_tiles = kSwizzle * num_n;
        const int group_id = linear / group_tiles;
        const int in_group = linear - group_id * group_tiles;
        const int m_group_size = min(kSwizzle, num_m - group_id * kSwizzle);
        const int bm = group_id * kSwizzle + (in_group % m_group_size);
        const int bn = in_group / m_group_size;
        const int o0 = bm * kTcRows;
        const int64_t t0 = int64_t(bn) * kTileN;
        nvfp4_tc_fp4_tile<false, kTileN, kWarps, kStepBlocks>(data, row_bytes, n_in, n_out, n_tokens, xq_qs, xq_sc,
                                                              nullptr, 0, 0, 0, t0, o0, dense_total_scale, y, ws_qs,
                                                              ws_sc, xs_qs, xs_sc);
        (void)offsets_mat;
        (void)matrix_bytes;
        (void)n_routes;
        (void)scales;
        (void)scale_ids;
        (void)offsets;
        (void)entries;
        (void)used;
        (void)n_used_ptr;
    }
}

struct Fp4ActScratch {
    uint32_t* qs = nullptr;
    uint32_t* sc = nullptr;
};

constexpr size_t kInitialFp4ScratchBytes = 16u * 1024u * 1024u;

std::vector<std::optional<gpu::DeviceBuffer>>& nvfp4_act_scratch_table() {
    static auto* g_scratch = new std::vector<std::optional<gpu::DeviceBuffer>>();
    return *g_scratch;
}

Fp4ActScratch quantize_nvfp4_act_scratch(const float* x, int64_t n_in, int64_t n_tokens, float inv_col_scale,
                                         cudaStream_t stream) {
    auto& scratch = nvfp4_act_scratch_table();
    const int64_t n_steps = n_in / kQk;
    const size_t qs_bytes = align256(size_t(n_tokens) * size_t(n_steps) * 8 * sizeof(uint32_t));
    const size_t sc_bytes = align256(size_t(n_tokens) * size_t(n_steps) * sizeof(uint32_t));
    const size_t need = qs_bytes + sc_bytes;
    const int dev = gpu::current_device_info().ordinal;
    std::byte* base = nullptr;
    {
        const std::lock_guard<std::mutex> lock(g_tc_occ_mutex);
        if (size_t(dev) >= scratch.size())
            scratch.resize(size_t(dev) + 1);
        auto& slot = scratch[size_t(dev)];
        if (!slot || slot->bytes() < need) {
            auto buf = gpu::DeviceBuffer::create(dev, std::max(need, kInitialFp4ScratchBytes));
            if (!buf)
                fatal("nvfp4: failed to allocate {} B FP4 activation scratch: {}", need, buf.error().message);
            slot = std::move(buf.value());
        }
        base = static_cast<std::byte*>(slot->data());
    }
    auto* xq_qs = reinterpret_cast<uint32_t*>(base);
    auto* xq_sc = reinterpret_cast<uint32_t*>(base + qs_bytes);
    const dim3 qgrid{unsigned(ceil_div(n_steps, 4)), unsigned(n_tokens)};
    k_nvfp4_quantize_x<<<qgrid, 256, 0, stream>>>(x, n_in, n_steps, inv_col_scale, xq_qs,
                                                  reinterpret_cast<uint16_t*>(xq_sc));
    return {xq_qs, xq_sc};
}

bool use_native_fp4() {
    return g_native_fp4_enabled.load(std::memory_order_relaxed) && native_fp4_available();
}

int tc_blocks_per_sm(int dev) {
    const std::lock_guard<std::mutex> lock(g_tc_occ_mutex);
    if (size_t(dev) < g_tc_blocks_per_sm.size() && g_tc_blocks_per_sm[size_t(dev)] > 0)
        return g_tc_blocks_per_sm[size_t(dev)];
    return 2;
}

struct SmallRoutedWorkspace {
    size_t groups = 0;
    size_t n_groups = 0;
    size_t total = 0;
};

SmallRoutedWorkspace small_routed_layout(int64_t n_rows) {
    SmallRoutedWorkspace w;
    size_t off = 0;
    w.groups = off;
    off += align256(size_t(n_rows) * sizeof(Nvfp4SmallGroup));
    w.n_groups = off;
    off += align256(sizeof(int32_t));
    w.total = off;
    return w;
}

} // namespace

void set_native_fp4(bool enabled) {
    g_native_fp4_enabled.store(enabled, std::memory_order_relaxed);
}

bool native_fp4_enabled() {
    return g_native_fp4_enabled.load(std::memory_order_relaxed);
}

bool native_fp4_available() {
#if CUDART_VERSION >= 12080
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const std::lock_guard<std::mutex> lock(g_tc_occ_mutex);
    if (size_t(info.ordinal) < g_native_fp4_avail.size())
        return g_native_fp4_avail[size_t(info.ordinal)] != 0;
#endif
    return false;
}

void nvfp4_init() {
    if (const char* env = std::getenv("AUTOMOE_NATIVE_FP4"); env != nullptr && env[0] == '1')
        g_native_fp4_enabled.store(true, std::memory_order_relaxed);
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const int bps =
        std::max(1, gpu::kernel_occupancy(reinterpret_cast<const void*>(&k_nvfp4_tc<true>), kTcWarps * 32, 0)
                        .blocks_per_sm);
    int has_native = 0;
#if CUDART_VERSION >= 12080
    const int cc = info.cc_major * 100 + info.cc_minor * 10;
    if (cc >= CC_BLACKWELL && cc < CC_RUBIN && highest_compiled_arch(cc) >= CC_BLACKWELL) {
        if (auto p = gpu::PinnedBuffer::create(sizeof(int)); p) {
            auto* flag = static_cast<int*>(p.value().host());
            *flag = 0;
            k_nvfp4_probe_native<<<1, 1>>>(static_cast<int*>(p.value().device_ptr()));
            gpu::sync_stream(nullptr);
            has_native = *flag;
        }
    }
#endif
    const std::lock_guard<std::mutex> lock(g_tc_occ_mutex);
    if (size_t(info.ordinal) >= g_tc_blocks_per_sm.size())
        g_tc_blocks_per_sm.resize(size_t(info.ordinal) + 1, 0);
    g_tc_blocks_per_sm[size_t(info.ordinal)] = bps;
    if (size_t(info.ordinal) >= g_native_fp4_avail.size())
        g_native_fp4_avail.resize(size_t(info.ordinal) + 1, 0);
    g_native_fp4_avail[size_t(info.ordinal)] = has_native;
    if (has_native != 0) {
        auto& scratch = nvfp4_act_scratch_table();
        if (size_t(info.ordinal) >= scratch.size())
            scratch.resize(size_t(info.ordinal) + 1);
        if (!scratch[size_t(info.ordinal)]) {
            if (auto buf = gpu::DeviceBuffer::create(info.ordinal, kInitialFp4ScratchBytes); buf)
                scratch[size_t(info.ordinal)] = std::move(buf.value());
        }
    }
}

size_t nvfp4_matmul_ids_workspace_bytes(int64_t n_matrices, int64_t n_rows) {
    if (n_matrices <= 0 || n_rows <= kSmallDedupMinRows)
        return 0;
    if (n_rows <= kNvfp4RoutedSmallMaxRows)
        return small_routed_layout(n_rows).total;
    return std::max(small_routed_layout(kNvfp4RoutedSmallMaxRows).total, routed_layout(n_matrices, n_rows).total);
}

void nvfp4_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream) {
    check_nvfp4_rows("matmul", w.n_in, w.row_bytes, 0);
    if (n_tokens <= 0 || w.n_out <= 0)
        return;
    const auto* weights = static_cast<const uint8_t*>(w.data);
    if (n_tokens <= 8) {
        const int64_t blocks = ceil_div(w.n_out, kSmallTile);
        const dim3 grid{unsigned(blocks)};
        const int64_t nb = w.n_in / kQk;
        const int64_t sm = std::max(1, gpu::current_device_info().sm_count);
        const int k_split = (blocks < sm * 2 && nb >= 16) ? 4 : (blocks < sm * 4 && nb >= 8) ? 2 : 1;
        auto launch = [&]<int NT>() {
            constexpr int kThreads = kSmallTile * 4;
            if (k_split == 4)
                k_nvfp4_dense_small<NT, 4><<<grid, kThreads * 4, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x,
                                                                              y, w.scale);
            else if (k_split == 2)
                k_nvfp4_dense_small<NT, 2><<<grid, kThreads * 2, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x,
                                                                              y, w.scale);
            else
                k_nvfp4_dense_small<NT, 1><<<grid, kThreads, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y,
                                                                          w.scale);
        };
        switch (n_tokens) {
        case 1:
            launch.template operator()<1>();
            break;
        case 2:
            launch.template operator()<2>();
            break;
        case 3:
            launch.template operator()<3>();
            break;
        case 4:
            launch.template operator()<4>();
            break;
        case 5:
            launch.template operator()<5>();
            break;
        case 6:
            launch.template operator()<6>();
            break;
        case 7:
            launch.template operator()<7>();
            break;
        default:
            launch.template operator()<8>();
            break;
        }
    } else if (use_native_fp4()) {
        const float col_scale = w.input_scale > 0.0f ? w.input_scale : 1.0f;
        const float inv_col_scale = w.input_scale > 0.0f ? (1.0f / w.input_scale) : 1.0f;
        const Fp4ActScratch xq = quantize_nvfp4_act_scratch(x, w.n_in, n_tokens, inv_col_scale, stream);
        if (n_tokens <= 16) {
            const dim3 grid(unsigned(ceil_div(w.n_out, 64)), unsigned(ceil_div(n_tokens, 16)));
            k_nvfp4_tc_fp4<false, 16, 4, 4><<<grid, dim3(32, 4), 0, stream>>>(
                weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, xq.qs, xq.sc, 0, n_tokens, w.scale * col_scale,
                nullptr, nullptr, y, nullptr, nullptr, nullptr, nullptr);
        } else if (n_tokens <= 64) {
            const dim3 grid(unsigned(ceil_div(w.n_out, 64)), unsigned(ceil_div(n_tokens, 32)));
            k_nvfp4_tc_fp4<false, 32, 4, 4><<<grid, dim3(32, 4), 0, stream>>>(
                weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, xq.qs, xq.sc, 0, n_tokens, w.scale * col_scale,
                nullptr, nullptr, y, nullptr, nullptr, nullptr, nullptr);
        } else {
            const dim3 grid(unsigned(ceil_div(w.n_out, 64)), unsigned(ceil_div(n_tokens, 128)));
            k_nvfp4_tc_fp4<false, 128, 8, 4><<<grid, dim3(32, 8), 0, stream>>>(
                weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, xq.qs, xq.sc, 0, n_tokens, w.scale * col_scale,
                nullptr, nullptr, y, nullptr, nullptr, nullptr, nullptr);
        }
    } else if (n_tokens <= 64) {
        const dim3 grid(unsigned(ceil_div(w.n_out, kTcRows)), unsigned(ceil_div(n_tokens, kTcNarrowPairs)));
        k_nvfp4_tc_narrow<false><<<grid, dim3(32, kTcNarrowWarps), 0, stream>>>(
            weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, x, 0, n_tokens, w.scale, nullptr, nullptr, y, nullptr,
            nullptr, nullptr, nullptr);
    } else {
        const dim3 grid(unsigned(ceil_div(w.n_out, kTcRows)), unsigned(ceil_div(n_tokens, kTcPairs)));
        k_nvfp4_tc<false><<<grid, dim3(32, kTcWarps), 0, stream>>>(weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, x,
                                                                   0, n_tokens, w.scale, nullptr, nullptr, y, nullptr,
                                                                   nullptr, nullptr, nullptr);
    }
    gpu::check_last_error("nvfp4_matmul");
}

void nvfp4_matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes,
                      float* y, Workspace ws, cudaStream_t stream) {
    check_nvfp4_rows("matmul_ids", bank.n_in, bank.row_bytes, bank.matrix_bytes);
    if (n_tokens <= 0 || n_routes <= 0 || bank.n_out <= 0)
        return;
    if (bank.n_matrices <= 0)
        fatal("matmul_ids: NVFP4 bank has {} matrices", bank.n_matrices);
    const int64_t n_rows = n_tokens * n_routes;
    const auto* data = static_cast<const uint8_t*>(bank.data);
    const uint64_t row_bytes = bank.row_bytes;
    const uint64_t matrix_bytes = bank.matrix_bytes;

    if (n_rows <= kSmallDedupMinRows) {
        constexpr int kThreads = kSmallTile * 4;
        const dim3 grid(unsigned(ceil_div(bank.n_out, kSmallTile)), unsigned(n_rows));
        const int64_t blocks = ceil_div(bank.n_out, kSmallTile) * n_rows;
        const int64_t nb = bank.n_in / kQk;
        const int64_t split_threshold = int64_t(gpu::current_device_info().sm_count) * 4;
        if (blocks < split_threshold && nb >= 8)
            k_nvfp4_routed_small<2><<<grid, kThreads * 2, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes,
                                                                       bank.n_in, bank.n_out, x, ids, bank.scales,
                                                                       bank.scale_ids, n_rows, n_routes, y);
        else
            k_nvfp4_routed_small<1><<<grid, kThreads, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes,
                                                                   bank.n_in, bank.n_out, x, ids, bank.scales,
                                                                   bank.scale_ids, n_rows, n_routes, y);
        gpu::check_last_error("nvfp4_matmul_ids");
        return;
    }

    if (n_rows <= kNvfp4RoutedSmallMaxRows) {
        const SmallRoutedWorkspace wl = small_routed_layout(n_rows);
        if (ws.data == nullptr || ws.bytes < wl.total)
            fatal("matmul_ids: NVFP4 small grouped workspace of {} bytes, got {}", wl.total, ws.bytes);
        if (uintptr_t(ws.data) % 256 != 0)
            fatal("matmul_ids: NVFP4 workspace must be 256-byte aligned");
        auto* base = static_cast<std::byte*>(ws.data);
        auto* groups = reinterpret_cast<Nvfp4SmallGroup*>(base + wl.groups);
        auto* n_groups = reinterpret_cast<int32_t*>(base + wl.n_groups);
        if (n_rows <= 32)
            k_nvfp4_routed_small_group<32><<<1, 32, 0, stream>>>(ids, int(n_rows), groups, n_groups);
        else
            k_nvfp4_routed_small_group<128><<<1, 128, 0, stream>>>(ids, int(n_rows), groups, n_groups);
        const dim3 grid(unsigned(ceil_div(bank.n_out, kSmallTile)), unsigned(n_rows));
        const bool aligned_full = bank.offsets == nullptr &&
                                  ((reinterpret_cast<uintptr_t>(data) | row_bytes | matrix_bytes) & 3u) == 0;
        if (aligned_full)
            k_nvfp4_routed_grouped_small<true><<<grid, kSmallTile * 4, 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, x, groups, n_groups, bank.scales,
                bank.scale_ids, n_routes, y);
        else
            k_nvfp4_routed_grouped_small<false><<<grid, kSmallTile * 4, 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, x, groups, n_groups, bank.scales,
                bank.scale_ids, n_routes, y);
        gpu::check_last_error("nvfp4_matmul_ids");
        return;
    }

    const RoutedWorkspace wl = routed_layout(bank.n_matrices, n_rows);
    if (ws.data == nullptr || ws.bytes < wl.total)
        fatal("matmul_ids: NVFP4 grouped workspace of {} bytes, got {}", wl.total, ws.bytes);
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("matmul_ids: NVFP4 workspace must be 256-byte aligned");
    auto* base = static_cast<std::byte*>(ws.data);
    auto* counts = reinterpret_cast<int32_t*>(base + wl.counts);
    auto* offsets = reinterpret_cast<int32_t*>(base + wl.offsets);
    auto* cursor = reinterpret_cast<int32_t*>(base + wl.cursor);
    auto* used = reinterpret_cast<int32_t*>(base + wl.used);
    auto* n_used = reinterpret_cast<int32_t*>(base + wl.n_used);
    auto* entries = reinterpret_cast<int32_t*>(base + wl.entries);

    const int n_matrices = int(bank.n_matrices);
    const int zero_blocks = std::max(1, int(ceil_div(bank.n_matrices, 256)));
    k_nvfp4_zero_counts<<<unsigned(zero_blocks), 256, 0, stream>>>(counts, n_matrices);
    const int route_blocks = int(std::min<int64_t>(ceil_div(n_rows, 256), 65535));
    k_nvfp4_count_routes<<<unsigned(route_blocks), 256, 0, stream>>>(counts, ids, n_rows);
    k_nvfp4_scan<<<1, 256, 0, stream>>>(counts, offsets, cursor, used, n_used, n_matrices);
    k_nvfp4_scatter<<<unsigned(route_blocks), 256, 0, stream>>>(cursor, ids, entries, n_rows);

    const int row_tiles = int(ceil_div(bank.n_out, kTcRows));
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const int64_t max_grid_y = std::max<int64_t>(256, int64_t(info.sm_count) * tc_blocks_per_sm(info.ordinal) * 2);
    const int grid_y = int(std::min<int64_t>(std::min<int64_t>(bank.n_matrices, n_rows), max_grid_y));
    const dim3 grid(unsigned(row_tiles), unsigned(std::max(grid_y, 1)));
    // When average routes per expert is small (<= 48), the 32-token narrow TC tile avoids wasted N-padding and
    // doubles SM occupancy.
    if (use_native_fp4() && bank.input_scales == nullptr) {
        const Fp4ActScratch xq = quantize_nvfp4_act_scratch(x, bank.n_in, n_tokens, 1.0f, stream);
        if (n_rows <= bank.n_matrices * 48) {
            k_nvfp4_tc_fp4<true, 32, 4, 4><<<grid, dim3(32, 4), 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, xq.qs, xq.sc, n_routes, 0, 1.0f,
                bank.scales, bank.scale_ids, y, offsets, entries, used, n_used);
        } else {
            k_nvfp4_tc_fp4<true, 128, 8, 4><<<grid, dim3(32, 8), 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, xq.qs, xq.sc, n_routes, 0, 1.0f,
                bank.scales, bank.scale_ids, y, offsets, entries, used, n_used);
        }
    } else if (n_rows <= bank.n_matrices * 48) {
        k_nvfp4_tc_narrow<true><<<grid, dim3(32, kTcNarrowWarps), 0, stream>>>(
            data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, x, n_routes, 0, 1.0f, bank.scales,
            bank.scale_ids, y, offsets, entries, used, n_used);
    } else {
        k_nvfp4_tc<true><<<grid, dim3(32, kTcWarps), 0, stream>>>(
            data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, x, n_routes, 0, 1.0f, bank.scales,
            bank.scale_ids, y, offsets, entries, used, n_used);
    }
    gpu::check_last_error("nvfp4_matmul_ids");
}

} // namespace am::kernels
