// Native MXFP4 (E8M0-scaled E2M1 nibbles, 17 bytes per 32 values) dense and routed matmuls.
//
// Rows are packed 17-byte blocks, so neither a block nor a row is guaranteed to be 4-byte aligned; every weight read
// loads the aligned words containing the block and shifts them into place. Small batches use one warp group of 4
// threads per row: blocks are prefetched in groups and the activation slice is broadcast through L1 across the 32
// rows of a block. Larger batches decode weights into a 64-row x 128-token tile of shared FP16 and use the FP16
// tensor-core MMA path (mma.cuh); the E8M0 block scale is folded into the decoded FP16 weight.

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"
#include "kernels/quant/mxfp4.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

namespace am::kernels {

namespace {

constexpr int kQk = 32;
constexpr int kBlockBytes = 17;
constexpr int kTcRows = 64;
constexpr int kTcPairs = 128;
constexpr int kTcPitch = 40; // halves per shared row: 32 + 8 padding keeps ldmatrix rows on distinct banks
constexpr int kTcWarps = 8;
constexpr int kTcStages = 2;
constexpr int kSmallTile = 16;         // output rows per small-batch block (64 threads)
constexpr int kSmallAhead = 4;         // 32-value blocks processed per aligned group
constexpr int kSmallGroupMaxRows = 4;  // max routes sharing one matrix load in small-W dedup
constexpr int kSmallDedupMinRows = 12; // skip grouping overhead on W=1 decode (top_k <= 12)
static_assert(kMxfp4RoutedSmallMaxRows == 128, "small grouping kernel assumes 128 max rows");

// Compact 16-byte record emitted by k_mxfp4_routed_small_group.
struct alignas(16) Mxfp4SmallGroup {
    int32_t matrix_id;
    int32_t count;
    uint16_t rows[kSmallGroupMaxRows];
};
static_assert(sizeof(Mxfp4SmallGroup) == 16);

__host__ __device__ constexpr int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

void check_mxfp4_rows(const char* what, int64_t n_in, uint64_t row_bytes, uint64_t matrix_bytes) {
    if (n_in <= 0 || n_in % kQk != 0)
        fatal("{}: MXFP4 n_in {} is not a positive multiple of {}", what, n_in, kQk);
    if (row_bytes % kBlockBytes != 0 || row_bytes < uint64_t(n_in / kQk) * uint64_t(kBlockBytes))
        fatal("{}: MXFP4 row_bytes {} is not a whole number of 17-byte blocks covering n_in {}", what, row_bytes, n_in);
    if (matrix_bytes % kBlockBytes != 0)
        fatal("{}: MXFP4 matrix_bytes {} is not a whole number of 17-byte blocks", what, matrix_bytes);
}

// E8M0 exponent to its real scale 2^(e - 127). Matches ggml's e8m0_to_fp32 for e = 0 (2^-127) and e >= 1.
__device__ __forceinline__ float mxfp4_block_scale(unsigned e) {
    const uint32_t bits = e == 0 ? 0x00400000u : (e << 23);
    return __uint_as_float(bits);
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

#if __CUDA_ARCH__ < CC_AMPERE
// Four E2M1 codes as two FP16 pairs (used on Turing where BF16 MMA is unavailable).
__device__ __forceinline__ void codes_half(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    const unsigned high = __byte_perm(0x3E3C3800u, 0x46444240u, pick) | ((codes & 0x08080808u) << 4);
    a = __byte_perm(0, high, 0x5040);
    b = __byte_perm(0, high, 0x7060);
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Small-batch fp32 kernels

// Four 17-byte blocks (68 bytes = 17 uint32 words) from a 4-byte aligned start: the 4 threads of a row load a
// contiguous 16-byte stripe plus one tail word with zero byte loads and zero redundant sector reads, then shuffle
// adjacent words and block scales across the 4-thread group. All 32 lanes in the warp must enter unconditionally.
template <int NT>
__device__ __forceinline__ void mxfp4_small_group4_aligned(const uint8_t* __restrict__ wbase, int first,
                                                           const float* const (&xr)[NT], int quarter, int row_lane0,
                                                           float (&acc)[NT]) {
    const unsigned* wp = reinterpret_cast<const unsigned*>(wbase);
    const unsigned a0 = __ldg(wp + quarter);
    const unsigned a1 = __ldg(wp + 4 + quarter);
    const unsigned a2 = __ldg(wp + 8 + quarter);
    const unsigned a3 = __ldg(wp + 12 + quarter);
    const unsigned a4 = quarter == 3 ? __ldg(wp + 16) : 0u;

    const int next_lane = row_lane0 + ((quarter + 1) & 3);
    const unsigned b0_hi = __shfl_sync(0xffffffff, quarter == 0 ? a1 : a0, next_lane);
    const unsigned b1_hi = __shfl_sync(0xffffffff, quarter == 0 ? a2 : a1, next_lane);
    const unsigned b2_hi = __shfl_sync(0xffffffff, quarter == 0 ? a3 : a2, next_lane);
    const unsigned b3_shfl = __shfl_sync(0xffffffff, a3, next_lane);
    const unsigned b3_lo = quarter == 3 ? a4 : b3_shfl;

    const unsigned codes[kSmallAhead] = {
        __funnelshift_rc(a0, b0_hi, 8),
        __funnelshift_rc(a1, b1_hi, 16),
        __funnelshift_rc(a2, b2_hi, 24),
        b3_lo,
    };
    const unsigned scales[kSmallAhead] = {
        __shfl_sync(0xffffffff, a0, row_lane0) & 0xffu,
        (__shfl_sync(0xffffffff, a1, row_lane0) >> 8) & 0xffu,
        (__shfl_sync(0xffffffff, a2, row_lane0) >> 16) & 0xffu,
        (__shfl_sync(0xffffffff, a3, row_lane0) >> 24) & 0xffu,
    };
#pragma unroll
    for (int i = 0; i < kSmallAhead; ++i) {
        const int64_t xoff = int64_t(first + i) * kQk + 4 * quarter;
        float block_sum[NT] = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned a, b;
            codes_bf16(codes[i], 4 * half, a, b);
            const float2 p = pair_of(a), q = pair_of(b);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(xr[t] + xoff + 16 * half));
                block_sum[t] = __fmaf_rn(p.x, v.x, block_sum[t]);
                block_sum[t] = __fmaf_rn(p.y, v.y, block_sum[t]);
                block_sum[t] = __fmaf_rn(q.x, v.z, block_sum[t]);
                block_sum[t] = __fmaf_rn(q.y, v.w, block_sum[t]);
            }
        }
        const float s = mxfp4_block_scale(scales[i]);
#pragma unroll
        for (int t = 0; t < NT; ++t)
            acc[t] = __fmaf_rn(s, block_sum[t], acc[t]);
    }
}

// Fallback for unaligned row starts or tail blocks (< 4 remaining). Broadcasts each block scale from quarter == 0.
template <int NT>
__device__ __forceinline__ void mxfp4_small_block_any(const uint8_t* __restrict__ blk, int block_idx,
                                                      const float* const (&xr)[NT], int quarter, int row_lane0,
                                                      float (&acc)[NT]) {
    const uintptr_t waddr = reinterpret_cast<uintptr_t>(blk);
    const uintptr_t aligned = waddr & ~uintptr_t(3);
    const unsigned off = (unsigned(waddr) & 3u) + 1u;
    const unsigned low = __ldg(reinterpret_cast<const unsigned*>(aligned + quarter * 4 + (off & ~3u)));
    const unsigned high = __ldg(reinterpret_cast<const unsigned*>(aligned + quarter * 4 + ((off + 3u) & ~3u)));
    unsigned sc = quarter == 0 ? __ldg(blk) : 0u;
    sc = __shfl_sync(0xffffffff, sc, row_lane0);
    const unsigned codes = __funnelshift_rc(low, high, 8 * (off & 3u));
    const int64_t xoff = int64_t(block_idx) * kQk + 4 * quarter;
    float block_sum[NT] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        unsigned a, b;
        codes_bf16(codes, 4 * half, a, b);
        const float2 p = pair_of(a), q = pair_of(b);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 v = *reinterpret_cast<const float4*>(xr[t] + xoff + 16 * half);
            block_sum[t] = __fmaf_rn(p.x, v.x, block_sum[t]);
            block_sum[t] = __fmaf_rn(p.y, v.y, block_sum[t]);
            block_sum[t] = __fmaf_rn(q.x, v.z, block_sum[t]);
            block_sum[t] = __fmaf_rn(q.y, v.w, block_sum[t]);
        }
    }
    const float s = mxfp4_block_scale(sc);
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = __fmaf_rn(s, block_sum[t], acc[t]);
}

// `aligned4` must be warp-uniform: true iff the matrix base pointer and row_bytes are both 4-byte aligned.
template <int NT>
__device__ __forceinline__ void mxfp4_small_partial(const uint8_t* __restrict__ wrow, int b_begin, int b_end,
                                                    const float* const (&xr)[NT], int quarter, int row_lane0,
                                                    bool aligned4, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = 0.0f;
    int first = b_begin;
    if (aligned4) {
        for (; (first & 3) != 0 && first < b_end; ++first)
            mxfp4_small_block_any<NT>(wrow + uint64_t(first) * kBlockBytes, first, xr, quarter, row_lane0, acc);
        for (; first + kSmallAhead <= b_end; first += kSmallAhead)
            mxfp4_small_group4_aligned<NT>(wrow + uint64_t(first) * kBlockBytes, first, xr, quarter, row_lane0, acc);
    }
    for (; first < b_end; ++first)
        mxfp4_small_block_any<NT>(wrow + uint64_t(first) * kBlockBytes, first, xr, quarter, row_lane0, acc);
}

template <int NT>
__device__ __forceinline__ void mxfp4_small_reduce(const float (&acc)[NT], float (&out)[NT]) {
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
    k_mxfp4_dense_small(const uint8_t* __restrict__ weights, uint64_t row_bytes, int64_t n_in, int64_t n_out,
                        const float* __restrict__ x, float* __restrict__ y) {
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
        mxfp4_small_partial<NT>(wrow, 0, nb, xr, quarter, row_lane0, aligned4, acc);
        mxfp4_small_reduce<NT>(acc, out);
        if (row_valid && quarter == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                y[int64_t(t) * n_out + row_idx] = out[t];
        }
    } else {
        __shared__ float partial[kSplit][kSmallTile][4][NT];
        const int group = tid / kGroupThreads;
        const int chunk = (nb / kSplit) & ~3;
        const int b_begin = group * chunk;
        const int b_end = (group + 1 == kSplit) ? nb : b_begin + chunk;
        float acc[NT];
        mxfp4_small_partial<NT>(wrow, b_begin, b_end, xr, quarter, row_lane0, aligned4, acc);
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
        mxfp4_small_reduce<NT>(sum, out);
        if (row_valid && quarter == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                y[int64_t(t) * n_out + row_idx] = out[t];
        }
    }
}

template <int kSplit>
__global__ void __launch_bounds__((kSmallTile * 4) * kSplit)
    k_mxfp4_routed_small(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets, uint64_t row_bytes,
                         uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const float* __restrict__ x,
                         const int32_t* __restrict__ ids, int64_t n_rows, int n_routes, float* __restrict__ y) {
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
    if constexpr (kSplit == 1) {
        float acc[1], out[1];
        mxfp4_small_partial<1>(wrow, 0, nb, xr, quarter, row_lane0, aligned4, acc);
        mxfp4_small_reduce<1>(acc, out);
        if (row_valid && quarter == 0)
            y[r * n_out + row_idx] = out[0];
    } else {
        __shared__ float partial[kSplit][kSmallTile][4];
        const int group = tid / kGroupThreads;
        const int mid = nb >= 8 ? ((nb / 2) & ~3) : (nb / 2);
        const int b_begin = group == 0 ? 0 : mid;
        const int b_end = group == 0 ? mid : nb;
        float acc[1];
        mxfp4_small_partial<1>(wrow, b_begin, b_end, xr, quarter, row_lane0, aligned4, acc);
        partial[group][row_local][quarter] = acc[0];
        __syncthreads();
        if (group != 0)
            return;
        float sum = partial[0][row_local][quarter] + partial[1][row_local][quarter];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        if (row_valid && quarter == 0)
            y[r * n_out + row_idx] = sum;
    }
}

// Groups valid routes in ids[0..n_rows) by matrix id into chunks of up to kSmallGroupMaxRows routes.
// Single CTA, zero atomics, deterministic order. For n_rows <= 32, uses one warp with no __syncthreads().
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    k_mxfp4_routed_small_group(const int32_t* __restrict__ ids, int n_rows, Mxfp4SmallGroup* __restrict__ groups,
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
        Mxfp4SmallGroup g;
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
__device__ __forceinline__ void mxfp4_grouped_eval(const uint8_t* __restrict__ wrow, int nb,
                                                   const float* __restrict__ x, const Mxfp4SmallGroup& g, int n_routes,
                                                   int64_t n_in, int64_t n_out, int row_idx, bool row_valid,
                                                   int quarter, int row_lane0, bool aligned4, float* __restrict__ y) {
    const float* xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xr[t] = x + int64_t(n_routes == 1 ? int(g.rows[t]) : int(g.rows[t] / n_routes)) * n_in;
    float acc[NT], out[NT];
    if constexpr (AlignedFull) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            acc[t] = 0.0f;
        for (int first = 0; first < nb; first += kSmallAhead)
            mxfp4_small_group4_aligned<NT>(wrow + uint64_t(first) * kBlockBytes, first, xr, quarter, row_lane0, acc);
    } else {
        mxfp4_small_partial<NT>(wrow, 0, nb, xr, quarter, row_lane0, aligned4, acc);
    }
    mxfp4_small_reduce<NT>(acc, out);
    if (row_valid && quarter == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            y[int64_t(g.rows[t]) * n_out + row_idx] = out[t];
    }
}

template <bool AlignedFull>
__global__ void __launch_bounds__(kSmallTile * 4)
    k_mxfp4_routed_grouped_small(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets,
                                 uint64_t row_bytes, uint64_t matrix_bytes, int64_t n_in, int64_t n_out,
                                 const float* __restrict__ x, const Mxfp4SmallGroup* __restrict__ groups,
                                 const int32_t* __restrict__ n_groups, int n_routes, float* __restrict__ y) {
    if (int(blockIdx.y) >= *n_groups)
        return;
    const Mxfp4SmallGroup g = groups[blockIdx.y];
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
        mxfp4_grouped_eval<1, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, y);
        break;
    case 2:
        mxfp4_grouped_eval<2, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, y);
        break;
    case 3:
        mxfp4_grouped_eval<3, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, y);
        break;
    default:
        mxfp4_grouped_eval<4, AlignedFull>(wrow, nb, x, g, n_routes, n_in, n_out, row_idx, row_valid, quarter,
                                           row_lane0, aligned4, y);
        break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensor-core tiles: BF16 m16n8k16 on sm_80+ (zero E8M0/activation overflow risk, exact for E2M1 * E8M0), FP16 on sm_75.

#if __CUDA_ARCH__ >= CC_AMPERE
using TcElem = nv_bfloat16;
using TcPair = nv_bfloat162;
#else
using TcElem = __half;
using TcPair = __half2;
#endif

struct WeightCodes {
    unsigned low = 0;
    unsigned high = 0;
    unsigned scale = 0;
};

__device__ __forceinline__ void fetch_weight_block(WeightCodes& c, const uint8_t* __restrict__ wrow, int step,
                                                   int quarter) {
    const uint8_t* block = wrow + uint64_t(step) * kBlockBytes;
    c.scale = block[0];
    const auto at = reinterpret_cast<uintptr_t>(block + 1 + 4 * quarter);
    c.low = __ldg(reinterpret_cast<const unsigned*>(at & ~uintptr_t(3)));
    c.high = __ldg(reinterpret_cast<const unsigned*>((at + 3) & ~uintptr_t(3)));
}

__device__ __forceinline__ unsigned tc_pair_scale(unsigned bits, TcPair s) {
    const TcPair v = *reinterpret_cast<const TcPair*>(&bits);
    const TcPair r = __hmul2(v, s);
    return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ void unpack_weight_block(const WeightCodes& c, const uint8_t* __restrict__ wrow, int step,
                                                    int quarter, TcElem* __restrict__ ws, int own) {
    const auto qptr = reinterpret_cast<uintptr_t>(wrow + uint64_t(step) * kBlockBytes + 1 + 4 * quarter);
    const unsigned codes = __funnelshift_rc(c.low, c.high, 8 * (unsigned(qptr) & 3));
    unsigned lo_a, lo_b, hi_a, hi_b;
#if __CUDA_ARCH__ >= CC_AMPERE
    codes_bf16(codes, 0, lo_a, lo_b);
    codes_bf16(codes, 4, hi_a, hi_b);
    const uint32_t sbits = __float_as_uint(mxfp4_block_scale(c.scale));
    const nv_bfloat16 sb = __ushort_as_bfloat16(uint16_t(sbits >> 16));
    const TcPair s2 = __halves2bfloat162(sb, sb);
#else
    codes_half(codes, 0, lo_a, lo_b);
    codes_half(codes, 4, hi_a, hi_b);
    const __half hs = __float2half(mxfp4_block_scale(c.scale));
    const TcPair s2 = __halves2half2(hs, hs);
#endif
    uint2* row = reinterpret_cast<uint2*>(ws + own * kTcPitch);
    row[quarter] = make_uint2(tc_pair_scale(lo_a, s2), tc_pair_scale(lo_b, s2));
    row[4 + quarter] = make_uint2(tc_pair_scale(hi_a, s2), tc_pair_scale(hi_b, s2));
}

// Each thread holds four token rows in a step; `act_chunk` selects four consecutive columns of the 32-wide block.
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
#if __CUDA_ARCH__ >= CC_AMPERE
        const TcPair h0 = __floats2bfloat162_rn(a.x, a.y);
        const TcPair h1 = __floats2bfloat162_rn(a.z, a.w);
#else
        const TcPair h0 = __floats2half2_rn(a.x, a.y);
        const TcPair h1 = __floats2half2_rn(a.z, a.w);
#endif
        uint2* row = reinterpret_cast<uint2*>(xs + (act_row + 32 * p) * kTcPitch);
        row[act_chunk] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
}

// One 32-value block: warp wm owns 32 output rows (two 16-row tiles), wn owns 32 token rows (four 8-row tiles).
// The block scale was folded into the decoded BF16/FP16 weights, so the MMA accumulates directly into the row sums.
__device__ __forceinline__ void mxfp4_tc_step(const TcElem* __restrict__ ws, const TcElem* __restrict__ xs,
                                              mma::tile<16, 8, float> (&acc)[2][4], int wm, int wn) {
#pragma unroll
    for (int kk = 0; kk < kQk; kk += 16) {
        mma::tile<16, 8, TcPair> a[2];
        mma::tile<8, 8, TcPair> b[4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            mma::load_ldmatrix(a[m], reinterpret_cast<const TcPair*>(ws + (32 * wm + 16 * m) * kTcPitch + kk),
                               kTcPitch / 2);
#pragma unroll
        for (int n = 0; n < 4; ++n)
            mma::load_ldmatrix(b[n], reinterpret_cast<const TcPair*>(xs + (32 * wn + 8 * n) * kTcPitch + kk),
                               kTcPitch / 2);
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n)
                mma::mma(acc[m][n], a[m], b[n]);
    }
}

// A 64 output-row x 128 token-row tile. Routed tiles read token rows entries[start + p] / n_routes and write route
// rows; dense tiles read token rows t0 + p and write dense rows.
template <bool Routed>
__device__ __forceinline__ void
mxfp4_tc_tile(const uint8_t* __restrict__ mat, uint64_t row_bytes, int64_t n_in, int64_t n_out, int64_t n_tokens,
              const float* __restrict__ x, const int32_t* __restrict__ entries, int n_routes, int64_t start,
              int64_t end, int64_t t0, int o0, float* __restrict__ y, TcElem (&ws)[kTcStages][kTcRows * kTcPitch],
              TcElem (&xs)[kTcStages][kTcPairs * kTcPitch]) {
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int wm = warp & 1;
    const int wn = warp >> 1;
    const int own = tid >> 2;
    const int quarter = tid & 3;
    const int act_row = tid >> 3;
    const int act_chunk = tid & 7;
    const int nb = int(n_in / kQk);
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

    WeightCodes ce, co;
    fetch_weight_block(ce, wrow, 0, quarter);
    if (nb > 1)
        fetch_weight_block(co, wrow, 1, quarter);
    unpack_weight_block(ce, wrow, 0, quarter, ws[0], own);
    if (nb > 2)
        fetch_weight_block(ce, wrow, 2, quarter);
    float4 xv[4];
    load_act_step(xv, xsrc, act_chunk * 4);
    store_act_step(xv, xs[0], act_row, act_chunk);
    __syncthreads();

    mma::tile<16, 8, float> acc[2][4];
    auto advance = [&](WeightCodes& cnext, int step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int next = step + 1;
        const bool has_next = next < nb;
        float4 xn[4];
        if (has_next) {
            load_act_step(xn, xsrc, next * kQk + act_chunk * 4);
            unpack_weight_block(cnext, wrow, next, quarter, ws[nxt], own);
            if (next + 2 < nb)
                fetch_weight_block(cnext, wrow, next + 2, quarter);
        }
        mxfp4_tc_step(ws[cur], xs[cur], acc, wm, wn);
        if (has_next)
            store_act_step(xn, xs[nxt], act_row, act_chunk);
        __syncthreads();
    };
    for (int step = 0; step < nb; step += 2) {
        advance(co, step);
        if (step + 1 < nb)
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
                        y[int64_t(route) * n_out + o] = acc[m][n].x[l];
                    }
                } else {
                    const int64_t t = t0 + p;
                    if (t < n_tokens)
                        y[t * n_out + o] = acc[m][n].x[l];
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
    k_mxfp4_tc(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets_mat, uint64_t row_bytes,
               uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const float* __restrict__ x, int64_t n_routes,
               int64_t n_tokens, float* __restrict__ y, const int32_t* __restrict__ offsets,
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
            const uint8_t* mat = data + (offsets_mat != nullptr ? offsets_mat[m] : int64_t(m) * int64_t(matrix_bytes));
            for (int start = begin; start < end; start += kTcPairs)
                mxfp4_tc_tile<true>(mat, row_bytes, n_in, n_out, 0, x, entries, int(n_routes), start, end, 0, o0, y, ws,
                                    xs);
        }
        (void)n_tokens;
    } else {
        const int64_t t0 = int64_t(blockIdx.y) * kTcPairs;
        mxfp4_tc_tile<false>(data, row_bytes, n_in, n_out, n_tokens, x, nullptr, 0, 0, 0, t0, o0, y, ws, xs);
        (void)offsets_mat;
        (void)matrix_bytes;
        (void)n_routes;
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

__global__ void k_mxfp4_zero_counts(int32_t* __restrict__ counts, int n_matrices) {
    for (int m = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); m < n_matrices;
         m += int(blockDim.x) * int(gridDim.x))
        counts[m] = 0;
}

__global__ void k_mxfp4_count_routes(int32_t* __restrict__ counts, const int32_t* __restrict__ ids, int64_t n_rows) {
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < n_rows; r += int64_t(blockDim.x) * gridDim.x) {
        const int32_t m = ids[r];
        if (m >= 0)
            atomicAdd(&counts[m], 1);
    }
}

__global__ void k_mxfp4_scan(const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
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

__global__ void k_mxfp4_scatter(int32_t* __restrict__ cursor, const int32_t* __restrict__ ids,
                                int32_t* __restrict__ entries, int64_t n_rows) {
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < n_rows; r += int64_t(blockDim.x) * gridDim.x) {
        const int32_t m = ids[r];
        if (m >= 0) {
            const int pos = atomicAdd(&cursor[m], 1);
            entries[pos] = int32_t(r);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Opt-in Blackwell (sm_120+) native W4A4 MXFP4 tensor-core GEMM (m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0).
// Pre-quantizes FP32 activations once per matmul into 32-element UE8M0 + E2M1 blocks matching block_mxfp4's
// split-half nibble layout (zero shared memory, zero barriers), then processes 4 K-steps (256 elements) per
// __syncthreads() using 64x32 (4-warp narrow) or 64x128 (8-warp wide) tiles.

#if AM_BLACKWELL_FP4_MMA
__device__ __forceinline__ uint8_t compute_e8m0_scale(float amax) {
    if (!(amax > 0.0f))
        return 0u;
    // FP4 E2M1 max unbiased exponent is 2 (max representable value 6.0 -> 2^2 * 1.5).
    const int e_int = __float2int_rn(log2f(amax));
    int biased = (e_int - 2) + 127;
    biased = max(biased, 0);
    biased = min(biased, 254);
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ uint32_t load_u32_any(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 3u) == 0u)
        return __ldg(reinterpret_cast<const uint32_t*>(addr));
    const uint32_t* a = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    return __funnelshift_rc(__ldg(a), __ldg(a + 1), 8u * (unsigned(addr) & 3u));
}
#endif

// Grid: (ceil_div(n_steps, 4), n_tokens), Block: 256 threads (8 warps = 8 x 32-elem MXFP4 blocks = 4 K-steps of 64).
// Zero shared memory and zero __syncthreads().
__global__ void k_mxfp4_quantize_x(const float* __restrict__ x, int64_t n_in, int64_t n_steps,
                                   uint32_t* __restrict__ xq_qs, uint8_t* __restrict__ xq_sc8) {
#if AM_BLACKWELL_FP4_MMA
    const int64_t t = blockIdx.y;
    const int warp = int(threadIdx.x) >> 5; // 0..7
    const int lane = int(threadIdx.x) & 31; // 0..31
    const int64_t blk32 = int64_t(blockIdx.x) * 8 + warp;
    const int64_t step = blk32 >> 1;
    if (step >= n_steps)
        return;
    const int b = int(blk32 & 1);
    const int64_t col = blk32 * 32 + lane;
    const bool valid = col < n_in;

    const float v = valid ? __ldg(x + t * n_in + col) : 0.0f;
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

    const uint8_t e = valid ? compute_e8m0_scale(amax) : uint8_t(127u);
    const float inv_s = amax > 0.0f ? __frcp_rn(mxfp4_block_scale(e)) : 0.0f;
    const float sv = v * inv_s;

    const int pair = lane & 7;
    const float v0 = __shfl_sync(0xffffffff, sv, pair * 2 + 0);
    const float v1 = __shfl_sync(0xffffffff, sv, pair * 2 + 16);
    const float v2 = __shfl_sync(0xffffffff, sv, pair * 2 + 1);
    const float v3 = __shfl_sync(0xffffffff, sv, pair * 2 + 17);
    const __nv_fp4x4_e2m1 p(make_float4(v0, v1, v2, v3));
    const uint16_t h = *reinterpret_cast<const uint16_t*>(&p);
    const uint32_t other = __shfl_xor_sync(0xffffffff, uint32_t(h), 1);

    if (lane < 8 && (lane & 1) == 0) {
        xq_qs[(t * n_steps + step) * 8 + b * 4 + (lane >> 1)] = uint32_t(h) | (other << 16);
    }

    if (lane == 0)
        xq_sc8[(t * n_steps + step) * 4 + b] = e;
#else
    (void)x, (void)n_in, (void)n_steps, (void)xq_qs, (void)xq_sc8;
    NO_DEVICE_CODE;
#endif
}

template <bool Routed, int kTileN, int kWarps, int kStepBlocks>
__device__ __forceinline__ void
mxfp4_tc_fp4_tile(const uint8_t* __restrict__ mat, uint64_t row_bytes, int64_t n_in, int64_t n_out, int64_t n_tokens,
                  const uint32_t* __restrict__ xq_qs, const uint32_t* __restrict__ xq_sc,
                  const int32_t* __restrict__ entries, int n_routes, int64_t start, int64_t end, int64_t t0, int o0,
                  float* __restrict__ y, uint32_t (&ws_qs)[kTcRows * (kStepBlocks * 8 + 4)],
                  uint32_t (&ws_sc)[kTcRows * kStepBlocks], uint32_t (&xs_qs)[kTileN * (kStepBlocks * 8 + 4)],
                  uint32_t (&xs_sc)[kTileN * kStepBlocks]) {
#if AM_BLACKWELL_FP4_MMA
    static_assert(kWarps == 4 || kWarps == 8);
    static_assert(kTileN == 16 || kTileN == 32 || kTileN == 64 || kTileN == 128);
    static_assert(kStepBlocks == 4 || kStepBlocks == 8);
    constexpr int kStride = kStepBlocks * 8 + 4;
    constexpr int kThreads = kWarps * 32;
    constexpr int kWarpsM = (kTileN == 16) ? 4 : 2;
    constexpr int kWarpsN = kWarps / kWarpsM;
    constexpr int kWarpM = (kTcRows / 16) / kWarpsM;
    constexpr int kWarpN = (kTileN / 8) / kWarpsN;
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int wm = warp & (kWarpsM - 1);
    const int wn = warp / kWarpsM;
    const int nb_32 = int(n_in / kQk);
    const int n_steps = (nb_32 + 1) >> 1;
    const int64_t rows_left = n_out - int64_t(o0);
    const int valid_rows = int(rows_left < int64_t(kTcRows) ? rows_left : int64_t(kTcRows));

    const int tidx_a = (lane >> 2) + (lane & 1) * 8;
    const int tidx_b = lane >> 2;

    mma::tile<16, 8, float> acc[kWarpM][kWarpN];

    for (int step0 = 0; step0 < n_steps; step0 += kStepBlocks) {
        // Load 64 weight rows x kStepBlocks K-steps (each K-step = 2 x 17-byte block_mxfp4).
#pragma unroll
        for (int idx = tid; idx < kTcRows * kStepBlocks; idx += kThreads) {
            const int own = idx / kStepBlocks;
            const int bk = idx & (kStepBlocks - 1);
            const int s = step0 + bk;
            const int b0 = s * 2;
            const int b1 = b0 + 1;
            uint32_t* dst = &ws_qs[own * kStride + bk * 8];
            if (b0 < nb_32) {
                const uint8_t* blk0 = mat + uint64_t(o0 + min(own, valid_rows - 1)) * row_bytes +
                                      uint64_t(b0) * kBlockBytes;
                const uint32_t e0 = __ldg(blk0);
#pragma unroll
                for (int w = 0; w < 4; ++w)
                    dst[w] = load_u32_any(blk0 + 1 + w * 4);
                if (b1 < nb_32) {
                    const uint8_t* blk1 = blk0 + kBlockBytes;
                    const uint32_t e1 = __ldg(blk1);
                    ws_sc[own * kStepBlocks + bk] = e0 | (e1 << 8);
#pragma unroll
                    for (int w = 0; w < 4; ++w)
                        dst[4 + w] = load_u32_any(blk1 + 1 + w * 4);
                } else {
                    ws_sc[own * kStepBlocks + bk] = e0 | (127u << 8);
#pragma unroll
                    for (int w = 0; w < 4; ++w)
                        dst[4 + w] = 0u;
                }
            } else {
                ws_sc[own * kStepBlocks + bk] = 0x7f7fu;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    dst[w] = 0u;
            }
        }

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
            uint32_t sc = 0x7f7fu;
            if (tok >= 0 && s < n_steps) {
                qv = __ldg(reinterpret_cast<const uint4*>(xq_qs + (tok * int64_t(n_steps) + s) * 8 + half * 4));
                if (half == 0)
                    sc = __ldg(xq_sc + tok * int64_t(n_steps) + s) & 0xffffu;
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
                    mma::mma_mxfp4(acc[m][n], a[m], b[n], scale_a[m], scale_b[n]);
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
                        y[int64_t(route) * n_out + o] = acc[m][n].x[l];
                    }
                } else {
                    const int64_t t = t0 + p;
                    if (t < n_tokens)
                        y[t * n_out + o] = acc[m][n].x[l];
                }
            }
        }
    }
#else
    (void)mat, (void)row_bytes, (void)n_in, (void)n_out, (void)n_tokens, (void)xq_qs, (void)xq_sc, (void)entries,
        (void)n_routes, (void)start, (void)end, (void)t0, (void)o0, (void)y, (void)ws_qs, (void)ws_sc, (void)xs_qs,
        (void)xs_sc;
    NO_DEVICE_CODE;
#endif
}

template <bool Routed, int kTileN, int kWarps, int kStepBlocks>
__global__ void __launch_bounds__(kWarps * 32, 2)
    k_mxfp4_tc_fp4(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets_mat, uint64_t row_bytes,
                   uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const uint32_t* __restrict__ xq_qs,
                   const uint32_t* __restrict__ xq_sc, int64_t n_routes, int64_t n_tokens, float* __restrict__ y,
                   const int32_t* __restrict__ offsets, const int32_t* __restrict__ entries,
                   const int32_t* __restrict__ used, const int32_t* __restrict__ n_used_ptr) {
    constexpr int kStride = kStepBlocks * 8 + 4;
    __shared__ __align__(16) uint32_t ws_qs[kTcRows * kStride];
    __shared__ __align__(16) uint32_t ws_sc[kTcRows * kStepBlocks];
    __shared__ __align__(16) uint32_t xs_qs[kTileN * kStride];
    __shared__ __align__(16) uint32_t xs_sc[kTileN * kStepBlocks];
    const int o0 = int(blockIdx.x) * kTcRows;
    if constexpr (Routed) {
        const int n_used = *n_used_ptr;
        for (int ui = int(blockIdx.y); ui < n_used; ui += int(gridDim.y)) {
            const int m = used[ui];
            const int begin = offsets[m];
            const int end = offsets[m + 1];
            if (begin >= end)
                continue;
            const uint8_t* mat = data + (offsets_mat != nullptr ? offsets_mat[m] : int64_t(m) * int64_t(matrix_bytes));
            for (int start = begin; start < end; start += kTileN)
                mxfp4_tc_fp4_tile<true, kTileN, kWarps, kStepBlocks>(mat, row_bytes, n_in, n_out, 0, xq_qs, xq_sc,
                                                                     entries, int(n_routes), start, end, 0, o0, y,
                                                                     ws_qs, ws_sc, xs_qs, xs_sc);
        }
        (void)n_tokens;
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
        const int o0_s = bm * kTcRows;
        const int64_t t0 = int64_t(bn) * kTileN;
        mxfp4_tc_fp4_tile<false, kTileN, kWarps, kStepBlocks>(data, row_bytes, n_in, n_out, n_tokens, xq_qs, xq_sc,
                                                              nullptr, 0, 0, 0, t0, o0_s, y, ws_qs, ws_sc, xs_qs,
                                                              xs_sc);
        (void)o0;
        (void)offsets_mat;
        (void)matrix_bytes;
        (void)n_routes;
        (void)offsets;
        (void)entries;
        (void)used;
        (void)n_used_ptr;
    }
}

bool use_native_fp4() {
    return native_fp4_enabled() && native_fp4_available();
}

// Resident blocks per SM of k_mxfp4_tc<true>, per device ordinal; filled by mxfp4_init().
std::mutex g_tc_occ_mutex;
std::vector<int> g_tc_blocks_per_sm;

struct Fp4ActScratch {
    uint32_t* qs = nullptr;
    uint32_t* sc = nullptr;
};

constexpr size_t kInitialFp4ScratchBytes = 16u * 1024u * 1024u;

std::vector<std::optional<gpu::DeviceBuffer>>& mxfp4_act_scratch_table() {
    static auto* g_scratch = new std::vector<std::optional<gpu::DeviceBuffer>>();
    return *g_scratch;
}

Fp4ActScratch quantize_mxfp4_act_scratch(const float* x, int64_t n_in, int64_t n_tokens, cudaStream_t stream) {
    auto& scratch = mxfp4_act_scratch_table();
    const int64_t n_steps = ceil_div(n_in, 64);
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
                fatal("mxfp4: failed to allocate {} B FP4 activation scratch: {}", need, buf.error().message);
            slot = std::move(buf.value());
        }
        base = static_cast<std::byte*>(slot->data());
    }
    auto* xq_qs = reinterpret_cast<uint32_t*>(base);
    auto* xq_sc = reinterpret_cast<uint32_t*>(base + qs_bytes);
    const dim3 qgrid{unsigned(ceil_div(n_steps, 4)), unsigned(n_tokens)};
    k_mxfp4_quantize_x<<<qgrid, 256, 0, stream>>>(x, n_in, n_steps, xq_qs, reinterpret_cast<uint8_t*>(xq_sc));
    return {xq_qs, xq_sc};
}

int tc_blocks_per_sm(int dev) {
    const std::lock_guard<std::mutex> lock(g_tc_occ_mutex);
    if (size_t(dev) < g_tc_blocks_per_sm.size() && g_tc_blocks_per_sm[size_t(dev)] > 0)
        return g_tc_blocks_per_sm[size_t(dev)];
    return 2; // __launch_bounds__(256, 2) default if called without kernels::init()
}

} // namespace

void mxfp4_init() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const int bps =
        std::max(1, gpu::kernel_occupancy(reinterpret_cast<const void*>(&k_mxfp4_tc<true>), kTcWarps * 32, 0)
                        .blocks_per_sm);
    const std::lock_guard<std::mutex> lock(g_tc_occ_mutex);
    if (size_t(info.ordinal) >= g_tc_blocks_per_sm.size())
        g_tc_blocks_per_sm.resize(size_t(info.ordinal) + 1, 0);
    g_tc_blocks_per_sm[size_t(info.ordinal)] = bps;
    const int cc = info.cc_major * 100 + info.cc_minor * 10;
    if (cc >= CC_BLACKWELL && cc < CC_RUBIN) {
        auto& scratch = mxfp4_act_scratch_table();
        if (size_t(info.ordinal) >= scratch.size())
            scratch.resize(size_t(info.ordinal) + 1);
        if (!scratch[size_t(info.ordinal)]) {
            if (auto buf = gpu::DeviceBuffer::create(info.ordinal, kInitialFp4ScratchBytes); buf)
                scratch[size_t(info.ordinal)] = std::move(buf.value());
        }
    }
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
    off += align256(size_t(n_rows) * sizeof(Mxfp4SmallGroup));
    w.n_groups = off;
    off += align256(sizeof(int32_t));
    w.total = off;
    return w;
}

size_t mxfp4_matmul_ids_workspace_bytes(int64_t n_matrices, int64_t n_rows) {
    if (n_matrices <= 0 || n_rows <= kSmallDedupMinRows)
        return 0;
    if (n_rows <= kMxfp4RoutedSmallMaxRows)
        return small_routed_layout(n_rows).total;
    return std::max(small_routed_layout(kMxfp4RoutedSmallMaxRows).total, routed_layout(n_matrices, n_rows).total);
}

void mxfp4_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream) {
    check_mxfp4_rows("matmul", w.n_in, w.row_bytes, 0);
    if (n_tokens <= 0 || w.n_out <= 0)
        return;
    const auto* weights = static_cast<const uint8_t*>(w.data);
    if (n_tokens <= 8) {
        const int64_t blocks = ceil_div(w.n_out, kSmallTile);
        const dim3 grid{unsigned(blocks)};
        const int64_t nb = w.n_in / kQk;
        const int64_t sm = std::max(1, gpu::current_device_info().sm_count);
        const int k_split = (blocks < sm * 2 && nb >= 32) ? 4 : (blocks < sm * 4 && nb >= 16) ? 2 : 1;
        auto launch = [&]<int NT>() {
            constexpr int kThreads = kSmallTile * 4;
            if (k_split == 4)
                k_mxfp4_dense_small<NT, 4><<<grid, kThreads * 4, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x,
                                                                              y);
            else if (k_split == 2)
                k_mxfp4_dense_small<NT, 2><<<grid, kThreads * 2, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x,
                                                                              y);
            else
                k_mxfp4_dense_small<NT, 1><<<grid, kThreads, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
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
        const Fp4ActScratch xq = quantize_mxfp4_act_scratch(x, w.n_in, n_tokens, stream);
        if (n_tokens <= 16) {
            const dim3 grid(unsigned(ceil_div(w.n_out, 64)), unsigned(ceil_div(n_tokens, 16)));
            k_mxfp4_tc_fp4<false, 16, 4, 4><<<grid, dim3(32, 4), 0, stream>>>(
                weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, xq.qs, xq.sc, 0, n_tokens, y, nullptr, nullptr,
                nullptr, nullptr);
        } else if (n_tokens <= 64) {
            const dim3 grid(unsigned(ceil_div(w.n_out, 64)), unsigned(ceil_div(n_tokens, 32)));
            k_mxfp4_tc_fp4<false, 32, 4, 4><<<grid, dim3(32, 4), 0, stream>>>(
                weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, xq.qs, xq.sc, 0, n_tokens, y, nullptr, nullptr,
                nullptr, nullptr);
        } else {
            const dim3 grid(unsigned(ceil_div(w.n_out, 64)), unsigned(ceil_div(n_tokens, 128)));
            k_mxfp4_tc_fp4<false, 128, 8, 4><<<grid, dim3(32, 8), 0, stream>>>(
                weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, xq.qs, xq.sc, 0, n_tokens, y, nullptr, nullptr,
                nullptr, nullptr);
        }
    } else {
        const dim3 grid(unsigned(ceil_div(w.n_out, kTcRows)), unsigned(ceil_div(n_tokens, kTcPairs)));
        k_mxfp4_tc<false><<<grid, dim3(32, kTcWarps), 0, stream>>>(weights, nullptr, w.row_bytes, 0, w.n_in, w.n_out, x,
                                                                   0, n_tokens, y, nullptr, nullptr, nullptr, nullptr);
    }
    gpu::check_last_error("mxfp4_matmul");
}

void mxfp4_matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes,
                      float* y, Workspace ws, cudaStream_t stream) {
    check_mxfp4_rows("matmul_ids", bank.n_in, bank.row_bytes, bank.matrix_bytes);
    if (n_tokens <= 0 || n_routes <= 0 || bank.n_out <= 0)
        return;
    if (bank.n_matrices <= 0)
        fatal("matmul_ids: MXFP4 bank has {} matrices", bank.n_matrices);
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
        if (blocks < split_threshold && nb >= 16)
            k_mxfp4_routed_small<2><<<grid, kThreads * 2, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes,
                                                                       bank.n_in, bank.n_out, x, ids, n_rows, n_routes,
                                                                       y);
        else
            k_mxfp4_routed_small<1><<<grid, kThreads, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes,
                                                                   bank.n_in, bank.n_out, x, ids, n_rows, n_routes, y);
        gpu::check_last_error("mxfp4_matmul_ids");
        return;
    }

    if (n_rows <= kMxfp4RoutedSmallMaxRows) {
        const SmallRoutedWorkspace wl = small_routed_layout(n_rows);
        if (ws.data == nullptr || ws.bytes < wl.total)
            fatal("matmul_ids: MXFP4 small grouped workspace of {} bytes, got {}", wl.total, ws.bytes);
        if (uintptr_t(ws.data) % 256 != 0)
            fatal("matmul_ids: MXFP4 workspace must be 256-byte aligned");
        auto* base = static_cast<std::byte*>(ws.data);
        auto* groups = reinterpret_cast<Mxfp4SmallGroup*>(base + wl.groups);
        auto* n_groups = reinterpret_cast<int32_t*>(base + wl.n_groups);
        if (n_rows <= 32)
            k_mxfp4_routed_small_group<32><<<1, 32, 0, stream>>>(ids, int(n_rows), groups, n_groups);
        else
            k_mxfp4_routed_small_group<128><<<1, 128, 0, stream>>>(ids, int(n_rows), groups, n_groups);
        const dim3 grid(unsigned(ceil_div(bank.n_out, kSmallTile)), unsigned(n_rows));
        const int64_t nb = bank.n_in / kQk;
        const bool aligned_full = bank.offsets == nullptr &&
                                  ((reinterpret_cast<uintptr_t>(data) | row_bytes | matrix_bytes) & 3u) == 0 &&
                                  (nb & 3) == 0;
        if (aligned_full)
            k_mxfp4_routed_grouped_small<true><<<grid, kSmallTile * 4, 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, x, groups, n_groups, n_routes, y);
        else
            k_mxfp4_routed_grouped_small<false><<<grid, kSmallTile * 4, 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, x, groups, n_groups, n_routes, y);
        gpu::check_last_error("mxfp4_matmul_ids");
        return;
    }

    const RoutedWorkspace wl = routed_layout(bank.n_matrices, n_rows);
    if (ws.data == nullptr || ws.bytes < wl.total)
        fatal("matmul_ids: MXFP4 grouped workspace of {} bytes, got {}", wl.total, ws.bytes);
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("matmul_ids: MXFP4 workspace must be 256-byte aligned");
    auto* base = static_cast<std::byte*>(ws.data);
    auto* counts = reinterpret_cast<int32_t*>(base + wl.counts);
    auto* offsets = reinterpret_cast<int32_t*>(base + wl.offsets);
    auto* cursor = reinterpret_cast<int32_t*>(base + wl.cursor);
    auto* used = reinterpret_cast<int32_t*>(base + wl.used);
    auto* n_used = reinterpret_cast<int32_t*>(base + wl.n_used);
    auto* entries = reinterpret_cast<int32_t*>(base + wl.entries);

    const int n_matrices = int(bank.n_matrices);
    const int zero_blocks = std::max(1, int(ceil_div(bank.n_matrices, 256)));
    k_mxfp4_zero_counts<<<unsigned(zero_blocks), 256, 0, stream>>>(counts, n_matrices);
    const int route_blocks = int(std::min<int64_t>(ceil_div(n_rows, 256), 65535));
    k_mxfp4_count_routes<<<unsigned(route_blocks), 256, 0, stream>>>(counts, ids, n_rows);
    k_mxfp4_scan<<<1, 256, 0, stream>>>(counts, offsets, cursor, used, n_used, n_matrices);
    k_mxfp4_scatter<<<unsigned(route_blocks), 256, 0, stream>>>(cursor, ids, entries, n_rows);

    const int row_tiles = int(ceil_div(bank.n_out, kTcRows));
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const int64_t max_grid_y = std::max<int64_t>(256, int64_t(info.sm_count) * tc_blocks_per_sm(info.ordinal) * 2);
    const int grid_y = int(std::min<int64_t>(std::min<int64_t>(bank.n_matrices, n_rows), max_grid_y));
    const dim3 grid(unsigned(row_tiles), unsigned(std::max(grid_y, 1)));
    if (use_native_fp4()) {
        const Fp4ActScratch xq = quantize_mxfp4_act_scratch(x, bank.n_in, n_tokens, stream);
        if (n_rows <= bank.n_matrices * 48) {
            k_mxfp4_tc_fp4<true, 32, 4, 4><<<grid, dim3(32, 4), 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, xq.qs, xq.sc, n_routes, 0, y,
                offsets, entries, used, n_used);
        } else {
            k_mxfp4_tc_fp4<true, 128, 8, 4><<<grid, dim3(32, 8), 0, stream>>>(
                data, bank.offsets, row_bytes, matrix_bytes, bank.n_in, bank.n_out, xq.qs, xq.sc, n_routes, 0, y,
                offsets, entries, used, n_used);
        }
    } else {
        k_mxfp4_tc<true><<<grid, dim3(32, kTcWarps), 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes,
                                                                  bank.n_in, bank.n_out, x, n_routes, 0, y, offsets,
                                                                  entries, used, n_used);
    }
    gpu::check_last_error("mxfp4_matmul_ids");
}

} // namespace am::kernels
