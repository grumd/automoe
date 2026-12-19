// Native MXFP4 (E8M0-scaled E2M1 nibbles, 17 bytes per 32 values) dense and routed matmuls.
//
// Rows are packed 17-byte blocks, so neither a block nor a row is guaranteed to be 4-byte aligned; every weight read
// loads the aligned words containing the block and shifts them into place. Small batches use one warp group of 4
// threads per row: blocks are prefetched in groups and the activation slice is broadcast through L1 across the 32
// rows of a block. Larger batches decode weights into a 64-row x 128-token tile of shared FP16 and use the FP16
// tensor-core MMA path (mma.cuh); the E8M0 block scale is folded into the decoded FP16 weight.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"
#include "kernels/quant/mxfp4.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kQk = 32;
constexpr int kBlockBytes = 17;
constexpr int kTcRows = 64;
constexpr int kTcPairs = 128;
constexpr int kTcPitch = 40; // halves per shared row: 32 + 8 padding keeps ldmatrix rows on distinct banks
constexpr int kTcWarps = 8;
constexpr int kTcStages = 2;
constexpr int kSmallTile = 32; // output rows per small-batch block
constexpr int kSmallAhead = 8; // 32-value blocks prefetched per group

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

// Dot products of one weight row against NT activation rows, with 4 threads per row. Thread `quarter` owns columns
// 4q..4q+3 and 16+4q..16+4q+3 of every 32-value block; the four partial sums are reduced across the 4 threads.
template <int NT, bool Full>
__device__ __forceinline__ void mxfp4_small_group(const uint8_t* __restrict__ wbase, int first, int cnt,
                                                  const float* const (&xr)[NT], int quarter, float (&acc)[NT]) {
    const uintptr_t waddr = reinterpret_cast<uintptr_t>(wbase);
    const uintptr_t aligned = waddr & ~uintptr_t(3);
    const unsigned lead = unsigned(waddr) & 3u;
    const uintptr_t base_q = aligned + uintptr_t(quarter * 4);
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xp[t] = xr[t] + int64_t(first) * kQk + 4 * quarter;
    unsigned low[kSmallAhead], high[kSmallAhead], scale[kSmallAhead];
#pragma unroll
    for (int i = 0; i < kSmallAhead; ++i) {
        if (Full || i < cnt) {
            const unsigned off = lead + unsigned(i * kBlockBytes + 1);
            low[i] = __ldg(reinterpret_cast<const unsigned*>(base_q + (off & ~3u)));
            high[i] = __ldg(reinterpret_cast<const unsigned*>(base_q + ((off + 3u) & ~3u)));
            scale[i] = wbase[i * kBlockBytes];
        }
    }
#pragma unroll
    for (int i = 0; i < kSmallAhead; ++i) {
        if (Full || i < cnt) {
            const unsigned off = lead + unsigned(i * kBlockBytes + 1);
            const unsigned codes = __funnelshift_rc(low[i], high[i], 8 * (off & 3u));
            float block_sum[NT] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned a, b;
                codes_bf16(codes, 4 * half, a, b);
                const float2 p = pair_of(a), q = pair_of(b);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 v = *reinterpret_cast<const float4*>(xp[t] + i * kQk + 16 * half);
                    block_sum[t] = __fmaf_rn(p.x, v.x, block_sum[t]);
                    block_sum[t] = __fmaf_rn(p.y, v.y, block_sum[t]);
                    block_sum[t] = __fmaf_rn(q.x, v.z, block_sum[t]);
                    block_sum[t] = __fmaf_rn(q.y, v.w, block_sum[t]);
                }
            }
            const float s = mxfp4_block_scale(scale[i]);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                acc[t] = __fmaf_rn(s, block_sum[t], acc[t]);
        }
    }
}

template <int NT>
__device__ __forceinline__ void mxfp4_small_partial(const uint8_t* __restrict__ wrow, int b_begin, int b_end,
                                                    const float* const (&xr)[NT], int quarter, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = 0.0f;
    for (int first = b_begin; first < b_end; first += kSmallAhead) {
        const int cnt = min(kSmallAhead, b_end - first);
        const uint8_t* wbase = wrow + uint64_t(first) * kBlockBytes;
        if (cnt == kSmallAhead)
            mxfp4_small_group<NT, true>(wbase, first, cnt, xr, quarter, acc);
        else
            mxfp4_small_group<NT, false>(wbase, first, cnt, xr, quarter, acc);
    }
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

template <int NT>
__global__ void __launch_bounds__(128)
    k_mxfp4_dense_small(const uint8_t* __restrict__ weights, uint64_t row_bytes, int64_t n_in, int64_t n_out,
                        const float* __restrict__ x, float* __restrict__ y) {
    const int tid = int(threadIdx.x);
    const int row_idx = int(blockIdx.x) * kSmallTile + (tid >> 2);
    const bool row_valid = row_idx < n_out;
    const int row = row_valid ? row_idx : int(n_out) - 1;
    const int quarter = tid & 3;
    const uint8_t* wrow = weights + uint64_t(row) * row_bytes;
    const float* xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xr[t] = x + int64_t(t) * n_in;
    float acc[NT], out[NT];
    mxfp4_small_partial<NT>(wrow, 0, int(n_in / kQk), xr, quarter, acc);
    mxfp4_small_reduce<NT>(acc, out);
    if (row_valid && quarter == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            y[int64_t(t) * n_out + row_idx] = out[t];
    }
}

template <int kSplit>
__global__ void __launch_bounds__(128 * kSplit)
    k_mxfp4_routed_small(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets, uint64_t row_bytes,
                         uint64_t matrix_bytes, int64_t n_in, int64_t n_out, const float* __restrict__ x,
                         const int32_t* __restrict__ ids, int64_t n_rows, int n_routes, float* __restrict__ y) {
    static_assert(kSplit == 1 || kSplit == 2 || kSplit == 4, "bad K split");
    const int64_t r = int64_t(blockIdx.y);
    if (r >= n_rows)
        return;
    const int32_t m = ids[r];
    if (m < 0)
        return;
    const int tid = int(threadIdx.x);
    const int local_tid = tid & 127;
    const int row_local = local_tid >> 2;
    const int row_idx = int(blockIdx.x) * kSmallTile + row_local;
    const bool row_valid = row_idx < n_out;
    const int row = row_valid ? row_idx : int(n_out) - 1;
    const int quarter = local_tid & 3;
    const uint8_t* mat = data + (offsets != nullptr ? offsets[m] : int64_t(m) * int64_t(matrix_bytes));
    const uint8_t* wrow = mat + uint64_t(row) * row_bytes;
    const float* xr[1] = {x + int64_t(r / n_routes) * n_in};
    const int nb = int(n_in / kQk);
    if constexpr (kSplit == 1) {
        float acc[1], out[1];
        mxfp4_small_partial<1>(wrow, 0, nb, xr, quarter, acc);
        mxfp4_small_reduce<1>(acc, out);
        if (row_valid && quarter == 0)
            y[r * n_out + row_idx] = out[0];
    } else {
        __shared__ float partial[kSplit][kSmallTile][4];
        const int group = tid >> 7;
        float acc[1];
        const int b_begin = int(int64_t(group) * nb / kSplit);
        const int b_end = int(int64_t(group + 1) * nb / kSplit);
        mxfp4_small_partial<1>(wrow, b_begin, b_end, xr, quarter, acc);
        partial[group][row_local][quarter] = acc[0];
        __syncthreads();
        if (group != 0)
            return;
        float sum = 0.0f;
#pragma unroll
        for (int g = 0; g < kSplit; ++g)
            sum += partial[g][row_local][quarter];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        if (row_valid && quarter == 0)
            y[r * n_out + row_idx] = sum;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensor-core (fp16 m16n8k16, fp32 accumulation) tiles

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

__device__ __forceinline__ unsigned half2_scale(unsigned bits, __half2 s) {
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    const __half2 r = __hmul2(v, s);
    return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ void unpack_weight_block(const WeightCodes& c, const uint8_t* __restrict__ wrow, int step,
                                                    int quarter, __half* __restrict__ ws, int own) {
    const auto qptr = reinterpret_cast<uintptr_t>(wrow + uint64_t(step) * kBlockBytes + 1 + 4 * quarter);
    const unsigned codes = __funnelshift_rc(c.low, c.high, 8 * (unsigned(qptr) & 3));
    unsigned lo_a, lo_b, hi_a, hi_b;
    codes_half(codes, 0, lo_a, lo_b);
    codes_half(codes, 4, hi_a, hi_b);
    const __half hs = __float2half(mxfp4_block_scale(c.scale));
    const __half2 s2 = __halves2half2(hs, hs);
    uint2* row = reinterpret_cast<uint2*>(ws + own * kTcPitch);
    row[quarter] = make_uint2(half2_scale(lo_a, s2), half2_scale(lo_b, s2));
    row[4 + quarter] = make_uint2(half2_scale(hi_a, s2), half2_scale(hi_b, s2));
}

// Each thread holds four token rows in a step; `act_chunk` selects four consecutive columns of the 32-wide block.
__device__ __forceinline__ void load_act_step(float4 (&v)[4], const float* const (&src)[4], int col) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
        v[p] = src[p] != nullptr ? *reinterpret_cast<const float4*>(src[p] + col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ void store_act_step(const float4 (&v)[4], __half* __restrict__ xs, int act_row,
                                               int act_chunk) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float4 a = v[p];
        const __half2 h0 = __floats2half2_rn(a.x, a.y);
        const __half2 h1 = __floats2half2_rn(a.z, a.w);
        uint2* row = reinterpret_cast<uint2*>(xs + (act_row + 32 * p) * kTcPitch);
        row[act_chunk] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
}

// One 32-value block: warp wm owns 32 output rows (two 16-row tiles), wn owns 32 token rows (four 8-row tiles).
// The block scale was folded into the decoded FP16 weights, so the MMA accumulates directly into the row sums.
__device__ __forceinline__ void mxfp4_tc_step(const __half* __restrict__ ws, const __half* __restrict__ xs,
                                              mma::tile<16, 8, float> (&acc)[2][4], int wm, int wn) {
#pragma unroll
    for (int kk = 0; kk < kQk; kk += 16) {
        mma::tile<16, 8, __half2> a[2];
        mma::tile<8, 8, __half2> b[4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            mma::load_ldmatrix(a[m], reinterpret_cast<const __half2*>(ws + (32 * wm + 16 * m) * kTcPitch + kk),
                               kTcPitch / 2);
#pragma unroll
        for (int n = 0; n < 4; ++n)
            mma::load_ldmatrix(b[n], reinterpret_cast<const __half2*>(xs + (32 * wn + 8 * n) * kTcPitch + kk),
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
              int64_t end, int64_t t0, int o0, float* __restrict__ y, __half (&ws)[kTcStages][kTcRows * kTcPitch],
              __half (&xs)[kTcStages][kTcPairs * kTcPitch]) {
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
    __shared__ __align__(16) __half ws[kTcStages][kTcRows * kTcPitch];
    __shared__ __align__(16) __half xs[kTcStages][kTcPairs * kTcPitch];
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

} // namespace

size_t mxfp4_matmul_ids_workspace_bytes(int64_t n_matrices, int64_t n_rows) {
    if (n_matrices <= 0 || n_rows <= kMxfp4RoutedSmallMaxRows)
        return 0;
    return routed_layout(n_matrices, n_rows).total;
}

void mxfp4_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream) {
    check_mxfp4_rows("matmul", w.n_in, w.row_bytes, 0);
    if (n_tokens <= 0 || w.n_out <= 0)
        return;
    const auto* weights = static_cast<const uint8_t*>(w.data);
    if (n_tokens <= 8) {
        const dim3 grid(unsigned(ceil_div(w.n_out, kSmallTile)));
        switch (n_tokens) {
        case 1:
            k_mxfp4_dense_small<1><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 2:
            k_mxfp4_dense_small<2><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 3:
            k_mxfp4_dense_small<3><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 4:
            k_mxfp4_dense_small<4><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 5:
            k_mxfp4_dense_small<5><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 6:
            k_mxfp4_dense_small<6><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 7:
            k_mxfp4_dense_small<7><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        default:
            k_mxfp4_dense_small<8><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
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

    if (n_rows <= kMxfp4RoutedSmallMaxRows) {
        const dim3 grid(unsigned(ceil_div(bank.n_out, kSmallTile)), unsigned(n_rows));
        const int64_t blocks = ceil_div(bank.n_out, kSmallTile) * n_rows;
        const int64_t split_threshold = int64_t(gpu::current_device_info().sm_count) * 6;
        if (blocks < split_threshold)
            k_mxfp4_routed_small<4><<<grid, 512, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes, bank.n_in,
                                                              bank.n_out, x, ids, n_rows, n_routes, y);
        else
            k_mxfp4_routed_small<1><<<grid, 128, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes, bank.n_in,
                                                              bank.n_out, x, ids, n_rows, n_routes, y);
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
    const int grid_y = int(std::min<int64_t>(std::min<int64_t>(bank.n_matrices, n_rows), 256));
    const dim3 grid(unsigned(row_tiles), unsigned(std::max(grid_y, 1)));
    k_mxfp4_tc<true><<<grid, dim3(32, kTcWarps), 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes, bank.n_in,
                                                              bank.n_out, x, n_routes, 0, y, offsets, entries, used,
                                                              n_used);
    gpu::check_last_error("mxfp4_matmul_ids");
}

} // namespace am::kernels
