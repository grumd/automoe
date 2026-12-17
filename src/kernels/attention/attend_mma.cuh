#pragma once

// The paged attention kernel on tensor cores. Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/fattn-mma-f16.cuh (the Ampere config table,
// flash_attn_ext_f16_iter, flash_attn_ext_f16_process_tile), fattn-common.cuh (flash_attn_load_tile,
// flash_attn_combine_results, FATTN_KQ_MAX_OFFSET, SOFTMAX_FTZ_THRESHOLD, fattn_normalize) and cp-async.cuh. MIT
// license, Copyright (c) 2023-2026 The ggml authors.
//
// Trimmed to NVIDIA Ampere+, F16 K/V, DKQ == DV in {64, 128, 256, 512} and the Turing+ MMA tiles. Changes:
// - K/V rows come from a page table: a KV tile of nbatch_fa (<= 64) cells lies in one page, so its base is one page
//   table read; ggml's 128-cell tiles (ncols 8 at D <= 128) are capped at 64.
// - No mask tensor: the causal/window mask is computed in registers from each token's cell, and rows outside the
//   step's visible range are zero-filled (cp.async src-size 0), so stale or unwritten cells are never read.
// - A Q tile's tokens may belong to several sequences: the block walks each sequence's KV range in turn ("runs").
// - The K split (ggml's stream-K) is a fixed grid dimension: split s of S takes the s-th share of every run's KV
//   tiles and writes unnormalized VKQ plus (max, rowsum); k_attend_combine merges them as flash_attn_combine_results.
// - No sinks, softcap, ALiBi, sparse gather, MLA K/V view or stream-K rotation.
// The seam for quantized KV (Q8_0) is load_tile: it converts a KV tile into the f16 shared-memory tile.

#include "kernels/attention/attention_internal.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"

#include <cfloat>
#include <climits>

namespace am::kernels::attn {

using mma::get_half2;
using mma::get_transposed;
using mma::load_ldmatrix;
using mma::load_ldmatrix_swizzled;
using mma::load_ldmatrix_trans_swizzled;
using mma::mma;
using mma::tile;

constexpr float kKqMaxOffset = 3.0f * 0.6931f; // FATTN_KQ_MAX_OFFSET
constexpr float kSoftmaxFtz = -20.0f;          // SOFTMAX_FTZ_THRESHOLD
constexpr int kTileAlign = 64;                 // KV tiles never cross a 64-cell boundary, so page_tokens % 64 == 0

// ggml_cuda_fattn_mma_get_config_ampere for the head dims here; nbatch_fa capped at kTileAlign.
struct Config {
    int nthreads, occupancy, nbatch_fa, nbatch_K2, nbatch_V2, nbatch_combine, nstages_target;
    bool Q_in_reg;
};

constexpr __host__ __device__ Config config(int D, int ncols) {
    // clang-format off
    if (D ==  64 && ncols ==  8) return {128, 2,  64,  32,  32,  32, 2, true};
    if (D ==  64 && ncols == 16) return {128, 2,  64,  32,  32,  32, 2, true};
    if (D ==  64 && ncols == 32) return {128, 2,  64,  32,  32,  32, 2, true};
    if (D ==  64 && ncols == 64) return {128, 2,  64,  32,  32,  32, 2, true};
    if (D == 128 && ncols ==  8) return {128, 2,  64,  64,  64,  64, 2, true};
    if (D == 128 && ncols == 16) return {128, 2,  64,  64,  64,  64, 2, true};
    if (D == 128 && ncols == 32) return {128, 2,  64,  64,  64,  64, 2, true};
    if (D == 128 && ncols == 64) return {128, 2,  64,  64,  64,  64, 2, true};
    if (D == 256 && ncols ==  8) return {128, 2,  64, 128, 128, 128, 2, true};
    if (D == 256 && ncols == 16) return {256, 1,  64, 128, 128, 128, 2, true};
    if (D == 256 && ncols == 32) return {128, 2,  32, 128, 128, 128, 2, true};
    if (D == 256 && ncols == 64) return {128, 2,  32, 128, 128, 128, 2, true};
    if (D == 512 && ncols ==  8) return {128, 2,  64, 128, 128, 128, 1, false};
    if (D == 512 && ncols == 16) return {256, 1,  64, 128, 128, 128, 1, false};
    if (D == 512 && ncols == 32) return {256, 1,  32, 128, 128, 128, 1, false};
    if (D == 512 && ncols == 64) return {256, 1,  32, 128, 128, 128, 1, false};
    // clang-format on
    return {32, 1, 0, 0, 0, 0, 0, false};
}

// Turing+ tile shapes (mma_tile_sizes): thin 8-column B tiles at 8 columns and for the large heads.
template <int D, int ncols>
struct Tiles {
    using A_KQ = tile<16, 8, __half2>;  // row-major
    using B_KQ = tile<16, 8, __half2>;  // column-major
    using C_KQ = tile<16, 16, float>;   // column-major
    using A_VKQ = tile<16, 8, __half2>; // row-major
    using B_VKQ = tile<16, 8, __half2>; // column-major
    using C_VKQ = tile<16, 8, __half2>; // column-major
};
struct ThinTiles {
    using A_KQ = tile<16, 8, __half2>;  // row-major
    using B_KQ = tile<8, 8, __half2>;   // column-major
    using C_KQ = tile<16, 8, float>;    // row-major
    using A_VKQ = tile<16, 8, __half2>; // row-major
    using B_VKQ = tile<8, 8, __half2>;  // column-major
    using C_VKQ = tile<16, 4, __half2>; // row-major
};
template <int D>
struct Tiles<D, 8> : ThinTiles {};
template <>
struct Tiles<256, 16> : ThinTiles {};
template <>
struct Tiles<512, 16> : ThinTiles {};
template <>
struct Tiles<512, 32> : ThinTiles {};

// Compile-time geometry of one variant, shared by the kernel and its host launcher.
template <int D, int ncols1, int ncols2, KvType type = KvType::F16>
struct Geometry {
    static constexpr int ncols = ncols1 * ncols2;
    static constexpr Config cfg = config(D, ncols);
    static_assert(cfg.nbatch_fa > 0, "no config for this head dim and column count");
    static constexpr int nthreads = cfg.nthreads;
    static constexpr int nwarps = nthreads / WARP_SIZE;
    static constexpr int nbatch_fa = cfg.nbatch_fa;
    static constexpr int nbatch_K2 = cfg.nbatch_K2;
    static constexpr int nbatch_V2 = cfg.nbatch_V2;
    static constexpr int nbatch_combine = cfg.nbatch_combine;
    static constexpr bool Q_in_reg = cfg.Q_in_reg;
    // Q8_0 tiles are dequantized synchronously (no cp.async pipeline), so one stage is enough.
    static constexpr int nstages = type == KvType::F16 && ncols2 >= 2 ? cfg.nstages_target : 0;
    static constexpr int cols_per_warp = Tiles<D, ncols>::B_KQ::I;
    static constexpr int np = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp / ncols;
    static constexpr bool swz = nbatch_K2 % 32 == 0 && nbatch_V2 % 32 == 0;
    static constexpr int stride_tile_Q = D / 2 + 4;
    static constexpr int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    static constexpr int stride_tile_V = swz ? nbatch_V2 : nbatch_V2 + 4;

    static constexpr size_t smem_bytes() {
        const size_t kv1 = size_t(nbatch_fa) * size_t(stride_tile_K > stride_tile_V ? stride_tile_K : stride_tile_V) * 4;
        const size_t kv2 = size_t(nbatch_fa) * size_t(stride_tile_K + stride_tile_V) * 4;
        const size_t kv = nstages <= 1 ? kv1 : kv2;
        const size_t q = size_t(ncols) * size_t(stride_tile_Q) * 4;
        const size_t combine = size_t(nwarps) * size_t(cols_per_warp) * size_t(nbatch_combine + 4) * 4;
        const size_t tiles = Q_in_reg ? (q > kv ? q : kv) : q + kv;
        return combine > tiles ? combine : tiles;
    }

    static_assert(kTileAlign % nbatch_fa == 0, "a KV tile must lie in one 64-cell span");
    static_assert(nwarps * (cols_per_warp / ncols2) % ncols1 == 0, "bad nwarps");
    static_assert(D % 16 == 0, "head dim must be a multiple of 16");
};

// ---------------------------------------------------------------------------------------------------------------------
// cp.async, with hardware zero-fill when the row is outside the visible range (src is then never read).

static __device__ __forceinline__ void cp_async_16_zfill(void* dst, const void* src, bool valid) {
#ifdef CP_ASYNC_AVAILABLE
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::64B [%0], [%1], 16, %2;" : : "r"(d), "l"(src), "r"(src_bytes));
#else
    (void)dst, (void)src, (void)valid;
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void cp_async_wait_all() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_all;");
#else
    NO_DEVICE_CODE;
#endif
}

// flash_attn_load_tile: I rows of D2 half2 (a K or V batch) from rows stride_KV half2 apart into the shared tile,
// decreasing the copy granularity across D for bandwidth. Rows outside [i_lo, i_hi) are zero-filled.
template <int nwarps, int I, int D2, int stride_tile, bool use_cp_async, bool swz>
static __device__ __forceinline__ void load_tile_f16(const __half2* __restrict__ KV, __half2* __restrict__ tile_KV,
                                                     const int64_t stride_KV, const int i_lo, const int i_hi) {
    constexpr int cpy_ne = 4; // half2 per 16 bytes
    constexpr int chunks_per_row = D2 / cpy_ne;
    static_assert(D2 % cpy_ne == 0, "bad D2");

#pragma unroll
    for (int n = 5; n >= 0; --n) {
        const int stride_k = WARP_SIZE >> n;
        const int k0_start = stride_k == WARP_SIZE ? 0 : chunks_per_row - chunks_per_row % (2 * stride_k);
        const int k0_stop = chunks_per_row - chunks_per_row % (1 * stride_k);
        const int stride_i = WARP_SIZE / stride_k;
        if (k0_start == k0_stop)
            continue;

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps * stride_i) {
            const int i = i0 + int(threadIdx.y) * stride_i + (stride_k == WARP_SIZE ? 0 : int(threadIdx.x) / stride_k);
            if (i0 + nwarps * stride_i > I && i >= I)
                break;
            const bool valid = i >= i_lo && i < i_hi;
            const __half2* src_row = KV + int64_t(i) * stride_KV;

#pragma unroll
            for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                const int k = k0 + (stride_k == WARP_SIZE ? int(threadIdx.x) : int(threadIdx.x) % stride_k);
                int off = i * stride_tile + k * cpy_ne;
                if constexpr (swz)
                    off = int(mma::swizzle<stride_tile, __half2>(uint32_t(off), uint32_t(i)));
                if constexpr (use_cp_async) {
                    cp_async_16_zfill(tile_KV + off, valid ? src_row + k * cpy_ne : KV, valid);
                } else {
                    int4 val = make_int4(0, 0, 0, 0);
                    if (valid)
                        val = *reinterpret_cast<const int4*>(src_row + k * cpy_ne);
                    *reinterpret_cast<int4*>(tile_KV + off) = val;
                }
            }
        }
    }
}

// Q8_0: dequantize I tile rows of D2 half2 (2 * D2 values from value offset v0, a multiple of 8) from the cache row
// [int8 qs[D] | half d[D / kKvQ8GroupSize] | pad to 16 bytes] into the f16 shared tile. One 16-byte chunk is 8 q
// values inside one 32-value group, so a chunk needs one scale half. Synchronous (no cp.async): the caller's
// __syncthreads orders the stores before ldmatrix.
template <int nwarps, int I, int D2, int stride_tile, bool swz>
static __device__ __forceinline__ void load_tile_q8_0(const char* __restrict__ KV, __half2* __restrict__ tile_KV,
                                                      const int64_t cell_stride_bytes, const int D, const int v0,
                                                      const int i_lo, const int i_hi) {
    constexpr int cpy_ne = 4; // half2 per 16 bytes (8 q values)
    constexpr int chunks_per_row = D2 / cpy_ne;
    static_assert(D2 % cpy_ne == 0, "bad D2");
#pragma unroll
    for (int n = 5; n >= 0; --n) {
        const int stride_k = WARP_SIZE >> n;
        const int k0_start = stride_k == WARP_SIZE ? 0 : chunks_per_row - chunks_per_row % (2 * stride_k);
        const int k0_stop = chunks_per_row - chunks_per_row % (1 * stride_k);
        const int stride_i = WARP_SIZE / stride_k;
        if (k0_start == k0_stop)
            continue;
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps * stride_i) {
            const int i = i0 + int(threadIdx.y) * stride_i + (stride_k == WARP_SIZE ? 0 : int(threadIdx.x) / stride_k);
            if (i0 + nwarps * stride_i > I && i >= I)
                break;
            const bool valid = i >= i_lo && i < i_hi;
            const char* row = KV + int64_t(i) * cell_stride_bytes;
#pragma unroll
            for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                const int k = k0 + (stride_k == WARP_SIZE ? int(threadIdx.x) : int(threadIdx.x) % stride_k);
                int off = i * stride_tile + k * cpy_ne;
                if constexpr (swz)
                    off = int(mma::swizzle<stride_tile, __half2>(uint32_t(off), uint32_t(i)));
                int4 val = make_int4(0, 0, 0, 0);
                if (valid) {
                    const int col = v0 + k * 8;
                    const int8_t* q = reinterpret_cast<const int8_t*>(row + col);
                    const __half d =
                        *reinterpret_cast<const __half*>(row + D + int64_t(col / kKvQ8GroupSize) * int64_t(sizeof(__half)));
                    const float df = __half2float(d);
                    union {
                        __half2 h[4];
                        int4 v;
                    } u;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        u.h[j] = __floats2half2_rn(float(q[2 * j]) * df, float(q[2 * j + 1]) * df);
                    val = u.v;
                }
                *reinterpret_cast<int4*>(tile_KV + off) = val;
            }
        }
    }
}

// KV loads in the tile's f16 layout: F16 copies (cp.async or direct), Q8_0 dequantizes into the same tile.
// KV points at cell 0's head row; v0 is the value offset within the row (a multiple of 8).
template <KvType type, int nwarps, int I, int D2, int stride_tile, bool use_cp_async, bool swz>
static __device__ __forceinline__ void load_tile(const char* __restrict__ KV, __half2* __restrict__ tile_KV,
                                                 const int64_t cell_stride_bytes, const int D, const int v0,
                                                 const int i_lo, const int i_hi) {
    if constexpr (type == KvType::F16) {
        load_tile_f16<nwarps, I, D2, stride_tile, use_cp_async, swz>(
            reinterpret_cast<const __half2*>(KV) + v0 / 2, tile_KV,
            cell_stride_bytes / int64_t(sizeof(__half2)), i_lo, i_hi);
    } else {
        static_assert(type == KvType::Q8_0, "unsupported KV type");
        static_assert(!use_cp_async, "Q8_0 tiles are loaded synchronously");
        load_tile_q8_0<nwarps, I, D2, stride_tile, swz>(KV, tile_KV, cell_stride_bytes, D, v0, i_lo, i_hi);
    }
}

// Byte offset of the KV tile that starts at cell c0 (a multiple of nbatch_fa) within its sequence's cache.
static __device__ __forceinline__ int64_t tile_offset(const Params& p, const int32_t* __restrict__ pt, int c0) {
    return int64_t(pt[c0 / p.page_tokens]) * p.page_stride_bytes + int64_t(c0 % p.page_tokens) * p.cell_stride_bytes;
}

// The cells a thread's two KQ columns may read in the current run: lo <= c <= hi (empty: lo > hi).
struct ColBounds {
    int lo[2];
    int hi[2];
};

// ---------------------------------------------------------------------------------------------------------------------
// One KV tile (flash_attn_ext_f16_iter): KQ, masked online softmax, VKQ.

template <int D, int ncols1, int ncols2, KvType type, bool last_iter>
static __device__ __forceinline__ void attend_iter(
    const Params& p, const char* __restrict__ K_head, const char* __restrict__ V_head,
    const int32_t* __restrict__ pt, __half2* __restrict__ tile_Q, __half2* __restrict__ tile_K,
    __half2* __restrict__ tile_V, typename Tiles<D, ncols1 * ncols2>::B_KQ* __restrict__ Q_B,
    typename Tiles<D, ncols1 * ncols2>::C_VKQ* __restrict__ VKQ_C, float* __restrict__ KQ_max,
    float* __restrict__ KQ_rowsum, const ColBounds& cb, const int run_lo, const int run_hi, const int kb0,
    const int kb0_next) {
    using G = Geometry<D, ncols1, ncols2, type>;
    using T = Tiles<D, G::ncols>;
    using T_A_KQ = typename T::A_KQ;
    using T_B_KQ = typename T::B_KQ;
    using T_C_KQ = typename T::C_KQ;
    using T_A_VKQ = typename T::A_VKQ;
    using T_B_VKQ = typename T::B_VKQ;
    using T_C_VKQ = typename T::C_VKQ;
    constexpr int cols_per_warp = G::cols_per_warp;
    constexpr int cols_per_thread = 2;
    constexpr int np = G::np;
    constexpr int nwarps = G::nwarps;
    constexpr int nbatch_fa = G::nbatch_fa;
    constexpr int nbatch_K2 = G::nbatch_K2;
    constexpr int nbatch_V2 = G::nbatch_V2;
    constexpr bool Q_in_reg = G::Q_in_reg;
    constexpr int nstages = G::nstages;
    constexpr bool swz = G::swz;
    constexpr int stride_tile_K = G::stride_tile_K;
    constexpr int stride_tile_V = G::stride_tile_V;

    const int k_VKQ_0 = kb0 * nbatch_fa;
    const int i_lo = run_lo - k_VKQ_0; // rows of this tile inside the run's visible range
    const int i_hi = run_hi - k_VKQ_0;
    const int64_t off = tile_offset(p, pt, k_VKQ_0);
    const char* K_tile = K_head + off;
    const char* V_tile = V_head + off;

    T_C_KQ KQ_C[nbatch_fa / (np * 16)];

    if constexpr (nstages > 1) {
        static_assert(nbatch_K2 == D / 2, "batching not implemented for multi stage loading");
        cp_async_wait_all();
        __syncthreads();
        load_tile<type, nwarps, nbatch_fa, nbatch_V2, stride_tile_V, true, swz>(V_tile, tile_V, p.cell_stride_bytes,
                                                                                   D, 0, i_lo, i_hi);
    }

#pragma unroll
    for (int k0_start = (D / 2 - 1) - (D / 2 - 1) % nbatch_K2; k0_start >= 0; k0_start -= nbatch_K2) {
        const int k0_stop = k0_start + nbatch_K2 < D / 2 ? k0_start + nbatch_K2 : D / 2;

        if constexpr (nstages <= 1) {
            constexpr bool use_cp_async = nstages == 1;
            load_tile<type, nwarps, nbatch_fa, nbatch_K2, stride_tile_K, use_cp_async, swz>(
                K_tile, tile_K, p.cell_stride_bytes, D, 2 * k0_start, i_lo, i_hi);
            if constexpr (use_cp_async)
                cp_async_wait_all();
            __syncthreads();
        }

        if constexpr (Q_in_reg) {
#pragma unroll
            for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np * T_A_KQ::I) {
                const int i_KQ_0 = i_KQ_00 + (int(threadIdx.y) % np) * T_A_KQ::I;
#pragma unroll
                for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_tile_K>(K_A, tile_K, i_KQ_0 * stride_tile_K + k_KQ_0 - k0_start);
                    if constexpr (cols_per_warp == 8)
                        mma(KQ_C[i_KQ_00 / (np * T_A_KQ::I)], K_A, Q_B[k_KQ_0 / T_A_KQ::J]);
                    else
                        mma(KQ_C[i_KQ_00 / (np * T_A_KQ::I)], Q_B[k_KQ_0 / T_A_KQ::J], K_A);
                }
            }
        } else {
            constexpr int stride_tile_Q = G::stride_tile_Q;
#pragma unroll
            for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                load_ldmatrix(Q_B[0], tile_Q + (int(threadIdx.y) / np) * (T_B_KQ::I * stride_tile_Q) + k_KQ_0,
                              stride_tile_Q);
#pragma unroll
                for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np * T_A_KQ::I) {
                    const int i_KQ_0 = i_KQ_00 + (int(threadIdx.y) % np) * T_A_KQ::I;
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_tile_K>(K_A, tile_K, i_KQ_0 * stride_tile_K + k_KQ_0 - k0_start);
                    if constexpr (cols_per_warp == 8)
                        mma(KQ_C[i_KQ_00 / (np * T_A_KQ::I)], K_A, Q_B[0]);
                    else
                        mma(KQ_C[i_KQ_00 / (np * T_A_KQ::I)], Q_B[0], K_A);
                }
            }
        }

        if constexpr (nstages <= 1)
            __syncthreads(); // tile_K == tile_V
    }

    float KQ_max_new[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col)
        KQ_max_new[col] = KQ_max[col];
    float KQ_rowsum_add[cols_per_thread] = {0.0f, 0.0f};

    // The mask: a column reads cell c only in [lo, hi]; masked logits are -inf (also over stale K values).
    if constexpr (cols_per_warp == 8) {
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np * T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int c = k_VKQ_0 + k0 + (int(threadIdx.y) % np) * T_C_KQ::I + T_C_KQ::get_i(l);
                const int KQ_idx = l % 2;
                float& x = KQ_C[k0 / (np * T_C_KQ::I)].x[l];
                x = c >= cb.lo[KQ_idx] && c <= cb.hi[KQ_idx] ? x : -INFINITY;
                KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], x + kKqMaxOffset);
            }
        }
        // Values per KQ column are spread across 8 threads.
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 16; offset >= 4; offset >>= 1)
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xffffffffu, KQ_max_new[col], offset));
        }
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np * T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int KQ_idx = l % 2;
                float& x = KQ_C[k0 / (np * T_C_KQ::I)].x[l];
                x = expf(x - KQ_max_new[KQ_idx]);
                KQ_rowsum_add[KQ_idx] += x;
            }
        }
    } else {
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np * T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int c = k_VKQ_0 + k0 + (int(threadIdx.y) % np) * T_C_KQ::J + T_C_KQ::get_j(l);
                const int KQ_idx = (l / 2) % 2;
                float& x = KQ_C[k0 / (np * T_C_KQ::J)].x[l];
                x = c >= cb.lo[KQ_idx] && c <= cb.hi[KQ_idx] ? x : -INFINITY;
                KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], x + kKqMaxOffset);
            }
        }
        // Values per KQ column are spread across 4 threads.
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 2; offset >= 1; offset >>= 1)
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xffffffffu, KQ_max_new[col], offset));
        }
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np * T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int KQ_idx = (l / 2) % 2;
                float& x = KQ_C[k0 / (np * T_C_KQ::J)].x[l];
                x = expf(x - KQ_max_new[KQ_idx]);
                KQ_rowsum_add[KQ_idx] += x;
            }
        }
    }

    {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const float KQ_max_diff = KQ_max[col] - KQ_max_new[col];
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new[col];
            *reinterpret_cast<uint32_t*>(&KQ_max_scale[col]) *= KQ_max_diff >= kSoftmaxFtz;
            // Scale the previous KQ_rowsum for a potential increase in KQ_max.
            KQ_rowsum[col] = KQ_max_scale[col] * KQ_rowsum[col] + KQ_rowsum_add[col];
        }

        if constexpr (cols_per_warp == 8) {
            const __half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < D / T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l)
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const __half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (D / 2) / T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2)
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                }
            }
        }
    }

    // Convert the KQ C tiles into B tiles for VKQ.
    T_B_VKQ B[nbatch_fa / (np * 2 * T_B_VKQ::J)];
    static_assert(nbatch_fa % (np * 2 * T_B_VKQ::J) == 0, "bad loop size");
    if constexpr (cols_per_warp == 8) {
#pragma unroll
        for (int k = 0; k < nbatch_fa / (np * 2 * T_B_VKQ::J); ++k)
            B[k] = get_transposed(get_half2(KQ_C[k]));
    } else {
#pragma unroll
        for (int k = 0; k < nbatch_fa / (np * 2 * T_B_VKQ::J); ++k)
            B[k] = get_half2(KQ_C[k]);
    }

    if constexpr (nstages > 1) {
        // Preload the K tile of the next iteration.
        cp_async_wait_all();
        __syncthreads();
        if constexpr (!last_iter) {
            const int c_next = kb0_next * nbatch_fa;
            const char* K_next = K_head + tile_offset(p, pt, c_next);
            load_tile<type, nwarps, nbatch_fa, nbatch_K2, stride_tile_K, true, swz>(
                K_next, tile_K, p.cell_stride_bytes, D, 0, run_lo - c_next, run_hi - c_next);
        }
    }

    // VKQ: logical rather than physical elements for i0, V is transposed on load.
#pragma unroll
    for (int i0_start = 0; i0_start < D; i0_start += 2 * nbatch_V2) {
        static_assert(D % (2 * nbatch_V2) == 0, "bad loop size");
        const int i0_stop = i0_start + 2 * nbatch_V2;

        if constexpr (nstages <= 1) {
            constexpr bool use_cp_async = nstages == 1;
            load_tile<type, nwarps, nbatch_fa, nbatch_V2, stride_tile_V, use_cp_async, swz>(
                V_tile, tile_V, p.cell_stride_bytes, D, i0_start, i_lo, i_hi);
            if constexpr (use_cp_async)
                cp_async_wait_all();
            __syncthreads();
        }

#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += T_A_VKQ::I) {
            static_assert((nbatch_fa / 2) % (np * T_A_VKQ::J) == 0, "bad loop size");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa / 2; k00 += np * T_A_VKQ::J) {
                const int k0 = k00 + (int(threadIdx.y) % np) * T_A_VKQ::J;
                T_A_VKQ A; // transposed in SRAM but not in registers
                load_ldmatrix_trans_swizzled<stride_tile_V>(A, tile_V, 2 * k0 * stride_tile_V + (i_VKQ_0 - i0_start) / 2);
                if constexpr (T_B_KQ::I == 8)
                    mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], A, B[k00 / (np * T_A_VKQ::J)]);
                else
                    mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], B[k00 / (np * T_A_VKQ::J)], A);
            }
        }

        if constexpr (nstages <= 1)
            __syncthreads(); // tile_K == tile_V
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The kernel (flash_attn_ext_f16 + flash_attn_ext_f16_process_tile).
// grid: x = Q tiles of ncols1 tokens, y = K splits, z = KV head x groups of ncols2 Q heads. block: (32, nwarps).

template <int D, int ncols1, int ncols2, KvType type = KvType::F16>
__global__ void __launch_bounds__(Geometry<D, ncols1, ncols2, type>::nthreads,
                                  Geometry<D, ncols1, ncols2, type>::cfg.occupancy)
    k_attend(const Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
    using G = Geometry<D, ncols1, ncols2, type>;
    using T = Tiles<D, G::ncols>;
    using T_B_KQ = typename T::B_KQ;
    using T_C_VKQ = typename T::C_VKQ;
    constexpr int ncols = G::ncols;
    constexpr int cols_per_warp = G::cols_per_warp;
    constexpr int cols_per_thread = 2;
    constexpr int np = G::np;
    constexpr int nwarps = G::nwarps;
    constexpr int nbatch_fa = G::nbatch_fa;
    constexpr int nbatch_combine = G::nbatch_combine;
    constexpr bool Q_in_reg = G::Q_in_reg;
    constexpr int nstages = G::nstages;
    constexpr int stride_tile_Q = G::stride_tile_Q;
    constexpr int stride_tile_K = G::stride_tile_K;

    static_assert(cols_per_warp <= ncols, "a warp's columns must fit the tile");

    const int jt = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int iter_z_gqa = (p.gqa + ncols2 - 1) / ncols2;
    const int kvh = int(blockIdx.z) / iter_z_gqa;
    const int zt_gqa = int(blockIdx.z) % iter_z_gqa;
    const int zt_Q = kvh * p.gqa + zt_gqa * ncols2; // first Q head of the tile
    const int t0 = jt * ncols1;

    extern __shared__ __half2 tile_Q[];
    __half2* tile_K = Q_in_reg ? tile_Q : tile_Q + ncols * stride_tile_Q;
    __half2* tile_V = nstages > 1 ? tile_K + nbatch_fa * stride_tile_K : tile_K;

    T_B_KQ Q_B[(Q_in_reg ? D / (2 * T_B_KQ::J) : 1)];
    T_C_VKQ VKQ_C[cols_per_warp == 8 ? D / T_C_VKQ::I : D / (2 * T_C_VKQ::J)];

    float KQ_rowsum[cols_per_thread] = {0.0f, 0.0f};
    float KQ_max[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col)
        KQ_max[col] = -FLT_MAX / 2.0f;

    // Q into tile_Q, scaled in f16 as ggml; columns of absent tokens/heads are zero.
    const float2* Q_f2 = reinterpret_cast<const float2*>(p.q);
    const int64_t q_stride2 = p.q_token_stride / 2;
    const __half2 scale_h2 = make_half2(p.scale, p.scale);
#pragma unroll
    for (int stride_k : {WARP_SIZE, WARP_SIZE / 2, WARP_SIZE / 4, WARP_SIZE / 8}) {
        const int k0_start = stride_k == WARP_SIZE ? 0 : D / 2 - (D / 2) % (2 * stride_k);
        const int k0_stop = D / 2 - (D / 2) % (1 * stride_k);
        const int stride_jc = WARP_SIZE / stride_k;
        if (k0_start == k0_stop)
            continue;
#pragma unroll
        for (int jc0 = 0; jc0 < ncols; jc0 += nwarps * stride_jc) {
            const int jc = jc0 + int(threadIdx.y) * stride_jc + (stride_k == WARP_SIZE ? 0 : int(threadIdx.x) / stride_k);
            if (jc0 + nwarps * stride_jc > ncols && jc >= ncols)
                break;
            const int j = jc / ncols2;
            const int c = jc % ncols2;
            const int t = t0 + j;
            const bool valid = t < p.n_tokens && zt_gqa * ncols2 + c < p.gqa && p.cells[t] >= 0;
#pragma unroll
            for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                const int k = k0 + (stride_k == WARP_SIZE ? int(threadIdx.x) : int(threadIdx.x) % stride_k);
                if (valid) {
                    const float2 tmp = Q_f2[int64_t(t) * q_stride2 + int64_t(zt_Q + c) * (D / 2) + k];
                    tile_Q[jc * stride_tile_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
                } else {
                    tile_Q[jc * stride_tile_Q + k] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }
    __syncthreads();

    if constexpr (Q_in_reg) {
        const int j0 = (int(threadIdx.y) / np) * cols_per_warp;
#pragma unroll
        for (int k0 = 0; k0 < D / 2; k0 += T_B_KQ::J)
            load_ldmatrix(Q_B[k0 / T_B_KQ::J], tile_Q + j0 * stride_tile_Q + k0, stride_tile_Q);
    }
    __syncthreads();

    // The thread's two KQ columns -> their tokens' cells and sequences.
    int col_cell[cols_per_thread];
    int col_seq[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        const int jc = (int(threadIdx.y) / np) * cols_per_warp +
                       (cols_per_warp == 8 ? (int(threadIdx.x) % 4) * 2 + col : col * 8 + int(threadIdx.x) / 4);
        const int t = t0 + jc / ncols2;
        col_cell[col] = t < p.n_tokens ? p.cells[t] : -1;
        col_seq[col] = col_cell[col] >= 0 && p.seq_ids != nullptr ? p.seq_ids[t] : 0;
    }

    // Each lane caches up to two of the tile's tokens for the run scan.
    constexpr int kScan = (ncols1 + WARP_SIZE - 1) / WARP_SIZE;
    int scan_cell[kScan];
    int scan_seq[kScan];
#pragma unroll
    for (int s = 0; s < kScan; ++s) {
        const int j = int(threadIdx.x) + s * WARP_SIZE;
        const int t = t0 + j;
        scan_cell[s] = j < ncols1 && t < p.n_tokens ? p.cells[t] : -1;
        scan_seq[s] = scan_cell[s] >= 0 && p.seq_ids != nullptr ? p.seq_ids[t] : 0;
    }

    const char* K_head = p.k + int64_t(kvh) * p.head_stride_bytes;
    const char* V_head = p.v + int64_t(kvh) * p.head_stride_bytes;

    // Runs: the tile's sequences in increasing id order, each over the union of its tokens' visible cells.
    int seq_prev = -1;
    while (true) {
        int seq_cur = INT_MAX;
#pragma unroll
        for (int s = 0; s < kScan; ++s) {
            if (scan_cell[s] >= 0 && scan_seq[s] > seq_prev)
                seq_cur = min(seq_cur, scan_seq[s]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            seq_cur = min(seq_cur, __shfl_xor_sync(0xffffffffu, seq_cur, offset));
        if (seq_cur == INT_MAX)
            break;
        seq_prev = seq_cur;

        int run_lo = INT_MAX;
        int run_hi = 0; // exclusive
#pragma unroll
        for (int s = 0; s < kScan; ++s) {
            if (scan_cell[s] >= 0 && scan_seq[s] == seq_cur) {
                run_lo = min(run_lo, p.window > 0 ? max(0, scan_cell[s] - p.window + 1) : 0);
                run_hi = max(run_hi, scan_cell[s] + 1);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            run_lo = min(run_lo, __shfl_xor_sync(0xffffffffu, run_lo, offset));
            run_hi = max(run_hi, __shfl_xor_sync(0xffffffffu, run_hi, offset));
        }

        ColBounds cb;
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const bool in_run = col_cell[col] >= 0 && col_seq[col] == seq_cur;
            cb.lo[col] = in_run ? (p.window > 0 ? max(0, col_cell[col] - p.window + 1) : 0) : INT_MAX;
            cb.hi[col] = in_run ? col_cell[col] : -1;
        }

        // This split's share of the run's KV tiles.
        const int kb_lo = run_lo / nbatch_fa;
        const int kb_hi = (run_hi + nbatch_fa - 1) / nbatch_fa;
        const int n_kb = kb_hi - kb_lo;
        const int kb_start = kb_lo + int(int64_t(n_kb) * split / p.splits);
        const int kb_stop = kb_lo + int(int64_t(n_kb) * (split + 1) / p.splits);
        if (kb_start >= kb_stop)
            continue;

        const int32_t* pt = p.page_table + int64_t(seq_cur) * p.page_table_stride;

        if constexpr (nstages > 1) {
            // Preload K for the first iteration.
            const int c0 = kb_start * nbatch_fa;
            const char* K0 = K_head + tile_offset(p, pt, c0);
            load_tile<type, nwarps, nbatch_fa, G::nbatch_K2, stride_tile_K, true, G::swz>(
                K0, tile_K, p.cell_stride_bytes, D, 0, run_lo - c0, run_hi - c0);
        }
        for (int kb0 = kb_start; kb0 < kb_stop - 1; ++kb0)
            attend_iter<D, ncols1, ncols2, type, false>(p, K_head, V_head, pt, tile_Q, tile_K, tile_V, Q_B, VKQ_C,
                                                        KQ_max, KQ_rowsum, cb, run_lo, run_hi, kb0, kb0 + 1);
        attend_iter<D, ncols1, ncols2, type, true>(p, K_head, V_head, pt, tile_Q, tile_K, tile_V, Q_B, VKQ_C, KQ_max,
                                                  KQ_rowsum, cb, run_lo, run_hi, kb_stop - 1, kb_stop - 1);
    }

    // With multi-stage loading there is no __syncthreads at the end of an iteration.
    if constexpr (nstages > 1 && nwarps * cols_per_warp > nbatch_fa)
        __syncthreads();

    // Sum up partial KQ rowsums.
    {
        constexpr int offset_first = cols_per_warp == 8 ? 16 : 2;
        constexpr int offset_last = cols_per_warp == 8 ? 4 : 1;
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1)
                KQ_rowsum[col] += __shfl_xor_sync(0xffffffffu, KQ_rowsum[col], offset);
        }
    }

    const bool split_out = p.splits > 1;
    // (max, rowsum) of tile column jc for split outputs.
    const auto write_meta = [&](int jc, float2 v) {
        const int j = jc / ncols2;
        const int c = jc % ncols2;
        const int t = t0 + j;
        if (t < p.n_tokens && zt_gqa * ncols2 + c < p.gqa)
            p.meta[(int64_t(t) * p.n_q_heads + zt_Q + c) * p.splits + split] = v;
    };

    // Combine VKQ accumulators of the np warps of a column; with np == 1 still stage them in shared memory, small
    // writes there and large writes to VRAM are faster.
    constexpr int tile_stride = nbatch_combine + 4;
    static_assert((D / 2) % nbatch_combine == 0, "bad nbatch_combine");

    if constexpr (cols_per_warp == 8) {
        const int jc_cwmo = (int(threadIdx.x) % (2 * T_C_VKQ::J)) / T_C_VKQ::J;
        const int jc_cwm = int(threadIdx.y) * (2 * T_C_VKQ::J) + 2 * T_C_VKQ::get_j(-1) + jc_cwmo;
        const float2 KQ_cmr = make_float2(KQ_max[jc_cwmo], KQ_rowsum[jc_cwmo]);
        __syncthreads(); // swizzled K/V tiles alias the meta padding
        if (int(threadIdx.x) < 2 * T_C_VKQ::J)
            reinterpret_cast<float2*>(tile_Q)[jc_cwm * (tile_stride / 2) + nbatch_combine / 2] = KQ_cmr;
        __syncthreads();
        if (np == 1 && split_out && int(threadIdx.x) < T_B_KQ::I)
            write_meta(jc_cwm, KQ_cmr);
    } else {
        const int jc_cwm = int(threadIdx.y) * cols_per_warp + T_C_VKQ::get_i(int(threadIdx.x) % 4);
        const float2 KQ_cmr =
            make_float2(KQ_max[int(threadIdx.x) % cols_per_thread], KQ_rowsum[int(threadIdx.x) % cols_per_thread]);
        const bool thread_should_write = int(threadIdx.x) % 4 < cols_per_thread;
        __syncthreads();
        if (thread_should_write)
            reinterpret_cast<float2*>(tile_Q)[jc_cwm * (tile_stride / 2) + nbatch_combine / 2] = KQ_cmr;
        __syncthreads();
        if (np == 1 && split_out && thread_should_write)
            write_meta(jc_cwm, KQ_cmr);
    }

    if constexpr (np > 1) {
        constexpr int nmeta = np * cols_per_warp >= WARP_SIZE ? np * cols_per_warp / WARP_SIZE : 1;
        float KQ_cmn = 0.0f;
        float KQ_cms[nmeta];
        float KQ_crs = 0.0f;
        const int jc_meta = int(threadIdx.y) * cols_per_warp +
                            (np * cols_per_warp < WARP_SIZE ? int(threadIdx.x) % (np * cols_per_warp) : int(threadIdx.x));
        float2* const meta_ptr = reinterpret_cast<float2*>(tile_Q) + jc_meta * (tile_stride / 2) + nbatch_combine / 2;

        if (int(threadIdx.y) % np == 0) {
            float2 meta[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta)
                meta[imeta] = meta_ptr[imeta * WARP_SIZE * tile_stride / 2];
            KQ_cmn = meta[0].x; // max over the parallel warps
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta)
                KQ_cmn = fmaxf(KQ_cmn, meta[imeta].x);
#pragma unroll
            for (int offset = np * cols_per_warp / 2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < WARP_SIZE)
                    KQ_cmn = fmaxf(KQ_cmn, __shfl_xor_sync(0xffffffffu, KQ_cmn, offset));
            }
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta)
                KQ_cms[imeta] = expf(meta[imeta].x - KQ_cmn);
            KQ_crs = KQ_cms[0] * meta[0].y; // scaled rowsum over the parallel warps
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta)
                KQ_crs += KQ_cms[imeta] * meta[imeta].y;
#pragma unroll
            for (int offset = np * cols_per_warp / 2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < WARP_SIZE)
                    KQ_crs += __shfl_xor_sync(0xffffffffu, KQ_crs, offset);
            }
        }

        __syncthreads();

        if (int(threadIdx.y) % np == 0) {
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                if (np * cols_per_warp >= WARP_SIZE || int(threadIdx.x) < np * cols_per_warp)
                    meta_ptr[imeta * WARP_SIZE * tile_stride / 2] = make_float2(KQ_cms[imeta], KQ_crs);
            }
            if (split_out && (cols_per_warp == WARP_SIZE || int(threadIdx.x) < cols_per_warp))
                write_meta((int(threadIdx.y) / np) * cols_per_warp + int(threadIdx.x), make_float2(KQ_cmn, KQ_crs));
        }
    }

    float2* const out_f2 = reinterpret_cast<float2*>(p.out);
    float2* const part_f2 = reinterpret_cast<float2*>(p.part);
#pragma unroll
    for (int k00 = 0; k00 < D / 2; k00 += nbatch_combine) {
        if constexpr (cols_per_warp == 8) {
            const int jc_cwd = int(threadIdx.y) * T_B_KQ::I + T_B_KQ::get_i(-1);
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
                const T_B_KQ B = get_transposed(VKQ_C[(k00 + k1) / T_B_KQ::J]); // C -> B is column-major
#pragma unroll
                for (int l = 0; l < T_B_KQ::ne; ++l)
                    tile_Q[jc_cwd * tile_stride + k1 + T_B_KQ::get_j(l)] = B.x[l];
            }
        } else {
            const int j0 = int(threadIdx.y) * cols_per_warp;
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l)
                    tile_Q[(j0 + T_C_VKQ::get_i(l)) * tile_stride + k1 + T_C_VKQ::get_j(l)] =
                        VKQ_C[(k00 + k1) / T_C_VKQ::J].x[l];
            }
        }

        __syncthreads();

        if (np == 1 || int(threadIdx.y) % np == 0) {
#pragma unroll
            for (int stride_k : {WARP_SIZE, WARP_SIZE / 2, WARP_SIZE / 4, WARP_SIZE / 8}) {
                const int k0_start = stride_k == WARP_SIZE ? 0 : nbatch_combine - nbatch_combine % (2 * stride_k);
                const int k0_stop = nbatch_combine - nbatch_combine % (1 * stride_k);
                const int stride_jc = WARP_SIZE / stride_k;
                if (k0_start == k0_stop)
                    continue;
#pragma unroll
                for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += (nwarps / np) * stride_jc) {
                    const int jc_dst = jc0_dst + (int(threadIdx.y) / np) * stride_jc +
                                       (stride_k == WARP_SIZE ? 0 : int(threadIdx.x) / stride_k);
                    if (jc0_dst + (nwarps / np) * stride_jc > ncols && jc_dst >= ncols)
                        break;
                    const int jc_tile_K = (jc_dst / cols_per_warp) * (np * cols_per_warp) + jc_dst % cols_per_warp;
                    const int j_dst = jc_dst / ncols2;
                    const int c_dst = jc_dst % ncols2;
                    const int t = t0 + j_dst;
                    if (t >= p.n_tokens || zt_gqa * ncols2 + c_dst >= p.gqa)
                        continue;
                    const float* meta_j = reinterpret_cast<const float*>(tile_Q) + jc_tile_K * tile_stride + nbatch_combine;
                    const float KQ_rowsum_j = meta_j[1];
                    if (split_out && KQ_rowsum_j == 0.0f)
                        continue; // nothing seen: the combine skips this split, its part is never read
                    const int64_t row = int64_t(t) * p.n_q_heads + zt_Q + c_dst;
#pragma unroll
                    for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                        const int k = k0 + (stride_k == WARP_SIZE ? int(threadIdx.x) : int(threadIdx.x) % stride_k);
                        float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                        for (int ip = 0; ip < np; ++ip) {
                            const float KQ_crs = np == 1 ? 1.0f : meta_j[ip * cols_per_warp * tile_stride + 0];
                            const float2 add = __half22float2(tile_Q[(jc_tile_K + ip * cols_per_warp) * tile_stride + k]);
                            dstk_val.x += add.x * KQ_crs;
                            dstk_val.y += add.y * KQ_crs;
                        }
                        if (split_out) {
                            part_f2[(row * p.splits + split) * (D / 2) + k00 + k] = dstk_val;
                        } else {
                            dstk_val.x = dstk_val.x == 0.0f && KQ_rowsum_j == 0.0f ? 0.0f : dstk_val.x / KQ_rowsum_j;
                            dstk_val.y = dstk_val.y == 0.0f && KQ_rowsum_j == 0.0f ? 0.0f : dstk_val.y / KQ_rowsum_j;
                            out_f2[row * (D / 2) + k00 + k] = dstk_val;
                        }
                    }
                }
            }
        }
        if (np > 1 || nbatch_combine != D / 2)
            __syncthreads();
    }
#else
    (void)p;
    NO_DEVICE_CODE;
#endif
}

// flash_attn_combine_results over [rows][splits][D] parts: splits that saw nothing (rowsum 0) are skipped.
template <int D>
__global__ void __launch_bounds__(D, 1) k_attend_combine(const float* __restrict__ part, const float2* __restrict__ meta,
                                                         float* __restrict__ out, int splits) {
    const int64_t row = int64_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    part += row * splits * D;
    meta += row * splits;
    out += row * D;

    extern __shared__ float2 meta_s[];
    for (int i = tid; i < splits; i += D)
        meta_s[i] = meta[i];
    __syncthreads();

    float kqmax = meta_s[0].x;
    for (int l = 1; l < splits; ++l)
        kqmax = fmaxf(kqmax, meta_s[l].x);

    float num = 0.0f;
    float den = 0.0f;
    for (int l = 0; l < splits; ++l) {
        if (meta_s[l].y == 0.0f)
            continue;
        const float s = expf(meta_s[l].x - kqmax);
        num += s * part[l * D + tid];
        den += s * meta_s[l].y;
    }
    out[tid] = num == 0.0f && den == 0.0f ? 0.0f : num / den;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side of one variant.

template <int D, int ncols1, int ncols2, KvType type>
void launch_variant(dim3 grid, const Params& p, cudaStream_t stream) {
    using G = Geometry<D, ncols1, ncols2, type>;
    k_attend<D, ncols1, ncols2, type><<<grid, dim3(WARP_SIZE, G::nwarps), G::smem_bytes(), stream>>>(p);
}

template <int D, int ncols1, int ncols2, KvType type>
Variant variant() {
    using G = Geometry<D, ncols1, ncols2, type>;
    return {D,
            ncols1,
            ncols2,
            type,
            reinterpret_cast<const void*>(&k_attend<D, ncols1, ncols2, type>),
            G::nthreads,
            G::smem_bytes(),
            G::nbatch_fa,
            &launch_variant<D, ncols1, ncols2, type>};
}

} // namespace am::kernels::attn
