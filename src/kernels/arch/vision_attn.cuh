#pragma once

// The vision tower's dense attention on tensor cores, templated by head size (72 for Qwen3-VL, 128 for Pixtral).
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/fattn-mma-f16.cuh (flash_attn_ext_f16 and
// flash_attn_ext_f16_iter), fattn-common.cuh (flash_attn_load_tile, FATTN_KQ_MAX_OFFSET, SOFTMAX_FTZ_THRESHOLD,
// fattn_normalize) and mma.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.
//
// Trimmed to the one shape family the towers run: DKQ = DV = HeadDim, F16 K/V, no mask, one image per call and no
// GQA, sinks, softcap, ALiBi, paged KV or K-split fix-up. It is ggml_cuda_fattn_mma_get_config_ampere(head_dim,
// head_dim, 64): 64 queries per block, 4 warps, a 64-key tile per softmax rescaling, Q kept in registers and a half2
// VKQ accumulator rescaled in f16 per K tile, exactly the reference path (ncols2 == 1 also puts the reference on its
// synchronous loads, no cp.async pipeline). A block walks the whole K range of its head, so no host sync, no workspace
// and no [T, T] matrix: the launch is CUDA-graph capturable. It needs Ampere's m16n8k16 f16 MMA and f16 accumulate.

#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"

#include <cfloat>

namespace am::kernels {

// Qwen3-VL's head size (padded to the MMA's 80); Pixtral instantiates the same kernel with 128.
constexpr int kAttentionTcHeadDim = 72;

namespace attn_tc {

using mma::load_ldmatrix;
using mma::load_ldmatrix_trans;
using mma::mma;
using mma::tile;

constexpr int kQueries = 64; // ncols1, queries per block
constexpr int kKeys = 64;    // nbatch_fa, keys per softmax rescaling
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * WARP_SIZE;
constexpr int kQueriesPerWarp = 16;                   // cols_per_warp
constexpr int kQueriesPerThread = 2;                  // cols_per_thread (the KQ C tile is 16x16)
constexpr float kKqMaxOffset = 3.0f * 0.6931f;        // FATTN_KQ_MAX_OFFSET
constexpr float kSoftmaxFtz = -20.0f;                 // SOFTMAX_FTZ_THRESHOLD
constexpr float kNegMax = -FLT_MAX / 2.0f;

// Per-head-size tile geometry. HeadDim must be a multiple of 8 so a row is a whole number of 16-byte chunks, and the
// staged K/V row is padded to the MMA's 8-half2 K tile plus the extra half2 that hold the per-query softmax metadata.
template <int HeadDim>
struct Geometry {
    static_assert(HeadDim > 0 && HeadDim % 8 == 0, "vision attention needs a head size multiple of 8");
    static constexpr int kHeadDim = HeadDim;
    static constexpr int kHalf2PerRow = HeadDim / 2;
    static constexpr int kChunksPerRow = kHalf2PerRow / 4; // 16-byte chunks: two 8-byte loads each
    static constexpr int kPaddedHalf2 = (kHalf2PerRow + 7) / 8 * 8;
    static constexpr int kTileStride = kPaddedHalf2 + 4;
    static constexpr int kSmemBytes = kQueries * kTileStride * int(sizeof(half2));
    static_assert(kHalf2PerRow % 4 == 0, "the 16-byte chunking needs a whole number of half2");
    static_assert(kPaddedHalf2 % 8 == 0, "the MMA K tile is 8 half2");
};

// The reference's Q staging: one half2 per lane for D 0..31, four lanes for D 32..39, with the columns past the real
// kHalf2PerRow zeroed and the pad Q columns zero. Q is scaled here, in f16, as the reference's tile_Q.
template <int HeadDim>
static __device__ __forceinline__ void load_q(const half2* __restrict__ q, int64_t q_stride, int q0, int n_tokens,
                                              half2 scale, half2* __restrict__ smem) {
    using G = Geometry<HeadDim>;
    constexpr int kPaddedHalf2 = G::kPaddedHalf2;
    constexpr int kTileStride = G::kTileStride;
#pragma unroll
    for (int stride_k : {WARP_SIZE, WARP_SIZE / 2, WARP_SIZE / 4, WARP_SIZE / 8}) {
        const int k0_start = stride_k == WARP_SIZE ? 0 : kPaddedHalf2 - kPaddedHalf2 % (2 * stride_k);
        const int k0_stop = kPaddedHalf2 - kPaddedHalf2 % stride_k;
        const int stride_jc = WARP_SIZE / stride_k;
        if (k0_start == k0_stop)
            continue;
#pragma unroll
        for (int jc0 = 0; jc0 < kQueries; jc0 += kWarps * stride_jc) {
            const int jc =
                jc0 + int(threadIdx.y) * stride_jc + (stride_k == WARP_SIZE ? 0 : int(threadIdx.x) / stride_k);
            if (jc0 + kWarps * stride_jc > kQueries && jc >= kQueries)
                break;
            const bool valid = jc < kQueries && q0 + jc < n_tokens;
#pragma unroll
            for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                const int kk = k0 + (stride_k == WARP_SIZE ? int(threadIdx.x) : int(threadIdx.x) % stride_k);
                // Columns past the real width are the MMA's pad (a zero Q there contributes nothing); invalid queries
                // read as zero.
                smem[jc * kTileStride + kk] =
                    valid && kk < G::kHalf2PerRow ? scale * q[int64_t(q0 + jc) * q_stride + kk]
                                                  : make_half2(0.0f, 0.0f);
            }
        }
    }
}

// Stages one K or V tile: the first kHalf2PerRow half2 of each of the valid keys and zeros for the rows past the
// last key (the last K tile is partial). The global copy is two 8-byte loads per 16-byte chunk, so it never assumes
// more than the layout guarantees: the per-head offset is head * HeadDim * 2 bytes, which is only 8-byte aligned
// for a head size whose half2 count is odd. The shared store is 16 bytes because kTileStride is a whole number of
// them. The pad columns stay as load_q left them.
template <int HeadDim>
static __device__ __forceinline__ void load_kv(const half2* __restrict__ kv, int64_t kv_stride, int key0,
                                               int valid_keys, half2* __restrict__ smem) {
    using G = Geometry<HeadDim>;
#pragma unroll
    for (int i = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x); i < kKeys * G::kChunksPerRow; i += kThreads) {
        const int key = i / G::kChunksPerRow;
        const int chunk = i - key * G::kChunksPerRow;
        const uint2* src = reinterpret_cast<const uint2*>(kv + int64_t(key0 + key) * kv_stride + chunk * 4);
        uint4* dst = reinterpret_cast<uint4*>(smem + key * G::kTileStride + chunk * 4);
        *dst = key < valid_keys ? make_uint4(src[0].x, src[0].y, src[1].x, src[1].y) : make_uint4(0, 0, 0, 0);
    }
}

// out[t, h, :] = softmax_j(q[t, h, :] . k[j, h, :] * scale) v[j, h, :], full and non-causal, for q/k/v/out laid out
// [T, n_heads, HeadDim]. One block per 64 queries of one head; grid (ceil(T / 64), n_heads), block (32, 4). q/k/v
// are F16, out F32.
template <int HeadDim>
__global__ __launch_bounds__(kThreads, 2) void k_attention(const __half* __restrict__ q, const __half* __restrict__ k,
                                                           const __half* __restrict__ v, float* __restrict__ out,
                                                           int64_t n_tokens, int n_heads, float scale) {
    using G = Geometry<HeadDim>;
    constexpr int kHalf2PerRow = G::kHalf2PerRow;
    constexpr int kPaddedHalf2 = G::kPaddedHalf2;
    constexpr int kTileStride = G::kTileStride;

    extern __shared__ half2 smem[]; // Q, then K/V, then the VKQ combine buffer

    const int lane = int(threadIdx.x), warp = int(threadIdx.y);
    const int64_t q0 = int64_t(blockIdx.x) * kQueries;
    const int head = int(blockIdx.y);
    const int64_t stride = int64_t(n_heads) * kHalf2PerRow;
    const int64_t head_offset = int64_t(head) * kHalf2PerRow;

    const half2* const q_head = reinterpret_cast<const half2*>(q) + head_offset;
    const half2* const k_head = reinterpret_cast<const half2*>(k) + head_offset;
    const half2* const v_head = reinterpret_cast<const half2*>(v) + head_offset;

    load_q<HeadDim>(q_head, stride, int(q0), int(n_tokens), make_half2(scale, scale), smem);

    using T_A_KQ = tile<16, 8, half2>;  // row-major K x 16 D
    using T_B_KQ = tile<16, 8, half2>;  // column-major: this warp's 16 queries x 16 D
    using T_C_KQ = tile<16, 16, float>; // column-major: 16 queries x 16 keys
    using T_A_VKQ = tile<16, 8, half2>; // V transposed on load: 16 D x 16 keys
    using T_B_VKQ = tile<16, 8, half2>; // P: 16 keys x 16 queries
    using T_C_VKQ = tile<16, 8, half2>; // 16 D x 16 queries, f16-accumulated

    T_B_KQ Q_B[kPaddedHalf2 / T_B_KQ::J]; // tiles of 8 half2 cover the padded width
    __syncthreads();
    const int j0 = warp * kQueriesPerWarp;
#pragma unroll
    for (int k0 = 0; k0 < kPaddedHalf2; k0 += T_B_KQ::J)
        load_ldmatrix(Q_B[k0 / T_B_KQ::J], smem + j0 * kTileStride + k0, kTileStride);

    // The K/V tile aliases the Q tile from here on (the queries are in Q_B). Zero the pad columns once: the tile loads
    // only write the real half2 of a row, and the VKQ mma reads all padded columns. A head size with no pad columns
    // (Pixtral's 128) leaves the trailing 16 bytes untouched until the softmax metadata is stored there.
    __syncthreads();
    if constexpr (kPaddedHalf2 > kHalf2PerRow) {
        for (int key = lane + warp * WARP_SIZE; key < kKeys; key += kThreads)
            *reinterpret_cast<uint4*>(smem + key * kTileStride + kHalf2PerRow) = make_uint4(0, 0, 0, 0);
    }

    T_C_VKQ VKQ_C[kPaddedHalf2 / T_C_VKQ::J];
    float KQ_rowsum[kQueriesPerThread] = {0.0f, 0.0f};
    float KQ_max[kQueriesPerThread] = {kNegMax, kNegMax};

#pragma unroll 1
    for (int key0 = 0; key0 < n_tokens; key0 += kKeys) {
        const int valid_keys = int(n_tokens - key0 < kKeys ? n_tokens - key0 : kKeys);

        load_kv<HeadDim>(k_head, stride, key0, valid_keys, smem);
        __syncthreads();

        // KQ tile: 64 keys x this warp's 16 queries, in fp32.
        T_C_KQ KQ_C[kKeys / T_C_KQ::I];
#pragma unroll
        for (int i0 = 0; i0 < kKeys; i0 += T_A_KQ::I) {
#pragma unroll
            for (int k0 = 0; k0 < kPaddedHalf2; k0 += T_A_KQ::J) {
                T_A_KQ K_A;
                load_ldmatrix(K_A, smem + i0 * kTileStride + k0, kTileStride);
                mma(KQ_C[i0 / T_A_KQ::I], Q_B[k0 / T_A_KQ::J], K_A);
            }
        }
        __syncthreads(); // the K tile is about to become the V tile

        // Softmax of the tile against the running max. The divisor is folded into KQ_rowsum and applied at the end.
        float KQ_max_new[kQueriesPerThread] = {KQ_max[0], KQ_max[1]};
        float KQ_rowsum_add[kQueriesPerThread] = {0.0f, 0.0f};
#pragma unroll
        for (int k0 = 0; k0 < kKeys; k0 += T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (k0 + T_C_KQ::get_j(l) < valid_keys) {
                    const int col = (l / 2) % 2;
                    KQ_max_new[col] = fmaxf(KQ_max_new[col], KQ_C[k0 / T_C_KQ::I].x[l] + kKqMaxOffset);
                }
            }
        }
#pragma unroll
        for (int col = 0; col < kQueriesPerThread; ++col) {
#pragma unroll
            for (int offset = 2; offset >= 1; offset >>= 1)
                KQ_max_new[col] = fmaxf(KQ_max_new[col], ggml_cuda_shfl_xor(KQ_max_new[col], offset));
        }
#pragma unroll
        for (int k0 = 0; k0 < kKeys; k0 += T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int col = (l / 2) % 2;
                if (k0 + T_C_KQ::get_j(l) < valid_keys) {
                    KQ_C[k0 / T_C_KQ::I].x[l] = expf(KQ_C[k0 / T_C_KQ::I].x[l] - KQ_max_new[col]);
                    KQ_rowsum_add[col] += KQ_C[k0 / T_C_KQ::I].x[l];
                } else {
                    KQ_C[k0 / T_C_KQ::I].x[l] = 0.0f;
                }
            }
        }

        // Rescale the running (max, sum, weighted V) to the tile's max, in f16 for VKQ like the reference.
#pragma unroll
        for (int col = 0; col < kQueriesPerThread; ++col) {
            const float diff = KQ_max[col] - KQ_max_new[col];
            float max_scale = expf(diff);
            *reinterpret_cast<uint32_t*>(&max_scale) *= diff >= kSoftmaxFtz;
            KQ_max[col] = KQ_max_new[col];
            KQ_rowsum[col] = max_scale * KQ_rowsum[col] + KQ_rowsum_add[col];
            const half2 scale_h2 = make_half2(max_scale, max_scale);
#pragma unroll
            for (int i = 0; i < kPaddedHalf2 / T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2)
                    VKQ_C[i].x[l0 + col] *= scale_h2;
            }
        }

        // P as the mma's B tile (16 keys x 16 queries), then V^T (16 D x 16 keys) times it into the half2 VKQ.
        T_B_VKQ B[kKeys / (2 * T_B_VKQ::J)];
#pragma unroll
        for (int kk = 0; kk < kKeys / (2 * T_B_VKQ::J); ++kk)
            B[kk] = mma::get_half2(KQ_C[kk]);

        load_kv<HeadDim>(v_head, stride, key0, valid_keys, smem);
        __syncthreads();
#pragma unroll
        for (int d0 = 0; d0 < 2 * kPaddedHalf2; d0 += T_A_VKQ::I) { // d0 counts D elements, the A tile is 16 wide
#pragma unroll
            for (int kk = 0; kk < kKeys / 2; kk += T_A_VKQ::J) {
                T_A_VKQ A;
                load_ldmatrix_trans(A, smem + 2 * kk * kTileStride + d0 / 2, kTileStride);
                mma(VKQ_C[d0 / T_A_VKQ::I], B[kk / T_A_VKQ::J], A);
            }
        }
        __syncthreads();
    }

    // The partial sums are spread over 4 lanes, 2 query columns per thread.
#pragma unroll
    for (int col = 0; col < kQueriesPerThread; ++col) {
#pragma unroll
        for (int offset = 2; offset >= 1; offset >>= 1)
            KQ_rowsum[col] += ggml_cuda_shfl_xor(KQ_rowsum[col], offset);
    }

    // (max, rowsum) go into each query row's 16-byte pad, then the warp's VKQ tiles are transposed into the rest of
    // its rows and every warp writes 16-byte runs of the block's 64 output rows.
    const int jc_meta = warp * kQueriesPerWarp + T_C_VKQ::get_i(lane % 4);
    const float2 meta = make_float2(KQ_max[lane % kQueriesPerThread], KQ_rowsum[lane % kQueriesPerThread]);
    if (lane % 4 < kQueriesPerThread)
        reinterpret_cast<float2*>(smem)[jc_meta * (kTileStride / 2) + kPaddedHalf2 / 2] = meta;
    __syncthreads();
#pragma unroll
    for (int k1 = 0; k1 < kHalf2PerRow; k1 += T_C_VKQ::J) {
#pragma unroll
        for (int l = 0; l < T_C_VKQ::ne; ++l) {
            const int jc = warp * kQueriesPerWarp + T_C_VKQ::get_i(l);
            smem[jc * kTileStride + k1 + T_C_VKQ::get_j(l)] = VKQ_C[k1 / T_C_VKQ::J].x[l];
        }
    }
    __syncthreads();

    float2* const out_head = reinterpret_cast<float2*>(out) + head_offset;
#pragma unroll
    for (int stride_k : {WARP_SIZE, WARP_SIZE / 2, WARP_SIZE / 4, WARP_SIZE / 8}) {
        const int k0_start = stride_k == WARP_SIZE ? 0 : kHalf2PerRow - kHalf2PerRow % (2 * stride_k);
        const int k0_stop = kHalf2PerRow - kHalf2PerRow % stride_k;
        const int stride_jc = WARP_SIZE / stride_k;
        if (k0_start == k0_stop)
            continue;
#pragma unroll
        for (int jc0 = 0; jc0 < kQueries; jc0 += kWarps * stride_jc) {
            const int jc = jc0 + warp * stride_jc + (stride_k == WARP_SIZE ? 0 : lane / stride_k);
            if (jc0 + kWarps * stride_jc > kQueries && jc >= kQueries)
                break;
            if (q0 + jc >= n_tokens)
                continue;
            const float rowsum = reinterpret_cast<const float*>(smem)[jc * kTileStride + kPaddedHalf2 + 1];
#pragma unroll
            for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                const int kk = k0 + (stride_k == WARP_SIZE ? lane : lane % stride_k);
                if (kk >= kHalf2PerRow)
                    continue;
                float2 val = __half22float2(smem[jc * kTileStride + kk]);
                val.x = val.x == 0.0f && rowsum == 0.0f ? 0.0f : val.x / rowsum;
                val.y = val.y == 0.0f && rowsum == 0.0f ? 0.0f : val.y / rowsum;
                out_head[int64_t(q0 + jc) * stride + kk] = val;
            }
        }
    }
}

} // namespace attn_tc

} // namespace am::kernels
