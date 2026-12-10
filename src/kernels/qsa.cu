// kernels::qsa_*: QSA KV append, indexer key pooling, indexer scoring & exact radix top-k selection,
// and gather-based sparse GQA attention with split-K + LSE merge.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/qsa.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"
#include "kernels/rope_mrope.cuh"

#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>
#include <mutex>

namespace am::kernels {

namespace {

constexpr int kAppendBlockSize = 256;
constexpr int kPoolMaxBlockSize = 256;
constexpr int kRadixBlockSize = 256;
constexpr int kAttendTileK = 16;
constexpr int kAttendBlockSize = 256; // 8 warps = up to 8 Q heads per KV head
constexpr int kAttendWarps = kAttendBlockSize / WARP_SIZE;
constexpr int kAttendMaxSplits = 64;
constexpr int kTcMmaHeads = 8; // Q heads in one m16n8k16 n-tile: a KV group's heads, padded to 8
constexpr int kTcQkWarps = 4;  // warps that split QK^T's head dims
constexpr size_t kWorkspaceAlign = 256;
constexpr size_t kMaxIndexerWorkspaceBytes = size_t(128) << 20;

size_t align_up(size_t n, size_t align) {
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

__global__ void k_qsa_append_kv(const float* k, const float* v, const float* idx_k_raw, const int32_t* cells,
                                const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                                __half* k_cache, int64_t k_page_stride, __half* v_cache, int64_t v_page_stride,
                                __half* idx_raw_cache, int64_t idx_raw_page_stride, int64_t page_tokens,
                                int64_t kv_elems, int64_t idx_dim) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t lp = int64_t(cell) / page_tokens;
    const int64_t off = int64_t(cell) % page_tokens;
    const int64_t pp = int64_t(page_table[int64_t(seq) * page_table_stride + lp]);

    const float* k_src = k + tok * kv_elems;
    const float* v_src = v + tok * kv_elems;
    __half* k_dst = k_cache + pp * k_page_stride + off * kv_elems;
    __half* v_dst = v_cache + pp * v_page_stride + off * kv_elems;

    for (int64_t i = int64_t(threadIdx.x); i < kv_elems; i += int64_t(blockDim.x)) {
        k_dst[i] = __float2half(k_src[i]);
        v_dst[i] = __float2half(v_src[i]);
    }

    if (idx_k_raw != nullptr && idx_raw_cache != nullptr && idx_dim > 0) {
        const float* idx_src = idx_k_raw + tok * idx_dim;
        __half* idx_dst = idx_raw_cache + pp * idx_raw_page_stride + off * idx_dim;
        for (int64_t i = int64_t(threadIdx.x); i < idx_dim; i += int64_t(blockDim.x))
            idx_dst[i] = __float2half(idx_src[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. qsa_pool_keys

__global__ void k_qsa_pool_keys(const __half* idx_raw_cache, int64_t idx_raw_page_stride, const float* k_norm_gamma,
                                float eps, int half_rope, float theta_scale, const int32_t* cells,
                                const int32_t* pool_pos, int64_t pool_pos_stride, MropeSections sections,
                                const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                                __half* idx_pool_cache, int64_t idx_pool_page_stride, int64_t page_tokens,
                                int64_t idx_dim, int64_t compress_ratio) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0 || (int64_t(cell) + 1) % compress_ratio != 0)
        return;

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t block_id = int64_t(cell) / compress_ratio;
    const int64_t blocks_per_page = page_tokens / compress_ratio;
    const int64_t lp = block_id / blocks_per_page;
    const int64_t bp = block_id % blocks_per_page;
    const int64_t pp = int64_t(page_table[int64_t(seq) * page_table_stride + lp]);

    const __half* raw_base = idx_raw_cache + pp * idx_raw_page_stride + bp * compress_ratio * idx_dim;
    __half* pool_dst = idx_pool_cache + pp * idx_pool_page_stride + bp * idx_dim;

    extern __shared__ float smem[];
    // First n_warps floats for RMS reduction, followed by idx_dim floats for normed vector.
    const int n_warps = int(blockDim.x) / WARP_SIZE;
    float* warp_ss = smem;
    float* normed = smem + n_warps;

    const float inv_ratio = 1.0f / float(compress_ratio);
    float local_ss = 0.0f;
    for (int64_t d = int64_t(threadIdx.x); d < idx_dim; d += int64_t(blockDim.x)) {
        float acc = 0.0f;
        for (int64_t r = 0; r < compress_ratio; ++r)
            acc += __half2float(raw_base[r * idx_dim + d]);
        const float mean = acc * inv_ratio;
        normed[d] = mean;
        local_ss += mean * mean;
    }

    local_ss = warp_sum_f32(local_ss);
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int warp = int(threadIdx.x) / WARP_SIZE;
    if (lane == 0)
        warp_ss[warp] = local_ss;
    __syncthreads();

    float total_ss = 0.0f;
    if (warp == 0) {
        total_ss = lane < n_warps ? warp_ss[lane] : 0.0f;
        total_ss = warp_sum_f32(total_ss);
        if (lane == 0)
            warp_ss[0] = rsqrtf(total_ss / float(idx_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = warp_ss[0];
    for (int64_t d = int64_t(threadIdx.x); d < idx_dim; d += int64_t(blockDim.x)) {
        const float g = k_norm_gamma != nullptr ? k_norm_gamma[d] : 1.0f;
        normed[d] = normed[d] * inv_rms * g;
    }
    __syncthreads();

    // Text (pool_pos == nullptr) rotates at the block's first cell, exactly as before. With positions staged, the
    // pooled key uses the block-first 4-tuple, so an image's repeated temporal positions rotate like llama.cpp's
    // new_pool_pos.
    const float first_pos = float(block_id * compress_ratio);
    const int rope_dims = 2 * half_rope;
    for (int p = int(threadIdx.x); p < half_rope; p += int(blockDim.x)) {
        const float pos = pool_pos == nullptr
                              ? first_pos
                              : float(pool_pos[int64_t(mrope_section_of_pair(p, sections)) * pool_pos_stride + tok]);
        const float theta = pos * powf(theta_scale, float(p));
        const float cos_t = cosf(theta);
        const float sin_t = sinf(theta);
        const float x0 = normed[p];
        const float x1 = normed[p + half_rope];
        pool_dst[p] = __float2half(x0 * cos_t - x1 * sin_t);
        pool_dst[p + half_rope] = __float2half(x0 * sin_t + x1 * cos_t);
    }
    for (int64_t d = int64_t(rope_dims) + int64_t(threadIdx.x); d < idx_dim; d += int64_t(blockDim.x))
        pool_dst[d] = __float2half(normed[d]);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. qsa_indexer_score

// The qwen4exp indexer has 4 heads x 128 dims (the model and its MTP block); the tiny test models use 2 heads with
// 16, 32 or 64 dims.
// The dot kernel always carries four head slots: heads a geometry does not have are staged as zeros, whose relu adds
// nothing, so there is one inner loop for every geometry. The key dim is the compile-time instantiation.
constexpr int kScoreHeads = 4;
constexpr int kScoreTokens = 8;  // tokens per CTA tile: one warp per token
constexpr int kScoreBlocks = 64; // pooled blocks per tile: two whole dots per lane
constexpr int kScoreBlockSize = kScoreTokens * WARP_SIZE;
// The grid requests two CTAs per SM, the occupancy the 33,056 B tile reports on the reference GPU, capped by the
// occupancy the launch measures on the device it runs on (no hardware constant in the source).
constexpr int kScoreCtasPerSm = 2;

// One d-pair of a two-block, four-head dot: 16 FMAs from two Q broadcasts (one float4 each) and two K half2.
__device__ __forceinline__ void score_fma_pair(const float4 q0, const float4 q1, const float2 k0, const float2 k1,
                                               float4& a0, float4& a1) {
    a0.x = fmaf(q0.x, k0.x, a0.x);
    a0.x = fmaf(q1.x, k0.y, a0.x);
    a0.y = fmaf(q0.y, k0.x, a0.y);
    a0.y = fmaf(q1.y, k0.y, a0.y);
    a0.z = fmaf(q0.z, k0.x, a0.z);
    a0.z = fmaf(q1.z, k0.y, a0.z);
    a0.w = fmaf(q0.w, k0.x, a0.w);
    a0.w = fmaf(q1.w, k0.y, a0.w);
    a1.x = fmaf(q0.x, k1.x, a1.x);
    a1.x = fmaf(q1.x, k1.y, a1.x);
    a1.y = fmaf(q0.y, k1.x, a1.y);
    a1.y = fmaf(q1.y, k1.y, a1.y);
    a1.z = fmaf(q0.z, k1.x, a1.z);
    a1.z = fmaf(q1.z, k1.y, a1.z);
    a1.w = fmaf(q0.w, k1.x, a1.w);
    a1.w = fmaf(q1.w, k1.y, a1.w);
}

// sum_h relu(dot_h), heads added in order; the caller scales the sum once. The old kernel scaled each relu'd head
// before adding: a 1-ulp difference, inside the fp32 reassociation this task accepts.
__device__ __forceinline__ float score_total(const float4 a) {
    return fmaxf(a.x, 0.0f) + fmaxf(a.y, 0.0f) + fmaxf(a.z, 0.0f) + fmaxf(a.w, 0.0f);
}

template <int IdxDim>
__global__ void k_qsa_indexer_score(const float* idx_q, const __half* idx_pool_cache, int64_t idx_pool_page_stride,
                                    const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                                    int64_t page_table_stride, float* scores_out, int64_t n_tokens, int64_t max_blocks,
                                    int64_t blocks_per_page, int64_t compress_ratio, int64_t n_idx_heads, float scale,
                                    int64_t skip_if_le_blocks) {
    static_assert(IdxDim % 2 == 0);
    // IdxDim + 2 half is (IdxDim/2 + 1) words: 9, 33 and 65 for the three dims, all coprime with the 32 banks, so
    // lane l reading row l (or l + 32) hits a distinct bank.
    constexpr int kKStride = IdxDim + 2;
    __shared__ __align__(16) __half s_k[kScoreBlocks][kKStride];
    __shared__ __align__(16) float s_q[kScoreTokens][IdxDim][kScoreHeads];
    __shared__ int32_t s_nv[kScoreTokens];
    const int n_heads = int(n_idx_heads);

    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int64_t token_tile_step = int64_t(gridDim.x);
    const int64_t block_tile_step = int64_t(gridDim.y);
    const int64_t n_token_tiles = (n_tokens + kScoreTokens - 1) / kScoreTokens;

    for (int64_t ti = int64_t(blockIdx.x); ti < n_token_tiles; ti += token_tile_step) {
        const int64_t t0 = ti * kScoreTokens;

        if (tid < kScoreTokens) {
            const int64_t t = t0 + tid;
            int64_t nv = -1;
            if (t < n_tokens) {
                const int32_t cell = __ldg(&cells[t]);
                if (cell >= 0)
                    nv = min_i64((int64_t(cell) + 1) / compress_ratio, max_blocks);
                if (nv <= skip_if_le_blocks)
                    nv = -1;
            }
            s_nv[tid] = int32_t(nv);
        }
        __syncthreads();

        int32_t max_nv = -1;
        for (int i = 0; i < kScoreTokens; ++i)
            max_nv = max_nv > s_nv[i] ? max_nv : s_nv[i];
        if (max_nv < 0) {
            // Every thread computes the same max_nv from shared values, so all take this branch. The barrier orders
            // this tile's s_nv reads before the next tile's writes at the top of the loop.
            __syncthreads();
            continue;
        }
        const int64_t n_block_tiles = (int64_t(max_nv) + kScoreBlocks - 1) / kScoreBlocks;

        const int64_t t_last = min_i64(t0 + kScoreTokens - 1, n_tokens - 1);
        const bool stage = seq_ids == nullptr || __ldg(&seq_ids[t0]) == __ldg(&seq_ids[t_last]);
        const int32_t nv = s_nv[warp];
        const float* q_row = &s_q[warp][0][0];

        // Q transposed to [token][d][head]: the four heads of one d are a single 16-byte broadcast to the lane. The
        // reference dim loads a float4 per lane; the small test dims fill element by element. Head slots the geometry
        // does not have stay zero.
        if constexpr (IdxDim == 128) {
            for (int r = warp; r < kScoreTokens * kScoreHeads; r += kScoreBlockSize / WARP_SIZE) {
                const int tl = r / kScoreHeads;
                const int h = r % kScoreHeads;
                const int64_t t = t0 + tl;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (t < n_tokens && h < n_heads)
                    v = reinterpret_cast<const float4*>(idx_q + (t * n_heads + h) * IdxDim)[lane];
                float* dst = &s_q[tl][lane * kScoreHeads][h];
                dst[0] = v.x;
                dst[kScoreHeads] = v.y;
                dst[2 * kScoreHeads] = v.z;
                dst[3 * kScoreHeads] = v.w;
            }
        } else {
            for (int i = tid; i < kScoreTokens * IdxDim * kScoreHeads; i += kScoreBlockSize) {
                const int tl = i / (IdxDim * kScoreHeads);
                const int rem = i - tl * (IdxDim * kScoreHeads);
                const int d = rem / kScoreHeads;
                const int h = rem - d * kScoreHeads;
                const int64_t t = t0 + tl;
                s_q[tl][d][h] = (t < n_tokens && h < n_heads) ? idx_q[(t * n_heads + h) * IdxDim + d] : 0.0f;
            }
        }
        // A staged (uniform) tile publishes the Q rows at its first K-stage barrier; the per-token path needs its own.
        if (!stage)
            __syncthreads();
        if (stage) {
            const int32_t seq = seq_ids != nullptr ? __ldg(&seq_ids[t0]) : 0;
            const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;
            for (int64_t bj = int64_t(blockIdx.y); bj < n_block_tiles; bj += block_tile_step) {
                const int64_t base = bj * kScoreBlocks;
                // Stage the pooled K rows of this 64-block tile once; all 8 tokens read them. Four threads per row
                // (16 half2 each at the reference dim): one page lookup per thread and a batch of independent loads,
                // so the round trip pipelines instead of costing one memory latency per row. Rows past n_visible are
                // clamped to the last visible one and never read back.
                constexpr int kStageThreads = kScoreBlockSize / kScoreBlocks; // 4 threads per row
                constexpr int kStageHalf2 = (IdxDim / 2) / kStageThreads;     // 16 half2 each
                static_assert(kStageThreads * kScoreBlocks == kScoreBlockSize);
                static_assert(kStageHalf2 * kStageThreads == IdxDim / 2);
                const int sr = tid / kStageThreads;
                const int sq = tid % kStageThreads;
                const int64_t b = min_i64(base + sr, max_nv - 1);
                const int64_t lp = b / blocks_per_page;
                const int64_t pp = int64_t(pt_row[lp]);
                const __half* src = idx_pool_cache + pp * idx_pool_page_stride + (b - lp * blocks_per_page) * IdxDim;
                __half2* dst = reinterpret_cast<__half2*>(s_k[sr]) + sq * kStageHalf2;
                const __half2* s2 = reinterpret_cast<const __half2*>(src) + sq * kStageHalf2;
#pragma unroll
                for (int j = 0; j < kStageHalf2; ++j)
                    dst[j] = __ldg(s2 + j);
                __syncthreads();
                if (nv > base) {
                    const int64_t b0 = base + lane;
                    const int64_t b1 = b0 + kScoreBlocks / 2;
                    const bool v0 = b0 < nv;
                    const bool v1 = b1 < nv;
                    // Lanes past n_visible read row 0, which this tile always staged (base < maximal n_visible); the
                    // dot is discarded.
                    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 q0;
                    float4 q1;
                    float2 k0;
                    float2 k1;
#pragma unroll
                    for (int d = 0; d < IdxDim; d += 2) {
                        q0 = *reinterpret_cast<const float4*>(q_row + d * kScoreHeads);
                        q1 = *reinterpret_cast<const float4*>(q_row + (d + 1) * kScoreHeads);
                        k0 = __half22float2(*reinterpret_cast<const __half2*>(&s_k[v0 ? lane : 0][d]));
                        k1 = __half22float2(
                            *reinterpret_cast<const __half2*>(&s_k[v1 ? lane + kScoreBlocks / 2 : 0][d]));
                        score_fma_pair(q0, q1, k0, k1, a0, a1);
                    }
                    const int64_t t = t0 + warp;
                    if (v0)
                        scores_out[t * max_blocks + b0] = score_total(a0) * scale;
                    if (v1)
                        scores_out[t * max_blocks + b1] = score_total(a1) * scale;
                }
                __syncthreads();
            }
        } else {
            // Mixed batch: every token has its own page table, so read the rows straight from L2 instead of staging.
            const int64_t t = t0 + warp;
            const int32_t seq = (seq_ids != nullptr && t < n_tokens) ? __ldg(&seq_ids[t]) : 0;
            const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;
            for (int64_t bj = int64_t(blockIdx.y); bj < n_block_tiles; bj += block_tile_step) {
                const int64_t base = bj * kScoreBlocks;
                if (nv > base) {
                    const int64_t b0 = base + lane;
                    const int64_t b1 = b0 + kScoreBlocks / 2;
                    const bool v0 = b0 < nv;
                    const bool v1 = b1 < nv;
                    // A lane past n_visible reads block `base`, which is visible for this token; the dot is discarded.
                    const int64_t r0 = v0 ? b0 : base;
                    const int64_t r1 = v1 ? b1 : base;
                    const int64_t pp0 = int64_t(pt_row[r0 / blocks_per_page]);
                    const int64_t pp1 = int64_t(pt_row[r1 / blocks_per_page]);
                    const __half* kp0 = idx_pool_cache + pp0 * idx_pool_page_stride + (r0 % blocks_per_page) * IdxDim;
                    const __half* kp1 = idx_pool_cache + pp1 * idx_pool_page_stride + (r1 % blocks_per_page) * IdxDim;
                    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 q0;
                    float4 q1;
                    float2 k0;
                    float2 k1;
#pragma unroll
                    for (int d = 0; d < IdxDim; d += 2) {
                        q0 = *reinterpret_cast<const float4*>(q_row + d * kScoreHeads);
                        q1 = *reinterpret_cast<const float4*>(q_row + (d + 1) * kScoreHeads);
                        k0 = __half22float2(*reinterpret_cast<const __half2*>(kp0 + d));
                        k1 = __half22float2(*reinterpret_cast<const __half2*>(kp1 + d));
                        score_fma_pair(q0, q1, k0, k1, a0, a1);
                    }
                    if (v0)
                        scores_out[t * max_blocks + b0] = score_total(a0) * scale;
                    if (v1)
                        scores_out[t * max_blocks + b1] = score_total(a1) * scale;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. qsa_indexer_select: fast-path & exact 8-bit MSB radix select + causal tail expansion

__global__ void k_qsa_fast_select(const int32_t* cells, int32_t* sel_pos_out, int32_t* sel_count_out,
                                  int64_t n_sel_max) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    const int64_t count = cell >= 0 ? min_i64(int64_t(cell) + 1, n_sel_max) : 0;
    int32_t* row = sel_pos_out + tok * n_sel_max;
    for (int64_t i = int64_t(threadIdx.x); i < n_sel_max; i += int64_t(blockDim.x))
        row[i] = i < count ? int32_t(i) : -1;
    if (threadIdx.x == 0)
        sel_count_out[tok] = int32_t(count);
}

__global__ void k_qsa_radix_topk_expand(const float* scores, const int32_t* cells, int32_t* sel_pos_out,
                                        int32_t* sel_count_out, int64_t max_blocks, int64_t n_top_blocks,
                                        int64_t compress_ratio, int64_t n_sel_max) {
    const int64_t tok = int64_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    constexpr int kWarps = kRadixBlockSize / WARP_SIZE;

    const int32_t cell = cells[tok];
    int32_t* out_row = sel_pos_out + tok * n_sel_max;
    if (cell < 0) {
        for (int64_t i = int64_t(tid); i < n_sel_max; i += kRadixBlockSize)
            out_row[i] = -1;
        if (tid == 0)
            sel_count_out[tok] = 0;
        return;
    }

    const int64_t n_visible = min_i64((int64_t(cell) + 1) / compress_ratio, max_blocks);
    // Device-side fast path: when every visible complete block fits in top_k, emit 0..cell directly.
    if (n_visible <= n_top_blocks) {
        const int64_t count = min_i64(int64_t(cell) + 1, n_sel_max);
        for (int64_t i = int64_t(tid); i < n_sel_max; i += kRadixBlockSize)
            out_row[i] = i < count ? int32_t(i) : -1;
        if (tid == 0)
            sel_count_out[tok] = int32_t(count);
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_sums[kWarps];
    __shared__ uint32_t warp_offs[kWarps];
    __shared__ uint32_t win_bin;
    __shared__ uint32_t win_above;
    __shared__ uint32_t total_valid;

    const float* score_row = scores + tok * max_blocks;
    uint32_t prefix = 0u;
    uint32_t keep = 0u;
    uint32_t k_rem = uint32_t(n_top_blocks);
    uint32_t k_eff = uint32_t(n_top_blocks);

    // 4 passes of 8-bit MSB radix select find the exact threshold key `prefix` and tie count `k_rem`.
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();

        for (int64_t b = int64_t(tid); b < n_visible; b += kRadixBlockSize) {
            const uint32_t key = float_to_monotone(score_row[b]);
            if (key != 0u && (key & keep) == prefix)
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        // Descending bin order so prefix sum gives count of elements in bins >= (255 - tid).
        const uint32_t c = hist[255 - tid];
        const uint32_t w_inc = warp_inclusive_scan_u32(c);
        if (lane == WARP_SIZE - 1)
            warp_sums[warp] = w_inc;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < kWarps; ++w) {
                warp_offs[w] = run;
                run += warp_sums[w];
            }
            if (pass == 0)
                total_valid = run;
            win_bin = 0u;
            win_above = 0u;
        }
        __syncthreads();

        if (pass == 0) {
            k_eff = min(k_eff, total_valid);
            k_rem = k_eff;
        }
        if (k_rem == 0u)
            break;

        const uint32_t cum_hi = w_inc + warp_offs[warp];
        const uint32_t above = cum_hi - c;
        if (above < k_rem && cum_hi >= k_rem) {
            win_bin = uint32_t(255 - tid);
            win_above = above;
        }
        __syncthreads();

        prefix |= (win_bin << shift);
        keep |= (0xFFu << shift);
        k_rem -= win_above;
        __syncthreads();
    }

    // Compaction + block expansion in ascending block order (ties broken by lower block index).
    uint32_t above_base = 0u;
    uint32_t equal_base = 0u;
    for (int64_t tile = 0; tile < n_visible && k_eff > 0u; tile += kRadixBlockSize) {
        const int64_t b = tile + int64_t(tid);
        const uint32_t key = b < n_visible ? float_to_monotone(score_row[b]) : 0u;
        const uint32_t is_gt = (key > prefix) ? 1u : 0u;
        const uint32_t is_eq = (key == prefix && key != 0u) ? 1u : 0u;
        // Tile has 256 threads < 65536, so low 16 bits (gt) and high 16 bits (eq) never overflow.
        const uint32_t packed = is_gt | (is_eq << 16);
        const uint32_t w_inc = warp_inclusive_scan_u32(packed);
        if (lane == WARP_SIZE - 1)
            warp_sums[warp] = w_inc;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < kWarps; ++w) {
                warp_offs[w] = run;
                run += warp_sums[w];
            }
            win_above = run; // reuse as packed tile total
        }
        __syncthreads();

        const uint32_t exc = (w_inc - packed) + warp_offs[warp];
        const uint32_t gt_off = exc & 0xFFFFu;
        const uint32_t eq_off = exc >> 16;
        const uint32_t global_eq = equal_base + eq_off;
        const bool take = (is_gt != 0u) || (is_eq != 0u && global_eq < k_rem);
        if (take) {
            const uint32_t rank = above_base + gt_off + min(global_eq, k_rem);
            if (rank < k_eff) {
                const int64_t dst_base = int64_t(rank) * compress_ratio;
                const int32_t tok_base = int32_t(b * compress_ratio);
                for (int64_t r = 0; r < compress_ratio; ++r)
                    out_row[dst_base + r] = tok_base + int32_t(r);
            }
        }

        const uint32_t tile_tot = win_above;
        above_base += tile_tot & 0xFFFFu;
        equal_base += tile_tot >> 16;
        __syncthreads();
    }

    // Append incomplete causal tail [n_visible * compress_ratio .. cell] and pad remaining slots with -1.
    const int64_t n_block_toks = int64_t(k_eff) * compress_ratio;
    const int64_t tail_start = n_visible * compress_ratio;
    const int64_t tail_len = max_i64(0, (int64_t(cell) + 1) - tail_start);
    const int64_t total_sel = min_i64(n_block_toks + tail_len, n_sel_max);

    for (int64_t i = n_block_toks + int64_t(tid); i < n_sel_max; i += kRadixBlockSize) {
        if (i < total_sel)
            out_row[i] = int32_t(tail_start + (i - n_block_toks));
        else
            out_row[i] = -1;
    }
    if (tid == 0)
        sel_count_out[tok] = int32_t(total_sel);
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. qsa_attend_sparse: GQA-grouped gather + online softmax (split-K + LSE merge)

int choose_num_splits(int64_t n_tokens, int64_t n_kv_heads, int64_t n_sel_max) {
    const int sm_count = std::max(1, gpu::current_device_info().sm_count);
    // Decode and verify widths pin the split count to the T=1 value: a query's fp32 partial sums are then grouped
    // the same way whether it runs as a draft (T=1) or inside a verify batch, which removes one source of the two
    // disagreeing on a near tie. More splits, not fewer (a smaller block count raises the split count).
    const int64_t base_blocks = n_tokens <= 16 ? n_kv_heads : n_tokens * n_kv_heads;
    const int64_t target_blocks = int64_t(sm_count) * 2;
    const int64_t max_useful = std::max<int64_t>(1, (n_sel_max + kAttendTileK - 1) / kAttendTileK);
    if (base_blocks >= target_blocks || max_useful <= 1)
        return 1;
    const int64_t want = (target_blocks + base_blocks - 1) / base_blocks;
    return int(std::min<int64_t>({want, max_useful, int64_t(kAttendMaxSplits)}));
}

template <int HeadDim>
__global__ void k_qsa_attend_splitk(const float* q, int64_t q_token_stride, int64_t q_head_stride,
                                    const __half* k_cache, int64_t k_page_stride, const __half* v_cache,
                                    int64_t v_page_stride, const int32_t* sel_pos, const int32_t* sel_count,
                                    const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                                    float* partial_out, float* partial_lse, float* out, int64_t n_tokens,
                                    int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads,
                                    int64_t group_size, int64_t group_blocks, float scale, int num_splits) {
    static_assert(HeadDim % 64 == 0);
    constexpr int kHalf2PerLane = HeadDim / 64;
    constexpr int kVec4PerRow = HeadDim / 8;

    const int64_t tok = int64_t(blockIdx.x);
    const int64_t kv_group = int64_t(blockIdx.y);
    const int64_t kv_head = kv_group / group_blocks;
    const int64_t g_block = kv_group % group_blocks;
    const int split_id = int(blockIdx.z);

    const int tid = int(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);

    const int64_t g_local = g_block * 8 + int64_t(warp);
    const bool warp_active = g_local < group_size;
    const int64_t q_head = kv_head * group_size + g_local;

    float2 q_reg[kHalf2PerLane];
    float2 acc[kHalf2PerLane];
    if (warp_active) {
        const float* q_ptr = q + tok * q_token_stride + q_head * q_head_stride;
#pragma unroll
        for (int j = 0; j < kHalf2PerLane; ++j) {
            const int d = 2 * (lane + j * WARP_SIZE);
            q_reg[j] = make_float2(q_ptr[d], q_ptr[d + 1]);
            acc[j] = make_float2(0.0f, 0.0f);
        }
    }

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t total_sel =
        sel_count != nullptr ? min_i64(max_i64(int64_t(sel_count[tok]), 0), n_sel_max) : n_sel_max;
    const int64_t num_tiles = (total_sel + kAttendTileK - 1) / kAttendTileK;
    const int64_t tile_begin = (int64_t(split_id) * num_tiles) / int64_t(num_splits);
    const int64_t tile_end = (int64_t(split_id + 1) * num_tiles) / int64_t(num_splits);

    __shared__ __align__(16) __half smem_k[kAttendTileK * HeadDim];
    __shared__ __align__(16) __half smem_v[kAttendTileK * HeadDim];
    __shared__ int32_t smem_pp[kAttendTileK];
    __shared__ int32_t smem_off[kAttendTileK];

    const int32_t* sel_row = sel_pos + tok * n_sel_max;
    const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;

    float m = -1.0e38f;
    float l_sum = 0.0f;

    for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
        const int64_t base_idx = tile * kAttendTileK;
        if (tid < kAttendTileK) {
            const int64_t idx = base_idx + int64_t(tid);
            const int32_t pos = idx < total_sel ? sel_row[idx] : -1;
            if (pos >= 0) {
                smem_pp[tid] = pt_row[int64_t(pos) / page_tokens];
                smem_off[tid] = int32_t(int64_t(pos) % page_tokens);
            } else {
                smem_pp[tid] = -1;
                smem_off[tid] = 0;
            }
        }
        __syncthreads();

        // Cooperative 16-byte vectorized gather of K and V rows into shared memory.
        for (int c = tid; c < kAttendTileK * kVec4PerRow; c += kAttendBlockSize) {
            const int ki = c / kVec4PerRow;
            const int vi = c % kVec4PerRow;
            const int32_t pp = smem_pp[ki];
            if (pp >= 0) {
                const int64_t tok_head_off = (int64_t(smem_off[ki]) * n_kv_heads + kv_head) * HeadDim;
                const __half* k_src = k_cache + int64_t(pp) * k_page_stride + tok_head_off;
                const __half* v_src = v_cache + int64_t(pp) * v_page_stride + tok_head_off;
                reinterpret_cast<uint4*>(smem_k)[c] = reinterpret_cast<const uint4*>(k_src)[vi];
                reinterpret_cast<uint4*>(smem_v)[c] = reinterpret_cast<const uint4*>(v_src)[vi];
            }
        }
        __syncthreads();

        if (warp_active) {
            float scores[kAttendTileK];
            float tile_max = -1.0e38f;
            bool any_valid = false;

            for (int ki = 0; ki < kAttendTileK; ++ki) {
                if (smem_pp[ki] < 0) {
                    scores[ki] = -1.0e38f;
                    continue;
                }
                any_valid = true;
                const __half2* k_row = reinterpret_cast<const __half2*>(smem_k + ki * HeadDim);
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < kHalf2PerLane; ++j) {
                    const float2 kf = __half22float2(k_row[lane + j * WARP_SIZE]);
                    dot = fmaf(q_reg[j].x, kf.x, fmaf(q_reg[j].y, kf.y, dot));
                }
                dot = warp_sum_f32(dot);
                const float sc = dot * scale;
                scores[ki] = sc;
                tile_max = fmaxf(tile_max, sc);
            }

            if (any_valid) {
                const float m_new = l_sum > 0.0f ? fmaxf(m, tile_max) : tile_max;
                const float alpha = l_sum > 0.0f ? expf(m - m_new) : 0.0f;
                l_sum *= alpha;
#pragma unroll
                for (int j = 0; j < kHalf2PerLane; ++j) {
                    acc[j].x *= alpha;
                    acc[j].y *= alpha;
                }
                for (int ki = 0; ki < kAttendTileK; ++ki) {
                    if (smem_pp[ki] < 0)
                        continue;
                    const float p = expf(scores[ki] - m_new);
                    l_sum += p;
                    const __half2* v_row = reinterpret_cast<const __half2*>(smem_v + ki * HeadDim);
#pragma unroll
                    for (int j = 0; j < kHalf2PerLane; ++j) {
                        const float2 vf = __half22float2(v_row[lane + j * WARP_SIZE]);
                        acc[j].x = fmaf(p, vf.x, acc[j].x);
                        acc[j].y = fmaf(p, vf.y, acc[j].y);
                    }
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (!warp_active)
        return;

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    if (num_splits == 1) {
        float* dst = out + (tok * n_q_heads + q_head) * HeadDim;
#pragma unroll
        for (int j = 0; j < kHalf2PerLane; ++j) {
            const int d = 2 * (lane + j * WARP_SIZE);
            dst[d] = acc[j].x * inv_l;
            dst[d + 1] = acc[j].y * inv_l;
        }
    } else {
        const int64_t slot = (int64_t(split_id) * n_tokens + tok) * n_q_heads + q_head;
        float* dst = partial_out + slot * HeadDim;
#pragma unroll
        for (int j = 0; j < kHalf2PerLane; ++j) {
            const int d = 2 * (lane + j * WARP_SIZE);
            dst[d] = acc[j].x * inv_l;
            dst[d + 1] = acc[j].y * inv_l;
        }
        if (lane == 0)
            partial_lse[slot] = l_sum > 0.0f ? (m + logf(l_sum)) : neg_inf_f32();
    }
}

// Two f16 MMAs for one operand split into an f16 hi/lo pair: hi + lo carries the operand to ~2^-22 relative, the
// standard emulated-fp32 GEMM trick. The other operand (K or V) is exactly f16 in memory, so this removes the input
// rounding rather than trading it for a larger one. Both products accumulate into the same fp32 accumulator.
__device__ __forceinline__ void mma_split_b(mma::tile<16, 8, float>& acc, const mma::tile<16, 8, __half2>& a,
                                            const mma::tile<8, 8, __half2>& b_hi,
                                            const mma::tile<8, 8, __half2>& b_lo) {
    mma::mma(acc, a, b_hi);
    mma::mma(acc, a, b_lo);
}

// Splits an fp32 MMA operand into an f16 hi/lo pair; f16(hi) + f16(lo) reproduces v to ~2^-22 relative.
__device__ __forceinline__ void split_half(float v, __half& hi, __half& lo) {
    hi = __float2half(v);
    lo = __float2half(v - __half2float(hi));
}

// Tensor-core prompt attention: the same 16-cell tile walk, selection and split-K contract as
// k_qsa_attend_splitk, but the tile's scores (8 Q heads x 16 cells) and the PV product run as m16n8k16 f16 MMAs
// with fp32 accumulation. The 8 Q heads of a KV group share the token's selected cells, so one MMA n-tile covers
// them; no cell outside the selection contributes. Launched with a (32, kAttendWarps) block: the ldmatrix loaders in
// quant/mma.cuh take threadIdx.x as the lane, as the other MMA kernels' blocks do.
// The two fp32 operands (Q and the softmax probabilities) are staged as f16 hi/lo pairs, so each enters the MMA to
// ~2^-22 relative; what is left is that residue and the fp32 accumulation order.
template <int HeadDim>
__global__ void k_qsa_attend_tc(const float* q, int64_t q_token_stride, int64_t q_head_stride, const __half* k_cache,
                                int64_t k_page_stride, const __half* v_cache, int64_t v_page_stride,
                                const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids,
                                const int32_t* page_table, int64_t page_table_stride, float* partial_out,
                                float* partial_lse, float* out, int64_t n_tokens, int64_t n_sel_max,
                                int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t group_size,
                                int64_t group_blocks, float scale, int num_splits) {
    static_assert(HeadDim % 16 == 0);
    constexpr int kDimTiles = HeadDim / 16; // QK^T k-steps and PV n-tiles (16 head dims each)
    constexpr int kAccTiles = (kDimTiles + kAttendWarps - 1) / kAttendWarps;
    constexpr int kHalf2PerRow = HeadDim / 2;
    constexpr int kVec4PerRow = HeadDim / 8;

    const int64_t tok = int64_t(blockIdx.x);
    const int64_t kv_group = int64_t(blockIdx.y);
    const int64_t kv_head = kv_group / group_blocks;
    const int64_t g_block = kv_group % group_blocks;
    const int split_id = int(blockIdx.z);
    const int64_t g0 = g_block * kTcMmaHeads;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane / 4;
    const int tig = lane % 4;

    // K tile rows are cells, so Q^T (dims x heads) is read from s_k/s_q as the MMA's column-major B operand.
    // Q arrives fp32, so it is staged as an f16 hi/lo pair and both halves go through QK^T: f16 alone would round
    // every score by ~5e-4 relative, which the softmax turns into a weight error.
    __shared__ __align__(16) __half s_q_hi[kTcMmaHeads][HeadDim];
    __shared__ __align__(16) __half s_q_lo[kTcMmaHeads][HeadDim];
    __shared__ __align__(16) __half s_k[kAttendTileK][HeadDim];
    __shared__ __align__(16) __half s_v[kAttendTileK][HeadDim];
    __shared__ float s_qk[kTcQkWarps][kAttendTileK][kTcMmaHeads]; // per-warp partial scores, cells x heads
    __shared__ __half s_p_hi[kTcMmaHeads][kAttendTileK];          // probabilities, heads x cells (PV's B operand)
    __shared__ __half s_p_lo[kTcMmaHeads][kAttendTileK];
    __shared__ int32_t s_pp[kAttendTileK];
    __shared__ int32_t s_off[kAttendTileK];
    __shared__ float s_m[kTcMmaHeads];
    __shared__ float s_alpha[kTcMmaHeads];
    __shared__ float s_l[kTcMmaHeads];

    for (int i = tid; i < kTcMmaHeads * HeadDim; i += kAttendBlockSize) {
        const int g = i / HeadDim;
        const int d = i % HeadDim;
        float v = 0.0f;
        if (g0 + g < group_size)
            v = q[tok * q_token_stride + (kv_head * group_size + g0 + g) * q_head_stride + d];
        split_half(v, s_q_hi[g][d], s_q_lo[g][d]);
    }
    if (tid < kTcMmaHeads) {
        s_m[tid] = -1.0e38f;
        s_alpha[tid] = 0.0f;
        s_l[tid] = 0.0f;
    }

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t total_sel =
        sel_count != nullptr ? min_i64(max_i64(int64_t(sel_count[tok]), 0), n_sel_max) : n_sel_max;
    const int64_t num_tiles = (total_sel + kAttendTileK - 1) / kAttendTileK;
    const int64_t tile_begin = (int64_t(split_id) * num_tiles) / int64_t(num_splits);
    const int64_t tile_end = (int64_t(split_id + 1) * num_tiles) / int64_t(num_splits);

    const int32_t* sel_row = sel_pos + tok * n_sel_max;
    const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;
    const auto* kh2 = reinterpret_cast<const __half2*>(s_k);
    const auto* vh2 = reinterpret_cast<const __half2*>(s_v);
    const auto* qh2 = reinterpret_cast<const __half2*>(s_q_hi);
    const auto* ql2 = reinterpret_cast<const __half2*>(s_q_lo);
    const auto* ph2 = reinterpret_cast<const __half2*>(s_p_hi);
    const auto* pl2 = reinterpret_cast<const __half2*>(s_p_lo);

    mma::tile<16, 8, float> acc[kAccTiles];
    __syncthreads();

    for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
        const int64_t base_idx = tile * kAttendTileK;
        if (tid < kAttendTileK) {
            const int64_t idx = base_idx + int64_t(tid);
            const int32_t pos = idx < total_sel ? sel_row[idx] : -1;
            if (pos >= 0) {
                s_pp[tid] = pt_row[int64_t(pos) / page_tokens];
                s_off[tid] = int32_t(int64_t(pos) % page_tokens);
            } else {
                s_pp[tid] = -1;
                s_off[tid] = 0;
            }
        }
        __syncthreads();

        // Cooperative 16-byte vectorized gather of K and V rows; unselected cells are zeroed so that no stale
        // bytes (possibly NaN) can reach the MMAs.
        for (int c = tid; c < kAttendTileK * kVec4PerRow; c += kAttendBlockSize) {
            const int ki = c / kVec4PerRow;
            const int vi = c % kVec4PerRow;
            const int32_t pp = s_pp[ki];
            uint4 kx = make_uint4(0u, 0u, 0u, 0u);
            uint4 vx = kx;
            if (pp >= 0) {
                const int64_t tok_head_off = (int64_t(s_off[ki]) * n_kv_heads + kv_head) * HeadDim;
                const __half* k_src = k_cache + int64_t(pp) * k_page_stride + tok_head_off;
                const __half* v_src = v_cache + int64_t(pp) * v_page_stride + tok_head_off;
                kx = reinterpret_cast<const uint4*>(k_src)[vi];
                vx = reinterpret_cast<const uint4*>(v_src)[vi];
            }
            reinterpret_cast<uint4*>(s_k)[c] = kx;
            reinterpret_cast<uint4*>(s_v)[c] = vx;
        }
        __syncthreads();

        // QK^T: S(16 cells x 8 heads) = K_tile(16 x HeadDim) * Q^T, head dims split across kTcQkWarps warps.
        if (warp < kTcQkWarps) {
            mma::tile<16, 8, float> part;
            for (int kk = warp; kk < kDimTiles; kk += kTcQkWarps) {
                mma::tile<16, 8, __half2> a;
                mma::tile<8, 8, __half2> b_hi;
                mma::tile<8, 8, __half2> b_lo;
                mma::load_ldmatrix(a, kh2 + kk * 8, kHalf2PerRow);
                mma::load_ldmatrix(b_hi, qh2 + kk * 8, kHalf2PerRow);
                mma::load_ldmatrix(b_lo, ql2 + kk * 8, kHalf2PerRow);
                mma_split_b(part, a, b_hi, b_lo);
            }
            float* dst = &s_qk[warp][0][0];
            dst[gid * kTcMmaHeads + 2 * tig] = part.x[0];
            dst[gid * kTcMmaHeads + 2 * tig + 1] = part.x[1];
            dst[(gid + 8) * kTcMmaHeads + 2 * tig] = part.x[2];
            dst[(gid + 8) * kTcMmaHeads + 2 * tig + 1] = part.x[3];
        }
        __syncthreads();

        // Online softmax in fp32 over the tile's selected cells: warp 0 holds head h = lane % 8 for cells
        // lane / 8 + {0, 4, 8, 12}, so the 4 lanes of a head reduce 16 cells with two shuffles.
        if (warp == 0) {
            const int h = lane & (kTcMmaHeads - 1);
            const int cg = lane / kTcMmaHeads;
            const bool head_used = g0 + h < group_size;
            float sc[4];
            float mx = -1.0e38f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = cg + 4 * j;
                float s = 0.0f;
#pragma unroll
                for (int p = 0; p < kTcQkWarps; ++p)
                    s += s_qk[p][c][h];
                sc[j] = s * scale;
                if (s_pp[c] >= 0)
                    mx = fmaxf(mx, sc[j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));

            // m and l are per head: lane h (cg == 0) loads them and broadcasts, so the read and the write of the same
            // address never come from different lanes. That keeps racecheck clean without a warp barrier.
            float m_old = 0.0f;
            float l_old = 0.0f;
            if (cg == 0) {
                m_old = s_m[h];
                l_old = s_l[h];
            }
            m_old = __shfl_sync(0xffffffffu, m_old, h);
            l_old = __shfl_sync(0xffffffffu, l_old, h);
            if (mx <= -1.0e37f) { // no selected cell in this tile
                if (cg == 0)      // the head's 4 lanes hold the same value; one store keeps racecheck clean
                    s_alpha[h] = 1.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s_p_hi[h][cg + 4 * j] = __float2half(0.0f);
                    s_p_lo[h][cg + 4 * j] = __float2half(0.0f);
                }
            } else {
                const float m_new = l_old > 0.0f ? fmaxf(m_old, mx) : mx;
                const float alpha = l_old > 0.0f ? expf(m_old - m_new) : 0.0f;
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = cg + 4 * j;
                    const float p = (s_pp[c] >= 0 && head_used) ? expf(sc[j] - m_new) : 0.0f;
                    sum += p;
                    split_half(p, s_p_hi[h][c], s_p_lo[h][c]);
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                sum += __shfl_xor_sync(0xffffffffu, sum, 16);
                if (cg == 0) { // the head's 4 lanes reduced to the same value; one store keeps racecheck clean
                    s_m[h] = m_new;
                    s_alpha[h] = alpha;
                    s_l[h] = l_old * alpha + sum;
                }
            }
        }
        __syncthreads();

        // PV: out(16 dims x 8 heads) += V^T * P, one n-tile of 16 output dims per warp in each round. P is the fp32
        // softmax result, split into f16 hi/lo so the rounding does not reach the output; V is exactly f16.
        const float a0 = s_alpha[2 * tig];
        const float a1 = s_alpha[2 * tig + 1];
        mma::tile<8, 8, __half2> pb_hi;
        mma::tile<8, 8, __half2> pb_lo;
        mma::load_ldmatrix(pb_hi, ph2, kTcMmaHeads);
        mma::load_ldmatrix(pb_lo, pl2, kTcMmaHeads);
#pragma unroll
        for (int s = 0; s < kAccTiles; ++s) {
            const int t = warp + s * kAttendWarps;
            if (t >= kDimTiles)
                continue;
            acc[s].x[0] *= a0;
            acc[s].x[1] *= a1;
            acc[s].x[2] *= a0;
            acc[s].x[3] *= a1;
            mma::tile<16, 8, __half2> va;
            mma::load_ldmatrix_trans(va, vh2 + t * 8, kHalf2PerRow);
            mma_split_b(acc[s], va, pb_hi, pb_lo);
        }
        __syncthreads();
    }

    const bool n0_used = g0 + 2 * tig < group_size;
    const bool n1_used = g0 + 2 * tig + 1 < group_size;
    const float l0 = s_l[2 * tig];
    const float l1 = s_l[2 * tig + 1];
    const float inv0 = n0_used && l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float inv1 = n1_used && l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const int64_t qh0 = kv_head * group_size + g0 + 2 * tig;
    const int64_t qh1 = qh0 + 1;
#pragma unroll
    for (int s = 0; s < kAccTiles; ++s) {
        const int t = warp + s * kAttendWarps;
        if (t >= kDimTiles)
            continue;
        const int d0 = t * 16;
        float* dst0;
        float* dst1;
        if (num_splits == 1) {
            dst0 = out + (tok * n_q_heads + qh0) * HeadDim + d0;
            dst1 = out + (tok * n_q_heads + qh1) * HeadDim + d0;
        } else {
            const int64_t slot0 = (int64_t(split_id) * n_tokens + tok) * n_q_heads + qh0;
            dst0 = partial_out + slot0 * HeadDim + d0;
            dst1 = dst0 + HeadDim;
        }
        if (n0_used) {
            dst0[gid] = acc[s].x[0] * inv0;
            dst0[gid + 8] = acc[s].x[2] * inv0;
        }
        if (n1_used) {
            dst1[gid] = acc[s].x[1] * inv1;
            dst1[gid + 8] = acc[s].x[3] * inv1;
        }
    }
    if (num_splits > 1 && tid < kTcMmaHeads && g0 + tid < group_size) {
        const int64_t slot = (int64_t(split_id) * n_tokens + tok) * n_q_heads + kv_head * group_size + g0 + tid;
        partial_lse[slot] = s_l[tid] > 0.0f ? (s_m[tid] + logf(s_l[tid])) : neg_inf_f32();
    }
}

__global__ void k_qsa_merge_splitk(const float* partial_out, const float* partial_lse, float* out, int64_t n_tokens,
                                   int64_t n_q_heads, int64_t head_dim, int num_splits) {
    const int64_t tok = int64_t(blockIdx.x);
    const int64_t q_head = int64_t(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ float smem_lse[kAttendMaxSplits];
    __shared__ float smem_w[kAttendMaxSplits];
    __shared__ float smem_inv_denom;

    if (tid < num_splits) {
        const int64_t slot = (int64_t(tid) * n_tokens + tok) * n_q_heads + q_head;
        smem_lse[tid] = partial_lse[slot];
    }
    __syncthreads();

    if (tid == 0) {
        float lse_max = -1.0e38f;
        bool any = false;
        for (int s = 0; s < num_splits; ++s) {
            if (!is_neg_inf_or_nan(smem_lse[s])) {
                lse_max = any ? fmaxf(lse_max, smem_lse[s]) : smem_lse[s];
                any = true;
            }
        }
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float w = (any && !is_neg_inf_or_nan(smem_lse[s])) ? expf(smem_lse[s] - lse_max) : 0.0f;
            smem_w[s] = w;
            denom += w;
        }
        smem_inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    const float inv_denom = smem_inv_denom;
    float* dst = out + (tok * n_q_heads + q_head) * head_dim;
    for (int64_t d = int64_t(tid); d < head_dim; d += int64_t(blockDim.x)) {
        float acc = 0.0f;
        if (inv_denom > 0.0f) {
            for (int s = 0; s < num_splits; ++s) {
                const float w = smem_w[s];
                if (w > 0.0f) {
                    const int64_t slot = (int64_t(s) * n_tokens + tok) * n_q_heads + q_head;
                    acc = fmaf(w, partial_out[slot * head_dim + d], acc);
                }
            }
        }
        dst[d] = acc * inv_denom;
    }
}

// CTAs per SM the grid builds: kScoreCtasPerSm, capped by the measured occupancy of this instantiation on the current
// device so the launch never claims more blocks per SM than fit.
int score_ctas_per_sm(int64_t idx_dim) {
    const void* fn = nullptr;
    switch (idx_dim) {
    case 16:
        fn = reinterpret_cast<const void*>(&k_qsa_indexer_score<16>);
        break;
    case 32:
        fn = reinterpret_cast<const void*>(&k_qsa_indexer_score<32>);
        break;
    case 64:
        fn = reinterpret_cast<const void*>(&k_qsa_indexer_score<64>);
        break;
    case 128:
        fn = reinterpret_cast<const void*>(&k_qsa_indexer_score<128>);
        break;
    default:
        return kScoreCtasPerSm;
    }
    return std::min(kScoreCtasPerSm, std::max(1, gpu::kernel_occupancy(fn, kScoreBlockSize).blocks_per_sm));
}

void launch_indexer_score(const float* idx_q, const uint16_t* idx_pool_cache, int64_t idx_pool_page_stride,
                          const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                          int64_t page_table_stride, float* scores_out, int64_t n_tokens, int64_t max_blocks,
                          int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t compress_ratio,
                          int64_t skip_if_le_blocks, cudaStream_t stream) {
    if (n_idx_heads <= 0 || n_idx_heads > kScoreHeads)
        fatal("qsa_indexer_score: {} indexer heads are not supported (the kernel carries {} head slots)", n_idx_heads,
              kScoreHeads);
    const int64_t blocks_per_page = page_tokens / compress_ratio;
    const float scale = 1.0f / std::sqrt(float(idx_dim));
    // Persistent grid from the token count and the device only: max_context is a capacity (the decode graphs are
    // captured per bucket), so the block loop stops at the device-side n_visible instead.
    const int64_t n_token_tiles = (n_tokens + kScoreTokens - 1) / kScoreTokens;
    const int64_t target = int64_t(score_ctas_per_sm(idx_dim)) * std::max(1, gpu::current_device_info().sm_count);
    const unsigned grid_x = unsigned(std::min<int64_t>(n_token_tiles, target));
    const unsigned grid_y = unsigned(std::max<int64_t>(1, target / int64_t(grid_x)));
    const dim3 grid(grid_x, grid_y, 1);
    const auto* pool_h = reinterpret_cast<const __half*>(idx_pool_cache);

    switch (idx_dim) {
    case 16:
        k_qsa_indexer_score<16><<<grid, kScoreBlockSize, 0, stream>>>(
            idx_q, pool_h, idx_pool_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_blocks, blocks_per_page, compress_ratio, n_idx_heads, scale, skip_if_le_blocks);
        break;
    case 32:
        k_qsa_indexer_score<32><<<grid, kScoreBlockSize, 0, stream>>>(
            idx_q, pool_h, idx_pool_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_blocks, blocks_per_page, compress_ratio, n_idx_heads, scale, skip_if_le_blocks);
        break;
    case 64:
        k_qsa_indexer_score<64><<<grid, kScoreBlockSize, 0, stream>>>(
            idx_q, pool_h, idx_pool_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_blocks, blocks_per_page, compress_ratio, n_idx_heads, scale, skip_if_le_blocks);
        break;
    case 128:
        k_qsa_indexer_score<128><<<grid, kScoreBlockSize, 0, stream>>>(
            idx_q, pool_h, idx_pool_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_blocks, blocks_per_page, compress_ratio, n_idx_heads, scale, skip_if_le_blocks);
        break;
    default:
        fatal("qsa_indexer_score: unsupported indexer dim {}", idx_dim);
    }
    gpu::check_last_error("qsa_indexer_score");
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Public entry points

Status qsa_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        const gpu::KernelOccupancy occ =
            gpu::kernel_occupancy(reinterpret_cast<const void*>(&k_qsa_indexer_score<128>), kScoreBlockSize, 0);
        const int ctas = std::min(kScoreCtasPerSm, std::max(1, occ.blocks_per_sm));
        log_info("kernels: QSA indexer {} tokens x {} blocks/CTA, {} CTAs/SM", kScoreTokens, kScoreBlocks, ctas);
    });
    return {};
}

void qsa_append_kv(const float* k, const float* v, const float* idx_k_raw, const int32_t* cells,
                   const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, uint16_t* k_cache,
                   int64_t k_page_stride, uint16_t* v_cache, int64_t v_page_stride, uint16_t* idx_raw_cache,
                   int64_t idx_raw_page_stride, int64_t n_tokens, int64_t page_tokens, int64_t n_kv_heads,
                   int64_t head_dim, int64_t idx_dim, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0)
        fatal("qsa_append_kv: invalid geometry (page_tokens={}, n_kv_heads={}, head_dim={})", page_tokens, n_kv_heads,
              head_dim);

    const int64_t kv_elems = n_kv_heads * head_dim;
    k_qsa_append_kv<<<unsigned(n_tokens), kAppendBlockSize, 0, stream>>>(
        k, v, idx_k_raw, cells, seq_ids, page_table, page_table_stride, reinterpret_cast<__half*>(k_cache),
        k_page_stride, reinterpret_cast<__half*>(v_cache), v_page_stride, reinterpret_cast<__half*>(idx_raw_cache),
        idx_raw_page_stride, page_tokens, kv_elems, idx_dim);
    gpu::check_last_error("qsa_append_kv");
}

void qsa_pool_keys(const uint16_t* idx_raw_cache, int64_t idx_raw_page_stride, const float* k_norm_gamma, float eps,
                   int64_t rope_dims, float freq_base, const int32_t* cells, const int32_t* seq_ids,
                   const int32_t* page_table, int64_t page_table_stride, uint16_t* idx_pool_cache,
                   int64_t idx_pool_page_stride, int64_t n_tokens, int64_t page_tokens, int64_t idx_dim,
                   int64_t compress_ratio, const int32_t* pool_pos, int64_t pool_pos_stride, const int32_t* sections,
                   cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || idx_dim <= 0 || compress_ratio <= 0 || page_tokens % compress_ratio != 0)
        fatal("qsa_pool_keys: invalid geometry (page_tokens={}, idx_dim={}, compress_ratio={})", page_tokens, idx_dim,
              compress_ratio);
    if (rope_dims <= 0 || (rope_dims & 1) != 0 || rope_dims > idx_dim)
        fatal("qsa_pool_keys: rope_dims ({}) must be even and in (0, {}]", rope_dims, idx_dim);
    if (freq_base <= 0.0f)
        fatal("qsa_pool_keys: freq_base ({}) must be positive", freq_base);
    MropeSections sec{};
    if (pool_pos != nullptr) {
        if (sections == nullptr || pool_pos_stride <= 0)
            fatal("qsa_pool_keys: pooled positions need sections and a positive stride");
        sec = {sections[0], sections[1], sections[2], sections[3]};
        if (sec.t < 0 || sec.y < 0 || sec.x < 0 || sec.z < 0 || sec.t + sec.y + sec.x + sec.z != rope_dims / 2)
            fatal("qsa_pool_keys: sections {{ {}, {}, {}, {} }} must be non-negative and sum to rope_dims / 2 ({})",
                  sec.t, sec.y, sec.x, sec.z, rope_dims / 2);
    }

    const int block_x = std::min(kPoolMaxBlockSize, AM_PAD(int(idx_dim), WARP_SIZE));
    const int n_warps = block_x / WARP_SIZE;
    const size_t smem_bytes = size_t(n_warps + idx_dim) * sizeof(float);
    const int half_rope = int(rope_dims / 2);
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dims));

    k_qsa_pool_keys<<<unsigned(n_tokens), block_x, smem_bytes, stream>>>(
        reinterpret_cast<const __half*>(idx_raw_cache), idx_raw_page_stride, k_norm_gamma, eps, half_rope, theta_scale,
        cells, pool_pos, pool_pos_stride, sec, seq_ids, page_table, page_table_stride,
        reinterpret_cast<__half*>(idx_pool_cache), idx_pool_page_stride, page_tokens, idx_dim, compress_ratio);
    gpu::check_last_error("qsa_pool_keys");
}

void qsa_indexer_score(const float* idx_q, const uint16_t* idx_pool_cache, int64_t idx_pool_page_stride,
                       const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                       int64_t page_table_stride, float* scores_out, int64_t n_tokens, int64_t max_blocks,
                       int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t compress_ratio,
                       cudaStream_t stream) {
    if (n_tokens <= 0 || max_blocks <= 0)
        return;
    if (page_tokens <= 0 || n_idx_heads <= 0 || idx_dim <= 0 || compress_ratio <= 0 ||
        page_tokens % compress_ratio != 0)
        fatal("qsa_indexer_score: invalid geometry");

    launch_indexer_score(idx_q, idx_pool_cache, idx_pool_page_stride, cells, seq_ids, page_table, page_table_stride,
                         scores_out, n_tokens, max_blocks, page_tokens, n_idx_heads, idx_dim, compress_ratio, 0,
                         stream);
}

size_t qsa_indexer_workspace_bytes(int64_t n_tokens, int64_t max_context, int64_t compress_ratio, int64_t top_k) {
    if (n_tokens <= 0 || max_context <= 0)
        return 0;
    if (compress_ratio <= 0 || top_k <= 0 || top_k % compress_ratio != 0)
        fatal("qsa_indexer_workspace_bytes: invalid compress_ratio ({}) or top_k ({})", compress_ratio, top_k);

    const int64_t n_sel_max = top_k + compress_ratio - 1;
    if (max_context <= n_sel_max)
        return 0;

    const int64_t max_blocks = max_context / compress_ratio;
    const size_t row_bytes = size_t(max_blocks) * sizeof(float);
    if (row_bytes > kMaxIndexerWorkspaceBytes / size_t(n_tokens))
        return align_up(std::max(row_bytes, kMaxIndexerWorkspaceBytes), kWorkspaceAlign);
    return align_up(size_t(n_tokens) * row_bytes, kWorkspaceAlign);
}

void qsa_indexer_select(const float* idx_q, const uint16_t* idx_pool_cache, int64_t idx_pool_page_stride,
                        const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                        int64_t page_table_stride, int32_t* sel_pos_out, int32_t* sel_count_out, int64_t n_tokens,
                        int64_t max_context, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                        int64_t compress_ratio, int64_t top_k, Workspace ws, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || n_idx_heads <= 0 || idx_dim <= 0 || compress_ratio <= 0 || top_k <= 0 ||
        page_tokens % compress_ratio != 0 || top_k % compress_ratio != 0)
        fatal("qsa_indexer_select: invalid geometry");

    const int64_t n_top_blocks = top_k / compress_ratio;
    const int64_t n_sel_max = top_k + compress_ratio - 1;

    if (max_context <= n_sel_max) {
        k_qsa_fast_select<<<unsigned(n_tokens), kRadixBlockSize, 0, stream>>>(cells, sel_pos_out, sel_count_out,
                                                                              n_sel_max);
        gpu::check_last_error("qsa_fast_select");
        return;
    }

    const int64_t max_blocks = max_context / compress_ratio;
    const size_t row_bytes = size_t(max_blocks) * sizeof(float);
    if (ws.data == nullptr || ws.bytes < row_bytes)
        fatal("qsa_indexer_select: workspace ({} B) smaller than one score row ({} B)", ws.bytes, row_bytes);

    const int64_t chunk_tokens = std::min<int64_t>(n_tokens, int64_t(ws.bytes / row_bytes));
    auto* scores_buf = static_cast<float*>(ws.data);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk_tokens) {
        const int64_t ct = std::min<int64_t>(chunk_tokens, n_tokens - t0);
        const float* q_chunk = idx_q + t0 * n_idx_heads * idx_dim;
        const int32_t* cell_chunk = cells + t0;
        const int32_t* seq_chunk = seq_ids != nullptr ? seq_ids + t0 : nullptr;

        launch_indexer_score(q_chunk, idx_pool_cache, idx_pool_page_stride, cell_chunk, seq_chunk, page_table,
                             page_table_stride, scores_buf, ct, max_blocks, page_tokens, n_idx_heads, idx_dim,
                             compress_ratio, n_top_blocks, stream);

        k_qsa_radix_topk_expand<<<unsigned(ct), kRadixBlockSize, 0, stream>>>(
            scores_buf, cell_chunk, sel_pos_out + t0 * n_sel_max, sel_count_out + t0, max_blocks, n_top_blocks,
            compress_ratio, n_sel_max);
        gpu::check_last_error("qsa_radix_topk_expand");
    }
}

// The tensor-core kernel needs Ampere's m16n8k16 f16 MMA. Host code must answer the same question for compiles and
// devices that do not have it, so the gate is the compiled arch list, not just the device's compute capability.
bool qsa_attend_tensor_core_supported() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10) >= CC_AMPERE;
}

size_t qsa_attend_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                  int64_t n_sel_max) {
    if (n_tokens <= 0 || n_sel_max <= 0)
        return 0;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0 || head_dim <= 0)
        fatal("qsa_attend_workspace_bytes: invalid geometry");

    const int num_splits = choose_num_splits(n_tokens, n_kv_heads, n_sel_max);
    if (num_splits <= 1)
        return 0;

    const size_t slots = size_t(num_splits) * size_t(n_tokens) * size_t(n_q_heads);
    const size_t partial_out_bytes = align_up(slots * size_t(head_dim) * sizeof(float), kWorkspaceAlign);
    const size_t partial_lse_bytes = align_up(slots * sizeof(float), kWorkspaceAlign);
    return partial_out_bytes + partial_lse_bytes;
}

void qsa_attend_sparse(const float* q, int64_t q_token_stride, int64_t q_head_stride, const uint16_t* k_cache,
                       int64_t k_page_stride, const uint16_t* v_cache, int64_t v_page_stride, const int32_t* sel_pos,
                       const int32_t* sel_count, const int32_t* seq_ids, const int32_t* page_table,
                       int64_t page_table_stride, float* out, int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens,
                       int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim, float scale, Workspace ws,
                       cudaStream_t stream, AttendPath path) {
    if (n_tokens <= 0)
        return;
    if (n_sel_max <= 0 || page_tokens <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0)
        fatal("qsa_attend_sparse: invalid geometry");
    if (head_dim != 64 && head_dim != 128 && head_dim != 256)
        fatal("qsa_attend_sparse: unsupported head_dim {} (supported: 64, 128, 256)", head_dim);
    if (((uintptr_t(k_cache) | uintptr_t(v_cache)) & 15u) != 0 || (k_page_stride & 7) != 0 || (v_page_stride & 7) != 0)
        fatal("qsa_attend_sparse: k_cache/v_cache base and page strides must be 16-byte aligned");

    if (q_head_stride == 0)
        q_head_stride = head_dim;
    if (q_token_stride == 0)
        q_token_stride = n_q_heads * q_head_stride;
    if (scale <= 0.0f)
        scale = 1.0f / std::sqrt(float(head_dim));

    const int64_t group_size = n_q_heads / n_kv_heads;
    const int64_t group_blocks = (group_size + 7) / 8;
    const int num_splits = choose_num_splits(n_tokens, n_kv_heads, n_sel_max);

    float* partial_out = nullptr;
    float* partial_lse = nullptr;
    if (num_splits > 1) {
        const size_t slots = size_t(num_splits) * size_t(n_tokens) * size_t(n_q_heads);
        const size_t partial_out_bytes = align_up(slots * size_t(head_dim) * sizeof(float), kWorkspaceAlign);
        const size_t need = partial_out_bytes + align_up(slots * sizeof(float), kWorkspaceAlign);
        if (ws.data == nullptr || ws.bytes < need)
            fatal("qsa_attend_sparse: workspace ({} B) smaller than required ({} B)", ws.bytes, need);
        partial_out = static_cast<float*>(ws.data);
        partial_lse = reinterpret_cast<float*>(static_cast<char*>(ws.data) + partial_out_bytes);
    }

    const dim3 grid(unsigned(n_tokens), unsigned(n_kv_heads * group_blocks), unsigned(num_splits));
    const dim3 tc_block(unsigned(WARP_SIZE), unsigned(kAttendWarps));
    const auto* kh = reinterpret_cast<const __half*>(k_cache);
    const auto* vh = reinterpret_cast<const __half*>(v_cache);
    const bool want_tc =
        path == AttendPath::tensor_core || (path == AttendPath::auto_select && n_tokens >= kQsaAttendTcMinTokens);
    // Forcing the tensor-core path on a pre-Ampere device still runs the SIMT kernel: there is no f16 MMA there.
    const bool use_tc = want_tc && qsa_attend_tensor_core_supported();

    if (use_tc) {
        switch (head_dim) {
        case 64:
            k_qsa_attend_tc<64><<<grid, tc_block, 0, stream>>>(
                q, q_token_stride, q_head_stride, kh, k_page_stride, vh, v_page_stride, sel_pos, sel_count, seq_ids,
                page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        case 128:
            k_qsa_attend_tc<128><<<grid, tc_block, 0, stream>>>(
                q, q_token_stride, q_head_stride, kh, k_page_stride, vh, v_page_stride, sel_pos, sel_count, seq_ids,
                page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        case 256:
            k_qsa_attend_tc<256><<<grid, tc_block, 0, stream>>>(
                q, q_token_stride, q_head_stride, kh, k_page_stride, vh, v_page_stride, sel_pos, sel_count, seq_ids,
                page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        }
        gpu::check_last_error("qsa_attend_tc");
    } else {
        switch (head_dim) {
        case 64:
            k_qsa_attend_splitk<64><<<grid, kAttendBlockSize, 0, stream>>>(
                q, q_token_stride, q_head_stride, kh, k_page_stride, vh, v_page_stride, sel_pos, sel_count, seq_ids,
                page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        case 128:
            k_qsa_attend_splitk<128><<<grid, kAttendBlockSize, 0, stream>>>(
                q, q_token_stride, q_head_stride, kh, k_page_stride, vh, v_page_stride, sel_pos, sel_count, seq_ids,
                page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        case 256:
            k_qsa_attend_splitk<256><<<grid, kAttendBlockSize, 0, stream>>>(
                q, q_token_stride, q_head_stride, kh, k_page_stride, vh, v_page_stride, sel_pos, sel_count, seq_ids,
                page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        }
        gpu::check_last_error("qsa_attend_splitk");
    }

    if (num_splits > 1) {
        const dim3 merge_grid(unsigned(n_tokens), unsigned(n_q_heads), 1);
        const int merge_block = std::min(256, std::max(num_splits, AM_PAD(int(head_dim), WARP_SIZE)));
        k_qsa_merge_splitk<<<merge_grid, merge_block, 0, stream>>>(partial_out, partial_lse, out, n_tokens, n_q_heads,
                                                                   head_dim, num_splits);
        gpu::check_last_error("qsa_merge_splitk");
    }
}

namespace {

__global__ void k_kv_tier_mirror(const uint16_t* __restrict__ k_host, int64_t k_page_stride,
                                 const uint16_t* __restrict__ v_host, int64_t v_page_stride,
                                 const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
                                 const int32_t* __restrict__ page_table, int64_t page_table_stride,
                                 const int32_t* __restrict__ block_to_slot, uint16_t* __restrict__ k_vram,
                                 uint16_t* __restrict__ v_vram, int64_t page_tokens, int64_t compress_ratio,
                                 int64_t tok_elems) {
    const int64_t t = int64_t(blockIdx.x);
    const int64_t cell = int64_t(cells[t]);
    const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[t]) : 0;
    const int64_t lp = cell / page_tokens;
    const int64_t in_page = cell % page_tokens;
    const int64_t pp = int64_t(page_table[seq * page_table_stride + lp]);
    const int64_t blocks_per_page = page_tokens / compress_ratio;
    const int64_t b = pp * blocks_per_page + in_page / compress_ratio;
    const int32_t slot = block_to_slot[b];
    if (slot < 0)
        return;
    const int64_t tok_in_block = in_page % compress_ratio;
    const uint16_t* ks = k_host + pp * k_page_stride + in_page * tok_elems;
    const uint16_t* vs = v_host + pp * v_page_stride + in_page * tok_elems;
    uint16_t* kd = k_vram + (int64_t(slot) * compress_ratio + tok_in_block) * tok_elems;
    uint16_t* vd = v_vram + (int64_t(slot) * compress_ratio + tok_in_block) * tok_elems;
    const int64_t n_u4 = tok_elems / 8;
    const auto* ks4 = reinterpret_cast<const uint4*>(ks);
    const auto* vs4 = reinterpret_cast<const uint4*>(vs);
    auto* kd4 = reinterpret_cast<uint4*>(kd);
    auto* vd4 = reinterpret_cast<uint4*>(vd);
    for (int64_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        kd4[i] = ks4[i];
        vd4[i] = vs4[i];
    }
}

__global__ void k_kv_tier_resolve(
    const uint16_t* __restrict__ k_host, int64_t k_page_stride, const uint16_t* __restrict__ v_host,
    int64_t v_page_stride, const int32_t* __restrict__ sel_pos, const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ page_table, int64_t page_table_stride, int32_t* __restrict__ block_to_slot,
    int32_t* __restrict__ slot_block, int32_t* __restrict__ slot_stamp, int32_t* __restrict__ slot_ref,
    int32_t* __restrict__ ctl, int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot,
    uint16_t* __restrict__ k_vram, uint16_t* __restrict__ v_vram, int32_t* __restrict__ sel_pos_cache, int64_t n_tokens,
    int64_t n_sel_max, int64_t page_tokens, int64_t compress_ratio, int64_t n_cache_slots, int64_t tok_elems) {
    __shared__ int32_t s_nmiss;
    __shared__ int32_t s_epoch;
    if (threadIdx.x == 0) {
        s_nmiss = 0;
        s_epoch = ctl[0] + 1;
        ctl[0] = s_epoch;
    }
    __syncthreads();
    const int32_t epoch = s_epoch;
    const int64_t blocks_per_page = page_tokens / compress_ratio;

    // 1. Lookup every selected block; stamp hits and claim misses once.
    for (int64_t r = 0; r < n_tokens; ++r) {
        const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[r]) : 0;
        const int32_t* row = sel_pos + r * n_sel_max;
        for (int64_t i = threadIdx.x; i < n_sel_max; i += blockDim.x) {
            const int32_t pos = row[i];
            if (pos < 0)
                continue;
            const int64_t pp = int64_t(page_table[seq * page_table_stride + pos / page_tokens]);
            const int64_t b = pp * blocks_per_page + (pos % page_tokens) / compress_ratio;
            const int32_t s = block_to_slot[b];
            if (s >= 0) {
                slot_stamp[s] = epoch;
                slot_ref[s] = 1;
            } else if (s == -1) {
                if (atomicCAS(&block_to_slot[b], -1, -2) == -1) {
                    const int32_t m = atomicAdd(&s_nmiss, 1);
                    if (m < int32_t(n_cache_slots))
                        miss_block[m] = int32_t(b);
                }
            }
        }
    }
    __syncthreads();

    const int32_t nmiss = min(s_nmiss, int32_t(n_cache_slots));
    // 2. CLOCK sweep for victims (thread 0, only when misses > 0).
    if (nmiss > 0 && threadIdx.x == 0) {
        int32_t hand = ctl[1];
        for (int32_t m = 0; m < nmiss; ++m) {
            int32_t victim = -1;
            for (int64_t tries = 0; tries < 2 * n_cache_slots + 1; ++tries) {
                const int32_t h = hand;
                hand = (h + 1 < int32_t(n_cache_slots)) ? (h + 1) : 0;
                if (slot_stamp[h] == epoch)
                    continue;
                if (slot_ref[h] == 0) {
                    victim = h;
                    break;
                }
                slot_ref[h] = 0;
            }
            if (victim < 0) {
                victim = hand;
                hand = (hand + 1 < int32_t(n_cache_slots)) ? (hand + 1) : 0;
            }
            const int32_t old_b = slot_block[victim];
            if (old_b >= 0)
                block_to_slot[old_b] = -1;
            const int32_t b = miss_block[m];
            block_to_slot[b] = victim;
            slot_block[victim] = b;
            slot_stamp[victim] = epoch;
            slot_ref[victim] = 1;
            miss_slot[m] = victim;
        }
        ctl[1] = hand;
    }
    __syncthreads();

    // 3. Vectorized zero-copy H2D fetch of missed 4-token blocks.
    if (nmiss > 0) {
        const int64_t block_elems = compress_ratio * tok_elems;
        const int64_t block_u4 = block_elems / 8;
        const int64_t total_u4 = int64_t(nmiss) * block_u4;
        for (int64_t idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
            const int64_t m = idx / block_u4;
            const int64_t off = idx % block_u4;
            const int64_t b = int64_t(miss_block[m]);
            const int64_t s = int64_t(miss_slot[m]);
            const int64_t pp = b / blocks_per_page;
            const int64_t bi = b % blocks_per_page;
            const auto* ks4 = reinterpret_cast<const uint4*>(k_host + pp * k_page_stride + bi * block_elems);
            const auto* vs4 = reinterpret_cast<const uint4*>(v_host + pp * v_page_stride + bi * block_elems);
            auto* kd4 = reinterpret_cast<uint4*>(k_vram + s * block_elems);
            auto* vd4 = reinterpret_cast<uint4*>(v_vram + s * block_elems);
            kd4[off] = ks4[off];
            vd4[off] = vs4[off];
        }
    }
    __syncthreads();

    // 4. Rewrite selection into flat VRAM cache token positions.
    for (int64_t r = 0; r < n_tokens; ++r) {
        const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[r]) : 0;
        const int32_t* row = sel_pos + r * n_sel_max;
        int32_t* dst = sel_pos_cache + r * n_sel_max;
        for (int64_t i = threadIdx.x; i < n_sel_max; i += blockDim.x) {
            const int32_t pos = row[i];
            if (pos < 0) {
                dst[i] = -1;
            } else {
                const int64_t pp = int64_t(page_table[seq * page_table_stride + pos / page_tokens]);
                const int64_t b = pp * blocks_per_page + (pos % page_tokens) / compress_ratio;
                const int32_t s = block_to_slot[b];
                dst[i] = s >= 0 ? (s * int32_t(compress_ratio) + (pos % int32_t(compress_ratio))) : -1;
            }
        }
    }
}

__global__ void k_kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* __restrict__ block_to_slot,
                                          int32_t* __restrict__ slot_block) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= blocks_per_page)
        return;
    const int64_t b = int64_t(page) * blocks_per_page + i;
    const int32_t s = block_to_slot[b];
    if (s >= 0) {
        block_to_slot[b] = -1;
        slot_block[s] = -1;
    }
}

} // namespace

void qsa_kv_tier_mirror(const uint16_t* k_host, int64_t k_page_stride, const uint16_t* v_host, int64_t v_page_stride,
                        const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                        int64_t page_table_stride, const int32_t* block_to_slot, uint16_t* k_vram, uint16_t* v_vram,
                        int64_t n_tokens, int64_t page_tokens, int64_t compress_ratio, int64_t n_kv_heads,
                        int64_t head_dim, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const int64_t tok_elems = n_kv_heads * head_dim;
    k_kv_tier_mirror<<<unsigned(n_tokens), 128, 0, stream>>>(k_host, k_page_stride, v_host, v_page_stride, cells,
                                                             seq_ids, page_table, page_table_stride, block_to_slot,
                                                             k_vram, v_vram, page_tokens, compress_ratio, tok_elems);
    gpu::check_last_error("qsa_kv_tier_mirror");
}

void qsa_kv_tier_resolve(const uint16_t* k_host, int64_t k_page_stride, const uint16_t* v_host, int64_t v_page_stride,
                         const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                         int64_t page_table_stride, int32_t* block_to_slot, int32_t* slot_block, int32_t* slot_stamp,
                         int32_t* slot_ref, int32_t* ctl, int32_t* miss_block, int32_t* miss_slot, uint16_t* k_vram,
                         uint16_t* v_vram, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max,
                         int64_t page_tokens, int64_t compress_ratio, int64_t n_cache_slots, int64_t n_kv_heads,
                         int64_t head_dim, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const int64_t tok_elems = n_kv_heads * head_dim;
    k_kv_tier_resolve<<<1, 512, 0, stream>>>(k_host, k_page_stride, v_host, v_page_stride, sel_pos, seq_ids, page_table,
                                             page_table_stride, block_to_slot, slot_block, slot_stamp, slot_ref, ctl,
                                             miss_block, miss_slot, k_vram, v_vram, sel_pos_cache, n_tokens, n_sel_max,
                                             page_tokens, compress_ratio, n_cache_slots, tok_elems);
    gpu::check_last_error("qsa_kv_tier_resolve");
}

void qsa_kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* block_to_slot, int32_t* slot_block,
                                 cudaStream_t stream) {
    if (page < 0 || blocks_per_page <= 0)
        return;
    const unsigned blocks = unsigned((blocks_per_page + 127) / 128);
    k_kv_tier_invalidate_page<<<blocks, 128, 0, stream>>>(page, blocks_per_page, block_to_slot, slot_block);
    gpu::check_last_error("qsa_kv_tier_invalidate_page");
}

} // namespace am::kernels
