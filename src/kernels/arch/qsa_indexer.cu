#include "gpu/memory.h"
#include "kernels/arch/qsa_internal.cuh"
#include "kernels/arch/rope_mrope.cuh"
#include "kernels/quant/mma.cuh"

#include <mutex>

namespace am::kernels {

using namespace qsa_detail;

namespace {

__global__ void k_qsa_append_kv(const float* k, const float* v, const float* idx_k_raw, const int32_t* cells,
                                const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                                __half* k_cache, int64_t k_page_stride, __half* v_cache, int64_t v_page_stride,
                                __half* idx_raw_cache, int64_t idx_raw_page_stride, int64_t page_tokens,
                                int64_t kv_elems, int64_t idx_dim, const int32_t* tier_block_to_slot,
                                __half* tier_k_vram, __half* tier_v_vram, int64_t compress_ratio) {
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

    __half* km_dst = nullptr;
    __half* vm_dst = nullptr;
    if (tier_block_to_slot != nullptr && compress_ratio > 0) {
        const int64_t b = pp * (page_tokens / compress_ratio) + off / compress_ratio;
        const int32_t slot = tier_block_to_slot[b];
        if (slot >= 0) {
            const int64_t tok_in_block = off % compress_ratio;
            km_dst = tier_k_vram + (int64_t(slot) * compress_ratio + tok_in_block) * kv_elems;
            vm_dst = tier_v_vram + (int64_t(slot) * compress_ratio + tok_in_block) * kv_elems;
        }
    }

    for (int64_t i = int64_t(threadIdx.x); i < kv_elems; i += int64_t(blockDim.x)) {
        const __half kh = __float2half(k_src[i]);
        const __half vh = __float2half(v_src[i]);
        k_dst[i] = kh;
        v_dst[i] = vh;
        if (km_dst != nullptr) {
            km_dst[i] = kh;
            vm_dst[i] = vh;
        }
    }

    if (idx_k_raw != nullptr && idx_raw_cache != nullptr && idx_dim > 0) {
        const float* idx_src = idx_k_raw + tok * idx_dim;
        __half* idx_dst = idx_raw_cache + pp * idx_raw_page_stride + off * idx_dim;
        for (int64_t i = int64_t(threadIdx.x); i < idx_dim; i += int64_t(blockDim.x))
            idx_dst[i] = __float2half(idx_src[i]);
    }
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

__global__ void k_qsa_append_kv_q8_0(const float* k, const float* v, const float* idx_k_raw, const int32_t* cells,
                                     const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                                     uint8_t* k_cache, int64_t k_page_stride_bytes, uint8_t* v_cache,
                                     int64_t v_page_stride_bytes, __half* idx_raw_cache, int64_t idx_raw_page_stride,
                                     int64_t page_tokens, int64_t n_kv_heads, int64_t head_dim, int64_t row_bytes,
                                     int64_t idx_dim, const int32_t* tier_block_to_slot, uint8_t* tier_k_vram,
                                     uint8_t* tier_v_vram, int64_t compress_ratio) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t lp = int64_t(cell) / page_tokens;
    const int64_t off = int64_t(cell) % page_tokens;
    const int64_t pp = int64_t(page_table[int64_t(seq) * page_table_stride + lp]);

    const int64_t kv_elems = n_kv_heads * head_dim;
    const int64_t tok_bytes = n_kv_heads * row_bytes;
    const float* k_src = k + tok * kv_elems;
    const float* v_src = v + tok * kv_elems;
    uint8_t* k_tok_dst = k_cache + pp * k_page_stride_bytes + off * tok_bytes;
    uint8_t* v_tok_dst = v_cache + pp * v_page_stride_bytes + off * tok_bytes;

    uint8_t* km_tok_dst = nullptr;
    uint8_t* vm_tok_dst = nullptr;
    if (tier_block_to_slot != nullptr && compress_ratio > 0) {
        const int64_t b = pp * (page_tokens / compress_ratio) + off / compress_ratio;
        const int32_t slot = tier_block_to_slot[b];
        if (slot >= 0) {
            const int64_t tok_in_block = off % compress_ratio;
            km_tok_dst = tier_k_vram + (int64_t(slot) * compress_ratio + tok_in_block) * tok_bytes;
            vm_tok_dst = tier_v_vram + (int64_t(slot) * compress_ratio + tok_in_block) * tok_bytes;
        }
    }

    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int n_warps = int(blockDim.x) / WARP_SIZE;
    const int64_t groups_per_head = head_dim / kKvQ8GroupSize;
    const int64_t total_groups = n_kv_heads * groups_per_head;

    for (int64_t g = int64_t(warp); g < total_groups; g += int64_t(n_warps)) {
        const int64_t h = g / groups_per_head;
        const int64_t gh = g % groups_per_head;

        constexpr float kHalfMax = 65504.0f;
        const float kv = k_src[g * kKvQ8GroupSize + lane];
        const float k_amax = warp_max_f32(fabsf(kv));
        const __half k_dh = __float2half(fminf(k_amax / 127.0f, kHalfMax));
        const float k_df = __half2float(k_dh);
        const float k_inv = k_df != 0.0f ? (1.0f / k_df) : 0.0f;
        const int8_t kq = int8_t(max(-127, min(127, __float2int_rn(kv * k_inv))));

        uint8_t* k_row = k_tok_dst + h * row_bytes;
        reinterpret_cast<int8_t*>(k_row)[gh * kKvQ8GroupSize + lane] = kq;
        if (lane == 0)
            reinterpret_cast<__half*>(k_row + head_dim)[gh] = k_dh;
        if (km_tok_dst != nullptr) {
            uint8_t* km_row = km_tok_dst + h * row_bytes;
            reinterpret_cast<int8_t*>(km_row)[gh * kKvQ8GroupSize + lane] = kq;
            if (lane == 0)
                reinterpret_cast<__half*>(km_row + head_dim)[gh] = k_dh;
        }

        const float vv = v_src[g * kKvQ8GroupSize + lane];
        const float v_amax = warp_max_f32(fabsf(vv));
        const __half v_dh = __float2half(fminf(v_amax / 127.0f, kHalfMax));
        const float v_df = __half2float(v_dh);
        const float v_inv = v_df != 0.0f ? (1.0f / v_df) : 0.0f;
        const int8_t vq = int8_t(max(-127, min(127, __float2int_rn(vv * v_inv))));

        uint8_t* v_row = v_tok_dst + h * row_bytes;
        reinterpret_cast<int8_t*>(v_row)[gh * kKvQ8GroupSize + lane] = vq;
        if (lane == 0)
            reinterpret_cast<__half*>(v_row + head_dim)[gh] = v_dh;
        if (vm_tok_dst != nullptr) {
            uint8_t* vm_row = vm_tok_dst + h * row_bytes;
            reinterpret_cast<int8_t*>(vm_row)[gh * kKvQ8GroupSize + lane] = vq;
            if (lane == 0)
                reinterpret_cast<__half*>(vm_row + head_dim)[gh] = v_dh;
        }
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
// before adding: a 1-ulp difference, inside the accepted fp32 reassociation.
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
// 3b. Ampere+ F16 tensor-core indexer score (IdxDim == 128, n_idx_heads <= 4, uniform seq_ids == nullptr)

constexpr int kTcScoreTokens = 16; // 16 tokens x 4 heads = 64 Q-rows (4 tokens / 16 rows per warp)
constexpr int kTcScoreBlocks = 64; // 64 pooled K-blocks per tile
constexpr int kTcScoreWarps = 4;
constexpr int kTcScoreBlockSize = kTcScoreWarps * WARP_SIZE;

#ifdef CP_ASYNC_AVAILABLE
__device__ __forceinline__ void idx_cp_async_16(void* dst, const void* src) {
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(d), "l"(src));
}
__device__ __forceinline__ void idx_cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int kPending>
__device__ __forceinline__ void idx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" : : "n"(kPending));
}
#else
__device__ __forceinline__ void idx_cp_async_16(void* dst, const void* src) {
    *static_cast<uint4*>(dst) = *static_cast<const uint4*>(src);
}
__device__ __forceinline__ void idx_cp_async_commit() {}
template <int kPending>
__device__ __forceinline__ void idx_cp_async_wait() {}
#endif

__global__ void __launch_bounds__(kTcScoreBlockSize, 2)
    k_qsa_indexer_score_tc(const float* __restrict__ idx_q, const __half* __restrict__ idx_pool_cache,
                           int64_t idx_pool_page_stride, const int32_t* __restrict__ cells,
                           const int32_t* __restrict__ page_table, float* __restrict__ scores_out, int64_t n_tokens,
                           int64_t max_blocks, int64_t blocks_per_page, int64_t compress_ratio, int64_t n_idx_heads,
                           float scale, int64_t skip_if_le_blocks) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)idx_q, (void)idx_pool_cache, (void)idx_pool_page_stride, (void)cells, (void)page_table, (void)scores_out,
        (void)n_tokens, (void)max_blocks, (void)blocks_per_page, (void)compress_ratio, (void)n_idx_heads, (void)scale,
        (void)skip_if_le_blocks;
    NO_DEVICE_CODE;
#else
    constexpr int kDim = 128;
    constexpr int kDTiles = kDim / 16;   // 8
    constexpr int kDStr = kDim + 8;      // 136 halfs -> 16B aligned, 0 ldmatrix bank conflicts
    constexpr int kDH2 = kDStr / 2;      // 68 half2
    constexpr int kVec4D = kDim / 4;     // 32 float4s per Q row

    // Double-buffered K [2][64][136] (34 KiB); reused once per token tile to stage Q_hi (buf 0) and Q_lo (buf 1).
    __shared__ __align__(16) __half s_k[2][kTcScoreBlocks][kDStr];
    __shared__ int32_t s_nv[kTcScoreTokens];

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int n_heads = int(n_idx_heads);

    const auto* k0h2 = reinterpret_cast<const __half2*>(s_k[0]);
    const auto* k1h2 = reinterpret_cast<const __half2*>(s_k[1]);

    const int64_t token_tile_step = int64_t(gridDim.x);
    const int64_t block_tile_step = int64_t(gridDim.y);
    const int64_t n_token_tiles = (n_tokens + kTcScoreTokens - 1) / kTcScoreTokens;

    for (int64_t ti = int64_t(blockIdx.x); ti < n_token_tiles; ti += token_tile_step) {
        const int64_t t0 = ti * kTcScoreTokens;

        if (tid < kTcScoreTokens) {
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
#pragma unroll
        for (int i = 0; i < kTcScoreTokens; ++i)
            max_nv = max_nv > s_nv[i] ? max_nv : s_nv[i];
        if (max_nv <= 0) {
            __syncthreads();
            continue;
        }
        const int64_t n_block_tiles = (int64_t(max_nv) + kTcScoreBlocks - 1) / kTcScoreBlocks;
        if (int64_t(blockIdx.y) >= n_block_tiles) {
            __syncthreads();
            continue;
        }

        // Stage Q_hi (s_k[0]) and Q_lo (s_k[1]) for all 16 tokens x 4 heads = 64 rows, then load into warp registers.
        for (int idx = tid; idx < kTcScoreTokens * kScoreHeads * kVec4D; idx += kTcScoreBlockSize) {
            const int r = idx / kVec4D;
            const int d4 = idx % kVec4D;
            const int tl = r >> 2;
            const int h = r & 3;
            const int64_t t = t0 + tl;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n_tokens && h < n_heads && s_nv[tl] > 0)
                qv = reinterpret_cast<const float4*>(idx_q + (t * n_heads + h) * kDim)[d4];
            __half h0 = __float2half(qv.x), l0 = __float2half(qv.x - __half2float(h0));
            __half h1 = __float2half(qv.y), l1 = __float2half(qv.y - __half2float(h1));
            __half h2 = __float2half(qv.z), l2 = __float2half(qv.z - __half2float(h2));
            __half h3 = __float2half(qv.w), l3 = __float2half(qv.w - __half2float(h3));
            auto* dst_hi = reinterpret_cast<__half2*>(&s_k[0][r][d4 * 4]);
            auto* dst_lo = reinterpret_cast<__half2*>(&s_k[1][r][d4 * 4]);
            dst_hi[0] = __halves2half2(h0, h1);
            dst_hi[1] = __halves2half2(h2, h3);
            dst_lo[0] = __halves2half2(l0, l1);
            dst_lo[1] = __halves2half2(l2, l3);
        }
        __syncthreads();

        mma::tile<16, 8, __half2> q_hi[kDTiles];
        mma::tile<16, 8, __half2> q_lo[kDTiles];
        const int m0 = warp * 16;
#pragma unroll
        for (int kk = 0; kk < kDTiles; ++kk) {
            mma::load_ldmatrix(q_hi[kk], k0h2 + m0 * kDH2 + kk * 8, kDH2);
            mma::load_ldmatrix(q_lo[kk], k1h2 + m0 * kDH2 + kk * 8, kDH2);
        }
        __syncthreads();

        int32_t warp_max_nv = -1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int32_t v = s_nv[warp * 4 + i];
            warp_max_nv = warp_max_nv > v ? warp_max_nv : v;
        }
        const int tl_lo = warp * 4 + (gid >> 2);
        const int tl_hi = tl_lo + 2;
        const int32_t nv_lo = s_nv[tl_lo];
        const int32_t nv_hi = s_nv[tl_hi];
        const int64_t t_lo = t0 + tl_lo;
        const int64_t t_hi = t0 + tl_hi;

        auto stage_k = [&](int buf, int64_t base) {
            // 2 threads per K-row (128 threads -> 64 rows), 8 x 16B cp.async each; 1 page lookup per thread.
            const int sr = tid >> 1;
            const int sq = tid & 1;
            const int64_t b = min_i64(base + sr, int64_t(max_nv) - 1);
            const int64_t lp = b / blocks_per_page;
            const int64_t pp = int64_t(page_table[lp]);
            const __half* src = idx_pool_cache + pp * idx_pool_page_stride + (b - lp * blocks_per_page) * kDim + sq * 64;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                idx_cp_async_16(&s_k[buf][sr][sq * 64 + j * 8], src + j * 8);
            idx_cp_async_commit();
        };

        int buf = 0;
        stage_k(0, int64_t(blockIdx.y) * kTcScoreBlocks);

        for (int64_t bj = int64_t(blockIdx.y); bj < n_block_tiles; bj += block_tile_step) {
            const int64_t base = bj * kTcScoreBlocks;
            const int64_t next_bj = bj + block_tile_step;
            const bool has_next = next_bj < n_block_tiles;
            if (has_next) {
                stage_k(buf ^ 1, next_bj * kTcScoreBlocks);
                idx_cp_async_wait<1>();
            } else {
                idx_cp_async_wait<0>();
            }
            __syncthreads();

            if (warp_max_nv > base) {
                const __half2* kh2 = buf == 0 ? k0h2 : k1h2;
                for (int nb = 0; nb < 4; ++nb) {
                    const int64_t b0 = base + nb * 16;
                    if (b0 >= warp_max_nv)
                        break;
                    mma::tile<16, 16, float> acc;
#pragma unroll
                    for (int kk = 0; kk < kDTiles; ++kk) {
                        mma::tile<16, 8, __half2> bk;
                        mma::load_ldmatrix(bk, kh2 + (nb * 16) * kDH2 + kk * 8, kDH2);
                        mma::mma(acc, q_hi[kk], bk);
                        mma::mma(acc, q_lo[kk], bk);
                    }
                    // The 4 heads of each (token, block) sit at lanes lane ^ 4 and lane ^ 8: two XOR shuffles reduce
                    // sum_h relu(dot_h) with zero shared memory.
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float r = fmaxf(acc.x[e], 0.0f);
                        r += __shfl_xor_sync(0xffffffffu, r, 4);
                        r += __shfl_xor_sync(0xffffffffu, r, 8);
                        acc.x[e] = r * scale;
                    }
                    if ((gid & 3) == 0) {
                        const int64_t c0 = b0 + 2 * tig;
                        const int64_t c1 = c0 + 1;
                        const int64_t c2 = c0 + 8;
                        const int64_t c3 = c2 + 1;
                        if (nv_lo > b0) {
                            float* row = scores_out + t_lo * max_blocks;
                            if (c0 < nv_lo)
                                row[c0] = acc.x[0];
                            if (c1 < nv_lo)
                                row[c1] = acc.x[1];
                            if (c2 < nv_lo)
                                row[c2] = acc.x[4];
                            if (c3 < nv_lo)
                                row[c3] = acc.x[5];
                        }
                        if (nv_hi > b0) {
                            float* row = scores_out + t_hi * max_blocks;
                            if (c0 < nv_hi)
                                row[c0] = acc.x[2];
                            if (c1 < nv_hi)
                                row[c1] = acc.x[3];
                            if (c2 < nv_hi)
                                row[c2] = acc.x[6];
                            if (c3 < nv_hi)
                                row[c3] = acc.x[7];
                        }
                    }
                }
            }
            __syncthreads();
            buf ^= 1;
        }
    }
#endif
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
// 4b. Multi-CTA exact top-k for small token batches (decode/verify) at long context (> 8K tokens).
// Splits the score scan across 32 CTAs/token using a 12-bit MSB histogram (4096 bins), filters into strictly-greater
// and threshold-bin candidates, then runs exact 10-bit radix + tie-breaking + bitonic sort in shared memory.

constexpr int kTopkBins = 4096; // 12-bit MSB of float_to_monotone(score): bits 31..20
constexpr int kTopkShift = 20;
constexpr int kTopkSplits = 32;
constexpr int kTopkHistThreads = 256;
constexpr int kTopkFinalThreads = 512;
constexpr int kTopkMaxTokens = 8;
constexpr int kTopkMinBlocks = 2048;
constexpr int kTopkMaxOut = 2048;
constexpr int kTopkMetaInts = 8; // [0]=win_bin, [1]=k_eff, [2]=k_rem_bin, [3]=gt_cnt, [4]=eq_cnt

struct TopkScratchLayout {
    size_t hist_meta_stride = 0; // per-token stride in uint32_t for [hist(4096), meta(8)]
    size_t hist_meta_bytes = 0;  // total bytes across ct tokens (zeroed with one memset)
    size_t gt_off = 0;
    size_t gt_stride = 0;        // per-token stride in int32_t
    size_t eq_blk_off = 0;
    size_t eq_key_off = 0;
    size_t eq_stride = 0;        // per-token stride in elements
    size_t total_bytes = 0;
};

TopkScratchLayout compute_topk_scratch(int64_t ct, int64_t max_blocks, int64_t n_top_blocks) {
    TopkScratchLayout l{};
    const size_t hm_one = align_up(size_t(kTopkBins + kTopkMetaInts) * sizeof(uint32_t), kWorkspaceAlign);
    l.hist_meta_stride = hm_one / sizeof(uint32_t);
    l.hist_meta_bytes = size_t(ct) * hm_one;

    const size_t gt_one = align_up(size_t(n_top_blocks) * sizeof(int32_t), kWorkspaceAlign);
    l.gt_off = l.hist_meta_bytes;
    l.gt_stride = gt_one / sizeof(int32_t);

    const size_t eq_one = align_up(size_t(max_blocks) * sizeof(uint32_t), kWorkspaceAlign);
    l.eq_blk_off = l.gt_off + size_t(ct) * gt_one;
    l.eq_key_off = l.eq_blk_off + size_t(ct) * eq_one;
    l.eq_stride = eq_one / sizeof(uint32_t);
    l.total_bytes = l.eq_key_off + size_t(ct) * eq_one;
    return l;
}

__global__ void __launch_bounds__(kTopkHistThreads)
k_qsa_topk_hist(const float* __restrict__ scores, const int32_t* __restrict__ cells, uint32_t* __restrict__ hist_meta,
                size_t hm_stride, int64_t max_blocks, int64_t n_top_blocks, int64_t compress_ratio) {
    const int64_t tok = int64_t(blockIdx.y);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int64_t n_visible = min_i64((int64_t(cell) + 1) / compress_ratio, max_blocks);
    if (n_visible <= n_top_blocks)
        return;

    __shared__ uint32_t s_hist[kTopkBins];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < kTopkBins; i += kTopkHistThreads)
        s_hist[i] = 0u;
    __syncthreads();

    const int64_t split = int64_t(blockIdx.x);
    const int64_t n_splits = int64_t(gridDim.x);
    const int64_t b0 = (split * n_visible) / n_splits;
    const int64_t b1 = ((split + 1) * n_visible) / n_splits;
    const float* score_row = scores + tok * max_blocks;

    for (int64_t b = b0 + tid; b < b1; b += kTopkHistThreads) {
        const uint32_t key = float_to_monotone(score_row[b]);
        if (key != 0u)
            atomicAdd(&s_hist[key >> kTopkShift], 1u);
    }
    __syncthreads();

    uint32_t* g_hist = hist_meta + size_t(tok) * hm_stride;
    for (int i = tid; i < kTopkBins; i += kTopkHistThreads) {
        const uint32_t c = s_hist[i];
        if (c != 0u)
            atomicAdd(&g_hist[i], c);
    }
}

__global__ void __launch_bounds__(kTopkFinalThreads)
k_qsa_topk_threshold(const int32_t* __restrict__ cells, uint32_t* __restrict__ hist_meta, size_t hm_stride,
                     int64_t max_blocks, int64_t n_top_blocks, int64_t compress_ratio) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int64_t n_visible = min_i64((int64_t(cell) + 1) / compress_ratio, max_blocks);
    if (n_visible <= n_top_blocks)
        return;

    constexpr int kWarps = kTopkFinalThreads / WARP_SIZE;
    constexpr int kBinsPerThread = kTopkBins / kTopkFinalThreads; // 8
    __shared__ uint32_t warp_sums[kWarps];
    __shared__ uint32_t warp_offs[kWarps];
    __shared__ uint32_t s_total_valid;

    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    uint32_t* g_hist = hist_meta + size_t(tok) * hm_stride;
    uint32_t* meta = g_hist + kTopkBins;

    // Each thread sums kBinsPerThread contiguous bins in descending order.
    uint32_t local[kBinsPerThread];
    uint32_t tsum = 0u;
    const int base_desc = tid * kBinsPerThread;
#pragma unroll
    for (int i = 0; i < kBinsPerThread; ++i) {
        const uint32_t c = g_hist[(kTopkBins - 1) - (base_desc + i)];
        local[i] = c;
        tsum += c;
    }

    const uint32_t w_inc = warp_inclusive_scan_u32(tsum);
    if (lane == WARP_SIZE - 1)
        warp_sums[warp] = w_inc;
    __syncthreads();

    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < kWarps; ++w) {
            warp_offs[w] = run;
            run += warp_sums[w];
        }
        s_total_valid = run;
        const uint32_t k_eff = min(uint32_t(n_top_blocks), run);
        meta[0] = 0u;
        meta[1] = k_eff;
        meta[2] = 0u;
    }
    __syncthreads();

    const uint32_t k_eff = min(uint32_t(n_top_blocks), s_total_valid);
    if (k_eff == 0u)
        return;

    const uint32_t thread_above = (w_inc - tsum) + warp_offs[warp];
    if (thread_above < k_eff && thread_above + tsum >= k_eff) {
        uint32_t above = thread_above;
#pragma unroll
        for (int i = 0; i < kBinsPerThread; ++i) {
            const uint32_t c = local[i];
            if (above < k_eff && above + c >= k_eff) {
                meta[0] = uint32_t((kTopkBins - 1) - (base_desc + i));
                meta[2] = k_eff - above;
                break;
            }
            above += c;
        }
    }
}

__global__ void __launch_bounds__(kTopkHistThreads)
k_qsa_topk_filter(const float* __restrict__ scores, const int32_t* __restrict__ cells,
                  uint32_t* __restrict__ hist_meta, size_t hm_stride, int32_t* __restrict__ gt_blocks,
                  size_t gt_stride, int32_t* __restrict__ eq_blocks, uint32_t* __restrict__ eq_keys, size_t eq_stride,
                  int64_t max_blocks, int64_t n_top_blocks, int64_t compress_ratio) {
    const int64_t tok = int64_t(blockIdx.y);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int64_t n_visible = min_i64((int64_t(cell) + 1) / compress_ratio, max_blocks);
    if (n_visible <= n_top_blocks)
        return;

    uint32_t* meta = hist_meta + size_t(tok) * hm_stride + kTopkBins;
    const uint32_t k_eff = meta[1];
    if (k_eff == 0u)
        return;
    const uint32_t win_bin = meta[0];

    const int64_t split = int64_t(blockIdx.x);
    const int64_t n_splits = int64_t(gridDim.x);
    const int64_t b0 = (split * n_visible) / n_splits;
    const int64_t b1 = ((split + 1) * n_visible) / n_splits;
    const float* score_row = scores + tok * max_blocks;
    int32_t* gt_row = gt_blocks + size_t(tok) * gt_stride;
    int32_t* eq_b_row = eq_blocks + size_t(tok) * eq_stride;
    uint32_t* eq_k_row = eq_keys + size_t(tok) * eq_stride;

    for (int64_t b = b0 + int64_t(threadIdx.x); b < b1; b += kTopkHistThreads) {
        const uint32_t key = float_to_monotone(score_row[b]);
        if (key == 0u)
            continue;
        const uint32_t bin = key >> kTopkShift;
        if (bin > win_bin) {
            const uint32_t idx = atomicAdd(&meta[3], 1u);
            gt_row[idx] = int32_t(b);
        } else if (bin == win_bin) {
            const uint32_t idx = atomicAdd(&meta[4], 1u);
            eq_b_row[idx] = int32_t(b);
            eq_k_row[idx] = key;
        }
    }
}

__global__ void __launch_bounds__(kTopkFinalThreads)
k_qsa_topk_finalize(const int32_t* __restrict__ cells, const uint32_t* __restrict__ hist_meta, size_t hm_stride,
                    const int32_t* __restrict__ gt_blocks, size_t gt_stride, const int32_t* __restrict__ eq_blocks,
                    const uint32_t* __restrict__ eq_keys, size_t eq_stride, int32_t* __restrict__ sel_pos_out,
                    int32_t* __restrict__ sel_count_out, int64_t max_blocks, int64_t n_top_blocks,
                    int64_t compress_ratio, int64_t n_sel_max) {
    const int64_t tok = int64_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    constexpr int kWarps = kTopkFinalThreads / WARP_SIZE;

    const int32_t cell = cells[tok];
    int32_t* out_row = sel_pos_out + tok * n_sel_max;
    if (cell < 0) {
        for (int64_t i = tid; i < n_sel_max; i += kTopkFinalThreads)
            out_row[i] = -1;
        if (tid == 0)
            sel_count_out[tok] = 0;
        return;
    }

    const int64_t n_visible = min_i64((int64_t(cell) + 1) / compress_ratio, max_blocks);
    if (n_visible <= n_top_blocks) {
        const int64_t count = min_i64(int64_t(cell) + 1, n_sel_max);
        for (int64_t i = tid; i < n_sel_max; i += kTopkFinalThreads)
            out_row[i] = i < count ? int32_t(i) : -1;
        if (tid == 0)
            sel_count_out[tok] = int32_t(count);
        return;
    }

    __shared__ int32_t s_out[kTopkMaxOut];
    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t warp_sums[kWarps];
    __shared__ uint32_t warp_offs[kWarps];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_win_above;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_tie_cnt;

    const uint32_t* meta = hist_meta + size_t(tok) * hm_stride + kTopkBins;
    const uint32_t k_eff = meta[1];
    const uint32_t k_rem_bin = meta[2];
    const uint32_t gt_cnt = meta[3];
    const uint32_t eq_cnt = meta[4];

    if (k_eff > 0u) {
        const int32_t* gt_row = gt_blocks + size_t(tok) * gt_stride;
        for (uint32_t i = uint32_t(tid); i < gt_cnt; i += kTopkFinalThreads)
            s_out[i] = gt_row[i];
        if (tid == 0)
            s_out_cnt = gt_cnt;
        __syncthreads();

        if (k_rem_bin > 0u && eq_cnt > 0u) {
            const int32_t* eq_b_row = eq_blocks + size_t(tok) * eq_stride;
            const uint32_t* eq_k_row = eq_keys + size_t(tok) * eq_stride;

            // 2 passes of 10-bit descending radix on low 20 bits of eq_keys.
            uint32_t eq_prefix = 0u;
            uint32_t eq_keep = 0u;
            uint32_t k_rem = k_rem_bin;
            for (int pass = 0; pass < 2; ++pass) {
                const int shift = 10 - 10 * pass;
                s_hist[tid] = 0u;
                s_hist[tid + kTopkFinalThreads] = 0u;
                __syncthreads();

                for (uint32_t i = uint32_t(tid); i < eq_cnt; i += kTopkFinalThreads) {
                    const uint32_t lo = eq_k_row[i] & 0xFFFFFu;
                    if ((lo & eq_keep) == eq_prefix)
                        atomicAdd(&s_hist[(lo >> shift) & 0x3FFu], 1u);
                }
                __syncthreads();

                // Descending scan: 2 bins per thread across 512 threads = 1024 bins.
                const int d0 = 2 * tid;
                const uint32_t c0 = s_hist[1023 - d0];
                const uint32_t c1 = s_hist[1022 - d0];
                const uint32_t tsum = c0 + c1;
                const uint32_t w_inc = warp_inclusive_scan_u32(tsum);
                if (lane == WARP_SIZE - 1)
                    warp_sums[warp] = w_inc;
                __syncthreads();

                if (tid == 0) {
                    uint32_t run = 0u;
                    for (int w = 0; w < kWarps; ++w) {
                        warp_offs[w] = run;
                        run += warp_sums[w];
                    }
                    s_win_bin = 0u;
                    s_win_above = 0u;
                }
                __syncthreads();

                const uint32_t tabove = (w_inc - tsum) + warp_offs[warp];
                if (tabove < k_rem && tabove + tsum >= k_rem) {
                    if (tabove + c0 >= k_rem) {
                        s_win_bin = uint32_t(1023 - d0);
                        s_win_above = tabove;
                    } else {
                        s_win_bin = uint32_t(1022 - d0);
                        s_win_above = tabove + c0;
                    }
                }
                __syncthreads();

                eq_prefix |= (s_win_bin << shift);
                eq_keep |= (0x3FFu << shift);
                k_rem -= s_win_above;
                __syncthreads();
            }

            // Count exact ties at eq_prefix; collect strictly-greater entries now.
            if (tid == 0)
                s_tie_cnt = 0u;
            __syncthreads();

            for (uint32_t i = uint32_t(tid); i < eq_cnt; i += kTopkFinalThreads) {
                const uint32_t lo = eq_k_row[i] & 0xFFFFFu;
                if (lo > eq_prefix) {
                    const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                    if (dst < k_eff)
                        s_out[dst] = eq_b_row[i];
                } else if (lo == eq_prefix) {
                    atomicAdd(&s_tie_cnt, 1u);
                }
            }
            __syncthreads();

            if (s_tie_cnt <= k_rem) {
                for (uint32_t i = uint32_t(tid); i < eq_cnt; i += kTopkFinalThreads) {
                    if ((eq_k_row[i] & 0xFFFFFu) == eq_prefix) {
                        const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                        if (dst < k_eff)
                            s_out[dst] = eq_b_row[i];
                    }
                }
                __syncthreads();
            } else {
                // Rare exact-score tie at the cutoff: break ties by lowest block index via 3 passes of 8-bit ascending
                // radix (covers up to 16M blocks).
                uint32_t blk_prefix = 0u;
                uint32_t blk_keep = 0u;
                uint32_t blk_rem = k_rem;
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = 16 - 8 * pass;
                    if (tid < 256)
                        s_hist[tid] = 0u;
                    __syncthreads();

                    for (uint32_t i = uint32_t(tid); i < eq_cnt; i += kTopkFinalThreads) {
                        if ((eq_k_row[i] & 0xFFFFFu) == eq_prefix) {
                            const uint32_t bid = uint32_t(eq_b_row[i]);
                            if ((bid & blk_keep) == blk_prefix)
                                atomicAdd(&s_hist[(bid >> shift) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();

                    const uint32_t c = tid < 256 ? s_hist[tid] : 0u;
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
                        s_win_bin = 0u;
                        s_win_above = 0u;
                    }
                    __syncthreads();

                    if (tid < 256) {
                        const uint32_t below = (w_inc - c) + warp_offs[warp];
                        if (below < blk_rem && below + c >= blk_rem) {
                            s_win_bin = uint32_t(tid);
                            s_win_above = below;
                        }
                    }
                    __syncthreads();

                    blk_prefix |= (s_win_bin << shift);
                    blk_keep |= (0xFFu << shift);
                    blk_rem -= s_win_above;
                    __syncthreads();
                }

                for (uint32_t i = uint32_t(tid); i < eq_cnt; i += kTopkFinalThreads) {
                    if ((eq_k_row[i] & 0xFFFFFu) == eq_prefix && uint32_t(eq_b_row[i]) <= blk_prefix) {
                        const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                        if (dst < k_eff)
                            s_out[dst] = eq_b_row[i];
                    }
                }
                __syncthreads();
            }
        }

        // Bitonic sort s_out[0..k_eff-1] in ascending block order to match k_qsa_radix_topk_expand.
        int sort_n = 1;
        while (sort_n < int(k_eff))
            sort_n <<= 1;
        for (int i = int(k_eff) + tid; i < sort_n; i += kTopkFinalThreads)
            s_out[i] = 0x7FFFFFFF;
        __syncthreads();

        for (int k = 2; k <= sort_n; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int idx = tid; idx < sort_n; idx += kTopkFinalThreads) {
                    const int ixj = idx ^ j;
                    if (ixj > idx) {
                        const int32_t a = s_out[idx];
                        const int32_t b = s_out[ixj];
                        const bool asc = (idx & k) == 0;
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_out[idx] = b;
                            s_out[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }

        for (uint32_t rank = uint32_t(tid); rank < k_eff; rank += kTopkFinalThreads) {
            const int64_t dst_base = int64_t(rank) * compress_ratio;
            const int32_t tok_base = s_out[rank] * int32_t(compress_ratio);
            for (int64_t r = 0; r < compress_ratio; ++r)
                out_row[dst_base + r] = tok_base + int32_t(r);
        }
    }

    // Append incomplete causal tail and pad remaining slots with -1.
    const int64_t n_block_toks = int64_t(k_eff) * compress_ratio;
    const int64_t tail_start = n_visible * compress_ratio;
    const int64_t tail_len = max_i64(0, (int64_t(cell) + 1) - tail_start);
    const int64_t total_sel = min_i64(n_block_toks + tail_len, n_sel_max);

    for (int64_t i = n_block_toks + int64_t(tid); i < n_sel_max; i += kTopkFinalThreads) {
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
    const auto* pool_h = reinterpret_cast<const __half*>(idx_pool_cache);

    if (idx_dim == 128 && n_tokens >= kTcScoreTokens && seq_ids == nullptr && qsa_attend_tensor_core_supported()) {
        const int64_t n_token_tiles = (n_tokens + kTcScoreTokens - 1) / kTcScoreTokens;
        const int ctas = std::min(
            kScoreCtasPerSm,
            std::max(1, gpu::kernel_occupancy(reinterpret_cast<const void*>(&k_qsa_indexer_score_tc), kTcScoreBlockSize)
                            .blocks_per_sm));
        const int64_t target = int64_t(ctas) * std::max(1, gpu::current_device_info().sm_count);
        const unsigned grid_x = unsigned(std::min<int64_t>(n_token_tiles, target));
        const unsigned grid_y = unsigned(std::max<int64_t>(1, target / int64_t(grid_x)));
        const dim3 grid{grid_x, grid_y, 1u};
        const dim3 block{unsigned(WARP_SIZE), unsigned(kTcScoreWarps), 1u};
        k_qsa_indexer_score_tc<<<grid, block, 0, stream>>>(idx_q, pool_h, idx_pool_page_stride, cells, page_table,
                                                           scores_out, n_tokens, max_blocks, blocks_per_page,
                                                           compress_ratio, n_idx_heads, scale, skip_if_le_blocks);
        gpu::check_last_error("qsa_indexer_score_tc");
        return;
    }

    // Persistent grid from the token count and the device only: max_context is a capacity (the decode graphs are
    // captured per bucket), so the block loop stops at the device-side n_visible instead.
    const int64_t n_token_tiles = (n_tokens + kScoreTokens - 1) / kScoreTokens;
    const int64_t target = int64_t(score_ctas_per_sm(idx_dim)) * std::max(1, gpu::current_device_info().sm_count);
    const unsigned grid_x = unsigned(std::min<int64_t>(n_token_tiles, target));
    const unsigned grid_y = unsigned(std::max<int64_t>(1, target / int64_t(grid_x)));
    const dim3 grid(grid_x, grid_y, 1);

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
                   const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, void* k_cache,
                   int64_t k_page_stride_bytes, void* v_cache, int64_t v_page_stride_bytes, uint16_t* idx_raw_cache,
                   int64_t idx_raw_page_stride, int64_t n_tokens, int64_t page_tokens, int64_t n_kv_heads,
                   int64_t head_dim, int64_t idx_dim, cudaStream_t stream, const int32_t* tier_block_to_slot,
                   void* tier_k_vram, void* tier_v_vram, int64_t compress_ratio, KvType kv_type) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0)
        fatal("qsa_append_kv: invalid geometry (page_tokens={}, n_kv_heads={}, head_dim={})", page_tokens, n_kv_heads,
              head_dim);

    if (kv_type == KvType::F16) {
        if ((k_page_stride_bytes & 1) != 0 || (v_page_stride_bytes & 1) != 0)
            fatal("qsa_append_kv: F16 page strides must be 2-byte aligned");
        const int64_t kv_elems = n_kv_heads * head_dim;
        k_qsa_append_kv<<<unsigned(n_tokens), kAppendBlockSize, 0, stream>>>(
            k, v, idx_k_raw, cells, seq_ids, page_table, page_table_stride, static_cast<__half*>(k_cache),
            k_page_stride_bytes / int64_t(sizeof(__half)), static_cast<__half*>(v_cache),
            v_page_stride_bytes / int64_t(sizeof(__half)), reinterpret_cast<__half*>(idx_raw_cache),
            idx_raw_page_stride, page_tokens, kv_elems, idx_dim, tier_block_to_slot, static_cast<__half*>(tier_k_vram),
            static_cast<__half*>(tier_v_vram), compress_ratio);
    } else if (kv_type == KvType::Q8_0) {
        if (head_dim % kKvQ8GroupSize != 0)
            fatal("qsa_append_kv: Q8_0 requires head_dim ({}) to be a multiple of {}", head_dim, kKvQ8GroupSize);
        const int64_t row_bytes = int64_t(kv_row_bytes(KvType::Q8_0, head_dim));
        k_qsa_append_kv_q8_0<<<unsigned(n_tokens), kAppendBlockSize, 0, stream>>>(
            k, v, idx_k_raw, cells, seq_ids, page_table, page_table_stride, static_cast<uint8_t*>(k_cache),
            k_page_stride_bytes, static_cast<uint8_t*>(v_cache), v_page_stride_bytes,
            reinterpret_cast<__half*>(idx_raw_cache), idx_raw_page_stride, page_tokens, n_kv_heads, head_dim, row_bytes,
            idx_dim, tier_block_to_slot, static_cast<uint8_t*>(tier_k_vram), static_cast<uint8_t*>(tier_v_vram),
            compress_ratio);
    } else {
        fatal("qsa_append_kv: unsupported kv_type {}", int(kv_type));
    }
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
    const int64_t n_top_blocks = top_k / compress_ratio;
    const size_t row_bytes = size_t(max_blocks) * sizeof(float);
    size_t scores_bytes = 0;
    if (row_bytes > kMaxIndexerWorkspaceBytes / size_t(n_tokens))
        scores_bytes = align_up(std::max(row_bytes, kMaxIndexerWorkspaceBytes), kWorkspaceAlign);
    else
        scores_bytes = align_up(size_t(n_tokens) * row_bytes, kWorkspaceAlign);
    if (n_tokens <= kTopkMaxTokens && max_blocks > kTopkMinBlocks && n_top_blocks <= kTopkMaxOut) {
        const TopkScratchLayout tl = compute_topk_scratch(n_tokens, max_blocks, n_top_blocks);
        return scores_bytes + tl.total_bytes;
    }
    return scores_bytes;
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

        const size_t scores_bytes = align_up(size_t(ct) * row_bytes, kWorkspaceAlign);
        const TopkScratchLayout tl =
            (ct <= kTopkMaxTokens && max_blocks > kTopkMinBlocks && n_top_blocks <= kTopkMaxOut)
                ? compute_topk_scratch(ct, max_blocks, n_top_blocks)
                : TopkScratchLayout{};
        if (tl.total_bytes > 0 && ws.bytes >= scores_bytes + tl.total_bytes) {
            auto* scratch = static_cast<std::byte*>(ws.data) + scores_bytes;
            auto* hist_meta = reinterpret_cast<uint32_t*>(scratch);
            auto* gt_blocks = reinterpret_cast<int32_t*>(scratch + tl.gt_off);
            auto* eq_blocks = reinterpret_cast<int32_t*>(scratch + tl.eq_blk_off);
            auto* eq_keys = reinterpret_cast<uint32_t*>(scratch + tl.eq_key_off);

            gpu::memset_async(hist_meta, 0, tl.hist_meta_bytes, stream);
            const dim3 split_grid{unsigned(kTopkSplits), unsigned(ct), 1u};
            k_qsa_topk_hist<<<split_grid, kTopkHistThreads, 0, stream>>>(
                scores_buf, cell_chunk, hist_meta, tl.hist_meta_stride, max_blocks, n_top_blocks, compress_ratio);
            gpu::check_last_error("qsa_topk_hist");

            k_qsa_topk_threshold<<<unsigned(ct), kTopkFinalThreads, 0, stream>>>(
                cell_chunk, hist_meta, tl.hist_meta_stride, max_blocks, n_top_blocks, compress_ratio);
            gpu::check_last_error("qsa_topk_threshold");

            k_qsa_topk_filter<<<split_grid, kTopkHistThreads, 0, stream>>>(
                scores_buf, cell_chunk, hist_meta, tl.hist_meta_stride, gt_blocks, tl.gt_stride, eq_blocks, eq_keys,
                tl.eq_stride, max_blocks, n_top_blocks, compress_ratio);
            gpu::check_last_error("qsa_topk_filter");

            k_qsa_topk_finalize<<<unsigned(ct), kTopkFinalThreads, 0, stream>>>(
                cell_chunk, hist_meta, tl.hist_meta_stride, gt_blocks, tl.gt_stride, eq_blocks, eq_keys, tl.eq_stride,
                sel_pos_out + t0 * n_sel_max, sel_count_out + t0, max_blocks, n_top_blocks, compress_ratio,
                n_sel_max);
            gpu::check_last_error("qsa_topk_finalize");
        } else {
            k_qsa_radix_topk_expand<<<unsigned(ct), kRadixBlockSize, 0, stream>>>(
                scores_buf, cell_chunk, sel_pos_out + t0 * n_sel_max, sel_count_out + t0, max_blocks, n_top_blocks,
                compress_ratio, n_sel_max);
            gpu::check_last_error("qsa_radix_topk_expand");
        }
    }
}

// The tensor-core kernel needs Ampere's m16n8k16 f16 MMA. Host code must answer the same question for compiles and
// devices that do not have it, so the gate is the compiled arch list, not just the device's compute capability.

} // namespace am::kernels
