// Gated Delta Net (GDN) kernels: gdn_gates, gdn_conv_silu, gdn_recurrent, gdn_prefill_recurrent, gdn_commit_verify.
//
// gdn_recurrent's warp-sharded state recurrence (4 V-columns per warp, 8 lanes per column) and softplus/silu
// formulas are adapted from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/gated_delta_net.cu and
// ggml/src/ggml-cuda/unary.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
//
// gdn_prefill_recurrent adapts the token-serial register-state idea of Strata's gdn_rec_kh_kernel (repo
// qwen38-flash-next, engine/src/prefill/kernels.cu:868-984, MIT): one block per (key head, value-column block),
// state in registers, tokens staged ahead in smem. The lane mapping and expression order here are gdn_recurrent's,
// so both paths produce the same bits.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/conv_history.cuh"
#include "kernels/arch/gdn.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>

namespace am::kernels {

namespace {

constexpr int kGdnBlockSize = 256;
constexpr int kConvBlockSize = 128;

// GDN prefill: four warps of (8 row groups x 4 value columns), 16 columns per block. The 8 row groups and the
// 4-column warps are gdn_recurrent's kColsPerWarp/kLanesPerCol shape, which is what keeps the reduction tree (and
// the bits) identical; 16 columns is the block geometry that gives one block per SM for this model's 8 key heads.
constexpr int kPrefillCols = 16;
constexpr int kPrefillRowGroups = 8;
constexpr int kPrefillStage = 8;
constexpr int kPrefillThreads = kPrefillCols * kPrefillRowGroups;
constexpr int kPrefillVpk = 2;

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Matches ggml_cuda op_softplus (unary.cu:93-95).
__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_gates

__global__ void k_gdn_gates(const float* beta_in, const float* alpha_in, int64_t ba_stride,
                            const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a, float* beta_out,
                            float* g_out, int64_t n_total, int64_t n_v_heads) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t t = idx / n_v_heads;
    const int64_t h = idx - t * n_v_heads;
    const int64_t in_off = t * ba_stride + h;

    beta_out[idx] = sigmoid_f32(beta_in[in_off]);
    g_out[idx] = softplus_f32(alpha_in[in_off] + ssm_dt[h]) * ssm_a[h];
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_conv_silu

// Short-sequence / verify path: one block per (seq, channel tile) loops over tokens in registers.
template <int kDConv>
__global__ void k_gdn_conv_silu_short(const float* qkv_in, int64_t qkv_in_stride, const float* __restrict__ weight,
                                      float* conv_state, int64_t conv_state_slot_stride,
                                      const int32_t* __restrict__ slot_ids, float* qkv_out, float* stash_conv_out,
                                      int64_t stash_entry_stride, int64_t stash_max_width, int64_t n_seq_tokens,
                                      int64_t conv_dim) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t slot = int64_t(slot_ids[seq]);

    float w[kDConv];
    const float* w_row = weight + c * kDConv;
#pragma unroll
    for (int j = 0; j < kDConv; ++j)
        w[j] = w_row[j];

    float* slot_state = conv_state + slot * conv_state_slot_stride;
    float hist[kDConv - 1];
#pragma unroll
    for (int j = 0; j < kDConv - 1; ++j)
        hist[j] = slot_state[int64_t(j) * conv_dim + c];

    const int64_t tok_base = seq * n_seq_tokens;
    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const float x_cur = qkv_in[(tok_base + t) * qkv_in_stride + c];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kDConv - 1; ++j)
            sum += hist[j] * w[j];
        sum += x_cur * w[kDConv - 1];

        qkv_out[(tok_base + t) * conv_dim + c] = silu_f32(sum);

        // Shift history window forward by 1 token.
#pragma unroll
        for (int j = 0; j < kDConv - 2; ++j)
            hist[j] = hist[j + 1];
        hist[kDConv - 2] = x_cur;

        if (stash_conv_out != nullptr) {
            float* dst = stash_conv_out + (seq * stash_max_width + t) * stash_entry_stride;
#pragma unroll
            for (int j = 0; j < kDConv - 1; ++j)
                dst[int64_t(j) * conv_dim + c] = hist[j];
        }
    }

    if (stash_conv_out == nullptr) {
#pragma unroll
        for (int j = 0; j < kDConv - 1; ++j)
            slot_state[int64_t(j) * conv_dim + c] = hist[j];
    }
}

// General d_conv fallback for short/verify sequences.
__global__ void k_gdn_conv_silu_general(const float* qkv_in, int64_t qkv_in_stride, const float* __restrict__ weight,
                                        float* conv_state, int64_t conv_state_slot_stride,
                                        const int32_t* __restrict__ slot_ids, float* qkv_out, float* stash_conv_out,
                                        int64_t stash_entry_stride, int64_t stash_max_width, int64_t n_seq_tokens,
                                        int64_t conv_dim, int64_t d_conv) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t hist_len = d_conv - 1;
    float* slot_state = conv_state + slot * conv_state_slot_stride;
    const int64_t tok_base = seq * n_seq_tokens;

    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        float sum = 0.0f;
        for (int64_t j = 0; j < d_conv; ++j) {
            const int64_t pos = t - hist_len + j;
            const float x_val =
                pos < 0 ? slot_state[(pos + hist_len) * conv_dim + c] : qkv_in[(tok_base + pos) * qkv_in_stride + c];
            sum += x_val * weight[c * d_conv + j];
        }
        qkv_out[(tok_base + t) * conv_dim + c] = silu_f32(sum);

        if (stash_conv_out != nullptr) {
            float* dst = stash_conv_out + (seq * stash_max_width + t) * stash_entry_stride;
            for (int64_t j = 0; j < hist_len; ++j) {
                const int64_t pos = t - hist_len + 1 + j;
                const float x_val = pos < 0 ? slot_state[(pos + hist_len) * conv_dim + c]
                                            : qkv_in[(tok_base + pos) * qkv_in_stride + c];
                dst[j * conv_dim + c] = x_val;
            }
        }
    }

    if (stash_conv_out == nullptr) {
        // Note: reads old slot_state only when n_seq_tokens < hist_len; shift safely from oldest to newest.
        for (int64_t j = 0; j < hist_len; ++j) {
            const int64_t pos = n_seq_tokens - hist_len + j;
            const float x_val =
                pos < 0 ? slot_state[(pos + hist_len) * conv_dim + c] : qkv_in[(tok_base + pos) * qkv_in_stride + c];
            slot_state[j * conv_dim + c] = x_val;
        }
    }
}

// Long-sequence prefill path (normal mode only, n_seq_tokens > 32): parallelize over both channels and token tiles.
// conv_state is read-only here; a separate tiny kernel updates conv_state afterwards to avoid cross-block races.
template <int kDConv, int kTokTile>
__global__ void k_gdn_conv_silu_long(const float* qkv_in, int64_t qkv_in_stride, const float* __restrict__ weight,
                                     const float* conv_state, int64_t conv_state_slot_stride,
                                     const int32_t* __restrict__ slot_ids, float* qkv_out, int64_t n_seq_tokens,
                                     int64_t conv_dim) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim)
        return;
    const int64_t t0 = int64_t(blockIdx.y) * kTokTile;
    const int64_t seq = blockIdx.z;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t t_end = (t0 + kTokTile < n_seq_tokens) ? (t0 + kTokTile) : n_seq_tokens;

    float w[kDConv];
    const float* w_row = weight + c * kDConv;
#pragma unroll
    for (int j = 0; j < kDConv; ++j)
        w[j] = w_row[j];

    const float* slot_state = conv_state + slot * conv_state_slot_stride;
    const int64_t tok_base = seq * n_seq_tokens;

    float hist[kDConv - 1];
#pragma unroll
    for (int j = 0; j < kDConv - 1; ++j) {
        const int64_t pos = t0 - (kDConv - 1) + j;
        hist[j] =
            pos < 0 ? slot_state[(pos + kDConv - 1) * conv_dim + c] : qkv_in[(tok_base + pos) * qkv_in_stride + c];
    }

    for (int64_t t = t0; t < t_end; ++t) {
        const float x_cur = qkv_in[(tok_base + t) * qkv_in_stride + c];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kDConv - 1; ++j)
            sum += hist[j] * w[j];
        sum += x_cur * w[kDConv - 1];
        qkv_out[(tok_base + t) * conv_dim + c] = silu_f32(sum);

#pragma unroll
        for (int j = 0; j < kDConv - 2; ++j)
            hist[j] = hist[j + 1];
        hist[kDConv - 2] = x_cur;
    }
}

__global__ void k_gdn_conv_update_state(const float* qkv_in, int64_t qkv_in_stride, float* conv_state,
                                        int64_t conv_state_slot_stride, const int32_t* __restrict__ slot_ids,
                                        int64_t n_seq_tokens, int64_t conv_dim, int64_t d_conv) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t hist_len = d_conv - 1;
    float* slot_state = conv_state + slot * conv_state_slot_stride;
    const int64_t tok_base = seq * n_seq_tokens;

    for (int64_t j = 0; j < hist_len; ++j) {
        const int64_t pos = n_seq_tokens - hist_len + j;
        slot_state[j * conv_dim + c] = qkv_in[(tok_base + pos) * qkv_in_stride + c];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_recurrent

template <int kHeadDim, int kColsPerWarp = 4>
__global__ void k_gdn_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                                const float* v, int64_t v_tok_stride, const float* __restrict__ g,
                                const float* __restrict__ beta, float* state, int64_t state_slot_stride,
                                const int32_t* __restrict__ slot_ids, float* out, float* stash_state_out,
                                int64_t stash_entry_stride, int64_t stash_max_width, int64_t n_seq_tokens,
                                int64_t n_v_heads, int64_t n_k_heads, float scale) {
    constexpr int kLanesPerCol = WARP_SIZE / kColsPerWarp;
    constexpr int kRowsPerLane = kHeadDim / kLanesPerCol;
    static_assert(kHeadDim % kLanesPerCol == 0);

    const int64_t h_v = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / kLanesPerCol;
    const int lane_in_col = lane - col_in_warp * kLanesPerCol;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * kColsPerWarp + col_in_warp;
    if (col >= kHeadDim)
        return;

    const int64_t h_k = h_v % n_k_heads;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t head_state_off = h_v * kHeadDim * kHeadDim + int64_t(col) * kHeadDim;

    float* slot_head_col = state + slot * state_slot_stride + head_state_off;

    float s_shard[kRowsPerLane];
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r)
        s_shard[r] = slot_head_col[r * kLanesPerCol + lane_in_col];

    const int64_t tok_base = seq * n_seq_tokens;
    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const int64_t tok = tok_base + t;
        const float* q_t = q + tok * q_tok_stride + h_k * kHeadDim;
        const float* k_t = k + tok * k_tok_stride + h_k * kHeadDim;
        const float* v_t = v + tok * v_tok_stride + h_v * kHeadDim;
        const int64_t gb_idx = tok * n_v_heads + h_v;

        const float g_val = expf(g[gb_idx]);
        const float beta_val = beta[gb_idx];

        float k_reg[kRowsPerLane];
        float q_reg[kRowsPerLane];
#pragma unroll
        for (int r = 0; r < kRowsPerLane; ++r) {
            const int i = r * kLanesPerCol + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < kRowsPerLane; ++r)
            kv_shard += s_shard[r] * k_reg[r];
        const float kv_col = warp_reduce_sum<kLanesPerCol>(kv_shard);

        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < kRowsPerLane; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<kLanesPerCol, true>(attn_partial);

        if (lane_in_col == 0)
            out[(tok * n_v_heads + h_v) * kHeadDim + col] = attn_col * scale;

        if (stash_state_out != nullptr) {
            float* stash_col = stash_state_out + (seq * stash_max_width + t) * stash_entry_stride + head_state_off;
#pragma unroll
            for (int r = 0; r < kRowsPerLane; ++r)
                stash_col[r * kLanesPerCol + lane_in_col] = s_shard[r];
        }
    }

    if (stash_state_out == nullptr) {
#pragma unroll
        for (int r = 0; r < kRowsPerLane; ++r)
            slot_head_col[r * kLanesPerCol + lane_in_col] = s_shard[r];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_prefill_recurrent

// cp.async wrappers for the token staging (sm_80+; sm_75 stages with plain copies). Both paths are published to the
// block by the barrier after the wait, so the copies need no per-thread visibility rules.
#ifdef CP_ASYNC_AVAILABLE
__device__ __forceinline__ void stage_copy_16(void* dst, const void* src) {
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(d), "l"(src));
}

__device__ __forceinline__ void stage_copy_4(void* dst, const void* src) {
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(d), "l"(src));
}

__device__ __forceinline__ void stage_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int kPending>
__device__ __forceinline__ void stage_wait() {
    asm volatile("cp.async.wait_group %0;" : : "n"(kPending));
}
#else
__device__ __forceinline__ void stage_copy_16(void* dst, const void* src) {
    *static_cast<float4*>(dst) = *static_cast<const float4*>(src);
}

__device__ __forceinline__ void stage_copy_4(void* dst, const void* src) {
    *static_cast<float*>(dst) = *static_cast<const float*>(src);
}

__device__ __forceinline__ void stage_commit() {}

template <int kPending>
__device__ __forceinline__ void stage_wait() {}
#endif

// Token-serial gated delta rule for prefill: one block per (value-column block, key head, sequence), the recurrent
// state in registers, and `kPrefillStage` tokens staged ahead in double-buffered smem. Any token count works.
// Thread (row group g, column c) owns the k rows g, g + 8, ..., g + 8*(kRPG-1) for the kPrefillVpk value heads that
// share the block's key head, so the cross-row-group sum is gdn_recurrent's 8-lane xor tree and no barrier sits
// inside a token.
template <int kHeadDim, int kCols>
__global__ void k_gdn_prefill_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                                        const float* v, int64_t v_tok_stride, const float* __restrict__ g,
                                        const float* __restrict__ beta, float* state, int64_t state_slot_stride,
                                        const int32_t* __restrict__ slot_ids, float* out, int64_t snapshot_pos,
                                        float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seq_tokens,
                                        int64_t n_v_heads, int64_t n_k_heads, float scale) {
    constexpr int kRG = kPrefillRowGroups;
    constexpr int kRPG = kHeadDim / kRG;
    constexpr int kStage = kPrefillStage;
    constexpr int kCols4 = kCols / 4;
    static_assert(kHeadDim % kCols == 0 && kCols % 4 == 0);
    static_assert(kHeadDim % kRG == 0);

    const int h_k = int(blockIdx.y);
    const int seq = int(blockIdx.z);
    const int col0 = int(blockIdx.x) * kCols;
    const int rg = int(threadIdx.x);
    const int col = col0 + int(threadIdx.y);
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t tok_base = int64_t(seq) * n_seq_tokens;

    // This thread's state shard: value heads h_k + j*n_k_heads, k rows rg + 8*m ascending.
    float s[kPrefillVpk][kRPG];
    float* slot_head[kPrefillVpk];
    float* snap_head[kPrefillVpk];
#pragma unroll
    for (int jj = 0; jj < kPrefillVpk; ++jj) {
        const int64_t h_v = h_k + int64_t(jj) * n_k_heads;
        const int64_t head_off = h_v * kHeadDim * kHeadDim + int64_t(col) * kHeadDim;
        slot_head[jj] = state + slot * state_slot_stride + head_off;
        snap_head[jj] =
            snapshot_state_out == nullptr ? nullptr : snapshot_state_out + seq * snapshot_slot_stride + head_off;
#pragma unroll
        for (int m = 0; m < kRPG; ++m)
            s[jj][m] = slot_head[jj][rg + kRG * m];
    }

    __shared__ float sq[2][kStage][kHeadDim];
    __shared__ float sk[2][kStage][kHeadDim];
    __shared__ float sv[2][kStage][kPrefillVpk][kCols];
    __shared__ float sg[2][kStage][kPrefillVpk];
    __shared__ float sb[2][kStage][kPrefillVpk];

    const int tid = int(threadIdx.x) + kRG * int(threadIdx.y);
    auto stage = [&](int buf, int64_t t0) {
        const int n = int(n_seq_tokens - t0 < kStage ? n_seq_tokens - t0 : kStage);
        for (int idx = tid; idx < kStage * (kHeadDim / 4); idx += kPrefillThreads) {
            const int b = idx / (kHeadDim / 4);
            const int i = (idx % (kHeadDim / 4)) * 4;
            if (b >= n)
                break;
            const int64_t row = tok_base + t0 + b;
            stage_copy_16(&sq[buf][b][i], q + row * q_tok_stride + int64_t(h_k) * kHeadDim + i);
            stage_copy_16(&sk[buf][b][i], k + row * k_tok_stride + int64_t(h_k) * kHeadDim + i);
        }
        for (int idx = tid; idx < kStage * kPrefillVpk * kCols4; idx += kPrefillThreads) {
            const int b = idx / (kPrefillVpk * kCols4);
            const int r = idx % (kPrefillVpk * kCols4);
            const int j = r / kCols4;
            const int i = (r % kCols4) * 4;
            if (b >= n)
                break;
            stage_copy_16(&sv[buf][b][j][i],
                          v + (tok_base + t0 + b) * v_tok_stride + int64_t(h_k + j * n_k_heads) * kHeadDim + col0 + i);
        }
        for (int idx = tid; idx < kStage * kPrefillVpk; idx += kPrefillThreads) {
            const int b = idx / kPrefillVpk;
            const int j = idx % kPrefillVpk;
            if (b >= n)
                break;
            const int64_t at = (tok_base + t0 + b) * n_v_heads + int64_t(h_k + j * n_k_heads);
            stage_copy_4(&sg[buf][b][j], g + at);
            stage_copy_4(&sb[buf][b][j], beta + at);
        }
        stage_commit();
    };

    const int64_t nblk = (n_seq_tokens + kStage - 1) / kStage;
    stage(0, 0);
    for (int64_t blk = 0; blk < nblk; ++blk) {
        // The only group in flight is this block's; the barrier publishes it before the token loop and also proves
        // every thread is done with the buffer that stage(blk+1) is about to refill.
        stage_wait<0>();
        __syncthreads();
        if (blk + 1 < nblk)
            stage(int((blk + 1) & 1), (blk + 1) * kStage);

        const int buf = int(blk & 1);
        const int n = int(n_seq_tokens - blk * kStage < kStage ? n_seq_tokens - blk * kStage : kStage);
        // 1-based index of the snapshot inside this block, or <= 0 when it is elsewhere. Only one block ever stores
        // the snapshot, so the common loop is compiled without the 32 predicated stores.
        const int64_t snap_at = snapshot_state_out == nullptr ? 0 : snapshot_pos - blk * kStage;
        auto token = [&]<bool kSnap>(int b) {
            const int64_t tok = tok_base + blk * kStage + b;

            float kc[kRPG];
            float qc[kRPG];
#pragma unroll
            for (int m = 0; m < kRPG; ++m) {
                kc[m] = sk[buf][b][rg + kRG * m];
                qc[m] = sq[buf][b][rg + kRG * m];
            }

            float kv[kPrefillVpk];
            float gv[kPrefillVpk];
            float delta[kPrefillVpk];
#pragma unroll
            for (int jj = 0; jj < kPrefillVpk; ++jj) {
                kv[jj] = 0.0f;
#pragma unroll
                for (int m = 0; m < kRPG; ++m)
                    kv[jj] += s[jj][m] * kc[m];
                kv[jj] = warp_reduce_sum<kRG>(kv[jj]);
                gv[jj] = expf(sg[buf][b][jj]);
                delta[jj] = (sv[buf][b][jj][threadIdx.y] - gv[jj] * kv[jj]) * sb[buf][b][jj];
            }

            float o[kPrefillVpk] = {};
#pragma unroll
            for (int m = 0; m < kRPG; ++m) {
#pragma unroll
                for (int jj = 0; jj < kPrefillVpk; ++jj) {
                    s[jj][m] = gv[jj] * s[jj][m] + kc[m] * delta[jj];
                    o[jj] += s[jj][m] * qc[m];
                }
            }
#pragma unroll
            for (int jj = 0; jj < kPrefillVpk; ++jj)
                o[jj] = warp_reduce_sum<kRG, true>(o[jj]);

            if (rg == 0) {
#pragma unroll
                for (int jj = 0; jj < kPrefillVpk; ++jj) {
                    const int64_t h_v = h_k + int64_t(jj) * n_k_heads;
                    out[(tok * n_v_heads + h_v) * kHeadDim + col] = o[jj] * scale;
                }
            }

            if constexpr (kSnap) {
                if (b + 1 == snap_at) {
#pragma unroll
                    for (int jj = 0; jj < kPrefillVpk; ++jj)
#pragma unroll
                        for (int m = 0; m < kRPG; ++m)
                            snap_head[jj][rg + kRG * m] = s[jj][m];
                }
            }
        };
        if (snap_at > 0 && snap_at <= n) {
            for (int b = 0; b < n; ++b)
                token.template operator()<true>(b);
        } else {
            for (int b = 0; b < n; ++b)
                token.template operator()<false>(b);
        }
    }

#pragma unroll
    for (int jj = 0; jj < kPrefillVpk; ++jj)
#pragma unroll
        for (int m = 0; m < kRPG; ++m)
            slot_head[jj][rg + kRG * m] = s[jj][m];
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_prefill_chunked (Ampere+ 3-kernel emulated-FP32 hi+lo F16 tensor-core Chunked WY, C=32, fp32 state & accum)

constexpr int kWyChunk = 32;
constexpr int kWyWarps = 4;
constexpr int kWyThreads = kWyWarps * WARP_SIZE;
constexpr int kWyVTile = 32;
constexpr int kWyMaxSuperChunks = 32; // up to 1024 tokens per super-chunk (~48 MiB at H=32, D=128)
constexpr size_t kWyWsAlign = 256;

size_t wy_align_up(size_t n) {
    return (n + kWyWsAlign - 1) & ~(kWyWsAlign - 1);
}

struct WyScratchLayout {
    size_t w_off = 0;       // [n_seqs, n_v_heads, n_chunks, 2, kWyChunk, D] __half (hi, lo planes)
    size_t u_off = 0;       // [n_seqs, n_v_heads, n_chunks, 2, kWyChunk, D] __half (U -> Delta in place)
    size_t o_inter_off = 0; // [n_seqs, n_v_heads, super_tokens, D] float
    size_t g_off = 0;       // [n_seqs, n_v_heads, super_tokens] float
    size_t total_bytes = 0;
};

WyScratchLayout compute_wy_scratch(int64_t n_seqs, int64_t n_v_heads, int64_t head_dim, int64_t n_chunks) {
    WyScratchLayout l{};
    const size_t nh = size_t(n_seqs) * size_t(n_v_heads);
    const size_t super_t = size_t(n_chunks) * size_t(kWyChunk);
    const size_t wu_bytes = wy_align_up(nh * super_t * size_t(head_dim) * 2 * sizeof(__half));
    const size_t o_bytes = wy_align_up(nh * super_t * size_t(head_dim) * sizeof(float));
    const size_t g_bytes = wy_align_up(nh * super_t * sizeof(float));
    l.w_off = 0;
    l.u_off = wu_bytes;
    l.o_inter_off = l.u_off + wu_bytes;
    l.g_off = l.o_inter_off + o_bytes;
    l.total_bytes = l.g_off + g_bytes;
    return l;
}

bool gdn_wy_supported(int64_t head_dim) {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10) >= CC_AMPERE &&
           (head_dim == 64 || head_dim == 128);
}

// Splits an fp32 value into an f16 hi/lo pair with lo scaled up by 2^11 (2048). Since |v - hi| <= 2^-11 * |v|,
// |(v - hi) * 2048| <= |v| <= 32768 < 65504 never overflows f16, while keeping lo in normal f16 range all the way
// down to |v| = 2^-14 (6.1e-5) so small-magnitude states/activations retain full ~22-bit emulated-fp32 precision.
constexpr float kWyLoScale = 2048.0f;
constexpr float kWyInvLoScale = 1.0f / kWyLoScale;

__device__ __forceinline__ void gdn_split_half(float v, __half& hi, __half& lo) {
    constexpr float kHalfMax = 65504.0f;
    const float clamped = fminf(fmaxf(v, -kHalfMax), kHalfMax);
    hi = __float2half_rn(clamped);
    lo = __float2half_rn((clamped - __half2float(hi)) * kWyLoScale);
}

__device__ __forceinline__ void gdn_split_half2(float v0, float v1, __half2& hi, __half2& lo) {
    __half h0, l0, h1, l1;
    gdn_split_half(v0, h0, l0);
    gdn_split_half(v1, h1, l1);
    hi = __halves2half2(h0, h1);
    lo = __halves2half2(l0, l1);
}

// Emulated-FP32 16x16x16 MMA using 3 f16 MMAs:
//   (a_hi + 2^-11 * a_lo) * (b_hi + 2^-11 * b_lo)^T ~= a_hi*b_hi + 2^-11 * (a_hi*b_lo + a_lo*b_hi).
__device__ __forceinline__ void gdn_mma_hilo(mma::tile<16, 16, float>& acc_hi, mma::tile<16, 16, float>& acc_lo,
                                             const mma::tile<16, 8, __half2>& a_hi,
                                             const mma::tile<16, 8, __half2>& a_lo,
                                             const mma::tile<16, 8, __half2>& b_hi,
                                             const mma::tile<16, 8, __half2>& b_lo) {
    mma::mma(acc_hi, a_hi, b_hi);
    mma::mma(acc_lo, a_hi, b_lo);
    mma::mma(acc_lo, a_lo, b_hi);
}

__device__ __forceinline__ void gdn_fold_hilo(mma::tile<16, 16, float>& acc_hi,
                                              const mma::tile<16, 16, float>& acc_lo) {
#pragma unroll
    for (int e = 0; e < 8; ++e)
        acc_hi.x[e] = fmaf(kWyInvLoScale, acc_lo.x[e], acc_hi.x[e]);
}

// Kernel 1 (parallel over chunks x heads x seqs): computes chunk prefix sum G, lower-triangular A, 2-warp block
// inverse T = (I + A)^{-1}, W = T * (beta * exp(G) * K), and U = T * (beta * V) as planar f16 (hi, lo) scratch.
template <int kHeadDim>
__global__ void __launch_bounds__(kWyThreads, 2)
    k_gdn_wy_prep(const float* __restrict__ k, int64_t k_tok_stride, const float* __restrict__ v, int64_t v_tok_stride,
                  const float* __restrict__ g, const float* __restrict__ beta, __half* __restrict__ w_buf,
                  __half* __restrict__ u_buf, float* __restrict__ g_buf, int64_t tok_offset, int64_t seg_len,
                  int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t n_chunks, int64_t super_tokens) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)k, (void)k_tok_stride, (void)v, (void)v_tok_stride, (void)g, (void)beta, (void)w_buf, (void)u_buf,
        (void)g_buf, (void)tok_offset, (void)seg_len, (void)n_seq_tokens, (void)n_v_heads, (void)n_k_heads,
        (void)n_chunks, (void)super_tokens;
    NO_DEVICE_CODE;
#else
    static_assert(kHeadDim == 64 || kHeadDim == 128);
    constexpr int kDTiles = kHeadDim / 16;
    constexpr int kDStr = kHeadDim + 8; // +8 halfs -> 16B aligned, 0 ldmatrix bank conflicts
    constexpr int kDH2 = kDStr / 2;
    constexpr int kCStr = kWyChunk + 8; // 40 halfs -> 16B aligned, 0 bank conflicts
    constexpr int kCH2 = kCStr / 2;     // 20 half2
    constexpr int kVec4D = kHeadDim / 4;
    constexpr int kPlaneElems = kWyChunk * kHeadDim;

    const int64_t chunk_id = int64_t(blockIdx.x);
    const int64_t h_v = int64_t(blockIdx.y);
    const int64_t seq = int64_t(blockIdx.z);
    const int64_t h_k = h_v % n_k_heads;
    const int64_t c_off = chunk_id * kWyChunk;
    const int n = int(seg_len - c_off < kWyChunk ? seg_len - c_off : kWyChunk);
    const int64_t tok_base = seq * n_seq_tokens + tok_offset + c_off;
    const int64_t head_idx = seq * n_v_heads + h_v;
    const int64_t wu_chunk_base = (head_idx * n_chunks + chunk_id) * 2 * kPlaneElems;
    const int64_t g_base = head_idx * super_tokens + c_off;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // 28 KiB total static smem -> 3 CTAs/SM capacity.
    __shared__ __align__(16) __half s_kv[2][kWyChunk][kDStr]; // 17,408 B (hi, lo)
    __shared__ __align__(16) __half s_T[2][kWyChunk][kCStr];  // 5,120 B  (hi, lo)
    __shared__ __align__(16) union {
        struct {
            __half tmp[2][16][kCStr]; // 2,560 B
            float a_diag[2][16][20];  // 2,560 B
        } inv;                        // 5,120 B
        __half stage[4][16][32];      // 4,096 B (16x32 half staging per warp for coalesced uint4 stores)
    } s_u;
    __shared__ float s_G[kWyChunk];
    __shared__ float s_beta[kWyChunk];
    __shared__ float s_exp_G[kWyChunk];

    const auto* kv_hi = reinterpret_cast<const __half2*>(s_kv[0]);
    const auto* kv_lo = reinterpret_cast<const __half2*>(s_kv[1]);
    const auto* T_hi = reinterpret_cast<const __half2*>(s_T[0]);
    const auto* T_lo = reinterpret_cast<const __half2*>(s_T[1]);
    const auto* tmp_hi = reinterpret_cast<const __half2*>(s_u.inv.tmp[0]);
    const auto* tmp_lo = reinterpret_cast<const __half2*>(s_u.inv.tmp[1]);

    // 1. Prefix sum G over 32 tokens (warp 0) + load raw K -> s_kv[0/1] (hi, lo).
    if (warp == 0) {
        const float gv = lane < n ? g[(tok_base + lane) * n_v_heads + h_v] : 0.0f;
        const float bv = lane < n ? beta[(tok_base + lane) * n_v_heads + h_v] : 0.0f;
        float Gv = gv;
#pragma unroll
        for (int off = 1; off < kWyChunk; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, Gv, off);
            if (lane >= off)
                Gv += prev;
        }
        s_G[lane] = Gv;
        s_beta[lane] = bv;
        s_exp_G[lane] = lane < n ? expf(Gv) : 0.0f;
        g_buf[g_base + lane] = Gv;
    }
    for (int idx = tid; idx < kWyChunk * kVec4D; idx += kWyThreads) {
        const int r = idx / kVec4D;
        const int d4 = idx % kVec4D;
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < n)
            kv = reinterpret_cast<const float4*>(k + (tok_base + r) * k_tok_stride + h_k * kHeadDim)[d4];
        __half2 hi0, lo0, hi1, lo1;
        gdn_split_half2(kv.x, kv.y, hi0, lo0);
        gdn_split_half2(kv.z, kv.w, hi1, lo1);
        auto* d_hi = reinterpret_cast<__half2*>(&s_kv[0][r][d4 * 4]);
        auto* d_lo = reinterpret_cast<__half2*>(&s_kv[1][r][d4 * 4]);
        d_hi[0] = hi0;
        d_hi[1] = hi1;
        d_lo[0] = lo0;
        d_lo[1] = lo1;
    }
    __syncthreads();

    // 2. A = strict_tril(beta_i * exp(G_i - G_j) * (K_i . K_j)) using emulated-fp32 MMAs.
    //    Warps 0, 1: diagonal 16x16 blocks -> a_diag (fp32); Warp 2: block (1,0) -> s_T[0/1] (hi, lo).
    if (warp < 3) {
        const int bm = (warp == 0) ? 0 : 16;
        const int bn = (warp == 1) ? 16 : 0;
        mma::tile<16, 16, float> acc, acc_lo;
#pragma unroll
        for (int kk = 0; kk < kDTiles; ++kk) {
            mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
            mma::load_ldmatrix(a_hi, kv_hi + bm * kDH2 + kk * 8, kDH2);
            mma::load_ldmatrix(a_lo, kv_lo + bm * kDH2 + kk * 8, kDH2);
            if (bm == bn) {
                gdn_mma_hilo(acc, acc_lo, a_hi, a_lo, a_hi, a_lo);
            } else {
                mma::load_ldmatrix(b_hi, kv_hi + bn * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(b_lo, kv_lo + bn * kDH2 + kk * 8, kDH2);
                gdn_mma_hilo(acc, acc_lo, a_hi, a_lo, b_hi, b_lo);
            }
        }
        gdn_fold_hilo(acc, acc_lo);
        const int lr0 = gid, lr1 = gid + 8;
        const int lc0 = 2 * tig, lc1 = lc0 + 1, lc2 = lc0 + 8, lc3 = lc2 + 1;
        const int r0 = bm + lr0, r1 = bm + lr1;
        const int c0 = bn + lc0, c1 = bn + lc1, c2 = bn + lc2, c3 = bn + lc3;
        const float a0 = (r0 > c0 && r0 < n) ? acc.x[0] * s_beta[r0] * expf(s_G[r0] - s_G[c0]) : 0.0f;
        const float a1 = (r0 > c1 && r0 < n) ? acc.x[1] * s_beta[r0] * expf(s_G[r0] - s_G[c1]) : 0.0f;
        const float a2 = (r1 > c0 && r1 < n) ? acc.x[2] * s_beta[r1] * expf(s_G[r1] - s_G[c0]) : 0.0f;
        const float a3 = (r1 > c1 && r1 < n) ? acc.x[3] * s_beta[r1] * expf(s_G[r1] - s_G[c1]) : 0.0f;
        const float a4 = (r0 > c2 && r0 < n) ? acc.x[4] * s_beta[r0] * expf(s_G[r0] - s_G[c2]) : 0.0f;
        const float a5 = (r0 > c3 && r0 < n) ? acc.x[5] * s_beta[r0] * expf(s_G[r0] - s_G[c3]) : 0.0f;
        const float a6 = (r1 > c2 && r1 < n) ? acc.x[6] * s_beta[r1] * expf(s_G[r1] - s_G[c2]) : 0.0f;
        const float a7 = (r1 > c3 && r1 < n) ? acc.x[7] * s_beta[r1] * expf(s_G[r1] - s_G[c3]) : 0.0f;
        if (warp < 2) {
            s_u.inv.a_diag[warp][lr0][lc0] = a0;
            s_u.inv.a_diag[warp][lr0][lc1] = a1;
            s_u.inv.a_diag[warp][lr1][lc0] = a2;
            s_u.inv.a_diag[warp][lr1][lc1] = a3;
            s_u.inv.a_diag[warp][lr0][lc2] = a4;
            s_u.inv.a_diag[warp][lr0][lc3] = a5;
            s_u.inv.a_diag[warp][lr1][lc2] = a6;
            s_u.inv.a_diag[warp][lr1][lc3] = a7;
        } else {
            gdn_split_half2(a0, a1, *reinterpret_cast<__half2*>(&s_T[0][r0][c0]),
                            *reinterpret_cast<__half2*>(&s_T[1][r0][c0]));
            gdn_split_half2(a2, a3, *reinterpret_cast<__half2*>(&s_T[0][r1][c0]),
                            *reinterpret_cast<__half2*>(&s_T[1][r1][c0]));
            gdn_split_half2(a4, a5, *reinterpret_cast<__half2*>(&s_T[0][r0][c2]),
                            *reinterpret_cast<__half2*>(&s_T[1][r0][c2]));
            gdn_split_half2(a6, a7, *reinterpret_cast<__half2*>(&s_T[0][r1][c2]),
                            *reinterpret_cast<__half2*>(&s_T[1][r1][c2]));
        }
    }
    __syncthreads();

    // 3a. 2-warp parallel fp32 inversion of the two diagonal 16x16 blocks -> s_T[0/1] (hi, lo).
    if (warp < 2) {
        const int b0 = warp * 16;
        if (lane < 16) {
            const float v0 = (lane == 0) ? 1.0f : 0.0f;
            s_u.inv.a_diag[warp][0][lane] = v0;
            gdn_split_half(v0, s_T[0][b0][b0 + lane], s_T[1][b0][b0 + lane]);
        }
        __syncwarp();
        for (int i = 1; i < 16; ++i) {
            float val = (lane == i) ? 1.0f : 0.0f;
            if (lane < i) {
                float sum = 0.0f;
                for (int m = lane; m < i; ++m)
                    sum = fmaf(s_u.inv.a_diag[warp][i][m], s_u.inv.a_diag[warp][m][lane], sum);
                val = -sum;
            }
            __syncwarp();
            if (lane < 16) {
                s_u.inv.a_diag[warp][i][lane] = val;
                gdn_split_half(val, s_T[0][b0 + i][b0 + lane], s_T[1][b0 + i][b0 + lane]);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 3b. Merge 16x16 -> 32x32: X_10 = A_10 * T_00, then T_10 = -T_11 * X_10 (warp 0, emulated fp32).
    if (warp == 0) {
        mma::tile<16, 16, float> x, x_lo;
        mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
        mma::load_ldmatrix(a_hi, T_hi + 16 * kCH2, kCH2);
        mma::load_ldmatrix(a_lo, T_lo + 16 * kCH2, kCH2);
        mma::load_ldmatrix_trans(b_hi, T_hi, kCH2);
        mma::load_ldmatrix_trans(b_lo, T_lo, kCH2);
        gdn_mma_hilo(x, x_lo, a_hi, a_lo, b_hi, b_lo);
        gdn_fold_hilo(x, x_lo);
        const int c0 = 2 * tig;
        gdn_split_half2(x.x[0], x.x[1], *reinterpret_cast<__half2*>(&s_u.inv.tmp[0][gid][c0]),
                        *reinterpret_cast<__half2*>(&s_u.inv.tmp[1][gid][c0]));
        gdn_split_half2(x.x[2], x.x[3], *reinterpret_cast<__half2*>(&s_u.inv.tmp[0][gid + 8][c0]),
                        *reinterpret_cast<__half2*>(&s_u.inv.tmp[1][gid + 8][c0]));
        gdn_split_half2(x.x[4], x.x[5], *reinterpret_cast<__half2*>(&s_u.inv.tmp[0][gid][c0 + 8]),
                        *reinterpret_cast<__half2*>(&s_u.inv.tmp[1][gid][c0 + 8]));
        gdn_split_half2(x.x[6], x.x[7], *reinterpret_cast<__half2*>(&s_u.inv.tmp[0][gid + 8][c0 + 8]),
                        *reinterpret_cast<__half2*>(&s_u.inv.tmp[1][gid + 8][c0 + 8]));
        __syncwarp();

        mma::tile<16, 16, float> t, t_lo;
        mma::load_ldmatrix(a_hi, T_hi + 16 * kCH2 + 8, kCH2);
        mma::load_ldmatrix(a_lo, T_lo + 16 * kCH2 + 8, kCH2);
        mma::load_ldmatrix_trans(b_hi, tmp_hi, kCH2);
        mma::load_ldmatrix_trans(b_lo, tmp_lo, kCH2);
        gdn_mma_hilo(t, t_lo, a_hi, a_lo, b_hi, b_lo);
        gdn_fold_hilo(t, t_lo);
        gdn_split_half2(-t.x[0], -t.x[1], *reinterpret_cast<__half2*>(&s_T[0][16 + gid][c0]),
                        *reinterpret_cast<__half2*>(&s_T[1][16 + gid][c0]));
        gdn_split_half2(-t.x[2], -t.x[3], *reinterpret_cast<__half2*>(&s_T[0][24 + gid][c0]),
                        *reinterpret_cast<__half2*>(&s_T[1][24 + gid][c0]));
        gdn_split_half2(-t.x[4], -t.x[5], *reinterpret_cast<__half2*>(&s_T[0][16 + gid][c0 + 8]),
                        *reinterpret_cast<__half2*>(&s_T[1][16 + gid][c0 + 8]));
        gdn_split_half2(-t.x[6], -t.x[7], *reinterpret_cast<__half2*>(&s_T[0][24 + gid][c0 + 8]),
                        *reinterpret_cast<__half2*>(&s_T[1][24 + gid][c0 + 8]));
    }

    // Scale s_kv in place by beta * exp(G) in parallel with 3b (no overlap with s_T/s_u.inv).
    constexpr int kHalf2D = kHeadDim / 2;
    for (int idx = tid; idx < kWyChunk * kHalf2D; idx += kWyThreads) {
        const int r = idx / kHalf2D;
        const int h2 = idx % kHalf2D;
        const float sc = s_beta[r] * s_exp_G[r];
        const float2 kh = __half22float2(kv_hi[r * kDH2 + h2]);
        const float2 kl = __half22float2(kv_lo[r * kDH2 + h2]);
        gdn_split_half2(fmaf(kWyInvLoScale, kl.x, kh.x) * sc, fmaf(kWyInvLoScale, kl.y, kh.y) * sc,
                        reinterpret_cast<__half2*>(s_kv[0][r])[h2], reinterpret_cast<__half2*>(s_kv[1][r])[h2]);
    }
    __syncthreads();

    // Helper: compute Out = T * s_kv (32x32 * 32xD) and write coalesced uint4 hi/lo planes to dst_buf.
    // 4 warps split m0 in {0, 16} x half_w in {0, 1} across D/32 32-col bands.
    auto mul_T_and_store = [&](__half* dst_buf) {
        const int mb = warp >> 1; // 0 or 1
        const int m0 = mb * 16;
        const int half_w = warp & 1;
        __half* dst_hi = dst_buf + wu_chunk_base;
        __half* dst_lo = dst_hi + kPlaneElems;
        for (int b32 = half_w; b32 < kHeadDim / 32; b32 += 2) {
            const int d0 = b32 * 32;
            mma::tile<16, 16, float> acc[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                mma::tile<16, 16, float> acc_lo;
                for (int kk = 0; kk <= mb; ++kk) {
                    mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
                    mma::load_ldmatrix(a_hi, T_hi + m0 * kCH2 + kk * 8, kCH2);
                    mma::load_ldmatrix(a_lo, T_lo + m0 * kCH2 + kk * 8, kCH2);
                    mma::load_ldmatrix_trans(b_hi, kv_hi + (kk * 16) * kDH2 + (d0 / 2) + nt * 8, kDH2);
                    mma::load_ldmatrix_trans(b_lo, kv_lo + (kk * 16) * kDH2 + (d0 / 2) + nt * 8, kDH2);
                    gdn_mma_hilo(acc[nt], acc_lo, a_hi, a_lo, b_hi, b_lo);
                }
                gdn_fold_hilo(acc[nt], acc_lo);
            }
            const bool v0 = (m0 + gid) < n;
            const bool v1 = (m0 + gid + 8) < n;
            // Stage hi plane into s_u.stage[warp][16][32] and write 64B coalesced per row, then lo plane.
            const int u_col = lane & 3;
            const int r_sub = lane >> 2;
            auto emit_plane = [&](int is_lo, __half* dst_plane) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c0 = nt * 16 + 2 * tig;
                    __half2 h01, l01, h23, l23, h45, l45, h67, l67;
                    gdn_split_half2(v0 ? acc[nt].x[0] : 0.0f, v0 ? acc[nt].x[1] : 0.0f, h01, l01);
                    gdn_split_half2(v1 ? acc[nt].x[2] : 0.0f, v1 ? acc[nt].x[3] : 0.0f, h23, l23);
                    gdn_split_half2(v0 ? acc[nt].x[4] : 0.0f, v0 ? acc[nt].x[5] : 0.0f, h45, l45);
                    gdn_split_half2(v1 ? acc[nt].x[6] : 0.0f, v1 ? acc[nt].x[7] : 0.0f, h67, l67);
                    *reinterpret_cast<__half2*>(&s_u.stage[warp][gid][c0]) = is_lo ? l01 : h01;
                    *reinterpret_cast<__half2*>(&s_u.stage[warp][gid + 8][c0]) = is_lo ? l23 : h23;
                    *reinterpret_cast<__half2*>(&s_u.stage[warp][gid][c0 + 8]) = is_lo ? l45 : h45;
                    *reinterpret_cast<__half2*>(&s_u.stage[warp][gid + 8][c0 + 8]) = is_lo ? l67 : h67;
                }
                __syncwarp();
                reinterpret_cast<uint4*>(dst_plane + int64_t(m0 + r_sub) * kHeadDim + d0)[u_col] =
                    reinterpret_cast<const uint4*>(s_u.stage[warp][r_sub])[u_col];
                reinterpret_cast<uint4*>(dst_plane + int64_t(m0 + r_sub + 8) * kHeadDim + d0)[u_col] =
                    reinterpret_cast<const uint4*>(s_u.stage[warp][r_sub + 8])[u_col];
                __syncwarp();
            };
            emit_plane(0, dst_hi);
            emit_plane(1, dst_lo);
        }
    };

    // 4. W = T * (beta * exp(G) * K) -> w_buf.
    mul_T_and_store(w_buf);
    __syncthreads();

    // 5. Load beta * V -> s_kv[0/1], then U = T * (beta * V) -> u_buf.
    for (int idx = tid; idx < kWyChunk * kVec4D; idx += kWyThreads) {
        const int r = idx / kVec4D;
        const int d4 = idx % kVec4D;
        float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float bv = 0.0f;
        if (r < n) {
            vv = reinterpret_cast<const float4*>(v + (tok_base + r) * v_tok_stride + h_v * kHeadDim)[d4];
            bv = s_beta[r];
        }
        __half2 hi0, lo0, hi1, lo1;
        gdn_split_half2(vv.x * bv, vv.y * bv, hi0, lo0);
        gdn_split_half2(vv.z * bv, vv.w * bv, hi1, lo1);
        auto* d_hi = reinterpret_cast<__half2*>(&s_kv[0][r][d4 * 4]);
        auto* d_lo = reinterpret_cast<__half2*>(&s_kv[1][r][d4 * 4]);
        d_hi[0] = hi0;
        d_hi[1] = hi1;
        d_lo[0] = lo0;
        d_lo[1] = lo1;
    }
    __syncthreads();
    mul_T_and_store(u_buf);
#endif
}

// Kernel 2 (serial over chunks within a super-chunk, 4 CTAs/head for D=128): propagates fp32 state S^T in registers,
// updates u_buf in place to Delta = U - W * S_prev (hi/lo), writes O_inter = exp(G) * Q * S_prev (fp32), and advances
// fp32 S^T <- exp(G_end) * S^T + Delta_decayed^T * K using emulated-fp32 MMAs.
template <int kHeadDim, int kVTile>
__global__ void __launch_bounds__(kWyThreads, 2)
    k_gdn_wy_recur(const float* __restrict__ q, int64_t q_tok_stride, const float* __restrict__ k, int64_t k_tok_stride,
                   const __half* __restrict__ w_buf, __half* __restrict__ u_buf, float* __restrict__ o_inter_buf,
                   const float* __restrict__ g_buf, float* __restrict__ state, int64_t state_slot_stride,
                   const int32_t* __restrict__ slot_ids, int64_t tok_offset, int64_t super_len, int64_t n_seq_tokens,
                   int64_t n_v_heads, int64_t n_k_heads, int64_t n_chunks, int64_t super_tokens) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)q, (void)q_tok_stride, (void)k, (void)k_tok_stride, (void)w_buf, (void)u_buf, (void)o_inter_buf, (void)g_buf,
        (void)state, (void)state_slot_stride, (void)slot_ids, (void)tok_offset, (void)super_len, (void)n_seq_tokens,
        (void)n_v_heads, (void)n_k_heads, (void)n_chunks, (void)super_tokens;
    NO_DEVICE_CODE;
#else
    static_assert((kHeadDim == 64 || kHeadDim == 128) && kVTile == 32);
    constexpr int kDTiles = kHeadDim / 16;
    constexpr int kVTiles = kVTile / 16;               // 2
    constexpr int kKGroups = kWyWarps / kVTiles;       // 2
    constexpr int kKTilesPerWarp = kDTiles / kKGroups; // 4 (D=128) or 2 (D=64)
    constexpr int kDStr = kHeadDim + 8;
    constexpr int kDH2 = kDStr / 2;
    constexpr int kVStr = kVTile + 8; // 40 halfs
    constexpr int kVH2 = kVStr / 2;   // 20 half2
    constexpr int kVec4D = kHeadDim / 4;
    constexpr int kU4D = kHeadDim / 8;
    constexpr int kU4V = kVTile / 8;
    constexpr int kPlaneElems = kWyChunk * kHeadDim;

    const int v0_cta = int(blockIdx.x) * kVTile;
    const int64_t h_v = int64_t(blockIdx.y);
    const int64_t seq = int64_t(blockIdx.z);
    const int64_t h_k = h_v % n_k_heads;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t head_idx = seq * n_v_heads + h_v;
    const int64_t o_head_base = head_idx * super_tokens * kHeadDim;
    const int64_t g_head_base = head_idx * super_tokens;
    const int64_t tok_seq_base = seq * n_seq_tokens + tok_offset;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int v_block = warp / kKGroups;
    const int k_group = warp % kKGroups;
    const int v0_warp = v_block * 16;
    const int k0_warp = k_group * (kHeadDim / kKGroups);

    float* slot_v0 = state + slot * state_slot_stride + h_v * kHeadDim * kHeadDim + int64_t(v0_cta) * kHeadDim;

    mma::tile<16, 16, float> s_reg[kKTilesPerWarp];
    {
        const int vr0 = v0_warp + gid;
        const int vr1 = vr0 + 8;
#pragma unroll
        for (int kt = 0; kt < kKTilesPerWarp; ++kt) {
            const int kc = k0_warp + kt * 16 + 2 * tig;
            s_reg[kt].x[0] = slot_v0[vr0 * kHeadDim + kc];
            s_reg[kt].x[1] = slot_v0[vr0 * kHeadDim + kc + 1];
            s_reg[kt].x[2] = slot_v0[vr1 * kHeadDim + kc];
            s_reg[kt].x[3] = slot_v0[vr1 * kHeadDim + kc + 1];
            s_reg[kt].x[4] = slot_v0[vr0 * kHeadDim + kc + 8];
            s_reg[kt].x[5] = slot_v0[vr0 * kHeadDim + kc + 9];
            s_reg[kt].x[6] = slot_v0[vr1 * kHeadDim + kc + 8];
            s_reg[kt].x[7] = slot_v0[vr1 * kHeadDim + kc + 9];
        }
    }

    // 40.3 KiB static smem -> 2 CTAs/SM.
    __shared__ __align__(16) __half s_wk[2][kWyChunk][kDStr]; // 17,408 B (W -> Q -> K)
    __shared__ __align__(16) __half s_st[2][kVTile][kDStr];   // 17,408 B (S_prev^T hi/lo)
    __shared__ __align__(16) __half s_u[2][kWyChunk][kVStr];  // 5,120 B  (U -> Delta -> Delta_decayed)
    __shared__ float s_G[kWyChunk];
    __shared__ float s_exp_G[kWyChunk];
    __shared__ float s_decay_end[kWyChunk];

    const auto* wk_hi = reinterpret_cast<const __half2*>(s_wk[0]);
    const auto* wk_lo = reinterpret_cast<const __half2*>(s_wk[1]);
    const auto* st_hi = reinterpret_cast<const __half2*>(s_st[0]);
    const auto* st_lo = reinterpret_cast<const __half2*>(s_st[1]);
    const auto* u_hi = reinterpret_cast<const __half2*>(s_u[0]);
    const auto* u_lo = reinterpret_cast<const __half2*>(s_u[1]);

    for (int64_t c = 0; c < n_chunks; ++c) {
        const int64_t c_off = c * kWyChunk;
        const int n = int(super_len - c_off < kWyChunk ? super_len - c_off : kWyChunk);
        const int64_t wu_chunk_base = (head_idx * n_chunks + c) * 2 * kPlaneElems;

        // 1. Split fp32 S_prev^T -> s_st[0/1] (hi, lo); load G, W[c] -> s_wk[0/1], U[c] -> s_u[0/1].
        {
            const int vr0 = v0_warp + gid;
            const int vr1 = vr0 + 8;
#pragma unroll
            for (int kt = 0; kt < kKTilesPerWarp; ++kt) {
                const int kc = k0_warp + kt * 16 + 2 * tig;
                gdn_split_half2(s_reg[kt].x[0], s_reg[kt].x[1], *reinterpret_cast<__half2*>(&s_st[0][vr0][kc]),
                                *reinterpret_cast<__half2*>(&s_st[1][vr0][kc]));
                gdn_split_half2(s_reg[kt].x[2], s_reg[kt].x[3], *reinterpret_cast<__half2*>(&s_st[0][vr1][kc]),
                                *reinterpret_cast<__half2*>(&s_st[1][vr1][kc]));
                gdn_split_half2(s_reg[kt].x[4], s_reg[kt].x[5], *reinterpret_cast<__half2*>(&s_st[0][vr0][kc + 8]),
                                *reinterpret_cast<__half2*>(&s_st[1][vr0][kc + 8]));
                gdn_split_half2(s_reg[kt].x[6], s_reg[kt].x[7], *reinterpret_cast<__half2*>(&s_st[0][vr1][kc + 8]),
                                *reinterpret_cast<__half2*>(&s_st[1][vr1][kc + 8]));
            }
        }
        if (tid < kWyChunk) {
            const float Gv = g_buf[g_head_base + c_off + tid];
            s_G[tid] = Gv;
            s_exp_G[tid] = tid < n ? expf(Gv) : 0.0f;
        }
        const __half* w_hi_src = w_buf + wu_chunk_base;
        const __half* w_lo_src = w_hi_src + kPlaneElems;
        for (int idx = tid; idx < kWyChunk * kU4D; idx += kWyThreads) {
            const int r = idx / kU4D;
            const int u = idx % kU4D;
            reinterpret_cast<uint4*>(s_wk[0][r])[u] = reinterpret_cast<const uint4*>(w_hi_src + r * kHeadDim)[u];
            reinterpret_cast<uint4*>(s_wk[1][r])[u] = reinterpret_cast<const uint4*>(w_lo_src + r * kHeadDim)[u];
        }
        __half* u_hi_ptr = u_buf + wu_chunk_base + v0_cta;
        __half* u_lo_ptr = u_hi_ptr + kPlaneElems;
        for (int idx = tid; idx < kWyChunk * kU4V; idx += kWyThreads) {
            const int r = idx / kU4V;
            const int u = idx % kU4V;
            reinterpret_cast<uint4*>(s_u[0][r])[u] = reinterpret_cast<const uint4*>(u_hi_ptr + r * kHeadDim)[u];
            reinterpret_cast<uint4*>(s_u[1][r])[u] = reinterpret_cast<const uint4*>(u_lo_ptr + r * kHeadDim)[u];
        }
        __syncthreads();

        if (tid < kWyChunk) {
            const float G_end = s_G[n - 1];
            s_decay_end[tid] = tid < n ? expf(G_end - s_G[tid]) : 0.0f;
        }

        // 2. Delta = U - W * S_prev into s_u[0/1] (4 warps own disjoint 16x16 tiles of 32x32).
        {
            const int m0 = (warp >> 1) * 16;
            const int vt = warp & 1;
            const int c0 = vt * 16 + 2 * tig;
            mma::tile<16, 16, float> ws, ws_lo;
#pragma unroll
            for (int kk = 0; kk < kDTiles; ++kk) {
                mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
                mma::load_ldmatrix(a_hi, wk_hi + m0 * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(a_lo, wk_lo + m0 * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(b_hi, st_hi + (vt * 16) * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(b_lo, st_lo + (vt * 16) * kDH2 + kk * 8, kDH2);
                gdn_mma_hilo(ws, ws_lo, a_hi, a_lo, b_hi, b_lo);
            }
            gdn_fold_hilo(ws, ws_lo);
            const int r0 = m0 + gid, r1 = r0 + 8;
            auto sub_and_split = [&](int r, int col, float ws0, float ws1) {
                const float2 uh = __half22float2(*reinterpret_cast<const __half2*>(&s_u[0][r][col]));
                const float2 ul = __half22float2(*reinterpret_cast<const __half2*>(&s_u[1][r][col]));
                const float d0 = r < n ? (fmaf(kWyInvLoScale, ul.x, uh.x) - ws0) : 0.0f;
                const float d1 = r < n ? (fmaf(kWyInvLoScale, ul.y, uh.y) - ws1) : 0.0f;
                gdn_split_half2(d0, d1, *reinterpret_cast<__half2*>(&s_u[0][r][col]),
                                *reinterpret_cast<__half2*>(&s_u[1][r][col]));
            };
            sub_and_split(r0, c0, ws.x[0], ws.x[1]);
            sub_and_split(r1, c0, ws.x[2], ws.x[3]);
            sub_and_split(r0, c0 + 8, ws.x[4], ws.x[5]);
            sub_and_split(r1, c0 + 8, ws.x[6], ws.x[7]);
        }
        __syncthreads();

        // 3. Write Delta (hi/lo) back to u_buf in place, scale s_u in place by decay_end, and load Q -> s_wk[0/1].
        for (int idx = tid; idx < kWyChunk * kU4V; idx += kWyThreads) {
            const int r = idx / kU4V;
            const int u = idx % kU4V;
            const uint4 d_hi = reinterpret_cast<const uint4*>(s_u[0][r])[u];
            const uint4 d_lo = reinterpret_cast<const uint4*>(s_u[1][r])[u];
            reinterpret_cast<uint4*>(u_hi_ptr + r * kHeadDim)[u] = d_hi;
            reinterpret_cast<uint4*>(u_lo_ptr + r * kHeadDim)[u] = d_lo;
            const float dec = s_decay_end[r];
            auto* dst_hi = reinterpret_cast<__half2*>(&s_u[0][r][u * 8]);
            auto* dst_lo = reinterpret_cast<__half2*>(&s_u[1][r][u * 8]);
            const auto* s_hi = reinterpret_cast<const __half2*>(&d_hi);
            const auto* s_lo = reinterpret_cast<const __half2*>(&d_lo);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fh = __half22float2(s_hi[j]);
                const float2 fl = __half22float2(s_lo[j]);
                gdn_split_half2(fmaf(kWyInvLoScale, fl.x, fh.x) * dec, fmaf(kWyInvLoScale, fl.y, fh.y) * dec, dst_hi[j],
                                dst_lo[j]);
            }
        }
        for (int idx = tid; idx < kWyChunk * kVec4D; idx += kWyThreads) {
            const int r = idx / kVec4D;
            const int d4 = idx % kVec4D;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < n)
                qv = reinterpret_cast<const float4*>(q + (tok_seq_base + c_off + r) * q_tok_stride +
                                                     h_k * kHeadDim)[d4];
            __half2 hi0, lo0, hi1, lo1;
            gdn_split_half2(qv.x, qv.y, hi0, lo0);
            gdn_split_half2(qv.z, qv.w, hi1, lo1);
            auto* d_hi = reinterpret_cast<__half2*>(&s_wk[0][r][d4 * 4]);
            auto* d_lo = reinterpret_cast<__half2*>(&s_wk[1][r][d4 * 4]);
            d_hi[0] = hi0;
            d_hi[1] = hi1;
            d_lo[0] = lo0;
            d_lo[1] = lo1;
        }
        __syncthreads();

        // 4. O_inter = diag(exp(G)) * Q * S_prev -> o_inter_buf (fp32, head-major float2 stores).
        {
            const int m0 = (warp >> 1) * 16;
            const int vt = warp & 1;
            const int c0 = vt * 16 + 2 * tig;
            mma::tile<16, 16, float> qs, qs_lo;
#pragma unroll
            for (int kk = 0; kk < kDTiles; ++kk) {
                mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
                mma::load_ldmatrix(a_hi, wk_hi + m0 * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(a_lo, wk_lo + m0 * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(b_hi, st_hi + (vt * 16) * kDH2 + kk * 8, kDH2);
                mma::load_ldmatrix(b_lo, st_lo + (vt * 16) * kDH2 + kk * 8, kDH2);
                gdn_mma_hilo(qs, qs_lo, a_hi, a_lo, b_hi, b_lo);
            }
            gdn_fold_hilo(qs, qs_lo);
            const int r0 = m0 + gid, r1 = r0 + 8;
            const float e0 = s_exp_G[r0];
            const float e1 = s_exp_G[r1];
            float* o_base = o_inter_buf + o_head_base + c_off * kHeadDim + v0_cta;
            if (r0 < n) {
                *reinterpret_cast<float2*>(&o_base[r0 * kHeadDim + c0]) = make_float2(qs.x[0] * e0, qs.x[1] * e0);
                *reinterpret_cast<float2*>(&o_base[r0 * kHeadDim + c0 + 8]) = make_float2(qs.x[4] * e0, qs.x[5] * e0);
            }
            if (r1 < n) {
                *reinterpret_cast<float2*>(&o_base[r1 * kHeadDim + c0]) = make_float2(qs.x[2] * e1, qs.x[3] * e1);
                *reinterpret_cast<float2*>(&o_base[r1 * kHeadDim + c0 + 8]) = make_float2(qs.x[6] * e1, qs.x[7] * e1);
            }
        }
        __syncthreads();

        // 5. Load K -> s_wk[0/1] (hi, lo), then update fp32 S^T <- exp(G_end) * S^T + Delta_decayed^T * K.
        for (int idx = tid; idx < kWyChunk * kVec4D; idx += kWyThreads) {
            const int r = idx / kVec4D;
            const int d4 = idx % kVec4D;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < n)
                kv = reinterpret_cast<const float4*>(k + (tok_seq_base + c_off + r) * k_tok_stride +
                                                     h_k * kHeadDim)[d4];
            __half2 hi0, lo0, hi1, lo1;
            gdn_split_half2(kv.x, kv.y, hi0, lo0);
            gdn_split_half2(kv.z, kv.w, hi1, lo1);
            auto* d_hi = reinterpret_cast<__half2*>(&s_wk[0][r][d4 * 4]);
            auto* d_lo = reinterpret_cast<__half2*>(&s_wk[1][r][d4 * 4]);
            d_hi[0] = hi0;
            d_hi[1] = hi1;
            d_lo[0] = lo0;
            d_lo[1] = lo1;
        }
        __syncthreads();

        const float decay_chunk = s_exp_G[n - 1];
        const int n_tc = (n + 15) / 16;
#pragma unroll
        for (int kt = 0; kt < kKTilesPerWarp; ++kt) {
#pragma unroll
            for (int l = 0; l < 8; ++l)
                s_reg[kt].x[l] *= decay_chunk;
            const int k_tile = (k0_warp / 16) + kt;
            mma::tile<16, 16, float> s_lo;
            for (int tc = 0; tc < n_tc; ++tc) {
                mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
                mma::load_ldmatrix_trans(a_hi, u_hi + (tc * 16) * kVH2 + v_block * 8, kVH2);
                mma::load_ldmatrix_trans(a_lo, u_lo + (tc * 16) * kVH2 + v_block * 8, kVH2);
                mma::load_ldmatrix_trans(b_hi, wk_hi + (tc * 16) * kDH2 + k_tile * 8, kDH2);
                mma::load_ldmatrix_trans(b_lo, wk_lo + (tc * 16) * kDH2 + k_tile * 8, kDH2);
                gdn_mma_hilo(s_reg[kt], s_lo, a_hi, a_lo, b_hi, b_lo);
            }
            gdn_fold_hilo(s_reg[kt], s_lo);
        }
        __syncthreads();
    }

    // Store final fp32 S^T back to state slot.
    {
        const int vr0 = v0_warp + gid;
        const int vr1 = vr0 + 8;
#pragma unroll
        for (int kt = 0; kt < kKTilesPerWarp; ++kt) {
            const int kc = k0_warp + kt * 16 + 2 * tig;
            slot_v0[vr0 * kHeadDim + kc] = s_reg[kt].x[0];
            slot_v0[vr0 * kHeadDim + kc + 1] = s_reg[kt].x[1];
            slot_v0[vr1 * kHeadDim + kc] = s_reg[kt].x[2];
            slot_v0[vr1 * kHeadDim + kc + 1] = s_reg[kt].x[3];
            slot_v0[vr0 * kHeadDim + kc + 8] = s_reg[kt].x[4];
            slot_v0[vr0 * kHeadDim + kc + 9] = s_reg[kt].x[5];
            slot_v0[vr1 * kHeadDim + kc + 8] = s_reg[kt].x[6];
            slot_v0[vr1 * kHeadDim + kc + 9] = s_reg[kt].x[7];
        }
    }
#endif
}

// Kernel 3 (parallel over chunks x heads x seqs): computes P = tril(exp(G_i - G_j) * Q_i . K_j) and
// O = scale * (O_inter + P * Delta) using emulated-fp32 MMAs with 64B-coalesced float4 global output stores.
template <int kHeadDim>
__global__ void __launch_bounds__(kWyThreads, 2)
    k_gdn_wy_out(const float* __restrict__ q, int64_t q_tok_stride, const float* __restrict__ k, int64_t k_tok_stride,
                 const __half* __restrict__ delta_buf, const float* __restrict__ o_inter_buf,
                 const float* __restrict__ g_buf, float* __restrict__ out, int64_t tok_offset, int64_t seg_len,
                 int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t n_chunks, int64_t super_tokens,
                 float scale) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)q, (void)q_tok_stride, (void)k, (void)k_tok_stride, (void)delta_buf, (void)o_inter_buf, (void)g_buf,
        (void)out, (void)tok_offset, (void)seg_len, (void)n_seq_tokens, (void)n_v_heads, (void)n_k_heads,
        (void)n_chunks, (void)super_tokens, (void)scale;
    NO_DEVICE_CODE;
#else
    static_assert(kHeadDim == 64 || kHeadDim == 128);
    constexpr int kDTiles = kHeadDim / 16;
    constexpr int kDStr = kHeadDim + 8;
    constexpr int kDH2 = kDStr / 2;
    constexpr int kCStr = kWyChunk + 8; // 40 halfs
    constexpr int kCH2 = kCStr / 2;     // 20 half2
    constexpr int kVPass = 64;          // 64 V-cols per pass (2 passes for D=128, 1 pass for D=64)
    constexpr int kVStr = kVPass + 8;   // 72 halfs
    constexpr int kVH2 = kVStr / 2;     // 36 half2
    constexpr int kVec4D = kHeadDim / 4;
    constexpr int kU4V = kVPass / 8;    // 8 uint4s per 64-col half row
    constexpr int kPlaneElems = kWyChunk * kHeadDim;

    const int64_t chunk_id = int64_t(blockIdx.x);
    const int64_t h_v = int64_t(blockIdx.y);
    const int64_t seq = int64_t(blockIdx.z);
    const int64_t h_k = h_v % n_k_heads;
    const int64_t c_off = chunk_id * kWyChunk;
    const int n = int(seg_len - c_off < kWyChunk ? seg_len - c_off : kWyChunk);
    const int64_t tok_base = seq * n_seq_tokens + tok_offset + c_off;
    const int64_t head_idx = seq * n_v_heads + h_v;
    const int64_t d_chunk_base = (head_idx * n_chunks + chunk_id) * 2 * kPlaneElems;
    const int64_t o_inter_base = (head_idx * super_tokens + c_off) * kHeadDim;
    const int64_t g_base = head_idx * super_tokens + c_off;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // 44.2 KiB static smem -> 2 CTAs/SM.
    __shared__ __align__(16) __half s_q[2][kWyChunk][kDStr]; // 17,408 B
    __shared__ __align__(16) __half s_p[2][kWyChunk][kCStr]; // 5,120 B
    __shared__ __align__(16) union {
        __half k[2][kWyChunk][kDStr];     // 17,408 B
        __half delta[2][kWyChunk][kVStr]; // 9,216 B <= 17,408 B
    } s_buf;
    __shared__ __align__(16) float s_out[kWyWarps][16][16]; // 4,096 B
    __shared__ float s_G[kWyChunk];

    const auto* q_hi = reinterpret_cast<const __half2*>(s_q[0]);
    const auto* q_lo = reinterpret_cast<const __half2*>(s_q[1]);
    const auto* k_hi = reinterpret_cast<const __half2*>(s_buf.k[0]);
    const auto* k_lo = reinterpret_cast<const __half2*>(s_buf.k[1]);
    const auto* p_hi = reinterpret_cast<const __half2*>(s_p[0]);
    const auto* p_lo = reinterpret_cast<const __half2*>(s_p[1]);
    const auto* d_hi = reinterpret_cast<const __half2*>(s_buf.delta[0]);
    const auto* d_lo = reinterpret_cast<const __half2*>(s_buf.delta[1]);

    // 1. Load G, Q -> s_q[0/1], K -> s_buf.k[0/1].
    if (tid < kWyChunk)
        s_G[tid] = g_buf[g_base + tid];
    for (int idx = tid; idx < kWyChunk * kVec4D; idx += kWyThreads) {
        const int r = idx / kVec4D;
        const int d4 = idx % kVec4D;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv = qv;
        if (r < n) {
            qv = reinterpret_cast<const float4*>(q + (tok_base + r) * q_tok_stride + h_k * kHeadDim)[d4];
            kv = reinterpret_cast<const float4*>(k + (tok_base + r) * k_tok_stride + h_k * kHeadDim)[d4];
        }
        __half2 qh0, ql0, qh1, ql1, kh0, kl0, kh1, kl1;
        gdn_split_half2(qv.x, qv.y, qh0, ql0);
        gdn_split_half2(qv.z, qv.w, qh1, ql1);
        gdn_split_half2(kv.x, kv.y, kh0, kl0);
        gdn_split_half2(kv.z, kv.w, kh1, kl1);
        auto* qdh = reinterpret_cast<__half2*>(&s_q[0][r][d4 * 4]);
        auto* qdl = reinterpret_cast<__half2*>(&s_q[1][r][d4 * 4]);
        qdh[0] = qh0;
        qdh[1] = qh1;
        qdl[0] = ql0;
        qdl[1] = ql1;
        auto* kdh = reinterpret_cast<__half2*>(&s_buf.k[0][r][d4 * 4]);
        auto* kdl = reinterpret_cast<__half2*>(&s_buf.k[1][r][d4 * 4]);
        kdh[0] = kh0;
        kdh[1] = kh1;
        kdl[0] = kl0;
        kdl[1] = kl1;
    }
    __syncthreads();

    // 2. P = tril(exp(G_i - G_j) * (Q_i . K_j)) across the 3 lower-triangular 16x16 blocks (warps 0, 1, 2).
    if (warp < 3) {
        const int bm = (warp == 0) ? 0 : 16;
        const int bn = (warp == 1) ? 16 : 0;
        mma::tile<16, 16, float> blk, blk_lo;
#pragma unroll
        for (int kk = 0; kk < kDTiles; ++kk) {
            mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
            mma::load_ldmatrix(a_hi, q_hi + bm * kDH2 + kk * 8, kDH2);
            mma::load_ldmatrix(a_lo, q_lo + bm * kDH2 + kk * 8, kDH2);
            mma::load_ldmatrix(b_hi, k_hi + bn * kDH2 + kk * 8, kDH2);
            mma::load_ldmatrix(b_lo, k_lo + bn * kDH2 + kk * 8, kDH2);
            gdn_mma_hilo(blk, blk_lo, a_hi, a_lo, b_hi, b_lo);
        }
        gdn_fold_hilo(blk, blk_lo);
        const int r0 = bm + gid, r1 = r0 + 8;
        const int c0 = bn + 2 * tig, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
        const float p0 = (r0 >= c0 && r0 < n) ? blk.x[0] * expf(s_G[r0] - s_G[c0]) : 0.0f;
        const float p1 = (r0 >= c1 && r0 < n) ? blk.x[1] * expf(s_G[r0] - s_G[c1]) : 0.0f;
        const float p2 = (r1 >= c0 && r1 < n) ? blk.x[2] * expf(s_G[r1] - s_G[c0]) : 0.0f;
        const float p3 = (r1 >= c1 && r1 < n) ? blk.x[3] * expf(s_G[r1] - s_G[c1]) : 0.0f;
        const float p4 = (r0 >= c2 && r0 < n) ? blk.x[4] * expf(s_G[r0] - s_G[c2]) : 0.0f;
        const float p5 = (r0 >= c3 && r0 < n) ? blk.x[5] * expf(s_G[r0] - s_G[c3]) : 0.0f;
        const float p6 = (r1 >= c2 && r1 < n) ? blk.x[6] * expf(s_G[r1] - s_G[c2]) : 0.0f;
        const float p7 = (r1 >= c3 && r1 < n) ? blk.x[7] * expf(s_G[r1] - s_G[c3]) : 0.0f;
        gdn_split_half2(p0, p1, *reinterpret_cast<__half2*>(&s_p[0][r0][c0]),
                        *reinterpret_cast<__half2*>(&s_p[1][r0][c0]));
        gdn_split_half2(p2, p3, *reinterpret_cast<__half2*>(&s_p[0][r1][c0]),
                        *reinterpret_cast<__half2*>(&s_p[1][r1][c0]));
        gdn_split_half2(p4, p5, *reinterpret_cast<__half2*>(&s_p[0][r0][c2]),
                        *reinterpret_cast<__half2*>(&s_p[1][r0][c2]));
        gdn_split_half2(p6, p7, *reinterpret_cast<__half2*>(&s_p[0][r1][c2]),
                        *reinterpret_cast<__half2*>(&s_p[1][r1][c2]));
    }
    __syncthreads();

    // 3. For each 64-col V pass: load Delta (hi/lo) -> s_buf.delta, compute O = scale * (O_inter + P * Delta).
    const int mb = warp >> 1; // 0 or 1
    const int m0 = mb * 16;
    const int half_w = warp & 1;
    const int f4 = lane & 3;
    const int r_lo = lane >> 2;
    const int lc0 = 2 * tig;
    for (int v0 = 0; v0 < kHeadDim; v0 += kVPass) {
        const __half* d_hi_src = delta_buf + d_chunk_base + v0;
        const __half* d_lo_src = d_hi_src + kPlaneElems;
        for (int idx = tid; idx < kWyChunk * kU4V; idx += kWyThreads) {
            const int r = idx / kU4V;
            const int u = idx % kU4V;
            reinterpret_cast<uint4*>(s_buf.delta[0][r])[u] = reinterpret_cast<const uint4*>(d_hi_src + r * kHeadDim)[u];
            reinterpret_cast<uint4*>(s_buf.delta[1][r])[u] = reinterpret_cast<const uint4*>(d_lo_src + r * kHeadDim)[u];
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int vt = half_w * 2 + sub; // 0..3 within the 64-col pass
            mma::tile<16, 16, float> acc, acc_lo;
            for (int kk = 0; kk <= mb; ++kk) {
                mma::tile<16, 8, __half2> a_hi, a_lo, b_hi, b_lo;
                mma::load_ldmatrix(a_hi, p_hi + m0 * kCH2 + kk * 8, kCH2);
                mma::load_ldmatrix(a_lo, p_lo + m0 * kCH2 + kk * 8, kCH2);
                mma::load_ldmatrix_trans(b_hi, d_hi + (kk * 16) * kVH2 + vt * 8, kVH2);
                mma::load_ldmatrix_trans(b_lo, d_lo + (kk * 16) * kVH2 + vt * 8, kVH2);
                gdn_mma_hilo(acc, acc_lo, a_hi, a_lo, b_hi, b_lo);
            }
            gdn_fold_hilo(acc, acc_lo);
            const int col_base = v0 + vt * 16;
            const int r0 = m0 + gid, r1 = r0 + 8;
            const float* oi_base = o_inter_buf + o_inter_base + col_base;
            if (r0 < n) {
                const float2 oi01 = *reinterpret_cast<const float2*>(&oi_base[r0 * kHeadDim + lc0]);
                const float2 oi45 = *reinterpret_cast<const float2*>(&oi_base[r0 * kHeadDim + lc0 + 8]);
                s_out[warp][gid][lc0] = (oi01.x + acc.x[0]) * scale;
                s_out[warp][gid][lc0 + 1] = (oi01.y + acc.x[1]) * scale;
                s_out[warp][gid][lc0 + 8] = (oi45.x + acc.x[4]) * scale;
                s_out[warp][gid][lc0 + 9] = (oi45.y + acc.x[5]) * scale;
            }
            if (r1 < n) {
                const float2 oi23 = *reinterpret_cast<const float2*>(&oi_base[r1 * kHeadDim + lc0]);
                const float2 oi67 = *reinterpret_cast<const float2*>(&oi_base[r1 * kHeadDim + lc0 + 8]);
                s_out[warp][gid + 8][lc0] = (oi23.x + acc.x[2]) * scale;
                s_out[warp][gid + 8][lc0 + 1] = (oi23.y + acc.x[3]) * scale;
                s_out[warp][gid + 8][lc0 + 8] = (oi67.x + acc.x[6]) * scale;
                s_out[warp][gid + 8][lc0 + 9] = (oi67.y + acc.x[7]) * scale;
            }
            __syncwarp();

            if (m0 + r_lo < n) {
                float* dst = out + ((tok_base + m0 + r_lo) * n_v_heads + h_v) * kHeadDim + col_base;
                reinterpret_cast<float4*>(dst)[f4] = reinterpret_cast<const float4*>(s_out[warp][r_lo])[f4];
            }
            if (m0 + r_lo + 8 < n) {
                float* dst = out + ((tok_base + m0 + r_lo + 8) * n_v_heads + h_v) * kHeadDim + col_base;
                reinterpret_cast<float4*>(dst)[f4] = reinterpret_cast<const float4*>(s_out[warp][r_lo + 8])[f4];
            }
            __syncwarp();
        }
        __syncthreads();
    }
#endif
}

__global__ void k_gdn_copy_state_snapshot(const float* __restrict__ state, int64_t state_slot_stride,
                                          const int32_t* __restrict__ slot_ids, float* __restrict__ snapshot_out,
                                          int64_t snapshot_slot_stride, int64_t n_elems) {
    const int64_t seq = int64_t(blockIdx.y);
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems)
        return;
    const int64_t slot = int64_t(slot_ids[seq]);
    snapshot_out[seq * snapshot_slot_stride + idx] = state[slot * state_slot_stride + idx];
}

template <int kHeadDim>
void launch_gdn_wy_segment(const float* q, int64_t q_s, const float* k, int64_t k_s, const float* v, int64_t v_s,
                           const float* g, const float* beta, float* state, int64_t state_slot_stride,
                           const int32_t* slot_ids, float* out, int64_t tok_offset, int64_t seg_len,
                           int64_t n_seq_tokens, int64_t n_seqs, int64_t n_v_heads, int64_t n_k_heads, float scale,
                           Workspace ws, int64_t max_super_chunks, cudaStream_t stream) {
    const dim3 cblock(WARP_SIZE, kWyWarps, 1);
    const int64_t super_step = max_super_chunks * kWyChunk;
    auto* ws_bytes = static_cast<std::byte*>(ws.data);

    for (int64_t s_off = 0; s_off < seg_len; s_off += super_step) {
        const int64_t cur_len = std::min(super_step, seg_len - s_off);
        const int64_t cur_chunks = (cur_len + kWyChunk - 1) / kWyChunk;
        const int64_t cur_super_tokens = cur_chunks * kWyChunk;
        const WyScratchLayout l = compute_wy_scratch(n_seqs, n_v_heads, kHeadDim, cur_chunks);
        auto* w_buf = reinterpret_cast<__half*>(ws_bytes + l.w_off);
        auto* u_buf = reinterpret_cast<__half*>(ws_bytes + l.u_off);
        auto* o_inter_buf = reinterpret_cast<float*>(ws_bytes + l.o_inter_off);
        auto* g_buf = reinterpret_cast<float*>(ws_bytes + l.g_off);

        const dim3 grid_chunks{unsigned(cur_chunks), unsigned(n_v_heads), unsigned(n_seqs)};
        k_gdn_wy_prep<kHeadDim><<<grid_chunks, cblock, 0, stream>>>(
            k, k_s, v, v_s, g, beta, w_buf, u_buf, g_buf, tok_offset + s_off, cur_len, n_seq_tokens, n_v_heads,
            n_k_heads, cur_chunks, cur_super_tokens);
        gpu::check_last_error("gdn_wy_prep");

        const dim3 grid_recur{unsigned(kHeadDim / kWyVTile), unsigned(n_v_heads), unsigned(n_seqs)};
        k_gdn_wy_recur<kHeadDim, kWyVTile><<<grid_recur, cblock, 0, stream>>>(
            q, q_s, k, k_s, w_buf, u_buf, o_inter_buf, g_buf, state, state_slot_stride, slot_ids, tok_offset + s_off,
            cur_len, n_seq_tokens, n_v_heads, n_k_heads, cur_chunks, cur_super_tokens);
        gpu::check_last_error("gdn_wy_recur");

        k_gdn_wy_out<kHeadDim><<<grid_chunks, cblock, 0, stream>>>(
            q, q_s, k, k_s, u_buf, o_inter_buf, g_buf, out, tok_offset + s_off, cur_len, n_seq_tokens, n_v_heads,
            n_k_heads, cur_chunks, cur_super_tokens, scale);
        gpu::check_last_error("gdn_wy_out");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_commit_verify

__global__ void k_gdn_commit_verify(const float* scratch_base, int64_t scratch_entry_stride, int64_t scratch_max_width,
                                    float* dst_base, int64_t dst_slot_stride, const int32_t* __restrict__ slot_ids_dev,
                                    const int32_t* __restrict__ n_accepted_dev, int64_t max_accepted, int64_t n_elems) {
    const int64_t seq = blockIdx.y;
    const int32_t accepted = n_accepted_dev[seq];
    if (accepted <= 0 || int64_t(accepted) > max_accepted)
        return;

    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems)
        return;

    const int64_t slot = int64_t(slot_ids_dev[seq]);
    const int64_t w = int64_t(accepted - 1);
    const float* src = scratch_base + (seq * scratch_max_width + w) * scratch_entry_stride;
    float* dst = dst_base + slot * dst_slot_stride;
    dst[idx] = src[idx];
}

} // namespace

void gdn_gates(const float* beta_in, const float* alpha_in, int64_t ba_stride, const float* ssm_dt, const float* ssm_a,
               float* beta_out, float* g_out, int64_t n_tokens, int64_t n_v_heads, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_v_heads <= 0)
        fatal("gdn_gates: invalid n_v_heads {}", n_v_heads);
    const int64_t stride = (ba_stride == 0) ? n_v_heads : ba_stride;
    if (stride < n_v_heads)
        fatal("gdn_gates: ba_stride {} < n_v_heads {}", stride, n_v_heads);

    const int64_t n_total = n_tokens * n_v_heads;
    const int64_t blocks = (n_total + kGdnBlockSize - 1) / kGdnBlockSize;
    k_gdn_gates<<<unsigned(blocks), kGdnBlockSize, 0, stream>>>(beta_in, alpha_in, stride, ssm_dt, ssm_a, beta_out,
                                                                g_out, n_total, n_v_heads);
    gpu::check_last_error("gdn_gates");
}

void gdn_conv_silu(const float* qkv_in, int64_t qkv_in_stride, const float* weight, float* conv_state,
                   int64_t conv_state_slot_stride, const int32_t* slot_ids, float* qkv_out, float* stash_conv_out,
                   int64_t stash_entry_stride, int64_t stash_max_width, int64_t snapshot_pos, float* snapshot_out,
                   int64_t snapshot_slot_stride, int64_t n_seqs, int64_t n_seq_tokens, int64_t conv_dim, int64_t d_conv,
                   cudaStream_t stream) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    if (conv_dim <= 0 || d_conv < 2)
        fatal("gdn_conv_silu: invalid conv_dim {} or d_conv {}", conv_dim, d_conv);
    const int64_t in_stride = (qkv_in_stride == 0) ? conv_dim : qkv_in_stride;
    if (in_stride < conv_dim)
        fatal("gdn_conv_silu: qkv_in_stride {} < conv_dim {}", in_stride, conv_dim);
    if (stash_conv_out != nullptr && stash_max_width < n_seq_tokens)
        fatal("gdn_conv_silu: stash_max_width {} < n_seq_tokens {}", stash_max_width, n_seq_tokens);

    // Before the conv kernels below, which overwrite the slot's history.
    if (snapshot_pos != -1)
        conv_history_snapshot("gdn_conv_silu snapshot", qkv_in, in_stride, conv_state, conv_state_slot_stride, slot_ids,
                              snapshot_out, snapshot_slot_stride, n_seqs, n_seq_tokens, snapshot_pos, conv_dim,
                              d_conv - 1, stream);

    const unsigned ch_blocks = unsigned((conv_dim + kConvBlockSize - 1) / kConvBlockSize);

    if (d_conv == 4 && stash_conv_out == nullptr && n_seq_tokens > 32) {
        constexpr int kTokTile = 32;
        const dim3 grid(ch_blocks, unsigned((n_seq_tokens + kTokTile - 1) / kTokTile), unsigned(n_seqs));
        k_gdn_conv_silu_long<4, kTokTile><<<grid, kConvBlockSize, 0, stream>>>(
            qkv_in, in_stride, weight, conv_state, conv_state_slot_stride, slot_ids, qkv_out, n_seq_tokens, conv_dim);
        gpu::check_last_error("gdn_conv_silu_long");

        const dim3 upd_grid(ch_blocks, unsigned(n_seqs));
        k_gdn_conv_update_state<<<upd_grid, kConvBlockSize, 0, stream>>>(
            qkv_in, in_stride, conv_state, conv_state_slot_stride, slot_ids, n_seq_tokens, conv_dim, d_conv);
        gpu::check_last_error("gdn_conv_update_state");
        return;
    }

    const dim3 grid(ch_blocks, unsigned(n_seqs));
    if (d_conv == 4) {
        k_gdn_conv_silu_short<4><<<grid, kConvBlockSize, 0, stream>>>(
            qkv_in, in_stride, weight, conv_state, conv_state_slot_stride, slot_ids, qkv_out, stash_conv_out,
            stash_entry_stride, stash_max_width, n_seq_tokens, conv_dim);
    } else {
        k_gdn_conv_silu_general<<<grid, kConvBlockSize, 0, stream>>>(
            qkv_in, in_stride, weight, conv_state, conv_state_slot_stride, slot_ids, qkv_out, stash_conv_out,
            stash_entry_stride, stash_max_width, n_seq_tokens, conv_dim, d_conv);
    }
    gpu::check_last_error("gdn_conv_silu");
}

void gdn_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                   int64_t v_tok_stride, const float* g, const float* beta, float* state, int64_t state_slot_stride,
                   const int32_t* slot_ids, float* out, float* stash_state_out, int64_t stash_entry_stride,
                   int64_t stash_max_width, int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads,
                   int64_t head_dim, cudaStream_t stream) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    if (n_v_heads <= 0 || n_k_heads <= 0 || n_v_heads % n_k_heads != 0)
        fatal("gdn_recurrent: invalid head counts n_v_heads={}, n_k_heads={}", n_v_heads, n_k_heads);
    if (stash_state_out != nullptr && stash_max_width < n_seq_tokens)
        fatal("gdn_recurrent: stash_max_width {} < n_seq_tokens {}", stash_max_width, n_seq_tokens);

    const int64_t min_qk_stride = n_k_heads * head_dim;
    const int64_t min_v_stride = n_v_heads * head_dim;
    const int64_t q_s = (q_tok_stride == 0) ? min_qk_stride : q_tok_stride;
    const int64_t k_s = (k_tok_stride == 0) ? min_qk_stride : k_tok_stride;
    const int64_t v_s = (v_tok_stride == 0) ? min_v_stride : v_tok_stride;
    if (q_s < min_qk_stride || k_s < min_qk_stride || v_s < min_v_stride)
        fatal("gdn_recurrent: invalid token strides q={}, k={} (min {}), v={} (min {})", q_s, k_s, min_qk_stride, v_s,
              min_v_stride);
    const float scale = 1.0f / std::sqrt(float(head_dim));

    constexpr int kColsPerWarp = 4;
    const int nsm = gpu::current_device_info().sm_count;
    int num_warps = 4;
    while (num_warps > 1 && n_v_heads * n_seqs * (head_dim / (kColsPerWarp * num_warps)) < nsm)
        num_warps /= 2;

    const dim3 grid(unsigned(n_v_heads), unsigned(n_seqs),
                    unsigned((head_dim + kColsPerWarp * num_warps - 1) / (kColsPerWarp * num_warps)));
    const dim3 block(WARP_SIZE, unsigned(num_warps), 1);

    switch (head_dim) {
    case 16:
        k_gdn_recurrent<16, kColsPerWarp><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
            stash_entry_stride, stash_max_width, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    case 32:
        k_gdn_recurrent<32, kColsPerWarp><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
            stash_entry_stride, stash_max_width, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    case 64:
        k_gdn_recurrent<64, kColsPerWarp><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
            stash_entry_stride, stash_max_width, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    case 128:
        k_gdn_recurrent<128, kColsPerWarp><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
            stash_entry_stride, stash_max_width, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    default:
        fatal("gdn_recurrent: unsupported head_dim {}", head_dim);
    }
    gpu::check_last_error("gdn_recurrent");
}

size_t gdn_prefill_workspace_bytes(int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t head_dim) {
    if (n_seqs <= 0 || n_seq_tokens < kWyChunk || n_v_heads <= 0 || !gdn_wy_supported(head_dim))
        return 0;
    const int64_t need_chunks = (n_seq_tokens + kWyChunk - 1) / kWyChunk;
    const size_t one_chunk = compute_wy_scratch(n_seqs, n_v_heads, head_dim, 1).total_bytes;
    constexpr size_t kMaxWyWsBytes = size_t(64) << 20;
    const int64_t fit_chunks = std::max<int64_t>(1, int64_t(kMaxWyWsBytes / std::max<size_t>(one_chunk, 1)));
    const int64_t chunks = std::min({need_chunks, int64_t(kWyMaxSuperChunks), fit_chunks});
    return compute_wy_scratch(n_seqs, n_v_heads, head_dim, chunks).total_bytes;
}

void gdn_prefill_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                           int64_t v_tok_stride, const float* g, const float* beta, float* state,
                           int64_t state_slot_stride, const int32_t* slot_ids, float* out, int64_t snapshot_pos,
                           float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                           int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t head_dim,
                           cudaStream_t stream, Workspace ws) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    if (n_v_heads != kPrefillVpk * n_k_heads)
        fatal("gdn_prefill_recurrent: needs {} value heads per key head, got n_v_heads={}, n_k_heads={}", kPrefillVpk,
              n_v_heads, n_k_heads);
    if (head_dim < kPrefillCols || head_dim % kPrefillCols != 0 || head_dim % kPrefillRowGroups != 0)
        fatal("gdn_prefill_recurrent: unsupported head_dim {} (a multiple of {})", head_dim, kPrefillCols);
    if (snapshot_pos != -1) {
        if (snapshot_pos <= 0 || snapshot_pos > n_seq_tokens)
            fatal("gdn_prefill_recurrent: invalid snapshot_pos {} for n_seq_tokens {} (must be -1 or in (0, T])",
                  snapshot_pos, n_seq_tokens);
        if (snapshot_state_out == nullptr)
            fatal("gdn_prefill_recurrent: snapshot_pos {} requires non-null snapshot_state_out", snapshot_pos);
    }

    const int64_t min_qk_stride = n_k_heads * head_dim;
    const int64_t min_v_stride = n_v_heads * head_dim;
    const int64_t q_s = (q_tok_stride == 0) ? min_qk_stride : q_tok_stride;
    const int64_t k_s = (k_tok_stride == 0) ? min_qk_stride : k_tok_stride;
    const int64_t v_s = (v_tok_stride == 0) ? min_v_stride : v_tok_stride;
    if (q_s < min_qk_stride || k_s < min_qk_stride || v_s < min_v_stride)
        fatal("gdn_prefill_recurrent: invalid token strides q={}, k={} (min {}), v={} (min {})", q_s, k_s,
              min_qk_stride, v_s, min_v_stride);
    // The staged copies are 16 bytes wide.
    if (q_s % 4 != 0 || k_s % 4 != 0 || v_s % 4 != 0 || uintptr_t(q) % 16 != 0 || uintptr_t(k) % 16 != 0 ||
        uintptr_t(v) % 16 != 0)
        fatal("gdn_prefill_recurrent: q, k and v must be 16-byte aligned with token strides a multiple of 4");
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const size_t one_chunk_bytes =
        gdn_wy_supported(head_dim) ? compute_wy_scratch(n_seqs, n_v_heads, head_dim, 1).total_bytes : 0;
    if (one_chunk_bytes > 0 && ws.data != nullptr && ws.bytes >= one_chunk_bytes) {
        int64_t max_chunks = 1;
        while (max_chunks < kWyMaxSuperChunks &&
               compute_wy_scratch(n_seqs, n_v_heads, head_dim, max_chunks + 1).total_bytes <= ws.bytes) {
            ++max_chunks;
        }
        auto run_seg = [&](int64_t off, int64_t len) {
            if (len <= 0)
                return;
            if (head_dim == 64) {
                launch_gdn_wy_segment<64>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, off,
                                          len, n_seq_tokens, n_seqs, n_v_heads, n_k_heads, scale, ws, max_chunks,
                                          stream);
            } else {
                launch_gdn_wy_segment<128>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out,
                                           off, len, n_seq_tokens, n_seqs, n_v_heads, n_k_heads, scale, ws, max_chunks,
                                           stream);
            }
        };
        if (snapshot_pos != -1) {
            run_seg(0, snapshot_pos);
            const int64_t state_elems = n_v_heads * head_dim * head_dim;
            const dim3 sgrid(unsigned((state_elems + kGdnBlockSize - 1) / kGdnBlockSize), unsigned(n_seqs));
            k_gdn_copy_state_snapshot<<<sgrid, kGdnBlockSize, 0, stream>>>(
                state, state_slot_stride, slot_ids, snapshot_state_out, snapshot_slot_stride, state_elems);
            gpu::check_last_error("gdn_copy_state_snapshot");
            run_seg(snapshot_pos, n_seq_tokens - snapshot_pos);
        } else {
            run_seg(0, n_seq_tokens);
        }
        return;
    }

    const dim3 grid(unsigned((head_dim + kPrefillCols - 1) / kPrefillCols), unsigned(n_k_heads), unsigned(n_seqs));
    const dim3 block(kPrefillRowGroups, kPrefillCols, 1);
    switch (head_dim) {
    case 16:
        k_gdn_prefill_recurrent<16, kPrefillCols><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, snapshot_pos, snapshot_state_out,
            snapshot_slot_stride, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    case 32:
        k_gdn_prefill_recurrent<32, kPrefillCols><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, snapshot_pos, snapshot_state_out,
            snapshot_slot_stride, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    case 64:
        k_gdn_prefill_recurrent<64, kPrefillCols><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, snapshot_pos, snapshot_state_out,
            snapshot_slot_stride, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    case 128:
        k_gdn_prefill_recurrent<128, kPrefillCols><<<grid, block, 0, stream>>>(
            q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, snapshot_pos, snapshot_state_out,
            snapshot_slot_stride, n_seq_tokens, n_v_heads, n_k_heads, scale);
        break;
    default:
        fatal("gdn_prefill_recurrent: unsupported head_dim {}", head_dim);
    }
    gpu::check_last_error("gdn_prefill_recurrent");
}

Status gdn_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        if (gdn_wy_supported(128)) {
            const gpu::KernelOccupancy o_prep =
                gpu::kernel_occupancy(reinterpret_cast<const void*>(k_gdn_wy_prep<128>), kWyThreads, 0);
            const gpu::KernelOccupancy o_recur =
                gpu::kernel_occupancy(reinterpret_cast<const void*>(k_gdn_wy_recur<128, kWyVTile>), kWyThreads, 0);
            const gpu::KernelOccupancy o_out =
                gpu::kernel_occupancy(reinterpret_cast<const void*>(k_gdn_wy_out<128>), kWyThreads, 0);
            log_info("kernels: GDN prefill chunked WY (C={}, hi+lo F16 TC) prep/recur/out = {}/{}/{} blocks/SM, "
                     "{:.0f}/{:.0f}/{:.0f} KiB smem",
                     kWyChunk, o_prep.blocks_per_sm, o_recur.blocks_per_sm, o_out.blocks_per_sm,
                     double(o_prep.static_smem) / 1024.0, double(o_recur.static_smem) / 1024.0,
                     double(o_out.static_smem) / 1024.0);
        } else {
            const gpu::KernelOccupancy occ = gpu::kernel_occupancy(
                reinterpret_cast<const void*>(k_gdn_prefill_recurrent<128, kPrefillCols>), kPrefillThreads, 0);
            log_info("kernels: GDN prefill {} threads, {} blocks/SM, {:.0f} KiB smem", kPrefillThreads,
                     occ.blocks_per_sm, double(occ.static_smem) / 1024.0);
        }
    });
    return {};
}

void gdn_commit_verify(const float* scratch_base, int64_t scratch_entry_stride, int64_t scratch_max_width,
                       float* dst_base, int64_t dst_slot_stride, const int32_t* slot_ids_dev,
                       const int32_t* n_accepted_dev, int64_t n_seqs, int64_t max_accepted, int64_t n_elems,
                       cudaStream_t stream) {
    if (n_seqs <= 0 || n_elems <= 0)
        return;
    if (scratch_max_width <= 0 || max_accepted <= 0 || max_accepted > scratch_max_width)
        fatal("gdn_commit_verify: invalid max_accepted={} / scratch_max_width={}", max_accepted, scratch_max_width);

    const dim3 grid{unsigned((n_elems + kGdnBlockSize - 1) / kGdnBlockSize), unsigned(n_seqs)};
    k_gdn_commit_verify<<<grid, kGdnBlockSize, 0, stream>>>(scratch_base, scratch_entry_stride, scratch_max_width,
                                                            dst_base, dst_slot_stride, slot_ids_dev, n_accepted_dev,
                                                            max_accepted, n_elems);
    gpu::check_last_error("gdn_commit_verify");
}

} // namespace am::kernels
