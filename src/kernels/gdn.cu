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
#include "kernels/conv_history.cuh"
#include "kernels/gdn.h"
#include "kernels/quant/common.cuh"

#include <cmath>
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

    const int tid = int(threadIdx.x) + kRG * (int(threadIdx.y) + kCols * int(threadIdx.z));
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

void gdn_prefill_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                           int64_t v_tok_stride, const float* g, const float* beta, float* state,
                           int64_t state_slot_stride, const int32_t* slot_ids, float* out, int64_t snapshot_pos,
                           float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                           int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t head_dim,
                           cudaStream_t stream) {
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
    // The smem of the head-dim-128 instantiation, which is the one the reference model runs.
    constexpr size_t kSmem = 2 * kPrefillStage * 128 * sizeof(float) * 2 +
                             2 * kPrefillStage * kPrefillVpk * kPrefillCols * sizeof(float) +
                             2 * kPrefillStage * kPrefillVpk * sizeof(float) * 2;
    static std::once_flag logged;
    std::call_once(logged, [kSmem] {
        int per_sm = 0;
        const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, k_gdn_prefill_recurrent<128, kPrefillCols>, kPrefillThreads, 0);
        if (err != cudaSuccess)
            fatal("gdn_init: occupancy query failed: {}", cudaGetErrorString(err));
        const int sms = gpu::current_device_info().sm_count;
        log_info("kernels: GDN prefill is one block per (key head, {}-column block), {} B smem: {} threads of 8 row "
                 "groups x 4 columns per warp (gdn_recurrent's reduction tree, no per-token barrier), {} block(s)/SM "
                 "on {} SMs, so the model's grid is one wave while it fits (64 blocks at head dim 128, 8 key heads)",
                 kPrefillCols, kSmem, kPrefillThreads, per_sm, sms);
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
