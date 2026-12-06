// Gated Delta Net (GDN) kernels: gdn_gates, gdn_conv_silu, gdn_recurrent, gdn_chunked, gdn_commit_verify.
//
// gdn_recurrent's warp-sharded state recurrence (4 V-columns per warp, 8 lanes per column) and softplus/silu
// formulas are adapted from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/gated_delta_net.cu and
// ggml/src/ggml-cuda/unary.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
//
// gdn_chunked implements the chunk-64 WY-representation gated delta rule (FLA / Lowtide design).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/conv_history.cuh"
#include "kernels/gdn.h"
#include "kernels/quant/common.cuh"

#include <cmath>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kGdnBlockSize = 256;
constexpr int kConvBlockSize = 128;
constexpr int kChunkSize = 64;
constexpr int kChunkThreads = 128;
constexpr int kChunkBv = 16;
constexpr int kMaxChunkHeadDim = 128;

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
// gdn_chunked (chunk size 64)

struct ChunkWorkspaceLayout {
    size_t g_off = 0;
    size_t p_off = 0;
    size_t w_off = 0;
    size_t u_off = 0;
    size_t total_bytes = 0;
};

ChunkWorkspaceLayout chunk_workspace_layout(int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t head_dim) {
    ChunkWorkspaceLayout l{};
    if (n_seqs <= 0 || n_seq_tokens <= 0 || n_v_heads <= 0 || head_dim <= 0)
        return l;
    const int64_t n_chunks = (n_seq_tokens + kChunkSize - 1) / kChunkSize;
    const int64_t n_sh = n_seqs * n_v_heads;
    auto pad256 = [](size_t n) { return AM_PAD(n, size_t(256)); };

    size_t off = 0;
    l.g_off = off;
    off += pad256(size_t(n_sh * n_seq_tokens) * sizeof(float));
    l.p_off = off;
    off += pad256(size_t(n_sh * n_chunks * kChunkSize * kChunkSize) * sizeof(float));
    l.w_off = off;
    off += pad256(size_t(n_sh * n_seq_tokens * head_dim) * sizeof(float));
    l.u_off = off;
    off += pad256(size_t(n_sh * n_seq_tokens * head_dim) * sizeof(float));
    l.total_bytes = off;
    return l;
}

// Kernel 1: per (chunk, v_head, seq), computes chunk-local cumsum G, causal Q@K^T*decay P,
// solves A = (I + M)^{-1}, and computes WY factors W and U.
__global__ void k_gdn_chunk_intra(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                                  const float* v, int64_t v_tok_stride, const float* __restrict__ g,
                                  const float* __restrict__ beta, float* __restrict__ g_ws, float* __restrict__ p_ws,
                                  float* __restrict__ w_ws, float* __restrict__ u_ws, int64_t n_seq_tokens,
                                  int64_t n_v_heads, int64_t n_k_heads, int64_t head_dim) {
    // Static shared memory: 34,048 B (< 48 KB, fits SM 7.5+ without dynamic opt-in).
    __shared__ struct {
        union {
            float M[kChunkSize][kChunkSize + 1];
            float buf[kChunkSize][kChunkSize + 1];
        } m_or_buf;
        union {
            struct {
                float K[kChunkSize][33];
                float Q[kChunkSize][33];
            } kq;
            float A[kChunkSize][kChunkSize + 1];
        } kq_or_a;
        float G[kChunkSize];
        float beta[kChunkSize];
    } smem;

    const int64_t c_idx = blockIdx.x;
    const int64_t h_v = blockIdx.y;
    const int64_t seq = blockIdx.z;
    const int64_t h_k = h_v % n_k_heads;
    const int64_t n_chunks = (n_seq_tokens + kChunkSize - 1) / kChunkSize;
    const int64_t t0 = c_idx * kChunkSize;
    const int C = int((n_seq_tokens - t0 < kChunkSize) ? (n_seq_tokens - t0) : kChunkSize);

    const int tid = threadIdx.x;
    const int tx = tid & 15; // 0..15
    const int ty = tid >> 4; // 0..7

    const int64_t sh = seq * n_v_heads + h_v;
    const int64_t tok_base = seq * n_seq_tokens + t0;

    // Load g and beta, compute chunk-local cumsum G.
    if (tid < kChunkSize) {
        if (tid < C) {
            const int64_t gb_idx = (tok_base + tid) * n_v_heads + h_v;
            smem.G[tid] = g[gb_idx];
            smem.beta[tid] = beta[gb_idx];
        } else {
            smem.G[tid] = 0.0f;
            smem.beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            acc += smem.G[i];
            smem.G[i] = acc;
        }
    }
    __syncthreads();

    if (tid < C)
        g_ws[sh * n_seq_tokens + t0 + tid] = smem.G[tid];

    // Phase 1: compute K @ K^T (for M) and Q @ K^T (for P) in register tiles [8 x 4] per thread.
    float m_acc[8][4];
    float p_acc[8][4];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
#pragma unroll
        for (int cj = 0; cj < 4; ++cj) {
            m_acc[ri][cj] = 0.0f;
            p_acc[ri][cj] = 0.0f;
        }
    }

    const float* q_chunk = q + tok_base * q_tok_stride + h_k * head_dim;
    const float* k_chunk = k + tok_base * k_tok_stride + h_k * head_dim;
    const float* v_chunk = v + tok_base * v_tok_stride + h_v * head_dim;

    for (int64_t k_off = 0; k_off < head_dim; k_off += 32) {
        for (int idx = tid; idx < kChunkSize * 32; idx += kChunkThreads) {
            const int r = idx >> 5;
            const int col = idx & 31;
            const int64_t k_idx = k_off + col;
            if (r < C && k_idx < head_dim) {
                smem.kq_or_a.kq.K[r][col] = k_chunk[int64_t(r) * k_tok_stride + k_idx];
                smem.kq_or_a.kq.Q[r][col] = q_chunk[int64_t(r) * q_tok_stride + k_idx];
            } else {
                smem.kq_or_a.kq.K[r][col] = 0.0f;
                smem.kq_or_a.kq.Q[r][col] = 0.0f;
            }
        }
        __syncthreads();

        for (int kk = 0; kk < 32; ++kk) {
            float kj[4];
#pragma unroll
            for (int cj = 0; cj < 4; ++cj)
                kj[cj] = smem.kq_or_a.kq.K[tx + 16 * cj][kk];
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r = ty + 8 * ri;
                const float ki = smem.kq_or_a.kq.K[r][kk];
                const float qi = smem.kq_or_a.kq.Q[r][kk];
#pragma unroll
                for (int cj = 0; cj < 4; ++cj) {
                    m_acc[ri][cj] += ki * kj[cj];
                    p_acc[ri][cj] += qi * kj[cj];
                }
            }
        }
        __syncthreads();
    }

    float* p_chunk = p_ws + (sh * n_chunks + c_idx) * (kChunkSize * kChunkSize);
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = ty + 8 * ri;
#pragma unroll
        for (int cj = 0; cj < 4; ++cj) {
            const int col = tx + 16 * cj;
            float p_val = 0.0f;
            float m_val = 0.0f;
            if (r < C && col < C && r >= col) {
                const float decay = expf(smem.G[r] - smem.G[col]);
                p_val = p_acc[ri][cj] * decay;
                if (r > col)
                    m_val = m_acc[ri][cj] * smem.beta[r] * decay;
            }
            p_chunk[r * kChunkSize + col] = p_val;
            smem.m_or_buf.M[r][col] = m_val;
        }
    }
    __syncthreads();

    // Phase 2: solve A = (I + M)^{-1} via forward substitution (unit lower-triangular).
    for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kChunkThreads) {
        const int r = idx >> 6;
        const int col = idx & 63;
        smem.kq_or_a.A[r][col] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int i = 1; i < C; ++i) {
        if (tid < i) {
            float val = -smem.m_or_buf.M[i][tid];
            for (int m = tid + 1; m < i; ++m)
                val -= smem.m_or_buf.M[i][m] * smem.kq_or_a.A[m][tid];
            smem.kq_or_a.A[i][tid] = val;
        }
        __syncthreads();
    }

    // Phase 3: W = A @ (beta * exp(G) * K) and U = A @ (beta * V), tiled in 64-wide slabs of head_dim.
    float* w_chunk = w_ws + (sh * n_seq_tokens + t0) * head_dim;
    float* u_chunk = u_ws + (sh * n_seq_tokens + t0) * head_dim;

    for (int64_t d_off = 0; d_off < head_dim; d_off += kChunkSize) {
        // W slab
        for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kChunkThreads) {
            const int r = idx >> 6;
            const int col = idx & 63;
            const int64_t d = d_off + col;
            if (r < C && d < head_dim)
                smem.m_or_buf.buf[r][col] = smem.beta[r] * expf(smem.G[r]) * k_chunk[int64_t(r) * k_tok_stride + d];
            else
                smem.m_or_buf.buf[r][col] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = ty + 8 * ri;
            if (r >= C)
                continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j <= r; ++j) {
                const float a_rj = smem.kq_or_a.A[r][j];
#pragma unroll
                for (int cj = 0; cj < 4; ++cj)
                    acc[cj] += a_rj * smem.m_or_buf.buf[j][tx + 16 * cj];
            }
#pragma unroll
            for (int cj = 0; cj < 4; ++cj) {
                const int64_t d = d_off + tx + 16 * cj;
                if (d < head_dim)
                    w_chunk[int64_t(r) * head_dim + d] = acc[cj];
            }
        }
        __syncthreads();

        // U slab
        for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kChunkThreads) {
            const int r = idx >> 6;
            const int col = idx & 63;
            const int64_t d = d_off + col;
            if (r < C && d < head_dim)
                smem.m_or_buf.buf[r][col] = smem.beta[r] * v_chunk[int64_t(r) * v_tok_stride + d];
            else
                smem.m_or_buf.buf[r][col] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = ty + 8 * ri;
            if (r >= C)
                continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j <= r; ++j) {
                const float a_rj = smem.kq_or_a.A[r][j];
#pragma unroll
                for (int cj = 0; cj < 4; ++cj)
                    acc[cj] += a_rj * smem.m_or_buf.buf[j][tx + 16 * cj];
            }
#pragma unroll
            for (int cj = 0; cj < 4; ++cj) {
                const int64_t d = d_off + tx + 16 * cj;
                if (d < head_dim)
                    u_chunk[int64_t(r) * head_dim + d] = acc[cj];
            }
        }
        __syncthreads();
    }
}

// Kernel 2: per (v_tile, v_head, seq), steps H across chunks, writes out, optional snapshot, and final state.
__global__ void k_gdn_chunk_state_out(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                                      const float* __restrict__ g_ws, const float* __restrict__ p_ws,
                                      const float* __restrict__ w_ws, const float* __restrict__ u_ws, float* state,
                                      int64_t state_slot_stride, const int32_t* __restrict__ slot_ids, float* out,
                                      int64_t snapshot_pos, float* snapshot_state_out, int64_t snapshot_slot_stride,
                                      int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t head_dim,
                                      float scale) {
    // Static shared memory: 37,952 B (< 48 KB, fits SM 7.5+ without dynamic opt-in).
    __shared__ float smem_H[kChunkBv][kMaxChunkHeadDim + 1];
    __shared__ float smem_tile[kChunkSize][33];
    __shared__ float smem_Vnew[kChunkSize][kChunkBv + 1];
    __shared__ float smem_P[kChunkSize][kChunkSize + 1];
    __shared__ float smem_G[kChunkSize];

    const int64_t v0 = int64_t(blockIdx.x) * kChunkBv;
    const int64_t h_v = blockIdx.y;
    const int64_t seq = blockIdx.z;
    const int64_t h_k = h_v % n_k_heads;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t sh = seq * n_v_heads + h_v;
    const int64_t n_chunks = (n_seq_tokens + kChunkSize - 1) / kChunkSize;

    const int tid = threadIdx.x;
    const int tx = tid & 15; // V col within tile: 0..15
    const int ty = tid >> 4; // row group: 0..7

    const int64_t head_state_off = h_v * head_dim * head_dim;
    float* slot_head = state + slot * state_slot_stride + head_state_off;

    // Load initial H[v0..v0+15, 0..head_dim-1] into shared memory.
    const int h_elems = kChunkBv * int(head_dim);
    for (int idx = tid; idx < h_elems; idx += kChunkThreads) {
        const int v_loc = idx / int(head_dim);
        const int k_idx = idx - v_loc * int(head_dim);
        const int64_t v_g = v0 + v_loc;
        smem_H[v_loc][k_idx] = (v_g < head_dim) ? slot_head[v_g * head_dim + k_idx] : 0.0f;
    }
    __syncthreads();

    for (int64_t c_idx = 0; c_idx < n_chunks; ++c_idx) {
        const int64_t t0 = c_idx * kChunkSize;
        const int C = int((n_seq_tokens - t0 < kChunkSize) ? (n_seq_tokens - t0) : kChunkSize);
        const int64_t tok_base = seq * n_seq_tokens + t0;

        if (tid < kChunkSize)
            smem_G[tid] = (tid < C) ? g_ws[sh * n_seq_tokens + t0 + tid] : 0.0f;

        const float* q_chunk = q + tok_base * q_tok_stride + h_k * head_dim;
        const float* k_chunk = k + tok_base * k_tok_stride + h_k * head_dim;
        const float* w_chunk = w_ws + (sh * n_seq_tokens + t0) * head_dim;
        const float* u_chunk = u_ws + (sh * n_seq_tokens + t0) * head_dim;
        const float* p_chunk = p_ws + (sh * n_chunks + c_idx) * (kChunkSize * kChunkSize);

        float vnew_reg[8];
        float hq_reg[8];
        const int64_t v_g = v0 + tx;
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = ty + 8 * ri;
            vnew_reg[ri] = (r < C && v_g < head_dim) ? u_chunk[int64_t(r) * head_dim + v_g] : 0.0f;
            hq_reg[ri] = 0.0f;
        }
        __syncthreads();

        // Accumulate V_new = U - W @ H^T and H_q = Q @ H^T.
        for (int64_t k_off = 0; k_off < head_dim; k_off += 32) {
            for (int idx = tid; idx < kChunkSize * 32; idx += kChunkThreads) {
                const int r = idx >> 5;
                const int col = idx & 31;
                const int64_t k_idx = k_off + col;
                smem_tile[r][col] = (r < C && k_idx < head_dim) ? w_chunk[int64_t(r) * head_dim + k_idx] : 0.0f;
            }
            __syncthreads();

            for (int kk = 0; kk < 32; ++kk) {
                const int64_t k_idx = k_off + kk;
                const float h_val = (k_idx < head_dim) ? smem_H[tx][k_idx] : 0.0f;
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
                    vnew_reg[ri] -= smem_tile[ty + 8 * ri][kk] * h_val;
            }
            __syncthreads();

            for (int idx = tid; idx < kChunkSize * 32; idx += kChunkThreads) {
                const int r = idx >> 5;
                const int col = idx & 31;
                const int64_t k_idx = k_off + col;
                smem_tile[r][col] = (r < C && k_idx < head_dim) ? q_chunk[int64_t(r) * q_tok_stride + k_idx] : 0.0f;
            }
            __syncthreads();

            for (int kk = 0; kk < 32; ++kk) {
                const int64_t k_idx = k_off + kk;
                const float h_val = (k_idx < head_dim) ? smem_H[tx][k_idx] : 0.0f;
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
                    hq_reg[ri] += smem_tile[ty + 8 * ri][kk] * h_val;
            }
            __syncthreads();
        }

        // Publish V_new and load P into shared memory for intra-chunk output.
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = ty + 8 * ri;
            smem_Vnew[r][tx] = (r < C && v_g < head_dim) ? vnew_reg[ri] : 0.0f;
        }
        for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kChunkThreads) {
            const int r = idx >> 6;
            const int col = idx & 63;
            smem_P[r][col] = p_chunk[idx];
        }
        __syncthreads();

        // Output: O[r, v] = scale * (exp(G[r]) * (Q[r] . H[v]) + sum_{j<=r} P[r, j] * V_new[j, v]).
        if (v_g < head_dim) {
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r = ty + 8 * ri;
                if (r >= C)
                    continue;
                float p_sum = 0.0f;
                for (int j = 0; j <= r; ++j)
                    p_sum += smem_P[r][j] * smem_Vnew[j][tx];
                out[((tok_base + r) * n_v_heads + h_v) * head_dim + v_g] =
                    scale * (expf(smem_G[r]) * hq_reg[ri] + p_sum);
            }
        }

        // Update H: H = exp(G[C-1]) * H + sum_{i<C} (exp(G[C-1] - G[i]) * K[i]) * V_new[i]^T.
        const float g_last = smem_G[C - 1];
        const float decay_all = expf(g_last);
        for (int64_t k_off = 0; k_off < head_dim; k_off += 32) {
            for (int idx = tid; idx < kChunkSize * 32; idx += kChunkThreads) {
                const int r = idx >> 5;
                const int col = idx & 31;
                const int64_t k_idx = k_off + col;
                smem_tile[r][col] = (r < C && k_idx < head_dim)
                                        ? expf(g_last - smem_G[r]) * k_chunk[int64_t(r) * k_tok_stride + k_idx]
                                        : 0.0f;
            }
            __syncthreads();

            for (int idx = tid; idx < kChunkBv * 32; idx += kChunkThreads) {
                const int v_loc = idx >> 5;
                const int col = idx & 31;
                const int64_t k_idx = k_off + col;
                if (v0 + v_loc < head_dim && k_idx < head_dim) {
                    float acc = decay_all * smem_H[v_loc][k_idx];
                    for (int i = 0; i < C; ++i)
                        acc += smem_tile[i][col] * smem_Vnew[i][v_loc];
                    smem_H[v_loc][k_idx] = acc;
                }
            }
            __syncthreads();
        }

        // Optional x64 boundary snapshot.
        if (snapshot_pos > 0 && (c_idx + 1) * kChunkSize == snapshot_pos && snapshot_state_out != nullptr) {
            float* snap_head = snapshot_state_out + seq * snapshot_slot_stride + head_state_off;
            for (int idx = tid; idx < h_elems; idx += kChunkThreads) {
                const int v_loc = idx / int(head_dim);
                const int k_idx = idx - v_loc * int(head_dim);
                const int64_t v_g_s = v0 + v_loc;
                if (v_g_s < head_dim)
                    snap_head[v_g_s * head_dim + k_idx] = smem_H[v_loc][k_idx];
            }
        }
        __syncthreads();
    }

    // Store final state H back to slot.
    for (int idx = tid; idx < h_elems; idx += kChunkThreads) {
        const int v_loc = idx / int(head_dim);
        const int k_idx = idx - v_loc * int(head_dim);
        const int64_t v_g_f = v0 + v_loc;
        if (v_g_f < head_dim)
            slot_head[v_g_f * head_dim + k_idx] = smem_H[v_loc][k_idx];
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

size_t gdn_chunked_workspace_bytes(int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t head_dim) {
    return chunk_workspace_layout(n_seqs, n_seq_tokens, n_v_heads, head_dim).total_bytes;
}

void gdn_chunked(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                 int64_t v_tok_stride, const float* g, const float* beta, float* state, int64_t state_slot_stride,
                 const int32_t* slot_ids, float* out, int64_t snapshot_pos, float* snapshot_state_out,
                 int64_t snapshot_slot_stride, int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads,
                 int64_t n_k_heads, int64_t head_dim, Workspace ws, cudaStream_t stream) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    if (n_v_heads <= 0 || n_k_heads <= 0 || n_v_heads % n_k_heads != 0)
        fatal("gdn_chunked: invalid head counts n_v_heads={}, n_k_heads={}", n_v_heads, n_k_heads);
    if (head_dim <= 0 || head_dim > kMaxChunkHeadDim)
        fatal("gdn_chunked: unsupported head_dim {} (max {})", head_dim, kMaxChunkHeadDim);
    if (snapshot_pos != -1) {
        if (snapshot_pos <= 0 || snapshot_pos % kChunkSize != 0 || snapshot_pos > n_seq_tokens)
            fatal("gdn_chunked: invalid snapshot_pos {} for n_seq_tokens {} (must be -1 or a multiple of 64 in (0, T])",
                  snapshot_pos, n_seq_tokens);
        if (snapshot_state_out == nullptr)
            fatal("gdn_chunked: snapshot_pos {} requires non-null snapshot_state_out", snapshot_pos);
    }

    const ChunkWorkspaceLayout layout = chunk_workspace_layout(n_seqs, n_seq_tokens, n_v_heads, head_dim);
    if (ws.bytes < layout.total_bytes || ws.data == nullptr)
        fatal("gdn_chunked: workspace of {} bytes, needs {}", ws.bytes, layout.total_bytes);
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("gdn_chunked: workspace must be 256-byte aligned");

    auto* ws_base = static_cast<char*>(ws.data);
    auto* g_ws = reinterpret_cast<float*>(ws_base + layout.g_off);
    auto* p_ws = reinterpret_cast<float*>(ws_base + layout.p_off);
    auto* w_ws = reinterpret_cast<float*>(ws_base + layout.w_off);
    auto* u_ws = reinterpret_cast<float*>(ws_base + layout.u_off);

    const int64_t min_qk_stride = n_k_heads * head_dim;
    const int64_t min_v_stride = n_v_heads * head_dim;
    const int64_t q_s = (q_tok_stride == 0) ? min_qk_stride : q_tok_stride;
    const int64_t k_s = (k_tok_stride == 0) ? min_qk_stride : k_tok_stride;
    const int64_t v_s = (v_tok_stride == 0) ? min_v_stride : v_tok_stride;
    if (q_s < min_qk_stride || k_s < min_qk_stride || v_s < min_v_stride)
        fatal("gdn_chunked: invalid token strides q={}, k={} (min {}), v={} (min {})", q_s, k_s, min_qk_stride, v_s,
              min_v_stride);
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const int64_t n_chunks = (n_seq_tokens + kChunkSize - 1) / kChunkSize;

    const dim3 intra_grid{unsigned(n_chunks), unsigned(n_v_heads), unsigned(n_seqs)};
    k_gdn_chunk_intra<<<intra_grid, kChunkThreads, 0, stream>>>(q, q_s, k, k_s, v, v_s, g, beta, g_ws, p_ws, w_ws, u_ws,
                                                                n_seq_tokens, n_v_heads, n_k_heads, head_dim);
    gpu::check_last_error("gdn_chunk_intra");

    const dim3 state_grid{unsigned((head_dim + kChunkBv - 1) / kChunkBv), unsigned(n_v_heads), unsigned(n_seqs)};
    k_gdn_chunk_state_out<<<state_grid, kChunkThreads, 0, stream>>>(
        q, q_s, k, k_s, g_ws, p_ws, w_ws, u_ws, state, state_slot_stride, slot_ids, out, snapshot_pos,
        snapshot_state_out, snapshot_slot_stride, n_seq_tokens, n_v_heads, n_k_heads, head_dim, scale);
    gpu::check_last_error("gdn_chunk_state_out");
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
