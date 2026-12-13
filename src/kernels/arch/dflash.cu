// DFlash2 draft kernels: dflash_tap_mean, dflash_conv, dflash_attn, dflash_ring_write, dflash_top_k and
// dflash_selector_score. The formulas are copied from llama.cpp at commit c59af87cb (src/models/dflash.cpp and
// src/models/dflash2.cpp); the ring/GQA attention is ours (the reference goes through the generic KV cache and its
// flash-attention kernel, whose F16 K/V and Q/K rounding this code reproduces).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/dflash.h"
#include "kernels/norm.cuh"
#include "kernels/norm.h"
#include "kernels/rope.h"

#include <climits>
#include <cmath>
#include <cuda_fp16.h>

namespace am::kernels {

namespace {

constexpr int kBlockSize = 256;

// ---------------------------------------------------------------------------------------------------------------------
// tap mean

__global__ void k_dflash_tap_mean(const float* __restrict__ x, float* __restrict__ out, int64_t n_embd,
                                  int64_t out_stride, int64_t n_streams, int64_t src_row0, int64_t n_total) {
    const float inv = 1.0f / float(n_streams);
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        const int64_t r = idx / n_embd;
        const int64_t c = idx - r * n_embd;
        const float* p = x + ((src_row0 + r) * n_streams) * n_embd + c;
        float acc = p[0];
        for (int64_t s = 1; s < n_streams; ++s)
            acc += p[s * n_embd];
        out[r * out_stride + c] = acc * inv;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// dynamic grouped conv

__global__ void k_dflash_conv(const float* __restrict__ hidden, const float* __restrict__ coeffs,
                              const float* __restrict__ base, float* __restrict__ out, int64_t n_embd, int64_t kernel,
                              int64_t group, int64_t tokens_per_block, int64_t side, int64_t n_groups) {
    const int64_t t = blockIdx.x;
    const int64_t g = threadIdx.x;
    if (g >= n_groups)
        return;

    const int64_t i = t % tokens_per_block;
    const int64_t block_beg = t - i;
    const int64_t n_taps = kernel < tokens_per_block ? kernel : tokens_per_block;
    const int64_t proj_dim = 2 * kernel * n_groups;
    const float* coeff_row = coeffs + t * proj_dim;
    const float* base_side = base + side * n_embd * kernel;
    const int64_t c0 = g * group;

    for (int64_t d = 0; d < group; ++d) {
        const int64_t c = c0 + d;
        float sum = 0.0f;
        for (int64_t tap = 0; tap < n_taps; ++tap) {
            if (i < tap)
                continue;
            const float coeff = coeff_row[g + n_groups * tap + n_groups * kernel * side];
            const float b = base_side[c + n_embd * tap];
            const float h = hidden[(block_beg + i - tap) * n_embd + c];
            sum = fmaf(coeff + b, h, sum);
        }
        out[t * n_embd + c] = sum;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// attention

__device__ __forceinline__ float ring_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// llama.cpp casts the block's F32 Q/K/V to F16 before flash attention; the draft cache is F16.
__device__ __forceinline__ float cache_round(float x) {
    return __half2float(__float2half_rn(x));
}

// Online softmax step for one key: scale the running accumulator by c, then add w * v.
__device__ __forceinline__ void softmax_step(float s, float& m, float& l, float* acc, int n_lane, const float* v) {
    const bool bigger = s > m;
    const float c = bigger ? expf(m - s) : 1.0f;
    const float w = bigger ? 1.0f : expf(s - m);
    l = l * c + w;
    for (int j = 0; j < n_lane; ++j)
        acc[j] = fmaf(w, v[j], acc[j] * c);
    if (bigger)
        m = s;
}

// One warp per (token, query head); each lane owns head_dim / 32 dims, lane + 32 * j for coalesced loads.
__global__ void k_dflash_attn(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                              const uint16_t* __restrict__ ring_k, const uint16_t* __restrict__ ring_v,
                              int64_t ring_seq_stride, const int32_t* __restrict__ positions,
                              const int32_t* __restrict__ valid_from, const int32_t* __restrict__ n_committed,
                              float* __restrict__ out, int64_t tokens_per_seq, int64_t ring_tokens, int64_t n_head,
                              int64_t n_kv_heads, int64_t head_dim, int64_t window, float scale, int64_t n_rows) {
    const int warps = int(blockDim.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) % WARP_SIZE;
    const int64_t row = int64_t(blockIdx.x) * warps + int(threadIdx.x) / WARP_SIZE;
    if (row >= n_rows)
        return;

    const int64_t t = row / n_head;
    const int64_t h = row - t * n_head;
    const int64_t seq = t / tokens_per_seq;
    const int64_t kvh = h / (n_head / n_kv_heads);
    const int n_lane = int(head_dim / WARP_SIZE);

    const int64_t pos = positions[t];
    const int64_t n_done = n_committed[seq];
    const int64_t vf = valid_from[seq];
    const int64_t hi = n_done < pos + 1 ? n_done : pos + 1;
    const int64_t lo = vf > pos - window + 1 ? vf : pos - window + 1;

    float qv[8];
    const int64_t q_row = (t * n_head + h) * head_dim;
    for (int j = 0; j < n_lane; ++j)
        qv[j] = cache_round(q[q_row + lane + WARP_SIZE * j]);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    const int64_t kv_row = n_kv_heads * head_dim;
    for (int64_t p = lo; p < hi; ++p) {
        const int64_t slot = p % ring_tokens;
        const int64_t base = seq * ring_seq_stride + slot * kv_row + kvh * head_dim;
        float dot = 0.0f;
        for (int j = 0; j < n_lane; ++j)
            dot = fmaf(qv[j], ring_to_f32(ring_k[base + lane + WARP_SIZE * j]), dot);
        const float s = warp_reduce_sum(dot) * scale;
        float vv[8];
        for (int j = 0; j < n_lane; ++j)
            vv[j] = ring_to_f32(ring_v[base + lane + WARP_SIZE * j]);
        softmax_step(s, m, l, acc, n_lane, vv);
    }

    const int64_t block_beg = seq * tokens_per_seq;
    for (int64_t jj = 0; jj < tokens_per_seq; ++jj) {
        const int64_t p = positions[block_beg + jj];
        if (p > pos || p <= pos - window)
            continue;
        const int64_t row_beg = (block_beg + jj) * kv_row + kvh * head_dim;
        float dot = 0.0f;
        for (int j = 0; j < n_lane; ++j)
            dot = fmaf(qv[j], cache_round(k[row_beg + lane + WARP_SIZE * j]), dot);
        const float s = warp_reduce_sum(dot) * scale;
        float vv[8];
        for (int j = 0; j < n_lane; ++j)
            vv[j] = cache_round(v[row_beg + lane + WARP_SIZE * j]);
        softmax_step(s, m, l, acc, n_lane, vv);
    }

    float* out_row = out + (t * n_head + h) * head_dim;
    const float inv_l = 1.0f / l;
    for (int j = 0; j < n_lane; ++j)
        out_row[lane + WARP_SIZE * j] = acc[j] * inv_l;
}

__global__ void k_dflash_ring_write(const float* __restrict__ k, const float* __restrict__ v,
                                    uint16_t* __restrict__ ring_k, uint16_t* __restrict__ ring_v,
                                    int64_t ring_seq_stride, const int32_t* __restrict__ positions,
                                    const int32_t* __restrict__ seq_ids, int64_t width, int64_t ring_tokens,
                                    int64_t n_total) {
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        const int64_t t = idx / width;
        const int64_t c = idx - t * width;
        const int64_t slot = int64_t(positions[t]) % ring_tokens;
        const int64_t seq = seq_ids != nullptr ? seq_ids[t] : 0;
        const int64_t dst = seq * ring_seq_stride + slot * width + c;
        ring_k[dst] = __half_as_ushort(__float2half_rn(k[idx]));
        ring_v[dst] = __half_as_ushort(__float2half_rn(v[idx]));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// selector

__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

constexpr int kTopKThreads = 128;

__global__ void k_dflash_top_k(const float* __restrict__ logits, int32_t* __restrict__ ids,
                               float* __restrict__ values, int64_t n_vocab, int k, float logit_scale,
                               float logit_softcap) {
    const int tid = int(threadIdx.x);
    __shared__ float s_val[kDflashMaxTopK * kTopKThreads];
    __shared__ int32_t s_id[kDflashMaxTopK * kTopKThreads];

    float lv[kDflashMaxTopK];
    int32_t li[kDflashMaxTopK];
#pragma unroll
    for (int j = 0; j < kDflashMaxTopK; ++j) {
        lv[j] = -INFINITY;
        li[j] = -1;
    }

    const float* row = logits + int64_t(blockIdx.x) * n_vocab;
    for (int64_t c = tid; c < n_vocab; c += kTopKThreads) {
        const float v = row[c];
        const int32_t id = int32_t(c);
        if (!topk_better(v, id, lv[k - 1], li[k - 1]))
            continue;
        int j = k - 1;
        while (j > 0 && topk_better(v, id, lv[j - 1], li[j - 1])) {
            lv[j] = lv[j - 1];
            li[j] = li[j - 1];
            --j;
        }
        lv[j] = v;
        li[j] = id;
    }

#pragma unroll
    for (int j = 0; j < kDflashMaxTopK; ++j) {
        s_val[j * kTopKThreads + tid] = lv[j];
        s_id[j * kTopKThreads + tid] = li[j];
    }
    __syncthreads();
    if (tid != 0)
        return;

    float fv[kDflashMaxTopK];
    int32_t fi[kDflashMaxTopK];
#pragma unroll
    for (int j = 0; j < kDflashMaxTopK; ++j) {
        fv[j] = -INFINITY;
        fi[j] = -1;
    }
    for (int i = 0; i < kTopKThreads * k; ++i) {
        const float v = s_val[i];
        const int32_t id = s_id[i];
        if (id < 0 || !topk_better(v, id, fv[k - 1], fi[k - 1]))
            continue;
        int j = k - 1;
        while (j > 0 && topk_better(v, id, fv[j - 1], fi[j - 1])) {
            fv[j] = fv[j - 1];
            fi[j] = fi[j - 1];
            --j;
        }
        fv[j] = v;
        fi[j] = id;
    }

    int n_valid = 0;
    while (n_valid < k && fi[n_valid] >= 0)
        ++n_valid;
    for (int i = 1; i < n_valid; ++i) {
        const float v = fv[i];
        const int32_t id = fi[i];
        int j = i;
        while (j > 0 && fi[j - 1] > id) {
            fv[j] = fv[j - 1];
            fi[j] = fi[j - 1];
            --j;
        }
        fv[j] = v;
        fi[j] = id;
    }

    float* out_v = values + int64_t(blockIdx.x) * k;
    int32_t* out_i = ids + int64_t(blockIdx.x) * k;
    for (int j = 0; j < k; ++j) {
        if (j >= n_valid) {
            out_v[j] = -INFINITY;
            out_i[j] = -1;
            continue;
        }
        float v = fv[j] * logit_scale;
        if (logit_softcap > 0.0f)
            v = logit_softcap * tanhf(v / logit_softcap);
        out_v[j] = v;
        out_i[j] = fi[j];
    }
}

__global__ void k_dflash_selector_score(const float* __restrict__ pred_rows, const float* __restrict__ succ_rows,
                                        const float* __restrict__ gate, const float* __restrict__ unary,
                                        float* __restrict__ score, int64_t rank, int n_pred, int n_succ,
                                        float softcap) {
    const int64_t q = blockIdx.x;
    const float* gate_row = gate + q * rank;
    const float* unary_row = unary + q * n_succ;
    const float* pred_q = pred_rows + q * n_pred * rank;
    const float* succ_q = succ_rows + q * n_succ * rank;
    float* score_q = score + q * n_pred * n_succ;

    for (int idx = int(threadIdx.x); idx < n_pred * n_succ; idx += int(blockDim.x)) {
        const int p = idx / n_succ;
        const int s = idx - p * n_succ;
        const float* pr = pred_q + p * rank;
        const float* sr = succ_q + s * rank;
        float acc = 0.0f;
        for (int64_t j = 0; j < rank; ++j)
            acc = fmaf(sr[j], gate_row[j] * pr[j], acc);
        acc += unary_row[s];
        if (softcap > 0.0f)
            acc = softcap * tanhf(acc / softcap);
        score_q[p * n_succ + s] = acc;
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// tap mean

void dflash_tap_mean(const float* x, float* out, int64_t n_tokens, int64_t n_keep, int64_t n_streams, int64_t n_embd,
                     cudaStream_t stream, int64_t out_stride) {
    if (n_tokens <= 0 || n_keep <= 0)
        return;
    if (n_keep > n_tokens || n_streams <= 0 || n_embd <= 0)
        fatal("dflash_tap_mean: invalid geometry (n_tokens {} n_keep {} n_streams {} n_embd {})", n_tokens, n_keep,
              n_streams, n_embd);
    if (out_stride <= 0)
        out_stride = n_embd;
    const int64_t n_total = n_keep * n_embd;
    const int64_t n_blocks = (n_total + kBlockSize - 1) / kBlockSize;
    k_dflash_tap_mean<<<unsigned(n_blocks), kBlockSize, 0, stream>>>(x, out, n_embd, out_stride, n_streams,
                                                                     n_tokens - n_keep, n_total);
    gpu::check_last_error("dflash_tap_mean");
}

// ---------------------------------------------------------------------------------------------------------------------
// dynamic grouped conv

void dflash_conv(const float* hidden, const float* coeffs, const float* base, float* out, int64_t n_tokens,
                 int64_t tokens_per_block, int64_t n_embd, int64_t kernel, int64_t group, int side,
                 cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (tokens_per_block <= 0 || n_tokens % tokens_per_block != 0)
        fatal("dflash_conv: {} tokens are not whole blocks of {}", n_tokens, tokens_per_block);
    if (n_embd <= 0 || group <= 0 || n_embd % group != 0 || kernel <= 0 || side < 0 || side > 1)
        fatal("dflash_conv: invalid geometry (n_embd {} group {} kernel {} side {})", n_embd, group, kernel, side);
    const int64_t n_groups = n_embd / group;
    if (n_groups > 1024)
        fatal("dflash_conv: {} groups exceed one thread block", n_groups);
    k_dflash_conv<<<unsigned(n_tokens), unsigned(n_groups), 0, stream>>>(hidden, coeffs, base, out, n_embd, kernel,
                                                                        group, tokens_per_block, side, n_groups);
    gpu::check_last_error("dflash_conv");
}

// ---------------------------------------------------------------------------------------------------------------------
// attention

size_t dflash_attn_workspace_bytes(int64_t n_tokens, int64_t n_head, int64_t n_kv_heads, int64_t head_dim) {
    if (n_tokens <= 0 || n_head <= 0 || n_kv_heads <= 0 || head_dim <= 0)
        return 0;
    return size_t(n_tokens) * size_t(n_head + n_kv_heads) * size_t(head_dim) * sizeof(float);
}

void dflash_attn(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm,
                 const uint16_t* ring_k, const uint16_t* ring_v, int64_t ring_seq_stride, const int32_t* positions,
                 const int32_t* valid_from, const int32_t* n_committed, float* out, int64_t n_tokens,
                 int64_t tokens_per_seq, int64_t ring_tokens, int64_t n_head, int64_t n_kv_heads, int64_t head_dim,
                 int64_t window, float eps, float rope_base, float scale, Workspace ws, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (tokens_per_seq <= 0 || n_tokens % tokens_per_seq != 0)
        fatal("dflash_attn: {} tokens are not whole blocks of {}", n_tokens, tokens_per_seq);
    if (n_head <= 0 || n_kv_heads <= 0 || n_head % n_kv_heads != 0)
        fatal("dflash_attn: invalid head counts ({} q, {} kv)", n_head, n_kv_heads);
    if (head_dim < WARP_SIZE || head_dim > 256 || head_dim % WARP_SIZE != 0)
        fatal("dflash_attn: head_dim {} must be a multiple of {} and at most 256", head_dim, WARP_SIZE);
    if (window <= 0 || ring_tokens < window)
        fatal("dflash_attn: window {} needs a ring of at least that many tokens (ring {})", window, ring_tokens);
    if (ring_seq_stride < ring_tokens * n_kv_heads * head_dim)
        fatal("dflash_attn: ring stride {} holds less than {} tokens of {} values", ring_seq_stride, ring_tokens,
              n_kv_heads * head_dim);
    if (scale <= 0.0f)
        scale = 1.0f / sqrtf(float(head_dim));

    const size_t need = dflash_attn_workspace_bytes(n_tokens, n_head, n_kv_heads, head_dim);
    if (ws.data == nullptr || ws.bytes < need)
        fatal("dflash_attn: workspace ({} B) smaller than required ({} B)", ws.bytes, need);
    auto* qn = static_cast<float*>(ws.data);
    float* kn = qn + n_tokens * n_head * head_dim;

    rms_norm(q, q_norm, qn, n_tokens * n_head, head_dim, 1, eps, stream);
    rms_norm(k, k_norm, kn, n_tokens * n_kv_heads, head_dim, 1, eps, stream);
    rope_neox(qn, positions, qn, n_tokens, n_head, head_dim, head_dim, rope_base, stream);
    rope_neox(kn, positions, kn, n_tokens, n_kv_heads, head_dim, head_dim, rope_base, stream);

    constexpr int kWarps = 4;
    const int64_t n_rows = n_tokens * n_head;
    const int64_t n_blocks = (n_rows + kWarps - 1) / kWarps;
    k_dflash_attn<<<unsigned(n_blocks), kWarps * WARP_SIZE, 0, stream>>>(
        qn, kn, v, ring_k, ring_v, ring_seq_stride, positions, valid_from, n_committed, out, tokens_per_seq,
        ring_tokens, n_head, n_kv_heads, head_dim, window, scale, n_rows);
    gpu::check_last_error("dflash_attn");
}

void dflash_ring_write(const float* k, const float* v, uint16_t* ring_k, uint16_t* ring_v, int64_t ring_seq_stride,
                       const int32_t* positions, const int32_t* seq_ids, int64_t n_tokens, int64_t width,
                       int64_t ring_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (width <= 0 || ring_tokens <= 0 || ring_seq_stride < ring_tokens * width)
        fatal("dflash_ring_write: invalid geometry (width {} ring {} stride {})", width, ring_tokens, ring_seq_stride);
    const int64_t n_total = n_tokens * width;
    const int64_t n_blocks = (n_total + kBlockSize - 1) / kBlockSize;
    k_dflash_ring_write<<<unsigned(n_blocks), kBlockSize, 0, stream>>>(k, v, ring_k, ring_v, ring_seq_stride,
                                                                      positions, seq_ids, width, ring_tokens, n_total);
    gpu::check_last_error("dflash_ring_write");
}

// ---------------------------------------------------------------------------------------------------------------------
// selector

void dflash_top_k(const float* logits, int32_t* ids, float* values, int64_t n_rows, int64_t n_vocab, int k,
                  float logit_scale, float logit_softcap, cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (n_vocab <= 0 || k <= 0 || k > kDflashMaxTopK)
        fatal("dflash_top_k: invalid geometry (n_vocab {} k {}, max k {})", n_vocab, k, kDflashMaxTopK);
    if (!(logit_scale > 0.0f) || logit_softcap < 0.0f)
        fatal("dflash_top_k: scale {} must be positive and softcap {} non-negative", logit_scale, logit_softcap);
    k_dflash_top_k<<<unsigned(n_rows), kTopKThreads, 0, stream>>>(logits, ids, values, n_vocab, k, logit_scale,
                                                                 logit_softcap);
    gpu::check_last_error("dflash_top_k");
}

size_t dflash_selector_workspace_bytes(int64_t n_positions, int64_t n_pred, int64_t n_succ, int64_t rank) {
    if (n_positions <= 0 || n_pred <= 0 || n_succ <= 0 || rank <= 0)
        return 0;
    return size_t(n_positions) * size_t(n_pred + n_succ) * size_t(rank) * sizeof(float);
}

void dflash_selector_score(QuantType type, const void* predecessor, uint64_t pred_row_bytes, const void* successor,
                           uint64_t succ_row_bytes, const int32_t* pred_ids, const int32_t* succ_ids,
                           int64_t n_positions, int64_t n_pred, int64_t n_succ, int64_t rank, const float* gate,
                           const float* unary, float* score, Workspace ws, cudaStream_t stream, float softcap) {
    if (n_positions <= 0)
        return;
    if (n_pred <= 0 || n_succ <= 0 || rank <= 0 || n_pred * n_succ > INT32_MAX)
        fatal("dflash_selector_score: invalid geometry ({} pred, {} succ, rank {})", n_pred, n_succ, rank);
    if (!gpu_gathers(type))
        fatal("dflash_selector_score: no gather kernel for this weight type");
    const size_t need = dflash_selector_workspace_bytes(n_positions, n_pred, n_succ, rank);
    if (ws.data == nullptr || ws.bytes < need)
        fatal("dflash_selector_score: workspace ({} B) smaller than required ({} B)", ws.bytes, need);

    auto* pred_rows = static_cast<float*>(ws.data);
    float* succ_rows = pred_rows + n_positions * n_pred * rank;
    get_rows(type, predecessor, pred_row_bytes, rank, pred_ids, n_positions * n_pred, pred_rows, stream);
    get_rows(type, successor, succ_row_bytes, rank, succ_ids, n_positions * n_succ, succ_rows, stream);
    k_dflash_selector_score<<<unsigned(n_positions), kBlockSize, 0, stream>>>(
        pred_rows, succ_rows, gate, unary, score, rank, int(n_pred), int(n_succ), softcap);
    gpu::check_last_error("dflash_selector_score");
}

} // namespace am::kernels