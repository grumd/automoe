// DSA kernels: fused K/V append with LayerNorm'ed per-token F16 indexer keys, weighted indexer scoring,
// workspace-chunked exact top-k selection (deterministic lower-cell tie break, no-compression fast path), and
// the sparse-MQA attention wrapper around the shared QSA gather core.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/dsa.h"
#include "kernels/arch/qsa.h"
#include "kernels/arch/qsa_internal.cuh"
#include "kernels/quant/common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace am::kernels {

using namespace qsa_detail;

namespace {

constexpr int kDsaNormThreads = 128;
constexpr int kDsaScoreWarps = 8;
constexpr int kDsaScoreThreads = kDsaScoreWarps * WARP_SIZE;
constexpr int kDsaSelectThreads = 256;
constexpr int kDsaSelectWarps = kDsaSelectThreads / WARP_SIZE;
constexpr size_t kDsaWorkspaceAlign = 256;
constexpr size_t kDsaMaxWorkspaceBytes = size_t(128) << 20;

size_t dsa_align_up(size_t n) {
    return (n + kDsaWorkspaceAlign - 1) / kDsaWorkspaceAlign * kDsaWorkspaceAlign;
}

// LayerNorm over idx_dim for one token, writing F16 directly into the raw paged side-row cache.
__global__ void k_dsa_indexer_k_norm_write(const float* __restrict__ idx_k, const float* __restrict__ weight,
                                           const float* __restrict__ bias, float eps, const int32_t* __restrict__ cells,
                                           const int32_t* __restrict__ seq_ids, const int32_t* __restrict__ page_table,
                                           int64_t page_table_stride, __half* __restrict__ raw_cache,
                                           int64_t raw_page_stride, int64_t page_tokens, int64_t idx_dim) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[4];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    const float* x = idx_k + tok * idx_dim;
    float sum = 0.0f;
    for (int64_t d = tid; d < idx_dim; d += blockDim.x)
        sum += x[d];
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0)
        warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < int(blockDim.x) / WARP_SIZE; ++w)
            total += warp_sums[w];
        s_mean = total / float(idx_dim);
    }
    __syncthreads();
    const float mean = s_mean;
    float var = 0.0f;
    for (int64_t d = tid; d < idx_dim; d += blockDim.x) {
        const float diff = x[d] - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if ((tid & 31) == 0)
        warp_sums[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < int(blockDim.x) / WARP_SIZE; ++w)
            total += warp_sums[w];
        s_rstd = rsqrtf(total / float(idx_dim) + eps);
    }
    __syncthreads();

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t lp = int64_t(cell) / page_tokens;
    const int64_t off = int64_t(cell) % page_tokens;
    const int64_t pp = int64_t(page_table[int64_t(seq) * page_table_stride + lp]);
    __half* dst = raw_cache + pp * raw_page_stride + off * idx_dim;
    const float rstd = s_rstd;
    for (int64_t d = tid; d < idx_dim; d += blockDim.x) {
        const float w = weight != nullptr ? weight[d] : 1.0f;
        const float b = bias != nullptr ? bias[d] : 0.0f;
        dst[d] = __float2half((x[d] - mean) * rstd * w + b);
    }
}

// One block per query token; each warp handles one context cell at a time and reduces the 4 head dots across lanes.
__global__ void k_dsa_indexer_score(const float* __restrict__ idx_q, const float* __restrict__ weights,
                                    const __half* __restrict__ raw_cache, int64_t raw_page_stride,
                                    const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
                                    const int32_t* __restrict__ page_table, int64_t page_table_stride,
                                    float* __restrict__ scores_out, int64_t n_tokens, int64_t max_cells,
                                    int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, float weights_scale,
                                    int64_t skip_if_le) {
    const int64_t tok = int64_t(blockIdx.x);
    if (tok >= n_tokens)
        return;
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int64_t n_visible = min_i64(int64_t(cell) + 1, max_cells);
    if (n_visible <= skip_if_le)
        return;

    extern __shared__ float smem[];
    float* sq = smem;
    float* sw = sq + n_idx_heads * idx_dim;
    const int n_heads = int(n_idx_heads);
    for (int64_t i = int64_t(threadIdx.x); i < n_idx_heads * idx_dim; i += blockDim.x)
        sq[i] = idx_q[tok * n_idx_heads * idx_dim + i];
    for (int h = int(threadIdx.x); h < n_heads; h += blockDim.x)
        sw[h] = weights[tok * n_idx_heads + h];
    __syncthreads();

    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;
    float* row = scores_out + tok * max_cells;

    for (int64_t b = int64_t(warp); b < n_visible; b += kDsaScoreWarps) {
        const int64_t pp = int64_t(pt_row[b / page_tokens]);
        const __half* kp = raw_cache + pp * raw_page_stride + (b % page_tokens) * idx_dim;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t d = int64_t(lane); d < idx_dim; d += WARP_SIZE) {
            const float kv = __half2float(kp[d]);
            if (n_heads > 0)
                acc[0] = fmaf(sq[0 * idx_dim + d], kv, acc[0]);
            if (n_heads > 1)
                acc[1] = fmaf(sq[1 * idx_dim + d], kv, acc[1]);
            if (n_heads > 2)
                acc[2] = fmaf(sq[2 * idx_dim + d], kv, acc[2]);
            if (n_heads > 3)
                acc[3] = fmaf(sq[3 * idx_dim + d], kv, acc[3]);
        }
        float score = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float dot = warp_reduce_sum<WARP_SIZE>(acc[h]);
            score = fmaf(sw[h], fmaxf(dot, 0.0f), score);
        }
        if (lane == 0)
            row[b] = score * weights_scale;
    }
}

__global__ void k_dsa_fast_select(const int32_t* __restrict__ cells, int32_t* __restrict__ sel_pos_out,
                                  int32_t* __restrict__ sel_count_out, int64_t top_k) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    const int64_t count = cell >= 0 ? min_i64(int64_t(cell) + 1, top_k) : 0;
    int32_t* row = sel_pos_out + tok * top_k;
    for (int64_t i = int64_t(threadIdx.x); i < top_k; i += int64_t(blockDim.x))
        row[i] = i < count ? int32_t(i) : -1;
    if (threadIdx.x == 0)
        sel_count_out[tok] = int32_t(count);
}

// Exact top-k over [0, n_visible) of one token's score row. Four 8-bit MSB radix passes find the threshold key;
// compaction emits selected cells in ascending cell order with lower-cell tie breaking at the cutoff.
__global__ void k_dsa_select(const float* __restrict__ scores, const int32_t* __restrict__ cells,
                             int32_t* __restrict__ sel_pos_out, int32_t* __restrict__ sel_count_out, int64_t max_cells,
                             int64_t top_k) {
    const int64_t tok = int64_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int32_t cell = cells[tok];
    int32_t* out_row = sel_pos_out + tok * top_k;
    if (cell < 0) {
        for (int64_t i = int64_t(tid); i < top_k; i += kDsaSelectThreads)
            out_row[i] = -1;
        if (tid == 0)
            sel_count_out[tok] = 0;
        return;
    }
    const int64_t n_visible = min_i64(int64_t(cell) + 1, max_cells);
    if (n_visible <= top_k) {
        for (int64_t i = int64_t(tid); i < top_k; i += kDsaSelectThreads)
            out_row[i] = i < n_visible ? int32_t(i) : -1;
        if (tid == 0)
            sel_count_out[tok] = int32_t(n_visible);
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_sums[kDsaSelectWarps];
    __shared__ uint32_t warp_offs[kDsaSelectWarps];
    __shared__ uint32_t win_bin;
    __shared__ uint32_t win_above;
    __shared__ uint32_t k_eff_s;
    __shared__ uint32_t k_rem_s;
    __shared__ uint32_t tile_tot_s;

    const float* score_row = scores + tok * max_cells;
    uint32_t prefix = 0u;
    uint32_t keep = 0u;
    uint32_t k_top = uint32_t(top_k);
    uint32_t k_eff = k_top;
    uint32_t k_rem = k_top;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();
        for (int64_t b = int64_t(tid); b < n_visible; b += kDsaSelectThreads) {
            const uint32_t key = float_to_monotone(score_row[b]);
            if (key != 0u && (key & keep) == prefix)
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        const uint32_t c = hist[255 - tid];
        const uint32_t w_inc = warp_inclusive_scan_u32(c);
        if (lane == WARP_SIZE - 1)
            warp_sums[warp] = w_inc;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < kDsaSelectWarps; ++w) {
                warp_offs[w] = run;
                run += warp_sums[w];
            }
            if (pass == 0) {
                k_eff_s = min(k_top, run);
                k_rem_s = k_eff_s;
            }
            win_bin = 0u;
            win_above = 0u;
        }
        __syncthreads();
        k_eff = k_eff_s;
        k_rem = k_rem_s;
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
        __syncthreads();
        if (tid == 0) {
            k_rem_s -= win_above;
        }
        __syncthreads();
    }

    k_eff = k_eff_s;
    k_rem = k_rem_s;
    if (k_eff > 0u) {
        uint32_t above_base = 0u;
        uint32_t equal_base = 0u;
        for (int64_t tile = 0; tile < n_visible; tile += kDsaSelectThreads) {
            const int64_t b = tile + int64_t(tid);
            const uint32_t key = b < n_visible ? float_to_monotone(score_row[b]) : 0u;
            const uint32_t is_gt = (key != 0u && key > prefix) ? 1u : 0u;
            const uint32_t is_eq = (key != 0u && key == prefix) ? 1u : 0u;
            const uint32_t packed = is_gt | (is_eq << 16);
            const uint32_t w_inc = warp_inclusive_scan_u32(packed);
            if (lane == WARP_SIZE - 1)
                warp_sums[warp] = w_inc;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                for (int w = 0; w < kDsaSelectWarps; ++w) {
                    warp_offs[w] = run;
                    run += warp_sums[w];
                }
                tile_tot_s = run;
            }
            __syncthreads();
            const uint32_t exc = (w_inc - packed) + warp_offs[warp];
            const uint32_t gt_off = exc & 0xFFFFu;
            const uint32_t eq_off = exc >> 16;
            const uint32_t global_eq = equal_base + eq_off;
            const bool take = (is_gt != 0u) || (is_eq != 0u && global_eq < k_rem);
            if (take) {
                const uint32_t rank = above_base + gt_off + min(global_eq, k_rem);
                if (rank < k_eff)
                    out_row[rank] = int32_t(b);
            }
            const uint32_t tile_tot = tile_tot_s;
            above_base += tile_tot & 0xFFFFu;
            equal_base += tile_tot >> 16;
            __syncthreads();
        }
    }
    for (int64_t i = int64_t(k_eff) + int64_t(tid); i < top_k; i += kDsaSelectThreads)
        out_row[i] = -1;
    if (tid == 0)
        sel_count_out[tok] = int32_t(k_eff);
}

void launch_dsa_score(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                      int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                      const int32_t* page_table, int64_t page_table_stride, float* scores_out, int64_t n_tokens,
                      int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                      int64_t skip_if_le, cudaStream_t stream) {
    const float weights_scale = 1.0f / std::sqrt(float(idx_dim * n_idx_heads));
    const size_t smem_bytes = size_t(n_idx_heads * idx_dim + n_idx_heads) * sizeof(float);
    k_dsa_indexer_score<<<unsigned(n_tokens), kDsaScoreThreads, smem_bytes, stream>>>(
        idx_q, weights, reinterpret_cast<const __half*>(idx_raw_cache), idx_raw_page_stride, cells, seq_ids,
        page_table, page_table_stride, scores_out, n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim,
        weights_scale, skip_if_le);
    gpu::check_last_error("dsa_indexer_score");
}

} // namespace

Status dsa_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        const gpu::KernelOccupancy occ =
            gpu::kernel_occupancy(reinterpret_cast<const void*>(k_dsa_select), kDsaSelectThreads);
        log_info("kernels: DSA indexer select {} threads, {} blocks/SM", kDsaSelectThreads, occ.blocks_per_sm);
    });
    return {};
}

void dsa_append_kv(const float* k, const float* v, const float* idx_k, const float* k_norm_weight,
                   const float* k_norm_bias, float k_norm_eps, const int32_t* cells, const int32_t* seq_ids,
                   const int32_t* page_table, int64_t page_table_stride, void* k_cache, int64_t k_page_stride_bytes,
                   void* v_cache, int64_t v_page_stride_bytes, uint16_t* idx_raw_cache, int64_t idx_raw_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t n_kv_heads, int64_t head_dim, int64_t idx_dim,
                   cudaStream_t stream, const int32_t* tier_block_to_slot, void* tier_k_vram, void* tier_v_vram,
                   int64_t block_tokens, KvType kv_type) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0)
        fatal("dsa_append_kv: invalid geometry (page_tokens={}, n_kv_heads={}, head_dim={})", page_tokens,
              n_kv_heads, head_dim);
    qsa_append_kv(k, v, nullptr, cells, seq_ids, page_table, page_table_stride, k_cache, k_page_stride_bytes, v_cache,
                  v_page_stride_bytes, nullptr, 0, n_tokens, page_tokens, n_kv_heads, head_dim, 0, stream,
                  tier_block_to_slot, tier_k_vram, tier_v_vram, block_tokens, kv_type);
    if (idx_k == nullptr || idx_raw_cache == nullptr)
        return;
    if (idx_dim <= 0)
        fatal("dsa_append_kv: invalid idx_dim {}", idx_dim);
    if (k_norm_eps < 0.0f)
        fatal("dsa_append_kv: negative k_norm_eps {}", k_norm_eps);
    k_dsa_indexer_k_norm_write<<<unsigned(n_tokens), kDsaNormThreads, 0, stream>>>(
        idx_k, k_norm_weight, k_norm_bias, k_norm_eps, cells, seq_ids, page_table, page_table_stride,
        reinterpret_cast<__half*>(idx_raw_cache), idx_raw_page_stride, page_tokens, idx_dim);
    gpu::check_last_error("dsa_indexer_k_norm_write");
}

void dsa_indexer_score(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                       int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* scores_out, int64_t n_tokens,
                       int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                       cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (max_cells <= 0 || page_tokens <= 0 || n_idx_heads <= 0 || n_idx_heads > 4 || idx_dim <= 0)
        fatal("dsa_indexer_score: invalid geometry (max_cells={}, page_tokens={}, heads={}, dim={})", max_cells,
              page_tokens, n_idx_heads, idx_dim);
    launch_dsa_score(idx_q, weights, idx_raw_cache, idx_raw_page_stride, cells, seq_ids, page_table, page_table_stride,
                     scores_out, n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, 0, stream);
}

size_t dsa_indexer_workspace_bytes(int64_t n_tokens, int64_t max_context, int64_t top_k) {
    if (n_tokens <= 0 || max_context <= 0 || top_k <= 0)
        return 0;
    if (max_context <= top_k)
        return 0;
    const size_t row_bytes = size_t(max_context) * sizeof(float);
    if (row_bytes > kDsaMaxWorkspaceBytes / size_t(n_tokens))
        return dsa_align_up(std::max(row_bytes, kDsaMaxWorkspaceBytes));
    return dsa_align_up(size_t(n_tokens) * row_bytes);
}

void dsa_indexer_select(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                        int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                        const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                        int32_t* sel_count_out, int64_t n_tokens, int64_t max_context, int64_t page_tokens,
                        int64_t n_idx_heads, int64_t idx_dim, int64_t top_k, Workspace ws, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (max_context <= 0 || page_tokens <= 0 || n_idx_heads <= 0 || n_idx_heads > 4 || idx_dim <= 0 || top_k <= 0)
        fatal("dsa_indexer_select: invalid geometry (max_context={}, page_tokens={}, heads={}, dim={}, top_k={})",
              max_context, page_tokens, n_idx_heads, idx_dim, top_k);
    if (max_context <= top_k) {
        k_dsa_fast_select<<<unsigned(n_tokens), kDsaSelectThreads, 0, stream>>>(cells, sel_pos_out, sel_count_out,
                                                                                top_k);
        gpu::check_last_error("dsa_fast_select");
        return;
    }
    const size_t row_bytes = size_t(max_context) * sizeof(float);
    if (ws.data == nullptr || ws.bytes < row_bytes)
        fatal("dsa_indexer_select: workspace ({} B) smaller than one score row ({} B)", ws.bytes, row_bytes);
    const int64_t chunk_tokens = std::max<int64_t>(1, std::min<int64_t>(n_tokens, int64_t(ws.bytes / row_bytes)));
    auto* scores_buf = static_cast<float*>(ws.data);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk_tokens) {
        const int64_t ct = std::min<int64_t>(chunk_tokens, n_tokens - t0);
        launch_dsa_score(idx_q + t0 * n_idx_heads * idx_dim, weights + t0 * n_idx_heads, idx_raw_cache,
                         idx_raw_page_stride, cells + t0, seq_ids != nullptr ? seq_ids + t0 : nullptr, page_table,
                         page_table_stride, scores_buf, ct, max_context, page_tokens, n_idx_heads, idx_dim, top_k,
                         stream);
        k_dsa_select<<<unsigned(ct), kDsaSelectThreads, 0, stream>>>(
            scores_buf, cells + t0, sel_pos_out + t0 * top_k, sel_count_out + t0, max_context, top_k);
        gpu::check_last_error("dsa_select");
    }
}

size_t dsa_attend_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                  int64_t n_sel_max) {
    return qsa_attend_workspace_bytes(n_tokens, n_q_heads, n_kv_heads, head_dim, n_sel_max);
}

void dsa_attend_sparse(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const void* v_cache,
                       int64_t v_page_stride_bytes, const int32_t* sel_pos, const int32_t* sel_count,
                       const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, float* out,
                       int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads,
                       int64_t n_kv_heads, int64_t head_dim, float scale, Workspace ws, cudaStream_t stream,
                       KvType kv_type) {
    qsa_attend_sparse(q, 0, 0, k_cache, k_page_stride_bytes, v_cache, v_page_stride_bytes, sel_pos, sel_count,
                      seq_ids, page_table, page_table_stride, out, n_tokens, n_sel_max, page_tokens, n_q_heads,
                      n_kv_heads, head_dim, scale, ws, stream, AttendPath::auto_select, kv_type);
}

} // namespace am::kernels
