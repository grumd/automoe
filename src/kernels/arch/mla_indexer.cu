// MLA lightning indexer selection over F16 paged pooled side keys: 16-head x 128-dim weighted scoring using
// tensor-core F16 hi/lo tiles, deterministic exact top pool selection (ties by lower pool index) with streaming
// shared-memory radix selection and a split-K workspace scoring path for decode. Outputs expanded selected cells
// plus unique tail cells for full selection, or pool candidates with scores for range/TP exchange helpers.

#include "base/log.h"
#include "base/result.h"
#include "gpu/device.h"
#include "kernels/arch/dsa_internal.cuh"
#include "kernels/arch/mla.h"
#include "kernels/arch/mla_internal.cuh"
#include "kernels/arch/qsa_internal.cuh"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace am::kernels {

using namespace dsa_detail;
using namespace mla_detail;
using namespace qsa_detail;

namespace {

constexpr int64_t kMlaSplitMaxTokens = 8;

[[maybe_unused]] __device__ __forceinline__ float mla_canon_zero(float v) {
    return __float_as_uint(v) == 0x80000000u ? 0.0f : v;
}

[[maybe_unused]] __device__ __forceinline__ void mla_effective_range(int32_t cell, int64_t max_pools, int64_t kpool, int64_t range_begin,
                                                    int64_t range_end, int split_rank, int split_size,
                                                    int64_t& eff_begin, int64_t& loc_nv) {
    if (cell < 0) {
        eff_begin = 0;
        loc_nv = 0;
        return;
    }
    const int64_t group = int64_t(cell) / kpool;
    const int64_t n_vis = group < max_pools ? group : max_pools;
    if (split_size > 1) {
        eff_begin = (n_vis * int64_t(split_rank)) / int64_t(split_size);
        const int64_t eff_end = (n_vis * int64_t(split_rank + 1)) / int64_t(split_size);
        loc_nv = eff_end > eff_begin ? eff_end - eff_begin : 0;
    } else {
        eff_begin = range_begin;
        const int64_t hi = n_vis < range_end ? n_vis : range_end;
        loc_nv = hi > range_begin ? hi - range_begin : 0;
    }
}

// Loads one token's 16 head query rows into F16 hi/lo tensor-core A fragments (each warp duplicates the small Q
// read) and returns this lane's head-pair weights.
template <int KDim>
__device__ __forceinline__ void
mla_load_q_direct(const float* idx_q, const float* weights, int64_t tok, int64_t n_idx_heads, int64_t idx_dim, int lane,
                  mma::tile<16, 8, __half2> (&qh)[KDim / 16], mma::tile<16, 8, __half2> (&ql)[KDim / 16], float& w_lo,
                  float& w_hi) {
    constexpr int kKtiles = KDim / 16;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int h_lo = g;
    const int h_hi = g + 8;
    const bool valid_lo = h_lo < n_idx_heads;
    const bool valid_hi = h_hi < n_idx_heads;
    const float* q_lo = valid_lo ? idx_q + (tok * n_idx_heads + h_lo) * idx_dim : nullptr;
    const float* q_hi = valid_hi ? idx_q + (tok * n_idx_heads + h_hi) * idx_dim : nullptr;
    w_lo = valid_lo ? __ldg(&weights[tok * n_idx_heads + h_lo]) : 0.0f;
    w_hi = valid_hi ? __ldg(&weights[tok * n_idx_heads + h_hi]) : 0.0f;
    const auto load_pair = [&](const float* q, int p, float& a, float& b) {
        if (q != nullptr && p < idx_dim) {
            a = __ldg(q + p);
            b = p + 1 < idx_dim ? __ldg(q + p + 1) : 0.0f;
        } else {
            a = 0.0f;
            b = 0.0f;
        }
    };
    const auto split_pair = [](float x, float y, __half2& hi, __half2& lo) {
        hi = __floats2half2_rn(x, y);
        const float2 hf = __half22float2(hi);
        lo = __floats2half2_rn(x - hf.x, y - hf.y);
    };
#pragma unroll
    for (int kk = 0; kk < kKtiles; ++kk) {
        const int p0 = kk * 16 + 2 * tig;
        const int p2 = p0 + 8;
        float a0, b0, a1, b1, c0, d0, c1, d1;
        load_pair(q_lo, p0, a0, b0);
        load_pair(q_hi, p0, a1, b1);
        load_pair(q_lo, p2, c0, d0);
        load_pair(q_hi, p2, c1, d1);
        split_pair(a0, b0, qh[kk].x[0], ql[kk].x[0]);
        split_pair(a1, b1, qh[kk].x[1], ql[kk].x[1]);
        split_pair(c0, d0, qh[kk].x[2], ql[kk].x[2]);
        split_pair(c1, d1, qh[kk].x[3], ql[kk].x[3]);
    }
}

// Loads one B-fragment tile (8 pool rows per warp, 64 pools per CTA tile) from the paged F16 pooled key cache.
template <int KDim>
__device__ __forceinline__ void mla_load_b_raw(const __half* pool_cache, int64_t pool_page_stride, int64_t idx_dim,
                                               int vec, const int32_t* pt_row, int64_t blocks_per_page,
                                               int64_t pool_begin, int64_t loc_nv, int64_t base, int lane, int warp,
                                               uint2 (&raw)[KDim / 16]) {
    constexpr int kKtiles = KDim / 16;
    const int g = lane >> 2;
    const int tig = lane & 3;
    int64_t local = base + warp * 8 + g;
    if (local > loc_nv - 1)
        local = loc_nv - 1;
    if (local < 0)
        local = 0;
    const int64_t pool_abs = pool_begin + local;
    const int64_t pp = int64_t(pt_row[pool_abs / blocks_per_page]);
    const __half* kp = pool_cache + pp * pool_page_stride + (pool_abs % blocks_per_page) * idx_dim;
    if (vec != 0) {
#pragma unroll
        for (int kk = 0; kk < kKtiles; ++kk)
            raw[kk] = __ldg(reinterpret_cast<const uint2*>(kp + kk * 16) + tig);
    } else {
        const auto load_half = [&](int p) -> __half { return p < idx_dim ? kp[p] : __float2half_rn(0.0f); };
#pragma unroll
        for (int kk = 0; kk < kKtiles; ++kk) {
            const int p0 = kk * 16 + 2 * tig;
            const int p2 = p0 + 8;
            const __half2 h0 = __halves2half2(load_half(p0), load_half(p0 + 1));
            const __half2 h1 = __halves2half2(load_half(p2), load_half(p2 + 1));
            raw[kk].x = *reinterpret_cast<const uint32_t*>(&h0);
            raw[kk].y = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }
}

template <int KDim>
__device__ __forceinline__ void mla_convert_raw_b(const uint2 (&raw)[KDim / 16], int vec, int lane,
                                                  mma::tile<8, 8, __half2> (&bk)[KDim / 16]) {
    constexpr int kKtiles = KDim / 16;
    const int tig = lane & 3;
    const int group_base = lane & ~3;
    const int src0 = group_base + (tig >> 1);
    const int src1 = src0 + 2;
    const bool odd = (tig & 1) != 0;
#pragma unroll
    for (int kk = 0; kk < kKtiles; ++kk) {
        uint32_t w0 = raw[kk].x;
        uint32_t w1 = raw[kk].y;
        if (vec != 0) {
            const uint32_t a0 = __shfl_sync(0xffffffffu, raw[kk].x, src0);
            const uint32_t a1 = __shfl_sync(0xffffffffu, raw[kk].y, src0);
            const uint32_t b0 = __shfl_sync(0xffffffffu, raw[kk].x, src1);
            const uint32_t b1 = __shfl_sync(0xffffffffu, raw[kk].y, src1);
            w0 = odd ? a1 : a0;
            w1 = odd ? b1 : b0;
        }
        bk[kk].x[0] = *reinterpret_cast<const __half2*>(&w0);
        bk[kk].x[1] = *reinterpret_cast<const __half2*>(&w1);
    }
}

// Runs the f16 hi+lo MMA tiles over preloaded key B-fragments for all 16 heads, fuses ReLU + per-head weights and
// reduces the 16 head rows into 8 pool scores per warp (64 pool scores per CTA tile).
template <int KDim>
__device__ __forceinline__ void mla_mma_b_direct(const mma::tile<16, 8, __half2> (&qh)[KDim / 16],
                                                 const mma::tile<16, 8, __half2> (&ql)[KDim / 16],
                                                 const mma::tile<8, 8, __half2> (&bk)[KDim / 16], int lane, int warp,
                                                 float w_lo, float w_hi, float scale, float* s_scores) {
    constexpr int kKtiles = KDim / 16;
    const int g = lane >> 2;
    const int tig = lane & 3;
    mma::tile<16, 8, float> ah0;
    mma::tile<16, 8, float> al0;
    mma::tile<16, 8, float> ah1;
    mma::tile<16, 8, float> al1;
#pragma unroll
    for (int kk = 0; kk < kKtiles; ++kk) {
        if ((kk & 1) == 0) {
            mma::mma(ah0, qh[kk], bk[kk]);
            mma::mma(al0, ql[kk], bk[kk]);
        } else {
            mma::mma(ah1, qh[kk], bk[kk]);
            mma::mma(al1, ql[kk], bk[kk]);
        }
    }
    const float c0 = (ah0.x[0] + al0.x[0]) + (ah1.x[0] + al1.x[0]);
    const float c1 = (ah0.x[1] + al0.x[1]) + (ah1.x[1] + al1.x[1]);
    const float c2 = (ah0.x[2] + al0.x[2]) + (ah1.x[2] + al1.x[2]);
    const float c3 = (ah0.x[3] + al0.x[3]) + (ah1.x[3] + al1.x[3]);
    // C rows g / g+8 are heads g / g+8; columns 2*tig / 2*tig+1 share a pool.
    float v0 = fmaxf(c0, 0.0f) * w_lo + fmaxf(c2, 0.0f) * w_hi;
    float v1 = fmaxf(c1, 0.0f) * w_lo + fmaxf(c3, 0.0f) * w_hi;
#pragma unroll
    for (int mask = 4; mask <= 16; mask <<= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, mask);
        v1 += __shfl_xor_sync(0xffffffffu, v1, mask);
    }
    if (g == 0) {
        const int c0i = warp * 8 + 2 * tig;
        s_scores[c0i] = mla_canon_zero(v0 * scale);
        s_scores[c0i + 1] = mla_canon_zero(v1 * scale);
    }
}

template <int KDim>
__device__ __forceinline__ void
mla_compute_pool_tile(const __half* pool_cache, int64_t pool_page_stride, int64_t idx_dim, int vec,
                      const int32_t* pt_row, int64_t blocks_per_page, int64_t pool_begin, int64_t loc_nv, int64_t base,
                      int lane, int warp, float w_lo, float w_hi, float scale,
                      const mma::tile<16, 8, __half2> (&qh)[KDim / 16],
                      const mma::tile<16, 8, __half2> (&ql)[KDim / 16], float* s_scores) {
    uint2 raw[KDim / 16];
    mma::tile<8, 8, __half2> bk[KDim / 16];
    mla_load_b_raw<KDim>(pool_cache, pool_page_stride, idx_dim, vec, pt_row, blocks_per_page, pool_begin, loc_nv, base,
                         lane, warp, raw);
    mla_convert_raw_b<KDim>(raw, vec, lane, bk);
    mla_mma_b_direct<KDim>(qh, ql, bk, lane, warp, w_lo, w_hi, scale, s_scores);
}

template <int KDim, bool kFromScores>
__device__ __forceinline__ void
mla_fill_score_tile(const __half* pool_cache, int64_t pool_page_stride, int64_t idx_dim, int vec, const int32_t* pt_row,
                    int64_t blocks_per_page, const float* scores_ws, int64_t eff_begin, int64_t base, int64_t loc_nv,
                    int lane, int warp, float w_lo, float w_hi, float weights_scale,
                    const mma::tile<16, 8, __half2> (&qh)[KDim / 16], const mma::tile<16, 8, __half2> (&ql)[KDim / 16],
                    float* s_scores) {
    if constexpr (kFromScores) {
        const int tid = warp * WARP_SIZE + lane;
        for (int c = tid; c < kIndexerTilePools; c += kIndexerSelectThreads) {
            const int64_t local = base + c;
            s_scores[c] = local < loc_nv ? scores_ws[eff_begin + local] : 0.0f;
        }
    } else {
        mla_compute_pool_tile<KDim>(pool_cache, pool_page_stride, idx_dim, vec, pt_row, blocks_per_page, eff_begin,
                                    loc_nv, base, lane, warp, w_lo, w_hi, weights_scale, qh, ql, s_scores);
    }
}

// Exclusive prefix scan of a flag over the first 64 threads (two warps); all threads must call. `warp_sums`
// receives the per-warp totals so callers can read the tile total after the internal barrier.
[[maybe_unused]] __device__ __forceinline__ uint32_t mla_scan64(bool flag, int tid, uint32_t* warp_sums) {
    uint32_t inc = 0u;
    const int lane = tid & (WARP_SIZE - 1);
    if (tid < 64) {
        inc = warp_inclusive_scan_u32(flag ? 1u : 0u);
        if (lane == WARP_SIZE - 1)
            warp_sums[tid >> 5] = inc;
    }
    __syncthreads();
    if (tid < 64)
        return (tid >= 32 ? warp_sums[0] : 0u) + inc - (flag ? 1u : 0u);
    return 0u;
}

// Streaming score + exact top-pool selection kernel (one CTA per token). kFromScores selects the split-K workspace
// score-array mode (no scoring passes here); otherwise each pass builds tensor-core score tiles over the visible
// history pool range.
template <int KDim, bool kFromScores, bool kEmitCells>
__global__ void __launch_bounds__(kIndexerSelectThreads, 1)
    k_mla_indexer_select_core(const float* __restrict__ idx_q, const float* __restrict__ weights,
                              const __half* __restrict__ pool_cache, int64_t pool_page_stride,
                              const float* __restrict__ scores_ws, const int32_t* __restrict__ cells,
                              const int32_t* __restrict__ seq_ids, const int32_t* __restrict__ page_table,
                              int64_t page_table_stride, int32_t* __restrict__ sel_pos_out,
                              float* __restrict__ sel_scores_out, int32_t* __restrict__ sel_count_out, int64_t n_tokens,
                              int64_t max_pools, int64_t blocks_per_page, int64_t kpool, int64_t n_idx_heads,
                              int64_t idx_dim, int64_t top_k, int64_t pool_cap, int64_t n_pool_slots,
                              int64_t range_begin, int64_t range_end, int split_rank, int split_size, bool select_tail,
                              float weights_scale, int vec) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)idx_q, (void)weights, (void)pool_cache, (void)pool_page_stride, (void)scores_ws, (void)cells, (void)seq_ids,
        (void)page_table, (void)page_table_stride, (void)sel_pos_out, (void)sel_scores_out, (void)sel_count_out,
        (void)n_tokens, (void)max_pools, (void)blocks_per_page, (void)kpool, (void)n_idx_heads, (void)idx_dim,
        (void)top_k, (void)pool_cap, (void)n_pool_slots, (void)range_begin, (void)range_end, (void)split_rank,
        (void)split_size, (void)select_tail, (void)weights_scale, (void)vec;
    NO_DEVICE_CODE;
#else
    const int64_t tok = int64_t(blockIdx.x);
    if (tok >= n_tokens)
        return;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int32_t cell = __ldg(&cells[tok]);
    int64_t eff_begin = 0;
    int64_t loc_nv = 0;
    mla_effective_range(cell, max_pools, kpool, range_begin, range_end, split_rank, split_size, eff_begin, loc_nv);
    const int64_t out_stride = kEmitCells ? top_k : n_pool_slots;
    int32_t* out_row = sel_pos_out + tok * out_stride;
    float* out_scores = (!kEmitCells && sel_scores_out != nullptr) ? sel_scores_out + tok * n_pool_slots : nullptr;

    if (loc_nv <= 0) {
        if constexpr (kEmitCells) {
            const int64_t total = emit_pool_cells(nullptr, 0, cell, kpool, select_tail, top_k, out_row);
            if (tid == 0)
                sel_count_out[tok] = int32_t(total);
        } else {
            for (int64_t j = int64_t(tid); j < n_pool_slots; j += kIndexerSelectThreads)
                out_row[j] = -1;
            if (tid == 0)
                sel_count_out[tok] = 0;
        }
        return;
    }

    const bool all_selected = loc_nv <= pool_cap;
    if (all_selected && (kFromScores || kEmitCells || sel_scores_out == nullptr)) {
        if constexpr (kEmitCells) {
            const int64_t hist_cells = loc_nv * kpool;
            const int64_t tail_len = (select_tail && cell >= 0) ? (int64_t(cell) % kpool + int64_t(1)) : int64_t(0);
            const int64_t tail_first = cell >= 0 ? (int64_t(cell) / kpool) * kpool : int64_t(0);
            const int64_t total = hist_cells + tail_len;
            for (int64_t j = int64_t(tid); j < top_k; j += kIndexerSelectThreads) {
                int32_t v = -1;
                if (j < hist_cells)
                    v = int32_t(eff_begin * kpool + j);
                else if (j < total)
                    v = int32_t(tail_first + (j - hist_cells));
                out_row[j] = v;
            }
            if (tid == 0)
                sel_count_out[tok] = int32_t(total);
        } else {
            if constexpr (kFromScores) {
                for (int64_t j = int64_t(tid); j < n_pool_slots; j += kIndexerSelectThreads) {
                    if (j < loc_nv) {
                        out_row[j] = int32_t(eff_begin + j);
                        if (out_scores != nullptr)
                            out_scores[j] = scores_ws[eff_begin + j];
                    } else {
                        out_row[j] = -1;
                    }
                }
            } else {
                for (int64_t j = int64_t(tid); j < n_pool_slots; j += kIndexerSelectThreads)
                    out_row[j] = j < loc_nv ? int32_t(eff_begin + j) : -1;
            }
            if (tid == 0)
                sel_count_out[tok] = int32_t(loc_nv);
        }
        return;
    }

    mma::tile<16, 8, __half2> qh[KDim / 16];
    mma::tile<16, 8, __half2> ql[KDim / 16];
    float w_lo = 0.0f;
    float w_hi = 0.0f;
    if constexpr (!kFromScores)
        mla_load_q_direct<KDim>(idx_q, weights, tok, n_idx_heads, idx_dim, lane, qh, ql, w_lo, w_hi);
    const int32_t* pt_row = nullptr;
    if constexpr (!kFromScores) {
        const int32_t seq = seq_ids != nullptr ? __ldg(&seq_ids[tok]) : 0;
        pt_row = page_table + int64_t(seq) * page_table_stride;
    }

    extern __shared__ __align__(16) std::byte dyn[];
    float* s_scores = reinterpret_cast<float*>(dyn);
    int32_t* s_cand_pool = reinterpret_cast<int32_t*>(s_scores + kIndexerTilePools);
    float* s_cand_score = reinterpret_cast<float*>(s_cand_pool + pool_cap);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(s_cand_score + pool_cap);
    __shared__ DsaScanScratch scan;
    __shared__ uint32_t s_warp_eq[2];
    __shared__ uint32_t s_warp_sel[2];

    if (all_selected) {
        // Streaming pool-candidate output needs one scoring pass (scores are required by TP exchange).
        for (int64_t base = 0; base < loc_nv; base += kIndexerTilePools) {
            mla_fill_score_tile<KDim, kFromScores>(pool_cache, pool_page_stride, idx_dim, vec, pt_row, blocks_per_page,
                                                   scores_ws, eff_begin, base, loc_nv, lane, warp, w_lo, w_hi,
                                                   weights_scale, qh, ql, s_scores);
            __syncthreads();
            if (tid < kIndexerTilePools) {
                const int64_t local = base + tid;
                if (local < loc_nv) {
                    out_row[local] = int32_t(eff_begin + local);
                    if (out_scores != nullptr)
                        out_scores[local] = s_scores[tid];
                }
            }
            __syncthreads();
        }
        for (int64_t j = int64_t(tid); j < n_pool_slots; j += kIndexerSelectThreads)
            if (j >= loc_nv)
                out_row[j] = -1;
        if (tid == 0)
            sel_count_out[tok] = int32_t(loc_nv);
        return;
    }

    uint32_t prefix = 0u;
    uint32_t keep = 0u;
    uint32_t rem = uint32_t(pool_cap);
    int bits_done = 0;
    while (bits_done < 32) {
        const int remaining = 32 - bits_done;
        const int width = remaining >= kIndexerHistBits ? kIndexerHistBits : remaining;
        const int shift = remaining - width;
        const uint32_t dmask = (uint32_t(1) << width) - 1u;
        const int nbins = 1 << width;
        for (int b = tid; b < nbins; b += kIndexerSelectThreads)
            s_hist[b] = 0u;
        __syncthreads();
        for (int64_t base = 0; base < loc_nv; base += kIndexerTilePools) {
            mla_fill_score_tile<KDim, kFromScores>(pool_cache, pool_page_stride, idx_dim, vec, pt_row, blocks_per_page,
                                                   scores_ws, eff_begin, base, loc_nv, lane, warp, w_lo, w_hi,
                                                   weights_scale, qh, ql, s_scores);
            __syncthreads();
            if (tid < kIndexerTilePools) {
                const int64_t local = base + tid;
                if (local < loc_nv) {
                    const uint32_t skey = float_to_monotone(s_scores[tid]);
                    if ((skey & keep) == prefix)
                        atomicAdd(&s_hist[(skey >> shift) & dmask], 1u);
                }
            }
            __syncthreads();
        }
        dsa_hist_win_desc_sc(s_hist, nbins, rem, scan);
        const uint32_t win = scan.win_bin;
        const uint32_t above = scan.win_above;
        prefix |= (win << shift);
        keep |= (dmask << shift);
        rem -= above;
        bits_done += width;
    }

    int64_t write_base = 0;
    uint32_t tie_seen = 0u;
    for (int64_t base = 0; base < loc_nv; base += kIndexerTilePools) {
        mla_fill_score_tile<KDim, kFromScores>(pool_cache, pool_page_stride, idx_dim, vec, pt_row, blocks_per_page,
                                               scores_ws, eff_begin, base, loc_nv, lane, warp, w_lo, w_hi,
                                               weights_scale, qh, ql, s_scores);
        __syncthreads();
        bool is_above = false;
        bool is_eq = false;
        float sc = 0.0f;
        if (tid < kIndexerTilePools) {
            const int64_t local = base + tid;
            if (local < loc_nv) {
                sc = s_scores[tid];
                const uint32_t skey = float_to_monotone(sc);
                is_above = skey > prefix;
                is_eq = skey == prefix;
            }
        }
        const uint32_t eq_rank = mla_scan64(is_eq, tid, s_warp_eq);
        const uint32_t eq_total = s_warp_eq[0] + s_warp_eq[1];
        const bool sel = is_above || (is_eq && (tie_seen + eq_rank < rem));
        const uint32_t sel_rank = mla_scan64(sel, tid, s_warp_sel);
        const uint32_t sel_total = s_warp_sel[0] + s_warp_sel[1];
        if (tid < kIndexerTilePools && sel) {
            const int64_t pos = write_base + int64_t(sel_rank);
            s_cand_pool[pos] = int32_t(eff_begin + base + tid);
            if constexpr (!kEmitCells) {
                if (sel_scores_out != nullptr)
                    s_cand_score[pos] = sc;
            }
        }
        write_base += int64_t(sel_total);
        tie_seen += eq_total;
        __syncthreads();
    }

    if constexpr (kEmitCells) {
        const int64_t total = emit_pool_cells(s_cand_pool, write_base, cell, kpool, select_tail, top_k, out_row);
        if (tid == 0)
            sel_count_out[tok] = int32_t(total);
    } else {
        for (int64_t j = int64_t(tid); j < n_pool_slots; j += kIndexerSelectThreads) {
            if (j < write_base) {
                out_row[j] = s_cand_pool[j];
                if (out_scores != nullptr)
                    out_scores[j] = s_cand_score[j];
            } else {
                out_row[j] = -1;
            }
        }
        if (tid == 0)
            sel_count_out[tok] = int32_t(write_base);
    }
#endif
}

// Multi-CTA split-K scoring of one token's visible local pool range into scores_out[pool_begin + local]. The chunk
// bounds are computed from the device cell so graph capture stays valid across depth changes.
template <int KDim>
__global__ void __launch_bounds__(kIndexerSelectThreads)
    k_mla_indexer_score_split_tc(const float* __restrict__ idx_q, const float* __restrict__ weights,
                                 const __half* __restrict__ pool_cache, int64_t pool_page_stride,
                                 const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
                                 const int32_t* __restrict__ page_table, int64_t page_table_stride,
                                 float* __restrict__ scores_out, int64_t max_pools, int64_t blocks_per_page,
                                 int64_t kpool, int64_t n_idx_heads, int64_t idx_dim, int64_t pool_cap,
                                 int64_t range_begin, int64_t range_end, int split_rank, int split_size,
                                 bool skip_if_all_selected, float weights_scale, int vec) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)idx_q, (void)weights, (void)pool_cache, (void)pool_page_stride, (void)cells, (void)seq_ids, (void)page_table,
        (void)page_table_stride, (void)scores_out, (void)max_pools, (void)blocks_per_page, (void)kpool,
        (void)n_idx_heads, (void)idx_dim, (void)pool_cap, (void)range_begin, (void)range_end, (void)split_rank,
        (void)split_size, (void)skip_if_all_selected, (void)weights_scale, (void)vec;
    NO_DEVICE_CODE;
#else
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int32_t cell = __ldg(cells);
    int64_t eff_begin = 0;
    int64_t loc_nv = 0;
    mla_effective_range(cell, max_pools, kpool, range_begin, range_end, split_rank, split_size, eff_begin, loc_nv);
    if (loc_nv <= 0 || (skip_if_all_selected && loc_nv <= pool_cap))
        return;
    int64_t s_begin = 0;
    int64_t s_end = 0;
    split_chunk(loc_nv, int64_t(blockIdx.x), int64_t(gridDim.x), s_begin, s_end);
    if (s_begin >= s_end)
        return;
    const int32_t seq = seq_ids != nullptr ? __ldg(seq_ids) : 0;
    const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;
    mma::tile<16, 8, __half2> qh[KDim / 16];
    mma::tile<16, 8, __half2> ql[KDim / 16];
    float w_lo = 0.0f;
    float w_hi = 0.0f;
    mla_load_q_direct<KDim>(idx_q, weights, 0, n_idx_heads, idx_dim, lane, qh, ql, w_lo, w_hi);
    __shared__ float s_scores[kIndexerTilePools];
    for (int64_t base = s_begin; base < s_end; base += kIndexerTilePools) {
        mla_compute_pool_tile<KDim>(pool_cache, pool_page_stride, idx_dim, vec, pt_row, blocks_per_page, eff_begin,
                                    loc_nv, base, lane, warp, w_lo, w_hi, weights_scale, qh, ql, s_scores);
        __syncthreads();
        if (tid < kIndexerTilePools) {
            const int64_t local = base + tid;
            if (local < s_end)
                scores_out[eff_begin + local] = s_scores[tid];
        }
        __syncthreads();
    }
#endif
}

int mla_indexer_kdim(int64_t idx_dim) {
    if (idx_dim <= 0 || idx_dim > 128)
        fatal("mla_indexer_select: unsupported idx_dim {} (supported 1..128)", idx_dim);
    if (idx_dim <= 16)
        return 16;
    if (idx_dim <= 32)
        return 32;
    if (idx_dim <= 64)
        return 64;
    return 128;
}

void check_mla_indexer_topk(int64_t page_tokens, int64_t kpool, int64_t top_k, bool select_tail, const char* what) {
    if (page_tokens <= 0 || kpool <= 0 || page_tokens % kpool != 0)
        fatal("{}: invalid geometry page_tokens={} kpool={}", what, page_tokens, kpool);
    if (top_k <= 0 || top_k % kpool != 0)
        fatal("{}: top_k {} must be positive and a multiple of kpool {}", what, top_k, kpool);
    if (select_tail && top_k / kpool < 2)
        fatal("{}: select_tail requires top_k/kpool >= 2 (top_k={} kpool={})", what, top_k, kpool);
}

template <typename Fn>
void dispatch_kdim(int kdim, Fn&& fn) {
    switch (kdim) {
    case 16:
        fn.template operator()<16>();
        break;
    case 32:
        fn.template operator()<32>();
        break;
    case 64:
        fn.template operator()<64>();
        break;
    default:
        fn.template operator()<128>();
        break;
    }
}

void mla_indexer_select_impl(const char* what, bool emit_cells, const float* idx_q, const float* weights,
                             const uint16_t* side_pool_cache, int64_t side_pool_page_stride, const int32_t* cells,
                             const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                             int32_t* sel_pos_out, float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens,
                             int64_t max_context, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                             int64_t kpool, int64_t top_k, bool select_tail, int64_t pool_begin, int64_t pool_end,
                             int split_rank, int split_size, Workspace ws, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (max_context <= 0)
        fatal("{}: max_context {} must be positive", what, max_context);
    check_mla_indexer_topk(page_tokens, kpool, top_k, select_tail, what);
    if (n_idx_heads <= 0 || n_idx_heads > kIndexerHeads)
        fatal("{}: n_idx_heads {} must be in [1, {}]", what, n_idx_heads, kIndexerHeads);
    if (idx_dim <= 0 || idx_dim > 128)
        fatal("{}: idx_dim {} must be in [1, 128]", what, idx_dim);
    if (page_table_stride <= 0)
        fatal("{}: page_table_stride {} must be positive", what, page_table_stride);
    if (split_size <= 0 || split_rank < 0 || split_rank >= split_size)
        fatal("{}: invalid split ({}/{})", what, split_rank, split_size);
    const int64_t blocks_per_page = page_tokens / kpool;
    const int64_t need_pool = blocks_per_page * idx_dim;
    if (side_pool_page_stride < need_pool)
        fatal("{}: side_pool_page_stride {} is smaller than blocks_per_page * idx_dim ({})", what,
              side_pool_page_stride, need_pool);
    if (idx_q == nullptr || weights == nullptr || side_pool_cache == nullptr || cells == nullptr ||
        page_table == nullptr || sel_pos_out == nullptr || sel_count_out == nullptr)
        fatal("{}: idx_q, weights, side_pool_cache, cells, page_table, sel_pos_out and sel_count_out are required",
              what);
    if (n_tokens > int64_t(UINT32_MAX))
        fatal("{}: n_tokens {} exceeds the grid limit", what, n_tokens);

    const int64_t max_pools = max_context / kpool;
    const int64_t n_pool_slots = top_k / kpool;
    const int64_t pool_cap = n_pool_slots - (select_tail ? 1 : 0);
    const int64_t rbegin = std::clamp<int64_t>(pool_begin, 0, max_pools);
    const int64_t rend = std::max<int64_t>(rbegin, std::clamp<int64_t>(pool_end, 0, max_pools));
    const int kdim = mla_indexer_kdim(idx_dim);
    const auto* pool_h = reinterpret_cast<const __half*>(side_pool_cache);
    const int vec = (idx_dim == kdim) && (idx_dim % 8 == 0) && (side_pool_page_stride % 8 == 0) &&
                    ((reinterpret_cast<uintptr_t>(pool_h) & 15) == 0);
    const float weights_scale = 1.0f / std::sqrt(float(idx_dim * n_idx_heads));
    const size_t smem =
        mla_align_up(size_t(kIndexerTilePools) * sizeof(float) + size_t(pool_cap) * (sizeof(int32_t) + sizeof(float)) +
                     size_t(kIndexerHistBins) * sizeof(uint32_t));
    const gpu::DeviceInfo& info = gpu::current_device_info();
    if (smem + 2048 > info.smem_per_block_optin)
        fatal("{}: top_k {} needs {} B shared memory, device allows {} B", what, top_k, smem,
              info.smem_per_block_optin);

    const size_t need_ws = max_pools > pool_cap ? mla_align_up(size_t(max_pools) * sizeof(float)) : size_t(0);
    const bool use_split = need_ws > 0 && ws.data != nullptr && ws.bytes >= need_ws && n_tokens <= kMlaSplitMaxTokens;
    const dim3 block(WARP_SIZE, kIndexerScoreWarps, 1u);

    const auto launch_core_for = [&](const float* q, const float* w, const float* scores_ws, const int32_t* c,
                                     const int32_t* s, int32_t* pos_out, float* sc_out, int32_t* cnt_out, int64_t nt,
                                     bool from_scores, dim3 grid) {
        dispatch_kdim(kdim, [&]<int KDim>() {
            auto run = [&]<bool kFromScores, bool kEmitCells>() {
                k_mla_indexer_select_core<KDim, kFromScores, kEmitCells><<<grid, block, smem, stream>>>(
                    q, w, pool_h, side_pool_page_stride, scores_ws, c, s, page_table, page_table_stride, pos_out,
                    sc_out, cnt_out, nt, max_pools, blocks_per_page, kpool, n_idx_heads, idx_dim, top_k, pool_cap,
                    n_pool_slots, rbegin, rend, split_rank, split_size, select_tail, weights_scale, vec);
            };
            if (emit_cells) {
                if (from_scores)
                    run.template operator()<true, true>();
                else
                    run.template operator()<false, true>();
            } else {
                if (from_scores)
                    run.template operator()<true, false>();
                else
                    run.template operator()<false, false>();
            }
        });
    };

    if (use_split) {
        const int64_t max_tiles = (max_pools + kIndexerTilePools - 1) / kIndexerTilePools;
        const int64_t n_splits64 = std::clamp<int64_t>(info.sm_count, 1, std::max<int64_t>(1, max_tiles));
        const dim3 split_grid{unsigned(n_splits64), 1u, 1u};
        auto* scores = static_cast<float*>(ws.data);
        const int64_t out_stride = emit_cells ? top_k : n_pool_slots;
        const bool skip_if_all_selected = emit_cells || sel_scores_out == nullptr;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* q_t = idx_q + t * n_idx_heads * idx_dim;
            const float* w_t = weights + t * n_idx_heads;
            const int32_t* c_t = cells + t;
            const int32_t* s_t = seq_ids != nullptr ? seq_ids + t : nullptr;
            dispatch_kdim(kdim, [&]<int KDim>() {
                k_mla_indexer_score_split_tc<KDim><<<split_grid, block, 0, stream>>>(
                    q_t, w_t, pool_h, side_pool_page_stride, c_t, s_t, page_table, page_table_stride, scores, max_pools,
                    blocks_per_page, kpool, n_idx_heads, idx_dim, pool_cap, rbegin, rend, split_rank, split_size,
                    skip_if_all_selected, weights_scale, vec);
            });
            float* sc_t = (!emit_cells && sel_scores_out != nullptr) ? sel_scores_out + t * n_pool_slots : nullptr;
            launch_core_for(q_t, w_t, scores, c_t, s_t, sel_pos_out + t * out_stride, sc_t, sel_count_out + t, 1, true,
                            dim3(1u, 1u, 1u));
            gpu::check_last_error(what);
        }
        return;
    }

    launch_core_for(idx_q, weights, nullptr, cells, seq_ids, sel_pos_out, sel_scores_out, sel_count_out, n_tokens,
                    false, dim3(unsigned(n_tokens), 1u, 1u));
    gpu::check_last_error(what);
}

} // namespace

size_t mla_indexer_select_workspace_bytes(int64_t n_tokens, int64_t max_context, int64_t page_tokens, int64_t kpool,
                                          int64_t top_k, bool select_tail) {
    if (n_tokens <= 0 || max_context <= 0)
        return 0;
    check_mla_indexer_topk(page_tokens, kpool, top_k, select_tail, "mla_indexer_select_workspace_bytes");
    const int64_t max_pools = max_context / kpool;
    const int64_t pool_cap = top_k / kpool - (select_tail ? 1 : 0);
    if (max_pools <= pool_cap)
        return 0;
    return mla_align_up(size_t(max_pools) * sizeof(float));
}

void mla_indexer_select(const float* idx_q, const float* weights, const uint16_t* side_pool_cache,
                        int64_t side_pool_page_stride, const int32_t* cells, const int32_t* seq_ids,
                        const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                        int32_t* sel_count_out, int64_t n_tokens, int64_t max_context, int64_t page_tokens,
                        int64_t n_idx_heads, int64_t idx_dim, int64_t kpool, int64_t top_k, bool select_tail,
                        Workspace ws, cudaStream_t stream) {
    mla_indexer_select_impl("mla_indexer_select", true, idx_q, weights, side_pool_cache, side_pool_page_stride, cells,
                            seq_ids, page_table, page_table_stride, sel_pos_out, nullptr, sel_count_out, n_tokens,
                            max_context, page_tokens, n_idx_heads, idx_dim, kpool, top_k, select_tail, 0, max_context,
                            0, 1, ws, stream);
}

void mla_indexer_select_range(const float* idx_q, const float* weights, const uint16_t* side_pool_cache,
                              int64_t side_pool_page_stride, const int32_t* cells, const int32_t* seq_ids,
                              const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                              float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                              int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t kpool, int64_t top_k,
                              bool select_tail, int64_t pool_begin, int64_t pool_end, Workspace ws,
                              cudaStream_t stream) {
    mla_indexer_select_impl("mla_indexer_select_range", false, idx_q, weights, side_pool_cache, side_pool_page_stride,
                            cells, seq_ids, page_table, page_table_stride, sel_pos_out, sel_scores_out, sel_count_out,
                            n_tokens, max_context, page_tokens, n_idx_heads, idx_dim, kpool, top_k, select_tail,
                            pool_begin, pool_end, 0, 1, ws, stream);
}

void mla_indexer_select_tp_split(const float* idx_q, const float* weights, const uint16_t* side_pool_cache,
                                 int64_t side_pool_page_stride, const int32_t* cells, const int32_t* seq_ids,
                                 const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                                 float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                                 int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t kpool,
                                 int64_t top_k, bool select_tail, int split_rank, int split_size, Workspace ws,
                                 cudaStream_t stream) {
    mla_indexer_select_impl("mla_indexer_select_tp_split", false, idx_q, weights, side_pool_cache,
                            side_pool_page_stride, cells, seq_ids, page_table, page_table_stride, sel_pos_out,
                            sel_scores_out, sel_count_out, n_tokens, max_context, page_tokens, n_idx_heads, idx_dim,
                            kpool, top_k, select_tail, 0, max_context, split_rank, split_size, ws, stream);
}

Status mla_indexer_init() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const size_t optin = info.smem_per_block_optin;
    const auto set_one = [&](const void* fn, const char* name) -> Status {
        const gpu::KernelOccupancy occ = gpu::kernel_occupancy(fn, kIndexerSelectThreads, 0);
        const size_t avail = optin > occ.static_smem ? (optin - occ.static_smem) / 128 * 128 : 0;
        const size_t min_need = mla_align_up(size_t(kIndexerTilePools) * sizeof(float) +
                                             (sizeof(int32_t) + sizeof(float)) +
                                             size_t(kIndexerHistBins) * sizeof(uint32_t));
        if (min_need > avail)
            fatal("mla_indexer_init: {} needs {} B dynamic shared memory, device allows {} B", name, min_need, avail);
        const cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(avail));
        if (err != cudaSuccess)
            return make_error("mla_indexer_init: {} ({})", name, cudaGetErrorString(err));
        return {};
    };
#define AM_MLA_INDEXER_INIT_CASE_(KDIM, FROM_SCORES, EMIT_CELLS)                                                       \
    if (Status s = set_one(reinterpret_cast<const void*>(&k_mla_indexer_select_core<KDIM, FROM_SCORES, EMIT_CELLS>),   \
                           "select<" #KDIM ">");                                                                       \
        !s.ok())                                                                                                       \
    return s.error()
#define AM_MLA_INDEXER_INIT_KDIM_(KDIM)                                                                                \
    AM_MLA_INDEXER_INIT_CASE_(KDIM, false, false);                                                                     \
    AM_MLA_INDEXER_INIT_CASE_(KDIM, false, true);                                                                      \
    AM_MLA_INDEXER_INIT_CASE_(KDIM, true, false);                                                                      \
    AM_MLA_INDEXER_INIT_CASE_(KDIM, true, true)
    AM_MLA_INDEXER_INIT_KDIM_(16);
    AM_MLA_INDEXER_INIT_KDIM_(32);
    AM_MLA_INDEXER_INIT_KDIM_(64);
    AM_MLA_INDEXER_INIT_KDIM_(128);
#undef AM_MLA_INDEXER_INIT_KDIM_
#undef AM_MLA_INDEXER_INIT_CASE_
    gpu::check_last_error("mla_indexer_init");
    static std::once_flag logged;
    std::call_once(logged, [] {
        const size_t target_smem =
            mla_align_up(size_t(kIndexerTilePools) * sizeof(float) + size_t(512) * (sizeof(int32_t) + sizeof(float)) +
                         size_t(kIndexerHistBins) * sizeof(uint32_t));
        const gpu::KernelOccupancy occ =
            gpu::kernel_occupancy(reinterpret_cast<const void*>(&k_mla_indexer_select_core<128, false, true>),
                                  kIndexerSelectThreads, target_smem);
        log_info("kernels: MLA indexer select 16x128 over {} pools/CTA, {} threads, {} B shared at top-2048/kpool4, "
                 "{} blocks/SM",
                 kIndexerTilePools, kIndexerSelectThreads, target_smem, occ.blocks_per_sm);
    });
    return {};
}

} // namespace am::kernels
