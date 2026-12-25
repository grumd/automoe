// DSA kernels: fused K/V append with LayerNorm'ed per-token F16 indexer keys, tensor-core weighted indexer scoring
// with fused streaming exact top-k selection (deterministic lower-cell tie break, no-compression fast path), and the
// sparse-MQA attention wrapper around the shared QSA gather core. TP exchange helpers live in dsa_tp.cu.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/dsa.h"
#include "kernels/arch/dsa_internal.cuh"
#include "kernels/arch/qsa.h"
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
using namespace qsa_detail;

namespace {

constexpr int kDsaNormThreads = 128;
constexpr int kDsaTokensPerCta = 4;
constexpr int kDsaTileCells = 64;
constexpr int kDsaHistBits = 12;
constexpr int kDsaHistBins = 1 << kDsaHistBits;
// Minimum range length (4 tiles of 64 cells) to fan decode scoring across multiple CTAs.
constexpr int64_t kDsaSplitMinCells = 4 * kDsaTileCells;
// Maximum query tokens routed sequentially through the multi-CTA split-KV workspace (covers MTP verify & small batch).
constexpr int64_t kDsaSplitMaxTokens = 8;
// Upper bound on split CTAs and top_k supported by the fixed split-KV metadata/candidate workspace.
constexpr int kDsaMaxSplits = 512;
constexpr int64_t kDsaSplitMaxTopK = 2048;
// Candidate buffer slack above top_k, in candidates per token. Larger slack batches more candidates between
// in-place threshold compactions while the model's top_k = 2048 still fits one CTA in the device's opt-in smem.
constexpr int kDsaSlack = 448;
constexpr int64_t kDsaSplitMaxCap = kDsaSplitMaxTopK + kDsaSlack;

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

// IEEE-754 monotone key inverse (qsa_detail::float_to_monotone's inverse for finite values).
__device__ __forceinline__ float dsa_key_to_score(uint32_t key) {
    const uint32_t bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    return __uint_as_float(bits);
}

[[maybe_unused]] __device__ __forceinline__ float dsa_canon_zero(float v) {
    return __float_as_uint(v) == 0x80000000u ? 0.0f : v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused tensor-core scoring + streaming exact top-k helpers.

struct DsaSelectState {
    uint32_t hist[256];
    DsaScanScratch scan;
    uint32_t tile_total;
    uint32_t count[kDsaTokensPerCta];
    uint64_t sel_prefix[kDsaTokensPerCta];
    uint64_t sel_keep[kDsaTokensPerCta];
    uint32_t sel_rem[kDsaTokensPerCta];
    uint32_t sel_above[kDsaTokensPerCta];
    uint32_t sel_group[kDsaTokensPerCta];
    uint32_t cnt_above[kDsaTokensPerCta];
    uint8_t sel_done[kDsaTokensPerCta];
    int32_t cell[kDsaTokensPerCta];
    int32_t eff_begin[kDsaTokensPerCta];
    int32_t nv[kDsaTokensPerCta];
    int32_t seq[kDsaTokensPerCta];
    uint8_t mode[kDsaTokensPerCta]; // 0 inactive/empty range, 1 fast causal, 2 scored
};

__device__ __forceinline__ void dsa_effective_range(int32_t cell, int64_t max_cells, int64_t range_begin,
                                                    int64_t range_end, int split_rank, int split_size,
                                                    int64_t& eff_begin, int64_t& loc_nv) {
    if (cell < 0) {
        eff_begin = 0;
        loc_nv = 0;
        return;
    }
    const int64_t full_vis = min_i64(int64_t(cell) + 1, max_cells);
    if (split_size > 1) {
        eff_begin = (full_vis * int64_t(split_rank)) / int64_t(split_size);
        const int64_t eff_end = (full_vis * int64_t(split_rank + 1)) / int64_t(split_size);
        loc_nv = eff_end > eff_begin ? eff_end - eff_begin : 0;
    } else {
        eff_begin = range_begin;
        const int64_t hi = min_i64(full_vis, range_end);
        loc_nv = hi > range_begin ? hi - range_begin : 0;
    }
}

__device__ __forceinline__ void dsa_split_chunk(int64_t loc_nv, int64_t bid, int64_t grid_x, int64_t& s_begin,
                                                int64_t& s_end) {
    const int64_t n_tiles = (loc_nv + kDsaTileCells - 1) / kDsaTileCells;
    const int64_t q = n_tiles / grid_x;
    const int64_t r = n_tiles % grid_x;
    const int64_t t_begin = bid * q + (bid < r ? bid : r);
    const int64_t t_count = q + (bid < r ? 1 : 0);
    s_begin = t_begin * kDsaTileCells;
    s_end = min_i64(s_begin + t_count * kDsaTileCells, loc_nv);
}

// Loads the 4 token slots x 4 head query rows (M = 16) directly into f16 hi + lo tensor-core A fragments.
// Each warp holds its own copy (8 warps duplicate the small Q read), so no Q shared-memory staging is needed.
template <int KDim>
__device__ __forceinline__ void dsa_load_q_direct(const float* idx_q, int64_t t0, int64_t n_tokens,
                                                  int64_t n_heads, int64_t idx_dim, const int32_t* s_cell,
                                                  int lane, mma::tile<16, 8, __half2> (&qh)[KDim / 16],
                                                  mma::tile<16, 8, __half2> (&ql)[KDim / 16]) {
    constexpr int kKtiles = KDim / 16;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int head = g & 3;
    const int ts0 = g >> 2;
    const int ts1 = ts0 + 2;
    const int64_t t_lo = t0 + ts0;
    const int64_t t_hi = t0 + ts1;
    const bool valid0 = t_lo < n_tokens && s_cell[ts0] >= 0 && head < n_heads;
    const bool valid1 = t_hi < n_tokens && s_cell[ts1] >= 0 && head < n_heads;
    const float* q0 = valid0 ? idx_q + (t_lo * n_heads + head) * idx_dim : nullptr;
    const float* q1 = valid1 ? idx_q + (t_hi * n_heads + head) * idx_dim : nullptr;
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
        load_pair(q0, p0, a0, b0);
        load_pair(q1, p0, a1, b1);
        load_pair(q0, p2, c0, d0);
        load_pair(q1, p2, c1, d1);
        split_pair(a0, b0, qh[kk].x[0], ql[kk].x[0]);
        split_pair(a1, b1, qh[kk].x[1], ql[kk].x[1]);
        split_pair(c0, d0, qh[kk].x[2], ql[kk].x[2]);
        split_pair(c1, d1, qh[kk].x[3], ql[kk].x[3]);
    }
}

// Loads one B-fragment tile (8 key cells per warp, 64 cells per CTA) from the paged F16 key rows into per-lane
// raw register words. For the vector path each lane fetches one coalesced 8-byte word per K-tile; the shuffle into
// B-fragment lane order happens later in dsa_convert_raw_b, so a prefetched tile's global latency overlaps the
// current tile's MMA work.
template <int KDim>
__device__ __forceinline__ void dsa_load_b_raw(const __half* raw_cache, int64_t raw_page_stride, int64_t idx_dim,
                                                int vec, const int32_t* pt_row, int64_t page_tokens,
                                                int64_t cell_begin, int64_t max_nv, int64_t base, int lane,
                                                int warp, uint2 (&raw)[KDim / 16]) {
    constexpr int kKtiles = KDim / 16;
    const int g = lane >> 2;
    const int tig = lane & 3;
    int64_t local = base + warp * 8 + g;
    if (local > max_nv - 1)
        local = max_nv - 1;
    const int64_t b_abs = cell_begin + local;
    const int64_t pp = int64_t(pt_row[b_abs / page_tokens]);
    const __half* kp = raw_cache + pp * raw_page_stride + (b_abs % page_tokens) * idx_dim;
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

// Converts raw per-lane key words into the B-fragment layout (vector path redistributes the contiguous half2
// pairs with four warp shuffles per K-tile; the scalar path already produced its fragment order).
template <int KDim>
__device__ __forceinline__ void dsa_convert_raw_b(const uint2 (&raw)[KDim / 16], int vec, int lane,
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

// Runs the f16 hi+lo MMA tiles over preloaded key B-fragments, fuses ReLU + per-head weights, and reduces the four
// head slots with two XOR shuffles into s_scores[4][64].
template <int KDim>
__device__ __forceinline__ void dsa_mma_b_direct(const mma::tile<16, 8, __half2> (&qh)[KDim / 16],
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
    float v0 = fmaxf(c0, 0.0f) * w_lo;
    float v1 = fmaxf(c1, 0.0f) * w_lo;
    float v2 = fmaxf(c2, 0.0f) * w_hi;
    float v3 = fmaxf(c3, 0.0f) * w_hi;
#pragma unroll
    for (int mask = 4; mask <= 8; mask <<= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, mask);
        v1 += __shfl_xor_sync(0xffffffffu, v1, mask);
        v2 += __shfl_xor_sync(0xffffffffu, v2, mask);
        v3 += __shfl_xor_sync(0xffffffffu, v3, mask);
    }
    if ((g & 3) == 0) {
        const int c0i = warp * 8 + 2 * tig;
        const int t0 = g >> 2;
        const int t1 = t0 + 2;
        s_scores[t0 * kDsaTileCells + c0i] = dsa_canon_zero(v0 * scale);
        s_scores[t0 * kDsaTileCells + c0i + 1] = dsa_canon_zero(v1 * scale);
        s_scores[t1 * kDsaTileCells + c0i] = dsa_canon_zero(v2 * scale);
        s_scores[t1 * kDsaTileCells + c0i + 1] = dsa_canon_zero(v3 * scale);
    }
}

template <int KDim>
__device__ __forceinline__ void dsa_compute_tile_direct(
    const __half* raw_cache, int64_t raw_page_stride, int64_t idx_dim, int vec, const int32_t* pt_row,
    int64_t page_tokens, int64_t cell_begin, int64_t max_nv, int64_t base, int lane, int warp, float w_lo,
    float w_hi, float scale, const mma::tile<16, 8, __half2> (&qh)[KDim / 16],
    const mma::tile<16, 8, __half2> (&ql)[KDim / 16], float* s_scores) {
    uint2 raw[KDim / 16];
    mma::tile<8, 8, __half2> bk[KDim / 16];
    dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, cell_begin, max_nv, base,
                         lane, warp, raw);
    dsa_convert_raw_b<KDim>(raw, vec, lane, bk);
    dsa_mma_b_direct<KDim>(qh, ql, bk, lane, warp, w_lo, w_hi, scale, s_scores);
}

__device__ __forceinline__ uint64_t dsa_make_key_u32(uint32_t skey, uint32_t cell, int cell_bits,
                                                    uint64_t cell_mask) {
    return (uint64_t(skey) << cell_bits) | ((~uint64_t(cell)) & cell_mask);
}

[[maybe_unused]] __device__ __forceinline__ uint64_t dsa_make_key(float score, uint32_t cell, int cell_bits, uint64_t cell_mask) {
    return dsa_make_key_u32(float_to_monotone(score), cell, cell_bits, cell_mask);
}

__device__ __forceinline__ uint32_t dsa_key_cell(uint64_t key, uint64_t cell_mask) {
    return uint32_t((~key) & cell_mask);
}

__device__ __forceinline__ uint32_t dsa_key_score(uint64_t key, int cell_bits) {
    return uint32_t(key >> cell_bits);
}

// Descending-bin histogram scan wrapper using DsaSelectState's shared scan scratch.
__device__ void dsa_hist_win_desc(const uint32_t* hist, int nbins, uint32_t k_rem, DsaSelectState& st) {
    dsa_hist_win_desc_sc(hist, nbins, k_rem, st.scan);
}

// Exact K-th largest threshold over `count` unique packed keys and in-place contraction to K.
// Runs radix passes over [float_to_monotone(score) | ~cell] (32 + cell_bits bits), scanning only the varying bits;
// `hist` is caller-provided scratch of at least 1 << hist_bits uint32_t entries.
__device__ void dsa_compact_token(uint64_t* cand, int count, int K, int cell_bits, uint32_t* hist, int hist_bits,
                                   DsaSelectState& st) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int total_bits = 32 + cell_bits;
    const int n_pass = (total_bits + hist_bits - 1) / hist_bits;

    uint64_t prefix = 0ull;
    uint64_t keep = 0ull;
    uint32_t k_rem = uint32_t(K);

    for (int pass = 0; pass < n_pass; ++pass) {
        const int remaining = total_bits - pass * hist_bits;
        const int width = remaining >= hist_bits ? hist_bits : remaining;
        const int shift = remaining - width;
        const uint32_t digit_mask = (uint32_t(1) << width) - 1u;
        const int nbins = 1 << width;
        for (int i = tid; i < nbins; i += kDsaSelectThreads)
            hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < count; i += kDsaSelectThreads) {
            const uint64_t v = cand[i];
            if ((v & keep) == prefix)
                atomicAdd(&hist[uint32_t((v >> shift) & digit_mask)], 1u);
        }
        __syncthreads();
        dsa_hist_win_desc(hist, nbins, k_rem, st);
        prefix |= (uint64_t(st.scan.win_bin) << shift);
        keep |= (uint64_t(digit_mask) << shift);
        k_rem -= st.scan.win_above;
        __syncthreads();
    }
    const uint64_t thr = prefix;

    // In-place contraction to the K candidates >= threshold (output index <= input index, tiles are safe).
    uint32_t write_base = 0u;
    for (int tile = 0; tile < count; tile += kDsaSelectThreads) {
        const int i = tile + tid;
        const uint64_t v = i < count ? cand[i] : 0ull;
        const bool kp = i < count && v >= thr;
        const uint32_t w_inc = warp_inclusive_scan_u32(kp ? 1u : 0u);
        if (lane == WARP_SIZE - 1)
            st.scan.wsum[warp] = w_inc;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < kDsaScoreWarps; ++w) {
                st.scan.woff[w] = run;
                run += st.scan.wsum[w];
            }
            st.tile_total = run;
        }
        __syncthreads();
        if (kp) {
            const uint32_t rank = write_base + st.scan.woff[warp] + (w_inc - 1u);
            cand[rank] = v;
        }
        write_base += st.tile_total;
        __syncthreads();
    }
}

// Emits per-token selections from the candidate buffers (deterministic ascending cell order).
// Selected keys are split by the collection pass into `above` superior keys at a[0..above) and `group` keys at
// group_ptr[0..rem); only the top `rem` of the group need selection. Cells sort through a shared bitset when the
// context fits (O(K + ctx/32) for the model), else the block-parallel radix sort fallback.
__device__ void dsa_output_sorted_cells(uint64_t* a, int above, uint64_t* group_ptr, int rem, int count,
                                        int64_t max_cells, int cell_bits, uint64_t cell_mask, int32_t* out_row,
                                        int64_t top_k, uint32_t* big_hist, DsaSelectState& st) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const auto key_at = [&](int i) -> uint64_t {
        return i < above ? a[i] : group_ptr[i - above];
    };
    if (max_cells <= 65536) {
        uint32_t* bits = big_hist;
        const int words = int((max_cells + 31) / 32);
        for (int i = tid; i < words; i += kDsaSelectThreads)
            bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < count; i += kDsaSelectThreads) {
            const uint32_t cell = dsa_key_cell(key_at(i), cell_mask);
            atomicOr(&bits[cell >> 5], 1u << (cell & 31));
        }
        __syncthreads();
        dsa_bitset_emit(bits, words, out_row, top_k, count, st.scan);
    } else {
        uint32_t* src = big_hist;
        uint32_t* dst = big_hist + count;
        for (int i = tid; i < count; i += kDsaSelectThreads)
            src[i] = dsa_key_cell(key_at(i), cell_mask);
        __syncthreads();
        uint32_t* sorted = dsa_radix_sort_cells<uint32_t>(src, dst, count, cell_bits, st.hist, st.scan);
        for (int64_t j = tid; j < top_k; j += kDsaSelectThreads)
            out_row[j] = j < count ? int32_t(sorted[j]) : -1;
    }
}

[[maybe_unused]] __device__ void dsa_finalize_select(DsaSelectState& st, uint64_t* cand, int64_t cap, int64_t top_k,
                                    int64_t max_cells, int64_t n_tokens, int64_t t0, int32_t* sel_pos_out,
                                    float* sel_scores_out, int32_t* sel_count_out, int cell_bits, uint64_t cell_mask,
                                    uint32_t* big_hist) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    for (int ts = 0; ts < kDsaTokensPerCta; ++ts) {
        const int64_t t = t0 + ts;
        if (t >= n_tokens)
            continue;
        int32_t* out_row = sel_pos_out + t * top_k;
        float* out_scores = sel_scores_out != nullptr ? sel_scores_out + t * top_k : nullptr;
        const int mode = int(st.mode[ts]);
        if (mode == 0) {
            for (int64_t j = tid; j < top_k; j += kDsaSelectThreads)
                out_row[j] = -1;
            if (tid == 0)
                sel_count_out[t] = 0;
        } else if (mode == 1) {
            const int64_t nv = st.nv[ts];
            for (int64_t j = tid; j < top_k; j += kDsaSelectThreads)
                out_row[j] = j < nv ? int32_t(j) : -1;
            if (tid == 0)
                sel_count_out[t] = int32_t(nv);
        } else {
            uint64_t* a = cand + int64_t(ts) * cap;
            const int above = int(st.sel_above[ts]);
            const int group = int(st.sel_group[ts]);
            const int rem = int(st.sel_rem[ts]);
            uint64_t* group_ptr = a + (cap - int64_t(group));
            if (group > rem)
                dsa_compact_token(group_ptr, group, rem, cell_bits, st.hist, 8, st);
            const int count = above + rem;
            if (out_scores == nullptr) {
                dsa_output_sorted_cells(a, above, group_ptr, rem, count, max_cells, cell_bits, cell_mask, out_row,
                                        top_k, big_hist, st);
                if (tid == 0)
                    sel_count_out[t] = count;
            } else {
                uint64_t* src64 = reinterpret_cast<uint64_t*>(big_hist);
                for (int i = tid; i < count; i += kDsaSelectThreads) {
                    const uint64_t key = i < above ? a[i] : group_ptr[i - above];
                    const uint32_t cell = dsa_key_cell(key, cell_mask);
                    const uint32_t skey = dsa_key_score(key, cell_bits);
                    src64[i] = (uint64_t(cell) << 32) | uint64_t(skey);
                }
                __syncthreads();
                uint64_t* sorted = dsa_radix_sort_cells<uint64_t>(src64, a, count, cell_bits, st.hist, st.scan);
                for (int64_t j = tid; j < top_k; j += kDsaSelectThreads) {
                    if (j < count) {
                        const uint64_t v = sorted[j];
                        out_row[j] = int32_t(v >> 32);
                        out_scores[j] = dsa_key_to_score(uint32_t(v));
                    } else {
                        out_row[j] = -1;
                    }
                }
                if (tid == 0)
                    sel_count_out[t] = count;
            }
        }
        __syncthreads();
    }
}

// Standalone tensor-core score kernel: one CTA handles 4 token slots, writing complete visible score rows.
template <int KDim>
__global__ void __launch_bounds__(kDsaSelectThreads, 1) k_dsa_indexer_score_tc(
    const float* __restrict__ idx_q, const float* __restrict__ weights, const __half* __restrict__ raw_cache,
    int64_t raw_page_stride, const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ page_table, int64_t page_table_stride, float* __restrict__ scores_out,
    int64_t n_tokens, int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
    float weights_scale, int vec) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)idx_q, (void)weights, (void)raw_cache, (void)raw_page_stride, (void)cells, (void)seq_ids, (void)page_table,
        (void)page_table_stride, (void)scores_out, (void)n_tokens, (void)max_cells, (void)page_tokens,
        (void)n_idx_heads, (void)idx_dim, (void)weights_scale, (void)vec;
    NO_DEVICE_CODE;
#else
    constexpr int kKtiles = KDim / 16;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int64_t t0 = int64_t(blockIdx.x) * kDsaTokensPerCta;

    extern __shared__ __align__(16) std::byte dyn[];
    float* s_scores = reinterpret_cast<float*>(dyn);

    __shared__ int32_t s_cell[4];
    __shared__ int32_t s_nv[4];
    __shared__ int32_t s_seq[4];

    if (tid < 4) {
        const int64_t t = t0 + tid;
        const int32_t cell = t < n_tokens ? __ldg(&cells[t]) : -1;
        s_cell[tid] = cell;
        s_nv[tid] = cell >= 0 ? int32_t(min_i64(int64_t(cell) + 1, max_cells)) : 0;
        s_seq[tid] = t < n_tokens && seq_ids != nullptr ? __ldg(&seq_ids[t]) : 0;
    }
    __syncthreads();

    int active_mask = 0;
    int64_t max_nv = 0;
    bool uniform = true;
    int seq0 = -1;
    for (int ts = 0; ts < 4; ++ts) {
        if (s_nv[ts] > 0) {
            active_mask |= 1 << ts;
            max_nv = max_nv > s_nv[ts] ? max_nv : s_nv[ts];
            if (seq0 < 0)
                seq0 = s_seq[ts];
            else if (seq0 != s_seq[ts])
                uniform = false;
        }
    }
    if (active_mask == 0)
        return;

    mma::tile<16, 8, __half2> qh[kKtiles];
    mma::tile<16, 8, __half2> ql[kKtiles];
    dsa_load_q_direct<KDim>(idx_q, t0, n_tokens, n_idx_heads, idx_dim, s_cell, lane, qh, ql);

    const int g = lane >> 2;
    const int head = g & 3;
    const int ts_lo = g >> 2;
    const int ts_hi = ts_lo + 2;
    const int64_t t_lo = t0 + ts_lo;
    const int64_t t_hi = t0 + ts_hi;
    float w_lo = 0.0f;
    float w_hi = 0.0f;
    if (t_lo < n_tokens && s_cell[ts_lo] >= 0 && head < n_idx_heads)
        w_lo = __ldg(&weights[t_lo * n_idx_heads + head]);
    if (t_hi < n_tokens && s_cell[ts_hi] >= 0 && head < n_idx_heads)
        w_hi = __ldg(&weights[t_hi * n_idx_heads + head]);

    const int n_segments = uniform ? 1 : 4;
    for (int si = 0; si < n_segments; ++si) {
        int mask = active_mask;
        int64_t smax = max_nv;
        const int32_t* pt_row = page_table + int64_t(seq0) * page_table_stride;
        if (!uniform) {
            const int ts = si;
            if (s_nv[ts] <= 0)
                continue;
            mask = 1 << ts;
            smax = s_nv[ts];
            pt_row = page_table + int64_t(s_seq[ts]) * page_table_stride;
        }
        for (int64_t base = 0; base < smax; base += kDsaTileCells) {
            dsa_compute_tile_direct<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, 0, smax,
                                          base, lane, warp, w_lo, w_hi, weights_scale, qh, ql, s_scores);
            __syncthreads();
            const int ts = tid >> 6;
            const int c = tid & 63;
            const int64_t local = base + c;
            if ((mask & (1 << ts)) != 0 && local < s_nv[ts]) {
                const int64_t t = t0 + ts;
                scores_out[t * max_cells + local] = s_scores[ts * kDsaTileCells + c];
            }
            __syncthreads();
        }
    }
#endif
}

// Fused tensor-core scoring + streaming exact top-k selection kernel.
// Two-stage streaming: radix histogram passes over packed keys find the exact K-th prefix using repeated scoring
// passes (one pass for typical score spreads, more only when a winning bin exceeds the candidate capacity), then a
// final scoring pass collects the selected prefix group into shared memory; one contraction + radix cell sort
// emits the ascending top-k cells. No [T, ctx] score matrix is materialized in global workspace.
template <int KDim>
__global__ void __launch_bounds__(kDsaSelectThreads, 1) k_dsa_indexer_select_tc(
    const float* __restrict__ idx_q, const float* __restrict__ weights, const __half* __restrict__ raw_cache,
    int64_t raw_page_stride, const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ page_table, int64_t page_table_stride, int32_t* __restrict__ sel_pos_out,
    float* __restrict__ sel_scores_out, int32_t* __restrict__ sel_count_out, int64_t n_tokens, int64_t max_cells,
    int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k_i, int64_t range_begin,
    int64_t range_end, int split_rank, int split_size, int64_t cap_i, float weights_scale, int full_range_no_scores,
    int vec) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)idx_q, (void)weights, (void)raw_cache, (void)raw_page_stride, (void)cells, (void)seq_ids, (void)page_table,
        (void)page_table_stride, (void)sel_pos_out, (void)sel_scores_out, (void)sel_count_out, (void)n_tokens,
        (void)max_cells, (void)page_tokens, (void)n_idx_heads, (void)idx_dim, (void)top_k_i, (void)range_begin,
        (void)range_end, (void)split_rank, (void)split_size, (void)cap_i, (void)weights_scale,
        (void)full_range_no_scores, (void)vec;
    NO_DEVICE_CODE;
#else
    constexpr int kKtiles = KDim / 16;
    const int K = int(top_k_i);
    const int64_t cap = cap_i;
    int cell_bits = 8;
    const uint64_t cell_bound = max_cells > 0 ? uint64_t(max_cells) : 1ull;
    while (cell_bits < 32 && (uint64_t(1) << cell_bits) < cell_bound)
        cell_bits += 8;
    const uint64_t cell_mask = cell_bits >= 32 ? 0xFFFFFFFFull : ((uint64_t(1) << cell_bits) - 1ull);
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int64_t t0 = int64_t(blockIdx.x) * kDsaTokensPerCta;

    const size_t hist_bytes = size_t(kDsaTokensPerCta) * kDsaHistBins * sizeof(uint32_t);
    const size_t cand_bytes = size_t(kDsaTokensPerCta) * cap * sizeof(uint64_t);
    const size_t union_bytes = hist_bytes > cand_bytes ? hist_bytes : cand_bytes;
    extern __shared__ __align__(16) std::byte dyn[];
    uint32_t* hist_all = reinterpret_cast<uint32_t*>(dyn);
    uint64_t* cand = reinterpret_cast<uint64_t*>(dyn);
    float* s_scores = reinterpret_cast<float*>(dyn + union_bytes);
    uint32_t* big_hist = reinterpret_cast<uint32_t*>(s_scores + kDsaTokensPerCta * kDsaTileCells);

    __shared__ DsaSelectState st;
    if (tid < 4) {
        const int64_t t = t0 + tid;
        const int32_t cell = t < n_tokens ? __ldg(&cells[t]) : -1;
        const int32_t seq = t < n_tokens && seq_ids != nullptr ? __ldg(&seq_ids[t]) : 0;
        st.cell[tid] = cell;
        st.seq[tid] = seq;
        int64_t eff_begin = 0;
        int64_t loc_nv = 0;
        dsa_effective_range(cell, max_cells, range_begin, range_end, split_rank, split_size, eff_begin, loc_nv);
        st.eff_begin[tid] = int32_t(eff_begin);
        st.nv[tid] = int32_t(loc_nv);
        uint8_t mode = 0;
        if (loc_nv > 0) {
            if (full_range_no_scores != 0 && loc_nv <= top_k_i)
                mode = 1;
            else
                mode = 2;
        }
        st.mode[tid] = mode;
        st.count[tid] = 0u;
        st.sel_prefix[tid] = 0ull;
        st.sel_keep[tid] = 0ull;
        st.sel_rem[tid] = mode == 2 ? uint32_t(loc_nv <= top_k_i ? loc_nv : top_k_i) : 0u;
        st.sel_above[tid] = 0u;
        st.sel_group[tid] = mode == 2 ? uint32_t(loc_nv <= top_k_i ? loc_nv : 0u) : 0u;
        st.cnt_above[tid] = 0u;
        st.sel_done[tid] = mode == 2 && loc_nv <= top_k_i ? uint8_t(1) : uint8_t(0);
    }
    __syncthreads();

    int slow_mask = 0;
    int64_t max_nv = 0;
    bool uniform = true;
    int seq0 = -1;
    int64_t begin0 = -1;
    for (int ts = 0; ts < 4; ++ts) {
        if (st.mode[ts] == 2) {
            slow_mask |= 1 << ts;
            max_nv = max_nv > st.nv[ts] ? max_nv : st.nv[ts];
            if (seq0 < 0) {
                seq0 = st.seq[ts];
                begin0 = st.eff_begin[ts];
            } else if (seq0 != st.seq[ts] || begin0 != st.eff_begin[ts]) {
                uniform = false;
            }
        }
    }
    if (slow_mask != 0) {
        mma::tile<16, 8, __half2> qh[kKtiles];
        mma::tile<16, 8, __half2> ql[kKtiles];
        dsa_load_q_direct<KDim>(idx_q, t0, n_tokens, n_idx_heads, idx_dim, st.cell, lane, qh, ql);
        const int g = lane >> 2;
        const int head = g & 3;
        const int ts_lo = g >> 2;
        const int ts_hi = ts_lo + 2;
        const int64_t t_lo = t0 + ts_lo;
        const int64_t t_hi = t0 + ts_hi;
        float w_lo = 0.0f;
        float w_hi = 0.0f;
        if (t_lo < n_tokens && st.cell[ts_lo] >= 0 && head < n_idx_heads)
            w_lo = __ldg(&weights[t_lo * n_idx_heads + head]);
        if (t_hi < n_tokens && st.cell[ts_hi] >= 0 && head < n_idx_heads)
            w_hi = __ldg(&weights[t_hi * n_idx_heads + head]);

        const int total_bits = 32 + cell_bits;
        int bits_done = 0;
        while (bits_done < total_bits) {
            bool any = false;
            for (int ts = 0; ts < 4; ++ts)
                if (st.mode[ts] == 2 && st.sel_done[ts] == 0)
                    any = true;
            if (!any)
                break;
            for (int ts = 0; ts < 4; ++ts) {
                if (st.mode[ts] != 2 || st.sel_done[ts] != 0)
                    continue;
                uint32_t* ht = hist_all + ts * kDsaHistBins;
                for (int b = tid; b < kDsaHistBins; b += kDsaSelectThreads)
                    ht[b] = 0u;
            }
            __syncthreads();
            const int remaining = total_bits - bits_done;
            const int width = remaining >= kDsaHistBits ? kDsaHistBits : remaining;
            const int shift = remaining - width;
            const uint32_t dmask = (uint32_t(1) << width) - 1u;
            const int nbins = 1 << width;

            const int n_segments = uniform ? 1 : 4;
            for (int si = 0; si < n_segments; ++si) {
                int mask = slow_mask;
                int64_t smax = max_nv;
                int64_t seg_begin = begin0;
                const int32_t* pt_row = page_table + int64_t(seq0) * page_table_stride;
                if (!uniform) {
                    const int ts = si;
                    if (st.mode[ts] != 2 || st.sel_done[ts] != 0)
                        continue;
                    mask = 1 << ts;
                    smax = st.nv[ts];
                    seg_begin = st.eff_begin[ts];
                    pt_row = page_table + int64_t(st.seq[ts]) * page_table_stride;
                }
                uint2 raw_tile[kKtiles];
                mma::tile<8, 8, __half2> bk_cur[kKtiles];
                dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, seg_begin, smax,
                                     0, lane, warp, raw_tile);
                dsa_convert_raw_b<KDim>(raw_tile, vec, lane, bk_cur);
                for (int64_t base = 0; base < smax; base += kDsaTileCells) {
                    const bool has_next = base + kDsaTileCells < smax;
                    if (has_next)
                        dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, seg_begin,
                                             smax, base + kDsaTileCells, lane, warp, raw_tile);
                    dsa_mma_b_direct<KDim>(qh, ql, bk_cur, lane, warp, w_lo, w_hi, weights_scale, s_scores);
                    __syncthreads();
                    const int tslot = tid >> 6;
                    const int c = tid & 63;
                    const int64_t local = base + c;
                    if ((mask & (1 << tslot)) != 0 && st.mode[tslot] == 2 && st.sel_done[tslot] == 0 &&
                        local < st.nv[tslot]) {
                        const float sc = s_scores[tslot * kDsaTileCells + c];
                        const uint64_t key =
                            dsa_make_key(sc, uint32_t(st.eff_begin[tslot] + local), cell_bits, cell_mask);
                        if ((key & st.sel_keep[tslot]) == st.sel_prefix[tslot]) {
                            const uint32_t digit = uint32_t((key >> shift) & dmask);
                            atomicAdd(&hist_all[tslot * kDsaHistBins + digit], 1u);
                        }
                    }
                    __syncthreads();
                    if (has_next)
                        dsa_convert_raw_b<KDim>(raw_tile, vec, lane, bk_cur);
                }
            }
            for (int ts = 0; ts < 4; ++ts) {
                if (st.mode[ts] != 2 || st.sel_done[ts] != 0)
                    continue;
                const uint32_t* ht = hist_all + ts * kDsaHistBins;
                const uint32_t rem = st.sel_rem[ts];
                dsa_hist_win_desc(ht, nbins, rem, st);
                if (tid == 0) {
                    const uint64_t win = st.scan.win_bin;
                    const uint32_t above = st.scan.win_above;
                    const uint32_t group = ht[win];
                    const uint64_t pref = st.sel_prefix[ts] | (win << shift);
                    const uint64_t keep = st.sel_keep[ts] | (uint64_t(dmask) << shift);
                    const uint32_t new_rem = rem - above;
                    const uint32_t qualify = uint32_t(K) - new_rem + group;
                    st.sel_prefix[ts] = pref;
                    st.sel_keep[ts] = keep;
                    st.sel_rem[ts] = new_rem;
                    st.sel_above[ts] = uint32_t(K) - new_rem;
                    st.sel_group[ts] = group;
                    if (qualify <= uint32_t(cap))
                        st.sel_done[ts] = 1;
                }
                __syncthreads();
            }
            bits_done += width;
            if (bits_done >= total_bits) {
                if (tid == 0) {
                    for (int ts = 0; ts < 4; ++ts)
                        if (st.mode[ts] == 2)
                            st.sel_done[ts] = 1;
                }
                __syncthreads();
                break;
            }
        }

        // Final collection pass: all selected-prefix candidates fit in cap slots per token.
        const int n_segments = uniform ? 1 : 4;
        for (int si = 0; si < n_segments; ++si) {
            int mask = slow_mask;
            int64_t smax = max_nv;
            int64_t seg_begin = begin0;
            const int32_t* pt_row = page_table + int64_t(seq0) * page_table_stride;
            if (!uniform) {
                const int ts = si;
                if (st.mode[ts] != 2)
                    continue;
                mask = 1 << ts;
                smax = st.nv[ts];
                seg_begin = st.eff_begin[ts];
                pt_row = page_table + int64_t(st.seq[ts]) * page_table_stride;
            }
            uint2 raw_tile[kKtiles];
            mma::tile<8, 8, __half2> bk_cur[kKtiles];
            dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, seg_begin, smax, 0,
                                 lane, warp, raw_tile);
            dsa_convert_raw_b<KDim>(raw_tile, vec, lane, bk_cur);
            for (int64_t base = 0; base < smax; base += kDsaTileCells) {
                const bool has_next = base + kDsaTileCells < smax;
                if (has_next)
                    dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, seg_begin,
                                         smax, base + kDsaTileCells, lane, warp, raw_tile);
                dsa_mma_b_direct<KDim>(qh, ql, bk_cur, lane, warp, w_lo, w_hi, weights_scale, s_scores);
                __syncthreads();
                const int tslot = tid >> 6;
                const int c = tid & 63;
                const int64_t local = base + c;
                if ((mask & (1 << tslot)) != 0 && st.mode[tslot] == 2 && local < st.nv[tslot]) {
                    const float sc = s_scores[tslot * kDsaTileCells + c];
                    const uint64_t key =
                        dsa_make_key(sc, uint32_t(st.eff_begin[tslot] + local), cell_bits, cell_mask);
                    const uint64_t masked = key & st.sel_keep[tslot];
                    if (masked > st.sel_prefix[tslot]) {
                        const uint32_t pos = atomicAdd(&st.cnt_above[tslot], 1u);
                        cand[int64_t(tslot) * cap + int64_t(pos)] = key;
                    } else if (masked == st.sel_prefix[tslot]) {
                        const uint32_t pos = atomicAdd(&st.count[tslot], 1u);
                        const int64_t base = cap - int64_t(st.sel_group[tslot]);
                        cand[int64_t(tslot) * cap + base + int64_t(pos)] = key;
                    }
                }
                __syncthreads();
                if (has_next)
                    dsa_convert_raw_b<KDim>(raw_tile, vec, lane, bk_cur);
            }
        }
    }
    dsa_finalize_select(st, cand, cap, top_k_i, max_cells, n_tokens, t0, sel_pos_out, sel_scores_out,
                        sel_count_out, cell_bits, cell_mask, big_hist);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Multi-CTA split-KV path (1 <= n_tokens <= kDsaSplitMaxTokens): fans scoring, 12-bit histogramming, and exact
// top-k filtering across all SMs with dynamic device-side chunking (CUDA-graph safe across any context bucket).
// Exact score ties spanning > cap candidates are resolved across all SMs in ascending CTA/cell order without a
// 65k bitset cliff.

struct DsaSplitState {
    int64_t eff_begin;
    int64_t loc_nv;
    uint32_t mode;     // 0 empty, 1 loc_nv <= top_k (done), 2 1-pass filter, 3 refine hist, 4 exact 32-bit tie
    uint32_t s_prefix; // monotone 32-bit score prefix (high bits aligned)
    uint32_t s_keep;   // mask of resolved score bits
    uint32_t above;    // count strictly above s_prefix across all passes so far
    uint32_t group;    // count matching (skey & s_keep) == s_prefix
    uint32_t rem;      // K - above
    uint32_t cnt_above;
    uint32_t cnt_group;
    uint32_t cta_eq[kDsaMaxSplits];
};

struct DsaSplitWorkspace {
    DsaSplitState* state;
    uint32_t* hist;
    uint64_t* cand;
    float* scores;
};

DsaSplitWorkspace dsa_split_layout(void* base) {
    auto* p = static_cast<std::byte*>(base);
    DsaSplitWorkspace w;
    w.state = reinterpret_cast<DsaSplitState*>(p);
    p += dsa_align_up(sizeof(DsaSplitState));
    w.hist = reinterpret_cast<uint32_t*>(p);
    p += dsa_align_up(size_t(kDsaHistBins) * sizeof(uint32_t));
    w.cand = reinterpret_cast<uint64_t*>(p);
    p += dsa_align_up(size_t(kDsaSplitMaxCap) * sizeof(uint64_t));
    w.scores = reinterpret_cast<float*>(p);
    return w;
}

__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_split_prep(DsaSplitState* __restrict__ state,
                                                                      uint32_t* __restrict__ ws_hist) {
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        state->eff_begin = 0;
        state->loc_nv = 0;
        state->mode = 0u;
        state->s_prefix = 0u;
        state->s_keep = 0u;
        state->above = 0u;
        state->group = 0u;
        state->rem = 0u;
        state->cnt_above = 0u;
        state->cnt_group = 0u;
    }
    for (int b = tid; b < kDsaHistBins; b += kDsaSelectThreads)
        ws_hist[b] = 0u;
}

template <int KDim>
__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_indexer_score_split_tc(
    const float* __restrict__ idx_q, const float* __restrict__ weights, const __half* __restrict__ raw_cache,
    int64_t raw_page_stride, const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ page_table, int64_t page_table_stride, float* __restrict__ scores_out,
    uint32_t* __restrict__ ws_hist, int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
    int64_t top_k_i, int64_t range_begin, int64_t range_end, int split_rank, int split_size, float weights_scale,
    int full_range_no_scores, int vec) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)idx_q, (void)weights, (void)raw_cache, (void)raw_page_stride, (void)cells, (void)seq_ids, (void)page_table,
        (void)page_table_stride, (void)scores_out, (void)ws_hist, (void)max_cells, (void)page_tokens,
        (void)n_idx_heads, (void)idx_dim, (void)top_k_i, (void)range_begin, (void)range_end, (void)split_rank,
        (void)split_size, (void)weights_scale, (void)full_range_no_scores, (void)vec;
    NO_DEVICE_CODE;
#else
    constexpr int kKtiles = KDim / 16;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;

    const int32_t cell = __ldg(&cells[0]);
    int64_t eff_begin = 0;
    int64_t loc_nv = 0;
    dsa_effective_range(cell, max_cells, range_begin, range_end, split_rank, split_size, eff_begin, loc_nv);
    if (loc_nv <= 0 || (full_range_no_scores != 0 && loc_nv <= top_k_i))
        return;

    int64_t s_begin = 0;
    int64_t s_end = 0;
    dsa_split_chunk(loc_nv, int64_t(blockIdx.x), int64_t(gridDim.x), s_begin, s_end);
    if (s_begin >= s_end)
        return;

    extern __shared__ __align__(16) std::byte dyn[];
    float* s_scores = reinterpret_cast<float*>(dyn);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(s_scores + kDsaTokensPerCta * kDsaTileCells);
    const bool do_hist = loc_nv > top_k_i;

    __shared__ int32_t s_cell[4];
    if (tid < 4)
        s_cell[tid] = tid == 0 ? cell : -1;
    if (do_hist) {
        for (int b = tid; b < kDsaHistBins; b += kDsaSelectThreads)
            s_hist[b] = 0u;
    }
    __syncthreads();

    mma::tile<16, 8, __half2> qh[kKtiles];
    mma::tile<16, 8, __half2> ql[kKtiles];
    dsa_load_q_direct<KDim>(idx_q, 0, 1, n_idx_heads, idx_dim, s_cell, lane, qh, ql);

    const int g = lane >> 2;
    const int head = g & 3;
    const int ts_lo = g >> 2;
    const float w_lo = (ts_lo == 0 && head < n_idx_heads) ? __ldg(&weights[head]) : 0.0f;
    const float w_hi = 0.0f;
    const int32_t seq = seq_ids != nullptr ? __ldg(&seq_ids[0]) : 0;
    const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;

    uint2 raw_tile[kKtiles];
    mma::tile<8, 8, __half2> bk_cur[kKtiles];
    dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, eff_begin, loc_nv, s_begin,
                         lane, warp, raw_tile);
    dsa_convert_raw_b<KDim>(raw_tile, vec, lane, bk_cur);
    for (int64_t base = s_begin; base < s_end; base += kDsaTileCells) {
        const bool has_next = base + kDsaTileCells < s_end;
        if (has_next)
            dsa_load_b_raw<KDim>(raw_cache, raw_page_stride, idx_dim, vec, pt_row, page_tokens, eff_begin, loc_nv,
                                 base + kDsaTileCells, lane, warp, raw_tile);
        dsa_mma_b_direct<KDim>(qh, ql, bk_cur, lane, warp, w_lo, w_hi, weights_scale, s_scores);
        __syncthreads();
        if (tid < kDsaTileCells && base + tid < s_end) {
            const float sc = s_scores[tid];
            scores_out[base + tid] = sc;
            if (do_hist) {
                const uint32_t bin = float_to_monotone(sc) >> (32 - kDsaHistBits);
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();
        if (has_next)
            dsa_convert_raw_b<KDim>(raw_tile, vec, lane, bk_cur);
    }
    if (do_hist) {
        for (int b = tid; b < kDsaHistBins; b += kDsaSelectThreads) {
            const uint32_t c = s_hist[b];
            if (c != 0u)
                atomicAdd(&ws_hist[b], c);
        }
    }
#endif
}

template <int Pass>
__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_split_find_bin(
    const float* __restrict__ scores, const int32_t* __restrict__ cells, DsaSplitState* __restrict__ state,
    uint32_t* __restrict__ ws_hist, int32_t* __restrict__ sel_pos_out, float* __restrict__ sel_scores_out,
    int32_t* __restrict__ sel_count_out, int64_t max_cells, int64_t top_k_i, int64_t range_begin,
    int64_t range_end, int split_rank, int split_size, int64_t cap_i, int full_range_no_scores) {
    constexpr int kWidth = Pass < 2 ? kDsaHistBits : (32 - 2 * kDsaHistBits);
    constexpr int kShift = Pass == 0 ? (32 - kDsaHistBits) : (Pass == 1 ? (32 - 2 * kDsaHistBits) : 0);
    constexpr int kBins = 1 << kWidth;
    constexpr uint32_t kMask = (uint32_t(1) << kWidth) - 1u;
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x);

    __shared__ DsaScanScratch scan;
    __shared__ int64_t s_eff_begin;
    __shared__ int64_t s_loc_nv;
    uint32_t cur_prefix = 0u;
    uint32_t cur_keep = 0u;
    uint32_t prev_above = 0u;
    uint32_t prev_rem = uint32_t(top_k_i);

    if constexpr (Pass == 0) {
        if (tid == 0) {
            const int32_t cell = __ldg(&cells[0]);
            int64_t eff_begin = 0;
            int64_t loc_nv = 0;
            dsa_effective_range(cell, max_cells, range_begin, range_end, split_rank, split_size, eff_begin, loc_nv);
            s_eff_begin = eff_begin;
            s_loc_nv = loc_nv;
            state->eff_begin = eff_begin;
            state->loc_nv = loc_nv;
            if (loc_nv <= 0)
                state->mode = 0u;
            else if (loc_nv <= top_k_i)
                state->mode = 1u;
        }
        __syncthreads();
        const int64_t loc_nv = s_loc_nv;
        if (loc_nv <= 0) {
            for (int64_t j = tid; j < top_k_i; j += kDsaSelectThreads)
                sel_pos_out[j] = -1;
            if (tid == 0)
                sel_count_out[0] = 0;
            return;
        }
        if (loc_nv <= top_k_i) {
            const int64_t base_cell = full_range_no_scores != 0 ? 0 : s_eff_begin;
            for (int64_t j = tid; j < top_k_i; j += kDsaSelectThreads) {
                if (j < loc_nv) {
                    sel_pos_out[j] = int32_t(base_cell + j);
                    if (sel_scores_out != nullptr)
                        sel_scores_out[j] = __ldg(&scores[j]);
                } else {
                    sel_pos_out[j] = -1;
                }
            }
            if (tid == 0)
                sel_count_out[0] = int32_t(loc_nv);
            return;
        }
    } else {
        if (state->mode != 3u)
            return;
        cur_prefix = state->s_prefix;
        cur_keep = state->s_keep;
        prev_above = state->above;
        prev_rem = state->rem;
    }

    dsa_hist_win_desc_sc(ws_hist, kBins, prev_rem, scan);
    const uint32_t win = scan.win_bin;
    const uint32_t above_bin = scan.win_above;
    const uint32_t group = ws_hist[win];
    __syncthreads();
    __shared__ uint32_t s_mode;
    if (tid == 0) {
        const uint32_t new_prefix = cur_prefix | (win << kShift);
        const uint32_t new_keep = cur_keep | (kMask << kShift);
        const uint32_t new_above = prev_above + above_bin;
        const uint32_t new_rem = prev_rem - above_bin;
        uint32_t next_mode = 3u;
        if (new_above + group <= uint32_t(cap_i))
            next_mode = 2u;
        else if constexpr (Pass == 2)
            next_mode = 4u;
        state->s_prefix = new_prefix;
        state->s_keep = new_keep;
        state->above = new_above;
        state->group = group;
        state->rem = new_rem;
        state->mode = next_mode;
        s_mode = next_mode;
    }
    __syncthreads();
    if constexpr (Pass < 2) {
        if (s_mode == 3u) {
            constexpr int kNextBins = Pass == 0 ? (1 << kDsaHistBits) : (1 << (32 - 2 * kDsaHistBits));
            for (int b = tid; b < kNextBins; b += kDsaSelectThreads)
                ws_hist[b] = 0u;
        }
    }
}

template <int Width>
__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_split_hist_pass(
    const float* __restrict__ scores, const DsaSplitState* __restrict__ state, uint32_t* __restrict__ ws_hist,
    int shift) {
    if (state->mode != 3u)
        return;
    constexpr int kBins = 1 << Width;
    constexpr uint32_t kMask = (uint32_t(1) << Width) - 1u;
    const int64_t loc_nv = state->loc_nv;
    int64_t s_begin = 0;
    int64_t s_end = 0;
    dsa_split_chunk(loc_nv, int64_t(blockIdx.x), int64_t(gridDim.x), s_begin, s_end);
    if (s_begin >= s_end)
        return;
    extern __shared__ __align__(16) std::byte dyn[];
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(dyn);
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x);
    for (int b = tid; b < kBins; b += kDsaSelectThreads)
        s_hist[b] = 0u;
    __syncthreads();
    const uint32_t cur_prefix = state->s_prefix;
    const uint32_t cur_keep = state->s_keep;
    for (int64_t i = s_begin + tid; i < s_end; i += kDsaSelectThreads) {
        const uint32_t skey = float_to_monotone(__ldg(&scores[i]));
        if ((skey & cur_keep) == cur_prefix)
            atomicAdd(&s_hist[(skey >> shift) & kMask], 1u);
    }
    __syncthreads();
    for (int b = tid; b < kBins; b += kDsaSelectThreads) {
        const uint32_t c = s_hist[b];
        if (c != 0u)
            atomicAdd(&ws_hist[b], c);
    }
}

__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_split_filter(
    const float* __restrict__ scores, DsaSplitState* __restrict__ state, uint64_t* __restrict__ ws_cand,
    int64_t max_cells, int64_t cap_i) {
    const uint32_t mode = state->mode;
    if (mode != 2u && mode != 4u)
        return;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int64_t loc_nv = state->loc_nv;
    int64_t s_begin = 0;
    int64_t s_end = 0;
    dsa_split_chunk(loc_nv, int64_t(blockIdx.x), int64_t(gridDim.x), s_begin, s_end);
    if (s_begin >= s_end) {
        if (mode == 4u && tid == 0)
            state->cta_eq[blockIdx.x] = 0u;
        return;
    }

    int cell_bits = 8;
    const uint64_t cell_bound = max_cells > 0 ? uint64_t(max_cells) : 1ull;
    while (cell_bits < 32 && (uint64_t(1) << cell_bits) < cell_bound)
        cell_bits += 8;
    const uint64_t cell_mask = cell_bits >= 32 ? 0xFFFFFFFFull : ((uint64_t(1) << cell_bits) - 1ull);
    const int64_t eff_begin = state->eff_begin;
    const uint32_t prefix = state->s_prefix;
    const uint32_t keep = state->s_keep;
    const int64_t group_base = cap_i - int64_t(state->group);
    const uint32_t low_mask = lane == 0 ? 0u : ((1u << lane) - 1u);

    __shared__ uint32_t s_eq_warps[kDsaScoreWarps];
    uint32_t local_eq = 0u;

    for (int64_t base = s_begin; base < s_end; base += kDsaSelectThreads) {
        const int64_t local = base + tid;
        const bool valid = local < s_end;
        uint32_t skey = 0u;
        bool is_above = false;
        bool is_group = false;
        if (valid) {
            skey = float_to_monotone(__ldg(&scores[local]));
            const uint32_t masked = skey & keep;
            is_above = masked > prefix;
            is_group = masked == prefix;
        }
        const uint32_t m_above = __ballot_sync(0xffffffffu, is_above);
        if (m_above != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0)
                wbase = atomicAdd(&state->cnt_above, uint32_t(__popc(m_above)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (is_above) {
                const uint32_t pos = wbase + uint32_t(__popc(m_above & low_mask));
                ws_cand[pos] = dsa_make_key_u32(skey, uint32_t(eff_begin + local), cell_bits, cell_mask);
            }
        }
        const uint32_t m_group = __ballot_sync(0xffffffffu, is_group);
        if (m_group != 0u) {
            if (mode == 2u) {
                uint32_t wbase = 0u;
                if (lane == 0)
                    wbase = atomicAdd(&state->cnt_group, uint32_t(__popc(m_group)));
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (is_group) {
                    const uint32_t pos = wbase + uint32_t(__popc(m_group & low_mask));
                    ws_cand[group_base + pos] =
                        dsa_make_key_u32(skey, uint32_t(eff_begin + local), cell_bits, cell_mask);
                }
            } else if (lane == 0) {
                local_eq += uint32_t(__popc(m_group));
            }
        }
    }
    if (mode == 4u) {
        if (lane == 0)
            s_eq_warps[warp] = local_eq;
        __syncthreads();
        if (tid == 0) {
            uint32_t total_eq = 0u;
            for (int w = 0; w < kDsaScoreWarps; ++w)
                total_eq += s_eq_warps[w];
            state->cta_eq[blockIdx.x] = total_eq;
        }
    }
}

__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_split_tie_filter(
    const float* __restrict__ scores, const DsaSplitState* __restrict__ state, uint64_t* __restrict__ ws_cand,
    int64_t max_cells) {
    if (state->mode != 4u)
        return;
    const uint32_t my_eq = state->cta_eq[blockIdx.x];
    if (my_eq == 0u)
        return;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;

    __shared__ uint32_t s_eq_before;
    __shared__ uint32_t s_tile_total;
    __shared__ DsaScanScratch scan;
    if (warp == 0) {
        uint32_t sum = 0u;
        for (int j = lane; j < int(blockIdx.x); j += WARP_SIZE)
            sum += state->cta_eq[j];
        sum = uint32_t(warp_reduce_sum(int(sum)));
        if (lane == 0)
            s_eq_before = sum;
    }
    __syncthreads();
    const uint32_t eq_before = s_eq_before;
    const uint32_t rem = state->rem;
    if (eq_before >= rem)
        return;
    const uint32_t my_need = min(rem - eq_before, my_eq);
    const uint32_t above = state->above;
    const uint32_t win_skey = state->s_prefix;
    const int64_t eff_begin = state->eff_begin;
    const int64_t loc_nv = state->loc_nv;

    int cell_bits = 8;
    const uint64_t cell_bound = max_cells > 0 ? uint64_t(max_cells) : 1ull;
    while (cell_bits < 32 && (uint64_t(1) << cell_bits) < cell_bound)
        cell_bits += 8;
    const uint64_t cell_mask = cell_bits >= 32 ? 0xFFFFFFFFull : ((uint64_t(1) << cell_bits) - 1ull);

    int64_t s_begin = 0;
    int64_t s_end = 0;
    dsa_split_chunk(loc_nv, int64_t(blockIdx.x), int64_t(gridDim.x), s_begin, s_end);

    uint32_t written = 0u;
    for (int64_t base = s_begin; base < s_end && written < my_need; base += kDsaSelectThreads) {
        const int64_t local = base + tid;
        const bool match = local < s_end && float_to_monotone(__ldg(&scores[local])) == win_skey;
        const uint32_t w_inc = warp_inclusive_scan_u32(match ? 1u : 0u);
        if (lane == WARP_SIZE - 1)
            scan.wsum[warp] = w_inc;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < kDsaScoreWarps; ++w) {
                scan.woff[w] = run;
                run += scan.wsum[w];
            }
            s_tile_total = run;
        }
        __syncthreads();
        if (match) {
            const uint32_t rank = written + scan.woff[warp] + (w_inc - 1u);
            if (rank < my_need)
                ws_cand[above + eq_before + rank] =
                    dsa_make_key_u32(win_skey, uint32_t(eff_begin + local), cell_bits, cell_mask);
        }
        written += s_tile_total;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kDsaSelectThreads, 1) k_dsa_split_finalize(
    const float* __restrict__ scores, const DsaSplitState* __restrict__ state, const uint64_t* __restrict__ ws_cand,
    int32_t* __restrict__ sel_pos_out, float* __restrict__ sel_scores_out, int32_t* __restrict__ sel_count_out,
    int64_t max_cells, int64_t top_k_i, int64_t cap_i) {
    const uint32_t mode = state->mode;
    if (mode != 2u && mode != 4u)
        return;
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x);
    int cell_bits = 8;
    const uint64_t cell_bound = max_cells > 0 ? uint64_t(max_cells) : 1ull;
    while (cell_bits < 32 && (uint64_t(1) << cell_bits) < cell_bound)
        cell_bits += 8;
    const uint64_t cell_mask = cell_bits >= 32 ? 0xFFFFFFFFull : ((uint64_t(1) << cell_bits) - 1ull);

    extern __shared__ __align__(16) std::byte dyn[];
    const size_t cand_bytes = dsa_align_up(size_t(cap_i) * sizeof(uint64_t));
    uint64_t* cand = reinterpret_cast<uint64_t*>(dyn);
    uint32_t* big_hist = reinterpret_cast<uint32_t*>(dyn + cand_bytes);
    __shared__ DsaSelectState st;

    const int above = int(state->above);
    const int group = int(state->group);
    const int rem = int(state->rem);
    const int64_t eff_begin = state->eff_begin;
    const int count = above + rem;
    uint64_t* group_ptr = nullptr;

    if (mode == 2u) {
        const int64_t group_base = cap_i - int64_t(group);
        for (int i = tid; i < above; i += kDsaSelectThreads)
            cand[i] = __ldg(&ws_cand[i]);
        for (int i = tid; i < group; i += kDsaSelectThreads)
            cand[group_base + i] = __ldg(&ws_cand[group_base + i]);
        __syncthreads();
        group_ptr = cand + group_base;
        if (group > rem)
            dsa_compact_token(group_ptr, group, rem, cell_bits, st.hist, 8, st);
    } else {
        for (int i = tid; i < count; i += kDsaSelectThreads)
            cand[i] = __ldg(&ws_cand[i]);
        __syncthreads();
        group_ptr = cand + above;
    }

    if (sel_scores_out == nullptr || max_cells <= 65536) {
        dsa_output_sorted_cells(cand, above, group_ptr, rem, count, max_cells, cell_bits, cell_mask, sel_pos_out,
                                top_k_i, big_hist, st);
        if (sel_scores_out != nullptr) {
            __syncthreads();
            for (int64_t j = tid; j < top_k_i; j += kDsaSelectThreads)
                if (j < count)
                    sel_scores_out[j] = __ldg(&scores[int64_t(sel_pos_out[j]) - eff_begin]);
        }
        if (tid == 0)
            sel_count_out[0] = count;
    } else {
        uint64_t* src64 = reinterpret_cast<uint64_t*>(big_hist);
        for (int i = tid; i < count; i += kDsaSelectThreads) {
            const uint64_t key = i < above ? cand[i] : group_ptr[i - above];
            const uint32_t cell = dsa_key_cell(key, cell_mask);
            const uint32_t skey = dsa_key_score(key, cell_bits);
            src64[i] = (uint64_t(cell) << 32) | uint64_t(skey);
        }
        __syncthreads();
        uint64_t* sorted = dsa_radix_sort_cells<uint64_t>(src64, cand, count, cell_bits, st.hist, st.scan);
        for (int64_t j = tid; j < top_k_i; j += kDsaSelectThreads) {
            if (j < count) {
                const uint64_t v = sorted[j];
                sel_pos_out[j] = int32_t(v >> 32);
                sel_scores_out[j] = dsa_key_to_score(uint32_t(v));
            } else {
                sel_pos_out[j] = -1;
            }
        }
        if (tid == 0)
            sel_count_out[0] = count;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Launch helpers.

int dsa_kdim(int64_t idx_dim) {
    if (idx_dim <= 0 || idx_dim > 128)
        fatal("dsa indexer: unsupported idx_dim {} (supported 1..128)", idx_dim);
    if (idx_dim <= 16)
        return 16;
    if (idx_dim <= 32)
        return 32;
    if (idx_dim <= 64)
        return 64;
    return 128;
}

int64_t dsa_select_cap(int64_t top_k) {
    return top_k + kDsaSlack;
}

size_t dsa_select_scratch_bytes(int64_t top_k) {
    const size_t hist_bytes = size_t(kDsaHistBins) * sizeof(uint32_t);
    const size_t sort_scratch = size_t(2) * size_t(top_k) * sizeof(uint32_t);
    return dsa_align_up(std::max(hist_bytes, sort_scratch));
}

size_t dsa_select_smem_bytes(int64_t top_k) {
    const size_t cap = size_t(dsa_select_cap(top_k));
    const size_t hist_bytes = size_t(kDsaTokensPerCta) * size_t(kDsaHistBins) * sizeof(uint32_t);
    const size_t cand_bytes = size_t(kDsaTokensPerCta) * cap * sizeof(uint64_t);
    const size_t union_bytes = std::max(hist_bytes, cand_bytes);
    return union_bytes + size_t(kDsaTokensPerCta * kDsaTileCells) * sizeof(float) +
           dsa_select_scratch_bytes(top_k);
}

size_t dsa_split_finalize_smem_bytes(int64_t top_k) {
    const size_t cap = size_t(dsa_select_cap(top_k));
    const size_t cand_bytes = dsa_align_up(cap * sizeof(uint64_t));
    return cand_bytes + dsa_select_scratch_bytes(top_k);
}

size_t dsa_score_smem_bytes() {
    return size_t(kDsaTokensPerCta * kDsaTileCells) * sizeof(float);
}

size_t dsa_score_split_smem_bytes() {
    return size_t(kDsaTokensPerCta * kDsaTileCells) * sizeof(float) + size_t(kDsaHistBins) * sizeof(uint32_t);
}

template <int KDim>
void launch_score_split_k(dim3 grid, size_t smem, cudaStream_t stream, const float* idx_q, const float* weights,
                          const __half* raw_cache, int64_t raw_page_stride, const int32_t* cells,
                          const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                          float* scores_out, uint32_t* ws_hist, int64_t max_cells, int64_t page_tokens,
                          int64_t n_idx_heads, int64_t idx_dim, int64_t top_k, int64_t range_begin, int64_t range_end,
                          int split_rank, int split_size, float scale, int full_range_no_scores, int vec) {
    k_dsa_indexer_score_split_tc<KDim><<<grid, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(
        idx_q, weights, raw_cache, raw_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
        ws_hist, max_cells, page_tokens, n_idx_heads, idx_dim, top_k, range_begin, range_end, split_rank, split_size,
        scale, full_range_no_scores, vec);
    gpu::check_last_error("dsa_indexer_score_split_tc");
}

template <int KDim>
void launch_select_k(dim3 grid, size_t smem, cudaStream_t stream, const float* idx_q, const float* weights,
                     const __half* raw_cache, int64_t raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                     const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                     float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_cells,
                     int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k, int64_t range_begin,
                     int64_t range_end, int split_rank, int split_size, int64_t cap, float scale,
                     int full_range_no_scores, int vec) {
    k_dsa_indexer_select_tc<KDim><<<grid, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(
        idx_q, weights, raw_cache, raw_page_stride, cells, seq_ids, page_table, page_table_stride, sel_pos_out,
        sel_scores_out, sel_count_out, n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, top_k, range_begin,
        range_end, split_rank, split_size, cap, scale, full_range_no_scores, vec);
    gpu::check_last_error("dsa_indexer_select_tc");
}

void launch_score(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                  int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                  const int32_t* page_table, int64_t page_table_stride, float* scores_out, int64_t n_tokens,
                  int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                  cudaStream_t stream) {
    const float weights_scale = 1.0f / std::sqrt(float(idx_dim * n_idx_heads));
    const int kdim = dsa_kdim(idx_dim);
    const auto* raw_h = reinterpret_cast<const __half*>(idx_raw_cache);
    const int vec = (idx_dim == kdim) && (idx_dim % 8 == 0) && (idx_raw_page_stride % 8 == 0) &&
                    ((reinterpret_cast<uintptr_t>(raw_h) & 15) == 0);
    const dim3 grid{unsigned((n_tokens + kDsaTokensPerCta - 1) / kDsaTokensPerCta), 1u, 1u};
    const size_t smem = dsa_score_smem_bytes();
    switch (kdim) {
    case 16:
        k_dsa_indexer_score_tc<16><<<grid, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(
            idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, weights_scale, vec);
        break;
    case 32:
        k_dsa_indexer_score_tc<32><<<grid, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(
            idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, weights_scale, vec);
        break;
    case 64:
        k_dsa_indexer_score_tc<64><<<grid, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(
            idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, weights_scale, vec);
        break;
    default:
        k_dsa_indexer_score_tc<128><<<grid, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(
            idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids, page_table, page_table_stride, scores_out,
            n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, weights_scale, vec);
        break;
    }
    gpu::check_last_error("dsa_indexer_score_tc");
}

} // namespace

Status dsa_init() {
    // The max dynamic shared-memory attribute is per-device: set it on every arch_init() (one call per rank's
    // device in a TP process), not once per process.
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const size_t optin = info.smem_per_block_optin;
    const auto check = [](cudaError_t err, const char* what) {
        if (err != cudaSuccess)
            fatal("dsa_init: {} ({})", what, cudaGetErrorString(err));
    };
    const size_t need = dsa_select_smem_bytes(2048);
    const std::pair<const void*, const char*> kernels[] = {
        {reinterpret_cast<const void*>(&k_dsa_indexer_select_tc<16>), "select<16>"},
        {reinterpret_cast<const void*>(&k_dsa_indexer_select_tc<32>), "select<32>"},
        {reinterpret_cast<const void*>(&k_dsa_indexer_select_tc<64>), "select<64>"},
        {reinterpret_cast<const void*>(&k_dsa_indexer_select_tc<128>), "select<128>"},
        {reinterpret_cast<const void*>(&k_dsa_split_finalize), "split_finalize"},
    };
    for (const auto& [fn, name] : kernels) {
        const gpu::KernelOccupancy occ = gpu::kernel_occupancy(fn, kDsaSelectThreads, 0);
        const size_t avail = optin > occ.static_smem ? (optin - occ.static_smem) / 128 * 128 : 0;
        const size_t req = fn == reinterpret_cast<const void*>(&k_dsa_split_finalize)
                               ? dsa_split_finalize_smem_bytes(2048)
                               : need;
        if (req > avail)
            fatal("dsa_init: {} needs {} B dynamic shared memory, device allows {} B (top_k too large)", name, req,
                  avail);
        check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(avail)), name);
    }
    if (Status s = dsa_tp_init(); !s.ok())
        return s.error();
    gpu::check_last_error("dsa_init");
    static std::once_flag logged;
    std::call_once(logged, [need] {
        const gpu::KernelOccupancy occ = gpu::kernel_occupancy(
            reinterpret_cast<const void*>(&k_dsa_indexer_select_tc<128>), kDsaSelectThreads, need);
        log_info("kernels: DSA indexer select {} tokens/CTA x {} threads, {} B shared at top-2048, {} blocks/SM",
                 kDsaTokensPerCta, kDsaSelectThreads, need, occ.blocks_per_sm);
    });
    return {};
}

void dsa_append_kv(const float* k, const float* v, const float* idx_k, const float* k_norm_weight,
                   const float* k_norm_bias, float k_norm_eps, const int32_t* cells, const int32_t* seq_ids,
                   const int32_t* page_table, int64_t page_table_stride, void* k_cache, int64_t k_page_stride_bytes,
                   void* v_cache, int64_t v_page_stride_bytes, uint16_t* idx_raw_cache, int64_t idx_raw_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t n_kv_heads, int64_t head_dim, int64_t idx_dim,
                   cudaStream_t stream, const int32_t* tier_block_to_slot, void* tier_k_vram, void* tier_v_vram,
                   int64_t block_tokens, KvType kv_type, KvHostSlabs host_kv) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0)
        fatal("dsa_append_kv: invalid geometry (page_tokens={}, n_kv_heads={}, head_dim={})", page_tokens,
              n_kv_heads, head_dim);
    qsa_append_kv(k, v, nullptr, cells, seq_ids, page_table, page_table_stride, k_cache, k_page_stride_bytes, v_cache,
                  v_page_stride_bytes, nullptr, 0, n_tokens, page_tokens, n_kv_heads, head_dim, 0, stream,
                  tier_block_to_slot, tier_k_vram, tier_v_vram, block_tokens, kv_type, host_kv);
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
    launch_score(idx_q, weights, idx_raw_cache, idx_raw_page_stride, cells, seq_ids, page_table, page_table_stride,
                 scores_out, n_tokens, max_cells, page_tokens, n_idx_heads, idx_dim, stream);
}

size_t dsa_indexer_select_workspace_bytes(int64_t max_context) {
    if (max_context <= 0)
        return 0;
    return dsa_align_up(sizeof(DsaSplitState)) + dsa_align_up(size_t(kDsaHistBins) * sizeof(uint32_t)) +
           dsa_align_up(size_t(kDsaSplitMaxCap) * sizeof(uint64_t)) + dsa_align_up(size_t(max_context) * sizeof(float));
}

namespace {

void dsa_indexer_select_impl(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                             int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                             const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                             float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                             int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k,
                             int64_t cell_begin, int64_t cell_end, int split_rank, int split_size, Workspace ws,
                             cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (max_context <= 0 || page_tokens <= 0 || n_idx_heads <= 0 || n_idx_heads > 4 || idx_dim <= 0 || top_k <= 0)
        fatal("dsa_indexer_select: invalid geometry (max_context={}, page_tokens={}, heads={}, dim={}, top_k={})",
              max_context, page_tokens, n_idx_heads, idx_dim, top_k);
    if (split_size > 1 && (split_rank < 0 || split_rank >= split_size))
        fatal("dsa_indexer_select_tp_split: invalid split ({}/{})", split_rank, split_size);
    const int64_t rbegin = split_size > 1 ? 0 : std::clamp<int64_t>(cell_begin, 0, max_context);
    const int64_t rend =
        split_size > 1 ? max_context : std::max<int64_t>(rbegin, std::clamp<int64_t>(cell_end, 0, max_context));
    const bool full_range = split_size <= 1 && rbegin == 0 && rend >= max_context;
    if (full_range && sel_scores_out == nullptr && max_context <= top_k) {
        k_dsa_fast_select<<<unsigned(n_tokens), kDsaSelectThreads, 0, stream>>>(cells, sel_pos_out, sel_count_out,
                                                                                top_k);
        gpu::check_last_error("dsa_fast_select");
        return;
    }
    const int kdim = dsa_kdim(idx_dim);
    const int64_t cap = dsa_select_cap(top_k);
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const size_t optin = info.smem_per_block_optin;
    const auto* raw_h = reinterpret_cast<const __half*>(idx_raw_cache);
    const int vec = (idx_dim == kdim) && (idx_dim % 8 == 0) && (idx_raw_page_stride % 8 == 0) &&
                    ((reinterpret_cast<uintptr_t>(raw_h) & 15) == 0);
    const float weights_scale = 1.0f / std::sqrt(float(idx_dim * n_idx_heads));
    const int full_range_no_scores = full_range && sel_scores_out == nullptr ? 1 : 0;
    const int64_t max_loc_nv = split_size > 1 ? (max_context + split_size - 1) / split_size : (rend - rbegin);
    const size_t need_ws = dsa_indexer_select_workspace_bytes(max_loc_nv);
    if (n_tokens <= kDsaSplitMaxTokens && max_loc_nv >= kDsaSplitMinCells && top_k <= kDsaSplitMaxTopK &&
        ws.data != nullptr && ws.bytes >= need_ws) {
        const size_t fin_smem = dsa_split_finalize_smem_bytes(top_k);
        if (fin_smem + 2048 > optin)
            fatal("dsa_indexer_select: top_k {} needs {} B shared memory, device allows {} B", top_k, fin_smem, optin);
        const int64_t max_tiles = (max_loc_nv + kDsaTileCells - 1) / kDsaTileCells;
        const int n_splits = int(std::clamp<int64_t>(info.sm_count, 1, std::min<int64_t>(max_tiles, kDsaMaxSplits)));
        const dim3 split_grid{unsigned(n_splits), 1u, 1u};
        const dim3 block{WARP_SIZE, kDsaScoreWarps, 1u};
        const size_t score_smem = dsa_score_split_smem_bytes();
        const size_t hist12_smem = size_t(kDsaHistBins) * sizeof(uint32_t);
        constexpr int kRemBits = 32 - 2 * kDsaHistBits;
        const size_t hist8_smem = size_t(1 << kRemBits) * sizeof(uint32_t);
        const DsaSplitWorkspace sw = dsa_split_layout(ws.data);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* q_t = idx_q + t * n_idx_heads * idx_dim;
            const float* w_t = weights + t * n_idx_heads;
            const int32_t* c_t = cells + t;
            const int32_t* s_t = seq_ids != nullptr ? seq_ids + t : nullptr;
            int32_t* pos_t = sel_pos_out + t * top_k;
            float* sc_t = sel_scores_out != nullptr ? sel_scores_out + t * top_k : nullptr;
            int32_t* cnt_t = sel_count_out + t;
            k_dsa_split_prep<<<1u, kDsaSelectThreads, 0, stream>>>(sw.state, sw.hist);
            gpu::check_last_error("dsa_split_prep");
            switch (kdim) {
            case 16:
                launch_score_split_k<16>(split_grid, score_smem, stream, q_t, w_t, raw_h, idx_raw_page_stride, c_t,
                                         s_t, page_table, page_table_stride, sw.scores, sw.hist, max_context,
                                         page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                                         split_size, weights_scale, full_range_no_scores, vec);
                break;
            case 32:
                launch_score_split_k<32>(split_grid, score_smem, stream, q_t, w_t, raw_h, idx_raw_page_stride, c_t,
                                         s_t, page_table, page_table_stride, sw.scores, sw.hist, max_context,
                                         page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                                         split_size, weights_scale, full_range_no_scores, vec);
                break;
            case 64:
                launch_score_split_k<64>(split_grid, score_smem, stream, q_t, w_t, raw_h, idx_raw_page_stride, c_t,
                                         s_t, page_table, page_table_stride, sw.scores, sw.hist, max_context,
                                         page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                                         split_size, weights_scale, full_range_no_scores, vec);
                break;
            default:
                launch_score_split_k<128>(split_grid, score_smem, stream, q_t, w_t, raw_h, idx_raw_page_stride, c_t,
                                          s_t, page_table, page_table_stride, sw.scores, sw.hist, max_context,
                                          page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                                          split_size, weights_scale, full_range_no_scores, vec);
                break;
            }
            k_dsa_split_find_bin<0><<<1u, block, 0, stream>>>(sw.scores, c_t, sw.state, sw.hist, pos_t, sc_t, cnt_t,
                                                              max_context, top_k, rbegin, rend, split_rank, split_size,
                                                              cap, full_range_no_scores);
            gpu::check_last_error("dsa_split_find_bin0");
            k_dsa_split_hist_pass<kDsaHistBits><<<split_grid, block, hist12_smem, stream>>>(
                sw.scores, sw.state, sw.hist, 32 - 2 * kDsaHistBits);
            gpu::check_last_error("dsa_split_hist_pass1");
            k_dsa_split_find_bin<1><<<1u, block, 0, stream>>>(sw.scores, c_t, sw.state, sw.hist, pos_t, sc_t, cnt_t,
                                                              max_context, top_k, rbegin, rend, split_rank, split_size,
                                                              cap, full_range_no_scores);
            gpu::check_last_error("dsa_split_find_bin1");
            k_dsa_split_hist_pass<kRemBits><<<split_grid, block, hist8_smem, stream>>>(sw.scores, sw.state, sw.hist,
                                                                                       0);
            gpu::check_last_error("dsa_split_hist_pass2");
            k_dsa_split_find_bin<2><<<1u, block, 0, stream>>>(sw.scores, c_t, sw.state, sw.hist, pos_t, sc_t, cnt_t,
                                                              max_context, top_k, rbegin, rend, split_rank, split_size,
                                                              cap, full_range_no_scores);
            gpu::check_last_error("dsa_split_find_bin2");
            k_dsa_split_filter<<<split_grid, block, 0, stream>>>(sw.scores, sw.state, sw.cand, max_context, cap);
            gpu::check_last_error("dsa_split_filter");
            k_dsa_split_tie_filter<<<split_grid, block, 0, stream>>>(sw.scores, sw.state, sw.cand, max_context);
            gpu::check_last_error("dsa_split_tie_filter");
            k_dsa_split_finalize<<<1u, block, fin_smem, stream>>>(sw.scores, sw.state, sw.cand, pos_t, sc_t, cnt_t,
                                                                  max_context, top_k, cap);
            gpu::check_last_error("dsa_split_finalize");
        }
        return;
    }
    const size_t smem = dsa_select_smem_bytes(top_k);
    if (smem + 2048 > optin)
        fatal("dsa_indexer_select_range: top_k {} needs {} B shared memory, device allows {} B", top_k, smem, optin);
    const dim3 grid{unsigned((n_tokens + kDsaTokensPerCta - 1) / kDsaTokensPerCta), 1u, 1u};
    switch (kdim) {
    case 16:
        launch_select_k<16>(grid, smem, stream, idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids,
                            page_table, page_table_stride, sel_pos_out, sel_scores_out, sel_count_out, n_tokens,
                            max_context, page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                            split_size, cap, weights_scale, full_range_no_scores, vec);
        break;
    case 32:
        launch_select_k<32>(grid, smem, stream, idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids,
                            page_table, page_table_stride, sel_pos_out, sel_scores_out, sel_count_out, n_tokens,
                            max_context, page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                            split_size, cap, weights_scale, full_range_no_scores, vec);
        break;
    case 64:
        launch_select_k<64>(grid, smem, stream, idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids,
                            page_table, page_table_stride, sel_pos_out, sel_scores_out, sel_count_out, n_tokens,
                            max_context, page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                            split_size, cap, weights_scale, full_range_no_scores, vec);
        break;
    default:
        launch_select_k<128>(grid, smem, stream, idx_q, weights, raw_h, idx_raw_page_stride, cells, seq_ids,
                             page_table, page_table_stride, sel_pos_out, sel_scores_out, sel_count_out, n_tokens,
                             max_context, page_tokens, n_idx_heads, idx_dim, top_k, rbegin, rend, split_rank,
                             split_size, cap, weights_scale, full_range_no_scores, vec);
        break;
    }
}

} // namespace

void dsa_indexer_select_range(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                              int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                              const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                              float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                              int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k,
                              int64_t cell_begin, int64_t cell_end, Workspace ws, cudaStream_t stream) {
    dsa_indexer_select_impl(idx_q, weights, idx_raw_cache, idx_raw_page_stride, cells, seq_ids, page_table,
                            page_table_stride, sel_pos_out, sel_scores_out, sel_count_out, n_tokens, max_context,
                            page_tokens, n_idx_heads, idx_dim, top_k, cell_begin, cell_end, 0, 1, ws, stream);
}

void dsa_indexer_select_tp_split(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                                 int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                                 const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                                 float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                                 int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k,
                                 int split_rank, int split_size, Workspace ws, cudaStream_t stream) {
    dsa_indexer_select_impl(idx_q, weights, idx_raw_cache, idx_raw_page_stride, cells, seq_ids, page_table,
                            page_table_stride, sel_pos_out, sel_scores_out, sel_count_out, n_tokens, max_context,
                            page_tokens, n_idx_heads, idx_dim, top_k, 0, max_context, split_rank, split_size, ws,
                            stream);
}

void dsa_indexer_select(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                        int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                        const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                        int32_t* sel_count_out, int64_t n_tokens, int64_t max_context, int64_t page_tokens,
                        int64_t n_idx_heads, int64_t idx_dim, int64_t top_k, Workspace ws, cudaStream_t stream) {
    dsa_indexer_select_range(idx_q, weights, idx_raw_cache, idx_raw_page_stride, cells, seq_ids, page_table,
                             page_table_stride, sel_pos_out, nullptr, sel_count_out, n_tokens, max_context,
                             page_tokens, n_idx_heads, idx_dim, top_k, 0, max_context, ws, stream);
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
