// Absorbed MLA SWA and sparse attention (k_dim = 576, v_dim = 512 aliasing the first 512 dims of K, n_kv_heads = 1).
// Supports F16 and Q8_0 KV, optional per-head attn_sinks folded once into the final denominator, split-K + LSE combine
// for CUDA-graph-capturable decode across varying contexts, flat-indexed KV cache (page_table == nullptr) for tiered
// sparse attention, and an Ampere+ tensor-core prefill path.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/mla.h"
#include "kernels/arch/mla_internal.cuh"
#include "kernels/quant/mma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <mutex>

namespace am::kernels {

using namespace mla_detail;

namespace {

constexpr int kSimtTileK = 16;
constexpr int kSimtBlockSize = 256; // 8 warps = up to 8 Q heads per CTA
constexpr int kSimtWarps = kSimtBlockSize / WARP_SIZE;
constexpr int kMaxSplits = 256;

[[maybe_unused]] constexpr int kTcMmaHeads = 8; // Q heads per m16n8k16 n-tile
[[maybe_unused]] constexpr int kTcTileK = 32;   // KV cells per tile in the Ampere+ tensor-core kernel
constexpr int kTcWarps = 4;    // 128 threads/CTA
constexpr int kTcBlockSize = kTcWarps * WARP_SIZE;

static_assert(kQkHeadDim == 576 && kKvLoraRank == 512);
static_assert(kKvRowBytesF16 == 1152 && kKvRowBytesQ8_0 == 624);
static_assert(kKvRowBytesF16 % 16 == 0 && kKvRowBytesQ8_0 % 16 == 0);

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

__device__ __forceinline__ float mla_warp_sum(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

[[maybe_unused]] __device__ __forceinline__ float mla_warp_max(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// Overflow-safe final normalization factor for single-split output with optional per-head sink.
// Returns factor such that out[d] = acc[d] * factor, with 0 when l_sum == 0.
__device__ __forceinline__ float single_split_scale(float m, float l_sum, const float* attn_sinks, int64_t q_head) {
    if (!(l_sum > 0.0f))
        return 0.0f;
    if (attn_sinks == nullptr)
        return 1.0f / l_sum;
    const float s = attn_sinks[q_head];
    if (s > m) {
        const float sc = expf(m - s);
        return sc / (l_sum * sc + 1.0f);
    }
    return 1.0f / (l_sum + expf(s - m));
}

// Split count depends only on host step geometry and SM count (never on device cells/sel_count) so decode CUDA graphs
// remain capturable across varying contexts. Decode/verify widths (T <= 16) pin the split count to the T = 1 value.
int choose_num_splits(int64_t n_tokens, int64_t n_q_heads, int64_t max_span) {
    const int sm_count = std::max(1, gpu::current_device_info().sm_count);
    const int64_t group_blocks = (n_q_heads + 7) / 8;
    const int64_t base_blocks = n_tokens <= 16 ? group_blocks : n_tokens * group_blocks;
    const int64_t target_blocks = int64_t(sm_count) * 2;
    const int64_t max_useful = std::max<int64_t>(1, (max_span + kSimtTileK - 1) / kSimtTileK);
    if (base_blocks >= target_blocks || max_useful <= 1)
        return 1;
    const int64_t want = (target_blocks + base_blocks - 1) / base_blocks;
    return int(std::min<int64_t>({want, max_useful, int64_t(kMaxSplits)}));
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. SIMT split-K kernel (SWA and Sparse, F16 and Q8_0, paged or flat-indexed)

template <bool kSparse, KvType kType>
__global__ void
k_mla_attend_simt(const float* __restrict__ q, const uint8_t* __restrict__ k_cache, int64_t k_page_stride_bytes,
                  const float* __restrict__ attn_sinks, const int32_t* __restrict__ cells_or_sel,
                  const int32_t* __restrict__ sel_count, const int32_t* __restrict__ seq_ids,
                  const int32_t* __restrict__ page_table, int64_t page_table_stride, float* __restrict__ partial_out,
                  float* __restrict__ partial_lse, float* __restrict__ out, int64_t n_tokens, int64_t span_param,
                  int64_t page_tokens, int64_t n_q_heads, float scale, int num_splits) {
    constexpr int kKHalf2PerLane = int(kQkHeadDim / 64);  // 9
    constexpr int kVHalf2PerLane = int(kKvLoraRank / 64); // 8
    constexpr int kRowBytes = int(kType == KvType::F16 ? kKvRowBytesF16 : kKvRowBytesQ8_0);
    constexpr int kVec4PerRow = kRowBytes / 16;

    const int64_t tok = int64_t(blockIdx.x);
    const int64_t g_block = int64_t(blockIdx.y);
    const int split_id = int(blockIdx.z);

    const int tid = int(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);

    const int64_t q_head = g_block * kSimtWarps + int64_t(warp);
    const bool warp_active = q_head < n_q_heads;

    float2 q_reg[kKHalf2PerLane];
    float2 acc[kVHalf2PerLane];
    if (warp_active) {
        const float* q_ptr = q + (tok * n_q_heads + q_head) * kQkHeadDim;
#pragma unroll
        for (int j = 0; j < kKHalf2PerLane; ++j) {
            const int d = 2 * (lane + j * WARP_SIZE);
            q_reg[j] = make_float2(q_ptr[d], q_ptr[d + 1]);
        }
#pragma unroll
        for (int j = 0; j < kVHalf2PerLane; ++j)
            acc[j] = make_float2(0.0f, 0.0f);
    }

    int64_t c_begin = 0;
    int64_t total_sel = 0;
    if constexpr (kSparse) {
        total_sel = sel_count != nullptr ? min_i64(max_i64(int64_t(sel_count[tok]), 0), span_param) : span_param;
    } else {
        const int32_t cell = cells_or_sel[tok];
        if (cell >= 0) {
            c_begin = span_param > 0 ? max_i64(0, int64_t(cell) - span_param + 1) : 0;
            total_sel = int64_t(cell) + 1 - c_begin;
        }
    }

    const int64_t num_tiles = (total_sel + kSimtTileK - 1) / kSimtTileK;
    const int64_t tile_begin = (int64_t(split_id) * num_tiles) / int64_t(num_splits);
    const int64_t tile_end = (int64_t(split_id + 1) * num_tiles) / int64_t(num_splits);

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int32_t* pt_row = page_table != nullptr ? (page_table + int64_t(seq) * page_table_stride) : nullptr;
    const int32_t* sel_row = kSparse ? (cells_or_sel + tok * span_param) : nullptr;

    __shared__ __align__(16) uint8_t smem_k[kSimtTileK * kRowBytes];
    __shared__ int64_t smem_row_off[kSimtTileK]; // byte offset into k_cache, or -1 if invalid

    float m = -1.0e38f;
    float l_sum = 0.0f;

    for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
        const int64_t base_idx = tile * kSimtTileK;
        if (tid < kSimtTileK) {
            const int64_t idx = base_idx + int64_t(tid);
            int32_t pos = -1;
            if (idx < total_sel) {
                if constexpr (kSparse)
                    pos = sel_row[idx];
                else
                    pos = int32_t(c_begin + idx);
            }
            int64_t byte_off = -1;
            if (pos >= 0) {
                if (pt_row == nullptr) {
                    byte_off = int64_t(pos) * kRowBytes;
                } else {
                    const int32_t pp = pt_row[int64_t(pos) / page_tokens];
                    if (pp >= 0) {
                        const int64_t off = int64_t(pos) % page_tokens;
                        byte_off = int64_t(pp) * k_page_stride_bytes + off * kRowBytes;
                    }
                }
            }
            smem_row_off[tid] = byte_off;
        }
        __syncthreads();

        // Cooperative 16-byte vectorized gather of K rows (V aliases the first 512 dims of the same row).
        for (int c = tid; c < kSimtTileK * kVec4PerRow; c += kSimtBlockSize) {
            const int ki = c / kVec4PerRow;
            const int vi = c % kVec4PerRow;
            const int64_t row_off = smem_row_off[ki];
            if (row_off >= 0) {
                const uint8_t* k_src = k_cache + row_off;
                reinterpret_cast<uint4*>(smem_k)[c] = reinterpret_cast<const uint4*>(k_src)[vi];
            }
        }
        __syncthreads();

        if (warp_active) {
            float scores[kSimtTileK];
            float tile_max = -1.0e38f;
            bool any_valid = false;

            for (int ki = 0; ki < kSimtTileK; ++ki) {
                if (smem_row_off[ki] < 0) {
                    scores[ki] = -1.0e38f;
                    continue;
                }
                any_valid = true;
                float dot = 0.0f;
                if constexpr (kType == KvType::F16) {
                    const __half2* k_row = reinterpret_cast<const __half2*>(smem_k + ki * kRowBytes);
#pragma unroll
                    for (int j = 0; j < kKHalf2PerLane; ++j) {
                        const float2 kf = __half22float2(k_row[lane + j * WARP_SIZE]);
                        dot = fmaf(q_reg[j].x, kf.x, fmaf(q_reg[j].y, kf.y, dot));
                    }
                } else {
                    const uint8_t* k_row = smem_k + ki * kRowBytes;
                    const int8_t* k_qs = reinterpret_cast<const int8_t*>(k_row);
                    const __half* k_ds = reinterpret_cast<const __half*>(k_row + kQkHeadDim);
#pragma unroll
                    for (int j = 0; j < kKHalf2PerLane; ++j) {
                        const int d = 2 * (lane + j * WARP_SIZE);
                        const float sk = __half2float(k_ds[d >> 5]);
                        dot = fmaf(sk, fmaf(q_reg[j].x, float(k_qs[d]), q_reg[j].y * float(k_qs[d + 1])), dot);
                    }
                }
                dot = mla_warp_sum(dot);
                const float sc = dot * scale;
                scores[ki] = sc;
                tile_max = fmaxf(tile_max, sc);
            }

            if (any_valid) {
                const float m_new = l_sum > 0.0f ? fmaxf(m, tile_max) : tile_max;
                const float alpha = l_sum > 0.0f ? expf(m - m_new) : 0.0f;
                l_sum *= alpha;
#pragma unroll
                for (int j = 0; j < kVHalf2PerLane; ++j) {
                    acc[j].x *= alpha;
                    acc[j].y *= alpha;
                }
                for (int ki = 0; ki < kSimtTileK; ++ki) {
                    if (smem_row_off[ki] < 0)
                        continue;
                    const float p = expf(scores[ki] - m_new);
                    l_sum += p;
                    if constexpr (kType == KvType::F16) {
                        const __half2* v_row = reinterpret_cast<const __half2*>(smem_k + ki * kRowBytes);
#pragma unroll
                        for (int j = 0; j < kVHalf2PerLane; ++j) {
                            const float2 vf = __half22float2(v_row[lane + j * WARP_SIZE]);
                            acc[j].x = fmaf(p, vf.x, acc[j].x);
                            acc[j].y = fmaf(p, vf.y, acc[j].y);
                        }
                    } else {
                        // Q8_0 V reads the first 512 int8s and first 16 half scales at offset 576 of the same K row.
                        const uint8_t* v_row = smem_k + ki * kRowBytes;
                        const int8_t* v_qs = reinterpret_cast<const int8_t*>(v_row);
                        const __half* v_ds = reinterpret_cast<const __half*>(v_row + kQkHeadDim);
#pragma unroll
                        for (int j = 0; j < kVHalf2PerLane; ++j) {
                            const int d = 2 * (lane + j * WARP_SIZE);
                            const float ps = p * __half2float(v_ds[d >> 5]);
                            acc[j].x = fmaf(ps, float(v_qs[d]), acc[j].x);
                            acc[j].y = fmaf(ps, float(v_qs[d + 1]), acc[j].y);
                        }
                    }
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (!warp_active)
        return;

    if (num_splits == 1) {
        const float factor = single_split_scale(m, l_sum, attn_sinks, q_head);
        float* dst = out + (tok * n_q_heads + q_head) * kKvLoraRank;
#pragma unroll
        for (int j = 0; j < kVHalf2PerLane; ++j) {
            const int d = 2 * (lane + j * WARP_SIZE);
            dst[d] = acc[j].x * factor;
            dst[d + 1] = acc[j].y * factor;
        }
    } else {
        const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
        const int64_t slot = (int64_t(split_id) * n_tokens + tok) * n_q_heads + q_head;
        float* dst = partial_out + slot * kKvLoraRank;
#pragma unroll
        for (int j = 0; j < kVHalf2PerLane; ++j) {
            const int d = 2 * (lane + j * WARP_SIZE);
            dst[d] = acc[j].x * inv_l;
            dst[d + 1] = acc[j].y * inv_l;
        }
        if (lane == 0)
            partial_lse[slot] = l_sum > 0.0f ? (m + logf(l_sum)) : neg_inf_f32();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Ampere+ tensor-core attention kernel (hi/lo f16 MMA, V aliases K in shared memory)

[[maybe_unused]] __device__ __forceinline__ void dequant_q8_u4_to_half(uint4 q, float d, __half2* dst) {
    auto unpack = [d](uint32_t w, __half2& h0, __half2& h1) {
        const int8_t b0 = int8_t(w & 0xFFu);
        const int8_t b1 = int8_t((w >> 8) & 0xFFu);
        const int8_t b2 = int8_t((w >> 16) & 0xFFu);
        const int8_t b3 = int8_t((w >> 24) & 0xFFu);
        h0 = __halves2half2(__float2half(float(b0) * d), __float2half(float(b1) * d));
        h1 = __halves2half2(__float2half(float(b2) * d), __float2half(float(b3) * d));
    };
    alignas(16) __half2 h[8];
    unpack(q.x, h[0], h[1]);
    unpack(q.y, h[2], h[3]);
    unpack(q.z, h[4], h[5]);
    unpack(q.w, h[6], h[7]);
    auto* out4 = reinterpret_cast<uint4*>(dst);
    out4[0] = *reinterpret_cast<const uint4*>(&h[0]);
    out4[1] = *reinterpret_cast<const uint4*>(&h[4]);
}

[[maybe_unused]] __device__ __forceinline__ void mma_split_b(mma::tile<16, 8, float>& acc, const mma::tile<16, 8, __half2>& a,
                                            const mma::tile<8, 8, __half2>& b_hi,
                                            const mma::tile<8, 8, __half2>& b_lo) {
    mma::mma(acc, a, b_hi);
    mma::mma(acc, a, b_lo);
}

[[maybe_unused]] __device__ __forceinline__ void split_half(float v, __half& hi, __half& lo) {
    hi = __float2half(v);
    lo = __float2half(v - __half2float(hi));
}

#ifdef CP_ASYNC_AVAILABLE
__device__ __forceinline__ void mla_cp_async_16(void* dst, const void* src, bool valid) {
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" : : "r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void mla_cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int kPending>
__device__ __forceinline__ void mla_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" : : "n"(kPending));
}
#else
[[maybe_unused]] __device__ __forceinline__ void mla_cp_async_16(void* dst, const void* src, bool valid) {
    *static_cast<uint4*>(dst) = valid ? *static_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
}
[[maybe_unused]] __device__ __forceinline__ void mla_cp_async_commit() {}
template <int kPending>
[[maybe_unused]] __device__ __forceinline__ void mla_cp_async_wait() {}
#endif

// Tensor-core MLA attention: 32-cell tile walk, 4 active warps (128 threads/CTA), Q hi/lo held in registers across the
// loop, single K buffer (~36.5 KB, total static smem ~41.1 KB < 48 KB so 2 CTAs/SM fit without opt-in smem) reused for
// both QK^T (576 dims) and PV (first 512 dims).
template <bool kSparse, KvType kType>
__global__ void __launch_bounds__(kTcBlockSize, 2)
    k_mla_attend_tc(const float* __restrict__ q, const uint8_t* __restrict__ k_cache, int64_t k_page_stride_bytes,
                    const float* __restrict__ attn_sinks, const int32_t* __restrict__ cells_or_sel,
                    const int32_t* __restrict__ sel_count, const int32_t* __restrict__ seq_ids,
                    const int32_t* __restrict__ page_table, int64_t page_table_stride, float* __restrict__ partial_out,
                    float* __restrict__ partial_lse, float* __restrict__ out, int64_t n_tokens, int64_t span_param,
                    int64_t page_tokens, int64_t n_q_heads, float scale, int num_splits) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)q, (void)k_cache, (void)k_page_stride_bytes, (void)attn_sinks, (void)cells_or_sel, (void)sel_count,
        (void)seq_ids, (void)page_table, (void)page_table_stride, (void)partial_out, (void)partial_lse, (void)out,
        (void)n_tokens, (void)span_param, (void)page_tokens, (void)n_q_heads, (void)scale, (void)num_splits;
    NO_DEVICE_CODE;
#else
    constexpr int kKDimTiles = int(kQkHeadDim / 16);  // 36
    constexpr int kHalfKDimTiles = kKDimTiles / 2;    // 18
    constexpr int kVDimTiles = int(kKvLoraRank / 16); // 32
    constexpr int kAccTiles = kVDimTiles / kTcWarps;  // 8
    constexpr int kDStr = int(kQkHeadDim) + 8;        // 584 halfs -> 16B aligned, 0 ldmatrix bank conflicts
    constexpr int kDH2 = kDStr / 2;                   // 292
    constexpr int kPStr = kTcTileK + 8;               // 40 halfs
    constexpr int kPH2 = kPStr / 2;                   // 20
    constexpr int kQkStr = kTcMmaHeads + 4;           // 12 floats
    constexpr int64_t kRowBytes = int64_t(kType == KvType::F16 ? kKvRowBytesF16 : kKvRowBytesQ8_0);

    const int64_t tok = int64_t(blockIdx.x);
    const int64_t g_block = int64_t(blockIdx.y);
    const int split_id = int(blockIdx.z);
    const int64_t g0 = g_block * kTcMmaHeads;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int qk_cell_half = warp >> 1; // 0: cells 0..15, 1: cells 16..31
    const int qk_dim_half = warp & 1;   // 0: dims 0..287, 1: dims 288..575

    __shared__ __align__(16) __half s_k[kTcTileK][kDStr];
    __shared__ __align__(16) float s_qk[2][kTcTileK][kQkStr];
    __shared__ __align__(16) __half s_p_hi[kTcMmaHeads][kPStr];
    __shared__ __align__(16) __half s_p_lo[kTcMmaHeads][kPStr];
    __shared__ int64_t s_row_off[kTcTileK];
    __shared__ float s_alpha[kTcMmaHeads];
    __shared__ float s_m[kTcMmaHeads];
    __shared__ float s_l[kTcMmaHeads];

    // Stage Q hi/lo into s_k[0..7] and s_k[8..15], then load this warp's half of Q permanently into registers.
    for (int i = tid; i < kTcMmaHeads * int(kQkHeadDim); i += kTcBlockSize) {
        const int g = i / int(kQkHeadDim);
        const int d = i % int(kQkHeadDim);
        float v = 0.0f;
        if (g0 + g < n_q_heads)
            v = q[(tok * n_q_heads + g0 + g) * kQkHeadDim + d];
        split_half(v, s_k[g][d], s_k[kTcMmaHeads + g][d]);
    }
    __syncthreads();

    const auto* kh2 = reinterpret_cast<const __half2*>(s_k);
    const auto* ph2 = reinterpret_cast<const __half2*>(s_p_hi);
    const auto* pl2 = reinterpret_cast<const __half2*>(s_p_lo);

    mma::tile<8, 8, __half2> q_hi_reg[kHalfKDimTiles];
    mma::tile<8, 8, __half2> q_lo_reg[kHalfKDimTiles];
    const int k_tile_off = qk_dim_half * kHalfKDimTiles;
#pragma unroll
    for (int kk = 0; kk < kHalfKDimTiles; ++kk) {
        mma::load_ldmatrix(q_hi_reg[kk], kh2 + (k_tile_off + kk) * 8, kDH2);
        mma::load_ldmatrix(q_lo_reg[kk], kh2 + kTcMmaHeads * kDH2 + (k_tile_off + kk) * 8, kDH2);
    }
    __syncthreads();

    int64_t c_begin = 0;
    int64_t total_sel = 0;
    if constexpr (kSparse) {
        total_sel = sel_count != nullptr ? min_i64(max_i64(int64_t(sel_count[tok]), 0), span_param) : span_param;
    } else {
        const int32_t cell = cells_or_sel[tok];
        if (cell >= 0) {
            c_begin = span_param > 0 ? max_i64(0, int64_t(cell) - span_param + 1) : 0;
            total_sel = int64_t(cell) + 1 - c_begin;
        }
    }

    const int64_t num_tiles = (total_sel + kTcTileK - 1) / kTcTileK;
    const int64_t tile_begin = (int64_t(split_id) * num_tiles) / int64_t(num_splits);
    const int64_t tile_end = (int64_t(split_id + 1) * num_tiles) / int64_t(num_splits);

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int32_t* pt_row = page_table != nullptr ? (page_table + int64_t(seq) * page_table_stride) : nullptr;
    const int32_t* sel_row = kSparse ? (cells_or_sel + tok * span_param) : nullptr;

    mma::tile<16, 8, float> acc[kAccTiles];
    float m_reg[2] = {-1.0e38f, -1.0e38f};
    float l_reg[2] = {0.0f, 0.0f};

    for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
        if (tid < kTcTileK) {
            const int64_t idx = tile * kTcTileK + int64_t(tid);
            int32_t pos = -1;
            if (idx < total_sel) {
                if constexpr (kSparse)
                    pos = sel_row[idx];
                else
                    pos = int32_t(c_begin + idx);
            }
            int64_t byte_off = -1;
            if (pos >= 0) {
                if (pt_row == nullptr) {
                    byte_off = int64_t(pos) * kRowBytes;
                } else {
                    const int32_t pp = pt_row[int64_t(pos) / page_tokens];
                    if (pp >= 0) {
                        const int64_t off = int64_t(pos) % page_tokens;
                        byte_off = int64_t(pp) * k_page_stride_bytes + off * kRowBytes;
                    }
                }
            }
            s_row_off[tid] = byte_off;
        }
        __syncthreads();

        // Load K tile into s_k (also serves as V[0..511] for PV).
        if constexpr (kType == KvType::F16) {
            constexpr int kVec4PerRow = int(kQkHeadDim / 8); // 72
            for (int c = tid; c < kTcTileK * kVec4PerRow; c += kTcBlockSize) {
                const int ki = c / kVec4PerRow;
                const int vi = c % kVec4PerRow;
                const int64_t row_off = s_row_off[ki];
                const bool valid = row_off >= 0;
                const uint8_t* src = valid ? (k_cache + row_off + int64_t(vi) * 16) : nullptr;
                mla_cp_async_16(&s_k[ki][vi * 8], src, valid);
            }
            mla_cp_async_commit();
            mla_cp_async_wait<0>();
        } else {
            constexpr int kChunksPerRow = int(kQkHeadDim / 16); // 36
            for (int c = tid; c < kTcTileK * kChunksPerRow; c += kTcBlockSize) {
                const int ki = c / kChunksPerRow;
                const int vi = c % kChunksPerRow;
                const int64_t row_off = s_row_off[ki];
                __half2* dst2 = reinterpret_cast<__half2*>(s_k[ki] + vi * 16);
                if (row_off >= 0) {
                    const uint8_t* src = k_cache + row_off;
                    const uint4 qv = reinterpret_cast<const uint4*>(src)[vi];
                    const float d = __half2float(reinterpret_cast<const __half*>(src + kQkHeadDim)[vi >> 1]);
                    dequant_q8_u4_to_half(qv, d, dst2);
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(dst2)[0] = z;
                    reinterpret_cast<uint4*>(dst2)[1] = z;
                }
            }
        }
        __syncthreads();

        // QK^T: 4 warps = 2 cell halves x 2 head-dim halves over all 576 K dims.
        {
            mma::tile<16, 8, float> part;
            const __half2* k_base = kh2 + qk_cell_half * 16 * kDH2 + k_tile_off * 8;
#pragma unroll
            for (int kk = 0; kk < kHalfKDimTiles; ++kk) {
                mma::tile<16, 8, __half2> a;
                mma::load_ldmatrix(a, k_base + kk * 8, kDH2);
                mma_split_b(part, a, q_hi_reg[kk], q_lo_reg[kk]);
            }
            const int c0 = qk_cell_half * 16 + gid;
            s_qk[qk_dim_half][c0][2 * tig] = part.x[0];
            s_qk[qk_dim_half][c0][2 * tig + 1] = part.x[1];
            s_qk[qk_dim_half][c0 + 8][2 * tig] = part.x[2];
            s_qk[qk_dim_half][c0 + 8][2 * tig + 1] = part.x[3];
        }
        __syncthreads();

        // Online softmax in fp32 (2 heads/warp, 1 lane/cell across 32 cells).
        {
            const bool cell_valid = s_row_off[lane] >= 0;
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int h = warp * 2 + hi;
                const bool head_used = g0 + h < n_q_heads;
                const float sc = (s_qk[0][lane][h] + s_qk[1][lane][h]) * scale;
                const float mx = mla_warp_max(cell_valid ? sc : -1.0e38f);
                if (mx <= -1.0e37f) {
                    if (lane == 0)
                        s_alpha[h] = 1.0f;
                    s_p_hi[h][lane] = __float2half(0.0f);
                    s_p_lo[h][lane] = __float2half(0.0f);
                } else {
                    const float m_old = m_reg[hi];
                    const float l_old = l_reg[hi];
                    const float m_new = l_old > 0.0f ? fmaxf(m_old, mx) : mx;
                    const float alpha = l_old > 0.0f ? expf(m_old - m_new) : 0.0f;
                    const float p = (cell_valid && head_used) ? expf(sc - m_new) : 0.0f;
                    const float sum = mla_warp_sum(p);
                    split_half(p, s_p_hi[h][lane], s_p_lo[h][lane]);
                    m_reg[hi] = m_new;
                    l_reg[hi] = l_old * alpha + sum;
                    if (lane == 0)
                        s_alpha[h] = alpha;
                }
            }
        }
        __syncthreads();

        // PV: read V directly from the first 512 dims of s_k (32 tiles of 16 -> 8 tiles/warp).
        const float a0 = s_alpha[2 * tig];
        const float a1 = s_alpha[2 * tig + 1];
        mma::tile<8, 8, __half2> pb_hi0, pb_lo0, pb_hi1, pb_lo1;
        mma::load_ldmatrix(pb_hi0, ph2, kPH2);
        mma::load_ldmatrix(pb_lo0, pl2, kPH2);
        mma::load_ldmatrix(pb_hi1, ph2 + 8, kPH2);
        mma::load_ldmatrix(pb_lo1, pl2 + 8, kPH2);
#pragma unroll
        for (int s = 0; s < kAccTiles; ++s) {
            const int t = warp + s * kTcWarps;
            acc[s].x[0] *= a0;
            acc[s].x[1] *= a1;
            acc[s].x[2] *= a0;
            acc[s].x[3] *= a1;
            mma::tile<16, 8, __half2> va0;
            mma::tile<16, 8, __half2> va1;
            mma::load_ldmatrix_trans(va0, kh2 + t * 8, kDH2);
            mma_split_b(acc[s], va0, pb_hi0, pb_lo0);
            mma::load_ldmatrix_trans(va1, kh2 + 16 * kDH2 + t * 8, kDH2);
            mma_split_b(acc[s], va1, pb_hi1, pb_lo1);
        }
        __syncthreads();
    }

    if (lane == 0) {
        s_m[warp * 2] = m_reg[0];
        s_l[warp * 2] = l_reg[0];
        s_m[warp * 2 + 1] = m_reg[1];
        s_l[warp * 2 + 1] = l_reg[1];
    }
    __syncthreads();

    const int hi0 = 2 * tig;
    const int hi1 = hi0 + 1;
    const int64_t qh0 = g0 + hi0;
    const int64_t qh1 = qh0 + 1;
    const bool n0_used = qh0 < n_q_heads;
    const bool n1_used = qh1 < n_q_heads;
    const float inv0 = n0_used ? (num_splits == 1 ? single_split_scale(s_m[hi0], s_l[hi0], attn_sinks, qh0)
                                                  : (s_l[hi0] > 0.0f ? 1.0f / s_l[hi0] : 0.0f))
                               : 0.0f;
    const float inv1 = n1_used ? (num_splits == 1 ? single_split_scale(s_m[hi1], s_l[hi1], attn_sinks, qh1)
                                                  : (s_l[hi1] > 0.0f ? 1.0f / s_l[hi1] : 0.0f))
                               : 0.0f;
#pragma unroll
    for (int s = 0; s < kAccTiles; ++s) {
        const int t = warp + s * kTcWarps;
        const int d0 = t * 16;
        float* dst0;
        float* dst1;
        if (num_splits == 1) {
            dst0 = out + (tok * n_q_heads + qh0) * kKvLoraRank + d0;
            dst1 = out + (tok * n_q_heads + qh1) * kKvLoraRank + d0;
        } else {
            const int64_t slot0 = (int64_t(split_id) * n_tokens + tok) * n_q_heads + qh0;
            dst0 = partial_out + slot0 * kKvLoraRank + d0;
            dst1 = dst0 + kKvLoraRank;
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
    if (num_splits > 1 && tid < kTcMmaHeads && g0 + tid < n_q_heads) {
        const int64_t slot = (int64_t(split_id) * n_tokens + tok) * n_q_heads + g0 + tid;
        partial_lse[slot] = s_l[tid] > 0.0f ? (s_m[tid] + logf(s_l[tid])) : neg_inf_f32();
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Split-K LSE merge kernel (folds optional per-head attn_sinks ONCE in the final denominator)

__global__ void k_mla_merge_splitk(const float* __restrict__ partial_out, const float* __restrict__ partial_lse,
                                   const float* __restrict__ attn_sinks, float* __restrict__ out, int64_t n_tokens,
                                   int64_t n_q_heads, int num_splits) {
    const int64_t tok = int64_t(blockIdx.x);
    const int64_t q_head = int64_t(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;

    __shared__ float smem_w[kMaxSplits];
    __shared__ float smem_warp_max[kMaxSplits / WARP_SIZE + 1];
    __shared__ int smem_warp_any[kMaxSplits / WARP_SIZE + 1];
    __shared__ float smem_warp_sum[kMaxSplits / WARP_SIZE + 1];
    __shared__ float smem_lse_max;
    __shared__ float smem_inv_denom;
    __shared__ int smem_any;

    const bool valid_split = tid < num_splits;
    float lse = -1.0e38f;
    bool has_val = false;
    if (valid_split) {
        const int64_t slot = (int64_t(tid) * n_tokens + tok) * n_q_heads + q_head;
        const float v = partial_lse[slot];
        if (!is_neg_inf_or_nan(v)) {
            lse = v;
            has_val = true;
        }
    }

    const int n_lse_warps = (num_splits + WARP_SIZE - 1) / WARP_SIZE;
    if (warp < n_lse_warps) {
        float wmax = lse;
        const unsigned any_mask = __ballot_sync(0xFFFFFFFFu, has_val);
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        if (lane == 0) {
            smem_warp_max[warp] = any_mask != 0u ? wmax : -1.0e38f;
            smem_warp_any[warp] = any_mask != 0u ? 1 : 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float gmax = -1.0e38f;
        int any = 0;
        for (int w = 0; w < n_lse_warps; ++w) {
            if (smem_warp_any[w] != 0) {
                gmax = any != 0 ? fmaxf(gmax, smem_warp_max[w]) : smem_warp_max[w];
                any = 1;
            }
        }
        if (any != 0 && attn_sinks != nullptr)
            gmax = fmaxf(gmax, attn_sinks[q_head]);
        smem_lse_max = gmax;
        smem_any = any;
    }
    __syncthreads();

    if (warp < n_lse_warps) {
        const float w = (has_val && smem_any != 0) ? expf(lse - smem_lse_max) : 0.0f;
        if (valid_split)
            smem_w[tid] = w;
        const float wsum = mla_warp_sum(w);
        if (lane == 0)
            smem_warp_sum[warp] = wsum;
    }
    __syncthreads();

    if (tid == 0) {
        float denom = 0.0f;
        for (int w = 0; w < n_lse_warps; ++w)
            denom += smem_warp_sum[w];
        if (smem_any != 0 && attn_sinks != nullptr)
            denom += expf(attn_sinks[q_head] - smem_lse_max);
        smem_inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    const float inv_denom = smem_inv_denom;
    float* dst = out + (tok * n_q_heads + q_head) * kKvLoraRank;
    for (int64_t d = int64_t(tid); d < kKvLoraRank; d += int64_t(blockDim.x)) {
        float acc = 0.0f;
        if (inv_denom > 0.0f) {
            for (int s = 0; s < num_splits; ++s) {
                const float w = smem_w[s];
                if (w > 0.0f) {
                    const int64_t slot = (int64_t(s) * n_tokens + tok) * n_q_heads + q_head;
                    acc = fmaf(w, partial_out[slot * kKvLoraRank + d], acc);
                }
            }
        }
        dst[d] = acc * inv_denom;
    }
}

size_t attend_workspace_bytes_impl(int64_t n_tokens, int64_t n_q_heads, int64_t max_span) {
    if (n_tokens <= 0 || max_span <= 0)
        return 0;
    const int num_splits = choose_num_splits(n_tokens, n_q_heads, max_span);
    if (num_splits <= 1)
        return 0;
    const size_t slots = size_t(num_splits) * size_t(n_tokens) * size_t(n_q_heads);
    const size_t partial_out_bytes = mla_align_up(slots * size_t(kKvLoraRank) * sizeof(float));
    const size_t partial_lse_bytes = mla_align_up(slots * sizeof(float));
    return partial_out_bytes + partial_lse_bytes;
}

template <bool kSparse>
void launch_mla_attend(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const float* attn_sinks,
                       const int32_t* cells_or_sel, const int32_t* sel_count, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* out, int64_t n_tokens,
                       int64_t max_span, int64_t span_param, int64_t page_tokens, int64_t n_q_heads, float scale,
                       KvType kv_type, Workspace ws, cudaStream_t stream, MlaAttendPath path, const char* what) {
    if (n_q_heads <= 0)
        fatal("{}: n_q_heads {} must be positive", what, n_q_heads);
    if (!(scale > 0.0f) || !std::isfinite(scale))
        fatal("{}: scale {} must be positive and finite", what, scale);
    if (kv_type != KvType::F16 && kv_type != KvType::Q8_0)
        fatal("{}: unsupported kv_type {}", what, int(kv_type));
    if (q == nullptr || k_cache == nullptr || out == nullptr || cells_or_sel == nullptr)
        fatal("{}: q, k_cache, out and cells/sel_pos are required", what);
    if ((reinterpret_cast<uintptr_t>(k_cache) & 15u) != 0)
        fatal("{}: k_cache must be 16-byte aligned", what);

    const int64_t row_bytes = int64_t(mla_detail::kv_row_bytes(kv_type));
    if (page_table != nullptr) {
        if (page_tokens <= 0 || page_table_stride <= 0)
            fatal("{}: page_tokens {} and page_table_stride {} must be positive when paged", what, page_tokens,
                  page_table_stride);
        if ((k_page_stride_bytes & 15) != 0 || k_page_stride_bytes < page_tokens * row_bytes)
            fatal("{}: k_page_stride_bytes {} must be 16-byte aligned and >= page_tokens * row_bytes ({})", what,
                  k_page_stride_bytes, page_tokens * row_bytes);
    } else if constexpr (!kSparse) {
        fatal("{}: page_table is required for SWA attention", what);
    }

    const int64_t group_blocks = (n_q_heads + 7) / 8;
    const int num_splits = choose_num_splits(n_tokens, n_q_heads, max_span);

    float* partial_out = nullptr;
    float* partial_lse = nullptr;
    if (num_splits > 1) {
        const size_t slots = size_t(num_splits) * size_t(n_tokens) * size_t(n_q_heads);
        const size_t partial_out_bytes = mla_align_up(slots * size_t(kKvLoraRank) * sizeof(float));
        const size_t need = partial_out_bytes + mla_align_up(slots * sizeof(float));
        if (ws.data == nullptr || ws.bytes < need)
            fatal("{}: workspace ({} B) smaller than required ({} B)", what, ws.bytes, need);
        partial_out = static_cast<float*>(ws.data);
        partial_lse = reinterpret_cast<float*>(static_cast<char*>(ws.data) + partial_out_bytes);
    }

    const dim3 grid{unsigned(n_tokens), unsigned(group_blocks), unsigned(num_splits)};
    const auto* kb = static_cast<const uint8_t*>(k_cache);
    const bool want_tc =
        path == MlaAttendPath::tensor_core || (path == MlaAttendPath::auto_select && n_tokens >= kMlaAttendTcMinTokens);
    const bool use_tc = want_tc && mla_attend_tensor_core_supported();

    if (use_tc) {
        const dim3 tc_block{unsigned(WARP_SIZE), unsigned(kTcWarps), 1u};
        if (kv_type == KvType::F16)
            k_mla_attend_tc<kSparse, KvType::F16><<<grid, tc_block, 0, stream>>>(
                q, kb, k_page_stride_bytes, attn_sinks, cells_or_sel, sel_count, seq_ids, page_table, page_table_stride,
                partial_out, partial_lse, out, n_tokens, span_param, page_tokens, n_q_heads, scale, num_splits);
        else
            k_mla_attend_tc<kSparse, KvType::Q8_0><<<grid, tc_block, 0, stream>>>(
                q, kb, k_page_stride_bytes, attn_sinks, cells_or_sel, sel_count, seq_ids, page_table, page_table_stride,
                partial_out, partial_lse, out, n_tokens, span_param, page_tokens, n_q_heads, scale, num_splits);
        gpu::check_last_error(what);
    } else {
        if (kv_type == KvType::F16)
            k_mla_attend_simt<kSparse, KvType::F16><<<grid, kSimtBlockSize, 0, stream>>>(
                q, kb, k_page_stride_bytes, attn_sinks, cells_or_sel, sel_count, seq_ids, page_table, page_table_stride,
                partial_out, partial_lse, out, n_tokens, span_param, page_tokens, n_q_heads, scale, num_splits);
        else
            k_mla_attend_simt<kSparse, KvType::Q8_0><<<grid, kSimtBlockSize, 0, stream>>>(
                q, kb, k_page_stride_bytes, attn_sinks, cells_or_sel, sel_count, seq_ids, page_table, page_table_stride,
                partial_out, partial_lse, out, n_tokens, span_param, page_tokens, n_q_heads, scale, num_splits);
        gpu::check_last_error(what);
    }

    if (num_splits > 1) {
        const dim3 merge_grid{unsigned(n_tokens), unsigned(n_q_heads), 1u};
        k_mla_merge_splitk<<<merge_grid, 256, 0, stream>>>(partial_out, partial_lse, attn_sinks, out, n_tokens,
                                                           n_q_heads, num_splits);
        gpu::check_last_error("mla_attend_merge_splitk");
    }
}

} // namespace

namespace mla_detail {

Status mla_attend_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        log_info("kernels: MLA attention (k={} v={}, tensor cores {} from {} tokens)", kQkHeadDim, kKvLoraRank,
                 mla_attend_tensor_core_supported() ? "enabled" : "disabled", kMlaAttendTcMinTokens);
    });
    return {};
}

} // namespace mla_detail

bool mla_attend_tensor_core_supported() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10) >= CC_AMPERE;
}

size_t mla_attend_swa_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t max_context, int64_t window) {
    if (n_tokens <= 0)
        return 0;
    if (n_q_heads <= 0 || max_context <= 0 || window < 0)
        fatal("mla_attend_swa_workspace_bytes: invalid geometry n_q_heads={} max_context={} window={}", n_q_heads,
              max_context, window);
    const int64_t max_span = window > 0 ? std::min(max_context, window) : max_context;
    return attend_workspace_bytes_impl(n_tokens, n_q_heads, max_span);
}

size_t mla_attend_sparse_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t n_sel_max) {
    if (n_tokens <= 0 || n_sel_max <= 0)
        return 0;
    if (n_q_heads <= 0)
        fatal("mla_attend_sparse_workspace_bytes: invalid n_q_heads={}", n_q_heads);
    return attend_workspace_bytes_impl(n_tokens, n_q_heads, n_sel_max);
}

void mla_attend_swa(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const float* attn_sinks,
                    const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                    float* out, int64_t n_tokens, int64_t max_context, int64_t window, int64_t page_tokens,
                    int64_t n_q_heads, float scale, KvType kv_type, Workspace ws, cudaStream_t stream,
                    MlaAttendPath path) {
    if (n_tokens <= 0)
        return;
    if (max_context <= 0 || window < 0)
        fatal("mla_attend_swa: invalid max_context={} window={}", max_context, window);
    const int64_t max_span = window > 0 ? std::min(max_context, window) : max_context;
    launch_mla_attend</*kSparse=*/false>(q, k_cache, k_page_stride_bytes, attn_sinks, cells, nullptr, seq_ids,
                                         page_table, page_table_stride, out, n_tokens, max_span, window, page_tokens,
                                         n_q_heads, scale, kv_type, ws, stream, path, "mla_attend_swa");
}

void mla_attend_sparse(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const float* attn_sinks,
                       const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* out, int64_t n_tokens,
                       int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, float scale, KvType kv_type,
                       Workspace ws, cudaStream_t stream, MlaAttendPath path) {
    if (n_tokens <= 0)
        return;
    if (n_sel_max <= 0)
        fatal("mla_attend_sparse: n_sel_max {} must be positive", n_sel_max);
    launch_mla_attend</*kSparse=*/true>(q, k_cache, k_page_stride_bytes, attn_sinks, sel_pos, sel_count, seq_ids,
                                        page_table, page_table_stride, out, n_tokens, n_sel_max, n_sel_max, page_tokens,
                                        n_q_heads, scale, kv_type, ws, stream, path, "mla_attend_sparse");
}

} // namespace am::kernels
