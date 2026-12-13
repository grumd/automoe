#include "kernels/arch/qsa_internal.cuh"
#include "kernels/quant/mma.cuh"

namespace am::kernels {

using namespace qsa_detail;

namespace {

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

template <int HeadDim>
constexpr int kQ8RowBytes = (HeadDim + (HeadDim / int(kKvQ8GroupSize)) * int(sizeof(__half)) + 15) & ~15;

static_assert(kQ8RowBytes<64> == int(kv_row_bytes(KvType::Q8_0, 64)));
static_assert(kQ8RowBytes<128> == int(kv_row_bytes(KvType::Q8_0, 128)));
static_assert(kQ8RowBytes<256> == int(kv_row_bytes(KvType::Q8_0, 256)));

template <int HeadDim>
__global__ void k_qsa_attend_splitk_q8_0(const float* q, int64_t q_token_stride, int64_t q_head_stride,
                                         const uint8_t* k_cache, int64_t k_page_stride_bytes, const uint8_t* v_cache,
                                         int64_t v_page_stride_bytes, const int32_t* sel_pos, const int32_t* sel_count,
                                         const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                                         float* partial_out, float* partial_lse, float* out, int64_t n_tokens,
                                         int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads,
                                         int64_t group_size, int64_t group_blocks, float scale, int num_splits) {
    static_assert(HeadDim % 64 == 0);
    constexpr int kHalf2PerLane = HeadDim / 64;
    constexpr int kRowBytes = kQ8RowBytes<HeadDim>;
    constexpr int kVec4PerRow = kRowBytes / 16;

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

    __shared__ __align__(16) uint8_t smem_k[kAttendTileK * kRowBytes];
    __shared__ __align__(16) uint8_t smem_v[kAttendTileK * kRowBytes];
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

        for (int c = tid; c < kAttendTileK * kVec4PerRow; c += kAttendBlockSize) {
            const int ki = c / kVec4PerRow;
            const int vi = c % kVec4PerRow;
            const int32_t pp = smem_pp[ki];
            if (pp >= 0) {
                const int64_t tok_head_off = (int64_t(smem_off[ki]) * n_kv_heads + kv_head) * kRowBytes;
                const uint8_t* k_src = k_cache + int64_t(pp) * k_page_stride_bytes + tok_head_off;
                const uint8_t* v_src = v_cache + int64_t(pp) * v_page_stride_bytes + tok_head_off;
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
                const uint8_t* k_row = smem_k + ki * kRowBytes;
                const int8_t* k_qs = reinterpret_cast<const int8_t*>(k_row);
                const __half* k_ds = reinterpret_cast<const __half*>(k_row + HeadDim);
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < kHalf2PerLane; ++j) {
                    const int d = 2 * (lane + j * WARP_SIZE);
                    const float sk = __half2float(k_ds[d >> 5]);
                    const float k0 = float(k_qs[d]);
                    const float k1 = float(k_qs[d + 1]);
                    dot = fmaf(sk, fmaf(q_reg[j].x, k0, q_reg[j].y * k1), dot);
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
                    const uint8_t* v_row = smem_v + ki * kRowBytes;
                    const int8_t* v_qs = reinterpret_cast<const int8_t*>(v_row);
                    const __half* v_ds = reinterpret_cast<const __half*>(v_row + HeadDim);
#pragma unroll
                    for (int j = 0; j < kHalf2PerLane; ++j) {
                        const int d = 2 * (lane + j * WARP_SIZE);
                        const float ps = p * __half2float(v_ds[d >> 5]);
                        acc[j].x = fmaf(ps, float(v_qs[d]), acc[j].x);
                        acc[j].y = fmaf(ps, float(v_qs[d + 1]), acc[j].y);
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

__device__ __forceinline__ void dequant_q8_u4_to_half(uint4 q, float d, __half2* dst) {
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
template <int HeadDim, KvType Type>
__global__ void k_qsa_attend_tc(const float* q, int64_t q_token_stride, int64_t q_head_stride, const uint8_t* k_cache,
                                int64_t k_page_stride_bytes, const uint8_t* v_cache, int64_t v_page_stride_bytes,
                                const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids,
                                const int32_t* page_table, int64_t page_table_stride, float* partial_out,
                                float* partial_lse, float* out, int64_t n_tokens, int64_t n_sel_max,
                                int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t group_size,
                                int64_t group_blocks, float scale, int num_splits) {
    static_assert(HeadDim % 16 == 0);
    constexpr int kDimTiles = HeadDim / 16; // QK^T k-steps and PV n-tiles (16 head dims each)
    constexpr int kAccTiles = (kDimTiles + kAttendWarps - 1) / kAttendWarps;
    constexpr int kHalf2PerRow = HeadDim / 2;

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
        if constexpr (Type == KvType::F16) {
            constexpr int kVec4PerRow = HeadDim / 8;
            constexpr int64_t kRowBytes = int64_t(HeadDim) * sizeof(__half);
            for (int c = tid; c < kAttendTileK * kVec4PerRow; c += kAttendBlockSize) {
                const int ki = c / kVec4PerRow;
                const int vi = c % kVec4PerRow;
                const int32_t pp = s_pp[ki];
                uint4 kx = make_uint4(0u, 0u, 0u, 0u);
                uint4 vx = kx;
                if (pp >= 0) {
                    const int64_t tok_head_off = (int64_t(s_off[ki]) * n_kv_heads + kv_head) * kRowBytes;
                    const uint8_t* k_src = k_cache + int64_t(pp) * k_page_stride_bytes + tok_head_off;
                    const uint8_t* v_src = v_cache + int64_t(pp) * v_page_stride_bytes + tok_head_off;
                    kx = reinterpret_cast<const uint4*>(k_src)[vi];
                    vx = reinterpret_cast<const uint4*>(v_src)[vi];
                }
                reinterpret_cast<uint4*>(s_k)[c] = kx;
                reinterpret_cast<uint4*>(s_v)[c] = vx;
            }
        } else {
            static_assert(Type == KvType::Q8_0);
            constexpr int kChunksPerRow = HeadDim / 16;
            constexpr int64_t kRowBytes = int64_t(kQ8RowBytes<HeadDim>);
            for (int c = tid; c < kAttendTileK * kChunksPerRow; c += kAttendBlockSize) {
                const int ki = c / kChunksPerRow;
                const int vi = c % kChunksPerRow;
                const int32_t pp = s_pp[ki];
                __half2* sk2 = reinterpret_cast<__half2*>(s_k[ki] + vi * 16);
                __half2* sv2 = reinterpret_cast<__half2*>(s_v[ki] + vi * 16);
                if (pp >= 0) {
                    const int64_t tok_head_off = (int64_t(s_off[ki]) * n_kv_heads + kv_head) * kRowBytes;
                    const uint8_t* k_src = k_cache + int64_t(pp) * k_page_stride_bytes + tok_head_off;
                    const uint8_t* v_src = v_cache + int64_t(pp) * v_page_stride_bytes + tok_head_off;
                    const uint4 kq = reinterpret_cast<const uint4*>(k_src)[vi];
                    const uint4 vq = reinterpret_cast<const uint4*>(v_src)[vi];
                    const float kd = __half2float(reinterpret_cast<const __half*>(k_src + HeadDim)[vi >> 1]);
                    const float vd = __half2float(reinterpret_cast<const __half*>(v_src + HeadDim)[vi >> 1]);
                    dequant_q8_u4_to_half(kq, kd, sk2);
                    dequant_q8_u4_to_half(vq, vd, sv2);
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(sk2)[0] = z;
                    reinterpret_cast<uint4*>(sk2)[1] = z;
                    reinterpret_cast<uint4*>(sv2)[0] = z;
                    reinterpret_cast<uint4*>(sv2)[1] = z;
                }
            }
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
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;

    __shared__ float smem_w[kAttendMaxSplits];
    __shared__ float smem_warp_max[kAttendMaxSplits / WARP_SIZE + 1];
    __shared__ int smem_warp_any[kAttendMaxSplits / WARP_SIZE + 1];
    __shared__ float smem_warp_sum[kAttendMaxSplits / WARP_SIZE + 1];
    __shared__ float smem_lse_max;
    __shared__ float smem_inv_denom;
    __shared__ int smem_any;

    // Parallel LSE max + expf + denom reduction across the first `num_splits` (<= 64) threads.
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
        smem_lse_max = gmax;
        smem_any = any;
    }
    __syncthreads();

    if (warp < n_lse_warps) {
        const float w = (has_val && smem_any != 0) ? expf(lse - smem_lse_max) : 0.0f;
        if (valid_split)
            smem_w[tid] = w;
        const float wsum = warp_sum_f32(w);
        if (lane == 0)
            smem_warp_sum[warp] = wsum;
    }
    __syncthreads();

    if (tid == 0) {
        float denom = 0.0f;
        for (int w = 0; w < n_lse_warps; ++w)
            denom += smem_warp_sum[w];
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

} // namespace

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

void qsa_attend_sparse(const float* q, int64_t q_token_stride, int64_t q_head_stride, const void* k_cache,
                       int64_t k_page_stride_bytes, const void* v_cache, int64_t v_page_stride_bytes,
                       const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* out, int64_t n_tokens,
                       int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                       float scale, Workspace ws, cudaStream_t stream, AttendPath path, KvType kv_type) {
    if (n_tokens <= 0)
        return;
    if (n_sel_max <= 0 || page_tokens <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0)
        fatal("qsa_attend_sparse: invalid geometry");
    if (head_dim != 64 && head_dim != 128 && head_dim != 256)
        fatal("qsa_attend_sparse: unsupported head_dim {} (supported: 64, 128, 256)", head_dim);
    if (kv_type != KvType::F16 && kv_type != KvType::Q8_0)
        fatal("qsa_attend_sparse: unsupported kv_type {}", int(kv_type));
    if (((uintptr_t(k_cache) | uintptr_t(v_cache)) & 15u) != 0 || (k_page_stride_bytes & 15) != 0 ||
        (v_page_stride_bytes & 15) != 0)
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
    const auto* kb = static_cast<const uint8_t*>(k_cache);
    const auto* vb = static_cast<const uint8_t*>(v_cache);
    const bool want_tc =
        path == AttendPath::tensor_core || (path == AttendPath::auto_select && n_tokens >= kQsaAttendTcMinTokens);
    // Forcing the tensor-core path on a pre-Ampere device still runs the SIMT kernel: there is no f16 MMA there.
    const bool use_tc = want_tc && qsa_attend_tensor_core_supported();

    if (use_tc) {
        auto launch_tc = [&]<KvType Type>() {
            switch (head_dim) {
            case 64:
                k_qsa_attend_tc<64, Type><<<grid, tc_block, 0, stream>>>(
                    q, q_token_stride, q_head_stride, kb, k_page_stride_bytes, vb, v_page_stride_bytes, sel_pos,
                    sel_count, seq_ids, page_table, page_table_stride, partial_out, partial_lse, out, n_tokens,
                    n_sel_max, page_tokens, n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
                break;
            case 128:
                k_qsa_attend_tc<128, Type><<<grid, tc_block, 0, stream>>>(
                    q, q_token_stride, q_head_stride, kb, k_page_stride_bytes, vb, v_page_stride_bytes, sel_pos,
                    sel_count, seq_ids, page_table, page_table_stride, partial_out, partial_lse, out, n_tokens,
                    n_sel_max, page_tokens, n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
                break;
            case 256:
                k_qsa_attend_tc<256, Type><<<grid, tc_block, 0, stream>>>(
                    q, q_token_stride, q_head_stride, kb, k_page_stride_bytes, vb, v_page_stride_bytes, sel_pos,
                    sel_count, seq_ids, page_table, page_table_stride, partial_out, partial_lse, out, n_tokens,
                    n_sel_max, page_tokens, n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
                break;
            }
        };
        if (kv_type == KvType::F16)
            launch_tc.template operator()<KvType::F16>();
        else
            launch_tc.template operator()<KvType::Q8_0>();
        gpu::check_last_error("qsa_attend_tc");
    } else if (kv_type == KvType::F16) {
        const auto* kh = static_cast<const __half*>(k_cache);
        const auto* vh = static_cast<const __half*>(v_cache);
        const int64_t k_page_stride = k_page_stride_bytes / int64_t(sizeof(__half));
        const int64_t v_page_stride = v_page_stride_bytes / int64_t(sizeof(__half));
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
    } else {
        switch (head_dim) {
        case 64:
            k_qsa_attend_splitk_q8_0<64><<<grid, kAttendBlockSize, 0, stream>>>(
                q, q_token_stride, q_head_stride, kb, k_page_stride_bytes, vb, v_page_stride_bytes, sel_pos, sel_count,
                seq_ids, page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        case 128:
            k_qsa_attend_splitk_q8_0<128><<<grid, kAttendBlockSize, 0, stream>>>(
                q, q_token_stride, q_head_stride, kb, k_page_stride_bytes, vb, v_page_stride_bytes, sel_pos, sel_count,
                seq_ids, page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        case 256:
            k_qsa_attend_splitk_q8_0<256><<<grid, kAttendBlockSize, 0, stream>>>(
                q, q_token_stride, q_head_stride, kb, k_page_stride_bytes, vb, v_page_stride_bytes, sel_pos, sel_count,
                seq_ids, page_table, page_table_stride, partial_out, partial_lse, out, n_tokens, n_sel_max, page_tokens,
                n_q_heads, n_kv_heads, group_size, group_blocks, scale, num_splits);
            break;
        }
        gpu::check_last_error("qsa_attend_splitk_q8_0");
    }

    if (num_splits > 1) {
        const dim3 merge_grid(unsigned(n_tokens), unsigned(n_q_heads), 1);
        const int merge_block = std::min(256, std::max(num_splits, AM_PAD(int(head_dim), WARP_SIZE)));
        k_qsa_merge_splitk<<<merge_grid, merge_block, 0, stream>>>(partial_out, partial_lse, out, n_tokens, n_q_heads,
                                                                   head_dim, num_splits);
        gpu::check_last_error("qsa_merge_splitk");
    }
}


} // namespace am::kernels
