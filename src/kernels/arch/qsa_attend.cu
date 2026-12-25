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

// Two f16 MMAs for one operand split into an f16 hi/lo pair: hi + lo carries the operand to ~2^-22 relative, the
// standard emulated-fp32 GEMM trick. The other operand (K or V) is exactly f16 in memory, so this removes the input
// rounding rather than trading it for a larger one. Both products accumulate into the same fp32 accumulator.
[[maybe_unused]] __device__ __forceinline__ void mma_split_b(mma::tile<16, 8, float>& acc, const mma::tile<16, 8, __half2>& a,
                                            const mma::tile<8, 8, __half2>& b_hi,
                                            const mma::tile<8, 8, __half2>& b_lo) {
    mma::mma(acc, a, b_hi);
    mma::mma(acc, a, b_lo);
}

// Splits an fp32 MMA operand into an f16 hi/lo pair; f16(hi) + f16(lo) reproduces v to ~2^-22 relative.
[[maybe_unused]] __device__ __forceinline__ void split_half(float v, __half& hi, __half& lo) {
    hi = __float2half(v);
    lo = __float2half(v - __half2float(hi));
}

// Ampere+ cp.async 16-byte copy with hardware zero-fill when valid == false (never dereferences src when invalid).
#ifdef CP_ASYNC_AVAILABLE
__device__ __forceinline__ void qsa_cp_async_16(void* dst, const void* src, bool valid) {
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" : : "r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void qsa_cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int kPending>
__device__ __forceinline__ void qsa_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" : : "n"(kPending));
}
#else
[[maybe_unused]] __device__ __forceinline__ void qsa_cp_async_16(void* dst, const void* src, bool valid) {
    *static_cast<uint4*>(dst) = valid ? *static_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
}
[[maybe_unused]] __device__ __forceinline__ void qsa_cp_async_commit() {}
template <int kPending>
[[maybe_unused]] __device__ __forceinline__ void qsa_cp_async_wait() {}
#endif

[[maybe_unused]] __device__ __forceinline__ float qsa_warp_max_f32(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// Tensor-core prompt attention: 32-cell tile walk, 4 active warps (128 threads/CTA), Q hi/lo held in registers across
// the entire loop, +8-half bank-conflict-free shared memory, and cp.async double-buffering overlapping V[tile] with
// QK^T+Softmax and K[tile+1] with PV. Both fp32 operands (Q and softmax probabilities P) are split into f16 hi/lo
// pairs (~2^-22 relative) so precision matches fp64 within < 2e-6 rel-RMS.
template <int HeadDim, KvType Type>
__global__ void __launch_bounds__(kTcBlockSize, 2)
    k_qsa_attend_tc(const float* q, int64_t q_token_stride, int64_t q_head_stride, const uint8_t* k_cache,
                    int64_t k_page_stride_bytes, const uint8_t* v_cache, int64_t v_page_stride_bytes,
                    const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids, const int32_t* page_table,
                    int64_t page_table_stride, float* partial_out, float* partial_lse, float* out, int64_t n_tokens,
                    int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t group_size,
                    int64_t group_blocks, float scale, int num_splits) {
#if __CUDA_ARCH__ < CC_AMPERE
    (void)q, (void)q_token_stride, (void)q_head_stride, (void)k_cache, (void)k_page_stride_bytes, (void)v_cache,
        (void)v_page_stride_bytes, (void)sel_pos, (void)sel_count, (void)seq_ids, (void)page_table,
        (void)page_table_stride, (void)partial_out, (void)partial_lse, (void)out, (void)n_tokens, (void)n_sel_max,
        (void)page_tokens, (void)n_q_heads, (void)n_kv_heads, (void)group_size, (void)group_blocks, (void)scale,
        (void)num_splits;
    NO_DEVICE_CODE;
#else
    static_assert(HeadDim % 64 == 0);
    constexpr int kDimTiles = HeadDim / 16;          // 4, 8, or 16
    constexpr int kHalfDimTiles = kDimTiles / 2;     // 2, 4, or 8 (Q tiles held in registers per warp)
    constexpr int kAccTiles = kDimTiles / kTcWarps;  // 1, 2, or 4 (output tiles per warp)
    constexpr int kDStr = HeadDim + 8;               // +8 halfs -> 16B aligned, 0 ldmatrix bank conflicts
    constexpr int kDH2 = kDStr / 2;
    constexpr int kPStr = kTcTileK + 8;              // 40 halfs -> 16B aligned, 0 ldmatrix bank conflicts
    constexpr int kPH2 = kPStr / 2;
    constexpr int kQkStr = kTcMmaHeads + 4;          // 12 floats -> 0 bank conflicts

    const int64_t tok = int64_t(blockIdx.x);
    const int64_t kv_group = int64_t(blockIdx.y);
    const int64_t kv_head = kv_group / group_blocks;
    const int64_t g_block = kv_group % group_blocks;
    const int split_id = int(blockIdx.z);
    const int64_t g0 = g_block * kTcMmaHeads;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int qk_cell_half = warp >> 1; // 0: cells 0..15, 1: cells 16..31
    const int qk_dim_half = warp & 1;   // 0: dims 0..D/2-1, 1: dims D/2..D-1

    // Double-buffered KV shared memory (reused to stage Q hi/lo once at kernel start before entering the tile loop).
    __shared__ __align__(16) __half s_kv[2][kTcTileK][kDStr];
    __shared__ __align__(16) float s_qk[2][kTcTileK][kQkStr];
    __shared__ __align__(16) __half s_p_hi[kTcMmaHeads][kPStr];
    __shared__ __align__(16) __half s_p_lo[kTcMmaHeads][kPStr];
    __shared__ int32_t s_pp[2][kTcTileK];
    __shared__ int32_t s_off[2][kTcTileK];
    __shared__ float s_alpha[kTcMmaHeads];
    __shared__ float s_m[kTcMmaHeads];
    __shared__ float s_l[kTcMmaHeads];

    // Stage Q hi/lo in s_kv[0][0..7] and s_kv[0][8..15], then load this warp's half of Q permanently into registers.
    for (int i = tid; i < kTcMmaHeads * HeadDim; i += kTcBlockSize) {
        const int g = i / HeadDim;
        const int d = i % HeadDim;
        float v = 0.0f;
        if (g0 + g < group_size)
            v = q[tok * q_token_stride + (kv_head * group_size + g0 + g) * q_head_stride + d];
        split_half(v, s_kv[0][g][d], s_kv[0][kTcMmaHeads + g][d]);
    }
    __syncthreads();

    const auto* kh2 = reinterpret_cast<const __half2*>(s_kv[0]);
    const auto* vh2 = reinterpret_cast<const __half2*>(s_kv[1]);
    const auto* ph2 = reinterpret_cast<const __half2*>(s_p_hi);
    const auto* pl2 = reinterpret_cast<const __half2*>(s_p_lo);

    mma::tile<8, 8, __half2> q_hi_reg[kHalfDimTiles];
    mma::tile<8, 8, __half2> q_lo_reg[kHalfDimTiles];
    const int k_tile_off = qk_dim_half * kHalfDimTiles;
#pragma unroll
    for (int kk = 0; kk < kHalfDimTiles; ++kk) {
        mma::load_ldmatrix(q_hi_reg[kk], kh2 + (k_tile_off + kk) * 8, kDH2);
        mma::load_ldmatrix(q_lo_reg[kk], kh2 + kTcMmaHeads * kDH2 + (k_tile_off + kk) * 8, kDH2);
    }
    __syncthreads();

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t total_sel =
        sel_count != nullptr ? min_i64(max_i64(int64_t(sel_count[tok]), 0), n_sel_max) : n_sel_max;
    const int64_t num_tiles = (total_sel + kTcTileK - 1) / kTcTileK;
    const int64_t tile_begin = (int64_t(split_id) * num_tiles) / int64_t(num_splits);
    const int64_t tile_end = (int64_t(split_id + 1) * num_tiles) / int64_t(num_splits);

    const int32_t* sel_row = sel_pos + tok * n_sel_max;
    const int32_t* pt_row = page_table + int64_t(seq) * page_table_stride;

    auto resolve_meta = [&](int slot, int64_t tile_idx) {
        if (tid < kTcTileK) {
            const int64_t idx = tile_idx * kTcTileK + int64_t(tid);
            const int32_t pos = idx < total_sel ? sel_row[idx] : -1;
            if (pos >= 0) {
                s_pp[slot][tid] = pt_row[int64_t(pos) / page_tokens];
                s_off[slot][tid] = int32_t(int64_t(pos) % page_tokens);
            } else {
                s_pp[slot][tid] = -1;
                s_off[slot][tid] = 0;
            }
        }
    };

    auto issue_kv_load = [&](int buf, int meta_slot, const uint8_t* cache, int64_t page_stride_bytes) {
        if constexpr (Type == KvType::F16) {
            constexpr int kVec4PerRow = HeadDim / 8;
            constexpr int64_t kRowBytes = int64_t(HeadDim) * sizeof(__half);
            for (int c = tid; c < kTcTileK * kVec4PerRow; c += kTcBlockSize) {
                const int ki = c / kVec4PerRow;
                const int vi = c % kVec4PerRow;
                const int32_t pp = s_pp[meta_slot][ki];
                const bool valid = pp >= 0;
                const uint8_t* src = nullptr;
                if (valid) {
                    const int64_t tok_head_off = (int64_t(s_off[meta_slot][ki]) * n_kv_heads + kv_head) * kRowBytes;
                    src = cache + int64_t(pp) * page_stride_bytes + tok_head_off + int64_t(vi) * 16;
                }
                qsa_cp_async_16(&s_kv[buf][ki][vi * 8], src, valid);
            }
            qsa_cp_async_commit();
        } else {
            static_assert(Type == KvType::Q8_0);
            constexpr int kChunksPerRow = HeadDim / 16;
            constexpr int64_t kRowBytes = int64_t(kQ8RowBytes<HeadDim>);
            for (int c = tid; c < kTcTileK * kChunksPerRow; c += kTcBlockSize) {
                const int ki = c / kChunksPerRow;
                const int vi = c % kChunksPerRow;
                const int32_t pp = s_pp[meta_slot][ki];
                __half2* dst2 = reinterpret_cast<__half2*>(s_kv[buf][ki] + vi * 16);
                if (pp >= 0) {
                    const int64_t tok_head_off = (int64_t(s_off[meta_slot][ki]) * n_kv_heads + kv_head) * kRowBytes;
                    const uint8_t* src = cache + int64_t(pp) * page_stride_bytes + tok_head_off;
                    const uint4 qv = reinterpret_cast<const uint4*>(src)[vi];
                    const float d = __half2float(reinterpret_cast<const __half*>(src + HeadDim)[vi >> 1]);
                    dequant_q8_u4_to_half(qv, d, dst2);
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(dst2)[0] = z;
                    reinterpret_cast<uint4*>(dst2)[1] = z;
                }
            }
        }
    };

    mma::tile<16, 8, float> acc[kAccTiles];
    float m_reg[2] = {-1.0e38f, -1.0e38f};
    float l_reg[2] = {0.0f, 0.0f};

    if (tile_begin < tile_end) {
        resolve_meta(0, tile_begin);
        __syncthreads();
        issue_kv_load(0, 0, k_cache, k_page_stride_bytes);
    }

    for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
        const int cur = int((tile - tile_begin) & 1);
        const int nxt = cur ^ 1;

        // Overlap V[tile] gather (into s_kv[1]) with QK^T + Softmax (on s_kv[0]).
        if constexpr (Type == KvType::F16) {
            issue_kv_load(1, cur, v_cache, v_page_stride_bytes);
            if (tile + 1 < tile_end)
                resolve_meta(nxt, tile + 1);
            qsa_cp_async_wait<1>();
            __syncthreads();
        } else {
            if (tile + 1 < tile_end)
                resolve_meta(nxt, tile + 1);
            __syncthreads();
        }

        // QK^T: all 4 warps active (2 cell halves x 2 head-dim halves), Q already in registers.
        {
            mma::tile<16, 8, float> part;
            const __half2* k_base = kh2 + qk_cell_half * 16 * kDH2 + k_tile_off * 8;
#pragma unroll
            for (int kk = 0; kk < kHalfDimTiles; ++kk) {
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

        // Online softmax in fp32: all 4 warps active (2 heads/warp, 1 lane/cell across all 32 cells -> warp-only).
        {
            const bool cell_valid = s_pp[cur][lane] >= 0;
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int h = warp * 2 + hi;
                const bool head_used = g0 + h < group_size;
                const float sc = (s_qk[0][lane][h] + s_qk[1][lane][h]) * scale;
                const float mx = qsa_warp_max_f32(cell_valid ? sc : -1.0e38f);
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
                    const float sum = warp_sum_f32(p);
                    split_half(p, s_p_hi[h][lane], s_p_lo[h][lane]);
                    m_reg[hi] = m_new;
                    l_reg[hi] = l_old * alpha + sum;
                    if (lane == 0)
                        s_alpha[h] = alpha;
                }
            }
        }

        // Make V[tile] and softmax outputs visible, then overlap K[tile + 1] gather (into s_kv[0]) with PV.
        if constexpr (Type == KvType::F16) {
            qsa_cp_async_wait<0>();
            __syncthreads();
            if (tile + 1 < tile_end)
                issue_kv_load(0, nxt, k_cache, k_page_stride_bytes);
        } else {
            issue_kv_load(1, cur, v_cache, v_page_stride_bytes);
            __syncthreads();
        }

        // PV: all 4 warps active, rescale once per 32 cells, accumulate both 16-cell halves of V^T * P.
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
            mma::load_ldmatrix_trans(va0, vh2 + t * 8, kDH2);
            mma_split_b(acc[s], va0, pb_hi0, pb_lo0);
            mma::load_ldmatrix_trans(va1, vh2 + 16 * kDH2 + t * 8, kDH2);
            mma_split_b(acc[s], va1, pb_hi1, pb_lo1);
        }
        __syncthreads();
        if constexpr (Type != KvType::F16) {
            if (tile + 1 < tile_end)
                issue_kv_load(0, nxt, k_cache, k_page_stride_bytes);
        }
    }

    if (lane == 0) {
        s_m[warp * 2] = m_reg[0];
        s_l[warp * 2] = l_reg[0];
        s_m[warp * 2 + 1] = m_reg[1];
        s_l[warp * 2 + 1] = l_reg[1];
    }
    __syncthreads();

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
        const int t = warp + s * kTcWarps;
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
#endif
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
    const dim3 tc_block(unsigned(WARP_SIZE), unsigned(kTcWarps));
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
