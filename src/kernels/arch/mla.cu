// MLA core kernels: interleaved M-RoPE, K-only paged KV append, and IndexPool key pooling.
// Layouts and equations match llama.cpp src/models/hy-v4-flash.cpp at the pinned oracle commit.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/mla.h"
#include "kernels/arch/mla_internal.cuh"
#include "kernels/kv_encode.cuh"
#include "kernels/rope_mrope.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <mutex>

namespace am::kernels {

using namespace mla_detail;

namespace {

constexpr int kMlaRopeBlockSize = 256;
constexpr int kMlaAppendBlockSize = 256;
constexpr int kMlaPoolBlockSize = 256;

// ---------------------------------------------------------------------------------------------------------------------
// 1. mla_rope_interleaved_mrope

__global__ void k_mla_rope_interleaved(const float* __restrict__ x, const int32_t* __restrict__ positions,
                                       float* __restrict__ out, int64_t n_tokens, int64_t n_heads, int64_t head_dim,
                                       int64_t rope_dims, int64_t rope_offset, float theta_scale,
                                       MropeSections sections) {
    const int64_t row = int64_t(blockIdx.x);
    const float* xr = x + row * head_dim;
    float* dr = out + row * head_dim;
    const int64_t half_rope = rope_dims / 2;

    // Stage the rotated slice before any overwrite so x == out is race-free.
    extern __shared__ float stage[];
    for (int64_t i = int64_t(threadIdx.x); i < rope_dims; i += int64_t(blockDim.x))
        stage[i] = xr[rope_offset + i];

    if (dr != xr) {
        for (int64_t i = int64_t(threadIdx.x); i < rope_offset; i += int64_t(blockDim.x))
            dr[i] = xr[i];
        const int64_t tail = head_dim - rope_offset - rope_dims;
        for (int64_t i = int64_t(threadIdx.x); i < tail; i += int64_t(blockDim.x))
            dr[rope_offset + rope_dims + i] = xr[rope_offset + rope_dims + i];
    }
    __syncthreads();

    const int64_t tok = row / n_heads;
    for (int64_t p = int64_t(threadIdx.x); p < half_rope; p += int64_t(blockDim.x)) {
        const int sec = mrope_section_of_pair(int(p), sections);
        const float pos = float(positions[int64_t(sec) * n_tokens + tok]);
        const float theta = pos * powf(theta_scale, float(p));
        const float cos_t = cosf(theta);
        const float sin_t = sinf(theta);
        const float x0 = stage[2 * p];
        const float x1 = stage[2 * p + 1];
        dr[rope_offset + p] = x0 * cos_t - x1 * sin_t;
        dr[rope_offset + p + half_rope] = x0 * sin_t + x1 * cos_t;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. mla_append_kv

template <KvType kType>
__global__ void k_mla_append_kv(const float* __restrict__ kv_cmpr, const float* __restrict__ k_pe,
                                const float* __restrict__ iv, const float* __restrict__ ig,
                                const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
                                const int32_t* __restrict__ page_table, int64_t page_table_stride, void* k_cache,
                                int64_t k_page_stride_bytes, uint16_t* side_raw_cache, int64_t side_raw_page_stride,
                                int64_t page_tokens, int64_t idx_dim, const int32_t* tier_block_to_slot,
                                void* tier_k_vram, int64_t block_tokens, KvHostSlabs host_kv) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t lp = int64_t(cell) / page_tokens;
    const int64_t off = int64_t(cell) % page_tokens;
    const int64_t pp = int64_t(page_table[int64_t(seq) * page_table_stride + lp]);

    constexpr int64_t row_bytes =
        int64_t(kType == KvType::F16 ? mla_detail::kKvRowBytesF16 : mla_detail::kKvRowBytesQ8_0);
    uint8_t* k_row = nullptr;
    if (host_kv.slab_ptrs != nullptr) {
        auto* slab = static_cast<uint8_t*>(host_kv.slab_ptrs[pp >> host_kv.slab_shift]);
        uint8_t* page = slab + (pp & host_kv.slab_mask) * host_kv.page_stride_bytes;
        k_row = page + host_kv.k_off_bytes + off * row_bytes;
    } else if (k_cache != nullptr) {
        k_row = static_cast<uint8_t*>(k_cache) + pp * k_page_stride_bytes + off * row_bytes;
    }

    uint8_t* tier_row = nullptr;
    if (tier_block_to_slot != nullptr && tier_k_vram != nullptr && block_tokens > 0) {
        const int64_t blocks_per_page = page_tokens / block_tokens;
        const int64_t b = pp * blocks_per_page + off / block_tokens;
        const int32_t slot = tier_block_to_slot[b];
        if (slot >= 0) {
            const int64_t tok_in_block = off % block_tokens;
            tier_row = static_cast<uint8_t*>(tier_k_vram) + (int64_t(slot) * block_tokens + tok_in_block) * row_bytes;
        }
    }

    if (k_row != nullptr || tier_row != nullptr) {
        const auto k_value = [&](int64_t d) -> float {
            return d < kKvLoraRank ? kv_cmpr[tok * kKvLoraRank + d] : k_pe[tok * kQkRopeDim + (d - kKvLoraRank)];
        };
        if constexpr (kType == KvType::F16) {
            __half* kh = reinterpret_cast<__half*>(k_row);
            __half* th = reinterpret_cast<__half*>(tier_row);
            for (int64_t d = int64_t(threadIdx.x); d < kQkHeadDim; d += int64_t(blockDim.x)) {
                const __half h = __float2half(k_value(d));
                if (kh != nullptr)
                    kh[d] = h;
                if (th != nullptr)
                    th[d] = h;
            }
        } else {
            const int warp = int(threadIdx.x) / WARP_SIZE;
            const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
            const int n_warps = int(blockDim.x) / WARP_SIZE;
            constexpr int64_t n_groups = kQkHeadDim / kKvQ8GroupSize; // 18
            for (int64_t g = warp; g < n_groups; g += n_warps) {
                const int64_t d = g * kKvQ8GroupSize + lane;
                const kv_encode::Q8Group qg = kv_encode::q8_0_group(k_value(d));
                if (k_row != nullptr)
                    kv_encode::store_q8_0(k_row, kQkHeadDim, g, lane, qg);
                if (tier_row != nullptr)
                    kv_encode::store_q8_0(tier_row, kQkHeadDim, g, lane, qg);
            }
        }
    }

    if (iv != nullptr && ig != nullptr && side_raw_cache != nullptr && idx_dim > 0) {
        __half* dst = reinterpret_cast<__half*>(side_raw_cache) + pp * side_raw_page_stride + off * (2 * idx_dim);
        for (int64_t i = int64_t(threadIdx.x); i < idx_dim; i += int64_t(blockDim.x)) {
            dst[i] = __float2half(iv[tok * idx_dim + i]);
            dst[idx_dim + i] = __float2half(ig[tok * idx_dim + i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. mla_pool_keys

__global__ void k_mla_pool_keys(const __half* __restrict__ raw_cache, int64_t raw_page_stride,
                                const float* __restrict__ comp_norm_gamma, float eps, int64_t rope_dims,
                                float theta_scale, const int32_t* __restrict__ cells,
                                const int32_t* __restrict__ pool_pos, int64_t pool_pos_stride, MropeSections sections,
                                const int32_t* __restrict__ seq_ids, const int32_t* __restrict__ page_table,
                                int64_t page_table_stride, __half* __restrict__ pool_cache, int64_t pool_page_stride,
                                int64_t page_tokens, int64_t idx_dim, int64_t kpool, const float* __restrict__ ape) {
    const int64_t tok = int64_t(blockIdx.x);
    const int32_t cell = cells[tok];
    if (cell < 0 || (int64_t(cell) + 1) % kpool != 0)
        return;

    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t block_id = int64_t(cell) / kpool;
    const int64_t blocks_per_page = page_tokens / kpool;
    const int64_t lp = block_id / blocks_per_page;
    const int64_t bp = block_id % blocks_per_page;
    const int64_t pp = int64_t(page_table[int64_t(seq) * page_table_stride + lp]);
    const int64_t raw_row_width = 2 * idx_dim;
    const __half* raw_base = raw_cache + pp * raw_page_stride + bp * kpool * raw_row_width;
    __half* pool_dst = pool_cache + pp * pool_page_stride + bp * idx_dim;

    extern __shared__ float smem[];
    const int n_warps = int(blockDim.x) / WARP_SIZE;
    float* warp_ss = smem;
    float* normed = smem + n_warps;

    float local_ss = 0.0f;
    for (int64_t d = int64_t(threadIdx.x); d < idx_dim; d += int64_t(blockDim.x)) {
        float max_logit = -FLT_MAX;
        for (int64_t m = 0; m < kpool; ++m) {
            const __half* row = raw_base + m * raw_row_width;
            const float logit = __half2float(row[idx_dim + d]) + ape[m * idx_dim + d];
            max_logit = fmaxf(max_logit, logit);
        }
        float denom = 0.0f;
        for (int64_t m = 0; m < kpool; ++m) {
            const __half* row = raw_base + m * raw_row_width;
            const float logit = __half2float(row[idx_dim + d]) + ape[m * idx_dim + d];
            denom += expf(logit - max_logit);
        }
        const float inv_denom = 1.0f / denom;
        float acc = 0.0f;
        for (int64_t m = 0; m < kpool; ++m) {
            const __half* row = raw_base + m * raw_row_width;
            const float logit = __half2float(row[idx_dim + d]) + ape[m * idx_dim + d];
            acc += expf(logit - max_logit) * inv_denom * __half2float(row[d]);
        }
        normed[d] = acc;
        local_ss += acc * acc;
    }

    local_ss = warp_reduce_sum(local_ss);
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int warp = int(threadIdx.x) / WARP_SIZE;
    if (lane == 0)
        warp_ss[warp] = local_ss;
    __syncthreads();
    if (warp == 0) {
        float total = lane < n_warps ? warp_ss[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0)
            warp_ss[0] = rsqrtf(total / float(idx_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = warp_ss[0];
    for (int64_t d = int64_t(threadIdx.x); d < idx_dim; d += int64_t(blockDim.x)) {
        const float g = comp_norm_gamma != nullptr ? comp_norm_gamma[d] : 1.0f;
        normed[d] *= inv_rms * g;
    }
    __syncthreads();

    const int64_t rope_offset = idx_dim - rope_dims;
    const int64_t half_rope = rope_dims / 2;
    for (int64_t d = int64_t(threadIdx.x); d < rope_offset; d += int64_t(blockDim.x))
        pool_dst[d] = __float2half(normed[d]);
    for (int64_t p = int64_t(threadIdx.x); p < half_rope; p += int64_t(blockDim.x)) {
        const int sec = mrope_section_of_pair(int(p), sections);
        const float pos =
            pool_pos != nullptr ? float(pool_pos[int64_t(sec) * pool_pos_stride + tok]) : float(block_id * kpool);
        const float theta = pos * powf(theta_scale, float(p));
        const float cos_t = cosf(theta);
        const float sin_t = sinf(theta);
        const int64_t i0 = rope_offset + 2 * p;
        const float x0 = normed[i0];
        const float x1 = normed[i0 + 1];
        pool_dst[rope_offset + p] = __float2half(x0 * cos_t - x1 * sin_t);
        pool_dst[rope_offset + p + half_rope] = __float2half(x0 * sin_t + x1 * cos_t);
    }
}

} // namespace

Status mla_init() {
    if (Status s = mla_indexer_init(); !s.ok())
        return s.error();
    if (Status s = mla_detail::mla_tp_init(); !s.ok())
        return s.error();
    if (Status s = mla_detail::mla_attend_init(); !s.ok())
        return s.error();
    static std::once_flag logged;
    std::call_once(
        logged, [] { log_info("kernels: MLA core ops (interleaved M-RoPE, absorbed projections, K append, pool)"); });
    return {};
}

void mla_rope_interleaved_mrope(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                                int64_t head_dim, int64_t rope_dims, int64_t rope_offset, const int32_t* sections,
                                float freq_base, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim <= 0 || (head_dim & 1) != 0)
        fatal("mla_rope_interleaved_mrope: head_dim {} must be positive and even", head_dim);
    if (rope_dims <= 0 || (rope_dims & 1) != 0 || rope_dims > head_dim)
        fatal("mla_rope_interleaved_mrope: rope_dims {} must be even and in (0, {}]", rope_dims, head_dim);
    if (rope_offset < 0 || rope_offset + rope_dims > head_dim)
        fatal("mla_rope_interleaved_mrope: rope_offset {} with rope_dims {} exceeds head_dim {}", rope_offset,
              rope_dims, head_dim);
    if (!(freq_base > 0.0f) || !std::isfinite(freq_base))
        fatal("mla_rope_interleaved_mrope: freq_base {} must be positive", freq_base);
    if (positions == nullptr || sections == nullptr || x == nullptr || out == nullptr)
        fatal("mla_rope_interleaved_mrope: x, positions, sections and out are required");
    const MropeSections sec{sections[0], sections[1], sections[2], sections[3]};
    if (sec.t < 0 || sec.y < 0 || sec.x < 0 || sec.z < 0 || sec.t + sec.y + sec.x + sec.z != rope_dims / 2)
        fatal("mla_rope_interleaved_mrope: sections {{ {}, {}, {}, {} }} must be non-negative and sum to rope_dims / 2 "
              "({})",
              sec.t, sec.y, sec.x, sec.z, rope_dims / 2);
    const int64_t n_rows = n_tokens * n_heads;
    if (n_rows > int64_t(UINT32_MAX))
        fatal("mla_rope_interleaved_mrope: row count {} exceeds the grid limit", n_rows);
    const size_t smem = size_t(rope_dims) * sizeof(float);
    if (smem > gpu::current_device_info().smem_per_block)
        fatal("mla_rope_interleaved_mrope: rope_dims {} needs {} B shared memory, device allows {} B per block",
              rope_dims, smem, gpu::current_device_info().smem_per_block);
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dims));
    k_mla_rope_interleaved<<<unsigned(n_rows), kMlaRopeBlockSize, smem, stream>>>(
        x, positions, out, n_tokens, n_heads, head_dim, rope_dims, rope_offset, theta_scale, sec);
    gpu::check_last_error("mla_rope_interleaved_mrope");
}

void mla_append_kv(const float* kv_cmpr, const float* k_pe, const float* iv, const float* ig, const int32_t* cells,
                   const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, void* k_cache,
                   int64_t k_page_stride_bytes, uint16_t* side_raw_cache, int64_t side_raw_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t idx_dim, KvType kv_type, cudaStream_t stream,
                   const int32_t* tier_block_to_slot, void* tier_k_vram, int64_t block_tokens, KvHostSlabs host_kv) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0)
        fatal("mla_append_kv: page_tokens {} must be positive", page_tokens);
    if (kv_type != KvType::F16 && kv_type != KvType::Q8_0)
        fatal("mla_append_kv: unsupported kv_type {}", int(kv_type));
    const int64_t row_bytes = int64_t(mla_detail::kv_row_bytes(kv_type));

    const bool has_tier = tier_block_to_slot != nullptr || tier_k_vram != nullptr;
    if (has_tier) {
        if (tier_block_to_slot == nullptr || tier_k_vram == nullptr)
            fatal("mla_append_kv: tier_block_to_slot and tier_k_vram must be set together");
        if (block_tokens <= 0 || page_tokens % block_tokens != 0)
            fatal("mla_append_kv: tier block_tokens {} must be positive and divide page_tokens {}", block_tokens,
                  page_tokens);
    }
    if (host_kv.slab_ptrs != nullptr) {
        if (host_kv.page_stride_bytes <= 0 || host_kv.k_off_bytes < 0)
            fatal("mla_append_kv: invalid host slab geometry page_stride_bytes={} k_off_bytes={}",
                  host_kv.page_stride_bytes, host_kv.k_off_bytes);
        if ((host_kv.page_stride_bytes & 1) != 0 || (host_kv.k_off_bytes & 1) != 0)
            fatal("mla_append_kv: host slab page_stride_bytes {} and k_off_bytes {} must be 2-byte aligned",
                  host_kv.page_stride_bytes, host_kv.k_off_bytes);
        const int64_t k_end = host_kv.k_off_bytes + page_tokens * row_bytes;
        if (host_kv.page_stride_bytes < k_end)
            fatal("mla_append_kv: host slab page_stride_bytes {} is smaller than k_off_bytes + page_tokens * "
                  "row_bytes ({})",
                  host_kv.page_stride_bytes, k_end);
        if (host_kv.slab_shift < 0 || host_kv.slab_shift >= 63 || host_kv.slab_mask < 0)
            fatal("mla_append_kv: invalid host slab shift {} mask {}", host_kv.slab_shift, host_kv.slab_mask);
    }

    const bool has_k = host_kv.slab_ptrs != nullptr || k_cache != nullptr || has_tier;
    const bool has_side = iv != nullptr && ig != nullptr && side_raw_cache != nullptr && idx_dim > 0;
    if (!has_k && !has_side)
        return;
    if (cells == nullptr || page_table == nullptr)
        fatal("mla_append_kv: cells and page_table are required");
    if (page_table_stride <= 0)
        fatal("mla_append_kv: page_table_stride {} must be positive", page_table_stride);

    if (has_k) {
        if (kv_cmpr == nullptr || k_pe == nullptr)
            fatal("mla_append_kv: kv_cmpr and k_pe are required for the KV write");
        if (k_cache != nullptr && host_kv.slab_ptrs == nullptr) {
            if (k_page_stride_bytes < page_tokens * row_bytes)
                fatal("mla_append_kv: k_page_stride_bytes {} is smaller than page_tokens * row_bytes ({})",
                      k_page_stride_bytes, page_tokens * row_bytes);
            if ((k_page_stride_bytes & 1) != 0)
                fatal("mla_append_kv: k_page_stride_bytes {} must be 2-byte aligned", k_page_stride_bytes);
        }
    }
    if (iv != nullptr && ig != nullptr && side_raw_cache != nullptr && idx_dim > 0) {
        const int64_t need = page_tokens * 2 * idx_dim;
        if (side_raw_page_stride < need)
            fatal("mla_append_kv: side_raw_page_stride {} is smaller than page_tokens * 2 * idx_dim ({})",
                  side_raw_page_stride, need);
    }
    if (n_tokens > int64_t(UINT32_MAX))
        fatal("mla_append_kv: n_tokens {} exceeds the grid limit", n_tokens);

    const dim3 grid(unsigned(n_tokens), 1, 1);
    if (kv_type == KvType::F16)
        k_mla_append_kv<KvType::F16><<<grid, kMlaAppendBlockSize, 0, stream>>>(
            kv_cmpr, k_pe, iv, ig, cells, seq_ids, page_table, page_table_stride, k_cache, k_page_stride_bytes,
            side_raw_cache, side_raw_page_stride, page_tokens, idx_dim, tier_block_to_slot, tier_k_vram, block_tokens,
            host_kv);
    else
        k_mla_append_kv<KvType::Q8_0><<<grid, kMlaAppendBlockSize, 0, stream>>>(
            kv_cmpr, k_pe, iv, ig, cells, seq_ids, page_table, page_table_stride, k_cache, k_page_stride_bytes,
            side_raw_cache, side_raw_page_stride, page_tokens, idx_dim, tier_block_to_slot, tier_k_vram, block_tokens,
            host_kv);
    gpu::check_last_error("mla_append_kv");
}

void mla_pool_keys(const uint16_t* side_raw_cache, int64_t side_raw_page_stride, const float* comp_norm_gamma,
                   float eps, int64_t rope_dims, float freq_base, const int32_t* cells, const int32_t* pool_pos,
                   int64_t pool_pos_stride, const int32_t* sections, const int32_t* seq_ids, const int32_t* page_table,
                   int64_t page_table_stride, uint16_t* side_pool_cache, int64_t side_pool_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t idx_dim, int64_t kpool, const float* ape,
                   cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (page_tokens <= 0 || idx_dim <= 0 || kpool <= 0 || page_tokens % kpool != 0)
        fatal("mla_pool_keys: invalid geometry page_tokens={} idx_dim={} kpool={}", page_tokens, idx_dim, kpool);
    if (rope_dims <= 0 || (rope_dims & 1) != 0 || rope_dims > idx_dim)
        fatal("mla_pool_keys: rope_dims {} must be even and in (0, {}]", rope_dims, idx_dim);
    if (!(freq_base > 0.0f) || !std::isfinite(freq_base))
        fatal("mla_pool_keys: freq_base {} must be positive", freq_base);
    if (!(eps >= 0.0f) || !std::isfinite(eps))
        fatal("mla_pool_keys: eps {} must be finite and non-negative", eps);
    if (side_raw_cache == nullptr || side_pool_cache == nullptr || cells == nullptr || page_table == nullptr ||
        ape == nullptr || sections == nullptr)
        fatal("mla_pool_keys: side_raw_cache, side_pool_cache, cells, page_table, ape and sections are required");
    if (page_table_stride <= 0)
        fatal("mla_pool_keys: page_table_stride {} must be positive", page_table_stride);
    if (pool_pos != nullptr && pool_pos_stride <= 0)
        fatal("mla_pool_keys: pool_pos_stride {} must be positive when pool_pos is set", pool_pos_stride);
    const MropeSections sec{sections[0], sections[1], sections[2], sections[3]};
    if (sec.t < 0 || sec.y < 0 || sec.x < 0 || sec.z < 0 || sec.t + sec.y + sec.x + sec.z != rope_dims / 2)
        fatal("mla_pool_keys: sections {{ {}, {}, {}, {} }} must be non-negative and sum to rope_dims / 2 ({})", sec.t,
              sec.y, sec.x, sec.z, rope_dims / 2);

    const int64_t need_raw = page_tokens * 2 * idx_dim;
    if (side_raw_page_stride < need_raw)
        fatal("mla_pool_keys: side_raw_page_stride {} is smaller than page_tokens * 2 * idx_dim ({})",
              side_raw_page_stride, need_raw);
    const int64_t need_pool = (page_tokens / kpool) * idx_dim;
    if (side_pool_page_stride < need_pool)
        fatal("mla_pool_keys: side_pool_page_stride {} is smaller than (page_tokens / kpool) * idx_dim ({})",
              side_pool_page_stride, need_pool);
    if (n_tokens > int64_t(UINT32_MAX))
        fatal("mla_pool_keys: n_tokens {} exceeds the grid limit", n_tokens);
    if (idx_dim > int64_t(INT32_MAX))
        fatal("mla_pool_keys: idx_dim {} exceeds the int32 range", idx_dim);

    const int block_x = std::min(kMlaPoolBlockSize, AM_PAD(int(idx_dim), WARP_SIZE));
    const int n_warps = block_x / WARP_SIZE;
    const size_t smem = size_t(n_warps + idx_dim) * sizeof(float);
    if (smem > gpu::current_device_info().smem_per_block)
        fatal("mla_pool_keys: idx_dim {} needs {} B shared memory, device allows {} B per block", idx_dim, smem,
              gpu::current_device_info().smem_per_block);
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dims));
    k_mla_pool_keys<<<unsigned(n_tokens), block_x, smem, stream>>>(
        reinterpret_cast<const __half*>(side_raw_cache), side_raw_page_stride, comp_norm_gamma, eps, rope_dims,
        theta_scale, cells, pool_pos, pool_pos_stride, sec, seq_ids, page_table, page_table_stride,
        reinterpret_cast<__half*>(side_pool_cache), side_pool_page_stride, page_tokens, idx_dim, kpool, ape);
    gpu::check_last_error("mla_pool_keys");
}

} // namespace am::kernels
