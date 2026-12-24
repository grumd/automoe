// KV RAM tier: a block cache in VRAM over pinned host K/V (resolve plan + fetch, layer staging, page invalidation).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/kv_tier.h"
#include "kernels/quant/common.cuh"

#include <algorithm>

namespace am::kernels {

namespace {

constexpr int kPlanThreads = 512;
constexpr int kPlanWarps = kPlanThreads / WARP_SIZE;
constexpr int kFetchThreads = 256;
constexpr int kStageUnroll = 4;
constexpr int64_t kStageChunkWords = int64_t(kFetchThreads) * kStageUnroll; // 1024 uint4 = 16 KiB per K/V slab

__global__ void __launch_bounds__(kPlanThreads)
    k_kv_tier_plan(const int32_t* __restrict__ sel_pos, const int32_t* __restrict__ seq_ids,
                   const int32_t* __restrict__ page_table, int64_t page_table_stride,
                   int32_t* __restrict__ block_to_slot, int32_t* __restrict__ slot_block,
                   int32_t* __restrict__ slot_stamp, int32_t* __restrict__ slot_ref, int32_t* __restrict__ ctl,
                   int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot,
                   int32_t* __restrict__ sel_pos_cache, int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens,
                   int64_t block_tokens, int64_t n_cache_slots) {
    __shared__ int32_t s_nmiss;
    __shared__ int32_t s_epoch;
    __shared__ int32_t s_hand;
    __shared__ int32_t s_found;
    __shared__ int32_t s_warp_cnt[kPlanWarps];
    __shared__ int32_t s_pass_total;
    __shared__ int32_t s_last_tid;

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_nmiss = 0;
        s_epoch = ctl[0] + 1;
        ctl[0] = s_epoch;
        s_hand = ctl[1];
        s_found = 0;
    }
    __syncthreads();
    const int32_t epoch = s_epoch;
    const int64_t blocks_per_page = page_tokens / block_tokens;

    // 1. Lookup every selected block once; stamp hits and claim misses once.
    // Contiguous positions within the same block (the common output of qsa_indexer_select) are deduplicated inline.
    for (int64_t r = 0; r < n_tokens; ++r) {
        const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[r]) : 0;
        const int32_t* row = sel_pos + r * n_sel_max;
        for (int64_t i = tid; i < n_sel_max; i += kPlanThreads) {
            const int32_t pos = row[i];
            if (pos < 0)
                continue;
            if (i > 0) {
                const int32_t prev = row[i - 1];
                if (prev >= 0 && (prev / int32_t(block_tokens)) == (pos / int32_t(block_tokens)))
                    continue;
            }
            const int64_t pp = int64_t(page_table[seq * page_table_stride + pos / page_tokens]);
            const int64_t b = pp * blocks_per_page + (pos % page_tokens) / block_tokens;
            const int32_t s = block_to_slot[b];
            if (s >= 0) {
                slot_stamp[s] = epoch;
                slot_ref[s] = 1;
            } else if (s == -1) {
                if (atomicCAS(&block_to_slot[b], -1, -2) == -1) {
                    const int32_t m = atomicAdd(&s_nmiss, 1);
                    if (m < int32_t(n_cache_slots))
                        miss_block[m] = int32_t(b);
                }
            }
        }
    }
    __syncthreads();

    const int32_t nmiss = min(s_nmiss, int32_t(n_cache_slots));

    // 2. Parallel CLOCK sweep across all 512 threads (coalesced 512-slot windows).
    if (nmiss > 0) {
        const int32_t n_slots = int32_t(n_cache_slots);
        const int32_t step_slots = min(kPlanThreads, n_slots);
        const int32_t max_passes = 2 * ((n_slots + step_slots - 1) / step_slots) + 2;
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const unsigned lane_mask_lt = (1u << lane) - 1u;

        for (int32_t pass = 0; pass < max_passes && s_found < nmiss; ++pass) {
            const int32_t hand = s_hand;
            const bool active = tid < step_slots;
            int32_t s = active ? (hand + tid) : 0;
            if (s >= n_slots)
                s -= n_slots;
            const bool pinned = active && (slot_stamp[s] == epoch);
            const bool evictable = active && !pinned && (slot_ref[s] == 0);

            const unsigned mask = __ballot_sync(0xFFFFFFFFu, evictable);
            const int32_t in_warp_rank = int32_t(__popc(mask & lane_mask_lt));
            if (lane == 0)
                s_warp_cnt[warp_id] = int32_t(__popc(mask));
            __syncthreads();

            if (tid == 0) {
                int32_t sum = 0;
                for (int w = 0; w < kPlanWarps; ++w) {
                    const int32_t c = s_warp_cnt[w];
                    s_warp_cnt[w] = sum;
                    sum += c;
                }
                s_pass_total = sum;
                s_last_tid = step_slots;
            }
            __syncthreads();

            const int32_t need = nmiss - s_found;
            const int32_t rank = s_warp_cnt[warp_id] + in_warp_rank;
            if (evictable && rank < need) {
                const int32_t m = s_found + rank;
                const int32_t old_b = slot_block[s];
                if (old_b >= 0)
                    block_to_slot[old_b] = -1;
                const int32_t b = miss_block[m];
                block_to_slot[b] = s;
                slot_block[s] = b;
                slot_stamp[s] = epoch;
                slot_ref[s] = 1;
                miss_slot[m] = s;
                if (rank == need - 1)
                    s_last_tid = tid + 1;
            }
            __syncthreads();

            if (active && tid < s_last_tid && !pinned && !evictable)
                slot_ref[s] = 0;

            if (tid == 0) {
                s_found += min(need, s_pass_total);
                int32_t next_hand = hand + s_last_tid;
                if (next_hand >= n_slots)
                    next_hand -= n_slots;
                s_hand = next_hand;
            }
            __syncthreads();
        }

        // Release any unclaimed misses back to -1 (only reachable if unique selected blocks > n_cache_slots).
        for (int32_t m = s_found + tid; m < nmiss; m += kPlanThreads)
            block_to_slot[miss_block[m]] = -1;
        __syncthreads();
    }

    if (tid == 0) {
        ctl[1] = s_hand;
        ctl[2] = s_found;
    }

    // 3. Rewrite selection into flat VRAM cache token positions.
    for (int64_t r = 0; r < n_tokens; ++r) {
        const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[r]) : 0;
        const int32_t* row = sel_pos + r * n_sel_max;
        int32_t* dst = sel_pos_cache + r * n_sel_max;
        for (int64_t i = tid; i < n_sel_max; i += kPlanThreads) {
            const int32_t pos = row[i];
            if (pos < 0) {
                dst[i] = -1;
            } else {
                const int64_t pp = int64_t(page_table[seq * page_table_stride + pos / page_tokens]);
                const int64_t b = pp * blocks_per_page + (pos % page_tokens) / block_tokens;
                const int32_t s = block_to_slot[b];
                dst[i] = s >= 0 ? (s * int32_t(block_tokens) + (pos % int32_t(block_tokens))) : -1;
            }
        }
    }
}

constexpr int kFetchBlockThreads = 128;

__device__ __forceinline__ const uint8_t* slab_page_ptr(const KvHostSlabs& host, int64_t pp, int64_t field_off) {
    const auto* slab = static_cast<const uint8_t*>(host.slab_ptrs[pp >> host.slab_shift]);
    return slab + (pp & host.slab_mask) * host.page_stride_bytes + field_off;
}

// Multi-CTA vectorized H2D fetch of missed blocks across all SMs (4 CTAs/SM for high PCIe concurrency).
__global__ void __launch_bounds__(kFetchBlockThreads)
    k_kv_tier_fetch(KvHostSlabs host, const int32_t* __restrict__ ctl, const int32_t* __restrict__ miss_block,
                    const int32_t* __restrict__ miss_slot, uint8_t* __restrict__ k_vram, uint8_t* __restrict__ v_vram,
                    int64_t blocks_per_page, int64_t block_bytes) {
    const int32_t nmiss = ctl[2];
    if (nmiss <= 0)
        return;
    const int64_t block_u4 = block_bytes / 16;
    if (host.v_aliases_k) {
        for (int32_t m = int32_t(blockIdx.x); m < nmiss; m += int32_t(gridDim.x)) {
            const int64_t b = int64_t(miss_block[m]);
            const int64_t s = int64_t(miss_slot[m]);
            const int64_t pp = b / blocks_per_page;
            const int64_t bi = b % blocks_per_page;
            const auto* ks4 =
                reinterpret_cast<const uint4*>(slab_page_ptr(host, pp, host.k_off_bytes) + bi * block_bytes);
            auto* kd4 = reinterpret_cast<uint4*>(k_vram + s * block_bytes);
            for (int64_t off = int64_t(threadIdx.x); off < block_u4; off += kFetchBlockThreads)
                kd4[off] = ks4[off];
        }
        return;
    }
    for (int32_t m = int32_t(blockIdx.x); m < nmiss; m += int32_t(gridDim.x)) {
        const int64_t b = int64_t(miss_block[m]);
        const int64_t s = int64_t(miss_slot[m]);
        const int64_t pp = b / blocks_per_page;
        const int64_t bi = b % blocks_per_page;
        const auto* ks4 = reinterpret_cast<const uint4*>(slab_page_ptr(host, pp, host.k_off_bytes) + bi * block_bytes);
        const auto* vs4 = reinterpret_cast<const uint4*>(slab_page_ptr(host, pp, host.v_off_bytes) + bi * block_bytes);
        auto* kd4 = reinterpret_cast<uint4*>(k_vram + s * block_bytes);
        auto* vd4 = reinterpret_cast<uint4*>(v_vram + s * block_bytes);
        if (block_u4 == 2 * kFetchBlockThreads) {
            // Fast unrolled path for 4 KiB K + 4 KiB V blocks: 4 independent uint4 loads.
            const int64_t o0 = int64_t(threadIdx.x);
            const int64_t o1 = o0 + kFetchBlockThreads;
            const uint4 k0 = ks4[o0];
            const uint4 k1 = ks4[o1];
            const uint4 v0 = vs4[o0];
            const uint4 v1 = vs4[o1];
            kd4[o0] = k0;
            kd4[o1] = k1;
            vd4[o0] = v0;
            vd4[o1] = v1;
        } else {
            for (int64_t off = int64_t(threadIdx.x); off < block_u4; off += kFetchBlockThreads) {
                const uint4 kv = ks4[off];
                const uint4 vv = vs4[off];
                kd4[off] = kv;
                vd4[off] = vv;
            }
        }
    }
}

// Multi-CTA unrolled H2D staging of `n_pages` of one layer from pinned host RAM into a contiguous VRAM staging buffer.
__global__ void __launch_bounds__(kFetchThreads)
    k_kv_tier_stage_layer(KvHostSlabs host, uint8_t* __restrict__ stage_k, uint8_t* __restrict__ stage_v,
                          int64_t stage_page_stride_bytes, int64_t n_pages, int64_t page_u4, int64_t chunks_per_page) {
    const int64_t total_chunks = n_pages * chunks_per_page;
    if (host.v_aliases_k) {
        for (int64_t c = int64_t(blockIdx.x); c < total_chunks; c += int64_t(gridDim.x)) {
            const int64_t p = c / chunks_per_page;
            const int64_t chunk = c % chunks_per_page;
            const auto* ks4 = reinterpret_cast<const uint4*>(slab_page_ptr(host, p, host.k_off_bytes));
            auto* kd4 = reinterpret_cast<uint4*>(stage_k + p * stage_page_stride_bytes);
            const int64_t w0 = chunk * kStageChunkWords + int64_t(threadIdx.x);
#pragma unroll
            for (int k = 0; k < kStageUnroll; ++k) {
                const int64_t w = w0 + int64_t(k) * kFetchThreads;
                if (w < page_u4)
                    kd4[w] = ks4[w];
            }
        }
        return;
    }
    for (int64_t c = int64_t(blockIdx.x); c < total_chunks; c += int64_t(gridDim.x)) {
        const int64_t p = c / chunks_per_page;
        const int64_t chunk = c % chunks_per_page;
        const auto* ks4 = reinterpret_cast<const uint4*>(slab_page_ptr(host, p, host.k_off_bytes));
        const auto* vs4 = reinterpret_cast<const uint4*>(slab_page_ptr(host, p, host.v_off_bytes));
        auto* kd4 = reinterpret_cast<uint4*>(stage_k + p * stage_page_stride_bytes);
        auto* vd4 = reinterpret_cast<uint4*>(stage_v + p * stage_page_stride_bytes);
        const int64_t w0 = chunk * kStageChunkWords + int64_t(threadIdx.x);
        uint4 kv[kStageUnroll];
        uint4 vv[kStageUnroll];
#pragma unroll
        for (int k = 0; k < kStageUnroll; ++k) {
            const int64_t w = w0 + int64_t(k) * kFetchThreads;
            if (w < page_u4) {
                kv[k] = ks4[w];
                vv[k] = vs4[w];
            }
        }
#pragma unroll
        for (int k = 0; k < kStageUnroll; ++k) {
            const int64_t w = w0 + int64_t(k) * kFetchThreads;
            if (w < page_u4) {
                kd4[w] = kv[k];
                vd4[w] = vv[k];
            }
        }
    }
}

__global__ void k_kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* __restrict__ block_to_slot,
                                          int32_t* __restrict__ slot_block) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= blocks_per_page)
        return;
    const int64_t b = int64_t(page) * blocks_per_page + i;
    const int32_t s = block_to_slot[b];
    if (s >= 0) {
        block_to_slot[b] = -1;
        slot_block[s] = -1;
    }
}

} // namespace

void kv_tier_resolve(KvHostSlabs host, const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                     int64_t page_table_stride, int32_t* block_to_slot, int32_t* slot_block, int32_t* slot_stamp,
                     int32_t* slot_ref, int32_t* ctl, int32_t* miss_block, int32_t* miss_slot, void* k_vram,
                     void* v_vram, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens,
                     int64_t block_tokens, int64_t n_cache_slots, int64_t n_kv_heads, int64_t kv_row_bytes,
                     cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (host.slab_ptrs == nullptr || host.page_stride_bytes <= 0)
        fatal("kv_tier_resolve: invalid KvHostSlabs");
    if (page_tokens <= 0 || block_tokens <= 0 || page_tokens % block_tokens != 0)
        fatal("kv_tier_resolve: invalid page_tokens ({}) or block_tokens ({})", page_tokens, block_tokens);
    const int64_t blocks_per_page = page_tokens / block_tokens;
    const int64_t block_bytes = block_tokens * n_kv_heads * kv_row_bytes;
    if ((block_bytes & 15) != 0)
        fatal("kv_tier_resolve: block_bytes ({}) must be 16-byte aligned", block_bytes);

    k_kv_tier_plan<<<1, kPlanThreads, 0, stream>>>(
        sel_pos, seq_ids, page_table, page_table_stride, block_to_slot, slot_block, slot_stamp, slot_ref, ctl,
        miss_block, miss_slot, sel_pos_cache, n_tokens, n_sel_max, page_tokens, block_tokens, n_cache_slots);
    gpu::check_last_error("kv_tier_plan");

    const int n_ctas = std::max(1, gpu::current_device_info().sm_count) * 4;
    k_kv_tier_fetch<<<unsigned(n_ctas), kFetchBlockThreads, 0, stream>>>(
        host, ctl, miss_block, miss_slot, static_cast<uint8_t*>(k_vram), static_cast<uint8_t*>(v_vram), blocks_per_page,
        block_bytes);
    gpu::check_last_error("kv_tier_fetch");
}

void kv_tier_stage_layer(KvHostSlabs host, void* stage_k, void* stage_v, int64_t stage_page_stride_bytes,
                         int64_t n_pages, int64_t page_tokens, int64_t n_kv_heads, int64_t kv_row_bytes,
                         cudaStream_t stream) {
    if (n_pages <= 0)
        return;
    if (host.slab_ptrs == nullptr || host.page_stride_bytes <= 0)
        fatal("kv_tier_stage_layer: invalid KvHostSlabs");
    const int64_t page_bytes = page_tokens * n_kv_heads * kv_row_bytes;
    if ((page_bytes & 15) != 0)
        fatal("kv_tier_stage_layer: page_bytes ({}) must be 16-byte aligned", page_bytes);
    const int64_t page_u4 = page_bytes / 16;
    const int64_t chunks_per_page = (page_u4 + kStageChunkWords - 1) / kStageChunkWords;
    const int64_t total_chunks = n_pages * chunks_per_page;
    const int sm_count = std::max(1, gpu::current_device_info().sm_count);
    const unsigned n_ctas = unsigned(std::min<int64_t>(total_chunks, int64_t(sm_count) * 2));
    k_kv_tier_stage_layer<<<n_ctas, kFetchThreads, 0, stream>>>(
        host, static_cast<uint8_t*>(stage_k), static_cast<uint8_t*>(stage_v), stage_page_stride_bytes, n_pages, page_u4,
        chunks_per_page);
    gpu::check_last_error("kv_tier_stage_layer");
}

void kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* block_to_slot, int32_t* slot_block,
                             cudaStream_t stream) {
    if (page < 0 || blocks_per_page <= 0)
        return;
    const unsigned blocks = unsigned((blocks_per_page + 127) / 128);
    k_kv_tier_invalidate_page<<<blocks, 128, 0, stream>>>(page, blocks_per_page, block_to_slot, slot_block);
    gpu::check_last_error("kv_tier_invalidate_page");
}

} // namespace am::kernels
