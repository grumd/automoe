#include "kernels/arch/qsa_internal.cuh"

namespace am::kernels {

using namespace qsa_detail;

namespace {

__global__ void k_kv_tier_mirror(const uint16_t* __restrict__ k_host, int64_t k_page_stride,
                                 const uint16_t* __restrict__ v_host, int64_t v_page_stride,
                                 const int32_t* __restrict__ cells, const int32_t* __restrict__ seq_ids,
                                 const int32_t* __restrict__ page_table, int64_t page_table_stride,
                                 const int32_t* __restrict__ block_to_slot, uint16_t* __restrict__ k_vram,
                                 uint16_t* __restrict__ v_vram, int64_t page_tokens, int64_t compress_ratio,
                                 int64_t tok_elems) {
    const int64_t t = int64_t(blockIdx.x);
    const int64_t cell = int64_t(cells[t]);
    const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[t]) : 0;
    const int64_t lp = cell / page_tokens;
    const int64_t in_page = cell % page_tokens;
    const int64_t pp = int64_t(page_table[seq * page_table_stride + lp]);
    const int64_t blocks_per_page = page_tokens / compress_ratio;
    const int64_t b = pp * blocks_per_page + in_page / compress_ratio;
    const int32_t slot = block_to_slot[b];
    if (slot < 0)
        return;
    const int64_t tok_in_block = in_page % compress_ratio;
    const uint16_t* ks = k_host + pp * k_page_stride + in_page * tok_elems;
    const uint16_t* vs = v_host + pp * v_page_stride + in_page * tok_elems;
    uint16_t* kd = k_vram + (int64_t(slot) * compress_ratio + tok_in_block) * tok_elems;
    uint16_t* vd = v_vram + (int64_t(slot) * compress_ratio + tok_in_block) * tok_elems;
    const int64_t n_u4 = tok_elems / 8;
    const auto* ks4 = reinterpret_cast<const uint4*>(ks);
    const auto* vs4 = reinterpret_cast<const uint4*>(vs);
    auto* kd4 = reinterpret_cast<uint4*>(kd);
    auto* vd4 = reinterpret_cast<uint4*>(vd);
    for (int64_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        kd4[i] = ks4[i];
        vd4[i] = vs4[i];
    }
}

__global__ void k_kv_tier_resolve(
    const uint16_t* __restrict__ k_host, int64_t k_page_stride, const uint16_t* __restrict__ v_host,
    int64_t v_page_stride, const int32_t* __restrict__ sel_pos, const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ page_table, int64_t page_table_stride, int32_t* __restrict__ block_to_slot,
    int32_t* __restrict__ slot_block, int32_t* __restrict__ slot_stamp, int32_t* __restrict__ slot_ref,
    int32_t* __restrict__ ctl, int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot,
    uint16_t* __restrict__ k_vram, uint16_t* __restrict__ v_vram, int32_t* __restrict__ sel_pos_cache, int64_t n_tokens,
    int64_t n_sel_max, int64_t page_tokens, int64_t compress_ratio, int64_t n_cache_slots, int64_t tok_elems) {
    __shared__ int32_t s_nmiss;
    __shared__ int32_t s_epoch;
    if (threadIdx.x == 0) {
        s_nmiss = 0;
        s_epoch = ctl[0] + 1;
        ctl[0] = s_epoch;
    }
    __syncthreads();
    const int32_t epoch = s_epoch;
    const int64_t blocks_per_page = page_tokens / compress_ratio;

    // 1. Lookup every selected block; stamp hits and claim misses once.
    for (int64_t r = 0; r < n_tokens; ++r) {
        const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[r]) : 0;
        const int32_t* row = sel_pos + r * n_sel_max;
        for (int64_t i = threadIdx.x; i < n_sel_max; i += blockDim.x) {
            const int32_t pos = row[i];
            if (pos < 0)
                continue;
            const int64_t pp = int64_t(page_table[seq * page_table_stride + pos / page_tokens]);
            const int64_t b = pp * blocks_per_page + (pos % page_tokens) / compress_ratio;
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
    // 2. CLOCK sweep for victims (thread 0, only when misses > 0).
    if (nmiss > 0 && threadIdx.x == 0) {
        int32_t hand = ctl[1];
        for (int32_t m = 0; m < nmiss; ++m) {
            int32_t victim = -1;
            for (int64_t tries = 0; tries < 2 * n_cache_slots + 1; ++tries) {
                const int32_t h = hand;
                hand = (h + 1 < int32_t(n_cache_slots)) ? (h + 1) : 0;
                if (slot_stamp[h] == epoch)
                    continue;
                if (slot_ref[h] == 0) {
                    victim = h;
                    break;
                }
                slot_ref[h] = 0;
            }
            if (victim < 0) {
                victim = hand;
                hand = (hand + 1 < int32_t(n_cache_slots)) ? (hand + 1) : 0;
            }
            const int32_t old_b = slot_block[victim];
            if (old_b >= 0)
                block_to_slot[old_b] = -1;
            const int32_t b = miss_block[m];
            block_to_slot[b] = victim;
            slot_block[victim] = b;
            slot_stamp[victim] = epoch;
            slot_ref[victim] = 1;
            miss_slot[m] = victim;
        }
        ctl[1] = hand;
    }
    __syncthreads();

    // 3. Vectorized zero-copy H2D fetch of missed 4-token blocks.
    if (nmiss > 0) {
        const int64_t block_elems = compress_ratio * tok_elems;
        const int64_t block_u4 = block_elems / 8;
        const int64_t total_u4 = int64_t(nmiss) * block_u4;
        for (int64_t idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
            const int64_t m = idx / block_u4;
            const int64_t off = idx % block_u4;
            const int64_t b = int64_t(miss_block[m]);
            const int64_t s = int64_t(miss_slot[m]);
            const int64_t pp = b / blocks_per_page;
            const int64_t bi = b % blocks_per_page;
            const auto* ks4 = reinterpret_cast<const uint4*>(k_host + pp * k_page_stride + bi * block_elems);
            const auto* vs4 = reinterpret_cast<const uint4*>(v_host + pp * v_page_stride + bi * block_elems);
            auto* kd4 = reinterpret_cast<uint4*>(k_vram + s * block_elems);
            auto* vd4 = reinterpret_cast<uint4*>(v_vram + s * block_elems);
            kd4[off] = ks4[off];
            vd4[off] = vs4[off];
        }
    }
    __syncthreads();

    // 4. Rewrite selection into flat VRAM cache token positions.
    for (int64_t r = 0; r < n_tokens; ++r) {
        const int64_t seq = seq_ids != nullptr ? int64_t(seq_ids[r]) : 0;
        const int32_t* row = sel_pos + r * n_sel_max;
        int32_t* dst = sel_pos_cache + r * n_sel_max;
        for (int64_t i = threadIdx.x; i < n_sel_max; i += blockDim.x) {
            const int32_t pos = row[i];
            if (pos < 0) {
                dst[i] = -1;
            } else {
                const int64_t pp = int64_t(page_table[seq * page_table_stride + pos / page_tokens]);
                const int64_t b = pp * blocks_per_page + (pos % page_tokens) / compress_ratio;
                const int32_t s = block_to_slot[b];
                dst[i] = s >= 0 ? (s * int32_t(compress_ratio) + (pos % int32_t(compress_ratio))) : -1;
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

void qsa_kv_tier_mirror(const uint16_t* k_host, int64_t k_page_stride, const uint16_t* v_host, int64_t v_page_stride,
                        const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                        int64_t page_table_stride, const int32_t* block_to_slot, uint16_t* k_vram, uint16_t* v_vram,
                        int64_t n_tokens, int64_t page_tokens, int64_t compress_ratio, int64_t n_kv_heads,
                        int64_t head_dim, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const int64_t tok_elems = n_kv_heads * head_dim;
    k_kv_tier_mirror<<<unsigned(n_tokens), 128, 0, stream>>>(k_host, k_page_stride, v_host, v_page_stride, cells,
                                                             seq_ids, page_table, page_table_stride, block_to_slot,
                                                             k_vram, v_vram, page_tokens, compress_ratio, tok_elems);
    gpu::check_last_error("qsa_kv_tier_mirror");
}

void qsa_kv_tier_resolve(const uint16_t* k_host, int64_t k_page_stride, const uint16_t* v_host, int64_t v_page_stride,
                         const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                         int64_t page_table_stride, int32_t* block_to_slot, int32_t* slot_block, int32_t* slot_stamp,
                         int32_t* slot_ref, int32_t* ctl, int32_t* miss_block, int32_t* miss_slot, uint16_t* k_vram,
                         uint16_t* v_vram, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max,
                         int64_t page_tokens, int64_t compress_ratio, int64_t n_cache_slots, int64_t n_kv_heads,
                         int64_t head_dim, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const int64_t tok_elems = n_kv_heads * head_dim;
    k_kv_tier_resolve<<<1, 512, 0, stream>>>(k_host, k_page_stride, v_host, v_page_stride, sel_pos, seq_ids, page_table,
                                             page_table_stride, block_to_slot, slot_block, slot_stamp, slot_ref, ctl,
                                             miss_block, miss_slot, k_vram, v_vram, sel_pos_cache, n_tokens, n_sel_max,
                                             page_tokens, compress_ratio, n_cache_slots, tok_elems);
    gpu::check_last_error("qsa_kv_tier_resolve");
}

void qsa_kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* block_to_slot, int32_t* slot_block,
                                 cudaStream_t stream) {
    if (page < 0 || blocks_per_page <= 0)
        return;
    const unsigned blocks = unsigned((blocks_per_page + 127) / 128);
    k_kv_tier_invalidate_page<<<blocks, 128, 0, stream>>>(page, blocks_per_page, block_to_slot, slot_block);
    gpu::check_last_error("qsa_kv_tier_invalidate_page");
}

} // namespace am::kernels
