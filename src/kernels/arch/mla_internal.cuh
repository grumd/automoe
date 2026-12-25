#pragma once

// Arch-private MLA geometry shared by the MLA kernels. No public API.
// The absorbed MLA model geometry is:
//   kv_lora_rank = 512 (normed kv_cmpr), qk_nope = 192, qk_rope = 64 (K row 576), v_head_dim = 256 (V is the first
//   512 dims of K), indexer dim = 128 (raw side row is [iv | ig] = 256 F16 values per cell).

#include "base/result.h"
#include "gguf/quant.h"
#include "kernels/quant/common.cuh"

#include <cstddef>
#include <cstdint>

namespace am::kernels::mla_detail {

inline constexpr int64_t kQkNopeDim = 192;
inline constexpr int64_t kKvLoraRank = 512;
inline constexpr int64_t kQkRopeDim = 64;
inline constexpr int64_t kQkHeadDim = kKvLoraRank + kQkRopeDim; // 576
inline constexpr int64_t kVHeadDim = 256;
inline constexpr int64_t kIndexerDim = 128;

inline constexpr size_t kKvRowBytesF16 = am::kv_row_bytes(KvType::F16, kQkHeadDim);
inline constexpr size_t kKvRowBytesQ8_0 = am::kv_row_bytes(KvType::Q8_0, kQkHeadDim);

// MLA lightning indexer selection geometry (16 heads x 128 dims over F16 paged pooled side keys).
inline constexpr int kIndexerHeads = 16;
inline constexpr int kIndexerTilePools = 64;
inline constexpr int kIndexerSelectThreads = 256;
inline constexpr int kIndexerScoreWarps = kIndexerSelectThreads / WARP_SIZE;
inline constexpr size_t kIndexerWorkspaceAlign = 256;
inline constexpr int kIndexerHistBits = 12;
inline constexpr int kIndexerHistBins = 1 << kIndexerHistBits;

inline constexpr size_t kv_row_bytes(KvType type) {
    return am::kv_row_bytes(type, kQkHeadDim);
}

inline size_t mla_align_up(size_t n) {
    return (n + kIndexerWorkspaceAlign - 1) / kIndexerWorkspaceAlign * kIndexerWorkspaceAlign;
}

// Emits selected history pools (ascending pool ids) expanded to kpool cells each, followed by the unique cells of
// the token's own tail group when select_tail is set, padding the rest of [0, top_k) with -1. Cooperative over a
// block dimension of (WARP_SIZE, kIndexerScoreWarps).
__device__ __forceinline__ int64_t emit_pool_cells(const int32_t* pools, int64_t n_pools, int32_t cell, int64_t kpool,
                                                   bool select_tail, int64_t top_k, int32_t* out_row) {
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x);
    const int nthreads = int(blockDim.x) * int(blockDim.y);
    const int64_t hist_cells = n_pools * kpool;
    const int64_t tail_len = (select_tail && cell >= 0) ? (int64_t(cell) % kpool + int64_t(1)) : int64_t(0);
    const int64_t tail_first = cell >= 0 ? (int64_t(cell) / kpool) * kpool : int64_t(0);
    const int64_t total = hist_cells + tail_len;
    for (int64_t j = int64_t(tid); j < top_k; j += nthreads) {
        int32_t v = -1;
        if (j < hist_cells) {
            const int64_t p = j / kpool;
            const int64_t r = j % kpool;
            v = pools[p] * int32_t(kpool) + int32_t(r);
        } else if (j < total) {
            v = int32_t(tail_first + (j - hist_cells));
        }
        out_row[j] = v;
    }
    return total;
}

// Contiguous-tile device chunking for split-K scoring (tile size kIndexerTilePools).
__device__ __forceinline__ void split_chunk(int64_t loc_nv, int64_t bid, int64_t grid_x, int64_t& s_begin,
                                            int64_t& s_end) {
    const int64_t n_tiles = (loc_nv + kIndexerTilePools - 1) / kIndexerTilePools;
    const int64_t q = n_tiles / grid_x;
    const int64_t r = n_tiles % grid_x;
    const int64_t t_begin = bid * q + (bid < r ? bid : r);
    const int64_t t_count = q + (bid < r ? 1 : 0);
    s_begin = t_begin * kIndexerTilePools;
    const int64_t tile_end = s_begin + t_count * kIndexerTilePools;
    s_end = tile_end < loc_nv ? tile_end : loc_nv;
}

} // namespace am::kernels::mla_detail

namespace am::kernels {

// Arch-private per-device setup, called from mla_init().
Status mla_indexer_init();

namespace mla_detail {
Status mla_tp_init();
Status mla_attend_init();
} // namespace mla_detail

} // namespace am::kernels
