// kernels::route_sort: multi-CTA counting sort for routed MMQ compaction.
//
// Each CTA (one warp, zero block barriers and zero atomics) counts and later scatters a contiguous slice of `ids`,
// scaling across SMs. Experts are ordered 0..n_matrices-1 with each expert's column tiles placed contiguously in
// `tile_spec` (at ceil(offset[m] / tile_width) + rank[m] + t) so multi-tile experts run adjacently in MMQ and reuse
// their weights in L2 (matching ggml's mm_ids_helper tile locality).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/mmid.cuh"

#include <algorithm>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kPrefixThreads = 256;
constexpr int kPrefixWarps = kPrefixThreads / kWarp;
// Maximum counting/scatter CTAs; caps workspace to 64 * (n_matrices + 1) ints (~64 KiB for 256 experts).
constexpr int kMaxSortBlocks = 64;
constexpr int kRowsPerBlockTarget = 256;
// Use shared memory per block when (n_matrices + 1) fits in 16 KiB (<= 4096 ints), preserving high occupancy without
// opting into extended smem; larger banks index their per-block slice in global workspace directly.
constexpr int kMaxSmemBuckets = 4096;

__device__ int block_exclusive_sum(int v, int* warp_sums, int& total) {
    const int lane = int(threadIdx.x) % kWarp;
    const int warp = int(threadIdx.x) / kWarp;
    int incl = v;
#pragma unroll
    for (int off = 1; off < kWarp; off *= 2) {
        const int o = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= off)
            incl += o;
    }
    if (lane == kWarp - 1)
        warp_sums[warp] = incl;
    __syncthreads();
    int before = 0;
    total = 0;
#pragma unroll
    for (int w = 0; w < kPrefixWarps; ++w) {
        before += w < warp ? warp_sums[w] : 0;
        total += warp_sums[w];
    }
    __syncthreads();
    return before + incl - v;
}

// Pass 1: each 1-warp CTA counts its contiguous slice of `ids` into block_hist[blockIdx.x * buckets + key].
// Invalid ids (< 0 or >= n_matrices) map to bucket `n_matrices`.
template <bool UseSmem>
__global__ void __launch_bounds__(kWarp)
    k_route_count(const int32_t* __restrict__ ids, int32_t* __restrict__ block_hist, int n_matrices, int n_rows,
                  int n_blocks) {
    extern __shared__ int32_t s_hist[];
    const int lane = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int buckets = n_matrices + 1;
    int32_t* hist = UseSmem ? s_hist : (block_hist + int64_t(b) * buckets);

    for (int i = lane; i < buckets; i += kWarp)
        hist[i] = 0;
    __syncwarp();

    const int chunk = (n_rows + n_blocks - 1) / n_blocks;
    const int b_begin = min(b * chunk, n_rows);
    const int b_end = min(b_begin + chunk, n_rows);

    for (int r0 = b_begin; r0 < b_end; r0 += kWarp) {
        const int r = r0 + lane;
        int key = -1;
        if (r < b_end) {
            const int m = ids[r];
            key = (m >= 0 && m < n_matrices) ? m : n_matrices;
        }
        const unsigned same = __match_any_sync(kFullMask, key);
        const int leader = __ffs(same) - 1;
        if (key >= 0 && lane == leader)
            hist[key] += __popc(same);
        __syncwarp();
    }

    if constexpr (UseSmem) {
        __syncwarp();
        int32_t* dst = block_hist + int64_t(b) * buckets;
        for (int i = lane; i < buckets; i += kWarp)
            dst[i] = s_hist[i];
    }
}

// Pass 2: reduces per-block histograms into per-block exclusive starting columns, computes ascending-expert offsets and
// ranks, zeroes tile_spec, and writes each used expert's tiles contiguously.
__global__ void __launch_bounds__(kPrefixThreads)
    k_route_prefix(int32_t* __restrict__ block_hist, MmidTileSpec* __restrict__ tile_spec, int n_matrices, int max_used,
                   int n_rows, int tile_width, int n_blocks) {
    __shared__ int warp_sums[kPrefixWarps];
    const int tid = int(threadIdx.x);
    const int buckets = n_matrices + 1;
    const int ntj = (n_rows + tile_width - 1) / tile_width + max_used;

    for (int i = tid; i < ntj; i += kPrefixThreads)
        tile_spec[i] = {0, 0, 0, 0};
    __syncthreads();

    // Exclusive prefix sums across experts 0..n_matrices-1 (total columns and active rank), plus the skipped bucket at
    // index n_matrices. Each thread handles one bucket per chunk of kPrefixThreads.
    int base_col = 0;
    int base_rank = 0;
    for (int m0 = 0; m0 < buckets; m0 += kPrefixThreads) {
        const int m = m0 + tid;
        int cnt = 0;
        if (m < buckets) {
            for (int b = 0; b < n_blocks; ++b) {
                const int64_t idx = int64_t(b) * buckets + m;
                const int c = block_hist[idx];
                block_hist[idx] = cnt;
                cnt += c;
            }
        }

        int col_chunk = 0;
        const int col_off = base_col + block_exclusive_sum(cnt, warp_sums, col_chunk);
        base_col += col_chunk;

        const bool active = m < n_matrices && cnt > 0;
        int rank_chunk = 0;
        const int rk = base_rank + block_exclusive_sum(active ? 1 : 0, warp_sums, rank_chunk);
        base_rank += rank_chunk;

        if (active) {
            if (rk >= max_used)
                __trap(); // more matrices than the caller said a call can use
            const int end = col_off + cnt;
            int slot = (col_off + tile_width - 1) / tile_width + rk;
            for (int lo = col_off; lo < end; lo += tile_width, ++slot)
                tile_spec[slot] = {m, lo, min(lo + tile_width, end), 0};
        }

        if (m < buckets) {
            for (int b = 0; b < n_blocks; ++b)
                block_hist[int64_t(b) * buckets + m] += col_off;
        }
    }
}

// Pass 3: each 1-warp CTA scatters its slice in exact route order using its precomputed per-bucket cursors.
template <bool UseSmem>
__global__ void __launch_bounds__(kWarp)
    k_route_scatter(const int32_t* __restrict__ ids, int32_t* __restrict__ block_hist,
                    int32_t* __restrict__ ids_src1_inv, int32_t* __restrict__ ids_dst, int n_matrices, int n_rows,
                    int n_blocks) {
    extern __shared__ int32_t s_cur[];
    const int lane = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int buckets = n_matrices + 1;
    int32_t* cur = UseSmem ? s_cur : (block_hist + int64_t(b) * buckets);

    if constexpr (UseSmem) {
        const int32_t* src = block_hist + int64_t(b) * buckets;
        for (int i = lane; i < buckets; i += kWarp)
            s_cur[i] = src[i];
        __syncwarp();
    }

    const unsigned lt = (1u << lane) - 1;
    const int chunk = (n_rows + n_blocks - 1) / n_blocks;
    const int b_begin = min(b * chunk, n_rows);
    const int b_end = min(b_begin + chunk, n_rows);

    for (int r0 = b_begin; r0 < b_end; r0 += kWarp) {
        const int r = r0 + lane;
        int key = -1;
        if (r < b_end) {
            const int m = ids[r];
            key = (m >= 0 && m < n_matrices) ? m : n_matrices;
        }
        const unsigned same = __match_any_sync(kFullMask, key);
        const int leader = __ffs(same) - 1;
        int col = 0;
        if (key >= 0 && lane == leader) {
            col = cur[key];
            cur[key] = col + __popc(same);
        }
        col = __shfl_sync(kFullMask, col, leader) + __popc(same & lt);
        if (key >= 0) {
            ids_dst[col] = r;
            ids_src1_inv[r] = col;
        }
        __syncwarp();
    }
}

} // namespace

size_t route_sort_workspace_bytes(int64_t n_matrices, int64_t /*max_used*/) {
    return size_t(kMaxSortBlocks) * size_t(n_matrices + 1) * sizeof(int32_t);
}

void route_sort(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec, void* ws,
                int n_matrices, int max_used, int n_rows, int tile_width, cudaStream_t stream) {
    if (n_matrices < 1 || max_used < 1 || n_rows < 0 || tile_width < 1)
        fatal("route_sort: {} matrices, {} used, {} routes, tile width {}", n_matrices, max_used, n_rows, tile_width);
    const int sm_cap = std::max(1, gpu::current_device_info().sm_count);
    const int want_blocks = (n_rows + kRowsPerBlockTarget - 1) / kRowsPerBlockTarget;
    const int n_blocks = std::clamp(want_blocks, 1, std::min(kMaxSortBlocks, sm_cap));
    const int buckets = n_matrices + 1;
    const bool use_smem = buckets <= kMaxSmemBuckets;
    const size_t smem = use_smem ? size_t(buckets) * sizeof(int32_t) : 0;
    auto* block_hist = static_cast<int32_t*>(ws);

    if (use_smem)
        k_route_count<true><<<unsigned(n_blocks), kWarp, smem, stream>>>(ids, block_hist, n_matrices, n_rows, n_blocks);
    else
        k_route_count<false><<<unsigned(n_blocks), kWarp, 0, stream>>>(ids, block_hist, n_matrices, n_rows, n_blocks);
    k_route_prefix<<<1, kPrefixThreads, 0, stream>>>(block_hist, tile_spec, n_matrices, max_used, n_rows, tile_width,
                                                     n_blocks);
    if (n_rows > 0) {
        if (use_smem)
            k_route_scatter<true><<<unsigned(n_blocks), kWarp, smem, stream>>>(ids, block_hist, ids_src1_inv, ids_dst,
                                                                               n_matrices, n_rows, n_blocks);
        else
            k_route_scatter<false><<<unsigned(n_blocks), kWarp, 0, stream>>>(ids, block_hist, ids_src1_inv, ids_dst,
                                                                             n_matrices, n_rows, n_blocks);
    }
    gpu::check_last_error("route_sort");
}

} // namespace am::kernels
