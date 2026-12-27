// kernels::route_sort: counting sort for routed MMQ compaction.
//
// Matrices are ranked by each matrix's first route so cached MoE slot permutations produce the exact same tile layout
// and Stream-K reduction order as zero-copy execution, while each expert's column tiles are placed contiguously in
// `tile_spec` (at ceil(offset[rk] / tile_width) + rk + t) so multi-tile experts run adjacently in MMQ and reuse
// weights in L2.
//
// Because cached MoE pools can pass n_matrices >> max_used (e.g. 2048 pool slots with <= 256 active experts),
// ranking happens first and all histograms/scatters are indexed by compact rank (0..used <= max_used), never by raw
// matrix id. Small batches (n_rows <= kMultiCtaMinRows) complete in a single 1024-thread CTA; larger batches fan out
// the rank-indexed count and scatter across SMs.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/mmid.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kThreads = 1024;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
constexpr unsigned kFullMask = 0xffffffffu;
// Ranks processed per shared-memory histogram pass in the single-CTA path: 257 covers 256 experts + skipped (~33 KiB).
constexpr int kRankTile = 257;

constexpr int kMultiCtaMinRows = 8192;
constexpr int kMaxSortBlocks = 64;
constexpr int kRowsPerBlockTarget = 256;
constexpr int kPrefixThreads = 256;
constexpr int kMaxSmemRanks = 4096;

// Exclusive prefix sum of one value per thread over a 1024-thread block; `total` gets the sum. Ends with a barrier.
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
    for (int w = 0; w < kWarps; ++w) {
        before += w < warp ? warp_sums[w] : 0;
        total += warp_sums[w];
    }
    __syncthreads();
    return before + incl - v;
}

// Common ranking + contiguous tile_spec phase (runs inside a 1024-thread block).
// Workspace layout:
//   first[n_matrices], count[n_matrices], rank[n_matrices], matrix[max_used], offset[max_used + 1], used_out[1]
__device__ void rank_and_build_tiles(const int32_t* __restrict__ ids, MmidTileSpec* __restrict__ tile_spec,
                                     int32_t* __restrict__ ws, int n_matrices, int max_used, int n_rows, int tile_width,
                                     int* warp_sums, int& s_used) {
    int32_t* first = ws;
    int32_t* count = first + n_matrices;
    int32_t* rank = count + n_matrices;
    int32_t* matrix = rank + n_matrices;
    int32_t* offset = matrix + max_used;
    int32_t* used_out = offset + (max_used + 1);

    const int tid = int(threadIdx.x);
    const auto matrix_of = [&](int r) {
        const int m = ids[r];
        return m >= 0 && m < n_matrices ? m : -1;
    };

    const int ntj = (n_rows + tile_width - 1) / tile_width + max_used;
    for (int i = tid; i < ntj; i += kThreads)
        tile_spec[i] = {0, 0, 0, 0};

    for (int m = tid; m < n_matrices; m += kThreads) {
        first[m] = INT_MAX;
        count[m] = 0;
    }
    __syncthreads();
    for (int r = tid; r < n_rows; r += kThreads) {
        const int m = matrix_of(r);
        if (m >= 0) {
            atomicMin(&first[m], r);
            atomicAdd(&count[m], 1);
        }
    }
    __syncthreads();

    // Matrices are ranked by their first route: O(n_rows) scan over routes that come first for their matrix.
    int used = 0;
    for (int r0 = 0; r0 < n_rows; r0 += kThreads) {
        const int r = r0 + tid;
        const int m = r < n_rows ? matrix_of(r) : -1;
        const bool is_first = m >= 0 && first[m] == r;
        int chunk = 0;
        const int k = used + block_exclusive_sum(is_first ? 1 : 0, warp_sums, chunk);
        if (is_first) {
            if (k >= max_used)
                __trap(); // more matrices than the caller said a call can use
            rank[m] = k;
            matrix[k] = m;
            offset[k] = count[m];
        }
        used += chunk;
    }
    __syncthreads();

    // Column offsets per rank; skipped routes start at offset[used].
    int base = 0;
    for (int k0 = 0; k0 < used; k0 += kThreads) {
        const int k = k0 + tid;
        const int c = k < used ? offset[k] : 0;
        int chunk = 0;
        const int o = base + block_exclusive_sum(c, warp_sums, chunk);
        if (k < used)
            offset[k] = o;
        base += chunk;
    }
    if (tid == 0) {
        offset[used] = base;
        s_used = used;
        *used_out = used;
    }
    __syncthreads();

    // Contiguous per-expert tile_spec: rank k's tiles occupy [ceil(offset[k]/W) + k, ...).
    for (int k = tid; k < used; k += kThreads) {
        const int m = matrix[k];
        const int lo0 = offset[k];
        const int end = offset[k + 1];
        int slot = (lo0 + tile_width - 1) / tile_width + k;
        for (int lo = lo0; lo < end; lo += tile_width, ++slot)
            tile_spec[slot] = {m, lo, min(lo + tile_width, end), 0};
    }
    __syncthreads();
}

// Single-CTA path (n_rows <= kMultiCtaMinRows): rank, build contiguous tile_spec, and scatter in one launch.
__global__ void __launch_bounds__(kThreads)
    k_route_sort_single(const int32_t* __restrict__ ids, int32_t* __restrict__ ids_src1_inv,
                        int32_t* __restrict__ ids_dst, MmidTileSpec* __restrict__ tile_spec, int32_t* __restrict__ ws,
                        int n_matrices, int max_used, int n_rows, int tile_width) {
    __shared__ int warp_sums[kWarps];
    __shared__ int s_used;
    __shared__ int32_t warp_hist[kRankTile][kWarps + 1];

    rank_and_build_tiles(ids, tile_spec, ws, n_matrices, max_used, n_rows, tile_width, warp_sums, s_used);

    const int32_t* rank = ws + 2 * n_matrices;
    const int32_t* offset = rank + n_matrices + max_used;
    const int tid = int(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    const unsigned lt = (1u << lane) - 1;
    const int chunk = (n_rows + kWarps - 1) / kWarps;
    const int w_begin = min(warp * chunk, n_rows);
    const int w_end = min(w_begin + chunk, n_rows);
    const int used = s_used;
    const int total_ranks = used + 1; // 0..used-1 plus `used` for skipped routes

    const auto rank_of = [&](int r) {
        const int m = ids[r];
        return (m >= 0 && m < n_matrices) ? rank[m] : used;
    };

    for (int rk0 = 0; rk0 < total_ranks; rk0 += kRankTile) {
        const int tile_len = min(kRankTile, total_ranks - rk0);
        for (int i = tid; i < tile_len * (kWarps + 1); i += kThreads)
            (&warp_hist[0][0])[i] = 0;
        __syncthreads();

        for (int r0 = w_begin; r0 < w_end; r0 += kWarp) {
            const int r = r0 + lane;
            int key = -1;
            if (r < w_end) {
                const int k = rank_of(r) - rk0;
                if (k >= 0 && k < tile_len)
                    key = k;
            }
            const unsigned same = __match_any_sync(kFullMask, key);
            const int leader = __ffs(same) - 1;
            if (key >= 0 && lane == leader)
                warp_hist[key][warp] += __popc(same);
        }
        __syncthreads();

        for (int k = tid; k < tile_len; k += kThreads) {
            int acc = offset[rk0 + k];
            for (int w = 0; w < kWarps; ++w) {
                const int c = warp_hist[k][w];
                warp_hist[k][w] = acc;
                acc += c;
            }
        }
        __syncthreads();

        for (int r0 = w_begin; r0 < w_end; r0 += kWarp) {
            const int r = r0 + lane;
            int key = -1;
            if (r < w_end) {
                const int k = rank_of(r) - rk0;
                if (k >= 0 && k < tile_len)
                    key = k;
            }
            const unsigned same = __match_any_sync(kFullMask, key);
            const int leader = __ffs(same) - 1;
            int col = 0;
            if (key >= 0 && lane == leader) {
                col = warp_hist[key][warp];
                warp_hist[key][warp] = col + __popc(same);
            }
            col = __shfl_sync(kFullMask, col, leader) + __popc(same & lt);
            if (key >= 0) {
                ids_dst[col] = r;
                ids_src1_inv[r] = col;
            }
        }
        if (rk0 + kRankTile < total_ranks)
            __syncthreads();
    }
}

// Multi-CTA Pass 1: rank matrices by first route and write contiguous tile_spec.
__global__ void __launch_bounds__(kThreads)
    k_route_rank(const int32_t* __restrict__ ids, MmidTileSpec* __restrict__ tile_spec, int32_t* __restrict__ ws,
                 int n_matrices, int max_used, int n_rows, int tile_width) {
    __shared__ int warp_sums[kWarps];
    __shared__ int s_used;
    rank_and_build_tiles(ids, tile_spec, ws, n_matrices, max_used, n_rows, tile_width, warp_sums, s_used);
}

// Multi-CTA Pass 2: each 1-warp CTA counts its slice of `ids` indexed by compact rank (0..used <= max_used).
template <bool UseSmem>
__global__ void __launch_bounds__(kWarp)
    k_route_count_rank(const int32_t* __restrict__ ids, const int32_t* __restrict__ rank,
                       const int32_t* __restrict__ used_ptr, int32_t* __restrict__ block_hist, int n_matrices,
                       int rank_stride, int n_rows, int n_blocks) {
    extern __shared__ int32_t s_hist[];
    const int lane = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int used = *used_ptr;
    const int buckets = used + 1;
    int32_t* hist = UseSmem ? s_hist : (block_hist + int64_t(b) * rank_stride);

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
            key = (m >= 0 && m < n_matrices) ? rank[m] : used;
        }
        const unsigned same = __match_any_sync(kFullMask, key);
        const int leader = __ffs(same) - 1;
        if (key >= 0 && lane == leader)
            hist[key] += __popc(same);
        __syncwarp();
    }

    if constexpr (UseSmem) {
        __syncwarp();
        int32_t* dst = block_hist + int64_t(b) * rank_stride;
        for (int i = lane; i < buckets; i += kWarp)
            dst[i] = hist[i];
    }
}

// Multi-CTA Pass 3: prefix sum per-block rank histograms seeded from offset[rk].
__global__ void __launch_bounds__(kPrefixThreads)
    k_route_prefix_rank(int32_t* __restrict__ block_hist, const int32_t* __restrict__ offset,
                        const int32_t* __restrict__ used_ptr, int rank_stride, int n_blocks) {
    const int tid = int(threadIdx.x);
    const int buckets = *used_ptr + 1;
    for (int rk = tid; rk < buckets; rk += kPrefixThreads) {
        int acc = offset[rk];
        for (int b = 0; b < n_blocks; ++b) {
            const int64_t idx = int64_t(b) * rank_stride + rk;
            const int c = block_hist[idx];
            block_hist[idx] = acc;
            acc += c;
        }
    }
}

// Multi-CTA Pass 4: each 1-warp CTA scatters its slice in exact route order using its precomputed rank cursors.
template <bool UseSmem>
__global__ void __launch_bounds__(kWarp)
    k_route_scatter_rank(const int32_t* __restrict__ ids, const int32_t* __restrict__ rank,
                         const int32_t* __restrict__ used_ptr, int32_t* __restrict__ block_hist,
                         int32_t* __restrict__ ids_src1_inv, int32_t* __restrict__ ids_dst, int n_matrices,
                         int rank_stride, int n_rows, int n_blocks) {
    extern __shared__ int32_t s_cur[];
    const int lane = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int used = *used_ptr;
    const int buckets = used + 1;
    int32_t* cur = UseSmem ? s_cur : (block_hist + int64_t(b) * rank_stride);

    if constexpr (UseSmem) {
        const int32_t* src = block_hist + int64_t(b) * rank_stride;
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
            key = (m >= 0 && m < n_matrices) ? rank[m] : used;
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

size_t rank_state_ints(int64_t n_matrices, int64_t max_used) {
    return size_t(3) * size_t(n_matrices) + size_t(2) * size_t(max_used) + 2;
}

} // namespace

size_t route_sort_workspace_bytes(int64_t n_matrices, int64_t max_used) {
    const size_t state = rank_state_ints(n_matrices, max_used);
    const size_t hist = size_t(kMaxSortBlocks) * size_t(max_used + 1);
    return (state + hist) * sizeof(int32_t);
}

void route_sort(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec, void* ws,
                int n_matrices, int max_used, int n_rows, int tile_width, cudaStream_t stream) {
    if (n_matrices < 1 || max_used < 1 || n_rows < 0 || tile_width < 1)
        fatal("route_sort: {} matrices, {} used, {} routes, tile width {}", n_matrices, max_used, n_rows, tile_width);

    auto* base = static_cast<int32_t*>(ws);
    if (n_rows <= kMultiCtaMinRows) {
        k_route_sort_single<<<1, kThreads, 0, stream>>>(ids, ids_src1_inv, ids_dst, tile_spec, base, n_matrices,
                                                        max_used, n_rows, tile_width);
        gpu::check_last_error("route_sort");
        return;
    }

    const int sm_cap = std::max(1, gpu::current_device_info().sm_count);
    const int want_blocks = (n_rows + kRowsPerBlockTarget - 1) / kRowsPerBlockTarget;
    const int n_blocks = std::clamp(want_blocks, 1, std::min(kMaxSortBlocks, sm_cap));
    const int rank_stride = max_used + 1;
    const bool use_smem = rank_stride <= kMaxSmemRanks;
    const size_t smem = use_smem ? size_t(rank_stride) * sizeof(int32_t) : 0;

    const int32_t* rank = base + 2 * n_matrices;
    const int32_t* offset = rank + n_matrices + max_used;
    const int32_t* used_ptr = offset + (max_used + 1);
    int32_t* block_hist = base + rank_state_ints(n_matrices, max_used);

    k_route_rank<<<1, kThreads, 0, stream>>>(ids, tile_spec, base, n_matrices, max_used, n_rows, tile_width);
    if (use_smem)
        k_route_count_rank<true><<<unsigned(n_blocks), kWarp, smem, stream>>>(
            ids, rank, used_ptr, block_hist, n_matrices, rank_stride, n_rows, n_blocks);
    else
        k_route_count_rank<false><<<unsigned(n_blocks), kWarp, 0, stream>>>(ids, rank, used_ptr, block_hist, n_matrices,
                                                                            rank_stride, n_rows, n_blocks);
    k_route_prefix_rank<<<1, kPrefixThreads, 0, stream>>>(block_hist, offset, used_ptr, rank_stride, n_blocks);
    if (use_smem)
        k_route_scatter_rank<true><<<unsigned(n_blocks), kWarp, smem, stream>>>(
            ids, rank, used_ptr, block_hist, ids_src1_inv, ids_dst, n_matrices, rank_stride, n_rows, n_blocks);
    else
        k_route_scatter_rank<false><<<unsigned(n_blocks), kWarp, 0, stream>>>(
            ids, rank, used_ptr, block_hist, ids_src1_inv, ids_dst, n_matrices, rank_stride, n_rows, n_blocks);
    gpu::check_last_error("route_sort");
}

} // namespace am::kernels
