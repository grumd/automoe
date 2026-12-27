// kernels::route_sort: multi-CTA counting sort for routed MMQ compaction.
//
// Each CTA (one warp, zero block barriers and zero atomics) counts and later scatters a contiguous slice of `ids`,
// scaling across SMs. Matrices are ordered by each matrix's first route so cached MoE slot permutations produce the
// exact same tile layout and Stream-K reduction order as zero-copy execution, while each expert's column tiles are
// placed contiguously in `tile_spec` (at ceil(offset[rk] / tile_width) + rk + t) so multi-tile experts run adjacently
// in MMQ and reuse weights in L2.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/mmid.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kPrefixThreads = 256;
constexpr int kPrefixWarps = kPrefixThreads / kWarp;
// Maximum counting/scatter CTAs; caps workspace to ~128 KiB for 256 experts.
constexpr int kMaxSortBlocks = 64;
constexpr int kRowsPerBlockTarget = 256;
// Use shared memory per block when counts + first-route fit in 16 KiB (<= 2048 buckets), preserving high occupancy
// without opting into extended smem; larger banks index their per-block workspace slice directly.
constexpr int kMaxSmemBuckets = 2048;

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

// Pass 1: each 1-warp CTA counts its contiguous slice of `ids` and records each bucket's earliest route index in that
// slice. Invalid ids (< 0 or >= n_matrices) map to bucket `n_matrices`.
template <bool UseSmem>
__global__ void __launch_bounds__(kWarp)
    k_route_count(const int32_t* __restrict__ ids, int32_t* __restrict__ block_hist, int32_t* __restrict__ block_first,
                  int n_matrices, int n_rows, int n_blocks) {
    extern __shared__ int32_t smem[];
    const int lane = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int buckets = n_matrices + 1;
    int32_t* hist = UseSmem ? smem : (block_hist + int64_t(b) * buckets);
    int32_t* first = UseSmem ? (smem + buckets) : (block_first + int64_t(b) * buckets);

    for (int i = lane; i < buckets; i += kWarp) {
        hist[i] = 0;
        first[i] = INT_MAX;
    }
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
        if (key >= 0 && lane == leader) {
            if (hist[key] == 0)
                first[key] = r;
            hist[key] += __popc(same);
        }
        __syncwarp();
    }

    if constexpr (UseSmem) {
        __syncwarp();
        int32_t* dst_h = block_hist + int64_t(b) * buckets;
        int32_t* dst_f = block_first + int64_t(b) * buckets;
        for (int i = lane; i < buckets; i += kWarp) {
            dst_h[i] = hist[i];
            dst_f[i] = first[i];
        }
    }
}

// Pass 2: reduces per-block histograms into per-block exclusive offsets, ranks active matrices by their first route
// index (slot-id invariant), zeroes tile_spec, and writes each used matrix's tiles contiguously.
__global__ void __launch_bounds__(kPrefixThreads)
    k_route_prefix(int32_t* __restrict__ block_hist, const int32_t* __restrict__ block_first,
                   int32_t* __restrict__ scratch, MmidTileSpec* __restrict__ tile_spec, int n_matrices, int max_used,
                   int n_rows, int tile_width, int n_blocks) {
    __shared__ int warp_sums[kPrefixWarps];
    __shared__ int s_used;
    const int tid = int(threadIdx.x);
    const int buckets = n_matrices + 1;
    const int ntj = (n_rows + tile_width - 1) / tile_width + max_used;

    int32_t* first_all = scratch;
    int32_t* count_all = first_all + n_matrices;
    int32_t* rank_all = count_all + n_matrices;
    int32_t* order = rank_all + n_matrices;
    int32_t* rank_off = order + max_used;

    for (int i = tid; i < ntj; i += kPrefixThreads)
        tile_spec[i] = {0, 0, 0, 0};

    // Reduce block histograms per bucket and find each valid matrix's earliest route (from the first block with c > 0).
    for (int m = tid; m < buckets; m += kPrefixThreads) {
        int cnt = 0;
        int earliest = INT_MAX;
        for (int b = 0; b < n_blocks; ++b) {
            const int64_t idx = int64_t(b) * buckets + m;
            const int c = block_hist[idx];
            if (earliest == INT_MAX && c > 0 && m < n_matrices)
                earliest = block_first[idx];
            block_hist[idx] = cnt;
            cnt += c;
        }
        if (m < n_matrices) {
            first_all[m] = earliest;
            count_all[m] = cnt;
            rank_all[m] = -1;
        }
    }
    if (tid == 0)
        s_used = 0;
    __syncthreads();

    // Rank active matrices by ascending first_all[m] (distinct for every active matrix).
    int local_used = 0;
    for (int m = tid; m < n_matrices; m += kPrefixThreads) {
        const int f = first_all[m];
        if (f == INT_MAX)
            continue;
        int rk = 0;
        for (int j = 0; j < n_matrices; ++j)
            rk += first_all[j] < f ? 1 : 0;
        if (rk >= max_used)
            __trap(); // more matrices than the caller said a call can use
        rank_all[m] = rk;
        order[rk] = m;
        ++local_used;
    }
    int used_total = 0;
    block_exclusive_sum(local_used, warp_sums, used_total);
    if (tid == 0)
        s_used = used_total;
    __syncthreads();

    const int used = s_used;
    int base_col = 0;
    for (int rk0 = 0; rk0 < used; rk0 += kPrefixThreads) {
        const int rk = rk0 + tid;
        const int m = rk < used ? order[rk] : -1;
        const int c = m >= 0 ? count_all[m] : 0;
        int chunk = 0;
        const int col_off = base_col + block_exclusive_sum(c, warp_sums, chunk);
        base_col += chunk;
        if (rk < used) {
            rank_off[rk] = col_off;
            const int end = col_off + c;
            int slot = (col_off + tile_width - 1) / tile_width + rk;
            for (int lo = col_off; lo < end; lo += tile_width, ++slot)
                tile_spec[slot] = {m, lo, min(lo + tile_width, end), 0};
        }
    }
    __syncthreads();

    // Finalize per-block starting columns for every bucket (skipped routes start at base_col = total valid routes).
    for (int m = tid; m < buckets; m += kPrefixThreads) {
        int col_off = base_col;
        if (m < n_matrices) {
            const int rk = rank_all[m];
            if (rk < 0)
                continue;
            col_off = rank_off[rk];
        }
        for (int b = 0; b < n_blocks; ++b)
            block_hist[int64_t(b) * buckets + m] += col_off;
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

size_t route_sort_workspace_bytes(int64_t n_matrices, int64_t max_used) {
    const size_t per_block = size_t(kMaxSortBlocks) * size_t(n_matrices + 1);
    const size_t scratch = size_t(3) * size_t(n_matrices) + size_t(2) * size_t(max_used);
    return (2 * per_block + scratch) * sizeof(int32_t);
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
    const size_t count_smem = use_smem ? size_t(2) * size_t(buckets) * sizeof(int32_t) : 0;
    const size_t scatter_smem = use_smem ? size_t(buckets) * sizeof(int32_t) : 0;

    const size_t per_block = size_t(kMaxSortBlocks) * size_t(buckets);
    auto* block_hist = static_cast<int32_t*>(ws);
    auto* block_first = block_hist + per_block;
    auto* scratch = block_first + per_block;

    if (use_smem)
        k_route_count<true><<<unsigned(n_blocks), kWarp, count_smem, stream>>>(ids, block_hist, block_first, n_matrices,
                                                                               n_rows, n_blocks);
    else
        k_route_count<false><<<unsigned(n_blocks), kWarp, 0, stream>>>(ids, block_hist, block_first, n_matrices, n_rows,
                                                                       n_blocks);
    k_route_prefix<<<1, kPrefixThreads, 0, stream>>>(block_hist, block_first, scratch, tile_spec, n_matrices, max_used,
                                                     n_rows, tile_width, n_blocks);
    if (n_rows > 0) {
        if (use_smem)
            k_route_scatter<true><<<unsigned(n_blocks), kWarp, scatter_smem, stream>>>(
                ids, block_hist, ids_src1_inv, ids_dst, n_matrices, n_rows, n_blocks);
        else
            k_route_scatter<false><<<unsigned(n_blocks), kWarp, 0, stream>>>(ids, block_hist, ids_src1_inv, ids_dst,
                                                                             n_matrices, n_rows, n_blocks);
    }
    gpu::check_last_error("route_sort");
}

} // namespace am::kernels
