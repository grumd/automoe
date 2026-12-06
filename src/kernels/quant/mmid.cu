// kernels::route_sort: the route compaction of routed MMQ as a counting sort. The tile layout follows ggml's
// mm_ids_helper (llama.cpp ggml/src/ggml-cuda/mmid.cu at commit c59af87cb91392d754ec61674829e3cd2644682c, MIT
// license, Copyright (c) 2023-2026 The ggml authors); no code of it is left.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/mmid.cuh"

#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kThreads = 1024;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
constexpr unsigned kFullMask = 0xffffffffu;
// Ranks processed per shared-memory histogram pass: 257 covers 256 experts + skipped in one pass (~33 KiB smem).
constexpr int kRankTile = 257;

// Exclusive prefix sum of one value per thread over the block; `total` gets the sum. Ends with a barrier.
__device__ int block_exclusive_sum(int v, int* warp_sums, int& total) {
    const int lane = int(threadIdx.x) % kWarp;
    const int warp = int(threadIdx.x) / kWarp;
    int incl = v;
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
    for (int w = 0; w < kWarps; ++w) {
        before += w < warp ? warp_sums[w] : 0;
        total += warp_sums[w];
    }
    __syncthreads();
    return before + incl - v;
}

// Global workspace: first[M] (the first route of each matrix), count[M], rank[M] (its order among the used
// matrices), then per rank: matrix[U], offset[U + 1] (offset[n_used] is the first skipped column).
__global__ void __launch_bounds__(kThreads)
    k_route_sort(const int32_t* __restrict__ ids, int32_t* __restrict__ ids_src1_inv, int32_t* __restrict__ ids_dst,
                 MmidTileSpec* __restrict__ tile_spec, int32_t* __restrict__ ws, int n_matrices, int max_used,
                 int n_rows, int tile_width) {
    int32_t* first = ws;
    int32_t* count = first + n_matrices;
    int32_t* rank = count + n_matrices;
    int32_t* matrix = rank + n_matrices;
    int32_t* offset = matrix + max_used;
    __shared__ int warp_sums[kWarps];
    __shared__ int s_used, s_valid;
    // Padded by 1 column to eliminate shared-memory bank conflicts in both warp counting and rank prefix sums.
    __shared__ int32_t warp_hist[kRankTile][kWarps + 1];

    const int tid = int(threadIdx.x);
    const auto matrix_of = [&](int r) {
        const int m = ids[r];
        return m >= 0 && m < n_matrices ? m : -1;
    };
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

    // Matrices are ranked by their first route: a scan over the routes that come first for their matrix.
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

    // Column offsets per rank; the skipped routes come after the last used matrix.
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
        s_valid = base;
    }
    __syncthreads();

    // Tiles: each matrix's columns in pieces of up to tile_width from its first column. A piece crossing (or starting
    // at) a multiple of tile_width is the tile there; the last piece, if it crosses none, is the matrix's extra tile.
    const int n_seam = (n_rows + tile_width - 1) / tile_width;
    for (int k = tid; k <= max_used; k += kThreads) {
        const bool skipped = k == max_used; // the skipped routes' seam tiles, written empty
        if (!skipped && k >= used) {
            tile_spec[n_seam + k] = {0, 0, 0, 0};
            continue;
        }
        const int e = skipped ? 0 : matrix[k];
        const int lo0 = skipped ? s_valid : offset[k];
        const int end = skipped ? n_rows : offset[k + 1];
        int lo = lo0;
        int hi = min(lo + tile_width, end);
        while (hi > (lo + tile_width - 1) / tile_width * tile_width) {
            tile_spec[(lo + tile_width - 1) / tile_width] = {e, lo, skipped ? lo : hi, 0};
            lo = hi;
            hi = min(hi + tile_width, end);
        }
        if (!skipped)
            tile_spec[n_seam + k] = {e, lo, hi, 0};
    }
    __syncthreads();

    // Parallel deterministic placement in route order across all 32 warps: each warp owns a contiguous slice of
    // routes, counts per-rank occurrences in shared memory, prefix-sums across warps, then scatters in route order.
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    const unsigned lt = (1u << lane) - 1;
    const int chunk = (n_rows + kWarps - 1) / kWarps;
    const int w_begin = min(warp * chunk, n_rows);
    const int w_end = min(w_begin + chunk, n_rows);
    const int total_ranks = s_used + 1; // ranks 0..s_used-1 plus s_used for skipped routes

    for (int rk0 = 0; rk0 < total_ranks; rk0 += kRankTile) {
        const int tile_len = min(kRankTile, total_ranks - rk0);
        for (int i = tid; i < tile_len * (kWarps + 1); i += kThreads)
            (&warp_hist[0][0])[i] = 0;
        __syncthreads();

        // Pass 1: count routes per rank within each warp's contiguous slice.
        for (int r0 = w_begin; r0 < w_end; r0 += kWarp) {
            const int r = r0 + lane;
            int key = -1;
            if (r < w_end) {
                const int m = matrix_of(r);
                const int k = (m >= 0 ? rank[m] : s_used) - rk0;
                if (k >= 0 && k < tile_len)
                    key = k;
            }
            const unsigned same = __match_any_sync(kFullMask, key);
            const int leader = __ffs(same) - 1;
            if (key >= 0 && lane == leader)
                warp_hist[key][warp] += __popc(same);
        }
        __syncthreads();

        // Prefix sum across warps for each rank in this tile, seeded from offset[rk0 + k].
        for (int k = tid; k < tile_len; k += kThreads) {
            int acc = offset[rk0 + k];
            for (int w = 0; w < kWarps; ++w) {
                const int c = warp_hist[k][w];
                warp_hist[k][w] = acc;
                acc += c;
            }
        }
        __syncthreads();

        // Pass 2: scatter routes in exact route order using each warp's starting cursor.
        for (int r0 = w_begin; r0 < w_end; r0 += kWarp) {
            const int r = r0 + lane;
            int key = -1;
            if (r < w_end) {
                const int m = matrix_of(r);
                const int k = (m >= 0 ? rank[m] : s_used) - rk0;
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

} // namespace

size_t route_sort_workspace_bytes(int64_t n_matrices, int64_t max_used) {
    return size_t(3 * n_matrices + 2 * max_used + 1) * sizeof(int32_t);
}

void route_sort(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec, void* ws,
                int n_matrices, int max_used, int n_rows, int tile_width, cudaStream_t stream) {
    if (n_matrices < 1 || max_used < 1 || n_rows < 0 || tile_width < 1)
        fatal("route_sort: {} matrices, {} used, {} routes, tile width {}", n_matrices, max_used, n_rows, tile_width);
    k_route_sort<<<1, kThreads, 0, stream>>>(ids, ids_src1_inv, ids_dst, tile_spec, static_cast<int32_t*>(ws),
                                             n_matrices, max_used, n_rows, tile_width);
    gpu::check_last_error("route_sort");
}

} // namespace am::kernels
