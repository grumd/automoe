#pragma once

// Shared constants and device helpers for the DSA selection and TP exchange translation units.

#include "base/result.h"
#include "kernels/arch/qsa_internal.cuh"
#include "kernels/quant/common.cuh"

#include <cstddef>
#include <cstdint>

namespace am::kernels::dsa_detail {

constexpr int kDsaSelectThreads = 256;
constexpr int kDsaScoreWarps = kDsaSelectThreads / WARP_SIZE;
constexpr size_t kDsaWorkspaceAlign = 256;

__host__ __device__ __forceinline__ size_t dsa_align_up(size_t n) {
    return (n + kDsaWorkspaceAlign - 1) / kDsaWorkspaceAlign * kDsaWorkspaceAlign;
}

__device__ __forceinline__ uint32_t dsa_warp_max_u32(uint32_t v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, offset);
        if (o > v)
            v = o;
    }
    return v;
}

// Shared-memory scan scratch shared by descending histogram search and bitset helpers (blockDim = 256 threads).
struct DsaScanScratch {
    uint32_t wsum[kDsaScoreWarps];
    uint32_t woff[kDsaScoreWarps];
    uint32_t win_bin;
    uint32_t win_above;
};

// Block-parallel stable LSD radix sort by cell (4-bit digits, all 256 threads / 8 warps active).
// Values are either bare cell indices (uint32_t) or (cell << 32 | score_key) pairs (uint64_t).
// Each warp owns a contiguous slice of `src` and its own 16-bin offset row in `wh` (size kDsaScoreWarps * 16),
// so the parallel scatter needs no atomics and preserves relative order.
template <typename T>
__device__ __forceinline__ T* dsa_radix_sort_cells(T* src, T* dst, int count, int cell_bits, uint32_t* wh,
                                                   DsaScanScratch& sc) {
    if (count <= 1)
        return src;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const uint32_t low_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int per_warp = (count + kDsaScoreWarps - 1) / kDsaScoreWarps;
    const int w_begin = warp * per_warp;
    const int w_end = w_begin + per_warp < count ? w_begin + per_warp : count;
    const int passes = (cell_bits + 3) / 4;
    for (int pass = 0; pass < passes; ++pass) {
        const int shift = pass * 4;
        if (tid < kDsaScoreWarps * 16)
            wh[tid] = 0u;
        __syncthreads();
        for (int base = w_begin; base < w_end; base += WARP_SIZE) {
            const int i = base + lane;
            if (i < w_end) {
                uint32_t cell;
                if constexpr (sizeof(T) == 4)
                    cell = uint32_t(src[i]);
                else
                    cell = uint32_t(uint64_t(src[i]) >> 32);
                const uint32_t digit = (cell >> shift) & 15u;
                atomicAdd(&wh[warp * 16 + int(digit)], 1u);
            }
        }
        __syncthreads();
        // Exclusive scan over wh in digit-major order: idx = digit * kDsaScoreWarps + warp.
        const int idx = tid;
        uint32_t c = 0u;
        int d_scan = 0;
        int w_scan = 0;
        if (idx < kDsaScoreWarps * 16) {
            d_scan = idx / kDsaScoreWarps;
            w_scan = idx % kDsaScoreWarps;
            c = wh[w_scan * 16 + d_scan];
        }
        const uint32_t w_inc = qsa_detail::warp_inclusive_scan_u32(c);
        if (lane == WARP_SIZE - 1)
            sc.wsum[warp] = w_inc;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < kDsaScoreWarps; ++w) {
                sc.woff[w] = run;
                run += sc.wsum[w];
            }
        }
        __syncthreads();
        if (idx < kDsaScoreWarps * 16)
            wh[w_scan * 16 + d_scan] = (w_inc - c) + sc.woff[warp];
        __syncthreads();
        for (int base = w_begin; base < w_end; base += WARP_SIZE) {
            const int i = base + lane;
            const bool valid = i < w_end;
            T val{};
            uint32_t digit = 16u;
            if (valid) {
                val = src[i];
                uint32_t cell;
                if constexpr (sizeof(T) == 4)
                    cell = uint32_t(val);
                else
                    cell = uint32_t(uint64_t(val) >> 32);
                digit = (cell >> shift) & 15u;
            }
            const uint32_t group = __match_any_sync(0xffffffffu, digit);
            const int leader = __ffs(group) - 1;
            const uint32_t rank = uint32_t(__popc(group & low_mask));
            uint32_t old = 0u;
            if (valid && lane == leader) {
                old = wh[warp * 16 + int(digit)];
                wh[warp * 16 + int(digit)] = old + uint32_t(__popc(group));
            }
            old = __shfl_sync(0xffffffffu, old, leader);
            if (valid)
                dst[old + rank] = val;
            __syncwarp();
        }
        __syncthreads();
        T* tmp = src;
        src = dst;
        dst = tmp;
    }
    return src;
}

// Keeps only the first `keep_n` set bits in `bits[0..words)` (ascending bit order), clearing all later set bits.
__device__ __forceinline__ void dsa_bitset_trim_first(uint32_t* bits, int words, uint32_t keep_n,
                                                      DsaScanScratch& sc) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int per = (words + kDsaSelectThreads - 1) / kDsaSelectThreads;
    const int w0 = tid * per;
    const int w1 = w0 + per < words ? w0 + per : words;
    uint32_t local = 0u;
    for (int w = w0; w < w1; ++w)
        local += uint32_t(__popc(bits[w]));
    const uint32_t w_inc = qsa_detail::warp_inclusive_scan_u32(local);
    if (lane == WARP_SIZE - 1)
        sc.wsum[warp] = w_inc;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < kDsaScoreWarps; ++w) {
            sc.woff[w] = run;
            run += sc.wsum[w];
        }
    }
    __syncthreads();
    uint32_t base = (w_inc - local) + sc.woff[warp];
    for (int w = w0; w < w1; ++w) {
        uint32_t v = bits[w];
        if (base >= keep_n) {
            bits[w] = 0u;
        } else {
            const uint32_t pc = uint32_t(__popc(v));
            if (base + pc > keep_n) {
                uint32_t rem = keep_n - base;
                uint32_t masked = 0u;
                while (rem > 0u && v != 0u) {
                    const uint32_t lsb = v & (~v + 1u);
                    masked |= lsb;
                    v ^= lsb;
                    --rem;
                }
                bits[w] = masked;
            }
            base += pc;
        }
    }
    __syncthreads();
}

// Emits set bit positions of `bits[0..words)` in ascending order into `out_row[0..top_k)` and pads with -1.
__device__ __forceinline__ void dsa_bitset_emit(const uint32_t* bits, int words, int32_t* out_row, int64_t top_k,
                                                int count, DsaScanScratch& sc) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int per = (words + kDsaSelectThreads - 1) / kDsaSelectThreads;
    const int w0 = tid * per;
    const int w1 = w0 + per < words ? w0 + per : words;
    uint32_t local = 0u;
    for (int w = w0; w < w1; ++w)
        local += uint32_t(__popc(bits[w]));
    const uint32_t w_inc = qsa_detail::warp_inclusive_scan_u32(local);
    if (lane == WARP_SIZE - 1)
        sc.wsum[warp] = w_inc;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < kDsaScoreWarps; ++w) {
            sc.woff[w] = run;
            run += sc.wsum[w];
        }
    }
    __syncthreads();
    uint32_t pos = (w_inc - local) + sc.woff[warp];
    for (int w = w0; w < w1; ++w) {
        uint32_t v = bits[w];
        while (v != 0u) {
            const int bit = __ffs(v) - 1;
            v &= v - 1u;
            if (int64_t(pos) < top_k)
                out_row[pos] = int32_t(w * 32 + bit);
            ++pos;
        }
    }
    for (int64_t j = int64_t(count) + tid; j < top_k; j += kDsaSelectThreads)
        out_row[j] = -1;
}

// Descending-bin histogram scan: finds the bin containing the k_rem-th largest count and the number of counts
// strictly above it (sc.win_bin / sc.win_above). Requires blockDim = (32, 8).
__device__ __forceinline__ void dsa_hist_win_desc_sc(const uint32_t* hist, int nbins, uint32_t k_rem,
                                                     DsaScanScratch& sc) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int per = nbins >= kDsaSelectThreads ? nbins / kDsaSelectThreads : 1;
    const int active_threads = nbins >= kDsaSelectThreads ? kDsaSelectThreads : nbins;
    uint32_t local_sum = 0u;
    if (tid < active_threads) {
        const int base = tid * per;
        for (int j = 0; j < per; ++j)
            local_sum += hist[nbins - 1 - (base + j)];
    }
    const uint32_t w_inc = qsa_detail::warp_inclusive_scan_u32(local_sum);
    if (lane == WARP_SIZE - 1)
        sc.wsum[warp] = w_inc;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < kDsaScoreWarps; ++w) {
            sc.woff[w] = run;
            run += sc.wsum[w];
        }
        sc.win_bin = 0u;
        sc.win_above = 0u;
    }
    __syncthreads();
    const uint32_t cum_hi = w_inc + sc.woff[warp];
    const uint32_t above_thread = cum_hi - local_sum;
    if (tid < active_threads && above_thread < k_rem && cum_hi >= k_rem) {
        uint32_t a = above_thread;
        const int base = tid * per;
        for (int j = 0; j < per; ++j) {
            const int bin = nbins - 1 - (base + j);
            const uint32_t c = hist[bin];
            if (a + c >= k_rem) {
                sc.win_bin = uint32_t(bin);
                sc.win_above = a;
                break;
            }
            a += c;
        }
    }
    __syncthreads();
}

// Per-device CUDA function attribute setup for the TP merge kernel.
Status dsa_tp_init();

} // namespace am::kernels::dsa_detail
