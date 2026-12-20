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

inline size_t dsa_align_up(size_t n) {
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

__device__ __forceinline__ void dsa_bitonic_sort(uint64_t* a, int n, bool ascending) {
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x);
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += kDsaSelectThreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t ai = a[i];
                    const uint64_t aj = a[ixj];
                    const bool dir = ((i & k) == 0) == ascending;
                    const bool swap = dir ? (ai > aj) : (ai < aj);
                    if (swap) {
                        a[i] = aj;
                        a[ixj] = ai;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Shared-memory scan scratch shared by descending histogram search and bitset helpers (blockDim = 256 threads).
struct DsaScanScratch {
    uint32_t wsum[kDsaScoreWarps];
    uint32_t woff[kDsaScoreWarps];
    uint32_t win_bin;
    uint32_t win_above;
};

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
