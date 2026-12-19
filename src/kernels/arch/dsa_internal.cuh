#pragma once

// Shared constants and device helpers for the DSA selection and TP exchange translation units.

#include "base/result.h"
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

// Per-device CUDA function attribute setup for the TP merge kernel.
Status dsa_tp_init();

} // namespace am::kernels::dsa_detail
