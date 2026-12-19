// DSA TP=2 indexer exchange helpers: token-sharded prefill encode/decode and context-split decode pack/merge.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/dsa.h"
#include "kernels/arch/dsa_internal.cuh"
#include "kernels/arch/qsa_internal.cuh"

#include <cstdint>

namespace am::kernels {

using namespace dsa_detail;
using namespace qsa_detail;

namespace {

__global__ void k_dsa_tp_encode_inplace(uint32_t* sel_pos, int64_t n_tokens, int64_t top_k, int64_t split_tokens,
                                        int rank) {
    const int64_t tok = int64_t(blockIdx.x);
    if (tok >= n_tokens)
        return;
    uint32_t* row = sel_pos + tok * top_k;
    const bool owned = rank == 0 ? tok < split_tokens : tok >= split_tokens;
    for (int64_t j = int64_t(threadIdx.x); j < top_k; j += int64_t(blockDim.x)) {
        if (owned) {
            const int32_t v = static_cast<int32_t>(row[j]);
            const float enc = v >= 0 ? float(v + 1) : 0.0f;
            row[j] = __float_as_uint(enc);
        } else {
            row[j] = 0u; // +0.0f
        }
    }
}

__global__ void k_dsa_tp_decode_inplace(uint32_t* sel_pos, int32_t* sel_count, int64_t n_tokens, int64_t top_k) {
    const int64_t tok = int64_t(blockIdx.x);
    if (tok >= n_tokens)
        return;
    __shared__ int warp_sums[kDsaScoreWarps];
    uint32_t* row = sel_pos + tok * top_k;
    int32_t local = 0;
    for (int64_t j = int64_t(threadIdx.x); j < top_k; j += int64_t(blockDim.x)) {
        const float enc = __uint_as_float(row[j]);
        const int32_t v = enc > 0.0f ? int32_t(enc) - 1 : -1;
        row[j] = uint32_t(v);
        local += v >= 0 ? 1 : 0;
    }
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int sum = warp_reduce_sum(local);
    if (lane == 0)
        warp_sums[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int w = 0; w < kDsaScoreWarps; ++w)
            total += warp_sums[w];
        sel_count[tok] = total;
    }
}

__global__ void k_dsa_tp_pack(float* ws, const int32_t* sel_pos, int64_t top_k, int rank) {
    float* idx_self = ws + int64_t(rank) * top_k;
    float* idx_peer = ws + int64_t(1 - rank) * top_k;
    float* score_self = ws + int64_t(2 + rank) * top_k;
    float* score_peer = ws + int64_t(2 + (1 - rank)) * top_k;
    for (int64_t j = int64_t(threadIdx.x); j < top_k; j += int64_t(blockDim.x)) {
        const int32_t v = sel_pos[j];
        if (v >= 0) {
            idx_self[j] = float(v + 1);
        } else {
            idx_self[j] = 0.0f;
            score_self[j] = 0.0f; // selection leaves unused score slots untouched
        }
        idx_peer[j] = 0.0f;
        score_peer[j] = 0.0f;
    }
}

__global__ void __launch_bounds__(kDsaSelectThreads) k_dsa_tp_merge(const float* __restrict__ ws, int64_t top_k,
                                                                    int32_t* __restrict__ sel_pos_out,
                                                                    int32_t* __restrict__ sel_count_out,
                                                                    int n_sort_max) {
    extern __shared__ __align__(16) uint64_t cand[];
    __shared__ uint32_t s_count;
    const int64_t tok = int64_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0)
        s_count = 0u;
    __syncthreads();
    const float* idx0 = ws;
    const float* idx1 = ws + top_k;
    const float* score0 = ws + 2 * top_k;
    const float* score1 = ws + 3 * top_k;
    for (int64_t j = int64_t(tid); j < top_k; j += int64_t(blockDim.x)) {
        const float e0 = idx0[j];
        if (e0 > 0.0f) {
            const uint32_t cell = uint32_t(int(e0) - 1);
            const uint32_t pos = atomicAdd(&s_count, 1u);
            cand[pos] = (uint64_t(float_to_monotone(score0[j])) << 32) | uint64_t(~cell);
        }
        const float e1 = idx1[j];
        if (e1 > 0.0f) {
            const uint32_t cell = uint32_t(int(e1) - 1);
            const uint32_t pos = atomicAdd(&s_count, 1u);
            cand[pos] = (uint64_t(float_to_monotone(score1[j])) << 32) | uint64_t(~cell);
        }
    }
    __syncthreads();
    const int total = int(s_count);
    int32_t* out_row = sel_pos_out + tok * top_k;
    if (total <= 0) {
        for (int64_t j = int64_t(tid); j < top_k; j += int64_t(blockDim.x))
            out_row[j] = -1;
        if (tid == 0)
            sel_count_out[tok] = 0;
        return;
    }
    const int sort_max = n_sort_max;
    for (int i = tid; i < sort_max; i += kDsaSelectThreads)
        cand[i] = i < total ? cand[i] : 0ull;
    __syncthreads();
    dsa_bitonic_sort(cand, sort_max, false); // descending composite = best score, lowest cell tie
    const int keep = total < int(top_k) ? total : int(top_k);
    int n_keep = 1;
    while (n_keep < keep)
        n_keep <<= 1;
    for (int i = tid; i < n_keep; i += kDsaSelectThreads) {
        if (i < keep) {
            const uint32_t cell = ~uint32_t(cand[i] & 0xFFFFFFFFu);
            cand[i] = uint64_t(cell) << 32;
        } else {
            cand[i] = ~uint64_t(0);
        }
    }
    __syncthreads();
    dsa_bitonic_sort(cand, n_keep, true); // ascending cell order
    for (int64_t j = int64_t(tid); j < top_k; j += int64_t(blockDim.x)) {
        out_row[j] = j < keep ? int32_t(uint32_t(cand[j] >> 32)) : -1;
    }
    if (tid == 0)
        sel_count_out[tok] = keep;
}

} // namespace

namespace dsa_detail {

Status dsa_tp_init() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const size_t optin = info.smem_per_block_optin;
    const auto* fn = reinterpret_cast<const void*>(&k_dsa_tp_merge);
    const gpu::KernelOccupancy occ = gpu::kernel_occupancy(fn, kDsaSelectThreads, 0);
    const size_t avail = optin > occ.static_smem ? (optin - occ.static_smem) / 128 * 128 : 0;
    const cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(avail));
    if (err != cudaSuccess)
        return make_error("dsa_tp_init: tp_merge ({})", cudaGetErrorString(err));
    gpu::check_last_error("dsa_tp_init");
    return {};
}

} // namespace dsa_detail

size_t dsa_indexer_tp_merge_workspace_bytes(int64_t top_k) {
    if (top_k <= 0)
        return 0;
    return dsa_align_up(size_t(4) * size_t(top_k) * sizeof(float));
}

void dsa_indexer_tp_encode_inplace(int32_t* sel_pos, int64_t n_tokens, int64_t top_k, int64_t split_tokens,
                                   int rank, cudaStream_t stream) {
    if (n_tokens <= 0 || top_k <= 0)
        return;
    k_dsa_tp_encode_inplace<<<unsigned(n_tokens), kDsaSelectThreads, 0, stream>>>(
        reinterpret_cast<uint32_t*>(sel_pos), n_tokens, top_k, split_tokens, rank);
    gpu::check_last_error("dsa_tp_encode");
}

void dsa_indexer_tp_decode_inplace(int32_t* sel_pos, int32_t* sel_count, int64_t n_tokens, int64_t top_k,
                                   cudaStream_t stream) {
    if (n_tokens <= 0 || top_k <= 0)
        return;
    k_dsa_tp_decode_inplace<<<unsigned(n_tokens), kDsaSelectThreads, 0, stream>>>(
        reinterpret_cast<uint32_t*>(sel_pos), sel_count, n_tokens, top_k);
    gpu::check_last_error("dsa_tp_decode");
}

void dsa_indexer_tp_pack(float* ws, const int32_t* sel_pos, int64_t top_k, int rank, cudaStream_t stream) {
    if (top_k <= 0)
        return;
    k_dsa_tp_pack<<<1u, kDsaSelectThreads, 0, stream>>>(ws, sel_pos, top_k, rank);
    gpu::check_last_error("dsa_tp_pack");
}

void dsa_indexer_tp_merge(const float* ws, int64_t top_k, int32_t* sel_pos_out, int32_t* sel_count_out,
                          cudaStream_t stream) {
    if (top_k <= 0)
        return;
    int sort_max = 1;
    while (sort_max < 2 * top_k)
        sort_max <<= 1;
    const size_t smem = size_t(sort_max) * sizeof(uint64_t);
    const size_t optin = gpu::current_device_info().smem_per_block_optin;
    if (smem + 2048 > optin)
        fatal("dsa_indexer_tp_merge: top_k {} needs {} B shared memory, device allows {} B", top_k, smem, optin);
    k_dsa_tp_merge<<<1u, kDsaSelectThreads, smem, stream>>>(ws, top_k, sel_pos_out, sel_count_out, sort_max);
    gpu::check_last_error("dsa_tp_merge");
}

} // namespace am::kernels
