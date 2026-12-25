// MLA TP=2 indexer exchange helpers: token-sharded prefill encode/decode over selected cells, and context-split
// decode pack/merge over pooled indexer candidates (global top-pool merge before expanding to cells plus unique
// tail cells).

#include "base/log.h"
#include "base/result.h"
#include "gpu/device.h"
#include "kernels/arch/dsa_internal.cuh"
#include "kernels/arch/mla.h"
#include "kernels/arch/mla_internal.cuh"
#include "kernels/arch/qsa_internal.cuh"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace am::kernels {

using namespace dsa_detail;
using namespace mla_detail;
using namespace qsa_detail;

namespace {

__global__ void k_mla_tp_encode_inplace(uint32_t* sel_pos, int64_t n_tokens, int64_t top_k, int64_t split_tokens,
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

__global__ void k_mla_tp_decode_inplace(uint32_t* sel_pos, int32_t* sel_count, int64_t n_tokens, int64_t top_k) {
    const int64_t tok = int64_t(blockIdx.x);
    if (tok >= n_tokens)
        return;
    __shared__ int warp_sums[kIndexerScoreWarps];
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
        for (int w = 0; w < kIndexerScoreWarps; ++w)
            total += warp_sums[w];
        sel_count[tok] = total;
    }
}

__global__ void k_mla_tp_pack(float* ws, const int32_t* sel_pos, int64_t n_pool_slots, int rank) {
    float* idx_self = ws + int64_t(rank) * n_pool_slots;
    float* idx_peer = ws + int64_t(1 - rank) * n_pool_slots;
    float* score_self = ws + int64_t(2 + rank) * n_pool_slots;
    float* score_peer = ws + int64_t(2 + (1 - rank)) * n_pool_slots;
    for (int64_t j = int64_t(threadIdx.x); j < n_pool_slots; j += int64_t(blockDim.x)) {
        const int32_t v = sel_pos[j];
        if (v >= 0) {
            idx_self[j] = float(v + 1);
        } else {
            idx_self[j] = 0.0f;
            score_self[j] = 0.0f; // never let stale/NaN scores through all_reduce
        }
        idx_peer[j] = 0.0f;
        score_peer[j] = 0.0f;
    }
}

__global__ void __launch_bounds__(kIndexerSelectThreads)
    k_mla_tp_merge(const float* __restrict__ ws, int64_t top_k, int64_t kpool, int64_t n_pool_slots, int64_t pool_cap,
                   bool select_tail, const int32_t* __restrict__ cells, int32_t* __restrict__ sel_pos_out,
                   int32_t* __restrict__ sel_count_out) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int32_t cell = __ldg(&cells[0]);
    if (cell < 0) {
        for (int64_t j = int64_t(tid); j < top_k; j += kIndexerSelectThreads)
            sel_pos_out[j] = -1;
        if (tid == 0)
            sel_count_out[0] = 0;
        return;
    }

    const size_t max_cands = size_t(2 * n_pool_slots);
    extern __shared__ __align__(16) std::byte dyn[];
    int32_t* cand_pool = reinterpret_cast<int32_t*>(dyn);
    uint32_t* cand_key = reinterpret_cast<uint32_t*>(cand_pool + max_cands);
    uint32_t* sort_a = cand_key + max_cands;
    uint32_t* sort_b = sort_a + size_t(pool_cap);
    uint32_t* hist = sort_b + size_t(pool_cap);
    __shared__ DsaScanScratch scan;
    __shared__ uint32_t s_wh[kDsaScoreWarps * 16];
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_sel_count;
    __shared__ uint32_t s_max_pool;
    if (tid == 0) {
        s_count = 0u;
        s_sel_count = 0u;
        s_max_pool = 0u;
    }
    __syncthreads();

    const float* idx0 = ws;
    const float* idx1 = ws + n_pool_slots;
    const float* score0 = ws + 2 * n_pool_slots;
    const float* score1 = ws + 3 * n_pool_slots;
    for (int rank = 0; rank < 2; ++rank) {
        const float* idx = rank == 0 ? idx0 : idx1;
        const float* score = rank == 0 ? score0 : score1;
        for (int64_t j = int64_t(tid); j < n_pool_slots; j += kIndexerSelectThreads) {
            const float e = __ldg(&idx[j]);
            if (e > 0.0f) {
                const int32_t pool = int32_t(e) - 1;
                const float sc = __ldg(&score[j]);
                const uint32_t key = float_to_monotone(sc == 0.0f ? 0.0f : sc);
                const uint32_t pos = atomicAdd(&s_count, 1u);
                if (pos < max_cands) {
                    cand_pool[pos] = pool;
                    cand_key[pos] = key;
                }
                atomicMax(&s_max_pool, uint32_t(pool));
            }
        }
    }
    __syncthreads();
    const int total = int(s_count);
    const int keep = total < int(pool_cap) ? total : int(pool_cap);
    const uint32_t* sorted = nullptr;
    if (total > 0) {
        if (total <= int(pool_cap)) {
            for (int i = tid; i < total; i += kIndexerSelectThreads)
                sort_a[i] = uint32_t(cand_pool[i]);
            __syncthreads();
        } else {
            uint32_t prefix = 0u;
            uint32_t keep_bits = 0u;
            uint32_t rem = uint32_t(pool_cap);
            int bits_done = 0;
            while (bits_done < 32) {
                const int remaining = 32 - bits_done;
                const int width = remaining >= kIndexerHistBits ? kIndexerHistBits : remaining;
                const int shift = remaining - width;
                const uint32_t dmask = (uint32_t(1) << width) - 1u;
                const int nbins = 1 << width;
                for (int b = tid; b < nbins; b += kIndexerSelectThreads)
                    hist[b] = 0u;
                __syncthreads();
                for (int i = tid; i < total; i += kIndexerSelectThreads) {
                    const uint32_t key = cand_key[i];
                    if ((key & keep_bits) == prefix)
                        atomicAdd(&hist[(key >> shift) & dmask], 1u);
                }
                __syncthreads();
                dsa_hist_win_desc_sc(hist, nbins, rem, scan);
                const uint32_t win = scan.win_bin;
                const uint32_t above = scan.win_above;
                prefix |= (win << shift);
                keep_bits |= (dmask << shift);
                rem -= above;
                bits_done += width;
            }
            if (tid == 0)
                s_sel_count = 0u;
            __syncthreads();
            for (int i = tid; i < total; i += kIndexerSelectThreads) {
                const uint32_t key = cand_key[i];
                const int32_t pool = cand_pool[i];
                bool sel = key > prefix;
                if (!sel && key == prefix) {
                    uint32_t rank = 0u;
                    for (int j = 0; j < total; ++j)
                        if (cand_key[j] == prefix && cand_pool[j] < pool)
                            ++rank;
                    sel = rank < rem;
                }
                if (sel) {
                    const uint32_t pos = atomicAdd(&s_sel_count, 1u);
                    if (pos < size_t(pool_cap))
                        sort_a[pos] = uint32_t(pool);
                }
            }
            __syncthreads();
        }
        int cell_bits = 4;
        while (cell_bits < 32 && (uint64_t(1) << cell_bits) <= uint64_t(s_max_pool))
            cell_bits += 4;
        uint32_t* sorted_ptr = dsa_radix_sort_cells<uint32_t>(sort_a, sort_b, keep, cell_bits, s_wh, scan);
        sorted = sorted_ptr;
    }
    const int64_t total_cells =
        emit_pool_cells(reinterpret_cast<const int32_t*>(sorted), keep, cell, kpool, select_tail, top_k, sel_pos_out);
    if (tid == 0)
        sel_count_out[0] = int32_t(total_cells);
}

} // namespace

namespace mla_detail {

Status mla_tp_init() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const size_t optin = info.smem_per_block_optin;
    const auto* fn = reinterpret_cast<const void*>(&k_mla_tp_merge);
    const gpu::KernelOccupancy occ = gpu::kernel_occupancy(fn, kIndexerSelectThreads, 0);
    const size_t avail = optin > occ.static_smem ? (optin - occ.static_smem) / 128 * 128 : 0;
    const size_t min_need = mla_align_up((size_t(kIndexerHistBins) + 2) * sizeof(uint32_t));
    if (min_need > avail)
        fatal("mla_tp_init: tp_merge needs {} B dynamic shared memory, device allows {} B", min_need, avail);
    const cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(avail));
    if (err != cudaSuccess)
        return make_error("mla_tp_init: tp_merge ({})", cudaGetErrorString(err));
    gpu::check_last_error("mla_tp_init");
    return {};
}

} // namespace mla_detail

size_t mla_indexer_tp_merge_workspace_bytes(int64_t top_k, int64_t kpool) {
    if (top_k <= 0)
        return 0;
    if (kpool <= 0 || top_k % kpool != 0)
        fatal("mla_indexer_tp_merge_workspace_bytes: invalid top_k {} / kpool {}", top_k, kpool);
    return mla_align_up(size_t(4) * size_t(top_k / kpool) * sizeof(float));
}

void mla_indexer_tp_encode_inplace(int32_t* sel_pos, int64_t n_tokens, int64_t top_k, int64_t split_tokens, int rank,
                                   cudaStream_t stream) {
    if (n_tokens <= 0 || top_k <= 0)
        return;
    if (sel_pos == nullptr)
        fatal("mla_indexer_tp_encode_inplace: sel_pos is null");
    k_mla_tp_encode_inplace<<<unsigned(n_tokens), kIndexerSelectThreads, 0, stream>>>(
        reinterpret_cast<uint32_t*>(sel_pos), n_tokens, top_k, split_tokens, rank);
    gpu::check_last_error("mla_indexer_tp_encode_inplace");
}

void mla_indexer_tp_decode_inplace(int32_t* sel_pos, int32_t* sel_count, int64_t n_tokens, int64_t top_k,
                                   cudaStream_t stream) {
    if (n_tokens <= 0 || top_k <= 0)
        return;
    if (sel_pos == nullptr || sel_count == nullptr)
        fatal("mla_indexer_tp_decode_inplace: sel_pos and sel_count are required");
    k_mla_tp_decode_inplace<<<unsigned(n_tokens), kIndexerSelectThreads, 0, stream>>>(
        reinterpret_cast<uint32_t*>(sel_pos), sel_count, n_tokens, top_k);
    gpu::check_last_error("mla_indexer_tp_decode_inplace");
}

void mla_indexer_tp_pack(float* ws, const int32_t* sel_pos, int64_t top_k, int64_t kpool, int rank,
                         cudaStream_t stream) {
    if (top_k <= 0)
        return;
    if (kpool <= 0 || top_k % kpool != 0)
        fatal("mla_indexer_tp_pack: invalid top_k {} / kpool {}", top_k, kpool);
    if (rank != 0 && rank != 1)
        fatal("mla_indexer_tp_pack: rank {} must be 0 or 1", rank);
    if (ws == nullptr || sel_pos == nullptr)
        fatal("mla_indexer_tp_pack: ws and sel_pos are required");
    const int64_t n_pool_slots = top_k / kpool;
    k_mla_tp_pack<<<1u, kIndexerSelectThreads, 0, stream>>>(ws, sel_pos, n_pool_slots, rank);
    gpu::check_last_error("mla_indexer_tp_pack");
}

void mla_indexer_tp_merge(const float* ws, int64_t top_k, int64_t kpool, bool select_tail, const int32_t* cells,
                          int32_t* sel_pos_out, int32_t* sel_count_out, cudaStream_t stream) {
    if (top_k <= 0)
        return;
    if (kpool <= 0 || top_k % kpool != 0)
        fatal("mla_indexer_tp_merge: invalid top_k {} / kpool {}", top_k, kpool);
    const int64_t n_pool_slots = top_k / kpool;
    if (select_tail && n_pool_slots < 2)
        fatal("mla_indexer_tp_merge: select_tail requires top_k/kpool >= 2 (top_k={} kpool={})", top_k, kpool);
    if (ws == nullptr || cells == nullptr || sel_pos_out == nullptr || sel_count_out == nullptr)
        fatal("mla_indexer_tp_merge: ws, cells, sel_pos_out and sel_count_out are required");
    const int64_t pool_cap = n_pool_slots - (select_tail ? 1 : 0);
    const size_t max_cands = size_t(2 * n_pool_slots);
    const size_t smem = mla_align_up(max_cands * (sizeof(int32_t) + sizeof(uint32_t)) +
                                     size_t(2) * size_t(pool_cap) * sizeof(uint32_t) +
                                     size_t(kIndexerHistBins) * sizeof(uint32_t));
    const size_t optin = gpu::current_device_info().smem_per_block_optin;
    if (smem + 2048 > optin)
        fatal("mla_indexer_tp_merge: top_k {} needs {} B shared memory, device allows {} B", top_k, smem, optin);
    k_mla_tp_merge<<<1u, dim3(WARP_SIZE, kIndexerScoreWarps, 1u), smem, stream>>>(
        ws, top_k, kpool, n_pool_slots, pool_cap, select_tail, cells, sel_pos_out, sel_count_out);
    gpu::check_last_error("mla_indexer_tp_merge");
}

} // namespace am::kernels
