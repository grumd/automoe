// DSA TP=2 indexer exchange helpers: token-sharded prefill encode/decode and context-split decode pack/merge.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/dsa.h"
#include "kernels/arch/dsa_internal.cuh"
#include "kernels/arch/qsa_internal.cuh"

#include <algorithm>
#include <cstdint>

namespace am::kernels {

using namespace dsa_detail;
using namespace qsa_detail;

namespace {

constexpr int kDsaTpHistBits = 12;
constexpr int kDsaTpHistBins = 1 << kDsaTpHistBits;
constexpr int kDsaTpBitsetMaxCells = 65536;
constexpr int kDsaTpBitsetWords = kDsaTpBitsetMaxCells / 32;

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
                                                                    int n_keep_max) {
    extern __shared__ __align__(16) std::byte dyn[];
    const size_t cand_bytes = size_t(2 * top_k) * sizeof(uint64_t);
    uint64_t* cand = reinterpret_cast<uint64_t*>(dyn);
    uint32_t* hist = reinterpret_cast<uint32_t*>(dyn + cand_bytes);
    uint32_t* bits = hist + kDsaTpHistBins;
    uint64_t* sel_buf = reinterpret_cast<uint64_t*>(dyn + cand_bytes);

    __shared__ uint32_t s_count;
    __shared__ uint32_t s_max_cell;
    __shared__ uint32_t s_sel_count;
    __shared__ uint64_t s_prefix;
    __shared__ uint64_t s_keep;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_done;
    __shared__ DsaScanScratch scan;

    const int64_t tok = int64_t(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const uint32_t low_mask = lane == 0 ? 0u : ((1u << lane) - 1u);

    if (tid == 0) {
        s_count = 0u;
        s_max_cell = 0u;
        s_sel_count = 0u;
    }
    __syncthreads();

    const float* idx0 = ws;
    const float* idx1 = ws + top_k;
    const float* score0 = ws + 2 * top_k;
    const float* score1 = ws + 3 * top_k;
    uint32_t local_max_cell = 0u;
    for (int64_t base = 0; base < top_k; base += kDsaSelectThreads) {
        const int64_t j = base + tid;
        const bool in_range = j < top_k;

        const float e0 = in_range ? __ldg(&idx0[j]) : 0.0f;
        const bool v0 = e0 > 0.0f;
        const uint32_t m0 = __ballot_sync(0xffffffffu, v0);
        uint32_t wbase0 = 0u;
        if (lane == 0 && m0 != 0u)
            wbase0 = atomicAdd(&s_count, uint32_t(__popc(m0)));
        wbase0 = __shfl_sync(0xffffffffu, wbase0, 0);
        if (v0) {
            const uint32_t cell = uint32_t(int(e0) - 1);
            const uint32_t rank = uint32_t(__popc(m0 & low_mask));
            cand[wbase0 + rank] = (uint64_t(float_to_monotone(__ldg(&score0[j]))) << 32) | uint64_t(~cell);
            if (cell > local_max_cell)
                local_max_cell = cell;
        }

        const float e1 = in_range ? __ldg(&idx1[j]) : 0.0f;
        const bool v1 = e1 > 0.0f;
        const uint32_t m1 = __ballot_sync(0xffffffffu, v1);
        uint32_t wbase1 = 0u;
        if (lane == 0 && m1 != 0u)
            wbase1 = atomicAdd(&s_count, uint32_t(__popc(m1)));
        wbase1 = __shfl_sync(0xffffffffu, wbase1, 0);
        if (v1) {
            const uint32_t cell = uint32_t(int(e1) - 1);
            const uint32_t rank = uint32_t(__popc(m1 & low_mask));
            cand[wbase1 + rank] = (uint64_t(float_to_monotone(__ldg(&score1[j]))) << 32) | uint64_t(~cell);
            if (cell > local_max_cell)
                local_max_cell = cell;
        }
    }
    const uint32_t wmax = dsa_warp_max_u32(local_max_cell);
    if (lane == 0 && wmax > 0u)
        atomicMax(&s_max_cell, wmax);
    __syncthreads();

    const int total = int(s_count);
    int32_t* out_row = sel_pos_out + tok * top_k;
    if (total <= 0) {
        for (int64_t j = int64_t(tid); j < top_k; j += kDsaSelectThreads)
            out_row[j] = -1;
        if (tid == 0)
            sel_count_out[tok] = 0;
        return;
    }

    const bool use_bitset = s_max_cell < uint32_t(kDsaTpBitsetMaxCells);
    const int words = use_bitset ? int((s_max_cell + 32u) / 32u) : 0;

    // Fast path: every candidate fits in top_k, so skip score sorting completely.
    if (total <= int(top_k)) {
        if (use_bitset) {
            for (int i = tid; i < words; i += kDsaSelectThreads)
                bits[i] = 0u;
            __syncthreads();
            for (int i = tid; i < total; i += kDsaSelectThreads) {
                const uint32_t cell = ~uint32_t(cand[i] & 0xFFFFFFFFu);
                atomicOr(&bits[cell >> 5], 1u << (cell & 31));
            }
            __syncthreads();
            dsa_bitset_emit(bits, words, out_row, top_k, total, scan);
        } else {
            int n_keep = 1;
            while (n_keep < total)
                n_keep <<= 1;
            for (int i = tid; i < n_keep; i += kDsaSelectThreads) {
                if (i < total) {
                    const uint32_t cell = ~uint32_t(cand[i] & 0xFFFFFFFFu);
                    cand[i] = uint64_t(cell) << 32;
                } else {
                    cand[i] = ~uint64_t(0);
                }
            }
            __syncthreads();
            dsa_bitonic_sort(cand, n_keep, true);
            for (int64_t j = int64_t(tid); j < top_k; j += kDsaSelectThreads)
                out_row[j] = j < total ? int32_t(uint32_t(cand[j] >> 32)) : -1;
        }
        if (tid == 0)
            sel_count_out[tok] = total;
        return;
    }

    // total > top_k: find exact K-th largest threshold via descending 12-bit radix histogram passes.
    const int K = int(top_k);
    if (tid == 0) {
        s_prefix = 0ull;
        s_keep = 0ull;
        s_rem = uint32_t(K);
        s_done = 0u;
    }
    __syncthreads();

    int bits_done = 0;
    while (bits_done < 64) {
        const int remaining = bits_done < 32 ? (32 - bits_done) : (64 - bits_done);
        const int width = remaining >= kDsaTpHistBits ? kDsaTpHistBits : remaining;
        const int shift = 64 - bits_done - width;
        const uint32_t dmask = (uint32_t(1) << width) - 1u;
        const int nbins = 1 << width;

        for (int b = tid; b < nbins; b += kDsaSelectThreads)
            hist[b] = 0u;
        __syncthreads();

        const uint64_t cur_prefix = s_prefix;
        const uint64_t cur_keep = s_keep;
        for (int i = tid; i < total; i += kDsaSelectThreads) {
            const uint64_t v = cand[i];
            if ((v & cur_keep) == cur_prefix) {
                const uint32_t digit = uint32_t((v >> shift) & dmask);
                atomicAdd(&hist[digit], 1u);
            }
        }
        __syncthreads();

        const uint32_t rem = s_rem;
        dsa_hist_win_desc_sc(hist, nbins, rem, scan);
        if (tid == 0) {
            const uint64_t win = scan.win_bin;
            const uint32_t above = scan.win_above;
            const uint32_t group = hist[win];
            const uint32_t new_rem = rem - above;
            s_prefix = cur_prefix | (win << shift);
            s_keep = cur_keep | (uint64_t(dmask) << shift);
            s_rem = new_rem;
            if (group == new_rem)
                s_done = 1u;
        }
        __syncthreads();
        bits_done += width;
        if (s_done != 0u)
            break;
        if (bits_done == 32 && use_bitset) {
            // Exact score-cutoff tie spanning more than rem slots: keep strictly higher scores + lowest tied cells.
            for (int i = tid; i < words; i += kDsaSelectThreads)
                bits[i] = 0u;
            __syncthreads();
            const uint32_t win_skey = uint32_t(s_prefix >> 32);
            for (int i = tid; i < total; i += kDsaSelectThreads) {
                const uint64_t v = cand[i];
                if (uint32_t(v >> 32) == win_skey) {
                    const uint32_t cell = ~uint32_t(v & 0xFFFFFFFFu);
                    atomicOr(&bits[cell >> 5], 1u << (cell & 31));
                }
            }
            __syncthreads();
            dsa_bitset_trim_first(bits, words, s_rem, scan);
            for (int i = tid; i < total; i += kDsaSelectThreads) {
                const uint64_t v = cand[i];
                if (uint32_t(v >> 32) > win_skey) {
                    const uint32_t cell = ~uint32_t(v & 0xFFFFFFFFu);
                    atomicOr(&bits[cell >> 5], 1u << (cell & 31));
                }
            }
            __syncthreads();
            dsa_bitset_emit(bits, words, out_row, top_k, K, scan);
            if (tid == 0)
                sel_count_out[tok] = K;
            return;
        }
    }

    const uint64_t final_prefix = s_prefix;
    const uint64_t final_keep = s_keep;
    if (use_bitset) {
        for (int i = tid; i < words; i += kDsaSelectThreads)
            bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < total; i += kDsaSelectThreads) {
            const uint64_t v = cand[i];
            if ((v & final_keep) >= final_prefix) {
                const uint32_t cell = ~uint32_t(v & 0xFFFFFFFFu);
                atomicOr(&bits[cell >> 5], 1u << (cell & 31));
            }
        }
        __syncthreads();
        dsa_bitset_emit(bits, words, out_row, top_k, K, scan);
    } else {
        // Disjoint output buffer (overlaps hist+bits) for cells >= 65536.
        for (int base = 0; base < total; base += kDsaSelectThreads) {
            const int i = base + tid;
            const uint64_t v = i < total ? cand[i] : 0ull;
            const bool keep = i < total && (v & final_keep) >= final_prefix;
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            uint32_t wbase = 0u;
            if (lane == 0 && mask != 0u)
                wbase = atomicAdd(&s_sel_count, uint32_t(__popc(mask)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (keep) {
                const uint32_t cell = ~uint32_t(v & 0xFFFFFFFFu);
                sel_buf[wbase + uint32_t(__popc(mask & low_mask))] = uint64_t(cell) << 32;
            }
        }
        for (int i = K + tid; i < n_keep_max; i += kDsaSelectThreads)
            sel_buf[i] = ~uint64_t(0);
        __syncthreads();
        dsa_bitonic_sort(sel_buf, n_keep_max, true);
        for (int64_t j = int64_t(tid); j < top_k; j += kDsaSelectThreads)
            out_row[j] = j < K ? int32_t(uint32_t(sel_buf[j] >> 32)) : -1;
    }
    if (tid == 0)
        sel_count_out[tok] = K;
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
    int n_keep_max = 1;
    while (n_keep_max < top_k)
        n_keep_max <<= 1;
    const size_t cand_bytes = size_t(2 * top_k) * sizeof(uint64_t);
    const size_t hist_bytes = size_t(kDsaTpHistBins) * sizeof(uint32_t);
    const size_t bits_bytes = size_t(kDsaTpBitsetWords) * sizeof(uint32_t);
    const size_t aux_bytes = std::max(hist_bytes + bits_bytes, size_t(n_keep_max) * sizeof(uint64_t));
    const size_t smem = cand_bytes + aux_bytes;
    const size_t optin = gpu::current_device_info().smem_per_block_optin;
    if (smem + 2048 > optin)
        fatal("dsa_indexer_tp_merge: top_k {} needs {} B shared memory, device allows {} B", top_k, smem, optin);
    k_dsa_tp_merge<<<1u, dim3(WARP_SIZE, kDsaScoreWarps, 1u), smem, stream>>>(ws, top_k, sel_pos_out, sel_count_out,
                                                                               n_keep_max);
    gpu::check_last_error("dsa_tp_merge");
}

} // namespace am::kernels
