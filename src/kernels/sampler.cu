#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/common.cuh"
#include "kernels/sampler.h"

#include <climits>
#include <cmath>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kNumWarps = kBlockThreads / WARP_SIZE;
constexpr size_t kWsAlign = 256;

size_t align_up(size_t n, size_t align) {
    return ((n + align - 1) / align) * align;
}

size_t per_seq_array_bytes(int64_t n_vocab) {
    return align_up(size_t(n_vocab) * sizeof(uint32_t), kWsAlign);
}

__device__ __forceinline__ bool is_nan_bits(float f) {
    return (__float_as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Maps IEEE-754 float to a uint32 key whose unsigned ascending order is descending float order.
// Normalizes -0.0f to +0.0f so ties between -0.0 and +0.0 break by token id; NaN maps last.
__device__ __forceinline__ uint32_t float_to_desc_key(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return 0xFFFFFFFFu;
    if ((u & 0x7FFFFFFFu) == 0u)
        u = 0u;
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ~(u ^ mask);
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Deterministic uniform draw strictly in (0, 1) keyed by (seed, step). Not by the row: a sequence draws the same
// numbers whichever batch position it lands in.
__device__ __forceinline__ float uniform_open_01(uint64_t seed, uint64_t step) {
    uint64_t h = splitmix64(seed);
    h = splitmix64(h ^ step);
    const uint32_t u24 = uint32_t(h >> 40);
    return (float(u24) + 0.5f) * (1.0f / 16777216.0f);
}

struct MaxPair {
    float val;
    int32_t id;
};

__device__ __forceinline__ MaxPair max_pair_reduce(MaxPair a, MaxPair b) {
    if (b.val > a.val || (b.val == a.val && b.id < a.id))
        return b;
    return a;
}

__device__ MaxPair block_argmax(const float* __restrict__ row, int64_t n_vocab, float* s_vals, int32_t* s_ids) {
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid >> 5;

    MaxPair best{-INFINITY, INT32_MAX};
    for (int64_t i = tid; i < n_vocab; i += kBlockThreads) {
        const float v = row[i];
        if (!is_nan_bits(v))
            best = max_pair_reduce(best, {v, int32_t(i)});
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float ov = ggml_cuda_shfl_xor(best.val, offset, WARP_SIZE);
        const int32_t oi = ggml_cuda_shfl_xor(best.id, offset, WARP_SIZE);
        best = max_pair_reduce(best, {ov, oi});
    }

    if (lane == 0) {
        s_vals[warp] = best.val;
        s_ids[warp] = best.id;
    }
    __syncthreads();

    if (warp == 0) {
        best = lane < kNumWarps ? MaxPair{s_vals[lane], s_ids[lane]} : MaxPair{-INFINITY, INT32_MAX};
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = ggml_cuda_shfl_xor(best.val, offset, WARP_SIZE);
            const int32_t oi = ggml_cuda_shfl_xor(best.id, offset, WARP_SIZE);
            best = max_pair_reduce(best, {ov, oi});
        }
        if (lane == 0) {
            if (best.id == INT32_MAX) {
                best.val = 0.0f;
                best.id = 0;
            }
            s_vals[0] = best.val;
            s_ids[0] = best.id;
        }
    }
    __syncthreads();
    const MaxPair out{s_vals[0], s_ids[0]};
    __syncthreads();
    return out;
}

__device__ float block_sum(float val, float* s_buf) {
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid >> 5;

    val = warp_reduce_sum<WARP_SIZE>(val);
    if (lane == 0)
        s_buf[warp] = val;
    __syncthreads();

    if (warp == 0) {
        val = lane < kNumWarps ? s_buf[lane] : 0.0f;
        val = warp_reduce_sum<WARP_SIZE>(val);
        if (lane == 0)
            s_buf[0] = val;
    }
    __syncthreads();
    const float out = s_buf[0];
    __syncthreads();
    return out;
}

__launch_bounds__(kBlockThreads, 1) __global__
    void k_sample_greedy(const float* __restrict__ logits, int64_t n_vocab, int32_t* __restrict__ out_ids) {
    __shared__ float s_vals[kNumWarps];
    __shared__ int32_t s_ids[kNumWarps];

    const int64_t seq = int64_t(blockIdx.x);
    const float* row = logits + seq * n_vocab;
    const MaxPair best = block_argmax(row, n_vocab, s_vals, s_ids);
    if (threadIdx.x == 0)
        out_ids[seq] = best.id;
}

__launch_bounds__(kBlockThreads, 1) __global__
    void k_sample_tokens(const float* __restrict__ logits, int64_t n_vocab, const SamplingParams* __restrict__ params,
                         int32_t* __restrict__ out_ids, uint8_t* __restrict__ workspace, size_t arr_bytes) {
    __shared__ float s_reduce[kNumWarps];
    __shared__ int32_t s_ids_red[kNumWarps];
    __shared__ float s_tile_p[kBlockThreads];
    __shared__ int32_t s_tile_id[kBlockThreads];
    __shared__ uint32_t s_all_hist[8][16];
    __shared__ uint32_t s_warp_hist[kNumWarps][16];
    __shared__ uint32_t s_bin_offset[16];
    __shared__ uint32_t s_tile_base[16];
    __shared__ int32_t s_scalar;
    __shared__ float s_scalar_f;

    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int64_t seq = int64_t(blockIdx.x);
    const float* row = logits + seq * n_vocab;
    const SamplingParams p = params[seq];

    // 1. Exact argmax (ties -> lower id).
    const MaxPair best = block_argmax(row, n_vocab, s_reduce, s_ids_red);
    if (p.temperature <= 0.0f || p.top_k == 1 || p.top_p <= 0.0f) {
        if (tid == 0)
            out_ids[seq] = best.id;
        return;
    }

    const float inv_temp = 1.0f / p.temperature;
    const float max_logit = best.val;
    const int32_t argmax_id = best.id;
    const bool use_min_p = p.min_p > 0.0f;
    const bool need_sort = (p.top_k > 0 && p.top_k < n_vocab) || (p.top_p < 1.0f);

    // 2. Fast path: temperature (+ optional min_p) with no top_k or top_p -> no sort needed.
    if (!need_sort) {
        float local_sum = 0.0f;
        for (int64_t i = tid; i < n_vocab; i += kBlockThreads) {
            const float v = row[i];
            if (!is_nan_bits(v)) {
                const float prob = expf((v - max_logit) * inv_temp);
                if (!use_min_p || int32_t(i) == argmax_id || prob >= p.min_p)
                    local_sum += prob;
            }
        }
        const float sum_p = block_sum(local_sum, s_reduce);
        const float target = uniform_open_01(p.seed, p.step) * sum_p;

        float running = 0.0f;
        int32_t chosen = argmax_id;
        for (int64_t tile = 0; tile < n_vocab; tile += kBlockThreads) {
            const int64_t idx = tile + tid;
            float prob = 0.0f;
            if (idx < n_vocab) {
                const float v = row[idx];
                if (!is_nan_bits(v)) {
                    const float pr = expf((v - max_logit) * inv_temp);
                    if (!use_min_p || int32_t(idx) == argmax_id || pr >= p.min_p)
                        prob = pr;
                }
            }
            s_tile_p[tid] = prob;
            const float tile_sum = block_sum(prob, s_reduce);
            const bool last_tile = (tile + kBlockThreads >= n_vocab);
            if (running + tile_sum >= target || last_tile) {
                if (tid == 0) {
                    float acc = running;
                    int32_t pick = argmax_id;
                    const int lim = int(min(int64_t(kBlockThreads), n_vocab - tile));
                    for (int j = 0; j < lim; ++j) {
                        if (s_tile_p[j] > 0.0f) {
                            acc += s_tile_p[j];
                            pick = int32_t(tile + j);
                            if (acc >= target)
                                break;
                        }
                    }
                    out_ids[seq] = pick;
                }
                return;
            }
            running += tile_sum;
            __syncthreads();
        }
        if (tid == 0)
            out_ids[seq] = chosen;
        return;
    }

    // 3. Sorted path (top_k and/or top_p): compact survivors into workspace and build all 8 4-bit histograms.
    uint8_t* seq_ws = workspace + size_t(seq) * (4 * arr_bytes);
    uint32_t* keys_a = reinterpret_cast<uint32_t*>(seq_ws);
    int32_t* ids_a = reinterpret_cast<int32_t*>(seq_ws + arr_bytes);
    uint32_t* keys_b = reinterpret_cast<uint32_t*>(seq_ws + 2 * arr_bytes);
    int32_t* ids_b = reinterpret_cast<int32_t*>(seq_ws + 3 * arr_bytes);

    if (tid < 128)
        s_all_hist[tid >> 4][tid & 15] = 0u;
    if (tid == 0)
        s_scalar = 0;
    __syncthreads();

    // Compact tokens passing min_p in ascending token-id order so stable LSD radix sort breaks ties to lower id.
    for (int64_t tile = 0; tile < n_vocab; tile += kBlockThreads) {
        const int64_t idx = tile + tid;
        int keep = 0;
        uint32_t key = 0xFFFFFFFFu;
        if (idx < n_vocab) {
            const float v = row[idx];
            if (!is_nan_bits(v)) {
                const float prob = expf((v - max_logit) * inv_temp);
                if (!use_min_p || int32_t(idx) == argmax_id || prob >= p.min_p) {
                    keep = 1;
                    key = float_to_desc_key(v);
                }
            }
        }
        // Warp-level prefix sum of `keep` for deterministic ascending order within tile.
        const unsigned keep_mask = __ballot_sync(0xFFFFFFFFu, keep);
        const int lane_off = __popc(keep_mask & ((1u << lane) - 1u));
        if (lane == 0)
            s_ids_red[warp] = __popc(keep_mask);
        __syncthreads();

        if (tid == 0) {
            int base = s_scalar;
            for (int w = 0; w < kNumWarps; ++w) {
                const int c = s_ids_red[w];
                s_ids_red[w] = base;
                base += c;
            }
            s_scalar = base;
        }
        __syncthreads();

        if (keep) {
            const int dst = s_ids_red[warp] + lane_off;
            keys_a[dst] = key;
            ids_a[dst] = int32_t(idx);
#pragma unroll
            for (int pass = 0; pass < 8; ++pass)
                atomicAdd(&s_all_hist[pass][(key >> (pass * 4)) & 0xFu], 1u);
        }
        __syncthreads();
    }

    const int32_t n_kept_raw = s_scalar;
    __syncthreads();
    int32_t n_kept = n_kept_raw;
    if (n_kept <= 1) {
        if (tid == 0)
            out_ids[seq] = n_kept == 1 ? ids_a[0] : argmax_id;
        return;
    }

    // 4. Stable 4-bit LSD radix sort (8 passes, skipping uniform digits).
    uint32_t* src_keys = keys_a;
    int32_t* src_ids = ids_a;
    uint32_t* dst_keys = keys_b;
    int32_t* dst_ids = ids_b;

    for (int pass = 0; pass < 8; ++pass) {
        if (tid == 0) {
            int skip = 0;
            uint32_t acc = 0;
            for (int b = 0; b < 16; ++b) {
                const uint32_t c = s_all_hist[pass][b];
                if (c == uint32_t(n_kept))
                    skip = 1;
                s_bin_offset[b] = acc;
                acc += c;
            }
            s_scalar = skip;
        }
        __syncthreads();
        const int skip = s_scalar;
        __syncthreads();
        if (skip)
            continue;

        const int shift = pass * 4;
        for (int32_t tile = 0; tile < n_kept; tile += kBlockThreads) {
            if (tid < kNumWarps * 16)
                s_warp_hist[tid >> 4][tid & 15] = 0u;
            __syncthreads();

            const int32_t idx = tile + tid;
            const bool valid = idx < n_kept;
            const uint32_t key = valid ? src_keys[idx] : 0u;
            const int32_t id = valid ? src_ids[idx] : 0;
            const uint32_t digit = valid ? ((key >> shift) & 0xFu) : 16u;

            const unsigned match = __match_any_sync(0xFFFFFFFFu, digit);
            const int lane_rank = __popc(match & ((1u << lane) - 1u));
            if (valid && lane_rank == 0)
                s_warp_hist[warp][digit] = uint32_t(__popc(match));
            __syncthreads();

            if (tid < 16) {
                uint32_t sum = 0;
                for (int w = 0; w < kNumWarps; ++w) {
                    const uint32_t c = s_warp_hist[w][tid];
                    s_warp_hist[w][tid] = sum;
                    sum += c;
                }
                const uint32_t base = s_bin_offset[tid];
                s_tile_base[tid] = base;
                s_bin_offset[tid] = base + sum;
            }
            __syncthreads();

            if (valid) {
                const uint32_t dst = s_tile_base[digit] + s_warp_hist[warp][digit] + uint32_t(lane_rank);
                dst_keys[dst] = key;
                dst_ids[dst] = id;
            }
            __syncthreads();
        }

        uint32_t* tk = src_keys;
        src_keys = dst_keys;
        dst_keys = tk;
        int32_t* ti = src_ids;
        src_ids = dst_ids;
        dst_ids = ti;
    }

    // 5. Apply top_k truncation.
    if (p.top_k > 0 && p.top_k < n_kept)
        n_kept = p.top_k;

    // 6. Compute total unnormalized probability over top_k survivors.
    float local_sum = 0.0f;
    for (int32_t i = tid; i < n_kept; i += kBlockThreads)
        local_sum += expf((row[src_ids[i]] - max_logit) * inv_temp);
    float final_sum = block_sum(local_sum, s_reduce);

    // 7. Apply top_p (nucleus) cutoff, keeping at least 1 token.
    int32_t n_final = n_kept;
    if (p.top_p < 1.0f) {
        const float target_p = p.top_p * final_sum;
        float running = 0.0f;
        for (int32_t tile = 0; tile < n_kept; tile += kBlockThreads) {
            const int32_t idx = tile + tid;
            const float prob = idx < n_kept ? expf((row[src_ids[idx]] - max_logit) * inv_temp) : 0.0f;
            s_tile_p[tid] = prob;
            const float tile_sum = block_sum(prob, s_reduce);
            const bool last_tile = (tile + kBlockThreads >= n_kept);
            if (running + tile_sum >= target_p || last_tile) {
                if (tid == 0) {
                    float acc = running;
                    const int lim = int(min(int32_t(kBlockThreads), n_kept - tile));
                    int32_t cut = tile + lim;
                    for (int j = 0; j < lim; ++j) {
                        acc += s_tile_p[j];
                        if (acc >= target_p) {
                            cut = tile + j + 1;
                            break;
                        }
                    }
                    s_scalar = max(cut, 1);
                    s_scalar_f = acc;
                }
                __syncthreads();
                n_final = s_scalar;
                final_sum = s_scalar_f;
                break;
            }
            running += tile_sum;
            __syncthreads();
        }
    }

    // 8. Draw from the renormalized distribution using deterministic counter RNG.
    const float target_u = uniform_open_01(p.seed, p.step) * final_sum;
    float running = 0.0f;
    for (int32_t tile = 0; tile < n_final; tile += kBlockThreads) {
        const int32_t idx = tile + tid;
        const int32_t id = idx < n_final ? src_ids[idx] : argmax_id;
        const float prob = idx < n_final ? expf((row[id] - max_logit) * inv_temp) : 0.0f;
        s_tile_p[tid] = prob;
        s_tile_id[tid] = id;
        const float tile_sum = block_sum(prob, s_reduce);
        const bool last_tile = (tile + kBlockThreads >= n_final);
        if (running + tile_sum >= target_u || last_tile) {
            if (tid == 0) {
                float acc = running;
                const int lim = int(min(int32_t(kBlockThreads), n_final - tile));
                int32_t pick = s_tile_id[lim - 1];
                for (int j = 0; j < lim; ++j) {
                    acc += s_tile_p[j];
                    if (acc >= target_u) {
                        pick = s_tile_id[j];
                        break;
                    }
                }
                out_ids[seq] = pick;
            }
            return;
        }
        running += tile_sum;
        __syncthreads();
    }
}

} // namespace

size_t sample_workspace_bytes(int64_t n_seqs, int64_t n_vocab) {
    if (n_seqs <= 0 || n_vocab <= 0)
        return 0;
    return size_t(n_seqs) * 4 * per_seq_array_bytes(n_vocab);
}

void sample_tokens(const float* logits, int64_t n_seqs, int64_t n_vocab, const SamplingParams* params_dev,
                   int32_t* out_ids, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_tokens: n_vocab {} must be > 0", n_vocab);
    const size_t need = sample_workspace_bytes(n_seqs, n_vocab);
    if (workspace_bytes < need || (need > 0 && workspace == nullptr))
        fatal("sample_tokens: workspace {} bytes < required {}", workspace_bytes, need);

    const size_t arr_bytes = per_seq_array_bytes(n_vocab);
    k_sample_tokens<<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(logits, n_vocab, params_dev, out_ids,
                                                                    static_cast<uint8_t*>(workspace), arr_bytes);
    gpu::check_last_error("sample_tokens");
}

void sample_greedy(const float* logits, int64_t n_seqs, int64_t n_vocab, int32_t* out_ids, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_greedy: n_vocab {} must be > 0", n_vocab);

    k_sample_greedy<<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(logits, n_vocab, out_ids);
    gpu::check_last_error("sample_greedy");
}

} // namespace am::kernels
