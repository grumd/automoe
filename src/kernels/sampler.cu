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
// Tokens per chunk in the sampling walk: one block reduction per chunk, then per-tile refinement inside the
// chunk the draw lands in (see k_sample_tokens step 2).
constexpr int kDrawChunkTiles = 16;
// Radix sort of the (float key, token id) pairs: 8 bits a pass over the 64-bit key.
constexpr int kSortPasses = 8;
constexpr int kSortBins = 1 << 8;
static_assert(kBlockThreads >= kSortBins, "one thread per radix bin");
// Tokens each thread loads ahead of use in the vocabulary scans: the independent loads hide memory latency that
// a one-load-a-turn strided loop serializes.
constexpr int kScanBatch = 4;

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

// Truncation bins: the sorted path has to know the support in descending probability order, but only down to
// the top_k / top_p cut. A histogram over the log-probability offset (v - max) * inv_temp finds the bin holding
// that cut, so the sort only ever sees the tokens above it.
constexpr int kHistBins = 1024;
constexpr float kHistRange = 24.0f; // d = -24 is a relative probability of 4e-11
constexpr float kHistScale = float(kHistBins) / kHistRange;

// Bin of a log-probability offset d <= 0, clamped: bin 0 holds d == 0 and the last bin all of the tail.
__device__ __forceinline__ int hist_bin(float d) {
    const int b = int(-d * kHistScale);
    return b < 0 ? 0 : (b < kHistBins ? b : kHistBins - 1);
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

// Separates the draft proposal draw from the acceptance and residual draws, which share (seed, step).
constexpr uint64_t kDraftSeedSalt = 0x243f6a8885a308d3ULL;
constexpr uint64_t kResidualSeedSalt = 0x9e3779b97f4a7c15ULL;
// Longest draft run block verification handles (verify width W <= kMaxBlockDrafts + 1).
constexpr int kMaxBlockDrafts = 15;

// Draft proposals (sampled or point-mass) carry their candidates sparsely. The acceptance path needs a dense q
// only for the target's support, and it builds one in a per-row workspace array.
__device__ __forceinline__ void build_dense_q(const int32_t* __restrict__ ids, const float* __restrict__ q, int n_cand,
                                              float* __restrict__ dense, int64_t n_vocab) {
    for (int64_t i = int64_t(threadIdx.x); i < n_vocab; i += blockDim.x)
        dense[i] = 0.0f;
    __syncthreads();
    for (int c = int(threadIdx.x); c < n_cand; c += int(blockDim.x)) {
        const int32_t id = ids[c];
        if (id >= 0 && id < n_vocab)
            dense[id] = q[c];
    }
    __syncthreads();
}

__device__ __forceinline__ void write_one_hot_q(int32_t* __restrict__ ids, float* __restrict__ q, int n_cand,
                                                int32_t token) {
    for (int c = 0; c < n_cand; ++c) {
        ids[c] = c == 0 ? token : -1;
        q[c] = c == 0 ? 1.0f : 0.0f;
    }
}

// Sampling modes share the truncation and sort: plain decode, point-mass speculation, sparse-q speculation, and
// the draft head's proposal sample.
enum class SampleMode : int { kPlain, kSpec, kDraft };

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

template <SampleMode Mode>
__launch_bounds__(kBlockThreads, 1) __global__
    void k_sample_tokens(const float* __restrict__ logits, int64_t n_vocab, const SamplingParams* __restrict__ params,
                         int32_t* __restrict__ out_ids, float* __restrict__ out_p, uint8_t* __restrict__ workspace,
                         size_t arr_bytes, int64_t W, const int32_t* __restrict__ draft_ids,
                         int32_t* __restrict__ row_accepted, int32_t* __restrict__ cand_ids,
                         float* __restrict__ cand_q, int64_t n_cand, float* __restrict__ block_pc,
                         const float* __restrict__ block_scale) {
    __shared__ float s_reduce[kNumWarps];
    __shared__ int32_t s_ids_red[kNumWarps];
    __shared__ float s_tile_p[kBlockThreads];
    __shared__ int32_t s_tile_id[kBlockThreads];
    __shared__ uint32_t s_all_hist[kSortPasses][kSortBins];
    __shared__ uint32_t s_warp_hist[kNumWarps * kSortBins];
    __shared__ uint32_t s_bin_offset[kSortBins];
    __shared__ uint32_t s_tile_base[kSortBins];
    __shared__ uint32_t s_hist_cnt[kHistBins];
    __shared__ float s_hist_sum[kHistBins];
    __shared__ uint32_t s_key_thr;
    __shared__ int32_t s_scalar;
    __shared__ float s_scalar_f;
    __shared__ int32_t s_cand_in[kDraftCandidates];

    constexpr bool Spec = Mode == SampleMode::kSpec;
    const int tid = int(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int64_t r = int64_t(blockIdx.x);
    const int64_t seq = Spec ? (r / W) : r;
    const int64_t j = Spec ? (r % W) : 0;
    const float* row = logits + r * n_vocab;
    SamplingParams p = params[seq];
    if constexpr (Spec)
        p.step += uint64_t(j);
    const bool has_draft = Spec && (j < W - 1);
    const int32_t draft_id = has_draft ? draft_ids[seq * (W - 1) + j] : -1;
    const int64_t cand_base =
        Mode == SampleMode::kSpec ? (seq * (W - 1) + j) * n_cand : (Mode == SampleMode::kDraft ? r * n_cand : 0);

    // Block verification (arXiv 2403.10444, Algorithm 2) runs this kernel twice. The stats pass (block_pc set)
    // writes, per draft row, the target probability of each of its q candidates and draws nothing. The draw pass
    // (block_scale set) runs only on the row k_block_verify chose (scale >= 0): it skips the accept test and draws
    // from normalize(max(0, scale * P - Q)) on a draft row, or from P on the last row.
    const bool block_stats = Spec && block_pc != nullptr;
    const bool block_draw = Spec && block_scale != nullptr;
    float res_scale = 1.0f;
    if constexpr (Spec) {
        if (block_stats && !has_draft)
            return;
        if (block_draw) {
            res_scale = block_scale[r];
            if (res_scale < 0.0f)
                return;
        }
    }
    const auto write_stats_one_hot = [&](int32_t pick) {
        for (int c = 0; c < int(n_cand); ++c)
            block_pc[cand_base + c] = cand_ids[cand_base + c] == pick ? 1.0f : 0.0f;
    };

    // 1. Exact argmax (ties -> lower id).
    const MaxPair best = block_argmax(row, n_vocab, s_reduce, s_ids_red);
    if (p.temperature <= 0.0f || p.top_k == 1 || p.top_p <= 0.0f) {
        // A greedy draft's one-hot q is right for acceptance, but the draft policy needs the head's actual
        // confidence in the token it chose: the temperature-1 softmax probability of the argmax.
        float p_draw = 1.0f;
        if constexpr (Mode == SampleMode::kDraft) {
            if (out_p != nullptr && p.temperature <= 0.0f) {
                float local = 0.0f;
                for (int64_t i = tid; i < n_vocab; i += kBlockThreads) {
                    const float v = row[i];
                    if (!is_nan_bits(v))
                        local += expf(v - best.val);
                }
                const float sum = block_sum(local, s_reduce);
                p_draw = sum > 0.0f ? 1.0f / sum : 0.0f;
            }
        }
        if constexpr (Spec) {
            if (block_stats) {
                if (tid == 0)
                    write_stats_one_hot(best.id);
                return;
            }
        }
        if (tid == 0) {
            out_ids[r] = best.id;
            if constexpr (Spec)
                row_accepted[r] = (has_draft && best.id == draft_id) ? 1 : 0;
            else if constexpr (Mode == SampleMode::kDraft) {
                write_one_hot_q(cand_ids + cand_base, cand_q + cand_base, int(n_cand), best.id);
                if (out_p != nullptr)
                    out_p[r] = p_draw;
            }
        }
        return;
    }

    const float inv_temp = 1.0f / p.temperature;
    const float max_logit = best.val;
    const int32_t argmax_id = best.id;
    const bool use_min_p = p.min_p > 0.0f;
    const bool need_sort = Mode == SampleMode::kDraft || (p.top_k > 0 && p.top_k < n_vocab) || (p.top_p < 1.0f);

    // Two 64-bit (float key, token id) arrays of up to n_vocab entries, each two of the four workspace thirds.
    uint8_t* seq_ws = workspace + size_t(r) * (4 * arr_bytes);
    uint64_t* keys_a = reinterpret_cast<uint64_t*>(seq_ws);
    uint64_t* keys_b = reinterpret_cast<uint64_t*>(seq_ws + 2 * arr_bytes);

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
        const float support_sum = block_sum(local_sum, s_reduce);
        if constexpr (Spec) {
            if (block_stats) {
                if (tid == 0) {
                    for (int c = 0; c < int(n_cand); ++c) {
                        const int32_t id = cand_ids[cand_base + c];
                        float w = 0.0f;
                        if (id >= 0 && id < n_vocab && !is_nan_bits(row[id])) {
                            w = expf((row[id] - max_logit) * inv_temp);
                            if (use_min_p && id != argmax_id && w < p.min_p)
                                w = 0.0f;
                        }
                        block_pc[cand_base + c] = w / support_sum;
                    }
                }
                return;
            }
        }
        float sample_sum = support_sum;
        bool subtract_q = false;
        int32_t exclude_id = -1;
        uint64_t draw_seed = p.seed;
        [[maybe_unused]] float* q_dense = reinterpret_cast<float*>(keys_b);
        if constexpr (Spec) {
            if (has_draft) {
                float p_draft = 0.0f;
                if (draft_id >= 0 && draft_id < n_vocab) {
                    const float vd = row[draft_id];
                    if (!is_nan_bits(vd)) {
                        const float pr = expf((vd - max_logit) * inv_temp);
                        if (!use_min_p || draft_id == argmax_id || pr >= p.min_p)
                            p_draft = pr;
                    }
                }
                // A one-hot q (greedy MTP and n-gram) takes the point-mass residual below.
                bool point_q = true;
                float q_draft = 1.0f;
                point_q = cand_ids[cand_base] == draft_id && cand_q[cand_base] == 1.0f &&
                          (n_cand == 1 || cand_ids[cand_base + 1] < 0);
                if (!point_q) {
                    q_draft = 0.0f;
                    for (int c = 0; c < int(n_cand); ++c)
                        if (cand_ids[cand_base + c] == draft_id)
                            q_draft = cand_q[cand_base + c];
                }
                if (!block_draw && uniform_open_01(p.seed, p.step) * q_draft * support_sum < p_draft) {
                    if (tid == 0) {
                        row_accepted[r] = 1;
                        out_ids[r] = draft_id;
                    }
                    return;
                }
                if (tid == 0)
                    row_accepted[r] = 0;
                if (!point_q) {
                    build_dense_q(cand_ids + cand_base, cand_q + cand_base, int(n_cand), q_dense, n_vocab);
                    float local_res = 0.0f;
                    for (int64_t i = tid; i < n_vocab; i += kBlockThreads) {
                        const float v = row[i];
                        if (is_nan_bits(v))
                            continue;
                        const float w = expf((v - max_logit) * inv_temp);
                        if (use_min_p && int32_t(i) != argmax_id && w < p.min_p)
                            continue;
                        local_res += fmaxf(res_scale * w - q_dense[i] * support_sum, 0.0f);
                    }
                    const float res_sum = block_sum(local_res, s_reduce);
                    // A zero residual means q >= p over the support, where a rejection cannot occur.
                    subtract_q = res_sum > 0.0f;
                    sample_sum = subtract_q ? res_sum : support_sum;
                } else {
                    const float res_sum = support_sum - p_draft;
                    if (res_sum <= 0.0f) {
                        if (tid == 0)
                            out_ids[r] = draft_id;
                        return;
                    }
                    exclude_id = draft_id;
                    sample_sum = res_sum;
                }
                draw_seed = p.seed ^ kResidualSeedSalt;
            } else if (tid == 0) {
                row_accepted[r] = 0;
            }
        }
        // Walk the support in index order and find the tile the draw lands in. A per-tile block reduction costs
        // a barrier pair for 256 tokens, so sum whole chunks of tiles first and only walk into the chunk that
        // crosses the target (plus the last one, whose fallback keeps a target beyond the sum well defined).
        const float target = uniform_open_01(draw_seed, p.step) * sample_sum;
        const auto weight_at = [&](int64_t idx) {
            const float v = row[idx];
            if (is_nan_bits(v))
                return 0.0f;
            const float w = expf((v - max_logit) * inv_temp);
            if (use_min_p && int32_t(idx) != argmax_id && w < p.min_p)
                return 0.0f;
            return subtract_q ? fmaxf(res_scale * w - q_dense[idx] * support_sum, 0.0f)
                              : (int32_t(idx) != exclude_id ? w : 0.0f);
        };

        constexpr int64_t kChunk = int64_t(kBlockThreads) * kDrawChunkTiles;
        float running = 0.0f;
        for (int64_t chunk = 0; chunk < n_vocab; chunk += kChunk) {
            const int64_t chunk_end = min(chunk + kChunk, n_vocab);
            float local = 0.0f;
            for (int64_t i = chunk + tid; i < chunk_end; i += kBlockThreads)
                local += weight_at(i);
            const float chunk_sum = block_sum(local, s_reduce);
            if (running + chunk_sum < target && chunk_end < n_vocab) {
                running += chunk_sum;
                continue;
            }
            for (int64_t tile = chunk; tile < chunk_end; tile += kBlockThreads) {
                const int64_t idx = tile + tid;
                const float prob = idx < chunk_end ? weight_at(idx) : 0.0f;
                s_tile_p[tid] = prob;
                const float tile_sum = block_sum(prob, s_reduce);
                const bool last_tile = (tile + kBlockThreads >= chunk_end);
                if (running + tile_sum >= target || last_tile) {
                    if (tid == 0) {
                        float acc = running;
                        int32_t pick = argmax_id;
                        const int lim = int(min(int64_t(kBlockThreads), chunk_end - tile));
                        for (int j = 0; j < lim; ++j) {
                            if (s_tile_p[j] > 0.0f) {
                                acc += s_tile_p[j];
                                pick = int32_t(tile + j);
                                if (acc >= target)
                                    break;
                            }
                        }
                        out_ids[r] = pick;
                    }
                    return;
                }
                running += tile_sum;
                __syncthreads();
            }
        }
    }

    // 3. Sorted path (top_k and/or top_p, or a draft head's candidates): the cut needs the support in descending
    // probability order, but nothing below it. A log-probability histogram locates the bin holding the cut, so
    // the sort sees only the tokens at or above it instead of the whole vocabulary.
    const bool want_sum_hist = p.top_p < 1.0f;
    // Longest prefix the sort can need: the top_k cut, and for a draft head its candidate count.
    int32_t prefix = p.top_k > 0 && p.top_k < n_vocab ? p.top_k : 0;
    if constexpr (Mode == SampleMode::kDraft)
        prefix = prefix == 0 ? int32_t(n_cand) : min(prefix, int32_t(n_cand));

    for (int i = tid; i < kHistBins; i += kBlockThreads) {
        s_hist_cnt[i] = 0u;
        s_hist_sum[i] = 0.0f;
    }
    for (int i = tid; i < kSortPasses * kSortBins; i += kBlockThreads)
        (&s_all_hist[0][0])[i] = 0u;
    if (tid == 0)
        s_scalar = 0;
    __syncthreads();

    float local_total = 0.0f;
    for (int64_t base = 0; base < n_vocab; base += int64_t(kBlockThreads) * kScanBatch) {
        // Independent loads first: a strided loop with one load a turn stalls the whole block on memory latency.
        float v[kScanBatch];
#pragma unroll
        for (int u = 0; u < kScanBatch; ++u) {
            const int64_t i = base + int64_t(u) * kBlockThreads + tid;
            v[u] = i < n_vocab ? row[i] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < kScanBatch; ++u) {
            const int64_t i = base + int64_t(u) * kBlockThreads + tid;
            if (i >= n_vocab || is_nan_bits(v[u]))
                continue;
            const float d = (v[u] - max_logit) * inv_temp;
            const float prob = expf(d);
            if (use_min_p && int32_t(i) != argmax_id && prob < p.min_p)
                continue;
            local_total += prob;
            const int b = hist_bin(d);
            atomicAdd(&s_hist_cnt[b], 1u);
            if (want_sum_hist)
                atomicAdd(&s_hist_sum[b], prob);
        }
    }
    const float total_sum = block_sum(local_total, s_reduce);
    if (tid == 0) {
        int32_t n_total = 0;
        for (int b = 0; b < kHistBins; ++b)
            n_total += int32_t(s_hist_cnt[b]);
        // Deepest bin the top_k count and the top_p mass can reach; every token above it is certainly kept.
        // A filter that does not cut leaves its bin at the last one, so only active filters raise the cut.
        int cut = -1;
        if (prefix > 0) {
            int32_t c = 0;
            for (int b = 0; b < kHistBins; ++b) {
                c += int32_t(s_hist_cnt[b]);
                if (c >= prefix) {
                    cut = b;
                    break;
                }
            }
        }
        if (want_sum_hist) {
            const float mass = p.top_p * total_sum;
            float s = 0.0f;
            for (int b = 0; b < kHistBins; ++b) {
                s += s_hist_sum[b];
                if (s >= mass) {
                    cut = max(cut, b);
                    break;
                }
            }
        }
        if (cut < 0)
            cut = kHistBins - 1; // neither filter cuts: keep the whole support
        s_scalar = n_total;
        // One bin of slack below the cut (over-keeping is harmless: the walk still stops at the cut).
        s_key_thr = cut >= kHistBins - 1
                        ? 0xFFFFFFFFu
                        : float_to_desc_key(max_logit - float(cut + 2) * (1.0f / kHistScale) * p.temperature);
    }
    __syncthreads();
    const int32_t n_total = s_scalar;
    __syncthreads(); // s_scalar becomes the compaction counter below
    if (n_total <= 1) {
        if constexpr (Spec) {
            if (block_stats) {
                if (tid == 0)
                    write_stats_one_hot(argmax_id);
                return;
            }
        }
        if (tid == 0) {
            const int32_t pick = argmax_id; // a single-token support is always the argmax
            out_ids[r] = pick;
            if constexpr (Spec)
                row_accepted[r] = (has_draft && pick == draft_id) ? 1 : 0;
            else if constexpr (Mode == SampleMode::kDraft) {
                write_one_hot_q(cand_ids + cand_base, cand_q + cand_base, int(n_cand), pick);
                if (out_p != nullptr)
                    out_p[r] = 1.0f;
            }
        }
        return;
    }

    // 4. Compact the tokens at or above the cut and build the radix sort's digit histograms. Warps append with a
    //    single aggregated atomic each (no barriers), so the array is unordered; the sort key carries the token id
    //    below the float key, which makes the order total and takes ties to the lower id.
    if (tid == 0)
        s_scalar = 0;
    __syncthreads();

    for (int64_t base = 0; base < n_vocab; base += int64_t(kBlockThreads) * kScanBatch) {
        // Load the batch before any data-dependent branch: fusing the two keeps the loads from overlapping.
        float v[kScanBatch];
#pragma unroll
        for (int u = 0; u < kScanBatch; ++u) {
            const int64_t idx = base + int64_t(u) * kBlockThreads + tid;
            v[u] = idx < n_vocab ? row[idx] : 0.0f;
        }
        uint64_t key[kScanBatch];
        bool keep[kScanBatch];
#pragma unroll
        for (int u = 0; u < kScanBatch; ++u) {
            const int64_t idx = base + int64_t(u) * kBlockThreads + tid;
            keep[u] = false;
            key[u] = 0;
            if (idx < n_vocab && !is_nan_bits(v[u])) {
                const uint32_t k = float_to_desc_key(v[u]);
                // min_p is re-tested only for the few survivors of the threshold: it is a lower bound on the
                // support, so tokens it drops are never at or above the cut.
                if (k <= s_key_thr &&
                    (!use_min_p || int32_t(idx) == argmax_id || expf((v[u] - max_logit) * inv_temp) >= p.min_p)) {
                    keep[u] = true;
                    key[u] = (uint64_t(k) << 32) | uint32_t(idx);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kScanBatch; ++u) {
            const unsigned keep_mask = __ballot_sync(0xFFFFFFFFu, keep[u]);
            const int n_keep = __popc(keep_mask);
            int base_off = 0;
            if (lane == 0 && n_keep > 0)
                base_off = atomicAdd(&s_scalar, n_keep);
            base_off = __shfl_sync(0xFFFFFFFFu, base_off, 0);
            if (keep[u]) {
                const int dst = base_off + __popc(keep_mask & ((1u << lane) - 1u));
                keys_a[dst] = key[u];
#pragma unroll
                for (int pass = 0; pass < kSortPasses; ++pass)
                    atomicAdd(&s_all_hist[pass][uint32_t((key[u] >> (pass * 8)) & 0xFFu)], 1u);
            }
        }
    }

    __syncthreads(); // the compacted count and the appended keys must be visible to every thread
    const int32_t n_sort = s_scalar;
    __syncthreads(); // s_scalar is reused by the sort passes
    if (n_sort <= 1) {
        if constexpr (Spec) {
            if (block_stats) {
                if (tid == 0)
                    write_stats_one_hot(n_sort == 1 ? int32_t(uint32_t(keys_a[0])) : argmax_id);
                return;
            }
        }
        if (tid == 0) {
            const int32_t pick = n_sort == 1 ? int32_t(uint32_t(keys_a[0])) : argmax_id;
            out_ids[r] = pick;
            if constexpr (Spec)
                row_accepted[r] = (has_draft && pick == draft_id) ? 1 : 0;
            else if constexpr (Mode == SampleMode::kDraft) {
                write_one_hot_q(cand_ids + cand_base, cand_q + cand_base, int(n_cand), pick);
                if (out_p != nullptr)
                    out_p[r] = 1.0f;
            }
        }
        return;
    }
    // The cut is inside the compacted set; top_k caps the prefix, and a draft head's candidate prefix can stop
    // short of top_k because q is normalized over the candidates it actually keeps.
    const bool cut_by_top_k = p.top_k > 0 && p.top_k < n_total;
    const int32_t n_kept = cut_by_top_k ? min(p.top_k, n_sort) : n_total;
    const int32_t n_lim = min(n_kept, n_sort); // tokens present in the sorted array

    // 5. LSD radix sort on the 64-bit key, 8 bits a pass, skipping uniform digits.
    uint64_t* src_keys = keys_a;
    uint64_t* dst_keys = keys_b;

    for (int pass = 0; pass < kSortPasses; ++pass) {
        if (tid == 0) {
            int skip = 0;
            uint32_t acc = 0;
            for (int b = 0; b < kSortBins; ++b) {
                const uint32_t c = s_all_hist[pass][b];
                if (c == uint32_t(n_sort))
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

        const int shift = pass * 8;
        for (int32_t tile = 0; tile < n_sort; tile += kBlockThreads) {
            for (int i = tid; i < kNumWarps * kSortBins; i += kBlockThreads)
                s_warp_hist[i] = 0u;
            __syncthreads();

            const int32_t idx = tile + tid;
            const bool valid = idx < n_sort;
            const uint64_t key = valid ? src_keys[idx] : 0u;
            const uint32_t digit = valid ? uint32_t((key >> shift) & 0xFFu) : kSortBins;

            const unsigned match = __match_any_sync(0xFFFFFFFFu, digit);
            const int lane_rank = __popc(match & ((1u << lane) - 1u));
            if (valid && lane_rank == 0)
                s_warp_hist[warp * kSortBins + digit] = uint32_t(__popc(match));
            __syncthreads();

            if (tid < kSortBins) {
                uint32_t sum = 0;
                for (int w = 0; w < kNumWarps; ++w) {
                    const uint32_t c = s_warp_hist[w * kSortBins + tid];
                    s_warp_hist[w * kSortBins + tid] = sum;
                    sum += c;
                }
                const uint32_t base = s_bin_offset[tid];
                s_tile_base[tid] = base;
                s_bin_offset[tid] = base + sum;
            }
            __syncthreads();

            if (valid) {
                const uint32_t dst = s_tile_base[digit] + s_warp_hist[warp * kSortBins + digit] + uint32_t(lane_rank);
                dst_keys[dst] = key;
            }
            __syncthreads();
        }

        uint64_t* tk = src_keys;
        src_keys = dst_keys;
        dst_keys = tk;
    }
    const auto token_of = [](uint64_t key) { return int32_t(uint32_t(key)); };

    // 6. Compute total unnormalized probability over the top_k survivors. Without a top_k cut that is the whole
    //    support, which pass 3 already summed.
    float final_sum = total_sum;
    if (cut_by_top_k) {
        float local_sum = 0.0f;
        for (int32_t i = tid; i < n_kept; i += kBlockThreads)
            local_sum += expf((row[token_of(src_keys[i])] - max_logit) * inv_temp);
        final_sum = block_sum(local_sum, s_reduce);
    }

    // 7. Apply top_p (nucleus) cutoff, keeping at least 1 token.
    int32_t n_final = n_kept;
    if (p.top_p < 1.0f) {
        const float target_p = p.top_p * final_sum;
        float running = 0.0f;
        for (int32_t tile = 0; tile < n_lim; tile += kBlockThreads) {
            const int32_t idx = tile + tid;
            const float prob = idx < n_lim ? expf((row[token_of(src_keys[idx])] - max_logit) * inv_temp) : 0.0f;
            s_tile_p[tid] = prob;
            const float tile_sum = block_sum(prob, s_reduce);
            const bool last_tile = (tile + kBlockThreads >= n_lim);
            if (running + tile_sum >= target_p || last_tile) {
                if (tid == 0) {
                    float acc = running;
                    const int lim = int(min(int32_t(kBlockThreads), n_lim - tile));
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

    if constexpr (Spec) {
        if (block_stats) {
            // Which q candidates survive the truncation, then their normalized target probability.
            for (int c = tid; c < int(n_cand); c += kBlockThreads)
                s_cand_in[c] = 0;
            __syncthreads();
            for (int32_t i = tid; i < n_final; i += kBlockThreads) {
                const int32_t id = token_of(src_keys[i]);
                for (int c = 0; c < int(n_cand); ++c)
                    if (cand_ids[cand_base + c] == id)
                        s_cand_in[c] = 1;
            }
            __syncthreads();
            if (tid == 0) {
                for (int c = 0; c < int(n_cand); ++c) {
                    const int32_t id = cand_ids[cand_base + c];
                    block_pc[cand_base + c] = s_cand_in[c] ? expf((row[id] - max_logit) * inv_temp) / final_sum : 0.0f;
                }
            }
            return;
        }
    }

    if constexpr (Mode == SampleMode::kDraft) {
        const int32_t n_out = min(n_final, int32_t(n_cand));
        float local_q = 0.0f;
        for (int32_t i = tid; i < n_out; i += kBlockThreads)
            local_q += expf((row[token_of(src_keys[i])] - max_logit) * inv_temp);
        const float q_sum = block_sum(local_q, s_reduce);
        if (tid == 0) {
            const float target = uniform_open_01(p.seed ^ kDraftSeedSalt, p.step) * q_sum;
            float acc = 0.0f;
            int32_t pick = token_of(src_keys[0]);
            bool chosen = false;
            for (int32_t i = 0; i < n_out; ++i) {
                const float w = expf((row[token_of(src_keys[i])] - max_logit) * inv_temp);
                cand_ids[cand_base + i] = token_of(src_keys[i]);
                cand_q[cand_base + i] = w / q_sum;
                if (!chosen) {
                    acc += w;
                    if (acc >= target) {
                        pick = token_of(src_keys[i]);
                        chosen = true;
                    }
                }
            }
            for (int32_t i = n_out; i < n_cand; ++i) {
                cand_ids[cand_base + i] = -1;
                cand_q[cand_base + i] = 0.0f;
            }
            if (out_p != nullptr) {
                float pick_q = 0.0f;
                for (int32_t i = 0; i < n_out; ++i)
                    if (cand_ids[cand_base + i] == pick)
                        pick_q = cand_q[cand_base + i];
                out_p[r] = pick_q;
            }
            out_ids[r] = pick;
        }
        return;
    }

    // 8. Draw from the renormalized distribution using deterministic counter RNG.
    int32_t exclude_id = -1;
    uint64_t draw_seed = p.seed;
    const float support_sum = final_sum;
    float sample_sum = final_sum;
    bool subtract_q = false;
    [[maybe_unused]] float* q_dense = reinterpret_cast<float*>(dst_keys);
    if constexpr (Spec) {
        if (has_draft) {
            float local_pd = 0.0f;
            for (int32_t i = tid; i < n_final; i += kBlockThreads) {
                if (token_of(src_keys[i]) == draft_id)
                    local_pd = expf((row[draft_id] - max_logit) * inv_temp);
            }
            const float p_draft = block_sum(local_pd, s_reduce);
            bool point_q = true;
            float q_draft = 1.0f;
            point_q = cand_ids[cand_base] == draft_id && cand_q[cand_base] == 1.0f &&
                      (n_cand == 1 || cand_ids[cand_base + 1] < 0);
            if (!point_q) {
                q_draft = 0.0f;
                for (int c = 0; c < int(n_cand); ++c)
                    if (cand_ids[cand_base + c] == draft_id)
                        q_draft = cand_q[cand_base + c];
            }
            if (!block_draw && uniform_open_01(p.seed, p.step) * q_draft * support_sum < p_draft) {
                if (tid == 0) {
                    row_accepted[r] = 1;
                    out_ids[r] = draft_id;
                }
                return;
            }
            if (tid == 0)
                row_accepted[r] = 0;
            if (!point_q) {
                build_dense_q(cand_ids + cand_base, cand_q + cand_base, int(n_cand), q_dense, n_vocab);
                float local_res = 0.0f;
                for (int32_t i = tid; i < n_final; i += kBlockThreads) {
                    const int32_t id = token_of(src_keys[i]);
                    const float w = expf((row[id] - max_logit) * inv_temp);
                    local_res += fmaxf(res_scale * w - q_dense[id] * support_sum, 0.0f);
                }
                const float res_sum = block_sum(local_res, s_reduce);
                // A zero residual means q >= p over the support, where a rejection cannot occur.
                subtract_q = res_sum > 0.0f;
                sample_sum = subtract_q ? res_sum : support_sum;
            } else {
                const float res_sum = support_sum - p_draft;
                if (res_sum <= 0.0f) {
                    if (tid == 0)
                        out_ids[r] = draft_id;
                    return;
                }
                exclude_id = draft_id;
                sample_sum = res_sum;
            }
            draw_seed = p.seed ^ kResidualSeedSalt;
        } else if (tid == 0) {
            row_accepted[r] = 0;
        }
    }

    const float target_u = uniform_open_01(draw_seed, p.step) * sample_sum;
    float running = 0.0f;
    for (int32_t tile = 0; tile < n_final; tile += kBlockThreads) {
        const int32_t idx = tile + tid;
        const int32_t id = idx < n_final ? token_of(src_keys[idx]) : argmax_id;
        float prob = 0.0f;
        if (idx < n_final) {
            const float w = expf((row[id] - max_logit) * inv_temp);
            prob = subtract_q ? fmaxf(res_scale * w - q_dense[id] * support_sum, 0.0f) : (id != exclude_id ? w : 0.0f);
        }
        s_tile_p[tid] = prob;
        s_tile_id[tid] = id;
        const float tile_sum = block_sum(prob, s_reduce);
        const bool last_tile = (tile + kBlockThreads >= n_final);
        if (running + tile_sum >= target_u || last_tile) {
            if (tid == 0) {
                float acc = running;
                const int lim = int(min(int32_t(kBlockThreads), n_final - tile));
                int32_t pick = s_tile_id[lim - 1];
                for (int k = 0; k < lim; ++k) {
                    if (s_tile_p[k] > 0.0f) {
                        acc += s_tile_p[k];
                        pick = s_tile_id[k];
                        if (acc >= target_u)
                            break;
                    }
                }
                out_ids[r] = pick;
            }
            return;
        }
        running += tile_sum;
        __syncthreads();
    }
}

__global__ void k_spec_finalize(int64_t n_seqs, int64_t W, const int32_t* __restrict__ draft_ids,
                                const int32_t* __restrict__ row_accepted, const int32_t* __restrict__ row_bonus,
                                int32_t* __restrict__ out_tokens, int32_t* __restrict__ out_n_accepted) {
    const int64_t seq = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (seq >= n_seqs)
        return;
    int64_t acc = 0;
    while (acc < W - 1 && row_accepted[seq * W + acc] != 0) {
        out_tokens[seq * W + acc] = draft_ids[seq * (W - 1) + acc];
        ++acc;
    }
    out_tokens[seq * W + acc] = row_bonus[seq * W + acc];
    out_n_accepted[seq] = int32_t(acc + 1);
}

// Block verification (arXiv 2403.10444, Algorithm 2; SGLang's speculative_sampling_classic_kernel with
// BLOCK_VERIFICATION). With g = W - 1 drafts d_i, their proposal q_i and the target P_i of row i:
//   r_0 = 1, r_i = min(1, r_{i-1} P_{i-1}(d_{i-1}) / q_{i-1}(d_{i-1}))
//   h_i = m_i / (m_i + 1 - r_i), m_i = sum_x max(0, r_i P_i(x) - q_i(x)) for i < g; h_g = r_g
// and the longest prefix i with coin_i < h_i is accepted (tau = 0 if none). Row tau then draws from
// normalize(max(0, r_tau P_tau - q_tau)), or from P_g when every draft is accepted. q is sparse (the candidate
// rows), so m_i = r_i - sum_c min(r_i P_i(c), q_i(c)). Writes the accepted drafts, L = tau + 1, and the draw scale
// of each row (r_tau on row tau, -1 elsewhere). coin_i is the token-wise accept coin of draft i - 1.
__global__ void k_block_verify(int64_t n_seqs, int64_t W, const SamplingParams* __restrict__ params,
                               const int32_t* __restrict__ draft_ids, const int32_t* __restrict__ cand_ids,
                               const float* __restrict__ cand_q, int64_t n_cand, const float* __restrict__ block_pc,
                               float* __restrict__ block_scale, int32_t* __restrict__ out_tokens,
                               int32_t* __restrict__ out_n_accepted) {
    const int64_t seq = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (seq >= n_seqs)
        return;
    const SamplingParams p = params[seq];
    const int64_t g = W - 1;
    float prefix[kMaxBlockDrafts + 1];
    prefix[0] = 1.0f;
    for (int64_t i = 1; i <= g; ++i) {
        const int64_t base = (seq * g + (i - 1)) * n_cand;
        const int32_t d = draft_ids[seq * g + (i - 1)];
        float pd = 0.0f, qd = 0.0f;
        for (int64_t c = 0; c < n_cand; ++c) {
            if (cand_ids[base + c] == d) {
                pd = block_pc[base + c];
                qd = cand_q[base + c];
                break;
            }
        }
        prefix[i] = (qd > 0.0f && qd <= 1.0f) ? fminf(prefix[i - 1] * pd / qd, 1.0f) : 0.0f;
    }
    int64_t tau = 0;
    for (int64_t i = g; i >= 1; --i) {
        const float ri = prefix[i];
        const float coin = uniform_open_01(p.seed, p.step + uint64_t(i - 1));
        if (!(coin < ri)) // h_i <= r_i
            continue;
        float h = ri;
        if (i < g && ri > 0.0f && ri < 1.0f) {
            const int64_t base = (seq * g + i) * n_cand;
            float overlap = 0.0f;
            for (int64_t c = 0; c < n_cand; ++c)
                if (cand_ids[base + c] >= 0)
                    overlap += fminf(ri * block_pc[base + c], cand_q[base + c]);
            const float mass = fmaxf(ri - overlap, 0.0f);
            h = mass / (mass + 1.0f - ri);
        }
        if (coin < h) {
            tau = i;
            break;
        }
    }
    for (int64_t k = 0; k < tau; ++k)
        out_tokens[seq * W + k] = draft_ids[seq * g + k];
    for (int64_t k = 0; k < W; ++k)
        block_scale[seq * W + k] = k == tau ? (tau < g ? prefix[tau] : 1.0f) : -1.0f;
    out_n_accepted[seq] = int32_t(tau + 1);
}

} // namespace

size_t sample_workspace_bytes(int64_t n_seqs, int64_t n_vocab) {
    if (n_seqs <= 0 || n_vocab <= 0)
        return 0;
    return size_t(n_seqs) * 4 * per_seq_array_bytes(n_vocab);
}

size_t draft_sample_workspace_bytes(int64_t n_seqs, int64_t n_vocab) {
    return sample_workspace_bytes(n_seqs, n_vocab);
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
    k_sample_tokens<SampleMode::kPlain><<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(
        logits, n_vocab, params_dev, out_ids, nullptr, static_cast<uint8_t*>(workspace), arr_bytes, 1, nullptr, nullptr,
        nullptr, nullptr, 0, nullptr, nullptr);
    gpu::check_last_error("sample_tokens");
}

void sample_draft(const float* logits, int64_t n_seqs, int64_t n_vocab, const SamplingParams* params_dev,
                  int32_t* out_ids, float* out_p, int32_t* cand_ids, float* cand_q, int n_cand, void* workspace,
                  size_t workspace_bytes, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_draft: n_vocab {} must be > 0", n_vocab);
    if (n_cand < 1 || n_cand > kDraftCandidates)
        fatal("sample_draft: n_cand {} outside [1, {}]", n_cand, kDraftCandidates);
    if (cand_ids == nullptr || cand_q == nullptr)
        fatal("sample_draft: candidate outputs must be non-null");
    const size_t need = draft_sample_workspace_bytes(n_seqs, n_vocab);
    if (workspace_bytes < need || (need > 0 && workspace == nullptr))
        fatal("sample_draft: workspace {} bytes < required {}", workspace_bytes, need);

    const size_t arr_bytes = per_seq_array_bytes(n_vocab);
    k_sample_tokens<SampleMode::kDraft><<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(
        logits, n_vocab, params_dev, out_ids, out_p, static_cast<uint8_t*>(workspace), arr_bytes, 1, nullptr, nullptr,
        cand_ids, cand_q, n_cand, nullptr, nullptr);
    gpu::check_last_error("sample_draft");
}

void sample_greedy(const float* logits, int64_t n_seqs, int64_t n_vocab, int32_t* out_ids, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_greedy: n_vocab {} must be > 0", n_vocab);

    k_sample_greedy<<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(logits, n_vocab, out_ids);
    gpu::check_last_error("sample_greedy");
}

size_t speculative_accept_workspace_bytes(int64_t n_seqs, int64_t W, int64_t n_vocab) {
    if (n_seqs <= 0 || W <= 0 || n_vocab <= 0)
        return 0;
    const int64_t rows = n_seqs * W;
    const size_t meta = align_up(size_t(rows) * sizeof(int32_t), kWsAlign);
    // Block verification: the per-candidate target probabilities and the per-row draw scale.
    const size_t pc = align_up(size_t(rows) * size_t(kDraftCandidates) * sizeof(float), kWsAlign);
    const size_t scale = align_up(size_t(rows) * sizeof(float), kWsAlign);
    return sample_workspace_bytes(rows, n_vocab) + 2 * meta + pc + scale;
}

void speculative_accept(const float* logits, int64_t n_seqs, int64_t W, int64_t n_vocab,
                        const SamplingParams* params_dev, const int32_t* draft_ids_dev, int32_t* cand_ids_dev,
                        float* cand_q_dev, int64_t n_cand, int32_t* out_tokens_dev, int32_t* out_n_accepted_dev,
                        void* workspace, size_t workspace_bytes, cudaStream_t stream, bool block_verify) {
    if (n_seqs <= 0)
        return;
    if (W <= 0 || n_vocab <= 0)
        fatal("speculative_accept: invalid W={} n_vocab={}", W, n_vocab);
    if (block_verify && W - 1 > kMaxBlockDrafts)
        fatal("speculative_accept: block verification takes at most {} drafts, got {}", kMaxBlockDrafts, W - 1);
    if (cand_ids_dev == nullptr || cand_q_dev == nullptr)
        fatal("speculative_accept: candidate ids and probabilities are required");
    if (n_cand < 1 || n_cand > kDraftCandidates)
        fatal("speculative_accept: n_cand {} outside [1, {}]", n_cand, kDraftCandidates);
    const size_t need = speculative_accept_workspace_bytes(n_seqs, W, n_vocab);
    if (workspace_bytes < need || (need > 0 && workspace == nullptr))
        fatal("speculative_accept: workspace {} bytes < required {}", workspace_bytes, need);

    const int64_t rows = n_seqs * W;
    const size_t sample_ws = sample_workspace_bytes(rows, n_vocab);
    const size_t meta = align_up(size_t(rows) * sizeof(int32_t), kWsAlign);
    auto* ws_bytes = static_cast<uint8_t*>(workspace);
    auto* row_accepted = reinterpret_cast<int32_t*>(ws_bytes + sample_ws);
    auto* row_bonus = reinterpret_cast<int32_t*>(ws_bytes + sample_ws + meta);

    const size_t arr_bytes = per_seq_array_bytes(n_vocab);
    if (block_verify && W > 1) {
        auto* block_pc = reinterpret_cast<float*>(ws_bytes + sample_ws + 2 * meta);
        auto* block_scale = reinterpret_cast<float*>(
            ws_bytes + sample_ws + 2 * meta + align_up(size_t(rows) * size_t(kDraftCandidates) * sizeof(float), kWsAlign));
        k_sample_tokens<SampleMode::kSpec><<<unsigned(rows), kBlockThreads, 0, stream>>>(
            logits, n_vocab, params_dev, row_bonus, nullptr, ws_bytes, arr_bytes, W, draft_ids_dev, row_accepted,
            cand_ids_dev, cand_q_dev, n_cand, block_pc, nullptr);
        gpu::check_last_error("speculative_accept(block stats)");
        const unsigned bt = unsigned(n_seqs < 32 ? 32 : (n_seqs < 256 ? n_seqs : 256));
        k_block_verify<<<unsigned((n_seqs + bt - 1) / bt), bt, 0, stream>>>(n_seqs, W, params_dev, draft_ids_dev,
                                                                           cand_ids_dev, cand_q_dev, n_cand, block_pc,
                                                                           block_scale, out_tokens_dev,
                                                                           out_n_accepted_dev);
        gpu::check_last_error("speculative_accept(block verify)");
        // The chosen row of each sequence draws straight into its out_tokens slot (row index seq * W + tau).
        k_sample_tokens<SampleMode::kSpec><<<unsigned(rows), kBlockThreads, 0, stream>>>(
            logits, n_vocab, params_dev, out_tokens_dev, nullptr, ws_bytes, arr_bytes, W, draft_ids_dev, row_accepted,
            cand_ids_dev, cand_q_dev, n_cand, nullptr, block_scale);
        gpu::check_last_error("speculative_accept(block draw)");
        return;
    }
    k_sample_tokens<SampleMode::kSpec>
        <<<unsigned(rows), kBlockThreads, 0, stream>>>(logits, n_vocab, params_dev, row_bonus, nullptr, ws_bytes,
                                                       arr_bytes, W, draft_ids_dev, row_accepted, cand_ids_dev,
                                                       cand_q_dev, n_cand, nullptr, nullptr);
    gpu::check_last_error("speculative_accept(sample)");

    const unsigned threads = unsigned(n_seqs < 32 ? 32 : (n_seqs < 256 ? n_seqs : 256));
    const unsigned blocks = unsigned((n_seqs + threads - 1) / threads);
    k_spec_finalize<<<blocks, threads, 0, stream>>>(n_seqs, W, draft_ids_dev, row_accepted, row_bonus, out_tokens_dev,
                                                    out_n_accepted_dev);
    gpu::check_last_error("speculative_accept(finalize)");
}

} // namespace am::kernels
