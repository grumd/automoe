// kernels::expert_cache_classify and kernels::expert_cache_fetch.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/expert_cache.h"

#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kWarp = 32;
constexpr int kClassifyThreads = 1024;
constexpr int kClassifyWarps = kClassifyThreads / kWarp;
constexpr unsigned kFullMask = 0xffffffffu;
static_assert(kClassifyWarps == kWarp, "block_argmin reduces one value per warp in one warp");

// Lexicographic min of (usage, slot) over the block; the result is valid in thread 0.
__device__ void block_argmin(uint64_t& u, int& s, uint64_t* warp_u, int* warp_s) {
    const int lane = int(threadIdx.x) % kWarp;
    const int warp = int(threadIdx.x) / kWarp;
    for (int off = kWarp / 2; off > 0; off /= 2) {
        const uint64_t ou = __shfl_down_sync(kFullMask, u, off);
        const int os = __shfl_down_sync(kFullMask, s, off);
        if (ou < u || (ou == u && os < s)) {
            u = ou;
            s = os;
        }
    }
    if (lane == 0) {
        warp_u[warp] = u;
        warp_s[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        u = warp_u[lane];
        s = warp_s[lane];
        for (int off = kWarp / 2; off > 0; off /= 2) {
            const uint64_t ou = __shfl_down_sync(kFullMask, u, off);
            const int os = __shfl_down_sync(kFullMask, s, off);
            if (ou < u || (ou == u && os < s)) {
                u = ou;
                s = os;
            }
        }
    }
}

// Shared memory: hit_usage[n_expert], prev_seen[n_expert] (for recency admission), active[n_expert],
// slot[n_expert] (the slot of each active expert after the call), miss[n_expert] (the missed experts).
__global__ void __launch_bounds__(kClassifyThreads)
    k_expert_cache_classify(ExpertCacheTables t, int pool_layer, int n_expert, const int32_t* __restrict__ ids,
                            int n_routes, int32_t* __restrict__ slot_ids, ExpertFetchList fetch,
                            uint64_t* __restrict__ stats, bool demote, ExpertSplitParams split, int n_keys,
                            int decode_route_limit) {
    extern __shared__ uint64_t smem64[];
    uint64_t* hit_usage = smem64;
    uint64_t* prev_seen = hit_usage + n_expert;
    int32_t* active = reinterpret_cast<int32_t*>(prev_seen + n_expert);
    int32_t* slot = active + n_expert;
    int32_t* miss = slot + n_expert;
    __shared__ uint64_t s_step;
    __shared__ int s_n_fetch;
    __shared__ int warp_count[kClassifyWarps];
    __shared__ uint64_t warp_u[kClassifyWarps];
    __shared__ int warp_s[kClassifyWarps];

    const int key_base = pool_layer * n_expert;
    const bool has_split = split.fetch_share_q16 != nullptr;
    const int tid = int(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;

    // Capacity covers every key, so a miss always finds an empty slot and never evicts a hit: when this call's
    // routes are all resident, the result is just their slot ids (usage cannot matter while nothing is evicted).
    // Decode/verify widths only: a prefill route list is far longer and keeps the full scan below.
    if (decode_route_limit > 0 && n_routes <= decode_route_limit && *t.n_slots >= n_keys && n_keys > 0) {
        int route_miss = 0;
        for (int r = tid; r < n_routes; r += kClassifyThreads) {
            const int e = ids[r];
            if (e >= 0 && t.slot_of[key_base + e] < 0)
                route_miss = 1;
        }
        if (!__syncthreads_or(route_miss)) {
            for (int r = tid; r < n_routes; r += kClassifyThreads) {
                const int e = ids[r];
                slot_ids[r] = e >= 0 ? t.slot_of[key_base + e] : -1;
            }
            if (has_split && tid == 0) {
                split.mailbox->cpu_count = 0;
                __threadfence_system();
                *reinterpret_cast<volatile uint64_t*>(split.done_doorbell_ptr) = split.mailbox->step_seq;
            }
            if (tid == 0) {
                int active = 0;
                for (int r = 0; r < n_routes; ++r)
                    active += ids[r] >= 0 ? 1 : 0;
                *fetch.count = 0;
                stats[0] += 1;
                stats[1] += uint64_t(active);
            }
            return;
        }
    }
    for (int e = tid; e < n_expert; e += kClassifyThreads) {
        active[e] = 0;
        hit_usage[e] = UINT64_MAX;
        prev_seen[e] = 0;
    }
    if (tid == 0) {
        const uint64_t cur = *t.step;
        s_step = (cur < kPrefillUsage ? kPrefillUsage : cur) + 1;
        *t.step = s_step;
    }
    __syncthreads();
    for (int r = tid; r < n_routes; r += kClassifyThreads) {
        if (ids[r] >= 0)
            atomicAdd(&active[ids[r]], 1);
    }
    __syncthreads();
    const uint64_t step = s_step;

    // Hits are stamped with `step` to protect them from self-eviction (when demote=true, their prior usage is saved
    // and restored after victim selection); misses are listed in expert order (a ballot scan per 1024 experts).
    int n_miss = 0;
    int n_active = 0;
    for (int e0 = 0; e0 < n_expert; e0 += kClassifyThreads) {
        const int e = e0 + tid;
        const bool is_active = e < n_expert && active[e] != 0;
        const int s = is_active ? t.slot_of[key_base + e] : -1;
        if (is_active && t.last_seen_step != nullptr) {
            prev_seen[e] = t.last_seen_step[key_base + e];
            t.last_seen_step[key_base + e] = step;
        }
        if (s >= 0) {
            if (demote)
                hit_usage[e] = t.usage[s];
            t.usage[s] = step;
        }
        if (e < n_expert)
            slot[e] = s;
        const bool is_miss = is_active && s < 0;
        const unsigned ballot = __ballot_sync(kFullMask, is_miss);
        if (lane == 0)
            warp_count[warp] = __popc(ballot);
        n_active += __syncthreads_count(is_active);
        int offset = 0;
        int total = 0;
        for (int w = 0; w < kClassifyWarps; ++w) {
            offset += w < warp ? warp_count[w] : 0;
            total += warp_count[w];
        }
        if (is_miss)
            miss[n_miss + offset + __popc(ballot & ((1u << lane) - 1))] = e;
        n_miss += total;
        __syncthreads();
    }

    const int n_slots = *t.n_slots;
    if (tid == 0) {
        if (n_slots < n_expert)
            __trap();
        if (!has_split || n_miss == 0) {
            s_n_fetch = n_miss;
        } else if (split.rank_by_frequency) {
            // Routed prefill: fetch the most-routed misses without touching decode's carried credit.
            const uint32_t share = *split.fetch_share_q16;
            int nf = int((uint32_t(n_miss) * share + 32768u) >> 16);
            if (nf > n_miss)
                nf = n_miss;
            s_n_fetch = nf;

            for (int i = 0; i < nf; ++i) {
                int best_j = i;
                int best_e = miss[i];
                int best_freq = active[best_e];
                for (int j = i + 1; j < n_miss; ++j) {
                    const int ej = miss[j];
                    const int fj = active[ej];
                    if (fj > best_freq || (fj == best_freq && ej < best_e)) {
                        best_j = j;
                        best_e = ej;
                        best_freq = fj;
                    }
                }
                if (best_j != i) {
                    miss[best_j] = miss[i];
                    miss[i] = best_e;
                }
            }
        } else {
            // Carried Q16 fetch credit (Lowtide offload_kernels.py:800-801,855); untouched on 0-miss steps.
            const uint32_t share = *split.fetch_share_q16;
            uint32_t credit = t.fetch_credit_q16[pool_layer] + uint32_t(n_miss) * share;
            int nf = int(credit >> 16);
            if (nf >= n_miss) {
                nf = n_miss;
                credit = 0;
            } else {
                credit -= uint32_t(nf) << 16;
            }
            t.fetch_credit_q16[pool_layer] = credit;
            s_n_fetch = nf;

            // Recency-ordered admission: select the top nf misses with largest prev_seen (ties: lowest expert id).
            for (int i = 0; i < nf; ++i) {
                int best_j = i;
                int best_e = miss[i];
                uint64_t best_seen = prev_seen[best_e];
                for (int j = i + 1; j < n_miss; ++j) {
                    const int ej = miss[j];
                    const uint64_t sj = prev_seen[ej];
                    if (sj > best_seen || (sj == best_seen && ej < best_e)) {
                        best_j = j;
                        best_e = ej;
                        best_seen = sj;
                    }
                }
                if (best_j != i) {
                    miss[best_j] = miss[i];
                    miss[i] = best_e;
                }
            }
        }
    }
    __syncthreads();

    const int n_fetch = s_n_fetch;
    for (int i = 0; i < n_fetch; ++i) {
        uint64_t best_u = UINT64_MAX;
        int best_s = INT_MAX;
        for (int s = tid; s < n_slots; s += kClassifyThreads) {
            const uint64_t u = t.usage[s];
            if (u < step && u < best_u) {
                best_u = u;
                best_s = s;
            }
        }
        block_argmin(best_u, best_s, warp_u, warp_s);
        if (tid == 0) {
            if (best_s == INT_MAX)
                __trap(); // below the floor: create() rules this out
            const int e = miss[i];
            const int old = t.owner[best_s];
            if (old >= 0)
                t.slot_of[old] = -1;
            t.owner[best_s] = key_base + e;
            t.slot_of[key_base + e] = best_s;
            t.usage[best_s] = step;
            fetch.slots[i] = best_s;
            fetch.experts[i] = e;
            slot[e] = best_s;
        }
        __syncthreads();
    }

    if (demote) {
        // Restore hits' existing usage and demote newly fetched misses to kPrefillUsage so decode evicts them next.
        for (int e = tid; e < n_expert; e += kClassifyThreads) {
            if (hit_usage[e] != UINT64_MAX)
                t.usage[slot[e]] = hit_usage[e];
        }
        for (int i = tid; i < n_fetch; i += kClassifyThreads)
            t.usage[fetch.slots[i]] = kPrefillUsage;
    }

    for (int r = tid; r < n_routes; r += kClassifyThreads)
        slot_ids[r] = ids[r] >= 0 ? slot[ids[r]] : -1;

    if (has_split) {
        const int n_cpu = n_miss - n_fetch;
        if (n_cpu > 0) {
            const int n_x = split.n_tokens * split.n_embd;
            for (int idx = tid; idx < n_x; idx += kClassifyThreads)
                split.mailbox->x_pinned[idx] = split.x[idx];
            for (int r = tid; r < n_routes; r += kClassifyThreads) {
                const int e = ids[r];
                split.mailbox->cpu_ids[r] = (e >= 0 && slot[e] < 0) ? e : -1;
                split.mailbox->cpu_weights[r] = split.topk_weights[r];
            }
            __syncthreads();
            if (tid == 0) {
                split.mailbox->n_tokens = split.n_tokens;
                split.mailbox->cpu_count = n_cpu;
                __threadfence_system();
                const uint64_t req = (split.mailbox->step_seq << 16) | uint64_t(split.layer);
                *reinterpret_cast<volatile uint64_t*>(&split.mailbox->req) = req;
            }
        } else if (tid == 0) {
            // Fast-path: no CPU routes -> ring done doorbell directly on the GPU so CPU never wakes.
            split.mailbox->cpu_count = 0;
            __threadfence_system();
            *reinterpret_cast<volatile uint64_t*>(split.done_doorbell_ptr) = split.mailbox->step_seq;
        }
    }

    if (tid == 0) {
        *fetch.count = n_fetch;
        stats[0] += 1;
        stats[1] += uint64_t(n_active);
        stats[2] += uint64_t(n_miss);
    }
}

constexpr int kFetchThreads = 256;
constexpr int kFetchUnroll = 4; // 16-byte loads in flight per thread, to cover the PCIe latency
constexpr uint64_t kChunkWords = uint64_t(kFetchThreads) * kFetchUnroll;

struct FetchArgs {
    ExpertMatrixCopy m[kMaxExpertMatrices];
    uint64_t chunks[kMaxExpertMatrices]; // 16 KiB chunks per matrix
    uint64_t chunks_per_expert;
};

// Blocks take 16 KiB chunks of the flattened (fetch, matrix, chunk) list in turn.
__global__ void __launch_bounds__(kFetchThreads)
    k_expert_cache_fetch(FetchArgs a, const int32_t* __restrict__ slots, const int32_t* __restrict__ experts,
                         const int32_t* __restrict__ count) {
    const uint64_t n_chunks = uint64_t(*count) * a.chunks_per_expert;
    for (uint64_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        const uint64_t i = c / a.chunks_per_expert;
        uint64_t chunk = c % a.chunks_per_expert;
        int p = 0;
        while (chunk >= a.chunks[p]) {
            chunk -= a.chunks[p];
            ++p;
        }
        const ExpertMatrixCopy& m = a.m[p];
        const auto* src =
            reinterpret_cast<const uint4*>(static_cast<const char*>(m.src) + uint64_t(experts[i]) * m.bytes);
        auto* dst = reinterpret_cast<uint4*>(static_cast<char*>(m.dst) + uint64_t(slots[i]) * m.bytes);
        const uint64_t n_words = m.bytes / 16;
        const uint64_t w0 = chunk * kChunkWords + threadIdx.x;
        uint4 v[kFetchUnroll];
#pragma unroll
        for (int k = 0; k < kFetchUnroll; ++k) {
            const uint64_t w = w0 + uint64_t(k) * kFetchThreads;
            if (w < n_words)
                v[k] = src[w];
        }
#pragma unroll
        for (int k = 0; k < kFetchUnroll; ++k) {
            const uint64_t w = w0 + uint64_t(k) * kFetchThreads;
            if (w < n_words)
                dst[w] = v[k];
        }
    }
}

struct StreamLoadArgs {
    ExpertStreamMatrix m[kMaxExpertMatrices];
    uint64_t chunks[kMaxExpertMatrices]; // 16 KiB chunks per matrix
    uint64_t chunks_per_expert;
};

// Copies all n_expert experts of one pool layer into the staging buffer: cached experts D2D, misses H2D.
__global__ void __launch_bounds__(kFetchThreads)
    k_expert_cache_stream_load(StreamLoadArgs a, const int32_t* __restrict__ slot_of, int key_base, int n_expert) {
    const uint64_t n_chunks = uint64_t(n_expert) * a.chunks_per_expert;
    for (uint64_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        const uint64_t e = c / a.chunks_per_expert;
        uint64_t chunk = c % a.chunks_per_expert;
        int p = 0;
        while (chunk >= a.chunks[p]) {
            chunk -= a.chunks[p];
            ++p;
        }
        const int32_t slot = slot_of[key_base + int(e)];
        const ExpertStreamMatrix& m = a.m[p];
        const auto* src = reinterpret_cast<const uint4*>(
            slot >= 0 ? static_cast<const char*>(m.cache_slots) + uint64_t(slot) * m.bytes
                      : static_cast<const char*>(m.host_src) + e * m.bytes);
        auto* dst = reinterpret_cast<uint4*>(static_cast<char*>(m.dst) + e * m.bytes);
        const uint64_t n_words = m.bytes / 16;
        const uint64_t w0 = chunk * kChunkWords + threadIdx.x;
        uint4 v[kFetchUnroll];
#pragma unroll
        for (int k = 0; k < kFetchUnroll; ++k) {
            const uint64_t w = w0 + uint64_t(k) * kFetchThreads;
            if (w < n_words)
                v[k] = src[w];
        }
#pragma unroll
        for (int k = 0; k < kFetchUnroll; ++k) {
            const uint64_t w = w0 + uint64_t(k) * kFetchThreads;
            if (w < n_words)
                dst[w] = v[k];
        }
    }
}

} // namespace

void expert_cache_classify(const ExpertCacheTables& tables, int pool_layer, int n_expert, const int32_t* ids,
                           int n_routes, int32_t* slot_ids, const ExpertFetchList& fetch, uint64_t* stats,
                           cudaStream_t stream, bool demote, const ExpertSplitParams* split, int n_keys,
                           int decode_route_limit) {
    if (n_routes <= 0)
        return;
    if (n_expert < 1 || pool_layer < 0 || tables.n_slots == nullptr)
        fatal("expert_cache_classify: invalid arguments (n_expert={}, pool_layer={}, n_slots_ptr={})", n_expert,
              pool_layer, static_cast<const void*>(tables.n_slots));
    ExpertSplitParams sp{};
    if (split != nullptr) {
        if (split->fetch_share_q16 == nullptr || split->mailbox == nullptr || split->done_doorbell_ptr == nullptr ||
            split->x == nullptr || split->topk_weights == nullptr || split->n_tokens < 1 || split->n_embd < 1 ||
            split->layer < 0 || split->layer >= 65536 || tables.last_seen_step == nullptr ||
            tables.fetch_credit_q16 == nullptr) {
            fatal("expert_cache_classify: invalid split parameters");
        }
        sp = *split;
    }
    if (n_keys < 0 || decode_route_limit < 0)
        fatal("expert_cache_classify: negative key count {} or decode route limit {}", n_keys, decode_route_limit);
    const size_t smem = size_t(n_expert) * (2 * sizeof(uint64_t) + 3 * sizeof(int32_t));
    if (smem > gpu::current_device_info().smem_per_block)
        fatal("expert_cache_classify: {} experts need {} B of shared memory", n_expert, smem);
    k_expert_cache_classify<<<1, kClassifyThreads, smem, stream>>>(
        tables, pool_layer, n_expert, ids, n_routes, slot_ids, fetch, stats, demote, sp, n_keys, decode_route_limit);
    gpu::check_last_error("expert_cache_classify");
}

void expert_cache_fetch(const ExpertMatrixCopy* matrices, int n_matrices, const ExpertFetchList& fetch, int n_blocks,
                        cudaStream_t stream) {
    if (n_matrices < 1 || n_matrices > kMaxExpertMatrices || n_blocks < 1)
        fatal("expert_cache_fetch: {} matrices, {} blocks", n_matrices, n_blocks);
    FetchArgs a{};
    for (int p = 0; p < n_matrices; ++p) {
        const ExpertMatrixCopy& m = matrices[p];
        if (m.bytes == 0 || m.bytes % 16 != 0 || uintptr_t(m.src) % 16 != 0 || uintptr_t(m.dst) % 16 != 0)
            fatal("expert_cache_fetch: matrix {} of {} B is not in 16-byte words", p, m.bytes);
        a.m[p] = m;
        a.chunks[p] = (m.bytes / 16 + kChunkWords - 1) / kChunkWords;
        a.chunks_per_expert += a.chunks[p];
    }
    k_expert_cache_fetch<<<n_blocks, kFetchThreads, 0, stream>>>(a, fetch.slots, fetch.experts, fetch.count);
    gpu::check_last_error("expert_cache_fetch");
}

void expert_cache_stream_load(const ExpertStreamMatrix* matrices, int n_matrices, const int32_t* slot_of,
                              int pool_layer, int n_expert, int n_blocks, cudaStream_t stream) {
    if (n_matrices < 1 || n_matrices > kMaxExpertMatrices || n_expert < 1 || pool_layer < 0 || n_blocks < 1 ||
        slot_of == nullptr)
        fatal("expert_cache_stream_load: invalid arguments ({} matrices, {} experts, pool_layer={}, {} blocks)",
              n_matrices, n_expert, pool_layer, n_blocks);
    StreamLoadArgs a{};
    for (int p = 0; p < n_matrices; ++p) {
        const ExpertStreamMatrix& m = matrices[p];
        if (m.bytes == 0 || m.bytes % 16 != 0 || uintptr_t(m.host_src) % 16 != 0 ||
            uintptr_t(m.cache_slots) % 16 != 0 || uintptr_t(m.dst) % 16 != 0)
            fatal("expert_cache_stream_load: matrix {} of {} B is not in 16-byte words", p, m.bytes);
        a.m[p] = m;
        a.chunks[p] = (m.bytes / 16 + kChunkWords - 1) / kChunkWords;
        a.chunks_per_expert += a.chunks[p];
    }
    k_expert_cache_stream_load<<<n_blocks, kFetchThreads, 0, stream>>>(a, slot_of, pool_layer * n_expert, n_expert);
    gpu::check_last_error("expert_cache_stream_load");
}

} // namespace am::kernels
