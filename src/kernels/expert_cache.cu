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
constexpr uint64_t kStepMask = (1ull << 48) - 1;
constexpr uint32_t kMaxHeat = 15u;
constexpr uint32_t kHeatDecayShift = 12; // halve heat every 4096 classify calls
constexpr uint64_t kStaleVictimSteps = 8192ull;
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
                            uint64_t* __restrict__ stats, bool demote, ExpertSplitParams split) {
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
    const bool lfu_pool =
        t.policy != nullptr && *t.policy == int32_t(EvictionPolicy::LfuGate) && t.last_seen_step != nullptr;
    const bool lfu_gate = lfu_pool && has_split && !demote;
    const int tid = int(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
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
        uint64_t hit_stamp = step;
        if (is_active && t.last_seen_step != nullptr) {
            if (lfu_pool) {
                const uint64_t packed = t.last_seen_step[key_base + e];
                const uint32_t old_heat = uint32_t(packed >> 48);
                const uint64_t old_step = packed & kStepMask;
                const uint64_t age = step > old_step ? (step - old_step) : 0;
                const uint32_t shifts = uint32_t(age >> kHeatDecayShift);
                const uint32_t decayed = shifts >= 4u ? 0u : (old_heat >> shifts);
                const uint32_t new_heat = decayed < kMaxHeat ? (decayed + 1u) : kMaxHeat;
                prev_seen[e] = (uint64_t(new_heat) << 48) | old_step;
                hit_stamp = (uint64_t(new_heat) << 48) | (step & kStepMask);
                if (!demote)
                    t.last_seen_step[key_base + e] = hit_stamp;
            } else {
                prev_seen[e] = t.last_seen_step[key_base + e];
                t.last_seen_step[key_base + e] = step;
            }
        }
        if (s >= 0) {
            if (demote)
                hit_usage[e] = t.usage[s];
            t.usage[s] = hit_stamp;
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
        // Victim selection only runs when n_miss > 0; VRAM-resident warm-up aliases slots with 0 misses.
        if (n_miss > 0 && n_slots < n_active)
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
    if (split.hit_slot_ids != nullptr) {
        for (int r = tid; r < n_routes; r += kClassifyThreads)
            split.hit_slot_ids[r] = ids[r] >= 0 ? slot[ids[r]] : -1;
    }
    const int overflow_slots = (lfu_gate && n_slots >= 4 * n_routes) ? n_routes : 0;
    const int perm_slots = n_slots - overflow_slots;
    for (int i = 0; i < n_fetch; ++i) {
        uint64_t best_u = UINT64_MAX;
        int best_s = INT_MAX;
        for (int s = tid; s < perm_slots; s += kClassifyThreads) {
            const uint64_t u = t.usage[s];
            const int old_k = t.owner[s];
            const bool cur_active =
                old_k >= key_base && old_k < key_base + n_expert && active[old_k - key_base] != 0;
            if (!cur_active && u < best_u) {
                best_u = u;
                best_s = s;
            }
        }
        block_argmin(best_u, best_s, warp_u, warp_s);
        if (tid == 0) {
            if (best_s == INT_MAX)
                __trap(); // below n_active: caller violated the slot invariant
            const int e = miss[i];
            int target_s = best_s;
            uint64_t target_u = lfu_pool ? ((prev_seen[e] & ~kStepMask) | (step & kStepMask)) : step;
            if (lfu_gate) {
                const uint32_t cand_heat = uint32_t(prev_seen[e] >> 48);
                const uint32_t vic_heat = best_u <= kPrefillUsage ? 0u : uint32_t(best_u >> 48);
                const uint64_t vic_step = best_u & kStepMask;
                const bool admit = overflow_slots == 0 || best_u <= kPrefillUsage ||
                                   (cand_heat >= 2u && cand_heat >= vic_heat) ||
                                   (step > vic_step && (step - vic_step) >= kStaleVictimSteps);
                if (!admit) {
                    // Cold one-off miss: stage in a non-evicting overflow slot so warm permanent slots stay intact.
                    const int start_ov = int((step + uint64_t(i)) % uint64_t(overflow_slots));
                    int ov_s = perm_slots + start_ov;
                    for (int probe = 0; probe < overflow_slots; ++probe) {
                        const int cand_s = perm_slots + ((start_ov + probe) % overflow_slots);
                        const int old_k = t.owner[cand_s];
                        const bool cur_active =
                            old_k >= key_base && old_k < key_base + n_expert && active[old_k - key_base] != 0;
                        if (!cur_active) {
                            ov_s = cand_s;
                            break;
                        }
                    }
                    target_s = ov_s;
                    target_u = kPrefillUsage;
                }
            }
            const int old = t.owner[target_s];
            if (old >= 0)
                t.slot_of[old] = -1;
            t.owner[target_s] = key_base + e;
            t.slot_of[key_base + e] = target_s;
            t.usage[target_s] = target_u;
            fetch.slots[i] = target_s;
            fetch.experts[i] = e;
            slot[e] = target_s;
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

    for (int r = tid; r < n_routes; r += kClassifyThreads) {
        const int32_t s = ids[r] >= 0 ? slot[ids[r]] : -1;
        slot_ids[r] = s;
        if (split.miss_slot_ids != nullptr)
            split.miss_slot_ids[r] = (s >= 0 && split.hit_slot_ids[r] < 0) ? s : -1;
    }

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
            // Fast-path: no CPU routes. Graphed decode (done_doorbell_ptr != nullptr) rings the GPU doorbell directly
            // so CPU never wakes; host-waited eager prefill (done_doorbell_ptr == nullptr) posts a zero-count request
            // so the coordinator signals host completion without touching any GPU doorbell.
            split.mailbox->cpu_count = 0;
            __threadfence_system();
            if (split.done_doorbell_ptr != nullptr) {
                *reinterpret_cast<volatile uint64_t*>(split.done_doorbell_ptr) = split.mailbox->step_seq;
            } else {
                const uint64_t req = (split.mailbox->step_seq << 16) | uint64_t(split.layer);
                *reinterpret_cast<volatile uint64_t*>(&split.mailbox->req) = req;
            }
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

// Fallback for matrices whose bytes or base pointers are not 16-byte aligned (e.g. odd MXFP4 matrix sizes):
// copies bytes in the same chunk layout.
constexpr uint64_t kByteChunk = 16384;

__global__ void __launch_bounds__(kFetchThreads)
    k_expert_cache_fetch_bytes(FetchArgs a, const int32_t* __restrict__ slots, const int32_t* __restrict__ experts,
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
        const auto* src = static_cast<const uint8_t*>(m.src) + uint64_t(experts[i]) * m.bytes;
        auto* dst = static_cast<uint8_t*>(m.dst) + uint64_t(slots[i]) * m.bytes;
        const uint64_t b0 = chunk * kByteChunk;
        for (uint64_t b = threadIdx.x; b < kByteChunk && b0 + b < m.bytes; b += kFetchThreads)
            dst[b0 + b] = src[b0 + b];
    }
}

} // namespace

void expert_cache_classify(const ExpertCacheTables& tables, int pool_layer, int n_expert, const int32_t* ids,
                           int n_routes, int32_t* slot_ids, const ExpertFetchList& fetch, uint64_t* stats,
                           cudaStream_t stream, bool demote, const ExpertSplitParams* split) {
    if (n_routes <= 0)
        return;
    if (n_expert < 1 || pool_layer < 0 || tables.n_slots == nullptr)
        fatal("expert_cache_classify: invalid arguments (n_expert={}, pool_layer={}, n_slots_ptr={})", n_expert,
              pool_layer, static_cast<const void*>(tables.n_slots));
    ExpertSplitParams sp{};
    if (split != nullptr) {
        if (split->fetch_share_q16 == nullptr || split->mailbox == nullptr || split->x == nullptr ||
            split->topk_weights == nullptr || split->n_tokens < 1 || split->n_embd < 1 || split->layer < 0 ||
            split->layer >= 65536 || tables.last_seen_step == nullptr || tables.fetch_credit_q16 == nullptr ||
            (split->hit_slot_ids == nullptr) != (split->miss_slot_ids == nullptr)) {
            fatal("expert_cache_classify: invalid split parameters");
        }
        sp = *split;
    }
    const size_t smem = size_t(n_expert) * (2 * sizeof(uint64_t) + 3 * sizeof(int32_t));
    if (smem > gpu::current_device_info().smem_per_block)
        fatal("expert_cache_classify: {} experts need {} B of shared memory", n_expert, smem);
    k_expert_cache_classify<<<1, kClassifyThreads, smem, stream>>>(tables, pool_layer, n_expert, ids, n_routes,
                                                                   slot_ids, fetch, stats, demote, sp);
    gpu::check_last_error("expert_cache_classify");
}

void expert_cache_fetch(const ExpertMatrixCopy* matrices, int n_matrices, const ExpertFetchList& fetch, int n_blocks,
                        cudaStream_t stream) {
    if (n_matrices < 1 || n_matrices > kMaxExpertMatrices || n_blocks < 1)
        fatal("expert_cache_fetch: {} matrices, {} blocks", n_matrices, n_blocks);
    FetchArgs a{};
    bool aligned = true;
    for (int p = 0; p < n_matrices; ++p) {
        const ExpertMatrixCopy& m = matrices[p];
        if (m.bytes == 0)
            fatal("expert_cache_fetch: matrix {} has zero bytes", p);
        if (m.bytes % 16 != 0 || uintptr_t(m.src) % 16 != 0 || uintptr_t(m.dst) % 16 != 0)
            aligned = false;
        a.m[p] = m;
    }
    for (int p = 0; p < n_matrices; ++p) {
        const uint64_t b = matrices[p].bytes;
        a.chunks[p] = aligned ? (b / 16 + kChunkWords - 1) / kChunkWords : (b + kByteChunk - 1) / kByteChunk;
        a.chunks_per_expert += a.chunks[p];
    }
    if (aligned)
        k_expert_cache_fetch<<<n_blocks, kFetchThreads, 0, stream>>>(a, fetch.slots, fetch.experts, fetch.count);
    else
        k_expert_cache_fetch_bytes<<<n_blocks, kFetchThreads, 0, stream>>>(a, fetch.slots, fetch.experts, fetch.count);
    gpu::check_last_error("expert_cache_fetch");
}

namespace {

constexpr int kMaskWords = (kMaxMaskExperts + 63) / 64;
constexpr int kMaskThreads = 256;

struct ExpertBitMask {
    uint64_t words[kMaskWords];
};

__global__ void __launch_bounds__(kMaskThreads)
    k_mask_expert_ids(int32_t* __restrict__ ids, int64_t n_routes, ExpertBitMask mask, int n_expert) {
    const int64_t r = int64_t(blockIdx.x) * kMaskThreads + threadIdx.x;
    if (r >= n_routes)
        return;
    const int32_t e = ids[r];
    if (uint32_t(e) < uint32_t(n_expert) && ((mask.words[e >> 6] >> (e & 63)) & 1ull) != 0)
        ids[r] = -1;
}

} // namespace

void mask_expert_ids(int32_t* ids, int64_t n_routes, const uint8_t* cpu_experts, int n_expert, cudaStream_t stream) {
    if (n_routes <= 0)
        return;
    if (ids == nullptr || cpu_experts == nullptr || n_expert < 1 || n_expert > kMaxMaskExperts)
        fatal("mask_expert_ids: invalid arguments (n_routes={}, n_expert={})", n_routes, n_expert);
    ExpertBitMask mask{};
    bool any = false;
    for (int e = 0; e < n_expert; ++e) {
        if (cpu_experts[e] != 0) {
            mask.words[e >> 6] |= uint64_t(1) << (e & 63);
            any = true;
        }
    }
    if (!any)
        return;
    const int blocks = int((n_routes + kMaskThreads - 1) / kMaskThreads);
    k_mask_expert_ids<<<blocks, kMaskThreads, 0, stream>>>(ids, n_routes, mask, n_expert);
    gpu::check_last_error("mask_expert_ids");
}

} // namespace am::kernels
