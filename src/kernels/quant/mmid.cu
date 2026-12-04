// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mmid.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Changes: only the inverse map for ids_src1 (activations are always one row per token); routes with a negative id
// go to an extra block past the last matrix that writes empty tiles.

#include "gpu/device.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mmid.cuh"

#include "base/log.h"

#include <algorithm>

namespace am::kernels {

namespace {

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const { return data & 0x003FFFFF; }

    __device__ uint32_t iex_used() const { return data >> 22; }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

template <int n>
struct mm_ids_pow2 {
    static constexpr int value = 2 * mm_ids_pow2<(n + 1) / 2>::value;
};
template <>
struct mm_ids_pow2<1> {
    static constexpr int value = 1;
};

template <bool increment_nex_prev, bool write_to_store>
__device__ __forceinline__ void check_experts(mm_ids_helper_store* store, int& nex_prev, int& it_compact,
                                              const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found < expert;
    }

    if (write_to_store) {
        const uint32_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const uint32_t mask = (uint32_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

__device__ __forceinline__ void dump_store(int32_t* __restrict__ ids_src1_inv, int32_t* __restrict__ ids_dst,
                                           const int n_expert_used, const mm_ids_helper_store* __restrict__ store,
                                           const int nex_prev, int& n_dumped, const int it_compact) {
    for (int itc = threadIdx.x; itc < it_compact; itc += WARP_SIZE) {
        const mm_ids_helper_store store_it = store[itc];
        const int it = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it * n_expert_used + iex_used;
        ids_src1_inv[it * n_expert_used + iex_used] = nex_prev + n_dumped + itc;
    }
    n_dumped += it_compact;
}

// The matrix of a route; negative ids sort after every matrix (the extra block n_experts).
__device__ __forceinline__ int route_expert(const int id, const int n_experts) {
    return id < 0 ? n_experts : id;
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
// Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to
//           increment nex_prev.
// Step 2:   Dump the stored values using nex_prev to get the correct output indices.
// Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the
//           output and re-do.
template <int n_expert_used_template>
__launch_bounds__(WARP_SIZE, 1) __global__
    void mm_ids_helper(const int32_t* __restrict__ ids, int32_t* __restrict__ ids_src1_inv,
                       int32_t* __restrict__ ids_dst, MmidTileSpec* __restrict__ tile_spec, const int n_experts,
                       const int n_tokens, const int n_expert_used_var, const uint3 tile_width, const int si1,
                       const int ne_store) {
    constexpr int warp_size = WARP_SIZE;
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int expert = blockIdx.x; // The expert this CUDA block handles, n_experts for the skipped routes.

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store* store = (mm_ids_helper_store*)data_mm_ids_helper;

    int nex_prev = 0;   // Number of columns for experts with a lower index.
    int n_dumped = 0;   // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? route_expert(ids[it * si1 + iex], n_experts) : INT_MAX;
                check_experts<true, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? route_expert(ids[it * si1 + iex], n_experts) : INT_MAX;
                check_experts<true, false>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1_inv, ids_dst, n_expert_used, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? route_expert(ids[it * si1 + iex], n_experts) : INT_MAX;
                check_experts<false, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1_inv, ids_dst, n_expert_used, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1_inv, ids_dst, n_expert_used, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll * warp_size <= ne_store;
             it0 += n_unroll * warp_size / neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll * warp_size / neu_padded; it1 += warp_size / neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens
                                             ? route_expert(ids[it * si1 + iex], n_experts)
                                             : INT_MAX;
                check_experts<true, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll * warp_size / neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll * warp_size / neu_padded; it1 += warp_size / neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens
                                             ? route_expert(ids[it * si1 + iex], n_experts)
                                             : INT_MAX;
                check_experts<true, false>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1_inv, ids_dst, n_expert_used, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll * warp_size / neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll * warp_size / neu_padded; it1 += warp_size / neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens
                                             ? route_expert(ids[it * si1 + iex], n_experts)
                                             : INT_MAX;
                check_experts<false, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1_inv, ids_dst, n_expert_used, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1_inv, ids_dst, n_expert_used, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    // The skipped routes get empty tiles, and no extra tile (there is no slot for it).
    const bool skipped = expert == n_experts;
    int col_low = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    while (col_high > int(fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z)) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width)] = {expert, col_low, skipped ? col_low : col_high,
                                                                       /*padding =*/0};

        col_low = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    if (!skipped) {
        tile_spec[fastdiv(n_tokens * n_expert_used + tile_width.z - 1, tile_width) + expert] = {expert, col_low,
                                                                                                col_high, 0};
    }
}

template <int n_expert_used_template>
void launch_mm_ids_helper_n(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec,
                            const int n_experts, const int n_tokens, const int n_expert_used_var,
                            const int tile_width, cudaStream_t stream) {
    if (n_tokens >= (1 << 22) || n_expert_used_var >= (1 << 10))
        fatal("mm_ids_helper: {} tokens x {} routes exceed its 22/10 bit indices", n_tokens, n_expert_used_var);

    const size_t smpbo = gpu::current_device_info().smem_per_block_optin;
    const uint3 tile_width_fd = init_fastdiv_values(uint64_t(tile_width));

    const dim3 num_blocks(unsigned(n_experts + 1), 1, 1);
    const dim3 block_size(WARP_SIZE, 1, 1);
    const size_t ne_shared_pad =
        n_expert_used_template == 0 ? size_t(std::max(n_expert_used_var, WARP_SIZE)) : size_t(n_unroll * WARP_SIZE);
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store),
                                              size_t(n_tokens) * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const int ne_store = int(nbytes_shared / sizeof(mm_ids_helper_store));
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>(
        ids, ids_src1_inv, ids_dst, tile_spec, n_experts, n_tokens, n_expert_used_var, tile_width_fd,
        /*si1 =*/n_expert_used_var, ne_store);
}

#define AM_MM_IDS_HELPER_SIZES(X) X(2) X(4) X(6) X(8) X(10) X(16) X(32)

} // namespace

void launch_mm_ids_helper(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec,
                          int n_experts, int n_tokens, int n_routes, int tile_width, cudaStream_t stream) {
    switch (n_routes) {
#define AM_CASE_(n)                                                                                                    \
    case n:                                                                                                            \
        launch_mm_ids_helper_n<n>(ids, ids_src1_inv, ids_dst, tile_spec, n_experts, n_tokens, n_routes, tile_width,   \
                                  stream);                                                                             \
        break;
        AM_MM_IDS_HELPER_SIZES(AM_CASE_)
#undef AM_CASE_
    default:
        launch_mm_ids_helper_n<0>(ids, ids_src1_inv, ids_dst, tile_spec, n_experts, n_tokens, n_routes, tile_width,
                                  stream);
        break;
    }
    gpu::check_last_error("mm_ids_helper");
}

void mm_ids_helper_init() {
    const int smpbo = int(gpu::current_device_info().smem_per_block_optin);
#define AM_INIT_(n) cudaFuncSetAttribute(mm_ids_helper<n>, cudaFuncAttributeMaxDynamicSharedMemorySize, smpbo);
    AM_MM_IDS_HELPER_SIZES(AM_INIT_)
    AM_INIT_(0)
#undef AM_INIT_
    gpu::check_last_error("mm_ids_helper_init");
}

} // namespace am::kernels
