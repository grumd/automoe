// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/quantize.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/pdl.cuh"
#include "kernels/quant/quantize.cuh"

namespace am::kernels {

namespace {

__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1) __global__
    void quantize_q8_1(const float* __restrict__ x, void* __restrict__ vy, const int64_t ne00, const int64_t s01,
                       const int64_t ne0) {
    pdl_trigger();
    const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.y;
    const int64_t i_cont = i1 * ne0 + i0;

    block_q8_1* y = (block_q8_1*)vy;

    const int64_t ib = i_cont / QK8_1;  // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    pdl_wait();
    const float xi = i0 < ne00 ? x[i1 * s01 + i0] : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int)q);

    y[ib].qs[iqs] = q;

    if (iqs == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// scatter: one grid row per token, quantized once and written to all of the token's compact rows.
template <MmqDsLayout ds_layout, bool scatter>
__global__ void quantize_mmq_q8_1_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                         void* __restrict__ vy, const int64_t ne00, const int64_t s01,
                                         const int64_t ne0, const int ne1, const int n_routes) {
    pdl_trigger();
    constexpr int vals_per_scale = QK8_1; // and per partial sum

    const int64_t i0 = ((int64_t)blockDim.x * blockIdx.y + threadIdx.x) * 4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;
    const int64_t base_idx = (int64_t)blockIdx.x * s01;

    block_q8_1_mmq* y = (block_q8_1_mmq*)vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs = i0 % QK8_1_MMQ;     // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    pdl_wait();
    const float4 xi = i0 < ne00 ? ((const float4*)x)[(base_idx + i00) / 4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

        // Calculate sums across vals_per_scale/4 threads.
#pragma unroll
        for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }

        sum = d * float(sum_q);
    }

    const int nwrite = scatter ? n_routes : 1;
    for (int slot = 0; slot < nwrite; ++slot) {
        int64_t ib;
        if constexpr (scatter) {
            const int64_t i = ids[(int64_t)blockIdx.x * n_routes + slot];
            ib = k_block * ne1 + i;
        } else {
            ib = k_block * ne1 + blockIdx.x;
        }

        // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
        char4* yqs4 = (char4*)y[ib].qs;
        yqs4[iqs / 4] = q;

        if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs / 32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs / 32] = d;
            }
        }
    }
}

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values, in the column group yg
// of the unit.
template <MmqDsLayout ds_layout>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4* yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = char(roundf(xi.x * d_inv));
    q.y = char(roundf(xi.y * d_inv));
    q.z = char(roundf(xi.z * d_inv));
    q.w = char(roundf(xi.w * d_inv));
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    // as in quantize_mmq_q8_1: the sum of the quantized values
    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d * warp_reduce_sum<8, true>(float(q.x + q.y + q.z + q.w));
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    ((int*)(yg + (s / 2) * WARP_SIZE + 4 * g + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int*)&q;
    if (k == 0) {
        int4* ds = yg + 4 * WARP_SIZE + 4 * (g / 2) + s / 2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float*)ds)[2 * (s % 2) + g % 2] = d;
        } else {
            ((half2*)ds)[2 * (s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// Each thread quantizes 4 values of one column.
// nvfp4_order: the 4 values of a thread are 2m, 2m + 8, 2m + 1, 2m + 9 of 16 values (2 bytes of block_nvfp4).
template <MmqDsLayout ds_layout, bool nvfp4_order = false>
__global__ void quantize_mmq_few_q8_1_kernel(const float* __restrict__ x, void* __restrict__ vy_ptr, const int64_t ne00,
                                             const int64_t s01, const int ne1) {
    pdl_trigger();
    int4* __restrict__ vy = (int4*)vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x * blockIdx.y + threadIdx.x) * 4;

    if (i0 >= ne00) {
        return;
    }

    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    if ((int)blockIdx.x < ne1) {
        const float* xc = x + blockIdx.x * s01;
        if constexpr (nvfp4_order) {
            const int64_t i16 = i0 - i0 % 16 + 2 * ((i0 % 16) / 4);
            const float2 lo = *(const float2*)(xc + i16);
            const float2 hi = *(const float2*)(xc + i16 + 8);
            xi = make_float4(lo.x, hi.x, lo.y, hi.y);
        } else {
            xi = *(const float4*)(xc + i0);
        }
    }

    const int g = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    int4* yg = vy + ((i0 / QK_K) * (gridDim.x / MMQ_FEW_NCOLS) + blockIdx.x / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout>(xi, yg, int(i0 % QK_K), g);
}

// Routed: block x is the entry (token, route). Each block finds the pair of its entry in shared memory, block (0, 0)
// also writes all pairs. Entry rank r = number of earlier tokens with the same matrix, pair = first pair of the
// matrix + r / MMQ_FEW_NCOLS, column = r % MMQ_FEW_NCOLS.
template <MmqDsLayout ds_layout>
__global__ void quantize_mmq_few_id_q8_1_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                                void* __restrict__ vy_ptr, int* __restrict__ pairs, const int64_t ne00,
                                                const int64_t s12, const int n_experts, const int n_expert_used,
                                                const int npairs_max) {
    pdl_trigger();
    // per matrix: bit t set if token t uses it, and the index of its first pair; then the total number of pairs
    extern __shared__ unsigned int data_mmq_few_id[];
    unsigned int* tokens = data_mmq_few_id;
    int* pair0 = (int*)(tokens + n_experts);
    int& npairs = pair0[n_experts];

    int4* __restrict__ vy = (int4*)vy_ptr;

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const int e = ids[i];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the entry
    };

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        tokens[e] = 0;
    }
    __syncthreads();
    pdl_wait();
    for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
        const int e = expert_of(i);
        if (e >= 0) {
            atomicOr(&tokens[e], 1u << (i / n_expert_used));
        }
    }
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        const int per_lane = (n_experts + WARP_SIZE - 1) / WARP_SIZE;
        const int e0 = min(int(threadIdx.x) * per_lane, n_experts);
        const int e1 = min(e0 + per_lane, n_experts);
        int n = 0;
        for (int e = e0; e < e1; ++e) {
            n += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        int p = warp_prefix_inclusive_sum<int>(n) - n;
        for (int e = e0; e < e1; ++e) {
            pair0[e] = p;
            p += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        if (threadIdx.x == WARP_SIZE - 1) {
            npairs = p;
        }
    }
    __syncthreads();

    auto rank = [&](const int i, const int e) { return __popc(tokens[e] & ((1u << (i / n_expert_used)) - 1u)); };

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
            const int e = expert_of(i);
            if (e < 0) {
                continue;
            }
            const int r = rank(i, e);
            int* pair = pairs + (pair0[e] + r / MMQ_FEW_NCOLS) * MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = i;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(__popc(tokens[e]) - r, MMQ_FEW_NCOLS);
            }
        }
        for (int p = npairs + threadIdx.x; p < npairs_max; p += blockDim.x) {
            pairs[p * MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    const int e = expert_of(blockIdx.x);
    const int64_t i0 = ((int64_t)blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (e < 0 || i0 >= ne00) {
        return;
    }
    const int it = blockIdx.x / n_expert_used;
    const float4 xi = *(const float4*)(x + it * s12 + i0);

    const int r = rank(blockIdx.x, e);
    int4* yg = vy + (int64_t(pair0[e] + r / MMQ_FEW_NCOLS) * (ne00 / QK_K) + i0 / QK_K) * MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout>(xi, yg, int(i0 % QK_K), r % MMQ_FEW_NCOLS);
}

template <bool scatter>
void launch_quantize_mmq(const float* x, const int32_t* ids, void* vy, MmqDsLayout ds_layout, int64_t ne00, int64_t s01,
                         int64_t ne0, int64_t nrows, int64_t ne1, int n_routes, cudaStream_t stream) {
    // The rows tend to be the largest dimension, so they are the "x" dimension of the grid.
    const int64_t block_num_y = (ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(unsigned(nrows), unsigned(block_num_y), 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (ds_layout) {
    case MMQ_Q8_1_DS_LAYOUT_D4:
        launch_pdl(quantize_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D4, scatter>, num_blocks, block_size, 0, stream, x, ids,
                   vy, ne00, s01, ne0, int(ne1), n_routes);
        break;
    case MMQ_Q8_1_DS_LAYOUT_DS4:
        launch_pdl(quantize_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_DS4, scatter>, num_blocks, block_size, 0, stream, x, ids,
                   vy, ne00, s01, ne0, int(ne1), n_routes);
        break;
    }
    gpu::check_last_error("quantize_mmq_q8_1");
}

} // namespace

void quantize_row_q8_1(const float* x, void* vy, int64_t ne00, int64_t s01, int64_t ne0, int64_t nrows,
                       cudaStream_t stream) {
    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(unsigned(block_num_x), unsigned(nrows), 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    launch_pdl(quantize_q8_1, num_blocks, block_size, 0, stream, x, vy, ne00, s01, ne0);
    gpu::check_last_error("quantize_row_q8_1");
}

void quantize_mmq_q8_1(const float* x, void* vy, MmqDsLayout ds_layout, int64_t ne00, int64_t s01, int64_t ne0,
                       int64_t nrows, cudaStream_t stream) {
    launch_quantize_mmq<false>(x, nullptr, vy, ds_layout, ne00, s01, ne0, nrows, nrows, 0, stream);
}

void quantize_scatter_mmq_q8_1(const float* x, const int32_t* ids_inv, void* vy, MmqDsLayout ds_layout, int64_t ne00,
                               int64_t stride_token, int64_t ne0, int64_t n_tokens, int64_t nrows_dst, int n_routes,
                               cudaStream_t stream) {
    launch_quantize_mmq<true>(x, ids_inv, vy, ds_layout, ne00, stride_token, ne0, n_tokens, nrows_dst, n_routes,
                              stream);
}

void quantize_mmq_few_q8_1(const float* x, void* vy, MmqDsLayout ds_layout, int64_t ne00, int64_t s01, int64_t ne1,
                           cudaStream_t stream, bool nvfp4_order) {
    if (ne00 % QK_K != 0)
        fatal("quantize_mmq_few_q8_1: {} values per row are not whole units of {}", ne00, QK_K);
    const int64_t block_num_y = (ne00 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(unsigned(AM_PAD(ne1, int64_t(MMQ_FEW_NCOLS))), unsigned(block_num_y), 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    if (nvfp4_order)
        launch_pdl(quantize_mmq_few_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D4, true>, num_blocks, block_size, 0, stream, x, vy,
                   ne00, s01, int(ne1));
    else if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4)
        launch_pdl(quantize_mmq_few_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D4, false>, num_blocks, block_size, 0, stream, x, vy,
                   ne00, s01, int(ne1));
    else
        launch_pdl(quantize_mmq_few_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_DS4, false>, num_blocks, block_size, 0, stream, x,
                   vy, ne00, s01, int(ne1));
    gpu::check_last_error("quantize_mmq_few_q8_1");
}

void quantize_mmq_few_id_q8_1(const float* x, const int32_t* ids, void* vy, int* pairs, MmqDsLayout ds_layout,
                              int64_t ne00, int64_t stride_token, int n_matrices, int n_routes, int n_tokens,
                              int npairs_max, cudaStream_t stream) {
    if (ne00 % QK_K != 0 || n_tokens > 32)
        fatal("quantize_mmq_few_id_q8_1: {} values per row, {} tokens", ne00, n_tokens);
    const int64_t block_num_y = (ne00 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const size_t nbytes_shared = size_t(2 * n_matrices + 1) * sizeof(int);
    const dim3 num_blocks(unsigned(n_tokens * n_routes), unsigned(block_num_y), 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4)
        launch_pdl(quantize_mmq_few_id_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D4>, num_blocks, block_size, nbytes_shared,
                   stream, x, ids, vy, pairs, ne00, stride_token, n_matrices, n_routes, npairs_max);
    else
        launch_pdl(quantize_mmq_few_id_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_DS4>, num_blocks, block_size, nbytes_shared,
                   stream, x, ids, vy, pairs, ne00, stride_token, n_matrices, n_routes, npairs_max);
    gpu::check_last_error("quantize_mmq_few_id_q8_1");
}

} // namespace am::kernels
