// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/quantize.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "kernels/quant/quantize.cuh"

#include "gpu/device.h"

namespace am::kernels {

namespace {

__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1) __global__
    void quantize_q8_1(const float* __restrict__ x, void* __restrict__ vy, const int64_t ne00, const int64_t s01,
                       const int64_t ne0) {
    const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.y;
    const int64_t i_cont = i1 * ne0 + i0;

    block_q8_1* y = (block_q8_1*)vy;

    const int64_t ib = i_cont / QK8_1;  // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = i0 < ne00 ? x[i1 * s01 + i0] : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int)q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}

// scatter: one grid row per token, quantized once and written to all of the token's compact rows.
template <MmqDsLayout ds_layout, bool scatter>
__global__ void quantize_mmq_q8_1_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                         void* __restrict__ vy, const int64_t ne00, const int64_t s01,
                                         const int64_t ne0, const int ne1, const int n_routes) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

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

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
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

        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                y[ib].d2s6[2 + iqs / 16] = sum;
                if (iqs % 64 == 0) {
                    y[ib].d2s6[iqs / 64] = d;
                }
            }
        } else if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs / 32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs / 32] = d;
            }
        }
    }
}

template <bool scatter>
void launch_quantize_mmq(const float* x, const int32_t* ids, void* vy, MmqDsLayout ds_layout, int64_t ne00,
                         int64_t s01, int64_t ne0, int64_t nrows, int64_t ne1, int n_routes, cudaStream_t stream) {
    // The rows tend to be the largest dimension, so they are the "x" dimension of the grid.
    const int64_t block_num_y = (ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(unsigned(nrows), unsigned(block_num_y), 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (ds_layout) {
    case MMQ_Q8_1_DS_LAYOUT_D4:
        quantize_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D4, scatter>
            <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, ne0, int(ne1), n_routes);
        break;
    case MMQ_Q8_1_DS_LAYOUT_DS4:
        quantize_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_DS4, scatter>
            <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, ne0, int(ne1), n_routes);
        break;
    case MMQ_Q8_1_DS_LAYOUT_D2S6:
        quantize_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6, scatter>
            <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, ne0, int(ne1), n_routes);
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
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, ne0);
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

} // namespace am::kernels
