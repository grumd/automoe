// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mmvf.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA, F32 and BF16 weights with fp32 activations, one matrix and no ids. Changes: no fusion, no PDL,
// no F16 or FP8 weights, no BF16 activations; a multi-row variant (rows > 1, below) is automoe's own.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/mmvf.cuh"
#include "kernels/quant/common.cuh"

#include <algorithm>

namespace am::kernels {

namespace {

// One block per `rows` rows. With rows == 1 this is ggml's kernel, reduction included. With more rows, the rows share
// each load of y, which is what limits the one-row kernel past a few tokens; the warps' partial sums then meet in
// shared memory in one step.
template <typename T, int ncols_dst, int block_size, int rows>
__global__ void mul_mat_vec_f_kernel(const T* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst,
                                     const int ncols2, const int64_t stride_row, const int64_t stride_col_y2,
                                     const int64_t stride_col_dst, const int nrows) {
    const int row0 = blockIdx.x * rows;
    const int tid = threadIdx.x;
    constexpr int warp_size = WARP_SIZE;

    extern __shared__ char data_mmv[];
    float* buf_iw = (float*)data_mmv;

    if (rows == 1 && block_size > warp_size) {
        if (tid < warp_size)
            buf_iw[tid] = 0.0f;
        __syncthreads();
    }

    // Rows past the matrix (multi-row tail) read its last row and are not written.
    const T* xr[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r)
        xr[r] = x + int64_t(min(row0 + r, nrows - 1)) * stride_row;

    float sumf[rows][ncols_dst] = {};

    const float2* y2 = (const float2*)y;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        float2 tmpx[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if constexpr (std::is_same_v<T, float>) {
                tmpx[r] = ((const float2*)xr[r])[col2];
            } else {
                static_assert(std::is_same_v<T, nv_bfloat16>, "unsupported type");
                const nv_bfloat162 b = ((const nv_bfloat162*)xr[r])[col2];
                tmpx[r] = make_float2(float(b.x), float(b.y));
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 tmpy = y2[j * stride_col_y2 + col2];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                sumf[r][j] += tmpx[r].x * tmpy.x;
                sumf[r][j] += tmpx[r].y * tmpy.y;
            }
        }
    }

    if constexpr (rows == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[0][j] = warp_reduce_sum<warp_size>(sumf[0][j]);

            if (block_size > warp_size) {
                // one write per warp
                if (tid % warp_size == 0)
                    buf_iw[tid / warp_size] = sumf[0][j];
                __syncthreads();
                if (tid < warp_size) {
                    sumf[0][j] = buf_iw[tid];
                    sumf[0][j] = warp_reduce_sum<warp_size>(sumf[0][j]);
                }
                if (j < ncols_dst)
                    __syncthreads();
            }
        }

        if (tid >= ncols_dst)
            return;

        dst[tid * stride_col_dst + row0] = sumf[0][tid];
    } else {
        constexpr int n_sums = rows * ncols_dst;
        const int warp = tid / warp_size;
        float (&sums)[n_sums] = reinterpret_cast<float (&)[n_sums]>(sumf);
        // Step-major, so that the shuffles of all sums overlap.
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1)
#pragma unroll
            for (int k = 0; k < n_sums; ++k)
                sums[k] += ggml_cuda_shfl_xor(sums[k], offset);
        if (tid % warp_size == 0) {
#pragma unroll
            for (int k = 0; k < n_sums; ++k)
                buf_iw[warp * n_sums + k] = sums[k];
        }
        __syncthreads();
        for (int k = tid; k < n_sums; k += block_size) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < block_size / warp_size; ++w)
                s += buf_iw[w * n_sums + k];
            const int r = k / ncols_dst, j = k % ncols_dst;
            if (row0 + r < nrows)
                dst[j * stride_col_dst + row0 + r] = s;
        }
    }
}

template <typename T, int ncols_dst, int rows>
void launch(const MmvfArgs& a, cudaStream_t stream) {
    // The block size with the fewest iterations over a row, smallest first (ggml's choice for NVIDIA).
    constexpr int warp_size = WARP_SIZE;
    int64_t block_size_best = warp_size;
    int64_t niter_best = (a.ncols_x + 2 * warp_size - 1) / (2 * warp_size);
    for (int64_t block_size = 2 * warp_size; block_size <= 256; block_size += warp_size) {
        const int64_t niter = (a.ncols_x + 2 * block_size - 1) / (2 * block_size);
        if (niter < niter_best) {
            niter_best = niter;
            block_size_best = block_size;
        }
    }

    const int nbytes_shared = int(std::max<int64_t>(warp_size, block_size_best / warp_size * rows * ncols_dst)) * 4;
    const dim3 block_nums(unsigned((a.nrows_x + rows - 1) / rows), 1, 1);
    const dim3 block_dims(unsigned(block_size_best), 1, 1);
    const T* x = static_cast<const T*>(a.x);
    const int ncols2 = int(a.ncols_x / 2);
    const auto go = [&]<int block_size>() {
        mul_mat_vec_f_kernel<T, ncols_dst, block_size, rows><<<block_nums, block_dims, nbytes_shared, stream>>>(
            x, a.y, a.dst, ncols2, a.stride_row_x, a.stride_col_y / 2, a.stride_col_dst, int(a.nrows_x));
    };
    switch (block_size_best) {
    case 32:
        go.template operator()<32>();
        break;
    case 64:
        go.template operator()<64>();
        break;
    case 96:
        go.template operator()<96>();
        break;
    case 128:
        go.template operator()<128>();
        break;
    case 160:
        go.template operator()<160>();
        break;
    case 192:
        go.template operator()<192>();
        break;
    case 224:
        go.template operator()<224>();
        break;
    case 256:
        go.template operator()<256>();
        break;
    default:
        fatal("mul_mat_vec_f: bad block size {}", block_size_best);
    }
}

template <typename T, int rows, int... cols>
void switch_ncols(const MmvfArgs& a, cudaStream_t stream, std::integer_sequence<int, cols...>) {
    const bool found = ((a.ncols_dst == cols + 1 ? (launch<T, cols + 1, rows>(a, stream), true) : false) || ...);
    if (!found)
        fatal("mul_mat_vec_f: {} tokens", a.ncols_dst);
}

template <typename T>
void switch_rows(const MmvfArgs& a, cudaStream_t stream) {
    if (a.multi_row)
        switch_ncols<T, MMVF_MULTI_ROWS>(a, stream, std::make_integer_sequence<int, MMVF_MULTI_MAX_BATCH_SIZE>{});
    else
        switch_ncols<T, 1>(a, stream, std::make_integer_sequence<int, MMVF_MAX_BATCH_SIZE>{});
}

} // namespace

void mul_mat_vec_f(const MmvfArgs& a, cudaStream_t stream) {
    switch (a.type) {
    case QuantType::F32:
        switch_rows<float>(a, stream);
        break;
    case QuantType::BF16:
        switch_rows<nv_bfloat16>(a, stream);
        break;
    default:
        fatal("mul_mat_vec_f: unsupported type");
    }
    gpu::check_last_error("mul_mat_vec_f");
}

} // namespace am::kernels
