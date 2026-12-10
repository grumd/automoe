// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/mmf.cuh and mmf.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA Ampere+, BF16 and F16 weights with fp32 activations, one matrix and no ids. F32 weights are left
// out: ggml multiplies them on TF32 tensor cores, and automoe keeps them in fp32 (ARCHITECTURE.md section 8).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/mmf.cuh"
#include "kernels/float/packed.cuh"
#include "kernels/quant/mma.cuh"

#include <algorithm>

namespace am::kernels {

using namespace mma;

namespace {

constexpr int kPadding = 4; // mmf_get_padding() for NVIDIA

template <typename T, int rows_per_block, int cols_per_block, int nwarps>
__launch_bounds__(WARP_SIZE* nwarps, 1) __global__
    void mul_mat_f_kernel(const typename Packed2<T>::type* __restrict__ x, const float* __restrict__ y,
                          float* __restrict__ dst, const int ncols, const int stride_row, const int stride_col_y,
                          const int stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
    using T2 = typename Packed2<T>::type;
    typedef tile<16, 8, T2> tile_A;
    typedef tile<8, 8, T2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int warp_size = WARP_SIZE;
    constexpr int tile_k_padded = warp_size + kPadding;
    constexpr int ntA = rows_per_block / tile_A::I;
    constexpr int ntB = (cols_per_block + tile_B::I - 1) / tile_B::I;

    const int row0 = blockIdx.x * rows_per_block;

    x += int64_t(row0) * stride_row;

    const float2* y2 = (const float2*)y;

    extern __shared__ char data_mmv[];

    tile_C C[ntA][ntB];

    T2* tile_xy = (T2*)data_mmv + threadIdx.y * (tile_A::I * tile_k_padded);

    for (int col = threadIdx.y * warp_size + threadIdx.x; col < ncols; col += nwarps * warp_size) {
        tile_A A[ntA][warp_size / tile_A::J];
#pragma unroll
        for (int itA = 0; itA < ntA; ++itA) {
            ggml_cuda_syncwarp();
#pragma unroll
            for (int i = 0; i < tile_A::I; ++i)
                tile_xy[i * tile_k_padded + threadIdx.x] = x[(itA * tile_A::I + i) * stride_row + col];
            ggml_cuda_syncwarp();
#pragma unroll
            for (int k0 = 0; k0 < warp_size; k0 += tile_A::J)
                load_ldmatrix(A[itA][k0 / tile_A::J], tile_xy + k0, tile_k_padded);
        }

#pragma unroll
        for (int itB = 0; itB < ntB; ++itB) {
            ggml_cuda_syncwarp();
#pragma unroll
            for (int j0 = 0; j0 < tile_B::I; ++j0) {
                const int j = j0 + itB * tile_B::I;

                const float2 tmp = j < cols_per_block ? y2[j * stride_col_y + col] : make_float2(0.0f, 0.0f);
                tile_xy[j0 * tile_k_padded + threadIdx.x] = Packed2<T>::of(tmp.x, tmp.y);
            }
            ggml_cuda_syncwarp();
#pragma unroll
            for (int k0 = 0; k0 < warp_size; k0 += tile_B::J) {
                tile_B B;
                load_ldmatrix(B, tile_xy + k0, tile_k_padded);
#pragma unroll
                for (int itA = 0; itA < ntA; ++itA)
                    mma::mma(C[itA][itB], A[itA][k0 / tile_B::J], B);
            }
        }
    }

    float* buf_iw = (float*)data_mmv;
    constexpr int kiw = nwarps * rows_per_block + kPadding;

    if (nwarps > 1)
        __syncthreads();
    else
        ggml_cuda_syncwarp();
#pragma unroll
    for (int itB = 0; itB < ntB; ++itB) {
#pragma unroll
        for (int itA = 0; itA < ntA; ++itA) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int i = threadIdx.y * rows_per_block + itA * tile_C::I + tile_C::get_i(l);
                const int j = itB * tile_C::J + tile_C::get_j(l);
                buf_iw[j * kiw + i] = C[itA][itB].x[l];
            }
        }
    }

    if (nwarps > 1)
        __syncthreads();
    else
        ggml_cuda_syncwarp();

#pragma unroll
    for (int j0 = 0; j0 < cols_per_block; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j0 + nwarps > cols_per_block && j >= cols_per_block)
            return;

        float sum[rows_per_block / warp_size] = {0.0f};
        static_assert((rows_per_block % warp_size) == 0, "rows_per_block must be a multiple of warp_size.");
#pragma unroll
        for (int i0 = 0; i0 < nwarps * rows_per_block; i0 += rows_per_block) {
#pragma unroll
            for (int i1 = 0; i1 < int(sizeof(sum) / sizeof(sum[0])); ++i1) {
                const int i = i0 + i1 * warp_size + threadIdx.x;

                sum[i1] += buf_iw[j * kiw + i];
            }
        }

#pragma unroll
        for (int i0 = 0; i0 < int(sizeof(sum) / sizeof(sum[0])); ++i0)
            dst[j * stride_col_dst + row0 + i0 * warp_size + threadIdx.x] = sum[i0];
    }
#else
    (void)x, (void)y, (void)dst, (void)ncols, (void)stride_row, (void)stride_col_y, (void)stride_col_dst;
    NO_DEVICE_CODE;
#endif
}

template <typename T, int cols_per_block>
void launch(const MmfArgs& a, cudaStream_t stream) {
    constexpr int rows_per_block = MMF_ROWS_PER_BLOCK;
    constexpr int warp_size = WARP_SIZE;
    const int64_t ncols_x = a.ncols_x / 2; // in bf16 pairs

    // The warp count with the fewest iterations over a row, smallest first.
    int64_t nwarps_best = 1;
    int64_t niter_best = (ncols_x + warp_size * 2 - 1) / (warp_size * 2);
    for (int64_t nwarps = 2; nwarps <= 256 / warp_size; nwarps++) {
        const int64_t niter = (ncols_x + nwarps * warp_size * 2 - 1) / (nwarps * warp_size * 2);
        if (niter < niter_best) {
            niter_best = niter;
            nwarps_best = nwarps;
        }
    }

    constexpr int tile_a_rows = tile<16, 8, nv_bfloat162>::I;
    constexpr int tile_b_rows = tile<8, 8, nv_bfloat162>::I;
    const int nbytes_shared_iter = int(nwarps_best) * tile_a_rows * (warp_size + kPadding) * 4;
    const int nbytes_shared_combine =
        AM_PAD(cols_per_block, tile_b_rows) * (int(nwarps_best) * rows_per_block + kPadding) * 4;
    const int nbytes_shared_total = std::max(nbytes_shared_iter, nbytes_shared_combine);

    const dim3 block_nums(unsigned(a.nrows_x / rows_per_block), 1, 1);
    const dim3 block_dims(warp_size, unsigned(nwarps_best), 1);
    const auto* x = static_cast<const typename Packed2<T>::type*>(a.x);
    const auto go = [&]<int nwarps>() {
        mul_mat_f_kernel<T, rows_per_block, cols_per_block, nwarps>
            <<<block_nums, block_dims, nbytes_shared_total, stream>>>(
                x, a.y, a.dst, int(ncols_x), int(a.stride_row_x / 2), int(a.stride_col_y / 2), int(a.stride_col_dst));
    };
    switch (nwarps_best) {
    case 1:
        go.template operator()<1>();
        break;
    case 2:
        go.template operator()<2>();
        break;
    case 3:
        go.template operator()<3>();
        break;
    case 4:
        go.template operator()<4>();
        break;
    case 5:
        go.template operator()<5>();
        break;
    case 6:
        go.template operator()<6>();
        break;
    case 7:
        go.template operator()<7>();
        break;
    case 8:
        go.template operator()<8>();
        break;
    default:
        fatal("mul_mat_f: bad warp count {}", nwarps_best);
    }
}

template <typename T, int... cols>
void switch_cols(const MmfArgs& a, cudaStream_t stream, std::integer_sequence<int, cols...>) {
    const bool found = ((a.ncols_dst == cols + 1 ? (launch<T, cols + 1>(a, stream), true) : false) || ...);
    if (!found)
        fatal("mul_mat_f: {} tokens", a.ncols_dst);
}

} // namespace

bool mmf_fits(int64_t n_in, int64_t n_out, int64_t n_tokens) {
    return n_in % (2 * WARP_SIZE) == 0 && n_out % MMF_ROWS_PER_BLOCK == 0 && n_tokens <= MMF_MAX_COLS;
}

void mul_mat_f(const MmfArgs& a, cudaStream_t stream) {
    switch (a.type) {
    case QuantType::BF16:
        switch_cols<nv_bfloat16>(a, stream, std::make_integer_sequence<int, MMF_MAX_COLS>{});
        break;
    case QuantType::F16:
        switch_cols<__half>(a, stream, std::make_integer_sequence<int, MMF_MAX_COLS>{});
        break;
    default:
        fatal("mul_mat_f: unsupported type");
    }
    gpu::check_last_error("mul_mat_f");
}

} // namespace am::kernels
