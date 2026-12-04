#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/mmq-load-tiles.cuh and mmq-vec-dot.cuh. MIT license, Copyright (c) 2023-2026 The ggml
// authors. Trimmed to NVIDIA SM 6.1+ and the quant types of quant_types.h; the fused gate/up path is dropped.
//
// Per type: load_tiles copies a tile of weights to shared memory, vec_dot_dp4a (SM < 7.5) and vec_dot_mma
// (SM >= 7.5) multiply it with a tile of activations. Each function knows its type's shared memory layout.

#include "kernels/quant/mma.cuh"
#include "kernels/quant/mmq_common.cuh"
#include "kernels/quant/vecdotq.cuh"

namespace am::kernels {

using namespace am::kernels::mma;

// ---- Q8_0
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q8_0(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

#ifdef TURING_MMA_AVAILABLE
    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_tile + 2 * MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0;
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + txs.qs);
#endif

    // MMQ_ITER_K / (4 * QR8_0) == 64 required. but NV has only 32 threads per warp
    constexpr int threads_per_row = 32;
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI8_0;
    const int kqsx = txi % QI8_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q8_0* bxi = mmq_x_row<block_q8_0>(x, kbx0, i, stride) + kbx;

#ifdef TURING_MMA_AVAILABLE
        x_qs[i * sram_stride + 0 + txi] = get_int_b2(bxi[0].qs, kqsx);
        x_qs[i * sram_stride + MMQ_TILE_NE_K + txi] = get_int_b2(bxi[MMQ_TILE_NE_K / QI8_0].qs, kqsx);
#else
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + 0 + txi] = get_int_b2(bxi[0].qs, kqsx);
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + MMQ_TILE_NE_K + txi] = get_int_b2(bxi[MMQ_TILE_NE_K / QI8_0].qs, kqsx);
#endif
    }

    constexpr int blocks_per_tile_x_row = 2 * MMQ_TILE_NE_K / QI8_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q8_0* bxi = mmq_x_row<block_q8_0>(x, kbx0, i, stride) + kbxd;

#ifdef TURING_MMA_AVAILABLE
        x_df[i * sram_stride + kbxd] = bxi->d;
#else
        x_df[i * (2 * MMQ_TILE_NE_K / QI8_0) + i / (QI8_0 / 2) + kbxd] = bxi->d;
#endif
    }
}

// ---------------------------------------------------------------------------------------------

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q8_0_q8_1_dp4a(const int* __restrict__ x, const int* __restrict__ y,
                                                                  float* __restrict__ sum, const int k00) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0;
    const int* x_qs = (const int*)x;
    const float* x_df = (const float*)x_qs + txs.qs;
    const int* y_qs = (const int*)y + 4;
    const float* y_df = (const float*)y;

    // #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += VDR_Q8_0_Q8_1_MMQ) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                sum[j0 / nwarps * I / warp_size + i0 / warp_size] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMQ>(
                    &x_qs[i * (2 * MMQ_TILE_NE_K + 1) + k0], &y_qs[j * MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K],
                    x_df[i * (2 * MMQ_TILE_NE_K / QI8_0) + i / (QI8_0 / 2) + k0 / QI8_0],
                    y_df[j * MMQ_TILE_Y_K + (k0 / QI8_1) % (MMQ_TILE_NE_K / QI8_1)]);
            }
        }
    }
}

template <QuantType type, int J, bool fallback, MmqDsLayout ds_layout>
static __device__ __forceinline__ void mmq_vec_dot_q8_0_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y,
                                                                 float* __restrict__ sum, const int k00) {
    typedef tile<16, 8, int> tile_A;
    typedef tile<8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    constexpr int rows_per_warp = mmq_get_config(type, J, fallback).rows_per_warp();
    constexpr int ntx = rows_per_warp / tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int* x_qs = (const int*)x;
    const float* x_df = (const float*)x_qs + 2 * MMQ_TILE_NE_K;
    const int* y_qs = (const int*)y + 4;
    const float* y_df = (const float*)y;
    const half2* y_ds = (const half2*)y;

    tile_A A[ntx][MMQ_TILE_NE_K / QI8_0];
    float dA[ntx][tile_C::ne / 2][MMQ_TILE_NE_K / QI8_0];

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01 / QI8_0], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01 / QI8_0] = x_df[i * sram_stride + k0 / QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne / 2];

            load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j * MMQ_TILE_Y_K + k01 / QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma::mma(C, A[n][k01 / QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += C.x[l] * dA[n][l / 2][k01 / QI8_0] * dB[l % 2];
                }
            }
        }
    }
}

// ---- Q4_K, Q5_K
static __device__ __forceinline__ int unpack_scales_q45_K(const int* scales, const int ksc) {
    // scale arrangement after the following two lines:
    //   - ksc == 0: sc0, sc1, sc2, sc3
    //   - ksc == 1: sc4, sc5, sc6, sc7
    //   - ksc == 2:  m0,  m1,  m2,  m3
    //   - ksc == 3:  m4,  m5,  m6,  m7
    return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) | // lower 4 bits
           ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);                         // upper 2 bits
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q4_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

#ifdef TURING_MMA_AVAILABLE
    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + 2 * MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q4_K;
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + txs.qs);
    int* x_sc = (int*)(x_dm + txs.dm);
#endif

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K* bxi = mmq_x_row<block_q4_K>(x, kbx0, i, stride);
        const int qs0 = get_int_b4(bxi->qs, txi);

#ifdef TURING_MMA_AVAILABLE
        x_qs[i * sram_stride + 16 * (txi / 8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i * sram_stride + 16 * (txi / 8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
#else
        x_qs[i * (MMQ_TILE_NE_K + 1) + txi] = qs0;
#endif
    }

#ifdef TURING_MMA_AVAILABLE
    constexpr int rows_per_warp = warp_size / 2;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / 2) % I;
        {
            if (fallback) {
                i = min(i, i_max);
            }

            const block_q4_K* bxi = mmq_x_row<block_q4_K>(x, kbx0, i, stride);

            const int* scales = (const int*)bxi->scales;
            const int ksc = threadIdx.x % 2;

            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int m32 = unpack_scales_q45_K(scales, ksc + 2);

            const uint8_t* sc8 = (const uint8_t*)&sc32;
            const uint8_t* m8 = (const uint8_t*)&m32;

            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i * sram_stride + sizeof(int) * ksc + l] = dm * make_half2(sc8[l], m8[l]);
            }
        }
    }
#else
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size) {
        int i = (i0 + threadIdx.y * warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K* bxi = mmq_x_row<block_q4_K>(x, kbx0, i, stride);

        x_dm[i] = bxi->dm;
    }
    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K / 8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K* bxi =
            mmq_x_row<block_q4_K>(x, kbx0, i, stride) + (threadIdx.x % (MMQ_TILE_NE_K / 8)) / (QI4_K / 8);

        const int* scales = (const int*)bxi->scales;

        const int ksc = threadIdx.x % (MMQ_TILE_NE_K / 8);
        const int scales8 = unpack_scales_q45_K(scales, ksc);

        x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + ksc] = scales8;
    }
#endif
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q5_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

#ifdef TURING_MMA_AVAILABLE
    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + MMQ_TILE_NE_K * 2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q5_K;
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + txs.qs);
    int* x_sc = (int*)(x_dm + txs.dm);
#endif

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K* bxi = mmq_x_row<block_q5_K>(x, kbx0, i, stride);
        const int ky = QR5_K * txi;

        const int ql = get_int_b4(bxi->qs, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_b4(bxi->qh, txi % (QI5_K / 4));
        const int qh0 = ((qh >> (2 * (txi / (QI5_K / 4)) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (txi / (QI5_K / 4)) + 1)) << 4) & 0x10101010;

        const int kq0 = ky - ky % (QI5_K / 2) + txi % (QI5_K / 4) + 0;
        const int kq1 = ky - ky % (QI5_K / 2) + txi % (QI5_K / 4) + QI5_K / 4;

#ifdef TURING_MMA_AVAILABLE
        x_qs[i * sram_stride + kq0] = ql0 | qh0;
        x_qs[i * sram_stride + kq1] = ql1 | qh1;
#else
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kq0] = ql0 | qh0;
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kq1] = ql1 | qh1;
#endif
    }

#ifdef TURING_MMA_AVAILABLE
    constexpr int rows_per_warp = warp_size / 2;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / 2) % I;
        {
            if (fallback) {
                i = min(i, i_max);
            }

            const block_q5_K* bxi = mmq_x_row<block_q5_K>(x, kbx0, i, stride);

            const int* scales = (const int*)bxi->scales;
            const int ksc = threadIdx.x % 2;

            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int m32 = unpack_scales_q45_K(scales, ksc + 2);

            const uint8_t* sc8 = (const uint8_t*)&sc32;
            const uint8_t* m8 = (const uint8_t*)&m32;

            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i * sram_stride + sizeof(int) * ksc + l] = dm * make_half2(sc8[l], m8[l]);
            }
        }
    }
#else
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size) {
        int i = (i0 + threadIdx.y * warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K* bxi = mmq_x_row<block_q5_K>(x, kbx0, i, stride);

        x_dm[i] = bxi->dm;
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K / 8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K* bxi = mmq_x_row<block_q5_K>(x, kbx0, i, stride);

        const int* scales = (const int*)bxi->scales;

        const int ksc = threadIdx.x % (MMQ_TILE_NE_K / 8);
        const int scales8 = unpack_scales_q45_K(scales, ksc);

        x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + ksc] = scales8;
    }
#endif
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q6_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

#ifdef TURING_MMA_AVAILABLE
    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q6_K);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);
    int* x_sc = (int*)(x_df + MMQ_TILE_NE_K / QI6_K);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q6_K;
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + txs.qs);
    int* x_sc = (int*)(x_df + txs.dm);
#endif

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR6_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K* bxi = mmq_x_row<block_q6_K>(x, kbx0, i, stride);

        const int ql = get_int_b2(bxi->ql, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_b2(bxi->qh, (QI6_K / 4) * (txi / (QI6_K / 2)) + txi % (QI6_K / 4));
        const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
        const int qh1 = (qh >> ((txi & 0x08) >> 2)) & 0x30303030;

        const int kq0 = 2 * txi - txi % (QI6_K / 2) + 0;
        const int kq1 = 2 * txi - txi % (QI6_K / 2) + QI6_K / 2;

#ifdef TURING_MMA_AVAILABLE
        x_qs[i * sram_stride + kq0] = __vsub4(ql0 | qh0, 0x20202020);
        x_qs[i * sram_stride + kq1] = __vsub4(ql1 | qh1, 0x20202020);
#else
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kq0] = __vsub4(ql0 | qh0, 0x20202020);
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kq1] = __vsub4(ql1 | qh1, 0x20202020);
#endif
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size) {
        int i = (i0 + threadIdx.y * warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K* bxi = mmq_x_row<block_q6_K>(x, kbx0, i, stride);

#ifdef TURING_MMA_AVAILABLE
        x_df[i * sram_stride] = bxi->d;
#else
        x_df[i * (MMQ_TILE_NE_K / QI6_K) + i / QI6_K] = bxi->d;
#endif
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K / 8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K* bxi = mmq_x_row<block_q6_K>(x, kbx0, i, stride) + (threadIdx.x % (MMQ_TILE_NE_K / 8)) / 4;

#ifdef TURING_MMA_AVAILABLE
        x_sc[i * sram_stride + threadIdx.x % 4] = get_int_b2(bxi->scales, threadIdx.x % (MMQ_TILE_NE_K / 8));
#else
        x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + threadIdx.x % (MMQ_TILE_NE_K / 8)] =
            get_int_b2(bxi->scales, threadIdx.x % (QI6_K / 8));
#endif
    }
}

// ---------------------------------------------------------------------------------------------

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q8_1_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y,
                                                                 float* __restrict__ sum, const int k00) {
    typedef tile<16, 8, int> tile_A;
    typedef tile<8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    constexpr int rows_per_warp = mmq_get_config(type, J, fallback).rows_per_warp();
    constexpr int ntx = rows_per_warp / tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int* x_qs = (const int*)x;
    const half2* x_dm = (const half2*)x_qs + 2 * MMQ_TILE_NE_K;
    const int* y_qs = (const int*)y + 4;
    const half2* y_dm = (const half2*)y;

    tile_A A[ntx][MMQ_TILE_NE_K / QI8_1];
    float2 dmA[ntx][tile_C::ne / 2][MMQ_TILE_NE_K / QI8_1];

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01 / QI8_1], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01 / QI8_1] = __half22float2(x_dm[i * sram_stride + k0 / QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B B;
            float2 dsB[tile_C::ne / 2];

            load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma::mma(C, A[n][k01 / QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += dmA[n][l / 2][k01 / QI8_1].x * dsB[l % 2].x * C.x[l];
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += dmA[n][l / 2][k01 / QI8_1].y * dsB[l % 2].y;
                }
            }
        }
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q4_K_q8_1_dp4a(const int* __restrict__ x, const int* __restrict__ y,
                                                                  float* __restrict__ sum, const int k00) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q4_K;
    const int* x_qs = (const int*)x;
    const half2* x_dm = (const half2*)x_qs + txs.qs;
    const int* x_sc = (const int*)x_dm + txs.dm;
    const int* y_qs = (const int*)y + 4;
    const half2* y_ds = (const half2*)y;

    // #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR4_K * VDR_Q4_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const uint8_t* sc = (const uint8_t*)&x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + k0 / 32] + 2 * (k01 / 16);

                sum[j0 / nwarps * I / warp_size + i0 / warp_size] +=
                    vec_dot_q4_K_q8_1_impl_mmq(&x_qs[i * (MMQ_TILE_NE_K + 1) + k0 / 2], &y_qs[j * MMQ_TILE_Y_K + k01],
                                               sc, sc + 8, x_dm[i], &y_ds[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }
        }
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q5_K_q8_1_dp4a(const int* __restrict__ x, const int* __restrict__ y,
                                                                  float* __restrict__ sum, const int k00) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q5_K;
    const int* x_qs = (const int*)x;
    const half2* x_dm = (const half2*)x_qs + txs.qs;
    const int* x_sc = (const int*)x_dm + txs.dm;
    const int* y_qs = (const int*)y + 4;
    const half2* y_ds = (const half2*)y;

    // #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR5_K * VDR_Q5_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const uint8_t* sc =
                    ((const uint8_t*)&x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + k00 / 32]) + 2 * (k01 / 16);

                sum[j0 / nwarps * I / warp_size + i0 / warp_size] += vec_dot_q5_K_q8_1_impl_mmq(
                    &x_qs[i * (QR5_K * MMQ_TILE_NE_K + 1) + k0], &y_qs[j * MMQ_TILE_Y_K + k01], sc, sc + 8, x_dm[i],
                    &y_ds[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }
        }
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q6_K_q8_1_dp4a(const int* __restrict__ x, const int* __restrict__ y,
                                                                  float* __restrict__ sum, const int k00) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q6_K;
    const int* x_qs = (const int*)x;
    const float* x_df = (const float*)x_qs + txs.qs;
    const int* x_sc = (const int*)x_df + txs.dm;
    const int* y_qs = (const int*)y + 4;
    const float* y_df = (const float*)y;

    // #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR6_K * VDR_Q6_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const int8_t* sc = ((const int8_t*)&x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + k0 / 16]);

                sum[j0 / nwarps * I / warp_size + i0 / warp_size] += vec_dot_q6_K_q8_1_impl_mmq(
                    &x_qs[i * (QR6_K * MMQ_TILE_NE_K + 1) + k0], &y_qs[j * MMQ_TILE_Y_K + k01], sc,
                    x_df[i * (MMQ_TILE_NE_K / QI6_K) + i / QI6_K], &y_df[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }
        }
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q6_K_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y,
                                                                 float* __restrict__ sum, const int k00) {
#ifdef TURING_MMA_AVAILABLE

    typedef tile<16, 4, int> tile_A;
    typedef tile<8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q6_K);
    constexpr int rows_per_warp = mmq_get_config(type, J, fallback).rows_per_warp();
    constexpr int ntx = rows_per_warp / tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int* x_qs = (const int*)x;
    const float* x_df = (const float*)x_qs + MMQ_TILE_NE_K * 2;
    const int* x_sc = (const int*)x_df + MMQ_TILE_NE_K / QI6_K;
    const int* y_qs = (const int*)y + 4;
    const float* y_df = (const float*)y;

    const int i0 = (threadIdx.y / ntx) * (ntx * tile_A::I);

    tile_A A[ntx][8];
    int scA[ntx][tile_C::ne / 2][8];
    float dA[ntx][tile_C::ne / 2];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01 / 4 + 0], x_qs + (i0 + n * tile_A::I) * sram_stride + (k0 + 0), sram_stride);
            load_ldmatrix(A[n][k01 / 4 + 1], x_qs + (i0 + n * tile_A::I) * sram_stride + (k0 + tile_A::J), sram_stride);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
            const int k0 = k00 + k01;

#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);

                const int sc_packed = x_sc[i * sram_stride + k0 / 16];
                const int8_t* sc = (const int8_t*)&sc_packed;

#pragma unroll
                for (int ksc = 0; ksc < sizeof(int); ++ksc) {
                    scA[n][l][k01 / 4 + ksc] = sc[ksc];
                }
            }
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);

            dA[n][l] = x_df[i * sram_stride];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        float tmp[ntx][tile_C::ne] = {{0.0f}};

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne / 2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0 * MMQ_TILE_Y_K + 0 + k01, MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0 * MMQ_TILE_Y_K + tile_B::J + k01, MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma::mma(C[0], A[n][k01 / 4 + 0], B[0]);
                mma::mma(C[1], A[n][k01 / 4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    tmp[n][l] +=
                        (C[0].x[l] * scA[n][l / 2][k01 / 4 + 0] + C[1].x[l] * scA[n][l / 2][k01 / 4 + 1]) * dB[l % 2];
                }
            }
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                sum[(j0 / tile_C::J + n) * tile_C::ne + l] += tmp[n][l] * dA[n][l / 2];
            }
        }
    }
#else
    (void)x, (void)y, (void)sum, (void)k00;
    NO_DEVICE_CODE;
#endif
}

} // namespace am::kernels
