#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/mmq-load-tiles.cuh and mmq-vec-dot.cuh. MIT license, Copyright (c) 2023-2026 The ggml
// authors. Trimmed to NVIDIA SM 7.5+ (int8 tensor cores) and the quant types of quant_types.h; the fused gate/up
// path is dropped.
//
// Per type: load_tiles copies a tile of weights to shared memory, vec_dot_mma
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

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_tile + 2 * MMQ_TILE_NE_K);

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

        x_qs[i * sram_stride + 0 + txi] = get_int_b2(bxi[0].qs, kqsx);
        x_qs[i * sram_stride + MMQ_TILE_NE_K + txi] = get_int_b2(bxi[MMQ_TILE_NE_K / QI8_0].qs, kqsx);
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

        x_df[i * sram_stride + kbxd] = bxi->d;
    }
}

// ---------------------------------------------------------------------------------------------

// ---- Q4_0
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q4_0(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI4_0;
    const int kqsx = txi % QI4_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_0* bxi = mmq_x_row<block_q4_0>(x, kbx0, i, stride) + kbx;
        const int qs0 = get_int_b2(bxi->qs, kqsx);

        x_qs[i * sram_stride + kbx * (2 * QI4_0) + kqsx + 0] = __vsub4((qs0 >> 0) & 0x0F0F0F0F, 0x08080808);
        x_qs[i * sram_stride + kbx * (2 * QI4_0) + kqsx + QI4_0] = __vsub4((qs0 >> 4) & 0x0F0F0F0F, 0x08080808);
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_0* bxi = mmq_x_row<block_q4_0>(x, kbx0, i, stride) + kbxd;

        x_df[i * sram_stride + kbxd] = bxi->d;
    }
}

// ---- Q4_1
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q4_1(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_1);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI4_1;
    const int kqsx = txi % QI4_1;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_1* bxi = mmq_x_row<block_q4_1>(x, kbx0, i, stride) + kbx;
        const int qs0 = get_int_b4(bxi->qs, kqsx);

        x_qs[i * sram_stride + kbx * (2 * QI4_1) + kqsx + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i * sram_stride + kbx * (2 * QI4_1) + kqsx + QI4_1] = (qs0 >> 4) & 0x0F0F0F0F;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_1;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_1* bxi = mmq_x_row<block_q4_1>(x, kbx0, i, stride) + kbxd;

        x_dm[i * sram_stride + kbxd] = bxi->dm;
    }
}

// ---- Q5_0
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q5_0(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI5_0;
    const int kqsx = txi % QI5_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_0* bxi = mmq_x_row<block_q5_0>(x, kbx0, i, stride) + kbx;

        const int ql = get_int_b2(bxi->qs, kqsx);
        const int qh = get_int_b2(bxi->qh, 0) >> (4 * kqsx);

        int qs0 = (ql >> 0) & 0x0F0F0F0F;
        qs0 |= (qh << 4) & 0x00000010;  // 0 ->  4
        qs0 |= (qh << 11) & 0x00001000; // 1 -> 12
        qs0 |= (qh << 18) & 0x00100000; // 2 -> 20
        qs0 |= (qh << 25) & 0x10000000; // 3 -> 28
        qs0 = __vsub4(qs0, 0x10101010); // subtract 16

        int qs1 = (ql >> 4) & 0x0F0F0F0F;
        qs1 |= (qh >> 12) & 0x00000010; // 16 ->  4
        qs1 |= (qh >> 5) & 0x00001000;  // 17 -> 12
        qs1 |= (qh << 2) & 0x00100000;  // 18 -> 20
        qs1 |= (qh << 9) & 0x10000000;  // 19 -> 28
        qs1 = __vsub4(qs1, 0x10101010); // subtract 16

        x_qs[i * sram_stride + kbx * (2 * QI5_0) + kqsx + 0] = qs0;
        x_qs[i * sram_stride + kbx * (2 * QI5_0) + kqsx + QI5_0] = qs1;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_0* bxi = mmq_x_row<block_q5_0>(x, kbx0, i, stride) + kbxd;

        x_df[i * sram_stride + kbxd] = bxi->d;
    }
}

// ---- Q5_1
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q5_1(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_1);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI5_1;
    const int kqsx = txi % QI5_1;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_1* bxi = mmq_x_row<block_q5_1>(x, kbx0, i, stride) + kbx;

        const int ql = get_int_b4(bxi->qs, kqsx);
        const int qh = get_int_b4(bxi->qh, 0) >> (4 * kqsx);

        int qs0 = (ql >> 0) & 0x0F0F0F0F;
        qs0 |= (qh << 4) & 0x00000010;  // 0 ->  4
        qs0 |= (qh << 11) & 0x00001000; // 1 -> 12
        qs0 |= (qh << 18) & 0x00100000; // 2 -> 20
        qs0 |= (qh << 25) & 0x10000000; // 3 -> 28

        int qs1 = (ql >> 4) & 0x0F0F0F0F;
        qs1 |= (qh >> 12) & 0x00000010; // 16 ->  4
        qs1 |= (qh >> 5) & 0x00001000;  // 17 -> 12
        qs1 |= (qh << 2) & 0x00100000;  // 18 -> 20
        qs1 |= (qh << 9) & 0x10000000;  // 19 -> 28

        x_qs[i * sram_stride + kbx * (2 * QI5_1) + kqsx + 0] = qs0;
        x_qs[i * sram_stride + kbx * (2 * QI5_1) + kqsx + QI5_1] = qs1;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_1;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_1* bxi = mmq_x_row<block_q5_1>(x, kbx0, i, stride) + kbxd;

        x_dm[i * sram_stride + kbxd] = bxi->dm;
    }
}

// ---------------------------------------------------------------------------------------------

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

// IQ1_M, IQ2_XS and IQ2_S have one scale per 16 values, so each m16n8k16 step (four ints, 16 values) multiplies its
// own scale dA and the activation scale dB is shared by the two steps of a 32-value group. IQ1_M's two 8-value deltas
// are already in its tile values (mmq_load_tiles_iq1_m), so it needs no activation sum term.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_vec_dot_q8_0_16_q8_1_mma(const int* __restrict__ x,
                                                                    const int* __restrict__ y, float* __restrict__ sum,
                                                                    const int k00) {
    typedef tile<16, 4, int> tile_A;
    typedef tile<8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K);
    constexpr int rows_per_warp = mmq_get_config(type, J, fallback).rows_per_warp();
    constexpr int ntx = rows_per_warp / tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int* x_qs = (const int*)x;
    const float* x_df = (const float*)x_qs + 2 * MMQ_TILE_NE_K;
    const int* y_qs = (const int*)y + 4;
    const float* y_df = (const float*)y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    tile_A A[ntx][8];
    float dA[ntx][tile_C::ne / 2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01 / 4 + 0], x_qs + (i0 + n * tile_A::I) * sram_stride + (k0 + 0), sram_stride);
            load_ldmatrix(A[n][k01 / 4 + 1], x_qs + (i0 + n * tile_A::I) * sram_stride + (k0 + tile_A::J), sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01 / 4] = x_df[i * sram_stride + k0 / 4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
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
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
                        dB[l % 2] * (C[0].x[l] * dA[n][l / 2][k01 / 4 + 0] + C[1].x[l] * dA[n][l / 2][k01 / 4 + 1]);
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

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + 2 * MMQ_TILE_NE_K);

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

        x_qs[i * sram_stride + 16 * (txi / 8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i * sram_stride + 16 * (txi / 8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
    }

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
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q5_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1);
    int* x_qs = (int*)x_tile;
    half2* x_dm = (half2*)(x_qs + MMQ_TILE_NE_K * 2);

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

        x_qs[i * sram_stride + kq0] = ql0 | qh0;
        x_qs[i * sram_stride + kq1] = ql1 | qh1;
    }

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
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q6_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q6_K);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);
    int* x_sc = (int*)(x_df + MMQ_TILE_NE_K / QI6_K);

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

        x_qs[i * sram_stride + kq0] = __vsub4(ql0 | qh0, 0x20202020);
        x_qs[i * sram_stride + kq1] = __vsub4(ql1 | qh1, 0x20202020);
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size) {
        int i = (i0 + threadIdx.y * warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K* bxi = mmq_x_row<block_q6_K>(x, kbx0, i, stride);

        x_df[i * sram_stride] = bxi->d;
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K / 8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K* bxi = mmq_x_row<block_q6_K>(x, kbx0, i, stride) + (threadIdx.x % (MMQ_TILE_NE_K / 8)) / 4;

        x_sc[i * sram_stride + threadIdx.x % 4] = get_int_b2(bxi->scales, threadIdx.x % (MMQ_TILE_NE_K / 8));
    }
}

// IQ3_XXS: the signed codebook entries go straight into the Q8_0 int8 MMA tile; the per-32-value scale
// (ls*d + d/2)/2 sits where Q8_0 keeps its 8 block scales.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq3_xxs(const char* __restrict__ x, int* __restrict__ x_tile,
                                                              const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_XXS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_xxs* bxi = mmq_x_row<block_iq3_xxs>(x, kbx0, i, stride);

        const int2 q3_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
        const uint8_t* q3 = (const uint8_t*)&q3_packed;
        const uint32_t aux32 = get_int_b2(bxi->qs, QK_K / 16 + kqsx);

#pragma unroll
        for (int l = 0; l < QR3_XXS; ++l) {
            const int2 grid_pos = make_int2(iq3xxs_grid[q3[2 * l + 0]], iq3xxs_grid[q3[2 * l + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
        }

        const int ls = aux32 >> 28;
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + kqsx] = (ls * d + d / 2) / 2;
    }
}

// IQ3_S: the signed codebook entries go straight into the Q8_0 int8 MMA tile; the per-32-value scale ls*d sits where
// Q8_0 keeps its 8 block scales.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq3_s(const char* __restrict__ x, int* __restrict__ x_tile,
                                                            const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_s* bxi = mmq_x_row<block_iq3_s>(x, kbx0, i, stride);

        const int2 qs_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
        const uint8_t* qs = (const uint8_t*)&qs_packed;

        const int qh = bxi->qh[kqsx];

        const int signs_packed_32 = get_int_b2(bxi->signs, kqsx);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;

#pragma unroll
        for (int l = 0; l < QR3_S; ++l) {
            const int2 grid_pos = make_int2(iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)],
                                            iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)]);

            const int signs0 =
                __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
            const int signs1 =
                __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);

            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
        }

        const int ls = 1 + 2 * ((bxi->scales[kqsx / 2] >> (((2 * kqsx) << 1) & 0x04)) & 0x0F);
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + kqsx] = ls * d;
    }
}

// ---- IQ4_NL: signed codebook entries go straight into the Q8_0 int8 MMA tile, with one scale d per 32 values.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq4_nl(const char* __restrict__ x, int* __restrict__ x_tile,
                                                             const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_NL);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI4_NL;
    const int kqsx = txi % QI4_NL;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_nl* bxi = mmq_x_row<block_iq4_nl>(x, kbx0, i, stride) + kbx;

        const int aux_q4 = get_int_b2(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = kbx * (2 * QI4_NL) + kqsx;

        x_qs[i * sram_stride + k0 + 0] = v.x;
        x_qs[i * sram_stride + k0 + QI4_NL] = v.y;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_NL;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_nl* bxi = mmq_x_row<block_iq4_nl>(x, kbx0, i, stride) + kbxd;

        x_df[i * sram_stride + kbxd] = __half2float(bxi->d);
    }
}

// IQ4_XS: the codebook entries are signed bytes, so the Q8_0 int8 MMA multiplies them directly; the per-32-value
// scale d * (ls - 32) sits where Q8_0 keeps its 8 block scales.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq4_xs(const char* __restrict__ x, int* __restrict__ x_tile,
                                                             const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_XS);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_xs* bxi = mmq_x_row<block_iq4_xs>(x, kbx0, i, stride);

        const int aux_q4 = get_int_b4(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = 8 * (kqsx / 4) + kqsx % 4;

        x_qs[i * sram_stride + k0 + 0] = v.x;
        x_qs[i * sram_stride + k0 + 4] = v.y;
    }

    constexpr int rows_per_warp = warp_size / 8;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K / 4);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_xs* bxi = mmq_x_row<block_iq4_xs>(x, kbx0, i, stride);

        const float d = __half2float(bxi->d);

        const int ls = ((bxi->scales_l[(threadIdx.x % 8) / 2] >> (4 * (threadIdx.x % 2))) & 0x0F) |
                       (((bxi->scales_h >> (2 * (threadIdx.x % 8))) & 0x03) << 4);

        x_df[i * sram_stride + threadIdx.x % 8] = d * (ls - 32);
    }
}

// IQ2_XXS: the signed codebook entries go straight into the Q8_0 int8 MMA tile; the per-32-value scale
// d * (2*ls + 1) / 8 sits where Q8_0 keeps its 8 block scales.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq2_xxs(const char* __restrict__ x, int* __restrict__ x_tile,
                                                              const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XXS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_xxs* bxi = mmq_x_row<block_iq2_xxs>(x, kbx0, i, stride);

        const int q2 = get_int_b2(bxi->qs, 2 * kqsx + 0);
        const uint8_t* aux8 = (const uint8_t*)&q2;
        const uint32_t aux32 = get_int_b2(bxi->qs, 2 * kqsx + 1);

#pragma unroll
        for (int l = 0; l < QR2_XXS; ++l) {
            const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[l]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid0;
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid1;
        }

        const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + kqsx] = d * ls / 8; // (d * scale + d / 2) / 4
    }
}

// IQ2_XS: same signed codebook entries in the Q3_K tile layout, which keeps one scale per 16 values: the two nibbles of
// scales[kqsx] are the 16-value halves of the sub-block.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq2_xs(const char* __restrict__ x, int* __restrict__ x_tile,
                                                             const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_xs* bxi = mmq_x_row<block_iq2_xs>(x, kbx0, i, stride);

        const int2 q2_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
        const uint16_t* q2 = (const uint16_t*)&q2_packed;

#pragma unroll
        for (int l = 0; l < QR2_XS; ++l) {
            const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l] >> 9);

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
        }

        const int ls = bxi->scales[kqsx];
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
        x_df[i * sram_stride + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
    }
}

// IQ2_S: 8-bit indices with two high bits from qh and full sign bytes, in the Q3_K tile layout (one scale per 16
// values).
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq2_s(const char* __restrict__ x, int* __restrict__ x_tile,
                                                            const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_s* bxi = mmq_x_row<block_iq2_s>(x, kbx0, i, stride);

        const int qs_packed = get_int_b2(bxi->qs, kqsx);
        const uint8_t* qs = (const uint8_t*)&qs_packed;

        const int qh = bxi->qh[kqsx];

        const int signs_packed_32 = get_int_b2(bxi->qs, QK_K / 32 + kqsx);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;

#pragma unroll
        for (int l = 0; l < QR2_S; ++l) {
            const int* grid_pos = (const int*)(iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));

            const int signs0 =
                __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
            const int signs1 =
                __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);

            const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
        }

        const int ls = bxi->scales[kqsx];
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
        x_df[i * sram_stride + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
    }
}

// IQ1_S: the codebook's 0..2 nibble values go into the Q8_0 int8 MMA tile, and the per-32-value scale d1q sits in
// x_ds.x where Q8_0 keeps its 8 block scales; x_ds.y is d1q * delta, the weight of the sub-block's activation sum in
// the DS4 layout.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq1_s(const char* __restrict__ x, int* __restrict__ x_tile,
                                                            const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    half2* x_ds = (half2*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR1_S);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_s* bxi = mmq_x_row<block_iq1_s>(x, kbx0, i, stride);

        const int qs_packed = get_int_b2(bxi->qs, kqsx);
        const uint8_t* qs = (const uint8_t*)&qs_packed;

        const int qh = bxi->qh[kqsx];

#pragma unroll
        for (int l = 0; l < QR1_S / 2; ++l) {
            const int grid = iq1s_grid_gpu[qs[l] | (((qh >> (3 * l)) & 0x07) << 8)];

            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = (grid >> 0) & 0x0F0F0F0F;
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = (grid >> 4) & 0x0F0F0F0F;
        }

        const float d1q = __half2float(bxi->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        x_ds[i * sram_stride + kqsx] = make_half2(d1q, d1q * delta);
    }
}

// IQ1_M: one 3-bit scale per 16 values and a delta sign per 8. The delta is folded into the tile exactly: a value is
// grid + delta with grid 0..2 and delta -1 +/- 0.125, so 8 * (grid + delta) is the integer 8 * grid - 9 or 8 * grid - 7
// and the per-16-value factor becomes d * (2*ls + 1) / 8. One scale float per 16 values remains, so the Q3_K tile
// layout and the 16-value MMA apply and the delta costs no activation sum term.
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_iq1_m(const char* __restrict__ x, int* __restrict__ x_tile,
                                                            const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    // 64 values per thread: eight codebook entries (a qs byte and two tile ints each) and one scale word, whose four
    // 3-bit scales (shifts 0/3/6/9) are the thread's four 16-value scales.
    constexpr int threads_per_row = 4;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_m* bxi = mmq_x_row<block_iq1_m>(x, kbx0, i, stride);

        const int2 qs_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
        const uint8_t* qs = (const uint8_t*)&qs_packed;

        const int qh_packed = get_int_b2(bxi->qh, kqsx);
        const uint8_t* qh = (const uint8_t*)&qh_packed;

#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int qhl = qh[g / 2] >> (4 * (g % 2));
            const int grid = iq1s_grid_gpu[qs[g] | ((qhl & 0x07) << 8)];

            const int delta8 = (qhl & 0x08) ? 0x09090909 : 0x07070707; // subtract 9 or 7 per byte

            x_qs[i * sram_stride + 16 * kqsx + 2 * g + 0] = __vsub4(((grid >> 0) & 0x0F0F0F0F) << 3, delta8);
            x_qs[i * sram_stride + 16 * kqsx + 2 * g + 1] = __vsub4(((grid >> 4) & 0x0F0F0F0F) << 3, delta8);
        }

        const uint16_t* sc = (const uint16_t*)bxi->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __half2float(scale.f16) / 8;
        const int scw = sc[kqsx];

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x_df[i * sram_stride + 4 * kqsx + j] = d * (2 * ((scw >> (3 * j)) & 0x07) + 1);
        }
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
static __device__ __forceinline__ void mmq_vec_dot_q6_K_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y,
                                                                 float* __restrict__ sum, const int k00) {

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
}

// ---- Q2_K (re-quantized to Q8_0 on tile load, upstream llama.cpp #35103)
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q2_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / WARP_SIZE;
    constexpr int I = mmq_get_config(type, J, fallback).I;
    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);

    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR2_K);
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_K* bxi = mmq_x_row<block_q2_K>(x, kbx0, i, stride);
        const int x_ql_0 = get_int_b2(bxi->qs, kqsx);
        const int sc_m = bxi->scales[kqsx];

        const float2 dm = __half22float2(bxi->dm);
        const float d_s = dm.x * (sc_m & 0x0F);
        const float m_s = dm.y * (sc_m >> 4);
        const float amax_s = fmaxf(fabsf(m_s), fabsf(3.0f * d_s - m_s));
        const float amax_b = fmaxf(amax_s, ggml_cuda_shfl_xor(amax_s, 1, 16));

        const uint32_t exp_bits = __float_as_uint(amax_b * (128.0f / 127.0f)) & 0x7F800000u;
        const float d_q8 = amax_b != 0.0f ? __uint_as_float(exp_bits - (6u << 23)) : 0.0f;
        const float id_256 = amax_b != 0.0f ? __uint_as_float((268u << 23) - exp_bits) : 0.0f;

        if ((kqsx & 1) == 0) {
            x_df[i * sram_stride + kqsx / 2] = d_q8;
        }

        const int q0 = __float2int_rn(-m_s * id_256) + 128;
        const int dq = __float2int_rn(d_s * id_256);
        const int q1 = q0 + dq;
        const int q2 = q1 + dq;
        const int q3 = q2 + dq;
        const uint32_t lut01 = __byte_perm(q0, q1, 0x0051);
        const uint32_t lut23 = __byte_perm(q2, q3, 0x0051);
        const uint32_t lut = __byte_perm(lut01, lut23, 0x5410);

#pragma unroll
        for (int l = 0; l < QR2_K; ++l) {
            const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
            const int s = k / 4;
            const uint32_t lut_l = ggml_cuda_shfl(lut, s, 16);
            const int x_qs_k = (x_ql_0 >> (2 * l)) & 0x03030303;
            const int sel = __byte_perm(x_qs_k | (x_qs_k >> 4), 0, 0x0020);
            x_qs[i * sram_stride + k] = __byte_perm(lut_l, 0, sel);
        }
    }
}

// ---- Q3_K
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q3_K(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / WARP_SIZE;
    constexpr int I = mmq_get_config(type, J, fallback).I;
    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K);

    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR3_K);
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q3_K* bxi = mmq_x_row<block_q3_K>(x, kbx0, i, stride);
        const int x_ql_0 = get_int_b2(bxi->qs, kqsx);
        const int x_qh_0 = get_int_b2(bxi->hmask, kqsx % (QI3_K / 2)) >> (4 * (kqsx / (QI3_K / 2)));

#pragma unroll
        for (int l = 0; l < QR3_K; ++l) {
            const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
            const int x_ql_k = (x_ql_0 >> (2 * l)) & 0x03030303;
            const int x_qh_k = ((x_qh_0 >> l) << 2) & 0x04040404;
            x_qs[i * sram_stride + k] = __vsub4(x_ql_k | x_qh_k, 0x04040404);
        }
    }

    constexpr int rows_per_warp = WARP_SIZE / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / 4;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q3_K* bxi = mmq_x_row<block_q3_K>(x, kbx0, i, stride);
        const int ksc = threadIdx.x % 4;
        const int sc = unpack_scales_q3_K(bxi->scales, ksc);
        const int8_t* sc8 = (const int8_t*)&sc;
        const float d = bxi->d;

#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            x_df[i * sram_stride + sizeof(int) * ksc + l] = d * sc8[l];
        }
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_mxfp4(const char* __restrict__ x, int* __restrict__ x_tile,
                                                            const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR_MXFP4);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx = txi / QI_MXFP4;
    const int kqsx = txi % QI_MXFP4;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);
        if (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4* bxi = mmq_x_row<block_mxfp4>(x, kbx0, i, stride) + kbx;
        const int aux_q4 = get_int_b1(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kMxfp4Values);
        const int k0 = kbx * (2 * QI_MXFP4) + kqsx;

        x_qs[i * sram_stride + k0 + 0] = v.x;
        x_qs[i * sram_stride + k0 + QI_MXFP4] = v.y;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI_MXFP4;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4* bxi = mmq_x_row<block_mxfp4>(x, kbx0, i, stride) + kbxd;
        x_df[i * sram_stride + kbxd] = mxfp4_scale_half(bxi->e);
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_nvfp4(const char* __restrict__ x, int* __restrict__ x_tile,
                                                            const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);

    constexpr int threads_per_row = MMQ_ITER_K / QK_NVFP4;
    constexpr int rows_per_warp = warp_size / threads_per_row;
    const int kbx = threadIdx.x % threads_per_row;
    const int row_in_warp = threadIdx.x / threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_nvfp4* bxi = mmq_x_row<block_nvfp4>(x, kbx0, i, stride) + kbx;
        const uint32_t* __restrict__ src_qs = reinterpret_cast<const uint32_t*>(bxi->qs);
        const int kqs = 16 * kbx;
        const int ksc = 4 * kbx;

#pragma unroll
        for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; ++sub) {
            const int2 q0 = get_int_from_table_16(src_qs[2 * sub + 0], kMxfp4Values);
            const int2 q1 = get_int_from_table_16(src_qs[2 * sub + 1], kMxfp4Values);

            x_qs[i * sram_stride + kqs + 4 * sub + 0] = q0.x;
            x_qs[i * sram_stride + kqs + 4 * sub + 1] = q1.x;
            x_qs[i * sram_stride + kqs + 4 * sub + 2] = q0.y;
            x_qs[i * sram_stride + kqs + 4 * sub + 3] = q1.y;
            x_df[i * sram_stride + ksc + sub] = nvfp4_scale_half(bxi->d[sub]);
        }
    }
}

// ---- Q1_0 (ported from ggml-cuda mmq-load-tiles.cuh)
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q1_0(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int blocks_per_iter = MMQ_ITER_K / QK1_0;
    constexpr int threads_per_row = blocks_per_iter * QI1_0;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK1_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;

    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / QI1_0;
    const int kqsx = txi % QI1_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q1_0* bxi = mmq_x_row<block_q1_0>(x, kbx0, i, stride) + kbx;
        const int16_t* qxi = (const int16_t*)bxi->qs + kqsx * 2;
        const int dst_offset = kbx * (scale_entries_per_block * QI8_0) + kqsx * QI8_0;

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int q = qxi[j];
            const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0);
            const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2);
            const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >> 0);
            const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >> 0);
            const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
            const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
            const int v0 = __byte_perm(s0, s1, 0x5410);
            const int v1 = __byte_perm(s0, s1, 0x7632);
            const int v2 = __byte_perm(s2, s3, 0x5410);
            const int v3 = __byte_perm(s2, s3, 0x7632);

            x_qs[i * sram_stride + dst_offset + j * 4 + 0] = v0;
            x_qs[i * sram_stride + dst_offset + j * 4 + 1] = v1;
            x_qs[i * sram_stride + dst_offset + j * 4 + 2] = v2;
            x_qs[i * sram_stride + dst_offset + j * 4 + 3] = v3;
        }
    }

    constexpr int rows_per_warp = warp_size / scale_entries_per_row;
    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / scale_entries_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q1_0* bxi = mmq_x_row<block_q1_0>(x, kbx0, i, stride) + scale_block;
        x_df[i * sram_stride + ksx] = bxi->d;
    }
}

// ---- Q2_0 (ported from ggml-cuda mmq-load-tiles.cuh)
template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_load_tiles_q2_0(const char* __restrict__ x, int* __restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    constexpr int sram_stride = mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0);
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);

    constexpr int blocks_per_iter = MMQ_ITER_K / QK2_0;
    constexpr int threads_per_row = blocks_per_iter * QI2_0;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK2_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;

    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / QI2_0;
    const int kqsx = txi % QI2_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_0* bxi = mmq_x_row<block_q2_0>(x, kbx0, i, stride) + kbx;
        const int16_t* qxi = (const int16_t*)bxi->qs + kqsx * 4;
        const int dst_offset = kbx * (scale_entries_per_block * QI8_0) + kqsx * QI8_0;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qxi[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            const int qx = __byte_perm(qe, qo, 0x5140);
            const int qy = __byte_perm(qe, qo, 0x7362);

            x_qs[i * sram_stride + dst_offset + j * 2 + 0] = qx;
            x_qs[i * sram_stride + dst_offset + j * 2 + 1] = qy;
        }
    }

    constexpr int rows_per_warp = warp_size / scale_entries_per_row;
    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / scale_entries_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_0* bxi = mmq_x_row<block_q2_0>(x, kbx0, i, stride) + scale_block;
        x_df[i * sram_stride + ksx] = bxi->d;
    }
}

} // namespace am::kernels
