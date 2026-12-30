#pragma once

// The per-type products of the few-row MMQ, ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/mmq-few.cu. MIT license,
// Copyright (c) 2023-2026 The ggml authors. Trimmed to NVIDIA (int8 MMA) and the quant types of quant_types.h.
//
// A warp multiplies 16 weight rows with 8 activation columns per column group (int8 MMA, Ampere+). The activations
// are quantized to the MMA fragment layout (quantize_mmq_few_q8_1): per 256 values and column group,
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the values
//       [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (D4, float) or (d, sum) (DS4, half2) of the columns 2t and 2t+1 for sub-block 2j,
//       then 2j+1.

#include "kernels/quant/mma.cuh"
#include "kernels/quant/mmq_common.cuh"
#include "kernels/quant/mmq_tiles.cuh"
#include "kernels/quant/vecdotq.cuh"

#include <type_traits>

namespace am::kernels {

constexpr int MMQ_FEW_NCOLS = 8;                         // activation columns per column group
constexpr int MMQ_FEW_MAX_NCG = 3;                       // most column groups
constexpr int MMQ_FEW_NROWS = 16;                        // weight rows of one MMA tile
constexpr int MMQ_FEW_NWARPS = 4;                        // warps per block
constexpr int MMQ_FEW_Q8_1_INT4 = 4 * WARP_SIZE + 4 * 4; // int4 per 256 values and column group
// Routed: a pair is a matrix and up to MMQ_FEW_NCOLS of its (token, route) entries: matrix, number of entries (0 for
// an unused pair), then the entries t * n_routes + j. The activations of pair p are channel p.
constexpr int MMQ_FEW_PAIR_INTS = 2 + MMQ_FEW_NCOLS;

// The activation fragments of a lane for one unit of 256 values.
struct mmq_few_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_frag& yf, const int4* y) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
        yf.qs[j] = y[j * WARP_SIZE + threadIdx.x];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        yf.ds[j] = y[4 * WARP_SIZE + 4 * (threadIdx.x % 4) + j];
}

static __device__ __forceinline__ int2 mmq_few_get_b(const mmq_few_y_frag& yf, const int s) {
    const int4 q = yf.qs[s / 2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <MmqDsLayout ds_layout>
static __device__ __forceinline__ float2 mmq_few_get_d(const mmq_few_y_frag& yf, const int s) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        const float* d = (const float*)&yf.ds[s / 2];
        return make_float2(d[2 * (s % 2) + 0], d[2 * (s % 2) + 1]);
    } else {
        const half2* ds = (const half2*)&yf.ds[s / 2];
        return make_float2(__low2float(ds[2 * (s % 2) + 0]), __low2float(ds[2 * (s % 2) + 1]));
    }
}

static __device__ __forceinline__ float2 mmq_few_get_sum(const mmq_few_y_frag& yf, const int s) {
    const half2* ds = (const half2*)&yf.ds[s / 2];
    return make_float2(__high2float(ds[2 * (s % 2) + 0]), __high2float(ds[2 * (s % 2) + 1]));
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ mma::tile<16, 8, int> mmq_few_mma(const int (&lo)[2], const int (&hi)[2],
                                                                    const int2 b) {
    mma::tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    mma::tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    mma::tile<16, 8, int> C;
    mma::mma(C, A, B);
    return C;
}

static __device__ __forceinline__ mma::tile<16, 8, int> mmq_few_mma_k16(const int (&a)[2], const int b) {
    mma::tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    mma::tile<8, 4, int> B;
    B.x[0] = b;
    mma::tile<16, 8, int> C;
    mma::mma(C, A, B);
    return C;
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the weight row scales.
template <MmqDsLayout ds_layout, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_add(const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2],
                                                       const mmq_few_y_frag (&yf)[ncg], const int s,
                                                       float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const mma::tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));

        const float2 d = mmq_few_get_d<ds_layout>(yf[c], s);
        sum_d[c][0] += d.x * float(C.x[0] * ls[0]);
        sum_d[c][1] += d.y * float(C.x[1] * ls[0]);
        sum_d[c][2] += d.x * float(C.x[2] * ls[1]);
        sum_d[c][3] += d.y * float(C.x[3] * ls[1]);
    }
}

// The same with one k=16 MMA per half of sub-block s; the int8 scales of the halves are bytes 0 and 1 of sc[r].
template <MmqDsLayout ds_layout, int ncg>
static __device__ __forceinline__ void mmq_few_mma_k16_add(const int (&lo)[2], const int (&hi)[2], const int (&sc)[2],
                                                           const mmq_few_y_frag (&yf)[ncg], const int s,
                                                           float (&sum_d)[ncg][4]) {
    const int sc_lo[2] = {(int8_t)sc[0], (int8_t)sc[1]};
    const int sc_hi[2] = {(int8_t)(sc[0] >> 8), (int8_t)(sc[1] >> 8)};
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const mma::tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const mma::tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<ds_layout>(yf[c], s);
        sum_d[c][0] += d.x * float(C_lo.x[0] * sc_lo[0] + C_hi.x[0] * sc_hi[0]);
        sum_d[c][1] += d.y * float(C_lo.x[1] * sc_lo[0] + C_hi.x[1] * sc_hi[0]);
        sum_d[c][2] += d.x * float(C_lo.x[2] * sc_lo[1] + C_hi.x[2] * sc_hi[1]);
        sum_d[c][3] += d.y * float(C_lo.x[3] * sc_lo[1] + C_hi.x[3] * sc_hi[1]);
    }
}

template <MmqDsLayout ds_layout, int ncg>
static __device__ __forceinline__ void mmq_few_mma_k16_add_f32(const int (&lo)[2], const int (&hi)[2],
                                                               const float (&sc_lo)[2], const float (&sc_hi)[2],
                                                               const mmq_few_y_frag (&yf)[ncg], const int s,
                                                               float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const mma::tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const mma::tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<ds_layout>(yf[c], s);
        sum_d[c][0] += d.x * (float(C_lo.x[0]) * sc_lo[0] + float(C_hi.x[0]) * sc_hi[0]);
        sum_d[c][1] += d.y * (float(C_lo.x[1]) * sc_lo[0] + float(C_hi.x[1]) * sc_hi[0]);
        sum_d[c][2] += d.x * (float(C_lo.x[2]) * sc_lo[1] + float(C_hi.x[2]) * sc_hi[1]);
        sum_d[c][3] += d.y * (float(C_lo.x[3]) * sc_lo[1] + float(C_hi.x[3]) * sc_hi[1]);
    }
}

// The vec_dots: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <QuantType type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                             float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == QuantType::Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    int qs[2][4][2];
    [[maybe_unused]] int qh[2][2]; // Q5_K: bit s holds the high bit of sub-block s
    int sc[2][2];
    int mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t* bx = (const block_t*)x[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qs[r][j][0] = get_int_b4(bx->qs + 32 * j, t);
            qs[r][j][1] = get_int_b4(bx->qs + 32 * j + 16, t);
        }
        if constexpr (type == QuantType::Q5_K) {
            qh[r][0] = get_int_b4(bx->qh, t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4*)bx; // dm and the 12 scale bytes
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r] = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j = s / 2;
        const int shift = 4 * (s % 2);
        int lo[2];
        int hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (type == QuantType::Q5_K) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int ls[2] = {(sc[0][s / 4] >> (8 * (s % 4))) & 0xFF, (sc[1][s / 4] >> (8 * (s % 4))) & 0xFF};
        const float m0 = float((mn[0][s / 4] >> (8 * (s % 4))) & 0xFF);
        const float m1 = float((mn[1][s / 4] >> (8 * (s % 4))) & 0xFF);
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_DS4>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum_m[c][0] += m0 * sm.x;
            sum_m[c][1] += m0 * sm.y;
            sum_m[c][2] += m1 * sm.x;
            sum_m[c][3] += m1 * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l] - dmin[l / 2] * sum_m[c][l];
    }
}

// Q6_K has a scale per 16 values: one k=16 MMA per half of a sub-block.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q6_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                            float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_q6_K*)x[r])->d);

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][2][2]; // [row][ql offset 0 or 32][lo or hi]
        int qh[2][2];
        int sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q6_K* bx = (const block_q6_K*)x[r];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ql[r][k][0] = get_int_b2(bx->ql + 64 * n + 32 * k, t);
                ql[r][k][1] = get_int_b2(bx->ql + 64 * n + 32 * k + 16, t);
            }
            qh[r][0] = get_int_b2(bx->qh + 32 * n, t);
            qh[r][1] = get_int_b2(bx->qh + 32 * n + 16, t);
            sc[r][0] = get_int_b2(bx->scales + 8 * n, 0);
            sc[r][1] = get_int_b2(bx->scales + 8 * n, 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4 * n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4(((ql[r][j % 2][0] >> (4 * (j / 2))) & 0x0F0F0F0F) |
                                    (((qh[r][0] >> (2 * j)) & 0x03030303) << 4),
                                0x20202020);
                hi[r] = __vsub4(((ql[r][j % 2][1] >> (4 * (j / 2))) & 0x0F0F0F0F) |
                                    (((qh[r][1] >> (2 * j)) & 0x03030303) << 4),
                                0x20202020);
            }
            const int sc_s[2] = {sc[0][j / 2] >> (16 * (j % 2)), sc[1][j / 2] >> (16 * (j % 2))}; // scales 2s, 2s+1
            mmq_few_mma_k16_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// Q8_0 has a block with its own scale per 32 values.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q8_0(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                            float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q8_0* bx = (const block_q8_0*)x[r] + s;
            lo[r] = get_int_b2(bx->qs, t);
            hi[r] = get_int_b2(bx->qs + 16, t);
            d[r] = __half2float(bx->d);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, d, yf, s, sum);
    }
}

// IQ4_XS: the codebook entries are signed bytes and each 32-value sub-block has its own 6-bit scale d * (ls - 32),
// so a lane reads the two 4-value groups of each sub-block from one int of qs (low nibbles, high nibbles).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq4_xs(const char* const (&x)[2],
                                                              const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
    int scales_h[2];
    int scales_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_iq4_xs* bx = (const block_iq4_xs*)x[r];
        d[r] = __half2float(bx->d);
        scales_h[r] = bx->scales_h;
        scales_l[r] = get_int_b4(bx->scales_l, 0);
    }

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float dl[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq4_xs* bx = (const block_iq4_xs*)x[r];
            const int2 v = get_int_from_table_16(get_int_b4(bx->qs + 16 * s, t), kvalues_iq4nl);
            lo[r] = v.x;
            hi[r] = v.y;
            const int ls = ((scales_l[r] >> (4 * s)) & 0x0F) | (((scales_h[r] >> (2 * s)) & 0x03) << 4);
            dl[r] = d[r] * float(ls - 32);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, dl, yf, s, sum);
    }
}

// IQ3_S: a lane decodes grid entries t and 4 + t of each 32-value sub-block (the values [4t, 4t+4) and
// [16 + 4t, 16 + 4t + 4)), signs taken from bits 4*(k%2) of signs[4s + k/2] (low nibble for k < 4, high for
// k >= 4), and the
// sub-block scale 1 + 2*ls.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq3_s(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                             float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_iq3_s*)x[r])->d);

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq3_s* bx = (const block_iq3_s*)x[r];
            const int qh = bx->qh[s];
            // the values [4k, 4k + 4) of a sub-block come from grid entry k, with the signs in bits 4*(k%2) of byte k/2
            const int k_lo = t;
            const int k_hi = 4 + t;
            const int grid_lo = iq3s_grid[bx->qs[8 * s + k_lo] | (((qh >> k_lo) & 1) << 8)];
            const int grid_hi = iq3s_grid[bx->qs[8 * s + k_hi] | (((qh >> k_hi) & 1) << 8)];
            const int sign_lo = (bx->signs[4 * s + k_lo / 2] >> (4 * (k_lo % 2))) & 0x0F;
            const int sign_hi = (bx->signs[4 * s + k_hi / 2] >> (4 * (k_hi % 2))) & 0x0F;
            const int mask_lo = __vcmpne4(((sign_lo & 0x03) << 7) | ((sign_lo & 0x0C) << 21), 0x00000000);
            const int mask_hi = __vcmpne4(((sign_hi & 0x03) << 7) | ((sign_hi & 0x0C) << 21), 0x00000000);
            lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
            ls[r] = 1 + 2 * ((bx->scales[s / 2] >> (4 * (s % 2))) & 0x0F);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, ls, yf, s, sum_d);
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q3_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                            float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    int hm[2][2];
    int sc[2][4]; // the 16 scales of a row as int8, minus 32
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_q3_K* bx = (const block_q3_K*)x[r];
        hm[r][0] = ~get_int_b2(bx->hmask, t); // a set bit means that 4 is subtracted
        hm[r][1] = ~get_int_b2(bx->hmask + 16, t);
#pragma unroll
        for (int ksc = 0; ksc < 4; ++ksc)
            sc[r][ksc] = unpack_scales_q3_K(bx->scales, ksc);
        d[r] = __half2float(bx->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q3_K* bx = (const block_q3_K*)x[r];
            qs[r][0] = get_int_b2(bx->qs + 32 * n, t);
            qs[r][1] = get_int_b2(bx->qs + 32 * n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4 * n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4((qs[r][0] >> (2 * j)) & 0x03030303, ((hm[r][0] >> s) & 0x01010101) << 2);
                hi[r] = __vsub4((qs[r][1] >> (2 * j)) & 0x03030303, ((hm[r][1] >> s) & 0x01010101) << 2);
            }
            const int sc_s[2] = {sc[0][s / 2] >> (16 * (s % 2)), sc[1][s / 2] >> (16 * (s % 2))};
            mmq_few_mma_k16_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// IQ4_NL: a block with its own scale per 32 values, nibbles decoded through kvalues_iq4nl.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq4_nl(const char* const (&x)[2],
                                                              const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq4_nl* bx = (const block_iq4_nl*)x[r] + s;
            const int2 v = get_int_from_table_16(get_int_b2(bx->qs, t), kvalues_iq4nl);
            lo[r] = v.x;
            hi[r] = v.y;
            d[r] = __half2float(bx->d);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, d, yf, s, sum);
    }
}

// Q4_0: a 32-value block with signed nibbles (minus 8) and DS4 activation layout.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q4_0(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                            float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q4_0* bx = (const block_q4_0*)x[r] + s;
            const int qs0 = get_int_b2(bx->qs, t);
            lo[r] = __vsub4((qs0 >> 0) & 0x0F0F0F0F, 0x08080808);
            hi[r] = __vsub4((qs0 >> 4) & 0x0F0F0F0F, 0x08080808);
            d[r] = __half2float(bx->d);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_DS4>(lo, hi, d, yf, s, sum);
    }
}

// Q5_0: a 32-value block with 5-bit values minus 16 and D4 activation layout.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q5_0(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                            float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q5_0* bx = (const block_q5_0*)x[r] + s;
            const int ql = get_int_b2(bx->qs, t);
            const int qh = get_int_b2(bx->qh, 0) >> (4 * t);

            int qs0 = (ql >> 0) & 0x0F0F0F0F;
            qs0 |= (qh << 4) & 0x00000010;
            qs0 |= (qh << 11) & 0x00001000;
            qs0 |= (qh << 18) & 0x00100000;
            qs0 |= (qh << 25) & 0x10000000;
            lo[r] = __vsub4(qs0, 0x10101010);

            int qs1 = (ql >> 4) & 0x0F0F0F0F;
            qs1 |= (qh >> 12) & 0x00000010;
            qs1 |= (qh >> 5) & 0x00001000;
            qs1 |= (qh << 2) & 0x00100000;
            qs1 |= (qh << 9) & 0x10000000;
            hi[r] = __vsub4(qs1, 0x10101010);

            d[r] = __half2float(bx->d);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, d, yf, s, sum);
    }
}

// Q4_1 and Q5_1: 32-value blocks with unsigned quants, scale d and additive min m (DS4 activation layout).
template <QuantType type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_1(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                             float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == QuantType::Q4_1, block_q4_1, block_q5_1>;
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float d[2];
        float m[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_t* bx = (const block_t*)x[r] + s;
            const int ql = get_int_b4(bx->qs, t);
            int qs0 = (ql >> 0) & 0x0F0F0F0F;
            int qs1 = (ql >> 4) & 0x0F0F0F0F;
            if constexpr (type == QuantType::Q5_1) {
                const int qh = get_int_b4(bx->qh, 0) >> (4 * t);
                qs0 |= (qh << 4) & 0x00000010;
                qs0 |= (qh << 11) & 0x00001000;
                qs0 |= (qh << 18) & 0x00100000;
                qs0 |= (qh << 25) & 0x10000000;
                qs1 |= (qh >> 12) & 0x00000010;
                qs1 |= (qh >> 5) & 0x00001000;
                qs1 |= (qh << 2) & 0x00100000;
                qs1 |= (qh << 9) & 0x10000000;
            }
            lo[r] = qs0;
            hi[r] = qs1;
            const float2 dm = __half22float2(bx->dm);
            d[r] = dm.x;
            m[r] = dm.y;
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_DS4>(lo, hi, d, yf, s, sum);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum[c][0] += m[0] * sm.x;
            sum[c][1] += m[0] * sm.y;
            sum[c][2] += m[1] * sm.x;
            sum[c][3] += m[1] * sm.y;
        }
    }
}

// Q2_K: 2-bit quants with 16-value scales and mins (D4 activation layout). The 16-value activation sums for the min
// term are computed directly via k=16 MMA against all-ones fragments.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q2_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                            float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const int ones[2] = {0x01010101, 0x01010101};

    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float2 dm = __half22float2(((const block_q2_K*)x[r])->dm);
        d[r] = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q2_K* bx = (const block_q2_K*)x[r];
            qs[r][0] = get_int_b4(bx->qs + 32 * n, t);
            qs[r][1] = get_int_b4(bx->qs + 32 * n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4 * n + j;
            int lo[2];
            int hi[2];
            int sc_s[2];
            int m_lo[2];
            int m_hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const block_q2_K* bx = (const block_q2_K*)x[r];
                lo[r] = (qs[r][0] >> (2 * j)) & 0x03030303;
                hi[r] = (qs[r][1] >> (2 * j)) & 0x03030303;
                const int s0 = bx->scales[2 * s + 0];
                const int s1 = bx->scales[2 * s + 1];
                sc_s[r] = (s0 & 0x0F) | ((s1 & 0x0F) << 8);
                m_lo[r] = s0 >> 4;
                m_hi[r] = s1 >> 4;
            }
            mmq_few_mma_k16_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_s, yf, s, sum_d);
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const int2 b = mmq_few_get_b(yf[c], s);
                const mma::tile<16, 8, int> C_lo = mmq_few_mma_k16(ones, b.x);
                const mma::tile<16, 8, int> C_hi = mmq_few_mma_k16(ones, b.y);
                const float2 dy = mmq_few_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(yf[c], s);
                sum_m[c][0] += dy.x * float(C_lo.x[0] * m_lo[0] + C_hi.x[0] * m_hi[0]);
                sum_m[c][1] += dy.y * float(C_lo.x[1] * m_lo[0] + C_hi.x[1] * m_hi[0]);
                sum_m[c][2] += dy.x * float(C_lo.x[0] * m_lo[1] + C_hi.x[0] * m_hi[1]);
                sum_m[c][3] += dy.y * float(C_lo.x[1] * m_lo[1] + C_hi.x[1] * m_hi[1]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l] - dmin[l / 2] * sum_m[c][l];
    }
}

// IQ3_XXS: 2-byte aligned 98-byte block. Per 32-value sub-block: 8 grid indices and one aux32 word holding four 7-bit
// sign masks and a 4-bit scale (scale factor d * (2*ls + 1) / 4).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq3_xxs(const char* const (&x)[2],
                                                               const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const uint32_t smask = (t % 2 == 0) ? 0x08040201u : 0x80402010u;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_iq3_xxs*)x[r])->d) * 0.25f;

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq3_xxs* bx = (const block_iq3_xxs*)x[r];
            const uint32_t aux32 = get_int_b2(bx->qs, QK_K / 16 + s);
            const int grid_lo = iq3xxs_grid[bx->qs[8 * s + t]];
            const int grid_hi = iq3xxs_grid[bx->qs[8 * s + 4 + t]];
            const uint32_t signs_lo = unpack_ksigns(aux32 >> (7 * (t / 2)));
            const uint32_t signs_hi = unpack_ksigns(aux32 >> (7 * (2 + t / 2)));
            const int mask_lo = __vcmpne4(signs_lo & smask, 0);
            const int mask_hi = __vcmpne4(signs_hi & smask, 0);
            lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
            ls[r] = 2 * int(aux32 >> 28) + 1;
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, ls, yf, s, sum_d);
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// IQ2_XXS: 2-byte aligned 66-byte block. Per 32-value sub-block: four 8-value grid indices and one aux32 word holding
// four 7-bit sign masks and a 4-bit scale (scale factor d * (2*ls + 1) / 8).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq2_xxs(const char* const (&x)[2],
                                                               const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const uint32_t smask = (t % 2 == 0) ? 0x08040201u : 0x80402010u;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_iq2_xxs*)x[r])->d) * 0.125f;

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq2_xxs* bx = (const block_iq2_xxs*)x[r];
            const uint8_t* qs8 = (const uint8_t*)bx->qs + 8 * s;
            const uint32_t aux32 = get_int_b2(bx->qs, 2 * s + 1);
            const int val_lo = ((const int*)iq2xxs_grid)[2 * qs8[t / 2] + (t % 2)];
            const int val_hi = ((const int*)iq2xxs_grid)[2 * qs8[2 + t / 2] + (t % 2)];
            const uint32_t signs_lo = unpack_ksigns(aux32 >> (7 * (t / 2)));
            const uint32_t signs_hi = unpack_ksigns(aux32 >> (7 * (2 + t / 2)));
            const int mask_lo = __vcmpne4(signs_lo & smask, 0);
            const int mask_hi = __vcmpne4(signs_hi & smask, 0);
            lo[r] = __vsub4(val_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(val_hi ^ mask_hi, mask_hi);
            ls[r] = int((aux32 >> 27) | 1u);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, ls, yf, s, sum_d);
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// IQ2_XS: 2-byte aligned 74-byte block. Per 32-value sub-block: four uint16 (9-bit grid index + 7-bit signs) and two
// 4-bit scales (one per 16 values, factor d * (2*ls + 1) / 8).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq2_xs(const char* const (&x)[2],
                                                              const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const uint32_t smask = (t % 2 == 0) ? 0x08040201u : 0x80402010u;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_iq2_xs*)x[r])->d) * 0.125f;

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int sc_s[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq2_xs* bx = (const block_iq2_xs*)x[r];
            const uint16_t q_lo = bx->qs[4 * s + t / 2];
            const uint16_t q_hi = bx->qs[4 * s + 2 + t / 2];
            const int val_lo = ((const int*)iq2xs_grid)[2 * (q_lo & 0x1FF) + (t % 2)];
            const int val_hi = ((const int*)iq2xs_grid)[2 * (q_hi & 0x1FF) + (t % 2)];
            const uint32_t signs_lo = unpack_ksigns(q_lo >> 9);
            const uint32_t signs_hi = unpack_ksigns(q_hi >> 9);
            const int mask_lo = __vcmpne4(signs_lo & smask, 0);
            const int mask_hi = __vcmpne4(signs_hi & smask, 0);
            lo[r] = __vsub4(val_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(val_hi ^ mask_hi, mask_hi);
            const int ls = bx->scales[s];
            sc_s[r] = (2 * (ls & 0x0F) + 1) | ((2 * (ls >> 4) + 1) << 8);
        }
        mmq_few_mma_k16_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_s, yf, s, sum_d);
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// IQ2_S: 2-byte aligned 82-byte block. Per 32-value sub-block: four 8-bit indices + 2 high bits in qh, four full sign
// bytes in qs[32..63], and two 4-bit scales (one per 16 values, factor d * (2*ls + 1) / 8).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq2_s(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                             float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const int l_lo = t / 2;
    const int l_hi = 2 + t / 2;
    const int sshift = 4 * (t % 2);

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_iq2_s*)x[r])->d) * 0.125f;

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int sc_s[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq2_s* bx = (const block_iq2_s*)x[r];
            const int qh = bx->qh[s];
            const int idx_lo = bx->qs[4 * s + l_lo] | (((qh >> (2 * l_lo)) & 3) << 8);
            const int idx_hi = bx->qs[4 * s + l_hi] | (((qh >> (2 * l_hi)) & 3) << 8);
            const int val_lo = ((const int*)iq2s_grid)[2 * idx_lo + (t % 2)];
            const int val_hi = ((const int*)iq2s_grid)[2 * idx_hi + (t % 2)];
            const int sn_lo = (bx->qs[32 + 4 * s + l_lo] >> sshift) & 0x0F;
            const int sn_hi = (bx->qs[32 + 4 * s + l_hi] >> sshift) & 0x0F;
            const int mask_lo = __vcmpne4(((sn_lo & 0x03) << 7) | ((sn_lo & 0x0C) << 21), 0);
            const int mask_hi = __vcmpne4(((sn_hi & 0x03) << 7) | ((sn_hi & 0x0C) << 21), 0);
            lo[r] = __vsub4(val_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(val_hi ^ mask_hi, mask_hi);
            const int ls = bx->scales[s];
            sc_s[r] = (2 * (ls & 0x0F) + 1) | ((2 * (ls >> 4) + 1) << 8);
        }
        mmq_few_mma_k16_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_s, yf, s, sum_d);
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// IQ1_S: 2-byte aligned 50-byte block (DS4 layout). Per 32-value sub-block: four 11-bit indices into iq1s_grid_gpu,
// 3-bit scale ls = 2*s + 1, and constant delta (-1 +/- 0.125) applied to the activation sum.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq1_s(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                             float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const int l_lo = t / 2;
    const int l_hi = 2 + t / 2;
    const int nshift = 4 * (t % 2);

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        d[r] = __half2float(((const block_iq1_s*)x[r])->d);

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
        float dl_delta[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq1_s* bx = (const block_iq1_s*)x[r];
            const int qh = bx->qh[s];
            const int grid_lo = iq1s_grid_gpu[bx->qs[4 * s + l_lo] | (((qh >> (3 * l_lo)) & 0x07) << 8)];
            const int grid_hi = iq1s_grid_gpu[bx->qs[4 * s + l_hi] | (((qh >> (3 * l_hi)) & 0x07) << 8)];
            lo[r] = (grid_lo >> nshift) & 0x0F0F0F0F;
            hi[r] = (grid_hi >> nshift) & 0x0F0F0F0F;
            ls[r] = ((qh >> 11) & 0x0E) + 1;
            const float delta = (qh & 0x8000) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            dl_delta[r] = float(ls[r]) * delta;
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_DS4>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum_d[c][0] += dl_delta[0] * sm.x;
            sum_d[c][1] += dl_delta[0] * sm.y;
            sum_d[c][2] += dl_delta[1] * sm.x;
            sum_d[c][3] += dl_delta[1] * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

// IQ1_M: 4-byte aligned 56-byte block (D4 layout). Folds per-8-value delta (-1 +/- 0.125) into int8 weights as
// (grid << 3) - (delta_bit ? 9 : 7), leaving one integer scale (2*sc + 1) per 16 values and d / 8 outside the loop.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq1_m(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                             float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const int nshift = 4 * (t % 2);

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint16_t* sc = (const uint16_t*)((const block_iq1_m*)x[r])->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        d[r] = __half2float(scale.f16) * 0.125f;
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int g_lo = 4 * s + t / 2;
        const int g_hi = 4 * s + 2 + t / 2;
        const int sh = 6 * (s % 2);
        int lo[2];
        int hi[2];
        int sc_s[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq1_m* bx = (const block_iq1_m*)x[r];
            const int qhl_lo = bx->qh[g_lo / 2] >> (4 * (g_lo % 2));
            const int qhl_hi = bx->qh[g_hi / 2] >> (4 * (g_hi % 2));
            const int grid_lo = iq1s_grid_gpu[bx->qs[g_lo] | ((qhl_lo & 0x07) << 8)];
            const int grid_hi = iq1s_grid_gpu[bx->qs[g_hi] | ((qhl_hi & 0x07) << 8)];
            const int d8_lo = (qhl_lo & 0x08) ? 0x09090909 : 0x07070707;
            const int d8_hi = (qhl_hi & 0x08) ? 0x09090909 : 0x07070707;
            lo[r] = __vsub4(((grid_lo >> nshift) & 0x0F0F0F0F) << 3, d8_lo);
            hi[r] = __vsub4(((grid_hi >> nshift) & 0x0F0F0F0F) << 3, d8_hi);
            const int scw = ((const uint16_t*)bx->scales)[s / 2];
            const int sc_lo = 2 * ((scw >> (sh + 0)) & 0x07) + 1;
            const int sc_hi = 2 * ((scw >> (sh + 3)) & 0x07) + 1;
            sc_s[r] = sc_lo | (sc_hi << 8);
        }
        mmq_few_mma_k16_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_s, yf, s, sum_d);
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sum[c][l] += d[l / 2] * sum_d[c][l];
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_mxfp4(const char* const (&x)[2],
                                                             const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_mxfp4* bx = (const block_mxfp4*)x[r] + s;
            const int2 v = get_int_from_table_16(get_int_b1(bx->qs, t), kMxfp4Values);
            lo[r] = v.x;
            hi[r] = v.y;
            d[r] = mxfp4_scale_half(bx->e);
        }
        mmq_few_mma_add<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, d, yf, s, sum);
    }
}

static __device__ __forceinline__ int mmq_few_e2m1_x4(const int q) {
    const uint32_t* table32 = (const uint32_t*)kMxfp4Values;
    const uint32_t low = __byte_perm(table32[0], table32[1], q);
    const uint32_t high = __byte_perm(table32[2], table32[3], q);
    return __byte_perm(low, high, 0x3210 | ((q & 0x8888) >> 1));
}

// NVFP4 has a UE4M3 scale per 16 values: one k=16 MMA per half of a sub-block. Byte i of 16 values holds values i and
// i + 8; lane t takes bytes 2t and 2t + 1, the order of MmqFewLayout::d4_nvfp4.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_nvfp4(const char* const (&x)[2],
                                                             const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int ib = 0; ib < QK_K / QK_NVFP4; ++ib) {
        int q[2][4];
        float sc[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_nvfp4* bx = (const block_nvfp4*)x[r] + ib;
#pragma unroll
            for (int j = 0; j < QK_NVFP4 / QK_NVFP4_SUB; ++j) {
                q[r][j] = mmq_few_e2m1_x4(*(const uint16_t*)(bx->qs + 8 * j + 2 * t));
                sc[r][j] = nvfp4_scale_half(bx->d[j]);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lo[2] = {q[0][2 * h + 0], q[1][2 * h + 0]};
            const int hi[2] = {q[0][2 * h + 1], q[1][2 * h + 1]};
            const float sc_lo[2] = {sc[0][2 * h + 0], sc[1][2 * h + 0]};
            const float sc_hi[2] = {sc[0][2 * h + 1], sc[1][2 * h + 1]};
            mmq_few_mma_k16_add_f32<MMQ_Q8_1_DS_LAYOUT_D4>(lo, hi, sc_lo, sc_hi, yf, 2 * ib + h, sum);
        }
    }
}

// Q1_0: 2 blocks of 128 values per 256-value unit (36 bytes/row). Each 4-bit nibble expands to 4 signed bytes {-1, +1}.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q1_0(const char* const (&x)[2],
                                                            const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const int byte_off = t >> 1;
    const int nibble_shift = (t & 1) << 2;

#pragma unroll
    for (int ib = 0; ib < QK_K / QK1_0; ++ib) {
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r)
            d[r] = __half2float(((const block_q1_0*)x[r])[ib].d);

        float sum_b[ncg][4] = {{0.0f}};
#pragma unroll
        for (int sb = 0; sb < QK1_0 / 32; ++sb) {
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const block_q1_0* bx = (const block_q1_0*)x[r] + ib;
                const uint32_t n_lo = (bx->qs[4 * sb + byte_off] >> nibble_shift) & 0x0Fu;
                const uint32_t n_hi = (bx->qs[4 * sb + 2 + byte_off] >> nibble_shift) & 0x0Fu;
                const uint32_t sel_lo =
                    (n_lo & 1u) | ((n_lo & 2u) << 3) | ((n_lo & 4u) << 6) | ((n_lo & 8u) << 9);
                const uint32_t sel_hi =
                    (n_hi & 1u) | ((n_hi & 2u) << 3) | ((n_hi & 4u) << 6) | ((n_hi & 8u) << 9);
                lo[r] = __byte_perm(0x01FF, 0x01FF, sel_lo);
                hi[r] = __byte_perm(0x01FF, 0x01FF, sel_hi);
            }
            const int s = 4 * ib + sb;
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const mma::tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));
                const float2 dy = mmq_few_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(yf[c], s);
                sum_b[c][0] += dy.x * float(C.x[0]);
                sum_b[c][1] += dy.y * float(C.x[1]);
                sum_b[c][2] += dy.x * float(C.x[2]);
                sum_b[c][3] += dy.y * float(C.x[3]);
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l)
                sum[c][l] += d[l / 2] * sum_b[c][l];
        }
    }
}

// Q2_0: 4 blocks of 64 values per 256-value unit (72 bytes/row). Each byte holds four 2-bit codes in {-1, 0, +1, +2}.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q2_0(const char* const (&x)[2],
                                                            const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int ib = 0; ib < QK_K / QK2_0; ++ib) {
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r)
            d[r] = __half2float(((const block_q2_0*)x[r])[ib].d);

        float sum_b[ncg][4] = {{0.0f}};
#pragma unroll
        for (int sb = 0; sb < QK2_0 / 32; ++sb) {
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const block_q2_0* bx = (const block_q2_0*)x[r] + ib;
                const uint32_t q_lo = bx->qs[8 * sb + t];
                const uint32_t q_hi = bx->qs[8 * sb + 4 + t];
                const uint32_t sel_lo =
                    (q_lo & 0x03u) | ((q_lo & 0x0Cu) << 2) | ((q_lo & 0x30u) << 4) | ((q_lo & 0xC0u) << 6);
                const uint32_t sel_hi =
                    (q_hi & 0x03u) | ((q_hi & 0x0Cu) << 2) | ((q_hi & 0x30u) << 4) | ((q_hi & 0xC0u) << 6);
                lo[r] = __byte_perm(0x020100FF, 0x020100FF, sel_lo);
                hi[r] = __byte_perm(0x020100FF, 0x020100FF, sel_hi);
            }
            const int s = 2 * ib + sb;
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const mma::tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));
                const float2 dy = mmq_few_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(yf[c], s);
                sum_b[c][0] += dy.x * float(C.x[0]);
                sum_b[c][1] += dy.y * float(C.x[1]);
                sum_b[c][2] += dy.x * float(C.x[2]);
                sum_b[c][3] += dy.y * float(C.x[3]);
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l)
                sum[c][l] += d[l / 2] * sum_b[c][l];
        }
    }
}

} // namespace am::kernels
