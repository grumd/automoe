#if defined(__x86_64__) || defined(_M_X64)

#include "kernels/cpu/cpu_quant_internal.h"

#include <algorithm>
#include <cstdint>
#include <immintrin.h>

namespace am::kernels::cpu_detail {
namespace {

inline float fp16_to_fp32_f16c(uint16_t h) {
    return _cvtsh_ss(h);
}

inline __m512 u8x16_to_f32(__m128i v) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v));
}

inline __m512 i8x16_to_f32(__m128i v) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v));
}

template <int NT>
void gemm_q8_0_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 34;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const uint8_t* qs = blk + 2;
            const int64_t off = b * 32;

            const __m512 w0 = _mm512_mul_ps(vd, i8x16_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs))));
            const __m512 w1 =
                _mm512_mul_ps(vd, i8x16_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16))));

            for (int k = 0; k < NT; ++k) {
                const float* x = x_ptrs[t0 + k] + off;
                acc[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x), acc[k]);
                acc[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + 16), acc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void accum_subblock32_u8_avx512(__m256i q32, __m512 vd, __m512 vm, const float* const* x_ptrs, int t0, int64_t off,
                                __m512 (&acc)[NT]) {
    const __m128i lo16 = _mm256_castsi256_si128(q32);
    const __m128i hi16 = _mm256_extracti128_si256(q32, 1);
    const __m512 w0 = _mm512_fmsub_ps(u8x16_to_f32(lo16), vd, vm);
    const __m512 w1 = _mm512_fmsub_ps(u8x16_to_f32(hi16), vd, vm);
    for (int k = 0; k < NT; ++k) {
        const float* x = x_ptrs[t0 + k] + off;
        acc[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x), acc[k]);
        acc[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + 16), acc[k]);
    }
}

template <int NT>
void gemm_q4_0_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vb = _mm512_set1_ps(8.0f * d);
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);

            accum_subblock32_u8_avx512<NT>(_mm256_set_m128i(hi, lo), vd, vb, x_ptrs, t0, b * 32, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q4_1_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 20;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const __m512 vm = _mm512_set1_ps(-fp16_to_fp32_f16c(load_u16(blk + 2)));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);

            accum_subblock32_u8_avx512<NT>(_mm256_set_m128i(hi, lo), vd, vm, x_ptrs, t0, b * 32, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q5_0_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m256i vbit5 = _mm256_set1_epi8(0x10);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 22;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vb = _mm512_set1_ps(16.0f * d);
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
            const __m256i q4 = _mm256_set_m128i(hi, lo);
            const __m256i q32 = _mm256_or_si256(q4, _mm256_maskz_mov_epi8(__mmask32(load_u32(blk + 2)), vbit5));

            accum_subblock32_u8_avx512<NT>(q32, vd, vb, x_ptrs, t0, b * 32, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q5_1_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m256i vbit5 = _mm256_set1_epi8(0x10);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 24;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const __m512 vm = _mm512_set1_ps(-fp16_to_fp32_f16c(load_u16(blk + 2)));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
            // Byte j (low nibbles 0..15, then high nibbles 16..31) takes qh bit j as its fifth bit.
            const __m256i q4 = _mm256_set_m128i(hi, lo);
            const __m256i q32 = _mm256_or_si256(q4, _mm256_maskz_mov_epi8(__mmask32(load_u32(blk + 4)), vbit5));

            accum_subblock32_u8_avx512<NT>(q32, vd, vm, x_ptrs, t0, b * 32, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q4_k_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m256i vmask = _mm256_set1_epi8(0x0F);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 144;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const float dmin = fp16_to_fp32_f16c(load_u16(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const int64_t base = b * 256;

            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * j, scales, sc0, m0);
                get_scale_min_k4(2 * j + 1, scales, sc1, m1);

                const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + j * 32));
                const __m256i qlo = _mm256_and_si256(q, vmask);
                const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(q, 4), vmask);

                accum_subblock32_u8_avx512<NT>(qlo, _mm512_set1_ps(d * float(sc0)), _mm512_set1_ps(dmin * float(m0)),
                                               x_ptrs, t0, base + j * 64, acc);
                accum_subblock32_u8_avx512<NT>(qhi, _mm512_set1_ps(d * float(sc1)), _mm512_set1_ps(dmin * float(m1)),
                                               x_ptrs, t0, base + j * 64 + 32, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q5_k_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m256i vmask = _mm256_set1_epi8(0x0F);
    const __m256i v16 = _mm256_set1_epi8(16);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 176;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const float dmin = fp16_to_fp32_f16c(load_u16(blk + 2));
            const uint8_t* scales = blk + 4;
            const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
            const uint8_t* qs = blk + 48;
            const int64_t base = b * 256;

            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * j, scales, sc0, m0);
                get_scale_min_k4(2 * j + 1, scales, sc1, m1);

                const __m256i vu1 = _mm256_set1_epi8(char(1u << (2 * j)));
                const __m256i vu2 = _mm256_set1_epi8(char(1u << (2 * j + 1)));
                const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu1), vu1), v16);
                const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu2), vu2), v16);

                const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + j * 32));
                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql, vmask), h0);
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), vmask), h1);

                accum_subblock32_u8_avx512<NT>(q0, _mm512_set1_ps(d * float(sc0)), _mm512_set1_ps(dmin * float(m0)),
                                               x_ptrs, t0, base + j * 64, acc);
                accum_subblock32_u8_avx512<NT>(q1, _mm512_set1_ps(d * float(sc1)), _mm512_set1_ps(dmin * float(m1)),
                                               x_ptrs, t0, base + j * 64 + 32, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void accum_subblock32_i8_q6k_avx512(__m256i q32, float d, int8_t sc0, int8_t sc1, const float* const* x_ptrs, int t0,
                                    int64_t off, __m512 (&acc)[NT]) {
    const __m128i lo16 = _mm256_castsi256_si128(q32);
    const __m128i hi16 = _mm256_extracti128_si256(q32, 1);
    const __m512 w0 = _mm512_mul_ps(i8x16_to_f32(lo16), _mm512_set1_ps(d * float(sc0)));
    const __m512 w1 = _mm512_mul_ps(i8x16_to_f32(hi16), _mm512_set1_ps(d * float(sc1)));
    for (int k = 0; k < NT; ++k) {
        const float* x = x_ptrs[t0 + k] + off;
        acc[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x), acc[k]);
        acc[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + 16), acc[k]);
    }
}

template <int NT>
void gemm_q6_k_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m256i vmask4 = _mm256_set1_epi8(0x0F);
    const __m256i vmask2 = _mm256_set1_epi8(0x03);
    const __m256i v32 = _mm256_set1_epi8(32);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = fp16_to_fp32_f16c(load_u16(blk + 208));
            const int64_t base = b * 256;

            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql_p = ql + half * 64;
                const uint8_t* qh_p = qh + half * 32;
                const int8_t* sc_p = scales + half * 8;
                const int64_t off = base + half * 128;

                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p + 32));
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_p));

                const __m256i q1 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql0, vmask4), _mm256_slli_epi16(_mm256_and_si256(qhv, vmask2), 4)),
                    v32);
                const __m256i q2 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql1, vmask4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), vmask2), 4)),
                    v32);
                const __m256i q3 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), vmask4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), vmask2), 4)),
                    v32);
                const __m256i q4 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), vmask4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), vmask2), 4)),
                    v32);

                accum_subblock32_i8_q6k_avx512<NT>(q1, d, sc_p[0], sc_p[1], x_ptrs, t0, off, acc);
                accum_subblock32_i8_q6k_avx512<NT>(q2, d, sc_p[2], sc_p[3], x_ptrs, t0, off + 32, acc);
                accum_subblock32_i8_q6k_avx512<NT>(q3, d, sc_p[4], sc_p[5], x_ptrs, t0, off + 64, acc);
                accum_subblock32_i8_q6k_avx512<NT>(q4, d, sc_p[6], sc_p[7], x_ptrs, t0, off + 96, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <void (*Fn1)(const uint8_t*, uint64_t, int64_t, int64_t, int64_t, const float* const*, int, float*, int64_t),
          void (*Fn2)(const uint8_t*, uint64_t, int64_t, int64_t, int64_t, const float* const*, int, float*, int64_t),
          void (*Fn3)(const uint8_t*, uint64_t, int64_t, int64_t, int64_t, const float* const*, int, float*, int64_t),
          void (*Fn4)(const uint8_t*, uint64_t, int64_t, int64_t, int64_t, const float* const*, int, float*, int64_t)>
void dispatch_tiles(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    int t0 = 0;
    for (; t0 + 4 <= n_tokens; t0 += 4)
        Fn4(weights, row_bytes, n_in, row_begin, row_end, x_ptrs, t0, out, out_stride);
    const int rem = n_tokens - t0;
    if (rem == 3)
        Fn3(weights, row_bytes, n_in, row_begin, row_end, x_ptrs, t0, out, out_stride);
    else if (rem == 2)
        Fn2(weights, row_bytes, n_in, row_begin, row_end, x_ptrs, t0, out, out_stride);
    else if (rem == 1)
        Fn1(weights, row_bytes, n_in, row_begin, row_end, x_ptrs, t0, out, out_stride);
}

void gemm_q8_0_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q8_0_avx512_t<1>, gemm_q8_0_avx512_t<2>, gemm_q8_0_avx512_t<3>, gemm_q8_0_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q4_0_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q4_0_avx512_t<1>, gemm_q4_0_avx512_t<2>, gemm_q4_0_avx512_t<3>, gemm_q4_0_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q4_1_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q4_1_avx512_t<1>, gemm_q4_1_avx512_t<2>, gemm_q4_1_avx512_t<3>, gemm_q4_1_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q5_1_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q5_1_avx512_t<1>, gemm_q5_1_avx512_t<2>, gemm_q5_1_avx512_t<3>, gemm_q5_1_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q4_k_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q4_k_avx512_t<1>, gemm_q4_k_avx512_t<2>, gemm_q4_k_avx512_t<3>, gemm_q4_k_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q5_k_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q5_k_avx512_t<1>, gemm_q5_k_avx512_t<2>, gemm_q5_k_avx512_t<3>, gemm_q5_k_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q6_k_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q6_k_avx512_t<1>, gemm_q6_k_avx512_t<2>, gemm_q6_k_avx512_t<3>, gemm_q6_k_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

template <int NT>
void accum_mxfp4_16_avx512(__m128i nib, __m512 vscale, __m128i lut, const float* const* x_ptrs, int t0, int64_t off,
                           __m512 (&acc)[NT]) {
    const __m128i w8 = _mm_shuffle_epi8(lut, nib);
    const __m512 w = _mm512_mul_ps(vscale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8)));
    for (int k = 0; k < NT; ++k) {
        const float* x = x_ptrs[t0 + k] + off;
        acc[k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x), acc[k]);
    }
}

template <int NT>
void gemm_mxfp4_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, char(-1), char(-2), char(-3), char(-4), char(-6),
                                      char(-8), char(-12));
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 17;
            const __m512 vscale = _mm512_set1_ps(e8m0_to_fp32_half_scalar(blk[0]));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
            accum_mxfp4_16_avx512<NT>(lo, vscale, lut, x_ptrs, t0, b * 32, acc);
            accum_mxfp4_16_avx512<NT>(hi, vscale, lut, x_ptrs, t0, b * 32 + 16, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

// BF16 has no block layout: widen each stored value to fp32 and accumulate in fp32, 16 values per step.
template <int NT>
void gemm_bf16_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= n_in; i += 16) {
            const __m256i w16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 2 * i));
            const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(w16), 16));
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x_ptrs[t0 + k] + i), acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k) {
            float sum = _mm512_reduce_add_ps(acc[k]);
            for (int64_t j = i; j < n_in; ++j)
                sum += bf16_to_fp32_scalar(load_u16(row + 2 * j)) * x_ptrs[t0 + k][j];
            out[int64_t(t0 + k) * out_stride + out_r] = sum;
        }
    }
}

void gemm_mxfp4_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_mxfp4_avx512_t<1>, gemm_mxfp4_avx512_t<2>, gemm_mxfp4_avx512_t<3>, gemm_mxfp4_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

template <int NT>
void gemm_nvfp4_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 64;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, char(-1), char(-2), char(-3), char(-4), char(-6),
                                      char(-8), char(-12));
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 36;
            const __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
            const __m128i lo01 = _mm_and_si128(q01, vmask);
            const __m128i hi01 = _mm_and_si128(_mm_srli_epi16(q01, 4), vmask);
            accum_mxfp4_16_avx512<NT>(_mm_unpacklo_epi64(lo01, hi01), _mm512_set1_ps(ue4m3_to_fp32_half_scalar(blk[0])),
                                      lut, x_ptrs, t0, b * 64 + 0, acc);
            accum_mxfp4_16_avx512<NT>(_mm_unpackhi_epi64(lo01, hi01), _mm512_set1_ps(ue4m3_to_fp32_half_scalar(blk[1])),
                                      lut, x_ptrs, t0, b * 64 + 16, acc);

            const __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 20));
            const __m128i lo23 = _mm_and_si128(q23, vmask);
            const __m128i hi23 = _mm_and_si128(_mm_srli_epi16(q23, 4), vmask);
            accum_mxfp4_16_avx512<NT>(_mm_unpacklo_epi64(lo23, hi23), _mm512_set1_ps(ue4m3_to_fp32_half_scalar(blk[2])),
                                      lut, x_ptrs, t0, b * 64 + 32, acc);
            accum_mxfp4_16_avx512<NT>(_mm_unpackhi_epi64(lo23, hi23), _mm512_set1_ps(ue4m3_to_fp32_half_scalar(blk[3])),
                                      lut, x_ptrs, t0, b * 64 + 48, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

void gemm_nvfp4_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_nvfp4_avx512_t<1>, gemm_nvfp4_avx512_t<2>, gemm_nvfp4_avx512_t<3>, gemm_nvfp4_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_bf16_avx512(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_bf16_avx512_t<1>, gemm_bf16_avx512_t<2>, gemm_bf16_avx512_t<3>, gemm_bf16_avx512_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

template <int NT>
void accum_subblock16_i8_avx512(const int8_t* q16, __m512 vd, const float* const* x_ptrs, int t0, int64_t off,
                                __m512 (&acc)[NT]) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q16));
    const __m512 w = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)));
    for (int k = 0; k < NT; ++k)
        acc[k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t0 + k] + off), acc[k]);
}

template <int NT>
void accum_subblock32_i8_avx512(const int8_t* q32, __m512 vd, const float* const* x_ptrs, int t0, int64_t off,
                                __m512 (&acc)[NT]) {
    accum_subblock16_i8_avx512<NT>(q32, vd, x_ptrs, t0, off, acc);
    accum_subblock16_i8_avx512<NT>(q32 + 16, vd, x_ptrs, t0, off + 16, acc);
}

template <int NT>
void accum_subblock16_u8_dm_avx512(__m128i q16, __m512 vd, __m512 vm, const float* const* x_ptrs, int t0, int64_t off,
                                   __m512 (&acc)[NT]) {
    const __m512 w = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q16)), vd, vm);
    for (int k = 0; k < NT; ++k)
        acc[k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t0 + k] + off), acc[k]);
}

template <int NT>
void gemm_q2_k_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m128i vmask3 = _mm_set1_epi8(3);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 84;
            const uint8_t* scales = blk;
            const uint8_t* qs = blk + 16;
            const float d = fp16_to_fp32_f16c(load_u16(blk + 80));
            const float dmin = fp16_to_fp32_f16c(load_u16(blk + 82));
            const int64_t base = b * 256;
            for (int n = 0; n < 2; ++n) {
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * n));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * n + 16));
                const uint8_t* sc = scales + 8 * n;
                for (int j = 0; j < 4; ++j) {
                    const int sh = 2 * j;
                    const __m128i v0 = _mm_and_si128(_mm_srli_epi16(q_lo, sh), vmask3);
                    const __m128i v1 = _mm_and_si128(_mm_srli_epi16(q_hi, sh), vmask3);
                    const int64_t off = base + 128 * n + 32 * j;
                    accum_subblock16_u8_dm_avx512<NT>(v0, _mm512_set1_ps(d * float(sc[2 * j] & 0x0Fu)),
                                                      _mm512_set1_ps(dmin * float(sc[2 * j] >> 4)), x_ptrs, t0, off,
                                                      acc);
                    accum_subblock16_u8_dm_avx512<NT>(v1, _mm512_set1_ps(d * float(sc[2 * j + 1] & 0x0Fu)),
                                                      _mm512_set1_ps(dmin * float(sc[2 * j + 1] >> 4)), x_ptrs, t0,
                                                      off + 16, acc);
                }
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q3_k_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m128i vmask3 = _mm_set1_epi8(3);
    const __m128i vfour = _mm_set1_epi8(4);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 110;
            const __m128i hm_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
            const __m128i hm_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
            const uint8_t* qs = blk + 32;
            int8_t sc[16];
            unpack_scales_q3_k(blk + 96, sc);
            const float d = fp16_to_fp32_f16c(load_u16(blk + 108));
            const int64_t base = b * 256;
            for (int n = 0; n < 2; ++n) {
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * n));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * n + 16));
                for (int j = 0; j < 4; ++j) {
                    const int sh = 2 * j;
                    const __m128i vm = _mm_set1_epi8(char(1u << (4 * n + j)));
                    const __m128i sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm_lo, vm), _mm_setzero_si128()),
                                                       vfour);
                    const __m128i sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm_hi, vm), _mm_setzero_si128()),
                                                       vfour);
                    const __m128i v0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q_lo, sh), vmask3), sub0);
                    const __m128i v1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q_hi, sh), vmask3), sub1);
                    const __m512 w0 = _mm512_mul_ps(_mm512_set1_ps(d * float(sc[8 * n + 2 * j])),
                                                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v0)));
                    const __m512 w1 = _mm512_mul_ps(_mm512_set1_ps(d * float(sc[8 * n + 2 * j + 1])),
                                                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v1)));
                    const int64_t off = base + 128 * n + 32 * j;
                    for (int k = 0; k < NT; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        acc[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x), acc[k]);
                        acc[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + 16), acc[k]);
                    }
                }
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq4_nl_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                          const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
            accum_mxfp4_16_avx512<NT>(lo, vd, lut, x_ptrs, t0, b * 32, acc);
            accum_mxfp4_16_avx512<NT>(hi, vd, lut, x_ptrs, t0, b * 32 + 16, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq4_xs_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
                          int64_t row_end, const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 136;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const uint16_t scales_h = load_u16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            const int64_t base = b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls =
                    int((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
                const __m512 vscale = _mm512_set1_ps(d * float(ls - 32));
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16 * ib));
                const __m128i lo = _mm_and_si128(q, vmask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
                accum_mxfp4_16_avx512<NT>(lo, vscale, lut, x_ptrs, t0, base + 32 * ib, acc);
                accum_mxfp4_16_avx512<NT>(hi, vscale, lut, x_ptrs, t0, base + 32 * ib + 16, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

inline __m512i load_iq3xxs_16_avx512(const uint8_t* p) {
    const uint64_t w0 = uint64_t(iq3xxs_grid[p[0]]) | (uint64_t(iq3xxs_grid[p[1]]) << 32);
    const uint64_t w1 = uint64_t(iq3xxs_grid[p[2]]) | (uint64_t(iq3xxs_grid[p[3]]) << 32);
    const uint64_t w2 = uint64_t(iq3xxs_grid[p[4]]) | (uint64_t(iq3xxs_grid[p[5]]) << 32);
    const uint64_t w3 = uint64_t(iq3xxs_grid[p[6]]) | (uint64_t(iq3xxs_grid[p[7]]) << 32);
    const uint64_t w4 = uint64_t(iq3xxs_grid[p[8]]) | (uint64_t(iq3xxs_grid[p[9]]) << 32);
    const uint64_t w5 = uint64_t(iq3xxs_grid[p[10]]) | (uint64_t(iq3xxs_grid[p[11]]) << 32);
    const uint64_t w6 = uint64_t(iq3xxs_grid[p[12]]) | (uint64_t(iq3xxs_grid[p[13]]) << 32);
    const uint64_t w7 = uint64_t(iq3xxs_grid[p[14]]) | (uint64_t(iq3xxs_grid[p[15]]) << 32);
    return _mm512_setr_epi64(int64_t(w0), int64_t(w1), int64_t(w2), int64_t(w3), int64_t(w4), int64_t(w5), int64_t(w6),
                             int64_t(w7));
}

inline __m512i load_iq3s_16_avx512(const uint8_t* p, uint32_t qh) {
    auto entry = [p, qh](int i) -> uint64_t { return iq3s_grid[uint32_t(p[i]) | (((qh >> i) & 1u) << 8)]; };
    const uint64_t w0 = entry(0) | (entry(1) << 32);
    const uint64_t w1 = entry(2) | (entry(3) << 32);
    const uint64_t w2 = entry(4) | (entry(5) << 32);
    const uint64_t w3 = entry(6) | (entry(7) << 32);
    const uint64_t w4 = entry(8) | (entry(9) << 32);
    const uint64_t w5 = entry(10) | (entry(11) << 32);
    const uint64_t w6 = entry(12) | (entry(13) << 32);
    const uint64_t w7 = entry(14) | (entry(15) << 32);
    return _mm512_setr_epi64(int64_t(w0), int64_t(w1), int64_t(w2), int64_t(w3), int64_t(w4), int64_t(w5), int64_t(w6),
                             int64_t(w7));
}

inline __m512i load_iq2s_8_avx512(const uint8_t* p, uint32_t qh) {
    auto entry = [p, qh](int i) -> int64_t {
        return int64_t(iq2s_grid[uint32_t(p[i]) | (((qh >> (2 * i)) & 3u) << 8)]);
    };
    return _mm512_setr_epi64(entry(0), entry(1), entry(2), entry(3), entry(4), entry(5), entry(6), entry(7));
}

inline void accum_pair64_signed_avx512(__m512i g, __mmask64 sm, __m512 dl_lo, __m512 dl_hi, const __m512& x0,
                                       const __m512& x1, const __m512& x2, const __m512& x3, __m512& acc) {
    const __m512i sg = _mm512_mask_sub_epi8(g, sm, _mm512_setzero_si512(), g);
    const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(sg)));
    const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 1)));
    const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 2)));
    const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 3)));
    acc = _mm512_fmadd_ps(dl_lo, _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0)), acc);
    acc = _mm512_fmadd_ps(dl_hi, _mm512_fmadd_ps(w3, x3, _mm512_mul_ps(w2, x2)), acc);
}

template <int NT>
void gemm_iq3_xxs_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                           const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    int64_t r = row_begin;
    if constexpr (NT == 1) {
        for (; r + 2 <= row_end; r += 2) {
            const uint8_t* row0 = weights + uint64_t(r) * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk0 = row0 + b * 98;
                const uint8_t* blk1 = row1 + b * 98;
                const float d0 = fp16_to_fp32_f16c(load_u16(blk0)) * 0.25f;
                const float d1 = fp16_to_fp32_f16c(load_u16(blk1)) * 0.25f;
                const float* xb = x_ptrs[t0] + b * 256;
                for (int pair = 0; pair < 4; ++pair) {
                    const float* xp = xb + pair * 64;
                    const __m512 x0 = _mm512_loadu_ps(xp);
                    const __m512 x1 = _mm512_loadu_ps(xp + 16);
                    const __m512 x2 = _mm512_loadu_ps(xp + 32);
                    const __m512 x3 = _mm512_loadu_ps(xp + 48);

                    const uint32_t a0l = load_u32(blk0 + 66 + pair * 8);
                    const uint32_t a0h = load_u32(blk0 + 66 + pair * 8 + 4);
                    accum_pair64_signed_avx512(load_iq3xxs_16_avx512(blk0 + 2 + pair * 16),
                                               __mmask64(expand_ksigns_8_u64(a0l, a0h)),
                                               _mm512_set1_ps(d0 * float(2u * (a0l >> 28) + 1u)),
                                               _mm512_set1_ps(d0 * float(2u * (a0h >> 28) + 1u)), x0, x1, x2, x3, acc0);

                    const uint32_t a1l = load_u32(blk1 + 66 + pair * 8);
                    const uint32_t a1h = load_u32(blk1 + 66 + pair * 8 + 4);
                    accum_pair64_signed_avx512(load_iq3xxs_16_avx512(blk1 + 2 + pair * 16),
                                               __mmask64(expand_ksigns_8_u64(a1l, a1h)),
                                               _mm512_set1_ps(d1 * float(2u * (a1l >> 28) + 1u)),
                                               _mm512_set1_ps(d1 * float(2u * (a1h >> 28) + 1u)), x0, x1, x2, x3, acc1);
                }
            }
            const int64_t out_r = r - row_begin;
            out[int64_t(t0) * out_stride + out_r] = _mm512_reduce_add_ps(acc0);
            out[int64_t(t0) * out_stride + out_r + 1] = _mm512_reduce_add_ps(acc1);
        }
    }
    for (; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 98;
            const float d = fp16_to_fp32_f16c(load_u16(blk)) * 0.25f;
            const int64_t base = b * 256;
            for (int pair = 0; pair < 4; ++pair) {
                const uint32_t al = load_u32(blk + 66 + pair * 8);
                const uint32_t ah = load_u32(blk + 66 + pair * 8 + 4);
                const __m512i g = load_iq3xxs_16_avx512(blk + 2 + pair * 16);
                const __m512i sg =
                    _mm512_mask_sub_epi8(g, __mmask64(expand_ksigns_8_u64(al, ah)), _mm512_setzero_si512(), g);
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(sg)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 2)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 3)));
                const __m512 dl_lo = _mm512_set1_ps(d * float(2u * (al >> 28) + 1u));
                const __m512 dl_hi = _mm512_set1_ps(d * float(2u * (ah >> 28) + 1u));
                const int64_t off = base + pair * 64;
                for (int k = 0; k < NT; ++k) {
                    const float* xp = x_ptrs[t0 + k] + off;
                    const __m512 s_lo =
                        _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                    const __m512 s_hi =
                        _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), _mm512_mul_ps(w2, _mm512_loadu_ps(xp + 32)));
                    acc[k] = _mm512_fmadd_ps(dl_lo, s_lo, acc[k]);
                    acc[k] = _mm512_fmadd_ps(dl_hi, s_hi, acc[k]);
                }
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq3_s_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    int64_t r = row_begin;
    if constexpr (NT == 1) {
        for (; r + 2 <= row_end; r += 2) {
            const uint8_t* row0 = weights + uint64_t(r) * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk0 = row0 + b * 110;
                const uint8_t* blk1 = row1 + b * 110;
                const float d0 = fp16_to_fp32_f16c(load_u16(blk0));
                const float d1 = fp16_to_fp32_f16c(load_u16(blk1));
                const float* xb = x_ptrs[t0] + b * 256;
                for (int pair = 0; pair < 4; ++pair) {
                    const float* xp = xb + pair * 64;
                    const __m512 x0 = _mm512_loadu_ps(xp);
                    const __m512 x1 = _mm512_loadu_ps(xp + 16);
                    const __m512 x2 = _mm512_loadu_ps(xp + 32);
                    const __m512 x3 = _mm512_loadu_ps(xp + 48);

                    const uint32_t s0 = blk0[106 + pair];
                    accum_pair64_signed_avx512(
                        load_iq3s_16_avx512(blk0 + 2 + pair * 16, load_u16(blk0 + 66 + pair * 2)),
                        __mmask64(load_u64(blk0 + 74 + pair * 8)), _mm512_set1_ps(d0 * float(1u + 2u * (s0 & 0x0Fu))),
                        _mm512_set1_ps(d0 * float(1u + 2u * (s0 >> 4))), x0, x1, x2, x3, acc0);

                    const uint32_t s1 = blk1[106 + pair];
                    accum_pair64_signed_avx512(
                        load_iq3s_16_avx512(blk1 + 2 + pair * 16, load_u16(blk1 + 66 + pair * 2)),
                        __mmask64(load_u64(blk1 + 74 + pair * 8)), _mm512_set1_ps(d1 * float(1u + 2u * (s1 & 0x0Fu))),
                        _mm512_set1_ps(d1 * float(1u + 2u * (s1 >> 4))), x0, x1, x2, x3, acc1);
                }
            }
            const int64_t out_r = r - row_begin;
            out[int64_t(t0) * out_stride + out_r] = _mm512_reduce_add_ps(acc0);
            out[int64_t(t0) * out_stride + out_r + 1] = _mm512_reduce_add_ps(acc1);
        }
    }
    for (; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 110;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const int64_t base = b * 256;
            for (int pair = 0; pair < 4; ++pair) {
                const uint32_t sb = blk[106 + pair];
                const __m512i g = load_iq3s_16_avx512(blk + 2 + pair * 16, load_u16(blk + 66 + pair * 2));
                const __m512i sg =
                    _mm512_mask_sub_epi8(g, __mmask64(load_u64(blk + 74 + pair * 8)), _mm512_setzero_si512(), g);
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(sg)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 2)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 3)));
                const __m512 dl_lo = _mm512_set1_ps(d * float(1u + 2u * (sb & 0x0Fu)));
                const __m512 dl_hi = _mm512_set1_ps(d * float(1u + 2u * (sb >> 4)));
                const int64_t off = base + pair * 64;
                for (int k = 0; k < NT; ++k) {
                    const float* xp = x_ptrs[t0 + k] + off;
                    const __m512 s_lo =
                        _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                    const __m512 s_hi =
                        _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), _mm512_mul_ps(w2, _mm512_loadu_ps(xp + 32)));
                    acc[k] = _mm512_fmadd_ps(dl_lo, s_lo, acc[k]);
                    acc[k] = _mm512_fmadd_ps(dl_hi, s_hi, acc[k]);
                }
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq2_xxs_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
                           int64_t row_end, const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 66;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const int64_t base = b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* sb = blk + 2 + 8 * ib;
                const uint32_t aux32 = load_u32(sb + 4);
                int8_t q[32];
                decode_iq2_xxs_subblock(sb, aux32, q);
                accum_subblock32_i8_avx512<NT>(q, _mm512_set1_ps(d * float(2u * (aux32 >> 28) + 1u) * 0.125f), x_ptrs,
                                               t0, base + 32 * ib, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq2_xs_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
                          int64_t row_end, const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 74;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const int64_t base = b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t qs4[4];
                for (int l = 0; l < 4; ++l)
                    qs4[l] = load_u16(blk + 2 + 8 * ib + 2 * l);
                int8_t q[32];
                decode_iq2_xs_subblock(qs4, q);
                const uint8_t sc = blk[66 + ib];
                accum_subblock16_i8_avx512<NT>(q, _mm512_set1_ps(d * float(2u * (sc & 0x0Fu) + 1u) * 0.125f), x_ptrs,
                                               t0, base + 32 * ib, acc);
                accum_subblock16_i8_avx512<NT>(q + 16, _mm512_set1_ps(d * float(2u * (sc >> 4) + 1u) * 0.125f), x_ptrs,
                                               t0, base + 32 * ib + 16, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq2_s_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 82;
            const float d = fp16_to_fp32_f16c(load_u16(blk)) * 0.125f;
            const int64_t base = b * 256;
            for (int pair = 0; pair < 4; ++pair) {
                const __m512i g = load_iq2s_8_avx512(blk + 2 + pair * 8, load_u16(blk + 66 + pair * 2));
                const __m512i sg =
                    _mm512_mask_sub_epi8(g, __mmask64(load_u64(blk + 34 + pair * 8)), _mm512_setzero_si512(), g);
                const uint32_t s0 = blk[74 + pair * 2];
                const uint32_t s1 = blk[74 + pair * 2 + 1];
                const __m512 w0 = _mm512_mul_ps(_mm512_set1_ps(d * float(2u * (s0 & 0x0Fu) + 1u)),
                                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(sg))));
                const __m512 w1 =
                    _mm512_mul_ps(_mm512_set1_ps(d * float(2u * (s0 >> 4) + 1u)),
                                  _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 1))));
                const __m512 w2 =
                    _mm512_mul_ps(_mm512_set1_ps(d * float(2u * (s1 & 0x0Fu) + 1u)),
                                  _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 2))));
                const __m512 w3 =
                    _mm512_mul_ps(_mm512_set1_ps(d * float(2u * (s1 >> 4) + 1u)),
                                  _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(sg, 3))));
                const int64_t off = base + pair * 64;
                for (int k = 0; k < NT; ++k) {
                    const float* xp = x_ptrs[t0 + k] + off;
                    acc[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc[k]);
                    acc[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc[k]);
                    acc[k] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp + 32), acc[k]);
                    acc[k] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), acc[k]);
                }
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq1_s_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 50;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const int64_t base = b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = load_u16(blk + 34 + 2 * ib);
                const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
                const float delta = (qh & 0x8000u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = uint32_t(blk[2 + 4 * ib + l]) | (((uint32_t(qh) >> (3 * l)) & 7u) << 8);
                    decode_iq1_group8(idx, q + 8 * l);
                }
                const __m512 vd = _mm512_set1_ps(dl);
                const __m512 vm = _mm512_set1_ps(-dl * delta);
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
                accum_subblock32_u8_avx512<NT>(q32, vd, vm, x_ptrs, t0, base + 32 * ib, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq1_m_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 56;
            uint16_t sc[4];
            for (int i = 0; i < 4; ++i)
                sc[i] = load_u16(blk + 48 + 2 * i);
            const uint16_t d_bits = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) |
                                             (sc[3] & 0xF000u));
            const float d = fp16_to_fp32_f16c(d_bits);
            const int64_t base = b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t tmp = sc[ib / 2] >> (6 * (ib % 2));
                const float dl[2] = {
                    d * float(2u * (tmp & 7u) + 1u),
                    d * float(2u * ((tmp >> 3) & 7u) + 1u),
                };
                for (int h = 0; h < 2; ++h) {
                    const uint8_t qh_byte = blk[32 + 2 * ib + h];
                    const uint32_t idx0 = uint32_t(blk[4 * ib + 2 * h + 0]) | ((uint32_t(qh_byte) & 7u) << 8);
                    const uint32_t idx1 = uint32_t(blk[4 * ib + 2 * h + 1]) | (((uint32_t(qh_byte) >> 4) & 7u) << 8);
                    const float delta0 = (qh_byte & 0x08u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                    const float delta1 = (qh_byte & 0x80u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                    uint8_t q[16];
                    decode_iq1_group8(idx0, q);
                    decode_iq1_group8(idx1, q + 8);
                    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
                    const __m512 vd = _mm512_set1_ps(dl[h]);
                    const __m512 vdelta = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dl[h] * delta0)),
                                                             _mm256_set1_ps(dl[h] * delta1), 1);
                    const __m512 w = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q16)), vd, vdelta);
                    const int64_t off = base + 32 * ib + 16 * h;
                    for (int k = 0; k < NT; ++k)
                        acc[k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t0 + k] + off), acc[k]);
                }
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q1_0_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 128;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vneg_d = _mm512_set1_ps(-d);
            const uint8_t* qs = blk + 2;
            const int64_t base = b * 128;
            for (int i = 0; i < 8; ++i) {
                const __mmask16 mask = __mmask16(load_u16(qs + 2 * i));
                const __m512 w = _mm512_mask_mov_ps(vneg_d, mask, vd);
                const int64_t off = base + 16 * i;
                for (int k = 0; k < NT; ++k)
                    acc[k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t0 + k] + off), acc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_q2_0_avx512_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 64;
    const __m512i vshift = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i vmask = _mm512_set1_epi32(3);
    const __m512 vlut =
        _mm512_setr_ps(-1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const __m512 vlut_d = _mm512_mul_ps(vlut, _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk))));
            const uint8_t* qs = blk + 2;
            const int64_t base = b * 64;
            for (int i = 0; i < 4; ++i) {
                const __m512i idx =
                    _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(int(load_u32(qs + 4 * i))), vshift), vmask);
                const __m512 w = _mm512_permutexvar_ps(idx, vlut_d);
                const int64_t off = base + 16 * i;
                for (int k = 0; k < NT; ++k)
                    acc[k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t0 + k] + off), acc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

#define AM_DEF_AVX512_DISPATCH_(fn, tmpl)                                                                              \
    void fn(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,              \
            const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {                                \
        dispatch_tiles<tmpl<1>, tmpl<2>, tmpl<3>, tmpl<4>>(weights, row_bytes, n_in, row_begin, row_end, x_ptrs,       \
                                                           n_tokens, out, out_stride);                                 \
    }
AM_DEF_AVX512_DISPATCH_(gemm_q2_k_avx512, gemm_q2_k_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_q3_k_avx512, gemm_q3_k_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_q5_0_avx512, gemm_q5_0_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq4_nl_avx512, gemm_iq4_nl_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq4_xs_avx512, gemm_iq4_xs_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq3_xxs_avx512, gemm_iq3_xxs_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq3_s_avx512, gemm_iq3_s_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq2_xxs_avx512, gemm_iq2_xxs_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq2_xs_avx512, gemm_iq2_xs_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq2_s_avx512, gemm_iq2_s_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq1_s_avx512, gemm_iq1_s_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_iq1_m_avx512, gemm_iq1_m_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_q1_0_avx512, gemm_q1_0_avx512_t)
AM_DEF_AVX512_DISPATCH_(gemm_q2_0_avx512, gemm_q2_0_avx512_t)
#undef AM_DEF_AVX512_DISPATCH_

} // namespace

const CpuQuantOps& ops_avx512() {
    static constexpr CpuQuantOps kOps = {
        .Q8_0 = gemm_q8_0_avx512,
        .Q2_K = gemm_q2_k_avx512,
        .Q3_K = gemm_q3_k_avx512,
        .Q4_K = gemm_q4_k_avx512,
        .Q5_K = gemm_q5_k_avx512,
        .Q6_K = gemm_q6_k_avx512,
        .Q4_0 = gemm_q4_0_avx512,
        .Q4_1 = gemm_q4_1_avx512,
        .Q5_0 = gemm_q5_0_avx512,
        .Q5_1 = gemm_q5_1_avx512,
        .IQ4_NL = gemm_iq4_nl_avx512,
        .IQ4_XS = gemm_iq4_xs_avx512,
        .IQ3_XXS = gemm_iq3_xxs_avx512,
        .IQ3_S = gemm_iq3_s_avx512,
        .IQ2_XXS = gemm_iq2_xxs_avx512,
        .IQ2_XS = gemm_iq2_xs_avx512,
        .IQ2_S = gemm_iq2_s_avx512,
        .IQ1_S = gemm_iq1_s_avx512,
        .IQ1_M = gemm_iq1_m_avx512,
        .MXFP4 = gemm_mxfp4_avx512,
        .NVFP4 = gemm_nvfp4_avx512,
        .Q1_0 = gemm_q1_0_avx512,
        .Q2_0 = gemm_q2_0_avx512,
        .BF16 = gemm_bf16_avx512,
    };
    return kOps;
}

} // namespace am::kernels::cpu_detail

#endif
