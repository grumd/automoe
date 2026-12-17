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

inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m256 u8x8_to_f32(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
}

inline __m256 i8x8_to_f32(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}

template <int NT>
void gemm_q8_0_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 34;
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const uint8_t* qs = blk + 2;
            const int64_t off = b * 32;

            const __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            const __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
            const __m256 w0 = _mm256_mul_ps(vd, i8x8_to_f32(q01));
            const __m256 w1 = _mm256_mul_ps(vd, i8x8_to_f32(_mm_srli_si128(q01, 8)));
            const __m256 w2 = _mm256_mul_ps(vd, i8x8_to_f32(q23));
            const __m256 w3 = _mm256_mul_ps(vd, i8x8_to_f32(_mm_srli_si128(q23, 8)));

            for (int k = 0; k < NT; ++k) {
                const float* x = x_ptrs[t0 + k] + off;
                acc[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[k]);
                acc[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[k]);
                acc[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), acc[k]);
                acc[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), acc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
    }
}

template <int NT>
void accum_subblock32_u8_avx2(__m256i q32, __m256 vd, __m256 vm, const float* const* x_ptrs, int t0, int64_t off,
                              __m256 (&acc)[NT]) {
    const __m128i lo16 = _mm256_castsi256_si128(q32);
    const __m128i hi16 = _mm256_extracti128_si256(q32, 1);
    const __m256 w0 = _mm256_fmsub_ps(u8x8_to_f32(lo16), vd, vm);
    const __m256 w1 = _mm256_fmsub_ps(u8x8_to_f32(_mm_srli_si128(lo16, 8)), vd, vm);
    const __m256 w2 = _mm256_fmsub_ps(u8x8_to_f32(hi16), vd, vm);
    const __m256 w3 = _mm256_fmsub_ps(u8x8_to_f32(_mm_srli_si128(hi16, 8)), vd, vm);
    for (int k = 0; k < NT; ++k) {
        const float* x = x_ptrs[t0 + k] + off;
        acc[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[k]);
        acc[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[k]);
        acc[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), acc[k]);
        acc[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), acc[k]);
    }
}

template <int NT>
void gemm_q4_0_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const __m256 vd = _mm256_set1_ps(d);
            const __m256 vb = _mm256_set1_ps(8.0f * d);
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);

            accum_subblock32_u8_avx2<NT>(_mm256_set_m128i(hi, lo), vd, vb, x_ptrs, t0, b * 32, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
    }
}

// Byte j of the result is 0x10 where bit j of the 32-bit qh is set (ggml's bytes_from_bits_32, masked to the fifth
// bit). Byte order matches _mm256_set_m128i(hi, lo): low nibbles are values 0..15, high nibbles 16..31.
inline __m256i q5_high_bits_avx2(uint32_t qh) {
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    const __m256i bytes = _mm256_or_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(int(qh)), shuf),
                                          _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe));
    return _mm256_and_si256(_mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1)), _mm256_set1_epi8(0x10));
}

template <int NT>
void gemm_q5_1_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 24;
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const __m256 vm = _mm256_set1_ps(-fp16_to_fp32_f16c(load_u16(blk + 2)));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
            const __m256i q32 = _mm256_or_si256(_mm256_set_m128i(hi, lo), q5_high_bits_avx2(load_u32(blk + 4)));

            accum_subblock32_u8_avx2<NT>(q32, vd, vm, x_ptrs, t0, b * 32, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
    }
}

template <int NT>
void gemm_q4_k_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m256i vmask = _mm256_set1_epi8(0x0F);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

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

                accum_subblock32_u8_avx2<NT>(qlo, _mm256_set1_ps(d * float(sc0)), _mm256_set1_ps(dmin * float(m0)),
                                             x_ptrs, t0, base + j * 64, acc);
                accum_subblock32_u8_avx2<NT>(qhi, _mm256_set1_ps(d * float(sc1)), _mm256_set1_ps(dmin * float(m1)),
                                             x_ptrs, t0, base + j * 64 + 32, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
    }
}

template <int NT>
void gemm_q5_k_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m256i vmask = _mm256_set1_epi8(0x0F);
    const __m256i v16 = _mm256_set1_epi8(16);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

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

                accum_subblock32_u8_avx2<NT>(q0, _mm256_set1_ps(d * float(sc0)), _mm256_set1_ps(dmin * float(m0)),
                                             x_ptrs, t0, base + j * 64, acc);
                accum_subblock32_u8_avx2<NT>(q1, _mm256_set1_ps(d * float(sc1)), _mm256_set1_ps(dmin * float(m1)),
                                             x_ptrs, t0, base + j * 64 + 32, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
    }
}

template <int NT>
void accum_subblock32_i8_q6k_avx2(__m256i q32, float d, int8_t sc0, int8_t sc1, const float* const* x_ptrs, int t0,
                                  int64_t off, __m256 (&acc)[NT]) {
    const __m128i lo16 = _mm256_castsi256_si128(q32);
    const __m128i hi16 = _mm256_extracti128_si256(q32, 1);
    const __m256 vd0 = _mm256_set1_ps(d * float(sc0));
    const __m256 vd1 = _mm256_set1_ps(d * float(sc1));
    const __m256 w0 = _mm256_mul_ps(i8x8_to_f32(lo16), vd0);
    const __m256 w1 = _mm256_mul_ps(i8x8_to_f32(_mm_srli_si128(lo16, 8)), vd0);
    const __m256 w2 = _mm256_mul_ps(i8x8_to_f32(hi16), vd1);
    const __m256 w3 = _mm256_mul_ps(i8x8_to_f32(_mm_srli_si128(hi16, 8)), vd1);
    for (int k = 0; k < NT; ++k) {
        const float* x = x_ptrs[t0 + k] + off;
        acc[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[k]);
        acc[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[k]);
        acc[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), acc[k]);
        acc[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), acc[k]);
    }
}

template <int NT>
void gemm_q6_k_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const __m256i vmask4 = _mm256_set1_epi8(0x0F);
    const __m256i vmask2 = _mm256_set1_epi8(0x03);
    const __m256i v32 = _mm256_set1_epi8(32);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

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

                accum_subblock32_i8_q6k_avx2<NT>(q1, d, sc_p[0], sc_p[1], x_ptrs, t0, off, acc);
                accum_subblock32_i8_q6k_avx2<NT>(q2, d, sc_p[2], sc_p[3], x_ptrs, t0, off + 32, acc);
                accum_subblock32_i8_q6k_avx2<NT>(q3, d, sc_p[4], sc_p[5], x_ptrs, t0, off + 64, acc);
                accum_subblock32_i8_q6k_avx2<NT>(q4, d, sc_p[6], sc_p[7], x_ptrs, t0, off + 96, acc);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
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

void gemm_q8_0_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q8_0_avx2_t<1>, gemm_q8_0_avx2_t<2>, gemm_q8_0_avx2_t<3>, gemm_q8_0_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q4_0_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q4_0_avx2_t<1>, gemm_q4_0_avx2_t<2>, gemm_q4_0_avx2_t<3>, gemm_q4_0_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q5_1_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q5_1_avx2_t<1>, gemm_q5_1_avx2_t<2>, gemm_q5_1_avx2_t<3>, gemm_q5_1_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q4_k_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q4_k_avx2_t<1>, gemm_q4_k_avx2_t<2>, gemm_q4_k_avx2_t<3>, gemm_q4_k_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q5_k_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q5_k_avx2_t<1>, gemm_q5_k_avx2_t<2>, gemm_q5_k_avx2_t<3>, gemm_q5_k_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_q6_k_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_q6_k_avx2_t<1>, gemm_q6_k_avx2_t<2>, gemm_q6_k_avx2_t<3>, gemm_q6_k_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

template <int NT>
void accum_mxfp4_16_avx2(__m128i nib, __m256 vscale, __m128i lut, const float* const* x_ptrs, int t0, int64_t off,
                         __m256 (&acc)[NT]) {
    const __m128i w8 = _mm_shuffle_epi8(lut, nib);
    const __m256 w0 = _mm256_mul_ps(vscale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8)));
    const __m256 w1 = _mm256_mul_ps(vscale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w8, 8))));
    for (int k = 0; k < NT; ++k) {
        const float* x = x_ptrs[t0 + k] + off;
        acc[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[k]);
        acc[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[k]);
    }
}

template <int NT>
void gemm_mxfp4_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, char(-1), char(-2), char(-3), char(-4), char(-6),
                                      char(-8), char(-12));
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 17;
            const __m256 vscale = _mm256_set1_ps(e8m0_to_fp32_half_scalar(blk[0]));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
            const __m128i lo = _mm_and_si128(q, vmask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), vmask);
            accum_mxfp4_16_avx2<NT>(lo, vscale, lut, x_ptrs, t0, b * 32, acc);
            accum_mxfp4_16_avx2<NT>(hi, vscale, lut, x_ptrs, t0, b * 32 + 16, acc);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = hsum256_ps(acc[k]);
    }
}

// BF16 has no block layout: widen the stored values to fp32 and accumulate in fp32, 8 values per step.
template <int NT>
void gemm_bf16_avx2_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m256 acc[NT];
        for (int k = 0; k < NT; ++k)
            acc[k] = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 8 <= n_in; i += 8) {
            const __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 2 * i));
            const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x_ptrs[t0 + k] + i), acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k) {
            float sum = hsum256_ps(acc[k]);
            for (int64_t j = i; j < n_in; ++j)
                sum += bf16_to_fp32_scalar(load_u16(row + 2 * j)) * x_ptrs[t0 + k][j];
            out[int64_t(t0 + k) * out_stride + out_r] = sum;
        }
    }
}

void gemm_mxfp4_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                     const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_mxfp4_avx2_t<1>, gemm_mxfp4_avx2_t<2>, gemm_mxfp4_avx2_t<3>, gemm_mxfp4_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void gemm_bf16_avx2(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    dispatch_tiles<gemm_bf16_avx2_t<1>, gemm_bf16_avx2_t<2>, gemm_bf16_avx2_t<3>, gemm_bf16_avx2_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

} // namespace

const CpuQuantOps& ops_avx2() {
    static constexpr CpuQuantOps kOps = {
        .q8_0 = gemm_q8_0_avx2,
        .q4_k = gemm_q4_k_avx2,
        .q5_k = gemm_q5_k_avx2,
        .q6_k = gemm_q6_k_avx2,
        .q4_0 = gemm_q4_0_avx2,
        .q5_1 = gemm_q5_1_avx2,
        .bf16 = gemm_bf16_avx2,
        .mxfp4 = gemm_mxfp4_avx2,
    };
    return kOps;
}

} // namespace am::kernels::cpu_detail

#endif
