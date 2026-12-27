#if defined(__x86_64__) || defined(_M_X64)

#include "kernels/cpu/cpu_quant_internal.h"

#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace am::kernels::cpu_detail {
namespace {

inline float fp16_to_fp32_f16c(uint16_t h) {
    return _cvtsh_ss(h);
}

// Three-plane int8 decomposition of a 256-value fp32 activation superblock:
//   x[i] ~= d0 * q0[i] + d1 * q1[i] + d2 * q2[i],  q*[i] in [-127, 127].
// Three signed 8-bit planes give ~21 bits of mantissa precision (~1.7e-7 rel-RMS vs scalar fp32) while keeping
// every dot product on AVX-512 VNNI vpdpbusd (u8 * i8 -> i32). Clamping to [-127, 127] makes -q exact in int8.
// Exact 16-element fp32 sums feed the Q2_K min and Q3_K +4 bias correction terms.
struct TripleQ8K {
    float d0;
    float d1;
    float d2;
    alignas(64) int8_t q0[256];
    alignas(64) int8_t q1[256];
    alignas(64) int8_t q2[256];
    alignas(64) float bsum_f32[16];
};

// Guard against denormal amax where 127.0f / amax could overflow to +inf and produce NaN via 0 * inf.
inline float safe_inv_scale(float amax) {
    return amax >= 1e-30f ? (127.0f / amax) : 0.0f;
}

inline void quantize_plane(const float* src, float* res, int8_t* dst, float& out_d) {
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v127 = _mm512_set1_ps(127.0f);
    const __m512 vm127 = _mm512_set1_ps(-127.0f);

    __m512 vmax = _mm512_setzero_ps();
    for (int i = 0; i < 256; i += 16)
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(src + i), vabs));
    const float amax = _mm512_reduce_max_ps(vmax);
    const float id = safe_inv_scale(amax);
    const float d = id > 0.0f ? (amax / 127.0f) : 0.0f;
    out_d = d;

    const __m512 vd = _mm512_set1_ps(d);
    const __m512 vid = _mm512_set1_ps(id);
    for (int i = 0; i < 256; i += 16) {
        const __m512 xv = _mm512_loadu_ps(src + i);
        const __m512 qf = _mm512_max_ps(
            _mm512_min_ps(_mm512_roundscale_ps(_mm512_mul_ps(xv, vid), _MM_FROUND_TO_NEAREST_INT), v127), vm127);
        if (res != nullptr)
            _mm512_store_ps(res + i, _mm512_fnmadd_ps(qf, vd, xv));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qf)));
    }
}

void quantize_triple_q8k(const float* x, int64_t n_in, TripleQ8K* dst, bool need_bsum) {
    const int64_t nb = n_in / 256;
    alignas(64) float r1[256];
    alignas(64) float r2[256];
    for (int64_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        if (need_bsum) {
            for (int i = 0; i < 16; ++i)
                dst[b].bsum_f32[i] = _mm512_reduce_add_ps(_mm512_loadu_ps(xb + i * 16));
        }
        quantize_plane(xb, r1, dst[b].q0, dst[b].d0);
        quantize_plane(r1, r2, dst[b].q1, dst[b].d1);
        quantize_plane(r2, nullptr, dst[b].q2, dst[b].d2);
    }
}

// Stack-backed storage for up to NT * 32 blocks (n_in <= 8192) to avoid heap allocation on decode hot paths.
template <int NT>
struct TripleQ8KTile {
    static constexpr int64_t kStackBlocks = 32;
    alignas(64) TripleQ8K stack_buf[NT * kStackBlocks];
    std::vector<TripleQ8K> heap_buf;
    TripleQ8K* base = nullptr;
    int64_t nb = 0;

    TripleQ8KTile(const float* const* x_ptrs, int t0, int64_t n_in, bool need_bsum) : nb(n_in / 256) {
        if (nb <= kStackBlocks) {
            base = stack_buf;
        } else {
            heap_buf.resize(static_cast<size_t>(NT) * static_cast<size_t>(nb));
            base = heap_buf.data();
        }
        for (int k = 0; k < NT; ++k)
            quantize_triple_q8k(x_ptrs[t0 + k], n_in, base + int64_t(k) * nb, need_bsum);
    }

    const TripleQ8K& operator()(int k, int64_t b) const { return base[int64_t(k) * nb + b]; }
};

inline __m512i load_iq3xxs_16(const uint8_t* p) {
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

inline __m512i load_iq3s_16(const uint8_t* p, uint32_t qh) {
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

inline __m512i load_iq2xxs_8(const uint8_t* sb_l, const uint8_t* sb_h) {
    return _mm512_setr_epi64(int64_t(iq2xxs_grid[sb_l[0]]), int64_t(iq2xxs_grid[sb_l[1]]),
                             int64_t(iq2xxs_grid[sb_l[2]]), int64_t(iq2xxs_grid[sb_l[3]]),
                             int64_t(iq2xxs_grid[sb_h[0]]), int64_t(iq2xxs_grid[sb_h[1]]),
                             int64_t(iq2xxs_grid[sb_h[2]]), int64_t(iq2xxs_grid[sb_h[3]]));
}

inline __m512i load_iq2xs_8(const uint8_t* p, uint64_t& sign_mask) {
    int64_t g[8];
    uint64_t sm = 0;
    for (int i = 0; i < 8; ++i) {
        const uint16_t q = load_u16(p + 2 * i);
        g[i] = int64_t(iq2xs_grid[q & 0x1FFu]);
        sm |= uint64_t(unpack_ksigns_byte(uint8_t(q >> 9))) << (8 * i);
    }
    sign_mask = sm;
    return _mm512_setr_epi64(g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
}

inline __m512i load_iq2s_8(const uint8_t* p, uint32_t qh) {
    auto entry = [p, qh](int i) -> int64_t {
        return int64_t(iq2s_grid[uint32_t(p[i]) | (((qh >> (2 * i)) & 3u) << 8)]);
    };
    return _mm512_setr_epi64(entry(0), entry(1), entry(2), entry(3), entry(4), entry(5), entry(6), entry(7));
}

// Accumulates dot(g_u8 * sign(sm), xq_plane) * lsf into acc for one 64-weight pair.
// Floating-point subblock scale multiplication beats vpmulld on Zen 5 (two 512-bit FMA pipes vs one slow integer mul).
inline void accum_pair_vnni(__m512i g, __mmask64 sm, __m512 lsf, const __m512i& x0, const __m512i& x1,
                            const __m512i& x2, __m512 vd0, __m512 vd1, __m512 vd2, __m512& acc) {
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i p0 = _mm512_dpbusd_epi32(vzero, g, _mm512_mask_sub_epi8(x0, sm, vzero, x0));
    const __m512i p1 = _mm512_dpbusd_epi32(vzero, g, _mm512_mask_sub_epi8(x1, sm, vzero, x1));
    const __m512i p2 = _mm512_dpbusd_epi32(vzero, g, _mm512_mask_sub_epi8(x2, sm, vzero, x2));
    const __m512 s =
        _mm512_fmadd_ps(vd0, _mm512_cvtepi32_ps(p0),
                        _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd2, _mm512_cvtepi32_ps(p2))));
    acc = _mm512_fmadd_ps(lsf, s, acc);
}

// Accumulates dot(w_u8, xq_plane) * lsf into acc for one unsigned 64-weight pair.
inline void accum_pair_u8_vnni(__m512i w, __m512 lsf, const __m512i& x0, const __m512i& x1, const __m512i& x2,
                               __m512 vd0, __m512 vd1, __m512 vd2, __m512& acc) {
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i p0 = _mm512_dpbusd_epi32(vzero, w, x0);
    const __m512i p1 = _mm512_dpbusd_epi32(vzero, w, x1);
    const __m512i p2 = _mm512_dpbusd_epi32(vzero, w, x2);
    const __m512 s =
        _mm512_fmadd_ps(vd0, _mm512_cvtepi32_ps(p0),
                        _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd2, _mm512_cvtepi32_ps(p2))));
    acc = _mm512_fmadd_ps(lsf, s, acc);
}

// Unpacks Q4_K / Q5_K 12-byte scales into 8 scales sc[0..7] and 8 mins m[0..7] (each 0..63).
inline void unpack_scales_k4(const uint8_t* s, uint8_t sc[8], uint8_t m[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = s[j] & 63u;
        m[j] = s[j + 4] & 63u;
        sc[j + 4] = uint8_t((s[j + 8] & 0x0Fu) | ((s[j] >> 6) << 4));
        m[j + 4] = uint8_t((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4));
    }
}

// Broadcasts 8 uint8 values [v0..v7] to 16 fp32 lanes [v0, v0, v1, v1, ..., v7, v7].
inline __m512 expand_u8x8_to_f32x16(const uint8_t v[8]) {
    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v));
    const __m128i b16 = _mm_unpacklo_epi8(b8, b8);
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b16));
}

// Unpacks 8 IQ1 grid entries (each 8 values in 0..2 packed as 4 lo/hi nibble bytes) into 64 sequential u8 bytes.
inline __m512i unpack_iq1_8groups(const uint32_t g[8]) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g));
    const __m256i m15 = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_and_si256(raw, m15);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m15);
    const __m512i perm = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    return _mm512_permutex2var_epi32(_mm512_castsi256_si512(lo), perm, _mm512_castsi256_si512(hi));
}

inline __m512i iq4nl_lut_u8_512() {
    alignas(16) uint8_t lut[16];
    for (int i = 0; i < 16; ++i)
        lut[i] = uint8_t(int(kvalues_iq4nl[i]) + 128);
    return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lut)));
}

template <int NT>
void gemm_iq3_xxs_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, false);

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
                const float dw0 = fp16_to_fp32_f16c(load_u16(blk0)) * 0.25f;
                const float dw1 = fp16_to_fp32_f16c(load_u16(blk1)) * 0.25f;
                const TripleQ8K& xb = xq(0, b);
                const __m512 vd0 = _mm512_set1_ps(xb.d0);
                const __m512 vd1 = _mm512_set1_ps(xb.d1);
                const __m512 vd2 = _mm512_set1_ps(xb.d2);
                __m512 ba0 = _mm512_setzero_ps();
                __m512 ba1 = _mm512_setzero_ps();
                for (int pair = 0; pair < 4; ++pair) {
                    const __m512i x0 = _mm512_loadu_si512(xb.q0 + pair * 64);
                    const __m512i x1 = _mm512_loadu_si512(xb.q1 + pair * 64);
                    const __m512i x2 = _mm512_loadu_si512(xb.q2 + pair * 64);

                    const uint32_t a0l = load_u32(blk0 + 66 + pair * 8);
                    const uint32_t a0h = load_u32(blk0 + 66 + pair * 8 + 4);
                    const __m512 ls0 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(2u * (a0l >> 28) + 1u)),
                                                            _mm512_set1_ps(float(2u * (a0h >> 28) + 1u)));
                    accum_pair_vnni(load_iq3xxs_16(blk0 + 2 + pair * 16), __mmask64(expand_ksigns_8_u64(a0l, a0h)), ls0,
                                    x0, x1, x2, vd0, vd1, vd2, ba0);

                    const uint32_t a1l = load_u32(blk1 + 66 + pair * 8);
                    const uint32_t a1h = load_u32(blk1 + 66 + pair * 8 + 4);
                    const __m512 ls1 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(2u * (a1l >> 28) + 1u)),
                                                            _mm512_set1_ps(float(2u * (a1h >> 28) + 1u)));
                    accum_pair_vnni(load_iq3xxs_16(blk1 + 2 + pair * 16), __mmask64(expand_ksigns_8_u64(a1l, a1h)), ls1,
                                    x0, x1, x2, vd0, vd1, vd2, ba1);
                }
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dw0), ba0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dw1), ba1, acc1);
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
            const __m512 vdw = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)) * 0.25f);
            __m512 ba[NT];
            for (int k = 0; k < NT; ++k)
                ba[k] = _mm512_setzero_ps();
            for (int pair = 0; pair < 4; ++pair) {
                const __m512i g = load_iq3xxs_16(blk + 2 + pair * 16);
                const uint32_t al = load_u32(blk + 66 + pair * 8);
                const uint32_t ah = load_u32(blk + 66 + pair * 8 + 4);
                const __mmask64 sm = __mmask64(expand_ksigns_8_u64(al, ah));
                const __m512 ls = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(2u * (al >> 28) + 1u)),
                                                       _mm512_set1_ps(float(2u * (ah >> 28) + 1u)));
                for (int k = 0; k < NT; ++k) {
                    const TripleQ8K& xb = xq(k, b);
                    accum_pair_vnni(g, sm, ls, _mm512_loadu_si512(xb.q0 + pair * 64),
                                    _mm512_loadu_si512(xb.q1 + pair * 64), _mm512_loadu_si512(xb.q2 + pair * 64),
                                    _mm512_set1_ps(xb.d0), _mm512_set1_ps(xb.d1), _mm512_set1_ps(xb.d2), ba[k]);
                }
            }
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm512_fmadd_ps(vdw, ba[k], acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq3_s_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, false);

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
                const float dw0 = fp16_to_fp32_f16c(load_u16(blk0));
                const float dw1 = fp16_to_fp32_f16c(load_u16(blk1));
                const TripleQ8K& xb = xq(0, b);
                const __m512 vd0 = _mm512_set1_ps(xb.d0);
                const __m512 vd1 = _mm512_set1_ps(xb.d1);
                const __m512 vd2 = _mm512_set1_ps(xb.d2);
                __m512 ba0 = _mm512_setzero_ps();
                __m512 ba1 = _mm512_setzero_ps();
                for (int pair = 0; pair < 4; ++pair) {
                    const __m512i x0 = _mm512_loadu_si512(xb.q0 + pair * 64);
                    const __m512i x1 = _mm512_loadu_si512(xb.q1 + pair * 64);
                    const __m512i x2 = _mm512_loadu_si512(xb.q2 + pair * 64);

                    const uint32_t s0 = blk0[106 + pair];
                    const __m512 ls0 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(1u + 2u * (s0 & 0x0Fu))),
                                                            _mm512_set1_ps(float(1u + 2u * (s0 >> 4))));
                    accum_pair_vnni(load_iq3s_16(blk0 + 2 + pair * 16, load_u16(blk0 + 66 + pair * 2)),
                                    __mmask64(load_u64(blk0 + 74 + pair * 8)), ls0, x0, x1, x2, vd0, vd1, vd2, ba0);

                    const uint32_t s1 = blk1[106 + pair];
                    const __m512 ls1 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(1u + 2u * (s1 & 0x0Fu))),
                                                            _mm512_set1_ps(float(1u + 2u * (s1 >> 4))));
                    accum_pair_vnni(load_iq3s_16(blk1 + 2 + pair * 16, load_u16(blk1 + 66 + pair * 2)),
                                    __mmask64(load_u64(blk1 + 74 + pair * 8)), ls1, x0, x1, x2, vd0, vd1, vd2, ba1);
                }
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dw0), ba0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dw1), ba1, acc1);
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
            const __m512 vdw = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            __m512 ba[NT];
            for (int k = 0; k < NT; ++k)
                ba[k] = _mm512_setzero_ps();
            for (int pair = 0; pair < 4; ++pair) {
                const __m512i g = load_iq3s_16(blk + 2 + pair * 16, load_u16(blk + 66 + pair * 2));
                const __mmask64 sm = __mmask64(load_u64(blk + 74 + pair * 8));
                const uint32_t sb = blk[106 + pair];
                const __m512 ls = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(1u + 2u * (sb & 0x0Fu))),
                                                       _mm512_set1_ps(float(1u + 2u * (sb >> 4))));
                for (int k = 0; k < NT; ++k) {
                    const TripleQ8K& xb = xq(k, b);
                    accum_pair_vnni(g, sm, ls, _mm512_loadu_si512(xb.q0 + pair * 64),
                                    _mm512_loadu_si512(xb.q1 + pair * 64), _mm512_loadu_si512(xb.q2 + pair * 64),
                                    _mm512_set1_ps(xb.d0), _mm512_set1_ps(xb.d1), _mm512_set1_ps(xb.d2), ba[k]);
                }
            }
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm512_fmadd_ps(vdw, ba[k], acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

inline __m512 unpack_iq2s_scales_f32(const uint8_t* sc8) {
    const __m128i b8 = _mm_cvtsi64_si128(int64_t(load_u64(sc8)));
    const __m128i lo = _mm_and_si128(b8, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b8, 4), _mm_set1_epi8(0x0F));
    const __m512i s = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
    return _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_slli_epi32(s, 1), _mm512_set1_epi32(1)));
}

template <int NT>
void gemm_iq2_xxs_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, false);

    int64_t r = row_begin;
    if constexpr (NT == 1) {
        for (; r + 2 <= row_end; r += 2) {
            const uint8_t* row0 = weights + uint64_t(r) * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk0 = row0 + b * 66;
                const uint8_t* blk1 = row1 + b * 66;
                const float dw0 = fp16_to_fp32_f16c(load_u16(blk0)) * 0.125f;
                const float dw1 = fp16_to_fp32_f16c(load_u16(blk1)) * 0.125f;
                const TripleQ8K& xb = xq(0, b);
                const __m512 vd0 = _mm512_set1_ps(xb.d0);
                const __m512 vd1 = _mm512_set1_ps(xb.d1);
                const __m512 vd2 = _mm512_set1_ps(xb.d2);
                __m512 ba0 = _mm512_setzero_ps();
                __m512 ba1 = _mm512_setzero_ps();
                for (int pair = 0; pair < 4; ++pair) {
                    const __m512i x0 = _mm512_loadu_si512(xb.q0 + pair * 64);
                    const __m512i x1 = _mm512_loadu_si512(xb.q1 + pair * 64);
                    const __m512i x2 = _mm512_loadu_si512(xb.q2 + pair * 64);

                    const uint8_t* sb0_l = blk0 + 2 + pair * 16;
                    const uint8_t* sb0_h = sb0_l + 8;
                    const uint32_t a0l = load_u32(sb0_l + 4);
                    const uint32_t a0h = load_u32(sb0_h + 4);
                    const __m512 ls0 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(2u * (a0l >> 28) + 1u)),
                                                            _mm512_set1_ps(float(2u * (a0h >> 28) + 1u)));
                    accum_pair_vnni(load_iq2xxs_8(sb0_l, sb0_h), __mmask64(expand_ksigns_8_u64(a0l, a0h)), ls0, x0, x1,
                                    x2, vd0, vd1, vd2, ba0);

                    const uint8_t* sb1_l = blk1 + 2 + pair * 16;
                    const uint8_t* sb1_h = sb1_l + 8;
                    const uint32_t a1l = load_u32(sb1_l + 4);
                    const uint32_t a1h = load_u32(sb1_h + 4);
                    const __m512 ls1 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(2u * (a1l >> 28) + 1u)),
                                                            _mm512_set1_ps(float(2u * (a1h >> 28) + 1u)));
                    accum_pair_vnni(load_iq2xxs_8(sb1_l, sb1_h), __mmask64(expand_ksigns_8_u64(a1l, a1h)), ls1, x0, x1,
                                    x2, vd0, vd1, vd2, ba1);
                }
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dw0), ba0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dw1), ba1, acc1);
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
            const uint8_t* blk = row + b * 66;
            const __m512 vdw = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)) * 0.125f);
            __m512 ba[NT];
            for (int k = 0; k < NT; ++k)
                ba[k] = _mm512_setzero_ps();
            for (int pair = 0; pair < 4; ++pair) {
                const uint8_t* sb_l = blk + 2 + pair * 16;
                const uint8_t* sb_h = sb_l + 8;
                const __m512i g = load_iq2xxs_8(sb_l, sb_h);
                const uint32_t al = load_u32(sb_l + 4);
                const uint32_t ah = load_u32(sb_h + 4);
                const __mmask64 sm = __mmask64(expand_ksigns_8_u64(al, ah));
                const __m512 ls = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(2u * (al >> 28) + 1u)),
                                                       _mm512_set1_ps(float(2u * (ah >> 28) + 1u)));
                for (int k = 0; k < NT; ++k) {
                    const TripleQ8K& xb = xq(k, b);
                    accum_pair_vnni(g, sm, ls, _mm512_loadu_si512(xb.q0 + pair * 64),
                                    _mm512_loadu_si512(xb.q1 + pair * 64), _mm512_loadu_si512(xb.q2 + pair * 64),
                                    _mm512_set1_ps(xb.d0), _mm512_set1_ps(xb.d1), _mm512_set1_ps(xb.d2), ba[k]);
                }
            }
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm512_fmadd_ps(vdw, ba[k], acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq2_xs_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, false);
    const __m512i sh_idx[4] = {
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
        _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11),
        _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15),
    };

    int64_t r = row_begin;
    if constexpr (NT == 1) {
        for (; r + 2 <= row_end; r += 2) {
            const uint8_t* row0 = weights + uint64_t(r) * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk0 = row0 + b * 74;
                const uint8_t* blk1 = row1 + b * 74;
                const float dw0 = fp16_to_fp32_f16c(load_u16(blk0)) * 0.125f;
                const float dw1 = fp16_to_fp32_f16c(load_u16(blk1)) * 0.125f;
                const __m512 sc0_all = unpack_iq2s_scales_f32(blk0 + 66);
                const __m512 sc1_all = unpack_iq2s_scales_f32(blk1 + 66);
                const TripleQ8K& xb = xq(0, b);
                const __m512 vd0 = _mm512_set1_ps(xb.d0);
                const __m512 vd1 = _mm512_set1_ps(xb.d1);
                const __m512 vd2 = _mm512_set1_ps(xb.d2);
                __m512 ba0 = _mm512_setzero_ps();
                __m512 ba1 = _mm512_setzero_ps();
                for (int pair = 0; pair < 4; ++pair) {
                    const __m512i x0 = _mm512_loadu_si512(xb.q0 + pair * 64);
                    const __m512i x1 = _mm512_loadu_si512(xb.q1 + pair * 64);
                    const __m512i x2 = _mm512_loadu_si512(xb.q2 + pair * 64);

                    uint64_t sm0 = 0;
                    const __m512i g0 = load_iq2xs_8(blk0 + 2 + pair * 16, sm0);
                    accum_pair_vnni(g0, __mmask64(sm0), _mm512_permutexvar_ps(sh_idx[pair], sc0_all), x0, x1, x2, vd0,
                                    vd1, vd2, ba0);

                    uint64_t sm1 = 0;
                    const __m512i g1 = load_iq2xs_8(blk1 + 2 + pair * 16, sm1);
                    accum_pair_vnni(g1, __mmask64(sm1), _mm512_permutexvar_ps(sh_idx[pair], sc1_all), x0, x1, x2, vd0,
                                    vd1, vd2, ba1);
                }
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dw0), ba0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dw1), ba1, acc1);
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
            const uint8_t* blk = row + b * 74;
            const __m512 vdw = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)) * 0.125f);
            const __m512 sc_all = unpack_iq2s_scales_f32(blk + 66);
            __m512 ba[NT];
            for (int k = 0; k < NT; ++k)
                ba[k] = _mm512_setzero_ps();
            for (int pair = 0; pair < 4; ++pair) {
                uint64_t sm_bits = 0;
                const __m512i g = load_iq2xs_8(blk + 2 + pair * 16, sm_bits);
                const __mmask64 sm = __mmask64(sm_bits);
                const __m512 ls = _mm512_permutexvar_ps(sh_idx[pair], sc_all);
                for (int k = 0; k < NT; ++k) {
                    const TripleQ8K& xb = xq(k, b);
                    accum_pair_vnni(g, sm, ls, _mm512_loadu_si512(xb.q0 + pair * 64),
                                    _mm512_loadu_si512(xb.q1 + pair * 64), _mm512_loadu_si512(xb.q2 + pair * 64),
                                    _mm512_set1_ps(xb.d0), _mm512_set1_ps(xb.d1), _mm512_set1_ps(xb.d2), ba[k]);
                }
            }
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm512_fmadd_ps(vdw, ba[k], acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

template <int NT>
void gemm_iq2_s_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, false);
    const __m512i sh_idx[4] = {
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
        _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11),
        _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15),
    };

    int64_t r = row_begin;
    if constexpr (NT == 1) {
        for (; r + 2 <= row_end; r += 2) {
            const uint8_t* row0 = weights + uint64_t(r) * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk0 = row0 + b * 82;
                const uint8_t* blk1 = row1 + b * 82;
                const float dw0 = fp16_to_fp32_f16c(load_u16(blk0)) * 0.125f;
                const float dw1 = fp16_to_fp32_f16c(load_u16(blk1)) * 0.125f;
                const __m512 sc0_all = unpack_iq2s_scales_f32(blk0 + 74);
                const __m512 sc1_all = unpack_iq2s_scales_f32(blk1 + 74);
                const TripleQ8K& xb = xq(0, b);
                const __m512 vd0 = _mm512_set1_ps(xb.d0);
                const __m512 vd1 = _mm512_set1_ps(xb.d1);
                const __m512 vd2 = _mm512_set1_ps(xb.d2);
                __m512 ba0 = _mm512_setzero_ps();
                __m512 ba1 = _mm512_setzero_ps();
                for (int pair = 0; pair < 4; ++pair) {
                    const __m512i x0 = _mm512_loadu_si512(xb.q0 + pair * 64);
                    const __m512i x1 = _mm512_loadu_si512(xb.q1 + pair * 64);
                    const __m512i x2 = _mm512_loadu_si512(xb.q2 + pair * 64);
                    accum_pair_vnni(load_iq2s_8(blk0 + 2 + pair * 8, load_u16(blk0 + 66 + pair * 2)),
                                    __mmask64(load_u64(blk0 + 34 + pair * 8)),
                                    _mm512_permutexvar_ps(sh_idx[pair], sc0_all), x0, x1, x2, vd0, vd1, vd2, ba0);
                    accum_pair_vnni(load_iq2s_8(blk1 + 2 + pair * 8, load_u16(blk1 + 66 + pair * 2)),
                                    __mmask64(load_u64(blk1 + 34 + pair * 8)),
                                    _mm512_permutexvar_ps(sh_idx[pair], sc1_all), x0, x1, x2, vd0, vd1, vd2, ba1);
                }
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dw0), ba0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dw1), ba1, acc1);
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
            const uint8_t* blk = row + b * 82;
            const __m512 vdw = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)) * 0.125f);
            const __m512 sc_all = unpack_iq2s_scales_f32(blk + 74);
            __m512 ba[NT];
            for (int k = 0; k < NT; ++k)
                ba[k] = _mm512_setzero_ps();
            for (int pair = 0; pair < 4; ++pair) {
                const __m512i g = load_iq2s_8(blk + 2 + pair * 8, load_u16(blk + 66 + pair * 2));
                const __mmask64 sm = __mmask64(load_u64(blk + 34 + pair * 8));
                const __m512 ls = _mm512_permutexvar_ps(sh_idx[pair], sc_all);
                for (int k = 0; k < NT; ++k) {
                    const TripleQ8K& xb = xq(k, b);
                    accum_pair_vnni(g, sm, ls, _mm512_loadu_si512(xb.q0 + pair * 64),
                                    _mm512_loadu_si512(xb.q1 + pair * 64), _mm512_loadu_si512(xb.q2 + pair * 64),
                                    _mm512_set1_ps(xb.d0), _mm512_set1_ps(xb.d1), _mm512_set1_ps(xb.d2), ba[k]);
                }
            }
            for (int k = 0; k < NT; ++k)
                acc[k] = _mm512_fmadd_ps(vdw, ba[k], acc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(acc[k]);
    }
}

// Shared helper for Q2_K and Q3_K: computes weighted 3-plane dpbusd over 4 unpacked 64-byte weight vectors.
inline __m512 dot_4x64_vnni(const __m512i (&wv)[4], const __m512i (&sv)[4], const TripleQ8K& xb) {
    const __m512i vzero = _mm512_setzero_si512();
    auto plane = [&](const int8_t* qp) -> __m512 {
        const __m512i x0 = _mm512_loadu_si512(qp);
        const __m512i x1 = _mm512_loadu_si512(qp + 64);
        const __m512i x2 = _mm512_loadu_si512(qp + 128);
        const __m512i x3 = _mm512_loadu_si512(qp + 192);
        const __m512i sum =
            _mm512_add_epi32(_mm512_add_epi32(_mm512_mullo_epi32(sv[0], _mm512_dpbusd_epi32(vzero, wv[0], x0)),
                                              _mm512_mullo_epi32(sv[1], _mm512_dpbusd_epi32(vzero, wv[1], x1))),
                             _mm512_add_epi32(_mm512_mullo_epi32(sv[2], _mm512_dpbusd_epi32(vzero, wv[2], x2)),
                                              _mm512_mullo_epi32(sv[3], _mm512_dpbusd_epi32(vzero, wv[3], x3))));
        return _mm512_cvtepi32_ps(sum);
    };
    return _mm512_fmadd_ps(
        _mm512_set1_ps(xb.d0), plane(xb.q0),
        _mm512_fmadd_ps(_mm512_set1_ps(xb.d1), plane(xb.q1), _mm512_mul_ps(_mm512_set1_ps(xb.d2), plane(xb.q2))));
}

template <int NT>
void gemm_q2_k_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m512i vmask3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(0x0F);
    // All 16 uint16_t lanes in the lower 256-bit half share shift 0 (or 4); upper half shares shift 2 (or 6).
    const __m512i s02 = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_set1_epi16(2), 1);
    const __m512i s46 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    const __m512i idx0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i idx1 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m512i idx2 = _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11);
    const __m512i idx3 = _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 84;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk + 80)));
            const __m512 vdm = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk + 82)));
            const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
            const __m512i sc_lo = _mm512_cvtepu8_epi32(_mm_and_si128(sc16, m15));
            const __m512 sc_hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sc16, 4), m15)));
            const __m512i sv[4] = {
                _mm512_permutexvar_epi32(idx0, sc_lo),
                _mm512_permutexvar_epi32(idx1, sc_lo),
                _mm512_permutexvar_epi32(idx2, sc_lo),
                _mm512_permutexvar_epi32(idx3, sc_lo),
            };
            const __m256i q0_32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
            const __m256i q1_32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 48));
            const __m512i ql_lo = _mm512_inserti64x4(_mm512_castsi256_si512(q0_32), q0_32, 1);
            const __m512i ql_hi = _mm512_inserti64x4(_mm512_castsi256_si512(q1_32), q1_32, 1);
            const __m512i wv[4] = {
                _mm512_and_si512(_mm512_srlv_epi16(ql_lo, s02), vmask3),
                _mm512_and_si512(_mm512_srlv_epi16(ql_lo, s46), vmask3),
                _mm512_and_si512(_mm512_srlv_epi16(ql_hi, s02), vmask3),
                _mm512_and_si512(_mm512_srlv_epi16(ql_hi, s46), vmask3),
            };
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vdm, _mm512_mul_ps(sc_hi, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_q3_k_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m512i vmask3 = _mm512_set1_epi8(3);
    const __m512i vfour = _mm512_set1_epi8(4);
    const __m512i s02 = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_set1_epi16(2), 1);
    const __m512i s46 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    const __m512i idx0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i idx1 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m512i idx2 = _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11);
    const __m512i idx3 = _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15);
    const __m512i m_b01 = _mm512_inserti64x4(_mm512_set1_epi8(0x01), _mm256_set1_epi8(0x02), 1);
    const __m512i m_b23 = _mm512_inserti64x4(_mm512_set1_epi8(0x04), _mm256_set1_epi8(0x08), 1);
    const __m512i m_b45 = _mm512_inserti64x4(_mm512_set1_epi8(0x10), _mm256_set1_epi8(0x20), 1);
    const __m512i m_b67 = _mm512_inserti64x4(_mm512_set1_epi8(0x40), _mm256_set1_epi8(char(0x80)), 1);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 110;
            const float d = fp16_to_fp32_f16c(load_u16(blk + 108));
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vd4 = _mm512_set1_ps(4.0f * d);
            int8_t sc[16];
            unpack_scales_q3_k(blk + 96, sc);
            const __m512i sc_i32 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc)));
            const __m512 sc_f32 = _mm512_cvtepi32_ps(sc_i32);
            const __m512i sv[4] = {
                _mm512_permutexvar_epi32(idx0, sc_i32),
                _mm512_permutexvar_epi32(idx1, sc_i32),
                _mm512_permutexvar_epi32(idx2, sc_i32),
                _mm512_permutexvar_epi32(idx3, sc_i32),
            };
            const __m256i hm_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
            const __m512i hm = _mm512_inserti64x4(_mm512_castsi256_si512(hm_256), hm_256, 1);
            const __m256i q0_32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32));
            const __m256i q1_32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64));
            const __m512i ql_lo = _mm512_inserti64x4(_mm512_castsi256_si512(q0_32), q0_32, 1);
            const __m512i ql_hi = _mm512_inserti64x4(_mm512_castsi256_si512(q1_32), q1_32, 1);

            // Shift signed 3-bit values [-4, 3] by +4 into unsigned [0, 7]; subtract 4 * d * sc * bsum below.
            const __m512i r0_v = _mm512_and_si512(_mm512_srlv_epi16(ql_lo, s02), vmask3);
            const __m512i r1_v = _mm512_and_si512(_mm512_srlv_epi16(ql_lo, s46), vmask3);
            const __m512i r2_v = _mm512_and_si512(_mm512_srlv_epi16(ql_hi, s02), vmask3);
            const __m512i r3_v = _mm512_and_si512(_mm512_srlv_epi16(ql_hi, s46), vmask3);
            const __m512i wv[4] = {
                _mm512_mask_add_epi8(r0_v, _mm512_test_epi8_mask(hm, m_b01), r0_v, vfour),
                _mm512_mask_add_epi8(r1_v, _mm512_test_epi8_mask(hm, m_b23), r1_v, vfour),
                _mm512_mask_add_epi8(r2_v, _mm512_test_epi8_mask(hm, m_b45), r2_v, vfour),
                _mm512_mask_add_epi8(r3_v, _mm512_test_epi8_mask(hm, m_b67), r3_v, vfour),
            };
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vd4, _mm512_mul_ps(sc_f32, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_q4_k_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m256i vmask = _mm256_set1_epi8(0x0F);

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 144;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const __m512 vdm = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk + 2)));
            uint8_t sc[8], m[8];
            unpack_scales_k4(blk + 4, sc, m);
            const __m512 mv = expand_u8x8_to_f32x16(m);
            const __m512i sv[4] = {
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[0]), _mm512_set1_epi32(sc[1])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[2]), _mm512_set1_epi32(sc[3])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[4]), _mm512_set1_epi32(sc[5])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[6]), _mm512_set1_epi32(sc[7])),
            };
            __m512i wv[4];
            for (int pair = 0; pair < 4; ++pair) {
                const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16 + pair * 32));
                wv[pair] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, vmask)),
                                              _mm256_and_si256(_mm256_srli_epi16(q, 4), vmask), 1);
            }
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vdm, _mm512_mul_ps(mv, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_q5_k_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m256i vmask = _mm256_set1_epi8(0x0F);
    const __m512i v16 = _mm512_set1_epi8(16);
    const __m512i m_b[4] = {
        _mm512_inserti64x4(_mm512_set1_epi8(0x01), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_set1_epi8(0x04), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_set1_epi8(0x10), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_set1_epi8(0x40), _mm256_set1_epi8(char(0x80)), 1),
    };

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 176;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            const __m512 vdm = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk + 2)));
            uint8_t sc[8], m[8];
            unpack_scales_k4(blk + 4, sc, m);
            const __m512 mv = expand_u8x8_to_f32x16(m);
            const __m512i sv[4] = {
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[0]), _mm512_set1_epi32(sc[1])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[2]), _mm512_set1_epi32(sc[3])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[4]), _mm512_set1_epi32(sc[5])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sc[6]), _mm512_set1_epi32(sc[7])),
            };
            const __m256i qh_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
            const __m512i qh = _mm512_inserti64x4(_mm512_castsi256_si512(qh_256), qh_256, 1);
            __m512i wv[4];
            for (int pair = 0; pair < 4; ++pair) {
                const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 48 + pair * 32));
                const __m512i w4 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, vmask)),
                                                      _mm256_and_si256(_mm256_srli_epi16(q, 4), vmask), 1);
                wv[pair] = _mm512_mask_add_epi8(w4, _mm512_test_epi8_mask(qh, m_b[pair]), w4, v16);
            }
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vdm, _mm512_mul_ps(mv, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_q6_k_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m512i vmask4 = _mm512_set1_epi8(0x0F);
    const __m512i vmask2 = _mm512_set1_epi8(0x03);
    const __m512i s02 = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_set1_epi16(2), 1);
    const __m512i s46 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    const __m512i sh_idx[4] = {
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
        _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11),
        _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15),
    };

    auto unpack_q6_half = [&](const uint8_t* ql_p, const uint8_t* qh_p, __m512i& w0, __m512i& w1) {
        const __m512i ql64 = _mm512_loadu_si512(ql_p);
        const __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_p));
        const __m512i qh64 = _mm512_inserti64x4(_mm512_castsi256_si512(qh32), qh32, 1);
        w0 = _mm512_or_si512(_mm512_and_si512(ql64, vmask4),
                             _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(qh64, s02), vmask2), 4));
        w1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql64, 4), vmask4),
                             _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(qh64, s46), vmask2), 4));
    };

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 210;
            const float d = fp16_to_fp32_f16c(load_u16(blk + 208));
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vd32 = _mm512_set1_ps(32.0f * d);
            const __m512i sc_i32 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192)));
            const __m512 sc_f32 = _mm512_cvtepi32_ps(sc_i32);
            const __m512i sv[4] = {
                _mm512_permutexvar_epi32(sh_idx[0], sc_i32),
                _mm512_permutexvar_epi32(sh_idx[1], sc_i32),
                _mm512_permutexvar_epi32(sh_idx[2], sc_i32),
                _mm512_permutexvar_epi32(sh_idx[3], sc_i32),
            };
            __m512i wv[4];
            unpack_q6_half(blk, blk + 128, wv[0], wv[1]);
            unpack_q6_half(blk + 64, blk + 160, wv[2], wv[3]);
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vd32, _mm512_mul_ps(sc_f32, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_iq4_xs_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m256i vmask = _mm256_set1_epi8(0x0F);
    const __m512i lut = iq4nl_lut_u8_512();

    auto unpack_iq4xs_scales = [](const uint8_t* blk, int8_t ls[8]) {
        const uint16_t scales_h = load_u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        for (int ib = 0; ib < 8; ++ib) {
            const int s = int((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
            ls[ib] = int8_t(s - 32);
        }
    };
    auto expand_i8x8_to_f32x16 = [](const int8_t v[8]) -> __m512 {
        const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v));
        return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpacklo_epi8(b8, b8)));
    };
    auto unpack_iq4xs_pair = [&](const uint8_t* qs) -> __m512i {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, vmask)),
                                             _mm256_and_si256(_mm256_srli_epi16(q, 4), vmask), 1);
        return _mm512_shuffle_epi8(lut, _mm512_shuffle_i32x4(v, v, _MM_SHUFFLE(3, 1, 2, 0)));
    };

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 136;
            const float d = fp16_to_fp32_f16c(load_u16(blk));
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vd128 = _mm512_set1_ps(128.0f * d);
            int8_t ls[8];
            unpack_iq4xs_scales(blk, ls);
            const __m512 lsv = expand_i8x8_to_f32x16(ls);
            const __m512i sv[4] = {
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(ls[0]), _mm512_set1_epi32(ls[1])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(ls[2]), _mm512_set1_epi32(ls[3])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(ls[4]), _mm512_set1_epi32(ls[5])),
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(ls[6]), _mm512_set1_epi32(ls[7])),
            };
            const __m512i wv[4] = {
                unpack_iq4xs_pair(blk + 8),
                unpack_iq4xs_pair(blk + 40),
                unpack_iq4xs_pair(blk + 72),
                unpack_iq4xs_pair(blk + 104),
            };
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vd128, _mm512_mul_ps(lsv, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_iq1_s_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);

    auto load_iq1s_pair = [](const uint8_t* blk, int pair, int32_t& s0, int32_t& s1, float& sd0,
                             float& sd1) -> __m512i {
        const int ib0 = 2 * pair;
        const int ib1 = ib0 + 1;
        const uint16_t qh0 = load_u16(blk + 34 + 2 * ib0);
        const uint16_t qh1 = load_u16(blk + 34 + 2 * ib1);
        s0 = int32_t(2u * ((qh0 >> 12) & 7u) + 1u);
        s1 = int32_t(2u * ((qh1 >> 12) & 7u) + 1u);
        sd0 = float(s0) * ((qh0 & 0x8000u) ? (-1.125f) : (-0.875f));
        sd1 = float(s1) * ((qh1 & 0x8000u) ? (-1.125f) : (-0.875f));
        uint32_t g[8];
        for (int l = 0; l < 4; ++l) {
            g[l] = iq1s_grid_gpu[uint32_t(blk[2 + 4 * ib0 + l]) | (((uint32_t(qh0) >> (3 * l)) & 7u) << 8)];
            g[4 + l] = iq1s_grid_gpu[uint32_t(blk[2 + 4 * ib1 + l]) | (((uint32_t(qh1) >> (3 * l)) & 7u) << 8)];
        }
        return unpack_iq1_8groups(g);
    };

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 50;
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_f16c(load_u16(blk)));
            __m512i wv[4];
            __m512i sv[4];
            alignas(64) float sd_arr[16];
            for (int pair = 0; pair < 4; ++pair) {
                int32_t sa = 0, sb = 0;
                float sda = 0.0f, sdb = 0.0f;
                wv[pair] = load_iq1s_pair(blk, pair, sa, sb, sda, sdb);
                sv[pair] = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(sa), _mm512_set1_epi32(sb));
                sd_arr[4 * pair + 0] = sda;
                sd_arr[4 * pair + 1] = sda;
                sd_arr[4 * pair + 2] = sdb;
                sd_arr[4 * pair + 3] = sdb;
            }
            const __m512 sdv = _mm512_load_ps(sd_arr);
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fmadd_ps(vd, _mm512_mul_ps(sdv, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

template <int NT>
void gemm_iq1_m_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m512i vplus2 = _mm512_set1_epi64(0x0202020202020202LL);
    const __m512i sh_idx[4] = {
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
        _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11),
        _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15),
    };

    auto unpack_iq1m_scales = [](const uint8_t* blk, float& out_d) -> __m512i {
        uint16_t sc[4];
        for (int i = 0; i < 4; ++i)
            sc[i] = load_u16(blk + 48 + 2 * i);
        const uint16_t d_bits =
            uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        out_d = fp16_to_fp32_f16c(d_bits) * 0.125f;
        alignas(64) int32_t s[16];
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t tmp = sc[ib / 2] >> (6 * (ib % 2));
            s[2 * ib + 0] = int32_t(2u * (tmp & 7u) + 1u);
            s[2 * ib + 1] = int32_t(2u * ((tmp >> 3) & 7u) + 1u);
        }
        return _mm512_load_si512(s);
    };

    // Encodes 8*(q + delta) + 9 in {0, 2, 8, 10, 16, 18} so the -9 bias is uniform across each 16-elem subblock.
    auto load_iq1m_pair = [&](const uint8_t* blk, int pair) -> __m512i {
        const uint32_t qh4 = load_u32(blk + 32 + 4 * pair);
        uint32_t g[8];
        for (int c = 0; c < 4; ++c) {
            const uint32_t qh = (qh4 >> (8 * c)) & 0xFFu;
            const uint32_t idx0 = uint32_t(blk[8 * pair + 2 * c + 0]) | ((qh & 7u) << 8);
            const uint32_t idx1 = uint32_t(blk[8 * pair + 2 * c + 1]) | (((qh >> 4) & 7u) << 8);
            g[2 * c + 0] = iq1s_grid_gpu[idx0];
            g[2 * c + 1] = iq1s_grid_gpu[idx1];
        }
        uint32_t m = (~qh4 & 0x88888888u) >> 3;
        m = (m | (m >> 3)) & 0x03030303u;
        m = (m | (m >> 6)) & 0x000F000Fu;
        const __mmask8 dmask = __mmask8((m | (m >> 12)) & 0xFFu);
        const __m512i u = _mm512_slli_epi16(unpack_iq1_8groups(g), 3);
        return _mm512_mask_add_epi64(u, dmask, u, vplus2);
    };

    for (int64_t r = row_begin; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 56;
            float d = 0.0f;
            const __m512i sc_i32 = unpack_iq1m_scales(blk, d);
            const __m512 sc_f32 = _mm512_cvtepi32_ps(sc_i32);
            const __m512 vd = _mm512_set1_ps(d);
            const __m512 vd9 = _mm512_set1_ps(9.0f * d);
            const __m512i sv[4] = {
                _mm512_permutexvar_epi32(sh_idx[0], sc_i32),
                _mm512_permutexvar_epi32(sh_idx[1], sc_i32),
                _mm512_permutexvar_epi32(sh_idx[2], sc_i32),
                _mm512_permutexvar_epi32(sh_idx[3], sc_i32),
            };
            const __m512i wv[4] = {
                load_iq1m_pair(blk, 0),
                load_iq1m_pair(blk, 1),
                load_iq1m_pair(blk, 2),
                load_iq1m_pair(blk, 3),
            };
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                acc[k] = _mm512_fmadd_ps(vd, dot_4x64_vnni(wv, sv, xb), acc[k]);
                macc[k] = _mm512_fnmadd_ps(vd9, _mm512_mul_ps(sc_f32, _mm512_loadu_ps(xb.bsum_f32)), macc[k]);
            }
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
    }
}

// Q8_0 VNNI kernel (processes 8 blocks = 256 elems per superblock; requires n_in % 256 == 0).
template <int NT>
void gemm_q8_0_vnni_t(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int t0, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    const TripleQ8KTile<NT> xq(x_ptrs, t0, n_in, true);
    const __m512i v80 = _mm512_set1_epi8(char(0x80));
    constexpr int64_t kSuperBytes = 34 * 8;

    auto load_q8_pair = [v80](const uint8_t* p, float& da, float& db) -> __m512i {
        da = fp16_to_fp32_f16c(load_u16(p));
        db = fp16_to_fp32_f16c(load_u16(p + 34));
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 36));
        return _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1), v80);
    };

    int64_t r = row_begin;
    if constexpr (NT == 1) {
        for (; r + 2 <= row_end; r += 2) {
            const uint8_t* row0 = weights + uint64_t(r) * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 macc0 = _mm512_setzero_ps();
            __m512 macc1 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk0 = row0 + b * kSuperBytes;
                const uint8_t* blk1 = row1 + b * kSuperBytes;
                const TripleQ8K& xb = xq(0, b);
                const __m512 xd0 = _mm512_set1_ps(xb.d0);
                const __m512 xd1 = _mm512_set1_ps(xb.d1);
                const __m512 xd2 = _mm512_set1_ps(xb.d2);
                alignas(64) float d0_arr[16];
                alignas(64) float d1_arr[16];
                for (int pair = 0; pair < 4; ++pair) {
                    const __m512i x0 = _mm512_loadu_si512(xb.q0 + pair * 64);
                    const __m512i x1 = _mm512_loadu_si512(xb.q1 + pair * 64);
                    const __m512i x2 = _mm512_loadu_si512(xb.q2 + pair * 64);

                    float d0a = 0.0f, d0b = 0.0f;
                    const __m512i w0 = load_q8_pair(blk0 + (2 * pair) * 34, d0a, d0b);
                    d0_arr[4 * pair + 0] = d0a;
                    d0_arr[4 * pair + 1] = d0a;
                    d0_arr[4 * pair + 2] = d0b;
                    d0_arr[4 * pair + 3] = d0b;
                    accum_pair_u8_vnni(w0, _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d0a), _mm512_set1_ps(d0b)), x0,
                                       x1, x2, xd0, xd1, xd2, acc0);

                    float d1a = 0.0f, d1b = 0.0f;
                    const __m512i w1 = load_q8_pair(blk1 + (2 * pair) * 34, d1a, d1b);
                    d1_arr[4 * pair + 0] = d1a;
                    d1_arr[4 * pair + 1] = d1a;
                    d1_arr[4 * pair + 2] = d1b;
                    d1_arr[4 * pair + 3] = d1b;
                    accum_pair_u8_vnni(w1, _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d1a), _mm512_set1_ps(d1b)), x0,
                                       x1, x2, xd0, xd1, xd2, acc1);
                }
                const __m512 bsum = _mm512_mul_ps(_mm512_set1_ps(128.0f), _mm512_loadu_ps(xb.bsum_f32));
                macc0 = _mm512_fnmadd_ps(_mm512_load_ps(d0_arr), bsum, macc0);
                macc1 = _mm512_fnmadd_ps(_mm512_load_ps(d1_arr), bsum, macc1);
            }
            const int64_t out_r = r - row_begin;
            out[int64_t(t0) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, macc0));
            out[int64_t(t0) * out_stride + out_r + 1] = _mm512_reduce_add_ps(_mm512_add_ps(acc1, macc1));
        }
    }
    for (; r < row_end; ++r) {
        const uint8_t* row = weights + uint64_t(r) * row_bytes;
        __m512 acc[NT];
        __m512 macc[NT];
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm512_setzero_ps();
            macc[k] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * kSuperBytes;
            __m512 xd0[NT], xd1[NT], xd2[NT];
            for (int k = 0; k < NT; ++k) {
                const TripleQ8K& xb = xq(k, b);
                xd0[k] = _mm512_set1_ps(xb.d0);
                xd1[k] = _mm512_set1_ps(xb.d1);
                xd2[k] = _mm512_set1_ps(xb.d2);
            }
            alignas(64) float d_arr[16];
            for (int pair = 0; pair < 4; ++pair) {
                float da = 0.0f, db = 0.0f;
                const __m512i w = load_q8_pair(blk + (2 * pair) * 34, da, db);
                d_arr[4 * pair + 0] = da;
                d_arr[4 * pair + 1] = da;
                d_arr[4 * pair + 2] = db;
                d_arr[4 * pair + 3] = db;
                const __m512 vd = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(da), _mm512_set1_ps(db));
                for (int k = 0; k < NT; ++k) {
                    const TripleQ8K& xb = xq(k, b);
                    accum_pair_u8_vnni(w, vd, _mm512_loadu_si512(xb.q0 + pair * 64),
                                       _mm512_loadu_si512(xb.q1 + pair * 64), _mm512_loadu_si512(xb.q2 + pair * 64),
                                       xd0[k], xd1[k], xd2[k], acc[k]);
                }
            }
            const __m512 dv = _mm512_mul_ps(_mm512_set1_ps(128.0f), _mm512_load_ps(d_arr));
            for (int k = 0; k < NT; ++k)
                macc[k] = _mm512_fnmadd_ps(dv, _mm512_loadu_ps(xq(k, b).bsum_f32), macc[k]);
        }
        const int64_t out_r = r - row_begin;
        for (int k = 0; k < NT; ++k)
            out[int64_t(t0 + k) * out_stride + out_r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[k], macc[k]));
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

#define AM_DEF_VNNI_DISPATCH_(fn, tmpl)                                                                                \
    void fn(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,              \
            const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {                                \
        dispatch_tiles<tmpl<1>, tmpl<2>, tmpl<3>, tmpl<4>>(weights, row_bytes, n_in, row_begin, row_end, x_ptrs,       \
                                                           n_tokens, out, out_stride);                                 \
    }

void gemm_q8_0_vnni(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                    const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    if (n_in % 256 != 0) {
        ops_avx512().Q8_0(weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
        return;
    }
    dispatch_tiles<gemm_q8_0_vnni_t<1>, gemm_q8_0_vnni_t<2>, gemm_q8_0_vnni_t<3>, gemm_q8_0_vnni_t<4>>(
        weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

AM_DEF_VNNI_DISPATCH_(gemm_iq3_xxs_vnni, gemm_iq3_xxs_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq3_s_vnni, gemm_iq3_s_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq2_xxs_vnni, gemm_iq2_xxs_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq2_xs_vnni, gemm_iq2_xs_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq2_s_vnni, gemm_iq2_s_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_q2_k_vnni, gemm_q2_k_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_q3_k_vnni, gemm_q3_k_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_q4_k_vnni, gemm_q4_k_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_q5_k_vnni, gemm_q5_k_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_q6_k_vnni, gemm_q6_k_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq4_xs_vnni, gemm_iq4_xs_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq1_s_vnni, gemm_iq1_s_vnni_t)
AM_DEF_VNNI_DISPATCH_(gemm_iq1_m_vnni, gemm_iq1_m_vnni_t)
#undef AM_DEF_VNNI_DISPATCH_

CpuQuantOps build_ops_avx512_vnni() {
    CpuQuantOps ops = ops_avx512();
    ops.Q8_0 = gemm_q8_0_vnni;
    ops.Q2_K = gemm_q2_k_vnni;
    ops.Q3_K = gemm_q3_k_vnni;
    ops.Q4_K = gemm_q4_k_vnni;
    ops.Q5_K = gemm_q5_k_vnni;
    ops.Q6_K = gemm_q6_k_vnni;
    ops.IQ4_XS = gemm_iq4_xs_vnni;
    ops.IQ3_XXS = gemm_iq3_xxs_vnni;
    ops.IQ3_S = gemm_iq3_s_vnni;
    ops.IQ2_XXS = gemm_iq2_xxs_vnni;
    ops.IQ2_XS = gemm_iq2_xs_vnni;
    ops.IQ2_S = gemm_iq2_s_vnni;
    ops.IQ1_S = gemm_iq1_s_vnni;
    ops.IQ1_M = gemm_iq1_m_vnni;
    return ops;
}

} // namespace

const CpuQuantOps& ops_avx512_vnni() {
    static const CpuQuantOps kOps = build_ops_avx512_vnni();
    return kOps;
}

} // namespace am::kernels::cpu_detail

#endif
