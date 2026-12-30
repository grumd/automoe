#include "kernels/cpu/cpu_quant_internal.h"

#include <algorithm>
#include <cstdint>

namespace am::kernels::cpu_detail {
namespace {

constexpr int kTileTokens = 4;

void gemm_q8_0_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 34;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int i = 0; i < 32; ++i)
                        sum += float(qs[i]) * x[i];
                    acc[k] += d * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q4_0_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 18;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const uint8_t* qs = blk + 2;
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        sum += float(int(qs[i] & 0x0Fu) - 8) * x[i];
                        sum += float(int(qs[i] >> 4) - 8) * x[i + 16];
                    }
                    acc[k] += d * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

// Q4_1: value = q * d + m, where q is the 4-bit nibble (values j and 16 + j share qs[j]).
void gemm_q4_1_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 20;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const float m = fp16_to_fp32_scalar(load_u16(blk + 2));
                const uint8_t* qs = blk + 4;
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    float xsum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const uint32_t q0 = qs[i] & 0x0Fu;
                        const uint32_t q1 = qs[i] >> 4;
                        sum += float(q0) * x[i] + float(q1) * x[i + 16];
                        xsum += x[i] + x[i + 16];
                    }
                    acc[k] += d * sum + m * xsum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

// Q5_0: value = (q - 16) * d, where q is the nibble with qh bit j as its fifth bit (values j and 16 + j share qs[j]).
void gemm_q5_0_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 22;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const uint32_t qh = load_u32(blk + 2);
                const uint8_t* qs = blk + 6;
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const int q0 = int((qs[i] & 0x0Fu) | (((qh >> i) << 4) & 0x10u)) - 16;
                        const int q1 = int((qs[i] >> 4) | ((qh >> (i + 12)) & 0x10u)) - 16;
                        sum += float(q0) * x[i] + float(q1) * x[i + 16];
                    }
                    acc[k] += d * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

// Q5_1: value = q * d + m, where q is the nibble with qh bit j as its fifth bit (values j and 16 + j share qs[j]).
void gemm_q5_1_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 24;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const float m = fp16_to_fp32_scalar(load_u16(blk + 2));
                const uint32_t qh = load_u32(blk + 4);
                const uint8_t* qs = blk + 8;
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    float xsum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const uint32_t q0 = (qs[i] & 0x0Fu) | (((qh >> i) << 4) & 0x10u);
                        const uint32_t q1 = (qs[i] >> 4) | ((qh >> (i + 12)) & 0x10u);
                        sum += float(q0) * x[i] + float(q1) * x[i + 16];
                        xsum += x[i] + x[i + 16];
                    }
                    acc[k] += d * sum + m * xsum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q4_k_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 144;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const float dmin = fp16_to_fp32_scalar(load_u16(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                const int64_t base = b * 256;

                for (int j = 0; j < 4; ++j) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * j, scales, sc0, m0);
                    get_scale_min_k4(2 * j + 1, scales, sc1, m1);
                    const float d1 = d * float(sc0);
                    const float min1 = dmin * float(m0);
                    const float d2 = d * float(sc1);
                    const float min2 = dmin * float(m1);
                    const uint8_t* q = qs + j * 32;
                    const int64_t off = base + j * 64;

                    for (int k = 0; k < nt; ++k) {
                        const float* x0 = x_ptrs[t0 + k] + off;
                        const float* x1 = x0 + 32;
                        float dot0 = 0.0f, sumx0 = 0.0f;
                        float dot1 = 0.0f, sumx1 = 0.0f;
                        for (int l = 0; l < 32; ++l) {
                            dot0 += float(q[l] & 0x0Fu) * x0[l];
                            sumx0 += x0[l];
                            dot1 += float(q[l] >> 4) * x1[l];
                            sumx1 += x1[l];
                        }
                        acc[k] += (d1 * dot0 - min1 * sumx0) + (d2 * dot1 - min2 * sumx1);
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q5_k_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 176;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const float dmin = fp16_to_fp32_scalar(load_u16(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                const int64_t base = b * 256;

                for (int j = 0; j < 4; ++j) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * j, scales, sc0, m0);
                    get_scale_min_k4(2 * j + 1, scales, sc1, m1);
                    const float d1 = d * float(sc0);
                    const float min1 = dmin * float(m0);
                    const float d2 = d * float(sc1);
                    const float min2 = dmin * float(m1);
                    const uint8_t* ql = qs + j * 32;
                    const uint8_t u1 = uint8_t(1u << (2 * j));
                    const uint8_t u2 = uint8_t(1u << (2 * j + 1));
                    const int64_t off = base + j * 64;

                    for (int k = 0; k < nt; ++k) {
                        const float* x0 = x_ptrs[t0 + k] + off;
                        const float* x1 = x0 + 32;
                        float dot0 = 0.0f, sumx0 = 0.0f;
                        float dot1 = 0.0f, sumx1 = 0.0f;
                        for (int l = 0; l < 32; ++l) {
                            const int q0 = (ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                            const int q1 = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                            dot0 += float(q0) * x0[l];
                            sumx0 += x0[l];
                            dot1 += float(q1) * x1[l];
                            sumx1 += x1[l];
                        }
                        acc[k] += (d1 * dot0 - min1 * sumx0) + (d2 * dot1 - min2 * sumx1);
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q6_k_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = fp16_to_fp32_scalar(load_u16(blk + 208));
                const int64_t base = b * 256;

                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql_p = ql + half * 64;
                    const uint8_t* qh_p = qh + half * 32;
                    const int8_t* sc_p = scales + half * 8;
                    const int64_t off = base + half * 128;

                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float block_sum = 0.0f;
                        for (int l = 0; l < 32; ++l) {
                            const int is = l / 16;
                            const int q1 = int((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4)) - 32;
                            const int q2 = int((ql_p[l + 32] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4)) - 32;
                            const int q3 = int((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4)) - 32;
                            const int q4 = int((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3u) << 4)) - 32;
                            block_sum += float(sc_p[is + 0]) * float(q1) * x[l];
                            block_sum += float(sc_p[is + 2]) * float(q2) * x[l + 32];
                            block_sum += float(sc_p[is + 4]) * float(q3) * x[l + 64];
                            block_sum += float(sc_p[is + 6]) * float(q4) * x[l + 96];
                        }
                        acc[k] += d * block_sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_bf16_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t i = 0; i < n_in; ++i) {
                const float w = bf16_to_fp32_scalar(load_u16(row + 2 * i));
                for (int k = 0; k < nt; ++k)
                    acc[k] += w * x_ptrs[t0 + k][i];
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_mxfp4_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 17;
                const float scale = e8m0_to_fp32_half_scalar(blk[0]);
                const uint8_t* qs = blk + 1;
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        sum += float(kMxfp4Values[qs[j] & 0x0F]) * x[j];
                        sum += float(kMxfp4Values[qs[j] >> 4]) * x[j + 16];
                    }
                    acc[k] += scale * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_nvfp4_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 64;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 36;
                for (int s = 0; s < 4; ++s) {
                    const float scale = ue4m3_to_fp32_half_scalar(blk[s]);
                    const uint8_t* qs = blk + 4 + s * 8;
                    const int64_t off = b * 64 + s * 16;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float sum = 0.0f;
                        for (int j = 0; j < 8; ++j) {
                            sum += float(kMxfp4Values[qs[j] & 0x0F]) * x[j];
                            sum += float(kMxfp4Values[qs[j] >> 4]) * x[j + 8];
                        }
                        acc[k] += scale * sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q2_k_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 84;
                const uint8_t* scales = blk;
                const uint8_t* qs = blk + 16;
                const float d = fp16_to_fp32_scalar(load_u16(blk + 80));
                const float dmin = fp16_to_fp32_scalar(load_u16(blk + 82));
                const int64_t base = b * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + 32 * n;
                    const uint8_t* sc = scales + 8 * n;
                    for (int j = 0; j < 4; ++j) {
                        const int shift = 2 * j;
                        const float dl0 = d * float(sc[2 * j] & 0x0Fu);
                        const float ml0 = dmin * float(sc[2 * j] >> 4);
                        const float dl1 = d * float(sc[2 * j + 1] & 0x0Fu);
                        const float ml1 = dmin * float(sc[2 * j + 1] >> 4);
                        const int64_t off = base + 128 * n + 32 * j;
                        for (int k = 0; k < nt; ++k) {
                            const float* x = x_ptrs[t0 + k] + off;
                            float s0 = 0.0f;
                            float s1 = 0.0f;
                            for (int l = 0; l < 16; ++l) {
                                s0 += (dl0 * float((q[l] >> shift) & 3u) - ml0) * x[l];
                                s1 += (dl1 * float((q[l + 16] >> shift) & 3u) - ml1) * x[l + 16];
                            }
                            acc[k] += s0 + s1;
                        }
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q3_k_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 110;
                const uint8_t* hmask = blk;
                const uint8_t* qs = blk + 32;
                int8_t sc[16];
                unpack_scales_q3_k(blk + 96, sc);
                const float d = fp16_to_fp32_scalar(load_u16(blk + 108));
                const int64_t base = b * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + 32 * n;
                    for (int j = 0; j < 4; ++j) {
                        const int shift = 2 * j;
                        const uint8_t m = uint8_t(1u << (4 * n + j));
                        const float dl0 = d * float(sc[8 * n + 2 * j]);
                        const float dl1 = d * float(sc[8 * n + 2 * j + 1]);
                        const int64_t off = base + 128 * n + 32 * j;
                        for (int k = 0; k < nt; ++k) {
                            const float* x = x_ptrs[t0 + k] + off;
                            float s0 = 0.0f;
                            float s1 = 0.0f;
                            for (int l = 0; l < 16; ++l) {
                                const int q0 = int((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                                const int q1 = int((q[l + 16] >> shift) & 3u) - ((hmask[l + 16] & m) ? 0 : 4);
                                s0 += float(q0) * x[l];
                                s1 += float(q1) * x[l + 16];
                            }
                            acc[k] += dl0 * s0 + dl1 * s1;
                        }
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq4_nl_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 32;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 18;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const uint8_t* qs = blk + 2;
                const int64_t off = b * 32;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        sum += float(kvalues_iq4nl[qs[i] & 0x0Fu]) * x[i];
                        sum += float(kvalues_iq4nl[qs[i] >> 4]) * x[i + 16];
                    }
                    acc[k] += d * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq4_xs_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 136;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const uint16_t scales_h = load_u16(blk + 2);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs = blk + 8;
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls =
                        int((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
                    const float dl = d * float(ls - 32);
                    const uint8_t* q = qs + 16 * ib;
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float sum = 0.0f;
                        for (int l = 0; l < 16; ++l) {
                            sum += float(kvalues_iq4nl[q[l] & 0x0Fu]) * x[l];
                            sum += float(kvalues_iq4nl[q[l] >> 4]) * x[l + 16];
                        }
                        acc[k] += dl * sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq3_xxs_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 98;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t aux32 = load_u32(blk + 66 + 4 * ib);
                    const float dl = d * float(2u * (aux32 >> 28) + 1u) * 0.25f;
                    int8_t q[32];
                    decode_iq3_xxs_subblock(blk + 2 + 8 * ib, aux32, q);
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float sum = 0.0f;
                        for (int i = 0; i < 32; ++i)
                            sum += float(q[i]) * x[i];
                        acc[k] += dl * sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq3_s_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 110;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t ls = (blk[106 + ib / 2] >> (4 * (ib % 2))) & 0x0Fu;
                    const float dl = d * float(1u + 2u * ls);
                    int8_t q[32];
                    decode_iq3_s_subblock(blk + 2 + 8 * ib, blk[66 + ib], blk + 74 + 4 * ib, q);
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float sum = 0.0f;
                        for (int i = 0; i < 32; ++i)
                            sum += float(q[i]) * x[i];
                        acc[k] += dl * sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq2_xxs_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                         const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 66;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* sb = blk + 2 + 8 * ib;
                    const uint32_t aux32 = load_u32(sb + 4);
                    const float dl = d * float(2u * (aux32 >> 28) + 1u) * 0.125f;
                    int8_t q[32];
                    decode_iq2_xxs_subblock(sb, aux32, q);
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float sum = 0.0f;
                        for (int i = 0; i < 32; ++i)
                            sum += float(q[i]) * x[i];
                        acc[k] += dl * sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq2_xs_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 74;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    uint16_t qs4[4];
                    for (int l = 0; l < 4; ++l)
                        qs4[l] = load_u16(blk + 2 + 8 * ib + 2 * l);
                    int8_t q[32];
                    decode_iq2_xs_subblock(qs4, q);
                    const uint8_t sc = blk[66 + ib];
                    const float dl0 = d * float(2u * (sc & 0x0Fu) + 1u) * 0.125f;
                    const float dl1 = d * float(2u * (sc >> 4) + 1u) * 0.125f;
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float s0 = 0.0f;
                        float s1 = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            s0 += float(q[i]) * x[i];
                            s1 += float(q[i + 16]) * x[i + 16];
                        }
                        acc[k] += dl0 * s0 + dl1 * s1;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq2_s_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 82;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    int8_t q[32];
                    decode_iq2_s_subblock(blk + 2 + 4 * ib, blk[66 + ib], blk + 34 + 4 * ib, q);
                    const uint8_t sc = blk[74 + ib];
                    const float dl0 = d * float(2u * (sc & 0x0Fu) + 1u) * 0.125f;
                    const float dl1 = d * float(2u * (sc >> 4) + 1u) * 0.125f;
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float s0 = 0.0f;
                        float s1 = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            s0 += float(q[i]) * x[i];
                            s1 += float(q[i + 16]) * x[i + 16];
                        }
                        acc[k] += dl0 * s0 + dl1 * s1;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq1_s_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 50;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t qh = load_u16(blk + 34 + 2 * ib);
                    const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
                    const float delta = (qh & 0x8000u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx =
                            uint32_t(blk[2 + 4 * ib + l]) | (((uint32_t(qh) >> (3 * l)) & 7u) << 8);
                        decode_iq1_group8(idx, q + 8 * l);
                    }
                    const int64_t off = base + 32 * ib;
                    for (int k = 0; k < nt; ++k) {
                        const float* x = x_ptrs[t0 + k] + off;
                        float sum = 0.0f;
                        for (int i = 0; i < 32; ++i)
                            sum += (float(q[i]) + delta) * x[i];
                        acc[k] += dl * sum;
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_iq1_m_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                       const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 256;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 56;
                uint16_t sc[4];
                for (int i = 0; i < 4; ++i)
                    sc[i] = load_u16(blk + 48 + 2 * i);
                const uint16_t d_bits = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                 ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = fp16_to_fp32_scalar(d_bits);
                const int64_t base = b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t tmp = sc[ib / 2] >> (6 * (ib % 2));
                    const float dl[2] = {
                        d * float(2u * (tmp & 7u) + 1u),
                        d * float(2u * ((tmp >> 3) & 7u) + 1u),
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t qhl = uint8_t(blk[32 + 2 * ib + l / 2] >> (4 * (l % 2)));
                        const uint32_t idx = uint32_t(blk[4 * ib + l]) | ((uint32_t(qhl) & 7u) << 8);
                        const float delta = (qhl & 8u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                        const float d1q = dl[l / 2];
                        uint8_t q[8];
                        decode_iq1_group8(idx, q);
                        const int64_t off = base + 32 * ib + 8 * l;
                        for (int k = 0; k < nt; ++k) {
                            const float* x = x_ptrs[t0 + k] + off;
                            float sum = 0.0f;
                            for (int i = 0; i < 8; ++i)
                                sum += (float(q[i]) + delta) * x[i];
                            acc[k] += d1q * sum;
                        }
                    }
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q1_0_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 128;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 18;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const uint8_t* qs = blk + 2;
                const int64_t off = b * 128;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t bits = qs[i];
                        for (int bit = 0; bit < 8; ++bit)
                            sum += (bits & (1u << bit)) ? x[8 * i + bit] : -x[8 * i + bit];
                    }
                    acc[k] += d * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

void gemm_q2_0_scalar(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                      const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    const int64_t nb = n_in / 64;
    for (int t0 = 0; t0 < n_tokens; t0 += kTileTokens) {
        const int nt = std::min(kTileTokens, n_tokens - t0);
        for (int64_t r = row_begin; r < row_end; ++r) {
            const uint8_t* row = weights + uint64_t(r) * row_bytes;
            float acc[kTileTokens] = {};
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 18;
                const float d = fp16_to_fp32_scalar(load_u16(blk));
                const uint8_t* qs = blk + 2;
                const int64_t off = b * 64;
                for (int k = 0; k < nt; ++k) {
                    const float* x = x_ptrs[t0 + k] + off;
                    float sum = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t q = qs[i];
                        sum += float(int((q >> 0) & 3u) - 1) * x[4 * i + 0];
                        sum += float(int((q >> 2) & 3u) - 1) * x[4 * i + 1];
                        sum += float(int((q >> 4) & 3u) - 1) * x[4 * i + 2];
                        sum += float(int((q >> 6) & 3u) - 1) * x[4 * i + 3];
                    }
                    acc[k] += d * sum;
                }
            }
            const int64_t out_r = r - row_begin;
            for (int k = 0; k < nt; ++k)
                out[int64_t(t0 + k) * out_stride + out_r] = acc[k];
        }
    }
}

} // namespace

const CpuQuantOps& ops_scalar() {
    static constexpr CpuQuantOps kOps = {
        .Q8_0 = gemm_q8_0_scalar,
        .Q2_K = gemm_q2_k_scalar,
        .Q3_K = gemm_q3_k_scalar,
        .Q4_K = gemm_q4_k_scalar,
        .Q5_K = gemm_q5_k_scalar,
        .Q6_K = gemm_q6_k_scalar,
        .Q4_0 = gemm_q4_0_scalar,
        .Q4_1 = gemm_q4_1_scalar,
        .Q5_0 = gemm_q5_0_scalar,
        .Q5_1 = gemm_q5_1_scalar,
        .IQ4_NL = gemm_iq4_nl_scalar,
        .IQ4_XS = gemm_iq4_xs_scalar,
        .IQ3_XXS = gemm_iq3_xxs_scalar,
        .IQ3_S = gemm_iq3_s_scalar,
        .IQ2_XXS = gemm_iq2_xxs_scalar,
        .IQ2_XS = gemm_iq2_xs_scalar,
        .IQ2_S = gemm_iq2_s_scalar,
        .IQ1_S = gemm_iq1_s_scalar,
        .IQ1_M = gemm_iq1_m_scalar,
        .MXFP4 = gemm_mxfp4_scalar,
        .NVFP4 = gemm_nvfp4_scalar,
        .Q1_0 = gemm_q1_0_scalar,
        .Q2_0 = gemm_q2_0_scalar,
        .BF16 = gemm_bf16_scalar,
    };
    return kOps;
}

} // namespace am::kernels::cpu_detail
