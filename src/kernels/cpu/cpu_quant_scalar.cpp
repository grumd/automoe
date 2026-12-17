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

} // namespace

const CpuQuantOps& ops_scalar() {
    static constexpr CpuQuantOps kOps = {
        .q8_0 = gemm_q8_0_scalar,
        .q4_k = gemm_q4_k_scalar,
        .q5_k = gemm_q5_k_scalar,
        .q6_k = gemm_q6_k_scalar,
        .q4_0 = gemm_q4_0_scalar,
        .q5_1 = gemm_q5_1_scalar,
        .bf16 = gemm_bf16_scalar,
        .mxfp4 = gemm_mxfp4_scalar,
    };
    return kOps;
}

} // namespace am::kernels::cpu_detail
