// Unit/GPU tests for the Phase 3 MLA core kernels:
// - mla_rope_interleaved_mrope vs a deterministic CPU fp64 reference (q_pe, k_pe, indexer trailing slice)
// - mla_absorb_q / mla_expand_v vs CPU fp64 references over F32/F16/BF16/Q8_0/IQ4_NL banks, small and real shapes
// - mla_append_kv paged F16/Q8_0 writes, side raw rows, tier mirrors and host slabs
// - mla_pool_keys gated softmax + APE + RMSNorm + partial interleaved M-RoPE, paged/multi-seq/sentinel checks
// - zero-token guards and CUDA graph capture/replay for all of the above.

#include "../gpu/gpu_test.h"
#include "../support/bf16.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/mla.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <limits>
#include <random>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

template <class T>
gpu::DeviceBuffer upload(const std::vector<T>& v, const gpu::Stream& stream) {
    auto buf = must(gpu::DeviceBuffer::create(0, std::max<size_t>(v.size(), 1) * sizeof(T)));
    if (!v.empty())
        gpu::copy_async(buf.data(), v.data(), v.size() * sizeof(T), stream);
    return buf;
}

template <class T>
std::vector<T> download(const gpu::DeviceBuffer& buf, size_t n, const gpu::Stream& stream) {
    std::vector<T> v(n);
    if (n > 0)
        gpu::copy_async(v.data(), buf.data(), n * sizeof(T), stream);
    stream.sync();
    return v;
}

uint16_t f16_bits(float f) {
    return std::bit_cast<uint16_t>(__float2half_rn(f));
}

float from_f16(uint16_t b) {
    return __half2float(std::bit_cast<__half>(b));
}

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = f16_bits(v[i]);
    return r;
}

struct ErrorMetrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    size_t exact_mismatches = 0;
};

ErrorMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0)
            ++exact;
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs, exact};
}

int host_mrope_section_of_pair(int p, const int s[4]) {
    const int sect_dims = s[0] + s[1] + s[2] + s[3];
    const int sector = p % sect_dims;
    if (sector % 3 == 1 && sector < 3 * s[1])
        return 1;
    if (sector % 3 == 2 && sector < 3 * s[2])
        return 2;
    if (sector % 3 == 0 && sector < 3 * s[0])
        return 0;
    return 3;
}

void rope_interleaved_ref(const std::vector<float>& x, const std::vector<int32_t>& pos, int64_t n_tokens,
                          int64_t n_heads, int64_t head_dim, int64_t rope_dims, int64_t rope_offset,
                          const int sections[4], float freq_base, std::vector<float>& out) {
    out = x;
    const int64_t half = rope_dims / 2;
    const float theta_scale_f = float(std::pow(freq_base, -2.0f / float(rope_dims)));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const size_t base = size_t((t * n_heads + h) * head_dim + rope_offset);
            for (int64_t p = 0; p < half; ++p) {
                const int sec = host_mrope_section_of_pair(int(p), sections);
                const double posv = double(pos[size_t(sec) * size_t(n_tokens) + size_t(t)]);
                const double theta = posv * std::pow(double(theta_scale_f), double(p));
                const double c = std::cos(theta);
                const double s = std::sin(theta);
                const double x0 = double(x[base + size_t(2 * p)]);
                const double x1 = double(x[base + size_t(2 * p + 1)]);
                out[base + size_t(p)] = float(x0 * c - x1 * s);
                out[base + size_t(p + half)] = float(x0 * s + x1 * c);
            }
        }
    }
}

// Independent CPU block decoders for the K-quant/super-block weight types used by the projection tests.
void decode_q4_k_block(const uint8_t* block, float* out) {
    uint16_t d_bits = 0, dm_bits = 0;
    std::memcpy(&d_bits, block, 2);
    std::memcpy(&dm_bits, block + 2, 2);
    const float d = from_f16(d_bits);
    const float dmin = from_f16(dm_bits);
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;
    for (int chunk = 0; chunk < 8; ++chunk) {
        int sc = 0, m = 0;
        if (chunk < 4) {
            sc = scales[chunk] & 63;
            m = scales[chunk + 4] & 63;
        } else {
            sc = (scales[chunk + 4] & 0xF) | ((scales[chunk - 4] >> 6) << 4);
            m = (scales[chunk + 4] >> 4) | ((scales[chunk] >> 6) << 4);
        }
        const float d1 = d * float(sc);
        const float m1 = dmin * float(m);
        for (int l = 0; l < 32; ++l) {
            const uint8_t q = qs[(chunk / 2) * 32 + l];
            const int qv = chunk % 2 ? (q >> 4) : (q & 0xF);
            out[chunk * 32 + l] = d1 * float(qv) - m1;
        }
    }
}

void decode_q6_k_block(const uint8_t* block, float* out) {
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, block + 208, 2);
    const float d = from_f16(d_bits);
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int ip = chunk / 4;
        const int sub = chunk % 4;
        for (int l = 0; l < 32; ++l) {
            const int q = ql[64 * ip + (sub % 2) * 32 + l];
            const int qv = ((sub < 2 ? (q & 0xF) : (q >> 4)) | (((qh[32 * ip + l] >> (2 * sub)) & 3) << 4)) - 32;
            out[chunk * 32 + l] = d * float(scales[8 * ip + l / 16 + 2 * sub]) * float(qv);
        }
    }
}

void decode_q5_1_block(const uint8_t* block, float* out) {
    uint16_t d_bits = 0, m_bits = 0;
    std::memcpy(&d_bits, block, 2);
    std::memcpy(&m_bits, block + 2, 2);
    const float d = from_f16(d_bits);
    const float mmin = from_f16(m_bits);
    const uint32_t qh =
        uint32_t(block[4]) | (uint32_t(block[5]) << 8) | (uint32_t(block[6]) << 16) | (uint32_t(block[7]) << 24);
    const uint8_t* qs = block + 8;
    for (int i = 0; i < 16; ++i) {
        const int lo = (qs[i] & 0xF) | (int((qh >> i) & 1) << 4);
        const int hi = (qs[i] >> 4) | (int((qh >> (i + 16)) & 1) << 4);
        out[i] = float(lo) * d + mmin;
        out[i + 16] = float(hi) * d + mmin;
    }
}

// Weight bank builder used by absorb/expand tests; decoded weights are the exact float values the kernel must read.
struct TestBank {
    QuantType type = QuantType::F32;
    int64_t n_in = 0;
    int64_t n_out = 0;
    int64_t n_matrices = 0;
    uint64_t row_bytes = 0;
    uint64_t matrix_bytes = 0;
    std::vector<uint8_t> data;
    std::vector<float> decoded; // [n_matrices, n_out, n_in]
};

TestBank make_bank(QuantType type, int64_t n_in, int64_t n_out, int64_t H, uint64_t seed) {
    TestBank b;
    b.type = type;
    b.n_in = n_in;
    b.n_out = n_out;
    b.n_matrices = H;
    b.decoded.assign(size_t(H * n_out * n_in), 0.0f);
    const int64_t n_rows = H * n_out;

    if (type == QuantType::F32) {
        const auto v = random_floats(size_t(n_rows * n_in), seed);
        b.row_bytes = uint64_t(n_in) * 4;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.resize(size_t(n_rows * n_in * 4));
        std::memcpy(b.data.data(), v.data(), b.data.size());
        b.decoded = v;
    } else if (type == QuantType::F16) {
        const auto v = random_floats(size_t(n_rows * n_in), seed);
        b.row_bytes = uint64_t(n_in) * 2;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.resize(size_t(n_rows * n_in) * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = f16_bits(v[i]);
            std::memcpy(b.data.data() + i * 2, &h, 2);
            b.decoded[i] = from_f16(h);
        }
    } else if (type == QuantType::BF16) {
        const auto v = random_floats(size_t(n_rows * n_in), seed);
        const auto bits = test::to_bf16(v);
        b.row_bytes = uint64_t(n_in) * 2;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.resize(size_t(n_rows * n_in) * 2);
        std::memcpy(b.data.data(), bits.data(), b.data.size());
        for (size_t i = 0; i < bits.size(); ++i)
            b.decoded[i] = test::from_bf16(bits[i]);
    } else if (type == QuantType::Q8_0) {
        REQUIRE(n_in % 32 == 0);
        b.row_bytes = uint64_t(n_in / 32) * 34;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.assign(size_t(b.matrix_bytes * uint64_t(H)), 0);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> q(-127, 127);
        const uint16_t d_bits = f16_bits(0.013f);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t blk = 0; blk < n_in / 32; ++blk) {
                uint8_t* block = b.data.data() + size_t(r) * b.row_bytes + size_t(blk) * 34;
                std::memcpy(block, &d_bits, 2);
                const float d = from_f16(d_bits);
                for (int i = 0; i < 32; ++i) {
                    const int8_t qv = int8_t(q(rng));
                    block[2 + i] = uint8_t(qv);
                    b.decoded[size_t((r * n_in) + blk * 32 + i)] = d * float(qv);
                }
            }
        }
    } else if (type == QuantType::IQ4_NL) {
        REQUIRE(n_in % 32 == 0);
        static constexpr int8_t kTable[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        b.row_bytes = uint64_t(n_in / 32) * 18;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.assign(size_t(b.matrix_bytes * uint64_t(H)), 0);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> q(0, 255);
        const uint16_t d_bits = f16_bits(0.011f);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t blk = 0; blk < n_in / 32; ++blk) {
                uint8_t* block = b.data.data() + size_t(r) * b.row_bytes + size_t(blk) * 18;
                std::memcpy(block, &d_bits, 2);
                const float d = from_f16(d_bits);
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = uint8_t(q(rng));
                    block[2 + i] = byte;
                    b.decoded[size_t((r * n_in) + blk * 32 + i)] = d * float(kTable[byte & 0xf]);
                    b.decoded[size_t((r * n_in) + blk * 32 + i + 16)] = d * float(kTable[byte >> 4]);
                }
            }
        }
    } else if (type == QuantType::Q5_1) {
        REQUIRE(n_in % 32 == 0);
        b.row_bytes = uint64_t(n_in / 32) * 24;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.assign(size_t(b.matrix_bytes * uint64_t(H)), 0);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> byte(0, 255);
        const uint16_t d_bits = f16_bits(0.01f);
        const uint16_t m_bits = f16_bits(-0.02f);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t blk = 0; blk < n_in / 32; ++blk) {
                uint8_t* block = b.data.data() + size_t(r) * b.row_bytes + size_t(blk) * 24;
                std::memcpy(block, &d_bits, 2);
                std::memcpy(block + 2, &m_bits, 2);
                for (int i = 0; i < 4; ++i)
                    block[4 + i] = uint8_t(byte(rng));
                for (int i = 0; i < 16; ++i)
                    block[8 + i] = uint8_t(byte(rng));
                float tmp[32];
                decode_q5_1_block(block, tmp);
                for (int i = 0; i < 32; ++i)
                    b.decoded[size_t(r * n_in + blk * 32 + i)] = tmp[i];
            }
        }
    } else if (type == QuantType::Q4_K) {
        REQUIRE(n_in % 256 == 0);
        b.row_bytes = uint64_t(n_in / 256) * 144;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.assign(size_t(b.matrix_bytes * uint64_t(H)), 0);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> byte(0, 255);
        const uint16_t d_bits = f16_bits(0.004f);
        const uint16_t dm_bits = f16_bits(0.0005f);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t blk = 0; blk < n_in / 256; ++blk) {
                uint8_t* block = b.data.data() + size_t(r) * b.row_bytes + size_t(blk) * 144;
                std::memcpy(block, &d_bits, 2);
                std::memcpy(block + 2, &dm_bits, 2);
                for (int i = 0; i < 12; ++i)
                    block[4 + i] = uint8_t(byte(rng) & 0x3F);
                for (int i = 0; i < 128; ++i)
                    block[16 + i] = uint8_t(byte(rng));
                float tmp[256];
                decode_q4_k_block(block, tmp);
                for (int i = 0; i < 256; ++i)
                    b.decoded[size_t(r * n_in + blk * 256 + i)] = tmp[i];
            }
        }
    } else if (type == QuantType::Q6_K) {
        REQUIRE(n_in % 256 == 0);
        b.row_bytes = uint64_t(n_in / 256) * 210;
        b.matrix_bytes = b.row_bytes * uint64_t(n_out);
        b.data.assign(size_t(b.matrix_bytes * uint64_t(H)), 0);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> byte(0, 255);
        const uint16_t d_bits = f16_bits(0.004f);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t blk = 0; blk < n_in / 256; ++blk) {
                uint8_t* block = b.data.data() + size_t(r) * b.row_bytes + size_t(blk) * 210;
                for (int i = 0; i < 128; ++i)
                    block[i] = uint8_t(byte(rng));
                for (int i = 0; i < 64; ++i)
                    block[128 + i] = uint8_t(byte(rng));
                for (int i = 0; i < 16; ++i)
                    block[192 + i] = uint8_t(int8_t(int(byte(rng) % 31) - 15));
                std::memcpy(block + 208, &d_bits, 2);
                float tmp[256];
                decode_q6_k_block(block, tmp);
                for (int i = 0; i < 256; ++i)
                    b.decoded[size_t(r * n_in + blk * 256 + i)] = tmp[i];
            }
        }
    } else {
        FAIL("make_bank: unsupported test type");
    }
    return b;
}

std::vector<float> absorb_q_ref(const TestBank& wk_b, const std::vector<float>& q_nope, const std::vector<float>& q_pe,
                                int64_t n_tokens, int64_t qk_rope_dim) {
    const int64_t H = wk_b.n_matrices;
    const int64_t n_in = wk_b.n_in;
    const int64_t n_out = wk_b.n_out;
    std::vector<float> out(size_t(n_tokens * H * (n_out + qk_rope_dim)), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            const size_t xbase = size_t((t * H + h) * n_in);
            const size_t obase = size_t((t * H + h) * (n_out + qk_rope_dim));
            for (int64_t o = 0; o < n_out; ++o) {
                double acc = 0.0;
                const size_t wbase = size_t((h * n_out + o) * n_in);
                for (int64_t i = 0; i < n_in; ++i)
                    acc += double(wk_b.decoded[wbase + size_t(i)]) * double(q_nope[xbase + size_t(i)]);
                out[obase + size_t(o)] = float(acc);
            }
            for (int64_t d = 0; d < qk_rope_dim; ++d)
                out[obase + size_t(n_out + d)] = q_pe[size_t((t * H + h) * qk_rope_dim + d)];
        }
    }
    return out;
}

std::vector<float> expand_v_ref(const TestBank& wv_b, const std::vector<float>& latent, const std::vector<float>* gate,
                                int64_t n_tokens) {
    const int64_t H = wv_b.n_matrices;
    const int64_t n_in = wv_b.n_in;
    const int64_t n_out = wv_b.n_out;
    std::vector<float> out(size_t(n_tokens * H * n_out), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            const size_t xbase = size_t((t * H + h) * n_in);
            const size_t obase = size_t((t * H + h) * n_out);
            for (int64_t o = 0; o < n_out; ++o) {
                double acc = 0.0;
                const size_t wbase = size_t((h * n_out + o) * n_in);
                for (int64_t i = 0; i < n_in; ++i)
                    acc += double(wv_b.decoded[wbase + size_t(i)]) * double(latent[xbase + size_t(i)]);
                double v = acc;
                if (gate != nullptr)
                    v *= 1.0 / (1.0 + std::exp(-double((*gate)[obase + size_t(o)])));
                out[obase + size_t(o)] = float(v);
            }
        }
    }
    return out;
}

kernels::BankView bank_view(const TestBank& b, const gpu::DeviceBuffer& data,
                            const gpu::DeviceBuffer* offsets = nullptr) {
    return kernels::BankView{data.data(),  b.type,
                             b.n_in,       b.n_out,
                             b.row_bytes,  b.matrix_bytes,
                             b.n_matrices, offsets != nullptr ? static_cast<const int64_t*>(offsets->data()) : nullptr};
}

void check_projection_case(const gpu::Stream& stream, QuantType type, int64_t n_in, int64_t n_out, int64_t H,
                           int64_t n_tokens, int64_t qk_rope_dim, bool gated, uint64_t seed) {
    CAPTURE(int(type));
    CAPTURE(n_in);
    CAPTURE(n_out);
    CAPTURE(H);
    CAPTURE(n_tokens);
    CAPTURE(qk_rope_dim);
    CAPTURE(gated);

    const TestBank wk = make_bank(type, n_in, n_out, H, seed + 1);
    const TestBank wv = make_bank(type, n_in, n_out, H, seed + 2);
    auto d_wk = upload(wk.data, stream);
    auto d_wv = upload(wv.data, stream);
    const kernels::BankView wk_b = bank_view(wk, d_wk);
    const kernels::BankView wv_b = bank_view(wv, d_wv);

    // Absorb: q_nope [T, H, n_in], q_pe [T, H, qk_rope_dim], out [T, H, n_out + qk_rope_dim].
    {
        const auto q_nope = random_floats(size_t(n_tokens * H * n_in), seed + 3);
        const auto q_pe = random_floats(size_t(n_tokens * H * qk_rope_dim), seed + 4);
        auto d_qn = upload(q_nope, stream);
        auto d_qp = upload(q_pe, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * H * (n_out + qk_rope_dim)) * sizeof(float)));
        kernels::mla_absorb_q(wk_b, as<float>(d_qn.data()), as<float>(d_qp.data()), as<float>(d_out.data()), n_tokens,
                              qk_rope_dim, stream.get());
        const auto got = download<float>(d_out, size_t(n_tokens * H * (n_out + qk_rope_dim)), stream);
        const auto ref = absorb_q_ref(wk, q_nope, q_pe, n_tokens, qk_rope_dim);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms <= 1e-5);
        CHECK(m.max_abs <= 1e-4);
        // The q_pe tail must be a bit-exact copy.
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t h = 0; h < H; ++h)
                for (int64_t d = 0; d < qk_rope_dim; ++d) {
                    const size_t oi = size_t((t * H + h) * (n_out + qk_rope_dim) + n_out + d);
                    const size_t pi = size_t((t * H + h) * qk_rope_dim + d);
                    CHECK(std::memcmp(&got[oi], &q_pe[pi], sizeof(float)) == 0);
                }
    }

    // Expand: latent [T, H, n_in] (same width), gate optional [T, H, n_out].
    {
        const auto latent = random_floats(size_t(n_tokens * H * n_in), seed + 5);
        const auto gate_host = random_floats(size_t(n_tokens * H * n_out), seed + 6);
        auto d_lat = upload(latent, stream);
        auto d_gate = upload(gate_host, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * H * n_out) * sizeof(float)));
        kernels::mla_expand_v(wv_b, as<float>(d_lat.data()), gated ? as<float>(d_gate.data()) : nullptr,
                              as<float>(d_out.data()), n_tokens, stream.get());
        const auto got = download<float>(d_out, size_t(n_tokens * H * n_out), stream);
        const auto ref = expand_v_ref(wv, latent, gated ? &gate_host : nullptr, n_tokens);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms <= 1e-5);
        CHECK(m.max_abs <= 1e-4);
    }
}

void check_rope_case(const gpu::Stream& stream, int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t rope_dims,
                     int64_t rope_offset, uint64_t seed) {
    const int sections[4] = {12, 10, 10, 0};
    const float freq_base = 10000.0f;
    std::vector<int32_t> pos(size_t(4 * n_tokens));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int32_t tv = int32_t(11 + 3 * t);
        pos[size_t(t)] = tv;
        pos[size_t(n_tokens + t)] = int32_t(23 + 5 * t);
        pos[size_t(2 * n_tokens + t)] = int32_t(101 + 7 * t);
        pos[size_t(3 * n_tokens + t)] = tv;
    }
    const auto x = random_floats(size_t(n_tokens * n_heads * head_dim), seed);
    std::vector<float> ref;
    rope_interleaved_ref(x, pos, n_tokens, n_heads, head_dim, rope_dims, rope_offset, sections, freq_base, ref);

    auto d_x = upload(x, stream);
    auto d_pos = upload(pos, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
    kernels::mla_rope_interleaved_mrope(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()),
                                        n_tokens, n_heads, head_dim, rope_dims, rope_offset, sections, freq_base,
                                        stream.get());
    const auto got = download<float>(d_out, x.size(), stream);
    const ErrorMetrics m = compare_f32(got, ref);
    CHECK(m.rel_rms <= 1e-5);
    CHECK(m.max_abs <= 1e-4);
    // Non-rotated dims are copied unchanged when out-of-place.
    for (size_t i = 0; i < x.size(); ++i) {
        const int64_t col = int64_t(i % size_t(head_dim));
        if (col < rope_offset || col >= rope_offset + rope_dims)
            CHECK(got[i] == x[i]);
    }

    // In-place must produce the identical result.
    auto d_inplace = upload(x, stream);
    kernels::mla_rope_interleaved_mrope(as<float>(d_inplace.data()), as<int32_t>(d_pos.data()),
                                        as<float>(d_inplace.data()), n_tokens, n_heads, head_dim, rope_dims,
                                        rope_offset, sections, freq_base, stream.get());
    CHECK(download<float>(d_inplace, x.size(), stream) == got);
}

// Append reference helpers -------------------------------------------------------------------------------------------
void encode_k_row_ref(const std::vector<float>& kv_cmpr, const std::vector<float>& k_pe, int64_t tok, KvType kv_type,
                      uint8_t* dst) {
    float src[576];
    for (int d = 0; d < 512; ++d)
        src[d] = kv_cmpr[size_t(tok * 512 + d)];
    for (int d = 0; d < 64; ++d)
        src[512 + d] = k_pe[size_t(tok * 64 + d)];
    if (kv_type == KvType::F16) {
        for (int d = 0; d < 576; ++d) {
            const uint16_t h = f16_bits(src[d]);
            std::memcpy(dst + d * 2, &h, 2);
        }
    } else {
        for (int g = 0; g < 18; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
                amax = std::max(amax, std::fabs(src[g * 32 + i]));
            const uint16_t d_bits = f16_bits(std::min(amax / 127.0f, 65504.0f));
            const float df = from_f16(d_bits);
            const float inv = df != 0.0f ? 1.0f / df : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int qi = int(std::nearbyint(src[g * 32 + i] * inv));
                qi = std::max(-127, std::min(127, qi));
                dst[g * 32 + i] = uint8_t(int8_t(qi));
            }
            std::memcpy(dst + 576 + g * 2, &d_bits, 2);
        }
        // The 12 padding bytes after the 18 scales are untouched (sentinel from above).
    }
}

void pool_keys_ref(const std::vector<uint16_t>& raw, int64_t raw_stride, const std::vector<float>* gamma, float eps,
                   int64_t rope_dims, float freq_base, const std::vector<int32_t>& cells,
                   const std::vector<int32_t>& pool_pos, int64_t pos_stride, const int32_t sections[4],
                   const std::vector<int32_t>& seq_ids, const std::vector<int32_t>& page_table, int64_t pt_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t idx_dim, int64_t kpool, const std::vector<float>& ape,
                   std::vector<std::vector<float>>& out_rows) {
    out_rows.assign(size_t(n_tokens), {});
    const int64_t half = rope_dims / 2;
    const int64_t offset = idx_dim - rope_dims;
    const int64_t blocks_per_page = page_tokens / kpool;
    const float theta_scale_f = float(std::pow(freq_base, -2.0f / float(rope_dims)));
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int32_t cell = cells[size_t(tok)];
        if (cell < 0 || (int64_t(cell) + 1) % kpool != 0)
            continue;
        const int32_t seq = seq_ids[size_t(tok)];
        const int64_t block_id = int64_t(cell) / kpool;
        const int64_t lp = block_id / blocks_per_page;
        const int64_t bp = block_id % blocks_per_page;
        const int64_t pp = page_table[size_t(seq * pt_stride + lp)];
        const int64_t raw_row_width = 2 * idx_dim;
        const size_t raw_base = size_t(pp * raw_stride + bp * kpool * raw_row_width);
        std::vector<double> pooled(static_cast<size_t>(idx_dim), 0.0);
        for (int64_t d = 0; d < idx_dim; ++d) {
            std::vector<double> logits(static_cast<size_t>(kpool));
            double mx = -std::numeric_limits<double>::infinity();
            for (int64_t m = 0; m < kpool; ++m) {
                const size_t row = raw_base + size_t(m * raw_row_width);
                logits[size_t(m)] =
                    double(from_f16(raw[row + size_t(idx_dim + d)])) + double(ape[size_t(m * idx_dim + d)]);
                mx = std::max(mx, logits[size_t(m)]);
            }
            double denom = 0.0;
            for (int64_t m = 0; m < kpool; ++m)
                denom += std::exp(logits[size_t(m)] - mx);
            double acc = 0.0;
            for (int64_t m = 0; m < kpool; ++m) {
                const double p = std::exp(logits[size_t(m)] - mx) / denom;
                const size_t row = raw_base + size_t(m * raw_row_width);
                acc += p * double(from_f16(raw[row + size_t(d)]));
            }
            pooled[size_t(d)] = acc;
        }
        double ss = 0.0;
        for (double v : pooled)
            ss += v * v;
        const double inv_rms = 1.0 / std::sqrt(ss / double(idx_dim) + double(eps));
        std::vector<double> normed(static_cast<size_t>(idx_dim));
        for (int64_t d = 0; d < idx_dim; ++d)
            normed[size_t(d)] = pooled[size_t(d)] * inv_rms * (gamma != nullptr ? double((*gamma)[size_t(d)]) : 1.0);
        std::vector<double> vals = normed;
        for (int64_t p = 0; p < half; ++p) {
            const int sec = host_mrope_section_of_pair(int(p), sections);
            const double posv = double(pool_pos[size_t(sec * pos_stride + tok)]);
            const double theta = posv * std::pow(double(theta_scale_f), double(p));
            const double c = std::cos(theta);
            const double s = std::sin(theta);
            const double x0 = normed[size_t(offset + 2 * p)];
            const double x1 = normed[size_t(offset + 2 * p + 1)];
            vals[size_t(offset + p)] = x0 * c - x1 * s;
            vals[size_t(offset + p + half)] = x0 * s + x1 * c;
        }
        out_rows[size_t(tok)].resize(static_cast<size_t>(idx_dim));
        for (int64_t d = 0; d < idx_dim; ++d)
            out_rows[size_t(tok)][size_t(d)] = float(vals[size_t(d)]);
    }
}

} // namespace

TEST_CASE("MLA kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::mla_rope_interleaved_mrope(nullptr, nullptr, nullptr, 0, 4, 64, 64, 0, nullptr, 1e4f, stream.get());
    kernels::mla_absorb_q({}, nullptr, nullptr, nullptr, 0, 64, stream.get());
    kernels::mla_expand_v({}, nullptr, nullptr, nullptr, 0, stream.get());
    kernels::mla_append_kv(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0, nullptr, 0, 0,
                           64, 0, KvType::F16, stream.get());
    kernels::mla_pool_keys(nullptr, 0, nullptr, 0.0f, 64, 1e4f, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 1,
                           nullptr, 0, 0, 64, 128, 4, nullptr, stream.get());
    stream.sync();
}

TEST_CASE("mla_rope_interleaved_mrope matches CPU fp64 reference for q_pe, k_pe and indexer trailing slice") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    check_rope_case(stream, 5, 4, 64, 64, 0, 11);   // q_pe [T, H, 64]
    check_rope_case(stream, 5, 1, 64, 64, 0, 12);   // k_pe [T, 1, 64]
    check_rope_case(stream, 5, 3, 128, 64, 64, 13); // indexer trailing 64 of 128
    check_rope_case(stream, 1, 1, 64, 64, 0, 14);
    check_rope_case(stream, 3, 2, 96, 64, 16, 15); // offset slice with unchanged front and tail
}

TEST_CASE("mla_absorb_q and mla_expand_v match CPU fp64 references across weight types and shapes") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // Small shapes cover float types and quantized gather types (32-wide blocks).
    for (const QuantType type : {QuantType::F32, QuantType::F16, QuantType::BF16, QuantType::Q8_0, QuantType::IQ4_NL}) {
        check_projection_case(stream, type, 64, 8, 2, 3, 8, false, 100 + uint64_t(type));
        check_projection_case(stream, type, 64, 8, 2, 3, 8, true, 200 + uint64_t(type));
    }
    // Real MLA shapes: absorb 192 -> 512 + 64 rope, expand 512 -> 256. F32 and quantized.
    check_projection_case(stream, QuantType::F32, 192, 512, 64, 2, 64, false, 301);
    check_projection_case(stream, QuantType::F32, 512, 256, 64, 2, 64, true, 302);
    check_projection_case(stream, QuantType::Q8_0, 192, 512, 8, 2, 64, false, 303);
    check_projection_case(stream, QuantType::Q8_0, 512, 256, 8, 2, 64, true, 304);
    // K-quant target types on the realistic 512 -> 256 wv_b geometry (and the matching absorb path).
    check_projection_case(stream, QuantType::Q4_K, 512, 256, 2, 2, 64, true, 305);
    check_projection_case(stream, QuantType::Q6_K, 512, 256, 2, 2, 64, false, 306);
    check_projection_case(stream, QuantType::Q5_1, 64, 8, 2, 3, 8, true, 307);

    // qk_rope_dim == 0 with a null q_pe pointer is valid for absorb_q.
    {
        const TestBank wk = make_bank(QuantType::F32, 32, 8, 2, 308);
        auto d_wk = upload(wk.data, stream);
        const auto q_nope = random_floats(size_t(2 * 2 * 32), 309);
        auto d_qn = upload(q_nope, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(2 * 2 * 8) * sizeof(float)));
        kernels::mla_absorb_q(bank_view(wk, d_wk), as<float>(d_qn.data()), nullptr, as<float>(d_out.data()), 2, 0,
                              stream.get());
        const auto got = download<float>(d_out, size_t(2 * 2 * 8), stream);
        const auto ref = absorb_q_ref(wk, q_nope, {}, 2, 0);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms <= 1e-5);
        CHECK(m.max_abs <= 1e-4);
    }
}

TEST_CASE("mla_absorb_q and mla_expand_v support non-contiguous BankView offsets") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_in = 32, n_out = 8, H = 3, n_tokens = 2, rope = 4;
    const TestBank wk = make_bank(QuantType::Q8_0, n_in, n_out, H, 401);
    const uint64_t gap = 64;
    const uint64_t matrix_bytes = wk.matrix_bytes;
    std::vector<uint8_t> packed(size_t(H * (matrix_bytes + gap)), 0x5A);
    std::vector<int64_t> offsets(static_cast<size_t>(H));
    for (int64_t h = 0; h < H; ++h) {
        offsets[size_t(h)] = int64_t(h * (matrix_bytes + gap));
        std::memcpy(packed.data() + size_t(offsets[size_t(h)]), wk.data.data() + size_t(h * matrix_bytes),
                    size_t(matrix_bytes));
    }
    auto d_packed = upload(packed, stream);
    auto d_offsets = upload(offsets, stream);
    const kernels::BankView off_view{
        d_packed.data(), wk.type,         wk.n_in,       wk.n_out,
        wk.row_bytes,    wk.matrix_bytes, wk.n_matrices, static_cast<const int64_t*>(d_offsets.data())};

    const auto q_nope = random_floats(size_t(n_tokens * H * n_in), 402);
    const auto q_pe = random_floats(size_t(n_tokens * H * rope), 403);
    auto d_qn = upload(q_nope, stream);
    auto d_qp = upload(q_pe, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * H * (n_out + rope)) * sizeof(float)));
    kernels::mla_absorb_q(off_view, as<float>(d_qn.data()), as<float>(d_qp.data()), as<float>(d_out.data()), n_tokens,
                          rope, stream.get());
    const auto got = download<float>(d_out, size_t(n_tokens * H * (n_out + rope)), stream);
    const auto ref = absorb_q_ref(wk, q_nope, q_pe, n_tokens, rope);
    const ErrorMetrics m = compare_f32(got, ref);
    CHECK(m.rel_rms <= 1e-5);
    CHECK(m.max_abs <= 1e-4);
}

TEST_CASE("mla_absorb_q and mla_expand_v with workspace match CPU reference across decode and TC prefill paths") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    CHECK(kernels::mla_project_workspace_bytes(0, 192, 512) == 0);
    CHECK(kernels::mla_project_workspace_bytes(64, 0, 512) == 0);
    CHECK(kernels::mla_project_workspace_bytes(64, 192, 0) == 0);
    CHECK(kernels::mla_project_workspace_bytes(64, 192, 512) == 2ULL * 64 * 512 * 192 * 2);
    CHECK(kernels::mla_project_workspace_bytes(64, 512, 256) == 2ULL * 64 * 256 * 512 * 2);
    CHECK(kernels::mla_project_workspace_bytes(1, 2, 3) == 32); // two 16-byte aligned banks

    auto run_ws_case = [&](QuantType type, int64_t n_in, int64_t n_out, int64_t H, int64_t n_tokens,
                           int64_t qk_rope_dim, bool gated, uint64_t seed) {
        CAPTURE(int(type));
        CAPTURE(n_in);
        CAPTURE(n_out);
        CAPTURE(H);
        CAPTURE(n_tokens);
        CAPTURE(qk_rope_dim);
        CAPTURE(gated);

        const size_t ws_bytes = kernels::mla_project_workspace_bytes(H, n_in, n_out);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 16)));
        const bool is_tc = n_tokens >= 16 && (n_in % 16 == 0);
        const double max_rel_rms = is_tc ? 1.5e-3 : 1e-5;
        const double max_abs_tol = is_tc ? 2e-2 : 1e-4;

        // Absorb Q
        {
            const TestBank wk = make_bank(type, n_in, n_out, H, seed + 1);
            auto d_wk = upload(wk.data, stream);
            const auto q_nope = random_floats(size_t(n_tokens * H * n_in), seed + 2);
            const auto q_pe = qk_rope_dim > 0 ? random_floats(size_t(n_tokens * H * qk_rope_dim), seed + 3)
                                              : std::vector<float>{};
            auto d_qn = upload(q_nope, stream);
            auto d_qp = upload(q_pe, stream);
            auto d_out =
                must(gpu::DeviceBuffer::create(0, size_t(n_tokens * H * (n_out + qk_rope_dim)) * sizeof(float)));
            kernels::mla_absorb_q(bank_view(wk, d_wk), as<float>(d_qn.data()),
                                  qk_rope_dim > 0 ? as<float>(d_qp.data()) : nullptr, as<float>(d_out.data()), n_tokens,
                                  qk_rope_dim, stream.get(), d_ws.data(), ws_bytes);
            const auto got = download<float>(d_out, size_t(n_tokens * H * (n_out + qk_rope_dim)), stream);
            const auto ref = absorb_q_ref(wk, q_nope, q_pe, n_tokens, qk_rope_dim);
            const ErrorMetrics m = compare_f32(got, ref);
            CHECK(m.rel_rms <= max_rel_rms);
            CHECK(m.max_abs <= max_abs_tol);
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t h = 0; h < H; ++h)
                    for (int64_t d = 0; d < qk_rope_dim; ++d) {
                        const size_t oi = size_t((t * H + h) * (n_out + qk_rope_dim) + n_out + d);
                        const size_t pi = size_t((t * H + h) * qk_rope_dim + d);
                        CHECK(std::memcmp(&got[oi], &q_pe[pi], sizeof(float)) == 0);
                    }
        }

        // Expand V
        {
            const TestBank wv = make_bank(type, n_in, n_out, H, seed + 4);
            auto d_wv = upload(wv.data, stream);
            const auto latent = random_floats(size_t(n_tokens * H * n_in), seed + 5);
            const auto gate_host = random_floats(size_t(n_tokens * H * n_out), seed + 6);
            auto d_lat = upload(latent, stream);
            auto d_gate = upload(gate_host, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * H * n_out) * sizeof(float)));
            kernels::mla_expand_v(bank_view(wv, d_wv), as<float>(d_lat.data()),
                                  gated ? as<float>(d_gate.data()) : nullptr, as<float>(d_out.data()), n_tokens,
                                  stream.get(), d_ws.data(), ws_bytes);
            const auto got = download<float>(d_out, size_t(n_tokens * H * n_out), stream);
            const auto ref = expand_v_ref(wv, latent, gated ? &gate_host : nullptr, n_tokens);
            const ErrorMetrics m = compare_f32(got, ref);
            CHECK(m.rel_rms <= max_rel_rms);
            CHECK(m.max_abs <= max_abs_tol);
        }
    };

    // Decode (n_tokens = 1) and TC prefill (16, 65, 130) across Q8_0, F16, F32, BF16, gated/ungated, with/without q_pe.
    uint64_t seed = 900;
    for (const int64_t n_tokens : {int64_t(1), int64_t(16), int64_t(65), int64_t(130)}) {
        for (const QuantType type : {QuantType::Q8_0, QuantType::F16, QuantType::F32}) {
            // Non-multiple-of-tile n_out (70) and non-multiple-of-32 n_in (48 for F16/F32, 64 for Q8_0).
            const int64_t n_in = type == QuantType::Q8_0 ? 64 : 48;
            run_ws_case(type, n_in, 70, 3, n_tokens, 16, true, seed += 10);
            run_ws_case(type, n_in, 13, 2, n_tokens, 0, false, seed += 10);
        }
    }
    // Realistic MLA geometries on TC prefill path (Q8_0 and F16, non-multiple token count 65).
    run_ws_case(QuantType::Q8_0, 192, 512, 4, 65, 64, false, seed += 10);
    run_ws_case(QuantType::Q8_0, 512, 256, 4, 65, 0, true, seed += 10);
    run_ws_case(QuantType::F16, 192, 512, 4, 130, 64, false, seed += 10);
    run_ws_case(QuantType::BF16, 64, 70, 3, 65, 16, true, seed += 10);
    run_ws_case(QuantType::IQ4_NL, 64, 70, 2, 16, 8, true, seed += 10);
}

TEST_CASE("mla_append_kv writes paged F16/Q8_0 rows, side raw rows and tier mirrors") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 8;
    constexpr int64_t n_pages = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t block_tokens = 4;
    const std::vector<int32_t> cells{0, 5, 9, 3, 14, -1};
    const std::vector<int32_t> seq_ids{0, 0, 0, 1, 1, 0};
    const std::vector<int32_t> page_table{2, 0, 3, 1}; // [seq][lp], stride 2
    const int64_t pt_stride = 2;
    const int64_t n_tokens = int64_t(cells.size());

    const auto kv_cmpr = random_floats(size_t(n_tokens * 512), 501);
    const auto k_pe = random_floats(size_t(n_tokens * 64), 502);
    const auto iv = random_floats(size_t(n_tokens * idx_dim), 503);
    const auto ig = random_floats(size_t(n_tokens * idx_dim), 504);
    auto d_cells = upload(cells, stream);
    auto d_seq = upload(seq_ids, stream);
    auto d_pt = upload(page_table, stream);
    auto d_kv = upload(kv_cmpr, stream);
    auto d_pe = upload(k_pe, stream);
    auto d_iv = upload(iv, stream);
    auto d_ig = upload(ig, stream);

    std::vector<int32_t> b2s(static_cast<size_t>(n_pages * (page_tokens / block_tokens)), -1);
    b2s[4] = 1; // pp 2, block 0 (t0)
    b2s[0] = 0; // pp 0, block 0 (t2)
    b2s[6] = 2; // pp 3, block 1 (t3)
    b2s[3] = 3; // pp 1, block 1 (t4)
    // t1 (pp2, block1) is b2s[5] = -1 -> skipped.
    auto d_b2s = upload(b2s, stream);

    for (const KvType kv_type : {KvType::F16, KvType::Q8_0}) {
        CAPTURE(int(kv_type));
        const int64_t row_bytes = int64_t(kv_row_bytes(kv_type, 576));
        const int64_t k_page_stride = page_tokens * row_bytes + 64;
        const size_t k_total = size_t(n_pages * k_page_stride);
        auto d_kcache = must(gpu::DeviceBuffer::create(0, k_total));
        gpu::memset_async(d_kcache.data(), 0xA5, k_total, stream);

        const int64_t raw_stride = page_tokens * 2 * idx_dim + 32; // F16 elements
        const size_t raw_total = size_t(n_pages * raw_stride) * sizeof(uint16_t);
        auto d_raw = must(gpu::DeviceBuffer::create(0, raw_total));
        gpu::memset_async(d_raw.data(), 0x5A, raw_total, stream);
        auto d_raw_zero = upload(std::vector<uint16_t>(size_t(n_pages * raw_stride), 0), stream);

        const int64_t n_slots = 4;
        const size_t tier_total = size_t(n_slots * block_tokens * row_bytes);
        auto d_tier = must(gpu::DeviceBuffer::create(0, tier_total));
        gpu::memset_async(d_tier.data(), 0x3C, tier_total, stream);

        // First without iv/ig: the KV/tier writes happen but the side raw cache is untouched.
        kernels::mla_append_kv(as<float>(d_kv.data()), as<float>(d_pe.data()), nullptr, nullptr,
                               as<int32_t>(d_cells.data()), as<int32_t>(d_seq.data()), as<int32_t>(d_pt.data()),
                               pt_stride, d_kcache.data(), k_page_stride, as<uint16_t>(d_raw_zero.data()), 0, n_tokens,
                               page_tokens, idx_dim, kv_type, stream.get(), as<int32_t>(d_b2s.data()), d_tier.data(),
                               block_tokens);
        {
            const auto raw_zero = download<uint16_t>(d_raw_zero, size_t(n_pages * raw_stride), stream);
            for (uint16_t v : raw_zero)
                CHECK(v == 0);
        }

        // Then with side rows.
        kernels::mla_append_kv(as<float>(d_kv.data()), as<float>(d_pe.data()), as<float>(d_iv.data()),
                               as<float>(d_ig.data()), as<int32_t>(d_cells.data()), as<int32_t>(d_seq.data()),
                               as<int32_t>(d_pt.data()), pt_stride, d_kcache.data(), k_page_stride,
                               as<uint16_t>(d_raw.data()), raw_stride, n_tokens, page_tokens, idx_dim, kv_type,
                               stream.get(), as<int32_t>(d_b2s.data()), d_tier.data(), block_tokens);

        std::vector<uint8_t> expected_k(k_total, 0xA5);
        std::vector<uint8_t> expected_tier(tier_total, 0x3C);
        std::vector<uint16_t> expected_raw(size_t(n_pages * raw_stride), 0x5A5A);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            const int32_t cell = cells[size_t(tok)];
            if (cell < 0)
                continue;
            const int32_t seq = seq_ids[size_t(tok)];
            const int64_t lp = int64_t(cell) / page_tokens;
            const int64_t off = int64_t(cell) % page_tokens;
            const int64_t pp = page_table[size_t(seq * pt_stride + lp)];
            encode_k_row_ref(kv_cmpr, k_pe, tok, kv_type,
                             expected_k.data() + size_t(pp * k_page_stride + off * row_bytes));
            const int64_t b = pp * (page_tokens / block_tokens) + off / block_tokens;
            const int32_t slot = b2s[size_t(b)];
            if (slot >= 0) {
                const int64_t tok_in_block = off % block_tokens;
                encode_k_row_ref(kv_cmpr, k_pe, tok, kv_type,
                                 expected_tier.data() +
                                     size_t((int64_t(slot) * block_tokens + tok_in_block) * row_bytes));
            }
            const size_t raw_base = size_t(pp * raw_stride + off * 2 * idx_dim);
            for (int64_t d = 0; d < idx_dim; ++d) {
                expected_raw[raw_base + size_t(d)] = f16_bits(iv[size_t(tok * idx_dim + d)]);
                expected_raw[raw_base + size_t(idx_dim + d)] = f16_bits(ig[size_t(tok * idx_dim + d)]);
            }
        }
        const auto got_k = download<uint8_t>(d_kcache, k_total, stream);
        const auto got_tier = download<uint8_t>(d_tier, tier_total, stream);
        const auto got_raw = download<uint16_t>(d_raw, size_t(n_pages * raw_stride), stream);
        CHECK(got_k == expected_k);
        CHECK(got_tier == expected_tier);
        CHECK(got_raw == expected_raw);

        // V aliases K: the first 512 dims (and the first 16 Q8_0 scale groups at offset 576) must equal the encoding
        // of kv_cmpr alone, so a V read from the K prefix sees the value latent.
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            const int32_t cell = cells[size_t(tok)];
            if (cell < 0)
                continue;
            const int32_t seq = seq_ids[size_t(tok)];
            const int64_t lp = int64_t(cell) / page_tokens;
            const int64_t off = int64_t(cell) % page_tokens;
            const int64_t pp = page_table[size_t(seq * pt_stride + lp)];
            const uint8_t* row = got_k.data() + size_t(pp * k_page_stride + off * row_bytes);
            std::vector<float> one_cmpr(512);
            for (int d = 0; d < 512; ++d)
                one_cmpr[size_t(d)] = kv_cmpr[size_t(tok * 512 + d)];
            std::vector<uint8_t> prefix_row(size_t(row_bytes), 0);
            encode_k_row_ref(one_cmpr, k_pe, 0, kv_type, prefix_row.data());
            if (kv_type == KvType::F16) {
                CHECK(std::memcmp(row, prefix_row.data(), 512 * 2) == 0);
            } else {
                CHECK(std::memcmp(row, prefix_row.data(), 512) == 0);
                CHECK(std::memcmp(row + 576, prefix_row.data() + 576, 16 * 2) == 0);
            }
        }
    }
}

TEST_CASE("mla_append_kv writes host slabs at k_off_bytes and leaves V regions untouched") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 4;
    constexpr int64_t slab_pages = 2;
    const std::vector<int32_t> cells{1, 5, 8, 15};
    const std::vector<int32_t> page_table{2, 0, 3, 1};
    const int64_t pt_stride = 4;
    const int64_t n_tokens = int64_t(cells.size());
    const auto kv_cmpr = random_floats(size_t(n_tokens * 512), 601);
    const auto k_pe = random_floats(size_t(n_tokens * 64), 602);
    auto d_cells = upload(cells, stream);
    auto d_pt = upload(page_table, stream);
    auto d_kv = upload(kv_cmpr, stream);
    auto d_pe = upload(k_pe, stream);

    for (const KvType kv_type : {KvType::F16, KvType::Q8_0}) {
        CAPTURE(int(kv_type));
        const int64_t row_bytes = int64_t(kv_row_bytes(kv_type, 576));
        const int64_t k_off = 32;
        const int64_t v_off = k_off + page_tokens * row_bytes + 32;
        const int64_t page_stride = v_off + page_tokens * row_bytes + 64;
        const size_t slab_bytes = size_t(slab_pages * page_stride);
        auto slab0 = must(gpu::DeviceBuffer::create(0, slab_bytes));
        auto slab1 = must(gpu::DeviceBuffer::create(0, slab_bytes));
        gpu::memset_async(slab0.data(), 0x66, slab_bytes, stream);
        gpu::memset_async(slab1.data(), 0x77, slab_bytes, stream);
        std::vector<void*> ptrs{slab0.data(), slab1.data()};
        auto d_ptrs = upload(ptrs, stream);
        const kernels::KvHostSlabs host_kv{.slab_ptrs = reinterpret_cast<void* const*>(d_ptrs.data()),
                                           .page_stride_bytes = page_stride,
                                           .k_off_bytes = k_off,
                                           .v_off_bytes = v_off,
                                           .slab_shift = 1,
                                           .slab_mask = 1,
                                           .v_aliases_k = true};
        kernels::mla_append_kv(as<float>(d_kv.data()), as<float>(d_pe.data()), nullptr, nullptr,
                               as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), pt_stride, nullptr, 0,
                               nullptr, 0, n_tokens, page_tokens, 0, kv_type, stream.get(), nullptr, nullptr, 0,
                               host_kv);

        std::vector<uint8_t> exp0(slab_bytes, 0x66), exp1(slab_bytes, 0x77);
        // page_table lookup for seq 0 (seq_ids null -> seq 0): each cell's lp selects page_table[lp].
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            const int64_t cell = cells[size_t(tok)];
            const int64_t lp = cell / page_tokens;
            const int64_t off = cell % page_tokens;
            const int64_t pp = page_table[size_t(lp)];
            std::vector<uint8_t>& slab_vec = (pp >> 1) == 0 ? exp0 : exp1;
            uint8_t* dst = slab_vec.data() + size_t((pp & 1) * page_stride + k_off + off * row_bytes);
            encode_k_row_ref(kv_cmpr, k_pe, tok, kv_type, dst);
        }
        CHECK(download<uint8_t>(slab0, slab_bytes, stream) == exp0);
        CHECK(download<uint8_t>(slab1, slab_bytes, stream) == exp1);
    }
}

TEST_CASE("mla_pool_keys pools gated values with APE, norm, and partial interleaved M-RoPE on completed blocks") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 8;
    constexpr int64_t kpool = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t rope_dims = 64;
    constexpr int64_t n_pages = 4;
    const int sections[4] = {12, 10, 10, 0};
    const float freq_base = 10000.0f;
    const float eps = 1e-6f;
    const std::vector<int32_t> cells{3, 5, 7, 10, 11, 3, 7, -1};
    const std::vector<int32_t> seq_ids{0, 0, 0, 0, 0, 1, 1, 1};
    const std::vector<int32_t> page_table{2, 0, 3, 1}; // seq0 pages {2,0}, seq1 pages {3,1}; stride 2
    const int64_t pt_stride = 2;
    const int64_t n_tokens = int64_t(cells.size());

    const int64_t raw_stride = page_tokens * 2 * idx_dim + 24;
    const int64_t pool_stride = (page_tokens / kpool) * idx_dim + 12;
    const auto raw_floats = random_floats(size_t(n_pages * raw_stride), 701);
    const auto raw = to_f16(raw_floats);
    const auto gamma = random_floats(size_t(idx_dim), 702);
    const auto ape = random_floats(size_t(kpool * idx_dim), 703);
    std::vector<int32_t> pool_pos(size_t(4 * n_tokens));
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int32_t tv = int32_t(31 + 7 * tok);
        pool_pos[size_t(tok)] = tv;
        pool_pos[size_t(n_tokens + tok)] = int32_t(17 + 5 * tok);
        pool_pos[size_t(2 * n_tokens + tok)] = int32_t(203 + 3 * tok);
        pool_pos[size_t(3 * n_tokens + tok)] = tv;
    }

    auto d_raw = upload(raw, stream);
    auto d_gamma = upload(gamma, stream);
    auto d_ape = upload(ape, stream);
    auto d_cells = upload(cells, stream);
    auto d_seq = upload(seq_ids, stream);
    auto d_pt = upload(page_table, stream);
    auto d_pos = upload(pool_pos, stream);

    for (int use_gamma = 0; use_gamma < 2; ++use_gamma) {
        CAPTURE(use_gamma);
        const size_t pool_total = size_t(n_pages * pool_stride);
        auto d_pool = must(gpu::DeviceBuffer::create(0, pool_total * sizeof(uint16_t)));
        gpu::memset_async(d_pool.data(), 0x4D, pool_total * sizeof(uint16_t), stream);
        kernels::mla_pool_keys(as<uint16_t>(d_raw.data()), raw_stride, use_gamma ? as<float>(d_gamma.data()) : nullptr,
                               eps, rope_dims, freq_base, as<int32_t>(d_cells.data()), as<int32_t>(d_pos.data()),
                               n_tokens, sections, as<int32_t>(d_seq.data()), as<int32_t>(d_pt.data()), pt_stride,
                               as<uint16_t>(d_pool.data()), pool_stride, n_tokens, page_tokens, idx_dim, kpool,
                               as<float>(d_ape.data()), stream.get());
        const auto got = download<uint16_t>(d_pool, pool_total, stream);

        std::vector<std::vector<float>> ref_rows;
        pool_keys_ref(raw, raw_stride, use_gamma ? &gamma : nullptr, eps, rope_dims, freq_base, cells, pool_pos,
                      n_tokens, sections, seq_ids, page_table, pt_stride, n_tokens, page_tokens, idx_dim, kpool, ape,
                      ref_rows);

        std::vector<uint8_t> written(size_t(n_pages * pool_stride), 0);
        const int64_t blocks_per_page = page_tokens / kpool;
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            if (ref_rows[size_t(tok)].empty())
                continue;
            const int32_t cell = cells[size_t(tok)];
            const int64_t block_id = int64_t(cell) / kpool;
            const int64_t lp = block_id / blocks_per_page;
            const int64_t bp = block_id % blocks_per_page;
            const int64_t pp = page_table[size_t(seq_ids[size_t(tok)] * pt_stride + lp)];
            for (int64_t d = 0; d < idx_dim; ++d) {
                const size_t i = size_t(pp * pool_stride + bp * idx_dim + d);
                written[i] = 1;
                CHECK(std::isfinite(from_f16(got[i])));
            }
        }
        // Only completing tokens write; untouched pool rows and padding keep the sentinel.
        for (size_t i = 0; i < got.size(); ++i)
            if (!written[i])
                CHECK(got[i] == 0x4D4D);

        // Also compare decoded F16 values against the unrounded fp64 reference with explicit tolerances.
        std::vector<float> got_decoded;
        std::vector<float> ref_flat;
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            if (ref_rows[size_t(tok)].empty())
                continue;
            const int32_t cell = cells[size_t(tok)];
            const int64_t block_id = int64_t(cell) / kpool;
            const int64_t lp = block_id / blocks_per_page;
            const int64_t bp = block_id % blocks_per_page;
            const int64_t pp = page_table[size_t(seq_ids[size_t(tok)] * pt_stride + lp)];
            for (int64_t d = 0; d < idx_dim; ++d) {
                got_decoded.push_back(from_f16(got[size_t(pp * pool_stride + bp * idx_dim + d)]));
                ref_flat.push_back(ref_rows[size_t(tok)][size_t(d)]);
            }
        }
        const ErrorMetrics m = compare_f32(got_decoded, ref_flat);
        CHECK(m.rel_rms <= 1e-3);
        CHECK(m.max_abs <= 5e-3);
    }
}

TEST_CASE("mla_pool_keys applies the staged 4-tuple only to its section pairs in NeoX layout") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 4;
    constexpr int64_t kpool = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t rope_dims = 64;
    const int sections[4] = {12, 10, 10, 0};
    const int64_t raw_stride = page_tokens * 2 * idx_dim;
    const int64_t pool_stride = idx_dim;
    const auto raw = to_f16(random_floats(size_t(raw_stride), 801));
    const auto ape = random_floats(size_t(kpool * idx_dim), 802);
    const std::vector<int32_t> cells{3};
    const std::vector<int32_t> page_table{0};
    auto d_raw = upload(raw, stream);
    auto d_ape = upload(ape, stream);
    auto d_cells = upload(cells, stream);
    auto d_pt = upload(page_table, stream);

    auto run = [&](const std::vector<int32_t>& pos4) {
        auto d_pos = upload(pos4, stream);
        auto d_pool = must(gpu::DeviceBuffer::create(0, size_t(pool_stride) * sizeof(uint16_t)));
        kernels::mla_pool_keys(as<uint16_t>(d_raw.data()), raw_stride, nullptr, 1e-6f, rope_dims, 10000.0f,
                               as<int32_t>(d_cells.data()), as<int32_t>(d_pos.data()), 1, sections, nullptr,
                               as<int32_t>(d_pt.data()), 1, as<uint16_t>(d_pool.data()), pool_stride, 1, page_tokens,
                               idx_dim, kpool, as<float>(d_ape.data()), stream.get());
        return download<uint16_t>(d_pool, size_t(pool_stride), stream);
    };

    const auto make_pos = [&](int32_t t, int32_t y, int32_t x) { return std::vector<int32_t>{t, y, x, t}; };
    const auto base = run(make_pos(7, 11, 13));
    const auto moved_t = run(make_pos(23, 11, 13));
    const auto moved_y = run(make_pos(7, 29, 13));
    const auto moved_x = run(make_pos(7, 11, 31));

    const int64_t offset = idx_dim - rope_dims;
    // Front dims stay untouched by the position tuple.
    for (int64_t d = 0; d < offset; ++d) {
        CHECK(base[size_t(d)] == moved_t[size_t(d)]);
        CHECK(base[size_t(d)] == moved_y[size_t(d)]);
        CHECK(base[size_t(d)] == moved_x[size_t(d)]);
    }
    for (int p = 0; p < rope_dims / 2; ++p) {
        const bool changed_t = base[size_t(offset + p)] != moved_t[size_t(offset + p)] ||
                               base[size_t(offset + p + rope_dims / 2)] != moved_t[size_t(offset + p + rope_dims / 2)];
        const bool changed_y = base[size_t(offset + p)] != moved_y[size_t(offset + p)] ||
                               base[size_t(offset + p + rope_dims / 2)] != moved_y[size_t(offset + p + rope_dims / 2)];
        const bool changed_x = base[size_t(offset + p)] != moved_x[size_t(offset + p)] ||
                               base[size_t(offset + p + rope_dims / 2)] != moved_x[size_t(offset + p + rope_dims / 2)];
        const int sec = host_mrope_section_of_pair(p, sections);
        if (sec == 0) {
            CHECK(changed_t);
            CHECK_FALSE(changed_y);
            CHECK_FALSE(changed_x);
        } else if (sec == 1) {
            CHECK_FALSE(changed_t);
            CHECK(changed_y);
            CHECK_FALSE(changed_x);
        } else if (sec == 2) {
            CHECK_FALSE(changed_t);
            CHECK_FALSE(changed_y);
            CHECK(changed_x);
        } else {
            // Pair 31 falls in section 3; the staged 4-tuple supplies t there too.
            CHECK(changed_t);
            CHECK_FALSE(changed_y);
            CHECK_FALSE(changed_x);
        }
    }
}

TEST_CASE("mla_pool_keys rotates at the block's first cell when pool_pos is null") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 8;
    constexpr int64_t kpool = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t rope_dims = 64;
    constexpr int64_t n_pages = 2;
    const int sections[4] = {12, 10, 10, 0};
    const int64_t raw_stride = page_tokens * 2 * idx_dim;
    const int64_t pool_stride = (page_tokens / kpool) * idx_dim;
    const auto raw = to_f16(random_floats(size_t(n_pages * raw_stride), 851));
    const auto ape = random_floats(size_t(kpool * idx_dim), 852);
    const std::vector<int32_t> cells{3, 7, 11};
    const std::vector<int32_t> page_table{1, 0};
    const int64_t n_tokens = int64_t(cells.size());

    auto d_raw = upload(raw, stream);
    auto d_ape = upload(ape, stream);
    auto d_cells = upload(cells, stream);
    auto d_pt = upload(page_table, stream);

    // The documented text fallback uses block_id * kpool for all four sections.
    std::vector<int32_t> staged(size_t(4 * n_tokens));
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int32_t first = int32_t((cells[size_t(tok)] / kpool) * kpool);
        for (int sec = 0; sec < 4; ++sec)
            staged[size_t(sec * n_tokens + tok)] = first;
    }
    auto d_staged = upload(staged, stream);

    auto run = [&](const int32_t* pos, int64_t stride) {
        auto d_pool = must(gpu::DeviceBuffer::create(0, size_t(n_pages * pool_stride) * sizeof(uint16_t)));
        gpu::memset_async(d_pool.data(), 0x4D, size_t(n_pages * pool_stride) * sizeof(uint16_t), stream);
        kernels::mla_pool_keys(as<uint16_t>(d_raw.data()), raw_stride, nullptr, 1e-6f, rope_dims, 10000.0f,
                               as<int32_t>(d_cells.data()), pos, stride, sections, nullptr, as<int32_t>(d_pt.data()), 1,
                               as<uint16_t>(d_pool.data()), pool_stride, n_tokens, page_tokens, idx_dim, kpool,
                               as<float>(d_ape.data()), stream.get());
        return download<uint16_t>(d_pool, size_t(n_pages * pool_stride), stream);
    };

    const auto fallback = run(nullptr, 0);
    const auto explicit_pos = run(as<int32_t>(d_staged.data()), n_tokens);
    CHECK(fallback == explicit_pos);

    std::vector<std::vector<float>> ref_rows;
    pool_keys_ref(raw, raw_stride, nullptr, 1e-6f, rope_dims, 10000.0f, cells, staged, n_tokens, sections,
                  std::vector<int32_t>(n_tokens, 0), page_table, 1, n_tokens, page_tokens, idx_dim, kpool, ape,
                  ref_rows);
    const int64_t blocks_per_page = page_tokens / kpool;
    std::vector<float> got_decoded;
    std::vector<float> ref_flat;
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int64_t block_id = int64_t(cells[size_t(tok)]) / kpool;
        const int64_t lp = block_id / blocks_per_page;
        const int64_t bp = block_id % blocks_per_page;
        const int64_t pp = page_table[size_t(lp)];
        for (int64_t d = 0; d < idx_dim; ++d) {
            got_decoded.push_back(from_f16(fallback[size_t(pp * pool_stride + bp * idx_dim + d)]));
            ref_flat.push_back(ref_rows[size_t(tok)][size_t(d)]);
        }
    }
    const ErrorMetrics m = compare_f32(got_decoded, ref_flat);
    CHECK(m.rel_rms <= 1e-3);
    CHECK(m.max_abs <= 5e-3);
}

TEST_CASE("MLA core ops capture and replay in a CUDA graph") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // Small but padded geometry covering each kernel.
    constexpr int64_t page_tokens = 4;
    constexpr int64_t kpool = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t rope_dims = 64;
    const int sections[4] = {12, 10, 10, 0};
    constexpr int64_t n_pages = 2;
    constexpr int64_t n_tokens = 2;
    const int64_t T = n_tokens;

    // Rope buffers.
    auto x_host = random_floats(size_t(T * 2 * 128), 901);
    std::vector<int32_t> pos(size_t(4 * T));
    for (int64_t t = 0; t < T; ++t) {
        pos[size_t(t)] = int32_t(10 + t);
        pos[size_t(T + t)] = int32_t(20 + t);
        pos[size_t(2 * T + t)] = int32_t(30 + t);
        pos[size_t(3 * T + t)] = int32_t(10 + t);
    }
    auto d_x = upload(x_host, stream);
    auto d_pos = upload(pos, stream);
    auto d_rope_out = must(gpu::DeviceBuffer::create(0, x_host.size() * sizeof(float)));

    // Projection buffers (F32 small).
    constexpr int64_t H = 2, n_in = 16, n_out = 8, rope = 4;
    TestBank wk = make_bank(QuantType::F32, n_in, n_out, H, 902);
    TestBank wv = make_bank(QuantType::F32, n_in, n_out, H, 903);
    auto d_wk = upload(wk.data, stream);
    auto d_wv = upload(wv.data, stream);
    const kernels::BankView wk_b = bank_view(wk, d_wk);
    const kernels::BankView wv_b = bank_view(wv, d_wv);
    auto q_nope = random_floats(size_t(T * H * n_in), 904);
    auto q_pe = random_floats(size_t(T * H * rope), 905);
    auto latent = random_floats(size_t(T * H * n_in), 906);
    auto gate = random_floats(size_t(T * H * n_out), 907);
    auto d_qn = upload(q_nope, stream);
    auto d_qp = upload(q_pe, stream);
    auto d_lat = upload(latent, stream);
    auto d_gate = upload(gate, stream);
    auto d_qout = must(gpu::DeviceBuffer::create(0, size_t(T * H * (n_out + rope)) * sizeof(float)));
    auto d_vout = must(gpu::DeviceBuffer::create(0, size_t(T * H * n_out) * sizeof(float)));

    // Append/pool buffers.
    const auto kv_cmpr = random_floats(size_t(T * 512), 908);
    const auto k_pe = random_floats(size_t(T * 64), 909);
    const auto iv = random_floats(size_t(T * idx_dim), 910);
    const auto ig = random_floats(size_t(T * idx_dim), 911);
    const auto ape = random_floats(size_t(kpool * idx_dim), 912);
    auto d_kv = upload(kv_cmpr, stream);
    auto d_kpe = upload(k_pe, stream);
    auto d_iv = upload(iv, stream);
    auto d_ig = upload(ig, stream);
    auto d_ape = upload(ape, stream);
    std::vector<int32_t> cells{0, 3};
    std::vector<int32_t> page_table{1, 0};
    auto d_cells = upload(cells, stream);
    auto d_pt = upload(page_table, stream);
    std::vector<int32_t> ppool(size_t(4 * T));
    for (int64_t t = 0; t < T; ++t) {
        ppool[size_t(t)] = int32_t(5 + t);
        ppool[size_t(T + t)] = int32_t(7 + t);
        ppool[size_t(2 * T + t)] = int32_t(9 + t);
        ppool[size_t(3 * T + t)] = int32_t(5 + t);
    }
    auto d_ppool = upload(ppool, stream);
    const int64_t row_bytes = int64_t(kv_row_bytes(KvType::F16, 576));
    const int64_t k_page_stride = page_tokens * row_bytes;
    const int64_t raw_stride = page_tokens * 2 * idx_dim;
    const int64_t pool_stride = idx_dim;
    auto d_kcache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride)));
    auto d_raw = must(gpu::DeviceBuffer::create(0, size_t(n_pages * raw_stride) * sizeof(uint16_t)));
    auto d_pool = must(gpu::DeviceBuffer::create(0, size_t(n_pages * pool_stride) * sizeof(uint16_t)));

    auto run_all = [&] {
        kernels::mla_rope_interleaved_mrope(as<float>(d_x.data()), as<int32_t>(d_pos.data()),
                                            as<float>(d_rope_out.data()), T, 2, 128, rope_dims, 64, sections, 10000.0f,
                                            stream.get());
        kernels::mla_absorb_q(wk_b, as<float>(d_qn.data()), as<float>(d_qp.data()), as<float>(d_qout.data()), T, rope,
                              stream.get());
        kernels::mla_expand_v(wv_b, as<float>(d_lat.data()), as<float>(d_gate.data()), as<float>(d_vout.data()), T,
                              stream.get());
        kernels::mla_append_kv(as<float>(d_kv.data()), as<float>(d_kpe.data()), as<float>(d_iv.data()),
                               as<float>(d_ig.data()), as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()),
                               1, d_kcache.data(), k_page_stride, as<uint16_t>(d_raw.data()), raw_stride, T,
                               page_tokens, idx_dim, KvType::F16, stream.get());
        kernels::mla_pool_keys(as<uint16_t>(d_raw.data()), raw_stride, nullptr, 1e-6f, rope_dims, 10000.0f,
                               as<int32_t>(d_cells.data()), as<int32_t>(d_ppool.data()), T, sections, nullptr,
                               as<int32_t>(d_pt.data()), 1, as<uint16_t>(d_pool.data()), pool_stride, T, page_tokens,
                               idx_dim, kpool, as<float>(d_ape.data()), stream.get());
    };

    run_all();
    stream.sync();
    const auto eager_rope = download<float>(d_rope_out, x_host.size(), stream);
    const auto eager_q = download<float>(d_qout, size_t(T * H * (n_out + rope)), stream);
    const auto eager_v = download<float>(d_vout, size_t(T * H * n_out), stream);
    const auto eager_k = download<uint8_t>(d_kcache, size_t(n_pages * k_page_stride), stream);
    const auto eager_raw = download<uint16_t>(d_raw, size_t(n_pages * raw_stride), stream);
    const auto eager_pool = download<uint16_t>(d_pool, size_t(n_pages * pool_stride), stream);

    // Poison outputs, capture, replay, compare.
    gpu::memset_async(d_rope_out.data(), 0, x_host.size() * sizeof(float), stream);
    gpu::memset_async(d_qout.data(), 0, size_t(T * H * (n_out + rope)) * sizeof(float), stream);
    gpu::memset_async(d_vout.data(), 0, size_t(T * H * n_out) * sizeof(float), stream);
    gpu::memset_async(d_kcache.data(), 0, size_t(n_pages * k_page_stride), stream);
    gpu::memset_async(d_raw.data(), 0, size_t(n_pages * raw_stride) * sizeof(uint16_t), stream);
    gpu::memset_async(d_pool.data(), 0, size_t(n_pages * pool_stride) * sizeof(uint16_t), stream);
    stream.sync();

    gpu::Graph::begin_capture(stream);
    run_all();
    gpu::Graph g = must(gpu::Graph::end_capture(stream));
    g.launch(stream, 1);
    stream.sync();

    CHECK(download<float>(d_rope_out, x_host.size(), stream) == eager_rope);
    CHECK(download<float>(d_qout, size_t(T * H * (n_out + rope)), stream) == eager_q);
    CHECK(download<float>(d_vout, size_t(T * H * n_out), stream) == eager_v);
    CHECK(download<uint8_t>(d_kcache, size_t(n_pages * k_page_stride), stream) == eager_k);
    CHECK(download<uint16_t>(d_raw, size_t(n_pages * raw_stride), stream) == eager_raw);
    CHECK(download<uint16_t>(d_pool, size_t(n_pages * pool_stride), stream) == eager_pool);
}

TEST_CASE("mla_absorb_q and mla_expand_v apply out_scale on decode and prefill TC paths") {
    gpu::set_device(0);
    must(kernels::mla_init());
    gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t H = 2, n_in = 64, n_out = 64, rope = 16;
    constexpr float kScale = 0.0625f;
    const auto wk = make_bank(QuantType::Q8_0, n_in, n_out, H, 950);
    const auto wv = make_bank(QuantType::Q8_0, n_in, n_out, H, 951);
    auto d_wk = upload(wk.data, stream);
    auto d_wv = upload(wv.data, stream);
    const kernels::BankView wk_b = bank_view(wk, d_wk);
    const kernels::BankView wv_b = bank_view(wv, d_wv);
    const size_t ws_bytes = kernels::mla_project_workspace_bytes(H, n_in, n_out);
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

    for (const int64_t T : {int64_t(2), int64_t(20)}) { // decode + Ampere+ TC prefill
        const auto q_nope = random_floats(size_t(T * H * n_in), uint64_t(960 + T));
        const auto q_pe = random_floats(size_t(T * H * rope), uint64_t(970 + T));
        const auto latent = random_floats(size_t(T * H * n_in), uint64_t(980 + T));
        const auto gate = random_floats(size_t(T * H * n_out), uint64_t(990 + T));
        auto d_qn = upload(q_nope, stream);
        auto d_qp = upload(q_pe, stream);
        auto d_lat = upload(latent, stream);
        auto d_gate = upload(gate, stream);
        auto d_q1 = must(gpu::DeviceBuffer::create(0, size_t(T * H * (n_out + rope)) * sizeof(float)));
        auto d_qs = must(gpu::DeviceBuffer::create(0, size_t(T * H * (n_out + rope)) * sizeof(float)));
        auto d_v1 = must(gpu::DeviceBuffer::create(0, size_t(T * H * n_out) * sizeof(float)));
        auto d_vs = must(gpu::DeviceBuffer::create(0, size_t(T * H * n_out) * sizeof(float)));

        kernels::mla_absorb_q(wk_b, as<float>(d_qn.data()), as<float>(d_qp.data()), as<float>(d_q1.data()), T, rope,
                              stream.get(), d_ws.data(), ws_bytes, 1.0f);
        kernels::mla_absorb_q(wk_b, as<float>(d_qn.data()), as<float>(d_qp.data()), as<float>(d_qs.data()), T, rope,
                              stream.get(), d_ws.data(), ws_bytes, kScale);
        kernels::mla_expand_v(wv_b, as<float>(d_lat.data()), as<float>(d_gate.data()), as<float>(d_v1.data()), T,
                              stream.get(), d_ws.data(), ws_bytes, 1.0f);
        kernels::mla_expand_v(wv_b, as<float>(d_lat.data()), as<float>(d_gate.data()), as<float>(d_vs.data()), T,
                              stream.get(), d_ws.data(), ws_bytes, kScale);

        const auto q1 = download<float>(d_q1, size_t(T * H * (n_out + rope)), stream);
        const auto qs = download<float>(d_qs, size_t(T * H * (n_out + rope)), stream);
        for (int64_t r = 0; r < T * H; ++r) {
            for (int64_t d = 0; d < n_out; ++d)
                CHECK(qs[size_t(r * (n_out + rope) + d)] == q1[size_t(r * (n_out + rope) + d)] * kScale);
            for (int64_t d = 0; d < rope; ++d)
                CHECK(qs[size_t(r * (n_out + rope) + n_out + d)] == q1[size_t(r * (n_out + rope) + n_out + d)]);
        }

        const auto v1 = download<float>(d_v1, size_t(T * H * n_out), stream);
        const auto vs = download<float>(d_vs, size_t(T * H * n_out), stream);
        for (size_t i = 0; i < v1.size(); ++i)
            CHECK(vs[i] == doctest::Approx(v1[i] * kScale).epsilon(1e-6));
    }
}
