#include "base/cpu.h"
#include "gguf/quant.h"
#include "kernels/cpu_quant.h"
#include "kernels/kernels.h"
#include "kernels/quant/quant_types.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <random>
#include <vector>

using namespace am;

namespace {

constexpr QuantType kCpuTypes[] = {
#define AM_TYPE_(name) QuantType::name,
    AM_CPU_QUANT_TYPES(AM_TYPE_)
#undef AM_TYPE_
};

// Encodes a finite float into IEEE 754 binary16 (round-to-nearest-even) for synthetic test blocks.
uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0)
        return uint16_t(sign);
    if (exp >= 31)
        return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

void store_u16(uint8_t* p, uint16_t v) {
    std::memcpy(p, &v, sizeof(v));
}

// Deterministic synthetic blocks with valid finite fp16 scales and random quantized payloads.
std::vector<uint8_t> make_synthetic_weights(QuantType type, int64_t n_rows, int64_t n_in, uint64_t seed) {
    const QuantInfo* qi = quant_info(type);
    REQUIRE(qi != nullptr);
    const uint64_t rb = row_bytes(*qi, n_in);
    std::vector<uint8_t> buf(size_t(n_rows) * size_t(rb));
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.003f);
    std::uniform_real_distribution<float> value_dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    if (type == QuantType::BF16) {
        // Random bytes would mostly be NaN/Inf; store rounded finite fp32 values instead.
        for (size_t i = 0; i < buf.size() / 2; ++i) {
            uint32_t bits = 0;
            const float v = value_dist(rng);
            std::memcpy(&bits, &v, sizeof(bits));
            store_u16(buf.data() + 2 * i, uint16_t(bits >> 16));
        }
        return buf;
    }

    for (uint8_t& b : buf)
        b = uint8_t(byte_dist(rng));

    const int64_t nb = n_in / qi->block_elems;
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t* row = buf.data() + size_t(r) * size_t(rb);
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t* blk = row + size_t(b) * qi->block_bytes;
            if (type == QuantType::Q8_0 || type == QuantType::Q4_0 || type == QuantType::Q5_0 ||
                type == QuantType::Q1_0 || type == QuantType::Q2_0 || type == QuantType::IQ4_NL ||
                type == QuantType::IQ4_XS || type == QuantType::IQ3_XXS || type == QuantType::IQ3_S ||
                type == QuantType::IQ2_XXS || type == QuantType::IQ2_XS || type == QuantType::IQ2_S ||
                type == QuantType::IQ1_S) {
                store_u16(blk, f32_to_f16(scale_dist(rng)));
            } else if (type == QuantType::Q2_K) {
                store_u16(blk + 80, f32_to_f16(scale_dist(rng)));
                store_u16(blk + 82, f32_to_f16(scale_dist(rng)));
            } else if (type == QuantType::Q3_K) {
                store_u16(blk + 108, f32_to_f16(scale_dist(rng)));
            } else if (type == QuantType::Q4_K || type == QuantType::Q5_K || type == QuantType::Q4_1 ||
                       type == QuantType::Q5_1) {
                store_u16(blk, f32_to_f16(scale_dist(rng)));
                store_u16(blk + 2, f32_to_f16(scale_dist(rng)));
            } else if (type == QuantType::Q6_K) {
                store_u16(blk + 208, f32_to_f16(scale_dist(rng)));
            } else if (type == QuantType::IQ1_M) {
                const uint16_t d = f32_to_f16(scale_dist(rng));
                for (int s = 0; s < 4; ++s) {
                    uint16_t w = 0;
                    std::memcpy(&w, blk + 48 + 2 * s, sizeof(w));
                    w = uint16_t((w & 0x0FFFu) | (((d >> (4 * s)) & 0x0Fu) << 12));
                    store_u16(blk + 48 + 2 * s, w);
                }
            } else if (type == QuantType::MXFP4) {
                blk[0] = uint8_t(120 + int(rng() % 9));
            } else if (type == QuantType::NVFP4) {
                for (int s = 0; s < 4; ++s)
                    blk[s] = uint8_t(16 + int(rng() % 32));
            }
        }
    }
    return buf;
}

struct ErrorStats {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

ErrorStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::abs(double(got[i]) - double(ref[i]));
        max_abs = std::max(max_abs, d);
        diff_sq += d * d;
        ref_sq += double(ref[i]) * double(ref[i]);
    }
    return {.rel_rms = ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq), .max_abs = max_abs};
}

std::vector<CpuIsa> supported_isas() {
    std::vector<CpuIsa> out = {CpuIsa::Scalar};
    const CpuIsa host = kernels::cpu_quant_isa();
    if (host >= CpuIsa::Avx2)
        out.push_back(CpuIsa::Avx2);
    if (host >= CpuIsa::Avx512)
        out.push_back(CpuIsa::Avx512);
    if (host >= CpuIsa::Avx512Vnni)
        out.push_back(CpuIsa::Avx512Vnni);
    return out;
}

} // namespace

TEST_CASE("cpu_supports covers AM_CPU_QUANT_TYPES only") {
    for (QuantType t : kCpuTypes)
        CHECK(kernels::cpu_supports(t));
    CHECK_FALSE(kernels::cpu_supports(QuantType::F32));
    CHECK_FALSE(kernels::cpu_supports(QuantType::F16));
    CHECK_FALSE(kernels::cpu_supports(QuantType::Q8_K));
}

TEST_CASE("cpu_quant_gemm ISAs agree across types, shapes, token counts, and slices") {
    const std::vector<CpuIsa> isas = supported_isas();
    constexpr int64_t kNIns[] = {256, 512, 2048};
    constexpr int kTokens[] = {1, 2, 3, 4, 5, 8, 13};

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    for (QuantType type : kCpuTypes) {
        const QuantInfo* qi = quant_info(type);
        REQUIRE(qi != nullptr);

        for (int64_t n_in : kNIns) {
            constexpr int64_t n_rows = 23;
            const uint64_t rb = row_bytes(*qi, n_in);
            const auto weights = make_synthetic_weights(type, n_rows, n_in, uint64_t(type) * 1000 + uint64_t(n_in));

            // Allocate a pool of 20 input rows and pick non-contiguous pointers for x_ptrs.
            std::vector<float> x_pool(size_t(20 * n_in));
            for (float& v : x_pool)
                v = x_dist(rng);

            for (int nt : kTokens) {
                std::vector<const float*> x_ptrs(static_cast<size_t>(nt));
                for (int k = 0; k < nt; ++k)
                    x_ptrs[size_t(k)] = x_pool.data() + size_t((k * 3 + 1) % 20) * size_t(n_in);

                const int64_t row_begin = 3;
                const int64_t row_end = 19;
                const int64_t out_stride = (row_end - row_begin) + 7; // padded stride
                constexpr float kSentinel = -999.25f;

                std::vector<float> ref(size_t(nt * out_stride), kSentinel);
                kernels::cpu_quant_gemm_for_isa(CpuIsa::Scalar, type, weights.data(), rb, n_in, row_begin, row_end,
                                                x_ptrs.data(), nt, ref.data(), out_stride);

                for (CpuIsa isa : isas) {
                    if (isa == CpuIsa::Scalar)
                        continue;
                    std::vector<float> got(size_t(nt * out_stride), kSentinel);
                    kernels::cpu_quant_gemm_for_isa(isa, type, weights.data(), rb, n_in, row_begin, row_end,
                                                    x_ptrs.data(), nt, got.data(), out_stride);

                    // Sentinel padding must stay untouched.
                    for (int k = 0; k < nt; ++k) {
                        for (int64_t c = row_end - row_begin; c < out_stride; ++c) {
                            CHECK(got[size_t(k * out_stride + c)] == kSentinel);
                        }
                    }

                    const ErrorStats err = compare(got, ref);
                    CAPTURE(qi->name);
                    CAPTURE(n_in);
                    CAPTURE(nt);
                    CAPTURE(cpu_isa_name(isa));
                    CHECK(err.rel_rms <= 1e-6);
                    CHECK(err.max_abs <= 1e-4);
                }
            }
        }
    }
}

TEST_CASE("cpu_quant_gemm edge cases: empty ranges and zeros") {
    const QuantInfo* qi = quant_info(QuantType::Q4_K);
    const int64_t n_in = 256;
    const uint64_t rb = row_bytes(*qi, n_in);
    std::vector<uint8_t> zeros_w(size_t(4 * rb), 0);
    std::vector<float> x(size_t(n_in), 1.0f);
    const float* xp = x.data();
    std::vector<float> out(4, 123.0f);

    // n_tokens == 0 and row_begin == row_end are no-ops.
    kernels::cpu_quant_gemm(QuantType::Q4_K, zeros_w.data(), rb, n_in, 0, 4, &xp, 0, out.data(), 4);
    kernels::cpu_quant_gemm(QuantType::Q4_K, zeros_w.data(), rb, n_in, 2, 2, &xp, 1, out.data(), 4);
    for (float v : out)
        CHECK(v == 123.0f);

    // All-zero weights produce exact zeros on every ISA.
    for (CpuIsa isa : supported_isas()) {
        std::fill(out.begin(), out.end(), 123.0f);
        kernels::cpu_quant_gemm_for_isa(isa, QuantType::Q4_K, zeros_w.data(), rb, n_in, 0, 4, &xp, 1, out.data(), 4);
        for (float v : out)
            CHECK(v == 0.0f);
    }
}

TEST_CASE("cpu_quant_gemm AVX-512 vs VNNI benchmark" * doctest::skip(true)) {
    if (kernels::cpu_quant_isa() < CpuIsa::Avx512Vnni) {
        std::printf("Host CPU lacks AVX-512 VNNI; skipping benchmark.\n");
        return;
    }

    constexpr int64_t kNIn = 2048;
    constexpr int64_t kNOut = 512;
    constexpr int kMaxTokens = 4;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::vector<float> x_buf(size_t(kMaxTokens * kNIn));
    for (float& v : x_buf)
        v = x_dist(rng);
    const float* x_ptrs[kMaxTokens];
    for (int t = 0; t < kMaxTokens; ++t)
        x_ptrs[t] = x_buf.data() + size_t(t * kNIn);
    std::vector<float> out(size_t(kMaxTokens * kNOut), 0.0f);

    auto measure_us = [&](CpuIsa isa, QuantType type, const uint8_t* w, uint64_t rb, int nt) -> double {
        constexpr int kWarmup = 5;
        constexpr int kSamples = 7;
        for (int i = 0; i < kWarmup; ++i)
            kernels::cpu_quant_gemm_for_isa(isa, type, w, rb, kNIn, 0, kNOut, x_ptrs, nt, out.data(), kNOut);

        // Calibrate inner iteration count to ~15ms per sample.
        const auto t_cal0 = std::chrono::steady_clock::now();
        kernels::cpu_quant_gemm_for_isa(isa, type, w, rb, kNIn, 0, kNOut, x_ptrs, nt, out.data(), kNOut);
        const auto t_cal1 = std::chrono::steady_clock::now();
        const double single_us = std::chrono::duration<double, std::micro>(t_cal1 - t_cal0).count();
        const int iters = std::clamp(int(15000.0 / std::max(single_us, 1.0)), 5, 400);

        double samples[kSamples];
        for (int s = 0; s < kSamples; ++s) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i)
                kernels::cpu_quant_gemm_for_isa(isa, type, w, rb, kNIn, 0, kNOut, x_ptrs, nt, out.data(), kNOut);
            const auto t1 = std::chrono::steady_clock::now();
            samples[s] = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
        }
        std::sort(samples, samples + kSamples);
        CHECK(std::isfinite(out[0]));
        return samples[kSamples / 2];
    };

    std::printf("\nShape: n_in=%lld, n_out=%lld (median us/call)\n", (long long)kNIn, (long long)kNOut);
    std::printf("%-8s | %10s %10s %8s | %10s %10s %8s\n", "type", "T1 AVX512", "T1 VNNI", "T1 x", "T4 AVX512",
                "T4 VNNI", "T4 x");
    std::printf("---------+------------------------------+------------------------------\n");

    for (QuantType type : kCpuTypes) {
        const QuantInfo* qi = quant_info(type);
        REQUIRE(qi != nullptr);
        const uint64_t rb = row_bytes(*qi, kNIn);
        const auto weights = make_synthetic_weights(type, kNOut, kNIn, uint64_t(type) * 1000 + uint64_t(kNIn));

        const double t1_512 = measure_us(CpuIsa::Avx512, type, weights.data(), rb, 1);
        const double t1_vnni = measure_us(CpuIsa::Avx512Vnni, type, weights.data(), rb, 1);
        const double t4_512 = measure_us(CpuIsa::Avx512, type, weights.data(), rb, 4);
        const double t4_vnni = measure_us(CpuIsa::Avx512Vnni, type, weights.data(), rb, 4);

        std::printf("%-8.*s | %10.1f %10.1f %7.2fx | %10.1f %10.1f %7.2fx\n", int(qi->name.size()), qi->name.data(),
                    t1_512, t1_vnni, t1_512 / t1_vnni, t4_512, t4_vnni, t4_512 / t4_vnni);
    }
    std::printf("\n");
}
