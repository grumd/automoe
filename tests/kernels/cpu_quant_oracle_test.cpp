// kernels::cpu_quant_gemm against upstream ggml (dequantize_row_* + fp64 dot, and CUDA ggml_mul_mat).

#include "base/cpu.h"
#include "ggml_oracle.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "kernels/cpu_quant.h"
#include "kernels/quant/quant_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <doctest.h>
#include <ggml.h>
#include <random>
#include <vector>

using namespace am;

namespace {

constexpr QuantType kCpuTypes[] = {
#define AM_TYPE_(name) QuantType::name,
    AM_CPU_QUANT_TYPES(AM_TYPE_)
#undef AM_TYPE_
};

ggml_type ggml_of(QuantType t) {
    return ggml_type(uint32_t(t));
}

struct Shape {
    int64_t n_in;
    int64_t n_out;
};

// 704 is a whole number of 32-value blocks but not of 256 values (types with 256-value blocks skip it); 2816 is a
// multiple of 256 that is not a power of two.
constexpr Shape kExpertShapes[] = {{2048, 512}, {512, 2048}, {704, 512}, {2816, 704}};
constexpr int kTokens[] = {1, 4, 16};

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

std::vector<float> ggml_dequant_fp64_reference(QuantType type, const uint8_t* weights, uint64_t rb, int64_t n_in,
                                               int64_t n_out, const std::vector<float>& x, int n_tokens) {
    const ggml_type_traits* traits = ggml_get_type_traits(ggml_of(type));
    REQUIRE(traits != nullptr);
    REQUIRE(traits->to_float != nullptr);

    std::vector<float> deq_row(static_cast<size_t>(n_in));
    std::vector<float> ref(size_t(n_tokens * n_out));
    for (int64_t r = 0; r < n_out; ++r) {
        traits->to_float(weights + size_t(r) * size_t(rb), deq_row.data(), n_in);
        for (int t = 0; t < n_tokens; ++t) {
            const float* xt = x.data() + size_t(t * n_in);
            double acc = 0.0;
            for (int64_t i = 0; i < n_in; ++i)
                acc += double(deq_row[size_t(i)]) * double(xt[i]);
            ref[size_t(t * n_out + r)] = float(acc);
        }
    }
    return ref;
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

TEST_CASE("cpu_quant_gemm oracle parity against ggml dequant+fp64 and ggml_mul_mat") {
    // Initialize the gpu module before ggml_cuda_init() so CUDA_MODULE_LOADING=EAGER is set for the whole binary.
    gpu::set_device(0);
    const std::vector<CpuIsa> isas = supported_isas();
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::printf("%-12s %-5s %12s %12s\n", "cpu_gemm", "type", "max rel-RMS", "max abs");

    for (QuantType type : kCpuTypes) {
        const QuantInfo* qi = quant_info(type);
        REQUIRE(qi != nullptr);
        ErrorStats worst_deq;

        for (Shape s : kExpertShapes) {
            if (s.n_in % qi->block_elems != 0)
                continue;
            const uint64_t rb = row_bytes(*qi, s.n_in);
            const auto weights =
                oracle::random_quantized(ggml_of(type), s.n_out, s.n_in, uint64_t(type) * 10000 + uint64_t(s.n_in));

            for (int nt : kTokens) {
                std::vector<float> x(size_t(nt * s.n_in));
                for (float& v : x)
                    v = x_dist(rng);

                std::vector<const float*> x_ptrs(static_cast<size_t>(nt));
                for (int t = 0; t < nt; ++t)
                    x_ptrs[size_t(t)] = x.data() + size_t(t * s.n_in);

                const auto ref_deq = ggml_dequant_fp64_reference(type, weights.data(), rb, s.n_in, s.n_out, x, nt);

                const float one = 1.0f;
                const oracle::Input ins[3] = {
                    {.type = ggml_of(type), .ne = {s.n_in, s.n_out, 1, 1}, .data = weights.data()},
                    {.type = GGML_TYPE_F32, .ne = {s.n_in, nt, 1, 1}, .data = x.data()},
                    {.type = GGML_TYPE_F32, .ne = {1, 1, 1, 1}, .data = &one},
                };
                const auto ref_cuda =
                    type == QuantType::NVFP4
                        ? oracle::run(ins,
                                      [](ggml_context* ctx, std::span<ggml_tensor* const> in) {
                                          return ggml_mul_mat_ext(ctx, in[0], in[1], in[2], nullptr);
                                      })
                        : oracle::run(std::span<const oracle::Input>(ins, 2),
                                      [](ggml_context* ctx, std::span<ggml_tensor* const> in) {
                                          return ggml_mul_mat(ctx, in[0], in[1]);
                                      });

                for (CpuIsa isa : isas) {
                    std::vector<float> got(size_t(nt * s.n_out));
                    kernels::cpu_quant_gemm_for_isa(isa, type, weights.data(), rb, s.n_in, 0, s.n_out, x_ptrs.data(),
                                                    nt, got.data(), s.n_out);

                    const ErrorStats err_deq = compare(got, ref_deq);
                    const ErrorStats err_cuda = compare(got, ref_cuda);
                    worst_deq.rel_rms = std::max(worst_deq.rel_rms, err_deq.rel_rms);
                    worst_deq.max_abs = std::max(worst_deq.max_abs, err_deq.max_abs);
                    CAPTURE(qi->name);
                    CAPTURE(s.n_in);
                    CAPTURE(s.n_out);
                    CAPTURE(nt);
                    CAPTURE(cpu_isa_name(isa));
                    // Exact fp32 dequant dot product matches ggml dequant + fp64 within fp32 rounding.
                    CHECK(err_deq.rel_rms <= 1e-5);
                    CHECK(err_deq.max_abs <= 1e-3);
                    // ggml CUDA quantizes activations to q8_1; fp32 activations stay within ~1% rel-RMS.
                    CHECK(err_cuda.rel_rms <= 1e-2);
                }
            }
        }
        std::printf("%-12s %-5.*s %12.3e %12.3e\n", "cpu_gemm", int(qi->name.size()), qi->name.data(),
                    worst_deq.rel_rms, worst_deq.max_abs);
    }
}
