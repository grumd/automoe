// HC ops against upstream ggml (llama.cpp c59af87cb) on its CUDA backend at T = 1, 7, 512, 4096:
// hc_pre_gated vs ggml_dsv4_hc_pre_gated and hc_post vs ggml_dsv4_hc_post.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/hc.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr int64_t kHcTokens[] = {1, 7, 512, 4096};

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

} // namespace

TEST_CASE("hc_pre_gated matches ggml dsv4_hc_pre_gated at n_embd=2048, hc=4, T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc = 4;

    ErrorMetrics worst{};
    for (int64_t T : kHcTokens) {
        CAPTURE(T);
        auto xn = random_floats(size_t(T * hc * n_embd), uint64_t(T * 173 + 1));
        auto gate = random_floats(size_t(T * hc * n_embd), uint64_t(T * 173 + 2));

        auto d_xn = upload(xn, stream);
        auto d_gate = upload(gate, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
        kernels::hc_pre_gated(as<float>(d_xn.data()), as<float>(d_gate.data()), as<float>(d_out.data()), n_embd, hc, T,
                              stream.get());
        const auto got = download<float>(d_out, size_t(T * n_embd), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_embd, hc, T, 1}, xn.data()},
            {GGML_TYPE_F32, {n_embd, hc, T, 1}, gate.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_dsv4_hc_pre_gated(ctx, t[0], t[1], 1.0f / float(hc));
        });

        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        worst.exact_mismatches += m.exact_mismatches;
        CHECK(m.rel_rms <= 1e-6);
        CHECK(m.max_abs < 1e-5);
    }
    std::printf("[oracle] hc_pre_gated 4x2048    worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms,
                worst.max_abs, worst.exact_mismatches);

    SUBCASE("non-default hc = 2, 8") {
        for (int64_t hc_var : {int64_t(2), int64_t(8)}) {
            constexpr int64_t T = 7;
            auto xn = random_floats(size_t(T * hc_var * n_embd), uint64_t(hc_var * 97 + 1));
            auto gate = random_floats(size_t(T * hc_var * n_embd), uint64_t(hc_var * 97 + 2));

            auto d_xn = upload(xn, stream);
            auto d_gate = upload(gate, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
            kernels::hc_pre_gated(as<float>(d_xn.data()), as<float>(d_gate.data()), as<float>(d_out.data()), n_embd,
                                  hc_var, T, stream.get());
            const auto got = download<float>(d_out, size_t(T * n_embd), stream);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {n_embd, hc_var, T, 1}, xn.data()},
                {GGML_TYPE_F32, {n_embd, hc_var, T, 1}, gate.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_dsv4_hc_pre_gated(ctx, t[0], t[1], 1.0f / float(hc_var));
            });

            const ErrorMetrics m = compare_f32(got, ref);
            CHECK(m.rel_rms <= 1e-6);
        }
    }
}

TEST_CASE("hc_post matches ggml dsv4_hc_post at n_embd=2048, hc=4, T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc = 4;
    constexpr int64_t low_rank = 256;
    constexpr int64_t merged_stride = low_rank + hc;
    const float inv_hc = 1.0f / float(hc);

    ErrorMetrics worst_contig{};
    ErrorMetrics worst_strided{};

    for (int64_t T : kHcTokens) {
        CAPTURE(T);
        auto residual = random_floats(size_t(T * hc * n_embd), uint64_t(T * 191 + 1));
        auto block_out = random_floats(size_t(T * n_embd), uint64_t(T * 191 + 2));
        auto inject = random_floats(size_t(T * hc), uint64_t(T * 191 + 3));

        // Embed inject in the tail of a [260, T] merged down_inject buffer with sentinels in [0..255].
        std::vector<float> lo_inject(size_t(T * merged_stride), 999.0f);
        for (int64_t t = 0; t < T; ++t)
            std::copy_n(inject.data() + t * hc, hc, lo_inject.data() + t * merged_stride + low_rank);

        auto d_blk = upload(block_out, stream);
        auto d_inj = upload(inject, stream);
        auto d_lo_inj = upload(lo_inject, stream);

        // Contiguous inject.
        auto d_res_c = upload(residual, stream);
        kernels::hc_post(as<float>(d_res_c.data()), as<float>(d_blk.data()), as<float>(d_inj.data()), hc, inv_hc,
                         n_embd, hc, T, stream.get());
        const auto got_c = download<float>(d_res_c, residual.size(), stream);

        // Strided inject from merged [low_rank | hc].
        auto d_res_s = upload(residual, stream);
        kernels::hc_post(as<float>(d_res_s.data()), as<float>(d_blk.data()), as<float>(d_lo_inj.data()) + low_rank,
                         merged_stride, inv_hc, n_embd, hc, T, stream.get());
        const auto got_s = download<float>(d_res_s, residual.size(), stream);

        // Match qwen4exp's SCALE(1/hc) -> SIGMOID -> SCALE(2.0) -> dsv4_hc_post graph.
        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_embd, T, 1, 1}, block_out.data()},
            {GGML_TYPE_F32, {n_embd, hc, T, 1}, residual.data()},
            {GGML_TYPE_F32, {hc, T, 1, 1}, inject.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* w = ggml_scale(ctx, t[2], inv_hc);
            w = ggml_sigmoid(ctx, w);
            w = ggml_scale(ctx, w, 2.0f);
            return ggml_dsv4_hc_post(ctx, t[0], t[1], w, nullptr);
        });

        const ErrorMetrics mc = compare_f32(got_c, ref);
        const ErrorMetrics ms = compare_f32(got_s, ref);
        worst_contig.rel_rms = std::max(worst_contig.rel_rms, mc.rel_rms);
        worst_contig.max_abs = std::max(worst_contig.max_abs, mc.max_abs);
        worst_contig.exact_mismatches += mc.exact_mismatches;
        worst_strided.rel_rms = std::max(worst_strided.rel_rms, ms.rel_rms);
        worst_strided.max_abs = std::max(worst_strided.max_abs, ms.max_abs);
        worst_strided.exact_mismatches += ms.exact_mismatches;
        CHECK(mc.rel_rms <= 1e-6);
        CHECK(mc.max_abs < 1e-5);
        CHECK(ms.rel_rms <= 1e-6);
        CHECK(ms.max_abs < 1e-5);
        CHECK(compare_f32(got_s, got_c).exact_mismatches == 0);
    }
    std::printf("[oracle] hc_post      contig    worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_contig.rel_rms,
                worst_contig.max_abs, worst_contig.exact_mismatches);
    std::printf("[oracle] hc_post      strided   worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n",
                worst_strided.rel_rms, worst_strided.max_abs, worst_strided.exact_mismatches);
}
