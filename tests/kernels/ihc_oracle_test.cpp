// IHC ops against upstream ggml (llama.cpp 055a5ff6) on its CUDA backend at T = 1, 7, 512, 4096:
// - ihc_pre_reduce vs the composed pre gate graph + ggml_dsv4_hc_pre and the composed post gate graph
// - ihc_head_reduce vs the composed head gate graph + ggml_dsv4_hc_pre
// - ihc_post_add (+ fused flat RMSNorm) vs ggml_dsv4_hc_post and ggml_rms_norm

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/ihc.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr int64_t kIhcTokens[] = {1, 7, 512, 4096};
constexpr float kIhcEps = 1e-6f;
constexpr float kIhcMagnitude = 2.0f;
constexpr float kRmsEps = 1e-5f;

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

TEST_CASE("ihc_pre_reduce matches ggml dsv4_hc_pre and the composed gate graph") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 3072;
    constexpr int64_t hc = 4;
    const std::vector<float> scale = {0.75f, 1.25f};

    ErrorMetrics worst_out{};
    ErrorMetrics worst_post{};
    for (int64_t T : kIhcTokens) {
        CAPTURE(T);
        auto x = random_floats(size_t(T * hc * n_embd), uint64_t(T * 173 + 1));
        auto mixes = random_floats(size_t(T * 2 * hc), uint64_t(T * 173 + 2));
        auto base = random_floats(size_t(2 * hc), uint64_t(T * 173 + 3));

        auto d_x = upload(x, stream);
        auto d_mixes = upload(mixes, stream);
        auto d_scale = upload(scale, stream);
        auto d_base = upload(base, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
        auto d_post = must(gpu::DeviceBuffer::create(0, size_t(T * hc) * sizeof(float)));
        kernels::ihc_pre_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), as<float>(d_scale.data()),
                                as<float>(d_base.data()), as<float>(d_out.data()), as<float>(d_post.data()), n_embd, hc,
                                T, kIhcEps, kIhcMagnitude, stream.get());
        const auto got_out = download<float>(d_out, size_t(T * n_embd), stream);
        const auto got_post = download<float>(d_post, size_t(T * hc), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_embd, hc, T, 1}, x.data()},
            {GGML_TYPE_F32, {2 * hc, T, 1, 1}, mixes.data()},
            {GGML_TYPE_F32, {2, 1, 1, 1}, scale.data()},
            {GGML_TYPE_F32, {2 * hc, 1, 1, 1}, base.data()},
        };
        const auto ref_out = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* pre = ggml_view_2d(ctx, t[1], hc, T, t[1]->nb[1], 0);
            pre = ggml_mul(ctx, pre, ggml_view_1d(ctx, t[2], 1, 0));
            pre = ggml_add(ctx, pre, ggml_view_1d(ctx, t[3], hc, 0));
            pre = ggml_sigmoid(ctx, pre);
            pre = ggml_scale_bias(ctx, pre, 1.0f, kIhcEps);
            return ggml_dsv4_hc_pre(ctx, t[0], pre);
        });

        const oracle::Input post_in[] = {
            {GGML_TYPE_F32, {2 * hc, T, 1, 1}, mixes.data()},
            {GGML_TYPE_F32, {2, 1, 1, 1}, scale.data()},
            {GGML_TYPE_F32, {2 * hc, 1, 1, 1}, base.data()},
        };
        const auto ref_post = oracle::run(post_in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* post = ggml_view_2d(ctx, t[0], hc, T, t[0]->nb[1], size_t(hc) * sizeof(float));
            post = ggml_mul(ctx, post, ggml_view_1d(ctx, t[1], 1, sizeof(float)));
            post = ggml_add(ctx, post, ggml_view_1d(ctx, t[2], hc, size_t(hc) * sizeof(float)));
            post = ggml_sigmoid(ctx, post);
            post = ggml_scale(ctx, post, kIhcMagnitude);
            post = ggml_scale_bias(ctx, post, 1.0f, kIhcEps);
            return post;
        });

        const ErrorMetrics mo = compare_f32(got_out, ref_out);
        const ErrorMetrics mp = compare_f32(got_post, ref_post);
        worst_out.rel_rms = std::max(worst_out.rel_rms, mo.rel_rms);
        worst_out.max_abs = std::max(worst_out.max_abs, mo.max_abs);
        worst_out.exact_mismatches += mo.exact_mismatches;
        worst_post.rel_rms = std::max(worst_post.rel_rms, mp.rel_rms);
        worst_post.max_abs = std::max(worst_post.max_abs, mp.max_abs);
        worst_post.exact_mismatches += mp.exact_mismatches;
        CHECK(mo.rel_rms <= 1e-6);
        CHECK(mo.max_abs < 1e-5);
        CHECK(mp.rel_rms <= 1e-6);
        CHECK(mp.max_abs < 1e-5);
    }
    std::printf("[oracle] ihc_pre_reduce out   worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_out.rel_rms,
                worst_out.max_abs, worst_out.exact_mismatches);
    std::printf("[oracle] ihc_pre_reduce post  worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_post.rel_rms,
                worst_post.max_abs, worst_post.exact_mismatches);

    SUBCASE("non-default hc = 2, 8") {
        for (int64_t hc_var : {int64_t(2), int64_t(8)}) {
            CAPTURE(hc_var);
            constexpr int64_t T = 7;
            auto x = random_floats(size_t(T * hc_var * n_embd), uint64_t(hc_var * 97 + 1));
            auto mixes = random_floats(size_t(T * 2 * hc_var), uint64_t(hc_var * 97 + 2));
            auto base = random_floats(size_t(2 * hc_var), uint64_t(hc_var * 97 + 3));

            auto d_x = upload(x, stream);
            auto d_mixes = upload(mixes, stream);
            auto d_scale = upload(scale, stream);
            auto d_base = upload(base, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
            auto d_post = must(gpu::DeviceBuffer::create(0, size_t(T * hc_var) * sizeof(float)));
            kernels::ihc_pre_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), as<float>(d_scale.data()),
                                    as<float>(d_base.data()), as<float>(d_out.data()), as<float>(d_post.data()), n_embd,
                                    hc_var, T, kIhcEps, kIhcMagnitude, stream.get());
            const auto got_out = download<float>(d_out, size_t(T * n_embd), stream);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {n_embd, hc_var, T, 1}, x.data()},
                {GGML_TYPE_F32, {2 * hc_var, T, 1, 1}, mixes.data()},
                {GGML_TYPE_F32, {2, 1, 1, 1}, scale.data()},
                {GGML_TYPE_F32, {2 * hc_var, 1, 1, 1}, base.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                ggml_tensor* pre = ggml_view_2d(ctx, t[1], hc_var, T, t[1]->nb[1], 0);
                pre = ggml_mul(ctx, pre, ggml_view_1d(ctx, t[2], 1, 0));
                pre = ggml_add(ctx, pre, ggml_view_1d(ctx, t[3], hc_var, 0));
                pre = ggml_sigmoid(ctx, pre);
                pre = ggml_scale_bias(ctx, pre, 1.0f, kIhcEps);
                return ggml_dsv4_hc_pre(ctx, t[0], pre);
            });
            CHECK(compare_f32(got_out, ref).rel_rms <= 1e-6);
        }
    }
}

TEST_CASE("ihc_head_reduce matches ggml dsv4_hc_pre over the composed head gate") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 3072;
    constexpr int64_t hc = 4;
    constexpr float head_scale = 0.75f;

    ErrorMetrics worst{};
    for (int64_t T : kIhcTokens) {
        CAPTURE(T);
        auto x = random_floats(size_t(T * hc * n_embd), uint64_t(T * 211 + 1));
        auto mixes = random_floats(size_t(T * hc), uint64_t(T * 211 + 2));
        auto base = random_floats(size_t(hc), uint64_t(T * 211 + 3));

        auto d_x = upload(x, stream);
        auto d_mixes = upload(mixes, stream);
        auto d_base = upload(base, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
        kernels::ihc_head_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), head_scale, as<float>(d_base.data()),
                                 kIhcEps, as<float>(d_out.data()), n_embd, hc, T, stream.get());
        const auto got = download<float>(d_out, size_t(T * n_embd), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_embd, hc, T, 1}, x.data()},
            {GGML_TYPE_F32, {hc, T, 1, 1}, mixes.data()},
            {GGML_TYPE_F32, {hc, 1, 1, 1}, base.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* pre = ggml_scale(ctx, t[1], head_scale);
            pre = ggml_add(ctx, pre, t[2]);
            pre = ggml_sigmoid(ctx, pre);
            pre = ggml_scale_bias(ctx, pre, 1.0f, kIhcEps);
            return ggml_dsv4_hc_pre(ctx, t[0], pre);
        });

        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        worst.exact_mismatches += m.exact_mismatches;
        CHECK(m.rel_rms <= 1e-6);
        CHECK(m.max_abs < 1e-5);
    }
    std::printf("[oracle] ihc_head_reduce       worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms,
                worst.max_abs, worst.exact_mismatches);
}

TEST_CASE("ihc_post_add and fused flat RMSNorm match ggml dsv4_hc_post and rms_norm") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 3072;
    constexpr int64_t hc = 4;

    ErrorMetrics worst_res{};
    ErrorMetrics worst_norm{};
    for (int64_t T : kIhcTokens) {
        CAPTURE(T);
        auto residual = random_floats(size_t(T * hc * n_embd), uint64_t(T * 191 + 1));
        auto block_out = random_floats(size_t(T * n_embd), uint64_t(T * 191 + 2));
        auto post = random_floats(size_t(T * hc), uint64_t(T * 191 + 3));

        auto d_blk = upload(block_out, stream);
        auto d_post = upload(post, stream);
        auto d_res = upload(residual, stream);
        auto d_norm = must(gpu::DeviceBuffer::create(0, residual.size() * sizeof(float)));
        kernels::ihc_post_add(as<float>(d_res.data()), as<float>(d_blk.data()), as<float>(d_post.data()),
                              as<float>(d_norm.data()), kRmsEps, n_embd, hc, T, stream.get());
        const auto got_res = download<float>(d_res, residual.size(), stream);
        const auto got_norm = download<float>(d_norm, residual.size(), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_embd, T, 1, 1}, block_out.data()},
            {GGML_TYPE_F32, {n_embd, hc, T, 1}, residual.data()},
            {GGML_TYPE_F32, {hc, T, 1, 1}, post.data()},
        };
        const auto ref_res = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_dsv4_hc_post(ctx, t[0], t[1], t[2], nullptr);
        });
        const auto ref_norm = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* out = ggml_dsv4_hc_post(ctx, t[0], t[1], t[2], nullptr);
            ggml_tensor* flat = ggml_reshape_2d(ctx, out, hc * n_embd, T);
            return ggml_rms_norm(ctx, flat, kRmsEps);
        });

        const ErrorMetrics mr = compare_f32(got_res, ref_res);
        const ErrorMetrics mn = compare_f32(got_norm, ref_norm);
        worst_res.rel_rms = std::max(worst_res.rel_rms, mr.rel_rms);
        worst_res.max_abs = std::max(worst_res.max_abs, mr.max_abs);
        worst_res.exact_mismatches += mr.exact_mismatches;
        worst_norm.rel_rms = std::max(worst_norm.rel_rms, mn.rel_rms);
        worst_norm.max_abs = std::max(worst_norm.max_abs, mn.max_abs);
        worst_norm.exact_mismatches += mn.exact_mismatches;
        CHECK(mr.rel_rms <= 1e-6);
        CHECK(mr.max_abs < 1e-5);
        CHECK(mn.rel_rms <= 1e-6);
        CHECK(mn.max_abs < 1e-5);
    }
    std::printf("[oracle] ihc_post_add ret      worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_res.rel_rms,
                worst_res.max_abs, worst_res.exact_mismatches);
    std::printf("[oracle] ihc_post_add norm     worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_norm.rel_rms,
                worst_norm.max_abs, worst_norm.exact_mismatches);
}
