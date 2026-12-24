// Engram ops against upstream ggml (llama.cpp 055a5ff6) on its CUDA backend at realistic and edge shapes:
// - engram_norm_mask vs the composed per-head rms_norm + lookup_norm + valid graph
// - engram_fuse_apply vs the composed bias + gate/copysign + value signal + any_valid graph

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/engram.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <limits>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr int64_t kEngramTokens[] = {1, 7, 512, 4096};
constexpr float kEngramEps = 1.1920929e-7f;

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

void track(ErrorMetrics& worst, const ErrorMetrics& m) {
    worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
    worst.max_abs = std::max(worst.max_abs, m.max_abs);
    worst.exact_mismatches += m.exact_mismatches;
}

std::vector<float> make_valid(int64_t T, int64_t n_cols, int64_t seed) {
    std::vector<float> valid(size_t(T * n_cols));
    for (int64_t t = 0; t < T; ++t) {
        if ((t + seed) % 4 == 3) {
            // all-zero valid token, to check any_valid masking.
            continue;
        }
        bool any = false;
        for (int64_t c = 0; c < n_cols; ++c) {
            const int64_t v = ((t * 3 + c + seed) % 5 == 0) ? 0 : 1;
            valid[size_t(t * n_cols + c)] = float(v);
            any = any || v != 0;
        }
        if (!any)
            valid[size_t(t * n_cols)] = 1.0f;
    }
    return valid;
}

void check_norm_mask_case(const gpu::Stream& stream, int64_t n_cols, int64_t head_dim, int64_t T, uint64_t seed,
                          ErrorMetrics& worst) {
    auto rows = random_floats(size_t(T * n_cols * head_dim), seed + 1);
    auto lookup = random_floats(size_t(n_cols * head_dim), seed + 2);
    auto valid = make_valid(T, n_cols, int64_t(seed % 4));

    auto d_rows = upload(rows, stream);
    auto d_lookup = upload(lookup, stream);
    auto d_valid = upload(valid, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_cols * head_dim) * sizeof(float)));
    kernels::engram_norm_mask(as<float>(d_rows.data()), as<float>(d_lookup.data()), as<float>(d_valid.data()),
                              as<float>(d_out.data()), n_cols, head_dim, T, kEngramEps, stream.get());
    const auto got = download<float>(d_out, size_t(T * n_cols * head_dim), stream);

    const oracle::Input in[] = {
        {GGML_TYPE_F32, {head_dim, n_cols, T, 1}, rows.data()},
        {GGML_TYPE_F32, {head_dim, n_cols, 1, 1}, lookup.data()},
        {GGML_TYPE_F32, {n_cols * T, 1, 1, 1}, valid.data()},
    };
    const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        ggml_tensor* r = ggml_rms_norm(ctx, t[0], kEngramEps);
        r = ggml_mul(ctx, r, t[1]);
        r = ggml_mul(ctx, r, ggml_reshape_3d(ctx, t[2], 1, n_cols, T));
        return ggml_reshape_2d(ctx, r, head_dim * n_cols, T);
    });

    const ErrorMetrics m = compare_f32(got, ref);
    track(worst, m);
    CHECK(m.rel_rms <= 1e-6);
    CHECK(m.max_abs < 1e-5);
}

void check_fuse_apply_case(const gpu::Stream& stream, int64_t hc, int64_t n_embd, int64_t n_cols, int64_t T,
                           uint64_t seed, ErrorMetrics& worst) {
    auto x = random_floats(size_t(T * hc * n_embd), seed + 1);
    auto kv = random_floats(size_t(T * (hc + 1) * n_embd), seed + 2);
    auto kv_b = random_floats(size_t((hc + 1) * n_embd), seed + 3);
    auto gate = random_floats(size_t(hc * n_embd), seed + 4);
    auto pre_gamma = random_floats(size_t(n_embd), seed + 5);
    auto hc_scale = random_floats(size_t(hc * n_embd), seed + 6);
    auto valid = make_valid(T, n_cols, int64_t(seed % 4));

    auto d_x = upload(x, stream);
    auto d_kv = upload(kv, stream);
    auto d_kv_b = upload(kv_b, stream);
    auto d_gate = upload(gate, stream);
    auto d_pre_gamma = upload(pre_gamma, stream);
    auto d_hc_scale = upload(hc_scale, stream);
    auto d_valid = upload(valid, stream);
    kernels::engram_fuse_apply(as<float>(d_x.data()), as<float>(d_kv.data()), as<float>(d_kv_b.data()),
                               as<float>(d_gate.data()), as<float>(d_pre_gamma.data()), as<float>(d_hc_scale.data()),
                               as<float>(d_valid.data()), hc, n_embd, n_cols, T, kEngramEps, stream.get());
    const auto got = download<float>(d_x, size_t(T * hc * n_embd), stream);

    const oracle::Input in[] = {
        {GGML_TYPE_F32, {n_embd, hc, T, 1}, x.data()},        {GGML_TYPE_F32, {n_embd, hc + 1, T, 1}, kv.data()},
        {GGML_TYPE_F32, {n_embd, hc + 1, 1, 1}, kv_b.data()}, {GGML_TYPE_F32, {n_embd, hc, 1, 1}, gate.data()},
        {GGML_TYPE_F32, {n_embd, 1, 1, 1}, pre_gamma.data()}, {GGML_TYPE_F32, {n_embd, hc, 1, 1}, hc_scale.data()},
        {GGML_TYPE_F32, {n_cols * T, 1, 1, 1}, valid.data()},
    };
    const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        constexpr float eps = kEngramEps;
        ggml_tensor* kv_bias = ggml_add(ctx, t[1], t[2]);
        ggml_tensor* key = ggml_cont(ctx, ggml_view_3d(ctx, kv_bias, n_embd, hc, T, kv_bias->nb[1], kv_bias->nb[2], 0));
        ggml_tensor* value = ggml_cont(
            ctx, ggml_view_3d(ctx, kv_bias, n_embd, 1, T, kv_bias->nb[1], kv_bias->nb[2], size_t(hc) * kv_bias->nb[1]));
        ggml_tensor* dot =
            ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, t[0], eps), ggml_rms_norm(ctx, key, eps)), t[3]);
        dot = ggml_scale(ctx, ggml_sum_rows(ctx, dot), 1.0f / std::sqrt(float(n_embd)));
        ggml_tensor* mag =
            ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, std::numeric_limits<float>::infinity()));
        ggml_tensor* sign = ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, dot)), -2.0f, 1.0f);
        ggml_tensor* g = ggml_sigmoid(ctx, ggml_mul(ctx, mag, sign));
        ggml_tensor* signal = ggml_mul(ctx, ggml_rms_norm(ctx, value, eps), t[4]);
        ggml_tensor* scale = ggml_add(ctx, ggml_repeat_4d(ctx, g, n_embd, hc, T, 1), t[5]);
        ggml_tensor* delta = ggml_mul(ctx, ggml_repeat_4d(ctx, signal, n_embd, hc, T, 1), scale);
        ggml_tensor* any = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, t[6], n_cols, T));
        any = ggml_step(ctx, any);
        delta = ggml_mul(ctx, delta, ggml_reshape_3d(ctx, any, 1, 1, T));
        return ggml_add(ctx, t[0], delta);
    });

    const ErrorMetrics m = compare_f32(got, ref);
    track(worst, m);
    CHECK(m.rel_rms <= 1e-6);
    CHECK(m.max_abs < 1e-5);
}

} // namespace

TEST_CASE("engram_norm_mask matches the composed ggml graph at realistic and edge shapes") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    ErrorMetrics worst_realistic{};
    for (int64_t T : kEngramTokens) {
        CAPTURE(T);
        check_norm_mask_case(stream, 16, 768, T, uint64_t(T * 173 + 1), worst_realistic);
    }
    std::printf("[oracle] engram_norm_mask realistic worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n",
                worst_realistic.rel_rms, worst_realistic.max_abs, worst_realistic.exact_mismatches);

    ErrorMetrics worst_edge{};
    struct Edge {
        int64_t n_cols;
        int64_t head_dim;
        int64_t T;
    };
    const Edge edges[] = {{3, 33, 5}, {20, 96, 3}, {1, 13, 4}, {4, 64, 2}};
    for (const Edge& e : edges) {
        CAPTURE(e.n_cols);
        CAPTURE(e.head_dim);
        CAPTURE(e.T);
        check_norm_mask_case(stream, e.n_cols, e.head_dim, e.T, uint64_t(e.n_cols * 91 + e.head_dim * 7 + e.T),
                             worst_edge);
    }
    std::printf("[oracle] engram_norm_mask edge      worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n",
                worst_edge.rel_rms, worst_edge.max_abs, worst_edge.exact_mismatches);
}

TEST_CASE("engram_fuse_apply matches the composed ggml graph at realistic and edge shapes") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    ErrorMetrics worst_realistic{};
    for (int64_t T : kEngramTokens) {
        CAPTURE(T);
        check_fuse_apply_case(stream, 4, 3072, 16, T, uint64_t(T * 211 + 3), worst_realistic);
    }
    std::printf("[oracle] engram_fuse_apply realistic worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n",
                worst_realistic.rel_rms, worst_realistic.max_abs, worst_realistic.exact_mismatches);

    ErrorMetrics worst_edge{};
    struct Edge {
        int64_t hc;
        int64_t n_embd;
        int64_t n_cols;
        int64_t T;
    };
    const Edge edges[] = {{2, 130, 3, 5}, {4, 64, 5, 7}, {8, 128, 4, 3}, {4, 13, 2, 4}};
    for (const Edge& e : edges) {
        CAPTURE(e.hc);
        CAPTURE(e.n_embd);
        CAPTURE(e.n_cols);
        CAPTURE(e.T);
        check_fuse_apply_case(stream, e.hc, e.n_embd, e.n_cols, e.T,
                              uint64_t(e.hc * 97 + e.n_embd * 13 + e.n_cols * 5 + e.T), worst_edge);
    }
    std::printf("[oracle] engram_fuse_apply edge      worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n",
                worst_edge.rel_rms, worst_edge.max_abs, worst_edge.exact_mismatches);
}
