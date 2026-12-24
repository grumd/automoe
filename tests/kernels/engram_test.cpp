// Unit/GPU tests for the Engram kernels:
// - engram_norm_mask vs CPU fp64 reference: norm/mask, lookup norm, multiple shapes, eps sensitivity, Q8_1Out
// - engram_fuse_apply vs CPU fp64 reference: copysign at dot 0 and +/- signs, valid=0 delta zeroing with nonzero
//   bias, nonzero bias/hc_scale, multiple shapes, eps sensitivity, CUDA graph capture/replay, zero-token guards.

#include "../gpu/gpu_test.h"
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
#include <cstring>
#include <doctest.h>
#include <vector>

namespace am::kernels {
// Host wrapper from quantize.cuh; declared here so this .cpp test does not include CUDA device headers.
void quantize_row_q8_1(const float* x, void* vy, int64_t ne00, int64_t s01, int64_t ne0, int64_t nrows,
                       cudaStream_t stream);
} // namespace am::kernels

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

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

std::vector<uint8_t> download_bytes(const gpu::DeviceBuffer& b, size_t n, const gpu::Stream& stream) {
    std::vector<uint8_t> v(n);
    if (n > 0)
        gpu::copy_async(v.data(), b.data(), n, stream);
    stream.sync();
    return v;
}

int64_t padded(int64_t n) {
    // MATRIX_ROW_PADDING (quant/common.cuh): activation rows pad to 512 values.
    return ((n + 511) / 512) * 512;
}

void check_q8_1_bytes(const gpu::DeviceBuffer& got, const gpu::DeviceBuffer& ref, size_t n, const gpu::Stream& stream) {
    const auto a = download_bytes(got, n, stream);
    const auto b = download_bytes(ref, n, stream);
    size_t bad = 0;
    size_t first = SIZE_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++bad;
            if (first == SIZE_MAX)
                first = i;
        }
    }
    CHECK_MESSAGE(bad == 0, "q8_1 bytes differ at ", bad, " of ", n, " (first at ", first, ")");
}

void engram_norm_mask_ref(const std::vector<float>& rows, const std::vector<float>& lookup_norm,
                          const std::vector<float>& valid, int64_t n_cols, int64_t head_dim, int64_t n_tokens,
                          float eps, std::vector<float>& out) {
    out.assign(size_t(n_tokens * n_cols * head_dim), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t c = 0; c < n_cols; ++c) {
            const size_t base = size_t((t * n_cols + c) * head_dim);
            double ss = 0.0;
            for (int64_t d = 0; d < head_dim; ++d) {
                const double v = double(rows[base + size_t(d)]);
                ss += v * v;
            }
            const double scale = 1.0 / std::sqrt(ss / double(head_dim) + double(eps));
            const double mask = double(valid[size_t(t * n_cols + c)]);
            for (int64_t d = 0; d < head_dim; ++d) {
                const double r = double(rows[base + size_t(d)]) * scale;
                out[base + size_t(d)] = float(r * double(lookup_norm[size_t(c * head_dim + d)]) * mask);
            }
        }
    }
}

struct FuseInputs {
    std::vector<float> x;
    std::vector<float> kv;
    std::vector<float> kv_b;
    std::vector<float> gate;
    std::vector<float> pre_gamma;
    std::vector<float> hc_scale;
    std::vector<float> valid;
};

void engram_fuse_apply_ref(const FuseInputs& in, int64_t hc, int64_t n_embd, int64_t n_cols, int64_t n_tokens,
                           float eps, std::vector<float>& out, bool zero_sign_is_positive = true,
                           bool ignore_sign = false) {
    out = in.x;
    const double inv_sqrt = 1.0 / std::sqrt(double(n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        double valid_sum = 0.0;
        for (int64_t c = 0; c < n_cols; ++c)
            valid_sum += double(in.valid[size_t(t * n_cols + c)]);
        const double any = valid_sum > 0.0 ? 1.0 : 0.0;

        std::vector<double> gate_val(static_cast<size_t>(hc), 0.0);
        for (int64_t s = 0; s < hc; ++s) {
            double sx = 0.0;
            double sk = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                const double xv = double(in.x[size_t((t * hc + s) * n_embd + i)]);
                const double kv =
                    double(in.kv[size_t((t * (hc + 1) + s) * n_embd + i)]) + double(in.kv_b[size_t(s * n_embd + i)]);
                sx += xv * xv;
                sk += kv * kv;
            }
            const double nx = 1.0 / std::sqrt(sx / double(n_embd) + double(eps));
            const double nk = 1.0 / std::sqrt(sk / double(n_embd) + double(eps));
            double dot_sum = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                const double xv = double(in.x[size_t((t * hc + s) * n_embd + i)]) * nx;
                const double kv =
                    (double(in.kv[size_t((t * (hc + 1) + s) * n_embd + i)]) + double(in.kv_b[size_t(s * n_embd + i)])) *
                    nk;
                dot_sum += xv * kv * double(in.gate[size_t(s * n_embd + i)]);
            }
            const double dot = dot_sum * inv_sqrt;
            const double mag = std::sqrt(std::max(std::abs(dot), 1e-6));
            double sgn = 0.0;
            if (ignore_sign)
                sgn = 0.0;
            else if (dot < 0.0)
                sgn = -1.0;
            else if (dot > 0.0)
                sgn = 1.0;
            else
                sgn = zero_sign_is_positive ? 1.0 : 0.0;
            gate_val[size_t(s)] = 1.0 / (1.0 + std::exp(-(sgn * mag)));
        }

        double sv = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) {
            const double v =
                double(in.kv[size_t((t * (hc + 1) + hc) * n_embd + i)]) + double(in.kv_b[size_t(hc * n_embd + i)]);
            sv += v * v;
        }
        const double nv = 1.0 / std::sqrt(sv / double(n_embd) + double(eps));

        for (int64_t s = 0; s < hc; ++s) {
            for (int64_t i = 0; i < n_embd; ++i) {
                const size_t idx = size_t((t * hc + s) * n_embd + i);
                const double v = (double(in.kv[size_t((t * (hc + 1) + hc) * n_embd + i)]) +
                                  double(in.kv_b[size_t(hc * n_embd + i)])) *
                                 nv;
                const double signal = v * double(in.pre_gamma[size_t(i)]);
                const double scale = gate_val[size_t(s)] + double(in.hc_scale[size_t(s * n_embd + i)]);
                out[idx] = float(double(in.x[idx]) + signal * scale * any);
            }
        }
    }
}

std::vector<float> run_norm_mask(const std::vector<float>& rows, const std::vector<float>& lookup_norm,
                                 const std::vector<float>& valid, int64_t n_cols, int64_t head_dim, int64_t n_tokens,
                                 float eps, const gpu::Stream& stream) {
    auto d_rows = upload(rows, stream);
    auto d_lookup = upload(lookup_norm, stream);
    auto d_valid = upload(valid, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, std::max<size_t>(rows.size(), 1) * sizeof(float)));
    kernels::engram_norm_mask(as<float>(d_rows.data()), as<float>(d_lookup.data()), as<float>(d_valid.data()),
                              as<float>(d_out.data()), n_cols, head_dim, n_tokens, eps, stream.get());
    return download<float>(d_out, rows.size(), stream);
}

std::vector<float> run_fuse(const FuseInputs& in, int64_t hc, int64_t n_embd, int64_t n_cols, int64_t n_tokens,
                            float eps, const gpu::Stream& stream) {
    auto d_x = upload(in.x, stream);
    auto d_kv = upload(in.kv, stream);
    auto d_kv_b = upload(in.kv_b, stream);
    auto d_gate = upload(in.gate, stream);
    auto d_pre_gamma = upload(in.pre_gamma, stream);
    auto d_hc_scale = upload(in.hc_scale, stream);
    auto d_valid = upload(in.valid, stream);
    kernels::engram_fuse_apply(as<float>(d_x.data()), as<float>(d_kv.data()), as<float>(d_kv_b.data()),
                               as<float>(d_gate.data()), as<float>(d_pre_gamma.data()), as<float>(d_hc_scale.data()),
                               as<float>(d_valid.data()), hc, n_embd, n_cols, n_tokens, eps, stream.get());
    return download<float>(d_x, in.x.size(), stream);
}

FuseInputs random_fuse_inputs(int64_t hc, int64_t n_embd, int64_t n_cols, int64_t n_tokens, uint64_t seed) {
    FuseInputs in;
    in.x = random_floats(size_t(n_tokens * hc * n_embd), seed + 1);
    in.kv = random_floats(size_t(n_tokens * (hc + 1) * n_embd), seed + 2);
    in.kv_b = random_floats(size_t((hc + 1) * n_embd), seed + 3);
    in.gate = random_floats(size_t(hc * n_embd), seed + 4);
    in.pre_gamma = random_floats(size_t(n_embd), seed + 5);
    in.hc_scale = random_floats(size_t(hc * n_embd), seed + 6);
    in.valid.assign(size_t(n_tokens * n_cols), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        if (t % 4 == 3) {
            // all-zero valid token (only when T allows both masked and unmasked tokens)
            continue;
        }
        for (int64_t c = 0; c < n_cols; ++c)
            in.valid[size_t(t * n_cols + c)] = ((t * 5 + c * 3) % 7 == 0) ? 0.0f : 1.0f;
        bool any = false;
        for (int64_t c = 0; c < n_cols; ++c)
            any = any || in.valid[size_t(t * n_cols + c)] != 0.0f;
        if (!any)
            in.valid[size_t(t * n_cols)] = 1.0f;
    }
    return in;
}

} // namespace

TEST_CASE("engram kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::engram_norm_mask(nullptr, nullptr, nullptr, nullptr, 16, 768, 0, kEngramEps, stream.get());
    kernels::engram_fuse_apply(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4, 3072, 16, 0,
                               kEngramEps, stream.get());
    stream.sync();
}

TEST_CASE("engram_norm_mask matches CPU fp64 reference across shapes and masks") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_cols;
        int64_t head_dim;
        int64_t T;
        float eps;
    };
    const Case cases[] = {
        {16, 768, 1, kEngramEps}, {16, 768, 7, kEngramEps}, {16, 768, 3, 1e-5f},     {3, 33, 5, kEngramEps},
        {1, 13, 4, kEngramEps},   {5, 64, 3, kEngramEps},   {20, 96, 2, kEngramEps}, {4, 32, 2, 1e-3f},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_cols);
        CAPTURE(c.head_dim);
        CAPTURE(c.T);
        CAPTURE(c.eps);
        auto rows = random_floats(size_t(c.T * c.n_cols * c.head_dim), uint64_t(c.n_cols * 17 + c.head_dim * 3 + c.T));
        auto lookup = random_floats(size_t(c.n_cols * c.head_dim), uint64_t(c.n_cols * 29 + c.head_dim + c.T));
        std::vector<float> valid(size_t(c.T * c.n_cols));
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t col = 0; col < c.n_cols; ++col)
                valid[size_t(t * c.n_cols + col)] = ((t + col) % 4 == 0) ? 0.0f : 1.0f;
        // Include a fractional valid value to check direct multiplication.
        valid[0] = 0.5f;

        const auto got = run_norm_mask(rows, lookup, valid, c.n_cols, c.head_dim, c.T, c.eps, stream);
        std::vector<float> ref;
        engram_norm_mask_ref(rows, lookup, valid, c.n_cols, c.head_dim, c.T, c.eps, ref);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);
    }
}

TEST_CASE("engram_norm_mask uses the supplied epsilon with 1.1920929e-7f sensitivity") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_cols = 4;
    constexpr int64_t head_dim = 128;
    constexpr int64_t T = 4;
    auto rows = random_floats(size_t(T * n_cols * head_dim), 7231);
    for (float& v : rows)
        v *= 1e-4f; // mean square is well below the model epsilon
    auto lookup = random_floats(size_t(n_cols * head_dim), 7232);
    std::vector<float> valid(size_t(T * n_cols), 1.0f);
    valid[5] = 0.0f;

    const auto got_eps = run_norm_mask(rows, lookup, valid, n_cols, head_dim, T, kEngramEps, stream);
    std::vector<float> ref_eps;
    engram_norm_mask_ref(rows, lookup, valid, n_cols, head_dim, T, kEngramEps, ref_eps);
    const ErrorMetrics m = compare_f32(got_eps, ref_eps);
    CHECK(m.rel_rms < 1e-5);
    CHECK(m.max_abs < 1e-5);

    // Different epsilons change the result, so the value is not hardcoded.
    const auto got_large = run_norm_mask(rows, lookup, valid, n_cols, head_dim, T, 1e-5f, stream);
    const auto got_zero = run_norm_mask(rows, lookup, valid, n_cols, head_dim, T, 0.0f, stream);
    CHECK(compare_f32(got_eps, got_large).max_abs > 1e-3);
    CHECK(compare_f32(got_eps, got_zero).max_abs > 1e-3);
}

TEST_CASE("engram_norm_mask Q8_1Out copy is bit-identical to quantize_row_q8_1") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_cols;
        int64_t head_dim;
        int64_t T;
    };
    const Case cases[] = {
        {16, 768, 1}, {16, 768, 3}, {4, 32, 2}, {2, 16, 5}, {5, 32, 7},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_cols);
        CAPTURE(c.head_dim);
        CAPTURE(c.T);
        const int64_t width = c.n_cols * c.head_dim;
        auto rows = random_floats(size_t(c.T * width), uint64_t(width + c.T * 7));
        auto lookup = random_floats(size_t(width), uint64_t(width * 3 + c.T + 1));
        std::vector<float> valid(size_t(c.T * c.n_cols));
        for (size_t i = 0; i < valid.size(); ++i)
            valid[i] = (i % 3 == 1) ? 0.0f : 1.0f;

        auto d_rows = upload(rows, stream);
        auto d_lookup = upload(lookup, stream);
        auto d_valid = upload(valid, stream);
        const size_t q8_bytes = kernels::q8_1_bytes(width, c.T);

        auto d_out_fused = must(gpu::DeviceBuffer::create(0, size_t(c.T * width) * sizeof(float)));
        auto d_q_fused = must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 1)));
        // Sentinel over the whole padded layout: missing tail blocks (width < 512) must not match by accident.
        gpu::memset_async(d_q_fused.data(), 0xFF, q8_bytes, stream);
        kernels::engram_norm_mask(as<float>(d_rows.data()), as<float>(d_lookup.data()), as<float>(d_valid.data()),
                                  as<float>(d_out_fused.data()), c.n_cols, c.head_dim, c.T, kEngramEps, stream.get(),
                                  {d_q_fused.data(), width});

        auto d_out_ref = must(gpu::DeviceBuffer::create(0, size_t(c.T * width) * sizeof(float)));
        kernels::engram_norm_mask(as<float>(d_rows.data()), as<float>(d_lookup.data()), as<float>(d_valid.data()),
                                  as<float>(d_out_ref.data()), c.n_cols, c.head_dim, c.T, kEngramEps, stream.get());

        auto d_q_ref = must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 1)));
        gpu::memset_async(d_q_ref.data(), 0xFF, q8_bytes, stream);
        kernels::quantize_row_q8_1(as<float>(d_out_ref.data()), d_q_ref.data(), width, width, padded(width), c.T,
                                   stream.get());

        CHECK(compare_f32(download<float>(d_out_fused, size_t(c.T * width), stream),
                          download<float>(d_out_ref, size_t(c.T * width), stream))
                  .exact_mismatches == 0);
        check_q8_1_bytes(d_q_fused, d_q_ref, q8_bytes, stream);
    }
}

TEST_CASE("engram_fuse_apply matches CPU fp64 reference across shapes and streams") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t hc;
        int64_t n_embd;
        int64_t n_cols;
        int64_t T;
        float eps;
    };
    const Case cases[] = {
        {4, 3072, 16, 1, kEngramEps}, {4, 3072, 16, 7, kEngramEps}, {2, 130, 3, 5, kEngramEps},
        {8, 128, 4, 3, kEngramEps},   {4, 13, 2, 4, kEngramEps},    {1, 64, 1, 2, 1e-5f},
        {4, 256, 5, 6, kEngramEps},
    };
    for (const Case& c : cases) {
        CAPTURE(c.hc);
        CAPTURE(c.n_embd);
        CAPTURE(c.n_cols);
        CAPTURE(c.T);
        CAPTURE(c.eps);
        const FuseInputs in =
            random_fuse_inputs(c.hc, c.n_embd, c.n_cols, c.T, uint64_t(c.hc * 31 + c.n_embd * 7 + c.T));
        const auto got = run_fuse(in, c.hc, c.n_embd, c.n_cols, c.T, c.eps, stream);
        std::vector<float> ref;
        engram_fuse_apply_ref(in, c.hc, c.n_embd, c.n_cols, c.T, c.eps, ref);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);
    }
}

TEST_CASE("engram_fuse_apply uses the supplied epsilon with 1.1920929e-7f sensitivity") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t hc = 2;
    constexpr int64_t n_embd = 64;
    constexpr int64_t n_cols = 3;
    constexpr int64_t T = 3;
    FuseInputs in = random_fuse_inputs(hc, n_embd, n_cols, T, 8101);
    for (float& v : in.x)
        v *= 1e-4f;
    for (float& v : in.kv)
        v *= 1e-4f;
    for (float& v : in.kv_b)
        v *= 1e-4f;

    const auto got_eps = run_fuse(in, hc, n_embd, n_cols, T, kEngramEps, stream);
    std::vector<float> ref_eps;
    engram_fuse_apply_ref(in, hc, n_embd, n_cols, T, kEngramEps, ref_eps);
    const ErrorMetrics m = compare_f32(got_eps, ref_eps);
    CHECK(m.rel_rms < 1e-5);
    CHECK(m.max_abs < 1e-5);

    const auto got_large = run_fuse(in, hc, n_embd, n_cols, T, 1e-5f, stream);
    const auto got_zero = run_fuse(in, hc, n_embd, n_cols, T, 0.0f, stream);
    CHECK(compare_f32(got_eps, got_large).max_abs > 1e-2);
    CHECK(compare_f32(got_eps, got_zero).max_abs > 1e-2);
}

TEST_CASE("engram_fuse_apply applies copysign at dot 0 and signs nonzero dots") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("dot == 0 uses +sqrt(1e-6)") {
        // The kernel accumulates dot from +0.0f, so an exact-zero sum is +0.0f; a deterministic -0.0f dot cannot
        // be produced by this path (IEEE round-to-nearest cancels to +0.0f). The sign branch uses `dot < 0.0f`,
        // which matches ggml's step(-dot) (+1 for both zeros); the negative-dot subcase below covers the -1 branch.
        constexpr int64_t hc = 2;
        constexpr int64_t n_embd = 8;
        constexpr int64_t n_cols = 2;
        constexpr int64_t T = 2;
        FuseInputs in;
        in.x.assign(size_t(T * hc * n_embd), 0.0f);
        in.kv = random_floats(size_t(T * (hc + 1) * n_embd), 9111);
        in.kv_b.assign(size_t((hc + 1) * n_embd), 0.0f);
        in.gate = random_floats(size_t(hc * n_embd), 9112);
        in.pre_gamma.assign(size_t(n_embd), 4.0f);
        in.hc_scale.assign(size_t(hc * n_embd), 0.0f);
        in.valid.assign(size_t(T * n_cols), 1.0f);

        const auto got = run_fuse(in, hc, n_embd, n_cols, T, kEngramEps, stream);
        std::vector<float> ref_pos, ref_zero, ref_ignore;
        engram_fuse_apply_ref(in, hc, n_embd, n_cols, T, kEngramEps, ref_pos, true);
        engram_fuse_apply_ref(in, hc, n_embd, n_cols, T, kEngramEps, ref_zero, false);
        engram_fuse_apply_ref(in, hc, n_embd, n_cols, T, kEngramEps, ref_ignore, true, true);
        const ErrorMetrics m = compare_f32(got, ref_pos);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);
        CHECK(compare_f32(got, ref_zero).max_abs > 1e-4);
        CHECK(compare_f32(got, ref_ignore).max_abs > 1e-4);
        CHECK(compare_f32(got, in.x).max_abs > 1e-3);
    }

    SUBCASE("positive and negative dots choose opposite signs") {
        constexpr int64_t hc = 2;
        constexpr int64_t n_embd = 8;
        constexpr int64_t n_cols = 2;
        constexpr int64_t T = 2;
        FuseInputs in;
        in.x.assign(size_t(T * hc * n_embd), 1.0f);
        in.kv.assign(size_t(T * (hc + 1) * n_embd), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t i = 0; i < n_embd; ++i) {
                // key stream 0 positive, key stream 1 negative; value 3.
                in.kv[size_t((t * (hc + 1) + 0) * n_embd + i)] = 2.0f;
                in.kv[size_t((t * (hc + 1) + 1) * n_embd + i)] = -2.0f;
                in.kv[size_t((t * (hc + 1) + 2) * n_embd + i)] = 3.0f;
            }
        }
        in.kv_b.assign(size_t((hc + 1) * n_embd), 0.0f);
        in.gate.assign(size_t(hc * n_embd), 1.0f);
        in.pre_gamma.assign(size_t(n_embd), 1.0f);
        in.hc_scale.assign(size_t(hc * n_embd), 0.0f);
        in.valid.assign(size_t(T * n_cols), 1.0f);

        const auto got = run_fuse(in, hc, n_embd, n_cols, T, kEngramEps, stream);
        std::vector<float> ref;
        engram_fuse_apply_ref(in, hc, n_embd, n_cols, T, kEngramEps, ref, true);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);

        // Expected per-stream gates: dot = +/-8/sqrt(8) = +/-2.828, mag = sqrt(2.828) = 1.682, gate =
        // sigmoid(sign*mag). normalized value = 1, pre_gamma = 1, hc_scale = 0, so delta == gate.
        const double mag = std::sqrt(8.0 / std::sqrt(8.0));
        const float expect0 = float(1.0 + 1.0 / (1.0 + std::exp(-mag)));
        const float expect1 = float(1.0 + 1.0 / (1.0 + std::exp(mag)));
        const float wrong1 = float(1.0 + 1.0 / (1.0 + std::exp(-mag)));
        for (int64_t t = 0; t < T; ++t) {
            const float v0 = got[size_t((t * hc + 0) * n_embd)];
            const float v1 = got[size_t((t * hc + 1) * n_embd)];
            CHECK(std::abs(v0 - expect0) < 1e-5f);
            CHECK(std::abs(v1 - expect1) < 1e-5f);
            CHECK(std::abs(v1 - wrong1) > 1e-2f);
            CHECK(v0 > v1);
        }
    }
}

TEST_CASE("engram_fuse_apply zeroes the whole delta when any_valid is zero with nonzero bias") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t hc = 3;
    constexpr int64_t n_embd = 64;
    constexpr int64_t n_cols = 3;
    constexpr int64_t T = 6;
    FuseInputs in = random_fuse_inputs(hc, n_embd, n_cols, T, 10101);
    // Large nonzero biases still must not change tokens whose valid mask has no positive sum.
    for (float& v : in.kv_b)
        v = 5.0f * (v < 0.0f ? -1.0f : 1.0f);
    in.valid.assign(size_t(T * n_cols), 0.0f);
    in.valid[size_t(1 * n_cols + 0)] = 1.0f;
    in.valid[size_t(2 * n_cols + 1)] = -1.0f;
    in.valid[size_t(3 * n_cols + 0)] = 0.5f;
    in.valid[size_t(3 * n_cols + 1)] = -0.5f;
    in.valid[size_t(4 * n_cols + 2)] = 1.0f;

    const auto got = run_fuse(in, hc, n_embd, n_cols, T, kEngramEps, stream);
    std::vector<float> ref;
    engram_fuse_apply_ref(in, hc, n_embd, n_cols, T, kEngramEps, ref);
    const ErrorMetrics m = compare_f32(got, ref);
    CHECK(m.rel_rms < 1e-5);
    CHECK(m.max_abs < 1e-5);

    const int64_t valid_tokens[] = {1, 4};
    for (int64_t t = 0; t < T; ++t) {
        bool is_valid = false;
        for (int64_t vt : valid_tokens)
            is_valid = is_valid || vt == t;
        const size_t base = size_t(t * hc * n_embd);
        const size_t n = size_t(hc * n_embd);
        if (!is_valid) {
            for (size_t i = 0; i < n; ++i)
                REQUIRE(std::memcmp(&got[base + i], &in.x[base + i], sizeof(float)) == 0);
        } else {
            CHECK(compare_f32(std::vector<float>(got.begin() + base, got.begin() + base + n),
                              std::vector<float>(in.x.begin() + base, in.x.begin() + base + n))
                      .max_abs > 1e-3);
        }
    }
}

TEST_CASE("engram_fuse_apply applies nonzero kv bias to key/value and hc_scale") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t hc = 4;
    constexpr int64_t n_embd = 128;
    constexpr int64_t n_cols = 5;
    constexpr int64_t T = 3;
    FuseInputs base = random_fuse_inputs(hc, n_embd, n_cols, T, 11101);
    for (float& v : base.valid)
        v = 1.0f;
    base.kv_b.assign(size_t((hc + 1) * n_embd), 0.0f);
    base.hc_scale.assign(size_t(hc * n_embd), 0.0f);

    // Baseline has zero bias and scale; it must match the reference.
    const auto got_base = run_fuse(base, hc, n_embd, n_cols, T, kEngramEps, stream);
    std::vector<float> ref_base;
    engram_fuse_apply_ref(base, hc, n_embd, n_cols, T, kEngramEps, ref_base);
    CHECK(compare_f32(got_base, ref_base).rel_rms < 1e-5);

    // Bias in the value stream only.
    FuseInputs value_bias = base;
    auto bias = random_floats(size_t((hc + 1) * n_embd), 11102);
    for (int64_t i = 0; i < n_embd; ++i)
        value_bias.kv_b[size_t(hc * n_embd + i)] = bias[size_t(hc * n_embd + i)];
    const auto got_value_bias = run_fuse(value_bias, hc, n_embd, n_cols, T, kEngramEps, stream);
    std::vector<float> ref_value_bias;
    engram_fuse_apply_ref(value_bias, hc, n_embd, n_cols, T, kEngramEps, ref_value_bias);
    CHECK(compare_f32(got_value_bias, ref_value_bias).rel_rms < 1e-5);
    CHECK(compare_f32(got_value_bias, got_base).max_abs > 1e-3);

    // Bias in key stream 0 only changes the dot/gate path.
    FuseInputs key_bias = base;
    for (int64_t i = 0; i < n_embd; ++i)
        key_bias.kv_b[size_t(i)] = bias[size_t(i)];
    const auto got_key_bias = run_fuse(key_bias, hc, n_embd, n_cols, T, kEngramEps, stream);
    std::vector<float> ref_key_bias;
    engram_fuse_apply_ref(key_bias, hc, n_embd, n_cols, T, kEngramEps, ref_key_bias);
    CHECK(compare_f32(got_key_bias, ref_key_bias).rel_rms < 1e-5);
    CHECK(compare_f32(got_key_bias, got_base).max_abs > 1e-4);

    // Nonzero hc_scale.
    FuseInputs scaled = base;
    scaled.hc_scale = random_floats(size_t(hc * n_embd), 11103);
    const auto got_scaled = run_fuse(scaled, hc, n_embd, n_cols, T, kEngramEps, stream);
    std::vector<float> ref_scaled;
    engram_fuse_apply_ref(scaled, hc, n_embd, n_cols, T, kEngramEps, ref_scaled);
    CHECK(compare_f32(got_scaled, ref_scaled).rel_rms < 1e-5);
    CHECK(compare_f32(got_scaled, got_base).max_abs > 1e-3);
}

TEST_CASE("engram kernels are capturable and replayable in a CUDA graph") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t T = 3;
    constexpr int64_t n_cols = 4;
    constexpr int64_t head_dim = 64;
    constexpr int64_t hc = 4;
    constexpr int64_t n_embd = 128;
    const int64_t width = n_cols * head_dim;

    auto rows = random_floats(size_t(T * width), 12001);
    auto lookup = random_floats(size_t(width), 12002);
    auto valid = random_floats(size_t(T * n_cols), 12003);
    for (float& v : valid)
        v = v > 0.0f ? 1.0f : 0.0f;
    valid[0] = 1.0f;
    FuseInputs fuse = random_fuse_inputs(hc, n_embd, n_cols, T, 12004);
    for (float& v : fuse.valid)
        v = v > 0.0f ? 1.0f : 0.0f;
    fuse.valid[0] = 1.0f;

    auto d_rows = upload(rows, stream);
    auto d_lookup = upload(lookup, stream);
    auto d_valid = upload(valid, stream);
    auto d_kv = upload(fuse.kv, stream);
    auto d_kv_b = upload(fuse.kv_b, stream);
    auto d_gate = upload(fuse.gate, stream);
    auto d_pre_gamma = upload(fuse.pre_gamma, stream);
    auto d_hc_scale = upload(fuse.hc_scale, stream);
    auto d_fuse_valid = upload(fuse.valid, stream);
    const size_t q8_bytes = kernels::q8_1_bytes(width, T);

    auto run_chain = [&](gpu::DeviceBuffer& d_x, gpu::DeviceBuffer& d_norm, gpu::DeviceBuffer& d_q) {
        kernels::engram_norm_mask(as<float>(d_rows.data()), as<float>(d_lookup.data()), as<float>(d_valid.data()),
                                  as<float>(d_norm.data()), n_cols, head_dim, T, kEngramEps, stream.get(),
                                  {d_q.data(), width});
        kernels::engram_fuse_apply(as<float>(d_x.data()), as<float>(d_kv.data()), as<float>(d_kv_b.data()),
                                   as<float>(d_gate.data()), as<float>(d_pre_gamma.data()),
                                   as<float>(d_hc_scale.data()), as<float>(d_fuse_valid.data()), hc, n_embd, n_cols, T,
                                   kEngramEps, stream.get());
    };
    auto make_outputs = [&] {
        struct Out {
            gpu::DeviceBuffer x, norm, q8;
        };
        return Out{upload(fuse.x, stream), must(gpu::DeviceBuffer::create(0, size_t(T * width) * sizeof(float))),
                   must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 1)))};
    };

    auto eager = make_outputs();
    gpu::memset_async(eager.q8.data(), 0, q8_bytes, stream);
    run_chain(eager.x, eager.norm, eager.q8);
    const auto x_eager = download<float>(eager.x, fuse.x.size(), stream);
    const auto norm_eager = download<float>(eager.norm, size_t(T * width), stream);
    const auto q8_eager = download_bytes(eager.q8, q8_bytes, stream);

    auto graph_out = make_outputs();
    gpu::memset_async(graph_out.q8.data(), 0, q8_bytes, stream);
    gpu::Graph::begin_capture(stream);
    run_chain(graph_out.x, graph_out.norm, graph_out.q8);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    graph.launch(stream, 1);

    CHECK(compare_f32(download<float>(graph_out.x, fuse.x.size(), stream), x_eager).exact_mismatches == 0);
    CHECK(compare_f32(download<float>(graph_out.norm, size_t(T * width), stream), norm_eager).exact_mismatches == 0);
    CHECK(download_bytes(graph_out.q8, q8_bytes, stream) == q8_eager);

    // Replay after restoring x to its initial values.
    gpu::copy_async(graph_out.x.data(), fuse.x.data(), fuse.x.size() * sizeof(float), stream);
    graph.launch(stream, 1);
    CHECK(compare_f32(download<float>(graph_out.x, fuse.x.size(), stream), x_eager).exact_mismatches == 0);
    CHECK(compare_f32(download<float>(graph_out.norm, size_t(T * width), stream), norm_eager).exact_mismatches == 0);
    CHECK(download_bytes(graph_out.q8, q8_bytes, stream) == q8_eager);
}
