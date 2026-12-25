// Unit/GPU tests for the DFly2.1 speculative-decoding kernels:
// - dfly_norm_concat vs FP32/FP64 CPU reference (aligned/vectorized & unaligned/scalar shapes, nullable weights)
// - dfly_fuse012_add vs CPU reference (fuse012 vs slot0 mode, width = 1, 2, 3, 8, slots >= 3 untouched)
// - dfly_build_sparse_pos vs CPU reference (captured top-k with invalid/OOB entries, truncation, dense fallback)
// - dfly_scale_f32 & dfly_add_f32 vs CPU reference (vectorized & scalar lengths)
// - dfly_confidence_score vs CPU reference (with/without lc_low, with/without bias)

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dfly.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <doctest.h>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr float kDflyEps = 1e-5f;

struct ErrorMetrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

ErrorMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs};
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

void dfly_norm_concat_ref(const std::vector<float>& a, const std::vector<float>* w_a, const std::vector<float>& b,
                          const std::vector<float>* w_b, int64_t n_rows, int64_t dim, float eps,
                          std::vector<float>& out) {
    out.assign(size_t(n_rows * 2 * dim), 0.0f);
    for (int64_t r = 0; r < n_rows; ++r) {
        auto norm_half = [&](const std::vector<float>& x, const std::vector<float>* w, size_t dst_off) {
            double ss = 0.0;
            for (int64_t d = 0; d < dim; ++d) {
                const double v = double(x[size_t(r * dim + d)]);
                ss += v * v;
            }
            const double scale = 1.0 / std::sqrt(ss / double(dim) + double(eps));
            for (int64_t d = 0; d < dim; ++d) {
                const double gw = (w != nullptr) ? double((*w)[size_t(d)]) : 1.0;
                out[dst_off + size_t(d)] = float(double(x[size_t(r * dim + d)]) * scale * gw);
            }
        };
        norm_half(a, w_a, size_t(r * 2 * dim));
        norm_half(b, w_b, size_t(r * 2 * dim + dim));
    }
}

void dfly_fuse012_add_ref(std::vector<float>& blocks, const std::vector<float>& fused, const std::vector<float>& gate,
                          const std::vector<float>* gate1, const std::vector<float>* gate2, int64_t width,
                          int64_t dim) {
    if (width <= 0)
        return;
    for (int64_t d = 0; d < dim; ++d) {
        const float f = fused[size_t(d)];
        blocks[size_t(d)] += gate[size_t(d)] * f;
        if (gate1 != nullptr && width > 1)
            blocks[size_t(dim + d)] += (*gate1)[size_t(d)] * f;
        if (gate2 != nullptr && width > 2)
            blocks[size_t(2 * dim + d)] += (*gate2)[size_t(d)] * f;
    }
}

std::vector<int32_t> dfly_build_sparse_pos_ref(const std::vector<int32_t>* captured_topk, int32_t n_captured,
                                               int32_t n_done, int32_t width, int32_t out_stride) {
    std::vector<int32_t> out(size_t(width) * size_t(out_stride), -1);
    for (int32_t s = 0; s < width; ++s) {
        int32_t* row = out.data() + size_t(s) * size_t(out_stride);
        const int32_t n_self = s + 1;
        const int32_t max_hist = std::max<int32_t>(0, out_stride - n_self);
        int32_t pos = 0;
        if (captured_topk != nullptr && n_captured > 0) {
            for (int32_t i = 0; i < n_captured && pos < max_hist; ++i) {
                const int32_t p = (*captured_topk)[size_t(i)];
                if (p >= 0 && p < n_done)
                    row[pos++] = p;
            }
        } else {
            const int32_t hist = std::min<int32_t>(n_done, max_hist);
            for (int32_t i = 0; i < hist; ++i)
                row[pos++] = i;
        }
        for (int32_t k = 0; k < n_self && pos < out_stride; ++k)
            row[pos++] = n_done + k;
        while (pos < out_stride)
            row[pos++] = -1;
    }
    return out;
}

float dfly_confidence_score_ref(const std::vector<float>& hidden, const std::vector<float>* lc_low,
                                const std::vector<float>& weight, const float* bias) {
    double acc = 0.0;
    for (size_t i = 0; i < hidden.size(); ++i)
        acc += double(hidden[i]) * double(weight[i]);
    if (lc_low != nullptr && !lc_low->empty()) {
        for (size_t j = 0; j < lc_low->size(); ++j)
            acc += double((*lc_low)[j]) * double(weight[hidden.size() + j]);
    }
    if (bias != nullptr)
        acc += double(*bias);
    return float(1.0 / (1.0 + std::exp(-acc)));
}

} // namespace

TEST_CASE("dfly kernels handle zero-size inputs cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::dfly_norm_concat(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 3072, kDflyEps, stream.get());
    kernels::dfly_fuse012_add(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 3072, stream.get());
    kernels::dfly_build_sparse_pos(nullptr, 0, 16, 0, 64, nullptr, stream.get());
    kernels::dfly_scale_f32(nullptr, nullptr, 0, 0, stream.get());
    kernels::dfly_add_f32(nullptr, nullptr, 0, stream.get());
    stream.sync();
}

TEST_CASE("dfly_norm_concat matches CPU reference across shapes and weights") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_rows;
        int64_t dim;
        float eps;
        bool use_wa;
        bool use_wb;
    };
    const Case cases[] = {
        {1, 3072, kDflyEps, true, true},   {4, 3072, kDflyEps, true, true},
        {3, 128, 1e-6f, true, true},       {5, 33, kDflyEps, true, true},
        {2, 64, kDflyEps, false, true},    {2, 65, kDflyEps, true, false},
        {3, 17, 1e-4f, false, false},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_rows);
        CAPTURE(c.dim);
        CAPTURE(c.eps);
        const auto a = random_floats(size_t(c.n_rows * c.dim), uint64_t(c.n_rows * 17 + c.dim * 3 + 1));
        const auto b = random_floats(size_t(c.n_rows * c.dim), uint64_t(c.n_rows * 19 + c.dim * 5 + 2));
        const auto wa = random_floats(size_t(c.dim), uint64_t(c.dim * 7 + 3));
        const auto wb = random_floats(size_t(c.dim), uint64_t(c.dim * 11 + 4));

        auto d_a = upload(a, stream);
        auto d_b = upload(b, stream);
        auto d_wa = upload(wa, stream);
        auto d_wb = upload(wb, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(c.n_rows * 2 * c.dim) * sizeof(float)));

        kernels::dfly_norm_concat(as<float>(d_a.data()), c.use_wa ? as<float>(d_wa.data()) : nullptr,
                                  as<float>(d_b.data()), c.use_wb ? as<float>(d_wb.data()) : nullptr,
                                  as<float>(d_out.data()), c.n_rows, c.dim, c.eps, stream.get());

        const auto got = download<float>(d_out, size_t(c.n_rows * 2 * c.dim), stream);
        std::vector<float> ref;
        dfly_norm_concat_ref(a, c.use_wa ? &wa : nullptr, b, c.use_wb ? &wb : nullptr, c.n_rows, c.dim, c.eps, ref);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);
    }
}

TEST_CASE("dfly_fuse012_add matches CPU reference in fuse012 and slot0 modes") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const int64_t widths[] = {1, 2, 3, 8};
    const int64_t dims[] = {3072, 128, 37};

    for (int64_t width : widths) {
        for (int64_t dim : dims) {
            for (int mode = 0; mode < 2; ++mode) {
                const bool fuse012 = (mode == 0);
                CAPTURE(width);
                CAPTURE(dim);
                CAPTURE(fuse012);

                const auto init_blocks =
                    random_floats(size_t(width * dim), uint64_t(width * 101 + dim * 7 + mode + 1));
                const auto fused = random_floats(size_t(dim), uint64_t(dim * 13 + 2));
                const auto gate = random_floats(size_t(dim), uint64_t(dim * 17 + 3));
                const auto gate1 = random_floats(size_t(dim), uint64_t(dim * 19 + 4));
                const auto gate2 = random_floats(size_t(dim), uint64_t(dim * 23 + 5));

                auto d_blocks = upload(init_blocks, stream);
                auto d_fused = upload(fused, stream);
                auto d_gate = upload(gate, stream);
                auto d_gate1 = upload(gate1, stream);
                auto d_gate2 = upload(gate2, stream);

                kernels::dfly_fuse012_add(as<float>(d_blocks.data()), as<float>(d_fused.data()),
                                          as<float>(d_gate.data()), fuse012 ? as<float>(d_gate1.data()) : nullptr,
                                          fuse012 ? as<float>(d_gate2.data()) : nullptr, width, dim, stream.get());

                const auto got = download<float>(d_blocks, size_t(width * dim), stream);
                auto ref = init_blocks;
                dfly_fuse012_add_ref(ref, fused, gate, fuse012 ? &gate1 : nullptr, fuse012 ? &gate2 : nullptr, width,
                                     dim);
                const ErrorMetrics m = compare_f32(got, ref);
                CHECK(m.rel_rms < 1e-5);
                CHECK(m.max_abs < 1e-5);

                // Verify slots >= 3 (and slots >= 1 in slot0 mode) are completely untouched.
                const int64_t first_untouched = fuse012 ? 3 : 1;
                for (int64_t s = first_untouched; s < width; ++s) {
                    for (int64_t d = 0; d < dim; ++d) {
                        const size_t idx = size_t(s * dim + d);
                        REQUIRE(got[idx] == init_blocks[idx]);
                    }
                }
            }
        }
    }
}

TEST_CASE("dfly_build_sparse_pos matches CPU reference for captured top-k and dense fallback") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("captured top-k with invalid and out-of-range entries") {
        // Exercise multi-chunk compaction (> 256 entries), negative entries, and >= n_done entries.
        const int32_t n_done = 5000;
        const int32_t n_captured = 700;
        std::vector<int32_t> captured(static_cast<size_t>(n_captured));
        for (int32_t i = 0; i < n_captured; ++i) {
            if (i % 7 == 0)
                captured[size_t(i)] = -1;
            else if (i % 11 == 0)
                captured[size_t(i)] = n_done + (i % 5); // >= n_done, must be skipped
            else
                captured[size_t(i)] = (i * 17) % n_done;
        }
        auto d_cap = upload(captured, stream);

        for (int32_t width : {1, 2, 3, 8}) {
            for (int32_t out_stride : {1024, 600, 16, 4}) {
                CAPTURE(width);
                CAPTURE(out_stride);
                auto d_out = must(gpu::DeviceBuffer::create(0, size_t(width * out_stride) * sizeof(int32_t)));
                gpu::memset_async(d_out.data(), 0x55, size_t(width * out_stride) * sizeof(int32_t), stream);

                kernels::dfly_build_sparse_pos(as<int32_t>(d_cap.data()), n_captured, n_done, width, out_stride,
                                               as<int32_t>(d_out.data()), stream.get());

                const auto got = download<int32_t>(d_out, size_t(width * out_stride), stream);
                const auto ref = dfly_build_sparse_pos_ref(&captured, n_captured, n_done, width, out_stride);
                CHECK(got == ref);
            }
        }
    }

    SUBCASE("dense fallback when captured_topk is nullptr or n_captured == 0") {
        for (int32_t width : {1, 2, 3, 8}) {
            for (int32_t n_done : {0, 5, 32, 300}) {
                for (int32_t out_stride : {512, 20, 4}) {
                    CAPTURE(width);
                    CAPTURE(n_done);
                    CAPTURE(out_stride);
                    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(width * out_stride) * sizeof(int32_t)));
                    gpu::memset_async(d_out.data(), 0x55, size_t(width * out_stride) * sizeof(int32_t), stream);

                    kernels::dfly_build_sparse_pos(nullptr, 0, n_done, width, out_stride, as<int32_t>(d_out.data()),
                                                   stream.get());

                    const auto got = download<int32_t>(d_out, size_t(width * out_stride), stream);
                    const auto ref = dfly_build_sparse_pos_ref(nullptr, 0, n_done, width, out_stride);
                    CHECK(got == ref);
                }
            }
        }
    }
}

TEST_CASE("dfly_scale_f32 and dfly_add_f32 match CPU reference") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const std::vector<float> scales = {0.25f, -1.5f, 2.0f, 0.75f, 1.125f, -0.5f, 3.0f};
    auto d_scales = upload(scales, stream);

    for (int64_t n : {1, 13, 128, 131, 4096, 131072}) {
        CAPTURE(n);
        const auto x = random_floats(size_t(n), uint64_t(n * 7 + 1));
        const auto y = random_floats(size_t(n), uint64_t(n * 11 + 2));
        const int32_t slot = int32_t(n % int64_t(scales.size()));

        auto d_x = upload(x, stream);
        kernels::dfly_scale_f32(as<float>(d_x.data()), as<float>(d_scales.data()), slot, n, stream.get());
        const auto got_scale = download<float>(d_x, size_t(n), stream);

        std::vector<float> ref_scale(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            ref_scale[size_t(i)] = x[size_t(i)] * scales[size_t(slot)];
        const ErrorMetrics ms = compare_f32(got_scale, ref_scale);
        CHECK(ms.rel_rms < 1e-5);
        CHECK(ms.max_abs < 1e-5);

        auto d_dst = upload(x, stream);
        auto d_src = upload(y, stream);
        kernels::dfly_add_f32(as<float>(d_dst.data()), as<float>(d_src.data()), n, stream.get());
        const auto got_add = download<float>(d_dst, size_t(n), stream);

        std::vector<float> ref_add(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            ref_add[size_t(i)] = x[size_t(i)] + y[size_t(i)];
        const ErrorMetrics ma = compare_f32(got_add, ref_add);
        CHECK(ma.rel_rms < 1e-5);
        CHECK(ma.max_abs < 1e-5);
    }
}

TEST_CASE("dfly_confidence_score matches CPU reference with and without lc_low and bias") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t hidden_dim;
        int64_t lc_rank;
        bool use_lc;
        bool use_bias;
        float bias_val;
    };
    const Case cases[] = {
        {3072, 128, true, true, 0.35f},   {3072, 128, true, false, 0.0f},
        {3072, 0, false, true, -0.75f},   {3072, 128, false, false, 0.0f},
        {37, 13, true, true, 1.25f},      {128, 64, true, true, -2.5f},
    };
    for (const Case& c : cases) {
        CAPTURE(c.hidden_dim);
        CAPTURE(c.lc_rank);
        CAPTURE(c.use_lc);
        CAPTURE(c.use_bias);

        auto hidden = random_floats(size_t(c.hidden_dim), uint64_t(c.hidden_dim * 3 + 1));
        auto lc_low = random_floats(size_t(std::max<int64_t>(c.lc_rank, 1)), uint64_t(c.lc_rank * 5 + 2));
        const int64_t w_dim = c.hidden_dim + (c.use_lc ? c.lc_rank : 0);
        auto weight = random_floats(size_t(w_dim), uint64_t(w_dim * 7 + 3));
        // Scale inputs down so dot product stays in the non-saturated sigmoid region.
        const float scale = 1.0f / std::sqrt(float(w_dim));
        for (float& v : weight)
            v *= scale;
        const std::vector<float> bias = {c.bias_val};

        auto d_hidden = upload(hidden, stream);
        auto d_lc = upload(lc_low, stream);
        auto d_weight = upload(weight, stream);
        auto d_bias = upload(bias, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, sizeof(float)));

        kernels::dfly_confidence_score(as<float>(d_hidden.data()), c.hidden_dim,
                                       c.use_lc ? as<float>(d_lc.data()) : nullptr, c.use_lc ? c.lc_rank : 0,
                                       as<float>(d_weight.data()), c.use_bias ? as<float>(d_bias.data()) : nullptr,
                                       as<float>(d_out.data()), stream.get());

        const auto got = download<float>(d_out, 1, stream);
        const float ref =
            dfly_confidence_score_ref(hidden, c.use_lc ? &lc_low : nullptr, weight, c.use_bias ? &c.bias_val : nullptr);
        const ErrorMetrics m = compare_f32(got, {ref});
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);
    }
}
