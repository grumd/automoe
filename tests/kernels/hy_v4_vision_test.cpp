// Unit/GPU tests for Hy4.1-flash vision kernels: exact erf GELU, align_corners=false bilinear pos-embed resize
// (write and add_inplace), conv2x2 spatial gather (including GEMM parity against direct 2D convolution in GGUF
// [kw, kh, C_in, C_out] layout), and image_newline column append.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/hy_v4_vision.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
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

struct Err {
    double rel_rms = 0;
    double max_abs = 0;
};

Err compare(const std::vector<float>& got, const std::vector<float>& want) {
    REQUIRE(got.size() == want.size());
    double num = 0, den = 0, max_abs = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(want[i]);
        num += d * d;
        den += double(want[i]) * double(want[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    return {std::sqrt(num / std::max(den, 1e-30)), max_abs};
}

std::vector<float> gelu_erf_ref(const std::vector<float>& x) {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = double(x[i]);
        out[i] = float(0.5 * v * (1.0 + std::erf(v * kInvSqrt2)));
    }
    return out;
}

std::vector<float> pos_embed_resize_ref(const std::vector<float>& table, int64_t n_grid, int64_t n_embd, int64_t ph,
                                        int64_t pw, const std::vector<float>* base) {
    std::vector<float> out(size_t(ph * pw * n_embd));
    const double sx = (double(pw) + 0.1) / double(n_grid);
    const double sy = (double(ph) + 0.1) / double(n_grid);
    for (int64_t y = 0; y < ph; ++y) {
        const double fy = (double(y) + 0.5) / sy - 0.5;
        const int64_t y0 = std::clamp<int64_t>(int64_t(std::floor(fy)), 0, n_grid - 1);
        const int64_t y1 = std::clamp<int64_t>(y0 + 1, 0, n_grid - 1);
        const double wy1 = std::clamp(fy - double(y0), 0.0, 1.0);
        const double wy0 = 1.0 - wy1;
        for (int64_t x = 0; x < pw; ++x) {
            const double fx = (double(x) + 0.5) / sx - 0.5;
            const int64_t x0 = std::clamp<int64_t>(int64_t(std::floor(fx)), 0, n_grid - 1);
            const int64_t x1 = std::clamp<int64_t>(x0 + 1, 0, n_grid - 1);
            const double wx1 = std::clamp(fx - double(x0), 0.0, 1.0);
            const double wx0 = 1.0 - wx1;
            const double w00 = wy0 * wx0;
            const double w01 = wy0 * wx1;
            const double w10 = wy1 * wx0;
            const double w11 = wy1 * wx1;
            for (int64_t c = 0; c < n_embd; ++c) {
                const double s00 = table[size_t((y0 * n_grid + x0) * n_embd + c)];
                const double s01 = table[size_t((y0 * n_grid + x1) * n_embd + c)];
                const double s10 = table[size_t((y1 * n_grid + x0) * n_embd + c)];
                const double s11 = table[size_t((y1 * n_grid + x1) * n_embd + c)];
                const double v = w00 * s00 + w01 * s01 + w10 * s10 + w11 * s11;
                const size_t idx = size_t((y * pw + x) * n_embd + c);
                out[idx] = float(base ? (double((*base)[idx]) + v) : v);
            }
        }
    }
    return out;
}

std::vector<float> direct_conv2d_ref(const std::vector<float>& x, const std::vector<float>& weight_gguf, int64_t ph,
                                     int64_t pw, int64_t c_in, int64_t c_out, int64_t merge) {
    // x: [ph, pw, c_in]
    // weight_gguf: GGUF [kw=merge, kh=merge, c_in, c_out], C-order [c_out, c_in, kh, kw]
    const int64_t oh = ph / merge;
    const int64_t ow = pw / merge;
    std::vector<float> out(size_t(oh * ow * c_out));
    for (int64_t oy = 0; oy < oh; ++oy) {
        for (int64_t ox = 0; ox < ow; ++ox) {
            for (int64_t oc = 0; oc < c_out; ++oc) {
                double acc = 0.0;
                for (int64_t ic = 0; ic < c_in; ++ic) {
                    for (int64_t dy = 0; dy < merge; ++dy) {
                        for (int64_t dx = 0; dx < merge; ++dx) {
                            const int64_t w_idx = ((oc * c_in + ic) * merge + dy) * merge + dx;
                            const int64_t x_idx = ((oy * merge + dy) * pw + (ox * merge + dx)) * c_in + ic;
                            acc += double(x[size_t(x_idx)]) * double(weight_gguf[size_t(w_idx)]);
                        }
                    }
                }
                out[size_t((oy * ow + ox) * c_out + oc)] = float(acc);
            }
        }
    }
    return out;
}

std::vector<float> append_newline_ref(const std::vector<float>& x, const std::vector<float>& nl, int64_t oh, int64_t ow,
                                      int64_t dim) {
    std::vector<float> out(size_t(oh * (ow + 1) * dim));
    for (int64_t y = 0; y < oh; ++y) {
        for (int64_t ox = 0; ox < ow; ++ox) {
            for (int64_t c = 0; c < dim; ++c)
                out[size_t((y * (ow + 1) + ox) * dim + c)] = x[size_t((y * ow + ox) * dim + c)];
        }
        for (int64_t c = 0; c < dim; ++c)
            out[size_t((y * (ow + 1) + ow) * dim + c)] = nl[size_t(c)];
    }
    return out;
}

} // namespace

TEST_CASE("hy_v4 vision kernels handle zero sizes cleanly") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));
    kernels::hy_v4_gelu_erf(nullptr, nullptr, 0, stream.get());
    kernels::hy_v4_pos_embed_resize(nullptr, 2, 16, 0, 4, nullptr, false, stream.get());
    kernels::hy_v4_pos_embed_resize(nullptr, 2, 16, 4, 0, nullptr, true, stream.get());
    kernels::hy_v4_conv2x2_gather(nullptr, nullptr, 0, 4, 16, 2, stream.get());
    kernels::hy_v4_conv2x2_gather(nullptr, nullptr, 4, 4, 0, 2, stream.get());
    kernels::hy_v4_append_newline(nullptr, nullptr, nullptr, 0, 4, 16, stream.get());
    kernels::hy_v4_append_newline(nullptr, nullptr, nullptr, 4, 0, 16, stream.get());
    stream.sync();
}

TEST_CASE("hy_v4_gelu_erf matches fp64 reference and runs in place") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    for (const int64_t n : {int64_t(1), int64_t(17), int64_t(256), int64_t(4099)}) {
        CAPTURE(n);
        std::vector<float> x = random_floats(size_t(n), uint64_t(n) + 11);
        for (float& v : x)
            v *= 4.0f;
        const std::vector<float> want = gelu_erf_ref(x);

        auto d_x = upload(x, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n) * sizeof(float)));
        kernels::hy_v4_gelu_erf(as<float>(d_x.data()), as<float>(d_out.data()), n, stream.get());
        const Err e = compare(download<float>(d_out, size_t(n), stream), want);
        CHECK(e.rel_rms <= 1e-6);
        CHECK(e.max_abs <= 1e-5);

        // in place
        kernels::hy_v4_gelu_erf(as<float>(d_x.data()), as<float>(d_x.data()), n, stream.get());
        const Err ei = compare(download<float>(d_x, size_t(n), stream), want);
        CHECK(ei.rel_rms <= 1e-6);
        CHECK(ei.max_abs <= 1e-5);
    }
}

TEST_CASE("hy_v4_pos_embed_resize matches fp64 bilinear reference for write and add_inplace") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_grid, n_embd, ph, pw;
    };
    for (const Case c :
         {Case{1, 16, 1, 1}, {1, 32, 3, 5}, {4, 19, 4, 4}, {8, 64, 6, 10}, {16, 300, 12, 20}, {27, 128, 36, 18}}) {
        CAPTURE(c.n_grid);
        CAPTURE(c.n_embd);
        CAPTURE(c.ph);
        CAPTURE(c.pw);
        const std::vector<float> table = random_floats(size_t(c.n_grid * c.n_grid * c.n_embd), uint64_t(c.n_grid) + 31);
        const std::vector<float> base = random_floats(size_t(c.ph * c.pw * c.n_embd), uint64_t(c.pw) + 57);
        auto d_table = upload(table, stream);

        auto d_out = must(gpu::DeviceBuffer::create(0, base.size() * sizeof(float)));
        kernels::hy_v4_pos_embed_resize(as<float>(d_table.data()), c.n_grid, c.n_embd, c.ph, c.pw,
                                        as<float>(d_out.data()), false, stream.get());
        const Err ew = compare(download<float>(d_out, base.size(), stream),
                               pos_embed_resize_ref(table, c.n_grid, c.n_embd, c.ph, c.pw, nullptr));
        CHECK(ew.rel_rms <= 5e-6);
        CHECK(ew.max_abs <= 1e-5);

        auto d_add = upload(base, stream);
        kernels::hy_v4_pos_embed_resize(as<float>(d_table.data()), c.n_grid, c.n_embd, c.ph, c.pw,
                                        as<float>(d_add.data()), true, stream.get());
        const Err ea = compare(download<float>(d_add, base.size(), stream),
                               pos_embed_resize_ref(table, c.n_grid, c.n_embd, c.ph, c.pw, &base));
        CHECK(ea.rel_rms <= 5e-6);
        CHECK(ea.max_abs <= 1e-5);
    }
}

TEST_CASE("hy_v4_conv2x2_gather + GEMM matches direct 2D conv in GGUF [kw, kh, C_in, C_out] layout") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t ph, pw, c_in, c_out, merge;
    };
    for (const Case c : {Case{2, 2, 8, 16, 2}, {4, 6, 16, 31, 2}, {6, 4, 64, 48, 2}, {6, 9, 16, 12, 3}}) {
        CAPTURE(c.ph);
        CAPTURE(c.pw);
        CAPTURE(c.c_in);
        CAPTURE(c.c_out);
        CAPTURE(c.merge);
        const int64_t oh = c.ph / c.merge;
        const int64_t ow = c.pw / c.merge;
        const int64_t k = c.c_in * c.merge * c.merge;
        const std::vector<float> x = random_floats(size_t(c.ph * c.pw * c.c_in), uint64_t(c.c_in) + 7);
        const std::vector<float> w = random_floats(size_t(c.c_out * k), uint64_t(c.c_out) + 19);

        auto d_x = upload(x, stream);
        auto d_w = upload(w, stream);
        auto d_gathered = must(gpu::DeviceBuffer::create(0, size_t(oh * ow * k) * sizeof(float)));
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(oh * ow * c.c_out) * sizeof(float)));

        kernels::hy_v4_conv2x2_gather(as<float>(d_x.data()), as<float>(d_gathered.data()), c.ph, c.pw, c.c_in, c.merge,
                                      stream.get());
        kernels::WeightView w_view{d_w.data(), QuantType::F32, k, c.c_out, size_t(k) * sizeof(float)};
        const size_t ws_bytes = kernels::matmul_workspace_bytes(QuantType::F32, k, oh * ow);
        auto ws_buf = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 16)));
        kernels::matmul(w_view, as<float>(d_gathered.data()), as<float>(d_out.data()), oh * ow,
                        {ws_buf.data(), ws_bytes}, stream.get());

        const std::vector<float> want = direct_conv2d_ref(x, w, c.ph, c.pw, c.c_in, c.c_out, c.merge);
        const Err e = compare(download<float>(d_out, want.size(), stream), want);
        CHECK(e.rel_rms <= 1e-5);
    }
}

TEST_CASE("hy_v4_append_newline copies rows and appends image_newline column") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t oh, ow, dim;
    };
    for (const Case c : {Case{1, 1, 7}, {3, 5, 256}, {7, 4, 300}}) {
        CAPTURE(c.oh);
        CAPTURE(c.ow);
        CAPTURE(c.dim);
        const std::vector<float> x = random_floats(size_t(c.oh * c.ow * c.dim), uint64_t(c.oh) + 41);
        const std::vector<float> nl = random_floats(size_t(c.dim), uint64_t(c.dim) + 73);
        const std::vector<float> want = append_newline_ref(x, nl, c.oh, c.ow, c.dim);

        auto d_x = upload(x, stream);
        auto d_nl = upload(nl, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, want.size() * sizeof(float)));
        kernels::hy_v4_append_newline(as<float>(d_x.data()), as<float>(d_nl.data()), as<float>(d_out.data()), c.oh,
                                      c.ow, c.dim, stream.get());
        CHECK(download<float>(d_out, want.size(), stream) == want);
    }
}
