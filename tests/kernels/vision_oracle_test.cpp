// The vision-tower kernels against ggml at c59af87cb on its CUDA backend where ggml has the op (layer_norm,
// tanh GELU, vision RoPE, flash attention, F16 matmul, the two-conv patch embed on the reference's
// F16 path) and against an fp64 CPU reference where it does not (the learned position resize) or where the op is fp32
// in this engine by design (attention). The patch conv's f16 accumulation cannot reproduce cuBLAS's order, so its
// exact-integer case pins the gather order, the tiling and the epilogue, and the ggml cases pin the arithmetic class.


#include "../gpu/gpu_test.h"
#include "../support/bf16.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/pixtral_vision.h"
#include "kernels/arch/vision.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace am;
using am::test::must;

namespace {

struct Err {
    double rel_rms = 0;
    double max_abs = 0;
    size_t bit_diffs = 0;
};

Err compare(const std::vector<float>& got, const std::vector<float>& want) {
    REQUIRE(got.size() == want.size());
    double num = 0, den = 0, max_abs = 0;
    size_t bit = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(want[i]);
        num += d * d;
        den += double(want[i]) * double(want[i]);
        max_abs = std::max(max_abs, std::abs(d));
        bit += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
    }
    return {std::sqrt(num / std::max(den, 1e-30)), max_abs, bit};
}

struct Summary {
    struct Row {
        std::string op;
        Err worst;
        size_t bit_diffs = 0;
        int cases = 0;
    };
    std::vector<Row> rows;

    void add(const std::string& op, const Err& e) {
        auto it = std::find_if(rows.begin(), rows.end(), [&](const Row& r) { return r.op == op; });
        if (it == rows.end())
            it = rows.insert(rows.end(), Row{op, {}, 0, 0});
        it->worst.rel_rms = std::max(it->worst.rel_rms, e.rel_rms);
        it->worst.max_abs = std::max(it->worst.max_abs, e.max_abs);
        it->bit_diffs += e.bit_diffs;
        it->cases += 1;
    }
    void print() const {
        std::printf("%-22s %6s %12s %12s %10s\n", "op", "cases", "max rel-RMS", "max abs", "bit diffs");
        for (const Row& r : rows)
            std::printf("%-22s %6d %12.3e %12.3e %10zu\n", r.op.c_str(), r.cases, r.worst.rel_rms, r.worst.max_abs,
                        r.bit_diffs);
    }
};

struct Device {
    gpu::Stream stream;
    Device() : stream(must(gpu::Stream::create(0))) {
        gpu::set_device(0);
        must(kernels::init());
        must(kernels::arch_init());
    }
};

Device& device() {
    static Device d;
    return d;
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

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = std::bit_cast<uint16_t>(__float2half_rn(v[i]));
    return r;
}

constexpr float kVisionEps = 1e-6f;

// ---------------------------------------------------------------------------------------------------------------------
// fp64 CPU references

// The patch vector of token t, rounded to F16 as ggml's im2col writes its columns and as our gather does.
std::vector<double> gather_patch(const std::vector<float>& raw, int64_t nx, int64_t ny, int patch, int64_t t) {
    const int64_t w = nx * patch, h = ny * patch;
    const int64_t y = t / nx, x = t % nx;
    std::vector<double> v(size_t(3 * patch * patch));
    for (int ic = 0; ic < 3; ++ic)
        for (int kh = 0; kh < patch; ++kh)
            for (int kw = 0; kw < patch; ++kw)
                v[size_t((ic * patch + kh) * patch + kw)] = double(__half2float(
                    __float2half_rn(raw[size_t((ic * h + y * patch + kh) * w + x * patch + kw)])));
    return v;
}

double f16_value(uint16_t bits) {
    return double(__half2float(std::bit_cast<__half>(bits)));
}

// The reference path in fp64 over the F16 kernels and columns: each temporal conv is one dot product rounded to f16
// (the reference's CUBLAS_COMPUTE_16F output), the two are summed and the bias added in f32. When every value is a
// small integer this is exact and pins the gather order, the tiling and the epilogue bit for bit.
std::vector<float> patch_embed_ref(const std::vector<float>& raw, const std::vector<uint16_t>& w0,
                                   const std::vector<uint16_t>& w1, const std::vector<float>& bias, int64_t nx,
                                   int64_t ny, int patch, int64_t n_out, std::span<const int64_t> tokens) {
    const int64_t n_in = 3 * patch * patch;
    std::vector<float> out(tokens.size() * size_t(n_out));
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::vector<double> v = gather_patch(raw, nx, ny, patch, tokens[i]);
        for (int64_t o = 0; o < n_out; ++o) {
            double acc0 = 0.0, acc1 = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                acc0 += f16_value(w0[size_t(o * n_in + k)]) * v[size_t(k)];
                acc1 += f16_value(w1[size_t(o * n_in + k)]) * v[size_t(k)];
            }
            out[i * size_t(n_out) + size_t(o)] =
                float(double(bias[size_t(o)]) + double(float(acc0)) + double(float(acc1)));
        }
    }
    return out;
}

// Small integers in [-range, range] that F16 represents exactly, so the f16 accumulation in patch_embed is exact.
std::vector<float> random_ints(size_t n, uint64_t seed, int range) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> dist(-range, range);
    std::vector<float> v(n);
    for (float& x : v)
        x = float(dist(rng));
    return v;
}

std::vector<float> pos_resize_ref(const std::vector<float>& pos, int64_t grid, int64_t nx, int64_t ny, int64_t n_embd) {
    std::vector<float> out(size_t(nx * ny * n_embd));
    // The coordinate arithmetic is fp32 by definition (ggml_interpolate on the CPU); only the interpolation is fp64.
    const auto axis = [&](int64_t i, int64_t out_n, int64_t in_n) {
        const float sf = out_n > 1 && in_n > 1 ? float(out_n - 1) / float(in_n - 1) : float(out_n) / float(in_n);
        const double v = double(float(i) / sf);
        int64_t v0 = int64_t(std::floor(v)), v1 = v0 + 1;
        v0 = std::max<int64_t>(0, std::min<int64_t>(v0, in_n - 1));
        v1 = std::max<int64_t>(0, std::min<int64_t>(v1, in_n - 1));
        const double d = std::max(0.0, std::min(v - double(v0), 1.0));
        return std::array<double, 3>{double(v0), double(v1), d};
    };
    for (int64_t oy = 0; oy < ny; ++oy) {
        const auto [y0, y1, dy] = axis(oy, ny, grid);
        for (int64_t ox = 0; ox < nx; ++ox) {
            const auto [x0, x1, dx] = axis(ox, nx, grid);
            const int64_t t = oy * nx + ox;
            for (int64_t c = 0; c < n_embd; ++c) {
                const auto at = [&](double yy, double xx) {
                    return double(pos[size_t((int64_t(yy) * grid + int64_t(xx)) * n_embd + c)]);
                };
                const double a = at(y0, x0), b = at(y0, x1), cc = at(y1, x0), d = at(y1, x1);
                out[size_t(t * n_embd + c)] =
                    float(a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy);
            }
        }
    }
    return out;
}

// Row (t, h) of full attention in fp64.
std::vector<float> attention_row_ref(const std::vector<float>& q, const std::vector<float>& k,
                                     const std::vector<float>& v, int64_t n_heads, int64_t head_dim, int64_t t,
                                     int64_t h, float scale, int64_t n_ref_tokens) {
    std::vector<double> scores(static_cast<size_t>(n_ref_tokens));
    double mx = -1e300;
    for (int64_t j = 0; j < n_ref_tokens; ++j) {
        double acc = 0;
        for (int64_t d = 0; d < head_dim; ++d)
            acc += double(q[size_t((t * n_heads + h) * head_dim + d)]) *
                   double(k[size_t((j * n_heads + h) * head_dim + d)]);
        scores[size_t(j)] = acc * double(scale);
        mx = std::max(mx, scores[size_t(j)]);
    }
    double l = 0;
    std::vector<double> sums(static_cast<size_t>(head_dim), 0.0);
    for (int64_t j = 0; j < n_ref_tokens; ++j) {
        const double p = std::exp(scores[size_t(j)] - mx);
        l += p;
        for (int64_t d = 0; d < head_dim; ++d)
            sums[size_t(d)] += p * double(v[size_t((j * n_heads + h) * head_dim + d)]);
    }
    std::vector<float> out(static_cast<size_t>(head_dim));
    for (int64_t d = 0; d < head_dim; ++d)
        out[size_t(d)] = float(sums[size_t(d)] / l);
    return out;
}

} // namespace

TEST_CASE("vision layer_norm and tanh GELU match ggml") {
    Device& dev = device();
    Summary summary;

    SUBCASE("layer_norm") {
        struct Case {
            int64_t n_cols, n_rows;
        };
        for (const Case c : {Case{1152, 1}, {1152, 7}, {1152, 512}, {1152, 4096}, {130, 513}, {4608, 1008}}) {
            CAPTURE(c.n_cols);
            CAPTURE(c.n_rows);
            uint64_t seed = 100 + uint64_t(c.n_cols);
            const std::vector<float> x = test::random_floats(size_t(c.n_cols * c.n_rows), seed++);
            const std::vector<float> w = test::random_floats(size_t(c.n_cols), seed++);
            const std::vector<float> b = test::random_floats(size_t(c.n_cols), seed++);
            auto d_x = upload(x, dev.stream);
            auto d_w = upload(w, dev.stream);
            auto d_b = upload(b, dev.stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::layer_norm(test::as<float>(d_x.data()), test::as<float>(d_w.data()), test::as<float>(d_b.data()),
                                test::as<float>(d_out.data()), c.n_rows, c.n_cols, kVisionEps, dev.stream.get());
            const std::vector<float> got = download<float>(d_out, x.size(), dev.stream);

            const oracle::Input in[] = {{GGML_TYPE_F32, {c.n_cols, c.n_rows, 1, 1}, x.data()},
                                        {GGML_TYPE_F32, {c.n_cols, 1, 1, 1}, w.data()},
                                        {GGML_TYPE_F32, {c.n_cols, 1, 1, 1}, b.data()}};
            const std::vector<float> want = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, t[0], kVisionEps), t[1]), t[2]);
            });
            const Err e = compare(got, want);
            summary.add("layer_norm", e);
            CHECK(e.rel_rms <= 1e-6);
            CHECK(e.max_abs <= 1e-5);
        }
        // bias == nullptr
        const std::vector<float> x = test::random_floats(size_t(1152 * 33), 7);
        const std::vector<float> w = test::random_floats(1152, 8);
        auto d_x = upload(x, dev.stream);
        auto d_w = upload(w, dev.stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        kernels::layer_norm(test::as<float>(d_x.data()), test::as<float>(d_w.data()), nullptr,
                            test::as<float>(d_out.data()), 33, 1152, kVisionEps, dev.stream.get());
        const oracle::Input in[] = {{GGML_TYPE_F32, {1152, 33, 1, 1}, x.data()},
                                    {GGML_TYPE_F32, {1152, 1, 1, 1}, w.data()}};
        const std::vector<float> want = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_mul(ctx, ggml_norm(ctx, t[0], kVisionEps), t[1]);
        });
        const Err e = compare(download<float>(d_out, x.size(), dev.stream), want);
        summary.add("layer_norm no bias", e);
        CHECK(e.rel_rms <= 1e-6);
    }

    SUBCASE("tanh GELU") {
        for (const int64_t n : {int64_t(1), int64_t(7), int64_t(3), int64_t(1152) * 512, int64_t(4304) * 64 + 3}) {
            CAPTURE(n);
            // Span the whole curve, including the saturated ends where the tanh saturates.
            std::vector<float> x(static_cast<size_t>(n), 0.0f);
            std::mt19937_64 rng(static_cast<uint64_t>(n));
            std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
            for (float& v : x)
                v = dist(rng);
            auto d_x = upload(x, dev.stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::gelu_tanh(test::as<float>(d_x.data()), test::as<float>(d_out.data()), n, dev.stream.get());
            const oracle::Input in[] = {{GGML_TYPE_F32, {n, 1, 1, 1}, x.data()}};
            const std::vector<float> want = oracle::run(
                in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) { return ggml_gelu(ctx, t[0]); });
            const Err e = compare(download<float>(d_out, x.size(), dev.stream), want);
            summary.add("gelu_tanh", e);
            CHECK(e.rel_rms <= 1e-6);
            CHECK(e.bit_diffs == 0); // the same formula, libdevice tanhf and fast-math flags as ggml's kernel
        }
    }
    summary.print();
}

TEST_CASE("vision RoPE matches ggml rope_multi with GGML_ROPE_TYPE_VISION") {
    Device& dev = device();
    Summary summary;
    struct Case {
        int64_t n_tokens, n_heads, head_dim;
    };
    for (const Case c : {Case{1, 16, 72}, {7, 16, 72}, {100, 1, 72}, {512, 16, 72}, {33, 3, 64}, {5, 2, 128}}) {
        CAPTURE(c.n_tokens);
        CAPTURE(c.n_heads);
        CAPTURE(c.head_dim);
        const int64_t d = c.head_dim;
        const std::vector<float> x = test::random_floats(size_t(c.n_tokens * c.n_heads * d), uint64_t(d));
        // The preprocessor's layout: y positions, then x positions, then the same pair again (2D M-RoPE planes).
        std::vector<int32_t> pos(size_t(4 * c.n_tokens));
        for (int64_t t = 0; t < c.n_tokens; ++t) {
            pos[size_t(t)] = int32_t(t / 13);
            pos[size_t(c.n_tokens + t)] = int32_t(t % 13);
            pos[size_t(2 * c.n_tokens + t)] = pos[size_t(t)];
            pos[size_t(3 * c.n_tokens + t)] = pos[size_t(c.n_tokens + t)];
        }
        auto d_x = upload(x, dev.stream);
        auto d_pos = upload(pos, dev.stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        kernels::rope_vision(test::as<float>(d_x.data()), test::as<int32_t>(d_pos.data()),
                             test::as<float>(d_out.data()), c.n_tokens, c.n_heads, d, d / 2, d / 4, 10000.0f,
                             dev.stream.get());
        const std::vector<float> got = download<float>(d_out, x.size(), dev.stream);

        const oracle::Input in[] = {{GGML_TYPE_F32, {d, c.n_heads, c.n_tokens, 1}, x.data()},
                                    {GGML_TYPE_I32, {4 * c.n_tokens, 1, 1, 1}, pos.data()}};
        const std::vector<float> want = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            int sections[4] = {int(d / 4), int(d / 4), int(d / 4), int(d / 4)};
            return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(d / 2), sections, GGML_ROPE_TYPE_VISION, 32768,
                                   10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        });
        const Err e = compare(got, want);
        summary.add("rope_vision", e);
        CHECK(e.rel_rms <= 1e-6);
        CHECK(e.bit_diffs == 0);
    }
    summary.print();
}

TEST_CASE("vision patch embed matches an fp64 reference and ggml's two convs") {
    Device& dev = device();
    Summary summary;

    const auto all_tokens = [](int64_t n) {
        std::vector<int64_t> t(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            t[size_t(i)] = i;
        return t;
    };
    // The production path: pack the two kernels from the file's type to F16, gather F16 columns, run the two F16 GEMMs,
    // sum and add the bias.
    const auto run = [&](const std::vector<float>& raw, const std::vector<float>& w0, const std::vector<float>& w1,
                         const std::vector<float>& bias, QuantType kernel_type, int64_t nx, int64_t ny,
                         int64_t patch, int64_t n_out) {
        const int64_t n_in = 3 * patch * patch, n_tokens = nx * ny;
        const auto kernel = [&](const std::vector<float>& w) {
            auto buf = kernel_type == QuantType::F16 ? upload(to_f16(w), dev.stream) : upload(w, dev.stream);
            return buf;
        };
        const auto d_w0 = kernel(w0), d_w1 = kernel(w1);
        auto p_w0 = must(gpu::DeviceBuffer::create(0, size_t(n_in * n_out) * sizeof(__half)));
        auto p_w1 = must(gpu::DeviceBuffer::create(0, size_t(n_in * n_out) * sizeof(__half)));
        kernels::patch_embed_pack(kernel_type, d_w0.data(), test::as<__half>(p_w0.data()), n_in * n_out,
                                  dev.stream.get());
        kernels::patch_embed_pack(kernel_type, d_w1.data(), test::as<__half>(p_w1.data()), n_in * n_out,
                                  dev.stream.get());
        auto d_raw = upload(raw, dev.stream);
        auto d_bias = upload(bias, dev.stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * n_out) * sizeof(float)));
        auto ws = must(gpu::DeviceBuffer::create(0, kernels::patch_embed_workspace_bytes(patch, n_tokens, n_out)));
        kernels::patch_embed(test::as<float>(d_raw.data()), test::as<__half>(p_w0.data()),
                             test::as<__half>(p_w1.data()), test::as<float>(d_bias.data()),
                             test::as<float>(d_out.data()), nx, ny, patch, n_out, {ws.data(), ws.bytes()},
                             dev.stream.get());
        return download<float>(d_out, size_t(n_tokens * n_out), dev.stream);
    };

    SUBCASE("small integers are bit-exact (gather order, tiling, the two-conv epilogue)") {
        constexpr int64_t kPatch = 16, kNx = 9, kNy = 7, kNOut = 1152;
        const int64_t n_in = 3 * kPatch * kPatch, n_tokens = kNx * kNy;
        // |product| <= 2 and 768 terms: every partial sum is an integer below 2048, exact in f16.
        const std::vector<float> w0 = random_ints(size_t(n_in * kNOut), 31, 1);
        const std::vector<float> w1 = random_ints(size_t(n_in * kNOut), 32, 1);
        const std::vector<float> bias = random_ints(size_t(kNOut), 33, 3);
        const std::vector<float> raw = random_ints(size_t(3 * kNx * kPatch * kNy * kPatch), 34, 2);
        const std::vector<uint16_t> w0h = to_f16(w0), w1h = to_f16(w1);
        const std::vector<float> got = run(raw, w0, w1, bias, QuantType::F32, kNx, kNy, kPatch, kNOut);
        const Err e = compare(got, patch_embed_ref(raw, w0h, w1h, bias, kNx, kNy, int(kPatch), kNOut,
                                                   all_tokens(n_tokens)));
        summary.add("patch_embed exact", e);
        CHECK(e.rel_rms == 0.0);
        CHECK(e.bit_diffs == 0);
    }

    SUBCASE("f32 kernels, ggml conv_2d + conv_2d + bias (the BF16 and Q8_0 projectors)") {
        constexpr int64_t kPatch = 16, kNx = 6, kNy = 4, kNOut = 1152;
        const int64_t n_in = 3 * kPatch * kPatch, n_tokens = kNx * kNy;
        const std::vector<float> w0 = test::random_floats(size_t(n_in * kNOut), 41);
        const std::vector<float> w1 = test::random_floats(size_t(n_in * kNOut), 42);
        const std::vector<float> bias = test::random_floats(size_t(kNOut), 43);
        const std::vector<float> raw = test::random_floats(size_t(3 * kNx * kPatch * kNy * kPatch), 44);
        const std::vector<float> got = run(raw, w0, w1, bias, QuantType::F32, kNx, kNy, kPatch, kNOut);

        // ggml: conv_2d (im2col into f16 + mul_mat) of both temporal halves on the same image, summed, plus the bias.
        const oracle::Input in[] = {{GGML_TYPE_F32, {kPatch, kPatch, 3, kNOut}, w0.data()},
                                    {GGML_TYPE_F32, {kPatch, kPatch, 3, kNOut}, w1.data()},
                                    {GGML_TYPE_F32, {kNx * kPatch, kNy * kPatch, 3, 1}, raw.data()},
                                    {GGML_TYPE_F32, {1, 1, kNOut, 1}, bias.data()}};
        const std::vector<float> conv = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* c = ggml_add(ctx, ggml_conv_2d(ctx, t[0], t[2], kPatch, kPatch, 0, 0, 1, 1),
                                      ggml_conv_2d(ctx, t[1], t[2], kPatch, kPatch, 0, 0, 1, 1));
            return ggml_add(ctx, c, t[3]);
        });
        // ggml's result is [nx, ny, n_out]; ours is [t = y * nx + x, n_out].
        std::vector<float> want(got.size());
        for (int64_t o = 0; o < kNOut; ++o)
            for (int64_t t = 0; t < n_tokens; ++t)
                want[size_t(t * kNOut + o)] = conv[size_t(o * n_tokens + t)];
        const Err e = compare(got, want);
        summary.add("patch_embed ggml f32", e);
        CHECK(e.rel_rms <= 2e-3);
    }

    SUBCASE("f16 kernels, ggml conv_2d + conv_2d + bias (the F16 projector)") {
        constexpr int64_t kPatch = 16, kNx = 6, kNy = 4, kNOut = 1152;
        const int64_t n_in = 3 * kPatch * kPatch, n_tokens = kNx * kNy;
        const std::vector<float> w0 = test::random_floats(size_t(n_in * kNOut), 41);
        const std::vector<float> w1 = test::random_floats(size_t(n_in * kNOut), 42);
        const std::vector<float> bias = test::random_floats(size_t(kNOut), 43);
        const std::vector<float> raw = test::random_floats(size_t(3 * kNx * kPatch * kNy * kPatch), 44);
        const std::vector<float> got = run(raw, w0, w1, bias, QuantType::F16, kNx, kNy, kPatch, kNOut);

        const std::vector<uint16_t> w0h = to_f16(w0), w1h = to_f16(w1);
        const oracle::Input in[] = {{GGML_TYPE_F16, {kPatch, kPatch, 3, kNOut}, w0h.data()},
                                    {GGML_TYPE_F16, {kPatch, kPatch, 3, kNOut}, w1h.data()},
                                    {GGML_TYPE_F32, {kNx * kPatch, kNy * kPatch, 3, 1}, raw.data()},
                                    {GGML_TYPE_F32, {1, 1, kNOut, 1}, bias.data()}};
        const std::vector<float> conv = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* c = ggml_add(ctx, ggml_conv_2d(ctx, t[0], t[2], kPatch, kPatch, 0, 0, 1, 1),
                                      ggml_conv_2d(ctx, t[1], t[2], kPatch, kPatch, 0, 0, 1, 1));
            return ggml_add(ctx, c, t[3]);
        });
        std::vector<float> want(got.size());
        for (int64_t o = 0; o < kNOut; ++o)
            for (int64_t t = 0; t < n_tokens; ++t)
                want[size_t(t * kNOut + o)] = conv[size_t(o * n_tokens + t)];
        const Err e = compare(got, want);
        summary.add("patch_embed ggml f16", e);
        CHECK(e.rel_rms <= 2e-3);
    }

    SUBCASE("one token and a short patch (kernel genericity)") {
        constexpr int64_t kPatch = 8, kNOut = 96;
        const int64_t n_in = 3 * kPatch * kPatch;
        const std::vector<float> w0 = random_ints(size_t(n_in * kNOut), 51, 1);
        const std::vector<float> w1 = random_ints(size_t(n_in * kNOut), 52, 1);
        const std::vector<float> bias = random_ints(size_t(kNOut), 53, 2);
        const std::vector<float> raw = random_ints(size_t(3 * 1 * kPatch * 3 * kPatch), 54, 2);
        const std::vector<uint16_t> w0h = to_f16(w0), w1h = to_f16(w1);
        const std::vector<float> got = run(raw, w0, w1, bias, QuantType::F32, 1, 3, kPatch, kNOut);
        const std::vector<int64_t> tokens{0, 1, 2};
        const Err e = compare(got, patch_embed_ref(raw, w0h, w1h, bias, 1, 3, int(kPatch), kNOut, tokens));
        summary.add("patch_embed patch 8", e);
        CHECK(e.rel_rms == 0.0);
        CHECK(e.bit_diffs == 0);
    }
    summary.print();
}

TEST_CASE("vision position-embedding resize matches an fp64 reference") {
    Device& dev = device();
    Summary summary;
    struct Case {
        int64_t grid, nx, ny, n_embd;
    };
    for (const Case c :
         {Case{48, 36, 36, 1152}, {48, 7, 13, 1152}, {48, 1, 1, 1152}, {48, 3, 1, 64}, {48, 48, 48, 64}}) {
        CAPTURE(c.nx);
        CAPTURE(c.ny);
        const std::vector<float> pos = test::random_floats(size_t(c.grid * c.grid * c.n_embd), uint64_t(c.n_embd));
        auto d_pos = upload(pos, dev.stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(c.nx * c.ny * c.n_embd) * sizeof(float)));
        kernels::position_embed_resize(test::as<float>(d_pos.data()), test::as<float>(d_out.data()), c.grid, c.nx, c.ny,
                                       c.n_embd, dev.stream.get());
        const std::vector<float> got = download<float>(d_out, size_t(c.nx * c.ny * c.n_embd), dev.stream);
        const Err e = compare(got, pos_resize_ref(pos, c.grid, c.nx, c.ny, c.n_embd));
        summary.add("pos_resize fp64", e);
        CHECK(e.rel_rms <= 1e-6);
        if (c.nx == c.grid && c.ny == c.grid)
            CHECK(e.bit_diffs == 0); // the identity resize lands exactly on the source
    }
    summary.print();
}

// The oracle build has ggml's flash attention off (GGML_CUDA_FA OFF in cmake/oracle.cmake), so attention's reference
// is the fp64 CPU implementation of softmax(q k^T scale) v rather than ggml_flash_attn_ext.
TEST_CASE("vision dense attention matches an fp64 reference") {
    Device& dev = device();
    Summary summary;
    struct Case {
        int64_t n_tokens, n_heads, head_dim;
    };

    SUBCASE("fp64 rows over every token") {
        for (const Case c : {Case{1, 16, 72}, {33, 2, 72}, {100, 1, 72}, {128, 16, 64}, {200, 3, 128}}) {
            CAPTURE(c.n_tokens);
            CAPTURE(c.n_heads);
            CAPTURE(c.head_dim);
            const float scale = 1.0f / std::sqrt(float(c.head_dim));
            const std::vector<float> q = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 61);
            const std::vector<float> k = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 62);
            const std::vector<float> v = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 63);
            auto d_q = upload(q, dev.stream);
            auto d_k = upload(k, dev.stream);
            auto d_v = upload(v, dev.stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
            kernels::attention_dense(test::as<float>(d_q.data()), test::as<float>(d_k.data()),
                                     test::as<float>(d_v.data()), test::as<float>(d_out.data()), c.n_tokens, c.n_heads,
                                     c.head_dim, scale, dev.stream.get());
            const std::vector<float> got = download<float>(d_out, q.size(), dev.stream);
            std::vector<float> want(q.size());
            for (int64_t t = 0; t < c.n_tokens; ++t)
                for (int64_t h = 0; h < c.n_heads; ++h) {
                    const std::vector<float> row =
                        attention_row_ref(q, k, v, c.n_heads, c.head_dim, t, h, scale, c.n_tokens);
                    std::copy(row.begin(), row.end(), want.begin() + std::ptrdiff_t((t * c.n_heads + h) * c.head_dim));
                }
            const Err e = compare(got, want);
            summary.add("attention fp64", e);
            CHECK(e.rel_rms <= 1e-6);
        }
    }

    SUBCASE("512 tokens x 16 heads") {
        // The tower's own geometry, every row in fp64.
        const Case c{512, 16, 72};
        const float scale = 1.0f / std::sqrt(float(c.head_dim));
        const std::vector<float> q = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 71);
        const std::vector<float> k = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 72);
        const std::vector<float> v = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 73);
        auto d_q = upload(q, dev.stream);
        auto d_k = upload(k, dev.stream);
        auto d_v = upload(v, dev.stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
        kernels::attention_dense(test::as<float>(d_q.data()), test::as<float>(d_k.data()), test::as<float>(d_v.data()),
                                 test::as<float>(d_out.data()), c.n_tokens, c.n_heads, c.head_dim, scale,
                                 dev.stream.get());
        const std::vector<float> got = download<float>(d_out, q.size(), dev.stream);
        std::vector<float> want(q.size());
        for (int64_t t = 0; t < c.n_tokens; ++t)
            for (int64_t h = 0; h < c.n_heads; ++h) {
                const std::vector<float> row =
                    attention_row_ref(q, k, v, c.n_heads, c.head_dim, t, h, scale, c.n_tokens);
                std::copy(row.begin(), row.end(), want.begin() + std::ptrdiff_t((t * c.n_heads + h) * c.head_dim));
            }
        const Err e = compare(got, want);
        summary.add("attention fp64 512x16", e);
        CHECK(e.rel_rms <= 1e-6);
    }

    SUBCASE("the largest supplied image: 16,224 patch tokens") {
        const Case c{16224, 16, 72};
        const float scale = 1.0f / std::sqrt(float(c.head_dim));
        const std::vector<float> q = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 81);
        const std::vector<float> k = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 82);
        const std::vector<float> v = test::random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 83);
        auto d_q = upload(q, dev.stream);
        auto d_k = upload(k, dev.stream);
        auto d_v = upload(v, dev.stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
        const auto t0 = std::chrono::steady_clock::now();
        kernels::attention_dense(test::as<float>(d_q.data()), test::as<float>(d_k.data()), test::as<float>(d_v.data()),
                                 test::as<float>(d_out.data()), c.n_tokens, c.n_heads, c.head_dim, scale,
                                 dev.stream.get());
        const std::vector<float> got = download<float>(d_out, q.size(), dev.stream);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[oracle] attention 16224 x 16 x 72: %.1f ms, no workspace, no host sync\n", seconds * 1e3);

        // Four rows in fp64; a full reference would be 16,224 rows of 16,224 keys.
        double worst = 0, worst_abs = 0;
        for (const int64_t h : {int64_t(0), int64_t(7), int64_t(15)}) {
            for (const int64_t t : {int64_t(0), int64_t(8111), int64_t(16223)}) {
                const std::vector<float> row =
                    attention_row_ref(q, k, v, c.n_heads, c.head_dim, t, h, scale, c.n_tokens);
                double num = 0, den = 0, mx = 0;
                for (int64_t d = 0; d < c.head_dim; ++d) {
                    const double diff =
                        double(got[size_t((t * c.n_heads + h) * c.head_dim + d)]) - double(row[size_t(d)]);
                    num += diff * diff;
                    den += double(row[size_t(d)]) * double(row[size_t(d)]);
                    mx = std::max(mx, std::abs(diff));
                }
                worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
                worst_abs = std::max(worst_abs, mx);
            }
        }
        std::printf("[oracle] attention 16224 sampled rows: rel_rms=%.3e max_abs=%.3e\n", worst, worst_abs);
        CHECK(worst <= 1e-6);
    }
    summary.print();
}

TEST_CASE("F16 float matmul matches ggml mul_mat") {
    Device& dev = device();
    Summary summary;
    struct Shape {
        int64_t n_in, n_out;
    };
    // The F16 mmproj's tower and merger shapes (the down projection's row is 4304 = 269 * 16, no tile multiple).
    for (const Shape s : {Shape{1152, 1152}, {1152, 3456}, {1152, 4304}, {4304, 1152}, {4608, 2048}, {4608, 4608}}) {
        uint64_t seed = 500 + uint64_t(s.n_in + s.n_out);
        const std::vector<float> wf = test::random_floats(size_t(s.n_in * s.n_out), seed++);
        const std::vector<uint16_t> w16 = to_f16(wf);
        auto d_w = upload(w16, dev.stream);
        const kernels::WeightView view{d_w.data(), QuantType::F16, s.n_in, s.n_out, size_t(s.n_in) * 2};

        for (const int64_t n_tokens : {int64_t(1), int64_t(7), int64_t(16), int64_t(17), int64_t(64), int64_t(512)}) {
            CAPTURE(s.n_in);
            CAPTURE(s.n_out);
            CAPTURE(n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            auto d_x = upload(x, dev.stream);
            auto d_y = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * s.n_out) * sizeof(float)));
            const size_t ws_bytes = kernels::matmul_workspace_bytes(QuantType::F16, s.n_in, n_tokens);
            auto ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 1)));
            kernels::matmul(view, test::as<float>(d_x.data()), test::as<float>(d_y.data()), n_tokens,
                            {ws.data(), ws.bytes()}, dev.stream.get());
            const std::vector<float> got = download<float>(d_y, size_t(n_tokens * s.n_out), dev.stream);

            // automoe accumulates in fp32 at every size; ask ggml for the same (PREC_F32) so the two are comparable.
            // ggml's default F16 cuBLAS path accumulates in f16 (CUBLAS_COMPUTE_16F), which is the less accurate of
            // the two and is reported below for information only.
            const oracle::Input in[] = {{GGML_TYPE_F16, {s.n_in, s.n_out, 1, 1}, w16.data()},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
            const std::vector<float> want = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                ggml_tensor* y = ggml_mul_mat(ctx, t[0], t[1]);
                ggml_prec_set_acc(y, GGML_PREC_F32);
                return y;
            });
            const Err e = compare(got, want);
            summary.add("f16 matmul fp32 acc", e);
            CHECK(e.rel_rms <= 2e-3);
            const std::vector<float> want_acc16 = oracle::run(
                in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) { return ggml_mul_mat(ctx, t[0], t[1]); });
            summary.add("f16 matmul ggml f16 acc", compare(got, want_acc16));
        }
    }
    summary.print();
}

TEST_CASE("pixtral patch embed and 2D RoPE match ggml") {
    Device& dev = device();
    Summary summary;

    SUBCASE("patch embed vs ggml conv_2d") {
        struct Case {
            int64_t patch, nx, ny, n_out;
        };
        for (const Case c : {Case{2, 3, 2, 32}, {14, 3, 2, 64}}) {
            CAPTURE(c.patch);
            CAPTURE(c.nx);
            CAPTURE(c.ny);
            const int64_t n_in = 3 * c.patch * c.patch, n_tokens = c.nx * c.ny;
            const std::vector<float> w = test::random_floats(size_t(n_in * c.n_out), 211);
            const std::vector<float> raw =
                test::random_floats(size_t(3 * c.nx * c.patch * c.ny * c.patch), 212);
            auto d_w = upload(w, dev.stream);
            auto d_raw = upload(raw, dev.stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * c.n_out) * sizeof(float)));
            const kernels::WeightView view{d_w.data(), QuantType::F32, n_in, c.n_out, size_t(n_in) * 4};
            kernels::pixtral_patch_embed(test::as<float>(d_raw.data()), view, nullptr, test::as<float>(d_out.data()),
                                         c.nx, c.ny, c.patch, dev.stream.get());
            const std::vector<float> got = download<float>(d_out, size_t(n_tokens * c.n_out), dev.stream);

            const oracle::Input in[] = {{GGML_TYPE_F32, {c.patch, c.patch, 3, c.n_out}, w.data()},
                                        {GGML_TYPE_F32, {c.nx * c.patch, c.ny * c.patch, 3, 1}, raw.data()}};
            const std::vector<float> conv = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_conv_2d(ctx, t[0], t[1], int(c.patch), int(c.patch), 0, 0, 1, 1);
            });
            std::vector<float> want(got.size());
            for (int64_t o = 0; o < c.n_out; ++o)
                for (int64_t t = 0; t < n_tokens; ++t)
                    want[size_t(t * c.n_out + o)] = conv[size_t(o * n_tokens + t)];
            const Err e = compare(got, want);
            summary.add("pixtral patch_embed ggml", e);
            CHECK(e.rel_rms <= 2e-3);
        }
    }

    SUBCASE("2D RoPE vs two ggml rope_ext ops") {
        struct Case {
            int64_t n_tokens, n_heads, head_dim;
        };
        for (const Case c : {Case{1, 2, 4}, {7, 3, 16}, {55, 16, 128}}) {
            CAPTURE(c.n_tokens);
            CAPTURE(c.n_heads);
            CAPTURE(c.head_dim);
            const int64_t d = c.head_dim;
            const std::vector<float> x = test::random_floats(size_t(c.n_tokens * c.n_heads * d), 221);
            std::vector<int32_t> pos_y(size_t(c.n_tokens)), pos_x(size_t(c.n_tokens)), positions(size_t(2 * c.n_tokens));
            for (int64_t t = 0; t < c.n_tokens; ++t) {
                pos_y[size_t(t)] = int32_t(t / 7);
                pos_x[size_t(t)] = int32_t(t % 7);
                positions[size_t(t)] = pos_y[size_t(t)];
                positions[size_t(c.n_tokens + t)] = pos_x[size_t(t)];
            }
            auto d_x = upload(x, dev.stream);
            auto d_pos = upload(positions, dev.stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::pixtral_rope_2d(test::as<float>(d_x.data()), test::as<int32_t>(d_pos.data()),
                                     test::as<float>(d_out.data()), c.n_tokens, c.n_heads, d, 10000.0f,
                                     dev.stream.get());
            const std::vector<float> got = download<float>(d_out, x.size(), dev.stream);

            const oracle::Input in[] = {{GGML_TYPE_F32, {d, c.n_heads, c.n_tokens, 1}, x.data()},
                                        {GGML_TYPE_I32, {c.n_tokens, 1, 1, 1}, pos_y.data()},
                                        {GGML_TYPE_I32, {c.n_tokens, 1, 1, 1}, pos_x.data()}};
            const float freq_scale_odd = std::pow(10000.0f, -2.0f / float(d));
            const std::vector<float> want = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                ggml_tensor* r = ggml_rope_ext(ctx, t[0], t[1], nullptr, int(d / 2), 0, 0, 10000.0f, 1.0f, 0.0f,
                                               1.0f, 0.0f, 0.0f);
                r = ggml_rope_ext(ctx, r, t[2], nullptr, int(d / 2), 0, 0, 10000.0f, freq_scale_odd, 0.0f, 1.0f,
                                  0.0f, 0.0f);
                return ggml_rope_set_offset(r, int(d / 2));
            });
            const Err e = compare(got, want);
            summary.add("pixtral rope_2d ggml", e);
            CHECK(e.rel_rms <= 1e-5);
        }
    }
    summary.print();
}

