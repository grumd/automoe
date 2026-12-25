// Unit/GPU tests for the vision-tower kernels: edge shapes (one token, a token count that is no tile multiple, one
// head, odd grids), in-place execution, the F16 float matmul's dispatch paths and the 4304-wide K tail, and the
// largest image's attention shape.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/vision.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <random>
#include <span>
#include <tuple>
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

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = std::bit_cast<uint16_t>(__float2half_rn(v[i]));
    return r;
}

float from_f16(uint16_t b) {
    return __half2float(std::bit_cast<__half>(b));
}

// Row (t, h) of full attention in fp64 over n_keys keys (columns of q/k/v are [n_tokens][n_heads][head_dim]).
std::vector<float> attention_row(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                                 int64_t n_heads, int64_t head_dim, int64_t t, int64_t h, float scale, int64_t n_keys) {
    std::vector<double> scores(static_cast<size_t>(n_keys));
    double mx = -1e300;
    for (int64_t j = 0; j < n_keys; ++j) {
        double acc = 0;
        for (int64_t d = 0; d < head_dim; ++d)
            acc += double(q[size_t((t * n_heads + h) * head_dim + d)]) *
                   double(k[size_t((j * n_heads + h) * head_dim + d)]);
        scores[size_t(j)] = acc * double(scale);
        mx = std::max(mx, scores[size_t(j)]);
    }
    double l = 0;
    std::vector<double> sums(static_cast<size_t>(head_dim), 0.0);
    for (int64_t j = 0; j < n_keys; ++j) {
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

// vision_test.cu: fills the dynamic shared memory of every SM with -inf/NaN.
void poison_vision_shared(int blocks, cudaStream_t stream);

TEST_CASE("vision kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    kernels::layer_norm(nullptr, nullptr, nullptr, nullptr, 0, 1152, 1e-6f, stream.get());
    kernels::gelu_tanh(nullptr, nullptr, 0, stream.get());
    kernels::patch_embed_pack(QuantType::F32, nullptr, nullptr, 0, stream.get());
    kernels::patch_embed(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 16, 1152, {}, stream.get());
    kernels::position_embed_resize(nullptr, nullptr, 48, 0, 0, 1152, stream.get());
    kernels::rope_vision(nullptr, nullptr, nullptr, 0, 16, 72, 36, 18, 10000.0f, stream.get());
    kernels::attention_dense(nullptr, nullptr, nullptr, nullptr, 0, 16, 72, 0.0f, stream.get());
    CHECK(kernels::patch_embed_workspace_bytes(16, 0, 1152) == 0);
}

TEST_CASE("vision layer_norm and GELU cover the edge shapes and run in place") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("layer_norm: one row, odd columns, in place, no bias") {
        for (const auto& [n_rows, n_cols] : {std::pair<int64_t, int64_t>{1, 1}, {1, 1152}, {7, 130}, {3, 1153}}) {
            INFO("rows ", n_rows, " cols ", n_cols);
            const std::vector<float> x = random_floats(size_t(n_rows * n_cols), uint64_t(n_cols));
            const std::vector<float> w = random_floats(size_t(n_cols), uint64_t(n_cols) + 1);
            const std::vector<float> b = random_floats(size_t(n_cols), uint64_t(n_cols) + 2);
            auto d_x = upload(x, stream);
            auto d_w = upload(w, stream);
            auto d_b = upload(b, stream);

            std::vector<double> want(size_t(n_rows * n_cols));
            for (int64_t r = 0; r < n_rows; ++r) {
                double sum = 0, sq = 0;
                for (int64_t c = 0; c < n_cols; ++c) {
                    sum += double(x[size_t(r * n_cols + c)]);
                    sq += double(x[size_t(r * n_cols + c)]) * double(x[size_t(r * n_cols + c)]);
                }
                const double mean = sum / double(n_cols);
                const double inv = 1.0 / std::sqrt(sq / double(n_cols) - mean * mean + double(1e-6f));
                for (int64_t c = 0; c < n_cols; ++c)
                    want[size_t(r * n_cols + c)] =
                        (double(x[size_t(r * n_cols + c)]) - mean) * inv * double(w[size_t(c)]) + double(b[size_t(c)]);
            }
            kernels::layer_norm(as<float>(d_x.data()), as<float>(d_w.data()), as<float>(d_b.data()),
                                as<float>(d_x.data()), n_rows, n_cols, 1e-6f, stream.get()); // out == x
            std::vector<float> ref(want.size());
            std::transform(want.begin(), want.end(), ref.begin(), [](double v) { return float(v); });
            const Err e = compare(download<float>(d_x, x.size(), stream), ref);
            CHECK(e.rel_rms <= 1e-6);

            // without a bias
            for (size_t i = 0; i < want.size(); ++i)
                want[i] -= double(b[i % size_t(n_cols)]);
            std::transform(want.begin(), want.end(), ref.begin(), [](double v) { return float(v); });
            auto d_x2 = upload(x, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::layer_norm(as<float>(d_x2.data()), as<float>(d_w.data()), nullptr, as<float>(d_out.data()), n_rows,
                                n_cols, 1e-6f, stream.get());
            CHECK(compare(download<float>(d_out, x.size(), stream), ref).rel_rms <= 1e-6);
        }
    }

    SUBCASE("GELU: the vector and scalar paths and in place") {
        for (const int64_t n : {int64_t(1), int64_t(3), int64_t(4096), int64_t(1153)}) {
            INFO("n ", n);
            std::vector<float> x = random_floats(static_cast<size_t>(n), uint64_t(n));
            std::vector<float> ref(static_cast<size_t>(n));
            for (size_t i = 0; i < x.size(); ++i) {
                const double v = x[i];
                ref[i] = float(0.5 * v * (1.0 + std::tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v))));
            }
            auto d_x = upload(x, stream);
            kernels::gelu_tanh(as<float>(d_x.data()), as<float>(d_x.data()), n, stream.get()); // in place
            // The kernel's tanhf is the fast approximation (-use_fast_math, as ggml builds it); the oracle test pins
            // tanh-GELU bit-exactly against ggml's, so this only has to sit at the approximation's own error.
            const Err e = compare(download<float>(d_x, x.size(), stream), ref);
            CHECK(e.rel_rms <= 1e-5);
        }
    }
}

TEST_CASE("vision patch embed covers one token, short patches and chunk boundaries") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t patch, nx, ny, n_out;
    };
    for (const Case c : {Case{16, 1, 1, 32}, {16, 7, 5, 64}, {8, 5, 3, 48}, {16, 683, 3, 64}}) {
        INFO("patch ", c.patch, " grid ", c.nx, "x", c.ny, " out ", c.n_out);
        const int64_t n_in = 3 * c.patch * c.patch;
        const int64_t n_tokens = c.nx * c.ny;
        // Small integers: every partial sum stays an integer below 2048, so the F16 accumulation is exact and the fp64
        // reference below is bit-exact. That pins the gather order, the two-conv epilogue and the chunk boundaries.
        const auto ints = [&](size_t n, int range, uint64_t seed) {
            std::vector<float> v(n);
            std::mt19937 rng{uint32_t(seed)};
            std::uniform_int_distribution<int> dist(-range, range);
            for (float& x : v)
                x = float(dist(rng));
            return v;
        };
        const std::vector<float> w0 = ints(size_t(n_in * c.n_out), 1, uint64_t(c.nx));
        const std::vector<float> w1 = ints(size_t(n_in * c.n_out), 1, uint64_t(c.nx) + 1);
        const std::vector<float> bias = ints(size_t(c.n_out), 3, uint64_t(c.nx) + 2);
        const std::vector<float> raw = ints(size_t(3 * c.nx * c.patch * c.ny * c.patch), 2, uint64_t(c.ny));
        auto d_w0 = upload(w0, stream);
        auto d_w1 = upload(w1, stream);
        auto p_w0 = must(gpu::DeviceBuffer::create(0, size_t(n_in * c.n_out) * sizeof(__half)));
        auto p_w1 = must(gpu::DeviceBuffer::create(0, size_t(n_in * c.n_out) * sizeof(__half)));
        kernels::patch_embed_pack(QuantType::F32, d_w0.data(), as<__half>(p_w0.data()), n_in * c.n_out,
                                  stream.get());
        kernels::patch_embed_pack(QuantType::F32, d_w1.data(), as<__half>(p_w1.data()), n_in * c.n_out,
                                  stream.get());
        auto d_raw = upload(raw, stream);
        auto d_bias = upload(bias, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * c.n_out) * sizeof(float)));
        auto ws = must(gpu::DeviceBuffer::create(0, kernels::patch_embed_workspace_bytes(c.patch, n_tokens, c.n_out)));
        kernels::patch_embed(as<float>(d_raw.data()), as<__half>(p_w0.data()), as<__half>(p_w1.data()),
                             as<float>(d_bias.data()), as<float>(d_out.data()), c.nx, c.ny, c.patch, c.n_out,
                             {ws.data(), ws.bytes()}, stream.get());
        const std::vector<float> got = download<float>(d_out, size_t(n_tokens * c.n_out), stream);

        // fp64 reference over the last token (behind the chunk boundary for the 2049-token case) and the first one.
        for (const int64_t t : {int64_t(0), n_tokens - 1, n_tokens / 2}) {
            const int64_t w = c.nx * c.patch, h = c.ny * c.patch;
            const int64_t y = t / c.nx, x = t % c.nx;
            std::vector<double> vec(static_cast<size_t>(n_in));
            for (int ic = 0; ic < 3; ++ic)
                for (int kh = 0; kh < c.patch; ++kh)
                    for (int kw = 0; kw < c.patch; ++kw)
                        vec[size_t((ic * c.patch + kh) * c.patch + kw)] =
                            double(raw[size_t((ic * h + y * c.patch + kh) * w + x * c.patch + kw)]);
            std::vector<float> want(size_t(c.n_out));
            for (int64_t o = 0; o < c.n_out; ++o) {
                double acc0 = 0.0, acc1 = 0.0;
                for (int64_t k = 0; k < n_in; ++k) {
                    acc0 += double(w0[size_t(o * n_in + k)]) * vec[size_t(k)];
                    acc1 += double(w1[size_t(o * n_in + k)]) * vec[size_t(k)];
                }
                want[size_t(o)] = float(double(bias[size_t(o)]) + acc0 + acc1);
            }
            const std::vector<float> row(got.begin() + std::ptrdiff_t(t * c.n_out),
                                         got.begin() + std::ptrdiff_t((t + 1) * c.n_out));
            CHECK(std::memcmp(row.data(), want.data(), row.size() * sizeof(float)) == 0);
        }
        CHECK(kernels::patch_embed_workspace_bytes(c.patch, n_tokens, c.n_out) <=
              size_t(kernels::kPatchEmbedChunk) * (size_t(n_in) + 2 * size_t(c.n_out)) * sizeof(__half) +
                  2 * 128 * sizeof(__half));
    }
}


TEST_CASE("vision add_bias and the patch merge reorder are exact") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    SUBCASE("add_bias adds the row to every token") {
        constexpr int64_t kRows = 7, kCols = 96;
        const std::vector<float> x = random_floats(size_t(kRows * kCols), 7);
        const std::vector<float> bias = random_floats(size_t(kCols), 8);
        auto d_x = upload(x, stream);
        const auto d_bias = upload(bias, stream);
        kernels::add_bias(as<float>(d_x.data()), as<const float>(d_bias.data()), kRows, kCols, stream.get());
        const std::vector<float> got = download<float>(d_x, x.size(), stream);
        std::vector<float> want(x.size());
        for (int64_t r = 0; r < kRows; ++r)
            for (int64_t c = 0; c < kCols; ++c)
                want[size_t(r * kCols + c)] = x[size_t(r * kCols + c)] + bias[size_t(c)];
        CHECK(compare(got, want).bit_diffs == 0);
    }
    SUBCASE("the merge reorder is qwen3vl's 2x2 permute") {
        constexpr int64_t kNx = 3, kNy = 2, kEmbd = 5; // a 6x4 patch grid
        const int64_t n_raster = 4 * kNx * kNy;
        std::vector<float> src(size_t(n_raster * kEmbd));
        for (int64_t t = 0; t < n_raster; ++t)
            for (int64_t c = 0; c < kEmbd; ++c)
                src[size_t(t * kEmbd + c)] = float(t * 100 + c);
        auto d_src = upload(src, stream);
        auto d_dst = must(gpu::DeviceBuffer::create(0, src.size() * sizeof(float)));
        kernels::patch_merge_reorder(as<const float>(d_src.data()), as<float>(d_dst.data()), kNx, kNy, kEmbd,
                                     stream.get());
        const std::vector<float> got = download<float>(d_dst, src.size(), stream);
        std::vector<float> want(src.size());
        for (int64_t i = 0; i < kNx * kNy; ++i) {
            const int64_t tx = i % kNx, ty = i / kNx;
            for (int64_t dy = 0; dy < 2; ++dy)
                for (int64_t dx = 0; dx < 2; ++dx) {
                    const int64_t dst_row = 4 * i + 2 * dy + dx;
                    const int64_t src_row = (2 * ty + dy) * (2 * kNx) + 2 * tx + dx;
                    for (int64_t c = 0; c < kEmbd; ++c)
                        want[size_t(dst_row * kEmbd + c)] = src[size_t(src_row * kEmbd + c)];
                }
        }
        CHECK(compare(got, want).bit_diffs == 0);
        CHECK(got[0] == src[0]); // image token 0 takes the top-left patch first
    }
}

TEST_CASE("vision position resize covers 1x1, odd grids and the identity") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t kGrid = 48;
    for (const auto& [nx, ny] : {std::pair<int64_t, int64_t>{1, 1}, {7, 13}, {3, 1}, {48, 48}}) {
        INFO("grid ", nx, "x", ny);
        constexpr int64_t kEmbd = 64;
        const std::vector<float> pos = random_floats(size_t(kGrid * kGrid * kEmbd), uint64_t(nx));
        auto d_pos = upload(pos, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(nx * ny * kEmbd) * sizeof(float)));
        kernels::position_embed_resize(as<float>(d_pos.data()), as<float>(d_out.data()), kGrid, nx, ny, kEmbd,
                                       stream.get());
        const std::vector<float> got = download<float>(d_out, size_t(nx * ny * kEmbd), stream);
        if (nx == kGrid && ny == kGrid) {
            CHECK(compare(got, pos).bit_diffs == 0);
        } else {
            for (int64_t t = 0; t < nx * ny; t += std::max<int64_t>(1, nx * ny / 7)) {
                const int64_t ox = t % nx, oy = t / nx;
                const auto coord = [&](int64_t i, int64_t n) {
                    const float sf = n > 1 ? float(n - 1) / float(kGrid - 1) : float(n) / float(kGrid);
                    const float v = float(i) / sf;
                    int64_t v0 = int64_t(std::floor(v));
                    const int64_t v1 = std::max<int64_t>(0, std::min<int64_t>(v0 + 1, kGrid - 1));
                    v0 = std::max<int64_t>(0, std::min<int64_t>(v0, kGrid - 1));
                    return std::array<double, 3>{double(v0), double(v1),
                                                 std::max(0.0, std::min(double(v - float(v0)), 1.0))};
                };
                const auto [x0, x1, dx] = coord(ox, nx);
                const auto [y0, y1, dy] = coord(oy, ny);
                for (int64_t c = 0; c < kEmbd; ++c) {
                    const auto at = [&](double yy, double xx) {
                        return double(pos[size_t((int64_t(yy) * kGrid + int64_t(xx)) * kEmbd + c)]);
                    };
                    const double want = at(y0, x0) * (1 - dx) * (1 - dy) + at(y0, x1) * dx * (1 - dy) +
                                        at(y1, x0) * (1 - dx) * dy + at(y1, x1) * dx * dy;
                    CHECK(got[size_t(t * kEmbd + c)] == doctest::Approx(want).epsilon(1e-6));
                }
            }
        }
    }
}

TEST_CASE("vision RoPE covers one token, one head and in place") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    for (const auto& [n_tokens, n_heads, head_dim] :
         {std::tuple<int64_t, int64_t, int64_t>{1, 1, 4}, {1, 16, 72}, {33, 1, 72}, {7, 2, 128}}) {
        INFO("tokens ", n_tokens, " heads ", n_heads, " dim ", head_dim);
        const int64_t rope_dims = head_dim / 2, section_y = head_dim / 4;
        std::vector<float> x = random_floats(size_t(n_tokens * n_heads * head_dim), uint64_t(head_dim));
        std::vector<int32_t> pos(size_t(2 * n_tokens));
        for (int64_t t = 0; t < n_tokens; ++t) {
            pos[size_t(t)] = int32_t(t % 5);
            pos[size_t(n_tokens + t)] = int32_t(t / 5);
        }
        auto d_x = upload(x, stream);
        auto d_pos = upload(pos, stream);
        kernels::rope_vision(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_x.data()), n_tokens, n_heads,
                             head_dim, rope_dims, section_y, 10000.0f, stream.get()); // in place
        const std::vector<float> got = download<float>(d_x, x.size(), stream);

        const auto theta_scale = std::pow(10000.0f, -2.0f / float(rope_dims));
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t h = 0; h < n_heads; ++h)
                for (int64_t p = 0; p < rope_dims; ++p) {
                    const int sector = int(p % rope_dims);
                    const int exponent = sector < int(section_y) ? sector : sector - int(section_y);
                    const float theta = float(sector < int(section_y) ? pos[size_t(t)] : pos[size_t(n_tokens + t)]) *
                                        std::pow(theta_scale, float(exponent));
                    const double c = std::cos(double(theta)), s = std::sin(double(theta));
                    const size_t i = size_t((t * n_heads + h) * head_dim + p);
                    const size_t j = i + size_t(rope_dims);
                    CHECK(got[i] == doctest::Approx(double(x[i]) * c - double(x[j]) * s).epsilon(1e-5));
                    CHECK(got[j] == doctest::Approx(double(x[i]) * s + double(x[j]) * c).epsilon(1e-5));
                }
    }
}

TEST_CASE("vision attention covers one token, one head, odd token counts and 128-wide heads") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    struct Case {
        int64_t n_tokens, n_heads, head_dim;
    };
    for (const Case c : {Case{1, 1, 2}, {1, 16, 72}, {33, 1, 72}, {65, 3, 72}, {17, 2, 64}, {40, 1, 128}}) {
        INFO("tokens ", c.n_tokens, " heads ", c.n_heads, " dim ", c.head_dim);
        const float scale = 1.0f / std::sqrt(float(c.head_dim));
        const std::vector<float> q = random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 11);
        const std::vector<float> k = random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 12);
        const std::vector<float> v = random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), 13);
        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
        kernels::attention_dense(as<float>(d_q.data()), as<float>(d_k.data()), as<float>(d_v.data()),
                                 as<float>(d_out.data()), c.n_tokens, c.n_heads, c.head_dim, scale, stream.get());
        const std::vector<float> got = download<float>(d_out, q.size(), stream);
        std::vector<float> want(q.size());
        for (int64_t t = 0; t < c.n_tokens; ++t)
            for (int64_t h = 0; h < c.n_heads; ++h) {
                const std::vector<float> row = attention_row(q, k, v, c.n_heads, c.head_dim, t, h, scale, c.n_tokens);
                std::copy(row.begin(), row.end(), want.begin() + std::ptrdiff_t((t * c.n_heads + h) * c.head_dim));
            }
        const Err e = compare(got, want);
        CHECK(e.rel_rms <= 1e-6);
        if (c.n_tokens == 1) {
            // One key: the softmax weight is 1, so a one-token image's attention output is exactly V.
            CHECK(compare(got, v).bit_diffs == 0);
        }
    }
}

TEST_CASE("vision attention ignores stale shared memory on a partial first tile") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    // The staging writes only the rows of the current tile. 36 tokens are one partial 64-row tile (the smallest
    // 96x96 image is 6x6 patches), so the rows behind the last staged one are whatever the previous launch left in
    // shared memory; poison it with -inf/NaN first and the result must not change.
    const int blocks = 4 * gpu::current_device_info().sm_count;
    for (const auto& [n_tokens, n_heads] : {std::pair<int64_t, int64_t>{36, 16}, {36, 1}, {100, 2}, {64, 2}}) {
        for (const int64_t head_dim : {int64_t(72), int64_t(64)}) {
            INFO("tokens ", n_tokens, " heads ", n_heads, " dim ", head_dim);
            const float scale = 1.0f / std::sqrt(float(head_dim));
            const std::vector<float> q = random_floats(size_t(n_tokens * n_heads * head_dim), 71);
            const std::vector<float> k = random_floats(size_t(n_tokens * n_heads * head_dim), 72);
            const std::vector<float> v = random_floats(size_t(n_tokens * n_heads * head_dim), 73);
            auto d_q = upload(q, stream);
            auto d_k = upload(k, stream);
            auto d_v = upload(v, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
            const auto run = [&] {
                kernels::attention_dense(as<float>(d_q.data()), as<float>(d_k.data()), as<float>(d_v.data()),
                                         as<float>(d_out.data()), n_tokens, n_heads, head_dim, scale, stream.get());
                return download<float>(d_out, q.size(), stream);
            };
            const std::vector<float> clean = run();
            poison_vision_shared(blocks, stream.get());
            const std::vector<float> poisoned = run();
            poison_vision_shared(blocks, stream.get());

            CHECK(std::all_of(clean.begin(), clean.end(), [](float x) { return std::isfinite(x); }));
            CHECK(std::all_of(poisoned.begin(), poisoned.end(), [](float x) { return std::isfinite(x); }));
            CHECK(poisoned == clean);
            for (int64_t t = 0; t < n_tokens; t += std::max<int64_t>(1, n_tokens / 5))
                for (int64_t h = 0; h < n_heads; ++h) {
                    const std::vector<float> row = attention_row(q, k, v, n_heads, head_dim, t, h, scale, n_tokens);
                    const std::vector<float> slice(poisoned.begin() + std::ptrdiff_t((t * n_heads + h) * head_dim),
                                                   poisoned.begin() + std::ptrdiff_t((t * n_heads + h + 1) * head_dim));
                    INFO("token ", t, " head ", h);
                    CHECK(compare(slice, row).rel_rms <= 1e-6);
                }
        }
    }
}

TEST_CASE("vision attention at the largest image's shape stays workspace-free and bounded") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    // 16,224 patch tokens (the 4,056-image-token image), one head here so the test is quick: the kernel allocates
    // nothing (no workspace argument, shared memory only) and makes no host call, so the shape that would need a
    // 16,224^2 score matrix runs the same code as every other size.
    constexpr int64_t kTokens = 16224, kHeads = 1, kDim = 72;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const std::vector<float> q = random_floats(size_t(kTokens * kHeads * kDim), 21);
    const std::vector<float> k = random_floats(size_t(kTokens * kHeads * kDim), 22);
    const std::vector<float> v = random_floats(size_t(kTokens * kHeads * kDim), 23);
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    const auto t0 = std::chrono::steady_clock::now();
    kernels::attention_dense(as<float>(d_q.data()), as<float>(d_k.data()), as<float>(d_v.data()),
                             as<float>(d_out.data()), kTokens, kHeads, kDim, scale, stream.get());
    const std::vector<float> got = download<float>(d_out, q.size(), stream);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[attention] %lld tokens x %lld head x %lld: %.1f ms, no workspace\n", (long long)kTokens,
                (long long)kHeads, (long long)kDim, ms);
    CHECK(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }));
    for (const int64_t t : {int64_t(0), kTokens / 2, kTokens - 1}) {
        const std::vector<float> row = attention_row(q, k, v, kHeads, kDim, t, 0, scale, kTokens);
        const std::vector<float> slice(got.begin() + std::ptrdiff_t(t * kDim),
                                       got.begin() + std::ptrdiff_t((t + 1) * kDim));
        CHECK(compare(slice, row).rel_rms <= 1e-6);
    }
}

TEST_CASE("F16 float matmul takes every dispatch path and the 4304-wide K tail") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    struct Shape {
        int64_t n_in, n_out;
    };
    for (const Shape s : {Shape{1152, 1152}, {4304, 1152}, {4608, 4608}}) {
        INFO("shape ", s.n_in, "->", s.n_out);
        const std::vector<float> wf = random_floats(size_t(s.n_in * s.n_out), 31);
        auto d_w = upload(to_f16(wf), stream);
        const kernels::WeightView view{d_w.data(), QuantType::F16, s.n_in, s.n_out, size_t(s.n_in) * 2};
        const std::vector<float> x = random_floats(size_t(64 * s.n_in), 32);
        auto d_x = upload(x, stream);
        auto d_ws = must(gpu::DeviceBuffer::create(
            0, std::max<size_t>(1, kernels::matmul_workspace_bytes(QuantType::F16, s.n_in, 64))));
        const kernels::Workspace ws{d_ws.data(), d_ws.bytes()};

        // Token 0 through every path: mmvf (1..8), mmf or mmvf (9..16), mmvf/gemm (17..32) and the GEMM (64).
        std::vector<float> first;
        for (const int64_t n_tokens : {int64_t(1), int64_t(7), int64_t(16), int64_t(17), int64_t(32), int64_t(64)}) {
            auto d_y = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * s.n_out) * sizeof(float)));
            kernels::matmul(view, as<float>(d_x.data()), as<float>(d_y.data()), n_tokens, ws, stream.get());
            const std::vector<float> y = download<float>(d_y, size_t(n_tokens * s.n_out), stream);
            if (first.empty())
                first.assign(y.begin(), y.begin() + std::ptrdiff_t(s.n_out));
            else
                // The small-batch kernels keep x in fp32, the tensor-core ones round it to f16 (as ggml's cuBLAS path
                // does); across paths that is the f16 input rounding.
                CHECK(compare(std::vector<float>(y.begin(), y.begin() + std::ptrdiff_t(s.n_out)), first).rel_rms <=
                      2e-3);
            // Against fp64 on the f16 weights, with x exact and with x rounded to f16: every path matches one of the
            // two, and a wrong K tail (4304 has no 32-wide tile multiple) would show up far above either bound.
            const int64_t n_ref = std::min<int64_t>(s.n_out, 64);
            std::vector<float> want_exact(static_cast<size_t>(n_ref)), want_x16(static_cast<size_t>(n_ref));
            for (int64_t o = 0; o < n_ref; ++o) {
                double acc_exact = 0, acc_x16 = 0;
                for (int64_t i = 0; i < s.n_in; ++i) {
                    const double w =
                        double(from_f16(std::bit_cast<uint16_t>(__float2half_rn(wf[size_t(o * s.n_in + i)]))));
                    acc_exact += w * double(x[size_t(i)]);
                    acc_x16 += w * double(from_f16(std::bit_cast<uint16_t>(__float2half_rn(x[size_t(i)]))));
                }
                want_exact[size_t(o)] = float(acc_exact);
                want_x16[size_t(o)] = float(acc_x16);
            }
            const std::vector<float> y0(y.begin(), y.begin() + std::ptrdiff_t(n_ref));
            const Err e_exact = compare(y0, want_exact), e_x16 = compare(y0, want_x16);
            INFO("rel_rms vs fp64: exact x ", e_exact.rel_rms, ", f16 x ", e_x16.rel_rms);
            CHECK(std::min(e_exact.rel_rms, e_x16.rel_rms) <= 1e-5);
        }
    }
}

// The tensor-core attention against an fp64 reference over the same F16 q/k/v with an fp32 softmax. The
// kernel's arithmetic is the reference's (Q scaled in f16, P rounded to f16, half2 VKQ accumulation rescaled per K
// tile), so the gap is exactly that rounding class; the T=1 case also pins the tile layout, its output being V to
// one f16 rounding.
namespace {

// The tensor-core kernel's f16 rounding (Q after scaling, P, the half2 VKQ accumulation) is this far from an fp64
// reference over the same F16 inputs: measured 4.7e-4 at 64 keys and 6.5e-3 at 16,224 (the accumulator's error grows
// with the number of keys), then rounded up.
constexpr double kTcAttentionRelRms = 1e-2;

std::vector<float> attention_row_f16(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
                                     const std::vector<uint16_t>& v, int64_t n_heads, int64_t head_dim, int64_t t,
                                     int64_t h, float scale, int64_t n_keys) {
    std::vector<double> scores(static_cast<size_t>(n_keys));
    double mx = -1e300;
    for (int64_t j = 0; j < n_keys; ++j) {
        double acc = 0;
        for (int64_t d = 0; d < head_dim; ++d)
            acc += double(from_f16(q[size_t((t * n_heads + h) * head_dim + d)])) *
                   double(from_f16(k[size_t((j * n_heads + h) * head_dim + d)]));
        scores[size_t(j)] = acc * double(scale);
        mx = std::max(mx, scores[size_t(j)]);
    }
    double l = 0;
    std::vector<double> sums(static_cast<size_t>(head_dim), 0.0);
    for (int64_t j = 0; j < n_keys; ++j) {
        const double p = std::exp(scores[size_t(j)] - mx);
        l += p;
        for (int64_t d = 0; d < head_dim; ++d)
            sums[size_t(d)] += p * double(from_f16(v[size_t((j * n_heads + h) * head_dim + d)]));
    }
    std::vector<float> out(static_cast<size_t>(head_dim));
    for (int64_t d = 0; d < head_dim; ++d)
        out[size_t(d)] = float(sums[size_t(d)] / l);
    return out;
}

} // namespace

TEST_CASE("vision tensor-core attention matches an fp64 reference over F16 q/k/v") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    if (!kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] the tensor-core attention needs SM 8.0+");
        return;
    }
    struct Case {
        int64_t n_tokens, n_heads;
    };
    // The T set (one token, a short image, tile edges and the largest image) x one and all 16 heads.
    for (const Case c : {Case{1, 16}, {36, 1}, {36, 16}, {64, 16}, {100, 1}, {16224, 1}, {16224, 16}}) {
        INFO("tokens ", c.n_tokens, " heads ", c.n_heads);
        constexpr int64_t kDim = 72;
        const float scale = 1.0f / std::sqrt(float(kDim));
        const std::vector<uint16_t> q = to_f16(random_floats(size_t(c.n_tokens * c.n_heads * kDim), 81));
        const std::vector<uint16_t> k = to_f16(random_floats(size_t(c.n_tokens * c.n_heads * kDim), 82));
        const std::vector<uint16_t> v = to_f16(random_floats(size_t(c.n_tokens * c.n_heads * kDim), 83));
        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
        const auto run = [&] {
            kernels::attention_dense_tc(as<__half>(d_q.data()), as<__half>(d_k.data()), as<__half>(d_v.data()),
                                        as<float>(d_out.data()), c.n_tokens, c.n_heads, kDim, scale, stream.get());
            return download<float>(d_out, q.size(), stream);
        };
        const std::vector<float> clean = run();
        poison_vision_shared(4 * gpu::current_device_info().sm_count, stream.get());
        const std::vector<float> poisoned = run();
        poison_vision_shared(4 * gpu::current_device_info().sm_count, stream.get()); // leave no NaN for later tests

        CHECK(std::all_of(clean.begin(), clean.end(), [](float x) { return std::isfinite(x); }));
        CHECK(std::all_of(poisoned.begin(), poisoned.end(), [](float x) { return std::isfinite(x); }));
        CHECK(poisoned == clean);

        std::vector<float> got, want, v_rows;
        const int64_t n_rows = c.n_tokens > 100 ? 3 : c.n_tokens;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t t = c.n_tokens > 100 ? (r == 0 ? 0 : (r == 1 ? c.n_tokens / 2 : c.n_tokens - 1)) : r;
            for (int64_t h = 0; h < c.n_heads; h += std::max<int64_t>(1, c.n_heads - 1)) {
                const std::vector<float> row = attention_row_f16(q, k, v, c.n_heads, kDim, t, h, scale, c.n_tokens);
                want.insert(want.end(), row.begin(), row.end());
                got.insert(got.end(), poisoned.begin() + std::ptrdiff_t((t * c.n_heads + h) * kDim),
                           poisoned.begin() + std::ptrdiff_t((t * c.n_heads + h + 1) * kDim));
                for (int64_t d = 0; d < kDim; ++d)
                    v_rows.push_back(from_f16(v[size_t((t * c.n_heads + h) * kDim + d)]));
            }
        }
        const Err e = compare(got, want);
        std::printf("[attention tc] %lld tokens x %lld heads: rel-rms %.3e max-abs %.3e, finite under poison\n",
                    (long long)c.n_tokens, (long long)c.n_heads, e.rel_rms, e.max_abs);
        if (c.n_tokens == 1) {
            // One key: the only softmax weight is 1, so the output is V up to the half2 accumulator's rounding of
            // P*V (the fp32 kernel reproduces V bit for bit here; this one rounds it to f16 once).
            CHECK(compare(got, v_rows).rel_rms <= 5e-4);
        }
        CHECK(e.rel_rms <= kTcAttentionRelRms);
    }
}

TEST_CASE("vision tensor-core attention is CUDA-graph capturable") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    if (!kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] the tensor-core attention needs SM 8.0+");
        return;
    }
    constexpr int64_t kTokens = 100, kHeads = 16, kDim = 72;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const std::vector<uint16_t> q = to_f16(random_floats(size_t(kTokens * kHeads * kDim), 91));
    const std::vector<uint16_t> k = to_f16(random_floats(size_t(kTokens * kHeads * kDim), 92));
    const std::vector<uint16_t> v = to_f16(random_floats(size_t(kTokens * kHeads * kDim), 93));
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto run = [&](gpu::DeviceBuffer& d_out) {
        kernels::attention_dense_tc(as<__half>(d_q.data()), as<__half>(d_k.data()), as<__half>(d_v.data()),
                                    as<float>(d_out.data()), kTokens, kHeads, kDim, scale, stream.get());
    };
    auto d_eager = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    run(d_eager);
    const auto eager = download<float>(d_eager, q.size(), stream);

    auto d_graph = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    gpu::Graph::begin_capture(stream);
    run(d_graph);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    graph.launch(stream, 1);
    CHECK(download<float>(d_graph, q.size(), stream) == eager);
}

TEST_CASE("vision attention: the tensor-core kernel against the fp32 kernel at the largest image's shape") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    if (!kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] the tensor-core attention needs SM 8.0+");
        return;
    }
    // The timing shape: 16,224 keys x 16 heads of 72, the per-layer cost of the 4,056-image-token encode.
    constexpr int64_t kTokens = 16224, kHeads = 16, kDim = 72;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const std::vector<float> q = random_floats(size_t(kTokens * kHeads * kDim), 51);
    const std::vector<float> k = random_floats(size_t(kTokens * kHeads * kDim), 52);
    const std::vector<float> v = random_floats(size_t(kTokens * kHeads * kDim), 53);
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    auto d_q16 = upload(to_f16(q), stream);
    auto d_k16 = upload(to_f16(k), stream);
    auto d_v16 = upload(to_f16(v), stream);

    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    stream.sync();
    const auto t0 = now();
    kernels::attention_dense(as<float>(d_q.data()), as<float>(d_k.data()), as<float>(d_v.data()),
                             as<float>(d_out.data()), kTokens, kHeads, kDim, scale, stream.get());
    stream.sync();
    const auto t1 = now();
    kernels::attention_dense_tc(as<__half>(d_q16.data()), as<__half>(d_k16.data()), as<__half>(d_v16.data()),
                                as<float>(d_out.data()), kTokens, kHeads, kDim, scale, stream.get());
    stream.sync(); // warm
    const auto t2 = now();
    kernels::attention_dense_tc(as<__half>(d_q16.data()), as<__half>(d_k16.data()), as<__half>(d_v16.data()),
                                as<float>(d_out.data()), kTokens, kHeads, kDim, scale, stream.get());
    stream.sync();
    const auto t3 = now();
    const double fp32_ms = ms(t0, t1), tc_ms = ms(t2, t3);
    std::printf("[attention] %lld tokens x %lld heads x 72: fp32 %.1f ms, tensor cores %.2f ms (%.0fx)\n",
                (long long)kTokens, (long long)kHeads, fp32_ms, tc_ms, fp32_ms / tc_ms);
    CHECK(tc_ms < fp32_ms);
}
