// Unit/GPU tests for the Pixtral vision-tower kernels: patch embed across types and unaligned row lengths, 2D RoPE,
// the 2x2 patch-merge reorder, and the 128-wide tensor-core dense attention against fp64 references.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/pixtral_vision.h"
#include "kernels/arch/vision.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <doctest.h>
#include <random>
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

std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = std::bit_cast<uint16_t>(__float2bfloat16_rn(v[i]));
    return r;
}

float from_f16(uint16_t b) {
    return __half2float(std::bit_cast<__half>(b));
}

float from_bf16(uint16_t b) {
    return __bfloat162float(std::bit_cast<__nv_bfloat16>(b));
}

std::vector<float> patch_embed_ref(const std::vector<float>& raw, const std::vector<float>& weight,
                                   const std::vector<float>& bias, int64_t nx, int64_t ny, int64_t patch,
                                   int64_t n_out, bool has_bias) {
    const int64_t n_in = 3 * patch * patch;
    const int64_t n_tokens = nx * ny;
    const int64_t w = nx * patch, h = ny * patch;
    std::vector<float> out(size_t(n_tokens * n_out));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t y = t / nx, x = t % nx;
        for (int64_t o = 0; o < n_out; ++o) {
            double acc = has_bias ? double(bias[size_t(o)]) : 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                const int64_t kw = k % patch;
                const int64_t kh = (k / patch) % patch;
                const int64_t ic = k / (patch * patch);
                const double v = raw[size_t((ic * h + y * patch + kh) * w + x * patch + kw)];
                acc += double(weight[size_t(o * n_in + k)]) * v;
            }
            out[size_t(t * n_out + o)] = float(acc);
        }
    }
    return out;
}

std::vector<float> rope2d_ref(const std::vector<float>& x, const std::vector<int32_t>& positions, int64_t n_tokens,
                              int64_t n_heads, int64_t head_dim, float freq_base) {
    std::vector<float> out(x.size());
    const int64_t n_pairs = head_dim / 2;
    const int64_t half_pairs = head_dim / 4;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t p = 0; p < n_pairs; ++p) {
            const bool y_axis = p < half_pairs;
            const int64_t k = y_axis ? 2 * p : 2 * (p - half_pairs) + 1;
            const int32_t pos = y_axis ? positions[size_t(t)] : positions[size_t(n_tokens + t)];
            const double theta = double(pos) * std::pow(double(freq_base), -2.0 * double(k) / double(head_dim));
            const double c = std::cos(theta), s = std::sin(theta);
            for (int64_t h = 0; h < n_heads; ++h) {
                const int64_t base = (t * n_heads + h) * head_dim + 2 * p;
                const double x0 = x[size_t(base)], x1 = x[size_t(base + 1)];
                out[size_t(base)] = float(x0 * c - x1 * s);
                out[size_t(base + 1)] = float(x0 * s + x1 * c);
            }
        }
    }
    return out;
}

std::vector<float> patch_merge_ref(const std::vector<float>& src, int64_t nx, int64_t ny, int64_t hidden,
                                   int64_t feature_begin, int64_t feature_count, int64_t merge) {
    const int64_t out_tx = nx / merge, out_ty = ny / merge;
    const int64_t cols = feature_count * merge * merge;
    std::vector<float> dst(size_t(out_tx * out_ty) * size_t(cols));
    for (int64_t ty = 0; ty < out_ty; ++ty) {
        for (int64_t tx = 0; tx < out_tx; ++tx) {
            const int64_t i = ty * out_tx + tx;
            for (int64_t cl = 0; cl < feature_count; ++cl) {
                for (int64_t dy = 0; dy < merge; ++dy) {
                    for (int64_t dx = 0; dx < merge; ++dx) {
                        const int64_t row = (ty * merge + dy) * nx + (tx * merge + dx);
                        const int64_t col = cl * merge * merge + dy * merge + dx;
                        dst[size_t(i * cols + col)] = src[size_t(row * hidden + feature_begin + cl)];
                    }
                }
            }
        }
    }
    return dst;
}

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

TEST_CASE("pixtral vision kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    kernels::WeightView w{};
    kernels::pixtral_patch_embed(nullptr, w, nullptr, nullptr, 0, 0, 2, stream.get());
    kernels::pixtral_rope_2d(nullptr, nullptr, nullptr, 0, 16, 128, 10000.0f, stream.get());
    kernels::pixtral_patch_merge_reorder(nullptr, nullptr, 0, 0, 32, 0, 32, 2, stream.get());
    kernels::pixtral_attention_dense_tc(nullptr, nullptr, nullptr, nullptr, 0, 16, 128, 0.0f, stream.get());
}

TEST_CASE("pixtral patch embed matches an fp64 reference across F32/F16/BF16 and odd row lengths") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t patch, nx, ny, n_out;
        QuantType type;
        bool bias;
    };
    for (const Case c : {Case{2, 1, 1, 5, QuantType::F32, true}, {2, 3, 2, 33, QuantType::F16, false},
                         {2, 2, 3, 40, QuantType::BF16, true}, {14, 3, 2, 64, QuantType::F32, true},
                         {14, 2, 2, 48, QuantType::F16, true}, {14, 1, 3, 32, QuantType::BF16, false}}) {
        CAPTURE(c.patch);
        CAPTURE(c.nx);
        CAPTURE(c.ny);
        CAPTURE(c.n_out);
        const int64_t n_in = 3 * c.patch * c.patch, n_tokens = c.nx * c.ny;
        const std::vector<float> wf = random_floats(size_t(n_in * c.n_out), uint64_t(c.n_out) + 7);
        const std::vector<float> bias = random_floats(size_t(c.n_out), 19);
        const std::vector<float> raw =
            random_floats(size_t(3 * c.nx * c.patch * c.ny * c.patch), uint64_t(c.patch) + 23);
        std::vector<float> w_ref(wf.size());
        gpu::DeviceBuffer d_w = upload(std::vector<float>{0.0f}, stream);
        size_t elem = sizeof(float);
        switch (c.type) {
        case QuantType::F32:
            d_w = upload(wf, stream);
            w_ref = wf;
            break;
        case QuantType::F16: {
            const std::vector<uint16_t> h = to_f16(wf);
            for (size_t i = 0; i < wf.size(); ++i)
                w_ref[i] = from_f16(h[i]);
            d_w = upload(h, stream);
            elem = sizeof(uint16_t);
            break;
        }
        case QuantType::BF16: {
            const std::vector<uint16_t> h = to_bf16(wf);
            for (size_t i = 0; i < wf.size(); ++i)
                w_ref[i] = from_bf16(h[i]);
            d_w = upload(h, stream);
            elem = sizeof(uint16_t);
            break;
        }
        default:
            FAIL("unexpected type");
        }
        auto d_bias = upload(bias, stream);
        auto d_raw = upload(raw, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * c.n_out) * sizeof(float)));
        kernels::WeightView view{d_w.data(), c.type, n_in, c.n_out, size_t(n_in) * elem};
        kernels::pixtral_patch_embed(as<float>(d_raw.data()), view, c.bias ? as<float>(d_bias.data()) : nullptr,
                                     as<float>(d_out.data()), c.nx, c.ny, c.patch, stream.get());
        const Err e = compare(download<float>(d_out, size_t(n_tokens * c.n_out), stream),
                              patch_embed_ref(raw, w_ref, bias, c.nx, c.ny, c.patch, c.n_out, c.bias));
        CHECK(e.rel_rms <= 1e-5);
    }
}

TEST_CASE("pixtral 2D RoPE matches an fp64 reference and runs in place") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_tokens, n_heads, head_dim;
    };
    for (const Case c : {Case{1, 1, 4}, {7, 3, 8}, {55, 16, 128}, {100, 2, 16}, {1, 1, 768}}) {
        CAPTURE(c.n_tokens);
        CAPTURE(c.n_heads);
        CAPTURE(c.head_dim);
        const std::vector<float> x =
            random_floats(size_t(c.n_tokens * c.n_heads * c.head_dim), uint64_t(c.head_dim) + 3);
        std::vector<int32_t> pos(size_t(2 * c.n_tokens));
        for (int64_t t = 0; t < c.n_tokens; ++t) {
            pos[size_t(t)] = int32_t(t / 7);
            pos[size_t(c.n_tokens + t)] = int32_t(t % 7);
        }
        auto d_x = upload(x, stream);
        auto d_pos = upload(pos, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        kernels::pixtral_rope_2d(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()),
                                 c.n_tokens, c.n_heads, c.head_dim, 10000.0f, stream.get());
        const std::vector<float> want = rope2d_ref(x, pos, c.n_tokens, c.n_heads, c.head_dim, 10000.0f);
        const Err e = compare(download<float>(d_out, x.size(), stream), want);
        CHECK(e.rel_rms <= 2e-5);
        // in place
        kernels::pixtral_rope_2d(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_x.data()),
                                 c.n_tokens, c.n_heads, c.head_dim, 10000.0f, stream.get());
        const Err ei = compare(download<float>(d_x, x.size(), stream), want);
        CHECK(ei.rel_rms <= 2e-5);
    }
}

TEST_CASE("pixtral 2x2 patch merge reorder matches the PatchMerger unfold order and feature slices") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t nx, ny, hidden, begin, count, merge;
    };
    for (const Case c : {Case{2, 2, 12, 0, 12, 2}, {6, 4, 20, 0, 20, 2}, {6, 4, 20, 5, 9, 2},
                         {4, 8, 32, 16, 16, 2}, {6, 6, 10, 2, 4, 3}}) {
        CAPTURE(c.nx);
        CAPTURE(c.ny);
        const int64_t patch_tokens = c.nx * c.ny;
        const std::vector<float> src = random_floats(size_t(patch_tokens * c.hidden), uint64_t(c.hidden));
        auto d_src = upload(src, stream);
        const int64_t out_tokens = (c.nx / c.merge) * (c.ny / c.merge);
        const int64_t out_cols = c.count * c.merge * c.merge;
        auto d_dst = must(gpu::DeviceBuffer::create(0, size_t(out_tokens * out_cols) * sizeof(float)));
        kernels::pixtral_patch_merge_reorder(as<float>(d_src.data()), as<float>(d_dst.data()), c.nx, c.ny, c.hidden,
                                             c.begin, c.count, c.merge, stream.get());
        const std::vector<float> want = patch_merge_ref(src, c.nx, c.ny, c.hidden, c.begin, c.count, c.merge);
        CHECK(download<float>(d_dst, want.size(), stream) == want);
    }
}

TEST_CASE("pixtral 128-wide tensor-core attention matches an fp64 reference over F16 q/k/v") {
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
        bool default_scale;
    };
    for (const Case c : {Case{1, 2, false}, {36, 1, false}, {36, 16, false}, {64, 4, true}, {100, 2, false},
                         {300, 2, false}}) {
        INFO("tokens ", c.n_tokens, " heads ", c.n_heads);
        constexpr int64_t kDim = kernels::kPixtralVisionHeadDim;
        const float scale = c.default_scale ? 0.0f : 1.0f / std::sqrt(float(kDim));
        const float ref_scale = 1.0f / std::sqrt(float(kDim));
        const std::vector<uint16_t> q = to_f16(random_floats(size_t(c.n_tokens * c.n_heads * kDim), 181));
        const std::vector<uint16_t> k = to_f16(random_floats(size_t(c.n_tokens * c.n_heads * kDim), 182));
        const std::vector<uint16_t> v = to_f16(random_floats(size_t(c.n_tokens * c.n_heads * kDim), 183));
        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
        kernels::pixtral_attention_dense_tc(as<__half>(d_q.data()), as<__half>(d_k.data()), as<__half>(d_v.data()),
                                           as<float>(d_out.data()), c.n_tokens, c.n_heads, kDim, scale,
                                           stream.get());
        const std::vector<float> got = download<float>(d_out, q.size(), stream);
        std::vector<float> have, want, v_rows;
        const int64_t n_rows = c.n_tokens > 100 ? 3 : c.n_tokens;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t t = c.n_tokens > 100 ? (r == 0 ? 0 : (r == 1 ? c.n_tokens / 2 : c.n_tokens - 1)) : r;
            for (int64_t h = 0; h < c.n_heads; h += std::max<int64_t>(1, c.n_heads - 1)) {
                const std::vector<float> row =
                    attention_row_f16(q, k, v, c.n_heads, kDim, t, h, ref_scale, c.n_tokens);
                want.insert(want.end(), row.begin(), row.end());
                have.insert(have.end(), got.begin() + std::ptrdiff_t((t * c.n_heads + h) * kDim),
                            got.begin() + std::ptrdiff_t((t * c.n_heads + h + 1) * kDim));
                for (int64_t d = 0; d < kDim; ++d)
                    v_rows.push_back(from_f16(v[size_t((t * c.n_heads + h) * kDim + d)]));
            }
        }
        const Err e = compare(have, want);
        CHECK(e.rel_rms <= 1e-2);
        if (c.n_tokens == 1)
            CHECK(compare(have, v_rows).rel_rms <= 5e-4);
    }
}

TEST_CASE("pixtral tensor-core attention is CUDA-graph capturable") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    if (!kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] the tensor-core attention needs SM 8.0+");
        return;
    }
    constexpr int64_t kTokens = 100, kHeads = 2, kDim = kernels::kPixtralVisionHeadDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const std::vector<uint16_t> q = to_f16(random_floats(size_t(kTokens * kHeads * kDim), 191));
    const std::vector<uint16_t> k = to_f16(random_floats(size_t(kTokens * kHeads * kDim), 192));
    const std::vector<uint16_t> v = to_f16(random_floats(size_t(kTokens * kHeads * kDim), 193));
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto run = [&](gpu::DeviceBuffer& d_out) {
        kernels::pixtral_attention_dense_tc(as<__half>(d_q.data()), as<__half>(d_k.data()), as<__half>(d_v.data()),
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
