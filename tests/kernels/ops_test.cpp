// Unit/GPU tests for norms, RoPE, activations, router top-k and MoE combine: edge cases, ties, negative ids,
// in-place execution and CUDA graph capture.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "kernels/norm.h"
#include "kernels/rope.h"
#include "kernels/router.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <numeric>
#include <utility>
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

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

} // namespace

TEST_CASE("small ops handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::rms_norm(nullptr, nullptr, nullptr, 0, 128, 1, 1e-6f, stream.get());
    kernels::rope_neox(nullptr, nullptr, nullptr, 0, 16, 256, 64, 1e7f, stream.get());
    kernels::glu(kernels::GluAct::Silu, nullptr, nullptr, nullptr, 0, 512, stream.get());
    kernels::glu(kernels::GluAct::Silu, nullptr, nullptr, 0, 512, stream.get());
    kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, nullptr, nullptr, 0, stream.get());
    kernels::sigmoid_mul(nullptr, nullptr, nullptr, 0, stream.get());
    kernels::sigmoid_mul(nullptr, nullptr, nullptr, 0, 256, 512, stream.get());
    kernels::router_topk(nullptr, nullptr, nullptr, 0, 256, 8, 257, stream.get());
    kernels::router_sigmoid_topk(nullptr, nullptr, nullptr, nullptr, 0, 256, 8, 257, kernels::RouterBiasSpace::Score,
                                 3.16f, stream.get());
    kernels::moe_combine(nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0, 8, 2048, stream.get());
    stream.sync();
}

TEST_CASE("glu SwiGLU clamp matches reference semantics on separate and merged forms and is graph-capturable") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_rows = 4, W = 256;
    const size_t n = size_t(n_rows * W);
    auto gate = random_floats(n, 301);
    auto up = random_floats(n, 302);
    // Edge values beyond +-limit on both the gate (upper clamp only) and up (both sides).
    const float edge_gate[] = {100.0f, -100.0f, 0.25f, -0.25f};
    const float edge_up[] = {-100.0f, 100.0f, 100.0f, -100.0f};
    for (size_t i = 0; i < 4; ++i) {
        gate[i] = edge_gate[i];
        up[i] = edge_up[i];
    }
    std::vector<float> merged(size_t(n_rows * 2 * W));
    for (int64_t r = 0; r < n_rows; ++r) {
        std::copy_n(gate.data() + r * W, W, merged.data() + r * 2 * W);
        std::copy_n(up.data() + r * W, W, merged.data() + r * 2 * W + W);
    }
    auto d_gate = upload(gate, stream);
    auto d_up = upload(up, stream);
    auto d_merged = upload(merged, stream);
    auto d_sep = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto d_merged_out = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto d_sep0 = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto d_sep0b = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto d_merged0 = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto d_merged0b = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));

    // 0 disables the clamp and is bit-identical to the default argument on both forms.
    kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_sep0.data()),
                 n_rows, W, stream.get());
    kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_sep0b.data()),
                 n_rows, W, stream.get(), 0.0f);
    kernels::glu(kernels::GluAct::Silu, as<float>(d_merged.data()), as<float>(d_merged0.data()), n_rows, W,
                 stream.get());
    kernels::glu(kernels::GluAct::Silu, as<float>(d_merged.data()), as<float>(d_merged0b.data()), n_rows, W,
                 stream.get(), 0.0f);
    const auto base_sep = download<float>(d_sep0, n, stream);
    const auto base_merged = download<float>(d_merged0, n, stream);
    CHECK(same_bits(download<float>(d_sep0b, n, stream), base_sep));
    CHECK(same_bits(download<float>(d_merged0b, n, stream), base_merged));
    CHECK(same_bits(base_sep, base_merged));

    const auto clamp_pair = [&](float clamp) {
        kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_sep.data()),
                     n_rows, W, stream.get(), clamp);
        kernels::glu(kernels::GluAct::Silu, as<float>(d_merged.data()), as<float>(d_merged_out.data()), n_rows, W,
                     stream.get(), clamp);
        return std::pair{download<float>(d_sep, n, stream), download<float>(d_merged_out, n, stream)};
    };
    const auto eager = clamp_pair(0.25f);
    CHECK_FALSE(same_bits(eager.first, base_sep));
    for (const float clamp : {0.25f, 2.0f}) {
        CAPTURE(clamp);
        const auto [got_sep, got_merged] = clamp_pair(clamp);
        CHECK(same_bits(got_sep, got_merged));
        for (size_t i = 0; i < n; ++i) {
            float g = gate[i], u = up[i];
            g = std::min(g, clamp);
            u = std::clamp(u, -clamp, clamp);
            const float ref = (g / (1.0f + std::exp(-g))) * u;
            CHECK(got_sep[i] == doctest::Approx(ref).epsilon(2e-6));
        }
    }

    // CUDA graph capture and replay of both clamped forms matches the eager run bit for bit.
    auto d_graph_sep = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto d_graph_merged = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
    gpu::Graph::begin_capture(stream);
    kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_graph_sep.data()),
                 n_rows, W, stream.get(), 0.25f);
    kernels::glu(kernels::GluAct::Silu, as<float>(d_merged.data()), as<float>(d_graph_merged.data()), n_rows, W,
                 stream.get(), 0.25f);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    graph.launch(stream, 1);
    stream.sync();
    CHECK(same_bits(download<float>(d_graph_sep, n, stream), eager.first));
    CHECK(same_bits(download<float>(d_graph_merged, n, stream), eager.second));
}

TEST_CASE("unary_act ClampedSqrRelu matches the tanh-clamped squared-ReLU reference") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    std::vector<float> x = random_floats(1003, 111);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] *= 20.0f;
    x[0] = 0.0f;
    x[1] = -1e-3f;
    x[2] = 1e3f;
    auto d_x = upload(x, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
    kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, as<float>(d_x.data()), as<float>(d_out.data()),
                       int64_t(x.size()), stream.get());
    const auto got = download<float>(d_out, x.size(), stream);
    for (size_t i = 0; i < x.size(); ++i) {
        const float t = std::max(16.0f * std::tanh(x[i] * (1.0f / 16.0f)), 0.0f);
        CHECK(got[i] == doctest::Approx(t * t).epsilon(1e-4));
    }
    // In-place use is safe and bit-identical.
    auto d_inout = upload(x, stream);
    kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, as<float>(d_inout.data()), as<float>(d_inout.data()),
                       int64_t(x.size()), stream.get());
    CHECK(download<float>(d_inout, x.size(), stream) == got);
}

TEST_CASE("router_topk breaks ties to lower expert id and supports non-power-of-2 experts") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("exact ties go to lower id, including across strided 257-col rows") {
        constexpr int n_expert = 256;
        constexpr int stride = 257;
        constexpr int top_k = 8;
        std::vector<float> logits(2 * stride, -10.0f);
        // Token 0: all 256 experts equal -> expect ids 0..7 with equal weight 1/8.
        for (int e = 0; e < n_expert; ++e)
            logits[e] = 1.5f;
        logits[n_expert] = 999.0f; // shared-gate sentinel in col 256, must be ignored
        // Token 1: 12 experts tied at 5.0 at scattered indices -> expect the 8 lowest of them.
        const int tied[] = {200, 150, 100, 64, 33, 32, 31, 17, 5, 3, 255, 128};
        for (int e : tied)
            logits[stride + e] = 5.0f;
        logits[stride + n_expert] = 999.0f;

        auto d_logits = upload(logits, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, 2 * top_k * sizeof(int32_t)));
        auto d_weights = must(gpu::DeviceBuffer::create(0, 2 * top_k * sizeof(float)));
        kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_weights.data()), 2,
                             n_expert, top_k, stride, stream.get());
        const auto ids = download<int32_t>(d_ids, 2 * top_k, stream);
        const auto weights = download<float>(d_weights, 2 * top_k, stream);

        for (int k = 0; k < top_k; ++k) {
            CHECK(ids[size_t(k)] == k);
            CHECK(weights[size_t(k)] == doctest::Approx(1.0f / 8.0f));
        }
        const int expected1[top_k] = {3, 5, 17, 31, 32, 33, 64, 100};
        for (int k = 0; k < top_k; ++k) {
            CHECK(ids[size_t(top_k + k)] == expected1[k]);
            CHECK(weights[size_t(top_k + k)] == doctest::Approx(1.0f / 8.0f));
        }
    }

    SUBCASE("non-power-of-2 expert count works") {
        constexpr int n_expert = 40;
        constexpr int top_k = 4;
        std::vector<float> logits(n_expert, 0.0f);
        logits[39] = 4.0f;
        logits[31] = 3.0f;
        logits[0] = 2.0f;
        logits[15] = 1.0f;
        auto d_logits = upload(logits, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, top_k * sizeof(int32_t)));
        auto d_weights = must(gpu::DeviceBuffer::create(0, top_k * sizeof(float)));
        kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_weights.data()), 1,
                             n_expert, top_k, 0, stream.get());
        const auto ids = download<int32_t>(d_ids, top_k, stream);
        const auto weights = download<float>(d_weights, top_k, stream);
        CHECK(ids == std::vector<int32_t>{39, 31, 0, 15});
        float sum = 0.0f;
        for (float w : weights)
            sum += w;
        CHECK(sum == doctest::Approx(1.0f));
    }
}


TEST_CASE("router_sigmoid_topk selects by score-space bias key, weights by sigmoid score, and breaks ties lower id") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("score-space bias changes selection but not the selected scores") {
        const std::vector<float> logits{0.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float> bias{0.2f, 0.0f, 0.5f, -1.0f};
        auto d_l = upload(logits, stream);
        auto d_b = upload(bias, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, 2 * sizeof(int32_t)));
        auto d_w = must(gpu::DeviceBuffer::create(0, 2 * sizeof(float)));
        kernels::router_sigmoid_topk(as<float>(d_l.data()), as<float>(d_b.data()), as<int32_t>(d_ids.data()),
                                     as<float>(d_w.data()), 1, 4, 2, 0, kernels::RouterBiasSpace::Score, 3.16f,
                                     stream.get());
        const auto ids = download<int32_t>(d_ids, 2, stream);
        const auto w = download<float>(d_w, 2, stream);
        CHECK(ids == std::vector<int32_t>{2, 0});
        CHECK(w[0] == doctest::Approx(1.58f));
        CHECK(w[1] == doctest::Approx(1.58f));
    }

    SUBCASE("exact key ties go to lower expert id") {
        const std::vector<float> logits(8, 0.0f);
        const std::vector<float> bias(8, 0.0f);
        auto d_l = upload(logits, stream);
        auto d_b = upload(bias, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, 4 * sizeof(int32_t)));
        auto d_w = must(gpu::DeviceBuffer::create(0, 4 * sizeof(float)));
        kernels::router_sigmoid_topk(as<float>(d_l.data()), as<float>(d_b.data()), as<int32_t>(d_ids.data()),
                                     as<float>(d_w.data()), 1, 8, 4, 0, kernels::RouterBiasSpace::Score, 1.0f,
                                     stream.get());
        const auto ids = download<int32_t>(d_ids, 4, stream);
        const auto w = download<float>(d_w, 4, stream);
        CHECK(ids == std::vector<int32_t>{0, 1, 2, 3});
        for (float v : w)
            CHECK(v == doctest::Approx(0.25f));
    }

    SUBCASE("logit-space bias, null bias and strided rows match the CPU reference") {
        constexpr int n_expert = 512;
        constexpr int stride = 513;
        constexpr int T = 3;
        constexpr int top_k = 10;
        std::vector<float> logits(size_t(T * stride), -99.0f);
        std::vector<float> bias(static_cast<size_t>(n_expert));
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < n_expert; ++e)
                logits[size_t(t * stride + e)] =
                    float(std::sin(double(t * 131 + e * 17)) * 2.0 + std::cos(double(e * 7)) * 0.5);
        for (int e = 0; e < n_expert; ++e)
            bias[size_t(e)] = float(std::sin(double(e * 29)) * 0.3);
        auto d_l = upload(logits, stream);
        auto d_b = upload(bias, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_w = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));
        for (int mode = 0; mode < 3; ++mode) {
            const bool logit_space = mode == 0;
            const float* bias_ptr = mode == 2 ? nullptr : as<float>(d_b.data());
            const kernels::RouterBiasSpace space =
                logit_space ? kernels::RouterBiasSpace::Logit : kernels::RouterBiasSpace::Score;
            kernels::router_sigmoid_topk(as<float>(d_l.data()), bias_ptr, as<int32_t>(d_ids.data()),
                                         as<float>(d_w.data()), T, n_expert, top_k, stride, space, 3.16f,
                                         stream.get());
            const auto ids = download<int32_t>(d_ids, size_t(T * top_k), stream);
            const auto w = download<float>(d_w, size_t(T * top_k), stream);
            for (int t = 0; t < T; ++t) {
                std::vector<std::pair<float, int>> keys(static_cast<size_t>(n_expert));
                std::vector<float> scores(static_cast<size_t>(n_expert));
                for (int e = 0; e < n_expert; ++e) {
                    const float l = logits[size_t(t * stride + e)];
                    const float sc = 1.0f / (1.0f + std::exp(-l));
                    scores[size_t(e)] = sc;
                    const float b = bias_ptr != nullptr ? bias[size_t(e)] : 0.0f;
                    const float k = bias_ptr == nullptr ? sc : (logit_space ? l + b : sc + b);
                    keys[size_t(e)] = {k, e};
                }
                std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first)
                        return a.first > b.first;
                    return a.second < b.second;
                });
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k)
                    sum += scores[size_t(keys[size_t(k)].second)];
                for (int k = 0; k < top_k; ++k) {
                    CHECK(ids[size_t(t * top_k + k)] == keys[size_t(k)].second);
                    CHECK(w[size_t(t * top_k + k)] ==
                          doctest::Approx(scores[size_t(keys[size_t(k)].second)] / sum * 3.16f));
                }
            }
        }
    }
}

TEST_CASE("moe_combine skips negative route ids and supports strided gate logits and scalar tail") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    for (int64_t n_embd : {int64_t(2048), int64_t(259)}) {
        CAPTURE(n_embd);
        constexpr int64_t T = 3;
        constexpr int top_k = 8;
        constexpr int64_t gate_stride = 257;

        auto routed = random_floats(size_t(T * top_k * n_embd), 101);
        auto weights = random_floats(size_t(T * top_k), 102);
        auto shared = random_floats(size_t(T * n_embd), 103);
        auto merged = random_floats(size_t(T * gate_stride), 104);
        std::vector<int32_t> ids(size_t(T * top_k), 0);
        // Mark some routes inactive and poison their routed rows with NaN so a read would be caught.
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < top_k; ++j) {
                if ((t + j) % 3 == 0) {
                    ids[size_t(t * top_k + j)] = -1;
                    for (int64_t c = 0; c < n_embd; ++c)
                        routed[size_t((t * top_k + j) * n_embd + c)] = NAN;
                }
            }
        }

        auto d_routed = upload(routed, stream);
        auto d_weights = upload(weights, stream);
        auto d_ids = upload(ids, stream);
        auto d_shared = upload(shared, stream);
        auto d_merged = upload(merged, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));

        kernels::moe_combine(as<float>(d_routed.data()), as<float>(d_weights.data()), as<int32_t>(d_ids.data()),
                             as<float>(d_shared.data()), as<float>(d_merged.data()) + 256, gate_stride,
                             as<float>(d_out.data()), T, top_k, n_embd, stream.get());
        const auto got = download<float>(d_out, size_t(T * n_embd), stream);

        for (int64_t t = 0; t < T; ++t) {
            const float g = 1.0f / (1.0f + std::exp(-merged[size_t(t * gate_stride + 256)]));
            for (int64_t c = 0; c < n_embd; ++c) {
                float ref = 0.0f;
                for (int j = 0; j < top_k; ++j) {
                    if (ids[size_t(t * top_k + j)] >= 0)
                        ref += routed[size_t((t * top_k + j) * n_embd + c)] * weights[size_t(t * top_k + j)];
                }
                ref += shared[size_t(t * n_embd + c)] * g;
                CHECK(got[size_t(t * n_embd + c)] == doctest::Approx(ref).epsilon(1e-5));
            }
        }
    }
}

TEST_CASE("all kernels are CUDA-graph capturable") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t T = 4;
    auto d_x = upload(random_floats(size_t(T * 2048), 201), stream);
    auto d_gamma = upload(random_floats(2048, 202), stream);
    auto d_gate = upload(random_floats(size_t(T * 2048), 203), stream);
    auto d_norm_out = must(gpu::DeviceBuffer::create(0, size_t(T * 2048) * sizeof(float)));

    auto d_q = upload(random_floats(size_t(T * 16 * 256), 204), stream);
    std::vector<int32_t> pos = {0, 5, 17, 100};
    auto d_pos = upload(pos, stream);

    auto d_gu = upload(random_floats(size_t(T * 8 * 1024), 205), stream);
    auto d_glu_out = must(gpu::DeviceBuffer::create(0, size_t(T * 8 * 512) * sizeof(float)));
    auto d_unary_in = upload(random_floats(size_t(T * 2048), 209), stream);
    auto d_unary_out = must(gpu::DeviceBuffer::create(0, size_t(T * 2048) * sizeof(float)));

    auto d_logits = upload(random_floats(size_t(T * 257), 206), stream);
    auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T * 8) * sizeof(int32_t)));
    auto d_weights = must(gpu::DeviceBuffer::create(0, size_t(T * 8) * sizeof(float)));

    auto d_routed = upload(random_floats(size_t(T * 8 * 2048), 207), stream);
    auto d_shared = upload(random_floats(size_t(T * 2048), 208), stream);
    auto d_moe_out = must(gpu::DeviceBuffer::create(0, size_t(T * 2048) * sizeof(float)));
    stream.sync();

    gpu::Graph::begin_capture(stream);
    kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_norm_out.data()), T, 2048, 1, 1e-6f,
                      kernels::RmsNormEpilogue{as<float>(d_gate.data()), 1.0f, 0}, stream.get());
    kernels::rope_neox(as<float>(d_q.data()), as<int32_t>(d_pos.data()), as<float>(d_q.data()), T, 16, 256, 64, 1e7f,
                       stream.get());
    kernels::glu(kernels::GluAct::Silu, as<float>(d_gu.data()), as<float>(d_glu_out.data()), T * 8, 512, stream.get());
    kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, as<float>(d_unary_in.data()), as<float>(d_unary_out.data()),
                       T * 2048, stream.get());
    kernels::sigmoid_mul(as<float>(d_norm_out.data()), as<float>(d_gate.data()), as<float>(d_norm_out.data()), T * 2048,
                         stream.get());
    kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_weights.data()), T, 256, 8,
                         257, stream.get());
    kernels::moe_combine(as<float>(d_routed.data()), as<float>(d_weights.data()), as<int32_t>(d_ids.data()),
                         as<float>(d_shared.data()), as<float>(d_logits.data()) + 256, 257, as<float>(d_moe_out.data()),
                         T, 8, 2048, stream.get());
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));

    graph.launch(stream, 1);
    stream.sync();
    const auto out = download<float>(d_moe_out, size_t(T * 2048), stream);
    bool any_nonzero = false;
    for (float v : out) {
        CHECK(std::isfinite(v));
        if (v != 0.0f)
            any_nonzero = true;
    }
    CHECK(any_nonzero);
}
