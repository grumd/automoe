// Ops against upstream ggml (llama.cpp c59af87cb) on its CUDA backend at T = 1, 7, 512, 4096:
// RMS norm family, RoPE (including IMRoPE rope_multi reduction check and frequency factors), SwiGLU and GeGLU, sigmoid
// gate, scale and softcap, router top-k (with and without a per-expert scale), MoE combine.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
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
#include <array>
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

constexpr int64_t kOpTokens[] = {1, 7, 512, 4096};
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeBase = 1e7f;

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
    const double rel = denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2);
    return {rel, max_abs, exact};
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

TEST_CASE("rms_norm family matches ggml oracle across all variants and T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("plain, per-head Q/K, per-head indexer, per-stream HC/PLE") {
        struct Case {
            const char* name;
            int64_t row_size;
            int64_t rows_per_tok;
            int64_t gamma_rows;
        };
        const Case cases[] = {
            {"plain_2048", 2048, 1, 1}, {"qsa_qk_256", 256, 16, 1}, {"indexer_128", 128, 4, 1},
            {"hc_4x2048", 2048, 4, 4},  {"scalar_130", 130, 2, 1},
        };
        for (const Case& c : cases) {
            ErrorMetrics worst{};
            for (int64_t T : kOpTokens) {
                CAPTURE(c.name);
                CAPTURE(T);
                const int64_t n_rows = T * c.rows_per_tok;
                auto x = random_floats(size_t(n_rows * c.row_size), uint64_t(T * 100 + c.row_size));
                auto gamma = random_floats(size_t(c.gamma_rows * c.row_size), uint64_t(c.row_size * 17 + c.gamma_rows));

                auto d_x = upload(x, stream);
                auto d_g = upload(gamma, stream);
                auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
                kernels::rms_norm(as<float>(d_x.data()), as<float>(d_g.data()), as<float>(d_out.data()), n_rows,
                                  c.row_size, c.gamma_rows, kRmsEps, stream.get());
                const auto got = download<float>(d_out, x.size(), stream);

                // ggml shape: [row_size, rows_per_tok, T], gamma: [row_size, gamma_rows]
                const oracle::Input in[] = {
                    {GGML_TYPE_F32, {c.row_size, c.rows_per_tok, T, 1}, x.data()},
                    {GGML_TYPE_F32, {c.row_size, c.gamma_rows, 1, 1}, gamma.data()},
                };
                const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                    return ggml_mul(ctx, ggml_rms_norm(ctx, t[0], kRmsEps), t[1]);
                });

                const ErrorMetrics m = compare_f32(got, ref);
                worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
                worst.max_abs = std::max(worst.max_abs, m.max_abs);
                worst.exact_mismatches += m.exact_mismatches;
                CHECK(m.rel_rms < 1e-6);
                CHECK(m.max_abs < 1e-5);
            }
            std::printf("[oracle] rms_norm %-14s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", c.name,
                        worst.rel_rms, worst.max_abs, worst.exact_mismatches);
        }
    }

    SUBCASE("gated GDN out norm: rms_norm(x) * gamma * sigmoid(z)") {
        ErrorMetrics worst{};
        for (int64_t T : kOpTokens) {
            CAPTURE(T);
            constexpr int64_t G = 128;
            constexpr int64_t H = 32;
            const int64_t n_rows = T * H;
            auto x = random_floats(size_t(n_rows * G), uint64_t(T * 31 + 1));
            auto gamma = random_floats(G, 32);
            auto z = random_floats(size_t(n_rows * G), uint64_t(T * 31 + 3));

            auto d_x = upload(x, stream);
            auto d_g = upload(gamma, stream);
            auto d_z = upload(z, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::rms_norm(as<float>(d_x.data()), as<float>(d_g.data()), as<float>(d_out.data()), n_rows, G, 1,
                              kRmsEps, kernels::RmsNormEpilogue{as<float>(d_z.data()), 1.0f, 0}, stream.get());
            const auto got = download<float>(d_out, x.size(), stream);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {G, H, T, 1}, x.data()},
                {GGML_TYPE_F32, {G, 1, 1, 1}, gamma.data()},
                {GGML_TYPE_F32, {G, H, T, 1}, z.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                ggml_tensor* n = ggml_mul(ctx, ggml_rms_norm(ctx, t[0], kRmsEps), t[1]);
                return ggml_mul(ctx, n, ggml_sigmoid(ctx, t[2]));
            });

            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            worst.exact_mismatches += m.exact_mismatches;
            CHECK(m.rel_rms < 1e-6);
            CHECK(m.max_abs < 1e-5);
        }
        std::printf("[oracle] rms_norm %-14s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "gdn_out_gated",
                    worst.rel_rms, worst.max_abs, worst.exact_mismatches);
    }

    SUBCASE("GDN q/k L2 norm: rms_norm(eps/G) * 1/sqrt(G), no gamma") {
        ErrorMetrics worst{};
        for (int64_t T : kOpTokens) {
            CAPTURE(T);
            constexpr int64_t G = 128;
            constexpr int64_t H = 16;
            const int64_t n_rows = T * H;
            const float eps_l2 = kRmsEps / float(G);
            const float scale_l2 = 1.0f / std::sqrt(float(G));
            auto x = random_floats(size_t(n_rows * G), uint64_t(T * 41 + 1));

            auto d_x = upload(x, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::rms_norm(as<float>(d_x.data()), nullptr, as<float>(d_out.data()), n_rows, G, 0, eps_l2,
                              kernels::RmsNormEpilogue{nullptr, scale_l2, 0}, stream.get());
            const auto got = download<float>(d_out, x.size(), stream);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {G, H, T, 1}, x.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_scale(ctx, ggml_rms_norm(ctx, t[0], eps_l2), scale_l2);
            });

            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            worst.exact_mismatches += m.exact_mismatches;
            CHECK(m.rel_rms < 1e-6);
            CHECK(m.max_abs < 1e-5);
        }
        std::printf("[oracle] rms_norm %-14s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "gdn_l2_128",
                    worst.rel_rms, worst.max_abs, worst.exact_mismatches);
    }

    SUBCASE("strided QSA Q norm from interleaved [q | gate] (x_stride = 512)") {
        constexpr int64_t T = 7;
        constexpr int64_t H = 16;
        constexpr int64_t G = 256;
        auto qg = random_floats(size_t(T * H * 2 * G), 55);
        auto gamma = random_floats(G, 56);

        auto d_qg = upload(qg, stream);
        auto d_g = upload(gamma, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * H * G) * sizeof(float)));
        kernels::rms_norm(as<float>(d_qg.data()), as<float>(d_g.data()), as<float>(d_out.data()), T * H, G, 1, kRmsEps,
                          kernels::RmsNormEpilogue{nullptr, 1.0f, 2 * G}, stream.get());
        const auto got = download<float>(d_out, size_t(T * H * G), stream);

        std::vector<float> q_only(size_t(T * H * G));
        for (int64_t r = 0; r < T * H; ++r)
            std::copy_n(qg.data() + r * 2 * G, G, q_only.data() + r * G);
        const oracle::Input in[] = {
            {GGML_TYPE_F32, {G, H, T, 1}, q_only.data()},
            {GGML_TYPE_F32, {G, 1, 1, 1}, gamma.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_mul(ctx, ggml_rms_norm(ctx, t[0], kRmsEps), t[1]);
        });
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-6);
        CHECK(m.max_abs < 1e-5);
    }
}

TEST_CASE("rope_neox matches ggml rope_multi (IMRoPE with equal text positions) bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        const char* name;
        int64_t n_heads;
        int64_t head_dim;
        int64_t rope_dims;
    };
    const Shape shapes[] = {
        {"qsa_q_16x256", 16, 256, 64},
        {"qsa_k_2x256", 2, 256, 64},
        {"indexer_4x128", 4, 128, 64},
    };
    int sections[4] = {11, 11, 10, 0};

    for (const Shape& s : shapes) {
        ErrorMetrics worst{};
        for (int64_t T : kOpTokens) {
            CAPTURE(s.name);
            CAPTURE(T);
            auto x = random_floats(size_t(T * s.n_heads * s.head_dim), uint64_t(T * 71 + s.n_heads));
            std::vector<int32_t> pos(static_cast<size_t>(T));
            for (int64_t t = 0; t < T; ++t)
                pos[size_t(t)] = int32_t(t * 3 + 17);

            // IMRoPE expects 4 * T positions: [t_pos[0..T-1], h_pos[0..T-1], w_pos[0..T-1], e_pos[0..T-1]].
            std::vector<int32_t> mpos(size_t(4 * T));
            for (int sec = 0; sec < 4; ++sec)
                std::copy(pos.begin(), pos.end(), mpos.begin() + std::ptrdiff_t(sec * T));

            auto d_x = upload(x, stream);
            auto d_pos = upload(pos, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()), T, s.n_heads,
                               s.head_dim, s.rope_dims, kRopeBase, stream.get());
            const auto got = download<float>(d_out, x.size(), stream);

            // Also verify in-place produces the exact same bits.
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_x.data()), T, s.n_heads,
                               s.head_dim, s.rope_dims, kRopeBase, stream.get());
            const auto got_inplace = download<float>(d_x, x.size(), stream);
            CHECK(compare_f32(got_inplace, got).exact_mismatches == 0);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {s.head_dim, s.n_heads, T, 1}, x.data()},
                {GGML_TYPE_I32, {4 * T, 1, 1, 1}, mpos.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(s.rope_dims), sections, GGML_ROPE_TYPE_IMROPE, 0,
                                       kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            });

            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            worst.exact_mismatches += m.exact_mismatches;
            CHECK(m.exact_mismatches == 0);
        }
        std::printf("[oracle] rope_neox %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", s.name, worst.rel_rms,
                    worst.max_abs, worst.exact_mismatches);
    }
}

TEST_CASE("rope_neox with freq_factors matches ggml rope_ext bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // A proportional layout (the first quarter of the pairs rotate, the rest carry 1e30 and stay put) over a full
    // 512-wide head, and random factors in [1, 8) on a partial rotation.
    struct Case {
        const char* name;
        int64_t n_heads;
        int64_t head_dim;
        int64_t rope_dims;
        float base;
        bool proportional;
    };
    const Case cases[] = {
        {"prop_8x512", 8, 512, 512, 1e6f, true},
        {"rand_4x256/128", 4, 256, 128, 1e4f, false},
    };
    for (const Case& c : cases) {
        ErrorMetrics worst{};
        std::vector<float> ff(size_t(c.rope_dims / 2));
        for (size_t p = 0; p < ff.size(); ++p)
            ff[p] = c.proportional ? (p < ff.size() / 4 ? 1.0f : 1e30f) : 1.0f + 7.0f * float((p * 37) % 64) / 64.0f;
        const auto d_ff = upload(ff, stream);
        const std::vector<float> ones(ff.size(), 1.0f);
        const auto d_ones = upload(ones, stream);
        for (int64_t T : kOpTokens) {
            CAPTURE(c.name);
            CAPTURE(T);
            auto x = random_floats(size_t(T * c.n_heads * c.head_dim), uint64_t(T * 89 + c.n_heads));
            std::vector<int32_t> pos(static_cast<size_t>(T));
            for (int64_t t = 0; t < T; ++t)
                pos[size_t(t)] = int32_t(t * 5 + 3);
            auto d_x = upload(x, stream);
            auto d_pos = upload(pos, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()), T, c.n_heads,
                               c.head_dim, c.rope_dims, c.base, stream.get(), as<float>(d_ff.data()));
            const auto got = download<float>(d_out, x.size(), stream);

            // All-ones factors are bit-identical to no factors.
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()), T, c.n_heads,
                               c.head_dim, c.rope_dims, c.base, stream.get(), as<float>(d_ones.data()));
            const auto got_ones = download<float>(d_out, x.size(), stream);
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()), T, c.n_heads,
                               c.head_dim, c.rope_dims, c.base, stream.get());
            CHECK(compare_f32(got_ones, download<float>(d_out, x.size(), stream)).exact_mismatches == 0);

            // In place gives the same bits.
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_x.data()), T, c.n_heads,
                               c.head_dim, c.rope_dims, c.base, stream.get(), as<float>(d_ff.data()));
            CHECK(compare_f32(download<float>(d_x, x.size(), stream), got).exact_mismatches == 0);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {c.head_dim, c.n_heads, T, 1}, x.data()},
                {GGML_TYPE_I32, {T, 1, 1, 1}, pos.data()},
                {GGML_TYPE_F32, {int64_t(ff.size()), 1, 1, 1}, ff.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_rope_ext(ctx, t[0], t[1], t[2], int(c.rope_dims), GGML_ROPE_TYPE_NEOX, 0, c.base, 1.0f,
                                     0.0f, 1.0f, 0.0f, 0.0f);
            });
            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            worst.exact_mismatches += m.exact_mismatches;
            CHECK(m.exact_mismatches == 0);
        }
        std::printf("[oracle] rope_ff   %-14s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", c.name, worst.rel_rms,
                    worst.max_abs, worst.exact_mismatches);
    }
}

TEST_CASE("rope_mrope matches ggml IMROPE on grid positions and rope_neox bit-identically on equal ones") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        const char* name;
        int64_t n_heads;
        int64_t head_dim;
        int64_t rope_dims;
    };
    const Shape shapes[] = {
        {"qsa_q_16x256", 16, 256, 64},
        {"qsa_k_2x256", 2, 256, 64},
        {"indexer_4x128", 4, 128, 64},
    };
    int sections[4] = {11, 11, 10, 0};

    for (const Shape& s : shapes) {
        size_t equal_diffs = 0;
        size_t oracle_diffs = 0;
        ErrorMetrics worst{};
        for (int64_t T : kOpTokens) {
            CAPTURE(s.name);
            CAPTURE(T);
            auto x = random_floats(size_t(T * s.n_heads * s.head_dim), uint64_t(T * 73 + s.n_heads));

            // Text: four equal sections must reproduce rope_neox bit for bit.
            std::vector<int32_t> equal(static_cast<size_t>(4 * T));
            std::vector<int32_t> text(static_cast<size_t>(T));
            for (int64_t t = 0; t < T; ++t) {
                text[size_t(t)] = int32_t(t * 3 + 17);
                for (int sec = 0; sec < 4; ++sec)
                    equal[size_t(sec * T + t)] = text[size_t(t)];
            }
            auto d_x = upload(x, stream);
            auto d_text = upload(text, stream);
            auto d_equal = upload(equal, stream);
            auto d_neox = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            auto d_mrope = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_text.data()), as<float>(d_neox.data()), T,
                               s.n_heads, s.head_dim, s.rope_dims, kRopeBase, stream.get());
            kernels::rope_mrope(as<float>(d_x.data()), as<int32_t>(d_equal.data()), as<float>(d_mrope.data()), T,
                                s.n_heads, s.head_dim, s.rope_dims, sections, kRopeBase, stream.get());
            equal_diffs += compare_f32(download<float>(d_mrope, x.size(), stream),
                                       download<float>(d_neox, x.size(), stream))
                               .exact_mismatches;

            // ggml IMROPE with the same equal positions: still bit-exact.
            const oracle::Input in_eq[] = {
                {GGML_TYPE_F32, {s.head_dim, s.n_heads, T, 1}, x.data()},
                {GGML_TYPE_I32, {4 * T, 1, 1, 1}, equal.data()},
            };
            const auto ref_eq = oracle::run(in_eq, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(s.rope_dims), sections,
                                       GGML_ROPE_TYPE_IMROPE, 0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            });
            equal_diffs += compare_f32(download<float>(d_mrope, x.size(), stream), ref_eq).exact_mismatches;

            // An image-like table: t advances by one per cell, y/x by the grid, z stays 0. Distinct sections must
            // match ggml's IMROPE exactly, not just closely.
            std::vector<int32_t> grid(static_cast<size_t>(4 * T));
            for (int64_t t = 0; t < T; ++t) {
                grid[size_t(t)] = int32_t(10 + t);
                grid[size_t(T + t)] = int32_t(100 + 2 * t);
                grid[size_t(2 * T + t)] = int32_t(1000 + t);
                grid[size_t(3 * T + t)] = 0;
            }
            auto d_grid = upload(grid, stream);
            kernels::rope_mrope(as<float>(d_x.data()), as<int32_t>(d_grid.data()), as<float>(d_mrope.data()), T,
                                s.n_heads, s.head_dim, s.rope_dims, sections, kRopeBase, stream.get());
            const auto got = download<float>(d_mrope, x.size(), stream);
            const oracle::Input in_grid[] = {
                {GGML_TYPE_F32, {s.head_dim, s.n_heads, T, 1}, x.data()},
                {GGML_TYPE_I32, {4 * T, 1, 1, 1}, grid.data()},
            };
            const auto ref = oracle::run(in_grid, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(s.rope_dims), sections,
                                       GGML_ROPE_TYPE_IMROPE, 0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            });
            const ErrorMetrics m = compare_f32(got, ref);
            oracle_diffs += m.exact_mismatches;
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
        }
        CHECK(equal_diffs == 0);
        CHECK(oracle_diffs == 0);
        std::printf("[oracle] rope_mrope %-13s equal bit_diffs=%zu grid rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n",
                    s.name, equal_diffs, worst.rel_rms, worst.max_abs, oracle_diffs);
    }
}

TEST_CASE("rope_neox and rope_mrope with YaRN and linear scaling match ggml rope_multi bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        const char* name;
        int64_t n_heads;
        int64_t head_dim;
        int64_t rope_dims;
    };
    const Shape shapes[] = {
        {"qsa_q_24x256", 24, 256, 64},
        {"qsa_k_2x256", 2, 256, 64},
        {"indexer_4x128", 4, 128, 64},
    };
    const kernels::RopeYarn configs[] = {
        // Agnes 3.1 Pro YaRN (factor=4, orig_ctx=262144, beta_fast=32, beta_slow=1)
        {.freq_scale = 0.25f, .ext_factor = 1.0f, .attn_factor = 1.0f, .beta_fast = 32.0f, .beta_slow = 1.0f, .n_ctx_orig = 262144},
        // Linear scaling (factor=2)
        {.freq_scale = 0.5f, .ext_factor = 0.0f, .attn_factor = 1.0f, .beta_fast = 32.0f, .beta_slow = 1.0f, .n_ctx_orig = 262144},
    };
    int sections[4] = {11, 11, 10, 0};

    for (const kernels::RopeYarn& yarn : configs) {
        for (const Shape& s : shapes) {
            size_t equal_diffs = 0;
            size_t grid_diffs = 0;
            for (int64_t T : {int64_t(1), int64_t(7), int64_t(64)}) {
                auto x = random_floats(size_t(T * s.n_heads * s.head_dim), uint64_t(T * 101 + s.n_heads));
                std::vector<int32_t> text(static_cast<size_t>(T));
                std::vector<int32_t> equal(static_cast<size_t>(4 * T));
                std::vector<int32_t> grid(static_cast<size_t>(4 * T));
                for (int64_t t = 0; t < T; ++t) {
                    text[size_t(t)] = int32_t(300000 + t * 5);
                    for (int sec = 0; sec < 4; ++sec)
                        equal[size_t(sec * T + t)] = text[size_t(t)];
                    grid[size_t(t)] = int32_t(10 + t);
                    grid[size_t(T + t)] = int32_t(100 + 2 * t);
                    grid[size_t(2 * T + t)] = int32_t(1000 + t);
                    grid[size_t(3 * T + t)] = 0;
                }
                auto d_x = upload(x, stream);
                auto d_text = upload(text, stream);
                auto d_equal = upload(equal, stream);
                auto d_grid = upload(grid, stream);
                auto d_neox = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
                auto d_mrope = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));

                kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_text.data()), as<float>(d_neox.data()), T,
                                   s.n_heads, s.head_dim, s.rope_dims, kRopeBase, stream.get(), nullptr, yarn);
                kernels::rope_mrope(as<float>(d_x.data()), as<int32_t>(d_equal.data()), as<float>(d_mrope.data()), T,
                                    s.n_heads, s.head_dim, s.rope_dims, sections, kRopeBase, stream.get(), yarn);
                equal_diffs += compare_f32(download<float>(d_mrope, x.size(), stream),
                                           download<float>(d_neox, x.size(), stream))
                                   .exact_mismatches;

                const oracle::Input in_eq[] = {
                    {GGML_TYPE_F32, {s.head_dim, s.n_heads, T, 1}, x.data()},
                    {GGML_TYPE_I32, {4 * T, 1, 1, 1}, equal.data()},
                };
                const auto ref_eq = oracle::run(in_eq, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                    return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(s.rope_dims), sections,
                                           GGML_ROPE_TYPE_IMROPE, yarn.n_ctx_orig, kRopeBase, yarn.freq_scale,
                                           yarn.ext_factor, yarn.attn_factor, yarn.beta_fast, yarn.beta_slow);
                });
                equal_diffs += compare_f32(download<float>(d_neox, x.size(), stream), ref_eq).exact_mismatches;

                kernels::rope_mrope(as<float>(d_x.data()), as<int32_t>(d_grid.data()), as<float>(d_mrope.data()), T,
                                    s.n_heads, s.head_dim, s.rope_dims, sections, kRopeBase, stream.get(), yarn);
                const oracle::Input in_grid[] = {
                    {GGML_TYPE_F32, {s.head_dim, s.n_heads, T, 1}, x.data()},
                    {GGML_TYPE_I32, {4 * T, 1, 1, 1}, grid.data()},
                };
                const auto ref_grid = oracle::run(in_grid, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                    return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(s.rope_dims), sections,
                                           GGML_ROPE_TYPE_IMROPE, yarn.n_ctx_orig, kRopeBase, yarn.freq_scale,
                                           yarn.ext_factor, yarn.attn_factor, yarn.beta_fast, yarn.beta_slow);
                });
                grid_diffs += compare_f32(download<float>(d_mrope, x.size(), stream), ref_grid).exact_mismatches;
            }
            CHECK(equal_diffs == 0);
            CHECK(grid_diffs == 0);
        }
    }
}

TEST_CASE("glu (SwiGLU, GeGLU), sigmoid_mul, scale and softcap match ggml oracle at T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    for (const kernels::GluAct act : {kernels::GluAct::Silu, kernels::GluAct::GeluTanh}) {
        const bool silu = act == kernels::GluAct::Silu;
        CAPTURE(silu);
        ErrorMetrics worst_sep{};
        ErrorMetrics worst_merged{};
        for (int64_t T : kOpTokens) {
            CAPTURE(T);
            constexpr int64_t W = 512;
            const int64_t n_rows = T * 8;
            auto gate = random_floats(size_t(n_rows * W), uint64_t(T * 83 + 1));
            auto up = random_floats(size_t(n_rows * W), uint64_t(T * 83 + 2));

            std::vector<float> merged(size_t(n_rows * 2 * W));
            for (int64_t r = 0; r < n_rows; ++r) {
                std::copy_n(gate.data() + r * W, W, merged.data() + r * 2 * W);
                std::copy_n(up.data() + r * W, W, merged.data() + r * 2 * W + W);
            }

            auto d_gate = upload(gate, stream);
            auto d_up = upload(up, stream);
            auto d_merged = upload(merged, stream);
            auto d_out_sep = must(gpu::DeviceBuffer::create(0, gate.size() * sizeof(float)));
            auto d_out_merged = must(gpu::DeviceBuffer::create(0, gate.size() * sizeof(float)));

            kernels::glu(act, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_out_sep.data()), n_rows, W,
                         stream.get());
            kernels::glu(act, as<float>(d_merged.data()), as<float>(d_out_merged.data()), n_rows, W, stream.get());
            const auto got_sep = download<float>(d_out_sep, gate.size(), stream);
            const auto got_merged = download<float>(d_out_merged, gate.size(), stream);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {W, 8, T, 1}, gate.data()},
                {GGML_TYPE_F32, {W, 8, T, 1}, up.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return silu ? ggml_swiglu_split(ctx, t[0], t[1]) : ggml_geglu_split(ctx, t[0], t[1]);
            });

            const ErrorMetrics ms = compare_f32(got_sep, ref);
            const ErrorMetrics mm = compare_f32(got_merged, ref);
            worst_sep.rel_rms = std::max(worst_sep.rel_rms, ms.rel_rms);
            worst_sep.max_abs = std::max(worst_sep.max_abs, ms.max_abs);
            worst_sep.exact_mismatches += ms.exact_mismatches;
            worst_merged.rel_rms = std::max(worst_merged.rel_rms, mm.rel_rms);
            worst_merged.max_abs = std::max(worst_merged.max_abs, mm.max_abs);
            worst_merged.exact_mismatches += mm.exact_mismatches;
            CHECK(ms.exact_mismatches == 0);
            CHECK(mm.exact_mismatches == 0);
        }
        const char* name = silu ? "swiglu" : "geglu";
        std::printf("[oracle] %-9s %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", name, "separate",
                    worst_sep.rel_rms, worst_sep.max_abs, worst_sep.exact_mismatches);
        std::printf("[oracle] %-9s %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", name, "merged",
                    worst_merged.rel_rms, worst_merged.max_abs, worst_merged.exact_mismatches);
    }

    // Clamped SwiGLU (ggml_swiglu_clamp): upper-clamp gate, symmetric up clamp, both separate and merged forms.
    {
        constexpr float kClamp = 0.25f;
        ErrorMetrics worst_sep{};
        ErrorMetrics worst_merged{};
        for (int64_t T : kOpTokens) {
            CAPTURE(T);
            constexpr int64_t W = 512;
            const int64_t n_rows = T * 8;
            auto gate = random_floats(size_t(n_rows * W), uint64_t(T * 89 + 1));
            auto up = random_floats(size_t(n_rows * W), uint64_t(T * 89 + 2));
            const float edge_gate[] = {10.0f, -10.0f, 0.25f, -0.25f};
            const float edge_up[] = {-10.0f, 10.0f, 10.0f, -10.0f};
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
            auto d_out_sep = must(gpu::DeviceBuffer::create(0, gate.size() * sizeof(float)));
            auto d_out_merged = must(gpu::DeviceBuffer::create(0, gate.size() * sizeof(float)));
            kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()),
                         as<float>(d_out_sep.data()), n_rows, W, stream.get(), kClamp);
            kernels::glu(kernels::GluAct::Silu, as<float>(d_merged.data()), as<float>(d_out_merged.data()), n_rows, W,
                         stream.get(), kClamp);
            const auto got_sep = download<float>(d_out_sep, gate.size(), stream);
            const auto got_merged = download<float>(d_out_merged, gate.size(), stream);
            const oracle::Input in[] = {
                {GGML_TYPE_F32, {W, 8, T, 1}, gate.data()},
                {GGML_TYPE_F32, {W, 8, T, 1}, up.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_swiglu_clamp(ctx, t[0], t[1], kClamp);
            });
            const ErrorMetrics ms = compare_f32(got_sep, ref);
            const ErrorMetrics mm = compare_f32(got_merged, ref);
            worst_sep.rel_rms = std::max(worst_sep.rel_rms, ms.rel_rms);
            worst_sep.max_abs = std::max(worst_sep.max_abs, ms.max_abs);
            worst_sep.exact_mismatches += ms.exact_mismatches;
            worst_merged.rel_rms = std::max(worst_merged.rel_rms, mm.rel_rms);
            worst_merged.max_abs = std::max(worst_merged.max_abs, mm.max_abs);
            worst_merged.exact_mismatches += mm.exact_mismatches;
            CHECK(ms.exact_mismatches == 0);
            CHECK(mm.exact_mismatches == 0);
        }
        std::printf("[oracle] swiglu_clamp %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "separate",
                    worst_sep.rel_rms, worst_sep.max_abs, worst_sep.exact_mismatches);
        std::printf("[oracle] swiglu_clamp %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "merged",
                    worst_merged.rel_rms, worst_merged.max_abs, worst_merged.exact_mismatches);
    }

    SUBCASE("sigmoid_mul flat and strided") {
        ErrorMetrics worst{};
        for (int64_t T : kOpTokens) {
            CAPTURE(T);
            constexpr int64_t D = 4096;
            auto x = random_floats(size_t(T * D), uint64_t(T * 97 + 1));
            auto g = random_floats(size_t(T * D), uint64_t(T * 97 + 2));

            auto d_x = upload(x, stream);
            auto d_g = upload(g, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            kernels::sigmoid_mul(as<float>(d_x.data()), as<float>(d_g.data()), as<float>(d_out.data()), T * D,
                                 stream.get());
            const auto got = download<float>(d_out, x.size(), stream);

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {D, T, 1, 1}, x.data()},
                {GGML_TYPE_F32, {D, T, 1, 1}, g.data()},
            };
            const auto ref = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return ggml_mul(ctx, t[0], ggml_sigmoid(ctx, t[1]));
            });

            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            worst.exact_mismatches += m.exact_mismatches;
            CHECK(m.exact_mismatches == 0);
        }
        std::printf("[oracle] sig_mul   %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "4096_flat",
                    worst.rel_rms, worst.max_abs, worst.exact_mismatches);
    }
}

TEST_CASE("scale and softcap match ggml scale and scale-tanh-scale bit-identically at T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr float kScale = 53.0659f; // sqrt(2816), an embedding scale
    constexpr float kCap = 30.0f;
    ErrorMetrics worst_scale{};
    ErrorMetrics worst_cap{};
    for (int64_t T : kOpTokens) {
        CAPTURE(T);
        constexpr int64_t D = 4096;
        auto x = random_floats(size_t(T * D), uint64_t(T * 101 + 3));
        for (float& v : x)
            v *= 100.0f; // reach tanh's saturated range, like final logits
        auto d_x = upload(x, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        const oracle::Input in[] = {{GGML_TYPE_F32, {D, T, 1, 1}, x.data()}};

        kernels::scale(as<float>(d_x.data()), as<float>(d_out.data()), T * D, kScale, stream.get());
        const auto got_scale = download<float>(d_out, x.size(), stream);
        const auto ref_scale = oracle::run(
            in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) { return ggml_scale(ctx, t[0], kScale); });

        kernels::softcap(as<float>(d_x.data()), as<float>(d_out.data()), T * D, kCap, stream.get());
        const auto got_cap = download<float>(d_out, x.size(), stream);
        const auto ref_cap = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, t[0], 1.0f / kCap)), kCap);
        });
        // In place gives the same bits.
        kernels::softcap(as<float>(d_x.data()), as<float>(d_x.data()), T * D, kCap, stream.get());
        CHECK(compare_f32(download<float>(d_x, x.size(), stream), got_cap).exact_mismatches == 0);

        const ErrorMetrics ms = compare_f32(got_scale, ref_scale);
        const ErrorMetrics mc = compare_f32(got_cap, ref_cap);
        worst_scale.rel_rms = std::max(worst_scale.rel_rms, ms.rel_rms);
        worst_scale.max_abs = std::max(worst_scale.max_abs, ms.max_abs);
        worst_scale.exact_mismatches += ms.exact_mismatches;
        worst_cap.rel_rms = std::max(worst_cap.rel_rms, mc.rel_rms);
        worst_cap.max_abs = std::max(worst_cap.max_abs, mc.max_abs);
        worst_cap.exact_mismatches += mc.exact_mismatches;
        CHECK(ms.exact_mismatches == 0);
        CHECK(mc.exact_mismatches == 0);
    }
    std::printf("[oracle] scale     %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "4096", worst_scale.rel_rms,
                worst_scale.max_abs, worst_scale.exact_mismatches);
    std::printf("[oracle] softcap   %-13s worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", "4096_cap30",
                worst_cap.rel_rms, worst_cap.max_abs, worst_cap.exact_mismatches);
}

TEST_CASE("router_topk matches ggml fused topk-moe bit-identically at T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int n_expert = 256;
    constexpr int top_k = 8;
    constexpr int stride = 257;

    ErrorMetrics worst_w{};
    size_t id_mismatches = 0;

    for (int64_t T : kOpTokens) {
        CAPTURE(T);
        auto logits_256 = random_floats(size_t(T * n_expert), uint64_t(T * 131 + 7));
        // Embed into 257-column strided layout with a large sentinel in column 256.
        std::vector<float> logits_257(size_t(T * stride), 100.0f);
        for (int64_t t = 0; t < T; ++t)
            std::copy_n(logits_256.data() + t * n_expert, n_expert, logits_257.data() + t * stride);

        auto d_logits = upload(logits_257, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_weights = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));

        kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_weights.data()), T,
                             n_expert, top_k, stride, stream.get());
        const auto got_ids = download<int32_t>(d_ids, size_t(T * top_k), stream);
        const auto got_w = download<float>(d_weights, size_t(T * top_k), stream);

        // Build llama.cpp's exact build_moe_ffn graph so ggml-cuda fuses it into topk_moe_cuda.
        // Do not add ggml_cont(selected) because an extra consumer disables ggml's topk-moe fusion.
        // ggml_argsort_top_k returns a view with row stride n_expert; extract the first top_k of each row.
        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_expert, T, 1, 1}, logits_256.data()},
        };
        const auto outs = oracle::run_multi(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* probs = ggml_soft_max(ctx, t[0]);
            ggml_tensor* selected = ggml_argsort_top_k(ctx, probs, top_k);
            ggml_tensor* weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, T), selected);
            weights = ggml_reshape_2d(ctx, weights, top_k, T);
            ggml_tensor* wsum = ggml_sum_rows(ctx, weights);
            wsum = ggml_clamp(ctx, wsum, kernels::kRouterNormClamp, INFINITY);
            weights = ggml_div(ctx, weights, wsum);
            weights = ggml_reshape_3d(ctx, weights, 1, top_k, T);
            // Trailing scale(1.0) avoids an OOB nodes[node_idx] read in upstream ggml fusion.cu:810 when RESHAPE is
            // the last node in the graph, and still triggers fused topk_moe_cuda.
            weights = ggml_scale(ctx, weights, 1.0f);
            return std::vector<ggml_tensor*>{weights, selected};
        });

        const auto ref_w = outs[0].as_f32();
        const auto ref_ids_raw = outs[1].as_i32();
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < top_k; ++j) {
                if (got_ids[size_t(t * top_k + j)] != ref_ids_raw[size_t(t * n_expert + j)])
                    ++id_mismatches;
            }
        }
        const ErrorMetrics mw = compare_f32(got_w, ref_w);
        worst_w.rel_rms = std::max(worst_w.rel_rms, mw.rel_rms);
        worst_w.max_abs = std::max(worst_w.max_abs, mw.max_abs);
        worst_w.exact_mismatches += mw.exact_mismatches;
        CHECK(id_mismatches == 0);
        CHECK(mw.exact_mismatches == 0);
    }
    std::printf("[oracle] router    256->8        worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu id_diffs=%zu\n",
                worst_w.rel_rms, worst_w.max_abs, worst_w.exact_mismatches, id_mismatches);

    SUBCASE("tie-breaking agrees with ggml fused topk-moe (lower id wins)") {
        std::vector<float> tied_logits(n_expert, -5.0f);
        for (int e : {255, 200, 128, 64, 32, 31, 15, 7, 3, 1})
            tied_logits[size_t(e)] = 2.0f;

        auto d_logits = upload(tied_logits, stream);
        auto d_ids = must(gpu::DeviceBuffer::create(0, top_k * sizeof(int32_t)));
        auto d_weights = must(gpu::DeviceBuffer::create(0, top_k * sizeof(float)));
        kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_weights.data()), 1,
                             n_expert, top_k, 0, stream.get());
        const auto got_ids = download<int32_t>(d_ids, top_k, stream);
        const auto got_w = download<float>(d_weights, top_k, stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_expert, 1, 1, 1}, tied_logits.data()},
        };
        const auto outs = oracle::run_multi(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* probs = ggml_soft_max(ctx, t[0]);
            ggml_tensor* selected = ggml_argsort_top_k(ctx, probs, top_k);
            ggml_tensor* weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, 1), selected);
            weights = ggml_reshape_2d(ctx, weights, top_k, 1);
            ggml_tensor* wsum = ggml_sum_rows(ctx, weights);
            wsum = ggml_clamp(ctx, wsum, kernels::kRouterNormClamp, INFINITY);
            weights = ggml_div(ctx, weights, wsum);
            weights = ggml_reshape_3d(ctx, weights, 1, top_k, 1);
            weights = ggml_scale(ctx, weights, 1.0f);
            return std::vector<ggml_tensor*>{weights, selected};
        });
        const auto ref_ids_raw = outs[1].as_i32();
        std::vector<int32_t> ref_ids(ref_ids_raw.begin(), ref_ids_raw.begin() + top_k);
        CHECK(got_ids == ref_ids);
        CHECK(compare_f32(got_w, outs[0].as_f32()).exact_mismatches == 0);
    }
}

TEST_CASE("router_topk expert_scale folds a per-expert scale into the renormalized weights at T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int top_k = 8;
    for (const int n_expert : {128, 256}) {
        std::vector<float> scale(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e)
            scale[size_t(e)] = 0.25f + float((e * 53) % 97) / 32.0f;
        const auto d_scale = upload(scale, stream);
        ErrorMetrics worst_fold{};
        ErrorMetrics worst_graph{};
        size_t id_mismatches = 0;
        for (int64_t T : kOpTokens) {
            CAPTURE(n_expert);
            CAPTURE(T);
            auto logits = random_floats(size_t(T * n_expert), uint64_t(T * 137 + n_expert));
            auto d_logits = upload(logits, stream);
            auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
            auto d_w = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));
            auto d_ids_s = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
            auto d_w_s = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));
            kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_w.data()), T,
                                 n_expert, top_k, 0, stream.get());
            kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids_s.data()), as<float>(d_w_s.data()), T,
                                 n_expert, top_k, 0, stream.get(), as<float>(d_scale.data()));
            const auto ids = download<int32_t>(d_ids, size_t(T * top_k), stream);
            const auto w = download<float>(d_w, size_t(T * top_k), stream);
            const auto ids_s = download<int32_t>(d_ids_s, size_t(T * top_k), stream);
            const auto w_s = download<float>(d_w_s, size_t(T * top_k), stream);
            CHECK(ids_s == ids);

            // The unscaled weights are ggml's fused topk-moe bits (test above); the scale multiplies them in fp32.
            std::vector<float> fold(w.size());
            for (size_t i = 0; i < w.size(); ++i)
                fold[i] = w[i] * scale[size_t(ids[i])];

            // llama.cpp's graph: renormalized weights times the gathered per-expert scale (ggml_div, so not fused).
            const oracle::Input in[] = {
                {GGML_TYPE_F32, {n_expert, T, 1, 1}, logits.data()},
                {GGML_TYPE_F32, {1, n_expert, 1, 1}, scale.data()},
            };
            const auto outs = oracle::run_multi(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                ggml_tensor* probs = ggml_soft_max(ctx, t[0]);
                ggml_tensor* selected = ggml_argsort_top_k(ctx, probs, top_k);
                ggml_tensor* weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, T), selected);
                weights = ggml_reshape_2d(ctx, weights, top_k, T);
                ggml_tensor* wsum = ggml_sum_rows(ctx, weights);
                wsum = ggml_clamp(ctx, wsum, kernels::kRouterNormClamp, INFINITY);
                weights = ggml_div(ctx, weights, wsum);
                weights = ggml_reshape_3d(ctx, weights, 1, top_k, T);
                ggml_tensor* sel = ggml_reshape_1d(ctx, ggml_cont(ctx, selected), top_k * T);
                weights = ggml_mul(ctx, weights, ggml_reshape_3d(ctx, ggml_get_rows(ctx, t[1], sel), 1, top_k, T));
                return std::vector<ggml_tensor*>{weights, selected};
            });
            const auto ref_ids_raw = outs[1].as_i32();
            for (int64_t t = 0; t < T; ++t)
                for (int j = 0; j < top_k; ++j)
                    if (ids_s[size_t(t * top_k + j)] != ref_ids_raw[size_t(t * n_expert + j)])
                        ++id_mismatches;
            const ErrorMetrics mf = compare_f32(w_s, fold);
            const ErrorMetrics mg = compare_f32(w_s, outs[0].as_f32());
            worst_fold.exact_mismatches += mf.exact_mismatches;
            worst_graph.rel_rms = std::max(worst_graph.rel_rms, mg.rel_rms);
            worst_graph.max_abs = std::max(worst_graph.max_abs, mg.max_abs);
            worst_graph.exact_mismatches += mg.exact_mismatches;
            CHECK(mf.exact_mismatches == 0);
            CHECK(mg.rel_rms <= 1e-6);
        }
        CHECK(id_mismatches == 0);
        std::printf(
            "[oracle] router_s  %3d->8        vs ggml graph rel_rms=%.3e max_abs=%.3e bit_diffs=%zu id_diffs=%zu; "
            "vs fold bit_diffs=%zu\n",
            n_expert, worst_graph.rel_rms, worst_graph.max_abs, worst_graph.exact_mismatches, id_mismatches,
            worst_fold.exact_mismatches);
    }
}

TEST_CASE("moe_combine matches ggml oracle at T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int top_k = 8;
    constexpr int64_t n_embd = 2048;

    ErrorMetrics worst{};
    for (int64_t T : kOpTokens) {
        CAPTURE(T);
        auto routed = random_floats(size_t(T * top_k * n_embd), uint64_t(T * 151 + 1));
        auto weights = random_floats(size_t(T * top_k), uint64_t(T * 151 + 2));
        auto shared = random_floats(size_t(T * n_embd), uint64_t(T * 151 + 3));
        auto gate = random_floats(size_t(T), uint64_t(T * 151 + 4));

        auto d_routed = upload(routed, stream);
        auto d_weights = upload(weights, stream);
        auto d_shared = upload(shared, stream);
        auto d_gate = upload(gate, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));

        kernels::moe_combine(as<float>(d_routed.data()), as<float>(d_weights.data()), nullptr,
                             as<float>(d_shared.data()), as<float>(d_gate.data()), 1, as<float>(d_out.data()), T, top_k,
                             n_embd, stream.get());
        const auto got = download<float>(d_out, size_t(T * n_embd), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_embd, top_k, T, 1}, routed.data()},
            {GGML_TYPE_F32, {1, top_k, T, 1}, weights.data()},
            {GGML_TYPE_F32, {n_embd, T, 1, 1}, shared.data()},
            {GGML_TYPE_F32, {1, T, 1, 1}, gate.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* weighted = ggml_mul(ctx, t[0], t[1]);
            ggml_tensor* cur = ggml_view_2d(ctx, weighted, n_embd, T, weighted->nb[2], 0);
            for (int j = 1; j < top_k; ++j) {
                ggml_tensor* v = ggml_view_2d(ctx, weighted, n_embd, T, weighted->nb[2], size_t(j) * weighted->nb[1]);
                cur = ggml_add(ctx, cur, v);
            }
            ggml_tensor* sh_gated = ggml_mul(ctx, t[2], ggml_sigmoid(ctx, t[3]));
            return ggml_add(ctx, cur, sh_gated);
        });

        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        worst.exact_mismatches += m.exact_mismatches;
        // Fused FMA in moe_combine vs separate ggml_mul + ggml_add: within ~1e-6 rel-RMS.
        CHECK(m.rel_rms < 1e-6);
        CHECK(m.max_abs < 1e-5);
    }
    std::printf("[oracle] moe_comb  8x2048+sh     worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms,
                worst.max_abs, worst.exact_mismatches);
}

TEST_CASE("rms_norm_add and rms_norm_dual are bit-identical to the unfused kernels") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    for (const int64_t row_size : {64, 2816}) {
        for (const int64_t n_rows : {1, 7, 512}) {
            CAPTURE(row_size);
            CAPTURE(n_rows);
            auto res = random_floats(size_t(n_rows * row_size), 11 + uint64_t(n_rows));
            auto add = random_floats(size_t(n_rows * row_size), 12 + uint64_t(n_rows));
            auto gamma = random_floats(size_t(row_size), 13 + uint64_t(row_size));
            auto gamma1 = random_floats(size_t(row_size), 14 + uint64_t(row_size));
            const auto d_add = upload(add, stream);
            const auto d_gamma = upload(gamma, stream);
            const auto d_gamma1 = upload(gamma1, stream);
            const size_t q8_bytes = kernels::q8_1_bytes(row_size, n_rows);
            for (const bool with_q8 : {false, true}) {
                auto d_res_f = upload(res, stream);
                auto d_out_f = must(gpu::DeviceBuffer::create(0, res.size() * sizeof(float)));
                auto d_q8_f = must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 16)));
                gpu::memset_async(d_q8_f.data(), 0, d_q8_f.bytes(), stream);
                kernels::rms_norm_add(as<float>(d_res_f.data()), as<float>(d_add.data()), as<float>(d_gamma.data()),
                                      as<float>(d_out_f.data()), n_rows, row_size, 1, kRmsEps, stream.get(),
                                      with_q8 ? kernels::Q8_1Out{d_q8_f.data(), row_size} : kernels::Q8_1Out{});
                auto d_res_r = upload(res, stream);
                auto d_out_r = must(gpu::DeviceBuffer::create(0, res.size() * sizeof(float)));
                auto d_q8_r = must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 16)));
                gpu::memset_async(d_q8_r.data(), 0, d_q8_r.bytes(), stream);
                kernels::add_inplace(as<float>(d_res_r.data()), as<float>(d_add.data()),
                                     int64_t(res.size()), stream.get());
                kernels::rms_norm(as<float>(d_res_r.data()), as<float>(d_gamma.data()),
                                  as<float>(d_out_r.data()), n_rows, row_size, 1, kRmsEps, stream.get(),
                                  with_q8 ? kernels::Q8_1Out{d_q8_r.data(), row_size} : kernels::Q8_1Out{});
                const auto h_res_f = download<float>(d_res_f, res.size(), stream);
                const auto h_res_r = download<float>(d_res_r, res.size(), stream);
                const auto h_out_f = download<float>(d_out_f, res.size(), stream);
                const auto h_out_r = download<float>(d_out_r, res.size(), stream);
                CHECK(std::memcmp(h_res_f.data(), h_res_r.data(), res.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(h_out_f.data(), h_out_r.data(), res.size() * sizeof(float)) == 0);
                if (with_q8) {
                    const auto q_f = download<uint8_t>(d_q8_f, q8_bytes, stream);
                    const auto q_r = download<uint8_t>(d_q8_r, q8_bytes, stream);
                    CHECK(std::memcmp(q_f.data(), q_r.data(), q8_bytes) == 0);
                }
            }
            for (const float scale1 : {1.0f, 0.0185f}) {
                const auto d_x = upload(res, stream);
                auto d_o0_f = must(gpu::DeviceBuffer::create(0, res.size() * sizeof(float)));
                auto d_o1_f = must(gpu::DeviceBuffer::create(0, res.size() * sizeof(float)));
                kernels::rms_norm_dual(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_o0_f.data()),
                                       as<float>(d_gamma1.data()), as<float>(d_o1_f.data()), n_rows, row_size, 1,
                                       kRmsEps, scale1, stream.get());
                auto d_o0_r = must(gpu::DeviceBuffer::create(0, res.size() * sizeof(float)));
                auto d_o1_r = must(gpu::DeviceBuffer::create(0, res.size() * sizeof(float)));
                kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_o0_r.data()), n_rows,
                                  row_size, 1, kRmsEps, stream.get());
                kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma1.data()), as<float>(d_o1_r.data()), n_rows,
                                  row_size, 1, kRmsEps, kernels::RmsNormEpilogue{.scale = scale1}, stream.get());
                const auto h_o0_f = download<float>(d_o0_f, res.size(), stream);
                const auto h_o0_r = download<float>(d_o0_r, res.size(), stream);
                const auto h_o1_f = download<float>(d_o1_f, res.size(), stream);
                const auto h_o1_r = download<float>(d_o1_r, res.size(), stream);
                CHECK(std::memcmp(h_o0_f.data(), h_o0_r.data(), res.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(h_o1_f.data(), h_o1_r.data(), res.size() * sizeof(float)) == 0);
            }
        }
    }
}
