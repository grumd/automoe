// GDP ops against upstream ggml (llama.cpp c59af87cb) on its CUDA backend where semantics agree:
// - gdp_gates vs ggml sigmoid / softplus * ssm_a (-exp(A_log), stored pre-transformed by conversion) at 24 heads,
//   3 Householders, T = 1, 7, 512
// - gdp_conv_silu vs ggml_ssm_conv + ggml_silu at GDP Nano's conv_dim = 16896, width 4, T = 1, 7, 64
// - gdp_recurrent with 1 Householder vs ggml_gated_delta_net_ext (q/k normalized, 64/64 dims, T = 1, 7, 64).
// The 3-Householder expansion itself is checked against Mistral's fp64 reference in gdp_test.cpp.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/gdp.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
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

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double d2 = 0.0, r2 = 0.0, mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        d2 += d * d;
        r2 += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, std::abs(d));
    }
    const double den = std::sqrt(r2);
    return {den > 0.0 ? std::sqrt(d2) / den : std::sqrt(d2), mx};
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

std::vector<float> random_range(size_t n, uint64_t seed, float lo, float hi) {
    auto v = random_floats(n, seed);
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    for (float& x : v)
        x = mid + half * x;
    return v;
}

void l2_normalize_rows(std::vector<float>& x, int64_t head_dim) {
    const int64_t n_rows = int64_t(x.size()) / head_dim;
    for (int64_t r = 0; r < n_rows; ++r) {
        double ss = 0.0;
        for (int64_t i = 0; i < head_dim; ++i) {
            const double v = x[size_t(r * head_dim + i)];
            ss += v * v;
        }
        const float inv = float(1.0 / std::sqrt(ss + 1e-6));
        for (int64_t i = 0; i < head_dim; ++i)
            x[size_t(r * head_dim + i)] *= inv;
    }
}

} // namespace

TEST_CASE("gdp_gates matches ggml sigmoid / softplus * ssm_a at 24 heads x 3 Householders") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_v_heads = 24;
    constexpr int64_t hh = 3;
    for (int64_t T : {int64_t(1), int64_t(7), int64_t(512)}) {
        CAPTURE(T);
        auto decay = random_range(size_t(T * n_v_heads), uint64_t(T + 51), -5.0f, 5.0f);
        auto beta_logit = random_range(size_t(T * n_v_heads * hh), uint64_t(T + 52), -4.0f, 4.0f);
        auto a_log = random_range(size_t(n_v_heads), uint64_t(T + 53), -2.0f, 0.0f);
        auto dt_bias = random_range(size_t(n_v_heads), uint64_t(T + 54), -2.0f, 2.0f);
        std::vector<float> ssm_a(static_cast<size_t>(n_v_heads));
        for (int64_t h = 0; h < n_v_heads; ++h)
            ssm_a[size_t(h)] = -std::exp(a_log[size_t(h)]);

        auto d_decay = upload(decay, stream);
        auto d_beta = upload(beta_logit, stream);
        auto d_a = upload(ssm_a, stream);
        auto d_dt = upload(dt_bias, stream);
        auto d_g = must(gpu::DeviceBuffer::create(0, size_t(T * n_v_heads) * sizeof(float)));
        auto d_bo = must(gpu::DeviceBuffer::create(0, size_t(T * n_v_heads * hh) * sizeof(float)));
        kernels::gdp_gates(as<float>(d_decay.data()), as<float>(d_beta.data()), as<float>(d_a.data()),
                           as<float>(d_dt.data()), as<float>(d_g.data()), as<float>(d_bo.data()), T, n_v_heads, hh,
                           false, 0.0f, stream.get());
        const auto got_g = download<float>(d_g, size_t(T * n_v_heads), stream);
        const auto got_b = download<float>(d_bo, size_t(T * n_v_heads * hh), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_v_heads, T, 1, 1}, decay.data()},
            {GGML_TYPE_F32, {n_v_heads, 1, 1, 1}, dt_bias.data()},
            {GGML_TYPE_F32, {n_v_heads, 1, 1, 1}, ssm_a.data()},
            {GGML_TYPE_F32, {n_v_heads, hh, T, 1}, beta_logit.data()},
        };
        const auto outs = oracle::run_multi(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* g_val = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, t[0], t[1])), t[2]);
            ggml_tensor* b_val = ggml_sigmoid(ctx, t[3]);
            return std::vector<ggml_tensor*>{g_val, b_val};
        });
        const Metrics mg = compare_f32(got_g, outs[0].as_f32());
        const Metrics mb = compare_f32(got_b, outs[1].as_f32());
        std::printf("[oracle] gdp_gates T=%-3lld rel_rms g=%.3e b=%.3e max_abs g=%.3e b=%.3e\n", (long long)T,
                    mg.rel_rms, mb.rel_rms, mg.max_abs, mb.max_abs);
        CHECK(mg.rel_rms <= 1e-5);
        CHECK(mb.rel_rms <= 1e-6);
    }
}

TEST_CASE("gdp_conv_silu matches ggml_ssm_conv + ggml_silu at GDP Nano conv_dim=16896, width 4") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t conv_dim = 16896; // 3072 + 3 * (3072 + 1536)
    constexpr int64_t d_conv = 4;
    constexpr int64_t hist_len = d_conv - 1;
    Metrics worst{};
    for (int64_t T : {int64_t(1), int64_t(7), int64_t(64)}) {
        const int64_t n_seqs = T <= 7 ? 2 : 1;
        CAPTURE(T);
        CAPTURE(n_seqs);
        auto x = random_range(size_t(n_seqs * T * conv_dim), uint64_t(T * 71 + 1), -1.0f, 1.0f);
        auto w = random_range(size_t(conv_dim * d_conv), uint64_t(T * 71 + 2), -0.5f, 0.5f);
        auto init_hist = random_range(size_t(n_seqs * hist_len * conv_dim), uint64_t(T * 71 + 3), -1.0f, 1.0f);
        const int64_t slot_stride = hist_len * conv_dim;
        std::vector<float> state_buf(size_t(n_seqs * slot_stride), 0.0f);
        std::vector<int32_t> slot_ids(static_cast<size_t>(n_seqs));
        for (int64_t s = 0; s < n_seqs; ++s) {
            slot_ids[size_t(s)] = int32_t(n_seqs - 1 - s);
            std::memcpy(state_buf.data() + slot_ids[size_t(s)] * slot_stride,
                        init_hist.data() + s * slot_stride, size_t(slot_stride) * sizeof(float));
        }
        auto d_x = upload(x, stream);
        auto d_w = upload(w, stream);
        auto d_state = upload(state_buf, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * conv_dim) * sizeof(float)));
        kernels::gdp_conv_silu(as<float>(d_x.data()), conv_dim, as<float>(d_w.data()), as<float>(d_state.data()),
                               slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0, -1,
                               nullptr, 0, n_seqs, T, conv_dim, stream.get());
        const auto got = download<float>(d_out, size_t(n_seqs * T * conv_dim), stream);

        const int64_t n_t_in = hist_len + T;
        std::vector<float> conv_x(size_t(n_seqs * conv_dim * n_t_in));
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int64_t c = 0; c < conv_dim; ++c) {
                float* dst = conv_x.data() + (s * conv_dim + c) * n_t_in;
                for (int64_t j = 0; j < hist_len; ++j)
                    dst[j] = init_hist[size_t((s * hist_len + j) * conv_dim + c)];
                for (int64_t t = 0; t < T; ++t)
                    dst[hist_len + t] = x[size_t((s * T + t) * conv_dim + c)];
            }
        }
        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_t_in, conv_dim, n_seqs, 1}, conv_x.data()},
            {GGML_TYPE_F32, {d_conv, conv_dim, 1, 1}, w.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_silu(ctx, ggml_ssm_conv(ctx, t[0], t[1]));
        });
        const Metrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        CHECK(m.rel_rms <= 1e-6);
        CHECK(m.max_abs < 1e-5);
    }
    std::printf("[oracle] gdp_conv_silu 16896   worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}

TEST_CASE("gdp_recurrent (1 Householder) matches ggml_gated_delta_net_ext") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_v_heads = 8;
    constexpr int64_t n_k_heads = 4;
    constexpr int64_t head_dim = 64;
    constexpr int64_t state_elems = n_v_heads * head_dim * head_dim;
    struct Case {
        int64_t T;
        int64_t n_seqs;
    };
    const Case cases[] = {{1, 1}, {7, 1}, {7, 2}, {64, 1}, {64, 2}};
    Metrics worst_out{}, worst_st{};
    for (const Case& tc : cases) {
        CAPTURE(tc.T);
        CAPTURE(tc.n_seqs);
        const uint64_t seed = uint64_t(tc.T * 131 + tc.n_seqs * 17);
        auto q = random_range(size_t(tc.n_seqs * tc.T * n_k_heads * head_dim), seed + 1, -1.0f, 1.0f);
        auto k = random_range(size_t(tc.n_seqs * tc.T * n_k_heads * head_dim), seed + 2, -1.0f, 1.0f);
        l2_normalize_rows(q, head_dim);
        l2_normalize_rows(k, head_dim);
        auto v = random_range(size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), seed + 3, -0.5f, 0.5f);
        auto g = random_range(size_t(tc.n_seqs * tc.T * n_v_heads), seed + 4, -1.5f, -0.02f);
        auto beta = random_range(size_t(tc.n_seqs * tc.T * n_v_heads), seed + 5, 0.05f, 0.95f);
        auto s0 = random_range(size_t(tc.n_seqs * state_elems), seed + 6, -0.1f, 0.1f);
        std::vector<int32_t> slots(static_cast<size_t>(tc.n_seqs));
        for (int64_t s = 0; s < tc.n_seqs; ++s)
            slots[size_t(s)] = int32_t(s);

        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_g = upload(g, stream);
        auto d_beta = upload(beta, stream);
        auto d_state = upload(s0, stream);
        auto d_slots = upload(slots, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim) * 4));
        kernels::gdp_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                               as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state.data()),
                               state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0,
                               tc.n_seqs, tc.T, n_v_heads, n_k_heads, head_dim, head_dim, /*num_householder=*/1,
                               stream.get());
        const auto got_out = download<float>(d_out, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), stream);
        const auto got_st = download<float>(d_state, size_t(tc.n_seqs * state_elems), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {head_dim, n_k_heads, tc.T, tc.n_seqs}, q.data()},
            {GGML_TYPE_F32, {head_dim, n_k_heads, tc.T, tc.n_seqs}, k.data()},
            {GGML_TYPE_F32, {head_dim, n_v_heads, tc.T, tc.n_seqs}, v.data()},
            {GGML_TYPE_F32, {1, n_v_heads, tc.T, tc.n_seqs}, g.data()},
            {GGML_TYPE_F32, {1, n_v_heads, tc.T, tc.n_seqs}, beta.data()},
            {GGML_TYPE_F32, {head_dim, head_dim, n_v_heads, tc.n_seqs}, s0.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_gated_delta_net_ext(ctx, t[0], t[1], t[2], t[3], t[4], t[5], nullptr, nullptr, nullptr, nullptr,
                                            false);
        });
        const size_t out_n = got_out.size(), st_n = got_st.size();
        REQUIRE(ref.size() == out_n + st_n);
        const Metrics mo = compare_f32(got_out, std::vector<float>(ref.begin(), ref.begin() + out_n));
        const Metrics ms = compare_f32(got_st, std::vector<float>(ref.begin() + out_n, ref.end()));
        worst_out.rel_rms = std::max(worst_out.rel_rms, mo.rel_rms);
        worst_out.max_abs = std::max(worst_out.max_abs, mo.max_abs);
        worst_st.rel_rms = std::max(worst_st.rel_rms, ms.rel_rms);
        worst_st.max_abs = std::max(worst_st.max_abs, ms.max_abs);
        CHECK(mo.rel_rms < 2e-4);
        CHECK(ms.rel_rms < 2e-4);
    }
    std::printf("[oracle] gdp_recurrent 1-hh vs ggml out rel_rms=%.3e max_abs=%.3e | st rel_rms=%.3e max_abs=%.3e\n",
                worst_out.rel_rms, worst_out.max_abs, worst_st.rel_rms, worst_st.max_abs);
}
