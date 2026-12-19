// GDP kernel functional/parity tests against Mistral's reference math (vLLM gdp.py): gates (softplus decay,
// sigmoid beta, optional lower bound), width-4 packed conv, 3-Householder recurrent/prefill with in-kernel q/k
// L2 norm, verify stash and prefill snapshot, multi-sequence slot mapping and packed [Q|K|V] token strides.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/gdp.h"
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

Metrics compare_d(const std::vector<float>& got, const std::vector<double>& ref_f, size_t st) {
    REQUIRE(got.size() == ref_f.size());
    double d2 = 0.0, r2 = 0.0, mx = 0.0;
    for (size_t i = st; i < got.size(); ++i) {
        const double d = double(got[i]) - ref_f[i];
        d2 += d * d;
        r2 += ref_f[i] * ref_f[i];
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

struct GdpDims {
    int64_t n_v_heads;
    int64_t n_k_heads;
    int64_t key_dim;
    int64_t value_dim;
    int64_t num_householder;
};

struct GdpRefResult {
    std::vector<float> out;
    std::vector<double> state; // [n_seqs, n_v_heads, value_dim, key_dim]
};

GdpRefResult gdp_reference(const GdpDims& d, const std::vector<float>& q, const std::vector<float>& k,
                           const std::vector<float>& v, const std::vector<float>& g, const std::vector<float>& beta,
                           const std::vector<float>& state0, int64_t n_seqs, int64_t T) {
    const int64_t q_width = d.n_k_heads * d.key_dim;
    const int64_t k_width = d.n_k_heads * d.num_householder * d.key_dim;
    const int64_t v_width = d.n_v_heads * d.num_householder * d.value_dim;
    const int64_t state_elems = d.n_v_heads * d.value_dim * d.key_dim;
    const double eps = 1e-6;
    const double scale = 1.0 / std::sqrt(double(d.key_dim));
    GdpRefResult r;
    r.out.assign(size_t(n_seqs * T * d.n_v_heads * d.value_dim), 0.0f);
    r.state.assign(size_t(n_seqs * state_elems), 0.0);
    for (int64_t s = 0; s < n_seqs; ++s) {
        for (int64_t h = 0; h < d.n_v_heads; ++h) {
            const int64_t h_k = h % d.n_k_heads;
            const int64_t st_base = (s * d.n_v_heads + h) * d.value_dim * d.key_dim;
            double* st = r.state.data() + st_base;
            for (int64_t vc = 0; vc < d.value_dim; ++vc)
                for (int64_t kk = 0; kk < d.key_dim; ++kk)
                    st[vc * d.key_dim + kk] = state0[size_t((s * d.n_v_heads + h) * d.value_dim * d.key_dim + vc * d.key_dim + kk)];
            for (int64_t t = 0; t < T; ++t) {
                const int64_t tok = s * T + t;
                const float* q_row = q.data() + tok * q_width + h_k * d.key_dim;
                std::vector<double> qn(size_t(d.key_dim));
                double qss = 0.0;
                for (int64_t kk = 0; kk < d.key_dim; ++kk) {
                    qn[size_t(kk)] = double(q_row[kk]);
                    qss += qn[size_t(kk)] * qn[size_t(kk)];
                }
                const double inv_q = 1.0 / std::sqrt(qss + eps);
                for (double& x : qn)
                    x *= inv_q;
                const double decay = std::exp(double(g[size_t(tok * d.n_v_heads + h)]));
                for (int64_t j = 0; j < d.num_householder; ++j) {
                    // Converted GGUF weights are update-major: [householder][head].
                    const float* k_row = k.data() + tok * k_width + (j * d.n_k_heads + h_k) * d.key_dim;
                    std::vector<double> kn(size_t(d.key_dim));
                    double kss = 0.0;
                    for (int64_t kk = 0; kk < d.key_dim; ++kk) {
                        kn[size_t(kk)] = double(k_row[kk]);
                        kss += kn[size_t(kk)] * kn[size_t(kk)];
                    }
                    const double inv_k = 1.0 / std::sqrt(kss + eps);
                    for (double& x : kn)
                        x *= inv_k;
                    if (j == 0)
                        for (int64_t idx = 0; idx < d.value_dim * d.key_dim; ++idx)
                            st[idx] *= decay;
                    const float* v_row = v.data() + tok * v_width +
                                         (j * d.n_v_heads + h) * d.value_dim;
                    const double bj = double(beta[size_t((tok * d.num_householder + j) * d.n_v_heads + h)]);
                    for (int64_t vc = 0; vc < d.value_dim; ++vc) {
                        double kv = 0.0;
                        for (int64_t kk = 0; kk < d.key_dim; ++kk)
                            kv += st[vc * d.key_dim + kk] * kn[size_t(kk)];
                        const double delta = (double(v_row[vc]) - kv) * bj;
                        for (int64_t kk = 0; kk < d.key_dim; ++kk)
                            st[vc * d.key_dim + kk] += delta * kn[size_t(kk)];
                    }
                }
                for (int64_t vc = 0; vc < d.value_dim; ++vc) {
                    double o = 0.0;
                    for (int64_t kk = 0; kk < d.key_dim; ++kk)
                        o += st[vc * d.key_dim + kk] * qn[size_t(kk)];
                    r.out[size_t((tok * d.n_v_heads + h) * d.value_dim + vc)] = float(o * scale);
                }
            }
        }
    }
    return r;
}

} // namespace

TEST_CASE("gdp kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    kernels::gdp_gates(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 24, 3, false, 0.0f, stream.get());
    kernels::gdp_conv_silu(nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, 0, 0, 0,
                           stream.get());
    kernels::gdp_recurrent(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                           nullptr, 0, 0, 0, 0, 24, 24, 128, 64, 3, stream.get());
    kernels::gdp_prefill_recurrent(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                   -1, nullptr, 0, 0, 0, 24, 24, 128, 64, 3, stream.get());
    stream.sync();
}

TEST_CASE("gdp_gates matches softplus decay, stored ssm_a, sigmoid beta and optional lower bound") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_v_heads = 24;
    constexpr int64_t hh = 3;
    for (int64_t T : {int64_t(1), int64_t(7)}) {
        for (bool clamp : {false, true}) {
            CAPTURE(T);
            CAPTURE(clamp);
            auto decay = random_range(size_t(T * n_v_heads), uint64_t(T * 13 + 1), -5.0f, 5.0f);
            auto beta_logit = random_range(size_t(T * n_v_heads * hh), uint64_t(T * 13 + 2), -4.0f, 4.0f);
            auto a_log = random_range(size_t(n_v_heads), uint64_t(T * 13 + 3), -2.0f, 0.0f);
            std::vector<float> ssm_a(static_cast<size_t>(n_v_heads));
            for (int64_t h = 0; h < n_v_heads; ++h)
                ssm_a[size_t(h)] = -std::exp(a_log[size_t(h)]);
            auto dt_bias = random_range(size_t(n_v_heads), uint64_t(T * 13 + 4), -2.0f, 2.0f);
            const float lower = -20.0f;
            auto d_decay = upload(decay, stream);
            auto d_beta = upload(beta_logit, stream);
            auto d_a = upload(ssm_a, stream);
            auto d_dt = upload(dt_bias, stream);
            auto d_g = must(gpu::DeviceBuffer::create(0, size_t(T * n_v_heads) * sizeof(float)));
            auto d_bo = must(gpu::DeviceBuffer::create(0, size_t(T * n_v_heads * hh) * sizeof(float)));
            kernels::gdp_gates(as<float>(d_decay.data()), as<float>(d_beta.data()), as<float>(d_a.data()),
                               as<float>(d_dt.data()), as<float>(d_g.data()), as<float>(d_bo.data()), T, n_v_heads,
                               hh, clamp, lower, stream.get());
            const auto got_g = download<float>(d_g, size_t(T * n_v_heads), stream);
            const auto got_b = download<float>(d_bo, size_t(T * n_v_heads * hh), stream);

            std::vector<double> ref_g(size_t(T * n_v_heads)), ref_b(size_t(T * n_v_heads * hh));
            auto softplus = [](double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); };
            auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t h = 0; h < n_v_heads; ++h) {
                    double g = double(ssm_a[size_t(h)]) *
                               softplus(double(decay[size_t(t * n_v_heads + h)]) + double(dt_bias[size_t(h)]));
                    if (clamp)
                        g = std::max(g, double(lower));
                    ref_g[size_t(t * n_v_heads + h)] = g;
                }
                for (int64_t i = 0; i < n_v_heads * hh; ++i)
                    ref_b[size_t(t * n_v_heads * hh + i)] = sigmoid(beta_logit[size_t(t * n_v_heads * hh + i)]);
            }
            const Metrics mg = compare_d(got_g, ref_g, 0);
            const Metrics mb = compare_d(got_b, ref_b, 0);
            CHECK(mg.rel_rms < 2e-5);
            CHECK(mg.max_abs < 1e-4);
            CHECK(mb.rel_rms < 2e-6);
            CHECK(mb.max_abs < 1e-5);
        }
    }
}

TEST_CASE("gdp_conv_silu width-4 conv matches CPU reference with snapshot and verify stash") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_seqs = 2;
    constexpr int64_t T = 7;
    constexpr int64_t conv_dim = 37;
    constexpr int64_t hist_len = 3;
    const auto x = random_range(size_t(n_seqs * T * (conv_dim + 9)), 71, -1.0f, 1.0f);
    const auto w = random_range(size_t(conv_dim * 4), 72, -0.5f, 0.5f);
    const auto init_hist = random_range(size_t(n_seqs * hist_len * conv_dim), 73, -1.0f, 1.0f);
    const std::vector<int32_t> slot_ids{1, 0};
    const int64_t slot_stride = hist_len * conv_dim;
    std::vector<float> state_buf(size_t(n_seqs * slot_stride), 0.0f);
    for (int64_t s = 0; s < n_seqs; ++s)
        std::memcpy(state_buf.data() + slot_ids[size_t(s)] * slot_stride, init_hist.data() + s * slot_stride,
                    size_t(slot_stride) * sizeof(float));

    auto d_x = upload(x, stream);
    auto d_w = upload(w, stream);
    auto d_state = upload(state_buf, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * conv_dim) * sizeof(float)));
    kernels::gdp_conv_silu(as<float>(d_x.data()), conv_dim + 9, as<float>(d_w.data()), as<float>(d_state.data()),
                           slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0, -1,
                           nullptr, 0, n_seqs, T, conv_dim, stream.get());
    const auto got = download<float>(d_out, size_t(n_seqs * T * conv_dim), stream);

    std::vector<double> ref(size_t(n_seqs * T * conv_dim));
    for (int64_t s = 0; s < n_seqs; ++s) {
        std::vector<double> hist(size_t(hist_len * conv_dim));
        for (int64_t j = 0; j < hist_len; ++j)
            for (int64_t c = 0; c < conv_dim; ++c)
                hist[size_t(j * conv_dim + c)] = init_hist[size_t((s * hist_len + j) * conv_dim + c)];
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < conv_dim; ++c) {
                const double cur = double(x[size_t((s * T + t) * (conv_dim + 9) + c)]);
                const double sum = hist[size_t(0 * conv_dim + c)] * w[size_t(c * 4 + 0)] +
                                   hist[size_t(1 * conv_dim + c)] * w[size_t(c * 4 + 1)] +
                                   hist[size_t(2 * conv_dim + c)] * w[size_t(c * 4 + 2)] +
                                   cur * w[size_t(c * 4 + 3)];
                ref[size_t((s * T + t) * conv_dim + c)] = sum / (1.0 + std::exp(-sum));
                hist[size_t(0 * conv_dim + c)] = hist[size_t(1 * conv_dim + c)];
                hist[size_t(1 * conv_dim + c)] = hist[size_t(2 * conv_dim + c)];
                hist[size_t(2 * conv_dim + c)] = cur;
            }
        }
    }
    const Metrics m = compare_d(got, ref, 0);
    CHECK(m.rel_rms < 2e-6);
    CHECK(m.max_abs < 1e-5);

    // Verify mode leaves the committed history untouched and stashes each post-token history.
    auto d_state_v = upload(state_buf, stream);
    auto d_stash = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * slot_stride) * sizeof(float)));
    kernels::gdp_conv_silu(as<float>(d_x.data()), conv_dim + 9, as<float>(d_w.data()), as<float>(d_state_v.data()),
                           slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()),
                           as<float>(d_stash.data()), slot_stride, T, -1, nullptr, 0, n_seqs, T, conv_dim,
                           stream.get());
    CHECK(download<float>(d_state_v, state_buf.size(), stream) == state_buf);
    const auto stash_first = download<float>(d_stash, state_buf.size(), stream);
    // Stash after token 0 for seq 0 equals the history before token 0 shifted by one with x[0].
    for (int64_t c = 0; c < conv_dim; ++c) {
        CHECK(stash_first[size_t(0 * conv_dim + c)] == init_hist[size_t(1 * conv_dim + c)]);
        CHECK(stash_first[size_t(1 * conv_dim + c)] == init_hist[size_t(2 * conv_dim + c)]);
        CHECK(stash_first[size_t(2 * conv_dim + c)] == x[size_t(0 * (conv_dim + 9) + c)]);
    }
}

TEST_CASE("gdp_recurrent/prefill match Mistral reference at 3 Householder updates and small/real shapes") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        GdpDims dims;
        int64_t T;
        int64_t n_seqs;
    };
    const Case cases[] = {
        {{2, 2, 16, 8, 3}, 7, 2},
        {{24, 24, 128, 64, 3}, 1, 1},
        {{24, 24, 128, 64, 3}, 2, 1},
        {{4, 2, 32, 16, 3}, 3, 2},
    };
    for (const Case& c : cases) {
        const GdpDims& d = c.dims;
        CAPTURE(d.n_v_heads);
        CAPTURE(d.key_dim);
        CAPTURE(c.T);
        CAPTURE(c.n_seqs);
        const int64_t q_width = d.n_k_heads * d.key_dim;
        const int64_t k_width = d.n_k_heads * d.num_householder * d.key_dim;
        const int64_t v_width = d.n_v_heads * d.num_householder * d.value_dim;
        const int64_t state_elems = d.n_v_heads * d.value_dim * d.key_dim;
        const int64_t tokens = c.n_seqs * c.T;
        const uint64_t seed = uint64_t(d.key_dim * 31 + c.T * 7 + c.n_seqs);
        auto q = random_range(size_t(tokens * q_width), seed + 1, -1.0f, 1.0f);
        auto k = random_range(size_t(tokens * k_width), seed + 2, -1.0f, 1.0f);
        auto v = random_range(size_t(tokens * v_width), seed + 3, -0.5f, 0.5f);
        auto g = random_range(size_t(tokens * d.n_v_heads), seed + 4, -1.5f, -0.05f);
        auto beta = random_range(size_t(tokens * d.n_v_heads * d.num_householder), seed + 5, 0.1f, 0.9f);
        auto s0 = random_range(size_t(c.n_seqs * state_elems), seed + 6, -0.1f, 0.1f);
        std::vector<int32_t> slot_ids(static_cast<size_t>(c.n_seqs));
        for (int64_t s = 0; s < c.n_seqs; ++s)
            slot_ids[size_t(s)] = int32_t(c.n_seqs - 1 - s);
        std::vector<float> state_buf(size_t(c.n_seqs * state_elems), 0.0f);
        for (int64_t s = 0; s < c.n_seqs; ++s)
            std::memcpy(state_buf.data() + slot_ids[size_t(s)] * state_elems, s0.data() + s * state_elems,
                        size_t(state_elems) * sizeof(float));

        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_g = upload(g, stream);
        auto d_beta = upload(beta, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_state_r = upload(state_buf, stream);
        auto d_state_p = upload(state_buf, stream);
        auto d_out_r = must(gpu::DeviceBuffer::create(0, size_t(tokens * d.n_v_heads * d.value_dim) * sizeof(float)));
        auto d_out_p = must(gpu::DeviceBuffer::create(0, size_t(tokens * d.n_v_heads * d.value_dim) * sizeof(float)));

        kernels::gdp_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                               as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_r.data()),
                               state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_r.data()), nullptr, 0, 0,
                               c.n_seqs, c.T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim,
                               d.num_householder, stream.get());
        kernels::gdp_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                       as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_p.data()),
                                       state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_p.data()), -1,
                                       nullptr, 0, c.n_seqs, c.T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim,
                                       d.num_householder, stream.get());

        const size_t out_n = size_t(tokens * d.n_v_heads * d.value_dim);
        const auto got_out_r = download<float>(d_out_r, out_n, stream);
        const auto got_out_p = download<float>(d_out_p, out_n, stream);
        const auto got_state_r = download<float>(d_state_r, state_buf.size(), stream);
        const auto got_state_p = download<float>(d_state_p, state_buf.size(), stream);
        CHECK(got_out_r == got_out_p);
        CHECK(got_state_r == got_state_p);

        const GdpRefResult ref = gdp_reference(d, q, k, v, g, beta, s0, c.n_seqs, c.T);
        // Reorder reference states into the kernel's slot order for comparison.
        std::vector<double> ref_state_slots(state_buf.size(), 0.0);
        for (int64_t s = 0; s < c.n_seqs; ++s)
            for (int64_t i = 0; i < state_elems; ++i)
                ref_state_slots[size_t(slot_ids[size_t(s)] * state_elems + i)] =
                    ref.state[size_t(s * state_elems + i)];
        std::vector<float> ref_out_f(ref.out.begin(), ref.out.end());
        std::vector<float> ref_state_f(ref_state_slots.begin(), ref_state_slots.end());
        const Metrics mo = compare_f32(got_out_r, ref_out_f);
        const Metrics ms = compare_f32(got_state_r, ref_state_f);
        CAPTURE(mo.rel_rms);
        CAPTURE(mo.max_abs);
        CAPTURE(ms.rel_rms);
        CAPTURE(ms.max_abs);
        CHECK(mo.rel_rms < 2e-5);
        CHECK(mo.max_abs < 5e-4);
        CHECK(ms.rel_rms < 2e-5);
        CHECK(ms.max_abs < 5e-4);
    }
}

TEST_CASE("gdp verify stash and prefill snapshot are bit-identical to prefix-only runs") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_seqs = 2;
    constexpr int64_t T = 5;
    const GdpDims d{2, 2, 16, 8, 3};
    const int64_t q_width = d.n_k_heads * d.key_dim;
    const int64_t k_width = d.n_k_heads * d.num_householder * d.key_dim;
    const int64_t v_width = d.n_v_heads * d.num_householder * d.value_dim;
    const int64_t state_elems = d.n_v_heads * d.value_dim * d.key_dim;
    auto q = random_range(size_t(n_seqs * T * q_width), 181, -1.0f, 1.0f);
    auto k = random_range(size_t(n_seqs * T * k_width), 182, -1.0f, 1.0f);
    auto v = random_range(size_t(n_seqs * T * v_width), 183, -0.5f, 0.5f);
    auto g = random_range(size_t(n_seqs * T * d.n_v_heads), 184, -1.5f, -0.05f);
    auto beta = random_range(size_t(n_seqs * T * d.n_v_heads * d.num_householder), 185, 0.1f, 0.9f);
    auto s0 = random_range(size_t(n_seqs * state_elems), 186, -0.1f, 0.1f);
    const std::vector<int32_t> slot_ids{1, 0};

    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * d.n_v_heads * d.value_dim) * sizeof(float)));

    // Verify mode: live slots untouched, stash entries equal a prefix-only run's final state.
    auto d_state_v = upload(s0, stream);
    auto d_stash = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * state_elems) * sizeof(float)));
    kernels::gdp_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                           as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_v.data()), state_elems,
                           as<int32_t>(d_slots.data()), as<float>(d_out.data()), as<float>(d_stash.data()),
                           state_elems, T, n_seqs, T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim,
                           d.num_householder, stream.get());
    CHECK(download<float>(d_state_v, s0.size(), stream) == s0);
    const auto got_stash = download<float>(d_stash, size_t(n_seqs * T * state_elems), stream);

    // Build the prefix-only reference state for every token count w = 1..T.
    for (int64_t w = 1; w <= T; ++w) {
        std::vector<float> q_p(size_t(n_seqs * w * q_width)), k_p(size_t(n_seqs * w * k_width)),
            v_p(size_t(n_seqs * w * v_width)), g_p(size_t(n_seqs * w * d.n_v_heads)),
            b_p(size_t(n_seqs * w * d.n_v_heads * d.num_householder));
        for (int64_t s = 0; s < n_seqs; ++s) {
            std::memcpy(q_p.data() + s * w * q_width, q.data() + s * T * q_width, size_t(w * q_width) * sizeof(float));
            std::memcpy(k_p.data() + s * w * k_width, k.data() + s * T * k_width, size_t(w * k_width) * sizeof(float));
            std::memcpy(v_p.data() + s * w * v_width, v.data() + s * T * v_width, size_t(w * v_width) * sizeof(float));
            std::memcpy(g_p.data() + s * w * d.n_v_heads, g.data() + s * T * d.n_v_heads,
                        size_t(w * d.n_v_heads) * sizeof(float));
            std::memcpy(b_p.data() + s * w * d.n_v_heads * d.num_householder,
                        beta.data() + s * T * d.n_v_heads * d.num_householder,
                        size_t(w * d.n_v_heads * d.num_householder) * sizeof(float));
        }
        auto d_qp = upload(q_p, stream);
        auto d_kp = upload(k_p, stream);
        auto d_vp = upload(v_p, stream);
        auto d_gp = upload(g_p, stream);
        auto d_bp = upload(b_p, stream);
        auto d_state_p = upload(s0, stream);
        kernels::gdp_prefill_recurrent(as<float>(d_qp.data()), 0, as<float>(d_kp.data()), 0, as<float>(d_vp.data()),
                                       0, as<float>(d_gp.data()), as<float>(d_bp.data()),
                                       as<float>(d_state_p.data()), state_elems, as<int32_t>(d_slots.data()),
                                       as<float>(d_out.data()), -1, nullptr, 0, n_seqs, w, d.n_v_heads,
                                       d.n_k_heads, d.key_dim, d.value_dim, d.num_householder, stream.get());
        const auto ref_state = download<float>(d_state_p, s0.size(), stream);
        for (int64_t s = 0; s < n_seqs; ++s) {
            const float* got = got_stash.data() + ((s * T + (w - 1)) * state_elems);
            const float* ref = ref_state.data() + slot_ids[size_t(s)] * state_elems;
            CHECK(std::memcmp(got, ref, size_t(state_elems) * sizeof(float)) == 0);
        }
    }

    // Prefill snapshot at any position matches the prefix-only run bitwise.
    for (int64_t snap_pos : {int64_t(1), int64_t(3), int64_t(5)}) {
        CAPTURE(snap_pos);
        auto d_state = upload(s0, stream);
        auto d_snap = must(gpu::DeviceBuffer::create(0, s0.size() * sizeof(float)));
        kernels::gdp_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                       as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state.data()),
                                       state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), snap_pos,
                                       as<float>(d_snap.data()), state_elems, n_seqs, T, d.n_v_heads, d.n_k_heads,
                                       d.key_dim, d.value_dim, d.num_householder, stream.get());
        const auto got_snap = download<float>(d_snap, s0.size(), stream);
        std::vector<float> q_p(size_t(n_seqs * snap_pos * q_width)),
            k_p(size_t(n_seqs * snap_pos * k_width)), v_p(size_t(n_seqs * snap_pos * v_width)),
            g_p(size_t(n_seqs * snap_pos * d.n_v_heads)),
            b_p(size_t(n_seqs * snap_pos * d.n_v_heads * d.num_householder));
        for (int64_t s = 0; s < n_seqs; ++s) {
            std::memcpy(q_p.data() + s * snap_pos * q_width, q.data() + s * T * q_width,
                        size_t(snap_pos * q_width) * sizeof(float));
            std::memcpy(k_p.data() + s * snap_pos * k_width, k.data() + s * T * k_width,
                        size_t(snap_pos * k_width) * sizeof(float));
            std::memcpy(v_p.data() + s * snap_pos * v_width, v.data() + s * T * v_width,
                        size_t(snap_pos * v_width) * sizeof(float));
            std::memcpy(g_p.data() + s * snap_pos * d.n_v_heads, g.data() + s * T * d.n_v_heads,
                        size_t(snap_pos * d.n_v_heads) * sizeof(float));
            std::memcpy(b_p.data() + s * snap_pos * d.n_v_heads * d.num_householder,
                        beta.data() + s * T * d.n_v_heads * d.num_householder,
                        size_t(snap_pos * d.n_v_heads * d.num_householder) * sizeof(float));
        }
        auto d_qp = upload(q_p, stream);
        auto d_kp = upload(k_p, stream);
        auto d_vp = upload(v_p, stream);
        auto d_gp = upload(g_p, stream);
        auto d_bp = upload(b_p, stream);
        auto d_state_p = upload(s0, stream);
        kernels::gdp_prefill_recurrent(as<float>(d_qp.data()), 0, as<float>(d_kp.data()), 0, as<float>(d_vp.data()),
                                       0, as<float>(d_gp.data()), as<float>(d_bp.data()),
                                       as<float>(d_state_p.data()), state_elems, as<int32_t>(d_slots.data()),
                                       as<float>(d_out.data()), -1, nullptr, 0, n_seqs, snap_pos, d.n_v_heads,
                                       d.n_k_heads, d.key_dim, d.value_dim, d.num_householder, stream.get());
        const auto ref_snap = download<float>(d_state_p, s0.size(), stream);
        for (int64_t s = 0; s < n_seqs; ++s) {
            const float* got_seq = got_snap.data() + s * state_elems;
            const float* ref_slot = ref_snap.data() + slot_ids[size_t(s)] * state_elems;
            CHECK(std::memcmp(got_seq, ref_slot, size_t(state_elems) * sizeof(float)) == 0);
        }
    }
}

TEST_CASE("gdp_prefill_recurrent staged prefill is bit-identical to gdp_recurrent and prefix snapshots") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const GdpDims d{4, 4, 128, 64, 3};
    constexpr int64_t T = 64;
    const int64_t q_width = d.n_k_heads * d.key_dim;
    const int64_t k_width = d.n_k_heads * d.num_householder * d.key_dim;
    const int64_t v_width = d.n_v_heads * d.num_householder * d.value_dim;
    const int64_t conv_dim = q_width + k_width + v_width;
    const int64_t state_elems = d.n_v_heads * d.value_dim * d.key_dim;
    auto q = random_range(size_t(T * q_width), 9941, -1.0f, 1.0f);
    auto k = random_range(size_t(T * k_width), 9942, -1.0f, 1.0f);
    auto v = random_range(size_t(T * v_width), 9943, -0.5f, 0.5f);
    auto g = random_range(size_t(T * d.n_v_heads), 9944, -1.5f, -0.05f);
    auto beta = random_range(size_t(T * d.n_v_heads * d.num_householder), 9945, 0.1f, 0.9f);
    auto s0 = random_range(size_t(state_elems), 9946, -0.1f, 0.1f);
    std::vector<float> packed(size_t(T * conv_dim), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        float* row = packed.data() + t * conv_dim;
        std::memcpy(row, q.data() + t * q_width, size_t(q_width) * sizeof(float));
        std::memcpy(row + q_width, k.data() + t * k_width, size_t(k_width) * sizeof(float));
        std::memcpy(row + q_width + k_width, v.data() + t * v_width, size_t(v_width) * sizeof(float));
    }
    const std::vector<int32_t> slot_ids{0};
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_packed = upload(packed, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_state_r = upload(s0, stream);
    auto d_state_p = upload(s0, stream);
    auto d_out_r = must(gpu::DeviceBuffer::create(0, size_t(T * d.n_v_heads * d.value_dim) * sizeof(float)));
    auto d_out_p = must(gpu::DeviceBuffer::create(0, size_t(T * d.n_v_heads * d.value_dim) * sizeof(float)));
    kernels::gdp_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                           as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_r.data()), state_elems,
                           as<int32_t>(d_slots.data()), as<float>(d_out_r.data()), nullptr, 0, 0, 1, T, d.n_v_heads,
                           d.n_k_heads, d.key_dim, d.value_dim, d.num_householder, stream.get());
    kernels::gdp_prefill_recurrent(as<float>(d_packed.data()), conv_dim, as<float>(d_packed.data()) + q_width,
                                   conv_dim, as<float>(d_packed.data()) + q_width + k_width, conv_dim,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_p.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_p.data()), -1, nullptr,
                                   0, 1, T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim, d.num_householder,
                                   stream.get());
    const size_t out_n = size_t(T * d.n_v_heads * d.value_dim);
    CHECK(download<float>(d_out_p, out_n, stream) == download<float>(d_out_r, out_n, stream));
    CHECK(download<float>(d_state_p, size_t(state_elems), stream) ==
          download<float>(d_state_r, size_t(state_elems), stream));

    // Snapshot at 23 tokens equals a staged prefix-only run at T=23 bitwise.
    constexpr int64_t kSnap = 23;
    auto d_state_s = upload(s0, stream);
    auto d_snap = must(gpu::DeviceBuffer::create(0, size_t(state_elems) * sizeof(float)));
    auto d_state_prefix = upload(s0, stream);
    auto d_out_s = must(gpu::DeviceBuffer::create(0, out_n * sizeof(float)));
    auto d_out_prefix = must(gpu::DeviceBuffer::create(0, out_n * sizeof(float)));
    kernels::gdp_prefill_recurrent(as<float>(d_packed.data()), conv_dim, as<float>(d_packed.data()) + q_width,
                                   conv_dim, as<float>(d_packed.data()) + q_width + k_width, conv_dim,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_s.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_s.data()), kSnap,
                                   as<float>(d_snap.data()), state_elems, 1, T, d.n_v_heads, d.n_k_heads, d.key_dim,
                                   d.value_dim, d.num_householder, stream.get());
    kernels::gdp_prefill_recurrent(as<float>(d_packed.data()), conv_dim, as<float>(d_packed.data()) + q_width,
                                   conv_dim, as<float>(d_packed.data()) + q_width + k_width, conv_dim,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_prefix.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_prefix.data()), -1,
                                   nullptr, 0, 1, kSnap, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim,
                                   d.num_householder, stream.get());
    CHECK(download<float>(d_snap, size_t(state_elems), stream) ==
          download<float>(d_state_prefix, size_t(state_elems), stream));
}

TEST_CASE("gdp_prefill_recurrent staged prefill handles multiple sequences and partial value tiles") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const GdpDims d{2, 2, 64, 24, 3}; // value_dim 24 is not a multiple of the 16-column staged block
    constexpr int64_t n_seqs = 2;
    constexpr int64_t T = 64;
    const int64_t q_width = d.n_k_heads * d.key_dim;
    const int64_t k_width = d.n_k_heads * d.num_householder * d.key_dim;
    const int64_t v_width = d.n_v_heads * d.num_householder * d.value_dim;
    const int64_t state_elems = d.n_v_heads * d.value_dim * d.key_dim;
    const int64_t tokens = n_seqs * T;
    auto q = random_range(size_t(tokens * q_width), 9951, -1.0f, 1.0f);
    auto k = random_range(size_t(tokens * k_width), 9952, -1.0f, 1.0f);
    auto v = random_range(size_t(tokens * v_width), 9953, -0.5f, 0.5f);
    auto g = random_range(size_t(tokens * d.n_v_heads), 9954, -1.5f, -0.05f);
    auto beta = random_range(size_t(tokens * d.n_v_heads * d.num_householder), 9955, 0.1f, 0.9f);
    auto state0 = random_range(size_t(n_seqs * state_elems), 9956, -0.1f, 0.1f);
    const std::vector<int32_t> slot_ids{1, 0};
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_state_r = upload(state0, stream);
    auto d_state_p = upload(state0, stream);
    const size_t out_n = size_t(tokens * d.n_v_heads * d.value_dim);
    auto d_out_r = must(gpu::DeviceBuffer::create(0, out_n * sizeof(float)));
    auto d_out_p = must(gpu::DeviceBuffer::create(0, out_n * sizeof(float)));
    kernels::gdp_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                           as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_r.data()), state_elems,
                           as<int32_t>(d_slots.data()), as<float>(d_out_r.data()), nullptr, 0, 0, n_seqs, T,
                           d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim, d.num_householder, stream.get());
    kernels::gdp_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_p.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_p.data()), -1, nullptr,
                                   0, n_seqs, T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim, d.num_householder,
                                   stream.get());
    CHECK(download<float>(d_out_p, out_n, stream) == download<float>(d_out_r, out_n, stream));
    CHECK(download<float>(d_state_p, state0.size(), stream) == download<float>(d_state_r, state0.size(), stream));
}

TEST_CASE("gdp_recurrent reads packed [Q|K|V] conv rows through token strides bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const GdpDims d{4, 4, 32, 16, 3};
    constexpr int64_t n_seqs = 2;
    constexpr int64_t T = 3;
    const int64_t q_width = d.n_k_heads * d.key_dim;
    const int64_t k_width = d.n_k_heads * d.num_householder * d.key_dim;
    const int64_t v_width = d.n_v_heads * d.num_householder * d.value_dim;
    const int64_t conv_dim = q_width + k_width + v_width;
    const int64_t state_elems = d.n_v_heads * d.value_dim * d.key_dim;
    const int64_t tokens = n_seqs * T;

    auto q = random_range(size_t(tokens * q_width), 211, -1.0f, 1.0f);
    auto k = random_range(size_t(tokens * k_width), 212, -1.0f, 1.0f);
    auto v = random_range(size_t(tokens * v_width), 213, -0.5f, 0.5f);
    auto g = random_range(size_t(tokens * d.n_v_heads), 214, -1.5f, -0.05f);
    auto beta = random_range(size_t(tokens * d.n_v_heads * d.num_householder), 215, 0.1f, 0.9f);
    auto s0 = random_range(size_t(n_seqs * state_elems), 216, -0.1f, 0.1f);
    const std::vector<int32_t> slot_ids{0, 1};

    std::vector<float> packed(size_t(tokens * conv_dim));
    for (int64_t t = 0; t < tokens; ++t) {
        float* row = packed.data() + t * conv_dim;
        std::memcpy(row, q.data() + t * q_width, size_t(q_width) * sizeof(float));
        std::memcpy(row + q_width, k.data() + t * k_width, size_t(k_width) * sizeof(float));
        std::memcpy(row + q_width + k_width, v.data() + t * v_width, size_t(v_width) * sizeof(float));
    }
    auto d_packed = upload(packed, stream);
    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_state_a = upload(s0, stream);
    auto d_state_b = upload(s0, stream);
    auto d_out_a = must(gpu::DeviceBuffer::create(0, size_t(tokens * d.n_v_heads * d.value_dim) * sizeof(float)));
    auto d_out_b = must(gpu::DeviceBuffer::create(0, size_t(tokens * d.n_v_heads * d.value_dim) * sizeof(float)));

    kernels::gdp_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_a.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_a.data()), -1, nullptr,
                                   0, n_seqs, T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim,
                                   d.num_householder, stream.get());
    kernels::gdp_prefill_recurrent(as<float>(d_packed.data()), conv_dim, as<float>(d_packed.data()) + q_width,
                                   conv_dim, as<float>(d_packed.data()) + q_width + k_width, conv_dim,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_b.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_b.data()), -1, nullptr,
                                   0, n_seqs, T, d.n_v_heads, d.n_k_heads, d.key_dim, d.value_dim,
                                   d.num_householder, stream.get());
    const size_t out_n = size_t(tokens * d.n_v_heads * d.value_dim);
    CHECK(download<float>(d_out_a, out_n, stream) == download<float>(d_out_b, out_n, stream));
    CHECK(download<float>(d_state_a, s0.size(), stream) == download<float>(d_state_b, s0.size(), stream));
}
