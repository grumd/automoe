// GDN ops against upstream ggml (llama.cpp c59af87cb) on its CUDA backend:
// - gdn_gates vs ggml sigmoid / add + softplus + mul
// - gdn_conv_silu vs ggml_ssm_conv + ggml_silu at conv_dim=8192, d_conv=4, T = 1, 7, 512, 4096
// - gdn_recurrent and gdn_chunked vs ggml_gated_delta_net_ext at n_v_heads=32, n_k_heads=16, head_dim=128,
//   T = 1, 7, 64, 130, 512, zero and non-zero initial states, n_seqs = 1 and 4.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/gdn.h"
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

struct ErrorMetrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    size_t exact_mismatches = 0;
};

ErrorMetrics compare_f32(const float* got, const float* ref, size_t n) {
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < n; ++i) {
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

ErrorMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    return compare_f32(got.data(), ref.data(), got.size());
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

// L2-normalize each [head_dim] vector so keys match real GDN inputs (prevents delta-rule blow-up).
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

TEST_CASE("gdn_gates matches ggml sigmoid / softplus * ssm_a at n_v_heads=32, T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_v_heads = 32;
    ErrorMetrics worst_beta{};
    ErrorMetrics worst_g{};

    for (int64_t T : {int64_t(1), int64_t(7), int64_t(512), int64_t(4096)}) {
        CAPTURE(T);
        // Merged [beta | alpha] layout matching ssm_beta_alpha output.
        auto ba = random_range(size_t(T * 2 * n_v_heads), uint64_t(T * 31 + 1), -6.0f, 6.0f);
        auto dt = random_range(size_t(n_v_heads), uint64_t(T * 31 + 2), -2.0f, 2.0f);
        auto a_neg = random_range(size_t(n_v_heads), uint64_t(T * 31 + 3), -4.0f, -0.05f);

        auto d_ba = upload(ba, stream);
        auto d_dt = upload(dt, stream);
        auto d_a = upload(a_neg, stream);
        auto d_beta = must(gpu::DeviceBuffer::create(0, size_t(T * n_v_heads) * sizeof(float)));
        auto d_g = must(gpu::DeviceBuffer::create(0, size_t(T * n_v_heads) * sizeof(float)));

        kernels::gdn_gates(as<float>(d_ba.data()), as<float>(d_ba.data()) + n_v_heads, 2 * n_v_heads,
                           as<float>(d_dt.data()), as<float>(d_a.data()), as<float>(d_beta.data()),
                           as<float>(d_g.data()), T, n_v_heads, stream.get());
        const auto got_beta = download<float>(d_beta, size_t(T * n_v_heads), stream);
        const auto got_g = download<float>(d_g, size_t(T * n_v_heads), stream);

        // Separate contiguous beta and alpha for ggml oracle.
        std::vector<float> beta_in(size_t(T * n_v_heads));
        std::vector<float> alpha_in(size_t(T * n_v_heads));
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(beta_in.data() + t * n_v_heads, ba.data() + t * 2 * n_v_heads,
                        size_t(n_v_heads) * sizeof(float));
            std::memcpy(alpha_in.data() + t * n_v_heads, ba.data() + t * 2 * n_v_heads + n_v_heads,
                        size_t(n_v_heads) * sizeof(float));
        }

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_v_heads, T, 1, 1}, beta_in.data()},
            {GGML_TYPE_F32, {n_v_heads, T, 1, 1}, alpha_in.data()},
            {GGML_TYPE_F32, {n_v_heads, 1, 1, 1}, dt.data()},
            {GGML_TYPE_F32, {n_v_heads, 1, 1, 1}, a_neg.data()},
        };
        const auto outs = oracle::run_multi(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            ggml_tensor* b_sig = ggml_sigmoid(ctx, t[0]);
            ggml_tensor* g_val = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, t[1], t[2])), t[3]);
            return std::vector<ggml_tensor*>{b_sig, g_val};
        });

        const ErrorMetrics mb = compare_f32(got_beta, outs[0].as_f32());
        const ErrorMetrics mg = compare_f32(got_g, outs[1].as_f32());
        worst_beta.rel_rms = std::max(worst_beta.rel_rms, mb.rel_rms);
        worst_beta.max_abs = std::max(worst_beta.max_abs, mb.max_abs);
        worst_beta.exact_mismatches += mb.exact_mismatches;
        worst_g.rel_rms = std::max(worst_g.rel_rms, mg.rel_rms);
        worst_g.max_abs = std::max(worst_g.max_abs, mg.max_abs);
        worst_g.exact_mismatches += mg.exact_mismatches;
        CHECK(mb.rel_rms <= 1e-6);
        CHECK(mg.rel_rms <= 1e-6);
    }
    std::printf("[oracle] gdn_gates beta         worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_beta.rel_rms,
                worst_beta.max_abs, worst_beta.exact_mismatches);
    std::printf("[oracle] gdn_gates g            worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst_g.rel_rms,
                worst_g.max_abs, worst_g.exact_mismatches);
}

TEST_CASE("gdn_conv_silu matches ggml_ssm_conv + ggml_silu at conv_dim=8192, d_conv=4, T = 1, 7, 512, 4096") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t conv_dim = 8192;
    constexpr int64_t d_conv = 4;
    constexpr int64_t hist_len = d_conv - 1;
    constexpr int64_t qkvz_stride = conv_dim + 4096; // strided [qkv | z] layout

    ErrorMetrics worst{};
    for (int64_t T : {int64_t(1), int64_t(7), int64_t(512), int64_t(4096)}) {
        const int64_t n_seqs = (T <= 512) ? 2 : 1;
        CAPTURE(T);
        CAPTURE(n_seqs);

        auto qkvz = random_range(size_t(n_seqs * T * qkvz_stride), uint64_t(T * 53 + 1), -1.0f, 1.0f);
        auto w = random_range(size_t(conv_dim * d_conv), uint64_t(T * 53 + 2), -0.5f, 0.5f);
        // Initial history in time-major [n_seqs, hist_len, conv_dim] (non-zero).
        auto init_hist = random_range(size_t(n_seqs * hist_len * conv_dim), uint64_t(T * 53 + 3), -1.0f, 1.0f);

        // Place sequences into non-contiguous slots (e.g. slots 1, 0) to verify slot_ids indexing.
        const int64_t slot_stride = hist_len * conv_dim;
        std::vector<float> state_buf(size_t(n_seqs * slot_stride), 0.0f);
        std::vector<int32_t> slot_ids(static_cast<size_t>(n_seqs));
        for (int64_t s = 0; s < n_seqs; ++s) {
            slot_ids[size_t(s)] = int32_t(n_seqs - 1 - s);
            std::memcpy(state_buf.data() + int64_t(slot_ids[size_t(s)]) * slot_stride,
                        init_hist.data() + s * slot_stride, size_t(slot_stride) * sizeof(float));
        }

        auto d_qkvz = upload(qkvz, stream);
        auto d_w = upload(w, stream);
        auto d_state = upload(state_buf, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * conv_dim) * sizeof(float)));

        kernels::gdn_conv_silu(as<float>(d_qkvz.data()), qkvz_stride, as<float>(d_w.data()), as<float>(d_state.data()),
                               slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0, -1,
                               nullptr, 0, n_seqs, T, conv_dim, d_conv, stream.get());
        const auto got = download<float>(d_out, size_t(n_seqs * T * conv_dim), stream);
        const auto got_state = download<float>(d_state, state_buf.size(), stream);

        // Build ggml conv_x [hist_len + T, conv_dim, n_seqs] (time varies fastest).
        const int64_t n_t_in = hist_len + T;
        std::vector<float> conv_x(size_t(n_seqs * conv_dim * n_t_in));
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int64_t c = 0; c < conv_dim; ++c) {
                float* dst = conv_x.data() + (s * conv_dim + c) * n_t_in;
                for (int64_t j = 0; j < hist_len; ++j)
                    dst[j] = init_hist[size_t((s * hist_len + j) * conv_dim + c)];
                for (int64_t t = 0; t < T; ++t)
                    dst[hist_len + t] = qkvz[size_t((s * T + t) * qkvz_stride + c)];
            }
        }

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {n_t_in, conv_dim, n_seqs, 1}, conv_x.data()},
            {GGML_TYPE_F32, {d_conv, conv_dim, 1, 1}, w.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_silu(ctx, ggml_ssm_conv(ctx, t[0], t[1]));
        });

        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        worst.exact_mismatches += m.exact_mismatches;
        CHECK(m.rel_rms <= 1e-6);
        CHECK(m.max_abs < 1e-5);

        // Verify updated conv_state matches the last hist_len inputs of conv_x.
        for (int64_t s = 0; s < n_seqs; ++s) {
            const float* slot_ptr = got_state.data() + int64_t(slot_ids[size_t(s)]) * slot_stride;
            for (int64_t j = 0; j < hist_len; ++j) {
                for (int64_t c = 0; c < conv_dim; ++c) {
                    const float expected = conv_x[size_t((s * conv_dim + c) * n_t_in + T + j)];
                    REQUIRE(slot_ptr[j * conv_dim + c] == expected);
                }
            }
        }
    }
    std::printf("[oracle] gdn_conv_silu 8192     worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms,
                worst.max_abs, worst.exact_mismatches);
}

TEST_CASE("gdn_recurrent and gdn_chunked match ggml_gated_delta_net_ext at real shapes") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_v_heads = 32;
    constexpr int64_t n_k_heads = 16;
    constexpr int64_t head_dim = 128;
    constexpr int64_t state_elems = n_v_heads * head_dim * head_dim;

    struct Case {
        int64_t T;
        int64_t n_seqs;
        bool nonzero_init;
    };
    const Case cases[] = {
        {1, 1, false}, {1, 4, true},   {7, 1, true},    {7, 4, false},   {64, 1, false},
        {64, 4, true}, {130, 1, true}, {130, 4, false}, {512, 1, false}, {512, 4, true},
    };

    ErrorMetrics worst_rec_out{};
    ErrorMetrics worst_rec_st{};
    ErrorMetrics worst_chk_out{};
    ErrorMetrics worst_chk_st{};
    ErrorMetrics worst_chk_vs_rec_out{};
    ErrorMetrics worst_chk_vs_rec_st{};

    for (const Case& tc : cases) {
        CAPTURE(tc.T);
        CAPTURE(tc.n_seqs);
        CAPTURE(tc.nonzero_init);

        const uint64_t seed = uint64_t(tc.T * 1009 + tc.n_seqs * 37 + (tc.nonzero_init ? 1 : 0));
        auto q = random_range(size_t(tc.n_seqs * tc.T * n_k_heads * head_dim), seed + 1, -1.0f, 1.0f);
        auto k = random_range(size_t(tc.n_seqs * tc.T * n_k_heads * head_dim), seed + 2, -1.0f, 1.0f);
        l2_normalize_rows(q, head_dim);
        l2_normalize_rows(k, head_dim);
        auto v = random_range(size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), seed + 3, -1.0f, 1.0f);
        auto g = random_range(size_t(tc.n_seqs * tc.T * n_v_heads), seed + 4, -1.5f, -0.02f);
        auto beta = random_range(size_t(tc.n_seqs * tc.T * n_v_heads), seed + 5, 0.05f, 0.95f);
        std::vector<float> s0(size_t(tc.n_seqs * state_elems), 0.0f);
        if (tc.nonzero_init)
            s0 = random_range(size_t(tc.n_seqs * state_elems), seed + 6, -0.2f, 0.2f);

        std::vector<int32_t> slot_ids(size_t(tc.n_seqs));
        for (int64_t s = 0; s < tc.n_seqs; ++s)
            slot_ids[size_t(s)] = int32_t(s);

        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_g = upload(g, stream);
        auto d_beta = upload(beta, stream);
        auto d_slots = upload(slot_ids, stream);

        // 1. gdn_recurrent
        auto d_state_rec = upload(s0, stream);
        auto d_out_rec = must(gpu::DeviceBuffer::create(0, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim) * 4));
        kernels::gdn_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                               as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_rec.data()),
                               state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_rec.data()), nullptr, 0, 0,
                               tc.n_seqs, tc.T, n_v_heads, n_k_heads, head_dim, stream.get());
        const auto got_rec_out = download<float>(d_out_rec, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), stream);
        const auto got_rec_st = download<float>(d_state_rec, size_t(tc.n_seqs * state_elems), stream);

        // 2. gdn_chunked
        auto d_state_chk = upload(s0, stream);
        auto d_out_chk = must(gpu::DeviceBuffer::create(0, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim) * 4));
        const size_t ws_bytes = kernels::gdn_chunked_workspace_bytes(tc.n_seqs, tc.T, n_v_heads, head_dim);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        kernels::gdn_chunked(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                             as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_chk.data()),
                             state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_chk.data()), -1, nullptr, 0,
                             tc.n_seqs, tc.T, n_v_heads, n_k_heads, head_dim, {d_ws.data(), ws_bytes}, stream.get());
        const auto got_chk_out = download<float>(d_out_chk, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), stream);
        const auto got_chk_st = download<float>(d_state_chk, size_t(tc.n_seqs * state_elems), stream);

        // 3. ggml oracle: ggml_gated_delta_net_ext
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
        const size_t out_n = size_t(tc.n_seqs * tc.T * n_v_heads * head_dim);
        const size_t st_n = size_t(tc.n_seqs * state_elems);
        REQUIRE(ref.size() == out_n + st_n);

        const ErrorMetrics m_ro = compare_f32(got_rec_out.data(), ref.data(), out_n);
        const ErrorMetrics m_rs = compare_f32(got_rec_st.data(), ref.data() + out_n, st_n);
        const ErrorMetrics m_co = compare_f32(got_chk_out.data(), ref.data(), out_n);
        const ErrorMetrics m_cs = compare_f32(got_chk_st.data(), ref.data() + out_n, st_n);
        const ErrorMetrics m_cro = compare_f32(got_chk_out, got_rec_out);
        const ErrorMetrics m_crs = compare_f32(got_chk_st, got_rec_st);

        worst_rec_out.rel_rms = std::max(worst_rec_out.rel_rms, m_ro.rel_rms);
        worst_rec_out.max_abs = std::max(worst_rec_out.max_abs, m_ro.max_abs);
        worst_rec_st.rel_rms = std::max(worst_rec_st.rel_rms, m_rs.rel_rms);
        worst_rec_st.max_abs = std::max(worst_rec_st.max_abs, m_rs.max_abs);
        worst_chk_out.rel_rms = std::max(worst_chk_out.rel_rms, m_co.rel_rms);
        worst_chk_out.max_abs = std::max(worst_chk_out.max_abs, m_co.max_abs);
        worst_chk_st.rel_rms = std::max(worst_chk_st.rel_rms, m_cs.rel_rms);
        worst_chk_st.max_abs = std::max(worst_chk_st.max_abs, m_cs.max_abs);
        worst_chk_vs_rec_out.rel_rms = std::max(worst_chk_vs_rec_out.rel_rms, m_cro.rel_rms);
        worst_chk_vs_rec_out.max_abs = std::max(worst_chk_vs_rec_out.max_abs, m_cro.max_abs);
        worst_chk_vs_rec_st.rel_rms = std::max(worst_chk_vs_rec_st.rel_rms, m_crs.rel_rms);
        worst_chk_vs_rec_st.max_abs = std::max(worst_chk_vs_rec_st.max_abs, m_crs.max_abs);

        // Note: ggml switches to its BF16-residual MMA chunked kernel for large T, so recurrent vs ggml can differ
        // at ~1e-5..1e-4 on long sequences while chunked vs recurrent (both pure fp32) stays tighter.
        CHECK(m_ro.rel_rms < 1e-4);
        CHECK(m_rs.rel_rms < 1e-4);
        CHECK(m_co.rel_rms < 1e-4);
        CHECK(m_cs.rel_rms < 1e-4);
        CHECK(m_cro.rel_rms < 1e-4);
        CHECK(m_crs.rel_rms < 1e-4);
    }

    std::printf("[oracle] gdn_recurrent vs ggml  out rel_rms=%.3e max_abs=%.3e | st rel_rms=%.3e max_abs=%.3e\n",
                worst_rec_out.rel_rms, worst_rec_out.max_abs, worst_rec_st.rel_rms, worst_rec_st.max_abs);
    std::printf("[oracle] gdn_chunked   vs ggml  out rel_rms=%.3e max_abs=%.3e | st rel_rms=%.3e max_abs=%.3e\n",
                worst_chk_out.rel_rms, worst_chk_out.max_abs, worst_chk_st.rel_rms, worst_chk_st.max_abs);
    std::printf("[oracle] gdn_chunked   vs rec   out rel_rms=%.3e max_abs=%.3e | st rel_rms=%.3e max_abs=%.3e\n",
                worst_chk_vs_rec_out.rel_rms, worst_chk_vs_rec_out.max_abs, worst_chk_vs_rec_st.rel_rms,
                worst_chk_vs_rec_st.max_abs);
}
