// Unit/GPU tests for hyper-connection (HC) kernels: hc_init, hc_down_silu, hc_pre_gated, hc_post, hc_post_rms_norm.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/hc.h"
#include "kernels/kernels.h"
#include "kernels/comm.h"
#include "kernels/norm.h"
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

constexpr float kRmsEps = 1e-6f;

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
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs, exact};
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

TEST_CASE("hc kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::hc_init(nullptr, nullptr, 2048, 4, 0, stream.get());
    kernels::hc_down_silu(nullptr, 260, nullptr, 256, 0.25f, 0, stream.get());
    kernels::hc_pre_gated(nullptr, nullptr, nullptr, 2048, 4, 0, stream.get());
    kernels::hc_post(nullptr, nullptr, nullptr, 260, 0.25f, 2048, 4, 0, stream.get());
    kernels::hc_post_rms_norm(nullptr, nullptr, nullptr, 260, 0.25f, nullptr, kRmsEps, nullptr, 2048, 4, 0,
                              stream.get());
    stream.sync();
}

TEST_CASE("hc_init broadcasts embeddings across hc streams") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
    };
    const Shape shapes[] = {
        {2048, 4, 1},
        {2048, 4, 7},
        {13, 2, 5},
        {130, 8, 33},
    };
    for (const Shape& sh : shapes) {
        CAPTURE(sh.n_embd);
        CAPTURE(sh.hc);
        CAPTURE(sh.T);
        auto embd = random_floats(size_t(sh.T * sh.n_embd), uint64_t(sh.n_embd * 17 + sh.hc * 3 + sh.T));
        auto d_embd = upload(embd, stream);
        auto d_res = must(gpu::DeviceBuffer::create(0, size_t(sh.T * sh.hc * sh.n_embd) * sizeof(float)));

        kernels::hc_init(as<float>(d_embd.data()), as<float>(d_res.data()), sh.n_embd, sh.hc, sh.T, stream.get());
        const auto got = download<float>(d_res, size_t(sh.T * sh.hc * sh.n_embd), stream);

        std::vector<float> ref(size_t(sh.T * sh.hc * sh.n_embd));
        for (int64_t t = 0; t < sh.T; ++t)
            for (int64_t s = 0; s < sh.hc; ++s)
                std::copy_n(embd.data() + t * sh.n_embd, sh.n_embd, ref.data() + (t * sh.hc + s) * sh.n_embd);

        CHECK(compare_f32(got, ref).exact_mismatches == 0);
    }
}

TEST_CASE("hc_down_silu matches CPU fp64 reference for contiguous, in-place, and strided inputs") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t low_rank;
        int64_t in_stride;
        int64_t hc;
        int64_t T;
    };
    const Case cases[] = {
        {256, 260, 4, 1}, {256, 260, 4, 7}, {256, 260, 4, 54}, {256, 256, 4, 7},
        {256, 0, 4, 7},   {13, 15, 2, 11},  {513, 521, 8, 19},
    };
    for (const Case& c : cases) {
        CAPTURE(c.low_rank);
        CAPTURE(c.in_stride);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        const int64_t stride = c.in_stride == 0 ? c.low_rank : c.in_stride;
        const float scale = 1.0f / float(c.hc);

        auto in = random_floats(size_t(c.T * stride), uint64_t(c.low_rank * 31 + stride * 7 + c.T));
        // Put sentinel values in the trailing columns to verify they are not read into lo_out.
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t col = c.low_rank; col < stride; ++col)
                in[size_t(t * stride + col)] = 9999.0f;

        auto d_in = upload(in, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.low_rank) * sizeof(float)));
        kernels::hc_down_silu(as<float>(d_in.data()), c.in_stride, as<float>(d_out.data()), c.low_rank, scale, c.T,
                              stream.get());
        const auto got = download<float>(d_out, size_t(c.T * c.low_rank), stream);

        std::vector<float> ref(size_t(c.T * c.low_rank));
        for (int64_t t = 0; t < c.T; ++t) {
            for (int64_t col = 0; col < c.low_rank; ++col) {
                const double v = double(in[size_t(t * stride + col)]) * double(scale);
                ref[size_t(t * c.low_rank + col)] = float(v / (1.0 + std::exp(-v)));
            }
        }
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-6);
        CHECK(m.max_abs < 1e-5);

        // When contiguous, in-place aliasing must produce bit-identical output.
        if (stride == c.low_rank) {
            kernels::hc_down_silu(as<float>(d_in.data()), c.in_stride, as<float>(d_in.data()), c.low_rank, scale, c.T,
                                  stream.get());
            const auto got_inplace = download<float>(d_in, size_t(c.T * c.low_rank), stream);
            CHECK(compare_f32(got_inplace, got).exact_mismatches == 0);
        }
    }
}

TEST_CASE("hc_post and hc_post_rms_norm fold a peer all-reduce partial bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
        bool with_gamma;
    };
    const Case cases[] = {
        {2048, 4, 7, true},   // strided merged down_inject, vec path
        {130, 4, 5, true},    // scalar path
        {2048, 4, 3, false},  // hc_post (no norm) path
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.T);
        const int64_t T = c.T;
        const int64_t n_embd = c.n_embd;
        const int64_t hc = c.hc;
        const int64_t stride = 260;
        const int64_t low_rank = stride - hc;
        const size_t res_n = size_t(T * hc * n_embd);
        const size_t blk_n = size_t(T * n_embd);

        auto residual = random_floats(res_n, uint64_t(n_embd * 13 + hc * 5 + T));
        auto block_out = random_floats(blk_n, uint64_t(n_embd * 19 + T + 1));
        auto peer = random_floats(blk_n, uint64_t(n_embd * 31 + T + 4));
        auto lo_inject = random_floats(size_t(T * stride), uint64_t(n_embd * 23 + stride + 2));
        auto gamma = random_floats(size_t(hc * n_embd), uint64_t(n_embd * 29 + hc + 3));
        auto d_peer_f32 = upload(peer, stream);
        auto d_peer = must(gpu::DeviceBuffer::create(0, blk_n * sizeof(uint16_t)));
        kernels::comm_narrow_f32_to_f16(as<float>(d_peer_f32.data()), as<uint16_t>(d_peer.data()), int64_t(blk_n),
                                       stream.get());
        const auto peer_rt = download<float>(d_peer_f32, blk_n, stream);
        std::vector<float> block_sum(blk_n);
        for (size_t i = 0; i < blk_n; ++i)
            block_sum[i] = block_out[i] + peer_rt[i];

        auto d_res_ref = upload(residual, stream);
        auto d_sum = upload(block_sum, stream);
        auto d_res_peer = upload(residual, stream);
        auto d_blk = upload(block_out, stream);
        auto d_lo_inj = upload(lo_inject, stream);
        auto d_gamma = upload(gamma, stream);
        auto d_xn_ref = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
        auto d_xn_peer = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
        const float* d_inj = as<float>(d_lo_inj.data()) + low_rank;
        const float* d_g = c.with_gamma ? as<float>(d_gamma.data()) : nullptr;

        if (c.with_gamma) {
            kernels::hc_post_rms_norm(as<float>(d_res_ref.data()), as<float>(d_sum.data()), d_inj, stride, 0.25f, d_g,
                                      kRmsEps, as<float>(d_xn_ref.data()), n_embd, hc, T, stream.get());
            kernels::hc_post_rms_norm(as<float>(d_res_peer.data()), as<float>(d_blk.data()), d_inj, stride, 0.25f, d_g,
                                      kRmsEps, as<float>(d_xn_peer.data()), n_embd, hc, T, stream.get(),
                                      as<uint16_t>(d_peer.data()));
        } else {
            kernels::hc_post(as<float>(d_res_ref.data()), as<float>(d_sum.data()), d_inj, stride, 0.25f, n_embd, hc, T,
                             stream.get());
            kernels::hc_post(as<float>(d_res_peer.data()), as<float>(d_blk.data()), d_inj, stride, 0.25f, n_embd, hc, T,
                             stream.get(), as<uint16_t>(d_peer.data()));
        }
        const auto res_ref = download<float>(d_res_ref, res_n, stream);
        const auto res_peer = download<float>(d_res_peer, res_n, stream);
        CHECK(compare_f32(res_peer, res_ref).exact_mismatches == 0);
        if (c.with_gamma) {
            const auto xn_ref = download<float>(d_xn_ref, res_n, stream);
            const auto xn_peer = download<float>(d_xn_peer, res_n, stream);
            CHECK(compare_f32(xn_peer, xn_ref).exact_mismatches == 0);
        }
    }
}

TEST_CASE("hc_post_rms_norm matches hc_post + rms_norm bit-identically across shapes and alignments") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
        int64_t inject_stride;
        float inject_scale;
        bool with_gamma;
    };
    const Case cases[] = {
        {2048, 4, 1, 260, 0.25f, true},  // Qwen4-35B-A3B decode, strided merged down_inject
        {2048, 4, 7, 260, 0.25f, true},  // Qwen4-35B-A3B small prefill
        {2048, 4, 54, 4, 1.0f, true},    // contiguous pre-scaled inject
        {2048, 4, 5, 0, 0.25f, true},    // inject_stride == 0 default
        {128, 2, 5, 2, 0.5f, true},      // BS=32 vec path, hc=2
        {512, 8, 3, 264, 0.125f, true},  // BS=128 vec path, hc=8
        {4096, 4, 2, 4, 0.25f, true},    // BS=1024, VPT=1 vec path
        {6144, 2, 2, 2, 0.5f, true},     // BS=1024, VPT=4 vec path
        {130, 4, 5, 260, 0.25f, true},   // scalar < 1024 path
        {1026, 4, 3, 4, 0.25f, true},    // scalar >= 1024 path
        {2048, 4, 3, 260, 0.25f, false}, // gamma == nullptr
    };

    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        CAPTURE(c.inject_stride);
        CAPTURE(c.with_gamma);

        const int64_t stride = c.inject_stride == 0 ? c.hc : c.inject_stride;
        const int64_t low_rank = stride - c.hc;
        const size_t res_n = size_t(c.T * c.hc * c.n_embd);
        const size_t blk_n = size_t(c.T * c.n_embd);

        auto residual = random_floats(res_n, uint64_t(c.n_embd * 13 + c.hc * 5 + c.T));
        auto block_out = random_floats(blk_n, uint64_t(c.n_embd * 19 + c.T + 1));
        auto lo_inject = random_floats(size_t(c.T * stride), uint64_t(c.n_embd * 23 + stride + 2));
        auto gamma = random_floats(size_t(c.hc * c.n_embd), uint64_t(c.n_embd * 29 + c.hc + 3));

        // Unfused reference: hc_post then rms_norm.
        auto d_res_ref = upload(residual, stream);
        auto d_blk = upload(block_out, stream);
        auto d_lo_inj = upload(lo_inject, stream);
        auto d_gamma = upload(gamma, stream);
        auto d_xn_ref = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));

        const float* d_inj = as<float>(d_lo_inj.data()) + low_rank;
        const float* d_g = c.with_gamma ? as<float>(d_gamma.data()) : nullptr;

        kernels::hc_post(as<float>(d_res_ref.data()), as<float>(d_blk.data()), d_inj, c.inject_stride, c.inject_scale,
                         c.n_embd, c.hc, c.T, stream.get());
        kernels::rms_norm(as<float>(d_res_ref.data()), d_g, as<float>(d_xn_ref.data()), c.T * c.hc, c.n_embd, c.hc,
                          kRmsEps, stream.get());

        // Fused: hc_post_rms_norm.
        auto d_res_fused = upload(residual, stream);
        auto d_xn_fused = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
        kernels::hc_post_rms_norm(as<float>(d_res_fused.data()), as<float>(d_blk.data()), d_inj, c.inject_stride,
                                  c.inject_scale, d_g, kRmsEps, as<float>(d_xn_fused.data()), c.n_embd, c.hc, c.T,
                                  stream.get());

        const auto res_ref = download<float>(d_res_ref, res_n, stream);
        const auto res_fused = download<float>(d_res_fused, res_n, stream);
        const auto xn_ref = download<float>(d_xn_ref, res_n, stream);
        const auto xn_fused = download<float>(d_xn_fused, res_n, stream);

        CHECK(compare_f32(res_fused, res_ref).exact_mismatches == 0);
        CHECK(compare_f32(xn_fused, xn_ref).exact_mismatches == 0);
    }
}

TEST_CASE("hc kernels are capturable and replayable in a CUDA graph") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc = 4;
    constexpr int64_t low_rank = 256;
    constexpr int64_t T = 4;

    auto embd = random_floats(size_t(T * n_embd), 401);
    auto lo_inj = random_floats(size_t(T * (low_rank + hc)), 402);
    auto gate = random_floats(size_t(T * hc * n_embd), 403);
    auto blk = random_floats(size_t(T * n_embd), 404);
    auto gamma = random_floats(size_t(hc * n_embd), 405);

    auto d_embd = upload(embd, stream);
    auto d_lo_inj = upload(lo_inj, stream);
    auto d_lo = must(gpu::DeviceBuffer::create(0, size_t(T * low_rank) * sizeof(float)));
    auto d_gate = upload(gate, stream);
    auto d_blk = upload(blk, stream);
    auto d_gamma = upload(gamma, stream);

    auto run_chain = [&](gpu::DeviceBuffer& d_res, gpu::DeviceBuffer& d_mixed, gpu::DeviceBuffer& d_xn) {
        kernels::hc_init(as<float>(d_embd.data()), as<float>(d_res.data()), n_embd, hc, T, stream.get());
        kernels::hc_down_silu(as<float>(d_lo_inj.data()), low_rank + hc, as<float>(d_lo.data()), low_rank, 0.25f, T,
                              stream.get());
        kernels::hc_pre_gated(as<float>(d_res.data()), as<float>(d_gate.data()), as<float>(d_mixed.data()), n_embd, hc,
                              T, stream.get());
        kernels::hc_post(as<float>(d_res.data()), as<float>(d_blk.data()), as<float>(d_lo_inj.data()) + low_rank,
                         low_rank + hc, 0.25f, n_embd, hc, T, stream.get());
        kernels::hc_post_rms_norm(
            as<float>(d_res.data()), as<float>(d_blk.data()), as<float>(d_lo_inj.data()) + low_rank, low_rank + hc,
            0.25f, as<float>(d_gamma.data()), kRmsEps, as<float>(d_xn.data()), n_embd, hc, T, stream.get());
    };

    auto d_res_eager = must(gpu::DeviceBuffer::create(0, size_t(T * hc * n_embd) * sizeof(float)));
    auto d_mixed_eager = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
    auto d_xn_eager = must(gpu::DeviceBuffer::create(0, size_t(T * hc * n_embd) * sizeof(float)));
    run_chain(d_res_eager, d_mixed_eager, d_xn_eager);
    const auto res_eager = download<float>(d_res_eager, size_t(T * hc * n_embd), stream);
    const auto mixed_eager = download<float>(d_mixed_eager, size_t(T * n_embd), stream);
    const auto xn_eager = download<float>(d_xn_eager, size_t(T * hc * n_embd), stream);

    auto d_res_graph = must(gpu::DeviceBuffer::create(0, size_t(T * hc * n_embd) * sizeof(float)));
    auto d_mixed_graph = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
    auto d_xn_graph = must(gpu::DeviceBuffer::create(0, size_t(T * hc * n_embd) * sizeof(float)));

    gpu::Graph::begin_capture(stream);
    run_chain(d_res_graph, d_mixed_graph, d_xn_graph);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    graph.launch(stream, 1);
    const auto res_graph = download<float>(d_res_graph, size_t(T * hc * n_embd), stream);
    const auto mixed_graph = download<float>(d_mixed_graph, size_t(T * n_embd), stream);
    const auto xn_graph = download<float>(d_xn_graph, size_t(T * hc * n_embd), stream);

    CHECK(compare_f32(res_graph, res_eager).exact_mismatches == 0);
    CHECK(compare_f32(mixed_graph, mixed_eager).exact_mismatches == 0);
    CHECK(compare_f32(xn_graph, xn_eager).exact_mismatches == 0);
}
