// Unit/GPU tests for identity hyper-connection (iHC) kernels:
// ihc_init, ihc_pre_reduce, ihc_post_add (optional FP16 peer + fused flat RMSNorm), ihc_head_reduce.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/ihc.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/comm.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <optional>
#include <vector>

namespace am::kernels {
// Host wrapper from quantize.cuh; declared here so this .cpp test does not include CUDA device headers.
void quantize_row_q8_1(const float* x, void* vy, int64_t ne00, int64_t s01, int64_t ne0, int64_t nrows,
                       cudaStream_t stream);
} // namespace am::kernels

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr float kIhcEps = 1e-6f;
constexpr float kIhcMagnitude = 2.0f;
constexpr float kRmsEps = 1e-5f;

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

std::vector<uint8_t> download_bytes(const gpu::DeviceBuffer& b, size_t n, const gpu::Stream& stream) {
    std::vector<uint8_t> v(n);
    if (n > 0)
        gpu::copy_async(v.data(), b.data(), n, stream);
    stream.sync();
    return v;
}

int64_t padded(int64_t n) {
    // MATRIX_ROW_PADDING (quant/common.cuh): activation rows pad to 512 values.
    return ((n + 511) / 512) * 512;
}

void check_q8_1_bytes(const gpu::DeviceBuffer& got, const gpu::DeviceBuffer& ref, size_t n, const gpu::Stream& stream) {
    const auto a = download_bytes(got, n, stream);
    const auto b = download_bytes(ref, n, stream);
    size_t bad = 0;
    size_t first = SIZE_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++bad;
            if (first == SIZE_MAX)
                first = i;
        }
    }
    CHECK_MESSAGE(bad == 0, "q8_1 bytes differ at ", bad, " of ", n, " (first at ", first, ")");
}

double sigmoid64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

void ihc_pre_ref(const std::vector<float>& x, const std::vector<float>& mixes, const std::vector<float>& scale,
                 const std::vector<float>& base, int64_t n_tokens, int64_t hc, int64_t n_embd, float hc_eps,
                 float hc_magnitude, std::vector<float>& out, std::vector<float>& post) {
    out.assign(size_t(n_tokens * n_embd), 0.0f);
    post.assign(size_t(n_tokens * hc), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<double> pre(static_cast<size_t>(hc));
        for (int64_t s = 0; s < hc; ++s) {
            const size_t m0 = size_t(t * 2 * hc + s);
            const size_t m1 = size_t(t * 2 * hc + hc + s);
            pre[size_t(s)] = sigmoid64(double(mixes[m0]) * double(scale[0]) + double(base[size_t(s)])) + double(hc_eps);
            post[size_t(t * hc + s)] = float(
                double(hc_magnitude) * sigmoid64(double(mixes[m1]) * double(scale[1]) + double(base[size_t(hc + s)])) +
                double(hc_eps));
        }
        for (int64_t i = 0; i < n_embd; ++i) {
            double sum = 0.0;
            for (int64_t s = 0; s < hc; ++s)
                sum += double(x[size_t((t * hc + s) * n_embd + i)]) * pre[size_t(s)];
            out[size_t(t * n_embd + i)] = float(sum);
        }
    }
}

void ihc_head_ref(const std::vector<float>& x, const std::vector<float>& mixes, float scale,
                  const std::vector<float>& base, int64_t n_tokens, int64_t hc, int64_t n_embd, float hc_eps,
                  std::vector<float>& out) {
    out.assign(size_t(n_tokens * n_embd), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<double> pre(static_cast<size_t>(hc));
        for (int64_t s = 0; s < hc; ++s)
            pre[size_t(s)] =
                sigmoid64(double(mixes[size_t(t * hc + s)]) * double(scale) + double(base[size_t(s)])) + double(hc_eps);
        for (int64_t i = 0; i < n_embd; ++i) {
            double sum = 0.0;
            for (int64_t s = 0; s < hc; ++s)
                sum += double(x[size_t((t * hc + s) * n_embd + i)]) * pre[size_t(s)];
            out[size_t(t * n_embd + i)] = float(sum);
        }
    }
}

void ihc_post_ref(const std::vector<float>& residual, const std::vector<float>& block_out,
                  const std::vector<float>& post, const std::vector<float>* peer, int64_t n_tokens, int64_t hc,
                  int64_t n_embd, std::vector<float>& out) {
    out.assign(residual.size(), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const size_t p = size_t(t * hc + s);
            for (int64_t i = 0; i < n_embd; ++i) {
                const size_t bi = size_t(t * n_embd + i);
                const size_t idx = size_t((t * hc + s) * n_embd + i);
                double b = double(block_out[bi]);
                if (peer != nullptr)
                    b += double((*peer)[bi]);
                out[idx] = float(double(residual[idx]) + b * double(post[p]));
            }
        }
    }
}

void flat_rms_norm_ref(const std::vector<float>& res, int64_t n_tokens, int64_t ncols, float eps,
                       std::vector<float>& out) {
    out.assign(res.size(), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        double ss = 0.0;
        for (int64_t j = 0; j < ncols; ++j) {
            const double v = double(res[size_t(t * ncols + j)]);
            ss += v * v;
        }
        const double scale = 1.0 / std::sqrt(ss / double(ncols) + double(eps));
        for (int64_t j = 0; j < ncols; ++j)
            out[size_t(t * ncols + j)] = float(double(res[size_t(t * ncols + j)]) * scale);
    }
}

struct PeerData {
    gpu::DeviceBuffer f32;
    gpu::DeviceBuffer f16;
    std::vector<float> rt;
};

PeerData make_peer(const std::vector<float>& peer, const gpu::Stream& stream) {
    auto f32 = upload(peer, stream);
    auto f16 = must(gpu::DeviceBuffer::create(0, std::max<size_t>(peer.size(), 1) * sizeof(uint16_t)));
    kernels::comm_narrow_f32_to_f16(as<float>(f32.data()), as<uint16_t>(f16.data()), int64_t(peer.size()), stream.get());
    auto rt = download<float>(f32, peer.size(), stream);
    return PeerData{std::move(f32), std::move(f16), std::move(rt)};
}

} // namespace

TEST_CASE("ihc kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::ihc_init(nullptr, nullptr, 3072, 4, 0, stream.get());
    kernels::ihc_pre_reduce(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3072, 4, 0, kIhcEps, kIhcMagnitude,
                            stream.get());
    kernels::ihc_head_reduce(nullptr, nullptr, 0.75f, nullptr, kIhcEps, nullptr, 3072, 4, 0, stream.get());
    kernels::ihc_post_add(nullptr, nullptr, nullptr, nullptr, kRmsEps, 3072, 4, 0, stream.get());
    stream.sync();
}

TEST_CASE("ihc_init broadcasts embeddings across hc streams") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
    };
    const Shape shapes[] = {{3072, 4, 1}, {3072, 4, 7}, {13, 2, 5}, {130, 8, 3}};
    for (const Shape& sh : shapes) {
        CAPTURE(sh.n_embd);
        CAPTURE(sh.hc);
        CAPTURE(sh.T);
        auto embd = random_floats(size_t(sh.T * sh.n_embd), uint64_t(sh.n_embd * 17 + sh.hc * 3 + sh.T));
        auto d_embd = upload(embd, stream);
        auto d_res = must(gpu::DeviceBuffer::create(0, size_t(sh.T * sh.hc * sh.n_embd) * sizeof(float)));

        kernels::ihc_init(as<float>(d_embd.data()), as<float>(d_res.data()), sh.n_embd, sh.hc, sh.T, stream.get());
        const auto got = download<float>(d_res, size_t(sh.T * sh.hc * sh.n_embd), stream);

        std::vector<float> ref(size_t(sh.T * sh.hc * sh.n_embd));
        for (int64_t t = 0; t < sh.T; ++t)
            for (int64_t s = 0; s < sh.hc; ++s)
                std::copy_n(embd.data() + t * sh.n_embd, sh.n_embd, ref.data() + (t * sh.hc + s) * sh.n_embd);
        CHECK(compare_f32(got, ref).exact_mismatches == 0);
    }
}

TEST_CASE("ihc_pre_reduce matches CPU fp64 reference across gates and shapes") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
        float eps;
        float mag;
    };
    const Case cases[] = {
        {3072, 4, 1, kIhcEps, kIhcMagnitude},
        {3072, 4, 7, kIhcEps, kIhcMagnitude},
        {2048, 4, 5, kIhcEps, kIhcMagnitude},
        {128, 2, 3, kIhcEps, kIhcMagnitude},
        {130, 4, 5, kIhcEps, kIhcMagnitude},
        {13, 8, 4, kIhcEps, kIhcMagnitude},
        {64, 4, 9, 0.125f, 1.5f},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        CAPTURE(c.eps);
        CAPTURE(c.mag);
        auto x = random_floats(size_t(c.T * c.hc * c.n_embd), uint64_t(c.n_embd * 13 + c.hc * 7 + c.T));
        auto mixes = random_floats(size_t(c.T * 2 * c.hc), uint64_t(c.T * 19 + c.hc + 1));
        const std::vector<float> scale = {0.75f, 1.25f};
        auto base = random_floats(size_t(2 * c.hc), uint64_t(c.n_embd * 23 + c.hc + 2));

        auto d_x = upload(x, stream);
        auto d_mixes = upload(mixes, stream);
        auto d_scale = upload(scale, stream);
        auto d_base = upload(base, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_post = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.hc) * sizeof(float)));

        kernels::ihc_pre_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), as<float>(d_scale.data()),
                                as<float>(d_base.data()), as<float>(d_out.data()), as<float>(d_post.data()), c.n_embd,
                                c.hc, c.T, c.eps, c.mag, stream.get());
        const auto got_out = download<float>(d_out, size_t(c.T * c.n_embd), stream);
        const auto got_post = download<float>(d_post, size_t(c.T * c.hc), stream);

        std::vector<float> ref_out, ref_post;
        ihc_pre_ref(x, mixes, scale, base, c.T, c.hc, c.n_embd, c.eps, c.mag, ref_out, ref_post);

        const ErrorMetrics mo = compare_f32(got_out, ref_out);
        const ErrorMetrics mp = compare_f32(got_post, ref_post);
        CHECK(mo.rel_rms < 1e-5);
        CHECK(mo.max_abs < 1e-5);
        CHECK(mp.rel_rms < 1e-5);
        CHECK(mp.max_abs < 1e-5);
    }
}

TEST_CASE("ihc_pre_reduce Q8_1Out copy is bit-identical to quantize_row_q8_1") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
    };
    const Case cases[] = {{2048, 4, 1}, {2048, 4, 3}, {128, 4, 2}, {3072, 4, 2}};
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        auto x = random_floats(size_t(c.T * c.hc * c.n_embd), uint64_t(c.n_embd + c.T * 7));
        auto mixes = random_floats(size_t(c.T * 2 * c.hc), uint64_t(c.T * 11 + 3));
        const std::vector<float> scale = {0.75f, 1.25f};
        auto base = random_floats(size_t(2 * c.hc), uint64_t(c.n_embd * 3 + c.T));

        auto d_x = upload(x, stream);
        auto d_mixes = upload(mixes, stream);
        auto d_scale = upload(scale, stream);
        auto d_base = upload(base, stream);
        const size_t q8_bytes = kernels::q8_1_bytes(c.n_embd, c.T);

        auto d_out_fused = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_post_fused = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.hc) * sizeof(float)));
        auto d_q_fused = must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 1)));
        gpu::memset_async(d_q_fused.data(), 0, q8_bytes, stream);
        kernels::ihc_pre_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), as<float>(d_scale.data()),
                                as<float>(d_base.data()), as<float>(d_out_fused.data()), as<float>(d_post_fused.data()),
                                c.n_embd, c.hc, c.T, kIhcEps, kIhcMagnitude, stream.get(),
                                {d_q_fused.data(), c.n_embd});

        auto d_out_ref = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_post_ref = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.hc) * sizeof(float)));
        kernels::ihc_pre_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), as<float>(d_scale.data()),
                                as<float>(d_base.data()), as<float>(d_out_ref.data()), as<float>(d_post_ref.data()),
                                c.n_embd, c.hc, c.T, kIhcEps, kIhcMagnitude, stream.get());

        auto d_q_ref = must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 1)));
        gpu::memset_async(d_q_ref.data(), 0, q8_bytes, stream);
        kernels::quantize_row_q8_1(as<float>(d_out_ref.data()), d_q_ref.data(), c.n_embd, c.n_embd, padded(c.n_embd),
                                   c.T, stream.get());

        CHECK(compare_f32(download<float>(d_out_fused, size_t(c.T * c.n_embd), stream),
                          download<float>(d_out_ref, size_t(c.T * c.n_embd), stream))
                  .exact_mismatches == 0);
        CHECK(compare_f32(download<float>(d_post_fused, size_t(c.T * c.hc), stream),
                          download<float>(d_post_ref, size_t(c.T * c.hc), stream))
                  .exact_mismatches == 0);
        check_q8_1_bytes(d_q_fused, d_q_ref, q8_bytes, stream);
    }
}

TEST_CASE("ihc_head_reduce matches CPU fp64 reference") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
        float scale;
    };
    const Case cases[] = {
        {3072, 4, 1, 0.75f}, {3072, 4, 7, 0.5f}, {2048, 4, 5, 1.25f},
        {130, 4, 5, 0.75f},  {13, 8, 4, 0.3f},   {64, 2, 3, -0.5f},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        CAPTURE(c.scale);
        auto x = random_floats(size_t(c.T * c.hc * c.n_embd), uint64_t(c.n_embd * 17 + c.hc * 5 + c.T));
        auto mixes = random_floats(size_t(c.T * c.hc), uint64_t(c.T * 23 + c.hc + 1));
        auto base = random_floats(size_t(c.hc), uint64_t(c.n_embd * 29 + c.hc + 2));

        auto d_x = upload(x, stream);
        auto d_mixes = upload(mixes, stream);
        auto d_base = upload(base, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));

        kernels::ihc_head_reduce(as<float>(d_x.data()), as<float>(d_mixes.data()), c.scale, as<float>(d_base.data()),
                                 kIhcEps, as<float>(d_out.data()), c.n_embd, c.hc, c.T, stream.get());
        const auto got = download<float>(d_out, size_t(c.T * c.n_embd), stream);

        std::vector<float> ref;
        ihc_head_ref(x, mixes, c.scale, base, c.T, c.hc, c.n_embd, kIhcEps, ref);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);
    }
}

TEST_CASE("ihc_post_add matches CPU fp64 reference and folds an FP16 peer partial bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
        bool peer;
    };
    const Case cases[] = {
        {3072, 4, 3, false}, {3072, 4, 2, true}, {2048, 2, 5, true},
        {130, 4, 5, false},  {13, 4, 4, true},   {64, 8, 3, true},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        CAPTURE(c.peer);
        const size_t res_n = size_t(c.T * c.hc * c.n_embd);
        const size_t blk_n = size_t(c.T * c.n_embd);
        auto residual = random_floats(res_n, uint64_t(c.n_embd * 13 + c.hc * 5 + c.T));
        auto block_out = random_floats(blk_n, uint64_t(c.n_embd * 19 + c.T + 1));
        auto post = random_floats(size_t(c.T * c.hc), uint64_t(c.n_embd * 31 + c.hc + 3));

        std::optional<PeerData> peer;
        std::vector<float> block_sum;
        if (c.peer) {
            auto peer_f32 = random_floats(blk_n, uint64_t(c.n_embd * 37 + c.T + 5));
            peer.emplace(make_peer(peer_f32, stream));
            block_sum.resize(blk_n);
            for (size_t i = 0; i < blk_n; ++i)
                block_sum[i] = block_out[i] + peer->rt[i];
        }

        auto d_blk = upload(block_out, stream);
        auto d_post = upload(post, stream);
        auto d_res = upload(residual, stream);
        kernels::ihc_post_add(as<float>(d_res.data()), as<float>(d_blk.data()), as<float>(d_post.data()), nullptr,
                              kRmsEps, c.n_embd, c.hc, c.T, stream.get(),
                              c.peer ? as<uint16_t>(peer->f16.data()) : nullptr);
        const auto got = download<float>(d_res, res_n, stream);

        std::vector<float> ref;
        ihc_post_ref(residual, block_out, post, c.peer ? &peer->rt : nullptr, c.T, c.hc, c.n_embd, ref);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-5);

        if (c.peer) {
            auto d_blk_sum = upload(block_sum, stream);
            auto d_res_sum = upload(residual, stream);
            kernels::ihc_post_add(as<float>(d_res_sum.data()), as<float>(d_blk_sum.data()), as<float>(d_post.data()),
                                  nullptr, kRmsEps, c.n_embd, c.hc, c.T, stream.get());
            const auto got_sum = download<float>(d_res_sum, res_n, stream);
            CHECK(compare_f32(got_sum, got).exact_mismatches == 0);
        }
    }
}

TEST_CASE("ihc_post_add fused flat RMSNorm matches separate post_add + rms_norm") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t hc;
        int64_t T;
        bool peer;
    };
    const Case cases[] = {
        {3072, 4, 1, false}, {3072, 4, 3, true}, {2048, 2, 4, true},
        {130, 4, 5, false},  {13, 4, 4, true},   {64, 8, 3, true},
    };
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.hc);
        CAPTURE(c.T);
        CAPTURE(c.peer);
        const size_t res_n = size_t(c.T * c.hc * c.n_embd);
        const size_t blk_n = size_t(c.T * c.n_embd);
        const int64_t ncols = c.hc * c.n_embd;
        auto residual = random_floats(res_n, uint64_t(c.n_embd * 41 + c.hc * 7 + c.T));
        auto block_out = random_floats(blk_n, uint64_t(c.n_embd * 43 + c.T + 1));
        auto post = random_floats(size_t(c.T * c.hc), uint64_t(c.n_embd * 47 + c.hc + 3));

        std::optional<PeerData> peer;
        std::vector<float> block_sum;
        if (c.peer) {
            auto peer_f32 = random_floats(blk_n, uint64_t(c.n_embd * 53 + c.T + 5));
            peer.emplace(make_peer(peer_f32, stream));
            block_sum.resize(blk_n);
            for (size_t i = 0; i < blk_n; ++i)
                block_sum[i] = block_out[i] + peer->rt[i];
        }

        auto d_blk = upload(block_out, stream);
        auto d_post = upload(post, stream);
        const uint16_t* peer_ptr = c.peer ? as<uint16_t>(peer->f16.data()) : nullptr;

        auto d_res_fused = upload(residual, stream);
        auto d_norm_fused = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
        kernels::ihc_post_add(as<float>(d_res_fused.data()), as<float>(d_blk.data()), as<float>(d_post.data()),
                              as<float>(d_norm_fused.data()), kRmsEps, c.n_embd, c.hc, c.T, stream.get(), peer_ptr);
        const auto res_fused = download<float>(d_res_fused, res_n, stream);
        const auto norm_fused = download<float>(d_norm_fused, res_n, stream);

        auto d_res_sep = upload(residual, stream);
        auto d_norm_sep = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
        kernels::ihc_post_add(as<float>(d_res_sep.data()), as<float>(d_blk.data()), as<float>(d_post.data()), nullptr,
                              kRmsEps, c.n_embd, c.hc, c.T, stream.get(), peer_ptr);
        kernels::rms_norm(as<float>(d_res_sep.data()), nullptr, as<float>(d_norm_sep.data()), c.T, ncols, 1, kRmsEps,
                          stream.get());
        const auto res_sep = download<float>(d_res_sep, res_n, stream);
        const auto norm_sep = download<float>(d_norm_sep, res_n, stream);

        CHECK(compare_f32(res_fused, res_sep).exact_mismatches == 0);
        if (c.n_embd % 4 == 0) {
            CHECK(compare_f32(norm_fused, norm_sep).exact_mismatches == 0);
        } else {
            const ErrorMetrics m = compare_f32(norm_fused, norm_sep);
            CHECK(m.rel_rms < 1e-5);
            CHECK(m.max_abs < 1e-5);
        }

        std::vector<float> ref_res, ref_norm;
        ihc_post_ref(residual, block_out, post, c.peer ? &peer->rt : nullptr, c.T, c.hc, c.n_embd, ref_res);
        flat_rms_norm_ref(ref_res, c.T, ncols, kRmsEps, ref_norm);
        const ErrorMetrics mr = compare_f32(res_fused, ref_res);
        const ErrorMetrics mn = compare_f32(norm_fused, ref_norm);
        CHECK(mr.rel_rms < 1e-5);
        CHECK(mr.max_abs < 1e-5);
        CHECK(mn.rel_rms < 1e-5);
        CHECK(mn.max_abs < 1e-5);

        if (c.peer) {
            auto d_blk_sum = upload(block_sum, stream);
            auto d_res_sum = upload(residual, stream);
            auto d_norm_sum = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
            kernels::ihc_post_add(as<float>(d_res_sum.data()), as<float>(d_blk_sum.data()), as<float>(d_post.data()),
                                  as<float>(d_norm_sum.data()), kRmsEps, c.n_embd, c.hc, c.T, stream.get());
            const auto res_sum = download<float>(d_res_sum, res_n, stream);
            const auto norm_sum = download<float>(d_norm_sum, res_n, stream);
            CHECK(compare_f32(res_sum, res_fused).exact_mismatches == 0);
            CHECK(compare_f32(norm_sum, norm_fused).exact_mismatches == 0);
        }
    }
}

TEST_CASE("ihc kernels are capturable and replayable in a CUDA graph") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc = 4;
    constexpr int64_t T = 4;
    const size_t q8_bytes = kernels::q8_1_bytes(n_embd, T);

    auto embd = random_floats(size_t(T * n_embd), 601);
    auto mixes = random_floats(size_t(T * 2 * hc), 602);
    const std::vector<float> scale = {0.75f, 1.25f};
    auto base = random_floats(size_t(2 * hc), 603);
    auto block_out = random_floats(size_t(T * n_embd), 604);
    auto head_mixes = random_floats(size_t(T * hc), 605);
    auto head_base = random_floats(size_t(hc), 606);
    auto peer_f32 = random_floats(size_t(T * n_embd), 607);

    auto d_embd = upload(embd, stream);
    auto d_mixes = upload(mixes, stream);
    auto d_scale = upload(scale, stream);
    auto d_base = upload(base, stream);
    auto d_blk = upload(block_out, stream);
    auto d_head_mixes = upload(head_mixes, stream);
    auto d_head_base = upload(head_base, stream);
    PeerData peer = make_peer(peer_f32, stream);

    auto run_chain = [&](gpu::DeviceBuffer& res, gpu::DeviceBuffer& out, gpu::DeviceBuffer& post, gpu::DeviceBuffer& q8,
                         gpu::DeviceBuffer& norm, gpu::DeviceBuffer& head_out) {
        kernels::ihc_init(as<float>(d_embd.data()), as<float>(res.data()), n_embd, hc, T, stream.get());
        kernels::ihc_pre_reduce(as<float>(res.data()), as<float>(d_mixes.data()), as<float>(d_scale.data()),
                                as<float>(d_base.data()), as<float>(out.data()), as<float>(post.data()), n_embd, hc, T,
                                kIhcEps, kIhcMagnitude, stream.get(), {q8.data(), n_embd});
        kernels::ihc_post_add(as<float>(res.data()), as<float>(d_blk.data()), as<float>(post.data()),
                              as<float>(norm.data()), kRmsEps, n_embd, hc, T, stream.get(),
                              as<uint16_t>(peer.f16.data()));
        kernels::ihc_head_reduce(as<float>(res.data()), as<float>(d_head_mixes.data()), 0.75f,
                                 as<float>(d_head_base.data()), kIhcEps, as<float>(head_out.data()), n_embd, hc, T,
                                 stream.get());
    };

    auto make_outputs = [&] {
        struct Out {
            gpu::DeviceBuffer res, out, post, q8, norm, head;
        };
        return Out{must(gpu::DeviceBuffer::create(0, size_t(T * hc * n_embd) * sizeof(float))),
                   must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float))),
                   must(gpu::DeviceBuffer::create(0, size_t(T * hc) * sizeof(float))),
                   must(gpu::DeviceBuffer::create(0, std::max<size_t>(q8_bytes, 1))),
                   must(gpu::DeviceBuffer::create(0, size_t(T * hc * n_embd) * sizeof(float))),
                   must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)))};
    };

    auto eager = make_outputs();
    gpu::memset_async(eager.q8.data(), 0, q8_bytes, stream);
    run_chain(eager.res, eager.out, eager.post, eager.q8, eager.norm, eager.head);
    const auto res_eager = download<float>(eager.res, size_t(T * hc * n_embd), stream);
    const auto out_eager = download<float>(eager.out, size_t(T * n_embd), stream);
    const auto post_eager = download<float>(eager.post, size_t(T * hc), stream);
    const auto norm_eager = download<float>(eager.norm, size_t(T * hc * n_embd), stream);
    const auto head_eager = download<float>(eager.head, size_t(T * n_embd), stream);
    const auto q8_eager = download_bytes(eager.q8, q8_bytes, stream);

    auto graph_out = make_outputs();
    gpu::memset_async(graph_out.q8.data(), 0, q8_bytes, stream);
    gpu::Graph::begin_capture(stream);
    run_chain(graph_out.res, graph_out.out, graph_out.post, graph_out.q8, graph_out.norm, graph_out.head);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    graph.launch(stream, 1);

    const auto res_graph = download<float>(graph_out.res, size_t(T * hc * n_embd), stream);
    const auto out_graph = download<float>(graph_out.out, size_t(T * n_embd), stream);
    const auto post_graph = download<float>(graph_out.post, size_t(T * hc), stream);
    const auto norm_graph = download<float>(graph_out.norm, size_t(T * hc * n_embd), stream);
    const auto head_graph = download<float>(graph_out.head, size_t(T * n_embd), stream);
    const auto q8_graph = download_bytes(graph_out.q8, q8_bytes, stream);

    CHECK(compare_f32(res_graph, res_eager).exact_mismatches == 0);
    CHECK(compare_f32(out_graph, out_eager).exact_mismatches == 0);
    CHECK(compare_f32(post_graph, post_eager).exact_mismatches == 0);
    CHECK(compare_f32(norm_graph, norm_eager).exact_mismatches == 0);
    CHECK(compare_f32(head_graph, head_eager).exact_mismatches == 0);
    CHECK(q8_graph == q8_eager);
}
