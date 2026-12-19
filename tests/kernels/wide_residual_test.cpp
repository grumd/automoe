// Wide-residual kernel tests: init/read/readout/read_norm/write against an fp64 CPU reference for Nano's 3-stream
// layout, including non-multiple widths, extra updates and zero-token guards.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/wide_residual.h"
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

Metrics compare(const std::vector<float>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double d2 = 0.0, r2 = 0.0, mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        d2 += d * d;
        r2 += ref[i] * ref[i];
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

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

void check_metrics(const Metrics& m, const char* what) {
    CAPTURE(what);
    CHECK(m.rel_rms < 2e-6);
    CHECK(m.max_abs < 1e-5);
}

} // namespace

TEST_CASE("wide residual kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    kernels::wide_residual_init(nullptr, nullptr, 128, 3, 0, stream.get());
    kernels::wide_residual_read(nullptr, nullptr, nullptr, 128, 3, 0, stream.get());
    kernels::wide_residual_read_norm(nullptr, nullptr, nullptr, 1e-6f, nullptr, 128, 3, 0, stream.get());
    kernels::wide_residual_readout(nullptr, nullptr, nullptr, 128, 3, 0, stream.get());
    kernels::wide_residual_write(nullptr, nullptr, nullptr, nullptr, nullptr, 128, 3, 0, stream.get());
    stream.sync();
}

TEST_CASE("wide residual init, read, readout and read_norm match the 3-stream reference") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t n_streams;
        int64_t T;
    };
    const Case cases[] = {{3072, 3, 7}, {13, 3, 5}, {256, 3, 1}, {260, 2, 4}, {32, 1, 3}};
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.n_streams);
        CAPTURE(c.T);
        auto embd = random_floats(size_t(c.T * c.n_embd), uint64_t(c.n_embd * 7 + c.T));
        const auto read_logit = random_floats(size_t(c.n_streams), uint64_t(c.n_embd * 11 + 3));
        std::vector<float> read_scale(size_t(c.n_streams));
        for (size_t s = 0; s < size_t(c.n_streams); ++s)
            read_scale[s] = float(sigmoid(double(read_logit[s])));
        auto gamma = random_floats(size_t(c.n_embd), uint64_t(c.n_embd * 13 + 5));
        const float eps = 1e-5f;

        auto d_embd = upload(embd, stream);
        auto d_res = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_streams * c.n_embd) * sizeof(float)));
        kernels::wide_residual_init(as<float>(d_embd.data()), as<float>(d_res.data()), c.n_embd, c.n_streams, c.T,
                                    stream.get());
        const auto got_res = download<float>(d_res, size_t(c.T * c.n_streams * c.n_embd), stream);
        std::vector<double> ref_res(size_t(c.T * c.n_streams * c.n_embd));
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t s = 0; s < c.n_streams; ++s)
                for (int64_t i = 0; i < c.n_embd; ++i)
                    ref_res[size_t((t * c.n_streams + s) * c.n_embd + i)] = embd[size_t(t * c.n_embd + i)];
        std::vector<float> ref_res_f(ref_res.begin(), ref_res.end());
        CHECK(got_res == ref_res_f);

        // Randomize residual for read/write tests.
        const auto residual = random_floats(size_t(c.T * c.n_streams * c.n_embd), uint64_t(c.n_embd * 17 + c.T));
        auto d_res2 = upload(residual, stream);
        auto d_read = upload(read_scale, stream);
        auto d_gamma = upload(gamma, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_out_norm = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_out_norm_ng = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_out_readout = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));

        kernels::wide_residual_read(as<float>(d_res2.data()), as<float>(d_read.data()), as<float>(d_out.data()),
                                    c.n_embd, c.n_streams, c.T, stream.get());
        kernels::wide_residual_readout(as<float>(d_res2.data()), as<float>(d_read.data()),
                                       as<float>(d_out_readout.data()), c.n_embd, c.n_streams, c.T, stream.get());
        kernels::wide_residual_read_norm(as<float>(d_res2.data()), as<float>(d_read.data()),
                                         as<float>(d_gamma.data()), eps, as<float>(d_out_norm.data()), c.n_embd,
                                         c.n_streams, c.T, stream.get());
        kernels::wide_residual_read_norm(as<float>(d_res2.data()), as<float>(d_read.data()), nullptr, eps,
                                         as<float>(d_out_norm_ng.data()), c.n_embd, c.n_streams, c.T, stream.get());

        const auto got_read = download<float>(d_out, size_t(c.T * c.n_embd), stream);
        const auto got_readout = download<float>(d_out_readout, size_t(c.T * c.n_embd), stream);
        const auto got_norm = download<float>(d_out_norm, size_t(c.T * c.n_embd), stream);
        const auto got_norm_ng = download<float>(d_out_norm_ng, size_t(c.T * c.n_embd), stream);
        CHECK(got_read == got_readout);

        std::vector<double> ref_mix(size_t(c.T * c.n_embd), 0.0);
        std::vector<double> ref_norm(size_t(c.T * c.n_embd), 0.0), ref_norm_ng(size_t(c.T * c.n_embd), 0.0);
        for (int64_t t = 0; t < c.T; ++t) {
            double ss = 0.0;
            for (int64_t i = 0; i < c.n_embd; ++i) {
                double mix = 0.0;
                for (int64_t s = 0; s < c.n_streams; ++s)
                    mix += double(read_scale[size_t(s)]) *
                           double(residual[size_t((t * c.n_streams + s) * c.n_embd + i)]);
                ref_mix[size_t(t * c.n_embd + i)] = mix;
                ss += mix * mix;
            }
            const double rstd = 1.0 / std::sqrt(ss / double(c.n_embd) + double(eps));
            for (int64_t i = 0; i < c.n_embd; ++i) {
                ref_norm_ng[size_t(t * c.n_embd + i)] = ref_mix[size_t(t * c.n_embd + i)] * rstd;
                ref_norm[size_t(t * c.n_embd + i)] = ref_mix[size_t(t * c.n_embd + i)] * rstd * gamma[size_t(i)];
            }
        }
        check_metrics(compare(got_read, ref_mix), "read");
        check_metrics(compare(got_norm, ref_norm), "read_norm");
        check_metrics(compare(got_norm_ng, ref_norm_ng), "read_norm_no_gamma");
    }
}

TEST_CASE("wide residual write applies retention and write discounts, including an extra update") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t n_streams;
        int64_t T;
        float max_forget;
        bool extra;
    };
    const Case cases[] = {{3072, 3, 5, 1.0f, true}, {13, 3, 4, 0.1f, false}, {256, 3, 1, 0.0f, true}};
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.T);
        const auto residual = random_floats(size_t(c.T * c.n_streams * c.n_embd), uint64_t(c.n_embd + 31));
        const auto update = random_floats(size_t(c.T * c.n_embd), uint64_t(c.n_embd + 37));
        const auto extra_up = random_floats(size_t(c.T * c.n_embd), uint64_t(c.n_embd + 41));
        const auto write_logit = random_floats(size_t(c.n_streams), uint64_t(c.n_embd + 43));
        const auto retention_logit = random_floats(size_t(c.n_streams), uint64_t(c.n_embd + 47));
        std::vector<float> write_scale(size_t(c.n_streams)), retention(size_t(c.n_streams));
        for (size_t s = 0; s < size_t(c.n_streams); ++s) {
            write_scale[s] = float(2.0 * sigmoid(double(write_logit[s])));
            retention[s] = float(1.0 - double(c.max_forget) * sigmoid(-double(retention_logit[s])));
        }

        auto d_res = upload(residual, stream);
        auto d_upd = upload(update, stream);
        auto d_extra = upload(extra_up, stream);
        auto d_write = upload(write_scale, stream);
        auto d_ret = upload(retention, stream);
        kernels::wide_residual_write(as<float>(d_res.data()), as<float>(d_upd.data()),
                                     c.extra ? as<float>(d_extra.data()) : nullptr, as<float>(d_write.data()),
                                     as<float>(d_ret.data()), c.n_embd, c.n_streams, c.T, stream.get());
        const auto got = download<float>(d_res, residual.size(), stream);

        std::vector<double> ref(residual.size());
        for (int64_t t = 0; t < c.T; ++t) {
            for (int64_t s = 0; s < c.n_streams; ++s) {
                const double w = double(write_scale[size_t(s)]);
                const double r = double(retention[size_t(s)]);
                for (int64_t i = 0; i < c.n_embd; ++i) {
                    const size_t idx = size_t((t * c.n_streams + s) * c.n_embd + i);
                    double upd = update[size_t(t * c.n_embd + i)];
                    if (c.extra)
                        upd += extra_up[size_t(t * c.n_embd + i)];
                    ref[idx] = double(residual[idx]) * r + upd * w;
                }
            }
        }
        check_metrics(compare(got, ref), "write");
    }
}

TEST_CASE("wide residual write_read_norm is bit-identical to separate write and read_norm") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_embd;
        int64_t n_streams;
        int64_t T;
        bool extra;
        bool gamma;
    };
    const Case cases[] = {{3072, 3, 3, false, true},
                          {13, 3, 5, true, true},
                          {256, 5, 2, false, false},
                          {1024, 4, 1, true, true},
                          {2048, 2, 4, false, true}};
    for (const Case& c : cases) {
        CAPTURE(c.n_embd);
        CAPTURE(c.n_streams);
        CAPTURE(c.T);
        CAPTURE(c.extra);
        CAPTURE(c.gamma);
        const auto residual = random_floats(size_t(c.T * c.n_streams * c.n_embd), uint64_t(c.n_embd + 61));
        const auto update = random_floats(size_t(c.T * c.n_embd), uint64_t(c.n_embd + 67));
        const auto extra_up = random_floats(size_t(c.T * c.n_embd), uint64_t(c.n_embd + 71));
        const auto write_scale = random_floats(size_t(c.n_streams), uint64_t(c.n_embd + 73));
        const auto retention = random_floats(size_t(c.n_streams), uint64_t(c.n_embd + 79));
        const auto read_scale = random_floats(size_t(c.n_streams), uint64_t(c.n_embd + 83));
        const auto gamma = random_floats(size_t(c.n_embd), uint64_t(c.n_embd + 89));
        const float eps = 1e-5f;

        auto d_res_a = upload(residual, stream);
        auto d_res_b = upload(residual, stream);
        auto d_upd = upload(update, stream);
        auto d_extra = upload(extra_up, stream);
        auto d_ws = upload(write_scale, stream);
        auto d_ret = upload(retention, stream);
        auto d_rs = upload(read_scale, stream);
        auto d_gamma = upload(gamma, stream);
        auto d_out_a = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        auto d_out_b = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_embd) * sizeof(float)));
        const float* gamma_ptr = c.gamma ? as<float>(d_gamma.data()) : nullptr;
        const float* extra_ptr = c.extra ? as<float>(d_extra.data()) : nullptr;

        kernels::wide_residual_write(as<float>(d_res_a.data()), as<float>(d_upd.data()), extra_ptr,
                                     as<float>(d_ws.data()), as<float>(d_ret.data()), c.n_embd, c.n_streams, c.T,
                                     stream.get());
        kernels::wide_residual_read_norm(as<float>(d_res_a.data()), as<float>(d_rs.data()), gamma_ptr, eps,
                                         as<float>(d_out_a.data()), c.n_embd, c.n_streams, c.T, stream.get());
        kernels::wide_residual_write_read_norm(as<float>(d_res_b.data()), as<float>(d_upd.data()), extra_ptr,
                                               as<float>(d_ws.data()), as<float>(d_ret.data()),
                                               as<float>(d_rs.data()), gamma_ptr, eps,
                                               as<float>(d_out_b.data()), c.n_embd, c.n_streams, c.T, stream.get());
        const auto got_res_a = download<float>(d_res_a, residual.size(), stream);
        const auto got_res_b = download<float>(d_res_b, residual.size(), stream);
        const auto got_out_a = download<float>(d_out_a, size_t(c.T * c.n_embd), stream);
        const auto got_out_b = download<float>(d_out_b, size_t(c.T * c.n_embd), stream);
        CHECK(got_res_a == got_res_b);
        CHECK(got_out_a == got_out_b);
    }
}
