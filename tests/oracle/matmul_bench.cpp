// Times kernels::matmul and kernels::matmul_ids against ggml's mul_mat and mul_mat_id. A doctest executable that
// is not registered with ctest; run it under flock /tmp/automoe-gpu.lock. Both sides run a CUDA graph of kOps identical
// ops; a sample is the wall-clock time of one graph launch until synchronized, divided by kOps; the median of kReps
// samples is shown.

#include "../kernels/matmul_test_util.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "kernels/quant/quant_types.h"

#include <chrono>
#include <cstdio>
#include <doctest.h>

using namespace am;
using am::test::as;
using am::test::must;

namespace {

constexpr int kOps = 20;
constexpr int kReps = 50;
constexpr int64_t kExperts = 256;
constexpr int kRoutes = 8;

constexpr QuantType kTypes[] = {
#define AM_TYPE_(name) QuantType::name,
    AM_GPU_QUANT_TYPES(AM_TYPE_)
#undef AM_TYPE_
};

ggml_type ggml_of(QuantType t) {
    return ggml_type(uint32_t(t));
}

template <class Enqueue>
double time_ours(const gpu::Stream& stream, Enqueue enqueue) {
    gpu::Graph::begin_capture(stream);
    for (int k = 0; k < kOps; ++k)
        enqueue();
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    uint64_t seq = 1;
    // Warm-up, mostly for the GPU clocks, which drop while the host prepares the next case.
    const auto w0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(300)) {
        graph.launch(stream, seq++);
        stream.sync();
    }
    std::vector<double> seconds;
    for (int k = 0; k < kReps; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        graph.launch(stream, seq++);
        stream.sync();
        seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::nth_element(seconds.begin(), seconds.begin() + kReps / 2, seconds.end());
    return seconds[kReps / 2] / kOps;
}

void report(const char* op, QuantType type, int64_t n_in, int64_t n_out, int64_t n_tokens, double ggml_s,
            double ours_s) {
    std::printf("%-10s %-5s %5lld->%-5lld %5lld %10.1f %10.1f %7.3f\n", op, quant_info(type)->name.data(),
                (long long)n_in, (long long)n_out, (long long)n_tokens, ggml_s * 1e6, ours_s * 1e6, ours_s / ggml_s);
    std::fflush(stdout);
}

} // namespace

TEST_CASE("matmul speed vs ggml") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    std::mt19937 rng(1);
    std::printf("%-10s %-5s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");

    for (const QuantType type : kTypes) {
        for (const auto [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 4096}, {4096, 2048}}) {
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), n_out, n_in, 1);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), stream);
            const kernels::WeightView w{wd.data(), type, n_in, n_out, q.size() / size_t(n_out)};
            for (const int64_t n_tokens : {int64_t(1), int64_t(8), int64_t(512)}) {
                const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 2);
                const oracle::Input in[] = {{ggml_of(type), {n_in, n_out, 1, 1}, q.data()},
                                            {GGML_TYPE_F32, {n_in, n_tokens, 1, 1}, x.data()}};
                const double g = oracle::time_op(
                    in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); }, kOps, kReps);
                test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(n_tokens * n_out), 0,
                                                             kernels::matmul_workspace_bytes(type, n_in, n_tokens));
                gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
                const double o = time_ours(stream, [&] {
                    kernels::matmul(w, as<float>(b.x.data()), as<float>(b.y.data()), n_tokens,
                                    {b.ws.data(), b.ws.bytes()}, stream.get());
                });
                report("matmul", type, n_in, n_out, n_tokens, g, o);
            }
        }
        for (const auto [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 512}, {512, 2048}}) {
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), kExperts * n_out, n_in, 3);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), stream);
            const uint64_t row_bytes = q.size() / size_t(kExperts * n_out);
            const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, row_bytes * uint64_t(n_out),
                                         kExperts};
            for (const int64_t n_tokens : {int64_t(1), int64_t(8), int64_t(512)}) {
                const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 4);
                const std::vector<int32_t> ids = test::random_ids(n_tokens, kExperts, kRoutes, rng);
                const oracle::Input in[] = {{ggml_of(type), {n_in, n_out, kExperts, 1}, q.data()},
                                            {GGML_TYPE_F32, {n_in, 1, n_tokens, 1}, x.data()},
                                            {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()}};
                const double g = oracle::time_op(
                    in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); }, kOps, kReps);
                test::MatmulBuffers b =
                    test::matmul_buffers(x.size(), size_t(n_tokens * kRoutes * n_out), ids.size(),
                                         kernels::matmul_ids_workspace_bytes(type, n_in, kExperts, n_tokens, kRoutes));
                gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
                gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
                const double o = time_ours(stream, [&] {
                    kernels::matmul_ids(bank, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens, kRoutes,
                                        as<float>(b.y.data()), {b.ws.data(), b.ws.bytes()}, stream.get());
                });
                report("matmul_ids", type, n_in, n_out, n_tokens, g, o);
            }
        }
    }
}
