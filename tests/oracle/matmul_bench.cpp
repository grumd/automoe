// Times kernels::matmul and kernels::matmul_ids against ggml's mul_mat and mul_mat_id. A doctest executable that
// is not registered with ctest; run it under flock /tmp/automoe-gpu.lock. Both sides run a CUDA graph of kOps identical
// ops; a sample is the wall-clock time of one graph launch until synchronized, divided by kOps; the median of kReps
// samples is shown.

#include "../kernels/matmul_test_util.h"
#include "../support/bf16.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "kernels/float/gemm.cuh"
#include "kernels/float/mmf.cuh"
#include "kernels/float/mmvf.cuh"
#include "kernels/quant/quant_types.h"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <doctest.h>
#include <initializer_list>
#include <string_view>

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

// The float weights of the model: the router with the shared-expert gate, indexer, PLE.
struct FloatShape {
    QuantType type;
    int64_t n_in, n_out;
};
constexpr FloatShape kFloatShapes[] = {{QuantType::F32, 2048, 257},
                                       {QuantType::BF16, 2048, 512},
                                       {QuantType::BF16, 2048, 128},
                                       {QuantType::BF16, 2048, 8192},
                                       {QuantType::BF16, 2048, 2048}};

// Device weights of a float shape, random in [-1, 1), and the host bytes ggml reads.
struct FloatWeights {
    std::vector<float> f32;
    std::vector<uint16_t> bf16;
    gpu::DeviceBuffer device;
    kernels::WeightView view;

    FloatWeights(const FloatShape& s, const gpu::Stream& stream)
        : f32(test::random_floats(size_t(s.n_in * s.n_out), 5)),
          device(must(gpu::DeviceBuffer::create(0, size_t(s.n_in * s.n_out) * (s.type == QuantType::F32 ? 4 : 2)))) {
        if (s.type == QuantType::BF16)
            bf16 = test::to_bf16(f32);
        gpu::copy_async(device.data(), host(), device.bytes(), stream);
        view = {device.data(), s.type, s.n_in, s.n_out, device.bytes() / size_t(s.n_out)};
    }
    const void* host() const {
        return bf16.empty() ? static_cast<const void*>(f32.data()) : static_cast<const void*>(bf16.data());
    }
};

void report(const char* op, QuantType type, int64_t n_in, int64_t n_out, int64_t n_tokens, double ggml_s,
            double ours_s) {
    std::printf("%-10s %-5s %5lld->%-5lld %5lld %10.1f %10.1f %7.3f\n", op, quant_info(type)->name.data(),
                (long long)n_in, (long long)n_out, (long long)n_tokens, ggml_s * 1e6, ours_s * 1e6, ours_s / ggml_s);
    std::fflush(stdout);
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

std::string_view trim_ws(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

bool type_enabled(QuantType type) {
    const char* env = std::getenv("AUTOMOE_BENCH_TYPES");
    if (env == nullptr || env[0] == '\0')
        return true;
    const QuantInfo* info = quant_info(type);
    if (info == nullptr)
        return false;
    std::string_view list(env);
    while (!list.empty()) {
        const size_t comma = list.find(',');
        const std::string_view token = trim_ws(comma == std::string_view::npos ? list : list.substr(0, comma));
        if (!token.empty() && iequals(token, info->name))
            return true;
        if (comma == std::string_view::npos)
            break;
        list.remove_prefix(comma + 1);
    }
    return false;
}

void bench_dense(const gpu::Stream& stream, QuantType type, int64_t n_in, int64_t n_out,
                 std::initializer_list<int64_t> tokens) {
    const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), n_out, n_in, 1);
    const uint64_t row_bytes = q.size() / size_t(n_out);
    gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
    gpu::copy_async(wd.data(), q.data(), q.size(), stream);
    const kernels::WeightView w{wd.data(), type, n_in, n_out, row_bytes};
    for (const int64_t n_tokens : tokens) {
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 2);
        const float one = 1.0f;
        const oracle::Input in[] = {{ggml_of(type), {n_in, n_out, 1, 1}, q.data()},
                                    {GGML_TYPE_F32, {n_in, n_tokens, 1, 1}, x.data()},
                                    {GGML_TYPE_F32, {1, 1, 1, 1}, &one}};
        const double g =
            type == QuantType::NVFP4
                ? oracle::time_op(
                      in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_ext(ctx, t[0], t[1], t[2], nullptr); },
                      kOps, kReps)
                : oracle::time_op(
                      std::span<const oracle::Input>(in, 2),
                      [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); }, kOps, kReps);
        test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(n_tokens * n_out), 0,
                                                     kernels::matmul_workspace_bytes(type, n_in, n_tokens));
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        const double o = time_ours(stream, [&] {
            kernels::matmul(w, as<float>(b.x.data()), as<float>(b.y.data()), n_tokens, {b.ws.data(), b.ws.bytes()},
                            stream.get());
        });
        report("matmul", type, n_in, n_out, n_tokens, g, o);
    }
}

void bench_routed(const gpu::Stream& stream, std::mt19937& rng, QuantType type, int64_t n_in, int64_t n_out,
                  std::initializer_list<int64_t> tokens) {
    const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), kExperts * n_out, n_in, 3);
    const size_t matrix_bytes = q.size() / size_t(kExperts);
    const uint64_t row_bytes = matrix_bytes / size_t(n_out);
    gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
    gpu::copy_async(wd.data(), q.data(), q.size(), stream);
    const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, matrix_bytes, kExperts};
    const std::vector<float> ones(size_t(kExperts), 1.0f);
    for (const int64_t n_tokens : tokens) {
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 4);
        const std::vector<int32_t> ids = test::random_ids(n_tokens, kExperts, kRoutes, rng);
        const oracle::Input in[] = {{ggml_of(type), {n_in, n_out, kExperts, 1}, q.data()},
                                    {GGML_TYPE_F32, {n_in, 1, n_tokens, 1}, x.data()},
                                    {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()},
                                    {GGML_TYPE_F32, {kExperts, 1, 1, 1}, ones.data()}};
        const double g =
            type == QuantType::NVFP4
                ? oracle::time_op(
                      in,
                      [](ggml_context* ctx, auto t) {
                          return ggml_mul_mat_id_ext(ctx, t[0], t[1], t[2], t[3], nullptr);
                      },
                      kOps, kReps)
                : oracle::time_op(
                      std::span<const oracle::Input>(in, 3),
                      [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); }, kOps, kReps);
        test::MatmulBuffers b = test::matmul_buffers(
            x.size(), size_t(n_tokens * kRoutes * n_out), ids.size(),
            kernels::matmul_ids_workspace_bytes(type, n_in, kExperts, kExperts, n_tokens, kRoutes));
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        const double o = time_ours(stream, [&] {
            kernels::matmul_ids(bank, kExperts, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens, kRoutes,
                                as<float>(b.y.data()), {b.ws.data(), b.ws.bytes()}, stream.get());
        });
        report("matmul_ids", type, n_in, n_out, n_tokens, g, o);
    }
}

} // namespace

TEST_CASE("matmul speed vs ggml") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    std::mt19937 rng(1);
    std::printf("%-10s %-5s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");

    for (const QuantType type : kTypes) {
        if (!type_enabled(type))
            continue;
        for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 4096}, {4096, 2048}}) {
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), n_out, n_in, 1);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), stream);
            const kernels::WeightView w{wd.data(), type, n_in, n_out, q.size() / size_t(n_out)};
            for (const int64_t n_tokens : {int64_t(1), int64_t(8), int64_t(512), int64_t(2048)}) {
                // A type without an MMQ has no path past mmvq's token limit.
                if (!kernels::gpu_has_mmq(type) && n_tokens > 8)
                    continue;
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
        for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 512}, {512, 2048}}) {
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), kExperts * n_out, n_in, 3);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), stream);
            const uint64_t row_bytes = q.size() / size_t(kExperts * n_out);
            const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, row_bytes * uint64_t(n_out),
                                         kExperts};
            for (const int64_t n_tokens : {int64_t(1), int64_t(8), int64_t(512), int64_t(2048)}) {
                // A type without an MMQ has no path past mmvq's token limit.
                if (!kernels::gpu_has_mmq(type) && n_tokens > 8)
                    continue;
                const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 4);
                const std::vector<int32_t> ids = test::random_ids(n_tokens, kExperts, kRoutes, rng);
                const oracle::Input in[] = {{ggml_of(type), {n_in, n_out, kExperts, 1}, q.data()},
                                            {GGML_TYPE_F32, {n_in, 1, n_tokens, 1}, x.data()},
                                            {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()}};
                const double g = oracle::time_op(
                    in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); }, kOps, kReps);
                test::MatmulBuffers b = test::matmul_buffers(
                    x.size(), size_t(n_tokens * kRoutes * n_out), ids.size(),
                    kernels::matmul_ids_workspace_bytes(type, n_in, kExperts, kExperts, n_tokens, kRoutes));
                gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
                gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
                const double o = time_ours(stream, [&] {
                    kernels::matmul_ids(bank, kExperts, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens,
                                        kRoutes, as<float>(b.y.data()), {b.ws.data(), b.ws.bytes()}, stream.get());
                });
                report("matmul_ids", type, n_in, n_out, n_tokens, g, o);
            }
        }
    }
}

TEST_CASE("float matmul speed vs ggml") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    std::printf("%-10s %-5s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");
    for (const FloatShape& s : kFloatShapes) {
        const FloatWeights w(s, stream);
        for (const int64_t n_tokens : {1, 2, 4, 8, 16, 24, 32, 64, 512, 4096}) {
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), 2);
            const oracle::Input in[] = {{ggml_of(s.type), {s.n_in, s.n_out, 1, 1}, w.host()},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
            const double g = oracle::time_op(
                in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); }, kOps, kReps);
            test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(n_tokens * s.n_out), 0,
                                                         kernels::matmul_workspace_bytes(s.type, s.n_in, n_tokens));
            gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
            const double o = time_ours(stream, [&] {
                kernels::matmul(w.view, as<float>(b.x.data()), as<float>(b.y.data()), n_tokens,
                                {b.ws.data(), b.ws.bytes()}, stream.get());
            });
            report("matmul", s.type, s.n_in, s.n_out, n_tokens, g, o);
        }
    }
}

// The crossover between the small-batch float kernels and the tiled GEMM: each timed at every token count up to past
// the small kernels' limits, on every float shape (0 where a kernel doesn't take the shape). The GEMM runs as matmul
// would run it (BF16 on tensor cores on Ampere+).
TEST_CASE("float matmul crossover") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const bool ampere = info.cc_major >= 8;
    std::printf("%-5s %11s %5s %10s %10s %10s\n", "type", "shape", "tok", "mmvf us", "mmf us", "gemm us");
    for (const FloatShape& s : kFloatShapes) {
        const FloatWeights w(s, stream);
        for (int64_t n_tokens = 1; n_tokens <= MMVF_MAX_BATCH_SIZE + 8; ++n_tokens) {
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), 2);
            const size_t gemm_ws = kernels::gemm_workspace_bytes(s.type, s.n_in, n_tokens);
            test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(n_tokens * s.n_out), 0, gemm_ws);
            gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
            const float* xd = as<float>(b.x.data());
            float* yd = as<float>(b.y.data());
            const auto us = [&](auto enqueue) { return time_ours(stream, enqueue) * 1e6; };
            double vf = 0, f = 0;
            if (n_tokens <= MMVF_MAX_BATCH_SIZE) {
                vf = us([&] {
                    kernels::MmvfArgs a{};
                    a.type = s.type;
                    a.x = w.view.data;
                    a.y = xd;
                    a.dst = yd;
                    a.ncols_x = s.n_in;
                    a.nrows_x = s.n_out;
                    a.ncols_dst = int(n_tokens);
                    a.stride_row_x = s.n_in;
                    a.stride_col_y = s.n_in;
                    a.stride_col_dst = s.n_out;
                    kernels::mul_mat_vec_f(a, stream.get());
                });
            }
            if (s.type == QuantType::BF16 && ampere && kernels::mmf_fits(s.n_in, s.n_out, n_tokens))
                f = us([&] {
                    kernels::mul_mat_f(
                        {s.type, w.view.data, xd, yd, s.n_in, s.n_out, int(n_tokens), s.n_in, s.n_in, s.n_out},
                        stream.get());
                });
            const double gm = us([&] {
                kernels::gemm({s.type, w.view.data, xd, yd, s.n_in, s.n_out, n_tokens, s.n_in,
                               s.type == QuantType::BF16 && ampere, b.ws.data(), b.ws.bytes()},
                              stream.get());
            });
            std::printf("%-5s %5lld->%-5lld %5lld %10.1f %10.1f %10.1f\n", quant_info(s.type)->name.data(),
                        (long long)s.n_in, (long long)s.n_out, (long long)n_tokens, vf, f, gm);
            std::fflush(stdout);
        }
    }
}

TEST_CASE("few-row matmul speed vs ggml") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    std::mt19937 rng(1);
    constexpr QuantType kFewTypes[] = {
        QuantType::IQ4_NL,  QuantType::Q4_0,    QuantType::Q4_1,   QuantType::Q5_0,  QuantType::Q5_1,  QuantType::Q2_K,
        QuantType::IQ3_XXS, QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S, QuantType::IQ1_S, QuantType::IQ1_M,
    };
    constexpr int64_t kFewTokens[] = {4, 8, 12, 16, 24};
    std::printf("%-10s %-7s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");

    for (const QuantType type : kFewTypes) {
        if (!type_enabled(type))
            continue;
        {
            constexpr int64_t n_in = 2048, n_out = 2048;
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), n_out, n_in, 1);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), stream);
            const kernels::WeightView w{wd.data(), type, n_in, n_out, q.size() / size_t(n_out)};
            for (const int64_t n_tokens : kFewTokens) {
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
        {
            constexpr int64_t n_in = 2048, n_out = 512;
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), kExperts * n_out, n_in, 3);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), stream);
            const uint64_t row_bytes = q.size() / size_t(kExperts * n_out);
            const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, row_bytes * uint64_t(n_out),
                                         kExperts};
            for (const int64_t n_tokens : kFewTokens) {
                const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 4);
                const std::vector<int32_t> ids = test::random_ids(n_tokens, kExperts, kRoutes, rng);
                const oracle::Input in[] = {{ggml_of(type), {n_in, n_out, kExperts, 1}, q.data()},
                                            {GGML_TYPE_F32, {n_in, 1, n_tokens, 1}, x.data()},
                                            {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()}};
                const double g = oracle::time_op(
                    in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); }, kOps, kReps);
                test::MatmulBuffers b = test::matmul_buffers(
                    x.size(), size_t(n_tokens * kRoutes * n_out), ids.size(),
                    kernels::matmul_ids_workspace_bytes(type, n_in, kExperts, kExperts, n_tokens, kRoutes));
                gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
                gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
                const double o = time_ours(stream, [&] {
                    kernels::matmul_ids(bank, kExperts, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens,
                                        kRoutes, as<float>(b.y.data()), {b.ws.data(), b.ws.bytes()}, stream.get());
                });
                report("matmul_ids", type, n_in, n_out, n_tokens, g, o);
            }
        }
    }
}

TEST_CASE("mxfp4 matmul speed vs ggml") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    std::mt19937 rng(1);
    std::printf("%-10s %-5s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");
    for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 4096}, {4096, 2048}})
        bench_dense(stream, QuantType::MXFP4, n_in, n_out, {1, 2, 4, 8, 16, 24, 32, 64, 128, 512, 2048});
    for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 512}, {512, 2048}})
        bench_routed(stream, rng, QuantType::MXFP4, n_in, n_out, {1, 2, 4, 8, 16, 24, 32, 64, 128, 512, 2048});
}

TEST_CASE("nvfp4 matmul speed vs ggml") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    std::mt19937 rng(1);
    std::printf("%-10s %-5s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");
    for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 4096}, {4096, 2048}})
        bench_dense(stream, QuantType::NVFP4, n_in, n_out, {1, 2, 4, 8, 16, 24, 32, 64, 128, 512, 2048});
    for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{2048, 512}, {512, 2048}})
        bench_routed(stream, rng, QuantType::NVFP4, n_in, n_out, {1, 2, 4, 8, 16, 24, 32, 64, 128, 512, 2048});
}

TEST_CASE("quant matmul crossover") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr QuantType kCrossoverTypes[] = {
        QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K, QuantType::Q8_0, QuantType::IQ4_XS,
    };
    std::printf("%-10s %-5s %11s %5s %10s %10s %7s\n", "op", "type", "shape", "tok", "ggml us", "ours us", "ratio");
    for (const QuantType type : kCrossoverTypes) {
        if (!type_enabled(type))
            continue;
        bench_dense(stream, type, 2048, 4096, {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32});
    }
}
