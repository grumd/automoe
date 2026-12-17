// Times kernels::attend against ggml_flash_attn_ext at the same shapes. A doctest executable that is not registered
// with ctest; run it under flock /tmp/automoe-gpu.lock. Both sides run a CUDA graph of kOps identical ops; a sample is
// the wall-clock time of one graph launch until synchronized, divided by kOps; the median of kReps samples is shown.
// ggml reads a contiguous f16 cache (llama.cpp's layout, KV padded to 256) with an f16 causal mask; ours reads the
// same values from a shuffled page pool. A sliding-window case gives ggml llama.cpp's SWA cache: window + n_tokens
// cells.

#include "../kernels/attention_test_util.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "kernels/kernels.h"

#include <chrono>
#include <cstdio>
#include <doctest.h>
#include <ggml.h>

using namespace am;
using am::test::as;
using am::test::must;

namespace {

constexpr int kReps = 30;

template <class Enqueue>
double time_ours(const gpu::Stream& stream, int n_ops, Enqueue enqueue) {
    gpu::Graph::begin_capture(stream);
    for (int k = 0; k < n_ops; ++k)
        enqueue();
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    uint64_t seq = 1;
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
    return seconds[kReps / 2] / n_ops;
}

struct Shape {
    int D, n_kv_heads, gqa;
};

// One case: n_tokens step tokens at cells [ctx - n_tokens, ctx), optional window.
void bench(const Shape& sh, int ctx, int n_tokens, int window, const gpu::Stream& stream) {
    const int n_q = sh.n_kv_heads * sh.gqa;
    const int D = sh.D;
    const size_t row = size_t(n_q) * size_t(D);
    const size_t per_cell = size_t(sh.n_kv_heads) * size_t(D);
    const float scale = 1.0f / std::sqrt(float(D));
    const int n_ops = std::clamp(int(4e8 / (double(std::min(ctx, window > 0 ? window + n_tokens : ctx)) * n_tokens *
                                             double(n_q) * D + 1e6)),
                                 2, 40);

    // ggml's cache: the last ggml_ctx cells (all of them, or llama.cpp's SWA cache).
    const int ggml_ctx = window > 0 ? std::min(ctx, window + n_tokens) : ctx;
    const int ggml_first = ctx - ggml_ctx;
    const int ctx_pad = (ggml_ctx + 255) / 256 * 256;
    std::vector<ggml_fp16_t> k16(size_t(ctx_pad) * per_cell, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> v16(k16.size(), ggml_fp32_to_fp16(0.0f));

    test::PagedCache cache = test::make_cache(D, sh.n_kv_heads, {ctx}, 3, stream);
    {
        const int chunk = 4096;
        std::mt19937_64 rng(static_cast<uint64_t>(ctx));
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int c0 = 0; c0 < ctx; c0 += chunk) {
            const int n = std::min(chunk, ctx - c0);
            test::HostKv kv;
            kv.k.resize(size_t(n) * per_cell);
            kv.v.resize(kv.k.size());
            for (size_t i = 0; i < kv.k.size(); ++i) {
                kv.k[i] = dist(rng);
                kv.v[i] = dist(rng);
            }
            for (int c = std::max(c0, ggml_first); c < c0 + n; ++c) {
                for (size_t i = 0; i < per_cell; ++i) {
                    k16[size_t(c - ggml_first) * per_cell + i] = ggml_fp32_to_fp16(kv.k[size_t(c - c0) * per_cell + i]);
                    v16[size_t(c - ggml_first) * per_cell + i] = ggml_fp32_to_fp16(kv.v[size_t(c - c0) * per_cell + i]);
                }
            }
            // fill_cache writes cells [0, n) of the given values: shift through a cache view of the same pages.
            gpu::DeviceBuffer kd = must(gpu::DeviceBuffer::create(0, kv.k.size() * sizeof(float)));
            gpu::DeviceBuffer vd = must(gpu::DeviceBuffer::create(0, kv.v.size() * sizeof(float)));
            gpu::DeviceBuffer cd = must(gpu::DeviceBuffer::create(0, size_t(n) * sizeof(int32_t)));
            std::vector<int32_t> cells(static_cast<size_t>(n));
            std::iota(cells.begin(), cells.end(), c0);
            gpu::copy_async(kd.data(), kv.k.data(), kv.k.size() * sizeof(float), stream);
            gpu::copy_async(vd.data(), kv.v.data(), kv.v.size() * sizeof(float), stream);
            gpu::copy_async(cd.data(), cells.data(), cells.size() * sizeof(int32_t), stream);
            kernels::kv_write(as<float>(kd.data()), as<float>(vd.data()), as<int32_t>(cd.data()), nullptr, cache.view, n,
                              stream.get());
            stream.sync();
        }
    }

    const std::vector<float> q = test::random_floats(size_t(n_tokens) * row, 9);
    std::vector<int32_t> cells(static_cast<size_t>(n_tokens));
    std::iota(cells.begin(), cells.end(), ctx - n_tokens);
    gpu::DeviceBuffer qd = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    gpu::DeviceBuffer od = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    gpu::DeviceBuffer cd = must(gpu::DeviceBuffer::create(0, cells.size() * sizeof(int32_t)));
    gpu::copy_async(qd.data(), q.data(), q.size() * sizeof(float), stream);
    gpu::copy_async(cd.data(), cells.data(), cells.size() * sizeof(int32_t), stream);
    const size_t ws_bytes = kernels::attend_workspace_bytes(n_tokens, n_q, cache.view, ctx, window);
    gpu::DeviceBuffer ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    stream.sync();
    const double ours = time_ours(stream, n_ops, [&] {
        kernels::attend(as<float>(qd.data()), int64_t(row), cache.view, as<int32_t>(cd.data()), nullptr,
                        as<float>(od.data()), n_tokens, n_q, ctx, window, scale, {ws.data(), ws_bytes}, stream.get());
    });

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> mask(size_t(ctx_pad) * size_t(n_tokens), ninf);
    for (int t = 0; t < n_tokens; ++t) {
        const int cell = ctx - n_tokens + t;
        const int lo = window > 0 ? std::max(0, cell - window + 1) : 0;
        for (int c = std::max(lo, ggml_first); c <= cell; ++c)
            mask[size_t(t) * size_t(ctx_pad) + size_t(c - ggml_first)] = zero;
    }
    const oracle::Input in[] = {
        {GGML_TYPE_F32, {D, n_q, n_tokens, 1}, q.data()},
        {GGML_TYPE_F16, {D, sh.n_kv_heads, ctx_pad, 1}, k16.data()},
        {GGML_TYPE_F16, {D, sh.n_kv_heads, ctx_pad, 1}, v16.data()},
        {GGML_TYPE_F16, {ctx_pad, n_tokens, 1, 1}, mask.data()},
    };
    const double g = oracle::time_op(
        in,
        [scale](ggml_context* c, std::span<ggml_tensor* const> t) {
            return ggml_flash_attn_ext(c, ggml_permute(c, t[0], 0, 2, 1, 3), ggml_permute(c, t[1], 0, 2, 1, 3),
                                       ggml_permute(c, t[2], 0, 2, 1, 3), t[3], scale, 0.0f, 0.0f);
        },
        n_ops, kReps);
    std::printf("D=%-3d kvh=%d gqa=%d  ctx=%-6d tok=%-4d win=%-4d %10.1f %10.1f %7.3f\n", D, sh.n_kv_heads, sh.gqa,
                ctx, n_tokens, window, g * 1e6, ours * 1e6, g / ours);
    std::fflush(stdout);
}

} // namespace

TEST_CASE("attend speed vs ggml_flash_attn_ext") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::attention_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    std::printf("%-26s %-6s %-8s %-8s %10s %10s %7s (ggml/ours: > 1 is faster)\n", "shape", "ctx", "tok", "win",
                "ggml us", "ours us", "speedup");
    for (const Shape sh : {Shape{256, 8, 2}, Shape{512, 2, 8}}) {
        for (const int ctx : {1024, 8192, 32768, 131072})
            bench(sh, ctx, 1, 0, stream);
        for (const int ctx : {1024, 8192, 32768, 131072})
            bench(sh, ctx, 4, 0, stream);
        for (const int n : {512, 2048, 4096})
            for (const int depth : {0, 8192, 32768})
                bench(sh, depth + n, n, 0, stream);
    }
    // Sliding layers (Gemma-like D 256, window 1024).
    for (const int ctx : {8192, 32768})
        bench({256, 8, 2}, ctx, 1, 1024, stream);
    for (const int n : {512, 2048})
        bench({256, 8, 2}, 32768 + n, n, 1024, stream);
}
