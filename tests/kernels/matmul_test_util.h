#pragma once

// Shared by the matmul tests and the matmul benchmark: random inputs and one-call wrappers around the kernels.

#include "../gpu/gpu_test.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace am::test {

inline constexpr float kSentinel = 12345.0f;

inline std::vector<float> random_floats(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v)
        x = dist(rng);
    return v;
}

// n_routes distinct matrices per token, like a router's top-k.
inline std::vector<int32_t> random_ids(int64_t n_tokens, int64_t n_matrices, int n_routes, std::mt19937& rng) {
    std::vector<int32_t> all(static_cast<size_t>(n_matrices));
    std::iota(all.begin(), all.end(), 0);
    std::vector<int32_t> ids;
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::shuffle(all.begin(), all.end(), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + n_routes);
    }
    return ids;
}

// Device copies of a matmul's inputs, output and workspace.
struct MatmulBuffers {
    gpu::DeviceBuffer x, y, ids, ws;
};

inline MatmulBuffers matmul_buffers(size_t x_floats, size_t y_floats, size_t n_ids, size_t ws_bytes) {
    return {must(gpu::DeviceBuffer::create(0, x_floats * sizeof(float))),
            must(gpu::DeviceBuffer::create(0, y_floats * sizeof(float))),
            must(gpu::DeviceBuffer::create(0, std::max<size_t>(n_ids, 1) * sizeof(int32_t))),
            must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 1)))};
}

inline std::vector<float> run_matmul(const kernels::WeightView& w, const std::vector<float>& x, int64_t n_tokens,
                                     const gpu::Stream& stream) {
    const size_t ws = kernels::matmul_workspace_bytes(w.type, w.n_in, n_tokens);
    MatmulBuffers b = matmul_buffers(x.size(), size_t(n_tokens * w.n_out), 0, ws);
    gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
    kernels::matmul(w, as<float>(b.x.data()), as<float>(b.y.data()), n_tokens, {b.ws.data(), b.ws.bytes()},
                    stream.get());
    std::vector<float> y(size_t(n_tokens * w.n_out));
    gpu::copy_async(y.data(), b.y.data(), y.size() * sizeof(float), stream);
    stream.sync();
    return y;
}

// y starts out as `fill` everywhere.
inline std::vector<float> run_matmul_ids(const kernels::BankView& bank, const std::vector<float>& x,
                                         const std::vector<int32_t>& ids, int64_t n_tokens, int n_routes,
                                         const gpu::Stream& stream, float fill = 0.0f) {
    const size_t ws =
        kernels::matmul_ids_workspace_bytes(bank.type, bank.n_in, bank.n_matrices, bank.n_matrices, n_tokens, n_routes);
    std::vector<float> y(size_t(n_tokens * n_routes * bank.n_out), fill);
    MatmulBuffers b = matmul_buffers(x.size(), y.size(), ids.size(), ws);
    gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    gpu::copy_async(b.y.data(), y.data(), y.size() * sizeof(float), stream);
    kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens, n_routes,
                        as<float>(b.y.data()), {b.ws.data(), b.ws.bytes()}, stream.get());
    gpu::copy_async(y.data(), b.y.data(), y.size() * sizeof(float), stream);
    stream.sync();
    return y;
}

} // namespace am::test
