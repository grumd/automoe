// The matmuls' contract apart from numerics (those are checked against ggml in matmul_oracle_test.cpp).

#include "gpu/device.h"
#include "matmul_test_util.h"

#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>

using namespace am;
using am::test::as;
using am::test::must;

namespace {

// Q8_0 blocks with random quants and a small scale, built by hand so that this test needs no ggml.
std::vector<uint8_t> random_q8_0(int64_t n_rows, int64_t n_per_row, uint64_t seed) {
    constexpr size_t kBlockBytes = 34;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> q(-127, 127);
    const size_t n_blocks = size_t(n_rows * n_per_row / 32);
    std::vector<uint8_t> data(n_blocks * kBlockBytes);
    const __half d = __float2half(0.01f);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* block = data.data() + b * kBlockBytes;
        std::memcpy(block, &d, sizeof(d));
        for (size_t i = 0; i < 32; ++i)
            block[2 + i] = uint8_t(int8_t(q(rng)));
    }
    return data;
}

} // namespace

TEST_CASE("matmul and matmul_ids give the same result when captured in a graph") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_out = 384, n_matrices = 16;
    constexpr int n_routes = 4;
    std::mt19937 rng(3);

    // 1 and 4 tokens take mmvq, 64 takes MMQ; 16 tokens with n_in = 2048 take the few-row MMQ (dense and routed) on
    // Ampere to Blackwell.
    struct Case {
        int64_t n_in, n_tokens;
    };
    for (const Case c : {Case{1024, 1}, Case{1024, 4}, Case{1024, 64}, Case{2048, 16}}) {
        const int64_t n_in = c.n_in, n_tokens = c.n_tokens;
        INFO("n_in ", n_in, ", tokens ", n_tokens);
        const std::vector<uint8_t> q = random_q8_0(n_matrices * n_out, n_in, uint64_t(n_in));
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), stream);
        const uint64_t row_bytes = q.size() / size_t(n_matrices * n_out);
        const kernels::WeightView w{wd.data(), QuantType::Q8_0, n_in, n_out, row_bytes};
        const kernels::BankView bank{wd.data(), QuantType::Q8_0, n_in, n_out, row_bytes, row_bytes * n_out, n_matrices};

        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), uint64_t(n_tokens));
        std::vector<int32_t> ids = test::random_ids(n_tokens, n_matrices, n_routes, rng);
        ids[1] = -1;
        const std::vector<float> eager = test::run_matmul(w, x, n_tokens, stream);
        const std::vector<float> eager_ids = test::run_matmul_ids(bank, x, ids, n_tokens, n_routes, stream);

        const size_t y_floats = size_t(n_tokens * n_out), y_ids_floats = y_floats * n_routes;
        const size_t ws_bytes =
            std::max(kernels::matmul_workspace_bytes(QuantType::Q8_0, n_in, n_tokens),
                     kernels::matmul_ids_workspace_bytes(QuantType::Q8_0, n_in, n_matrices, n_tokens, n_routes));
        test::MatmulBuffers b = test::matmul_buffers(x.size(), y_floats + y_ids_floats, ids.size(), ws_bytes);
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::memset_async(b.y.data(), 0, (y_floats + y_ids_floats) * sizeof(float), stream);
        float* y = as<float>(b.y.data());
        const kernels::Workspace ws{b.ws.data(), b.ws.bytes()};

        gpu::Graph::begin_capture(stream);
        kernels::matmul(w, as<float>(b.x.data()), y, n_tokens, ws, stream.get());
        kernels::matmul_ids(bank, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens, n_routes, y + y_floats,
                            ws, stream.get());
        gpu::Graph graph = must(gpu::Graph::end_capture(stream));
        graph.launch(stream, 1);

        std::vector<float> got(y_floats + y_ids_floats);
        gpu::copy_async(got.data(), y, got.size() * sizeof(float), stream);
        stream.sync();
        CHECK(std::equal(eager.begin(), eager.end(), got.begin()));
        CHECK(std::equal(eager_ids.begin(), eager_ids.end(), got.begin() + std::ptrdiff_t(y_floats)));
    }
}

TEST_CASE("workspace sizes cover every smaller token count") {
    gpu::set_device(0);
    for (const QuantType type : {QuantType::Q8_0, QuantType::Q4_K}) {
        size_t prev = 0, prev_ids = 0;
        for (int64_t n_tokens = 1; n_tokens <= 600; ++n_tokens) {
            const size_t ws = kernels::matmul_workspace_bytes(type, 2048, n_tokens);
            const size_t ws_ids = kernels::matmul_ids_workspace_bytes(type, 2048, 256, n_tokens, 8);
            CHECK(ws >= prev);
            CHECK(ws_ids >= prev_ids);
            prev = ws;
            prev_ids = ws_ids;
        }
    }
}
