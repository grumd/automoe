// The matmuls' contract apart from numerics (those are checked against ggml in matmul_oracle_test.cpp).

#include "../support/bf16.h"
#include "gpu/device.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <memory>
#include <tuple>
#include <utility>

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
        const size_t ws_bytes = std::max(
            kernels::matmul_workspace_bytes(QuantType::Q8_0, n_in, n_tokens),
            kernels::matmul_ids_workspace_bytes(QuantType::Q8_0, n_in, n_matrices, n_matrices, n_tokens, n_routes));
        test::MatmulBuffers b = test::matmul_buffers(x.size(), y_floats + y_ids_floats, ids.size(), ws_bytes);
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::memset_async(b.y.data(), 0, (y_floats + y_ids_floats) * sizeof(float), stream);
        float* y = as<float>(b.y.data());
        const kernels::Workspace ws{b.ws.data(), b.ws.bytes()};

        gpu::Graph::begin_capture(stream);
        kernels::matmul(w, as<float>(b.x.data()), y, n_tokens, ws, stream.get());
        kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens, n_routes,
                            y + y_floats, ws, stream.get());
        gpu::Graph graph = must(gpu::Graph::end_capture(stream));
        graph.launch(stream, 1);

        std::vector<float> got(y_floats + y_ids_floats);
        gpu::copy_async(got.data(), y, got.size() * sizeof(float), stream);
        stream.sync();
        CHECK(std::equal(eager.begin(), eager.end(), got.begin()));
        CHECK(std::equal(eager_ids.begin(), eager_ids.end(), got.begin() + std::ptrdiff_t(y_floats)));
    }
}

namespace {

// Random blocks of `type` whose fp16 scales are a small finite value, so every product is finite.
std::vector<uint8_t> random_blocks(QuantType type, size_t n_values, uint64_t seed) {
    struct Layout {
        size_t values, bytes;
        std::vector<size_t> scales; // byte offsets of the fp16 scales in a block
    };
    const Layout l = type == QuantType::Q8_0      ? Layout{32, 34, {0}}
                     : type == QuantType::Q2_K    ? Layout{256, 84, {80, 82}}
                     : type == QuantType::Q3_K    ? Layout{256, 110, {108}}
                     : type == QuantType::Q4_K    ? Layout{256, 144, {0, 2}}
                     : type == QuantType::Q5_K    ? Layout{256, 176, {0, 2}}
                     : type == QuantType::Q4_0    ? Layout{32, 18, {0}}
                     : type == QuantType::Q4_1    ? Layout{32, 20, {0, 2}}
                     : type == QuantType::Q5_0    ? Layout{32, 22, {0}}
                     : type == QuantType::Q5_1    ? Layout{32, 24, {0, 2}}
                     : type == QuantType::IQ4_NL  ? Layout{32, 18, {0}}
                     : type == QuantType::IQ4_XS  ? Layout{256, 136, {0}}
                     : type == QuantType::IQ3_XXS ? Layout{256, 98, {0}}
                     : type == QuantType::IQ3_S   ? Layout{256, 110, {0}}
                     : type == QuantType::IQ2_XXS ? Layout{256, 66, {0}}
                     : type == QuantType::IQ2_XS  ? Layout{256, 74, {0}}
                     : type == QuantType::IQ2_S   ? Layout{256, 82, {0}}
                     : type == QuantType::IQ1_S   ? Layout{256, 50, {0}}
                     : type == QuantType::IQ1_M   ? Layout{256, 56, {}}
                     : type == QuantType::MXFP4   ? Layout{32, 17, {}}
                     : type == QuantType::NVFP4   ? Layout{64, 36, {}}
                     : type == QuantType::Q1_0    ? Layout{128, 18, {0}}
                     : type == QuantType::Q2_0    ? Layout{64, 18, {0}}
                                                  : Layout{256, 210, {208}};
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> data(n_values / l.values * l.bytes);
    for (uint8_t& b : data)
        b = uint8_t(rng());
    const __half d = __float2half(0.001f);
    for (size_t at = 0; at < data.size(); at += l.bytes) {
        for (size_t s : l.scales)
            std::memcpy(data.data() + at + s, &d, sizeof(d));
        if (type == QuantType::MXFP4)
            data[at] = 0x7c; // E8M0 2^-3, small finite E2M1 values
        if (type == QuantType::NVFP4) {
            for (int s = 0; s < 4; ++s)
                data[at + s] = 0x20; // UE4M3 2^-3, small finite E2M1 values
        }
    }
    if (type == QuantType::IQ1_M) {
        // No separate d: its four nibbles are the top nibbles of the four scale words (bytes 1, 3, 5 and 7 of the
        // 8-byte scales array). 0x1000 is 2^-11; the low bits stay random scales.
        for (size_t at = 0; at < data.size(); at += l.bytes) {
            uint8_t* sc = data.data() + at + l.bytes - 8;
            sc[1] = 0x10;
            sc[3] &= 0x0F;
            sc[5] &= 0x0F;
            sc[7] &= 0x0F;
        }
    }
    return data;
}

} // namespace

TEST_CASE("MXFP4 dense and routed matmuls are graph-capturable and honor scattered bank offsets") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_in = 768, n_out = 128, n_matrices = 16;
    constexpr int n_routes = 4;
    const std::vector<uint8_t> q = random_blocks(QuantType::MXFP4, size_t(n_matrices * n_out * n_in), 11);
    const uint64_t row_bytes = q.size() / size_t(n_matrices * n_out);
    const uint64_t matrix_bytes = row_bytes * uint64_t(n_out);
    gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
    gpu::copy_async(wd.data(), q.data(), q.size(), stream);
    const kernels::WeightView w{wd.data(), QuantType::MXFP4, n_in, n_out, row_bytes};
    const kernels::BankView bank{wd.data(), QuantType::MXFP4, n_in, n_out, row_bytes, matrix_bytes, n_matrices};

    // Scattered slot layout with reverse order byte offsets and unaligned per-slot strides.
    const size_t stride = (matrix_bytes + 77 + 255) / 256 * 256;
    gpu::DeviceBuffer slots = must(gpu::DeviceBuffer::create(0, size_t(n_matrices) * stride));
    gpu::memset_async(slots.data(), 0, slots.bytes(), stream);
    std::vector<int64_t> offsets(static_cast<size_t>(n_matrices), 0);
    for (int64_t m = 0; m < n_matrices; ++m) {
        offsets[size_t(m)] = int64_t(size_t(n_matrices - 1 - m) * stride);
        gpu::copy_async(static_cast<char*>(slots.data()) + offsets[size_t(m)], q.data() + size_t(m) * matrix_bytes,
                        matrix_bytes, stream);
    }
    gpu::DeviceBuffer offs = must(gpu::DeviceBuffer::create(0, offsets.size() * sizeof(int64_t)));
    gpu::copy_async(offs.data(), offsets.data(), offsets.size() * sizeof(int64_t), stream);
    kernels::BankView scattered = bank;
    scattered.data = slots.data();
    scattered.offsets = as<int64_t>(offs.data());

    std::mt19937 rng(3);
    for (const int64_t n_tokens : {int64_t(1), int64_t(4), int64_t(160)}) {
        CAPTURE(n_tokens);
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), uint64_t(n_tokens));
        const std::vector<int32_t> ids = test::random_ids(n_tokens, n_matrices, n_routes, rng);
        const auto eager = test::run_matmul(w, x, n_tokens, stream);
        const auto eager_ids = test::run_matmul_ids(bank, x, ids, n_tokens, n_routes, stream);
        const auto scattered_ids = test::run_matmul_ids(scattered, x, ids, n_tokens, n_routes, stream);
        CHECK(scattered_ids == eager_ids);

        const size_t y_floats = size_t(n_tokens * n_out), y_ids_floats = y_floats * n_routes;
        const size_t ws_bytes = std::max(
            kernels::matmul_workspace_bytes(QuantType::MXFP4, n_in, n_tokens),
            kernels::matmul_ids_workspace_bytes(QuantType::MXFP4, n_in, n_matrices, n_matrices, n_tokens, n_routes));
        test::MatmulBuffers b = test::matmul_buffers(x.size(), y_floats + y_ids_floats, ids.size(), ws_bytes);
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::memset_async(b.y.data(), 0, (y_floats + y_ids_floats) * sizeof(float), stream);
        float* y = as<float>(b.y.data());
        const kernels::Workspace ws{b.ws.data(), b.ws.bytes()};

        gpu::Graph::begin_capture(stream);
        kernels::matmul(w, as<float>(b.x.data()), y, n_tokens, ws, stream.get());
        kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens, n_routes,
                            y + y_floats, ws, stream.get());
        gpu::Graph graph = must(gpu::Graph::end_capture(stream));
        graph.launch(stream, 1);

        std::vector<float> got(y_floats + y_ids_floats);
        gpu::copy_async(got.data(), y, got.size() * sizeof(float), stream);
        stream.sync();
        CHECK(std::equal(eager.begin(), eager.end(), got.begin()));
        CHECK(std::equal(eager_ids.begin(), eager_ids.end(), got.begin() + std::ptrdiff_t(y_floats)));
    }
}

TEST_CASE("MXFP4 matmul_ids handles duplicates, skipped ids, offsets, and graph capture") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));

    // Monotonic workspace size across the path boundaries, even for a 1-matrix bank.
    for (const int64_t n_matrices : {int64_t(1), int64_t(16)}) {
        size_t prev_ws = 0;
        for (int64_t nr = 1; nr <= 160; ++nr) {
            const size_t ws =
                kernels::matmul_ids_workspace_bytes(QuantType::MXFP4, 1024, n_matrices, n_matrices, nr, 1);
            CHECK(ws >= prev_ws);
            prev_ws = ws;
        }
    }

    auto rel_rms = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] == test::kSentinel && b[i] == test::kSentinel)
                continue;
            const double d = double(a[i]) - double(b[i]);
            num += d * d;
            den += double(b[i]) * double(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };

    auto run_case = [&](const kernels::BankView& bank, const std::vector<float>& x, const std::vector<int32_t>& ids,
                        int64_t n_tokens, int n_routes, bool per_route, bool capture) {
        const size_t ws_bytes = kernels::matmul_ids_workspace_bytes(QuantType::MXFP4, bank.n_in, bank.n_matrices,
                                                                    bank.n_matrices, n_tokens, n_routes, per_route);
        std::vector<float> y(size_t(n_tokens * n_routes * bank.n_out), test::kSentinel);
        test::MatmulBuffers b = test::matmul_buffers(x.size(), y.size(), ids.size(), ws_bytes);
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::copy_async(b.y.data(), y.data(), y.size() * sizeof(float), stream);
        const kernels::Workspace ws{b.ws.data(), b.ws.bytes()};
        if (capture) {
            gpu::Graph::begin_capture(stream);
            kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens,
                                n_routes, as<float>(b.y.data()), ws, stream.get(), per_route);
            gpu::Graph graph = must(gpu::Graph::end_capture(stream));
            graph.launch(stream, 1);
        } else {
            kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens,
                                n_routes, as<float>(b.y.data()), ws, stream.get(), per_route);
        }
        gpu::copy_async(y.data(), b.y.data(), y.size() * sizeof(float), stream);
        stream.sync();
        return y;
    };

    // Cover aligned nb%4==0 (n_in=1024, n_out=135 tail rows) and unaligned odd row_bytes (n_in=800, 25 blocks).
    struct ShapeCfg {
        int64_t n_in;
        int64_t n_out;
        bool unaligned_offsets;
    };
    constexpr int64_t n_matrices = 16;
    for (const ShapeCfg cfg : {ShapeCfg{1024, 135, false}, ShapeCfg{800, 128, true}}) {
        INFO("n_in=", cfg.n_in, " n_out=", cfg.n_out, " unaligned_offsets=", cfg.unaligned_offsets);
        const std::vector<uint8_t> q = random_blocks(QuantType::MXFP4, size_t(n_matrices * cfg.n_out * cfg.n_in),
                                                     uint64_t(cfg.n_in * 7 + (cfg.unaligned_offsets ? 3 : 1)));
        const uint64_t row_bytes = q.size() / size_t(n_matrices * cfg.n_out);
        const uint64_t matrix_bytes = row_bytes * uint64_t(cfg.n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), stream);
        const kernels::BankView bank{wd.data(), QuantType::MXFP4, cfg.n_in,  cfg.n_out,
                                     row_bytes, matrix_bytes,     n_matrices};

        const size_t extra = cfg.unaligned_offsets ? 19 : 77;
        const size_t stride = (matrix_bytes + extra + 255) / 256 * 256;
        gpu::DeviceBuffer slots = must(gpu::DeviceBuffer::create(0, size_t(n_matrices) * stride + 32));
        gpu::memset_async(slots.data(), 0, slots.bytes(), stream);
        std::vector<int64_t> offsets(static_cast<size_t>(n_matrices), 0);
        for (int64_t m = 0; m < n_matrices; ++m) {
            const int64_t bump = cfg.unaligned_offsets ? (m % 4) : 0;
            offsets[size_t(m)] = int64_t(size_t(n_matrices - 1 - m) * stride) + bump;
            gpu::copy_async(static_cast<char*>(slots.data()) + offsets[size_t(m)], q.data() + size_t(m) * matrix_bytes,
                            matrix_bytes, stream);
        }
        gpu::DeviceBuffer offs = must(gpu::DeviceBuffer::create(0, offsets.size() * sizeof(int64_t)));
        gpu::copy_async(offs.data(), offsets.data(), offs.bytes(), stream);
        kernels::BankView scattered = bank;
        scattered.data = slots.data();
        scattered.offsets = as<int64_t>(offs.data());

        // Check n_rows across the mmvq, few-row and MMQ paths, with 2x/3x/6x duplicates and -1.
        const auto check_rows = [&](int64_t n_tokens, int n_routes, bool per_route, bool all_skip) {
            const int64_t n_rows = n_tokens * n_routes;
            INFO("n_tokens=", n_tokens, " n_routes=", n_routes, " per_route=", per_route, " all_skip=", all_skip);
            const int64_t x_rows = per_route ? n_rows : n_tokens;
            const std::vector<float> x =
                test::random_floats(size_t(x_rows * cfg.n_in), uint64_t(n_rows * 17 + n_routes));
            std::vector<int32_t> ids(size_t(n_rows), -1);
            if (!all_skip) {
                for (int64_t r = 0; r < n_rows; ++r) {
                    if (r % 9 == 0)
                        ids[size_t(r)] = -1; // skipped route
                    else if (r % 3 == 0 && r < 18)
                        ids[size_t(r)] = 2; // 6x duplicate on n_rows >= 18
                    else if (r % 4 == 1)
                        ids[size_t(r)] = 5; // heavy repeats (splits into multiple groups of 4)
                    else if (r % 2 == 0)
                        ids[size_t(r)] = int32_t(r % 3 == 1 ? 1 : (r % 7));
                    else
                        ids[size_t(r)] = int32_t(r % n_matrices);
                }
            }

            // Build reference from one-route (1, 1) calls so each route uses its exact own x row.
            std::vector<float> ref(size_t(n_rows * cfg.n_out), test::kSentinel);
            for (int64_t r = 0; r < n_rows; ++r) {
                if (ids[size_t(r)] < 0)
                    continue;
                const int64_t xr = per_route ? r : (r / n_routes);
                const std::vector<float> x1(x.begin() + std::ptrdiff_t(xr * cfg.n_in),
                                            x.begin() + std::ptrdiff_t((xr + 1) * cfg.n_in));
                const std::vector<int32_t> id1 = {ids[size_t(r)]};
                const std::vector<float> y1 = run_case(bank, x1, id1, 1, 1, false, false);
                std::copy(y1.begin(), y1.end(), ref.begin() + std::ptrdiff_t(r * cfg.n_out));
            }

            const std::vector<float> got_eager = run_case(bank, x, ids, n_tokens, n_routes, per_route, false);
            const std::vector<float> got_scat = run_case(scattered, x, ids, n_tokens, n_routes, per_route, false);
            const std::vector<float> got_graph = run_case(scattered, x, ids, n_tokens, n_routes, per_route, true);
            // Scattered banks skip the few-row MMQ, so the contiguous call may take another path.
            CHECK(rel_rms(got_scat, got_eager) < 5e-4);
            CHECK(got_graph == got_scat);
            for (int64_t r = 0; r < n_rows; ++r) {
                if (ids[size_t(r)] < 0) {
                    for (int64_t o = 0; o < cfg.n_out; ++o)
                        CHECK(got_eager[size_t(r * cfg.n_out + o)] == test::kSentinel);
                }
            }
            // Every path multiplies the same q8_1 activations; only the summation differs.
            CHECK(rel_rms(got_eager, ref) < 5e-4);
        };

        for (const int64_t nr :
             {int64_t(1), int64_t(10), int64_t(20), int64_t(30), int64_t(64), int64_t(128), int64_t(160)})
            check_rows(nr, 1, false, false);
        for (const int64_t nt : {int64_t(1), int64_t(2), int64_t(3)}) {
            check_rows(nt, 10, false, false);
            check_rows(nt, 10, true, false);
        }
        check_rows(2, 10, false, true); // all -1 skipped
        check_rows(30, 1, false, true); // all -1 skipped
    }
}

// One producer's q8_1, shared by three consumers that all take the same path: the first quantizes the buffer, the
// rest must reuse exactly those bytes and produce exactly the per-consumer output. Checked on every dense path
// (mmvq, the few-row MMQ, MMQ at two tile widths), plus the fallback when a consumer's path needs another layout,
// and the routed mmvq path sharing a dense consumer's buffer. The buffer is sized once (q8_1_bytes) and lives in
// fixed device memory, like the step buffers the model hands it.
TEST_CASE("a shared q8_1 buffer is bit-identical to the per-consumer quantize") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 2048;
    const auto read = [&](const void* src, size_t bytes) {
        std::vector<uint8_t> out(bytes);
        gpu::copy_async(out.data(), src, bytes, stream);
        stream.sync();
        return out;
    };
    const auto read_f32 = [&](const void* src, size_t n) {
        std::vector<float> out(n);
        gpu::copy_async(out.data(), src, n * sizeof(float), stream);
        stream.sync();
        return out;
    };
    const auto copy = [&](gpu::DeviceBuffer& dst, const std::vector<uint8_t>& bytes) {
        gpu::copy_async(dst.data(), bytes.data(), bytes.size(), stream);
    };

    for (const QuantType type : {QuantType::Q8_0, QuantType::Q4_K}) {
        // 1 and 2 tokens take mmvq, 16 the few-row MMQ, 64 and 512 MMQ.
        for (const int64_t n_tokens : {int64_t(1), int64_t(2), int64_t(16), int64_t(64), int64_t(512)}) {
            INFO(quant_info(type)->name, ", tokens ", n_tokens);
            const int64_t n_out[] = {512, 256, 64};
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), uint64_t(n_tokens));
            std::vector<gpu::DeviceBuffer> weights;
            std::vector<kernels::WeightView> views;
            for (const int64_t o : n_out) {
                const std::vector<uint8_t> q = random_blocks(type, size_t(o * n_in), uint64_t(o + n_tokens));
                weights.push_back(must(gpu::DeviceBuffer::create(0, q.size())));
                copy(weights.back(), q);
                views.push_back({weights.back().data(), type, n_in, o, q.size() / size_t(o)});
            }
            gpu::DeviceBuffer xd = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
            gpu::copy_async(xd.data(), x.data(), x.size() * sizeof(float), stream);
            gpu::DeviceBuffer ws =
                must(gpu::DeviceBuffer::create(0, kernels::matmul_workspace_bytes(type, n_in, n_tokens)));
            gpu::DeviceBuffer qa = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, n_tokens)));
            gpu::DeviceBuffer qb = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, n_tokens)));
            // The comparison below covers the whole buffer, so zero qa once: its tail past the region a path fills
            // must be checked as zeros, not as whatever cudaMalloc returned (qb is zeroed before each fresh fill).
            gpu::memset_async(qa.data(), 0, qa.bytes(), stream);
            const kernels::Workspace wsv{ws.data(), ws.bytes()};
            const float* x_dev = as<float>(xd.data());

            kernels::Q8_1Activations qx(x_dev, qa.data(), qa.bytes());
            for (int i = 0; i < 3; ++i) {
                const int64_t y_floats = n_tokens * views[size_t(i)].n_out;
                gpu::DeviceBuffer yd = must(gpu::DeviceBuffer::create(0, y_floats * sizeof(float)));
                gpu::memset_async(yd.data(), 0, yd.bytes(), stream);
                kernels::matmul(views[size_t(i)], qx, as<float>(yd.data()), n_tokens, wsv, stream.get());
                // The per-consumer path on the same weight.
                CHECK(read_f32(yd.data(), size_t(y_floats)) == test::run_matmul(views[size_t(i)], x, n_tokens, stream));
                // The buffer the consumer used equals one a fresh single-consumer view would fill.
                kernels::Q8_1Activations fresh(x_dev, qb.data(), qb.bytes());
                gpu::memset_async(qb.data(), 0, qb.bytes(), stream);
                gpu::memset_async(yd.data(), 0, yd.bytes(), stream);
                kernels::matmul(views[size_t(i)], fresh, as<float>(yd.data()), n_tokens, wsv, stream.get());
                CHECK(read(qa.data(), qa.bytes()) == read(qb.data(), qb.bytes()));
            }
        }
    }

    // A consumer on another layout falls back to its own copy: at 4 tokens Q8_0 takes mmvq and Q4_K the few-row MMQ.
    constexpr int64_t n_tokens = 4, n_out = 256;
    const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 21);
    std::vector<gpu::DeviceBuffer> weights;
    std::vector<kernels::WeightView> views;
    for (const QuantType type : {QuantType::Q8_0, QuantType::Q4_K}) {
        const std::vector<uint8_t> q = random_blocks(type, size_t(n_out * n_in), uint64_t(type));
        weights.push_back(must(gpu::DeviceBuffer::create(0, q.size())));
        copy(weights.back(), q);
        views.push_back({weights.back().data(), type, n_in, n_out, q.size() / size_t(n_out)});
    }
    gpu::DeviceBuffer xd = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
    gpu::copy_async(xd.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::DeviceBuffer ws =
        must(gpu::DeviceBuffer::create(0, std::max(kernels::matmul_workspace_bytes(QuantType::Q8_0, n_in, n_tokens),
                                                   kernels::matmul_workspace_bytes(QuantType::Q4_K, n_in, n_tokens))));
    gpu::DeviceBuffer qa = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, n_tokens)));
    gpu::DeviceBuffer yd = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * n_out) * sizeof(float)));
    const kernels::Workspace wsv{ws.data(), ws.bytes()};
    kernels::Q8_1Activations qx(as<float>(xd.data()), qa.data(), qa.bytes());
    for (const kernels::WeightView& w : views) {
        gpu::memset_async(yd.data(), 0, yd.bytes(), stream);
        kernels::matmul(w, qx, as<float>(yd.data()), n_tokens, wsv, stream.get());
        CHECK(read_f32(yd.data(), size_t(n_tokens * n_out)) == test::run_matmul(w, x, n_tokens, stream));
    }

    // The routed mmvq layout is the dense one's: a decode step's shared expert fills the buffer and the routed
    // experts reuse it.
    {
        constexpr int64_t ids_n_out = 256, n_routes = 4, n_matrices = 8, ids_n_tokens = 1;
        std::mt19937 rng(17);
        const std::vector<float> xi = test::random_floats(size_t(ids_n_tokens * n_in), 31);
        const std::vector<uint8_t> q = random_blocks(QuantType::Q8_0, size_t(n_matrices * ids_n_out * n_in), 3);
        const uint64_t row_bytes = q.size() / size_t(n_matrices * ids_n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        copy(wd, q);
        const kernels::WeightView dense{wd.data(), QuantType::Q8_0, n_in, ids_n_out, row_bytes};
        const kernels::BankView bank{wd.data(), QuantType::Q8_0,       n_in,      ids_n_out,
                                     row_bytes, row_bytes * ids_n_out, n_matrices};
        const std::vector<int32_t> ids = test::random_ids(ids_n_tokens, n_matrices, n_routes, rng);
        const std::vector<float> plain = test::run_matmul_ids(bank, xi, ids, ids_n_tokens, n_routes, stream);
        gpu::DeviceBuffer xdi = must(gpu::DeviceBuffer::create(0, xi.size() * sizeof(float)));
        gpu::copy_async(xdi.data(), xi.data(), xi.size() * sizeof(float), stream);
        gpu::DeviceBuffer idsd = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
        gpu::copy_async(idsd.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::DeviceBuffer y = must(gpu::DeviceBuffer::create(0, size_t(ids_n_tokens * n_routes * ids_n_out) * 4));
        gpu::DeviceBuffer wsi =
            must(gpu::DeviceBuffer::create(0, kernels::matmul_ids_workspace_bytes(QuantType::Q8_0, n_in, n_matrices,
                                                                                  n_matrices, ids_n_tokens, n_routes)));
        gpu::DeviceBuffer qai = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, ids_n_tokens)));
        const kernels::Workspace wsiv{wsi.data(), wsi.bytes()};
        kernels::Q8_1Activations qxi(as<float>(xdi.data()), qai.data(), qai.bytes());
        kernels::matmul(dense, qxi, as<float>(y.data()), ids_n_tokens, wsiv, stream.get());
        gpu::memset_async(y.data(), 0, y.bytes(), stream);
        kernels::matmul_ids(bank, n_matrices, qxi, as<int32_t>(idsd.data()), ids_n_tokens, n_routes,
                            as<float>(y.data()), wsiv, stream.get());
        CHECK(read_f32(y.data(), plain.size()) == plain);
    }
}

// A buffer smaller than a consumer's path needs - a decode-sized one handed to a call with more tokens - makes every
// consumer quantize into its workspace: the output is the plain call's, and the buffer is left untouched.
TEST_CASE("a shared q8_1 buffer that is too small falls back to a per-consumer quantize") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 2048, n_tokens = 64, n_out = 256;
    REQUIRE(kernels::q8_1_bytes(n_in, 1) < kernels::q8_1_bytes(n_in, n_tokens));
    const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 41);
    gpu::DeviceBuffer xd = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
    gpu::copy_async(xd.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::DeviceBuffer small = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, 1)));
    gpu::memset_async(small.data(), 0, small.bytes(), stream);
    kernels::Q8_1Activations qx(as<float>(xd.data()), small.data(), small.bytes());
    for (const QuantType type : {QuantType::Q8_0, QuantType::Q6_K}) {
        INFO(quant_info(type)->name);
        const std::vector<uint8_t> q = random_blocks(type, size_t(n_out * n_in), uint64_t(type));
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), stream);
        const kernels::WeightView w{wd.data(), type, n_in, n_out, q.size() / size_t(n_out)};
        gpu::DeviceBuffer ws =
            must(gpu::DeviceBuffer::create(0, kernels::matmul_workspace_bytes(type, n_in, n_tokens)));
        gpu::DeviceBuffer yd = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * n_out) * sizeof(float)));
        gpu::memset_async(yd.data(), 0, yd.bytes(), stream);
        kernels::matmul(w, qx, as<float>(yd.data()), n_tokens, {ws.data(), ws.bytes()}, stream.get());
        std::vector<float> got(size_t(n_tokens * n_out));
        gpu::copy_async(got.data(), yd.data(), got.size() * sizeof(float), stream);
        stream.sync();
        CHECK(got == test::run_matmul(w, x, n_tokens, stream));
    }
    // Nothing was written into the too-small buffer, so no consumer crossed its end.
    std::vector<uint8_t> bytes(small.bytes());
    gpu::copy_async(bytes.data(), small.data(), bytes.size(), stream);
    stream.sync();
    CHECK(std::all_of(bytes.begin(), bytes.end(), [](uint8_t b) { return b == 0; }));
}

// Q8_0 and Q6_K both take the D4 MMQ activation layout, so consumers of two different types share one q8_1: the reuse
// key is path and layout, not the weight type, so whichever runs first fills it and the other reuses it. The reference
// GGUF's trunk consumers are all Q8_0, so only this case covers the cross-type sharing. Both orders, on the few-row
// MMQ (16 tokens) and MMQ (64).
TEST_CASE("consumers of different types share one D4 q8_1 layout") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 2048, n_out = 256;
    for (const int64_t n_tokens : {int64_t(16), int64_t(64)}) {
        INFO("tokens ", n_tokens);
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), uint64_t(n_tokens));
        gpu::DeviceBuffer xd = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        gpu::copy_async(xd.data(), x.data(), x.size() * sizeof(float), stream);
        std::vector<gpu::DeviceBuffer> weights;
        std::vector<kernels::WeightView> views;
        for (const QuantType type : {QuantType::Q8_0, QuantType::Q6_K}) {
            const std::vector<uint8_t> q = random_blocks(type, size_t(n_out * n_in), uint64_t(type));
            weights.push_back(must(gpu::DeviceBuffer::create(0, q.size())));
            gpu::copy_async(weights.back().data(), q.data(), q.size(), stream);
            views.push_back({weights.back().data(), type, n_in, n_out, q.size() / size_t(n_out)});
        }
        gpu::DeviceBuffer qa = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, n_tokens)));
        gpu::DeviceBuffer yd = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * n_out) * sizeof(float)));
        gpu::DeviceBuffer ws = must(
            gpu::DeviceBuffer::create(0, std::max(kernels::matmul_workspace_bytes(QuantType::Q8_0, n_in, n_tokens),
                                                  kernels::matmul_workspace_bytes(QuantType::Q6_K, n_in, n_tokens))));
        for (const bool q6_first : {false, true}) {
            INFO("Q6_K first: ", q6_first);
            kernels::Q8_1Activations qx(as<float>(xd.data()), qa.data(), qa.bytes());
            for (const kernels::WeightView& w : {views[q6_first ? 1 : 0], views[q6_first ? 0 : 1]}) {
                gpu::memset_async(yd.data(), 0, yd.bytes(), stream);
                kernels::matmul(w, qx, as<float>(yd.data()), n_tokens, {ws.data(), ws.bytes()}, stream.get());
                std::vector<float> got(size_t(n_tokens * n_out));
                gpu::copy_async(got.data(), yd.data(), got.size() * sizeof(float), stream);
                stream.sync();
                CHECK(got == test::run_matmul(w, x, n_tokens, stream));
            }
        }
    }
}

TEST_CASE("q8_1_bytes covers every smaller token count") {
    gpu::set_device(0);
    for (int64_t n_tokens = 1; n_tokens <= 600; ++n_tokens)
        CHECK(kernels::q8_1_bytes(2048, n_tokens) >= kernels::q8_1_bytes(2048, n_tokens - 1));
}

// MoeExecutor puts the slot tables, filled with 0xff, right after the last slot array: no matmul path
// may use a byte past its matrix or bank. n_in is a multiple of 256, so MMQ's K tiles end inside each row, and rows
// past n_out in a tile are clamped. 0xff after the end (NaN scales) must change nothing.
TEST_CASE("the matmuls use no byte past the last matrix") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_out = 320, n_matrices = 4;
    constexpr int n_routes = 2;
    constexpr size_t kTail = 1 << 16;
    std::mt19937 rng(5);
    for (const QuantType type :
         {QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K, QuantType::Q4_0, QuantType::Q4_1,
          QuantType::Q5_0, QuantType::Q5_1, QuantType::IQ4_NL, QuantType::IQ4_XS, QuantType::IQ3_XXS, QuantType::IQ3_S,
          QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S, QuantType::IQ1_S, QuantType::IQ1_M,
          QuantType::MXFP4, QuantType::NVFP4}) {
        // mmvq, the few-row MMQ, MMQ with small and large tiles.
        for (const auto& [n_in, n_tokens] :
             {std::pair<int64_t, int64_t>{1024, 1}, {1024, 4}, {2048, 16}, {1024, 64}, {1024, 512}}) {
            // A type without an MMQ has no kernel past mmvq's token limit.
            if (!kernels::gpu_has_mmq(type) && n_tokens > 8)
                continue;
            INFO(quant_info(type)->name, ", n_in ", n_in, ", tokens ", n_tokens);
            const std::vector<uint8_t> q = random_blocks(type, size_t(n_matrices * n_out * n_in), uint64_t(n_in));
            const uint64_t row_bytes = q.size() / size_t(n_matrices * n_out);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), uint64_t(n_tokens));
            std::vector<int32_t> ids = test::random_ids(n_tokens, n_matrices, n_routes, rng);
            ids[0] = int32_t(n_matrices - 1); // the last matrix, whose end is the bank's
            std::vector<float> results[2];
            for (int poisoned = 0; poisoned < 2; ++poisoned) {
                std::vector<uint8_t> bytes = q;
                bytes.resize(q.size() + kTail, poisoned ? 0xff : 0);
                gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, bytes.size()));
                gpu::copy_async(wd.data(), bytes.data(), bytes.size(), stream);
                // The last matrix alone, as a dense weight, and the whole bank.
                const uint64_t last = row_bytes * uint64_t(n_out) * uint64_t(n_matrices - 1);
                const kernels::WeightView w{static_cast<const uint8_t*>(wd.data()) + last, type, n_in, n_out,
                                            row_bytes};
                const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, row_bytes * n_out, n_matrices};
                results[poisoned] = test::run_matmul(w, x, n_tokens, stream);
                const std::vector<float> y_ids = test::run_matmul_ids(bank, x, ids, n_tokens, n_routes, stream);
                results[poisoned].insert(results[poisoned].end(), y_ids.begin(), y_ids.end());
            }
            CHECK(std::all_of(results[1].begin(), results[1].end(), [](float v) { return std::isfinite(v); }));
            CHECK(results[0] == results[1]);
        }
    }
}

TEST_CASE("workspace sizes cover every smaller token count") {
    gpu::set_device(0);
    for (const QuantType type :
         {QuantType::Q8_0, QuantType::Q4_K, QuantType::IQ4_XS, QuantType::IQ3_XXS, QuantType::IQ3_S, QuantType::IQ2_XXS,
          QuantType::IQ2_XS, QuantType::IQ2_S, QuantType::IQ1_S, QuantType::IQ1_M, QuantType::MXFP4,
          QuantType::NVFP4}) {
        size_t prev = 0, prev_ids = 0;
        for (int64_t n_tokens = 1; n_tokens <= 600; ++n_tokens) {
            const size_t ws = kernels::matmul_workspace_bytes(type, 2048, n_tokens);
            const size_t ws_ids = kernels::matmul_ids_workspace_bytes(type, 2048, 256, 256, n_tokens, 8);
            CHECK(ws >= prev);
            CHECK(ws_ids >= prev_ids);
            prev = ws;
            prev_ids = ws_ids;
        }
    }
}

namespace {

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = std::bit_cast<uint16_t>(__float2half_rn(v[i]));
    return r;
}

// Float weights in VRAM, and the values the kernels see (rounded for BF16 and F16).
struct FloatMatrix {
    gpu::DeviceBuffer device;
    std::vector<float> values;
    kernels::WeightView view;

    FloatMatrix(QuantType type, int64_t n_in, int64_t n_out, uint64_t seed, const gpu::Stream& stream)
        : device(must(gpu::DeviceBuffer::create(0, size_t(n_in * n_out) * (type == QuantType::F32 ? 4 : 2)))),
          values(test::random_floats(size_t(n_in * n_out), seed)) {
        if (type == QuantType::F32) {
            gpu::copy_async(device.data(), values.data(), device.bytes(), stream);
        } else {
            const std::vector<uint16_t> b = type == QuantType::BF16 ? test::to_bf16(values) : to_f16(values);
            for (size_t i = 0; i < b.size(); ++i)
                values[i] = type == QuantType::BF16 ? test::from_bf16(b[i]) : __half2float(std::bit_cast<__half>(b[i]));
            gpu::copy_async(device.data(), b.data(), device.bytes(), stream);
            stream.sync();
        }
        view = {device.data(), type, n_in, n_out, device.bytes() / size_t(n_out)};
    }
};

} // namespace

// Every float path (mmvf, the multi-row mmvf with one and two token chunks, mmf, the GEMM's tile sizes) on row counts
// down to 1, against an fp64 reference, and the large GEMM tiles with partial row and token tiles (BF16 257 rows x
// 4097 tokens on 128 x 128 tiles, 1000 x 300 on 64 x 64; F32 257 x 1000 on 64 x 64). mmf and the BF16 GEMM round x
// to bf16, which bounds the BF16 error.
TEST_CASE("float matmul has no row-count floor and matches an fp64 reference") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 512;
    uint64_t seed = 50;
    const auto check = [&](const FloatMatrix& w, int64_t n_tokens) {
        const QuantType type = w.view.type;
        const int64_t n_out = w.view.n_out;
        INFO(quant_info(type)->name, " n_out ", n_out, ", tokens ", n_tokens);
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
        const std::vector<float> got = test::run_matmul(w.view, x, n_tokens, stream);
        double num = 0, den = 0;
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < n_out; ++o) {
                double ref = 0;
                for (int64_t i = 0; i < n_in; ++i)
                    ref += double(w.values[size_t(o * n_in + i)]) * double(x[size_t(t * n_in + i)]);
                const double d = double(got[size_t(t * n_out + o)]) - ref;
                num += d * d;
                den += ref * ref;
            }
        CHECK(std::sqrt(num / den) <= (type == QuantType::F32 ? 2e-6 : 5e-3));
    };
    for (const QuantType type : {QuantType::F32, QuantType::BF16, QuantType::F16})
        for (const int64_t n_out : {int64_t(1), int64_t(3), int64_t(33), int64_t(257), int64_t(384)}) {
            const FloatMatrix w(type, n_in, n_out, seed++, stream);
            for (const int64_t n_tokens : {1, 2, 7, 12, 16, 17, 24, 31, 32, 33, 100, 300})
                check(w, n_tokens);
        }
    for (const auto& [type, n_out, n_tokens] : {std::tuple{QuantType::BF16, int64_t(257), int64_t(4097)},
                                                std::tuple{QuantType::BF16, int64_t(1000), int64_t(300)},
                                                std::tuple{QuantType::F16, int64_t(257), int64_t(4097)},
                                                std::tuple{QuantType::F16, int64_t(1000), int64_t(300)},
                                                std::tuple{QuantType::F32, int64_t(257), int64_t(1000)}})
        check(FloatMatrix(type, n_in, n_out, seed++, stream), n_tokens);
}

TEST_CASE("matmul_multi fuses same-input float projections and falls back cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 1024;
    constexpr int64_t n_outs[] = {1, 4, 7, 13, 29, 48};
    constexpr int kMatrices = 6;
    uint64_t seed = 700;
    const auto rel_rms_fp64 = [&](const std::vector<float>& got, const std::vector<float>& w,
                                  const std::vector<float>& x, int64_t n_out, int64_t n_tokens) {
        double num = 0.0, den = 0.0;
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < n_out; ++o) {
                double ref = 0.0;
                for (int64_t i = 0; i < n_in; ++i)
                    ref += double(w[size_t(o * n_in + i)]) * double(x[size_t(t * n_in + i)]);
                const double d = double(got[size_t(t * n_out + o)]) - ref;
                num += d * d;
                den += ref * ref;
            }
        return std::sqrt(num / std::max(den, 1e-30));
    };

    for (const QuantType type : {QuantType::F32, QuantType::BF16, QuantType::F16}) {
        std::vector<std::unique_ptr<FloatMatrix>> mats;
        std::vector<kernels::WeightView> views(kMatrices);
        for (int m = 0; m < kMatrices; ++m) {
            mats.push_back(std::make_unique<FloatMatrix>(type, n_in, n_outs[m], seed++, stream));
            views[size_t(m)] = mats.back()->view;
        }
        for (const int64_t n_tokens : {1, 2, 3, 4, 5, 8}) {
            const double bound = type == QuantType::F32 ? 5e-6 : (n_tokens == 1 ? 5e-6 : 5e-3);
            INFO(quant_info(type)->name, ", tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
            size_t total = 0;
            for (int m = 0; m < kMatrices; ++m)
                total += size_t(n_tokens * n_outs[m]);
            std::vector<size_t> off(kMatrices);
            size_t at = 0;
            for (int m = 0; m < kMatrices; ++m) {
                off[size_t(m)] = at;
                at += size_t(n_tokens * n_outs[m]);
            }
            const size_t ws_bytes = kernels::matmul_multi_workspace_bytes(views.data(), kMatrices, n_tokens);
            test::MatmulBuffers b = test::matmul_buffers(x.size(), total, 0, ws_bytes);
            gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
            float* y = as<float>(b.y.data());
            float* ys[kMatrices];
            for (int m = 0; m < kMatrices; ++m)
                ys[m] = y + off[size_t(m)];
            kernels::matmul_multi(views.data(), ys, kMatrices, as<float>(b.x.data()), n_tokens,
                                  {b.ws.data(), b.ws.bytes()}, stream.get());
            std::vector<float> got(total);
            gpu::copy_async(got.data(), y, total * sizeof(float), stream);
            stream.sync();
            for (int m = 0; m < kMatrices; ++m) {
                const std::vector<float> one(got.begin() + std::ptrdiff_t(off[size_t(m)]),
                                             got.begin() +
                                                 std::ptrdiff_t(off[size_t(m)] + size_t(n_tokens * n_outs[m])));
                INFO("matrix ", m, " n_out ", n_outs[m]);
                CHECK(rel_rms_fp64(one, mats[size_t(m)]->values, x, n_outs[m], n_tokens) <= bound);
            }
        }
    }

    // Mixed types sharing x: the same-type eligible matrices fuse, others run through their own matmul.
    {
        std::vector<std::unique_ptr<FloatMatrix>> mats;
        std::vector<kernels::WeightView> views(5);
        const QuantType types[5] = {QuantType::BF16, QuantType::BF16, QuantType::BF16, QuantType::BF16, QuantType::F32};
        for (int m = 0; m < 5; ++m) {
            mats.push_back(std::make_unique<FloatMatrix>(types[m], n_in, n_outs[m], seed++, stream));
            views[size_t(m)] = mats.back()->view;
        }
        const int64_t n_tokens = 1;
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
        size_t total = 0;
        std::vector<size_t> off(5);
        for (int m = 0; m < 5; ++m) {
            off[size_t(m)] = total;
            total += size_t(n_tokens * n_outs[m]);
        }
        test::MatmulBuffers b =
            test::matmul_buffers(x.size(), total, 0, kernels::matmul_multi_workspace_bytes(views.data(), 5, n_tokens));
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        float* y = as<float>(b.y.data());
        float* ys[5];
        for (int m = 0; m < 5; ++m)
            ys[m] = y + off[size_t(m)];
        kernels::matmul_multi(views.data(), ys, 5, as<float>(b.x.data()), n_tokens, {b.ws.data(), b.ws.bytes()},
                              stream.get());
        std::vector<float> got(total);
        gpu::copy_async(got.data(), y, total * sizeof(float), stream);
        stream.sync();
        for (int m = 0; m < 5; ++m) {
            const std::vector<float> one(got.begin() + std::ptrdiff_t(off[size_t(m)]),
                                         got.begin() + std::ptrdiff_t(off[size_t(m)] + size_t(n_outs[m])));
            CHECK(rel_rms_fp64(one, mats[size_t(m)]->values, x, n_outs[m], n_tokens) <= 5e-6);
        }
    }

    // Prefill: a same-type BF16/F16 group shares one rounded copy of x for its GEMMs and must match the individual
    // matmul calls bit-for-bit; F32 falls back to the individual SIMT GEMM calls unchanged.
    for (const QuantType type : {QuantType::F32, QuantType::BF16, QuantType::F16}) {
        constexpr int64_t n_tokens = 64;
        FloatMatrix w0(type, n_in, 33, seed++, stream);
        FloatMatrix w1(type, n_in, 48, seed++, stream);
        const kernels::WeightView views[2] = {w0.view, w1.view};
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
        const size_t y0 = size_t(n_tokens * 33), y1 = size_t(n_tokens * 48);
        test::MatmulBuffers b =
            test::matmul_buffers(x.size(), y0 + y1, 0, kernels::matmul_multi_workspace_bytes(views, 2, n_tokens));
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        float* ys[2] = {as<float>(b.y.data()), as<float>(b.y.data()) + y0};
        kernels::matmul_multi(views, ys, 2, as<float>(b.x.data()), n_tokens, {b.ws.data(), b.ws.bytes()}, stream.get());
        std::vector<float> got(y0 + y1);
        gpu::copy_async(got.data(), b.y.data(), got.size() * sizeof(float), stream);
        stream.sync();
        const std::vector<float> want0 = test::run_matmul(views[0], x, n_tokens, stream);
        const std::vector<float> want1 = test::run_matmul(views[1], x, n_tokens, stream);
        CHECK(std::equal(want0.begin(), want0.end(), got.begin()));
        CHECK(std::equal(want1.begin(), want1.end(), got.begin() + std::ptrdiff_t(y0)));
    }

    // Quantized weights share one q8_1 copy and fuse same-(type, row_bytes) mmvq subsets, bit-identically.
    {
        constexpr int64_t n_out = 32;
        const std::vector<uint8_t> q = random_q8_0(2 * n_out, n_in, 77);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), stream);
        const uint64_t row_bytes = q.size() / size_t(2 * n_out);
        const kernels::WeightView views[2] = {
            {wd.data(), QuantType::Q8_0, n_in, n_out, row_bytes},
            {static_cast<const uint8_t*>(wd.data()) + row_bytes * uint64_t(n_out), QuantType::Q8_0, n_in, n_out,
             row_bytes},
        };
        for (const int64_t n_tokens : {int64_t(1), int64_t(4)}) {
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
            test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(2 * n_tokens * n_out), 0,
                                                         kernels::matmul_multi_workspace_bytes(views, 2, n_tokens));
            gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
            float* y = as<float>(b.y.data());
            float* ys[2] = {y, y + size_t(n_tokens * n_out)};
            kernels::matmul_multi(views, ys, 2, as<float>(b.x.data()), n_tokens, {b.ws.data(), b.ws.bytes()},
                                  stream.get());
            std::vector<float> got(size_t(2 * n_tokens * n_out));
            gpu::copy_async(got.data(), y, got.size() * sizeof(float), stream);
            stream.sync();
            for (int m = 0; m < 2; ++m) {
                const std::vector<float> want = test::run_matmul(views[m], x, n_tokens, stream);
                const std::vector<float> one(got.begin() + std::ptrdiff_t(size_t(m * n_tokens * n_out)),
                                             got.begin() + std::ptrdiff_t(size_t((m + 1) * n_tokens * n_out)));
                CHECK(one == want);
            }
        }
    }

    // The fused launch has fixed geometry, so it captures and replays in a graph.
    {
        constexpr int64_t n_tokens = 2;
        FloatMatrix w0(QuantType::BF16, n_in, 29, seed++, stream);
        FloatMatrix w1(QuantType::BF16, n_in, 48, seed++, stream);
        const kernels::WeightView views[2] = {w0.view, w1.view};
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
        const size_t total = size_t(n_tokens * (29 + 48));
        test::MatmulBuffers b =
            test::matmul_buffers(x.size(), total, 0, kernels::matmul_multi_workspace_bytes(views, 2, n_tokens));
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        float* y = as<float>(b.y.data());
        float* ys[2] = {y, y + size_t(n_tokens * 29)};
        kernels::matmul_multi(views, ys, 2, as<float>(b.x.data()), n_tokens, {b.ws.data(), b.ws.bytes()}, stream.get());
        std::vector<float> eager(total);
        gpu::copy_async(eager.data(), y, total * sizeof(float), stream);
        stream.sync();
        gpu::memset_async(b.y.data(), 0, b.y.bytes(), stream);
        gpu::Graph::begin_capture(stream);
        kernels::matmul_multi(views, ys, 2, as<float>(b.x.data()), n_tokens, {b.ws.data(), b.ws.bytes()}, stream.get());
        gpu::Graph graph = must(gpu::Graph::end_capture(stream));
        graph.launch(stream, 1);
        std::vector<float> got(total);
        gpu::copy_async(got.data(), y, total * sizeof(float), stream);
        stream.sync();
        CHECK(got == eager);
    }
}

TEST_CASE("matmul_multi shares q8_1 and fuses quantized mmvq projections bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 1024;
    constexpr int64_t n_outs[6] = {129, 33, 5, 64, 13, 256};
    uint64_t seed = 900;

    const auto make_quant = [&](QuantType type, int64_t n_out, uint64_t s) {
        const std::vector<uint8_t> bytes = random_blocks(type, size_t(n_out * n_in), s);
        gpu::DeviceBuffer buf = must(gpu::DeviceBuffer::create(0, bytes.size()));
        gpu::copy_async(buf.data(), bytes.data(), bytes.size(), stream);
        const kernels::WeightView view{buf.data(), type, n_in, n_out, bytes.size() / size_t(n_out)};
        return std::pair{std::move(buf), view};
    };

    const auto check_multi = [&](const std::vector<kernels::WeightView>& views, int64_t n_tokens, bool capture) {
        const int n_mats = int(views.size());
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
        std::vector<size_t> off(static_cast<size_t>(n_mats));
        size_t total = 0;
        for (int m = 0; m < n_mats; ++m) {
            off[size_t(m)] = total;
            total += size_t(n_tokens * views[size_t(m)].n_out);
        }
        const size_t ws_bytes = kernels::matmul_multi_workspace_bytes(views.data(), n_mats, n_tokens);
        test::MatmulBuffers b = test::matmul_buffers(x.size(), total, 0, ws_bytes);
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::memset_async(b.y.data(), 0, b.y.bytes(), stream);
        float* y = as<float>(b.y.data());
        std::vector<float*> ys(static_cast<size_t>(n_mats));
        for (int m = 0; m < n_mats; ++m)
            ys[size_t(m)] = y + off[size_t(m)];
        const kernels::Workspace ws{b.ws.data(), b.ws.bytes()};

        if (capture) {
            gpu::Graph::begin_capture(stream);
            kernels::matmul_multi(views.data(), ys.data(), n_mats, as<float>(b.x.data()), n_tokens, ws, stream.get());
            gpu::Graph graph = must(gpu::Graph::end_capture(stream));
            graph.launch(stream, 1);
        } else {
            kernels::matmul_multi(views.data(), ys.data(), n_mats, as<float>(b.x.data()), n_tokens, ws, stream.get());
        }
        std::vector<float> got(total);
        gpu::copy_async(got.data(), y, total * sizeof(float), stream);
        stream.sync();

        for (int m = 0; m < n_mats; ++m) {
            INFO("matrix ", m, " type ", quant_info(views[size_t(m)].type)->name, " n_out ", views[size_t(m)].n_out);
            const std::vector<float> want = test::run_matmul(views[size_t(m)], x, n_tokens, stream);
            const std::vector<float> one(got.begin() + std::ptrdiff_t(off[size_t(m)]),
                                         got.begin() + std::ptrdiff_t(off[size_t(m)] + want.size()));
            CHECK(one == want);
        }
    };

    // Same-type quantized groups of 2, 5, and 6 matrices across mmvq (1, 2, 3, 8) and few/mmq (16).
    for (const QuantType type : {QuantType::Q6_K, QuantType::Q8_0, QuantType::Q5_K, QuantType::Q4_K, QuantType::IQ3_XXS,
                                 QuantType::IQ4_NL, QuantType::Q4_1, QuantType::Q5_0}) {
        std::vector<gpu::DeviceBuffer> bufs;
        std::vector<kernels::WeightView> all_views;
        for (int m = 0; m < 6; ++m) {
            auto [buf, view] = make_quant(type, n_outs[m], seed++);
            bufs.push_back(std::move(buf));
            all_views.push_back(view);
        }
        for (const int n_mats : {2, 5, 6}) {
            const std::vector<kernels::WeightView> views(all_views.begin(), all_views.begin() + n_mats);
            for (const int64_t n_tokens : {int64_t(1), int64_t(2), int64_t(3), int64_t(8), int64_t(16)}) {
                INFO(quant_info(type)->name, ", n_mats ", n_mats, ", tokens ", n_tokens);
                check_multi(views, n_tokens, false);
            }
        }
        // Graph capture on the 6-matrix group at decode and max-mmvq batch width.
        for (const int64_t n_tokens : {int64_t(1), int64_t(8)}) {
            INFO(quant_info(type)->name, ", graph tokens ", n_tokens);
            check_multi(all_views, n_tokens, true);
        }
    }

    // Mixed quantized + float group matching NemoChonk GDP/MQA projections:
    // {Q6_K, Q8_0, Q5_K, F32, BF16, Q8_0}.
    {
        const QuantType types[6] = {QuantType::Q6_K, QuantType::Q8_0, QuantType::Q5_K,
                                    QuantType::F32,  QuantType::BF16, QuantType::Q8_0};
        std::vector<gpu::DeviceBuffer> qbufs;
        std::vector<std::unique_ptr<FloatMatrix>> fbufs;
        std::vector<kernels::WeightView> views;
        for (int m = 0; m < 6; ++m) {
            if (types[m] == QuantType::F32 || types[m] == QuantType::BF16) {
                fbufs.push_back(std::make_unique<FloatMatrix>(types[m], n_in, n_outs[m], seed++, stream));
                views.push_back(fbufs.back()->view);
            } else {
                auto [buf, view] = make_quant(types[m], n_outs[m], seed++);
                qbufs.push_back(std::move(buf));
                views.push_back(view);
            }
        }
        for (const int64_t n_tokens : {int64_t(1), int64_t(2), int64_t(3), int64_t(8), int64_t(16)}) {
            INFO("mixed tokens ", n_tokens);
            check_multi(views, n_tokens, false);
        }
        for (const int64_t n_tokens : {int64_t(1), int64_t(8)}) {
            INFO("mixed graph tokens ", n_tokens);
            check_multi(views, n_tokens, true);
        }
    }

    // Same quant type with different row_bytes must not fuse across strides, while still sharing q8_1.
    {
        constexpr int64_t n_out = 16;
        const size_t tight_rb = n_in / 32 * 34;
        const size_t wide_rb = tight_rb + 34;
        const std::vector<uint8_t> tight = random_q8_0(n_out, n_in, seed++);
        std::vector<uint8_t> wide(size_t(n_out) * wide_rb, 0);
        for (int64_t r = 0; r < n_out; ++r)
            std::memcpy(wide.data() + size_t(r) * wide_rb, tight.data() + size_t(r) * tight_rb, tight_rb);
        gpu::DeviceBuffer b0 = must(gpu::DeviceBuffer::create(0, tight.size()));
        gpu::DeviceBuffer b1 = must(gpu::DeviceBuffer::create(0, wide.size()));
        gpu::copy_async(b0.data(), tight.data(), tight.size(), stream);
        gpu::copy_async(b1.data(), wide.data(), wide.size(), stream);
        const std::vector<kernels::WeightView> views = {
            {b0.data(), QuantType::Q8_0, n_in, n_out, tight_rb},
            {b1.data(), QuantType::Q8_0, n_in, n_out, wide_rb},
        };
        for (const int64_t n_tokens : {int64_t(1), int64_t(4)})
            check_multi(views, n_tokens, false);
    }
}

TEST_CASE("matmul_pair fuses IQ4_NL and Q5_0 mmvq and falls back on mixed types or >8 tokens") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 1024, n_out0 = 129, n_out1 = 64;
    uint64_t seed = 1100;

    const auto make_quant = [&](QuantType type, int64_t n_out, uint64_t s) {
        const std::vector<uint8_t> bytes = random_blocks(type, size_t(n_out * n_in), s);
        gpu::DeviceBuffer buf = must(gpu::DeviceBuffer::create(0, bytes.size()));
        gpu::copy_async(buf.data(), bytes.data(), bytes.size(), stream);
        const kernels::WeightView view{buf.data(), type, n_in, n_out, bytes.size() / size_t(n_out)};
        return std::pair{std::move(buf), view};
    };

    const auto check_pair = [&](const kernels::WeightView& w0, const kernels::WeightView& w1, int64_t n_tokens) {
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
        const size_t y0_size = size_t(n_tokens * w0.n_out);
        const size_t y1_size = size_t(n_tokens * w1.n_out);
        const size_t ws_bytes = std::max(kernels::matmul_workspace_bytes(w0.type, n_in, n_tokens),
                                         kernels::matmul_workspace_bytes(w1.type, n_in, n_tokens));
        test::MatmulBuffers b = test::matmul_buffers(x.size(), y0_size + y1_size, 0, ws_bytes);
        gpu::DeviceBuffer qa = must(gpu::DeviceBuffer::create(0, kernels::q8_1_bytes(n_in, n_tokens)));
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::memset_async(b.y.data(), 0, b.y.bytes(), stream);
        gpu::memset_async(qa.data(), 0, qa.bytes(), stream);

        float* y0_dev = as<float>(b.y.data());
        float* y1_dev = y0_dev + y0_size;
        kernels::Q8_1Activations qx(as<float>(b.x.data()), qa.data(), qa.bytes());
        kernels::matmul_pair(w0, w1, qx, y0_dev, y1_dev, n_tokens, {b.ws.data(), b.ws.bytes()}, stream.get());

        std::vector<float> got0(y0_size), got1(y1_size);
        gpu::copy_async(got0.data(), y0_dev, y0_size * sizeof(float), stream);
        gpu::copy_async(got1.data(), y1_dev, y1_size * sizeof(float), stream);
        stream.sync();
        CHECK(got0 == test::run_matmul(w0, x, n_tokens, stream));
        CHECK(got1 == test::run_matmul(w1, x, n_tokens, stream));
    };

    for (const QuantType type : {QuantType::IQ4_NL, QuantType::Q4_1, QuantType::Q5_0}) {
        auto [b0, w0] = make_quant(type, n_out0, seed++);
        auto [b1, w1] = make_quant(type, n_out1, seed++);
        for (const int64_t n_tokens : {int64_t(1), int64_t(4), int64_t(8), int64_t(16)}) {
            INFO(quant_info(type)->name, ", tokens ", n_tokens);
            check_pair(w0, w1, n_tokens);
        }
    }

    auto [bi, wi] = make_quant(QuantType::IQ4_NL, n_out0, seed++);
    auto [bq, wq] = make_quant(QuantType::Q5_0, n_out1, seed++);
    for (const int64_t n_tokens : {int64_t(1), int64_t(8), int64_t(16)}) {
        INFO("mixed IQ4_NL + Q5_0, tokens ", n_tokens);
        check_pair(wi, wq, n_tokens);
    }
}

TEST_CASE("float matmul and get_rows give the same result when captured in a graph") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 1024, n_out = 256;
    for (const QuantType type : {QuantType::F32, QuantType::BF16, QuantType::F16}) {
        const FloatMatrix w(type, n_in, n_out, 7, stream);
        for (const int64_t n_tokens : {1, 4, 12, 64, 1000}) {
            INFO(quant_info(type)->name, ", tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), uint64_t(n_tokens));
            const std::vector<float> eager = test::run_matmul(w.view, x, n_tokens, stream);
            test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(n_tokens * n_out), 0,
                                                         kernels::matmul_workspace_bytes(type, n_in, n_tokens));
            gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
            gpu::Graph::begin_capture(stream);
            kernels::matmul(w.view, as<float>(b.x.data()), as<float>(b.y.data()), n_tokens, {b.ws.data(), b.ws.bytes()},
                            stream.get());
            gpu::Graph graph = must(gpu::Graph::end_capture(stream));
            graph.launch(stream, 1);
            std::vector<float> got(eager.size());
            gpu::copy_async(got.data(), b.y.data(), got.size() * sizeof(float), stream);
            stream.sync();
            CHECK(got == eager);
        }
    }

    // A gathered Q8_0 table.
    const std::vector<uint8_t> table = random_q8_0(100, 128, 9);
    const std::vector<int32_t> ids = {99, 0, 5, 5, 42};
    const size_t n_floats = ids.size() * 128;
    gpu::DeviceBuffer td = must(gpu::DeviceBuffer::create(0, table.size()));
    gpu::DeviceBuffer idd = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
    gpu::DeviceBuffer out = must(gpu::DeviceBuffer::create(0, 2 * n_floats * sizeof(float)));
    gpu::copy_async(td.data(), table.data(), table.size(), stream);
    gpu::copy_async(idd.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    const auto gather = [&](float* dst) {
        kernels::get_rows(QuantType::Q8_0, td.data(), 34 * 4, 128, as<int32_t>(idd.data()), int64_t(ids.size()), dst,
                          stream.get());
    };
    gather(as<float>(out.data()));
    gpu::Graph::begin_capture(stream);
    gather(as<float>(out.data()) + n_floats);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    graph.launch(stream, 1);
    std::vector<float> got(2 * n_floats);
    gpu::copy_async(got.data(), out.data(), got.size() * sizeof(float), stream);
    stream.sync();
    CHECK(std::equal(got.begin(), got.begin() + std::ptrdiff_t(n_floats), got.begin() + std::ptrdiff_t(n_floats)));
    // Row 5 of the table, block 0: d * qs.
    const float d = __half2float(*reinterpret_cast<const __half*>(table.data() + 5 * 136));
    CHECK(got[2 * 128] == d * float(int8_t(table[5 * 136 + 2])));
}

TEST_CASE("matmul_ids x_per_route matches single-route and flattened calls, honors -1, and captures") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_in = 1024, n_out = 128, n_matrices = 16;
    constexpr int n_routes = 10;
    std::mt19937 rng(42);

    const auto rel_rms = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = double(a[i]) - double(b[i]);
            num += d * d;
            den += double(b[i]) * double(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };

    const auto run_per_route = [&](const kernels::BankView& bank, const std::vector<float>& x,
                                   const std::vector<int32_t>& ids, int64_t n_tokens, bool per_route, int routes,
                                   float fill, bool capture) {
        const size_t ws = kernels::matmul_ids_workspace_bytes(bank.type, bank.n_in, bank.n_matrices, bank.n_matrices,
                                                              n_tokens, routes, per_route);
        std::vector<float> y(size_t(n_tokens * routes * bank.n_out), fill);
        test::MatmulBuffers b = test::matmul_buffers(x.size(), y.size(), ids.size(), ws);
        gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::copy_async(b.y.data(), y.data(), y.size() * sizeof(float), stream);
        const kernels::Workspace wsv{b.ws.data(), b.ws.bytes()};
        if (capture) {
            gpu::Graph::begin_capture(stream);
            kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens,
                                routes, as<float>(b.y.data()), wsv, stream.get(), per_route);
            gpu::Graph graph = must(gpu::Graph::end_capture(stream));
            graph.launch(stream, 1);
        } else {
            kernels::matmul_ids(bank, bank.n_matrices, as<float>(b.x.data()), as<int32_t>(b.ids.data()), n_tokens,
                                routes, as<float>(b.y.data()), wsv, stream.get(), per_route);
        }
        gpu::copy_async(y.data(), b.y.data(), y.size() * sizeof(float), stream);
        stream.sync();
        return y;
    };

    for (const QuantType type :
         {QuantType::IQ3_XXS, QuantType::IQ3_S, QuantType::Q3_K, QuantType::Q2_K, QuantType::IQ2_S, QuantType::Q4_1,
          QuantType::Q5_0, QuantType::Q5_1, QuantType::IQ4_NL, QuantType::Q8_0, QuantType::MXFP4, QuantType::NVFP4,
          QuantType::BF16}) {
        // Monotonic workspace size across the mmvq -> flat transition.
        size_t prev_ws = 0;
        for (int64_t nt = 1; nt <= 64; ++nt) {
            const size_t ws =
                kernels::matmul_ids_workspace_bytes(type, n_in, n_matrices, n_matrices, nt, n_routes, true);
            CHECK(ws >= prev_ws);
            prev_ws = ws;
        }

        const bool is_bf16 = type == QuantType::BF16;
        std::vector<uint8_t> wbytes;
        uint64_t row_bytes = 0;
        if (is_bf16) {
            const std::vector<float> wf = test::random_floats(size_t(n_matrices * n_out * n_in), 100);
            const std::vector<uint16_t> wb = test::to_bf16(wf);
            wbytes.resize(wb.size() * sizeof(uint16_t));
            std::memcpy(wbytes.data(), wb.data(), wbytes.size());
            row_bytes = uint64_t(n_in) * sizeof(uint16_t);
        } else {
            wbytes = random_blocks(type, size_t(n_matrices * n_out * n_in), 100 + uint64_t(type));
            row_bytes = wbytes.size() / size_t(n_matrices * n_out);
        }
        const uint64_t matrix_bytes = row_bytes * uint64_t(n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, wbytes.size()));
        gpu::copy_async(wd.data(), wbytes.data(), wbytes.size(), stream);
        const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, matrix_bytes, n_matrices};

        // Also test a scattered bank with non-trivial byte offsets.
        const size_t stride = (matrix_bytes + 255) / 256 * 256;
        gpu::DeviceBuffer sd = must(gpu::DeviceBuffer::create(0, size_t(n_matrices) * stride));
        std::vector<int64_t> offsets(static_cast<size_t>(n_matrices));
        for (int64_t m = 0; m < n_matrices; ++m) {
            const int64_t slot = n_matrices - 1 - m;
            offsets[size_t(m)] = slot * int64_t(stride);
            gpu::copy_async(static_cast<uint8_t*>(sd.data()) + offsets[size_t(m)], wbytes.data() + m * matrix_bytes,
                            matrix_bytes, stream);
        }
        gpu::DeviceBuffer off_dev = must(gpu::DeviceBuffer::create(0, offsets.size() * sizeof(int64_t)));
        gpu::copy_async(off_dev.data(), offsets.data(), off_dev.bytes(), stream);
        const kernels::BankView scattered{sd.data(), type,         n_in,       n_out,
                                          row_bytes, matrix_bytes, n_matrices, as<int64_t>(off_dev.data())};

        for (const int64_t nt : {int64_t(1), int64_t(2), int64_t(3), int64_t(8), int64_t(12)}) {
            const int64_t nr = nt * n_routes;
            const std::vector<float> x = test::random_floats(size_t(nr * n_in), uint64_t(nt) * 31 + uint64_t(type));
            std::vector<int32_t> ids = test::random_ids(nt, n_matrices, n_routes, rng);
            // Sprinkle skipped routes (-1) across tokens.
            ids[0] = -1;
            if (nr > 7)
                ids[7] = -1;
            if (nr > 15)
                ids[15] = -1;
            if (nr > 25)
                ids[25] = -1;

            for (const bool use_scattered : {false, true}) {
                const kernels::BankView& bview = use_scattered ? scattered : bank;
                INFO(quant_info(type)->name, ", nt ", nt, ", scattered ", use_scattered);
                const std::vector<float> got = run_per_route(bview, x, ids, nt, true, n_routes, test::kSentinel, false);
                const std::vector<float> flat = run_per_route(bview, x, ids, nr, false, 1, test::kSentinel, false);

                // Every skipped route stays strictly equal to the sentinel; every active route is finite.
                for (int64_t r = 0; r < nr; ++r) {
                    for (int64_t o = 0; o < n_out; ++o) {
                        const float v = got[size_t(r * n_out + o)];
                        if (ids[size_t(r)] < 0)
                            CHECK(v == test::kSentinel);
                        else
                            CHECK(std::isfinite(v));
                    }
                }

                if (is_bf16 || nt > 8) {
                    // Float and batches past MMVQ_MAX_BATCH_SIZE flatten to the exact (nt * n_routes, 1) call.
                    CHECK(got == flat);
                } else {
                    // Compare against one-row (1, 1) mmvq calls so each route uses its exact own x row.
                    std::vector<float> single_ref(size_t(nr * n_out), test::kSentinel);
                    for (int64_t r = 0; r < nr; ++r) {
                        if (ids[size_t(r)] < 0)
                            continue;
                        const std::vector<float> xr(x.begin() + std::ptrdiff_t(r * n_in),
                                                    x.begin() + std::ptrdiff_t((r + 1) * n_in));
                        const std::vector<int32_t> idr = {ids[size_t(r)]};
                        const std::vector<float> yr =
                            run_per_route(bview, xr, idr, 1, false, 1, test::kSentinel, false);
                        std::copy(yr.begin(), yr.end(), single_ref.begin() + std::ptrdiff_t(r * n_out));
                    }
                    if (nt == 1) {
                        CHECK(got == single_ref);
                    } else if (nt <= 3) {
                        // mul_mat_vec_q_moe_kernel vs mul_mat_vec_q_kernel only reorders fp32 accumulation.
                        CHECK(rel_rms(got, single_ref) <= 2e-5);
                    } else {
                        // nt == 8 takes mmvq on Q8_0 / Ada+ and flattens to few/mmq for lower-cutoff types on Ampere.
                        CHECK(rel_rms(got, single_ref) <= 1e-2);
                    }
                    // Also check parity with the flattened (few/mmq) path.
                    CHECK(rel_rms(got, flat) <= 1e-2);
                }

                // Graph capture parity for decode/verify widths.
                if (!use_scattered && (nt == 1 || nt == 3)) {
                    const std::vector<float> graphed =
                        run_per_route(bview, x, ids, nt, true, n_routes, test::kSentinel, true);
                    CHECK(graphed == got);
                }
            }
        }
    }
}

TEST_CASE("get_rows multiplies by the table's scale") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_cols = 128, n_rows = 16;
    constexpr float kScale = 0.0375f;
    const std::vector<int32_t> ids{3, 0, 15, 3};
    const gpu::DeviceBuffer idd = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
    gpu::copy_async(idd.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    for (const QuantType type : {QuantType::Q8_0, QuantType::NVFP4}) {
        const std::vector<uint8_t> host = random_blocks(type, size_t(n_cols * n_rows), 900);
        const gpu::DeviceBuffer td = must(gpu::DeviceBuffer::create(0, host.size()));
        gpu::copy_async(td.data(), host.data(), host.size(), stream);
        const auto gather = [&](float scale) {
            std::vector<float> out(ids.size() * size_t(n_cols));
            const gpu::DeviceBuffer d = must(gpu::DeviceBuffer::create(0, out.size() * sizeof(float)));
            kernels::get_rows(type, td.data(), row_bytes(*quant_info(type), n_cols), n_cols, as<int32_t>(idd.data()),
                              int64_t(ids.size()), as<float>(d.data()), stream.get(), scale);
            gpu::copy_async(out.data(), d.data(), out.size() * sizeof(float), stream);
            stream.sync();
            return out;
        };
        std::vector<float> want = gather(1.0f);
        for (float& v : want)
            v *= kScale;
        CHECK(gather(kScale) == want);
    }
}

TEST_CASE("quantized matmul handles narrow outputs (n_out < 4)") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_in = 512;
    for (const QuantType type : {QuantType::Q8_0, QuantType::NVFP4}) {
        for (const int64_t n_out : {int64_t(1), int64_t(2), int64_t(3)}) {
            const std::vector<uint8_t> host = random_blocks(type, size_t(n_in * n_out), uint64_t(1000 + n_out));
            const uint64_t rb = row_bytes(*quant_info(type), n_in);
            const size_t tail = kernels::matmul_tail_bytes(type, n_in);
            const gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, host.size() + tail));
            gpu::memset_async(wd.data(), 0, host.size() + tail, stream.get());
            gpu::copy_async(wd.data(), host.data(), host.size(), stream);
            const kernels::WeightView w{wd.data(), type, n_in, n_out, rb, 0.25f};
            for (const int64_t T : {int64_t(1), int64_t(4), int64_t(16)}) {
                const std::vector<float> x = test::random_floats(size_t(T * n_in), uint64_t(2000 + T));
                const std::vector<float> got = test::run_matmul(w, x, T, stream);
                REQUIRE(got.size() == size_t(T * n_out));
                for (const float v : got)
                    CHECK(std::isfinite(v));
                if (T == 1) {
                    const kernels::WeightView unit{wd.data(), type, n_in, n_out, rb, 1.0f};
                    std::vector<float> want = test::run_matmul(unit, x, T, stream);
                    for (float& v : want)
                        v *= 0.25f;
                    CHECK(got == want);
                }
            }
        }
    }
}
