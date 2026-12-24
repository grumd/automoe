// A producer's q8_1 copy and a consumer that takes the marked-filled copy must be bit-identical to the
// separate quantize_row_q8_1 and the consumer's own quantize. These are the fused paths the model uses at decode and
// verify widths, plus the padded 256-wide row.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/hc.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/quant/quantize.cuh"
#include "matmul_test_util.h"

#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <random>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr float kRmsEps = 1e-6f;

int64_t padded(int64_t n) {
    return AM_PAD(n, int64_t(MATRIX_ROW_PADDING));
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

// Byte-for-byte q8_1 comparison with a short first-mismatch report (a raw vector CHECK floods the log).
void check_q8_1(const gpu::DeviceBuffer& got, const gpu::DeviceBuffer& ref, size_t n, const gpu::Stream& stream) {
    const auto a = download_bytes(got, n, stream);
    const auto b = download_bytes(ref, n, stream);
    size_t bad = 0, first = SIZE_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++bad;
            if (first == SIZE_MAX)
                first = i;
        }
    }
    CHECK_MESSAGE(bad == 0, "q8_1 bytes differ at ", bad, " of ", n, " (first at ", first, ")");
}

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

TEST_CASE("HC producers' q8_1 copies are bit-identical to quantize_row_q8_1") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("hc_down_silu, contiguous and in-place") {
        for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
            for (int64_t low_rank : {int64_t(128), int64_t(256), int64_t(512)}) {
                CAPTURE(T);
                CAPTURE(low_rank);
                const int64_t stride = low_rank + 4;
                auto in = random_floats(size_t(T * stride), uint64_t(700 + T + low_rank));
                auto d_in = upload(in, stream);
                const size_t bytes = kernels::q8_1_bytes(low_rank, T);

                auto d_q_fused = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_fused.data(), 0, bytes, stream);
                auto d_lo_fused = must(gpu::DeviceBuffer::create(0, size_t(T * low_rank) * sizeof(float)));
                kernels::hc_down_silu(as<float>(d_in.data()), stride, as<float>(d_lo_fused.data()), low_rank, 0.25f, T,
                                      stream.get(), {d_q_fused.data(), low_rank});

                auto d_lo_ref = must(gpu::DeviceBuffer::create(0, size_t(T * low_rank) * sizeof(float)));
                kernels::hc_down_silu(as<float>(d_in.data()), stride, as<float>(d_lo_ref.data()), low_rank, 0.25f, T,
                                      stream.get());
                auto d_q_ref = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_ref.data(), 0, bytes, stream);
                kernels::quantize_row_q8_1(as<float>(d_lo_ref.data()), d_q_ref.data(), low_rank, low_rank,
                                           padded(low_rank), T, stream.get());

                CHECK(download<float>(d_lo_fused, size_t(T * low_rank), stream) ==
                      download<float>(d_lo_ref, size_t(T * low_rank), stream));
                check_q8_1(d_q_fused, d_q_ref, bytes, stream);

                // In-place: run_head applies hc_down_silu to its own output buffer. Its input rows are contiguous,
                // so the reference is a separate contiguous output (not the strided one above).
                auto d_place = upload(in, stream);
                auto d_q_place = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_place.data(), 0, bytes, stream);
                kernels::hc_down_silu(as<float>(d_place.data()), low_rank, as<float>(d_place.data()), low_rank, 0.25f,
                                      T, stream.get(), {d_q_place.data(), low_rank});
                auto d_place_ref = must(gpu::DeviceBuffer::create(0, size_t(T * low_rank) * sizeof(float)));
                auto d_place_q_ref = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_place_q_ref.data(), 0, bytes, stream);
                kernels::hc_down_silu(as<float>(d_in.data()), low_rank, as<float>(d_place_ref.data()), low_rank, 0.25f,
                                      T, stream.get());
                kernels::quantize_row_q8_1(as<float>(d_place_ref.data()), d_place_q_ref.data(), low_rank, low_rank,
                                           padded(low_rank), T, stream.get());
                CHECK(download<float>(d_place, size_t(T * low_rank), stream) ==
                      download<float>(d_place_ref, size_t(T * low_rank), stream));
                check_q8_1(d_q_place, d_place_q_ref, bytes, stream);
            }
        }
    }

    SUBCASE("hc_pre_gated") {
        for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
            CAPTURE(T);
            constexpr int64_t n_embd = 2048, hc = 4;
            auto xn = random_floats(size_t(T * hc * n_embd), uint64_t(710 + T));
            auto gate = random_floats(size_t(T * hc * n_embd), uint64_t(720 + T));
            auto d_xn = upload(xn, stream);
            auto d_gate = upload(gate, stream);
            const size_t bytes = kernels::q8_1_bytes(n_embd, T);

            auto d_out_fused = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
            auto d_q_fused = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_fused.data(), 0, bytes, stream);
            kernels::hc_pre_gated(as<float>(d_xn.data()), as<float>(d_gate.data()), as<float>(d_out_fused.data()),
                                  n_embd, hc, T, stream.get(), {d_q_fused.data(), n_embd});

            auto d_out_ref = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
            kernels::hc_pre_gated(as<float>(d_xn.data()), as<float>(d_gate.data()), as<float>(d_out_ref.data()), n_embd,
                                  hc, T, stream.get());
            auto d_q_ref = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_ref.data(), 0, bytes, stream);
            kernels::quantize_row_q8_1(as<float>(d_out_ref.data()), d_q_ref.data(), n_embd, n_embd, padded(n_embd), T,
                                       stream.get());

            CHECK(download<float>(d_out_fused, size_t(T * n_embd), stream) ==
                  download<float>(d_out_ref, size_t(T * n_embd), stream));
            check_q8_1(d_q_fused, d_q_ref, bytes, stream);
        }
    }

    SUBCASE("hc_post_rms_norm") {
        for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
            CAPTURE(T);
            constexpr int64_t n_embd = 2048, hc = 4;
            const size_t res_n = size_t(T * hc * n_embd);
            auto residual = random_floats(res_n, uint64_t(730 + T));
            auto block_out = random_floats(size_t(T * n_embd), uint64_t(740 + T));
            auto inject = random_floats(size_t(T * (hc + 4)), uint64_t(750 + T));
            auto gamma = random_floats(size_t(hc * n_embd), uint64_t(760 + T));
            auto d_blk = upload(block_out, stream);
            auto d_inj = upload(inject, stream);
            auto d_gamma = upload(gamma, stream);
            const size_t bytes = kernels::q8_1_bytes(hc * n_embd, T);

            auto d_res_fused = upload(residual, stream);
            auto d_xn_fused = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
            auto d_q_fused = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_fused.data(), 0, bytes, stream);
            kernels::hc_post_rms_norm(as<float>(d_res_fused.data()), as<float>(d_blk.data()),
                                      as<float>(d_inj.data()) + hc, hc + 4, 0.25f, as<float>(d_gamma.data()), kRmsEps,
                                      as<float>(d_xn_fused.data()), n_embd, hc, T, stream.get(), nullptr,
                                      {d_q_fused.data(), hc * n_embd});

            auto d_res_ref = upload(residual, stream);
            auto d_xn_ref = must(gpu::DeviceBuffer::create(0, res_n * sizeof(float)));
            kernels::hc_post_rms_norm(as<float>(d_res_ref.data()), as<float>(d_blk.data()),
                                      as<float>(d_inj.data()) + hc, hc + 4, 0.25f, as<float>(d_gamma.data()), kRmsEps,
                                      as<float>(d_xn_ref.data()), n_embd, hc, T, stream.get());
            auto d_q_ref = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_ref.data(), 0, bytes, stream);
            kernels::quantize_row_q8_1(as<float>(d_xn_ref.data()), d_q_ref.data(), hc * n_embd, hc * n_embd,
                                       padded(hc * n_embd), T, stream.get());

            CHECK(download<float>(d_xn_fused, res_n, stream) == download<float>(d_xn_ref, res_n, stream));
            CHECK(download<float>(d_res_fused, res_n, stream) == download<float>(d_res_ref, res_n, stream));
            check_q8_1(d_q_fused, d_q_ref, bytes, stream);
        }
    }
}

TEST_CASE("swiglu, sigmoid_mul and rms_norm q8_1 copies are bit-identical to quantize_row_q8_1") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("swiglu separate and merged") {
        for (const float clamp : {0.0f, 0.25f}) {
            for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
                CAPTURE(clamp);
                CAPTURE(T);
                constexpr int64_t row = 512;
                auto gate = random_floats(size_t(T * row), uint64_t(800 + T));
                auto up = random_floats(size_t(T * row), uint64_t(810 + T));
                auto gate_up = random_floats(size_t(T * 2 * row), uint64_t(820 + T));
                const size_t bytes = kernels::q8_1_bytes(row, T);
                auto d_gate = upload(gate, stream);
                auto d_up = upload(up, stream);
                auto d_gate_up = upload(gate_up, stream);

                auto d_out_f = must(gpu::DeviceBuffer::create(0, size_t(T * row) * sizeof(float)));
                auto d_q_f = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_f.data(), 0, bytes, stream);
                kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()),
                             as<float>(d_out_f.data()), T, row, stream.get(), clamp, {d_q_f.data(), row});
                auto d_out_r = must(gpu::DeviceBuffer::create(0, size_t(T * row) * sizeof(float)));
                kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()),
                             as<float>(d_out_r.data()), T, row, stream.get(), clamp);
                auto d_q_r = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_r.data(), 0, bytes, stream);
                kernels::quantize_row_q8_1(as<float>(d_out_r.data()), d_q_r.data(), row, row, padded(row), T,
                                           stream.get());
                CHECK(download<float>(d_out_f, size_t(T * row), stream) ==
                      download<float>(d_out_r, size_t(T * row), stream));
                check_q8_1(d_q_f, d_q_r, bytes, stream);

                auto d_out_mf = must(gpu::DeviceBuffer::create(0, size_t(T * row) * sizeof(float)));
                auto d_q_mf = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_mf.data(), 0, bytes, stream);
                kernels::glu(kernels::GluAct::Silu, as<float>(d_gate_up.data()), as<float>(d_out_mf.data()), T, row,
                             stream.get(), clamp, {d_q_mf.data(), row});
                auto d_out_mr = must(gpu::DeviceBuffer::create(0, size_t(T * row) * sizeof(float)));
                kernels::glu(kernels::GluAct::Silu, as<float>(d_gate_up.data()), as<float>(d_out_mr.data()), T, row,
                             stream.get(), clamp);
                auto d_q_mr = must(gpu::DeviceBuffer::create(0, bytes));
                gpu::memset_async(d_q_mr.data(), 0, bytes, stream);
                kernels::quantize_row_q8_1(as<float>(d_out_mr.data()), d_q_mr.data(), row, row, padded(row), T,
                                           stream.get());
                CHECK(download<float>(d_out_mf, size_t(T * row), stream) ==
                      download<float>(d_out_mr, size_t(T * row), stream));
                check_q8_1(d_q_mf, d_q_mr, bytes, stream);
            }
        }
    }

    SUBCASE("sigmoid_mul flat and strided") {
        for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
            CAPTURE(T);
            constexpr int64_t n_head = 16, head_dim = 256;
            const int64_t n = T * n_head * head_dim;
            auto x = random_floats(size_t(n), uint64_t(830 + T));
            auto gate = random_floats(size_t(n), uint64_t(840 + T));
            auto gate_strided = random_floats(size_t(T * n_head * 2 * head_dim), uint64_t(850 + T));
            const size_t bytes = kernels::q8_1_bytes(n_head * head_dim, T);
            auto d_x = upload(x, stream);
            auto d_gate = upload(gate, stream);
            auto d_gate_strided = upload(gate_strided, stream);

            auto d_out_f = must(gpu::DeviceBuffer::create(0, size_t(n) * sizeof(float)));
            auto d_q_f = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_f.data(), 0, bytes, stream);
            kernels::sigmoid_mul(as<float>(d_x.data()), as<float>(d_gate.data()), as<float>(d_out_f.data()), n,
                                 stream.get(), {d_q_f.data(), n_head * head_dim});
            auto d_out_r = must(gpu::DeviceBuffer::create(0, size_t(n) * sizeof(float)));
            kernels::sigmoid_mul(as<float>(d_x.data()), as<float>(d_gate.data()), as<float>(d_out_r.data()), n,
                                 stream.get());
            auto d_q_r = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_r.data(), 0, bytes, stream);
            kernels::quantize_row_q8_1(as<float>(d_out_r.data()), d_q_r.data(), n_head * head_dim, n_head * head_dim,
                                       padded(n_head * head_dim), T, stream.get());
            CHECK(download<float>(d_out_f, size_t(n), stream) == download<float>(d_out_r, size_t(n), stream));
            check_q8_1(d_q_f, d_q_r, bytes, stream);

            auto d_out_sf = must(gpu::DeviceBuffer::create(0, size_t(n) * sizeof(float)));
            auto d_q_sf = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_sf.data(), 0, bytes, stream);
            kernels::sigmoid_mul(as<float>(d_x.data()), as<float>(d_gate_strided.data()) + head_dim,
                                 as<float>(d_out_sf.data()), T * n_head, head_dim, 2 * head_dim, stream.get(),
                                 {d_q_sf.data(), n_head * head_dim});
            auto d_out_sr = must(gpu::DeviceBuffer::create(0, size_t(n) * sizeof(float)));
            kernels::sigmoid_mul(as<float>(d_x.data()), as<float>(d_gate_strided.data()) + head_dim,
                                 as<float>(d_out_sr.data()), T * n_head, head_dim, 2 * head_dim, stream.get());
            auto d_q_sr = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_sr.data(), 0, bytes, stream);
            kernels::quantize_row_q8_1(as<float>(d_out_sr.data()), d_q_sr.data(), n_head * head_dim, n_head * head_dim,
                                       padded(n_head * head_dim), T, stream.get());
            CHECK(download<float>(d_out_sf, size_t(n), stream) == download<float>(d_out_sr, size_t(n), stream));
            check_q8_1(d_q_sf, d_q_sr, bytes, stream);
        }
    }

    SUBCASE("rms_norm grouped and gated") {
        struct Case {
            int64_t n_rows, ncols, group_rows, n_in;
        };
        // 4-stream residual rows and the GDN out norm (32 heads of 128), at T = 1, 2, 4.
        for (const Case c : {Case{4, 2048, 4, 8192}, Case{8, 2048, 4, 8192}, Case{16, 2048, 4, 8192},
                             Case{32, 128, 32, 4096}, Case{64, 128, 32, 4096}, Case{128, 128, 32, 4096},
                             Case{4, 32, 4, 128}, Case{8, 32, 4, 128}}) {
            CAPTURE(c.n_rows);
            CAPTURE(c.ncols);
            const size_t n = size_t(c.n_rows * c.ncols);
            const size_t bytes = kernels::q8_1_bytes(c.n_in, c.n_rows / c.group_rows);
            auto x = random_floats(n, uint64_t(860 + c.n_rows));
            auto gamma = random_floats(size_t(c.group_rows * c.ncols), uint64_t(870 + c.n_rows));
            auto gate = random_floats(n, uint64_t(880 + c.n_rows));
            auto d_x = upload(x, stream);
            auto d_gamma = upload(gamma, stream);
            auto d_gate = upload(gate, stream);

            kernels::RmsNormEpilogue ep{};
            ep.group_rows = c.group_rows;
            ep.gate = as<float>(d_gate.data());

            auto d_out_f = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
            auto d_q_f = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_f.data(), 0, bytes, stream);
            kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_out_f.data()), c.n_rows,
                              c.ncols, c.group_rows, kRmsEps, ep, stream.get(), {d_q_f.data(), c.n_in});
            auto d_out_r = must(gpu::DeviceBuffer::create(0, n * sizeof(float)));
            kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_out_r.data()), c.n_rows,
                              c.ncols, c.group_rows, kRmsEps, ep, stream.get());
            auto d_q_r = must(gpu::DeviceBuffer::create(0, bytes));
            gpu::memset_async(d_q_r.data(), 0, bytes, stream);
            kernels::quantize_row_q8_1(as<float>(d_out_r.data()), d_q_r.data(), c.n_in, c.n_in, padded(c.n_in),
                                       c.n_rows / c.group_rows, stream.get());
            CHECK(download<float>(d_out_f, n, stream) == download<float>(d_out_r, n, stream));
            check_q8_1(d_q_f, d_q_r, bytes, stream);
        }
    }
}

TEST_CASE("a marked-filled q8_1 copy gives the same matmul, pair and ids results as the consumer's own quantize") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        int64_t n_in, n_tokens;
    };
    for (const Case c : {Case{2048, 1}, Case{2048, 2}, Case{2048, 4}, Case{1024, 1}, Case{512, 8}}) {
        CAPTURE(c.n_in);
        CAPTURE(c.n_tokens);
        constexpr int64_t n_out = 384, n_matrices = 16;
        constexpr int n_routes = 1;
        const std::vector<uint8_t> q = random_q8_0(n_matrices * n_out, c.n_in, uint64_t(c.n_in * 7));
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), stream);
        const uint64_t row_bytes = q.size() / size_t(n_matrices * n_out);
        const kernels::WeightView w0{wd.data(), QuantType::Q8_0, c.n_in, n_out, row_bytes};
        const kernels::WeightView w1{static_cast<const char*>(wd.data()) + row_bytes * n_out, QuantType::Q8_0, c.n_in,
                                     n_out, row_bytes};

        const std::vector<float> x = test::random_floats(size_t(c.n_tokens * c.n_in), uint64_t(c.n_tokens + 900));
        std::mt19937 rng(7);
        std::vector<int32_t> ids = test::random_ids(c.n_tokens, n_matrices, n_routes, rng);
        const size_t y = size_t(c.n_tokens * n_out);
        const size_t ws_bytes = std::max(
            kernels::matmul_workspace_bytes(QuantType::Q8_0, c.n_in, c.n_tokens),
            kernels::matmul_ids_workspace_bytes(QuantType::Q8_0, c.n_in, n_matrices, n_matrices, c.n_tokens, n_routes));
        const size_t q8_bytes = kernels::q8_1_bytes(c.n_in, c.n_tokens);

        // Reference: the consumers quantize their own copies.
        test::MatmulBuffers ref = test::matmul_buffers(x.size(), 3 * y, size_t(ids.size()), ws_bytes);
        gpu::copy_async(ref.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(ref.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::memset_async(ref.y.data(), 0, 3 * y * sizeof(float), stream);
        const kernels::Workspace rws{ref.ws.data(), ref.ws.bytes()};
        kernels::matmul(w0, as<float>(ref.x.data()), as<float>(ref.y.data()), c.n_tokens, rws, stream.get());
        kernels::Q8_1Activations ref_q(as<float>(ref.x.data()), nullptr, 0);
        kernels::matmul_pair(w0, w1, ref_q, as<float>(ref.y.data()) + y, as<float>(ref.y.data()) + 2 * y, c.n_tokens,
                             rws, stream.get());

        // Filled: the producer's own quantize bytes are marked filled; the consumers must not rewrite them.
        test::MatmulBuffers got = test::matmul_buffers(x.size(), 3 * y, size_t(ids.size()), ws_bytes);
        gpu::DeviceBuffer q8 = must(gpu::DeviceBuffer::create(0, q8_bytes));
        gpu::copy_async(got.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(got.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::memset_async(got.y.data(), 0, 3 * y * sizeof(float), stream);
        gpu::memset_async(q8.data(), 0, q8_bytes, stream);
        kernels::quantize_row_q8_1(as<float>(got.x.data()), q8.data(), c.n_in, c.n_in, padded(c.n_in), c.n_tokens,
                                   stream.get());
        const kernels::Workspace gws{got.ws.data(), got.ws.bytes()};
        kernels::Q8_1Activations q0(as<float>(got.x.data()), q8.data(), q8_bytes);
        q0.set_filled_mmvq({q8.data(), c.n_in}, c.n_tokens);
        kernels::matmul(w0, q0, as<float>(got.y.data()), c.n_tokens, gws, stream.get());
        kernels::Q8_1Activations q1(as<float>(got.x.data()), q8.data(), q8_bytes);
        q1.set_filled_mmvq({q8.data(), c.n_in}, c.n_tokens);
        kernels::matmul_pair(w0, w1, q1, as<float>(got.y.data()) + y, as<float>(got.y.data()) + 2 * y, c.n_tokens, gws,
                             stream.get());

        for (size_t part = 0; part < 3; ++part) {
            std::vector<float> a(y), b(y);
            gpu::copy_async(a.data(), as<float>(ref.y.data()) + part * y, y * sizeof(float), stream);
            gpu::copy_async(b.data(), as<float>(got.y.data()) + part * y, y * sizeof(float), stream);
            stream.sync();
            CHECK(std::equal(a.begin(), a.end(), b.begin()));
        }

        // The unfilled mode: the same object with an empty buffer quantizes on first use.
        test::MatmulBuffers empty = test::matmul_buffers(x.size(), y, 0, ws_bytes);
        gpu::copy_async(empty.x.data(), x.data(), x.size() * sizeof(float), stream);
        kernels::Q8_1Activations e(as<float>(empty.x.data()), q8.data(), q8_bytes);
        kernels::matmul(w0, e, as<float>(empty.y.data()), c.n_tokens, {empty.ws.data(), empty.ws.bytes()},
                        stream.get());
        std::vector<float> a(y), b(y);
        gpu::copy_async(a.data(), as<float>(ref.y.data()), y * sizeof(float), stream);
        gpu::copy_async(b.data(), as<float>(empty.y.data()), y * sizeof(float), stream);
        stream.sync();
        CHECK(std::equal(a.begin(), a.end(), b.begin()));
    }

    SUBCASE("matmul_ids shares the mmvq layout") {
        constexpr int64_t n_in = 512, n_out = 2048, n_matrices = 16, n_tokens = 8;
        constexpr int n_routes = 1;
        const std::vector<uint8_t> q = random_q8_0(n_matrices * n_out, n_in, 99);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), stream);
        const uint64_t row_bytes = q.size() / size_t(n_matrices * n_out);
        const kernels::BankView bank{wd.data(), QuantType::Q8_0, n_in, n_out, row_bytes, row_bytes * n_out, n_matrices};
        const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), 901);
        std::mt19937 rng(7);
        std::vector<int32_t> ids = test::random_ids(n_tokens, n_matrices, n_routes, rng);
        const size_t y = size_t(n_tokens * n_routes * n_out);
        const size_t ws_bytes =
            kernels::matmul_ids_workspace_bytes(QuantType::Q8_0, n_in, n_matrices, n_matrices, n_tokens, n_routes);
        const size_t q8_bytes = kernels::q8_1_bytes(n_in, n_tokens);

        test::MatmulBuffers ref = test::matmul_buffers(x.size(), y, ids.size(), ws_bytes);
        gpu::copy_async(ref.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(ref.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        kernels::matmul_ids(bank, n_matrices, as<float>(ref.x.data()), as<int32_t>(ref.ids.data()), n_tokens, n_routes,
                            as<float>(ref.y.data()), {ref.ws.data(), ref.ws.bytes()}, stream.get());

        test::MatmulBuffers got = test::matmul_buffers(x.size(), y, ids.size(), ws_bytes);
        gpu::DeviceBuffer q8 = must(gpu::DeviceBuffer::create(0, q8_bytes));
        gpu::copy_async(got.x.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(got.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::memset_async(q8.data(), 0, q8_bytes, stream);
        kernels::quantize_row_q8_1(as<float>(got.x.data()), q8.data(), n_in, n_in, padded(n_in), n_tokens,
                                   stream.get());
        kernels::Q8_1Activations qx(as<float>(got.x.data()), q8.data(), q8_bytes);
        qx.set_filled_mmvq({q8.data(), n_in}, n_tokens);
        kernels::matmul_ids(bank, n_matrices, qx, as<int32_t>(got.ids.data()), n_tokens, n_routes,
                            as<float>(got.y.data()), {got.ws.data(), got.ws.bytes()}, stream.get());

        CHECK(download<float>(ref.y, y, stream) == download<float>(got.y, y, stream));
    }
}

TEST_CASE("rms_norm_pair matches two rms_norm calls bit-identically") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("GDN q/k L2 shape: grouped, strided, scale-only") {
        for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
            CAPTURE(T);
            constexpr int64_t n_k_head = 16, state = 128, key_dim = n_k_head * state;
            constexpr int64_t conv_dim = 2 * key_dim + 4096;
            const int64_t n_rows = T * n_k_head;
            auto conv = random_floats(size_t(T * conv_dim), uint64_t(1000 + T));
            auto d_conv = upload(conv, stream);
            auto d_q = must(gpu::DeviceBuffer::create(0, size_t(n_rows * state) * sizeof(float)));
            auto d_k = must(gpu::DeviceBuffer::create(0, size_t(n_rows * state) * sizeof(float)));
            auto d_q_ref = must(gpu::DeviceBuffer::create(0, size_t(n_rows * state) * sizeof(float)));
            auto d_k_ref = must(gpu::DeviceBuffer::create(0, size_t(n_rows * state) * sizeof(float)));

            kernels::RmsNormEpilogue ep{};
            ep.scale = 1.0f / std::sqrt(float(state));
            ep.group_rows = n_k_head;
            ep.x_group_stride = conv_dim;
            const float eps = 1e-6f / float(state);
            kernels::rms_norm_pair(as<float>(d_conv.data()), as<float>(d_conv.data()) + key_dim, nullptr,
                                   as<float>(d_q.data()), as<float>(d_k.data()), n_rows, state, 0, eps, ep,
                                   stream.get());
            kernels::rms_norm(as<float>(d_conv.data()), nullptr, as<float>(d_q_ref.data()), n_rows, state, 0, eps, ep,
                              stream.get());
            kernels::rms_norm(as<float>(d_conv.data()) + key_dim, nullptr, as<float>(d_k_ref.data()), n_rows, state, 0,
                              eps, ep, stream.get());
            CHECK(download<float>(d_q, size_t(n_rows * state), stream) ==
                  download<float>(d_q_ref, size_t(n_rows * state), stream));
            CHECK(download<float>(d_k, size_t(n_rows * state), stream) ==
                  download<float>(d_k_ref, size_t(n_rows * state), stream));
        }
    }

    SUBCASE("plain rows with gamma") {
        for (int64_t T : {int64_t(1), int64_t(2), int64_t(4)}) {
            CAPTURE(T);
            constexpr int64_t n_embd = 2048, hc = 4;
            const int64_t n_rows = T * hc;
            auto x0 = random_floats(size_t(n_rows * n_embd), uint64_t(1010 + T));
            auto x1 = random_floats(size_t(n_rows * n_embd), uint64_t(1020 + T));
            auto gamma = random_floats(size_t(n_embd), uint64_t(1030 + T));
            auto d_x0 = upload(x0, stream);
            auto d_x1 = upload(x1, stream);
            auto d_gamma = upload(gamma, stream);
            auto d_o0 = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_embd) * sizeof(float)));
            auto d_o1 = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_embd) * sizeof(float)));
            auto d_o0r = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_embd) * sizeof(float)));
            auto d_o1r = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_embd) * sizeof(float)));

            kernels::rms_norm_pair(as<float>(d_x0.data()), as<float>(d_x1.data()), as<float>(d_gamma.data()),
                                   as<float>(d_o0.data()), as<float>(d_o1.data()), n_rows, n_embd, 1, kRmsEps,
                                   kernels::RmsNormEpilogue{}, stream.get());
            kernels::rms_norm(as<float>(d_x0.data()), as<float>(d_gamma.data()), as<float>(d_o0r.data()), n_rows,
                              n_embd, 1, kRmsEps, stream.get());
            kernels::rms_norm(as<float>(d_x1.data()), as<float>(d_gamma.data()), as<float>(d_o1r.data()), n_rows,
                              n_embd, 1, kRmsEps, stream.get());
            CHECK(download<float>(d_o0, size_t(n_rows * n_embd), stream) ==
                  download<float>(d_o0r, size_t(n_rows * n_embd), stream));
            CHECK(download<float>(d_o1, size_t(n_rows * n_embd), stream) ==
                  download<float>(d_o1r, size_t(n_rows * n_embd), stream));
        }
    }
}
