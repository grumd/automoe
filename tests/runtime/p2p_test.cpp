#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/norm.h"
#include "kernels/comm.h"
#include "runtime/p2p.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <doctest.h>
#include <vector>

namespace {

bool have_two_p2p_gpus() {
    auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2)
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

} // namespace

TEST_CASE("TpComm: LL and staged all-reduce bit-exact across 2 GPUs") {
    if (!have_two_p2p_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto comm_res = am::TpComm::create(devs, 4500000);
    REQUIRE(comm_res.ok());
    const am::TpComm& comm = comm_res.value();

    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    // LL path (<= 65536): the sum lands in place, so three rounds compound.
    for (int64_t n : {int64_t(2048), int64_t(16384), int64_t(65536)}) {
        const size_t un = size_t(n);
        std::vector<float> h0(un), h1(un);
        for (int64_t i = 0; i < n; ++i) {
            h0[size_t(i)] = float((i * 17) % 1000 - 500) * 0.01f;
            h1[size_t(i)] = float((i * 31) % 1000 - 500) * 0.01f;
        }
        auto d0 = am::gpu::DeviceBuffer::create(0, un * sizeof(float)).value();
        auto d1 = am::gpu::DeviceBuffer::create(1, un * sizeof(float)).value();
        am::gpu::copy_async(d0.data(), h0.data(), un * sizeof(float), s0);
        am::gpu::copy_async(d1.data(), h1.data(), un * sizeof(float), s1);

        for (int iter = 0; iter < 3; ++iter) {
            am::gpu::set_device(0);
            CHECK(comm.reduce_f32(0, static_cast<float*>(d0.data()), n, s0.get()) == nullptr);
            am::gpu::set_device(1);
            CHECK(comm.reduce_f32(1, static_cast<float*>(d1.data()), n, s1.get()) == nullptr);
        }

        std::vector<float> out0(un), out1(un);
        am::gpu::copy_async(out0.data(), d0.data(), un * sizeof(float), s0);
        am::gpu::copy_async(out1.data(), d1.data(), un * sizeof(float), s1);
        s0.sync();
        s1.sync();

        for (int64_t i = 0; i < n; ++i) {
            // After 3 rounds: (a+b) -> 2(a+b) -> 4(a+b)
            const float expected = 4.0f * (h0[size_t(i)] + h1[size_t(i)]);
            CHECK(out0[size_t(i)] == out1[size_t(i)]);
            CHECK(out0[size_t(i)] == doctest::Approx(expected).epsilon(1e-6f));
        }
    }

    // Staged path (> 65536): narrows to FP16 on the wire and rounds local `x` to the same FP16 values so both ranks
    // compute bit-identical FP32 sums within FP16 accuracy. Two rounds exercise both parity slots.
    for (int64_t n : {int64_t(100003), int64_t(4500000)}) {
        const size_t un = size_t(n);
        std::vector<float> h0(un), h1(un);
        for (int64_t i = 0; i < n; ++i) {
            h0[size_t(i)] = float((i * 17) % 1000 - 500) * 0.01f;
            h1[size_t(i)] = float((i * 31) % 1000 - 500) * 0.01f;
        }
        auto d0 = am::gpu::DeviceBuffer::create(0, un * sizeof(float)).value();
        auto d1 = am::gpu::DeviceBuffer::create(1, un * sizeof(float)).value();
        for (int iter = 0; iter < 2; ++iter) {
            am::gpu::copy_async(d0.data(), h0.data(), un * sizeof(float), s0);
            am::gpu::copy_async(d1.data(), h1.data(), un * sizeof(float), s1);
            s0.sync();
            s1.sync();

            am::gpu::set_device(0);
            const uint16_t* stage0 = comm.reduce_f32(0, static_cast<float*>(d0.data()), n, s0.get());
            am::gpu::set_device(1);
            const uint16_t* stage1 = comm.reduce_f32(1, static_cast<float*>(d1.data()), n, s1.get());
            REQUIRE(stage0 != nullptr);
            REQUIRE(stage1 != nullptr);

            am::gpu::set_device(0);
            am::kernels::comm_add_f16_inplace(static_cast<float*>(d0.data()), stage0, n, s0.get());
            am::gpu::set_device(1);
            am::kernels::comm_add_f16_inplace(static_cast<float*>(d1.data()), stage1, n, s1.get());

            std::vector<float> out0(un), out1(un);
            am::gpu::copy_async(out0.data(), d0.data(), un * sizeof(float), s0);
            am::gpu::copy_async(out1.data(), d1.data(), un * sizeof(float), s1);
            s0.sync();
            s1.sync();

            double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                CHECK(out0[size_t(i)] == out1[size_t(i)]); // bit-identical across both GPUs
                const double want = double(h0[size_t(i)]) + double(h1[size_t(i)]);
                const double diff = std::abs(double(out0[size_t(i)]) - want);
                err2 += diff * diff;
                ref2 += want * want;
                max_abs = std::max(max_abs, diff);
            }
            const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-30));
            CHECK(rel_rms < 5e-4);
            CHECK(max_abs < 1e-2);
        }
    }
}

TEST_CASE("TpComm: LL all-reduce and logits gather inside CUDA graphs") {
    if (!have_two_p2p_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto comm_res = am::TpComm::create(devs);
    REQUIRE(comm_res.ok());
    am::TpComm& comm = comm_res.value();

    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    constexpr int64_t n_embd = 2048;
    constexpr int64_t n_rows = 2;
    constexpr int64_t full_vocab = 1024;
    constexpr int64_t half_vocab = 512;

    auto x0 = am::gpu::DeviceBuffer::create(0, n_embd * sizeof(float)).value();
    auto x1 = am::gpu::DeviceBuffer::create(1, n_embd * sizeof(float)).value();
    auto loc0 = am::gpu::DeviceBuffer::create(0, n_rows * half_vocab * sizeof(float)).value();
    auto loc1 = am::gpu::DeviceBuffer::create(1, n_rows * half_vocab * sizeof(float)).value();
    auto full0 = am::gpu::DeviceBuffer::create(0, n_rows * full_vocab * sizeof(float)).value();
    comm.set_rank0_logits(static_cast<float*>(full0.data()));

    // Capture 80 all-reduces + 1 logits gather per graph (exact decode step shape).
    am::gpu::set_device(0);
    am::gpu::Graph::begin_capture(s0);
    for (int i = 0; i < 80; ++i)
        comm.reduce_f32(0, static_cast<float*>(x0.data()), n_embd, s0.get());
    comm.gather_logits_f32(0, static_cast<const float*>(loc0.data()), n_rows, half_vocab, 0, full_vocab, s0.get());
    auto g0 = am::gpu::Graph::end_capture(s0).value();

    am::gpu::set_device(1);
    am::gpu::Graph::begin_capture(s1);
    for (int i = 0; i < 80; ++i)
        comm.reduce_f32(1, static_cast<float*>(x1.data()), n_embd, s1.get());
    comm.gather_logits_f32(1, static_cast<const float*>(loc1.data()), n_rows, half_vocab, half_vocab, full_vocab,
                           s1.get());
    auto g1 = am::gpu::Graph::end_capture(s1).value();

    // Replay 10 times, checking correctness and measuring latency.
    std::vector<float> h_loc0(n_rows * half_vocab), h_loc1(n_rows * half_vocab);
    for (int64_t i = 0; i < n_rows * half_vocab; ++i) {
        h_loc0[size_t(i)] = float(i) + 1.0f;
        h_loc1[size_t(i)] = float(i) + 10000.0f;
    }
    am::gpu::copy_async(loc0.data(), h_loc0.data(), h_loc0.size() * sizeof(float), s0);
    am::gpu::copy_async(loc1.data(), h_loc1.data(), h_loc1.size() * sizeof(float), s1);
    am::gpu::memset_async(x0.data(), 0, n_embd * sizeof(float), s0);
    am::gpu::memset_async(x1.data(), 0, n_embd * sizeof(float), s1);
    s0.sync();
    s1.sync();

    const am::Stopwatch sw;
    for (int r = 0; r < 10; ++r) {
        am::gpu::set_device(0);
        g0.launch(s0, uint64_t(r + 1));
        am::gpu::set_device(1);
        g1.launch(s1, uint64_t(r + 1));
        s0.sync();
        s1.sync();
    }
    const double us_per_ar = (sw.elapsed_ms() * 1000.0) / (10.0 * 80.0);
    std::printf("p2p_multigpu: 80x LL all-reduce (2048 f32) + logits gather in CUDA graphs: %.2f us/allreduce\n",
                us_per_ar);

    std::vector<float> out_full(n_rows * full_vocab);
    am::gpu::copy_async(out_full.data(), full0.data(), out_full.size() * sizeof(float), s0);
    s0.sync();
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < half_vocab; ++c) {
            CHECK(out_full[size_t(r * full_vocab + c)] == h_loc0[size_t(r * half_vocab + c)]);
            CHECK(out_full[size_t(r * full_vocab + half_vocab + c)] == h_loc1[size_t(r * half_vocab + c)]);
        }
    }
}

TEST_CASE("TpComm::all_reduce_f32 chunks across stage_elems boundaries") {
    if (!have_two_p2p_gpus())
        return;

    constexpr int64_t stage_elems = 100000; // > kLlSlotLines so every chunk uses the staged path
    constexpr int64_t n_elems = 350000;     // 4 chunks -> exercises 2-slot parity wraparound
    const std::array<int, 2> devs = {0, 1};
    auto comm_res = am::TpComm::create(devs, stage_elems);
    REQUIRE(comm_res.ok());
    am::TpComm& comm = comm_res.value();

    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();
    auto d0 = am::gpu::DeviceBuffer::create(0, size_t(n_elems) * sizeof(float)).value();
    auto d1 = am::gpu::DeviceBuffer::create(1, size_t(n_elems) * sizeof(float)).value();

    std::vector<float> h0(static_cast<size_t>(n_elems));
    std::vector<float> h1(static_cast<size_t>(n_elems));
    for (int64_t i = 0; i < n_elems; ++i) {
        h0[size_t(i)] = float((i % 97) - 48) * 0.25f;
        h1[size_t(i)] = float((i % 89) - 44) * 0.5f;
    }
    am::gpu::copy_async(d0.data(), h0.data(), h0.size() * sizeof(float), s0);
    am::gpu::copy_async(d1.data(), h1.data(), h1.size() * sizeof(float), s1);
    s0.sync();
    s1.sync();

    am::gpu::set_device(0);
    comm.all_reduce_f32(0, static_cast<float*>(d0.data()), n_elems, s0.get());
    am::gpu::set_device(1);
    comm.all_reduce_f32(1, static_cast<float*>(d1.data()), n_elems, s1.get());

    std::vector<float> out0(static_cast<size_t>(n_elems));
    std::vector<float> out1(static_cast<size_t>(n_elems));
    am::gpu::copy_async(out0.data(), d0.data(), out0.size() * sizeof(float), s0);
    am::gpu::copy_async(out1.data(), d1.data(), out1.size() * sizeof(float), s1);
    s0.sync();
    s1.sync();

    for (int64_t i = 0; i < n_elems; ++i) {
        const float want = h0[size_t(i)] + h1[size_t(i)];
        REQUIRE(out0[size_t(i)] == want);
        REQUIRE(out1[size_t(i)] == want);
    }
}

TEST_CASE("TpComm: fused LL all-reduce + RMS norm matches separate kernels") {
    if (!have_two_p2p_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = am::TpComm::create(devs).value();
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();
    cudaStream_t st[2] = {s0.get(), s1.get()};

    // Fused one-row RMS norm: bit-identical to all_reduce_f32 + rms_norm for vec and scalar row widths.
    for (int64_t ncols : {int64_t(768), int64_t(2048), int64_t(2051)}) {
        const size_t n = size_t(ncols);
        std::vector<float> h0(n), h1(n), gamma(n);
        for (size_t i = 0; i < n; ++i) {
            h0[i] = float(int(i % 37) - 18) * 0.125f;
            h1[i] = float(int(i % 29) - 14) * 0.25f;
            gamma[i] = 0.5f + float(i % 13) * 0.03125f;
        }
        auto x0 = am::gpu::DeviceBuffer::create(0, n * sizeof(float)).value();
        auto x1 = am::gpu::DeviceBuffer::create(1, n * sizeof(float)).value();
        auto g0 = am::gpu::DeviceBuffer::create(0, n * sizeof(float)).value();
        auto g1 = am::gpu::DeviceBuffer::create(1, n * sizeof(float)).value();
        am::gpu::copy_async(x0.data(), h0.data(), n * sizeof(float), s0);
        am::gpu::copy_async(x1.data(), h1.data(), n * sizeof(float), s1);
        am::gpu::copy_async(g0.data(), gamma.data(), n * sizeof(float), s0);
        am::gpu::copy_async(g1.data(), gamma.data(), n * sizeof(float), s1);
        s0.sync();
        s1.sync();

        // Reference: separate all-reduce and RMS norm.
        am::gpu::set_device(0);
        comm.all_reduce_f32(0, static_cast<float*>(x0.data()), ncols, st[0]);
        am::gpu::set_device(1);
        comm.all_reduce_f32(1, static_cast<float*>(x1.data()), ncols, st[1]);
        am::gpu::set_device(0);
        am::kernels::rms_norm(static_cast<const float*>(x0.data()), static_cast<const float*>(g0.data()),
                              static_cast<float*>(x0.data()), 1, ncols, 1, 1e-5f, st[0]);
        am::gpu::set_device(1);
        am::kernels::rms_norm(static_cast<const float*>(x1.data()), static_cast<const float*>(g1.data()),
                              static_cast<float*>(x1.data()), 1, ncols, 1, 1e-5f, st[1]);
        std::vector<float> ref0(n), ref1(n);
        am::gpu::copy_async(ref0.data(), x0.data(), n * sizeof(float), s0);
        am::gpu::copy_async(ref1.data(), x1.data(), n * sizeof(float), s1);

        // Fused: same inputs, one LL kernel.
        am::gpu::copy_async(x0.data(), h0.data(), n * sizeof(float), s0);
        am::gpu::copy_async(x1.data(), h1.data(), n * sizeof(float), s1);
        am::gpu::set_device(0);
        comm.all_reduce_f32_rms_norm(0, static_cast<float*>(x0.data()), static_cast<const float*>(g0.data()), 1, ncols,
                                     1, 1e-5f, st[0]);
        am::gpu::set_device(1);
        comm.all_reduce_f32_rms_norm(1, static_cast<float*>(x1.data()), static_cast<const float*>(g1.data()), 1, ncols,
                                     1, 1e-5f, st[1]);
        std::vector<float> got0(n), got1(n);
        am::gpu::copy_async(got0.data(), x0.data(), n * sizeof(float), s0);
        am::gpu::copy_async(got1.data(), x1.data(), n * sizeof(float), s1);
        s0.sync();
        s1.sync();
        for (size_t i = 0; i < n; ++i) {
            CHECK(got0[i] == ref0[i]);
            CHECK(got1[i] == ref1[i]);
        }
    }
}
