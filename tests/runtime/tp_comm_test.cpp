#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/comm.h"
#include "kernels/norm.h"
#include "runtime/tp_comm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <vector>

namespace {

bool have_two_gpus() {
    auto devs = am::gpu::list_devices();
    return devs && devs.value().size() >= 2;
}

bool have_two_p2p_gpus() {
    if (!have_two_gpus())
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

std::vector<am::CommMode> available_comm_modes() {
    if (have_two_p2p_gpus())
        return {am::CommMode::P2p, am::CommMode::Host};
    return {am::CommMode::Host};
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size())
        return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool bitwise_equal(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return a == b;
}

std::vector<float> make_pattern(int64_t n, int64_t mul, int64_t bias, float scale) {
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        out[size_t(i)] = float((i * mul + bias) % 1000 - 500) * scale;
    return out;
}

struct ModeOutputs {
    std::vector<std::vector<float>> ll_out0;
    std::vector<std::vector<float>> ll_out1;
    std::vector<float> fp16_out0;
    std::vector<float> fp16_out1;
    std::vector<float> fp32_out0;
    std::vector<float> fp32_out1;
    std::vector<float> norm1_gamma_out0;
    std::vector<float> norm1_nogamma_out0;
    std::vector<float> norm4_gamma_out0;
    std::vector<float> logits_full;
    std::vector<uint8_t> bcast_out;
};

ModeOutputs run_bit_exact_suite(am::CommMode mode) {
    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();
    ModeOutputs res;

    // 1. LL all-reduce across scalar tail, 1-CTA, and multi-CTA widths.
    {
        am::TpComm comm = am::TpComm::create(devs, {.stage_elems = 1 << 18, .mode = mode}).value();
        for (int64_t n : {int64_t(17), int64_t(2048), int64_t(16384), int64_t(65536)}) {
            const size_t un = size_t(n);
            const std::vector<float> h0 = make_pattern(n, 17, 3, 0.01f);
            const std::vector<float> h1 = make_pattern(n, 31, 7, 0.01f);
            auto d0 = am::gpu::DeviceBuffer::create(0, un * sizeof(float)).value();
            auto d1 = am::gpu::DeviceBuffer::create(1, un * sizeof(float)).value();
            am::gpu::copy_async(d0.data(), h0.data(), un * sizeof(float), s0);
            am::gpu::copy_async(d1.data(), h1.data(), un * sizeof(float), s1);

            for (int iter = 0; iter < 2; ++iter) {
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
            res.ll_out0.push_back(std::move(out0));
            res.ll_out1.push_back(std::move(out1));
        }
    }

    // 2. FP16 staged reduce_f32 + comm_add_f16_inplace.
    {
        constexpr int64_t n = 100003;
        const size_t un = size_t(n);
        am::TpComm comm = am::TpComm::create(devs, {.stage_elems = n, .mode = mode}).value();
        const std::vector<float> h0 = make_pattern(n, 17, 1, 0.01f);
        const std::vector<float> h1 = make_pattern(n, 31, 5, 0.01f);
        auto d0 = am::gpu::DeviceBuffer::create(0, un * sizeof(float)).value();
        auto d1 = am::gpu::DeviceBuffer::create(1, un * sizeof(float)).value();
        am::gpu::copy_async(d0.data(), h0.data(), un * sizeof(float), s0);
        am::gpu::copy_async(d1.data(), h1.data(), un * sizeof(float), s1);
        s0.sync();
        s1.sync();

        am::gpu::set_device(0);
        const uint16_t* st0 = comm.reduce_f32(0, static_cast<float*>(d0.data()), n, s0.get());
        am::gpu::set_device(1);
        const uint16_t* st1 = comm.reduce_f32(1, static_cast<float*>(d1.data()), n, s1.get());
        REQUIRE(st0 != nullptr);
        REQUIRE(st1 != nullptr);
        am::gpu::set_device(0);
        am::kernels::comm_add_f16_inplace(static_cast<float*>(d0.data()), st0, n, s0.get());
        am::gpu::set_device(1);
        am::kernels::comm_add_f16_inplace(static_cast<float*>(d1.data()), st1, n, s1.get());

        res.fp16_out0.resize(un);
        res.fp16_out1.resize(un);
        am::gpu::copy_async(res.fp16_out0.data(), d0.data(), un * sizeof(float), s0);
        am::gpu::copy_async(res.fp16_out1.data(), d1.data(), un * sizeof(float), s1);
        s0.sync();
        s1.sync();
    }

    // 3. Chunked exact-FP32 all_reduce_f32 (fp32_slot_elems = 100000 > ll_slot_lines).
    {
        constexpr int64_t stage_elems = 200000;
        constexpr int64_t n = 380000;
        const size_t un = size_t(n);
        am::TpComm comm = am::TpComm::create(devs, {.stage_elems = stage_elems, .mode = mode}).value();
        const std::vector<float> h0 = make_pattern(n, 13, 2, 0.03f);
        const std::vector<float> h1 = make_pattern(n, 29, 9, 0.02f);
        auto d0 = am::gpu::DeviceBuffer::create(0, un * sizeof(float)).value();
        auto d1 = am::gpu::DeviceBuffer::create(1, un * sizeof(float)).value();
        am::gpu::copy_async(d0.data(), h0.data(), un * sizeof(float), s0);
        am::gpu::copy_async(d1.data(), h1.data(), un * sizeof(float), s1);
        s0.sync();
        s1.sync();

        am::gpu::set_device(0);
        comm.all_reduce_f32(0, static_cast<float*>(d0.data()), n, s0.get());
        am::gpu::set_device(1);
        comm.all_reduce_f32(1, static_cast<float*>(d1.data()), n, s1.get());

        res.fp32_out0.resize(un);
        res.fp32_out1.resize(un);
        am::gpu::copy_async(res.fp32_out0.data(), d0.data(), un * sizeof(float), s0);
        am::gpu::copy_async(res.fp32_out1.data(), d1.data(), un * sizeof(float), s1);
        s0.sync();
        s1.sync();
    }

    // 4. Fused all_reduce_f32_rms_norm (1-row with/without gamma, and multi-row fallback).
    {
        am::TpComm comm = am::TpComm::create(devs, {.mode = mode}).value();
        auto run_norm = [&](int64_t n_rows, int64_t ncols, bool with_gamma) {
            const size_t n = size_t(n_rows * ncols);
            const std::vector<float> h0 = make_pattern(int64_t(n), 19, 4, 0.125f);
            const std::vector<float> h1 = make_pattern(int64_t(n), 23, 11, 0.25f);
            std::vector<float> gamma(static_cast<size_t>(ncols));
            for (int64_t i = 0; i < ncols; ++i)
                gamma[size_t(i)] = 0.5f + float(i % 13) * 0.03125f;

            auto x0 = am::gpu::DeviceBuffer::create(0, n * sizeof(float)).value();
            auto x1 = am::gpu::DeviceBuffer::create(1, n * sizeof(float)).value();
            auto g0 = am::gpu::DeviceBuffer::create(0, size_t(ncols) * sizeof(float)).value();
            auto g1 = am::gpu::DeviceBuffer::create(1, size_t(ncols) * sizeof(float)).value();
            am::gpu::copy_async(x0.data(), h0.data(), n * sizeof(float), s0);
            am::gpu::copy_async(x1.data(), h1.data(), n * sizeof(float), s1);
            am::gpu::copy_async(g0.data(), gamma.data(), size_t(ncols) * sizeof(float), s0);
            am::gpu::copy_async(g1.data(), gamma.data(), size_t(ncols) * sizeof(float), s1);
            s0.sync();
            s1.sync();

            const float* gp0 = with_gamma ? static_cast<const float*>(g0.data()) : nullptr;
            const float* gp1 = with_gamma ? static_cast<const float*>(g1.data()) : nullptr;
            am::gpu::set_device(0);
            comm.all_reduce_f32_rms_norm(0, static_cast<float*>(x0.data()), gp0, n_rows, ncols, 1, 1e-5f, s0.get());
            am::gpu::set_device(1);
            comm.all_reduce_f32_rms_norm(1, static_cast<float*>(x1.data()), gp1, n_rows, ncols, 1, 1e-5f, s1.get());

            std::vector<float> out(n);
            am::gpu::copy_async(out.data(), x0.data(), n * sizeof(float), s0);
            s0.sync();
            s1.sync();
            return out;
        };
        res.norm1_gamma_out0 = run_norm(1, 2051, true);
        res.norm1_nogamma_out0 = run_norm(1, 2051, false);
        res.norm4_gamma_out0 = run_norm(4, 768, true);
    }

    // 5. gather_logits_f32 + broadcast.
    {
        constexpr int64_t n_rows = 4;
        constexpr int64_t full_vocab = 1024;
        constexpr int64_t half_vocab = 512;
        constexpr size_t bcast_bytes = 2048;
        am::TpComm comm = am::TpComm::create(devs, {.broadcast_bytes = bcast_bytes, .mode = mode}).value();

        const std::vector<float> h_loc0 = make_pattern(n_rows * half_vocab, 7, 1, 0.25f);
        const std::vector<float> h_loc1 = make_pattern(n_rows * half_vocab, 11, 5, 0.25f);
        auto loc0 = am::gpu::DeviceBuffer::create(0, h_loc0.size() * sizeof(float)).value();
        auto loc1 = am::gpu::DeviceBuffer::create(1, h_loc1.size() * sizeof(float)).value();
        auto full0 = am::gpu::DeviceBuffer::create(0, size_t(n_rows * full_vocab) * sizeof(float)).value();
        comm.set_rank0_logits(static_cast<float*>(full0.data()));

        std::vector<uint8_t> h_bcast(bcast_bytes);
        for (size_t i = 0; i < bcast_bytes; ++i)
            h_bcast[i] = uint8_t((i * 37 + 13) & 0xff);
        auto src0 = am::gpu::DeviceBuffer::create(0, bcast_bytes).value();
        auto out1_dev = am::gpu::DeviceBuffer::create(1, bcast_bytes).value();

        am::gpu::copy_async(loc0.data(), h_loc0.data(), h_loc0.size() * sizeof(float), s0);
        am::gpu::copy_async(loc1.data(), h_loc1.data(), h_loc1.size() * sizeof(float), s1);
        am::gpu::copy_async(src0.data(), h_bcast.data(), bcast_bytes, s0);
        s0.sync();
        s1.sync();

        am::gpu::set_device(0);
        comm.gather_logits_f32(0, static_cast<const float*>(loc0.data()), n_rows, half_vocab, 0, full_vocab, s0.get());
        auto b0 = comm.broadcast(0, src0.data(), bcast_bytes, s0.get());
        REQUIRE(b0.ok());

        am::gpu::set_device(1);
        comm.gather_logits_f32(1, static_cast<const float*>(loc1.data()), n_rows, half_vocab, half_vocab, full_vocab,
                               s1.get());
        auto b1 = comm.broadcast(1, nullptr, bcast_bytes, s1.get());
        REQUIRE(b1.ok());
        am::gpu::copy_async(out1_dev.data(), b1.value(), bcast_bytes, s1);

        res.logits_full.resize(size_t(n_rows * full_vocab));
        res.bcast_out.resize(bcast_bytes);
        am::gpu::copy_async(res.logits_full.data(), full0.data(), res.logits_full.size() * sizeof(float), s0);
        am::gpu::copy_async(res.bcast_out.data(), out1_dev.data(), bcast_bytes, s1);
        s0.sync();
        s1.sync();
    }

    return res;
}

} // namespace

TEST_CASE("TpComm: invalid config and error handling") {
    const std::array<int, 1> one_dev = {0};
    CHECK_FALSE(am::TpComm::create(one_dev).ok());
    CHECK_FALSE(am::TpComm::create(std::span<const int>{}).ok());

    const std::array<int, 2> dup_devs = {0, 0};
    CHECK_FALSE(am::TpComm::create(dup_devs).ok());

    const std::array<int, 2> devs = {0, 1};
    CHECK_FALSE(am::TpComm::create(devs, {.stage_elems = 0}).ok());
    CHECK_FALSE(am::TpComm::create(devs, {.stage_elems = -1}).ok());
    CHECK_FALSE(am::TpComm::create(devs, {.broadcast_bytes = (size_t(1) << 22) + 1}).ok());
    CHECK_FALSE(am::TpComm::create(devs, {.ll_slot_lines = 0}).ok());
    CHECK_FALSE(am::TpComm::create(devs, {.logits_stage_elems = -1}).ok());

    if (!have_two_gpus())
        return;

    auto s0 = am::gpu::Stream::create(0).value();
    auto buf0 = am::gpu::DeviceBuffer::create(0, 256).value();
    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.broadcast_bytes = 64, .mode = mode}).value();
            CHECK_FALSE(comm.broadcast(0, buf0.data(), 0, s0.get()).ok());
            CHECK_FALSE(comm.broadcast(0, buf0.data(), 128, s0.get()).ok());
            CHECK_FALSE(comm.broadcast(0, nullptr, 16, s0.get()).ok());
            CHECK_FALSE(comm.broadcast(-1, buf0.data(), 16, s0.get()).ok());
            CHECK_FALSE(comm.broadcast(2, buf0.data(), 16, s0.get()).ok());

            am::TpComm no_bcast = am::TpComm::create(devs, {.broadcast_bytes = 0, .mode = mode}).value();
            CHECK_FALSE(no_bcast.broadcast(0, buf0.data(), 16, s0.get()).ok());
        }
    }
}

TEST_CASE("TpComm: transport metadata and rank0_logits_access_devices") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm =
                am::TpComm::create(devs, {.stage_elems = 1 << 18, .broadcast_bytes = 4096, .mode = mode}).value();
            CHECK(comm.world_size() == 2);
            CHECK(comm.device(0) == 0);
            CHECK(comm.device(1) == 1);
            CHECK(comm.ll_slot_lines() >= am::TpComm::kLlSlotLines);
            CHECK(comm.device_bytes() > 0);
            if (mode == am::CommMode::P2p) {
                CHECK(comm.transport() == am::CommTransport::P2p);
                CHECK(comm.host_bytes() == 0);
                CHECK(comm.rank0_logits_access_devices() == std::vector<int>{0, 1});
            } else {
                CHECK(comm.transport() == am::CommTransport::Host);
                CHECK(comm.host_bytes() > 0);
                CHECK(comm.rank0_logits_access_devices() == std::vector<int>{0});
            }
        }
    }

    am::TpComm auto_comm = am::TpComm::create(devs).value();
    if (have_two_p2p_gpus())
        CHECK(auto_comm.transport() == am::CommTransport::P2p);
    else
        CHECK(auto_comm.transport() == am::CommTransport::Host);
}

TEST_CASE("TpComm: LL and staged FP16 reduce_f32 across modes") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.stage_elems = 4500000, .mode = mode}).value();

            // LL path (<= 65536): n = 17, 2048, 16384, 65536 exercises scalar tail, 1-CTA, and multi-CTA host paths.
            for (int64_t n : {int64_t(17), int64_t(2048), int64_t(16384), int64_t(65536)}) {
                const size_t un = size_t(n);
                const std::vector<float> h0 = make_pattern(n, 17, 0, 0.01f);
                const std::vector<float> h1 = make_pattern(n, 31, 0, 0.01f);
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
                    // After 3 rounds: (a+b) -> 2(a+b) -> 4(a+b).
                    const float expected = 4.0f * (h0[size_t(i)] + h1[size_t(i)]);
                    CHECK(out0[size_t(i)] == out1[size_t(i)]);
                    CHECK(out0[size_t(i)] == doctest::Approx(expected).epsilon(1e-6f));
                }
            }

            // Staged FP16 path (> 65536): two rounds exercise both parity slots.
            for (int64_t n : {int64_t(100003), int64_t(4500000)}) {
                const size_t un = size_t(n);
                const std::vector<float> h0 = make_pattern(n, 17, 0, 0.01f);
                const std::vector<float> h1 = make_pattern(n, 31, 0, 0.01f);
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
                        CHECK(out0[size_t(i)] == out1[size_t(i)]);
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
    }
}

TEST_CASE("TpComm: chunked exact-FP32 all_reduce_f32 across modes") {
    if (!have_two_gpus())
        return;

    // fp32_slot_elems = 100000 (> ll_slot_lines = 65536), so chunks exercise the staged FP32 path and parity wrap.
    constexpr int64_t stage_elems = 200000;
    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.stage_elems = stage_elems, .mode = mode}).value();
            for (int64_t n_elems : {int64_t(380000), int64_t(250000)}) {
                auto d0 = am::gpu::DeviceBuffer::create(0, size_t(n_elems) * sizeof(float)).value();
                auto d1 = am::gpu::DeviceBuffer::create(1, size_t(n_elems) * sizeof(float)).value();
                std::vector<float> h0(static_cast<size_t>(n_elems)), h1(static_cast<size_t>(n_elems));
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

                std::vector<float> out0(static_cast<size_t>(n_elems)), out1(static_cast<size_t>(n_elems));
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
        }
    }
}

TEST_CASE("TpComm: fused all_reduce_f32_rms_norm across modes") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();
    cudaStream_t st[2] = {s0.get(), s1.get()};

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.mode = mode}).value();

            auto check_case = [&](int64_t n_rows, int64_t ncols, int64_t gamma_rows, bool with_gamma) {
                const size_t n = size_t(n_rows * ncols);
                const size_t gn = size_t(gamma_rows * ncols);
                std::vector<float> h0(n), h1(n), gamma(gn);
                for (size_t i = 0; i < n; ++i) {
                    h0[i] = float(int(i % 37) - 18) * 0.125f;
                    h1[i] = float(int(i % 29) - 14) * 0.25f;
                }
                for (size_t i = 0; i < gn; ++i)
                    gamma[i] = 0.5f + float(i % 13) * 0.03125f;

                auto x0 = am::gpu::DeviceBuffer::create(0, n * sizeof(float)).value();
                auto x1 = am::gpu::DeviceBuffer::create(1, n * sizeof(float)).value();
                auto g0 = am::gpu::DeviceBuffer::create(0, gn * sizeof(float)).value();
                auto g1 = am::gpu::DeviceBuffer::create(1, gn * sizeof(float)).value();
                am::gpu::copy_async(x0.data(), h0.data(), n * sizeof(float), s0);
                am::gpu::copy_async(x1.data(), h1.data(), n * sizeof(float), s1);
                am::gpu::copy_async(g0.data(), gamma.data(), gn * sizeof(float), s0);
                am::gpu::copy_async(g1.data(), gamma.data(), gn * sizeof(float), s1);
                s0.sync();
                s1.sync();

                const float* gp0 = with_gamma ? static_cast<const float*>(g0.data()) : nullptr;
                const float* gp1 = with_gamma ? static_cast<const float*>(g1.data()) : nullptr;

                // Reference: separate all_reduce_f32 + rms_norm.
                am::gpu::set_device(0);
                comm.all_reduce_f32(0, static_cast<float*>(x0.data()), int64_t(n), st[0]);
                am::gpu::set_device(1);
                comm.all_reduce_f32(1, static_cast<float*>(x1.data()), int64_t(n), st[1]);
                am::gpu::set_device(0);
                am::kernels::rms_norm(static_cast<const float*>(x0.data()), gp0, static_cast<float*>(x0.data()), n_rows,
                                      ncols, gamma_rows, 1e-5f, st[0]);
                am::gpu::set_device(1);
                am::kernels::rms_norm(static_cast<const float*>(x1.data()), gp1, static_cast<float*>(x1.data()), n_rows,
                                      ncols, gamma_rows, 1e-5f, st[1]);
                std::vector<float> ref0(n), ref1(n);
                am::gpu::copy_async(ref0.data(), x0.data(), n * sizeof(float), s0);
                am::gpu::copy_async(ref1.data(), x1.data(), n * sizeof(float), s1);

                // Fused / unified call with identical inputs.
                am::gpu::copy_async(x0.data(), h0.data(), n * sizeof(float), s0);
                am::gpu::copy_async(x1.data(), h1.data(), n * sizeof(float), s1);
                am::gpu::set_device(0);
                comm.all_reduce_f32_rms_norm(0, static_cast<float*>(x0.data()), gp0, n_rows, ncols, gamma_rows, 1e-5f,
                                             st[0]);
                am::gpu::set_device(1);
                comm.all_reduce_f32_rms_norm(1, static_cast<float*>(x1.data()), gp1, n_rows, ncols, gamma_rows, 1e-5f,
                                             st[1]);
                std::vector<float> got0(n), got1(n);
                am::gpu::copy_async(got0.data(), x0.data(), n * sizeof(float), s0);
                am::gpu::copy_async(got1.data(), x1.data(), n * sizeof(float), s1);
                s0.sync();
                s1.sync();

                REQUIRE(got0 == ref0);
                REQUIRE(got1 == ref1);
            };

            // n_rows == 1 fused LL path (with and without gamma, vec and scalar widths).
            for (int64_t ncols : {int64_t(17), int64_t(768), int64_t(2048), int64_t(2051)}) {
                check_case(1, ncols, 1, true);
                check_case(1, ncols, 1, false);
            }
            // n_rows > 1 fallback path (with and without gamma).
            check_case(4, 768, 1, true);
            check_case(4, 2051, 2, true);
            check_case(4, 768, 1, false);
        }
    }
}

TEST_CASE("TpComm: 80x LL all-reduce and gather_logits_f32 inside CUDA graphs across modes") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    constexpr int64_t n_embd = 2048;
    constexpr int64_t full_vocab = 1024;
    constexpr int64_t half_vocab = 512;

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.mode = mode}).value();

            for (int64_t n_rows : {int64_t(1), int64_t(4)}) {
                auto x0 = am::gpu::DeviceBuffer::create(0, n_embd * sizeof(float)).value();
                auto x1 = am::gpu::DeviceBuffer::create(1, n_embd * sizeof(float)).value();
                auto loc0 = am::gpu::DeviceBuffer::create(0, size_t(n_rows * half_vocab) * sizeof(float)).value();
                auto loc1 = am::gpu::DeviceBuffer::create(1, size_t(n_rows * half_vocab) * sizeof(float)).value();
                auto full0 = am::gpu::DeviceBuffer::create(0, size_t(n_rows * full_vocab) * sizeof(float)).value();
                comm.set_rank0_logits(static_cast<float*>(full0.data()));

                am::gpu::set_device(0);
                am::gpu::Graph::begin_capture(s0);
                for (int i = 0; i < 80; ++i)
                    comm.reduce_f32(0, static_cast<float*>(x0.data()), n_embd, s0.get());
                comm.gather_logits_f32(0, static_cast<const float*>(loc0.data()), n_rows, half_vocab, 0, full_vocab,
                                       s0.get());
                auto g0 = am::gpu::Graph::end_capture(s0).value();

                am::gpu::set_device(1);
                am::gpu::Graph::begin_capture(s1);
                for (int i = 0; i < 80; ++i)
                    comm.reduce_f32(1, static_cast<float*>(x1.data()), n_embd, s1.get());
                comm.gather_logits_f32(1, static_cast<const float*>(loc1.data()), n_rows, half_vocab, half_vocab,
                                       full_vocab, s1.get());
                auto g1 = am::gpu::Graph::end_capture(s1).value();

                am::gpu::memset_async(x0.data(), 0, n_embd * sizeof(float), s0);
                am::gpu::memset_async(x1.data(), 0, n_embd * sizeof(float), s1);
                s0.sync();
                s1.sync();

                constexpr int kReplays = 8;
                std::vector<float> h_loc0(static_cast<size_t>(n_rows * half_vocab));
                std::vector<float> h_loc1(static_cast<size_t>(n_rows * half_vocab));
                std::vector<float> out_full(static_cast<size_t>(n_rows * full_vocab));

                double total_ms = 0.0;
                for (int r = 0; r < kReplays; ++r) {
                    for (int64_t i = 0; i < n_rows * half_vocab; ++i) {
                        h_loc0[size_t(i)] = float(i) + 1.0f + float(r) * 100.0f;
                        h_loc1[size_t(i)] = float(i) + 10000.0f + float(r) * 100.0f;
                    }
                    am::gpu::copy_async(loc0.data(), h_loc0.data(), h_loc0.size() * sizeof(float), s0);
                    am::gpu::copy_async(loc1.data(), h_loc1.data(), h_loc1.size() * sizeof(float), s1);
                    s0.sync();
                    s1.sync();

                    const am::Stopwatch sw;
                    am::gpu::set_device(0);
                    g0.launch(s0, uint64_t(r + 1));
                    am::gpu::set_device(1);
                    g1.launch(s1, uint64_t(r + 1));
                    s0.sync();
                    s1.sync();
                    total_ms += sw.elapsed_ms();

                    am::gpu::copy_async(out_full.data(), full0.data(), out_full.size() * sizeof(float), s0);
                    s0.sync();
                    for (int64_t row = 0; row < n_rows; ++row) {
                        for (int64_t c = 0; c < half_vocab; ++c) {
                            CHECK(out_full[size_t(row * full_vocab + c)] == h_loc0[size_t(row * half_vocab + c)]);
                            CHECK(out_full[size_t(row * full_vocab + half_vocab + c)] ==
                                  h_loc1[size_t(row * half_vocab + c)]);
                        }
                    }
                }
                const double us_per_ar = (total_ms * 1000.0) / (double(kReplays) * 80.0);
                std::printf(
                    "tp_comm_multigpu (%s): 80x LL all-reduce (2048 f32) + logits gather (n_rows=%lld) in CUDA "
                    "graphs: %.2f us/allreduce\n",
                    am::comm_mode_name(mode), static_cast<long long>(n_rows), us_per_ar);
            }
        }
    }
}

TEST_CASE("TpComm: multi-row chunked eager gather_logits_f32 across modes") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    constexpr int64_t n_rows = 5;
    constexpr int64_t full_vocab = 1024;
    constexpr int64_t half_vocab = 512;

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm =
                am::TpComm::create(devs, {.logits_stage_elems = 2 * full_vocab, .mode = mode}).value();

            auto loc0 = am::gpu::DeviceBuffer::create(0, size_t(n_rows * half_vocab) * sizeof(float)).value();
            auto loc1 = am::gpu::DeviceBuffer::create(1, size_t(n_rows * half_vocab) * sizeof(float)).value();
            auto full0 = am::gpu::DeviceBuffer::create(0, size_t(n_rows * full_vocab) * sizeof(float)).value();
            comm.set_rank0_logits(static_cast<float*>(full0.data()));

            for (int round = 0; round < 2; ++round) {
                std::vector<float> h_loc0(static_cast<size_t>(n_rows * half_vocab));
                std::vector<float> h_loc1(static_cast<size_t>(n_rows * half_vocab));
                for (int64_t i = 0; i < n_rows * half_vocab; ++i) {
                    h_loc0[size_t(i)] = float(i) + 1.0f + float(round) * 1000.0f;
                    h_loc1[size_t(i)] = float(i) + 50000.0f + float(round) * 1000.0f;
                }
                am::gpu::copy_async(loc0.data(), h_loc0.data(), h_loc0.size() * sizeof(float), s0);
                am::gpu::copy_async(loc1.data(), h_loc1.data(), h_loc1.size() * sizeof(float), s1);
                s0.sync();
                s1.sync();

                am::gpu::set_device(0);
                comm.gather_logits_f32(0, static_cast<const float*>(loc0.data()), n_rows, half_vocab, 0, full_vocab,
                                       s0.get());
                am::gpu::set_device(1);
                comm.gather_logits_f32(1, static_cast<const float*>(loc1.data()), n_rows, half_vocab, half_vocab,
                                       full_vocab, s1.get());

                std::vector<float> out_full(static_cast<size_t>(n_rows * full_vocab));
                am::gpu::copy_async(out_full.data(), full0.data(), out_full.size() * sizeof(float), s0);
                s0.sync();
                s1.sync();

                for (int64_t r = 0; r < n_rows; ++r) {
                    for (int64_t c = 0; c < half_vocab; ++c) {
                        CHECK(out_full[size_t(r * full_vocab + c)] == h_loc0[size_t(r * half_vocab + c)]);
                        CHECK(out_full[size_t(r * full_vocab + half_vocab + c)] ==
                              h_loc1[size_t(r * half_vocab + c)]);
                    }
                }
            }
        }
    }
}

TEST_CASE("TpComm: barrier across modes (eager and CUDA graphs)") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();

    constexpr int64_t n = 1024;
    constexpr size_t bytes = size_t(n) * sizeof(float);

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.mode = mode}).value();
            auto pinned = am::gpu::PinnedBuffer::create(bytes).value();
            auto d0 = am::gpu::DeviceBuffer::create(0, bytes).value();
            auto d1 = am::gpu::DeviceBuffer::create(1, bytes).value();

            auto verify_round = [&](const std::vector<float>& want) {
                std::vector<float> got(static_cast<size_t>(n));
                am::gpu::copy_async(got.data(), d1.data(), bytes, s1);
                s1.sync();
                REQUIRE(got == want);
            };

            // Eager barrier across 3 rounds.
            for (int r = 0; r < 3; ++r) {
                const std::vector<float> h0 = make_pattern(n, 7 + r, r * 13, 0.25f);
                am::gpu::copy_async(d0.data(), h0.data(), bytes, s0);
                s0.sync();

                am::gpu::set_device(0);
                am::kernels::comm_copy_rows_f32(static_cast<float*>(pinned.device_ptr()), n,
                                                static_cast<const float*>(d0.data()), n, 1, n, s0.get());
                comm.barrier(0, s0.get());

                am::gpu::set_device(1);
                comm.barrier(1, s1.get());
                am::kernels::comm_copy_rows_f32(static_cast<float*>(d1.data()), n,
                                                static_cast<const float*>(pinned.device_ptr()), n, 1, n, s1.get());
                s0.sync();
                s1.sync();
                verify_round(h0);
            }

            // Barrier inside captured CUDA graphs replayed over 5 steps.
            am::gpu::set_device(0);
            am::gpu::Graph::begin_capture(s0);
            am::kernels::comm_copy_rows_f32(static_cast<float*>(pinned.device_ptr()), n,
                                            static_cast<const float*>(d0.data()), n, 1, n, s0.get());
            comm.barrier(0, s0.get());
            auto g0 = am::gpu::Graph::end_capture(s0).value();

            am::gpu::set_device(1);
            am::gpu::Graph::begin_capture(s1);
            comm.barrier(1, s1.get());
            am::kernels::comm_copy_rows_f32(static_cast<float*>(d1.data()), n,
                                            static_cast<const float*>(pinned.device_ptr()), n, 1, n, s1.get());
            auto g1 = am::gpu::Graph::end_capture(s1).value();

            for (int r = 0; r < 5; ++r) {
                const std::vector<float> h0 = make_pattern(n, 11 + r, r * 29 + 5, 0.5f);
                am::gpu::copy_async(d0.data(), h0.data(), bytes, s0);
                s0.sync();

                am::gpu::set_device(0);
                g0.launch(s0, uint64_t(r + 1));
                am::gpu::set_device(1);
                g1.launch(s1, uint64_t(r + 1));
                s0.sync();
                s1.sync();
                verify_round(h0);
            }
        }
    }
}

TEST_CASE("TpComm: broadcast across modes (eager and CUDA graphs)") {
    if (!have_two_gpus())
        return;

    const std::array<int, 2> devs = {0, 1};
    auto s0 = am::gpu::Stream::create(0).value();
    auto s1 = am::gpu::Stream::create(1).value();
    constexpr size_t kMaxBytes = 4096;

    for (am::CommMode mode : available_comm_modes()) {
        SUBCASE(am::comm_mode_name(mode)) {
            am::TpComm comm = am::TpComm::create(devs, {.broadcast_bytes = kMaxBytes, .mode = mode}).value();
            auto src0 = am::gpu::DeviceBuffer::create(0, kMaxBytes).value();
            auto out1 = am::gpu::DeviceBuffer::create(1, kMaxBytes).value();

            // Eager broadcast across 3 rounds with varying payload sizes.
            for (int r = 0; r < 3; ++r) {
                const size_t bytes = 1024 + size_t(r) * 768;
                std::vector<uint8_t> h_src(bytes);
                for (size_t i = 0; i < bytes; ++i)
                    h_src[i] = uint8_t((i * 19 + size_t(r) * 53 + 7) & 0xff);
                am::gpu::copy_async(src0.data(), h_src.data(), bytes, s0);
                s0.sync();

                am::gpu::set_device(0);
                auto p0 = comm.broadcast(0, src0.data(), bytes, s0.get());
                REQUIRE(p0.ok());
                CHECK(p0.value() == src0.data());

                am::gpu::set_device(1);
                auto p1 = comm.broadcast(1, nullptr, bytes, s1.get());
                REQUIRE(p1.ok());
                REQUIRE(p1.value() != nullptr);
                am::gpu::copy_async(out1.data(), p1.value(), bytes, s1);
                s0.sync();
                s1.sync();

                std::vector<uint8_t> got(bytes);
                am::gpu::copy_async(got.data(), out1.data(), bytes, s1);
                s1.sync();
                REQUIRE(got == h_src);
            }

            // Broadcast inside captured CUDA graphs replayed over 3 rounds.
            am::gpu::set_device(0);
            am::gpu::Graph::begin_capture(s0);
            auto g_b0 = comm.broadcast(0, src0.data(), kMaxBytes, s0.get());
            REQUIRE(g_b0.ok());
            auto g0 = am::gpu::Graph::end_capture(s0).value();

            am::gpu::set_device(1);
            am::gpu::Graph::begin_capture(s1);
            auto g_b1 = comm.broadcast(1, nullptr, kMaxBytes, s1.get());
            REQUIRE(g_b1.ok());
            am::gpu::copy_async(out1.data(), g_b1.value(), kMaxBytes, s1);
            auto g1 = am::gpu::Graph::end_capture(s1).value();

            for (int r = 0; r < 3; ++r) {
                std::vector<uint8_t> h_src(kMaxBytes);
                for (size_t i = 0; i < kMaxBytes; ++i)
                    h_src[i] = uint8_t((i * 41 + size_t(r) * 97 + 3) & 0xff);
                am::gpu::copy_async(src0.data(), h_src.data(), kMaxBytes, s0);
                s0.sync();

                am::gpu::set_device(0);
                g0.launch(s0, uint64_t(r + 1));
                am::gpu::set_device(1);
                g1.launch(s1, uint64_t(r + 1));
                s0.sync();
                s1.sync();

                std::vector<uint8_t> got(kMaxBytes);
                am::gpu::copy_async(got.data(), out1.data(), kMaxBytes, s1);
                s1.sync();
                REQUIRE(got == h_src);
            }
        }
    }
}

TEST_CASE("TpComm: P2P and Host backends produce bit-exact results") {
    if (!have_two_p2p_gpus())
        return;

    const ModeOutputs p2p = run_bit_exact_suite(am::CommMode::P2p);
    const ModeOutputs host = run_bit_exact_suite(am::CommMode::Host);

    REQUIRE(p2p.ll_out0.size() == host.ll_out0.size());
    for (size_t i = 0; i < p2p.ll_out0.size(); ++i) {
        CHECK(bitwise_equal(p2p.ll_out0[i], host.ll_out0[i]));
        CHECK(bitwise_equal(p2p.ll_out1[i], host.ll_out1[i]));
    }
    CHECK(bitwise_equal(p2p.fp16_out0, host.fp16_out0));
    CHECK(bitwise_equal(p2p.fp16_out1, host.fp16_out1));
    CHECK(bitwise_equal(p2p.fp32_out0, host.fp32_out0));
    CHECK(bitwise_equal(p2p.fp32_out1, host.fp32_out1));
    CHECK(bitwise_equal(p2p.norm1_gamma_out0, host.norm1_gamma_out0));
    CHECK(bitwise_equal(p2p.norm1_nogamma_out0, host.norm1_nogamma_out0));
    CHECK(bitwise_equal(p2p.norm4_gamma_out0, host.norm4_gamma_out0));
    CHECK(bitwise_equal(p2p.logits_full, host.logits_full));
    CHECK(bitwise_equal(p2p.bcast_out, host.bcast_out));
}
