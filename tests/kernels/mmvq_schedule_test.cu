// The dense decode GEMV's schedule (rows and warps per block) and the paired launch only reassign work, so
// every output must keep the exact bits of the one-row-per-block, four-warp plan - the per-row sum keeps its order.
// Shapes and types are the reference model's per-rank dense matrices (trunk and MTP block) plus the plan rule's
// boundaries.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quantize.cuh"

#include <cuda_fp16.h>
#include <doctest.h>
#include <cstring>
#include <random>
#include <vector>

using namespace am;
using namespace am::kernels;
using am::test::as;
using am::test::must;

namespace {

struct Case {
    const char* name;
    QuantType type;
    int n_in, n_out;
};

const Case kGateShapes[] = {
    {"hc up", QuantType::Q8_0, 256, 8192},    {"hc down", QuantType::Q8_0, 8192, 260},
    {"gdn qkv", QuantType::Q8_0, 2048, 6144}, {"gdn out", QuantType::Q8_0, 2048, 2048},
    {"gdn beta", QuantType::Q8_0, 2048, 32},  {"qsa q", QuantType::Q8_0, 2048, 4096},
    {"qsa k", QuantType::Q8_0, 2048, 256},    {"qsa v", QuantType::Q8_0, 2048, 256},
    {"qsa out", QuantType::Q8_0, 2048, 2048}, {"shared gate", QuantType::Q8_0, 2048, 256},
    {"shared up", QuantType::Q8_0, 2048, 256},{"shared down", QuantType::Q8_0, 256, 2048},
    {"lm head", QuantType::Q6_K, 2048, 124160},
    {"mtp q", QuantType::Q5_K, 2048, 4096},   {"mtp k", QuantType::Q5_K, 2048, 256},
    {"mtp v", QuantType::Q5_K, 2048, 256},    {"mtp out", QuantType::Q5_K, 2048, 2048},
    {"mtp hc down", QuantType::Q5_K, 8192, 260}, {"mtp hc up", QuantType::Q5_K, 256, 8192},
    {"mtp gate", QuantType::Q5_K, 2048, 256}, {"mtp up", QuantType::Q5_K, 2048, 256},
    {"mtp down", QuantType::Q5_K, 256, 2048}, {"mtp eh", QuantType::Q5_K, 4096, 2048},
    // The plan rule's boundaries: one warp pass spans the row at 256 (Q8_0) and 512 (K-quants); one block pass at
    // 1024 and 2048.
    {"q8_0 boundary", QuantType::Q8_0, 512, 1024},  {"q8_0 boundary 2", QuantType::Q8_0, 1024, 512},
    {"q4_k boundary", QuantType::Q4_K, 512, 512},   {"q6_k boundary", QuantType::Q6_K, 1024, 256},
};

// 2 is not here: a two-warp block is a different split of K and rounds differently.
const MmvqPlan kSameSchedule[] = {{4, 1}, {4, 2}};

size_t row_bytes_of(const Case& c) {
    const QuantInfo& q = *quant_info(c.type);
    return size_t(c.n_in) / q.block_elems * q.block_bytes;
}

// Deterministic varied blocks with small finite scales. The quant bytes come from a hash of the block and byte index:
// a uniform pattern can make a reassociated sum round to the same bits by symmetry, which would hide exactly the
// change this test checks.
void fill_weights(std::vector<uint8_t>& data, QuantType type) {
    const QuantInfo& q = *quant_info(type);
    for (size_t at = 0, b = 0; at < data.size(); at += q.block_bytes, ++b)
        for (size_t i = 0; i < q.block_bytes; ++i)
            data[at + i] = uint8_t((b * 1103515245u + i * 12345u + (b >> 7) * 2654435761u) >> 13);
    const __half d = __float2half(0.001f);
    const size_t scale_at[] = {type == QuantType::Q6_K ? 208u : 0u, 2u};
    const int n_scales = type == QuantType::Q8_0 ? 1 : 2;
    for (size_t at = 0; at < data.size(); at += q.block_bytes)
        for (int k = 0; k < n_scales; ++k)
            std::memcpy(data.data() + at + scale_at[k], &d, sizeof(d));
}

struct ShapeBuffers {
    gpu::DeviceBuffer w, x, y, dst, ws;
    MmvqArgs args{};
    int n_tokens;

    ShapeBuffers(const Case& c, int tokens, uint64_t seed, const gpu::Stream& stream)
        : w(must(gpu::DeviceBuffer::create(0, row_bytes_of(c) * size_t(c.n_out)))),
          x(must(gpu::DeviceBuffer::create(0, size_t(tokens) * size_t(c.n_in) * sizeof(float)))),
          y(must(gpu::DeviceBuffer::create(0, q8_1_bytes(c.n_in, tokens)))),
          dst(must(gpu::DeviceBuffer::create(0, size_t(tokens) * size_t(c.n_out) * sizeof(float)))),
          ws(must(gpu::DeviceBuffer::create(
              0, std::max<size_t>(1, matmul_workspace_bytes(c.type, c.n_in, tokens))))),
          n_tokens(tokens) {
        const size_t row_bytes = row_bytes_of(c);
        std::vector<uint8_t> host(row_bytes * size_t(c.n_out));
        fill_weights(host, c.type);
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> xv(size_t(tokens) * size_t(c.n_in));
        for (float& v : xv)
            v = dist(rng);
        gpu::copy_async(w.data(), host.data(), host.size(), stream);
        gpu::copy_async(x.data(), xv.data(), xv.size() * sizeof(float), stream);
        gpu::sync_stream(stream.get());
        quantize_row_q8_1(as<float>(x.data()), y.data(), c.n_in, c.n_in, AM_PAD(c.n_in, MATRIX_ROW_PADDING), tokens,
                          stream.get());
        gpu::sync_stream(stream.get());
        args.type = c.type;
        args.x = w.data();
        args.y = y.data();
        args.dst = as<float>(dst.data());
        args.ncols_x = c.n_in;
        args.nrows_x = c.n_out;
        args.ncols_dst = tokens;
        args.stride_row_x = int(row_bytes / quant_info(c.type)->block_bytes);
        args.stride_col_y = int(AM_PAD(c.n_in, MATRIX_ROW_PADDING) / QK8_1);
        args.stride_col_dst = c.n_out;
        args.nchannels_dst = 1;
    }

    std::vector<float> read(const gpu::Stream& stream) const {
        std::vector<float> out(size_t(n_tokens) * size_t(args.nrows_x));
        gpu::copy_async(out.data(), dst.data(), out.size() * sizeof(float), stream);
        stream.sync();
        return out;
    }

    std::vector<float> run(MmvqPlan plan, const gpu::Stream& stream) {
        mul_mat_vec_q(args, stream.get(), plan);
        return read(stream);
    }

    std::vector<float> run(const MmvqArgs& a, const gpu::Stream& stream) {
        mul_mat_vec_q(a, stream.get());
        return read(stream);
    }
};

} // namespace

TEST_CASE("mmvq rows per block keep the one-row plan's bits") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    uint64_t seed = 0x54;
    for (const Case& c : kGateShapes) {
        for (const int tokens : {1, 2, 3, 4}) {
            INFO(std::string(c.name), " ", c.n_in, "->", c.n_out, " tokens ", tokens);
            ShapeBuffers b(c, tokens, seed++, stream);
            const std::vector<float> want = b.run(MmvqPlan{}, stream);
            for (const MmvqPlan plan : kSameSchedule) {
                INFO("plan ", plan.nwarps, " warps x ", plan.rows_per_block, " rows");
                const std::vector<float> got = b.run(plan, stream);
                CHECK(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0);
            }
        }
    }
}

TEST_CASE("mmvq pair launch keeps the two single launches' bits") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    struct Pair {
        const char* name;
        Case a, b;
    };
    const Pair kPairs[] = {
        {"qkv + beta", kGateShapes[2], kGateShapes[4]},
        {"k + v", kGateShapes[6], kGateShapes[7]},
        {"gate + up", kGateShapes[9], kGateShapes[10]},
        {"mtp gate + up", kGateShapes[19], kGateShapes[20]},
    };
    uint64_t seed = 0x154;
    for (const Pair& p : kPairs) {
        for (const int tokens : {1, 2, 3, 4}) {
            INFO(p.name, " tokens ", tokens);
            // One activation for both: the second shape's buffers are filled from the first's x, and the pair reads
            // the first's q8_1. b's own buffer is a different activation.
            ShapeBuffers a(p.a, tokens, seed, stream);
            ShapeBuffers b(p.b, tokens, seed++, stream);
            MmvqArgs a_args = a.args;
            MmvqArgs b_args = b.args;
            b_args.y = a_args.y;
            CHECK_FALSE(mmvq_pair_fits(a_args, b.args));
            CHECK(mmvq_pair_fits(a_args, b_args));
            const std::vector<float> want_a = a.run(a_args, stream);
            const std::vector<float> want_b = b.run(b_args, stream);

            mul_mat_vec_q_pair(a_args, b_args, stream.get());
            std::vector<float> got_a(want_a.size()), got_b(want_b.size());
            gpu::copy_async(got_a.data(), a.dst.data(), got_a.size() * sizeof(float), stream);
            gpu::copy_async(got_b.data(), b.dst.data(), got_b.size() * sizeof(float), stream);
            stream.sync();
            CHECK(std::memcmp(want_a.data(), got_a.data(), want_a.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(want_b.data(), got_b.data(), want_b.size() * sizeof(float)) == 0);
        }
    }
}

TEST_CASE("routed single-token plan keeps the one-row plan's bits") {
    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));
    // The model's expert matrices (gate/up and down) and the 1024-wide width where the plan rule changes rows, at the
    // one token the routed dense kernel covers.
    const Case kRouted[] = {
        {"expert gate/up q4", QuantType::Q4_K, 2048, 512}, {"expert down q4", QuantType::Q4_K, 512, 2048},
        {"expert gate/up q5", QuantType::Q5_K, 2048, 512}, {"expert down q5", QuantType::Q5_K, 512, 2048},
        {"expert gate/up q6", QuantType::Q6_K, 2048, 512}, {"expert down q6", QuantType::Q6_K, 512, 2048},
        {"expert 1024 q4", QuantType::Q4_K, 1024, 512},    {"expert 1024 q5", QuantType::Q5_K, 1024, 512},
    };
    constexpr int kRoutes = 8;
    uint64_t seed = 0x254;
    for (const Case& c : kRouted) {
        INFO(c.name, " ", c.n_in, "->", c.n_out);
        const size_t row_bytes = row_bytes_of(c);
        const uint64_t matrix_bytes = row_bytes * uint64_t(c.n_out);
        std::vector<uint8_t> host(size_t(matrix_bytes) * kRoutes);
        fill_weights(host, c.type);
        std::mt19937_64 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x(size_t(c.n_in));
        for (float& v : x)
            v = dist(rng);
        std::vector<int32_t> ids(kRoutes);
        for (int i = 0; i < kRoutes; ++i)
            ids[size_t(i)] = i;
        gpu::DeviceBuffer w = must(gpu::DeviceBuffer::create(0, host.size()));
        gpu::DeviceBuffer xd = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        gpu::DeviceBuffer y = must(gpu::DeviceBuffer::create(0, q8_1_bytes(c.n_in, 1)));
        gpu::DeviceBuffer dst = must(gpu::DeviceBuffer::create(0, size_t(kRoutes) * size_t(c.n_out) * sizeof(float)));
        gpu::DeviceBuffer ids_d = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
        gpu::copy_async(w.data(), host.data(), host.size(), stream);
        gpu::copy_async(xd.data(), x.data(), x.size() * sizeof(float), stream);
        gpu::copy_async(ids_d.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        gpu::sync_stream(stream.get());
        quantize_row_q8_1(as<float>(xd.data()), y.data(), c.n_in, c.n_in, AM_PAD(c.n_in, MATRIX_ROW_PADDING), 1,
                          stream.get());
        gpu::sync_stream(stream.get());

        MmvqArgs a{};
        a.type = c.type;
        a.x = w.data();
        a.y = y.data();
        a.ids = as<int32_t>(ids_d.data());
        a.dst = as<float>(dst.data());
        a.ncols_x = c.n_in;
        a.nrows_x = c.n_out;
        a.ncols_dst = 1;
        a.stride_row_x = int(row_bytes / quant_info(c.type)->block_bytes);
        a.stride_col_y = int(AM_PAD(c.n_in, MATRIX_ROW_PADDING) / QK8_1);
        a.stride_col_dst = c.n_out;
        a.nchannels_dst = kRoutes;
        a.stride_channel_x = int(int64_t(a.stride_row_x) * int64_t(c.n_out));
        a.stride_channel_dst = c.n_out;
        a.ids_stride = 1;

        const size_t n = size_t(kRoutes) * size_t(c.n_out);
        const auto run = [&](MmvqPlan plan) {
            mul_mat_vec_q(a, stream.get(), plan);
            std::vector<float> out(n);
            gpu::copy_async(out.data(), dst.data(), n * sizeof(float), stream);
            stream.sync();
            return out;
        };
        const std::vector<float> want = run(MmvqPlan{});
        for (const MmvqPlan plan : kSameSchedule) {
            INFO("plan ", plan.nwarps, " warps x ", plan.rows_per_block, " rows");
            const std::vector<float> got = run(plan);
            CHECK(std::memcmp(want.data(), got.data(), n * sizeof(float)) == 0);
        }
    }
}
