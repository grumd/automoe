// GPU tests for MoeExecutor: separate gate/up and fused gate_up banks across Q4_K/Q5_K/Q6_K,
// with and without shared expert, inactive route ids (< 0), and T = 0, 1, 7, 64.

#include "../gpu/gpu_test.h"
#include "base/cpu.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "runtime/moe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <random>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;

namespace {

// Deterministic synthetic quant blocks with valid small FP16 scales (0x2000 = 2^-7, 0x1c00 = 2^-8) so no NaN/Inf.
std::vector<std::byte> make_random_quant_bank(QuantType type, int64_t n_in, int64_t n_out, int64_t n_matrices,
                                              uint64_t seed) {
    const QuantInfo* q = quant_info(type);
    REQUIRE(q != nullptr);
    REQUIRE(n_in % q->block_elems == 0);
    const size_t blocks_per_row = size_t(n_in / q->block_elems);
    const size_t total_blocks = size_t(n_matrices * n_out) * blocks_per_row;
    std::vector<std::byte> data(total_blocks * q->block_bytes);

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> byte_dist(0, 255);
    const uint16_t d_bits = 0x2000;    // 2^-7
    const uint16_t dmin_bits = 0x1c00; // 2^-8

    for (size_t b = 0; b < total_blocks; ++b) {
        std::byte* blk = data.data() + b * q->block_bytes;
        for (size_t i = 0; i < q->block_bytes; ++i)
            blk[i] = std::byte(byte_dist(rng));
        if (type == QuantType::Q4_K || type == QuantType::Q5_K) {
            std::memcpy(blk, &d_bits, 2);
            std::memcpy(blk + 2, &dmin_bits, 2);
        } else if (type == QuantType::Q6_K) {
            std::memcpy(blk + 208, &d_bits, 2);
        } else if (type == QuantType::Q8_0) {
            std::memcpy(blk, &d_bits, 2);
        }
    }
    return data;
}

// Packs separate gate [n_in, n_ff, E] and up [n_in, n_ff, E] banks into fused gate_up [n_in, 2*n_ff, E]
// where each expert matrix has gate rows [0..n_ff-1] followed by up rows [n_ff..2*n_ff-1].
std::vector<std::byte> pack_fused_gate_up(const std::vector<std::byte>& gate, const std::vector<std::byte>& up,
                                          size_t matrix_bytes, int64_t n_matrices) {
    REQUIRE(gate.size() == matrix_bytes * size_t(n_matrices));
    REQUIRE(up.size() == matrix_bytes * size_t(n_matrices));
    std::vector<std::byte> fused(2 * gate.size());
    for (int64_t e = 0; e < n_matrices; ++e) {
        std::byte* dst = fused.data() + size_t(e) * 2 * matrix_bytes;
        std::memcpy(dst, gate.data() + size_t(e) * matrix_bytes, matrix_bytes);
        std::memcpy(dst + matrix_bytes, up.data() + size_t(e) * matrix_bytes, matrix_bytes);
    }
    return fused;
}

TensorInfo make_bank_tensor(const char* name, QuantType type, int64_t n_in, int64_t n_out, int64_t n_matrices,
                            const std::vector<std::byte>& storage) {
    TensorInfo t;
    t.name = name;
    t.type = type;
    t.n_dims = 3;
    t.ne = {n_in, n_out, n_matrices, 1};
    t.bytes = storage.size();
    t.data = storage.data();
    return t;
}

std::vector<float> random_floats(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> v(n);
    for (float& x : v)
        x = dist(rng);
    return v;
}

// Reference MoE forward using kernels::matmul_ids directly + CPU fp64 SwiGLU and combine.
std::vector<float> reference_moe(const ExpertStore::LayerBanks& banks, const std::vector<float>& x,
                                 const std::vector<int32_t>& ids, const std::vector<float>& weights, int64_t n_tokens,
                                 const std::vector<float>* shared_out, const std::vector<float>* shared_gate_logits,
                                 int64_t shared_gate_stride, const gpu::Stream& stream) {
    const int top_k = banks.top_k;
    const int64_t n_rows = n_tokens * top_k;
    const int64_t n_ff = banks.down.n_in;
    const int64_t n_embd = banks.down.n_out;
    if (n_tokens == 0)
        return {};

    auto d_x = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
    auto d_ids = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
    gpu::copy_async(d_x.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::copy_async(d_ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);

    const bool fused = banks.gate_up.data != nullptr;
    const size_t ws_bytes = std::max({
        fused ? kernels::matmul_ids_workspace_bytes(banks.gate_up.type, banks.gate_up.n_in, banks.gate_up.n_matrices,
                                                    n_tokens, top_k)
              : std::max(kernels::matmul_ids_workspace_bytes(banks.gate.type, banks.gate.n_in, banks.gate.n_matrices,
                                                             n_tokens, top_k),
                         kernels::matmul_ids_workspace_bytes(banks.up.type, banks.up.n_in, banks.up.n_matrices,
                                                             n_tokens, top_k)),
        kernels::matmul_ids_workspace_bytes(banks.down.type, banks.down.n_in, banks.down.n_matrices, n_rows, 1),
        size_t(256),
    });
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
    const kernels::Workspace ws{d_ws.data(), ws_bytes};

    std::vector<float> act(size_t(n_rows * n_ff), 0.0f);
    if (fused) {
        auto d_gu = must(gpu::DeviceBuffer::create(0, size_t(n_rows * 2 * n_ff) * sizeof(float)));
        gpu::memset_async(d_gu.data(), 0, d_gu.bytes(), stream);
        kernels::matmul_ids(banks.gate_up, as<float>(d_x.data()), as<int32_t>(d_ids.data()), n_tokens, top_k,
                            as<float>(d_gu.data()), ws, stream.get());
        std::vector<float> h_gu(size_t(n_rows * 2 * n_ff));
        gpu::copy_async(h_gu.data(), d_gu.data(), d_gu.bytes(), stream);
        stream.sync();
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t c = 0; c < n_ff; ++c) {
                const double g = double(h_gu[size_t(r * 2 * n_ff + c)]);
                const double u = double(h_gu[size_t(r * 2 * n_ff + n_ff + c)]);
                act[size_t(r * n_ff + c)] = float((g / (1.0 + std::exp(-g))) * u);
            }
        }
    } else {
        auto d_g = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_ff) * sizeof(float)));
        auto d_u = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_ff) * sizeof(float)));
        gpu::memset_async(d_g.data(), 0, d_g.bytes(), stream);
        gpu::memset_async(d_u.data(), 0, d_u.bytes(), stream);
        kernels::matmul_ids(banks.gate, as<float>(d_x.data()), as<int32_t>(d_ids.data()), n_tokens, top_k,
                            as<float>(d_g.data()), ws, stream.get());
        kernels::matmul_ids(banks.up, as<float>(d_x.data()), as<int32_t>(d_ids.data()), n_tokens, top_k,
                            as<float>(d_u.data()), ws, stream.get());
        std::vector<float> h_g(size_t(n_rows * n_ff)), h_u(size_t(n_rows * n_ff));
        gpu::copy_async(h_g.data(), d_g.data(), d_g.bytes(), stream);
        gpu::copy_async(h_u.data(), d_u.data(), d_u.bytes(), stream);
        stream.sync();
        for (size_t i = 0; i < act.size(); ++i) {
            const double g = double(h_g[i]);
            const double u = double(h_u[i]);
            act[i] = float((g / (1.0 + std::exp(-g))) * u);
        }
    }

    auto d_act = must(gpu::DeviceBuffer::create(0, act.size() * sizeof(float)));
    auto d_routed = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_embd) * sizeof(float)));
    gpu::copy_async(d_act.data(), act.data(), d_act.bytes(), stream);
    gpu::memset_async(d_routed.data(), 0, d_routed.bytes(), stream);
    kernels::matmul_ids(banks.down, as<float>(d_act.data()), as<int32_t>(d_ids.data()), n_rows, 1,
                        as<float>(d_routed.data()), ws, stream.get());
    std::vector<float> h_routed(size_t(n_rows * n_embd));
    gpu::copy_async(h_routed.data(), d_routed.data(), d_routed.bytes(), stream);
    stream.sync();

    std::vector<float> out(size_t(n_tokens * n_embd), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        double sh_scale = 1.0;
        if (shared_out != nullptr && shared_gate_logits != nullptr) {
            const int64_t stride = shared_gate_stride > 0 ? shared_gate_stride : 1;
            const double gl = double((*shared_gate_logits)[size_t(t * stride)]);
            sh_scale = 1.0 / (1.0 + std::exp(-gl));
        }
        for (int64_t c = 0; c < n_embd; ++c) {
            double acc = 0.0;
            for (int j = 0; j < top_k; ++j) {
                const int32_t e = ids[size_t(t * top_k + j)];
                if (e < 0)
                    continue;
                acc += double(weights[size_t(t * top_k + j)]) * double(h_routed[size_t((t * top_k + j) * n_embd + c)]);
            }
            if (shared_out != nullptr)
                acc += sh_scale * double((*shared_out)[size_t(t * n_embd + c)]);
            out[size_t(t * n_embd + c)] = float(acc);
        }
    }
    return out;
}

double rel_rms(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

} // namespace

TEST_CASE("MoeExecutor separate and fused banks across Q4_K/Q5_K/Q6_K, shared expert, inactive routes, T=0,1,7,64") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 512;
    constexpr int64_t n_ff = 256;
    constexpr int n_expert = 16;
    constexpr int top_k = 4;
    constexpr int max_tokens = 64;

    // Layer 0: separate Q4_K gate/up + Q5_K down.
    const auto l0_gate_b = make_random_quant_bank(QuantType::Q4_K, n_embd, n_ff, n_expert, 101);
    const auto l0_up_b = make_random_quant_bank(QuantType::Q4_K, n_embd, n_ff, n_expert, 102);
    const auto l0_down_b = make_random_quant_bank(QuantType::Q5_K, n_ff, n_embd, n_expert, 103);
    const TensorInfo l0_gate = make_bank_tensor("l0.gate", QuantType::Q4_K, n_embd, n_ff, n_expert, l0_gate_b);
    const TensorInfo l0_up = make_bank_tensor("l0.up", QuantType::Q4_K, n_embd, n_ff, n_expert, l0_up_b);
    const TensorInfo l0_down = make_bank_tensor("l0.down", QuantType::Q5_K, n_ff, n_embd, n_expert, l0_down_b);

    // Layer 1: fused gate_up packed from the exact same layer-0 bytes so separate vs fused can also be cross-checked.
    const size_t l0_mat_bytes = l0_gate_b.size() / size_t(n_expert);
    const auto l1_gu_b = pack_fused_gate_up(l0_gate_b, l0_up_b, l0_mat_bytes, n_expert);
    const TensorInfo l1_gu = make_bank_tensor("l1.gate_up", QuantType::Q4_K, n_embd, 2 * n_ff, n_expert, l1_gu_b);

    // Layer 2: separate Q5_K gate/up + Q6_K down.
    const auto l2_gate_b = make_random_quant_bank(QuantType::Q5_K, n_embd, n_ff, n_expert, 201);
    const auto l2_up_b = make_random_quant_bank(QuantType::Q5_K, n_embd, n_ff, n_expert, 202);
    const auto l2_down_b = make_random_quant_bank(QuantType::Q6_K, n_ff, n_embd, n_expert, 203);
    const TensorInfo l2_gate = make_bank_tensor("l2.gate", QuantType::Q5_K, n_embd, n_ff, n_expert, l2_gate_b);
    const TensorInfo l2_up = make_bank_tensor("l2.up", QuantType::Q5_K, n_embd, n_ff, n_expert, l2_up_b);
    const TensorInfo l2_down = make_bank_tensor("l2.down", QuantType::Q6_K, n_ff, n_embd, n_expert, l2_down_b);

    const std::vector<MoeLayerDesc> descs = {
        MoeLayerDesc{
            .layer = 0, .n_expert = n_expert, .top_k = top_k, .gate = &l0_gate, .up = &l0_up, .down = &l0_down},
        MoeLayerDesc{.layer = 1, .n_expert = n_expert, .top_k = top_k, .gate_up = &l1_gu, .down = &l0_down},
        MoeLayerDesc{
            .layer = 2, .n_expert = n_expert, .top_k = top_k, .gate = &l2_gate, .up = &l2_up, .down = &l2_down},
    };
    ExpertStore store = must(ExpertStore::load(descs, detect_cpu()));
    MoeExecutor exec = must(MoeExecutor::create(store, 0, max_tokens));
    CHECK(exec.max_tokens() == max_tokens);

    // Invalid max_tokens rejected.
    CHECK(!MoeExecutor::create(store, 0, 0).ok());

    std::mt19937 rng(42);
    for (const int64_t T : {int64_t(0), int64_t(1), int64_t(7), int64_t(64)}) {
        CAPTURE(T);
        if (T == 0) {
            // T = 0 is a no-op and must not dereference pointers or fail.
            exec.run(0, nullptr, nullptr, nullptr, 0, nullptr, stream.get());
            stream.sync();
            continue;
        }

        const auto x = random_floats(size_t(T * n_embd), uint64_t(1000 + T));
        std::vector<int32_t> ids(size_t(T * top_k));
        std::vector<float> weights(size_t(T * top_k));
        for (int64_t t = 0; t < T; ++t) {
            std::vector<int32_t> pool(n_expert);
            for (int e = 0; e < n_expert; ++e)
                pool[size_t(e)] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            float wsum = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                ids[size_t(t * top_k + j)] = pool[size_t(j)];
                weights[size_t(t * top_k + j)] = 0.1f + 0.1f * float(j + 1);
                wsum += weights[size_t(t * top_k + j)];
            }
            for (int j = 0; j < top_k; ++j)
                weights[size_t(t * top_k + j)] /= wsum;
        }
        // Mark some routes inactive (< 0), including an all-inactive token when T >= 7.
        ids[1] = -1;
        if (T >= 7) {
            for (int j = 0; j < top_k; ++j)
                ids[size_t(3 * top_k + j)] = -1;
        }

        const auto shared = random_floats(size_t(T * n_embd), uint64_t(2000 + T));
        constexpr int64_t gate_stride = 257; // matches merged [T, 257] router + shared_scale layout
        const auto gate_logits = random_floats(size_t(T * gate_stride), uint64_t(3000 + T));

        auto d_x = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        auto d_ids = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
        auto d_w = must(gpu::DeviceBuffer::create(0, weights.size() * sizeof(float)));
        auto d_sh = must(gpu::DeviceBuffer::create(0, shared.size() * sizeof(float)));
        auto d_gl = must(gpu::DeviceBuffer::create(0, gate_logits.size() * sizeof(float)));
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
        gpu::copy_async(d_x.data(), x.data(), d_x.bytes(), stream);
        gpu::copy_async(d_ids.data(), ids.data(), d_ids.bytes(), stream);
        gpu::copy_async(d_w.data(), weights.data(), d_w.bytes(), stream);
        gpu::copy_async(d_sh.data(), shared.data(), d_sh.bytes(), stream);
        gpu::copy_async(d_gl.data(), gate_logits.data(), d_gl.bytes(), stream);

        std::vector<float> l0_out_routed;
        for (int layer : {0, 1, 2}) {
            CAPTURE(layer);
            // Without shared expert
            exec.run(layer, as<float>(d_x.data()), as<int32_t>(d_ids.data()), as<float>(d_w.data()), T,
                     as<float>(d_out.data()), stream.get());
            std::vector<float> got(size_t(T * n_embd));
            gpu::copy_async(got.data(), d_out.data(), d_out.bytes(), stream);
            stream.sync();
            const auto ref = reference_moe(store.host_banks(layer), x, ids, weights, T, nullptr, nullptr, 0, stream);
            CHECK(rel_rms(got, ref) < 1e-5);
            if (layer == 0)
                l0_out_routed = got;
            if (layer == 1)
                CHECK(rel_rms(got, l0_out_routed) < 1e-5); // fused gate_up matches separate gate + up

            // With gated shared expert (strided gate_logits, matching router_and_shared_scale)
            exec.run(layer, as<float>(d_x.data()), as<int32_t>(d_ids.data()), as<float>(d_w.data()), T,
                     as<float>(d_out.data()), stream.get(), as<float>(d_sh.data()), as<float>(d_gl.data()),
                     gate_stride);
            gpu::copy_async(got.data(), d_out.data(), d_out.bytes(), stream);
            stream.sync();
            const auto ref_sh =
                reference_moe(store.host_banks(layer), x, ids, weights, T, &shared, &gate_logits, gate_stride, stream);
            CHECK(rel_rms(got, ref_sh) < 1e-5);
        }
    }
}
