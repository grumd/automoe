// GPU tests for MoeExecutor and its VRAM expert cache: bit-identical to the same kernels run zero-copy on the host
// banks (separate and fused gate/up, Q4_K/Q5_K/Q6_K, shared expert on and off, decode to all-experts prefill), hit
// and miss counts through eviction, pools and their split, the floor, and CUDA graph replay.

#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/cpu_quant.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "runtime/cpu_moe.h"
#include "runtime/moe.h"
#include "runtime/tuner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <thread>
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
    const size_t total_blocks = size_t(n_matrices * n_out) * size_t(n_in / q->block_elems);
    std::vector<std::byte> data(total_blocks * q->block_bytes);
    std::mt19937_64 rng(seed);
    if (type == QuantType::BF16) {
        // Random bytes would mostly be NaN/Inf; store rounded finite values instead.
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (size_t i = 0; i < data.size() / 2; ++i) {
            const float v = dist(rng);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            const uint16_t h = uint16_t(bits >> 16);
            std::memcpy(data.data() + 2 * i, &h, sizeof(h));
        }
        return data;
    }
    for (size_t i = 0; i < data.size(); i += 8) {
        const uint64_t r = rng();
        std::memcpy(data.data() + i, &r, std::min<size_t>(8, data.size() - i));
    }
    const uint16_t d_bits = 0x2000, dmin_bits = 0x1c00;
    for (size_t b = 0; b < total_blocks; ++b) {
        std::byte* blk = data.data() + b * q->block_bytes;
        if (type == QuantType::Q4_K || type == QuantType::Q5_K) {
            std::memcpy(blk, &d_bits, 2);
            std::memcpy(blk + 2, &dmin_bits, 2);
        } else if (type == QuantType::Q6_K) {
            std::memcpy(blk + 208, &d_bits, 2);
        } else if (type == QuantType::Q8_0 || type == QuantType::Q4_0) {
            std::memcpy(blk, &d_bits, 2);
        } else if (type == QuantType::MXFP4) {
            blk[0] = std::byte{0x7c}; // E8M0 2^-3, finite E2M1 values
        }
    }
    return data;
}

inline float clamped_sqr_relu_host(float x) {
    const float t = std::max(16.0f * std::tanh(x * (1.0f / 16.0f)), 0.0f);
    return t * t;
}

// A Q4_K bank whose every byte but the scales is 0xff: left behind in a buffer and read as another type's fp16
// scales, those bytes are NaN.
std::vector<std::byte> make_saturated_q4_k_bank(int64_t n_in, int64_t n_out, int64_t n_matrices) {
    const QuantInfo* q = quant_info(QuantType::Q4_K);
    const size_t total_blocks = size_t(n_matrices * n_out) * size_t(n_in / q->block_elems);
    std::vector<std::byte> data(total_blocks * q->block_bytes, std::byte{0xff});
    const uint16_t d_bits = 0x2000, dmin_bits = 0x1c00;
    for (size_t b = 0; b < total_blocks; ++b) {
        std::memcpy(data.data() + b * q->block_bytes, &d_bits, 2);
        std::memcpy(data.data() + b * q->block_bytes + 2, &dmin_bits, 2);
    }
    return data;
}

// Packs separate gate and up banks into one gate_up bank: each expert's gate rows, then its up rows.
std::vector<std::byte> pack_fused_gate_up(const std::vector<std::byte>& gate, const std::vector<std::byte>& up,
                                          int64_t n_matrices) {
    const size_t matrix_bytes = gate.size() / size_t(n_matrices);
    std::vector<std::byte> fused(2 * gate.size());
    for (int64_t e = 0; e < n_matrices; ++e) {
        std::byte* dst = fused.data() + size_t(e) * 2 * matrix_bytes;
        std::memcpy(dst, gate.data() + size_t(e) * matrix_bytes, matrix_bytes);
        std::memcpy(dst + matrix_bytes, up.data() + size_t(e) * matrix_bytes, matrix_bytes);
    }
    return fused;
}

std::vector<float> random_floats(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> v(n);
    for (float& x : v)
        x = dist(rng);
    return v;
}

// Expert banks for a set of layers; TensorInfos point into the owned storage.
struct Banks {
    std::vector<std::vector<std::byte>> storage;
    std::vector<TensorInfo> tensors;
    std::vector<MoeLayerDesc> descs;

    explicit Banks(size_t max_tensors) { tensors.reserve(max_tensors); }

    const TensorInfo* add(std::vector<std::byte> data, QuantType type, int64_t n_in, int64_t n_out, int64_t n_mat) {
        storage.push_back(std::move(data));
        TensorInfo t;
        t.name = "bank" + std::to_string(tensors.size());
        t.type = type;
        t.n_dims = 3;
        t.ne = {n_in, n_out, n_mat, 1};
        t.bytes = storage.back().size();
        t.data = storage.back().data();
        REQUIRE(tensors.size() < tensors.capacity());
        tensors.push_back(t);
        return &tensors.back();
    }
    // A layer with separate gate/up of type gu and down of type dn.
    void separate(int layer, int n_expert, int top_k, int64_t n_embd, int64_t n_ff, QuantType gu, QuantType dn,
                  uint64_t seed, float glu_clamp = 0.0f) {
        const TensorInfo* g = add(make_random_quant_bank(gu, n_embd, n_ff, n_expert, seed), gu, n_embd, n_ff, n_expert);
        const TensorInfo* u =
            add(make_random_quant_bank(gu, n_embd, n_ff, n_expert, seed + 1), gu, n_embd, n_ff, n_expert);
        const TensorInfo* d =
            add(make_random_quant_bank(dn, n_ff, n_embd, n_expert, seed + 2), dn, n_ff, n_embd, n_expert);
        descs.push_back({.layer = layer,
                         .n_expert = n_expert,
                         .top_k = top_k,
                         .gate = g,
                         .up = u,
                         .down = d,
                         .glu_clamp = glu_clamp});
    }
    // A layer with ungated up/down banks (clamped squared-ReLU).
    void ungated(int layer, int n_expert, int top_k, int64_t n_embd, int64_t n_ff, QuantType type, uint64_t seed) {
        const TensorInfo* u =
            add(make_random_quant_bank(type, n_embd, n_ff, n_expert, seed), type, n_embd, n_ff, n_expert);
        const TensorInfo* d =
            add(make_random_quant_bank(type, n_ff, n_embd, n_expert, seed + 1), type, n_ff, n_embd, n_expert);
        descs.push_back({.layer = layer,
                         .n_expert = n_expert,
                         .top_k = top_k,
                         .up = u,
                         .down = d,
                         .ungated = true,
                         .unary_act = kernels::UnaryAct::ClampedSqrRelu});
    }
    // A layer with fused gate_up made from another layer's gate and up bytes, and that layer's down.
    void fused_from(int layer, const MoeLayerDesc& src) {
        const TensorInfo* gu = add(pack_fused_gate_up(*find(src.gate), *find(src.up), src.n_expert), src.gate->type,
                                   src.gate->ne[0], 2 * src.gate->ne[1], src.n_expert);
        descs.push_back({.layer = layer,
                         .n_expert = src.n_expert,
                         .top_k = src.top_k,
                         .gate_up = gu,
                         .down = src.down,
                         .act = src.act,
                         .glu_clamp = src.glu_clamp});
    }
    const std::vector<std::byte>* find(const TensorInfo* t) const { return &storage[size_t(t - tensors.data())]; }
};

struct DeviceInputs {
    gpu::DeviceBuffer x, ids, w, sh, gl, out;
};

constexpr int64_t kGateStride = 257; // the merged [T, 257] router + shared-scale layout

DeviceInputs device_inputs(int64_t max_tokens, int top_k, int64_t n_embd) {
    return {must(gpu::DeviceBuffer::create(0, size_t(max_tokens * n_embd) * sizeof(float))),
            must(gpu::DeviceBuffer::create(0, size_t(max_tokens * top_k) * sizeof(int32_t))),
            must(gpu::DeviceBuffer::create(0, size_t(max_tokens * top_k) * sizeof(float))),
            must(gpu::DeviceBuffer::create(0, size_t(max_tokens * n_embd) * sizeof(float))),
            must(gpu::DeviceBuffer::create(0, size_t(max_tokens * kGateStride) * sizeof(float))),
            must(gpu::DeviceBuffer::create(0, size_t(max_tokens * n_embd) * sizeof(float)))};
}

// Uploads random activations, weights and shared-expert inputs for T tokens with the given route ids.
void upload_inputs(DeviceInputs& in, const std::vector<int32_t>& ids, int64_t T, int top_k, int64_t n_embd,
                   uint64_t seed, const gpu::Stream& stream) {
    const auto x = random_floats(size_t(T * n_embd), seed);
    const auto sh = random_floats(size_t(T * n_embd), seed + 1);
    const auto gl = random_floats(size_t(T * kGateStride), seed + 2);
    std::vector<float> w(size_t(T * top_k));
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.05f + 0.1f * float(i % size_t(top_k));
    gpu::copy_async(in.x.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::copy_async(in.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    gpu::copy_async(in.w.data(), w.data(), w.size() * sizeof(float), stream);
    gpu::copy_async(in.sh.data(), sh.data(), sh.size() * sizeof(float), stream);
    gpu::copy_async(in.gl.data(), gl.data(), gl.size() * sizeof(float), stream);
}

std::vector<float> download(const gpu::DeviceBuffer& buf, size_t n, const gpu::Stream& stream) {
    std::vector<float> v(n);
    gpu::copy_async(v.data(), buf.data(), n * sizeof(float), stream);
    stream.sync();
    return v;
}

// The oracle: the executor's kernels called directly on the zero-copy host banks with expert ids.
std::vector<float> oracle(const ExpertStore::LayerBanks& banks, const DeviceInputs& in, int64_t T, bool shared,
                          const gpu::Stream& stream) {
    ExpertStore::LayerBanks b = banks;
    std::vector<gpu::DeviceBuffer> scales;
    kernels::BankView* const views[] = {&b.gate, &b.up, &b.gate_up, &b.down};
    for (size_t i = 0; i < b.scales.size(); ++i) {
        if (b.scales[i].empty())
            continue;
        const size_t bytes = b.scales[i].size() * sizeof(float);
        scales.push_back(must(gpu::DeviceBuffer::create(0, bytes)));
        gpu::copy_async(scales.back().data(), b.scales[i].data(), bytes, stream);
        views[i]->scales = as<const float>(scales.back().data());
    }
    const int top_k = b.top_k;
    const int64_t n_rows = T * top_k, n_ff = b.down.n_in, n_embd = b.down.n_out;
    const bool fused = b.gate_up.data != nullptr;
    size_t ws_bytes = 256;
    for (const kernels::BankView* v : {&b.gate, &b.up, &b.gate_up}) {
        if (v->data != nullptr)
            ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(v->type, v->n_in, v->n_matrices,
                                                                              v->n_matrices, T, top_k));
    }
    ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(b.down.type, b.down.n_in, b.down.n_matrices,
                                                                      b.down.n_matrices, T, top_k, true));
    auto ws_buf = must(gpu::DeviceBuffer::create(0, ws_bytes));
    auto gate = must(gpu::DeviceBuffer::create(0, size_t(n_rows * 2 * n_ff) * sizeof(float)));
    auto up = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_ff) * sizeof(float)));
    auto act = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_ff) * sizeof(float)));
    auto routed = must(gpu::DeviceBuffer::create(0, size_t(n_rows * n_embd) * sizeof(float)));
    auto out = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
    const kernels::Workspace ws{ws_buf.data(), ws_bytes};
    const auto* x = as<const float>(in.x.data());
    const auto* ids = as<const int32_t>(in.ids.data());
    const cudaStream_t s = stream.get();
    if (b.ungated) {
        kernels::matmul_ids(b.up, b.up.n_matrices, x, ids, T, top_k, as<float>(gate.data()), ws, s);
        kernels::unary_act(b.unary_act, as<float>(gate.data()), as<float>(act.data()), n_rows * n_ff, s);
    } else if (fused) {
        kernels::matmul_ids(b.gate_up, b.gate_up.n_matrices, x, ids, T, top_k, as<float>(gate.data()), ws, s);
        kernels::glu(b.act, as<float>(gate.data()), as<float>(act.data()), n_rows, n_ff, s, b.glu_clamp);
    } else {
        kernels::matmul_ids(b.gate, b.gate.n_matrices, x, ids, T, top_k, as<float>(gate.data()), ws, s);
        kernels::matmul_ids(b.up, b.up.n_matrices, x, ids, T, top_k, as<float>(up.data()), ws, s);
        kernels::glu(b.act, as<float>(gate.data()), as<float>(up.data()), as<float>(act.data()), n_rows, n_ff, s,
                     b.glu_clamp);
    }
    kernels::matmul_ids(b.down, b.down.n_matrices, as<float>(act.data()), ids, T, top_k, as<float>(routed.data()), ws,
                        s, true);
    kernels::moe_combine(
        as<float>(routed.data()), as<const float>(in.w.data()), ids, shared ? as<const float>(in.sh.data()) : nullptr,
        shared ? as<const float>(in.gl.data()) : nullptr, kGateStride, as<float>(out.data()), T, top_k, n_embd, s);
    return download(out, size_t(T * n_embd), stream);
}

// Host reference for one MoE layer, independent of the GPU kernels: each route's gate, up and down through
// cpu_quant_gemm (checked against ggml by cpu_quant_oracle_test), the activation and the weighted sum in double.
std::vector<float> host_reference(const ExpertStore::LayerBanks& b, const std::vector<float>& x,
                                  const std::vector<int32_t>& ids, const std::vector<float>& w, int64_t T) {
    const int top_k = b.top_k;
    const int64_t n_ff = b.down.n_in, n_embd = b.down.n_out;
    std::vector<double> acc(size_t(T * n_embd), 0.0);
    std::vector<float> gate(static_cast<size_t>(n_ff)), up(static_cast<size_t>(n_ff)), act(static_cast<size_t>(n_ff)),
        y(static_cast<size_t>(n_embd));
    for (int64_t t = 0; t < T; ++t) {
        const float* xp = x.data() + t * n_embd;
        for (int j = 0; j < top_k; ++j) {
            const int32_t e = ids[size_t(t * top_k + j)];
            if (b.ungated) {
                const auto* u = static_cast<const uint8_t*>(b.up.data) + uint64_t(e) * b.up.matrix_bytes;
                kernels::cpu_quant_gemm(b.up.type, u, b.up.row_bytes, n_embd, 0, n_ff, &xp, 1, up.data(), n_ff);
                for (int64_t i = 0; i < n_ff; ++i)
                    act[size_t(i)] = clamped_sqr_relu_host(up[size_t(i)]);
            } else {
                if (b.gate_up.data != nullptr) {
                    const auto* m = static_cast<const uint8_t*>(b.gate_up.data) + uint64_t(e) * b.gate_up.matrix_bytes;
                    kernels::cpu_quant_gemm(b.gate_up.type, m, b.gate_up.row_bytes, n_embd, 0, n_ff, &xp, 1,
                                            gate.data(), n_ff);
                    kernels::cpu_quant_gemm(b.gate_up.type, m, b.gate_up.row_bytes, n_embd, n_ff, 2 * n_ff, &xp, 1,
                                            up.data(), n_ff);
                } else {
                    const auto* g = static_cast<const uint8_t*>(b.gate.data) + uint64_t(e) * b.gate.matrix_bytes;
                    const auto* u = static_cast<const uint8_t*>(b.up.data) + uint64_t(e) * b.up.matrix_bytes;
                    kernels::cpu_quant_gemm(b.gate.type, g, b.gate.row_bytes, n_embd, 0, n_ff, &xp, 1, gate.data(),
                                            n_ff);
                    kernels::cpu_quant_gemm(b.up.type, u, b.up.row_bytes, n_embd, 0, n_ff, &xp, 1, up.data(), n_ff);
                }
                for (int64_t i = 0; i < n_ff; ++i) {
                    double g = gate[size_t(i)];
                    double u = up[size_t(i)];
                    if (b.act == kernels::GluAct::Silu && b.glu_clamp > 0.0f) {
                        g = std::min(g, double(b.glu_clamp));
                        u = std::clamp(u, -double(b.glu_clamp), double(b.glu_clamp));
                    }
                    const double a =
                        b.act == kernels::GluAct::Silu
                            ? g / (1.0 + std::exp(-g))
                            : 0.5 * g *
                                  (1.0 + std::tanh(std::sqrt(2.0 / std::numbers::pi) * g * (1.0 + 0.044715 * g * g)));
                    act[size_t(i)] = float(a * u);
                }
            }
            const float* ap = act.data();
            const auto* d = static_cast<const uint8_t*>(b.down.data) + uint64_t(e) * b.down.matrix_bytes;
            kernels::cpu_quant_gemm(b.down.type, d, b.down.row_bytes, n_ff, 0, n_embd, &ap, 1, y.data(), n_embd);
            const double wt = w[size_t(t * top_k + j)];
            for (int64_t c = 0; c < n_embd; ++c)
                acc[size_t(t * n_embd + c)] += wt * double(y[size_t(c)]);
        }
    }
    return {acc.begin(), acc.end()};
}

double rel_rms_of(const std::vector<float>& got, const std::vector<float>& ref) {
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        d2 += d * d;
        r2 += double(ref[i]) * double(ref[i]);
    }
    return r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
}

// Reference matching MoeExecutor::run's token slicing when live pool slots are below n_expert.
std::vector<float> sliced_oracle(const ExpertStore::LayerBanks& b, DeviceInputs& in, int64_t T, int64_t slice_cap,
                                 bool shared, const gpu::Stream& stream) {
    if (T <= slice_cap)
        return oracle(b, in, T, shared, stream);
    const int top_k = b.top_k;
    const int64_t n_embd = b.down.n_out;
    std::vector<float> out;
    out.reserve(size_t(T * n_embd));
    DeviceInputs slice_in = device_inputs(slice_cap, top_k, n_embd);
    for (int64_t t0 = 0; t0 < T; t0 += slice_cap) {
        const int64_t nt = std::min<int64_t>(slice_cap, T - t0);
        gpu::copy_async(slice_in.x.data(), as<const float>(in.x.data()) + t0 * n_embd,
                        size_t(nt * n_embd) * sizeof(float), stream);
        gpu::copy_async(slice_in.ids.data(), as<const int32_t>(in.ids.data()) + t0 * top_k,
                        size_t(nt * top_k) * sizeof(int32_t), stream);
        gpu::copy_async(slice_in.w.data(), as<const float>(in.w.data()) + t0 * top_k,
                        size_t(nt * top_k) * sizeof(float), stream);
        if (shared) {
            gpu::copy_async(slice_in.sh.data(), as<const float>(in.sh.data()) + t0 * n_embd,
                            size_t(nt * n_embd) * sizeof(float), stream);
            gpu::copy_async(slice_in.gl.data(), as<const float>(in.gl.data()) + t0 * kGateStride,
                            size_t(nt * kGateStride) * sizeof(float), stream);
        }
        const auto part = oracle(b, slice_in, nt, shared, stream);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

std::vector<float> run(MoeExecutor& exec, int layer, DeviceInputs& in, int64_t T, bool shared, int64_t n_embd,
                       const gpu::Stream& stream) {
    exec.run(layer, as<float>(in.x.data()), as<int32_t>(in.ids.data()), as<float>(in.w.data()), T,
             as<float>(in.out.data()), stream.get(), shared ? as<float>(in.sh.data()) : nullptr,
             shared ? as<float>(in.gl.data()) : nullptr, kGateStride);
    return download(in.out, size_t(T * n_embd), stream);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// T tokens of distinct routes; with T * top_k >= n_expert every expert is active.
std::vector<int32_t> routes(int64_t T, int top_k, int n_expert, std::mt19937& rng) {
    std::vector<int32_t> perm(static_cast<size_t>(n_expert));
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    const int64_t start = std::uniform_int_distribution<int64_t>(0, n_expert - 1)(rng);
    std::vector<int32_t> ids(size_t(T * top_k));
    for (size_t r = 0; r < ids.size(); ++r)
        ids[r] = perm[size_t((start + int64_t(r)) % n_expert)];
    return ids;
}

uint64_t misses(const MoeCacheStats& s) {
    uint64_t n = 0;
    for (const auto& l : s.layers)
        n += l.misses;
    return n;
}

} // namespace

TEST_CASE("MoeExecutor matches the zero-copy kernels bit for bit, from decode to an all-experts prefill") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // The real model's widths and expert count, and a small shape (16 experts, long rows) where MMQ's stream-k
    // splits tiles across blocks at 40-56 tokens: the cache must match either way.
    struct Shape {
        int64_t n_embd, n_ff;
        int n_expert, top_k;
    };
    for (const Shape sh : {Shape{512, 512, 256, 8}, Shape{2048, 256, 16, 4}}) {
        CAPTURE(sh.n_expert);
        constexpr int64_t max_tokens = 64;
        const int64_t n_embd = sh.n_embd;
        const int n_expert = sh.n_expert, top_k = sh.top_k;
        // Pools: layers 0-1 (two layers, so up to 2E slots), layer 2 (layer 0 with gate and up fused, E slots at
        // most) and layers 3-4. The one-layer pool binds the floor, so the others hold between E and 2E slots.
        Banks banks(15);
        banks.separate(0, n_expert, top_k, n_embd, sh.n_ff, QuantType::Q4_K, QuantType::Q5_K, 100);
        banks.separate(1, n_expert, top_k, n_embd, sh.n_ff, QuantType::Q4_K, QuantType::Q5_K, 110);
        banks.fused_from(2, banks.descs[0]);
        banks.separate(3, n_expert, top_k, n_embd, sh.n_ff, QuantType::Q5_K, QuantType::Q6_K, 200);
        banks.separate(4, n_expert, top_k, n_embd, sh.n_ff, QuantType::Q5_K, QuantType::Q6_K, 210);
        ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
        DeviceInputs in = device_inputs(max_tokens, top_k, n_embd);
        CHECK(!MoeExecutor::create(store, 0, 0, MoeExecutor::cache_floor_bytes(store)).ok());

        const size_t floor = MoeExecutor::cache_floor_bytes(store);
        for (const size_t cache_bytes : {floor, floor + floor / 16}) {
            CAPTURE(cache_bytes);
            MoeExecutor exec = must(MoeExecutor::create(store, 0, int(max_tokens), cache_bytes));
            CHECK(exec.max_tokens() == max_tokens);
            exec.run(0, nullptr, nullptr, nullptr, 0, nullptr, stream.get()); // T = 0 is a no-op
            const MoeCacheStats s0 = exec.stats(stream.get());
            REQUIRE(s0.pools.size() == 3);
            const int floor_s = std::min(n_expert, std::max(64, top_k * 8));
            CHECK(s0.pools[0].slots >= floor_s);
            CHECK(s0.pools[0].slots <= 2 * n_expert);
            CHECK(s0.pools[1].slots >= floor_s);
            CHECK(s0.pools[1].slots <= n_expert);
            CHECK(s0.pools[2].slots >= floor_s);
            CHECK(s0.pools[2].slots < 2 * n_expert);
            if (cache_bytes > floor) {
                CHECK(s0.pools[0].slots > floor_s);
                if (floor_s < n_expert)
                    CHECK(s0.pools[1].slots > floor_s);
                CHECK(s0.pools[2].slots > floor_s);
            }

            std::mt19937 rng(42);
            uint64_t seed = 1000;
            // Decode (mmvq), few-row MMQ, MMQ prefills (every expert active from 32 tokens on) that evict in pool 2,
            // then decode again.
            const std::vector<int64_t> sizes = {1, 2, 8, 16, 40, 64, 1, 8, 48, 56, 64, 2};
            for (const int64_t T : sizes) {
                for (int layer : {0, 1, 2, 3, 4}) {
                    for (const bool shared : {false, true}) {
                        CAPTURE(T);
                        CAPTURE(layer);
                        CAPTURE(shared);
                        std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
                        ids[1] = -1; // an inactive route
                        upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
                        const auto got = run(exec, layer, in, T, shared, n_embd, stream);
                        const int p_idx = s0.layers[size_t(layer)].pool;
                        const int p_slots = s0.pools[size_t(p_idx)].slots;
                        const int64_t slice_cap =
                            p_slots < n_expert ? std::max<int64_t>(1, int64_t(p_slots) / top_k) : max_tokens;
                        CHECK(same_bits(got, sliced_oracle(store.host_banks(layer), in, T, slice_cap, shared, stream)));
                    }
                }
            }
            const MoeCacheStats s = exec.stats(stream.get());
            uint64_t expected_calls = 0;
            const int64_t p0_cap =
                s.pools[0].slots < n_expert ? std::max<int64_t>(1, int64_t(s.pools[0].slots) / top_k) : max_tokens;
            for (const int64_t T : sizes)
                expected_calls += 2 * uint64_t((T + p0_cap - 1) / p0_cap);
            CHECK(s.layers[0].calls == expected_calls);
            uint64_t pool2_misses = 0;
            for (const auto& l : s.layers)
                pool2_misses += l.pool == 2 ? l.misses : 0;
            CHECK(pool2_misses > uint64_t(s.pools[2].slots)); // it evicted
        }
    }
}

TEST_CASE("MoeExecutor runs a BF16 expert bank (the MTP block's type) through the float routed matmul") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 8, top_k = 2;
    constexpr int64_t max_tokens = 32;
    Banks banks(3);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::BF16, QuantType::BF16, 950);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CHECK(store.host_banks(0).down.matrix_bytes == uint64_t(2 * n_ff * n_embd));
    DeviceInputs in = device_inputs(max_tokens, top_k, n_embd);
    MoeExecutor exec = must(MoeExecutor::create(store, 0, int(max_tokens), MoeExecutor::cache_floor_bytes(store)));
    std::mt19937 rng(77);
    uint64_t seed = 9000;
    // Decode to warm-up width: the MTP block runs 1-token drafts and up to 32 tokens while warming up.
    for (const int64_t T : {1, 2, 8, 16, 32}) {
        CAPTURE(T);
        for (const bool shared : {false, true}) {
            std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            ids[1] = -1; // an inactive route
            upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
            const auto got = run(exec, 0, in, T, shared, n_embd, stream);
            CHECK(std::isfinite(got[0]));
            CHECK(same_bits(got, oracle(store.host_banks(0), in, T, shared, stream)));
        }
    }
}

TEST_CASE("MoeExecutor counts hits and misses through eviction at and above the floor") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 8, top_k = 2;
    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q6_K, 300);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q6_K, 400);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    DeviceInputs in = device_inputs(4, top_k, n_embd);
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    const size_t slot_bytes = floor / n_expert; // one pool of 2 layers: the floor is E slots

    struct Call {
        int layer;
        std::vector<int32_t> ids;
        uint64_t misses_at_floor, misses_above; // above: 10 slots
    };
    const std::vector<Call> script = {
        {0, {0, 1}, 2, 2},                   // empty slots 0, 1
        {0, {1, 0}, 0, 0},                   // hits
        {1, {0, 1, 2, 3, 4, 5, 6, 7}, 8, 8}, // floor: 6 empty slots, then layer 0's two; above: 8 empty slots
        {0, {0, 1}, 2, 0},                   // floor: evicted before; above: still cached
        {1, {7, 6, 5, 4, 3, 2, 1, 0}, 2, 0}, // floor: layer 0 took two of layer 1's slots back
        {1, {0, 7, -1, -1}, 0, 0},           // hits with inactive routes
    };
    for (const bool above : {false, true}) {
        CAPTURE(above);
        MoeExecutor exec = must(MoeExecutor::create(store, 0, 4, above ? 10 * slot_bytes : floor));
        CHECK(exec.stats(stream.get()).pools[0].slots == (above ? 10 : n_expert));
        uint64_t seed = 7000, total = 0;
        for (size_t i = 0; i < script.size(); ++i) {
            CAPTURE(i);
            const Call& c = script[i];
            const int64_t T = int64_t(c.ids.size()) / top_k;
            upload_inputs(in, c.ids, T, top_k, n_embd, ++seed, stream);
            const auto got = run(exec, c.layer, in, T, true, n_embd, stream);
            CHECK(same_bits(got, oracle(store.host_banks(c.layer), in, T, true, stream)));
            const uint64_t now = misses(exec.stats(stream.get()));
            CHECK(now - total == (above ? c.misses_above : c.misses_at_floor));
            total = now;
        }
        const MoeCacheStats s = exec.stats(stream.get());
        CHECK(s.layers[0].calls == 3);
        CHECK(s.layers[1].calls == 3);
        CHECK(s.layers[0].active == 6);
        CHECK(s.layers[1].active == 18);
    }
}

TEST_CASE("MoeExecutor splits slots between layouts by layer count and fails below the floor; the RAM budget") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 8, top_k = 2;
    Banks banks(12);
    for (int l = 0; l < 3; ++l)
        banks.separate(l, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 500 + 10 * uint64_t(l));
    banks.separate(3, n_expert, top_k, n_embd, n_ff, QuantType::Q5_K, QuantType::Q6_K, 600);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));

    const auto expert_bytes = [&](int layer) {
        const ExpertStore::LayerBanks& b = store.host_banks(layer);
        return size_t(b.gate.matrix_bytes + b.up.matrix_bytes + b.down.matrix_bytes);
    };
    const size_t sa = expert_bytes(0), sb = expert_bytes(3);
    // Floor is 1 full layer (n_expert) per pool; any extra budget above floor goes to pools with >1 layer.
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    CHECK(floor == size_t(n_expert) * sa + size_t(n_expert) * sb);

    for (const size_t cache : {floor, 3 * floor, size_t(1) << 40}) {
        CAPTURE(cache);
        MoeExecutor exec = must(MoeExecutor::create(store, 0, 4, cache));
        const MoeCacheStats s = exec.stats(stream.get());
        REQUIRE(s.pools.size() == 2);
        CHECK(s.pools[0].layout == "Q4_K/Q4_K/Q5_K");
        CHECK(s.pools[1].layout == "Q5_K/Q5_K/Q6_K");
        CHECK(s.pools[0].experts == 3 * n_expert);
        CHECK(s.pools[1].experts == n_expert);
        CHECK(size_t(s.pools[0].slots) == std::min(size_t(n_expert) + (cache - floor) / sa, size_t(3 * n_expert)));
        CHECK(size_t(s.pools[1].slots) == size_t(n_expert));
        CHECK((s.layers[0].pool == 0 && s.layers[2].pool == 0 && s.layers[3].pool == 1));
    }

    const auto below = MoeExecutor::create(store, 0, 4, floor - 1);
    REQUIRE(!below.ok());
    CAPTURE(below.error().message);
    CHECK(below.error().message.find("below the floor") != std::string::npos);
    CHECK(below.error().message.find(std::to_string(floor) + " B") != std::string::npos);

    // Banks larger than the RAM budget fail before pinning, naming the reserve to lower.
    const auto no_ram = ExpertStore::load(banks.descs, detect_cpu(), 4096);
    REQUIRE(!no_ram.ok());
    CHECK(no_ram.error().message.find("--keep-free-ram-mib") != std::string::npos);
}

TEST_CASE("MoeExecutor run replays from a CUDA graph like eager runs, through hits, misses and evictions") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 800);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 900);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    MoeExecutor graphed = must(MoeExecutor::create(store, 0, 4, floor));
    MoeExecutor eager = must(MoeExecutor::create(store, 0, 4, floor));
    DeviceInputs gin = device_inputs(4, top_k, n_embd);
    DeviceInputs ein = device_inputs(4, top_k, n_embd);

    // One decode call of layer 0, captured once; the route ids are written into its input buffer per replay.
    upload_inputs(gin, {0, 1, 2, 3}, 1, top_k, n_embd, 1, stream);
    gpu::Graph::begin_capture(stream);
    graphed.run(0, as<float>(gin.x.data()), as<int32_t>(gin.ids.data()), as<float>(gin.w.data()), 1,
                as<float>(gin.out.data()), stream.get(), as<float>(gin.sh.data()), as<float>(gin.gl.data()),
                kGateStride);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));
    CHECK(misses(graphed.stats(stream.get())) == 0); // capturing ran nothing

    std::mt19937 rng(5);
    std::vector<int32_t> ids;
    for (int step = 0; step < 24; ++step) {
        CAPTURE(step);
        // Every third step, layer 1 routes every expert eagerly on both executors, evicting layer 0's experts.
        if (step % 3 == 2) {
            const std::vector<int32_t> all = routes(4, top_k, n_expert, rng);
            upload_inputs(gin, all, 4, top_k, n_embd, 500 + uint64_t(step), stream);
            upload_inputs(ein, all, 4, top_k, n_embd, 500 + uint64_t(step), stream);
            CHECK(same_bits(run(graphed, 1, gin, 4, false, n_embd, stream),
                            run(eager, 1, ein, 4, false, n_embd, stream)));
        }
        // Repeat the previous routes now and then, so some replays are all hits.
        if (ids.empty() || step % 4 != 1)
            ids = routes(1, top_k, n_expert, rng);
        upload_inputs(gin, ids, 1, top_k, n_embd, 100 + uint64_t(step), stream);
        upload_inputs(ein, ids, 1, top_k, n_embd, 100 + uint64_t(step), stream);
        graph.launch(stream, uint64_t(step));
        const auto got = download(gin.out, size_t(n_embd), stream);
        CHECK(same_bits(got, run(eager, 0, ein, 1, true, n_embd, stream)));
        CHECK(same_bits(got, oracle(store.host_banks(0), ein, 1, true, stream)));
    }
    const MoeCacheStats g = graphed.stats(stream.get()), e = eager.stats(stream.get());
    for (int l : {0, 1}) {
        CHECK(g.layers[size_t(l)].calls == e.layers[size_t(l)].calls);
        CHECK(g.layers[size_t(l)].active == e.layers[size_t(l)].active);
        CHECK(g.layers[size_t(l)].misses == e.layers[size_t(l)].misses);
    }
    CHECK(g.layers[0].calls == 24);
    CHECK(g.layers[0].misses > 4);                  // layer 0 refetched after evictions
    CHECK(g.layers[0].misses < g.layers[0].active); // and hit sometimes
}

TEST_CASE("elastic MoeExecutor shrink preserves hot retired experts via compaction and keeps captured graphs valid") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // 2 layers, 32 experts each, large enough matrices so 64 slots span multiple 2 MiB chunks.
    constexpr int64_t n_embd = 512, n_ff = 512;
    constexpr int n_expert = 32, top_k = 4;
    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 1200);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 1300);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));

    const size_t floor = MoeExecutor::cache_floor_bytes(store); // 32 slots
    const size_t full = 2 * floor;                              // 64 slots (both layers fit)
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(64) << 20));
    const size_t total_chunks = pool.total_chunks();

    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_tokens=*/16, full, full));
    CHECK(exec.stats(stream.get()).pools[0].slots == 2 * n_expert);
    const size_t mapped_full = exec.mapped_cache_bytes();
    const size_t free_full = pool.free_chunks();
    CHECK(mapped_full > 0);
    CHECK(free_full < total_chunks);

    DeviceInputs in = device_inputs(16, top_k, n_embd);

    // Capture a decode graph (T=1, layer 1) BEFORE any resize.
    upload_inputs(in, {0, 1, 2, 3}, 1, top_k, n_embd, 10, stream);
    gpu::Graph::begin_capture(stream);
    exec.run(1, as<float>(in.x.data()), as<int32_t>(in.ids.data()), as<float>(in.w.data()), 1, as<float>(in.out.data()),
             stream.get(), as<float>(in.sh.data()), as<float>(in.gl.data()), kGateStride);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));

    // Step 1: load all 32 experts of layer 0 as a routed prefill -> occupies slots [0, 32) at usage 1 (demoted/cold).
    std::vector<int32_t> all_e(n_expert);
    std::iota(all_e.begin(), all_e.end(), 0);
    upload_inputs(in, all_e, n_expert / top_k, top_k, n_embd, 20, stream);
    CHECK(same_bits(run(exec, 0, in, n_expert / top_k, true, n_embd, stream),
                    oracle(store.host_banks(0), in, n_expert / top_k, true, stream)));

    // Step 2: load all 32 experts of layer 1 via decode calls (T=1, 4 experts each) -> occupies slots [32, 64) at
    // decode usage >= 2 (hotter than layer 0!).
    for (int i = 0; i < n_expert; i += top_k) {
        const std::vector<int32_t> sub(all_e.begin() + i, all_e.begin() + i + top_k);
        upload_inputs(in, sub, 1, top_k, n_embd, 21 + uint64_t(i), stream);
        CHECK(same_bits(run(exec, 1, in, 1, true, n_embd, stream), oracle(store.host_banks(1), in, 1, true, stream)));
    }
    const uint64_t misses_before_shrink = misses(exec.stats(stream.get()));
    CHECK(misses_before_shrink == 2 * n_expert);

    // Failing resize below floor leaves state untouched.
    CHECK(!exec.resize(floor - 1, stream.get()).ok());
    CHECK(exec.stats(stream.get()).pools[0].slots == 2 * n_expert);

    // Shrink to floor (32 slots): all 32 hot experts of layer 1 sit in retired range [32, 64) and must be compacted
    // into [0, 32), evicting all 32 cold experts of layer 0.
    must(exec.resize(floor, stream.get()));
    CHECK(exec.stats(stream.get()).pools[0].slots == n_expert);
    CHECK(exec.mapped_cache_bytes() < mapped_full);
    CHECK(pool.free_chunks() > free_full);

    // Re-route all 32 experts of layer 1: MUST have 0 misses and bit-identical output!
    upload_inputs(in, all_e, n_expert / top_k, top_k, n_embd, 22, stream);
    CHECK(same_bits(run(exec, 1, in, n_expert / top_k, true, n_embd, stream),
                    oracle(store.host_banks(1), in, n_expert / top_k, true, stream)));
    CHECK(misses(exec.stats(stream.get())) == misses_before_shrink);

    // Replay the pre-shrink CUDA graph on layer 1: 0 misses and bit-identical output!
    upload_inputs(in, {4, 5, 6, 7}, 1, top_k, n_embd, 23, stream);
    graph.launch(stream, 1);
    CHECK(same_bits(download(in.out, size_t(n_embd), stream), oracle(store.host_banks(1), in, 1, true, stream)));
    CHECK(misses(exec.stats(stream.get())) == misses_before_shrink);

    // Re-route 4 experts of layer 0 (which were evicted): MUST miss all 4 and still be bit-identical!
    upload_inputs(in, {0, 1, 2, 3}, 1, top_k, n_embd, 24, stream);
    CHECK(same_bits(run(exec, 0, in, 1, true, n_embd, stream), oracle(store.host_banks(0), in, 1, true, stream)));
    CHECK(misses(exec.stats(stream.get())) == misses_before_shrink + 4);

    // Grow back to full (64 slots) and replay the SAME CUDA graph + load layer 0 again.
    must(exec.resize(full, stream.get()));
    CHECK(exec.stats(stream.get()).pools[0].slots == 2 * n_expert);
    CHECK(exec.mapped_cache_bytes() == mapped_full);
    CHECK(pool.free_chunks() == free_full);

    upload_inputs(in, {8, 9, 10, 11}, 1, top_k, n_embd, 25, stream);
    graph.launch(stream, 2);
    CHECK(same_bits(download(in.out, size_t(n_embd), stream), oracle(store.host_banks(1), in, 1, true, stream)));
}

TEST_CASE("MoeExecutor streamed prefill matches oracle bit-for-bit, mixes hit-D2D/H2D, and preserves cache") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int kStreamTokens = MoeExecutor::kDefaultStreamCutoff + 32; // 544 > 512 -> streamed path
    Banks banks(9);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 2000);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 2100);
    banks.fused_from(2, banks.descs[0]);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kStreamTokens));
    CHECK(exec.mapped_prefill_bytes() == 0);
    const size_t free_before = pool.free_chunks();

    DeviceInputs in = device_inputs(kStreamTokens, top_k, n_embd);

    // Warm up half of layer 0 and half of layer 1 via decode calls (mixed hit-D2D + H2D misses during streaming).
    for (int l : {0, 1, 2}) {
        upload_inputs(in, {0, 1, 2, 3}, 1, top_k, n_embd, 3000 + uint64_t(l), stream);
        CHECK(same_bits(run(exec, l, in, 1, true, n_embd, stream), oracle(store.host_banks(l), in, 1, true, stream)));
    }
    const MoeCacheStats stats_before = exec.stats(stream.get());

    // Map elastic prefill scratch + 2-layer streaming double buffer.
    must(exec.resize_prefill(kStreamTokens, /*need_stream_buf=*/true));
    CHECK(exec.mapped_prefill_bytes() > 0);
    CHECK(pool.free_chunks() < free_before);
    CHECK(exec.max_tokens() == kStreamTokens);

    // Run streamed prefill across all 3 layers (N+1 prefetch on copy_stream).
    std::mt19937 rng(777);
    exec.begin_prefill(kStreamTokens, stream.get());
    for (int l : {0, 1, 2}) {
        CAPTURE(l);
        const std::vector<int32_t> ids = routes(kStreamTokens, top_k, n_expert, rng);
        upload_inputs(in, ids, kStreamTokens, top_k, n_embd, 4000 + uint64_t(l), stream);
        const auto got = run(exec, l, in, kStreamTokens, true, n_embd, stream);
        CHECK(same_bits(got, oracle(store.host_banks(l), in, kStreamTokens, true, stream)));
    }
    exec.end_prefill(stream.get());
    stream.sync();

    // Streamed prefill must not mutate decode cache stats or evict any decode working set!
    const MoeCacheStats stats_after = exec.stats(stream.get());
    for (int l : {0, 1, 2}) {
        CHECK(stats_after.layers[size_t(l)].calls == stats_before.layers[size_t(l)].calls);
        CHECK(stats_after.layers[size_t(l)].active == stats_before.layers[size_t(l)].active);
        CHECK(stats_after.layers[size_t(l)].misses == stats_before.layers[size_t(l)].misses);
    }

    // Release elastic prefill workspace -> 100% of chunks returned to ChunkPool.
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
    CHECK(exec.mapped_prefill_bytes() == 0);
    CHECK(pool.free_chunks() == free_before);
    CHECK(exec.max_tokens() == 4);

    // Subsequent decode on the warmed experts still has 0 misses!
    for (int l : {0, 1, 2}) {
        upload_inputs(in, {0, 1, 2, 3}, 1, top_k, n_embd, 5000 + uint64_t(l), stream);
        CHECK(same_bits(run(exec, l, in, 1, true, n_embd, stream), oracle(store.host_banks(l), in, 1, true, stream)));
    }
    CHECK(misses(exec.stats(stream.get())) == misses(stats_before));

    // Also verify BankView::ptrs across small-batch mmvq (T=1, T=4), MMQ skipping few-row (T=16),
    // and direct streamed fallback without begin_prefill().
    must(exec.resize_prefill(32, /*need_stream_buf=*/true));
    exec.set_prefill_streamed(true);
    for (int64_t T : {1, 4, 16}) {
        CAPTURE(T);
        const std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
        upload_inputs(in, ids, T, top_k, n_embd, 6000 + uint64_t(T), stream);
        const auto got = run(exec, 0, in, T, true, n_embd, stream);
        CHECK(same_bits(got, oracle(store.host_banks(0), in, T, true, stream)));
    }
    exec.set_prefill_streamed(false);
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
}

TEST_CASE("MoeExecutor active union span reuses the staged layer across sub-chunk calls") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int64_t kSpan = 64, kSub = 32;
    Banks banks(9);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 6200);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 6300);
    banks.fused_from(2, banks.descs[0]);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kSub));
    DeviceInputs in = device_inputs(kSpan, top_k, n_embd);
    DeviceInputs small = device_inputs(1, top_k, n_embd);

    // Warm one expert per layer so the staged layers mix cache hits and H2D misses.
    for (int l : {0, 1, 2}) {
        upload_inputs(small, {0, 1, 2, 3}, 1, top_k, n_embd, 6400 + uint64_t(l), stream);
        CHECK(same_bits(run(exec, l, small, 1, true, n_embd, stream), oracle(store.host_banks(l), small, 1, true, stream)));
    }
    const MoeCacheStats stats_before = exec.stats(stream.get());

    // Scratch is mapped for one activation sub-chunk; a span of two sub-chunks is routed once per layer.
    must(exec.resize_prefill(kSub, /*need_stream_buf=*/true));
    exec.set_stream_cutoff(32);
    CHECK(exec.begin_active_span_prefill(kSpan, stream.get()));
    std::mt19937 rng(6100);
    for (int l : {0, 1, 2}) {
        CAPTURE(l);
        const std::vector<int32_t> ids = routes(kSpan, top_k, n_expert, rng);
        upload_inputs(in, ids, kSpan, top_k, n_embd, 6500 + uint64_t(l), stream);
        stream.sync();
        std::vector<int32_t> route_counts(size_t(n_expert), 0);
        for (int32_t e : ids)
            if (e >= 0 && e < n_expert)
                ++route_counts[size_t(e)];
        std::vector<uint8_t> cpu_experts(size_t(n_expert), 0);
        CHECK(exec.select_active_span_layer(l, route_counts.data(), n_expert, cpu_experts.data()) == 0);
        exec.launch_active_span_layer(l, route_counts.data(), n_expert, cpu_experts.data(), stream.get());
        for (int64_t off = 0; off < kSpan; off += kSub) {
            exec.run(l, as<float>(in.x.data()) + off * n_embd, as<int32_t>(in.ids.data()) + off * top_k,
                     as<float>(in.w.data()) + off * top_k, kSub, as<float>(in.out.data()) + off * n_embd,
                     stream.get(), nullptr, nullptr, 0, nullptr, off);
        }
        const auto got = download(in.out, size_t(kSpan * n_embd), stream);
        CHECK(same_bits(got, oracle(store.host_banks(l), in, kSpan, false, stream)));
    }
    exec.end_active_span_prefill(stream.get());
    stream.sync();
    const MoeCacheStats stats_after = exec.stats(stream.get());
    for (int l : {0, 1, 2}) {
        CHECK(stats_after.layers[size_t(l)].calls == stats_before.layers[size_t(l)].calls);
        CHECK(stats_after.layers[size_t(l)].active == stats_before.layers[size_t(l)].active);
        CHECK(stats_after.layers[size_t(l)].misses == stats_before.layers[size_t(l)].misses);
    }
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
    CHECK(exec.mapped_prefill_bytes() == 0);
}

TEST_CASE("MoeExecutor active span fences stream buffer reuse between consecutive layers") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int64_t kSpan = 64, kSub = 32;
    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 7200);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 7300);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kSub));
    DeviceInputs in0 = device_inputs(kSpan, top_k, n_embd);
    DeviceInputs in1 = device_inputs(kSpan, top_k, n_embd);

    must(exec.resize_prefill(kSub, /*need_stream_buf=*/true));
    exec.set_stream_cutoff(32);
    CHECK(exec.begin_active_span_prefill(kSpan, stream.get()));
    std::mt19937 rng(7000);
    const std::vector<int32_t> ids0 = routes(kSpan, top_k, n_expert, rng);
    const std::vector<int32_t> ids1 = routes(kSpan, top_k, n_expert, rng);
    std::vector<int32_t> counts0(size_t(n_expert), 0), counts1(size_t(n_expert), 0);
    for (int32_t e : ids0)
        if (e >= 0 && e < n_expert)
            ++counts0[size_t(e)];
    for (int32_t e : ids1)
        if (e >= 0 && e < n_expert)
            ++counts1[size_t(e)];
    std::vector<uint8_t> cpu0(size_t(n_expert), 0), cpu1(size_t(n_expert), 0);

    // Queue both layers' inputs and runs with no host sync between the layers: the executor must fence copy_stream
    // behind layer 0's run() before fetching layer 1 into the same buffer.
    upload_inputs(in0, ids0, kSpan, top_k, n_embd, 7100, stream);
    upload_inputs(in1, ids1, kSpan, top_k, n_embd, 7200, stream);
    CHECK(exec.select_active_span_layer(0, counts0.data(), n_expert, cpu0.data()) == 0);
    exec.launch_active_span_layer(0, counts0.data(), n_expert, cpu0.data(), stream.get());
    for (int64_t off = 0; off < kSpan; off += kSub)
        exec.run(0, as<float>(in0.x.data()) + off * n_embd, as<int32_t>(in0.ids.data()) + off * top_k,
                 as<float>(in0.w.data()) + off * top_k, kSub, as<float>(in0.out.data()) + off * n_embd, stream.get(),
                 nullptr, nullptr, 0, nullptr, off);
    CHECK(exec.select_active_span_layer(1, counts1.data(), n_expert, cpu1.data()) == 0);
    exec.launch_active_span_layer(1, counts1.data(), n_expert, cpu1.data(), stream.get());
    for (int64_t off = 0; off < kSpan; off += kSub)
        exec.run(1, as<float>(in1.x.data()) + off * n_embd, as<int32_t>(in1.ids.data()) + off * top_k,
                 as<float>(in1.w.data()) + off * top_k, kSub, as<float>(in1.out.data()) + off * n_embd, stream.get(),
                 nullptr, nullptr, 0, nullptr, off);
    exec.end_active_span_prefill(stream.get());

    const auto got0 = download(in0.out, size_t(kSpan * n_embd), stream);
    const auto got1 = download(in1.out, size_t(kSpan * n_embd), stream);
    CHECK(same_bits(got0, oracle(store.host_banks(0), in0, kSpan, false, stream)));
    CHECK(same_bits(got1, oracle(store.host_banks(1), in1, kSpan, false, stream)));
}

TEST_CASE("MoeExecutor active span hybrid CPU offload matches the host reference") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int64_t kSpan = 64, kSub = 32;
    constexpr float kClamp = 0.05f;
    Banks banks(3);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 6700, kClamp);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CHECK(store.host_banks(0).glu_clamp == kClamp);
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, kSub));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, floor, floor, kSub));
    must(exec.attach_cpu_pool(&cpu_pool));
    must(exec.resize_prefill(kSub, /*need_stream_buf=*/true));
    exec.set_stream_cutoff(32);
    exec.begin_prefill_step(1, /*use_cpu=*/false);
    exec.set_span_cpu_cost(50.0, 5.0, 100000.0); // choose every active expert for the CPU
    CHECK_FALSE(exec.ensure_span_cpu_mailbox(0, int(kSpan), stream.get()).ok());
    CHECK(exec.begin_active_span_prefill(kSpan, stream.get()));
    CHECK_FALSE(exec.ensure_span_cpu_mailbox(1, int(kSpan), stream.get()).ok());

    DeviceInputs in = device_inputs(kSpan, top_k, n_embd);
    std::mt19937 rng(6800);
    const std::vector<int32_t> ids = routes(kSpan, top_k, n_expert, rng);
    upload_inputs(in, ids, kSpan, top_k, n_embd, 6900, stream);
    stream.sync();
    const std::vector<float> x_host = download(in.x, size_t(kSpan * n_embd), stream);
    const std::vector<float> w_host = download(in.w, size_t(kSpan * top_k), stream);
    std::vector<int32_t> ids_host = ids;
    std::vector<int32_t> route_counts(size_t(n_expert), 0);
    for (int32_t e : ids)
        if (e >= 0 && e < n_expert)
            ++route_counts[size_t(e)];
    std::vector<uint8_t> cpu_experts(size_t(n_expert), 0);
    CHECK(exec.select_active_span_layer(0, route_counts.data(), n_expert, cpu_experts.data()) == n_expert);
    CHECK(exec.ensure_span_cpu_mailbox(0, int(kSpan), stream.get()).ok());
    exec.launch_active_span_layer(0, route_counts.data(), n_expert, cpu_experts.data(), stream.get());
    CHECK(exec.prepare_span_cpu_layer(0, int(kSpan), as<float>(in.x.data()), ids_host.data(), w_host.data(),
                                      cpu_experts.data(), stream.get()));
    gpu::copy_async(in.ids.data(), ids_host.data(), ids_host.size() * sizeof(int32_t), stream);
    for (int64_t off = 0; off < kSpan; off += kSub) {
        exec.run(0, as<float>(in.x.data()) + off * n_embd, as<int32_t>(in.ids.data()) + off * top_k,
                 as<float>(in.w.data()) + off * top_k, kSub, as<float>(in.out.data()) + off * n_embd, stream.get(),
                 nullptr, nullptr, 0, nullptr, off);
    }
    exec.end_active_span_prefill(stream.get());
    exec.end_decode_step();
    const auto got = download(in.out, size_t(kSpan * n_embd), stream);
    const auto ref = host_reference(store.host_banks(0), x_host, ids, w_host, kSpan);
    CHECK(rel_rms_of(got, ref) <= 1e-4);
    ExpertStore::LayerBanks unclamped = store.host_banks(0);
    unclamped.glu_clamp = 0.0f;
    CHECK(rel_rms_of(got, host_reference(unclamped, x_host, ids, w_host, kSpan)) > 1e-3);
}

TEST_CASE("MoeExecutor repeated routed prefill calls in one step do not reuse a consumed CPU mailbox") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int64_t kSub = 32;
    Banks banks(3);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 7600);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, kSub));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, floor, floor, kSub));
    must(exec.attach_cpu_pool(&cpu_pool));
    must(exec.resize_prefill(kSub, /*need_stream_buf=*/false));
    exec.begin_prefill_step(7, /*use_cpu=*/true);
    exec.set_routed_fetch_share(0.0f, stream.get());

    DeviceInputs in0 = device_inputs(kSub, top_k, n_embd);
    DeviceInputs in1 = device_inputs(kSub, top_k, n_embd);
    std::mt19937 rng(7500);
    const std::vector<int32_t> ids0 = routes(kSub, top_k, n_expert, rng);
    const std::vector<int32_t> ids1 = routes(kSub, top_k, n_expert, rng);
    upload_inputs(in0, ids0, kSub, top_k, n_embd, 7510, stream);
    upload_inputs(in1, ids1, kSub, top_k, n_embd, 7520, stream);
    const auto x0_host = download(in0.x, size_t(kSub * n_embd), stream);
    const auto w0_host = download(in0.w, size_t(kSub * top_k), stream);

    // Two routed calls of the same layer in one step share (step_seq, layer). The first may use the routed CPU
    // mailbox; the second must not merge the first call's stale cpu_out into different activations.
    exec.run(0, as<float>(in0.x.data()), as<int32_t>(in0.ids.data()), as<float>(in0.w.data()), kSub,
             as<float>(in0.out.data()), stream.get(), nullptr, nullptr, 0, nullptr);
    exec.run(0, as<float>(in1.x.data()), as<int32_t>(in1.ids.data()), as<float>(in1.w.data()), kSub,
             as<float>(in1.out.data()), stream.get(), nullptr, nullptr, 0, nullptr);
    exec.end_decode_step();

    const auto got0 = download(in0.out, size_t(kSub * n_embd), stream);
    const auto got1 = download(in1.out, size_t(kSub * n_embd), stream);
    const auto ref0 = host_reference(store.host_banks(0), x0_host, ids0, w0_host, kSub);
    CHECK(rel_rms_of(got0, ref0) <= 1e-4);
    CHECK(same_bits(got1, oracle(store.host_banks(0), in1, kSub, false, stream)));
}

// Expert rows of 704 values (not a multiple of 256) in the down projection: MMQ reads them 256 values at a time, so
// past each expert's last row it reads kernels::matmul_tail_bytes() that must decode to finite values (kernels.h). The
// cache, routed and streamed paths must match the zero-copy kernels on the host banks, which end in the store's zero
// tail. Layer 0 is another layout whose bytes are mostly 0xff: it runs first in the streaming buffer that layer 2
// reuses, so a streamed run of layer 2's experts that stopped at the matrix end would leave NaN scales behind it
// where a cached expert (not staged) follows.
TEST_CASE("MoeExecutor runs down projections whose rows are not a multiple of 256 values (the zero tail)") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 512, n_ff = 704, n_ff_b = 1024;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int kStreamTokens = MoeExecutor::kDefaultStreamCutoff + 32;
    Banks banks(9);
    {
        const TensorInfo* g = banks.add(make_saturated_q4_k_bank(n_embd, n_ff_b, n_expert), QuantType::Q4_K, n_embd,
                                        n_ff_b, n_expert);
        const TensorInfo* u = banks.add(make_saturated_q4_k_bank(n_embd, n_ff_b, n_expert), QuantType::Q4_K, n_embd,
                                        n_ff_b, n_expert);
        const TensorInfo* d = banks.add(make_saturated_q4_k_bank(n_ff_b, n_embd, n_expert), QuantType::Q4_K, n_ff_b,
                                        n_embd, n_expert);
        banks.descs.push_back({.layer = 0, .n_expert = n_expert, .top_k = top_k, .gate = g, .up = u, .down = d});
    }
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q8_0, 9100);
    banks.separate(2, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q8_0, 9200);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CHECK(kernels::matmul_tail_bytes(QuantType::Q8_0, n_ff) > 0);

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(256) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kStreamTokens));
    DeviceInputs in = device_inputs(kStreamTokens, top_k, n_embd);
    const auto check_layer = [&](int l, int64_t T, const std::vector<int32_t>& ids, uint64_t seed) {
        CAPTURE(l);
        CAPTURE(T);
        upload_inputs(in, ids, T, top_k, n_embd, seed, stream);
        const auto got = run(exec, l, in, T, false, n_embd, stream);
        // Layer 0's saturated weights overflow the fp16 partial sums of its activations; only its bits matter.
        if (l != 0)
            CHECK(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }));
        CHECK(same_bits(got, oracle(store.host_banks(l), in, T, false, stream)));
    };

    // Routed prefill on the cache slots (MMQ over 704-value rows, scattered through slot offsets).
    must(exec.resize_prefill(kStreamTokens, /*need_stream_buf=*/true));
    std::mt19937 rng(91);
    for (const int64_t T : {int64_t(16), int64_t(64), int64_t(256)})
        for (int l : {1, 2})
            check_layer(l, T, routes(T, top_k, n_expert, rng), 9400 + uint64_t(T * 4 + l));

    // Decode caches experts 5, 6, 9 and 12, so layer 2's streamed runs stop right before cached experts.
    for (int l : {0, 1, 2})
        check_layer(l, 1, {5, 6, 9, 12}, 9300 + uint64_t(l));

    // Streamed prefill: layer 0 fills buffer 0 with its 0xff bytes, then layer 2 stages its misses there.
    exec.begin_prefill(kStreamTokens, stream.get());
    for (int l : {0, 1, 2})
        check_layer(l, kStreamTokens, routes(kStreamTokens, top_k, n_expert, rng), 9500 + uint64_t(l));
    exec.end_prefill(stream.get());
    stream.sync();
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
}

// MoeLayerDesc::act on every path. Layers 0 and 1 hold the same bytes, SwiGLU and GeGLU; layer 2 is layer 1 with a
// fused gate_up bank. The cache (decode and routed prefill) and streamed paths match the zero-copy kernels with the
// layer's activation bit for bit; those, and the CPU pool, match the host reference within the q8_1 activation error
// (GPU) or fp32 rounding (CPU); and the two activations give different outputs.
TEST_CASE("MoeExecutor and CpuMoePool apply each layer's GLU activation on the cache, stream and CPU paths") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 512;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int kStreamTokens = MoeExecutor::kDefaultStreamCutoff + 32;
    Banks banks(9);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q8_0, 9700);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q8_0, 9700);
    banks.descs.back().act = kernels::GluAct::GeluTanh;
    banks.fused_from(2, banks.descs[1]);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CHECK(store.host_banks(0).act == kernels::GluAct::Silu);
    CHECK(store.host_banks(1).act == kernels::GluAct::GeluTanh);
    CHECK(store.host_banks(2).act == kernels::GluAct::GeluTanh);
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, kStreamTokens));

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(256) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kStreamTokens));
    DeviceInputs in = device_inputs(kStreamTokens, top_k, n_embd);
    double worst_gpu = 0.0, worst_cpu = 0.0, min_act_diff = 1e30;
    const auto check_layer = [&](int l, int64_t T, const std::vector<int32_t>& ids, uint64_t seed) {
        CAPTURE(l);
        CAPTURE(T);
        upload_inputs(in, ids, T, top_k, n_embd, seed, stream);
        const auto got = run(exec, l, in, T, false, n_embd, stream);
        CHECK(same_bits(got, oracle(store.host_banks(l), in, T, false, stream)));

        std::vector<float> hx(size_t(T * n_embd)), hw(size_t(T * top_k)), cpu(size_t(T * n_embd));
        gpu::copy_async(hx.data(), in.x.data(), hx.size() * sizeof(float), stream);
        gpu::copy_async(hw.data(), in.w.data(), hw.size() * sizeof(float), stream);
        stream.sync();
        const auto ref = host_reference(store.host_banks(l), hx, ids, hw, T);
        cpu_pool.run_layer_sync(l, hx.data(), ids.data(), hw.data(), int(T), cpu.data());
        const double e_gpu = rel_rms_of(got, ref), e_cpu = rel_rms_of(cpu, ref);
        worst_gpu = std::max(worst_gpu, e_gpu);
        worst_cpu = std::max(worst_cpu, e_cpu);
        CHECK(e_gpu <= 0.08); // q8_1 activations on the GPU against fp32 on the host
        CHECK(e_cpu <= 1e-5);
        if (l == 1) {
            // Same weights and inputs as layer 0, other activation. The small synthetic gate values sit where SiLU and
            // GeLU are close (both ~g / 2), so the outputs differ by ~1e-2: far above the CPU pool's 1e-5 bound, and
            // the GPU paths are checked bit for bit against their own activation above.
            const auto silu = oracle(store.host_banks(0), in, T, false, stream);
            const double d = rel_rms_of(got, silu);
            min_act_diff = std::min(min_act_diff, d);
            CHECK_FALSE(same_bits(got, silu));
            CHECK(d > 1e-3);
            ExpertStore::LayerBanks as_silu = store.host_banks(l);
            as_silu.act = kernels::GluAct::Silu;
            CHECK(rel_rms_of(cpu, host_reference(as_silu, hx, ids, hw, T)) > 1e-3);
        }
    };

    must(exec.resize_prefill(kStreamTokens, /*need_stream_buf=*/true));
    std::mt19937 rng(97);
    // Decode on the cache slots, then routed prefill.
    for (const int64_t T : {int64_t(1), int64_t(4), int64_t(64), int64_t(256)})
        for (int l : {0, 1, 2})
            check_layer(l, T, routes(T, top_k, n_expert, rng), 9800 + uint64_t(T * 4 + l));
    // Streamed prefill.
    exec.begin_prefill(kStreamTokens, stream.get());
    for (int l : {0, 1, 2})
        check_layer(l, kStreamTokens, routes(kStreamTokens, top_k, n_expert, rng), 9900 + uint64_t(l));
    exec.end_prefill(stream.get());
    stream.sync();
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
    std::printf("[moe] glu act: GPU vs host reference worst rel_rms=%.3e, CPU pool vs host worst rel_rms=%.3e, "
                "GeLU vs SiLU min rel diff=%.3e\n",
                worst_gpu, worst_cpu, min_act_diff);
}

// MoeLayerDesc::glu_clamp on every path: layers 0 (separate) and 1 (fused gate_up) are clamped SwiGLU layers with
// the same bytes as layer 2, which is unclamped. Cache/routed, streamed prefill and active-span runs match the
// zero-copy oracle bit for bit, the CPU pool matches the host reference, and clamped layers differ from layer 2.
TEST_CASE("MoeExecutor and CpuMoePool apply each layer's SwiGLU clamp on cache, streamed, active-span and CPU paths") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr float kClamp = 0.05f;
    constexpr int64_t kStreamTokens = MoeExecutor::kDefaultStreamCutoff + 32;
    constexpr int64_t kSpan = 64, kSub = 32;
    Banks banks(9);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 15000, kClamp);
    banks.fused_from(1, banks.descs[0]);
    banks.separate(2, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 15000);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CHECK(store.host_banks(0).glu_clamp == kClamp);
    CHECK(store.host_banks(1).glu_clamp == kClamp);
    CHECK(store.host_banks(1).gate_up.data != nullptr);
    CHECK(store.host_banks(2).glu_clamp == 0.0f);
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, kStreamTokens));

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, floor, floor, kStreamTokens));
    DeviceInputs in = device_inputs(kStreamTokens, top_k, n_embd);
    double worst_cpu = 0.0;
    const auto check_layer = [&](int l, int64_t T, const std::vector<int32_t>& ids, uint64_t seed) {
        CAPTURE(l);
        CAPTURE(T);
        upload_inputs(in, ids, T, top_k, n_embd, seed, stream);
        const auto got = run(exec, l, in, T, false, n_embd, stream);
        const ExpertStore::LayerBanks& b = store.host_banks(l);
        CHECK(same_bits(got, oracle(b, in, T, false, stream)));
        if (b.glu_clamp > 0.0f)
            CHECK_FALSE(same_bits(got, oracle(store.host_banks(2), in, T, false, stream)));
        if (T > 64)
            return;
        std::vector<float> hx(size_t(T * n_embd)), hw(size_t(T * top_k)), cpu(size_t(T * n_embd));
        gpu::copy_async(hx.data(), in.x.data(), hx.size() * sizeof(float), stream);
        gpu::copy_async(hw.data(), in.w.data(), hw.size() * sizeof(float), stream);
        stream.sync();
        const auto ref = host_reference(b, hx, ids, hw, T);
        cpu_pool.run_layer_sync(l, hx.data(), ids.data(), hw.data(), int(T), cpu.data());
        const double e_cpu = rel_rms_of(cpu, ref);
        worst_cpu = std::max(worst_cpu, e_cpu);
        CHECK(e_cpu <= 1e-5);
        if (b.glu_clamp > 0.0f)
            CHECK(rel_rms_of(cpu, host_reference(store.host_banks(2), hx, ids, hw, T)) > 1e-3);
    };

    std::mt19937 rng(15100);
    must(exec.resize_prefill(kStreamTokens, /*need_stream_buf=*/true));
    // Cache/routed decode and prefill.
    for (const int64_t T : {int64_t(1), int64_t(4), int64_t(64), int64_t(256)})
        for (int l : {0, 1, 2})
            check_layer(l, T, routes(T, top_k, n_expert, rng), 15200 + uint64_t(T * 4 + l));
    // Streamed prefill.
    exec.begin_prefill(kStreamTokens, stream.get());
    for (int l : {0, 1, 2})
        check_layer(l, kStreamTokens, routes(kStreamTokens, top_k, n_expert, rng), 15300 + uint64_t(l));
    exec.end_prefill(stream.get());
    stream.sync();
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));

    // Active-span prefill.
    must(exec.resize_prefill(kSub, /*need_stream_buf=*/true));
    exec.set_stream_cutoff(32);
    CHECK(exec.begin_active_span_prefill(kSpan, stream.get()));
    for (int l : {0, 1, 2}) {
        CAPTURE(l);
        const std::vector<int32_t> ids = routes(kSpan, top_k, n_expert, rng);
        upload_inputs(in, ids, kSpan, top_k, n_embd, 15400 + uint64_t(l), stream);
        stream.sync();
        std::vector<int32_t> route_counts(size_t(n_expert), 0);
        for (int32_t e : ids)
            if (e >= 0 && e < n_expert)
                ++route_counts[size_t(e)];
        std::vector<uint8_t> cpu_experts(size_t(n_expert), 0);
        CHECK(exec.select_active_span_layer(l, route_counts.data(), n_expert, cpu_experts.data()) == 0);
        exec.launch_active_span_layer(l, route_counts.data(), n_expert, cpu_experts.data(), stream.get());
        for (int64_t off = 0; off < kSpan; off += kSub) {
            exec.run(l, as<float>(in.x.data()) + off * n_embd, as<int32_t>(in.ids.data()) + off * top_k,
                     as<float>(in.w.data()) + off * top_k, kSub, as<float>(in.out.data()) + off * n_embd, stream.get(),
                     nullptr, nullptr, 0, nullptr, off);
        }
        const auto got = download(in.out, size_t(kSpan * n_embd), stream);
        CHECK(same_bits(got, oracle(store.host_banks(l), in, kSpan, false, stream)));
        if (store.host_banks(l).glu_clamp > 0.0f)
            CHECK_FALSE(same_bits(got, oracle(store.host_banks(2), in, kSpan, false, stream)));
    }
    exec.end_active_span_prefill(stream.get());
    stream.sync();
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
    std::printf("[moe] glu clamp: CPU pool vs host reference worst rel_rms=%.3e\n", worst_cpu);
}

TEST_CASE("ExpertStore::describe validates glu_clamp: 0 disables, positive requires a gated Silu layer") {
    Banks valid(3);
    valid.separate(0, /*n_expert=*/1, /*top_k=*/1, /*n_embd=*/64, /*n_ff=*/64, QuantType::Q8_0, QuantType::Q8_0, 1);
    CHECK(valid.descs[0].glu_clamp == 0.0f);
    const auto rejected = [](const MoeLayerDesc& d) {
        const Result<ExpertStore> r = ExpertStore::describe(std::span<const MoeLayerDesc>(&d, 1));
        return !r.ok();
    };
    {
        const ExpertStore store = must(ExpertStore::describe(valid.descs));
        CHECK(store.host_banks(0).glu_clamp == 0.0f);
    }
    {
        MoeLayerDesc d = valid.descs[0];
        d.glu_clamp = 0.5f;
        const ExpertStore store = must(ExpertStore::describe(std::span<const MoeLayerDesc>(&d, 1)));
        CHECK(store.host_banks(0).glu_clamp == 0.5f);
        d.glu_clamp = -0.5f;
        CHECK(rejected(d));
        d.glu_clamp = std::numeric_limits<float>::quiet_NaN();
        CHECK(rejected(d));
        d.glu_clamp = std::numeric_limits<float>::infinity();
        CHECK(rejected(d));
    }
    {
        MoeLayerDesc d = valid.descs[0];
        d.act = kernels::GluAct::GeluTanh;
        d.glu_clamp = 0.5f;
        CHECK(rejected(d));
        d.glu_clamp = 0.0f;
        CHECK_FALSE(rejected(d));
    }
    {
        Banks ungated(3);
        ungated.ungated(0, /*n_expert=*/1, /*top_k=*/1, /*n_embd=*/64, /*n_ff=*/64, QuantType::Q8_0, 1);
        CHECK(ungated.descs[0].glu_clamp == 0.0f);
        CHECK_FALSE(rejected(ungated.descs[0]));
        ungated.descs[0].glu_clamp = 0.5f;
        CHECK(rejected(ungated.descs[0]));
    }
}

// Ungated (up, down) FFNs with clamped squared-ReLU on MXFP4 expert banks: the cache, routed, streamed and CPU
// paths all match the zero-copy kernels bit for bit, and the CPU pool and GPU agree with the host reference.
TEST_CASE("MoeExecutor and CpuMoePool run ungated MXFP4 experts on cache, streamed and CPU paths") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 320; // 408/544-byte-ish MXFP4 rows: 136 B and 170 B, not 16-byte multiples
    constexpr int n_expert = 8, top_k = 2;
    constexpr int kStreamTokens = MoeExecutor::kDefaultStreamCutoff + 32;
    Banks banks(9);
    for (int l = 0; l < 3; ++l)
        banks.ungated(l, n_expert, top_k, n_embd, n_ff, QuantType::MXFP4, 12000 + 10 * uint64_t(l));
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    const ExpertStore::LayerBanks& b0 = store.host_banks(0);
    CHECK(b0.ungated);
    CHECK(b0.unary_act == kernels::UnaryAct::ClampedSqrRelu);
    CHECK(b0.gate.data == nullptr);
    CHECK(b0.gate_up.data == nullptr);
    CHECK(b0.up.matrix_bytes == uint64_t(136 * 320));
    CHECK(b0.down.matrix_bytes == uint64_t(170 * 256));
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, kStreamTokens));

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(256) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kStreamTokens));
    DeviceInputs in = device_inputs(kStreamTokens, top_k, n_embd);
    double worst_gpu = 0.0, worst_cpu = 0.0;
    const auto check_layer = [&](int l, int64_t T, const std::vector<int32_t>& ids, uint64_t seed) {
        CAPTURE(l);
        CAPTURE(T);
        upload_inputs(in, ids, T, top_k, n_embd, seed, stream);
        const auto got = run(exec, l, in, T, false, n_embd, stream);
        CHECK(same_bits(got, oracle(store.host_banks(l), in, T, false, stream)));
        if (T > 64)
            return;
        std::vector<float> hx(size_t(T * n_embd)), hw(size_t(T * top_k)), cpu(size_t(T * n_embd));
        gpu::copy_async(hx.data(), in.x.data(), hx.size() * sizeof(float), stream);
        gpu::copy_async(hw.data(), in.w.data(), hw.size() * sizeof(float), stream);
        stream.sync();
        const auto ref = host_reference(store.host_banks(l), hx, ids, hw, T);
        cpu_pool.run_layer_sync(l, hx.data(), ids.data(), hw.data(), int(T), cpu.data());
        const double e_gpu = rel_rms_of(got, ref), e_cpu = rel_rms_of(cpu, ref);
        worst_gpu = std::max(worst_gpu, e_gpu);
        worst_cpu = std::max(worst_cpu, e_cpu);
        CHECK(e_gpu <= 1.2e-2); // q8_1 activation error (~4e-3), doubled by the squared ReLU
        CHECK(e_cpu <= 1e-4);
    };

    must(exec.resize_prefill(kStreamTokens, /*need_stream_buf=*/true));
    std::mt19937 rng(123);
    for (const int64_t T : {int64_t(1), int64_t(4), int64_t(64), int64_t(256)})
        for (int l : {0, 1, 2})
            check_layer(l, T, routes(T, top_k, n_expert, rng), 13000 + uint64_t(T * 4 + l));
    exec.begin_prefill(kStreamTokens, stream.get());
    for (int l : {0, 1, 2})
        check_layer(l, kStreamTokens, routes(kStreamTokens, top_k, n_expert, rng), 14000 + uint64_t(l));
    exec.end_prefill(stream.get());
    stream.sync();
    must(exec.resize_prefill(0, /*need_stream_buf=*/false));
    std::printf("[moe] ungated MXFP4: GPU vs host reference worst rel_rms=%.3e, CPU pool worst rel_rms=%.3e\n",
                worst_gpu, worst_cpu);
}

// Per-expert output scales (NVFP4 .scale): the executor's VRAM copy of them matches the zero-copy kernels on
// the cached and streamed paths, and the CPU pool applies the same ones.
TEST_CASE("MoeExecutor applies per-expert NVFP4 scales on cache, streamed and CPU paths") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 8, top_k = 2, kLayers = 2;
    constexpr int kStreamTokens = MoeExecutor::kDefaultStreamCutoff + 32;
    Banks banks(12);
    for (int l = 0; l < kLayers; ++l) {
        banks.separate(l, n_expert, top_k, n_embd, n_ff, QuantType::NVFP4, QuantType::NVFP4, 15000 + 10 * uint64_t(l));
        const auto add_scale = [&](float first) {
            std::vector<float> v(n_expert);
            for (int e = 0; e < n_expert; ++e)
                v[size_t(e)] = first * float(e + 1 + l);
            std::vector<std::byte> bytes(v.size() * sizeof(float));
            std::memcpy(bytes.data(), v.data(), bytes.size());
            return banks.add(std::move(bytes), QuantType::F32, n_expert, 1, 1);
        };
        MoeLayerDesc& d = banks.descs.back();
        d.gate_scale = add_scale(0.01f);
        d.up_scale = add_scale(0.02f);
        d.down_scale = add_scale(0.03f);
    }
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, kStreamTokens));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(256) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kStreamTokens));
    must(exec.resize_prefill(kStreamTokens, /*need_stream_buf=*/true));
    DeviceInputs in = device_inputs(kStreamTokens, top_k, n_embd);
    std::mt19937 rng(124);
    for (const int64_t T : {int64_t(1), int64_t(4), int64_t(64), int64_t(kStreamTokens)}) {
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CAPTURE(T);
            const std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            upload_inputs(in, ids, T, top_k, n_embd, 16000 + uint64_t(T * 4 + l), stream);
            const auto got = run(exec, l, in, T, false, n_embd, stream);
            CHECK(rel_rms_of(got, oracle(store.host_banks(l), in, T, false, stream)) <= 5e-4);
            if (T > 64)
                continue;
            const auto hx = download(in.x, size_t(T * n_embd), stream);
            const auto hw = download(in.w, size_t(T * top_k), stream);
            std::vector<float> cpu(size_t(T * n_embd));
            cpu_pool.run_layer_sync(l, hx.data(), ids.data(), hw.data(), int(T), cpu.data());
            CHECK(rel_rms_of(got, cpu) <= 2e-2); // q8_1 activations against the CPU's fp32 ones
        }
    }
}

TEST_CASE("MoeExecutor + CpuMoePool: hybrid decode parity and plain vs split CUDA graphs") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 24, top_k = 2, max_tokens = 8;

    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 900);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q5_K, QuantType::Q6_K, 910);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, max_tokens));

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    MoeExecutor exec = must(MoeExecutor::create(store, 0, max_tokens, floor));
    must(exec.attach_cpu_pool(&cpu_pool));

    DeviceInputs in = device_inputs(max_tokens, top_k, n_embd);
    std::mt19937 rng(321);
    uint64_t seed = 8000;
    uint64_t seq = 0;

    auto rel_rms = [](const std::vector<float>& got, const std::vector<float>& ref) {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = double(got[i]) - double(ref[i]);
            d2 += d * d;
            r2 += double(ref[i]) * double(ref[i]);
        }
        return r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    };

    for (float share : {0.0f, 0.25f, 0.5f, 1.0f}) {
        exec.set_decode_fetch_share(share, stream.get());
        exec.set_decode_use_cpu(true);
        stream.sync();
        for (int64_t T : {1, 4, 8}) {
            for (int layer : {0, 1}) {
                CAPTURE(share);
                CAPTURE(T);
                CAPTURE(layer);
                std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
                upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
                exec.begin_decode_step(++seq, /*use_cpu=*/true);
                const auto got = run(exec, layer, in, T, true, n_embd, stream);
                exec.end_decode_step();
                const auto ref = oracle(store.host_banks(layer), in, T, true, stream);
                // CPU path keeps activations fp32 while GPU oracle quantizes to q8_1 (amplified by SwiGLU on
                // synthetic random blocks); verify share=0 matches run_layer_sync bit-tightly as well.
                CHECK(rel_rms(got, ref) <= 0.08);
                if (share == 0.0f) {
                    std::vector<float> hx(size_t(T * n_embd)), hw(size_t(T * top_k)), hsh(size_t(T * n_embd)),
                        hgl(size_t(T * kGateStride)), cpu_ref(size_t(T * n_embd));
                    gpu::copy_async(hx.data(), in.x.data(), hx.size() * sizeof(float), stream);
                    gpu::copy_async(hw.data(), in.w.data(), hw.size() * sizeof(float), stream);
                    gpu::copy_async(hsh.data(), in.sh.data(), hsh.size() * sizeof(float), stream);
                    gpu::copy_async(hgl.data(), in.gl.data(), hgl.size() * sizeof(float), stream);
                    stream.sync();
                    cpu_pool.run_layer_sync(layer, hx.data(), ids.data(), hw.data(), int(T), cpu_ref.data());
                    for (int64_t t = 0; t < T; ++t) {
                        const float g = 1.0f / (1.0f + std::exp(-hgl[size_t(t * kGateStride)]));
                        for (int64_t c = 0; c < n_embd; ++c)
                            cpu_ref[size_t(t * n_embd + c)] += g * hsh[size_t(t * n_embd + c)];
                    }
                    CHECK(rel_rms(got, cpu_ref) <= 1e-6);
                }
            }
        }
    }

    // The CPU spin-pool service timing is visible through MoeCacheStats (measured inside compute_layer).
    {
        const auto stats = exec.stats(stream.get());
        CHECK(stats.cpu_calls > 0);
        CHECK(stats.cpu_routes > 0);
        CHECK(stats.cpu_service_ns > 0);
        const auto timing = cpu_pool.timing();
        CHECK(timing.calls == stats.cpu_calls);
        CHECK(timing.routes == stats.cpu_routes);
        CHECK(timing.us_per_route() > 0.0);
        CHECK(timing.us_per_call() > 0.0);
    }

    // Graph capture and replay of both plain and split arms without re-capture.
    constexpr int64_t kG = 2;
    exec.set_decode_fetch_share(0.25f, stream.get());
    stream.sync();

    exec.set_decode_use_cpu(false);
    gpu::Graph::begin_capture(stream);
    exec.run(0, static_cast<const float*>(in.x.data()), static_cast<const int32_t*>(in.ids.data()),
             static_cast<const float*>(in.w.data()), kG, static_cast<float*>(in.out.data()), stream.get(),
             static_cast<const float*>(in.sh.data()), static_cast<const float*>(in.gl.data()), kGateStride);
    gpu::Graph plain_g = must(gpu::Graph::end_capture(stream));

    exec.set_decode_use_cpu(true);
    exec.begin_decode_step(1, /*use_cpu=*/false);
    gpu::Graph::begin_capture(stream);
    exec.run(0, static_cast<const float*>(in.x.data()), static_cast<const int32_t*>(in.ids.data()),
             static_cast<const float*>(in.w.data()), kG, static_cast<float*>(in.out.data()), stream.get(),
             static_cast<const float*>(in.sh.data()), static_cast<const float*>(in.gl.data()), kGateStride);
    gpu::Graph split_g = must(gpu::Graph::end_capture(stream));

    for (int rep = 0; rep < 6; ++rep) {
        const bool split = (rep % 2) == 1;
        std::fprintf(stderr, "DBG part3 rep=%d split=%d seq=%lu\n", rep, int(split), (unsigned long)(seq + 1));
        std::vector<int32_t> ids = routes(kG, top_k, n_expert, rng);
        upload_inputs(in, ids, kG, top_k, n_embd, ++seed, stream);
        exec.begin_decode_step(++seq, split);
        (split ? split_g : plain_g).launch(stream, seq);
        stream.sync();
        exec.end_decode_step();
        std::vector<float> got(size_t(kG * n_embd));
        gpu::copy_async(got.data(), in.out.data(), got.size() * sizeof(float), stream);
        stream.sync();
        const auto ref = oracle(store.host_banks(0), in, kG, true, stream);
        CHECK(rel_rms(got, ref) <= (split ? 0.08 : 1e-6));
    }
}

TEST_CASE("MoeExecutor + CpuMoePool: hybrid routed prefill parity and decode cache preservation") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 2, max_tokens = 64;

    Banks banks(4);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 950);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, detect_cpu(), 4, 4)); // starts small, grows lazily to 64

    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    MoeExecutor exec = must(MoeExecutor::create(store, 0, max_tokens, floor));
    must(exec.attach_cpu_pool(&cpu_pool));
    exec.set_stream_cutoff(128); // force T=32 to take routed prefill path (n_rows=64 >= n_expert=16)

    DeviceInputs in = device_inputs(max_tokens, top_k, n_embd);
    std::mt19937 rng(555);
    uint64_t seed = 9000;
    uint64_t seq = 0;

    auto rel_rms = [](const std::vector<float>& got, const std::vector<float>& ref) {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = double(got[i]) - double(ref[i]);
            d2 += d * d;
            r2 += double(ref[i]) * double(ref[i]);
        }
        return r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    };

    // Warm up 4 decode experts {0, 1, 2, 3} with plain decode so they have usage >= 2.
    exec.set_decode_use_cpu(false);
    upload_inputs(in, {0, 1, 2, 3}, 2, top_k, n_embd, ++seed, stream);
    (void)run(exec, 0, in, 2, true, n_embd, stream);
    const uint64_t misses_after_warm = misses(exec.stats(stream.get()));
    CHECK(misses_after_warm == 4);

    for (float rshare : {0.0f, 0.35f, 1.0f}) {
        CAPTURE(rshare);
        exec.set_routed_fetch_share(rshare, stream.get());
        exec.set_routed_use_cpu(true);
        stream.sync();

        constexpr int64_t T = 32;
        // For rshare == 0.0, route only uncached experts {4..15} so 100% of routes run on CPU (exact check vs
        // run_layer_sync); for 0.35 and 1.0, route across all 16 experts (mix of decode hits + misses).
        std::vector<int32_t> ids(size_t(T * top_k));
        if (rshare == 0.0f) {
            std::uniform_int_distribution<int> dist(4, n_expert - 1);
            for (int32_t& id : ids)
                id = dist(rng);
            for (int64_t t = 0; t < T; ++t)
                if (ids[size_t(t * 2)] == ids[size_t(t * 2 + 1)])
                    ids[size_t(t * 2 + 1)] = 4 + ((ids[size_t(t * 2)] - 4 + 1) % (n_expert - 4));
        } else {
            ids = routes(T, top_k, n_expert, rng);
        }
        upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
        exec.begin_prefill_step(++seq, /*use_cpu=*/true);
        const auto got = run(exec, 0, in, T, true, n_embd, stream);
        exec.end_decode_step();
        const auto ref = oracle(store.host_banks(0), in, T, true, stream);
        CHECK(rel_rms(got, ref) <= 0.08);

        if (rshare == 0.0f) {
            std::vector<float> hx(size_t(T * n_embd)), hw(size_t(T * top_k)), hsh(size_t(T * n_embd)),
                hgl(size_t(T * kGateStride)), cpu_ref(size_t(T * n_embd));
            gpu::copy_async(hx.data(), in.x.data(), hx.size() * sizeof(float), stream);
            gpu::copy_async(hw.data(), in.w.data(), hw.size() * sizeof(float), stream);
            gpu::copy_async(hsh.data(), in.sh.data(), hsh.size() * sizeof(float), stream);
            gpu::copy_async(hgl.data(), in.gl.data(), hgl.size() * sizeof(float), stream);
            stream.sync();
            cpu_pool.run_layer_sync(0, hx.data(), ids.data(), hw.data(), int(T), cpu_ref.data());
            for (int64_t t = 0; t < T; ++t) {
                const float g = 1.0f / (1.0f + std::exp(-hgl[size_t(t * kGateStride)]));
                for (int64_t c = 0; c < n_embd; ++c)
                    cpu_ref[size_t(t * n_embd + c)] += g * hsh[size_t(t * n_embd + c)];
            }
            CHECK(rel_rms(got, cpu_ref) <= 1e-6);
        }
    }

    // Decode cache preservation: after hybrid routed prefills, the 4 warmed decode experts {0, 1, 2, 3} must still be
    // cache hits (0 new misses).
    const uint64_t misses_before_check = misses(exec.stats(stream.get()));
    upload_inputs(in, {0, 1, 2, 3}, 2, top_k, n_embd, ++seed, stream);
    (void)run(exec, 0, in, 2, true, n_embd, stream);
    CHECK(misses(exec.stats(stream.get())) == misses_before_check);

    // Regression: a routed-prefill call outside begin_decode_step(seq, true) .. end_decode_step() (e.g. MTP
    // after_prefill after CpuMoePool's 50 ms hot window expires) must stay on GPU instead of waiting on a doorbell
    // that no awake CPU worker will ever ring.
    exec.set_routed_fetch_share(0.0f, stream.get());
    exec.set_routed_use_cpu(true);
    stream.sync();
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    constexpr int64_t kUnbracketedT = 32;
    std::vector<int32_t> unbracketed_ids(size_t(kUnbracketedT * top_k));
    std::uniform_int_distribution<int> uncached_dist(4, n_expert - 1);
    for (int32_t& id : unbracketed_ids)
        id = uncached_dist(rng);
    for (int64_t t = 0; t < kUnbracketedT; ++t)
        if (unbracketed_ids[size_t(t * 2)] == unbracketed_ids[size_t(t * 2 + 1)])
            unbracketed_ids[size_t(t * 2 + 1)] = 4 + ((unbracketed_ids[size_t(t * 2)] - 4 + 1) % (n_expert - 4));
    upload_inputs(in, unbracketed_ids, kUnbracketedT, top_k, n_embd, ++seed, stream);
    const auto got_unbracketed = run(exec, 0, in, kUnbracketedT, true, n_embd, stream);
    const auto ref_unbracketed = oracle(store.host_banks(0), in, kUnbracketedT, true, stream);
    CHECK(rel_rms(got_unbracketed, ref_unbracketed) <= 0.08);
}

TEST_CASE("two TP-sliced stores + two pools: each pool reads its own shard") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int64_t n_embd = 256, n_ff = 512;
    constexpr int n_expert = 24, top_k = 2, max_tokens = 8;

    Banks banks(3);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 1200);
    const CpuInfo cpu = detect_cpu();
    REQUIRE(cpu.physical_core_cpus.size() >= 3);
    ExpertStore store0 = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget(), 0, 2));
    ExpertStore store1 = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget(), 1, 2));
    CHECK(store0.bytes() == store1.bytes());

    // The shards really differ: a byte checksum over each rank's down bank must disagree.
    const auto bank_checksum = [](const ExpertStore& store) {
        const ExpertStore::LayerBanks& b = store.host_banks(0);
        const auto* p = static_cast<const uint8_t*>(b.down.data);
        uint64_t sum = 0;
        for (size_t i = 0; i < b.down.matrix_bytes * size_t(b.down.n_matrices); ++i)
            sum += p[i];
        return sum;
    };
    CHECK(bank_checksum(store0) != bank_checksum(store1));

    // Disjoint explicit core lanes (the engine partition contract), copied by each pool.
    const std::vector<int> lane0{cpu.physical_core_cpus[1]};
    const std::vector<int> lane1{cpu.physical_core_cpus[2]};
    CpuMoePool pool0 = must(CpuMoePool::create(store0, cpu, /*n_threads=*/0, max_tokens, lane0));
    CpuMoePool pool1 = must(CpuMoePool::create(store1, cpu, /*n_threads=*/0, max_tokens, lane1));
    CHECK(pool0.n_threads() == 1);
    CHECK(pool1.n_threads() == 1);
    REQUIRE(pool0.cores().size() == 1);
    REQUIRE(pool1.cores().size() == 1);
    CHECK(pool0.cores()[0] == lane0[0]);
    CHECK(pool1.cores()[0] == lane1[0]);
    CHECK(pool0.cores()[0] != pool1.cores()[0]);

    constexpr int64_t T = 4;
    std::mt19937 rng(777);
    const std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
    const std::vector<float> hx = random_floats(size_t(T * n_embd), 4242);
    std::vector<float> hw(size_t(T * top_k));
    for (size_t i = 0; i < hw.size(); ++i)
        hw[i] = 0.05f + 0.1f * float(i % size_t(top_k));

    DeviceInputs in = device_inputs(max_tokens, top_k, n_embd);
    gpu::copy_async(in.x.data(), hx.data(), hx.size() * sizeof(float), stream);
    gpu::copy_async(in.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    gpu::copy_async(in.w.data(), hw.data(), hw.size() * sizeof(float), stream);
    stream.sync();

    auto rel_rms = [](const std::vector<float>& got, const std::vector<float>& ref) {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = double(got[i]) - double(ref[i]);
            d2 += d * d;
            r2 += double(ref[i]) * double(ref[i]);
        }
        return r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    };

    const std::vector<float> ref0 = oracle(store0.host_banks(0), in, T, false, stream);
    const std::vector<float> ref1 = oracle(store1.host_banks(0), in, T, false, stream);
    CHECK(rel_rms(ref0, ref1) > 0.08);

    // Each pool's synchronous compute matches its own shard's oracle (and not the other's).
    std::vector<float> out0(size_t(T * n_embd)), out1(size_t(T * n_embd));
    pool0.run_layer_sync(0, hx.data(), ids.data(), hw.data(), int(T), out0.data());
    pool1.run_layer_sync(0, hx.data(), ids.data(), hw.data(), int(T), out1.data());
    CHECK(rel_rms(out0, ref0) <= 0.08);
    CHECK(rel_rms(out1, ref1) <= 0.08);
    CHECK(rel_rms(out0, ref1) > 0.08);
    CHECK(rel_rms(out1, ref0) > 0.08);
    CHECK(rel_rms(out0, out1) > 0.08);

    // Executor-level: each pool attached to its own executor at share 0 (all routes on CPU) likewise
    // matches only its own shard. A wrong-shard attach would be caught by the cross checks above.
    uint64_t seq = 0;
    for (const auto& [store, pool, ref] : std::vector<std::tuple<ExpertStore*, CpuMoePool*, const std::vector<float>*>>{
             {&store0, &pool0, &ref0}, {&store1, &pool1, &ref1}}) {
        MoeExecutor exec = must(MoeExecutor::create(*store, 0, max_tokens, MoeExecutor::cache_floor_bytes(*store)));
        must(exec.attach_cpu_pool(pool));
        exec.set_decode_fetch_share(0.0f, stream.get());
        exec.set_decode_use_cpu(true);
        stream.sync();
        exec.begin_decode_step(++seq, /*use_cpu=*/true);
        const std::vector<float> got = run(exec, 0, in, T, false, n_embd, stream);
        exec.end_decode_step();
        CHECK(rel_rms(got, *ref) <= 0.08);
    }
}

TEST_CASE("tuner: probe_host measures H2D and CPU bandwidth on the host") {
    gpu::set_device(0);
    must(kernels::init());

    Banks banks(4);
    banks.separate(0, /*n_expert=*/16, /*top_k=*/2, /*n_embd=*/256, /*n_ff=*/256, QuantType::Q4_K, QuantType::Q4_K,
                   123);
    const CpuInfo cpu = detect_cpu();
    ExpertStore store = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget()));
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, cpu, /*n_threads=*/0, /*max_tokens=*/32));

    const HostProfile hp = must(probe_host(store, cpu_pool, 0, cpu, /*min_h2d_s=*/0.05, /*max_h2d_s=*/0.2));
    CHECK(hp.h2d_gb_s > 0.1);
    CHECK(hp.cpu_gb_s > 0.1);
    CHECK(hp.cpu_workers >= 1);
    CHECK(hp.physical_cores >= 1);
    CHECK(hp.mean_expert_bytes > 0);
    // Probe-layer service must not leak into runtime CPU timing stats.
    CHECK(cpu_pool.timing().calls == 0);
    CHECK(cpu_pool.timing().routes == 0);
    CHECK(cpu_pool.timing().service_ns == 0);
}

TEST_CASE("MoeExecutor: VRAM-resident ExpertStore::describe uses 0 pinned RAM and matches pinned load bit-exact") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const CpuInfo cpu = detect_cpu();

    constexpr int n_expert = 16;
    constexpr int top_k = 4;
    constexpr int64_t n_embd = 512;
    constexpr int64_t n_ff = 256;
    constexpr int max_tokens = 32;

    Banks banks(12);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 300);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 310);
    banks.fused_from(2, banks.descs[0]);

    ExpertStore pinned = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget()));
    ExpertStore vram_only = must(ExpertStore::describe(banks.descs));
    CHECK(pinned.is_pinned());
    CHECK(pinned.pinned_bytes() == pinned.bytes());
    CHECK_FALSE(vram_only.is_pinned());
    CHECK(vram_only.pinned_bytes() == 0);
    CHECK(vram_only.bytes() == pinned.bytes());

    const size_t gran = must(gpu::list_devices())[0].vram_granularity;
    const size_t full_chunks = MoeExecutor::cache_chunks_for(vram_only, size_t(1) << 44, gran);
    gpu::ChunkPool pool_vram = must(gpu::ChunkPool::create(0, (full_chunks + 4) * gran));
    gpu::ChunkPool pool_pin = must(gpu::ChunkPool::create(0, (full_chunks + 4) * gran));

    MoeExecutor exec_vram =
        must(MoeExecutor::create(vram_only, pool_vram, max_tokens, size_t(1) << 44, size_t(1) << 44, 0, &cpu, true));
    MoeExecutor exec_pin =
        must(MoeExecutor::create(pinned, pool_pin, max_tokens, size_t(1) << 44, size_t(1) << 44, 0));
    CHECK(exec_vram.cache_bytes() == exec_pin.cache_bytes());
    // Shrinking a VRAM-resident cache must be rejected (no host backing store).
    CHECK_FALSE(exec_vram.resize(MoeExecutor::cache_floor_bytes(vram_only), stream.get()).ok());

    DeviceInputs in = device_inputs(max_tokens, top_k, n_embd);
    std::mt19937 rng(77);
    uint64_t seed = 500;
    for (int64_t T : {int64_t(1), int64_t(8), int64_t(32)}) {
        for (int layer : {0, 1, 2}) {
            std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
            const auto got = run(exec_vram, layer, in, T, /*shared=*/true, n_embd, stream);
            const auto ref = run(exec_pin, layer, in, T, /*shared=*/true, n_embd, stream);
            CHECK(same_bits(got, ref));
        }
    }
    const MoeCacheStats st = exec_vram.stats(stream.get());
    for (int layer : {0, 1, 2})
        CHECK(st.layers[size_t(layer)].misses == 0);
}

TEST_CASE("MoeExecutor active span prefill populates free expert_cache slots for decode and repeat prefill") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 16, top_k = 4;
    constexpr int64_t kSpan = 64, kSub = 32;
    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 8100);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 8200);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, /*max_decode=*/4, 2 * floor, floor, kSub));
    DeviceInputs in = device_inputs(kSpan, top_k, n_embd);
    DeviceInputs dec = device_inputs(1, top_k, n_embd);
    must(exec.resize_prefill(kSub, /*need_stream_buf=*/true));
    exec.set_stream_cutoff(32);

    // First span prefill populates free cache slots evenly across both layers (8 experts each out of 16 slots).
    std::vector<int32_t> all_ids(size_t(kSpan * top_k));
    for (size_t r = 0; r < all_ids.size(); ++r)
        all_ids[r] = int32_t(r % size_t(n_expert));
    std::vector<int32_t> route_counts(size_t(n_expert), int32_t(kSpan * top_k / n_expert));
    std::vector<uint8_t> cpu_experts(size_t(n_expert), 0);

    for (int pass = 0; pass < 2; ++pass) {
        CHECK(exec.begin_active_span_prefill(kSpan, stream.get()));
        for (int l : {0, 1}) {
            upload_inputs(in, all_ids, kSpan, top_k, n_embd, 8300 + uint64_t(pass * 10 + l), stream);
            CHECK(exec.select_active_span_layer(l, route_counts.data(), n_expert, cpu_experts.data()) == 0);
            exec.launch_active_span_layer(l, route_counts.data(), n_expert, cpu_experts.data(), stream.get());
            for (int64_t off = 0; off < kSpan; off += kSub) {
                exec.run(l, as<float>(in.x.data()) + off * n_embd, as<int32_t>(in.ids.data()) + off * top_k,
                         as<float>(in.w.data()) + off * top_k, kSub, as<float>(in.out.data()) + off * n_embd,
                         stream.get(), nullptr, nullptr, 0, nullptr, off);
            }
            const auto got = download(in.out, size_t(kSpan * n_embd), stream);
            CHECK(same_bits(got, oracle(store.host_banks(l), in, kSpan, false, stream)));
        }
        exec.end_active_span_prefill(stream.get());
    }
    const MoeCacheStats stats_after_prefill = exec.stats(stream.get());
    CHECK(misses(stats_after_prefill) == 0);

    // Experts 0..7 were admitted evenly for both layers 0 and 1, so decoding experts {0,1,2,3} and {4,5,6,7} on both
    // layers hits 100% with 0 misses and bit-exact outputs.
    for (int l : {0, 1}) {
        for (const std::vector<int32_t>& ids :
             {std::vector<int32_t>{0, 1, 2, 3}, std::vector<int32_t>{4, 5, 6, 7}}) {
            upload_inputs(dec, ids, 1, top_k, n_embd, 8400 + uint64_t(l * 10 + ids[0]), stream);
            CHECK(same_bits(run(exec, l, dec, 1, true, n_embd, stream),
                            oracle(store.host_banks(l), dec, 1, true, stream)));
        }
    }
    CHECK(misses(exec.stats(stream.get())) == 0);
}

TEST_CASE("MoeExecutor prepare_decode + run matches standard run bit-exact in plain, hybrid, and graphed modes") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const CpuInfo cpu = detect_cpu();

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 24, top_k = 4, max_decode = 4;
    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 15100);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 15200);
    ExpertStore store = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);

    // Eligibility checks (including VRAM-resident store with no fetch_stream).
    {
        ExpertStore vram_only = must(ExpertStore::describe(banks.descs));
        const size_t gran = must(gpu::list_devices())[0].vram_granularity;
        const size_t full_chunks = MoeExecutor::cache_chunks_for(vram_only, size_t(1) << 44, gran);
        gpu::ChunkPool pool_vram = must(gpu::ChunkPool::create(0, (full_chunks + 4) * gran));
        MoeExecutor exec_vram =
            must(MoeExecutor::create(vram_only, pool_vram, max_decode, size_t(1) << 44, size_t(1) << 44, 0, &cpu, true));
        CHECK_FALSE(exec_vram.can_prepare_decode(0, 1));
    }

    REQUIRE(cpu.physical_core_cpus.size() >= 5);
    const std::vector<int> lane_prep{cpu.physical_core_cpus[1], cpu.physical_core_cpus[2]};
    const std::vector<int> lane_ref{cpu.physical_core_cpus[3], cpu.physical_core_cpus[4]};
    CpuMoePool cpu_prep = must(CpuMoePool::create(store, cpu, 0, max_decode, lane_prep));
    CpuMoePool cpu_ref = must(CpuMoePool::create(store, cpu, 0, max_decode, lane_ref));

    gpu::ChunkPool pool_prep = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    gpu::ChunkPool pool_ref = must(gpu::ChunkPool::create(0, size_t(128) << 20));
    MoeExecutor prep = must(MoeExecutor::create(store, pool_prep, max_decode, floor, floor, 32));
    MoeExecutor ref = must(MoeExecutor::create(store, pool_ref, max_decode, floor, floor, 32));

    CHECK(prep.can_prepare_decode(0, 1));
    CHECK(prep.can_prepare_decode(1, 3));
    CHECK_FALSE(prep.can_prepare_decode(0, 0));
    CHECK_FALSE(prep.can_prepare_decode(0, -1));
    CHECK_FALSE(prep.can_prepare_decode(0, max_decode + 1));
    CHECK_FALSE(prep.can_prepare_decode(2, 1));
    CHECK_FALSE(prep.can_prepare_decode(-1, 1));

    // demote threshold (n_expert=24, top_k=4 -> 6 tokens demotes) and streamed prefill eligibility checks.
    {
        gpu::ChunkPool pool_wide = must(gpu::ChunkPool::create(0, size_t(128) << 20));
        MoeExecutor wide = must(MoeExecutor::create(store, pool_wide, 8, floor, floor, 32));
        CHECK(wide.can_prepare_decode(0, 5));
        CHECK_FALSE(wide.can_prepare_decode(0, 6));
        must(wide.resize_prefill(32, /*need_stream_buf=*/true));
        wide.set_prefill_streamed(true);
        CHECK_FALSE(wide.can_prepare_decode(0, 1));
        wide.set_prefill_streamed(false);
        wide.set_stream_cutoff(16);
        wide.begin_prefill(32, stream.get());
        CHECK_FALSE(wide.can_prepare_decode(0, 1));
        wide.end_prefill(stream.get());
        wide.set_stream_cutoff(MoeExecutor::kDefaultStreamCutoff);
        CHECK(wide.can_prepare_decode(0, 1));
    }

    DeviceInputs in = device_inputs(max_decode, top_k, n_embd);
    DeviceInputs in_ref = device_inputs(max_decode, top_k, n_embd);
    std::mt19937 rng(15300);
    uint64_t seed = 15400;

    // 1. Plain GPU-only mode (T=1 and T=3, bracketed and unbracketed).
    for (int step = 0; step < 10; ++step) {
        const bool bracketed = (step % 2) == 0;
        const int64_t T = (step % 3) == 0 ? 3 : 1;
        if (bracketed) {
            prep.begin_decode_forward(stream.get());
            ref.begin_decode_forward(stream.get());
        }
        for (int layer : {0, 1}) {
            CAPTURE(step);
            CAPTURE(bracketed);
            CAPTURE(T);
            CAPTURE(layer);
            const std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
            upload_inputs(in_ref, ids, T, top_k, n_embd, seed, stream);
            prep.prepare_decode(layer, as<float>(in.x.data()), as<int32_t>(in.ids.data()), as<float>(in.w.data()), T,
                                stream.get());
            // Simulate concurrent mixer/shared work on `stream` between prepare_decode and run.
            gpu::memset_async(in.out.data(), 0, size_t(T * n_embd) * sizeof(float), stream);
            const auto got = run(prep, layer, in, T, true, n_embd, stream);
            const auto expected = run(ref, layer, in_ref, T, true, n_embd, stream);
            CHECK(same_bits(got, expected));
        }
        if (bracketed) {
            prep.end_decode_forward(stream.get());
            ref.end_decode_forward(stream.get());
        }
    }
    const MoeCacheStats sp = prep.stats(stream.get());
    const MoeCacheStats sr = ref.stats(stream.get());
    for (int l : {0, 1}) {
        CHECK(sp.layers[size_t(l)].calls == sr.layers[size_t(l)].calls);
        CHECK(sp.layers[size_t(l)].active == sr.layers[size_t(l)].active);
        CHECK(sp.layers[size_t(l)].misses == sr.layers[size_t(l)].misses);
    }

    // 2. Hybrid CPU split mode (T=1 and T=3 across fetch shares).
    must(prep.attach_cpu_pool(&cpu_prep));
    must(ref.attach_cpu_pool(&cpu_ref));
    prep.set_decode_use_cpu(true);
    ref.set_decode_use_cpu(true);
    uint64_t seq = 0;
    for (float share : {0.0f, 0.25f, 1.0f}) {
        prep.set_decode_fetch_share(share, stream.get());
        ref.set_decode_fetch_share(share, stream.get());
        stream.sync();
        for (int64_t T : {int64_t(1), int64_t(3)}) {
            CAPTURE(share);
            CAPTURE(T);
            ++seq;
            prep.begin_decode_step(seq, /*use_cpu=*/true);
            ref.begin_decode_step(seq, /*use_cpu=*/true);
            prep.begin_decode_forward(stream.get());
            ref.begin_decode_forward(stream.get());
            for (int layer : {0, 1}) {
                CAPTURE(layer);
                const std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
                upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
                upload_inputs(in_ref, ids, T, top_k, n_embd, seed, stream);
                prep.prepare_decode(layer, as<float>(in.x.data()), as<int32_t>(in.ids.data()), as<float>(in.w.data()),
                                    T, stream.get());
                gpu::memset_async(in.out.data(), 0, size_t(T * n_embd) * sizeof(float), stream);
                const auto got = run(prep, layer, in, T, true, n_embd, stream);
                const auto expected = run(ref, layer, in_ref, T, true, n_embd, stream);
                CHECK(same_bits(got, expected));
            }
            prep.end_decode_forward(stream.get());
            ref.end_decode_forward(stream.get());
            stream.sync();
            prep.end_decode_step();
            ref.end_decode_step();
        }
    }

    // 3. CUDA graph capture and replay for both plain GPU-only and hybrid CPU split (2 layers, T=3).
    constexpr int64_t kG = 3;
    prep.set_decode_fetch_share(0.25f, stream.get());
    ref.set_decode_fetch_share(0.25f, stream.get());
    stream.sync();

    auto capture_two_layers = [&](bool use_cpu) {
        prep.set_decode_use_cpu(use_cpu);
        if (use_cpu)
            prep.begin_decode_step(1, /*use_cpu=*/false);
        gpu::Graph::begin_capture(stream);
        prep.begin_decode_forward(stream.get());
        for (int layer : {0, 1}) {
            prep.prepare_decode(layer, as<float>(in.x.data()), as<int32_t>(in.ids.data()), as<float>(in.w.data()), kG,
                                stream.get());
            gpu::memset_async(in.out.data(), 0, size_t(kG * n_embd) * sizeof(float), stream);
            prep.run(layer, as<float>(in.x.data()), as<int32_t>(in.ids.data()), as<float>(in.w.data()), kG,
                     as<float>(in.out.data()), stream.get(), as<float>(in.sh.data()), as<float>(in.gl.data()),
                     kGateStride);
        }
        prep.end_decode_forward(stream.get());
        return must(gpu::Graph::end_capture(stream));
    };

    gpu::Graph plain_g = capture_two_layers(false);
    gpu::Graph split_g = capture_two_layers(true);

    for (int rep = 0; rep < 6; ++rep) {
        const bool split = (rep % 2) == 1;
        CAPTURE(rep);
        CAPTURE(split);
        ref.set_decode_use_cpu(split);
        const std::vector<int32_t> ids = routes(kG, top_k, n_expert, rng);
        upload_inputs(in, ids, kG, top_k, n_embd, ++seed, stream);
        upload_inputs(in_ref, ids, kG, top_k, n_embd, seed, stream);
        ++seq;
        if (split) {
            prep.begin_decode_step(seq, /*use_cpu=*/true);
            ref.begin_decode_step(seq, /*use_cpu=*/true);
        }
        (split ? split_g : plain_g).launch(stream, seq);
        const auto got = download(in.out, size_t(kG * n_embd), stream);
        ref.begin_decode_forward(stream.get());
        (void)run(ref, 0, in_ref, kG, true, n_embd, stream);
        const auto expected = run(ref, 1, in_ref, kG, true, n_embd, stream);
        ref.end_decode_forward(stream.get());
        if (split) {
            stream.sync();
            prep.end_decode_step();
            ref.end_decode_step();
        }
        CHECK(same_bits(got, expected));
    }
    must(prep.attach_cpu_pool(nullptr));
    must(ref.attach_cpu_pool(nullptr));
}

TEST_CASE("MoeExecutor sub-layer pool floor (n_slots=80 < 512): uniform split, slicing, CPU offload, resize") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const CpuInfo cpu = detect_cpu();

    constexpr int64_t n_embd = 256, n_ff = 32;
    constexpr int n_expert = 512, top_k = 10, max_decode = 4, max_prefill = 32;
    constexpr int kFloorSlots = 80; // max(64, top_k * 8)

    // 10 distinct (gate/up, down) quant pools with 1..4 layers each (20 layers total).
    const std::array<std::pair<QuantType, QuantType>, 10> quants = {{
        {QuantType::Q4_K, QuantType::Q4_0},
        {QuantType::Q5_K, QuantType::Q4_0},
        {QuantType::Q6_K, QuantType::Q4_0},
        {QuantType::Q4_0, QuantType::Q4_0},
        {QuantType::Q8_0, QuantType::Q4_0},
        {QuantType::Q4_K, QuantType::Q8_0},
        {QuantType::Q5_K, QuantType::Q8_0},
        {QuantType::Q6_K, QuantType::Q8_0},
        {QuantType::Q4_0, QuantType::Q8_0},
        {QuantType::Q8_0, QuantType::Q8_0},
    }};
    const std::array<int, 10> pool_layers = {1, 1, 1, 1, 2, 2, 2, 3, 3, 4};

    Banks banks(60);
    int layer_id = 0;
    std::vector<int> rep_layer;
    rep_layer.reserve(10);
    for (size_t pi = 0; pi < 10; ++pi) {
        rep_layer.push_back(layer_id);
        for (int k = 0; k < pool_layers[pi]; ++k) {
            banks.separate(layer_id, n_expert, top_k, n_embd, n_ff, quants[pi].first, quants[pi].second,
                           20000 + uint64_t(layer_id) * 10);
            ++layer_id;
        }
    }

    ExpertStore store = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    size_t expected_floor = 0;
    for (size_t pi = 0; pi < 10; ++pi) {
        const ExpertStore::LayerBanks& b = store.host_banks(rep_layer[pi]);
        const size_t slot_bytes = size_t(b.gate.matrix_bytes + b.up.matrix_bytes + b.down.matrix_bytes);
        expected_floor += size_t(kFloorSlots) * slot_bytes;
    }
    CHECK(floor == expected_floor);
    CHECK(floor < store.bytes() / 4); // far below the old 1-layer (512-slot) floor

    const size_t full = store.bytes();
    const size_t mid = floor + (full - floor) * 35 / 100;
    const size_t gran = must(gpu::list_devices())[0].vram_granularity;
    const size_t max_chunks = MoeExecutor::cache_chunks_for(store, full, gran);
    const size_t pf_chunks = MoeExecutor::prefill_chunks_for(store, max_decode, max_prefill, full, false, gran);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, (max_chunks + pf_chunks + 8) * gran));
    MoeExecutor exec = must(MoeExecutor::create(store, pool, max_decode, full, floor, max_prefill));
    must(exec.resize_prefill(max_prefill, /*need_stream_buf=*/false));

    // At the floor, every pool gets exactly 80 slots (< 512).
    {
        const MoeCacheStats s = exec.stats(stream.get());
        REQUIRE(s.pools.size() == 10);
        for (const auto& p : s.pools)
            CHECK(p.slots == kFloorSlots);
    }

    // Decode (T=1, 3) and multi-slice routed prefill (T=16 -> 160 routes > 80 slots) on 1-layer and 4-layer pools.
    DeviceInputs in = device_inputs(max_prefill, top_k, n_embd);
    std::mt19937 rng(2026);
    uint64_t seed = 21000;
    for (int l : {rep_layer[0], rep_layer[9]}) {
        for (int64_t T : {int64_t(1), int64_t(3), int64_t(16)}) {
            CAPTURE(l);
            CAPTURE(T);
            std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
            const auto got = run(exec, l, in, T, true, n_embd, stream);
            // Multi-slice (nt = 8) matches the sliced oracle bit-for-bit; full T=16 oracle uses MMQ vs mmvq.
            const auto expected = sliced_oracle(store.host_banks(l), in, T, 8, true, stream);
            CHECK(same_bits(got, expected));
            if (T > 8)
                CHECK(rel_rms_of(got, oracle(store.host_banks(l), in, T, true, stream)) <= 5e-3);
        }
    }

    // Hybrid CPU offload at the 80-slot floor (T=1, 3).
    CpuMoePool cpu_pool = must(CpuMoePool::create(store, cpu, /*n_threads=*/0, max_decode));
    must(exec.attach_cpu_pool(&cpu_pool));
    exec.set_decode_use_cpu(true);
    uint64_t seq = 0;
    for (float share : {0.0f, 0.25f, 1.0f}) {
        exec.set_decode_fetch_share(share, stream.get());
        stream.sync();
        for (int64_t T : {int64_t(1), int64_t(3)}) {
            CAPTURE(share);
            CAPTURE(T);
            std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
            exec.begin_decode_step(++seq, /*use_cpu=*/true);
            const auto got = run(exec, rep_layer[9], in, T, true, n_embd, stream);
            exec.end_decode_step();
            CHECK(rel_rms_of(got, oracle(store.host_banks(rep_layer[9]), in, T, true, stream)) <= 0.08);
        }
    }
    exec.set_decode_use_cpu(false);
    must(exec.attach_cpu_pool(nullptr));

    // Grow to ~35% of remaining bytes: all 10 pools get nearly uniform residency (no 100% vs 25% starvation).
    must(exec.resize(mid, stream.get()));
    {
        const MoeCacheStats s = exec.stats(stream.get());
        double min_res = 1.0, max_res = 0.0;
        for (const auto& p : s.pools) {
            const double res = double(p.slots) / double(p.experts);
            min_res = std::min(min_res, res);
            max_res = std::max(max_res, res);
            CHECK(p.slots > kFloorSlots);
        }
        CAPTURE(min_res);
        CAPTURE(max_res);
        CHECK(min_res >= 0.35);
        CHECK(max_res <= 0.50);
    }

    // Shrink back to the 80-slot floor and verify decode still matches bit-for-bit.
    must(exec.resize(floor, stream.get()));
    {
        const MoeCacheStats s = exec.stats(stream.get());
        for (const auto& p : s.pools)
            CHECK(p.slots == kFloorSlots);
        std::vector<int32_t> ids = routes(3, top_k, n_expert, rng);
        upload_inputs(in, ids, 3, top_k, n_embd, ++seed, stream);
        CHECK(same_bits(run(exec, rep_layer[9], in, 3, true, n_embd, stream),
                        oracle(store.host_banks(rep_layer[9]), in, 3, true, stream)));
    }
}

TEST_CASE("MoeExecutor streamed prefill at sub-layer floor (max_slots=80 < n_expert=512)") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const CpuInfo cpu = detect_cpu();

    constexpr int64_t n_embd = 256, n_ff = 32;
    constexpr int n_expert = 512, top_k = 10, max_decode = 16, max_prefill = 32;
    constexpr int kFloorSlots = 80; // max(64, top_k * 8)

    Banks banks(6);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::MXFP4, QuantType::MXFP4, 30000);
    banks.separate(1, n_expert, top_k, n_embd, n_ff, QuantType::Q4_0, QuantType::Q4_0, 30100);

    ExpertStore store = must(ExpertStore::load(banks.descs, cpu, am::test::default_ram_budget()));
    const size_t floor = MoeExecutor::cache_floor_bytes(store);
    const size_t gran = must(gpu::list_devices())[0].vram_granularity;
    const size_t cache_chunks = MoeExecutor::cache_chunks_for(store, floor, gran);
    const size_t pf_chunks =
        MoeExecutor::prefill_chunks_for(store, max_decode, max_prefill, floor, /*need_stream_buf=*/true, gran);
    gpu::ChunkPool pool = must(gpu::ChunkPool::create(0, (cache_chunks + pf_chunks + 8) * gran));
    // max_cache_bytes == floor forces max_slots[pi] == 80 < n_expert == 512 on both pools.
    MoeExecutor exec = must(MoeExecutor::create(store, pool, max_decode, floor, floor, max_prefill));
    must(exec.resize_prefill(max_prefill, /*need_stream_buf=*/true));
    exec.set_prefill_streamed(true);

    const MoeCacheStats s = exec.stats(stream.get());
    REQUIRE(s.pools.size() == 2);
    for (const auto& p : s.pools)
        CHECK(p.slots == kFloorSlots);

    DeviceInputs in = device_inputs(max_prefill, top_k, n_embd);
    std::mt19937 rng(3026);
    uint64_t seed = 31000;
    // T=16 hits decode_scratch and T=32 hits prefill_scratch; both flatten to n_rows >= 160.
    for (int64_t T : {int64_t(16), int64_t(32)}) {
        exec.begin_prefill(T, stream.get());
        for (int l : {0, 1}) {
            CAPTURE(T);
            CAPTURE(l);
            const std::vector<int32_t> ids = routes(T, top_k, n_expert, rng);
            upload_inputs(in, ids, T, top_k, n_embd, ++seed, stream);
            const auto got = run(exec, l, in, T, true, n_embd, stream);
            const auto expected = oracle(store.host_banks(l), in, T, true, stream);
            CHECK(rel_rms_of(got, expected) <= 5e-3);
        }
        exec.end_prefill(stream.get());
    }
    exec.set_prefill_streamed(false);
}

TEST_CASE("CpuMoePool: host-waited eager prefill skips GPU doorbells and RAII releases decode doorbells on shutdown") {
    gpu::set_device(0);
    must(kernels::init());

    constexpr int64_t n_embd = 256, n_ff = 256;
    constexpr int n_expert = 8, top_k = 2, max_tokens = 4;
    Banks banks(3);
    banks.separate(0, n_expert, top_k, n_embd, n_ff, QuantType::Q4_K, QuantType::Q5_K, 41000);
    ExpertStore store = must(ExpertStore::load(banks.descs, detect_cpu(), am::test::default_ram_budget()));

    gpu::Doorbell done_db = must(gpu::Doorbell::create());
    const std::array<const gpu::Doorbell*, 1> dbs = {&done_db};

    std::vector<float> x = random_floats(size_t(max_tokens * n_embd), 41100);
    std::vector<float> w(size_t(max_tokens * top_k), 0.5f);
    std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> out(size_t(max_tokens * n_embd), 0.0f);

    kernels::ExpertCpuMailbox decode_mb{};
    decode_mb.cpu_ids = ids.data();
    decode_mb.cpu_weights = w.data();
    decode_mb.x_pinned = x.data();
    decode_mb.cpu_out = out.data();

    kernels::ExpertCpuMailbox prefill_mb{};
    prefill_mb.cpu_ids = ids.data();
    prefill_mb.cpu_weights = w.data();
    prefill_mb.x_pinned = x.data();
    prefill_mb.cpu_out = out.data();

    {
        CpuMoePool pool = must(CpuMoePool::create(store, detect_cpu(), 2, max_tokens));
        pool.bind_mailbox(&decode_mb, dbs);
        pool.bind_prefill_mailbox(&prefill_mb);

        // 1. Eager prefill with cpu_count > 0 completes via wait_prefill_layer without ringing done_db.
        pool.begin_prefill_step();
        prefill_mb.n_tokens = max_tokens;
        prefill_mb.cpu_count = n_expert;
        prefill_mb.step_seq = 10;
        std::atomic_ref<uint64_t>(prefill_mb.req).store((uint64_t(10) << 16) | 0u, std::memory_order_release);
        pool.wait_prefill_layer(10, 0);
        CHECK(done_db.load() == 0);
        const auto ref = host_reference(store.host_banks(0), x, ids, w, max_tokens);
        CHECK(rel_rms_of(out, ref) <= 1e-5);

        // 2. Eager prefill with cpu_count == 0 (fast-path zero-count req) also completes without touching done_db.
        prefill_mb.cpu_count = 0;
        prefill_mb.step_seq = 11;
        std::atomic_ref<uint64_t>(prefill_mb.req).store((uint64_t(11) << 16) | 0u, std::memory_order_release);
        pool.wait_prefill_layer(11, 0);
        CHECK(done_db.load() == 0);
        pool.end_step();

        // 3. Decode mailbox DOES ring done_db and refreshes per-layer liveness.
        pool.begin_step(20);
        decode_mb.n_tokens = max_tokens;
        decode_mb.cpu_count = n_expert;
        decode_mb.step_seq = 20;
        std::atomic_ref<uint64_t>(decode_mb.req).store((uint64_t(20) << 16) | 0u, std::memory_order_release);
        done_db.cpu_wait(20);
        CHECK(done_db.load() == 20);
        pool.end_step();

        // 4. Active decode step on pool destruction releases done_db via RAII so GPU streams cannot wedge.
        pool.begin_step(42);
    }
    CHECK(done_db.load() == 42);
}
