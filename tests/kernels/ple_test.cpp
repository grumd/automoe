// GPU unit tests for PLE kernels (ple_gate, ple_conv_silu):
// - ple_gate vs CPU fp64 reference (s == 0, |s| < 1e-6, negative s, T = 0, 1, 7, 512, scalar & float4 paths)
// - ple_conv_silu vs CPU fp64 reference: single-shot vs multi-chunk prefill, multi-seq, fused residual add,
//   general fallback, non-mutating verify (W = 4) + commit(L = 0, 2, 4), CUDA graph capture/replay, and BF16
//   weights.
// - ple_conv_silu's snapshot is bit-identical to the history after a chunk ending at the snapshot.

#include "../gpu/gpu_test.h"
#include "../support/bf16.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/gdn.h"
#include "kernels/commit_rows.h"
#include "kernels/kernels.h"
#include "kernels/arch/ple.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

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

uint16_t f32_to_fp16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    const int32_t exp = int32_t((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10)
            return uint16_t(sign);
        mant |= 0x800000U;
        const uint32_t shift = uint32_t(14 - exp);
        const uint32_t round_bit = 1U << (shift - 1);
        uint32_t h = mant >> shift;
        if ((mant & (round_bit - 1)) != 0 || (h & 1U) != 0)
            h += (mant & round_bit) ? 1U : 0U;
        return uint16_t(sign | h);
    }
    if (exp >= 31)
        return uint16_t(sign | 0x7C00U);
    uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (h & 1U) != 0))
        ++h;
    return uint16_t(sign | h);
}

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x3FFU;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFU;
            out = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

double rel_rms(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num) / std::sqrt(den) : std::sqrt(num);
}

double max_abs(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        m = std::max(m, std::abs(double(got[i]) - double(ref[i])));
    return m;
}

void ple_gate_ref(const std::vector<float>& key, const std::vector<float>& query, const std::vector<float>& value,
                  std::vector<float>& gated, std::vector<float>& gate_out, int64_t n_tokens, int64_t hc,
                  int64_t n_embd) {
    gated.assign(size_t(n_tokens * hc * n_embd), 0.0f);
    gate_out.assign(size_t(n_tokens * hc), 0.0f);
    const double inv_sqrt = 1.0 / std::sqrt(double(n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const int64_t row = t * hc + s;
            double dot = 0.0;
            for (int64_t i = 0; i < n_embd; ++i)
                dot += double(key[size_t(row * n_embd + i)]) * double(query[size_t(row * n_embd + i)]);
            const double sd = dot * inv_sqrt;
            const double sgn = (sd > 0.0) ? 1.0 : ((sd < 0.0) ? -1.0 : 0.0);
            const double mag = std::sqrt(std::max(std::abs(sd), 1e-6));
            const double g = 1.0 / (1.0 + std::exp(-(sgn * mag)));
            gate_out[size_t(row)] = float(g);
            for (int64_t i = 0; i < n_embd; ++i)
                gated[size_t(row * n_embd + i)] = float(double(value[size_t(t * n_embd + i)]) * g);
        }
    }
}

void ple_conv_silu_ref_f32(const std::vector<float>& x, const std::vector<float>& w, std::vector<float>& state,
                           int64_t state_slot_stride, const std::vector<int32_t>& slot_ids,
                           std::vector<float>& conv_out, int64_t n_seqs, int64_t n_seq_tokens, int64_t channels,
                           int64_t kernel_size, int64_t dilation) {
    const int64_t hist_len = (kernel_size - 1) * dilation;
    conv_out.assign(size_t(n_seqs * n_seq_tokens * channels), 0.0f);
    for (int64_t seq = 0; seq < n_seqs; ++seq) {
        const int64_t slot = slot_ids[size_t(seq)];
        std::vector<double> hist(size_t(hist_len * channels), 0.0);
        for (int64_t j = 0; j < hist_len; ++j)
            for (int64_t c = 0; c < channels; ++c)
                hist[size_t(j * channels + c)] = double(state[size_t(slot * state_slot_stride + j * channels + c)]);

        const int64_t tok_base = seq * n_seq_tokens;
        for (int64_t t = 0; t < n_seq_tokens; ++t) {
            for (int64_t c = 0; c < channels; ++c) {
                double sum = 0.0;
                for (int64_t k = 0; k < kernel_size; ++k) {
                    const int64_t pos = t - (kernel_size - 1 - k) * dilation;
                    const double xv = pos < 0 ? hist[size_t((pos + hist_len) * channels + c)]
                                              : double(x[size_t((tok_base + pos) * channels + c)]);
                    const double wv = double(w[size_t(c * kernel_size + k)]);
                    sum += xv * wv;
                }
                const double y = sum / (1.0 + std::exp(-sum));
                conv_out[size_t((tok_base + t) * channels + c)] = float(y);
            }
        }

        for (int64_t j = 0; j < hist_len; ++j) {
            const int64_t pos = n_seq_tokens - hist_len + j;
            for (int64_t c = 0; c < channels; ++c) {
                const double xv = pos < 0 ? hist[size_t((pos + hist_len) * channels + c)]
                                          : double(x[size_t((tok_base + pos) * channels + c)]);
                state[size_t(slot * state_slot_stride + j * channels + c)] = float(xv);
            }
        }
    }
}

void ple_conv_silu_ref(const std::vector<float>& x, const std::vector<uint16_t>& w_fp16, std::vector<float>& state,
                       int64_t state_slot_stride, const std::vector<int32_t>& slot_ids, std::vector<float>& conv_out,
                       int64_t n_seqs, int64_t n_seq_tokens, int64_t channels, int64_t kernel_size, int64_t dilation) {
    std::vector<float> w(w_fp16.size());
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = fp16_bits_to_f32(w_fp16[i]);
    ple_conv_silu_ref_f32(x, w, state, state_slot_stride, slot_ids, conv_out, n_seqs, n_seq_tokens, channels,
                          kernel_size, dilation);
}

} // namespace

TEST_CASE("ple_gate: CPU fp64 parity, edge cases (s==0, |s|<1e-6, negative), and T=0,1,7,512") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // T == 0 is a no-op.
    kernels::ple_gate(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 2048, stream.get());
    stream.sync();

    // Edge cases on T=1, hc=4, n_embd=64:
    //   stream 0: s == 0.0 -> gate == 0.5 exactly
    //   stream 1: s == +1e-8 (< 1e-6 clamp) -> gate == sigmoid(+1e-3)
    //   stream 2: s == -1e-8 (|s| < 1e-6 clamp) -> gate == sigmoid(-1e-3)
    //   stream 3: large negative s -> gate near 0
    {
        constexpr int64_t T = 1, hc = 4, D = 64;
        std::vector<float> key(size_t(T * hc * D), 0.0f);
        std::vector<float> query(size_t(T * hc * D), 0.0f);
        std::vector<float> value = random_floats(size_t(T * D), 11);

        // stream 0: all zero -> s == 0
        // stream 1: dot = +8e-8, s = dot / 8 = +1e-8
        key[1 * D + 0] = 1e-4f;
        query[1 * D + 0] = 8e-4f;
        // stream 2: dot = -8e-8, s = -1e-8
        key[2 * D + 0] = -1e-4f;
        query[2 * D + 0] = 8e-4f;
        // stream 3: dot = -32.0, s = -4.0 -> -sqrt(4) = -2 -> sigmoid(-2)
        for (int64_t i = 0; i < D; ++i) {
            key[3 * D + i] = -1.0f;
            query[3 * D + i] = 0.5f;
        }

        std::vector<float> ref_gated, ref_gate;
        ple_gate_ref(key, query, value, ref_gated, ref_gate, T, hc, D);

        auto d_k = upload(key, stream);
        auto d_q = upload(query, stream);
        auto d_v = upload(value, stream);
        auto d_gated = must(gpu::DeviceBuffer::create(0, ref_gated.size() * sizeof(float)));
        auto d_gate = must(gpu::DeviceBuffer::create(0, ref_gate.size() * sizeof(float)));

        kernels::ple_gate(as<float>(d_k.data()), as<float>(d_q.data()), as<float>(d_v.data()),
                          as<float>(d_gated.data()), as<float>(d_gate.data()), T, hc, D, stream.get());
        const auto got_gate = download<float>(d_gate, ref_gate.size(), stream);
        const auto got_gated = download<float>(d_gated, ref_gated.size(), stream);

        CHECK(got_gate[0] == doctest::Approx(0.5f).epsilon(1e-7));
        CHECK(max_abs(got_gate, ref_gate) < 1e-6);
        CHECK(rel_rms(got_gated, ref_gated) < 1e-6);
    }

    // Random shapes: T = 1, 7, 512 with D = 2048 (float4 path) and D = 13 (scalar path).
    for (int64_t D : {int64_t(13), int64_t(2048)}) {
        for (int64_t T : {int64_t(1), int64_t(7), int64_t(512)}) {
            if (D == 13 && T == 512)
                continue;
            constexpr int64_t hc = 4;
            const auto key = random_floats(size_t(T * hc * D), uint64_t(100 + T + D));
            const auto query = random_floats(size_t(T * hc * D), uint64_t(200 + T + D));
            const auto value = random_floats(size_t(T * D), uint64_t(300 + T + D));

            std::vector<float> ref_gated, ref_gate;
            ple_gate_ref(key, query, value, ref_gated, ref_gate, T, hc, D);

            auto d_k = upload(key, stream);
            auto d_q = upload(query, stream);
            auto d_v = upload(value, stream);
            auto d_gated = must(gpu::DeviceBuffer::create(0, ref_gated.size() * sizeof(float)));
            auto d_gate = must(gpu::DeviceBuffer::create(0, ref_gate.size() * sizeof(float)));

            kernels::ple_gate(as<float>(d_k.data()), as<float>(d_q.data()), as<float>(d_v.data()),
                              as<float>(d_gated.data()), as<float>(d_gate.data()), T, hc, D, stream.get());
            const auto got_gate = download<float>(d_gate, ref_gate.size(), stream);
            const auto got_gated = download<float>(d_gated, ref_gated.size(), stream);

            CHECK(max_abs(got_gate, ref_gate) < 1e-5);
            CHECK(rel_rms(got_gated, ref_gated) < 1e-5);
        }
    }
}

TEST_CASE("ple_conv_silu: single-shot vs multi-chunk, multi-seq, fused add, verify+commit, and CUDA graph") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // T == 0 is a no-op.
    kernels::ple_conv_silu(nullptr, nullptr, QuantType::F16, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                           0, -1, nullptr, 0, 1, 0, 256, 4, 3, stream.get());
    stream.sync();

    // 1. Single-shot vs multi-chunk prefill equivalence (T = 64 -> exercises long prefill path vs chunks 1,3,7,13,40).
    {
        constexpr int64_t n_seqs = 2;
        constexpr int64_t T = 64;
        constexpr int64_t C = 256;
        constexpr int64_t K = 4;
        constexpr int64_t D = 3;
        constexpr int64_t H = (K - 1) * D;
        constexpr int64_t slot_stride = H * C + 64; // padded stride
        const std::vector<int32_t> slot_ids{2, 0};

        const auto x = random_floats(size_t(n_seqs * T * C), 401);
        const auto w_f32 = random_floats(size_t(C * K), 402);
        std::vector<uint16_t> w_fp16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i)
            w_fp16[i] = f32_to_fp16_bits(w_f32[i]);
        const auto init_state = random_floats(size_t(4 * slot_stride), 403);

        // CPU fp64 reference.
        std::vector<float> ref_state = init_state;
        std::vector<float> ref_out;
        ple_conv_silu_ref(x, w_fp16, ref_state, slot_stride, slot_ids, ref_out, n_seqs, T, C, K, D);

        // Single-shot GPU (T = 64 > 32 -> long prefill path).
        auto d_x = upload(x, stream);
        auto d_w = upload(w_fp16, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_state_single = upload(init_state, stream);
        auto d_out_single = must(gpu::DeviceBuffer::create(0, ref_out.size() * sizeof(float)));

        kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_state_single.data()), slot_stride, as<int32_t>(d_slots.data()),
                               as<float>(d_out_single.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs,
                               T, C, K, D, stream.get());
        const auto got_single = download<float>(d_out_single, ref_out.size(), stream);
        const auto state_single = download<float>(d_state_single, init_state.size(), stream);
        CHECK(rel_rms(got_single, ref_out) < 1e-6);
        CHECK(max_abs(state_single, ref_state) < 1e-6);

        // Multi-chunk GPU (chunks of 1, 3, 7, 13, 40 = 64).
        auto d_state_chunked = upload(init_state, stream);
        std::vector<float> got_chunked(ref_out.size(), 0.0f);
        int64_t pos = 0;
        for (int64_t chunk : {int64_t(1), int64_t(3), int64_t(7), int64_t(13), int64_t(40)}) {
            std::vector<float> xc(size_t(n_seqs * chunk * C));
            for (int64_t s = 0; s < n_seqs; ++s) {
                std::memcpy(xc.data() + size_t(s * chunk * C), x.data() + size_t((s * T + pos) * C),
                            size_t(chunk * C) * sizeof(float));
            }
            auto d_xc = upload(xc, stream);
            auto d_oc = must(gpu::DeviceBuffer::create(0, xc.size() * sizeof(float)));
            kernels::ple_conv_silu(as<float>(d_xc.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                                   as<float>(d_state_chunked.data()), slot_stride, as<int32_t>(d_slots.data()),
                                   as<float>(d_oc.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs,
                                   chunk, C, K, D, stream.get());
            const auto oc = download<float>(d_oc, xc.size(), stream);
            for (int64_t s = 0; s < n_seqs; ++s) {
                std::memcpy(got_chunked.data() + size_t((s * T + pos) * C), oc.data() + size_t(s * chunk * C),
                            size_t(chunk * C) * sizeof(float));
            }
            pos += chunk;
        }
        const auto state_chunked = download<float>(d_state_chunked, init_state.size(), stream);
        CHECK(max_abs(got_chunked, got_single) < 1e-6);
        CHECK(max_abs(state_chunked, state_single) == 0.0);

        // Fused residual += gated + conv_out (with conv_out == nullptr).
        const auto gated = random_floats(ref_out.size(), 404);
        const auto res_init = random_floats(ref_out.size(), 405);
        auto d_gated = upload(gated, stream);
        auto d_res = upload(res_init, stream);
        auto d_state_fused = upload(init_state, stream);
        kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_state_fused.data()), slot_stride, as<int32_t>(d_slots.data()), nullptr,
                               as<float>(d_gated.data()), as<float>(d_res.data()), nullptr, 0, 0, -1, nullptr, 0,
                               n_seqs, T, C, K, D, stream.get());
        const auto got_res = download<float>(d_res, ref_out.size(), stream);
        std::vector<float> exp_res(ref_out.size());
        for (size_t i = 0; i < ref_out.size(); ++i)
            exp_res[i] = res_init[i] + gated[i] + got_single[i];
        CHECK(max_abs(got_res, exp_res) < 1e-6);
    }

    // 2. General fallback (kernel_size = 3, dilation = 2 -> hist = 4).
    {
        constexpr int64_t n_seqs = 2, T = 10, C = 192, K = 3, D = 2, H = (K - 1) * D;
        constexpr int64_t slot_stride = H * C;
        const std::vector<int32_t> slot_ids{1, 0};
        const auto x = random_floats(size_t(n_seqs * T * C), 501);
        const auto w_f32 = random_floats(size_t(C * K), 502);
        std::vector<uint16_t> w_fp16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i)
            w_fp16[i] = f32_to_fp16_bits(w_f32[i]);
        const auto init_state = random_floats(size_t(2 * slot_stride), 503);

        std::vector<float> ref_state = init_state;
        std::vector<float> ref_out;
        ple_conv_silu_ref(x, w_fp16, ref_state, slot_stride, slot_ids, ref_out, n_seqs, T, C, K, D);

        auto d_x = upload(x, stream);
        auto d_w = upload(w_fp16, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_state = upload(init_state, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, ref_out.size() * sizeof(float)));
        kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_state.data()), slot_stride, as<int32_t>(d_slots.data()),
                               as<float>(d_out.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs, T, C,
                               K, D, stream.get());
        CHECK(rel_rms(download<float>(d_out, ref_out.size(), stream), ref_out) < 1e-6);
        CHECK(max_abs(download<float>(d_state, init_state.size(), stream), ref_state) < 1e-6);
    }

    // 3. Non-mutating verify (W = 4, n_seqs = 3) + commit(L = {0, 2, 4}) + CUDA graph capture/replay.
    {
        constexpr int64_t n_seqs = 3, W = 4, C = 256, K = 4, D = 3, H = (K - 1) * D;
        constexpr int64_t slot_stride = H * C + 64;
        constexpr int64_t stash_stride = slot_stride;
        const std::vector<int32_t> slot_ids{2, 0, 3};
        const std::vector<int32_t> accepted_L{0, 2, 4};

        const auto x = random_floats(size_t(n_seqs * W * C), 601);
        const auto w_f32 = random_floats(size_t(C * K), 602);
        std::vector<uint16_t> w_fp16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i)
            w_fp16[i] = f32_to_fp16_bits(w_f32[i]);
        const auto init_state = random_floats(size_t(4 * slot_stride), 603);

        auto d_x = upload(x, stream);
        auto d_w = upload(w_fp16, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_L = upload(accepted_L, stream);
        auto d_state = upload(init_state, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        auto d_stash = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * W * stash_stride) * sizeof(float)));

        // Capture verify + commit in a CUDA graph? First verify alone to assert state is untouched.
        kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_state.data()), slot_stride, as<int32_t>(d_slots.data()),
                               as<float>(d_out.data()), nullptr, nullptr, as<float>(d_stash.data()), stash_stride, W,
                               -1, nullptr, 0, n_seqs, W, C, K, D, stream.get());

        // Committed state must be bit-identical to init_state before commit!
        CHECK(download<float>(d_state, init_state.size(), stream) == init_state);

        // Now capture commit in a CUDA graph and replay it.
        gpu::Graph::begin_capture(stream);
        kernels::select_commit_rows(as<float>(d_stash.data()), stash_stride, W, as<float>(d_state.data()), slot_stride,
                                   as<int32_t>(d_slots.data()), as<int32_t>(d_L.data()), n_seqs, W, H * C,
                                   stream.get());
        gpu::Graph graph = must(gpu::Graph::end_capture(stream));
        graph.launch(stream, 1);
        const auto got_state = download<float>(d_state, init_state.size(), stream);
        const auto got_out = download<float>(d_out, x.size(), stream);

        // Compare against step-by-step reference where seq s runs L[s] tokens for state (and W tokens for outputs).
        for (int64_t seq = 0; seq < n_seqs; ++seq) {
            const int64_t slot = slot_ids[size_t(seq)];
            const int64_t L = accepted_L[size_t(seq)];
            std::vector<float> seq_x(x.begin() + std::ptrdiff_t(seq * W * C),
                                     x.begin() + std::ptrdiff_t((seq + 1) * W * C));
            std::vector<float> ref_state = init_state;
            std::vector<float> ref_out;
            ple_conv_silu_ref(seq_x, w_fp16, ref_state, slot_stride, {int32_t(slot)}, ref_out, 1, W, C, K, D);

            std::vector<float> got_seq_out(got_out.begin() + std::ptrdiff_t(seq * W * C),
                                           got_out.begin() + std::ptrdiff_t((seq + 1) * W * C));
            CHECK(rel_rms(got_seq_out, ref_out) < 1e-6);

            // Recompute expected committed state after L tokens.
            std::vector<float> exp_state = init_state;
            if (L > 0) {
                std::vector<float> seq_xL(seq_x.begin(), seq_x.begin() + std::ptrdiff_t(L * C));
                std::vector<float> dummy_out;
                ple_conv_silu_ref(seq_xL, w_fp16, exp_state, slot_stride, {int32_t(slot)}, dummy_out, 1, L, C, K, D);
            }
            const std::vector<float> got_slot(got_state.begin() + std::ptrdiff_t(slot * slot_stride),
                                              got_state.begin() + std::ptrdiff_t(slot * slot_stride + H * C));
            const std::vector<float> exp_slot(exp_state.begin() + std::ptrdiff_t(slot * slot_stride),
                                              exp_state.begin() + std::ptrdiff_t(slot * slot_stride + H * C));
            CHECK(max_abs(got_slot, exp_slot) == 0.0);
        }

        // Also verify ple_gate + ple_conv_silu capture & replay in one CUDA graph.
        constexpr int64_t gD = 64, gHc = 4; // gHc * gD == C == 256
        auto d_key = upload(random_floats(size_t(n_seqs * C), 701), stream);
        auto d_qry = upload(random_floats(size_t(n_seqs * C), 702), stream);
        auto d_val = upload(random_floats(size_t(n_seqs * gD), 703), stream);
        auto d_gated = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * C) * sizeof(float)));
        auto d_out_g = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * C) * sizeof(float)));
        auto d_st_g = upload(init_state, stream);
        auto d_st_e = upload(init_state, stream);
        auto d_out_e = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * C) * sizeof(float)));

        // Eager baseline.
        kernels::ple_gate(as<float>(d_key.data()), as<float>(d_qry.data()), as<float>(d_val.data()),
                          as<float>(d_gated.data()), nullptr, n_seqs, gHc, gD, stream.get());
        kernels::ple_conv_silu(as<float>(d_gated.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_st_e.data()), slot_stride, as<int32_t>(d_slots.data()),
                               as<float>(d_out_e.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs, 1, C,
                               K, D, stream.get());

        // Captured graph replay.
        gpu::Graph::begin_capture(stream);
        kernels::ple_gate(as<float>(d_key.data()), as<float>(d_qry.data()), as<float>(d_val.data()),
                          as<float>(d_gated.data()), nullptr, n_seqs, gHc, gD, stream.get());
        kernels::ple_conv_silu(as<float>(d_gated.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_st_g.data()), slot_stride, as<int32_t>(d_slots.data()),
                               as<float>(d_out_g.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs, 1, C,
                               K, D, stream.get());
        gpu::Graph ple_graph = must(gpu::Graph::end_capture(stream));
        ple_graph.launch(stream, 1);
        CHECK(download<float>(d_out_g, size_t(n_seqs * C), stream) ==
              download<float>(d_out_e, size_t(n_seqs * C), stream));
        CHECK(download<float>(d_st_g, init_state.size(), stream) == download<float>(d_st_e, init_state.size(), stream));
    }
}

TEST_CASE("ple_conv_silu: BF16 weights (fp64 reference, fast and general kernels)") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // K=4, D=3 is the Qwen4 PLE shape (fast path); K=3, D=2 takes the general fallback.
    constexpr int64_t kernels[] = {4, 3};
    constexpr int64_t dilations[] = {3, 2};
    for (int64_t i = 0; i < 2; ++i) {
        const int64_t K = kernels[i];
        const int64_t D = dilations[i];
        constexpr int64_t n_seqs = 2;
        constexpr int64_t C = 256;
        const int64_t slot_stride = (K - 1) * D * C + 64; // padded stride
        const std::vector<int32_t> slot_ids{1, 3};

        const auto x = random_floats(size_t(n_seqs * 48 * C), 501 + uint64_t(i));
        const auto w_f32 = random_floats(size_t(C * K), 502 + uint64_t(i));
        const std::vector<uint16_t> w_bf16 = test::to_bf16(w_f32);
        std::vector<float> w_exact(w_bf16.size());
        for (size_t k = 0; k < w_exact.size(); ++k)
            w_exact[k] = test::from_bf16(w_bf16[k]);
        const auto init_state = random_floats(size_t(6 * slot_stride), 503);

        // T = 8 takes the short fast path, T = 48 the long one; the general kernel has no fast path.
        for (const int64_t T : {int64_t(8), int64_t(48)}) {
            INFO("K ", K, " D ", D, " T ", T);
            const std::vector<float> xs(x.begin(), x.begin() + std::ptrdiff_t(n_seqs * T * C));
            std::vector<float> ref_state = init_state;
            std::vector<float> ref_out;
            ple_conv_silu_ref_f32(xs, w_exact, ref_state, slot_stride, slot_ids, ref_out, n_seqs, T, C, K, D);

            auto d_x = upload(xs, stream);
            auto d_w = upload(w_bf16, stream);
            auto d_slots = upload(slot_ids, stream);
            auto d_state = upload(init_state, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, ref_out.size() * sizeof(float)));
            kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::BF16,
                                   as<float>(d_state.data()), slot_stride, as<int32_t>(d_slots.data()),
                                   as<float>(d_out.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs, T,
                                   C, K, D, stream.get());
            CHECK(rel_rms(download<float>(d_out, ref_out.size(), stream), ref_out) < 1e-6);
            CHECK(max_abs(download<float>(d_state, init_state.size(), stream), ref_state) < 1e-6);
        }
    }
}

TEST_CASE("ple_conv_silu snapshot at P is bit-identical to the history after a chunk ending at P") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_seqs = 2;
    constexpr int64_t C = 256;
    const std::vector<int32_t> slot_ids{1, 2};
    auto d_slots = upload(slot_ids, stream);

    struct Shape {
        int64_t T, K, D;
    };
    // Kernel 4 / dilation 3 (hist 9): T > 32 runs the long kernels, T <= 32 the short one; kernel 3 / dilation 2 runs
    // the general kernel.
    for (const Shape sh : {Shape{80, 4, 3}, Shape{24, 4, 3}, Shape{40, 3, 2}}) {
        const int64_t hist = (sh.K - 1) * sh.D;
        const int64_t slot_stride = hist * C + 64;
        const auto x = random_floats(size_t(n_seqs * sh.T * C), 501 + uint64_t(sh.T));
        const auto w_f32 = random_floats(size_t(C * sh.K), 502);
        std::vector<uint16_t> w(w_f32.size());
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = f32_to_fp16_bits(w_f32[i]);
        const auto init_state = random_floats(size_t(3 * slot_stride), 503);
        auto d_x = upload(x, stream);
        auto d_w = upload(w, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));

        // The chunk without a snapshot: its outputs and final history must not change when one is taken.
        auto d_state_plain = upload(init_state, stream);
        kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                               as<float>(d_state_plain.data()), slot_stride, as<int32_t>(d_slots.data()),
                               as<float>(d_out.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs, sh.T,
                               C, sh.K, sh.D, stream.get());
        const auto out_plain = download<float>(d_out, x.size(), stream);
        const auto state_plain = download<float>(d_state_plain, init_state.size(), stream);

        // At the chunk end, deep inside it, and closer to the chunk start than the history (old history mixed in).
        for (const int64_t P : {sh.T, sh.T / 2 + 1, int64_t(1), hist - 2}) {
            CAPTURE(sh.T);
            CAPTURE(sh.K);
            CAPTURE(P);
            const int64_t snap_stride = hist * C + 128;
            auto d_snap = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * snap_stride) * sizeof(float)));
            auto d_state = upload(init_state, stream);
            kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                                   as<float>(d_state.data()), slot_stride, as<int32_t>(d_slots.data()),
                                   as<float>(d_out.data()), nullptr, nullptr, nullptr, 0, 0, P,
                                   as<float>(d_snap.data()), snap_stride, n_seqs, sh.T, C, sh.K, sh.D, stream.get());
            CHECK(download<float>(d_out, x.size(), stream) == out_plain);
            CHECK(download<float>(d_state, init_state.size(), stream) == state_plain);
            const auto snap = download<float>(d_snap, size_t(n_seqs * snap_stride), stream);

            // The reference: a chunk of the first P tokens, then the slot's history.
            std::vector<float> x_p(size_t(n_seqs * P * C));
            for (int64_t s = 0; s < n_seqs; ++s)
                std::memcpy(x_p.data() + s * P * C, x.data() + s * sh.T * C, size_t(P * C) * sizeof(float));
            auto d_xp = upload(x_p, stream);
            auto d_op = must(gpu::DeviceBuffer::create(0, x_p.size() * sizeof(float)));
            auto d_ref = upload(init_state, stream);
            kernels::ple_conv_silu(as<float>(d_xp.data()), as<uint16_t>(d_w.data()), QuantType::F16,
                                   as<float>(d_ref.data()), slot_stride, as<int32_t>(d_slots.data()),
                                   as<float>(d_op.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, n_seqs, P,
                                   C, sh.K, sh.D, stream.get());
            const auto ref = download<float>(d_ref, init_state.size(), stream);
            for (int64_t s = 0; s < n_seqs; ++s) {
                const auto* got = snap.data() + s * snap_stride;
                const auto* want = ref.data() + slot_ids[size_t(s)] * slot_stride;
                CHECK(std::equal(got, got + hist * C, want));
            }
        }
    }
}
