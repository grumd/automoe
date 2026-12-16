// DFlash2 draft kernel tests against CPU fp64 references: tap mean, dynamic grouped conv, ring attention (with the
// ring/GQA masking edge cases), the ring append, selector top-k (ties, k > n_vocab, softcap) and the selector score
// (anchor predecessor, softcap, BF16 tables).

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dflash.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/rope.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <bit>
#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <limits>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

struct ErrorMetrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    size_t exact_mismatches = 0;
};

ErrorMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0)
            ++exact;
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs, exact};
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

// fp32 -> bf16 round to nearest even, the rule of __float2bfloat16_rn for finite values.
uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_value(float f) {
    const uint32_t u = uint32_t(bf16_bits(f)) << 16;
    float r;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

// fp32 -> f16 round to nearest even: the draft KV cache and the attention's block values are F16.
uint16_t f16_bits(float f) {
    return std::bit_cast<uint16_t>(__float2half_rn(f));
}

float f16_value(float f) {
    return __half2float(__float2half_rn(f));
}

std::vector<float> tap_mean_ref(const std::vector<float>& x, int64_t n_tokens, int64_t n_keep, int64_t n_streams,
                                int64_t n_embd) {
    std::vector<float> out(size_t(n_keep * n_embd));
    for (int64_t r = 0; r < n_keep; ++r) {
        const int64_t t = n_tokens - n_keep + r;
        for (int64_t c = 0; c < n_embd; ++c) {
            double acc = 0.0;
            for (int64_t s = 0; s < n_streams; ++s)
                acc += double(x[size_t((t * n_streams + s) * n_embd + c)]);
            out[size_t(r * n_embd + c)] = float(acc / double(n_streams));
        }
    }
    return out;
}

std::vector<float> conv_ref(const std::vector<float>& hidden, const std::vector<float>& coeffs,
                            const std::vector<float>& base, int64_t n_tokens, int64_t tokens_per_block,
                            int64_t n_embd, int64_t kernel, int64_t group, int side) {
    const int64_t n_groups = n_embd / group;
    const int64_t n_taps = std::min(kernel, tokens_per_block);
    std::vector<float> out(size_t(n_tokens * n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t i = t % tokens_per_block;
        const int64_t block_beg = t - i;
        for (int64_t c = 0; c < n_embd; ++c) {
            const int64_t g = c / group;
            double acc = 0.0;
            for (int64_t tap = 0; tap < n_taps; ++tap) {
                if (i < tap)
                    continue;
                const double co = double(coeffs[size_t(t * 2 * kernel * n_groups + g + n_groups * tap +
                                                       n_groups * kernel * side)]);
                const double b = double(base[size_t(c + n_embd * tap + n_embd * kernel * side)]);
                acc += (co + b) * double(hidden[size_t((block_beg + i - tap) * n_embd + c)]);
            }
            out[size_t(t * n_embd + c)] = float(acc);
        }
    }
    return out;
}

// The selector score, fp64, with both tables already in fp32.
std::vector<float> selector_ref(const std::vector<float>& pred_table, const std::vector<float>& succ_table,
                                const std::vector<int32_t>& pred_ids, const std::vector<int32_t>& succ_ids,
                                int64_t n_positions, int64_t n_pred, int64_t n_succ, int64_t rank,
                                const std::vector<float>& gate, const std::vector<float>& unary, float softcap) {
    std::vector<float> out(size_t(n_positions * n_pred * n_succ));
    for (int64_t q = 0; q < n_positions; ++q) {
        for (int64_t p = 0; p < n_pred; ++p) {
            const int32_t pi = pred_ids[size_t(q * n_pred + p)];
            for (int64_t s = 0; s < n_succ; ++s) {
                const int32_t si = succ_ids[size_t(q * n_succ + s)];
                double acc = 0.0;
                for (int64_t j = 0; j < rank; ++j) {
                    const double cond = double(gate[size_t(q * rank + j)]) * double(pred_table[size_t(pi * rank + j)]);
                    acc += double(succ_table[size_t(si * rank + j)]) * cond;
                }
                acc += double(unary[size_t(q * n_succ + s)]);
                if (softcap > 0.0f)
                    acc = double(softcap) * std::tanh(acc / double(softcap));
                out[size_t((q * n_pred + p) * n_succ + s)] = float(acc);
            }
        }
    }
    return out;
}

// One attention case: n_seqs blocks of tokens_per_seq tokens, each sequence's ring holding the written positions
// [valid_from, n_committed).
struct AttnCase {
    const char* name;
    int64_t n_seqs;
    int64_t tokens_per_seq;
    int64_t ring_tokens;
    int64_t window;
    int64_t valid_from[8];
    int64_t n_committed[8];
    bool poison_ring; // leave unwritten slots NaN to prove they are not read
};

constexpr int64_t kHeadDim = 128;
constexpr int64_t kHead = 16;
constexpr int64_t kHeadKv = 2;
constexpr int64_t kKvWidth = kHeadKv * kHeadDim;
constexpr float kEps = 1e-6f;
constexpr float kRopeBase = 1e7f;

} // namespace

TEST_CASE("dflash kernels handle zero tokens cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::dflash_tap_mean(nullptr, nullptr, 0, 8, 4, 128, stream.get());
    kernels::dflash_tap_mean(nullptr, nullptr, 4, 0, 4, 128, stream.get());
    kernels::dflash_conv(nullptr, nullptr, nullptr, nullptr, 0, 8, 128, 2, 16, 0, stream.get());
    kernels::dflash_attn(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                         nullptr, 0, 8, 2048, kHead, kHeadKv, kHeadDim, 2048, kEps, kRopeBase, 0.0f, {}, stream.get());
    kernels::dflash_ring_write(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, kKvWidth, 16, stream.get());
    kernels::dflash_top_k(nullptr, nullptr, nullptr, 0, 100, 16, 1.0f, 0.0f, stream.get());
    kernels::dflash_selector_score(QuantType::Q8_0, nullptr, 0, nullptr, 0, nullptr, nullptr, 0, 16, 16, 256, nullptr,
                                   nullptr, nullptr, {}, stream.get());
    stream.sync();
}

TEST_CASE("dflash_tap_mean averages the streams in ascending order and keeps the tail rows") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        int64_t n_tokens;
        int64_t n_keep;
        int64_t n_streams;
        int64_t n_embd;
    };
    const Shape shapes[] = {{7, 7, 4, 2048}, {19, 5, 4, 128}, {1, 1, 4, 2048}, {33, 8, 1, 37}};
    ErrorMetrics worst{};
    for (const Shape& s : shapes) {
        CAPTURE(s.n_tokens);
        CAPTURE(s.n_keep);
        auto x = random_floats(size_t(s.n_tokens * s.n_streams * s.n_embd), uint64_t(s.n_tokens * 31 + s.n_keep));
        auto d_x = upload(x, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(s.n_keep * s.n_embd) * sizeof(float)));
        kernels::dflash_tap_mean(as<float>(d_x.data()), as<float>(d_out.data()), s.n_tokens, s.n_keep, s.n_streams,
                                 s.n_embd, stream.get());
        const auto got = download<float>(d_out, size_t(s.n_keep * s.n_embd), stream);
        const auto ref = tap_mean_ref(x, s.n_tokens, s.n_keep, s.n_streams, s.n_embd);
        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        CHECK(m.rel_rms < 1e-6);
    }
    std::printf("[dflash] tap_mean worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);

    // An interleaved output stride writes one tap into a [rows][n_taps][n_embd] scratch and leaves the gaps.
    {
        const Shape s{9, 9, 4, 32};
        const int64_t n_taps = 3;
        const int64_t stride = n_taps * s.n_embd;
        auto x = random_floats(size_t(s.n_tokens * s.n_streams * s.n_embd), 4242);
        auto d_x = upload(x, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(s.n_keep * stride) * sizeof(float)));
        gpu::memset_async(d_out.data(), 0, size_t(s.n_keep * stride) * sizeof(float), stream);
        kernels::dflash_tap_mean(as<float>(d_x.data()), as<float>(d_out.data()) + 2 * s.n_embd, s.n_tokens, s.n_keep,
                                 s.n_streams, s.n_embd, stream.get(), stride);
        const auto got = download<float>(d_out, size_t(s.n_keep * stride), stream);
        const auto ref = tap_mean_ref(x, s.n_tokens, s.n_keep, s.n_streams, s.n_embd);
        for (int64_t r = 0; r < s.n_keep; ++r) {
            for (int64_t c = 0; c < s.n_embd; ++c) {
                CHECK(std::abs(got[size_t(r * stride + 2 * s.n_embd + c)] - ref[size_t(r * s.n_embd + c)]) <= 1e-6f);
                CHECK(got[size_t(r * stride + c)] == 0.0f);
                CHECK(got[size_t(r * stride + s.n_embd + c)] == 0.0f);
            }
        }
    }
}

TEST_CASE("dflash_conv matches the build_dflash2_conv formula for both sides") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        int64_t n_embd;
        int64_t group;
        int64_t kernel;
        int64_t tokens_per_block;
        int64_t n_blocks;
    };
    const Shape shapes[] = {
        {2048, 16, 2, 8, 3}, // the draft block: 8 rows per sequence
        {2048, 16, 2, 8, 8}, // 8 sequences at once
        {64, 8, 3, 4, 2},    // kernel 3
        {128, 16, 2, 1, 5},  // one token per block: only tap 0
        {256, 4, 2, 8, 1},   // group 4
    };
    ErrorMetrics worst{};
    for (const Shape& s : shapes) {
        const int64_t n_tokens = s.tokens_per_block * s.n_blocks;
        const int64_t n_groups = s.n_embd / s.group;
        auto hidden = random_floats(size_t(n_tokens * s.n_embd), uint64_t(n_tokens * 7 + s.n_embd));
        auto coeffs = random_floats(size_t(n_tokens * 2 * s.kernel * n_groups), uint64_t(s.kernel * 13 + n_groups));
        auto base = random_floats(size_t(s.n_embd * s.kernel * 2), uint64_t(s.n_embd + s.kernel));
        auto d_hidden = upload(hidden, stream);
        auto d_coeffs = upload(coeffs, stream);
        auto d_base = upload(base, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * s.n_embd) * sizeof(float)));

        for (int side = 0; side < 2; ++side) {
            CAPTURE(s.n_embd);
            CAPTURE(s.kernel);
            CAPTURE(side);
            kernels::dflash_conv(as<float>(d_hidden.data()), as<float>(d_coeffs.data()), as<float>(d_base.data()),
                                 as<float>(d_out.data()), n_tokens, s.tokens_per_block, s.n_embd, s.kernel, s.group,
                                 side, stream.get());
            const auto got = download<float>(d_out, size_t(n_tokens * s.n_embd), stream);
            const auto ref = conv_ref(hidden, coeffs, base, n_tokens, s.tokens_per_block, s.n_embd, s.kernel, s.group,
                                      side);
            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            CHECK(m.rel_rms < 1e-5);
        }
    }
    std::printf("[dflash] conv worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}

TEST_CASE("dflash_attn matches a CPU fp64 causal GQA over the ring plus the block") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const AttnCase cases[] = {
        {"cold_valid_from_0", 1, 8, 2048, 2048, {0}, {0}, false},
        {"ring_prefix", 1, 8, 2048, 2048, {0}, {37}, false},
        {"valid_from_cold", 1, 8, 2048, 2048, {100}, {1100}, true},
        {"ring_wraps_window", 1, 8, 2048, 2048, {0}, {2100}, false},
        {"window_64", 1, 8, 2048, 64, {0}, {500}, true},
        {"window_1", 1, 8, 2048, 1, {0}, {3}, false},
        {"one_token", 1, 1, 2048, 2048, {0}, {10}, false},
        {"three_seqs", 3, 8, 2048, 2048, {0, 100, 0}, {5, 300, 0}, true},
        {"eight_seqs", 8, 8, 2048, 2048, {0, 0, 0, 0, 50, 50, 3000, 4000},
         {1, 7, 64, 2049, 60, 2099, 3020, 4007}, true},
    };
    ErrorMetrics worst{};
    for (const AttnCase& c : cases) {
        CAPTURE(c.name);
        const int64_t n_tokens = c.n_seqs * c.tokens_per_seq;
        auto q = random_floats(size_t(n_tokens * kHead * kHeadDim), uint64_t(n_tokens * 11 + 1));
        auto k = random_floats(size_t(n_tokens * kKvWidth), uint64_t(n_tokens * 11 + 2));
        auto v = random_floats(size_t(n_tokens * kKvWidth), uint64_t(n_tokens * 11 + 3));
        auto q_norm = random_floats(size_t(kHeadDim), 41);
        auto k_norm = random_floats(size_t(kHeadDim), 43);
        std::vector<int32_t> positions(size_t(n_tokens), 0);
        for (int64_t s = 0; s < c.n_seqs; ++s)
            for (int64_t i = 0; i < c.tokens_per_seq; ++i)
                positions[size_t(s * c.tokens_per_seq + i)] = int32_t(c.n_committed[s] + i);

        // Ring rows: one row per written position, appended through the kernel under test.
        std::vector<int32_t> ring_pos;
        std::vector<int32_t> ring_seq;
        for (int64_t s = 0; s < c.n_seqs; ++s)
            for (int64_t p = c.valid_from[s]; p < c.n_committed[s]; ++p) {
                ring_pos.push_back(int32_t(p));
                ring_seq.push_back(int32_t(s));
            }
        const size_t n_ring = ring_pos.size();
        auto ring_kv = random_floats(2 * n_ring * size_t(kKvWidth), uint64_t(n_tokens * 17 + 5));
        std::vector<float> ring_k(ring_kv.begin(), ring_kv.begin() + std::ptrdiff_t(n_ring * kKvWidth));
        std::vector<float> ring_v(ring_kv.begin() + std::ptrdiff_t(n_ring * kKvWidth), ring_kv.end());

        const int64_t ring_seq_stride = c.ring_tokens * kKvWidth;
        auto d_ring_k = must(gpu::DeviceBuffer::create(0, size_t(c.n_seqs * ring_seq_stride) * sizeof(uint16_t)));
        auto d_ring_v = must(gpu::DeviceBuffer::create(0, size_t(c.n_seqs * ring_seq_stride) * sizeof(uint16_t)));
        if (c.poison_ring) {
            // NaN in every slot: a read outside [valid_from, n_committed) must show up in the output.
            std::vector<uint16_t> poison(size_t(c.n_seqs * ring_seq_stride), 0x7e00); // F16 NaN
            gpu::copy_async(d_ring_k.data(), poison.data(), poison.size() * sizeof(uint16_t), stream);
            gpu::copy_async(d_ring_v.data(), poison.data(), poison.size() * sizeof(uint16_t), stream);
        }
        auto d_pos = upload(positions, stream);
        auto d_ring_pos = upload(ring_pos, stream);
        auto d_ring_seq = upload(ring_seq, stream);
        auto d_ring_k_src = upload(ring_k, stream);
        auto d_ring_v_src = upload(ring_v, stream);
        kernels::dflash_ring_write(as<float>(d_ring_k_src.data()), as<float>(d_ring_v_src.data()),
                                   as<uint16_t>(d_ring_k.data()), as<uint16_t>(d_ring_v.data()), ring_seq_stride,
                                   as<int32_t>(d_ring_pos.data()), as<int32_t>(d_ring_seq.data()), int64_t(n_ring),
                                   kKvWidth, c.ring_tokens, stream.get());


        std::vector<int32_t> valid_from(size_t(c.n_seqs)), n_committed(size_t(c.n_seqs));
        for (int64_t s = 0; s < c.n_seqs; ++s) {
            valid_from[size_t(s)] = int32_t(c.valid_from[s]);
            n_committed[size_t(s)] = int32_t(c.n_committed[s]);
        }
        auto d_vf = upload(valid_from, stream);
        auto d_nc = upload(n_committed, stream);

        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_qn = upload(q_norm, stream);
        auto d_kn = upload(k_norm, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * kHead * kHeadDim) * sizeof(float)));
        const size_t ws_bytes =
            kernels::dflash_attn_workspace_bytes(n_tokens, kHead, kHeadKv, kHeadDim);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        kernels::dflash_attn(as<float>(d_q.data()), as<float>(d_k.data()), as<float>(d_v.data()),
                             as<float>(d_qn.data()), as<float>(d_kn.data()), as<uint16_t>(d_ring_k.data()),
                             as<uint16_t>(d_ring_v.data()), ring_seq_stride, as<int32_t>(d_pos.data()),
                             as<int32_t>(d_vf.data()), as<int32_t>(d_nc.data()), as<float>(d_out.data()), n_tokens,
                             c.tokens_per_seq, c.ring_tokens, kHead, kHeadKv, kHeadDim, c.window, kEps, kRopeBase,
                             0.0f, {d_ws.data(), d_ws.bytes()}, stream.get());
        const auto got = download<float>(d_out, size_t(n_tokens * kHead * kHeadDim), stream);
        for (float x : got)
            REQUIRE(std::isfinite(x));

        // Reference transforms: the same norm + rope calls dflash_attn makes, so the reference sees the exact Q'/K'
        // the kernel uses (the ropes and norms themselves are covered by the oracle tests).
        auto d_qk = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 1)));
        auto* qp = as<float>(d_qk.data());
        float* kp = qp + n_tokens * kHead * kHeadDim;
        kernels::rms_norm(as<float>(d_q.data()), as<float>(d_qn.data()), qp, n_tokens * kHead, kHeadDim, 1, kEps,
                          stream.get());
        kernels::rms_norm(as<float>(d_k.data()), as<float>(d_kn.data()), kp, n_tokens * kHeadKv, kHeadDim, 1, kEps,
                          stream.get());
        kernels::rope_neox(qp, as<int32_t>(d_pos.data()), qp, n_tokens, kHead, kHeadDim, kHeadDim, kRopeBase,
                           stream.get());
        kernels::rope_neox(kp, as<int32_t>(d_pos.data()), kp, n_tokens, kHeadKv, kHeadDim, kHeadDim, kRopeBase,
                           stream.get());
        const auto qk_host = download<float>(d_qk, size_t(n_tokens * (kHead + kHeadKv) * kHeadDim), stream);
        const float* qp_ptr = qk_host.data();
        const float* kp_ptr = qp_ptr + n_tokens * kHead * kHeadDim;

        // Position -> F16 ring row (the kernel reads the ring as F16).
        // [seq][slot] -> the row last written to that ring slot (slot = pos % ring_tokens).
        std::vector<int32_t> slot_row(size_t(c.n_seqs * c.ring_tokens), -1);
        for (size_t r = 0; r < n_ring; ++r) {
            const int64_t s = ring_seq[r];
            slot_row[size_t(s * c.ring_tokens + ring_pos[r] % c.ring_tokens)] = int32_t(r);
        }
        std::vector<float> ref(size_t(n_tokens * kHead * kHeadDim));
        const double scale = 1.0 / std::sqrt(double(kHeadDim));
        const int64_t gqa = kHead / kHeadKv;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int64_t s = t / c.tokens_per_seq;
            const int64_t p = positions[size_t(t)];
            const int64_t lo = std::max<int64_t>(c.valid_from[s], p - c.window + 1);
            const int64_t hi = std::min<int64_t>(c.n_committed[s], p + 1);
            for (int64_t h = 0; h < kHead; ++h) {
                const int64_t kvh = h / gqa;
                std::vector<double> acc(size_t(kHeadDim), 0.0);
                double m = -std::numeric_limits<double>::infinity();
                double l = 0.0;
                auto attend = [&](const double* krow, const double* vrow) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < kHeadDim; ++d)
                        dot += double(f16_value(qp_ptr[(t * kHead + h) * kHeadDim + d])) * krow[d];
                    const double sc = dot * scale;
                    const double m2 = std::max(m, sc);
                    const double c0 = std::exp(m - m2);
                    const double w = std::exp(sc - m2);
                    l = l * c0 + w;
                    for (int64_t d = 0; d < kHeadDim; ++d)
                        acc[size_t(d)] = acc[size_t(d)] * c0 + w * vrow[d];
                    m = m2;
                };
                for (int64_t pos = lo; pos < hi; ++pos) {
                    const int32_t row = slot_row[size_t(s * c.ring_tokens + pos % c.ring_tokens)];
                    REQUIRE(row >= 0);
                    std::vector<double> kr(size_t(kHeadDim), 0.0), vr(size_t(kHeadDim), 0.0);
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        kr[size_t(d)] = double(f16_value(ring_k[size_t(row) * kKvWidth + kvh * kHeadDim + d]));
                        vr[size_t(d)] = double(f16_value(ring_v[size_t(row) * kKvWidth + kvh * kHeadDim + d]));
                    }
                    attend(kr.data(), vr.data());
                }
                for (int64_t j = 0; j < c.tokens_per_seq; ++j) {
                    const int64_t tj = s * c.tokens_per_seq + j;
                    const int64_t pj = positions[size_t(tj)];
                    if (pj > p || pj <= p - c.window)
                        continue;
                    std::vector<double> kr(size_t(kHeadDim), 0.0), vr(size_t(kHeadDim), 0.0);
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        kr[size_t(d)] = double(f16_value(kp_ptr[(tj * kHeadKv + kvh) * kHeadDim + d]));
                        vr[size_t(d)] = double(f16_value(v[size_t(tj * kKvWidth + kvh * kHeadDim + d)]));
                    }
                    attend(kr.data(), vr.data());
                }
                for (int64_t d = 0; d < kHeadDim; ++d)
                    ref[size_t((t * kHead + h) * kHeadDim + d)] = float(acc[size_t(d)] / l);
            }
        }
        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        CHECK(m.rel_rms < 1e-5);
    }
    std::printf("[dflash] attn worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}

TEST_CASE("dflash_ring_write rounds to f16 and wraps by absolute position") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t kRing = 16;
    constexpr int64_t kWidth = 4;
    constexpr int64_t kSeqs = 2;
    constexpr int64_t kTokens = 3;
    const std::vector<int32_t> positions = {20, 21, 5};
    const std::vector<int32_t> seq_ids = {0, 1, 0};
    auto k = random_floats(size_t(kTokens * kWidth), 7);
    auto v = random_floats(size_t(kTokens * kWidth), 9);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    std::vector<uint16_t> sentinel(size_t(kSeqs * kRing * kWidth), 0xbeef);
    auto d_rk = upload(sentinel, stream);
    auto d_rv = upload(sentinel, stream);
    auto d_pos = upload(positions, stream);
    auto d_seq = upload(seq_ids, stream);
    kernels::dflash_ring_write(as<float>(d_k.data()), as<float>(d_v.data()), as<uint16_t>(d_rk.data()),
                               as<uint16_t>(d_rv.data()), kRing * kWidth, as<int32_t>(d_pos.data()),
                               as<int32_t>(d_seq.data()), kTokens, kWidth, kRing, stream.get());
    const auto got = download<uint16_t>(d_rk, size_t(kSeqs * kRing * kWidth), stream);
    const auto got_v = download<uint16_t>(d_rv, size_t(kSeqs * kRing * kWidth), stream);

    std::vector<uint16_t> want_k(size_t(kSeqs * kRing * kWidth), 0xbeef);
    std::vector<uint16_t> want_v(size_t(kSeqs * kRing * kWidth), 0xbeef);
    for (int64_t t = 0; t < kTokens; ++t)
        for (int64_t c = 0; c < kWidth; ++c) {
            const int64_t slot = seq_ids[size_t(t)] * kRing * kWidth + (positions[size_t(t)] % kRing) * kWidth + c;
            want_k[size_t(slot)] = f16_bits(k[size_t(t * kWidth + c)]);
            want_v[size_t(slot)] = f16_bits(v[size_t(t * kWidth + c)]);
        }
    CHECK(got == want_k);
    CHECK(got_v == want_v);
}

namespace {

struct TopKCase {
    const char* name;
    int64_t n_rows;
    int64_t n_vocab;
    int k;
    float scale;
    float softcap;
    int kind; // 0 random, 1 all tied, 2 boundary ties
};

} // namespace

TEST_CASE("dflash_top_k selects ties to the lower id and writes ids ascending") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const TopKCase cases[] = {
        {"random_k16", 3, 1000, 16, 1.0f, 0.0f, 0},
        {"random_k32_max", 2, 4113, 32, 1.0f, 0.0f, 0},
        {"all_tied", 1, 40, 16, 1.0f, 0.0f, 1},
        {"boundary_ties", 1, 64, 16, 1.0f, 0.0f, 2},
        {"k_gt_vocab", 1, 10, 16, 1.0f, 0.0f, 0},
        {"k1", 2, 777, 1, 1.0f, 0.0f, 0},
        {"vocab1", 1, 1, 16, 1.0f, 0.0f, 0},
        {"scale_softcap", 2, 1000, 16, 2.0f, 30.0f, 0},
    };
    for (const TopKCase& c : cases) {
        CAPTURE(c.name);
        auto logits = random_floats(size_t(c.n_rows * c.n_vocab), uint64_t(c.n_vocab * 3 + c.k));
        if (c.kind == 1) {
            std::fill(logits.begin(), logits.end(), 1.5f);
        } else if (c.kind == 2) {
            std::fill(logits.begin(), logits.end(), -1.0f);
            for (int id : {40, 41, 3})
                logits[size_t(id)] = 7.0f;
            for (int id = 10; id < 18; ++id)
                logits[size_t(id)] = 5.0f;
            for (int id = 20; id < 28; ++id)
                logits[size_t(id)] = 5.0f;
        }
        auto d_logits = upload(logits, stream);
        std::vector<int32_t> ids(size_t(c.n_rows * c.k));
        std::vector<float> values(size_t(c.n_rows * c.k));
        auto d_ids = upload(ids, stream);
        auto d_values = upload(values, stream);
        kernels::dflash_top_k(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_values.data()),
                              c.n_rows, c.n_vocab, c.k, c.scale, c.softcap, stream.get());
        ids = download<int32_t>(d_ids, ids.size(), stream);
        values = download<float>(d_values, values.size(), stream);

        for (int64_t r = 0; r < c.n_rows; ++r) {
            std::vector<int32_t> order(size_t(c.n_vocab));
            for (int64_t i = 0; i < c.n_vocab; ++i)
                order[size_t(i)] = int32_t(i);
            const float* row = logits.data() + r * c.n_vocab;
            std::stable_sort(order.begin(), order.end(), [row](int32_t a, int32_t b) {
                if (row[a] != row[b])
                    return row[a] > row[b];
                return a < b;
            });
            const int n_valid = int(std::min<int64_t>(c.n_vocab, c.k));
            std::vector<int32_t> want(size_t(c.k), -1);
            for (int j = 0; j < n_valid; ++j)
                want[size_t(j)] = order[size_t(j)];
            std::sort(want.begin(), want.begin() + n_valid);
            for (int j = 0; j < c.k; ++j) {
                CAPTURE(r);
                CAPTURE(j);
                CHECK(ids[size_t(r * c.k + j)] == want[size_t(j)]);
                if (want[size_t(j)] < 0) {
                    CHECK(values[size_t(r * c.k + j)] == -std::numeric_limits<float>::infinity());
                } else {
                    float w = logits[size_t(r * c.n_vocab + want[size_t(j)])] * c.scale;
                    if (c.softcap > 0.0f)
                        w = c.softcap * std::tanh(w / c.softcap);
                    CHECK(values[size_t(r * c.k + j)] == doctest::Approx(w).epsilon(1e-5));
                }
            }
        }
    }
}

TEST_CASE("dflash_selector_score matches the score_run formula with bf16 tables") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Case {
        const char* name;
        int64_t n_positions;
        int64_t n_pred;
        int64_t n_succ;
        float softcap;
    };
    const Case cases[] = {
        {"anchor_pred1", 3, 1, 16, 0.0f},
        {"full_16x16", 3, 16, 16, 0.0f},
        {"softcap_post", 2, 16, 16, 20.0f},
        {"one_successor", 2, 8, 1, 0.0f},
    };
    ErrorMetrics worst{};
    for (const Case& c : cases) {
        CAPTURE(c.name);
        const int64_t n_vocab = 1000;
        const int64_t rank = 256;
        // BF16 tables, the gather path without needing a quantizer: rows are rank bf16 values.
        auto pred_f = random_floats(size_t(n_vocab * rank), uint64_t(c.n_positions * 5 + 1));
        auto succ_f = random_floats(size_t(n_vocab * rank), uint64_t(c.n_positions * 5 + 2));
        std::vector<uint16_t> pred_b(size_t(n_vocab * rank)), succ_b(size_t(n_vocab * rank));
        for (size_t i = 0; i < pred_b.size(); ++i) {
            pred_b[i] = bf16_bits(pred_f[i]);
            succ_b[i] = bf16_bits(succ_f[i]);
        }
        for (size_t i = 0; i < pred_f.size(); ++i) {
            pred_f[i] = bf16_value(pred_f[i]);
            succ_f[i] = bf16_value(succ_f[i]);
        }
        std::vector<int32_t> pred_ids(size_t(c.n_positions * c.n_pred));
        std::vector<int32_t> succ_ids(size_t(c.n_positions * c.n_succ));
        for (size_t i = 0; i < pred_ids.size(); ++i)
            pred_ids[i] = int32_t((i * 37 + 11) % size_t(n_vocab));
        for (size_t i = 0; i < succ_ids.size(); ++i)
            succ_ids[i] = int32_t((i * 53 + 7) % size_t(n_vocab));
        if (c.n_pred == 1) {
            // The first position's predecessor is the anchor: all rows repeat the anchor id.
            for (int64_t q = 0; q < c.n_positions; ++q)
                pred_ids[size_t(q)] = 918;
        }
        auto gate = random_floats(size_t(c.n_positions * rank), uint64_t(c.n_positions * 9 + 3));
        auto unary = random_floats(size_t(c.n_positions * c.n_succ), uint64_t(c.n_positions * 9 + 4));

        auto d_pred = upload(pred_b, stream);
        auto d_succ = upload(succ_b, stream);
        auto d_pids = upload(pred_ids, stream);
        auto d_sids = upload(succ_ids, stream);
        auto d_gate = upload(gate, stream);
        auto d_unary = upload(unary, stream);
        const size_t ws_bytes = kernels::dflash_selector_workspace_bytes(c.n_positions, c.n_pred, c.n_succ, rank);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        auto d_score = must(gpu::DeviceBuffer::create(
            0, size_t(c.n_positions * c.n_pred * c.n_succ) * sizeof(float)));
        kernels::dflash_selector_score(QuantType::BF16, d_pred.data(), uint64_t(rank * sizeof(uint16_t)),
                                       d_succ.data(), uint64_t(rank * sizeof(uint16_t)), as<int32_t>(d_pids.data()),
                                       as<int32_t>(d_sids.data()), c.n_positions, c.n_pred, c.n_succ, rank,
                                       as<float>(d_gate.data()), as<float>(d_unary.data()), as<float>(d_score.data()),
                                       {d_ws.data(), d_ws.bytes()}, stream.get(), c.softcap);
        const auto got = download<float>(d_score, size_t(c.n_positions * c.n_pred * c.n_succ), stream);
        const auto ref = selector_ref(pred_f, succ_f, pred_ids, succ_ids, c.n_positions, c.n_pred, c.n_succ, rank, gate,
                                      unary, c.softcap);
        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        CHECK(m.rel_rms < 1e-5);
    }
    std::printf("[dflash] selector_score worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}