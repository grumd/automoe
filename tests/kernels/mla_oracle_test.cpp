// MLA core ops against upstream ggml (llama.cpp 055a5ff6) on its CUDA backend:
// - mla_rope_interleaved_mrope vs hy_v4_flash_rope_to_neox + ggml_rope_multi(GGML_ROPE_TYPE_IMROPE) for q_pe, k_pe
//   and the trailing 64-dim indexer slice at sections {12, 10, 10, 0}
// - mla_absorb_q / mla_expand_v vs ggml batched mul_mat of the per-head banks (F32 and Q8_0), gated and ungated.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/mla.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <ggml.h>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr int64_t kRopeTokens[] = {1, 7, 512, 4096};
constexpr float kRopeBase = 10000.0f;
constexpr int64_t kMlaTokens[] = {1, 3, 7};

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

void track(ErrorMetrics& worst, const ErrorMetrics& m) {
    worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
    worst.max_abs = std::max(worst.max_abs, m.max_abs);
    worst.exact_mismatches += m.exact_mismatches;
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

// ggml equivalent of hy_v4_flash_rope_to_neox: reshape to [2, n/2, H, T], transpose the two pair-group axes, cont.
ggml_tensor* rope_to_neox(ggml_context* ctx, ggml_tensor* x) {
    const int64_t n_rot = x->ne[0];
    ggml_tensor* r = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot / 2, x->ne[1], x->ne[2]);
    r = ggml_cont(ctx, ggml_permute(ctx, r, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, r, n_rot, x->ne[1], x->ne[2]);
}

ggml_tensor* build_rope_graph(ggml_context* ctx, ggml_tensor* x, ggml_tensor* pos, int64_t rope_dims,
                              int64_t rope_offset) {
    int sections[GGML_MROPE_SECTIONS] = {12, 10, 10, 0};
    const int64_t head_dim = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t T = x->ne[2];
    auto rope = [&](ggml_tensor* a) {
        return ggml_rope_multi(ctx, rope_to_neox(ctx, a), pos, nullptr, int(rope_dims), sections, GGML_ROPE_TYPE_IMROPE,
                               0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    if (rope_offset == 0 && rope_dims == head_dim)
        return ggml_cont(ctx, rope(x));
    ggml_tensor* result = nullptr;
    if (rope_offset > 0) {
        ggml_tensor* front = ggml_view_3d(ctx, x, rope_offset, H, T, x->nb[1], x->nb[2], 0);
        result = ggml_cont(ctx, front);
    }
    const size_t off_bytes = size_t(rope_offset) * ggml_element_size(x);
    ggml_tensor* back = ggml_view_3d(ctx, x, rope_dims, H, T, x->nb[1], x->nb[2], off_bytes);
    ggml_tensor* rotated = ggml_cont(ctx, rope(back));
    result = result != nullptr ? ggml_concat(ctx, result, rotated, 0) : rotated;
    const int64_t tail = head_dim - rope_offset - rope_dims;
    if (tail > 0) {
        const size_t tail_off = size_t(rope_offset + rope_dims) * ggml_element_size(x);
        ggml_tensor* tail_t = ggml_cont(ctx, ggml_view_3d(ctx, x, tail, H, T, x->nb[1], x->nb[2], tail_off));
        result = ggml_concat(ctx, result, tail_t, 0);
    }
    return ggml_cont(ctx, result);
}

void check_rope_case(const gpu::Stream& stream, const char* name, int64_t n_heads, int64_t head_dim, int64_t rope_dims,
                     int64_t rope_offset, ErrorMetrics& worst) {
    constexpr int sections[4] = {12, 10, 10, 0};
    for (int64_t T : kRopeTokens) {
        CAPTURE(name);
        CAPTURE(T);
        const auto x = random_floats(size_t(T * n_heads * head_dim), uint64_t(T * 97 + n_heads * 13 + head_dim));
        std::vector<int32_t> pos(size_t(4 * T));
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tv = int32_t(5 + 3 * t);
            pos[size_t(t)] = tv;
            pos[size_t(T + t)] = int32_t(11 + 5 * t);
            pos[size_t(2 * T + t)] = int32_t(19 + 7 * t);
            pos[size_t(3 * T + t)] = tv;
        }
        auto d_x = upload(x, stream);
        auto d_pos = upload(pos, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
        kernels::mla_rope_interleaved_mrope(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()),
                                            T, n_heads, head_dim, rope_dims, rope_offset, sections, kRopeBase,
                                            stream.get());
        const auto got = download<float>(d_out, x.size(), stream);

        const oracle::Input in[] = {
            {GGML_TYPE_F32, {head_dim, n_heads, T, 1}, x.data()},
            {GGML_TYPE_I32, {4 * T, 1, 1, 1}, pos.data()},
        };
        const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return build_rope_graph(ctx, t[0], t[1], rope_dims, rope_offset);
        });
        const ErrorMetrics m = compare_f32(got, ref);
        track(worst, m);
        CHECK(m.rel_rms <= 1e-6);
        CHECK(m.max_abs <= 1e-5);
    }
}

QuantType quant_type_of(ggml_type type) {
    return static_cast<QuantType>(uint32_t(type));
}

struct ProjectionInputs {
    std::vector<uint8_t> weight;
    uint64_t row_bytes = 0;
    uint64_t matrix_bytes = 0;
};

ProjectionInputs make_oracle_weights(ggml_type type, int64_t n_in, int64_t n_out, int64_t H, uint64_t seed) {
    ProjectionInputs p;
    p.row_bytes = ggml_row_size(type, n_in);
    p.matrix_bytes = p.row_bytes * uint64_t(n_out);
    if (type == GGML_TYPE_F32) {
        const auto w = random_floats(size_t(H * n_out * n_in), seed);
        p.weight.resize(w.size() * sizeof(float));
        std::memcpy(p.weight.data(), w.data(), p.weight.size());
    } else {
        p.weight = oracle::random_quantized(type, n_out * H, n_in, seed);
    }
    REQUIRE(p.weight.size() == size_t(p.matrix_bytes * uint64_t(H)));
    return p;
}

void check_absorb_oracle(const gpu::Stream& stream, ggml_type type, int64_t n_in, int64_t n_out, int64_t H,
                         int64_t rope, int64_t T, uint64_t seed, ErrorMetrics& worst) {
    CAPTURE(int(type));
    CAPTURE(n_in);
    CAPTURE(n_out);
    CAPTURE(H);
    CAPTURE(T);
    const ProjectionInputs w = make_oracle_weights(type, n_in, n_out, H, seed + 1);
    const auto q_nope = random_floats(size_t(T * H * n_in), seed + 2);
    const auto q_pe = random_floats(size_t(T * H * rope), seed + 3);

    auto d_w = upload(w.weight, stream);
    auto d_qn = upload(q_nope, stream);
    auto d_qp = upload(q_pe, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * H * (n_out + rope)) * sizeof(float)));
    const kernels::BankView bank{d_w.data(), quant_type_of(type), n_in, n_out, w.row_bytes, w.matrix_bytes, H};
    kernels::mla_absorb_q(bank, as<float>(d_qn.data()), as<float>(d_qp.data()), as<float>(d_out.data()), T, rope,
                          stream.get());
    const auto got = download<float>(d_out, size_t(T * H * (n_out + rope)), stream);

    const oracle::Input in[] = {
        {GGML_TYPE_F32, {n_in, H, T, 1}, q_nope.data()},
        {type, {n_in, n_out, H, 1}, w.weight.data()},
        {GGML_TYPE_F32, {rope, H, T, 1}, q_pe.data()},
    };
    const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        ggml_tensor* q = ggml_cont(ctx, ggml_permute(ctx, t[0], 0, 2, 1, 3)); // [n_in, T, H]
        ggml_tensor* absorbed = ggml_mul_mat(ctx, t[1], q);                   // [n_out, T, H]
        absorbed = ggml_cont(ctx, ggml_permute(ctx, absorbed, 0, 2, 1, 3));   // [n_out, H, T]
        return ggml_concat(ctx, absorbed, t[2], 0);
    });
    const ErrorMetrics m = compare_f32(got, ref);
    track(worst, m);
    // Our projection accumulates fp32 exactly; ggml's CUDA F32 batched mul_mat can use TF32 (T > small batch) and
    // its quantized Q8_0 path quantizes activations to q8_1, so the oracle comparison allows those GPU paths' error.
    const bool f32 = type == GGML_TYPE_F32;
    CHECK(m.rel_rms <= (f32 ? 2e-3 : 8e-3));
    CHECK(m.max_abs <= (f32 ? 5e-2 : 1.5e-1));
}

void check_expand_oracle(const gpu::Stream& stream, ggml_type type, int64_t n_in, int64_t n_out, int64_t H, int64_t T,
                         bool gated, uint64_t seed, ErrorMetrics& worst) {
    CAPTURE(int(type));
    CAPTURE(n_in);
    CAPTURE(n_out);
    CAPTURE(H);
    CAPTURE(T);
    CAPTURE(gated);
    const ProjectionInputs w = make_oracle_weights(type, n_in, n_out, H, seed + 1);
    const auto latent = random_floats(size_t(T * H * n_in), seed + 2);
    const auto gate = random_floats(size_t(T * H * n_out), seed + 3);

    auto d_w = upload(w.weight, stream);
    auto d_lat = upload(latent, stream);
    auto d_gate = upload(gate, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * H * n_out) * sizeof(float)));
    const kernels::BankView bank{d_w.data(), quant_type_of(type), n_in, n_out, w.row_bytes, w.matrix_bytes, H};
    kernels::mla_expand_v(bank, as<float>(d_lat.data()), gated ? as<float>(d_gate.data()) : nullptr,
                          as<float>(d_out.data()), T, stream.get());
    const auto got = download<float>(d_out, size_t(T * H * n_out), stream);

    const oracle::Input in[] = {
        {GGML_TYPE_F32, {n_in, H, T, 1}, latent.data()},
        {type, {n_in, n_out, H, 1}, w.weight.data()},
        {GGML_TYPE_F32, {n_out, H, T, 1}, gate.data()},
    };
    const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        ggml_tensor* x = ggml_cont(ctx, ggml_permute(ctx, t[0], 0, 2, 1, 3));
        ggml_tensor* out = ggml_mul_mat(ctx, t[1], x);
        out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
        if (gated)
            out = ggml_mul(ctx, out, ggml_sigmoid(ctx, t[2]));
        return out;
    });
    const ErrorMetrics m = compare_f32(got, ref);
    track(worst, m);
    const bool f32 = type == GGML_TYPE_F32;
    CHECK(m.rel_rms <= (f32 ? 2e-3 : 8e-3));
    CHECK(m.max_abs <= (f32 ? 5e-2 : 1.5e-1));
}

} // namespace

TEST_CASE("mla_rope_interleaved_mrope matches ggml IMROPE on NeoX-permuted inputs") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    ErrorMetrics worst{};
    check_rope_case(stream, "q_pe_64x64", 64, 64, 64, 0, worst);
    check_rope_case(stream, "k_pe_1x64", 1, 64, 64, 0, worst);
    check_rope_case(stream, "indexer_16x128", 16, 128, 64, 64, worst);
    check_rope_case(stream, "offset_2x96", 2, 96, 64, 16, worst);
    std::printf("[oracle] mla_rope_interleaved_mrope worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms,
                worst.max_abs, worst.exact_mismatches);
}

TEST_CASE("mla_absorb_q matches ggml batched mul_mat on F32 and Q8_0 banks") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    ErrorMetrics worst{};
    for (int64_t T : kMlaTokens) {
        check_absorb_oracle(stream, GGML_TYPE_F32, 192, 512, 8, 64, T, uint64_t(100 + T), worst);
        check_absorb_oracle(stream, GGML_TYPE_Q8_0, 192, 512, 8, 64, T, uint64_t(200 + T), worst);
        check_absorb_oracle(stream, GGML_TYPE_F32, 64, 32, 2, 8, 3, uint64_t(300 + T), worst);
    }
    std::printf("[oracle] mla_absorb_q worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms, worst.max_abs,
                worst.exact_mismatches);
}

TEST_CASE("mla_expand_v matches ggml batched mul_mat and sigmoid gate on F32 and Q8_0 banks") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    ErrorMetrics worst{};
    for (int64_t T : kMlaTokens) {
        check_expand_oracle(stream, GGML_TYPE_F32, 512, 256, 8, T, false, uint64_t(400 + T), worst);
        check_expand_oracle(stream, GGML_TYPE_F32, 512, 256, 8, T, true, uint64_t(500 + T), worst);
        check_expand_oracle(stream, GGML_TYPE_Q8_0, 512, 256, 8, T, true, uint64_t(600 + T), worst);
    }
    std::printf("[oracle] mla_expand_v worst rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", worst.rel_rms, worst.max_abs,
                worst.exact_mismatches);
}
