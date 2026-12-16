// DFlash2 draft kernels against upstream ggml (llama.cpp c59af87cb) on its CUDA backend:
// - the dynamic conv is checked against a literal copy of llama.cpp's build_dflash2_conv graph, which pins the
//   coeff[t][side][tap][group] / base[c][tap][side] layout;
// - get_rows for Q4_K (the type added for the selector gather), Q6_K and Q8_0 against ggml_get_rows;
// - the selector score against a ggml get_rows + mul_mat replica of build_dflash2_selector's score_run, with
//   Q8_0, Q4_K and Q6_K tables;
// - the selector top-k against ggml_top_k (the id set; the fixture order is ours, sorted by id);
// - rope_neox at 128/128 against ggml_rope_multi MROPE with sections {64,0,0,0};
// - the conv_proj projection (kernels::matmul + dflash_conv) against CPU fp64 with the dequantized weights.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dflash.h"
#include "kernels/kernels.h"
#include "kernels/rope.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <array>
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

// The literal build_dflash2_conv body (src/models/dflash.cpp at c59af87cb), one side.
ggml_tensor* build_upstream_conv(ggml_context* ctx, ggml_tensor* hidden, ggml_tensor* dynamic, ggml_tensor* base,
                                 int64_t block_size, int64_t n_blocks, int64_t kernel, int64_t group, int side) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens = hidden->ne[1];
    const int64_t n_groups = hidden_size / group;

    ggml_tensor* blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor* coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel, 2, n_tokens);
    ggml_tensor* coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, kernel, n_tokens, coeffs->nb[1], coeffs->nb[3],
                                            size_t(side) * coeffs->nb[2]);
    ggml_tensor* coeff_all = ggml_cont(ctx, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx, coeff_all, 1, n_groups, kernel, n_tokens);
    coeff_all = ggml_repeat_4d(ctx, coeff_all, group, n_groups, kernel, n_tokens);

    ggml_tensor* base_side = ggml_reshape_4d(
        ctx, ggml_view_1d(ctx, base, hidden_size * kernel, size_t(side) * base->nb[2]), group, n_groups, kernel, 1);
    ggml_tensor* weight_all = ggml_add(ctx, coeff_all, base_side);

    const int64_t n_taps = std::min(kernel, block_size);
    ggml_tensor* result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor* values = blocks;
        if (tap > 0) {
            ggml_tensor* previous =
                ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks, blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx, previous, 0, 0, int(tap), 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);
        ggml_tensor* weight = ggml_reshape_2d(
            ctx,
            ggml_cont(ctx, ggml_view_4d(ctx, weight_all, group, n_groups, 1, n_tokens, weight_all->nb[1],
                                        weight_all->nb[2], weight_all->nb[3], size_t(tap) * weight_all->nb[2])),
            hidden_size, n_tokens);
        ggml_tensor* term = ggml_mul(ctx, weight, values);
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
}

} // namespace

TEST_CASE("dflash_conv matches llama.cpp's build_dflash2_conv graph for both sides") {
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
        {2048, 16, 2, 8, 8},
        {2048, 16, 2, 8, 1},
        {256, 8, 3, 4, 2},
    };
    ErrorMetrics worst{};
    for (const Shape& s : shapes) {
        const int64_t n_tokens = s.tokens_per_block * s.n_blocks;
        const int64_t n_groups = s.n_embd / s.group;
        auto hidden = random_floats(size_t(n_tokens * s.n_embd), uint64_t(n_tokens * 3 + s.n_embd));
        auto coeffs = random_floats(size_t(n_tokens * 2 * s.kernel * n_groups), uint64_t(s.kernel * 5 + n_groups));
        auto base = random_floats(size_t(s.n_embd * s.kernel * 2), uint64_t(s.n_embd * 7 + s.kernel));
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

            const oracle::Input in[] = {
                {GGML_TYPE_F32, {s.n_embd, n_tokens, 1, 1}, hidden.data()},
                {GGML_TYPE_F32, {2 * s.kernel * n_groups, n_tokens, 1, 1}, coeffs.data()},
                {GGML_TYPE_F32, {s.n_embd, s.kernel, 2, 1}, base.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                return build_upstream_conv(ctx, t[0], t[1], t[2], s.tokens_per_block, s.n_blocks, s.kernel, s.group,
                                           side);
            });
            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            CHECK(m.rel_rms < 1e-5);
        }
    }
    std::printf("[oracle] dflash_conv worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}

TEST_CASE("get_rows dequantizes Q4_K (and Q6_K, Q8_0) like ggml_get_rows") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const ggml_type types[] = {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
    constexpr int64_t n_cols = 256;
    constexpr int64_t n_table = 1200;
    constexpr int64_t n_ids = 48;
    ErrorMetrics worst{};
    for (ggml_type type : types) {
        CAPTURE(ggml_type_name(type));
        auto table = oracle::random_quantized(type, n_table, n_cols, uint64_t(type) * 7 + 1);
        const uint64_t row_bytes = ggml_row_size(type, n_cols);
        if (table.size() != size_t(row_bytes * n_table))
            throw std::runtime_error("unexpected quantized size");
        std::vector<int32_t> ids(size_t(n_ids), 0);
        for (int64_t i = 0; i < n_ids; ++i)
            ids[size_t(i)] = int32_t((i * 613 + 17) % n_table);

        auto d_table = upload(table, stream);
        auto d_ids = upload(ids, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_ids * n_cols) * sizeof(float)));
        kernels::get_rows(QuantType(uint32_t(type)), d_table.data(), row_bytes, n_cols, as<int32_t>(d_ids.data()),
                          n_ids, as<float>(d_out.data()), stream.get());
        const auto got = download<float>(d_out, size_t(n_ids * n_cols), stream);

        const oracle::Input in[] = {
            {type, {n_cols, n_table, 1, 1}, table.data()},
            {GGML_TYPE_I32, {n_ids, 1, 1, 1}, ids.data()},
        };
        const auto flat = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_get_rows(ctx, t[0], t[1]);
        });
        std::vector<float> ref(got.size());
        for (int64_t i = 0; i < n_ids; ++i)
            for (int64_t j = 0; j < n_cols; ++j)
                ref[size_t(i * n_cols + j)] = flat[size_t(j + n_cols * i)];
        const ErrorMetrics m = compare_f32(got, ref);
        worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
        worst.max_abs = std::max(worst.max_abs, m.max_abs);
        CHECK(m.exact_mismatches == 0);
    }
    std::printf("[oracle] get_rows (Q4_K/Q6_K/Q8_0) worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}

TEST_CASE("dflash_selector_score matches a ggml get_rows + mul_mat reference for Q8_0, Q4_K and Q6_K tables") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const ggml_type types[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K};
    constexpr int64_t n_vocab = 1000;
    constexpr int64_t rank = 256;
    constexpr int64_t n_positions = 3;
    constexpr int64_t n_pred = 16;
    constexpr int64_t n_succ = 16;

    ErrorMetrics worst{};
    for (ggml_type type : types) {
        CAPTURE(ggml_type_name(type));
        auto pred = oracle::random_quantized(type, n_vocab, rank, uint64_t(type) * 11 + 3);
        auto succ = oracle::random_quantized(type, n_vocab, rank, uint64_t(type) * 11 + 5);
        const uint64_t row_bytes = ggml_row_size(type, rank);
        REQUIRE(pred.size() == size_t(row_bytes * n_vocab));
        REQUIRE(succ.size() == size_t(row_bytes * n_vocab));

        std::vector<int32_t> pred_ids(size_t(n_positions * n_pred));
        std::vector<int32_t> succ_ids(size_t(n_positions * n_succ));
        for (size_t i = 0; i < pred_ids.size(); ++i)
            pred_ids[i] = int32_t((i * 97 + 13) % n_vocab);
        for (size_t i = 0; i < succ_ids.size(); ++i)
            succ_ids[i] = int32_t((i * 61 + 41) % n_vocab);
        for (int64_t p = 0; p < n_pred; ++p)
            pred_ids[size_t(p)] = 777; // the first position's predecessor is the anchor, repeated
        const auto gate = random_floats(size_t(n_positions * rank), 21);
        const auto unary = random_floats(size_t(n_positions * n_succ), 23);

        auto d_pred = upload(pred, stream);
        auto d_succ = upload(succ, stream);
        auto d_pids = upload(pred_ids, stream);
        auto d_sids = upload(succ_ids, stream);
        auto d_gate = upload(gate, stream);
        auto d_unary = upload(unary, stream);
        const size_t ws_bytes = kernels::dflash_selector_workspace_bytes(n_positions, n_pred, n_succ, rank);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        auto d_score = must(gpu::DeviceBuffer::create(0, size_t(n_positions * n_pred * n_succ) * sizeof(float)));
        kernels::dflash_selector_score(QuantType(uint32_t(type)), d_pred.data(), row_bytes, d_succ.data(), row_bytes,
                                       as<int32_t>(d_pids.data()), as<int32_t>(d_sids.data()), n_positions, n_pred,
                                       n_succ, rank, as<float>(d_gate.data()), as<float>(d_unary.data()),
                                       as<float>(d_score.data()), {d_ws.data(), d_ws.bytes()}, stream.get());
        const auto got = download<float>(d_score, size_t(n_positions * n_pred * n_succ), stream);

        // One ggml graph per position, the 2D form of upstream's score_run: get_rows both candidate sets, gate the
        // predecessor rows, multiply, then add the unary logits.
        for (int64_t q = 0; q < n_positions; ++q) {
            const oracle::Input in[] = {
                {type, {rank, n_vocab, 1, 1}, pred.data()},
                {type, {rank, n_vocab, 1, 1}, succ.data()},
                {GGML_TYPE_I32, {n_pred, n_positions, 1, 1}, pred_ids.data()},
                {GGML_TYPE_I32, {n_succ, n_positions, 1, 1}, succ_ids.data()},
                {GGML_TYPE_F32, {rank, n_positions, 1, 1}, gate.data()},
                {GGML_TYPE_F32, {n_succ, n_positions, 1, 1}, unary.data()},
            };
            const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
                ggml_tensor* pid = ggml_reshape_1d(
                    ctx, ggml_view_2d(ctx, t[2], n_pred, 1, t[2]->nb[1], size_t(q) * t[2]->nb[1]), n_pred);
                ggml_tensor* sid = ggml_reshape_1d(
                    ctx, ggml_view_2d(ctx, t[3], n_succ, 1, t[3]->nb[1], size_t(q) * t[3]->nb[1]), n_succ);
                ggml_tensor* pred_rows = ggml_get_rows(ctx, t[0], pid); // [rank, n_pred]
                ggml_tensor* succ_rows = ggml_get_rows(ctx, t[1], sid); // [rank, n_succ]
                ggml_tensor* gate_q = ggml_view_2d(ctx, t[4], rank, 1, t[4]->nb[1], size_t(q) * t[4]->nb[1]);
                ggml_tensor* cond = ggml_mul(ctx, pred_rows, ggml_repeat(ctx, gate_q, pred_rows));
                ggml_tensor* score = ggml_mul_mat(ctx, succ_rows, cond); // [n_succ, n_pred]
                ggml_tensor* unary_q = ggml_view_2d(ctx, t[5], n_succ, 1, t[5]->nb[1], size_t(q) * t[5]->nb[1]);
                return ggml_add(ctx, score, ggml_repeat(ctx, unary_q, score));
            });
            std::vector<float> ref_t(size_t(n_pred * n_succ));
            for (int64_t p = 0; p < n_pred; ++p)
                for (int64_t s = 0; s < n_succ; ++s)
                    ref_t[size_t(p * n_succ + s)] = ref[size_t(s + n_succ * p)];
            std::vector<float> got_q(got.begin() + std::ptrdiff_t(q * n_pred * n_succ),
                                     got.begin() + std::ptrdiff_t((q + 1) * n_pred * n_succ));
            const ErrorMetrics m = compare_f32(got_q, ref_t);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            CHECK(m.rel_rms < 1e-5);
        }
    }
    std::printf("[oracle] dflash_selector_score worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms, worst.max_abs);
}
TEST_CASE("dflash_top_k selects the same candidate set as ggml_top_k at the draft vocabulary") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_vocab = 248320;
    constexpr int64_t n_rows = 8;
    constexpr int k = 16;
    auto logits = random_floats(size_t(n_rows * n_vocab), 31);
    auto d_logits = upload(logits, stream);
    std::vector<int32_t> ids(size_t(n_rows * k));
    std::vector<float> values(size_t(n_rows * k));
    auto d_ids = upload(ids, stream);
    auto d_values = upload(values, stream);
    kernels::dflash_top_k(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_values.data()), n_rows,
                          n_vocab, k, 1.0f, 0.0f, stream.get());
    ids = download<int32_t>(d_ids, ids.size(), stream);
    values = download<float>(d_values, values.size(), stream);

    const oracle::Input in[] = {
        {GGML_TYPE_F32, {n_vocab, n_rows, 1, 1}, logits.data()},
    };
    const auto outs = oracle::run_multi(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        return std::vector<ggml_tensor*>{ggml_top_k(ctx, t[0], k)};
    });
    REQUIRE(outs.size() == 1);
    const auto ref_ids = outs[0].as_i32();

    size_t mismatches = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<int32_t> a(ids.begin() + std::ptrdiff_t(r * k), ids.begin() + std::ptrdiff_t((r + 1) * k));
        std::vector<int32_t> b(ref_ids.begin() + std::ptrdiff_t(r * k),
                               ref_ids.begin() + std::ptrdiff_t((r + 1) * k));
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a != b)
            ++mismatches;
        for (int j = 0; j < k; ++j) {
            CHECK(values[size_t(r * k + j)] == logits[size_t(r * n_vocab + ids[size_t(r * k + j)])]);
            if (j > 0)
                CHECK(ids[size_t(r * k + j - 1)] < ids[size_t(r * k + j)]);
        }
    }
    CHECK(mismatches == 0);
    std::printf("[oracle] dflash_top_k rows=%lld vocab=%lld k=%d set_mismatches=%zu\n", (long long)n_rows,
                (long long)n_vocab, k, mismatches);
}

TEST_CASE("rope_neox at 128 dims matches ggml MROPE with sections {64,0,0,0}") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t T = 9;
    constexpr int64_t n_heads = 16;
    constexpr int64_t head_dim = 128;
    auto x = random_floats(size_t(T * n_heads * head_dim), 37);
    std::vector<int32_t> pos(size_t(T), 0);
    for (int64_t t = 0; t < T; ++t)
        pos[size_t(t)] = int32_t(t * 5 + 11);
    std::vector<int32_t> mpos(size_t(4 * T));
    for (int sec = 0; sec < 4; ++sec)
        std::copy(pos.begin(), pos.end(), mpos.begin() + std::ptrdiff_t(sec * T));

    auto d_x = upload(x, stream);
    auto d_pos = upload(pos, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));
    kernels::rope_neox(as<float>(d_x.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()), T, n_heads, head_dim,
                       head_dim, 1e7f, stream.get());
    const auto got = download<float>(d_out, x.size(), stream);

    int sections[4] = {64, 0, 0, 0};
    const oracle::Input in[] = {
        {GGML_TYPE_F32, {head_dim, n_heads, T, 1}, x.data()},
        {GGML_TYPE_I32, {4 * T, 1, 1, 1}, mpos.data()},
    };
    const auto ref = oracle::run(in, [&](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        return ggml_rope_multi(ctx, t[0], t[1], nullptr, int(head_dim), sections, GGML_ROPE_TYPE_MROPE, 0, 1e7f, 1.0f,
                               0.0f, 1.0f, 0.0f, 0.0f);
    });
    const ErrorMetrics m = compare_f32(got, ref);
    CHECK(m.exact_mismatches == 0);
    std::printf("[oracle] rope_neox 128/128 vs MROPE sections {64,0,0,0}: rel_rms=%.3e bit_diffs=%zu\n", m.rel_rms,
                m.exact_mismatches);
}

TEST_CASE("dflash_conv over a quantized conv_proj projection matches CPU fp64 with the dequantized weights") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_tokens = 8 * 8;
    constexpr int64_t tokens_per_block = 8;
    constexpr int64_t n_embd = 2048;
    constexpr int64_t group = 16;
    constexpr int64_t kernel = 2;
    constexpr int64_t n_groups = n_embd / group;
    constexpr int64_t proj_dim = 2 * kernel * n_groups;
    const ggml_type types[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K};

    auto hidden = random_floats(size_t(n_tokens * n_embd), 51);
    auto base = random_floats(size_t(n_embd * kernel * 2), 53);
    const auto weight_f = random_floats(size_t(proj_dim * n_embd), 57);

    ErrorMetrics worst{};
    for (ggml_type type : types) {
        CAPTURE(ggml_type_name(type));
        auto qw = oracle::quantize(type, weight_f, proj_dim, n_embd);
        const uint64_t row_bytes = ggml_row_size(type, n_embd);
        REQUIRE(qw.size() == size_t(row_bytes * proj_dim));

        // The exact dequantized rows, through ggml, for the fp64 reference.
        std::vector<int32_t> all_ids(size_t(proj_dim), 0);
        for (int64_t i = 0; i < proj_dim; ++i)
            all_ids[size_t(i)] = int32_t(i);
        const oracle::Input deq_in[] = {
            {type, {n_embd, proj_dim, 1, 1}, qw.data()},
            {GGML_TYPE_I32, {proj_dim, 1, 1, 1}, all_ids.data()},
        };
        const auto deq = oracle::run(deq_in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_get_rows(ctx, t[0], t[1]);
        });

        auto d_w = upload(qw, stream);
        auto d_hidden = upload(hidden, stream);
        auto d_base = upload(base, stream);
        auto d_proj = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * proj_dim) * sizeof(float)));
        const size_t ws_bytes = kernels::matmul_workspace_bytes(QuantType(uint32_t(type)), n_embd, n_tokens);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 1)));
        const kernels::WeightView w{d_w.data(), QuantType(uint32_t(type)), n_embd, proj_dim, row_bytes};
        kernels::matmul(w, as<float>(d_hidden.data()), as<float>(d_proj.data()), n_tokens,
                        {d_ws.data(), d_ws.bytes()}, stream.get());
        const auto proj = download<float>(d_proj, size_t(n_tokens * proj_dim), stream);

        // The reference is ggml's own quantized matmul (the same q8_1 activation path): the acceptance bound is
        // 2e-3 for a quantized projection. The exact-dequantized fp64 projection is reported separately: the
        // difference from it is the production quantization error (dominated by the q8_1 activations, ~4e-3).
        const oracle::Input mm_in[] = {
            {type, {n_embd, proj_dim, 1, 1}, qw.data()},
            {GGML_TYPE_F32, {n_embd, n_tokens, 1, 1}, hidden.data()},
        };
        const auto proj_ggml = oracle::run(mm_in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_mul_mat(ctx, t[0], t[1]);
        });
        std::vector<float> proj_ref(size_t(n_tokens * proj_dim));
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < proj_dim; ++o)
                proj_ref[size_t(t * proj_dim + o)] = proj_ggml[size_t(o + proj_dim * t)];
        {
            const ErrorMetrics mp = compare_f32(proj, proj_ref);
            std::printf("[oracle] conv_proj %-5s vs ggml rel_rms=%.3e max_abs=%.3e\n", ggml_type_name(type),
                        mp.rel_rms, mp.max_abs);
            CHECK(mp.rel_rms < 2e-3);
        }
        {
            double d2 = 0.0;
            double r2 = 0.0;
            for (size_t i = 0; i < proj.size(); ++i) {
                double exact = 0.0;
                const int64_t t = int64_t(i) / proj_dim;
                const int64_t o = int64_t(i) - t * proj_dim;
                for (int64_t j = 0; j < n_embd; ++j)
                    exact += double(deq[size_t(j + n_embd * o)]) * double(hidden[size_t(t * n_embd + j)]);
                d2 += (double(proj[i]) - exact) * (double(proj[i]) - exact);
                r2 += exact * exact;
            }
            std::printf("[oracle] conv_proj %-5s quantization rel_rms=%.3e (informational)\n", ggml_type_name(type),
                        std::sqrt(d2 / r2));
        }

        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * n_embd) * sizeof(float)));
        for (int side = 0; side < 2; ++side) {
            kernels::dflash_conv(as<float>(d_hidden.data()), as<float>(d_proj.data()), as<float>(d_base.data()),
                                 as<float>(d_out.data()), n_tokens, tokens_per_block, n_embd, kernel, group, side,
                                 stream.get());
            const auto got = download<float>(d_out, size_t(n_tokens * n_embd), stream);
            std::vector<float> ref(size_t(n_tokens * n_embd));
            const int64_t n_taps = std::min(kernel, tokens_per_block);
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int64_t i = t % tokens_per_block;
                const int64_t block_beg = t - i;
                for (int64_t c = 0; c < n_embd; ++c) {
                    const int64_t g = c / group;
                    double acc = 0.0;
                    for (int64_t tap = 0; tap < n_taps; ++tap) {
                        if (i < tap)
                            continue;
                        const double co = double(proj_ref[size_t(t * proj_dim + g + n_groups * tap + n_groups * kernel * side)]);
                        const double b = double(base[size_t(c + n_embd * tap + n_embd * kernel * side)]);
                        acc += (co + b) * double(hidden[size_t((block_beg + i - tap) * n_embd + c)]);
                    }
                    ref[size_t(t * n_embd + c)] = float(acc);
                }
            }
            const ErrorMetrics m = compare_f32(got, ref);
            worst.rel_rms = std::max(worst.rel_rms, m.rel_rms);
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            CHECK(m.rel_rms < 2e-3);
        }
    }
    std::printf("[oracle] dflash_conv (quantized conv_proj) worst rel_rms=%.3e max_abs=%.3e\n", worst.rel_rms,
                worst.max_abs);
}