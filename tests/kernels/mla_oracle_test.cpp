// MLA core ops against upstream ggml (llama.cpp 055a5ff6) on its CUDA backend:
// - mla_rope_interleaved_mrope vs hy_v4_flash_rope_to_neox + ggml_rope_multi(GGML_ROPE_TYPE_IMROPE) for q_pe, k_pe
//   and the trailing 64-dim indexer slice at sections {12, 10, 10, 0}
// - mla_absorb_q / mla_expand_v vs ggml batched mul_mat of the per-head banks (F32 and Q8_0), gated and ungated.
// - mla_indexer_select vs ggml_lightning_indexer at 16 heads x 128 dims over F16 pooled history keys, with
//   host-sorted oracle scores and exact selected cells/counts across contexts, tails and ties.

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
#include <numeric>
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

TEST_CASE("mla_indexer_select matches ggml_lightning_indexer 16x128 pooled history selection") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_heads = 16;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t kpool = 4;
    constexpr int64_t blocks_per_page = page_tokens / kpool;
    const float weights_scale = 1.0f / std::sqrt(float(idx_dim * n_heads));

    struct Case {
        const char* name;
        int64_t max_context;
        int64_t top_k;
        bool select_tail;
        std::vector<int32_t> cells;
        bool tie_token;
    };
    const std::vector<Case> cases{
        {"small_tail_ties", 64, 16, true, {0, 1, 2, 3, 47, 63}, true},
        {"small_no_tail", 64, 16, false, {0, 1, 2, 3, 47, 63}, true},
        {"large_tail_ties", 2600, 2048, true, {3, 2047, 2048, 2599}, true},
        {"large_no_tail", 2600, 2048, false, {3, 2047, 2048, 2599}, true},
        {"large_prefill_tail",
         2600,
         2048,
         true,
         {3, 2047, 2048, 2049, 2051, 2052, 2100, 2200, 2300, 2400, 2500, 2550, 2580, 2597, 2598, 2599},
         true},
    };

    double sum_d2 = 0.0;
    double sum_r2 = 0.0;
    double worst_abs = 0.0;
    size_t score_checks = 0;
    size_t cell_checks = 0;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        CAPTURE(c.name);
        const int64_t max_pools = c.max_context / kpool;
        const int64_t pages = (max_pools + int32_t(blocks_per_page) - 1) / blocks_per_page;
        std::vector<int32_t> pt(static_cast<size_t>(pages));
        for (int64_t p = 0; p < pages; ++p)
            pt[size_t(p)] = int32_t(pages == 1 ? 0 : (p * 3 + 1) % pages);
        const int64_t T = int64_t(c.cells.size());
        const int64_t page_stride = page_tokens * idx_dim;
        const auto keys_raw = random_floats(size_t(max_pools * idx_dim), uint64_t(3000 + ci));
        std::vector<uint16_t> cache_host(size_t(pages * page_stride), 0);
        std::vector<float> keys_rt(size_t(max_pools * idx_dim));
        for (int64_t p = 0; p < max_pools; ++p) {
            const int64_t pp = pt[size_t(p / blocks_per_page)];
            const int64_t off = p % blocks_per_page;
            for (int64_t d = 0; d < idx_dim; ++d) {
                const uint16_t h = ggml_fp32_to_fp16(keys_raw[size_t(p * idx_dim + d)]);
                cache_host[size_t((pp * page_tokens + off) * idx_dim + d)] = h;
                keys_rt[size_t(p * idx_dim + d)] = ggml_fp16_to_fp32(h);
            }
        }
        auto q = random_floats(size_t(T * n_heads * idx_dim), uint64_t(3100 + ci));
        auto weights = random_floats(size_t(T * n_heads), uint64_t(3200 + ci));
        for (float& w : weights)
            w = w * 1.5f - 0.25f; // include negative raw weights
        if (c.tie_token) {
            const int64_t tie_tok = T - 1;
            for (int64_t h = 0; h < n_heads; ++h)
                weights[size_t(tie_tok * n_heads + h)] = 0.0f;
        }
        std::vector<float> w_scaled(weights.size());
        for (size_t i = 0; i < weights.size(); ++i)
            w_scaled[i] = weights[i] * weights_scale;

        // Oracle graph: mask is 0 for complete history pools strictly before the token's own pool group.
        std::vector<uint16_t> mask(size_t(max_pools * T));
        const uint16_t h_zero = ggml_fp32_to_fp16(0.0f);
        const uint16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t cell = c.cells[size_t(t)];
            const int64_t n_vis = cell >= 0 ? std::min<int64_t>(cell / kpool, max_pools) : 0;
            for (int64_t p = 0; p < max_pools; ++p)
                mask[size_t(t * max_pools + p)] = p < n_vis ? h_zero : h_ninf;
        }
        const oracle::Input in[] = {
            {GGML_TYPE_F32, {idx_dim, n_heads, T, 1}, q.data()},
            {GGML_TYPE_F32, {idx_dim, 1, max_pools, 1}, keys_rt.data()},
            {GGML_TYPE_F32, {n_heads, T, 1, 1}, w_scaled.data()},
            {GGML_TYPE_F16, {max_pools, T, 1, 1}, mask.data()},
        };
        const auto ref = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_lightning_indexer(ctx, t[0], t[1], t[2], t[3]);
        });
        REQUIRE(ref.size() == size_t(T * max_pools));

        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_cache = upload(cache_host, stream);
        auto d_pt = upload(pt, stream);
        auto d_cells = upload(c.cells, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(T * c.top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        const size_t ws_bytes =
            kernels::mla_indexer_select_workspace_bytes(T, c.max_context, page_tokens, kpool, c.top_k, c.select_tail);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
        kernels::Workspace ws = ws_bytes > 0 ? kernels::Workspace{d_ws.data(), ws_bytes} : kernels::Workspace{};
        kernels::mla_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), as<uint16_t>(d_cache.data()),
                                    page_stride, as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), pages,
                                    as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), T, c.max_context, page_tokens,
                                    n_heads, idx_dim, kpool, c.top_k, c.select_tail, ws, stream.get());

        // Range selection gives the same top pool candidates plus their scores for oracle score checks.
        const int64_t n_pool_slots = c.top_k / kpool;
        auto d_rsel = must(gpu::DeviceBuffer::create(0, size_t(T * n_pool_slots) * sizeof(int32_t)));
        auto d_rscore = must(gpu::DeviceBuffer::create(0, size_t(T * n_pool_slots) * sizeof(float)));
        auto d_rcnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        kernels::mla_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), as<uint16_t>(d_cache.data()),
                                          page_stride, as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()),
                                          pages, as<int32_t>(d_rsel.data()), as<float>(d_rscore.data()),
                                          as<int32_t>(d_rcnt.data()), T, c.max_context, page_tokens, n_heads, idx_dim,
                                          kpool, c.top_k, c.select_tail, 0, c.max_context, ws, stream.get());
        const auto sel = download<int32_t>(d_sel, size_t(T * c.top_k), stream);
        const auto cnt = download<int32_t>(d_cnt, size_t(T), stream);
        const auto rsel = download<int32_t>(d_rsel, size_t(T * n_pool_slots), stream);
        const auto rscore = download<float>(d_rscore, size_t(T * n_pool_slots), stream);
        const auto rcnt = download<int32_t>(d_rcnt, size_t(T), stream);

        const int64_t pool_cap = n_pool_slots - (c.select_tail ? 1 : 0);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t cell = c.cells[size_t(t)];
            const int64_t n_vis = cell >= 0 ? std::min<int64_t>(cell / kpool, max_pools) : 0;
            std::vector<int32_t> pools(static_cast<size_t>(n_vis));
            std::iota(pools.begin(), pools.end(), 0);
            std::stable_sort(pools.begin(), pools.end(), [&](int32_t a, int32_t b) {
                const float sa = ref[size_t(t * max_pools + a)];
                const float sb = ref[size_t(t * max_pools + b)];
                if (sa != sb)
                    return sa > sb;
                return a < b;
            });
            const int64_t keep = std::min<int64_t>(n_vis, pool_cap);
            pools.resize(static_cast<size_t>(keep));
            std::sort(pools.begin(), pools.end());
            CHECK(rcnt[size_t(t)] == int32_t(keep));
            for (int64_t j = 0; j < n_pool_slots; ++j) {
                const int32_t got_p = rsel[size_t(t * n_pool_slots + j)];
                const int32_t exp_p = j < keep ? pools[size_t(j)] : -1;
                CHECK(got_p == exp_p);
                if (got_p >= 0 && exp_p >= 0 && got_p == exp_p) {
                    const double gt = double(rscore[size_t(t * n_pool_slots + j)]);
                    const double rt = double(ref[size_t(t * max_pools + got_p)]);
                    const double d = gt - rt;
                    sum_d2 += d * d;
                    sum_r2 += rt * rt;
                    worst_abs = std::max(worst_abs, std::abs(d));
                    ++score_checks;
                    CHECK(std::abs(d) <= 2e-4 + 2e-4 * std::abs(rt));
                }
            }
            // Expected selected cells: expanded top history pools + unique own tail cells.
            std::vector<int32_t> exp_cells(static_cast<size_t>(c.top_k), -1);
            int64_t total = 0;
            for (int32_t p : pools) {
                for (int64_t r = 0; r < kpool; ++r)
                    exp_cells[size_t(total++)] = p * int32_t(kpool) + int32_t(r);
            }
            if (c.select_tail && cell >= 0) {
                const int64_t group = cell / kpool;
                const int64_t tail_len = cell % kpool + 1;
                for (int64_t r = 0; r < tail_len; ++r)
                    exp_cells[size_t(total++)] = int32_t(group * kpool + r);
            }
            CHECK(cnt[size_t(t)] == int32_t(total));
            for (int64_t j = 0; j < c.top_k; ++j) {
                const int32_t got = sel[size_t(t * c.top_k + j)];
                CHECK(got == exp_cells[size_t(j)]);
                if (got != exp_cells[size_t(j)])
                    ++cell_checks;
            }
        }
        const double rel_case = sum_r2 > 0.0 ? std::sqrt(sum_d2 / sum_r2) : std::sqrt(sum_d2);
        std::printf("[oracle] mla_indexer_select %s (pools=%lld top_k=%lld tail=%d): cumulative rel_rms=%.3e "
                    "max_abs=%.3e\n",
                    c.name, (long long)max_pools, (long long)c.top_k, int(c.select_tail), rel_case, worst_abs);
    }
    const double worst_rel = sum_r2 > 0.0 ? std::sqrt(sum_d2 / sum_r2) : std::sqrt(sum_d2);
    std::printf("[oracle] mla_indexer_select vs ggml_lightning_indexer 16x128 worst rel_rms=%.3e max_abs=%.3e "
                "score_checks=%zu selection_mismatches=%zu\n",
                worst_rel, worst_abs, score_checks, cell_checks);
    CHECK(score_checks > 0);
    CHECK(worst_rel < 1e-5);
    CHECK(worst_abs < 1e-4);
    CHECK(cell_checks == 0);
}

TEST_CASE("mla_attend_swa and mla_attend_sparse match ggml_flash_attn_ext (K=576 V=512 sinks)") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t kDim = 576;
    constexpr int64_t vDim = 512;
    constexpr int64_t ropeDim = 64;
    constexpr int64_t page_tokens = 64;
    constexpr float scale = 1.0f / 16.0f; // 1 / sqrt(256)

    // Shared K-only paged cache (768 tokens = 12 pages, shuffled).
    constexpr int64_t ctx = 768;
    constexpr int64_t n_pages = ctx / page_tokens;
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 5 + 3) % n_pages);

    const auto k_all = random_floats(size_t(ctx * kDim), 7101);
    std::vector<float> cmpr(size_t(ctx * vDim)), pe(size_t(ctx * ropeDim));
    std::vector<ggml_fp16_t> k16(size_t(ctx * kDim));
    for (int64_t i = 0; i < ctx; ++i) {
        std::memcpy(cmpr.data() + i * vDim, k_all.data() + i * kDim, size_t(vDim) * sizeof(float));
        std::memcpy(pe.data() + i * ropeDim, k_all.data() + i * kDim + vDim, size_t(ropeDim) * sizeof(float));
        for (int64_t d = 0; d < kDim; ++d)
            k16[size_t(i * kDim + d)] = ggml_fp32_to_fp16(k_all[size_t(i * kDim + d)]);
    }
    std::vector<int32_t> all_cells(static_cast<size_t>(ctx));
    std::iota(all_cells.begin(), all_cells.end(), 0);

    const int64_t row_bytes = int64_t(am::kv_row_bytes(KvType::F16, kDim));
    const int64_t k_page_stride_bytes = page_tokens * row_bytes;
    auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride_bytes)));
    auto d_cmpr = upload(cmpr, stream);
    auto d_pe = upload(pe, stream);
    auto d_all_cells = upload(all_cells, stream);
    auto d_pt = upload(pt, stream);
    kernels::mla_append_kv(as<float>(d_cmpr.data()), as<float>(d_pe.data()), nullptr, nullptr,
                           as<int32_t>(d_all_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                           d_k_cache.data(), k_page_stride_bytes, nullptr, 0, ctx, page_tokens, 0, KvType::F16,
                           stream.get());

    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);

    auto run_ggml_mla = [&](const std::vector<float>& q, const std::vector<ggml_fp16_t>& mask,
                            const std::vector<float>& sinks, int64_t T, int64_t n_q_heads) {
        std::vector<oracle::Input> in = {
            {GGML_TYPE_F32, {kDim, n_q_heads, T, 1}, q.data()},
            {GGML_TYPE_F16, {kDim, 1, ctx, 1}, k16.data()},
            {GGML_TYPE_F16, {ctx, T, 1, 1}, mask.data()},
        };
        if (!sinks.empty())
            in.push_back({GGML_TYPE_F32, {n_q_heads, 1, 1, 1}, sinks.data()});
        return oracle::run(in, [&](ggml_context* ctx_g, std::span<ggml_tensor* const> t) {
            ggml_tensor* qp = ggml_permute(ctx_g, t[0], 0, 2, 1, 3); // [576, T, H, 1]
            ggml_tensor* kp = ggml_permute(ctx_g, t[1], 0, 2, 1, 3); // [576, ctx, 1, 1]
            ggml_tensor* vp =
                ggml_view_4d(ctx_g, kp, vDim, kp->ne[1], kp->ne[2], kp->ne[3], kp->nb[1], kp->nb[2], kp->nb[3], 0);
            ggml_tensor* out = ggml_flash_attn_ext(ctx_g, qp, kp, vp, t[2], scale, 0.0f, 0.0f);
            if (!sinks.empty())
                ggml_flash_attn_ext_set_sinks(out, t[3]);
            return out;
        });
    };

    // 1. SWA: 64 heads, window 512, with and without sinks, SIMT and TC.
    {
        constexpr int64_t n_q_heads = 64;
        constexpr int64_t window = 512;
        const std::vector<int32_t> q_cells{0, 127, 511, 512, 767};
        const int64_t T = int64_t(q_cells.size());
        const auto q = random_floats(size_t(T * n_q_heads * kDim), 7102);
        auto sinks = random_floats(size_t(n_q_heads), 7103);
        for (float& s : sinks)
            s *= 3.0f;

        std::vector<ggml_fp16_t> mask(size_t(T * ctx), h_ninf);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t c = q_cells[size_t(t)];
            for (int64_t j = std::max<int64_t>(0, c - window + 1); j <= c; ++j)
                mask[size_t(t * ctx + j)] = h_zero;
        }

        auto d_q = upload(q, stream);
        auto d_cells = upload(q_cells, stream);
        auto d_sinks = upload(sinks, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * vDim) * sizeof(float)));
        const size_t ws_bytes = kernels::mla_attend_swa_workspace_bytes(T, n_q_heads, ctx, window);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));

        ErrorMetrics worst{};
        for (bool use_sinks : {false, true}) {
            const auto ref = run_ggml_mla(q, mask, use_sinks ? sinks : std::vector<float>{}, T, n_q_heads);
            for (kernels::MlaAttendPath path : {kernels::MlaAttendPath::simt, kernels::MlaAttendPath::tensor_core}) {
                if (path == kernels::MlaAttendPath::tensor_core && !kernels::mla_attend_tensor_core_supported())
                    continue;
                kernels::mla_attend_swa(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes,
                                        use_sinks ? as<float>(d_sinks.data()) : nullptr, as<int32_t>(d_cells.data()),
                                        nullptr, as<int32_t>(d_pt.data()), n_pages, as<float>(d_out.data()), T, ctx,
                                        window, page_tokens, n_q_heads, scale, KvType::F16, {d_ws.data(), ws_bytes},
                                        stream.get(), path);
                const auto got = download<float>(d_out, ref.size(), stream);
                const ErrorMetrics m = compare_f32(got, ref);
                track(worst, m);
                // ggml_flash_attn_ext rounds Q/P to single f16 in its MMA (~1.7e-4 rel-RMS); our SIMT and hi+lo TC
                // paths keep fp32 precision (verified against fp64 in mla_attend_test).
                CHECK(m.rel_rms < 5e-4);
                CHECK(m.max_abs < 1e-3);
            }
        }
        std::printf("[oracle] mla_attend_swa vs ggml_flash_attn_ext (64h w=512) worst rel_rms=%.3e max_abs=%.3e\n",
                    worst.rel_rms, worst.max_abs);
    }

    // 2. Sparse: 32 heads, selected cells, with and without sinks, SIMT and TC.
    {
        constexpr int64_t n_q_heads = 32;
        constexpr int64_t n_sel_max = 256;
        constexpr int64_t T = 4;
        const auto q = random_floats(size_t(T * n_q_heads * kDim), 7104);
        auto sinks = random_floats(size_t(n_q_heads), 7105);
        for (float& s : sinks)
            s *= 3.0f;

        std::vector<int32_t> sel_pos(size_t(T * n_sel_max), -1);
        std::vector<int32_t> sel_cnt{1, 32, 129, 256};
        std::vector<ggml_fp16_t> mask(size_t(T * ctx), h_ninf);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < sel_cnt[size_t(t)]; ++j) {
                const int32_t pos = int32_t((j * 3 + t) % ctx);
                sel_pos[size_t(t * n_sel_max + j)] = pos;
                mask[size_t(t * ctx + pos)] = h_zero;
            }
        }

        auto d_q = upload(q, stream);
        auto d_sel = upload(sel_pos, stream);
        auto d_cnt = upload(sel_cnt, stream);
        auto d_sinks = upload(sinks, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * vDim) * sizeof(float)));
        const size_t ws_bytes = kernels::mla_attend_sparse_workspace_bytes(T, n_q_heads, n_sel_max);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));

        ErrorMetrics worst{};
        for (bool use_sinks : {false, true}) {
            const auto ref = run_ggml_mla(q, mask, use_sinks ? sinks : std::vector<float>{}, T, n_q_heads);
            for (kernels::MlaAttendPath path : {kernels::MlaAttendPath::simt, kernels::MlaAttendPath::tensor_core}) {
                if (path == kernels::MlaAttendPath::tensor_core && !kernels::mla_attend_tensor_core_supported())
                    continue;
                kernels::mla_attend_sparse(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes,
                                           use_sinks ? as<float>(d_sinks.data()) : nullptr, as<int32_t>(d_sel.data()),
                                           as<int32_t>(d_cnt.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                           as<float>(d_out.data()), T, n_sel_max, page_tokens, n_q_heads, scale,
                                           KvType::F16, {d_ws.data(), ws_bytes}, stream.get(), path);
                const auto got = download<float>(d_out, ref.size(), stream);
                const ErrorMetrics m = compare_f32(got, ref);
                track(worst, m);
                // ggml_flash_attn_ext rounds Q/P to single f16 in its MMA (~1.7e-4 rel-RMS); our SIMT and hi+lo TC
                // paths keep fp32 precision (verified against fp64 in mla_attend_test).
                CHECK(m.rel_rms < 5e-4);
                CHECK(m.max_abs < 1e-3);
            }
        }
        std::printf("[oracle] mla_attend_sparse vs ggml_flash_attn_ext (32h) worst rel_rms=%.3e max_abs=%.3e\n",
                    worst.rel_rms, worst.max_abs);
    }
}
