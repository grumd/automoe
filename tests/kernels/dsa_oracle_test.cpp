// DSA indexer scoring against upstream ggml_lightning_indexer on its CUDA backend (4 heads x 128 dims,
// weighted scores, per-token F16 key rows with causal mask) at T = 1, 7, 128 and context 16..1024 tokens.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dsa.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <doctest.h>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double d2 = 0.0, r2 = 0.0, mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        d2 += d * d;
        r2 += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, std::abs(d));
    }
    const double den = std::sqrt(r2);
    return {den > 0.0 ? std::sqrt(d2) / den : std::sqrt(d2), mx};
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

} // namespace

TEST_CASE("dsa_indexer_score matches ggml_lightning_indexer at 4 x 128 weighted per-token keys") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t page_tokens = 64;
    struct Case {
        int64_t T;
        int64_t n_cells;
    };
    const Case cases[] = {{1, 16}, {7, 16}, {7, 64}, {128, 64}, {7, 1024}, {128, 1024}};
    const float scale = 1.0f / std::sqrt(float(idx_dim * n_heads));

    for (const Case& c : cases) {
        CAPTURE(c.T);
        CAPTURE(c.n_cells);
        const int64_t n_pages = (c.n_cells + page_tokens - 1) / page_tokens;
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t((p * 5 + 1) % n_pages);

        const auto k_raw = random_floats(size_t(c.n_cells * idx_dim), uint64_t(900 + c.T + c.n_cells));
        std::vector<uint16_t> raw(size_t(n_pages * page_tokens * idx_dim), 0);
        std::vector<float> k_rt(k_raw.size());
        for (int64_t b = 0; b < c.n_cells; ++b) {
            const int64_t pp = pt[size_t(b / page_tokens)];
            const int64_t off = b % page_tokens;
            for (int64_t d = 0; d < idx_dim; ++d) {
                const uint16_t h = ggml_fp32_to_fp16(k_raw[size_t(b * idx_dim + d)]);
                raw[size_t((pp * page_tokens + off) * idx_dim + d)] = h;
                k_rt[size_t(b * idx_dim + d)] = ggml_fp16_to_fp32(h);
            }
        }
        auto q = random_floats(size_t(c.T * n_heads * idx_dim), uint64_t(1900 + c.T + c.n_cells));
        auto weights = random_floats(size_t(c.T * n_heads), uint64_t(2900 + c.T + c.n_cells));
        std::vector<float> w_scaled(weights.size());
        for (size_t i = 0; i < weights.size(); ++i)
            w_scaled[i] = weights[i] * scale;
        std::vector<int32_t> cells(static_cast<size_t>(c.T));
        for (int64_t t = 0; t < c.T; ++t) {
            const int64_t vis = std::max<int64_t>(1, ((t + 1) * c.n_cells) / c.T);
            cells[size_t(t)] = int32_t(vis - 1);
        }

        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_raw = upload(raw, stream);
        auto d_cells = upload(cells, stream);
        auto d_pt = upload(pt, stream);
        auto d_scores = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_cells) * sizeof(float)));
        kernels::dsa_indexer_score(as<float>(d_q.data()), as<float>(d_w.data()), as<uint16_t>(d_raw.data()),
                                   page_tokens * idx_dim, as<int32_t>(d_cells.data()), nullptr,
                                   as<int32_t>(d_pt.data()), n_pages, as<float>(d_scores.data()), c.T, c.n_cells,
                                   page_tokens, n_heads, idx_dim, stream.get());
        const auto got = download<float>(d_scores, size_t(c.T * c.n_cells), stream);

        std::vector<uint16_t> mask(size_t(c.n_cells * c.T));
        const uint16_t h_zero = ggml_fp32_to_fp16(0.0f);
        const uint16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t b = 0; b < c.n_cells; ++b)
                mask[size_t(t * c.n_cells + b)] = b <= cells[size_t(t)] ? h_zero : h_ninf;
        const oracle::Input in[] = {
            {GGML_TYPE_F32, {idx_dim, n_heads, c.T, 1}, q.data()},
            {GGML_TYPE_F32, {idx_dim, 1, c.n_cells, 1}, k_rt.data()},
            {GGML_TYPE_F32, {n_heads, c.T, 1, 1}, w_scaled.data()},
            {GGML_TYPE_F16, {c.n_cells, c.T, 1, 1}, mask.data()},
        };
        const auto ref = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_lightning_indexer(ctx, t[0], t[1], t[2], t[3]);
        });
        REQUIRE(got.size() == ref.size());
        std::vector<float> got_vis, ref_vis;
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t b = 0; b <= cells[size_t(t)]; ++b) {
                got_vis.push_back(got[size_t(t * c.n_cells + b)]);
                ref_vis.push_back(ref[size_t(t * c.n_cells + b)]);
            }
        const Metrics m = compare_f32(got_vis, ref_vis);
        std::printf("[oracle] dsa_indexer_score T=%-3lld cells=%-4lld rel_rms=%.3e max_abs=%.3e\n",
                    (long long)c.T, (long long)c.n_cells, m.rel_rms, m.max_abs);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-4);
    }
}

TEST_CASE("dsa_indexer_select matches exact top-k over ggml_lightning_indexer scores with cutoff ties") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_cells = 1024;
    constexpr int64_t top_k = 64;
    constexpr int64_t T = 7;
    const int64_t n_pages = n_cells / page_tokens;
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 5 + 1) % n_pages);

    const auto k_raw = random_floats(size_t(n_cells * idx_dim), 9101);
    std::vector<uint16_t> raw(size_t(n_pages * page_tokens * idx_dim), 0);
    std::vector<float> k_rt(k_raw.size());
    for (int64_t b = 0; b < n_cells; ++b) {
        const int64_t pp = pt[size_t(b / page_tokens)];
        const int64_t off = b % page_tokens;
        for (int64_t d = 0; d < idx_dim; ++d) {
            const uint16_t h = ggml_fp32_to_fp16(k_raw[size_t(b * idx_dim + d)]);
            raw[size_t((pp * page_tokens + off) * idx_dim + d)] = h;
            k_rt[size_t(b * idx_dim + d)] = ggml_fp16_to_fp32(h);
        }
    }
    auto q = random_floats(size_t(T * n_heads * idx_dim), 19101);
    auto weights = random_floats(size_t(T * n_heads), 29101);
    // Token 0 has zero weights: every visible score is exactly zero, so the cutoff is an exact tie broken by
    // lowest cell index. Token 5 has a visible span shorter than top_k (fast path).
    for (int64_t h = 0; h < n_heads; ++h)
        weights[size_t(h)] = 0.0f;
    const float scale = 1.0f / std::sqrt(float(idx_dim * n_heads));
    std::vector<float> w_scaled(weights.size());
    for (size_t i = 0; i < weights.size(); ++i)
        w_scaled[i] = weights[i] * scale;
    const std::vector<int32_t> cells{1023, 512, 100, 1023, 777, 63, 900};

    auto d_q = upload(q, stream);
    auto d_w = upload(weights, stream);
    auto d_raw = upload(raw, stream);
    auto d_cells = upload(cells, stream);
    auto d_pt = upload(pt, stream);
    auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
    auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
    kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), as<uint16_t>(d_raw.data()),
                                page_tokens * idx_dim, as<int32_t>(d_cells.data()), nullptr,
                                as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel.data()),
                                as<int32_t>(d_cnt.data()), T, n_cells, page_tokens, n_heads, idx_dim, top_k, {},
                                stream.get());
    const auto sel = download<int32_t>(d_sel, size_t(T * top_k), stream);
    const auto cnt = download<int32_t>(d_cnt, size_t(T), stream);

    std::vector<uint16_t> mask(size_t(n_cells * T));
    const uint16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const uint16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t b = 0; b < n_cells; ++b)
            mask[size_t(t * n_cells + b)] = b <= cells[size_t(t)] ? h_zero : h_ninf;
    const oracle::Input in[] = {
        {GGML_TYPE_F32, {idx_dim, n_heads, T, 1}, q.data()},
        {GGML_TYPE_F32, {idx_dim, 1, n_cells, 1}, k_rt.data()},
        {GGML_TYPE_F32, {n_heads, T, 1, 1}, w_scaled.data()},
        {GGML_TYPE_F16, {n_cells, T, 1, 1}, mask.data()},
    };
    const auto ref = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
        return ggml_lightning_indexer(ctx, t[0], t[1], t[2], t[3]);
    });
    REQUIRE(ref.size() == size_t(T * n_cells));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t vis = int64_t(cells[size_t(t)]) + 1;
        const int64_t keep = std::min<int64_t>(vis, top_k);
        std::vector<int32_t> idx(static_cast<size_t>(vis));
        for (int64_t b = 0; b < vis; ++b)
            idx[size_t(b)] = int32_t(b);
        std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
            const float sa = ref[size_t(t * n_cells + a)];
            const float sb = ref[size_t(t * n_cells + b)];
            if (sa != sb)
                return sa > sb;
            return a < b;
        });
        idx.resize(static_cast<size_t>(keep));
        std::sort(idx.begin(), idx.end());
        CHECK(cnt[size_t(t)] == int32_t(keep));
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t got = sel[size_t(t * top_k + j)];
            CHECK(got == (j < keep ? idx[size_t(j)] : -1));
        }
    }
}
