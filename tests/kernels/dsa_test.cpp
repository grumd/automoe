// DSA kernel tests: per-token F16 LayerNorm'ed indexer key append, weighted indexer scoring against fp64 reference,
// exact deterministic top-k selection (fast path, tie breaking, mixed sequences, non-power-of-two top_k, partial
// TP range/merge/pack coverage, top-2048 threshold) and sparse-MQA attention (16 Q / 1 KV x 256, no RoPE) against an
// fp64 causal reference.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dsa.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <limits>
#include <optional>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

uint16_t f16_bits(float f) {
    return std::bit_cast<uint16_t>(__float2half_rn(f));
}

float f16_value(float f) {
    return __half2float(__float2half_rn(f));
}

float f16_roundtrip(uint16_t bits) {
    __half h = std::bit_cast<__half>(bits);
    return __half2float(h);
}

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare(const std::vector<float>& got, const std::vector<float>& ref) {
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

std::vector<float> random_range(size_t n, uint64_t seed, float lo, float hi) {
    auto v = random_floats(n, seed);
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    for (float& x : v)
        x = mid + half * x;
    return v;
}

// Simple paged F16 side-row layout helper (page-major, exact page stride).
struct RawKeys {
    int64_t page_tokens = 0;
    int64_t idx_dim = 0;
    int64_t page_stride = 0; // in F16 elements
    int64_t n_pages = 0;
    std::optional<gpu::DeviceBuffer> buf;
    std::vector<uint16_t> host;

    static RawKeys create(int64_t n_pages, int64_t page_tokens, int64_t idx_dim) {
        RawKeys r;
        r.page_tokens = page_tokens;
        r.idx_dim = idx_dim;
        r.page_stride = page_tokens * idx_dim;
        r.n_pages = n_pages;
        r.host.assign(size_t(n_pages * r.page_stride), 0);
        r.buf.emplace(must(gpu::DeviceBuffer::create(0, r.host.size() * sizeof(uint16_t))));
        return r;
    }

    uint16_t* ptr() { return as<uint16_t>(buf->data()); }

    void put(int64_t cell, const int32_t* pt, const std::vector<float>& keys) {
        const int64_t pp = pt[cell / page_tokens];
        const int64_t off = cell % page_tokens;
        for (int64_t d = 0; d < idx_dim; ++d)
            host[size_t(pp * page_stride + off * idx_dim + d)] = f16_bits(keys[size_t(cell * idx_dim + d)]);
    }

    void commit(const gpu::Stream& stream) {
        gpu::copy_async(buf->data(), host.data(), host.size() * sizeof(uint16_t), stream);
    }
};

std::vector<double> reference_scores(const std::vector<float>& q, const std::vector<float>& weights,
                                     const std::vector<float>& keys, const std::vector<int32_t>& cells,
                                     int64_t n_tokens, int64_t max_cells, int64_t n_heads, int64_t idx_dim) {
    const double scale = 1.0 / std::sqrt(double(idx_dim * n_heads));
    std::vector<double> out(size_t(n_tokens * max_cells), 0.0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t vis = std::min<int64_t>(int64_t(cells[size_t(t)]) + 1, max_cells);
        for (int64_t b = 0; b < vis; ++b) {
            double s = 0.0;
            for (int64_t h = 0; h < n_heads; ++h) {
                double dot = 0.0;
                for (int64_t d = 0; d < idx_dim; ++d)
                    dot += double(q[size_t((t * n_heads + h) * idx_dim + d)]) *
                           double(f16_roundtrip(f16_bits(keys[size_t(b * idx_dim + d)])));
                s += double(weights[size_t(t * n_heads + h)]) * std::max(dot, 0.0);
            }
            out[size_t(t * max_cells + b)] = s * scale;
        }
    }
    return out;
}

std::vector<int32_t> reference_topk(const std::vector<double>& scores, const std::vector<int32_t>& cells,
                                    int64_t t, int64_t max_cells, int64_t top_k) {
    const int64_t vis = std::min<int64_t>(int64_t(cells[size_t(t)]) + 1, max_cells);
    std::vector<int32_t> idx(static_cast<size_t>(vis));
    for (int64_t b = 0; b < vis; ++b)
        idx[size_t(b)] = int32_t(b);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const double sa = scores[size_t(t * max_cells + a)];
        const double sb = scores[size_t(t * max_cells + b)];
        if (sa != sb)
            return sa > sb;
        return a < b;
    });
    const int64_t keep = std::min<int64_t>(top_k, vis);
    idx.resize(static_cast<size_t>(keep));
    std::sort(idx.begin(), idx.end());
    return idx;
}

} // namespace

TEST_CASE("DSA kernels handle zero tokens") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::dsa_append_kv(nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f, nullptr, nullptr, nullptr, 1, nullptr,
                           128, nullptr, 128, nullptr, 128, 0, 64, 1, 256, 128, stream.get());
    kernels::dsa_indexer_score(nullptr, nullptr, nullptr, 128, nullptr, nullptr, nullptr, 1, nullptr, 0, 64, 64, 4,
                               128, stream.get());
    kernels::dsa_indexer_select(nullptr, nullptr, nullptr, 128, nullptr, nullptr, nullptr, 1, nullptr, nullptr, 0,
                                8192, 64, 4, 128, 2048, {}, stream.get());
    kernels::dsa_attend_sparse(nullptr, nullptr, 128, nullptr, 128, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0,
                               1, 64, 16, 1, 256, 0.0f, {}, stream.get());
    stream.sync();
}

TEST_CASE("dsa_append_kv writes paged K/V and LayerNorm'ed F16 indexer keys") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 4;
    constexpr int64_t n_pages = 4;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 8;
    constexpr int64_t idx_dim = 16;
    constexpr int64_t T = 12; // 2 sequences x 6 cells
    const std::vector<int32_t> pt{1, 0, 3, 2};
    const std::vector<int32_t> cells{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
    const std::vector<int32_t> seq_ids{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    auto k = random_range(size_t(T * n_kv_heads * head_dim), 301, -1.0f, 1.0f);
    auto v = random_range(size_t(T * n_kv_heads * head_dim), 302, -1.0f, 1.0f);
    auto idx_k = random_range(size_t(T * idx_dim), 303, -1.0f, 1.0f);
    auto w = random_range(size_t(idx_dim), 304, -1.0f, 1.0f);
    auto b = random_range(size_t(idx_dim), 305, -1.0f, 1.0f);
    const float eps = 1e-5f;

    const int64_t k_stride = page_tokens * n_kv_heads * head_dim;
    const int64_t raw_stride = page_tokens * idx_dim;
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_ik = upload(idx_k, stream);
    auto d_w = upload(w, stream);
    auto d_b = upload(b, stream);
    auto d_pt = upload(pt, stream);
    auto d_cells = upload(cells, stream);
    auto d_seqs = upload(seq_ids, stream);
    auto d_kc = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_stride) * sizeof(uint16_t)));
    auto d_vc = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_stride) * sizeof(uint16_t)));
    auto d_raw = must(gpu::DeviceBuffer::create(0, size_t(n_pages * raw_stride) * sizeof(uint16_t)));
    kernels::dsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik.data()),
                           as<float>(d_w.data()), as<float>(d_b.data()), eps, as<int32_t>(d_cells.data()),
                           as<int32_t>(d_seqs.data()), as<int32_t>(d_pt.data()), 2, d_kc.data(),
                           int64_t(k_stride) * sizeof(uint16_t), d_vc.data(), int64_t(k_stride) * sizeof(uint16_t),
                           as<uint16_t>(d_raw.data()), raw_stride, T, page_tokens, n_kv_heads, head_dim, idx_dim,
                           stream.get());
    const auto got_k = download<uint16_t>(d_kc, size_t(n_pages * k_stride), stream);
    const auto got_v = download<uint16_t>(d_vc, size_t(n_pages * k_stride), stream);
    const auto got_raw = download<uint16_t>(d_raw, size_t(n_pages * raw_stride), stream);

    for (int64_t t = 0; t < T; ++t) {
        const int64_t pp = pt.at(size_t(seq_ids[size_t(t)] * 2 + cells[size_t(t)] / page_tokens));
        const int64_t off = cells[size_t(t)] % page_tokens;
        for (int64_t d = 0; d < n_kv_heads * head_dim; ++d) {
            CHECK(got_k[size_t(pp * k_stride + off * n_kv_heads * head_dim + d)] ==
                  f16_bits(k[size_t(t * n_kv_heads * head_dim + d)]));
            CHECK(got_v[size_t(pp * k_stride + off * n_kv_heads * head_dim + d)] ==
                  f16_bits(v[size_t(t * n_kv_heads * head_dim + d)]));
        }
        // LayerNorm reference.
        double mean = 0.0;
        for (int64_t d = 0; d < idx_dim; ++d)
            mean += double(idx_k[size_t(t * idx_dim + d)]);
        mean /= double(idx_dim);
        double var = 0.0;
        for (int64_t d = 0; d < idx_dim; ++d) {
            const double diff = double(idx_k[size_t(t * idx_dim + d)]) - mean;
            var += diff * diff;
        }
        var /= double(idx_dim);
        const double rstd = 1.0 / std::sqrt(var + double(eps));
        for (int64_t d = 0; d < idx_dim; ++d) {
            const float ref = float((double(idx_k[size_t(t * idx_dim + d)]) - mean) * rstd * w[size_t(d)] +
                                    b[size_t(d)]);
            const float got = f16_roundtrip(got_raw[size_t(pp * raw_stride + off * idx_dim + d)]);
            CHECK(std::abs(got - f16_value(ref)) <= 2e-3f * std::max(1.0f, std::abs(ref)));
        }
    }
}

TEST_CASE("dsa_indexer_score matches weighted reference and leaves invisible cells untouched") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_pages = 2;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t n_heads = 4;
    constexpr int64_t T = 7;
    constexpr int64_t max_cells = 128;
    const std::vector<int32_t> pt{1, 0};
    const std::vector<int32_t> cells{0, 1, 5, 63, 64, 70, 120};
    auto keys = random_range(size_t(max_cells * idx_dim), 321, -1.0f, 1.0f);
    auto q = random_range(size_t(T * n_heads * idx_dim), 322, -1.0f, 1.0f);
    auto weights = random_range(size_t(T * n_heads), 323, -1.0f, 1.0f);

    RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
    for (int64_t b = 0; b < max_cells; ++b) {
        // Put context cell b's key at its paged location.
        const int64_t pp = pt[size_t(b / page_tokens)];
        const int64_t off = b % page_tokens;
        for (int64_t d = 0; d < idx_dim; ++d)
            raw.host[size_t(pp * raw.page_stride + off * idx_dim + d)] = f16_bits(keys[size_t(b * idx_dim + d)]);
    }
    raw.commit(stream);

    auto d_q = upload(q, stream);
    auto d_w = upload(weights, stream);
    auto d_pt = upload(pt, stream);
    auto d_cells = upload(cells, stream);
    std::vector<float> init_scores(size_t(T * max_cells), 12345.0f);
    auto d_scores = upload(init_scores, stream);
    kernels::dsa_indexer_score(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                               as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                               as<float>(d_scores.data()), T, max_cells, page_tokens, n_heads, idx_dim, stream.get());
    const auto got = download<float>(d_scores, init_scores.size(), stream);
    const auto ref = reference_scores(q, weights, keys, cells, T, max_cells, n_heads, idx_dim);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t vis = cells[size_t(t)] + 1;
        for (int64_t b = 0; b < max_cells; ++b) {
            const size_t i = size_t(t * max_cells + b);
            if (b < vis) {
                CHECK(std::abs(double(got[i]) - ref[i]) <= 2e-4 * std::max(1.0, std::abs(ref[i])));
            } else {
                CHECK(got[i] == 12345.0f);
            }
        }
    }
}

TEST_CASE("dsa_indexer_select fast path, exact deterministic top-k, ties and negative scores") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t idx_dim = 8;
    constexpr int64_t n_heads = 1;

    auto run_select = [&](int64_t page_tokens, int64_t n_pages, int64_t max_context, int64_t top_k,
                          const std::vector<int32_t>& pt, const std::vector<int32_t>& cells,
                          const std::vector<int32_t>& seq_ids, const std::vector<float>& keys,
                          const std::vector<float>& q_first, const std::vector<float>& weights) {
        RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
        const int64_t n_cells = int64_t(keys.size() / idx_dim);
        for (int64_t b = 0; b < n_cells; ++b) {
            const int32_t seq = seq_ids.empty() ? 0 : seq_ids[size_t(b)];
            (void)seq;
            const int64_t pp = pt[size_t(b / page_tokens)];
            const int64_t off = b % page_tokens;
            for (int64_t d = 0; d < idx_dim; ++d)
                raw.host[size_t(pp * raw.page_stride + off * idx_dim + d)] = f16_bits(keys[size_t(b * idx_dim + d)]);
        }
        raw.commit(stream);

        const int64_t T = int64_t(cells.size());
        std::vector<float> q(size_t(T * n_heads * idx_dim), 0.0f);
        for (int64_t t = 0; t < T; ++t)
            q[size_t(t * idx_dim)] = q_first[size_t(t)];
        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_pt = upload(pt, stream);
        auto d_cells = upload(cells, stream);
        auto d_seqs = upload(seq_ids, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), seq_ids.empty() ? nullptr : as<int32_t>(d_seqs.data()),
                                    as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel.data()),
                                    as<int32_t>(d_cnt.data()), T, max_context, page_tokens, n_heads, idx_dim, top_k,
                                    {}, stream.get());
        return std::make_pair(download<int32_t>(d_sel, size_t(T * top_k), stream),
                              download<int32_t>(d_cnt, size_t(T), stream));
    };

    // Fast path: max_context <= top_k emits 0..cell directly without scoring.
    {
        std::vector<float> keys(size_t(16 * idx_dim), 0.0f);
        const auto [sel, cnt] = run_select(16, 1, 16, 16, {0}, {10, 15}, {}, keys, {1.0f, 1.0f}, {1.0f, 1.0f});
        CHECK(cnt == std::vector<int32_t>{11, 16});
        for (int32_t i = 0; i < 11; ++i)
            CHECK(sel[size_t(i)] == i);
        CHECK(sel[11] == -1);
        for (int32_t i = 0; i < 16; ++i)
            CHECK(sel[size_t(16 + i)] == i);
    }

    // Exact top-k on monotonic synthetic scores + negative-weight ordering.
    {
        constexpr int64_t ctx = 64;
        std::vector<float> keys(size_t(ctx * idx_dim), 0.0f);
        for (int64_t b = 0; b < ctx; ++b)
            keys[size_t(b * idx_dim)] = float(32 - b); // strictly decreasing with cell index
        const std::vector<int32_t> cells{31, 20, 40};
        const std::vector<float> qf{1.0f, 1.0f, 1.0f};
        const std::vector<float> w{1.0f, 1.0f, -1.0f};
        const auto [sel, cnt] = run_select(64, 1, 128, 8, {0}, cells, {}, keys, qf, w);
        // Positive weight: highest keys are lowest cell indices 0..7 / 0..7.
        for (int32_t i = 0; i < 8; ++i) {
            CHECK(sel[size_t(i)] == i);
            CHECK(sel[size_t(8 + i)] == i);
        }
        // Negative weight on token 2: cells 0..31 score -(32-b) < 0; cells 32..40 have non-positive keys and
        // score 0, so the top 8 are the lowest tied indices 32..39.
        std::vector<int32_t> expect;
        for (int32_t b = 32; b <= 39; ++b)
            expect.push_back(b);
        CHECK(std::vector<int32_t>(sel.begin() + 16, sel.begin() + 24) == expect);
        CHECK(cnt == std::vector<int32_t>{8, 8, 8});
    }

    // Exact ties at the cutoff keep the lowest cell indices (all zero weights -> identical scores).
    {
        constexpr int64_t ctx = 64;
        std::vector<float> keys(size_t(ctx * idx_dim), 0.0f);
        const std::vector<float> qf{1.0f, 1.0f};
        const std::vector<float> w{0.0f, 0.0f};
        const auto [sel, cnt] = run_select(64, 1, 128, 8, {0}, {40, 7}, {}, keys, qf, w);
        CHECK(cnt == std::vector<int32_t>{8, 8});
        for (int32_t t = 0; t < 2; ++t)
            for (int32_t i = 0; i < 8; ++i)
                CHECK(sel[size_t(t * 8 + i)] == i);
    }

    // Repeat selection is deterministic and independent of any workspace payload.
    {
        constexpr int64_t ctx = 64;
        std::vector<float> keys(size_t(ctx * idx_dim), 0.0f);
        for (int64_t b = 0; b < ctx; ++b)
            keys[size_t(b * idx_dim)] = float((b * 7) % 13);
        const std::vector<int32_t> cells{20, 31, 45, 55, 63};
        const std::vector<float> qf(5, 1.0f), w(5, 1.0f);
        const auto full = run_select(64, 1, 128, 8, {0}, cells, {}, keys, qf, w);
        const auto repeat = run_select(64, 1, 128, 8, {0}, cells, {}, keys, qf, w);
        CHECK(full == repeat);
        std::vector<double> sc(5 * 128, 0.0);
        for (int64_t t = 0; t < 5; ++t)
            for (int64_t b = 0; b <= cells[size_t(t)]; ++b)
                sc[size_t(t * 128 + b)] = double(f16_value(float((b * 7) % 13))) / std::sqrt(8.0);
        for (int64_t t = 0; t < 5; ++t) {
            const auto ref = reference_topk(sc, cells, t, 128, 8);
            CHECK(std::vector<int32_t>(full.first.begin() + t * 8, full.first.begin() + (t + 1) * 8) == ref);
            CHECK(full.second[size_t(t)] == int32_t(ref.size()));
        }
    }

    // top-2048 threshold: cells <= 2047 take the in-kernel fast path; cell 2048 selects 2048 of 2049 tokens
    // deterministically (all-equal scores keep 0..2047).
    {
        constexpr int64_t ctx = 4096;
        constexpr int64_t top_k = 2048;
        const int64_t page_tokens = 64;
        const int64_t n_pages = ctx / page_tokens;
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t(p);
        std::vector<float> keys(size_t(ctx * idx_dim), 0.0f);
        const std::vector<int32_t> cells{100, 2047, 2048};
        const std::vector<float> qf(3, 1.0f), w(3, 0.0f);
        const auto [sel, cnt] = run_select(page_tokens, n_pages, ctx, top_k, pt, cells, {}, keys, qf, w);
        CHECK(cnt == std::vector<int32_t>{101, 2048, 2048});
        CHECK(sel[100] == 100);
        CHECK(sel[101] == -1);
        CHECK(sel[size_t(top_k - 1)] == -1); // token 0 pads slots after its 101 visible cells
        CHECK(sel[size_t(top_k)] == 0);      // token 1 starts at row 1
        CHECK(sel[size_t(2 * top_k - 1)] == top_k - 1);
        CHECK(sel[size_t(2 * top_k)] == 0); // token 2 starts at row 2
        CHECK(sel[size_t(3 * top_k - 1)] == top_k - 1);
    }
}

TEST_CASE("dsa sparse MQA attention (16 Q / 1 KV x 256) matches fp64 causal reference") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_q_heads = 16;
    constexpr int64_t n_kv_heads = 1;
    constexpr int64_t head_dim = 256;
    constexpr int64_t T = 2;
    constexpr int64_t max_context = 16;
    constexpr int64_t top_k = 16;
    const std::vector<int32_t> cells{10, 14};

    const auto q = random_range(size_t(T * n_q_heads * head_dim), 341, -1.0f, 1.0f);
    auto k = random_range(size_t(max_context * n_kv_heads * head_dim), 342, -1.0f, 1.0f);
    auto v = random_range(size_t(max_context * n_kv_heads * head_dim), 343, -1.0f, 1.0f);
    std::vector<uint16_t> k_cache(size_t(page_tokens * n_kv_heads * head_dim));
    std::vector<uint16_t> v_cache(k_cache.size());
    for (int64_t b = 0; b < max_context; ++b) {
        for (int64_t d = 0; d < n_kv_heads * head_dim; ++d) {
            k_cache[size_t(b * n_kv_heads * head_dim + d)] = f16_bits(k[size_t(b * n_kv_heads * head_dim + d)]);
            v_cache[size_t(b * n_kv_heads * head_dim + d)] = f16_bits(v[size_t(b * n_kv_heads * head_dim + d)]);
        }
    }
    auto d_kc = upload(k_cache, stream);
    auto d_vc = upload(v_cache, stream);
    auto d_q = upload(q, stream);
    auto d_pt = upload(std::vector<int32_t>{0}, stream);
    // Fast-path selection (max_context == top_k) gives the full causal span 0..cell, padded to top_k.
    std::vector<int32_t> sel_pos(size_t(T * top_k), -1), sel_cnt(T);
    for (int64_t t = 0; t < T; ++t) {
        sel_cnt[size_t(t)] = int32_t(cells[size_t(t)] + 1);
        for (int32_t b = 0; b <= cells[size_t(t)]; ++b)
            sel_pos[size_t(t * top_k + b)] = b;
    }
    auto d_sel = upload(sel_pos, stream);
    auto d_cnt = upload(sel_cnt, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * head_dim) * sizeof(float)));
    const size_t ws_bytes = kernels::dsa_attend_workspace_bytes(T, n_q_heads, n_kv_heads, head_dim, top_k);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    const int64_t k_page_stride_bytes = page_tokens * n_kv_heads * head_dim * int64_t(sizeof(uint16_t));
    kernels::dsa_attend_sparse(as<float>(d_q.data()), d_kc.data(), k_page_stride_bytes, d_vc.data(),
                               k_page_stride_bytes, as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), nullptr,
                               as<int32_t>(d_pt.data()), 1, as<float>(d_out.data()), T, top_k, page_tokens,
                               n_q_heads, n_kv_heads, head_dim, 0.0f, {d_ws.data(), ws_bytes}, stream.get());
    const auto got = download<float>(d_out, size_t(T * n_q_heads * head_dim), stream);

    // CPU fp64 causal attention over the selected cells with F16-rounded K/V.
    const double scale = 1.0 / std::sqrt(double(head_dim));
    std::vector<float> ref(got.size(), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t cnt = cells[size_t(t)] + 1;
        for (int64_t qh = 0; qh < n_q_heads; ++qh) {
            std::vector<double> scores(static_cast<size_t>(cnt));
            double mx = -1e300;
            for (int64_t i = 0; i < cnt; ++i) {
                const float* qp = q.data() + (t * n_q_heads + qh) * head_dim;
                double dot = 0.0;
                for (int64_t d = 0; d < head_dim; ++d)
                    dot += double(qp[d]) * double(f16_roundtrip(k_cache[size_t(i * head_dim + d)]));
                scores[size_t(i)] = dot * scale;
                mx = std::max(mx, scores[size_t(i)]);
            }
            double sum = 0.0;
            std::vector<double> acc(static_cast<size_t>(head_dim), 0.0);
            for (int64_t i = 0; i < cnt; ++i) {
                const double p = std::exp(scores[size_t(i)] - mx);
                sum += p;
                for (int64_t d = 0; d < head_dim; ++d)
                    acc[size_t(d)] += p * double(f16_roundtrip(v_cache[size_t(i * head_dim + d)]));
            }
            for (int64_t d = 0; d < head_dim; ++d)
                ref[size_t((t * n_q_heads + qh) * head_dim + d)] = float(acc[size_t(d)] / sum);
        }
    }
    const Metrics m = compare(got, ref);
    CAPTURE(m.rel_rms);
    CAPTURE(m.max_abs);
    CHECK(m.rel_rms < 2e-5);
    CHECK(m.max_abs < 5e-4);
}


TEST_CASE("dsa_indexer_score handles mixed sequences, padded dims and fewer than four heads") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 8;
    constexpr int64_t pages_per_seq = 4;
    constexpr int64_t n_pages = 2 * pages_per_seq;
    constexpr int64_t idx_dim = 12; // not a multiple of 8: exercises the scalar key-load path
    constexpr int64_t n_heads = 3;
    constexpr int64_t T = 5;
    constexpr int64_t max_cells = 40;
    constexpr int64_t n_cells = pages_per_seq * page_tokens; // 32
    const std::vector<int32_t> pt{5, 2, 7, 1, 0, 6, 4, 3};
    const std::vector<int32_t> cells{10, 30, 5, 12, 25};
    const std::vector<int32_t> seq_ids{0, 0, 0, 1, 1};

    auto keys = random_range(size_t(2 * n_cells * idx_dim), 801, -1.0f, 1.0f);
    auto q = random_range(size_t(T * n_heads * idx_dim), 802, -1.0f, 1.0f);
    auto weights = random_range(size_t(T * n_heads), 803, -1.0f, 1.0f);

    std::vector<uint16_t> raw(size_t(n_pages * page_tokens * idx_dim), 0);
    for (int64_t s = 0; s < 2; ++s) {
        for (int64_t b = 0; b < n_cells; ++b) {
            const int64_t pp = pt[size_t(s * pages_per_seq + b / page_tokens)];
            const int64_t off = b % page_tokens;
            for (int64_t d = 0; d < idx_dim; ++d)
                raw[size_t((pp * page_tokens + off) * idx_dim + d)] =
                    f16_bits(keys[size_t((s * n_cells + b) * idx_dim + d)]);
        }
    }
    auto d_raw = upload(raw, stream);
    auto d_q = upload(q, stream);
    auto d_w = upload(weights, stream);
    auto d_pt = upload(pt, stream);
    auto d_cells = upload(cells, stream);
    auto d_seqs = upload(seq_ids, stream);
    std::vector<float> init_scores(size_t(T * max_cells), 54321.0f);
    auto d_scores = upload(init_scores, stream);
    kernels::dsa_indexer_score(as<float>(d_q.data()), as<float>(d_w.data()), as<uint16_t>(d_raw.data()),
                               page_tokens * idx_dim, as<int32_t>(d_cells.data()), as<int32_t>(d_seqs.data()),
                               as<int32_t>(d_pt.data()), pages_per_seq, as<float>(d_scores.data()), T, max_cells,
                               page_tokens, n_heads, idx_dim, stream.get());
    const auto got = download<float>(d_scores, init_scores.size(), stream);

    const double scale = 1.0 / std::sqrt(double(idx_dim * n_heads));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t s = seq_ids[size_t(t)];
        const int64_t vis = std::min<int64_t>(int64_t(cells[size_t(t)]) + 1, max_cells);
        for (int64_t b = 0; b < max_cells; ++b) {
            const size_t i = size_t(t * max_cells + b);
            if (b >= vis) {
                CHECK(got[i] == 54321.0f);
                continue;
            }
            double ref = 0.0;
            for (int64_t h = 0; h < n_heads; ++h) {
                double dot = 0.0;
                for (int64_t d = 0; d < idx_dim; ++d)
                    dot += double(q[size_t((t * n_heads + h) * idx_dim + d)]) *
                           double(f16_roundtrip(f16_bits(keys[size_t((s * n_cells + b) * idx_dim + d)])));
                ref += double(weights[size_t(t * n_heads + h)]) * std::max(dot, 0.0);
            }
            ref *= scale;
            CHECK(std::abs(double(got[i]) - ref) <= 3e-4 * std::max(1.0, std::abs(ref)));
        }
    }
}

TEST_CASE("dsa_indexer_select mixed-sequence tie-heavy exact top-k with non-power-of-two top_k") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 16;
    constexpr int64_t pages_per_seq = 32;
    constexpr int64_t n_pages = 2 * pages_per_seq;
    constexpr int64_t idx_dim = 8;
    constexpr int64_t n_heads = 1;
    constexpr int64_t max_context = 512;
    constexpr int64_t top_k = 19; // non-power-of-two
    constexpr int64_t T = 6;
    const std::vector<int32_t> cells{300, 200, 511, 37, 510, 79};
    const std::vector<int32_t> seq_ids{0, 1, 0, 1, 0, 1};

    std::vector<int32_t> pt(size_t(2 * pages_per_seq));
    for (int64_t s = 0; s < 2; ++s)
        for (int64_t p = 0; p < pages_per_seq; ++p)
            pt[size_t(s * pages_per_seq + p)] = int32_t((p * 7 + s * 3) % pages_per_seq + s * pages_per_seq);

    RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
    std::vector<float> key_vals(size_t(2 * max_context * idx_dim), 0.0f);
    for (int64_t s = 0; s < 2; ++s) {
        for (int64_t b = 0; b < max_context; ++b) {
            const float v = float(((b * 7 + s * 3) % 11));
            key_vals[size_t((s * max_context + b) * idx_dim)] = v;
            const int64_t pp = pt[size_t(s * pages_per_seq + b / page_tokens)];
            const int64_t off = b % page_tokens;
            for (int64_t d = 0; d < idx_dim; ++d)
                raw.host[size_t((pp * page_tokens + off) * idx_dim + d)] = f16_bits(d == 0 ? v : 0.0f);
        }
    }
    raw.commit(stream);

    std::vector<float> q(size_t(T * n_heads * idx_dim), 0.0f);
    for (int64_t t = 0; t < T; ++t)
        q[size_t(t * idx_dim)] = 1.0f;
    const std::vector<float> weights(size_t(T * n_heads), 1.0f);
    auto d_q = upload(q, stream);
    auto d_w = upload(weights, stream);
    auto d_pt = upload(pt, stream);
    auto d_cells = upload(cells, stream);
    auto d_seqs = upload(seq_ids, stream);
    auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
    auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
    kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                as<int32_t>(d_cells.data()), as<int32_t>(d_seqs.data()), as<int32_t>(d_pt.data()),
                                pages_per_seq, as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), T, max_context,
                                page_tokens, n_heads, idx_dim, top_k, {}, stream.get());
    const auto sel = download<int32_t>(d_sel, size_t(T * top_k), stream);
    const auto cnt = download<int32_t>(d_cnt, size_t(T), stream);

    const double scale = 1.0 / std::sqrt(double(idx_dim * n_heads));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t s = seq_ids[size_t(t)];
        const int64_t vis = std::min<int64_t>(int64_t(cells[size_t(t)]) + 1, max_context);
        std::vector<double> scores(size_t(max_context), 0.0);
        for (int64_t b = 0; b < vis; ++b)
            scores[size_t(b)] =
                double(f16_roundtrip(f16_bits(key_vals[size_t((s * max_context + b) * idx_dim)]))) * scale;
        const auto expect = reference_topk(scores, {int32_t(vis - 1)}, 0, max_context, top_k);
        CHECK(cnt[size_t(t)] == int32_t(expect.size()));
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t got = sel[size_t(t * top_k + j)];
            CHECK(got == (j < int64_t(expect.size()) ? expect[size_t(j)] : -1));
        }
    }
}

TEST_CASE("dsa_indexer_select handles exact cutoff ties over full-width contexts") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const auto run_tie = [&](int64_t ctx, int64_t top_k, const std::vector<int32_t>& cells,
                             const std::vector<float>& keys_first) {
        constexpr int64_t idx_dim = 8;
        constexpr int64_t page_tokens = 64;
        const int64_t n_pages = (ctx + page_tokens - 1) / page_tokens;
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t(p);
        RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
        for (int64_t b = 0; b < ctx; ++b) {
            const int64_t pp = pt[size_t(b / page_tokens)];
            const int64_t off = b % page_tokens;
            raw.host[size_t((pp * page_tokens + off) * idx_dim)] = f16_bits(keys_first[size_t(b)]);
        }
        raw.commit(stream);
        const int64_t T = int64_t(cells.size());
        std::vector<float> q(size_t(T * idx_dim), 0.0f);
        for (int64_t t = 0; t < T; ++t)
            q[size_t(t * idx_dim)] = 1.0f;
        const std::vector<float> weights(size_t(T), 1.0f);
        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_pt = upload(pt, stream);
        auto d_cells = upload(cells, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), T, ctx, page_tokens, 1,
                                    idx_dim, top_k, {}, stream.get());
        const auto sel = download<int32_t>(d_sel, size_t(T * top_k), stream);
        const auto cnt = download<int32_t>(d_cnt, size_t(T), stream);
        const double scale = 1.0 / std::sqrt(double(idx_dim));
        for (int64_t t = 0; t < T; ++t) {
            const int64_t vis = std::min<int64_t>(int64_t(cells[size_t(t)]) + 1, ctx);
            std::vector<double> scores(size_t(ctx), 0.0);
            for (int64_t b = 0; b < vis; ++b)
                scores[size_t(b)] = double(f16_value(keys_first[size_t(b)])) * scale;
            const auto expect = reference_topk(scores, {int32_t(vis - 1)}, 0, ctx, top_k);
            CHECK(cnt[size_t(t)] == int32_t(expect.size()));
            for (int64_t j = 0; j < top_k; ++j)
                CHECK(sel[size_t(t * top_k + j)] == (j < int64_t(expect.size()) ? expect[size_t(j)] : -1));
        }
    };

    {
        constexpr int64_t ctx = 3000;
        std::vector<float> keys(static_cast<size_t>(ctx));
        for (int64_t b = 0; b < ctx; ++b)
            keys[size_t(b)] = float((b % 5 == 0) ? 3 : ((b % 3 == 0) ? 2 : 1));
        run_tie(ctx, 128, {2999, 1000, 1234}, keys);
    }
    {
        constexpr int64_t ctx = 4096;
        constexpr int64_t top_k = 2048;
        const int64_t n_pages = ctx / 64;
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t(p);
        RawKeys raw = RawKeys::create(n_pages, 64, 8);
        const std::vector<float> weights{0.0f};
        const std::vector<float> q{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<int32_t> cells{4095};
        raw.commit(stream);
        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_pt = upload(pt, stream);
        auto d_cells = upload(cells, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        const size_t sel_ws_bytes = kernels::dsa_indexer_select_workspace_bytes(ctx);
        auto d_sel_ws = must(gpu::DeviceBuffer::create(0, sel_ws_bytes));
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), 1, ctx, 64, 1, 8, top_k,
                                    {d_sel_ws.data(), sel_ws_bytes}, stream.get());
        const auto sel = download<int32_t>(d_sel, size_t(top_k), stream);
        const auto cnt = download<int32_t>(d_cnt, 1, stream);
        CHECK(cnt[0] == int32_t(top_k));
        for (int64_t j = 0; j < top_k; ++j)
            CHECK(sel[size_t(j)] == int32_t(j));
    }
}

TEST_CASE("dsa_indexer_select_range, tp pack and tp merge match full selection exactly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 16;
    constexpr int64_t max_context = 512;
    constexpr int64_t top_k = 37;
    constexpr int64_t idx_dim = 8;
    const int64_t n_pages = max_context / page_tokens;
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 5 + 1) % n_pages);
    RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
    for (int64_t b = 0; b < max_context; ++b) {
        const float v = float((b * 13) % 97);
        const int64_t pp = pt[size_t(b / page_tokens)];
        const int64_t off = b % page_tokens;
        raw.host[size_t((pp * page_tokens + off) * idx_dim)] = f16_bits(v);
    }
    raw.commit(stream);
    const std::vector<int32_t> cells{500};
    std::vector<float> q(size_t(idx_dim), 0.0f);
    q[0] = 1.0f;
    const std::vector<float> weights{1.0f};
    auto d_q = upload(q, stream);
    auto d_w = upload(weights, stream);
    auto d_pt = upload(pt, stream);
    auto d_cells = upload(cells, stream);
    auto d_sel_full = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt_full = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    const size_t full_ws_bytes = kernels::dsa_indexer_select_workspace_bytes(max_context);
    auto d_full_ws = must(gpu::DeviceBuffer::create(0, full_ws_bytes));
    const kernels::Workspace full_ws{d_full_ws.data(), full_ws_bytes};
    kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<int32_t>(d_sel_full.data()), as<int32_t>(d_cnt_full.data()), 1, max_context,
                                page_tokens, 1, idx_dim, top_k, full_ws, stream.get());
    const auto full_sel = download<int32_t>(d_sel_full, size_t(top_k), stream);
    const auto full_cnt = download<int32_t>(d_cnt_full, 1, stream);

    const int64_t mid = max_context / 2;
    auto d_sel0 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_sel1 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_sc0 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));
    auto d_sc1 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));
    auto d_cnt0 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_cnt1 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                      as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                      as<int32_t>(d_sel0.data()), as<float>(d_sc0.data()),
                                      as<int32_t>(d_cnt0.data()), 1, max_context, page_tokens, 1, idx_dim, top_k, 0,
                                      mid, full_ws, stream.get());
    kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                      as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                      as<int32_t>(d_sel1.data()), as<float>(d_sc1.data()),
                                      as<int32_t>(d_cnt1.data()), 1, max_context, page_tokens, 1, idx_dim, top_k, mid,
                                      max_context, full_ws, stream.get());
    const auto sel0 = download<int32_t>(d_sel0, size_t(top_k), stream);
    const auto sel1 = download<int32_t>(d_sel1, size_t(top_k), stream);
    const auto sc0 = download<float>(d_sc0, size_t(top_k), stream);
    const auto sc1 = download<float>(d_sc1, size_t(top_k), stream);
    const auto cnt0 = download<int32_t>(d_cnt0, 1, stream);
    const auto cnt1 = download<int32_t>(d_cnt1, 1, stream);

    struct Cand {
        int32_t cell;
        float score;
    };
    std::vector<Cand> cands;
    for (int64_t j = 0; j < cnt0[0]; ++j)
        cands.push_back({sel0[size_t(j)], sc0[size_t(j)]});
    for (int64_t j = 0; j < cnt1[0]; ++j)
        cands.push_back({sel1[size_t(j)], sc1[size_t(j)]});
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score)
            return a.score > b.score;
        return a.cell < b.cell;
    });
    if (int64_t(cands.size()) > top_k)
        cands.resize(size_t(top_k));
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.cell < b.cell; });
    std::vector<int32_t> merged;
    for (const Cand& c : cands)
        merged.push_back(c.cell);
    CHECK(merged == std::vector<int32_t>(full_sel.begin(), full_sel.begin() + full_cnt[0]));

    const size_t ws_bytes = kernels::dsa_indexer_tp_merge_workspace_bytes(top_k);
    REQUIRE(ws_bytes >= size_t(4 * top_k) * sizeof(float));
    std::vector<float> ws_host(4 * size_t(top_k), 0.0f);
    for (int64_t j = 0; j < cnt0[0]; ++j) {
        ws_host[size_t(j)] = float(sel0[size_t(j)] + 1);
        ws_host[size_t(2 * top_k + j)] = sc0[size_t(j)];
    }
    for (int64_t j = 0; j < cnt1[0]; ++j) {
        ws_host[size_t(top_k + j)] = float(sel1[size_t(j)] + 1);
        ws_host[size_t(3 * top_k + j)] = sc1[size_t(j)];
    }
    auto d_ws = upload(ws_host, stream);
    auto d_merge_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_merge_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    kernels::dsa_indexer_tp_merge(as<float>(d_ws.data()), top_k, as<int32_t>(d_merge_sel.data()),
                                  as<int32_t>(d_merge_cnt.data()), stream.get());
    CHECK(download<int32_t>(d_merge_sel, size_t(top_k), stream) == full_sel);
    CHECK(download<int32_t>(d_merge_cnt, 1, stream) == full_cnt);

    std::vector<float> pack_host(4 * size_t(top_k), 7.0f);
    for (int64_t j = 0; j < top_k; ++j)
        pack_host[size_t(2 * top_k + j)] = sc0[size_t(j)];
    auto d_pack = upload(pack_host, stream);
    auto d_local_sel = upload(sel0, stream);
    kernels::dsa_indexer_tp_pack(as<float>(d_pack.data()), as<int32_t>(d_local_sel.data()), top_k, 0, stream.get());
    const auto packed = download<float>(d_pack, 4 * size_t(top_k), stream);
    for (int64_t j = 0; j < top_k; ++j) {
        CHECK(packed[size_t(j)] == (sel0[size_t(j)] >= 0 ? float(sel0[size_t(j)] + 1) : 0.0f));
        CHECK(packed[size_t(top_k + j)] == 0.0f);
        CHECK(packed[size_t(3 * top_k + j)] == 0.0f);
        CHECK(packed[size_t(2 * top_k + j)] == sc0[size_t(j)]);
    }

    // Unused local slots must not send stale workspace scores (including NaNs) through all_reduce.
    {
        constexpr int64_t small_k = 5;
        const std::vector<int32_t> local_sel{3, -1, 1, -1, 0};
        std::vector<float> host(4 * size_t(small_k), 7.0f);
        host[size_t(2 * small_k + 0)] = 1.5f;
        host[size_t(2 * small_k + 1)] = std::numeric_limits<float>::quiet_NaN();
        host[size_t(2 * small_k + 2)] = 2.5f;
        host[size_t(2 * small_k + 3)] = std::numeric_limits<float>::quiet_NaN();
        host[size_t(2 * small_k + 4)] = 3.5f;
        auto d_small_pack = upload(host, stream);
        auto d_small_sel = upload(local_sel, stream);
        kernels::dsa_indexer_tp_pack(as<float>(d_small_pack.data()), as<int32_t>(d_small_sel.data()), small_k, 0,
                                     stream.get());
        const auto got = download<float>(d_small_pack, 4 * size_t(small_k), stream);
        for (int64_t j = 0; j < small_k; ++j) {
            const bool valid = local_sel[size_t(j)] >= 0;
            CHECK(got[size_t(j)] == (valid ? float(local_sel[size_t(j)] + 1) : 0.0f));
            CHECK(got[size_t(small_k + j)] == 0.0f);
            CHECK(got[size_t(3 * small_k + j)] == 0.0f);
            if (valid)
                CHECK(got[size_t(2 * small_k + j)] == host[size_t(2 * small_k + j)]);
            else
                CHECK(got[size_t(2 * small_k + j)] == 0.0f);
        }
    }
}

TEST_CASE("dsa_indexer_select long-context fallback, tp encode/decode and partial-range edge cases") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // max_cells > 65536 takes the radix cell-sort fallback rather than the shared bitset.
    {
        constexpr int64_t ctx = 70000;
        constexpr int64_t top_k = 8;
        constexpr int64_t idx_dim = 8;
        constexpr int64_t page_tokens = 64;
        const int64_t n_pages = (ctx + page_tokens - 1) / page_tokens;
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t(p);
        auto keys = random_range(size_t(ctx * idx_dim), 831, -1.0f, 1.0f);
        RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
        for (int64_t b = 0; b < ctx; ++b) {
            for (int64_t d = 0; d < idx_dim; ++d)
                raw.host[size_t((b / page_tokens) * raw.page_stride + (b % page_tokens) * idx_dim + d)] =
                    f16_bits(keys[size_t(b * idx_dim + d)]);
        }
        raw.commit(stream);
        const std::vector<int32_t> cells{ctx - 1};
        std::vector<float> q(size_t(idx_dim), 0.0f), weights{1.0f};
        q[0] = 1.0f;
        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_pt = upload(pt, stream);
        auto d_cells = upload(cells, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        const size_t ctx_ws_bytes = kernels::dsa_indexer_select_workspace_bytes(ctx);
        auto d_ctx_ws = must(gpu::DeviceBuffer::create(0, ctx_ws_bytes));
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), 1, ctx, page_tokens, 1,
                                    idx_dim, top_k, {d_ctx_ws.data(), ctx_ws_bytes}, stream.get());
        const auto sel = download<int32_t>(d_sel, size_t(top_k), stream);
        const auto cnt = download<int32_t>(d_cnt, 1, stream);
        std::vector<double> scores(size_t(ctx), 0.0);
        for (int64_t b = 0; b < ctx; ++b)
            scores[size_t(b)] =
                std::max(0.0, double(f16_value(keys[size_t(b * idx_dim)]))) / std::sqrt(double(idx_dim));
        const auto expect = reference_topk(scores, {int32_t(ctx - 1)}, 0, ctx, top_k);
        CHECK(cnt[0] == int32_t(expect.size()));
        for (int64_t j = 0; j < top_k; ++j)
            CHECK(sel[size_t(j)] == expect[size_t(j)]);
    }

    // TP encode/decode rank ownership, odd split, unused slots, and combined all-reduce result.
    {
        constexpr int64_t T = 3;
        constexpr int64_t top_k = 5;
        const std::vector<int32_t> local_sel{4, 0, -1, -1, -1, 7, 2, -1, -1, -1, 9, 3, 1, -1, -1};
        auto d_a = upload(local_sel, stream);
        auto d_b = upload(local_sel, stream);
        kernels::dsa_indexer_tp_encode_inplace(as<int32_t>(d_a.data()), T, top_k, 2, 0, stream.get());
        kernels::dsa_indexer_tp_encode_inplace(as<int32_t>(d_b.data()), T, top_k, 2, 1, stream.get());
        const auto ea = download<float>(d_a, size_t(T * top_k), stream);
        const auto eb = download<float>(d_b, size_t(T * top_k), stream);
        std::vector<float> combined(size_t(T * top_k));
        for (int64_t i = 0; i < T * top_k; ++i) {
            const bool row0 = i / top_k < 2;
            if (row0) {
                CHECK(ea[size_t(i)] == (local_sel[size_t(i)] >= 0 ? float(local_sel[size_t(i)] + 1) : 0.0f));
                CHECK(eb[size_t(i)] == 0.0f);
            } else {
                CHECK(ea[size_t(i)] == 0.0f);
                CHECK(eb[size_t(i)] == (local_sel[size_t(i)] >= 0 ? float(local_sel[size_t(i)] + 1) : 0.0f));
            }
            combined[size_t(i)] = ea[size_t(i)] + eb[size_t(i)];
        }
        auto d_comb = upload(combined, stream);
        auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        kernels::dsa_indexer_tp_decode_inplace(as<int32_t>(d_comb.data()), as<int32_t>(d_cnt.data()), T, top_k,
                                               stream.get());
        CHECK(download<int32_t>(d_comb, size_t(T * top_k), stream) == local_sel);
        CHECK(download<int32_t>(d_cnt, size_t(T), stream) == std::vector<int32_t>{2, 2, 3});
    }

    // Partial-range empty range, score path with n_tokens > 1, and ties straddling the split midpoint.
    {
        constexpr int64_t page_tokens = 16;
        constexpr int64_t max_context = 128;
        constexpr int64_t top_k = 5;
        constexpr int64_t idx_dim = 8;
        const int64_t n_pages = max_context / page_tokens;
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t(p);
        RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
        for (int64_t b = 0; b < max_context; ++b) {
            const float v = float(30 - (b % 31));
            raw.host[size_t((b / page_tokens) * raw.page_stride + (b % page_tokens) * idx_dim)] = f16_bits(v);
        }
        raw.commit(stream);
        const std::vector<int32_t> cells{127};
        std::vector<float> q(size_t(idx_dim), 0.0f);
        q[0] = 1.0f;
        const std::vector<float> weights{1.0f};
        auto d_q = upload(q, stream);
        auto d_w = upload(weights, stream);
        auto d_pt = upload(pt, stream);
        auto d_cells = upload(cells, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        auto d_sc = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));

        // Empty range.
        kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                          as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                          as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_cnt.data()), 1,
                                          max_context, page_tokens, 1, idx_dim, top_k, 64, 64, {}, stream.get());
        CHECK(download<int32_t>(d_cnt, 1, stream) == std::vector<int32_t>{0});
        CHECK(download<int32_t>(d_sel, size_t(top_k), stream) == std::vector<int32_t>(size_t(top_k), -1));

        // Rank-1 range past a token whose visible span ends before the range begins.
        const std::vector<int32_t> early_cells{10};
        auto d_early = upload(early_cells, stream);
        kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                          as<int32_t>(d_early.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                          as<int32_t>(d_sel.data()), as<float>(d_sc.data()),
                                          as<int32_t>(d_cnt.data()), 1, max_context, page_tokens, 1, idx_dim, top_k,
                                          64, 128, {}, stream.get());
        CHECK(download<int32_t>(d_cnt, 1, stream) == std::vector<int32_t>{0});
        CHECK(download<int32_t>(d_sel, size_t(top_k), stream) == std::vector<int32_t>(size_t(top_k), -1));

        // T > 1 with scores exercises the wide radix fallback branch.
        const std::vector<int32_t> cells2{127, 63};
        auto d_cells2 = upload(cells2, stream);
        std::vector<float> q2(size_t(2 * idx_dim), 0.0f);
        q2[0] = 1.0f;
        q2[size_t(idx_dim)] = 1.0f;
        const std::vector<float> w2(2, 1.0f);
        auto d_q2 = upload(q2, stream);
        auto d_w2 = upload(w2, stream);
        auto d_sel2 = must(gpu::DeviceBuffer::create(0, size_t(2 * top_k) * sizeof(int32_t)));
        auto d_cnt2 = must(gpu::DeviceBuffer::create(0, size_t(2) * sizeof(int32_t)));
        auto d_sc2 = must(gpu::DeviceBuffer::create(0, size_t(2 * top_k) * sizeof(float)));
        kernels::dsa_indexer_select_range(as<float>(d_q2.data()), as<float>(d_w2.data()), raw.ptr(), raw.page_stride,
                                          as<int32_t>(d_cells2.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                          as<int32_t>(d_sel2.data()), as<float>(d_sc2.data()),
                                          as<int32_t>(d_cnt2.data()), 2, max_context, page_tokens, 1, idx_dim, top_k, 0,
                                          max_context, {}, stream.get());
        const auto sel2 = download<int32_t>(d_sel2, size_t(2 * top_k), stream);
        const auto cnt2 = download<int32_t>(d_cnt2, size_t(2), stream);
        const auto sc2 = download<float>(d_sc2, size_t(2 * top_k), stream);
        CHECK(cnt2 == std::vector<int32_t>{5, 5});
        CHECK(std::vector<int32_t>(sel2.begin(), sel2.begin() + top_k) ==
              std::vector<int32_t>{0, 31, 62, 93, 124});
        CHECK(std::vector<int32_t>(sel2.begin() + top_k, sel2.begin() + 2 * top_k) ==
              std::vector<int32_t>{0, 1, 31, 32, 62});
        for (int64_t t = 0; t < 2; ++t) {
            for (int32_t j = 0; j < top_k; ++j) {
                const int32_t cell = sel2[size_t(t * top_k + j)];
                const float expect = f16_value(float(30 - (cell % 31))) / std::sqrt(float(idx_dim));
                CHECK(std::abs(sc2[size_t(t * top_k + j)] - expect) <= 1e-5f);
            }
        }

        // Zero-weight ties straddling the midpoint split: the merged selection keeps the lowest cells.
        const std::vector<float> wzero{0.0f};
        auto d_wzero = upload(wzero, stream);
        auto d_sel_lo = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_sel_hi = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_sc_lo = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));
        auto d_sc_hi = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));
        auto d_cnt_lo = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        auto d_cnt_hi = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_wzero.data()), raw.ptr(),
                                          raw.page_stride, as<int32_t>(d_cells.data()), nullptr,
                                          as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel_lo.data()),
                                          as<float>(d_sc_lo.data()), as<int32_t>(d_cnt_lo.data()), 1, max_context,
                                          page_tokens, 1, idx_dim, top_k, 0, 64, {}, stream.get());
        kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_wzero.data()), raw.ptr(),
                                          raw.page_stride, as<int32_t>(d_cells.data()), nullptr,
                                          as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel_hi.data()),
                                          as<float>(d_sc_hi.data()), as<int32_t>(d_cnt_hi.data()), 1, max_context,
                                          page_tokens, 1, idx_dim, top_k, 64, max_context, {}, stream.get());
        const auto sel_lo = download<int32_t>(d_sel_lo, size_t(top_k), stream);
        const auto sel_hi = download<int32_t>(d_sel_hi, size_t(top_k), stream);
        const auto sc_lo = download<float>(d_sc_lo, size_t(top_k), stream);
        const auto sc_hi = download<float>(d_sc_hi, size_t(top_k), stream);
        const auto cnt_lo = download<int32_t>(d_cnt_lo, 1, stream);
        const auto cnt_hi = download<int32_t>(d_cnt_hi, 1, stream);
        CHECK(sel_lo == std::vector<int32_t>{0, 1, 2, 3, 4});
        CHECK(sel_hi == std::vector<int32_t>{64, 65, 66, 67, 68});
        CHECK(cnt_lo == std::vector<int32_t>{5});
        CHECK(cnt_hi == std::vector<int32_t>{5});
        CHECK(sc_lo == std::vector<float>(size_t(top_k), 0.0f));
        CHECK(sc_hi == std::vector<float>(size_t(top_k), 0.0f));
        // Merge the two local zero-score lists: the global cutoff tie must keep the lowest cells.
        std::vector<float> tie_ws(4 * size_t(top_k), 0.0f);
        for (int64_t j = 0; j < cnt_lo[0]; ++j) {
            tie_ws[size_t(j)] = float(sel_lo[size_t(j)] + 1);
            tie_ws[size_t(2 * top_k + j)] = sc_lo[size_t(j)];
        }
        for (int64_t j = 0; j < cnt_hi[0]; ++j) {
            tie_ws[size_t(top_k + j)] = float(sel_hi[size_t(j)] + 1);
            tie_ws[size_t(3 * top_k + j)] = sc_hi[size_t(j)];
        }
        auto d_tie_ws = upload(tie_ws, stream);
        auto d_tie_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_tie_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        kernels::dsa_indexer_tp_merge(as<float>(d_tie_ws.data()), top_k, as<int32_t>(d_tie_sel.data()),
                                      as<int32_t>(d_tie_cnt.data()), stream.get());
        CHECK(download<int32_t>(d_tie_sel, size_t(top_k), stream) == std::vector<int32_t>{0, 1, 2, 3, 4});
        CHECK(download<int32_t>(d_tie_cnt, 1, stream) == std::vector<int32_t>{5});
    }
}

TEST_CASE("dsa_indexer_select split-KV matches single-CTA across decode depths and TP ranges") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t max_context = 16384;
    constexpr int64_t n_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t top_k = 2048;
    const int64_t n_pages = max_context / page_tokens;

    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 17 + 5) % n_pages);
    auto keys = random_range(size_t(max_context * idx_dim), 4242, -1.0f, 1.0f);
    RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
    for (int64_t b = 0; b < max_context; ++b) {
        const int64_t pp = pt[size_t(b / page_tokens)];
        const int64_t off = b % page_tokens;
        for (int64_t d = 0; d < idx_dim; ++d)
            raw.host[size_t(pp * raw.page_stride + off * idx_dim + d)] = f16_bits(keys[size_t(b * idx_dim + d)]);
    }
    raw.commit(stream);

    auto q = random_range(size_t(n_heads * idx_dim), 1337, -1.0f, 1.0f);
    auto w = random_range(size_t(n_heads), 9001, -0.5f, 1.5f);
    auto d_q = upload(q, stream);
    auto d_w = upload(w, stream);
    auto d_pt = upload(pt, stream);
    const size_t ws_bytes = kernels::dsa_indexer_select_workspace_bytes(max_context);
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
    const kernels::Workspace split_ws{d_ws.data(), ws_bytes};

    auto d_sel_ref = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt_ref = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_sc_ref = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));
    auto d_sel_got = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt_got = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_sc_got = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(float)));

    // Verify full-range and TP-sharded parity at depths 0, 64, 2048, 4096, 16384.
    const int64_t depths[] = {0, 64, 2048, 4096, 16384};
    for (int64_t depth : depths) {
        const std::vector<int32_t> cells{int32_t(depth == 0 ? -1 : depth - 1)};
        auto d_cells = upload(cells, stream);

        // Full range, no scores (single-GPU decode).
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_ref.data()), as<int32_t>(d_cnt_ref.data()), 1, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, {}, stream.get());
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_got.data()), as<int32_t>(d_cnt_got.data()), 1, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, split_ws, stream.get());
        CHECK(download<int32_t>(d_cnt_got, 1, stream) == download<int32_t>(d_cnt_ref, 1, stream));
        CHECK(download<int32_t>(d_sel_got, size_t(top_k), stream) == download<int32_t>(d_sel_ref, size_t(top_k), stream));

        // TP-sharded half ranges with scores.
        const int64_t mid = max_context / 2;
        const std::pair<int64_t, int64_t> ranges[] = {{0, mid}, {mid, max_context}};
        for (const auto& [lo, hi] : ranges) {
            kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                              as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                              as<int32_t>(d_sel_ref.data()), as<float>(d_sc_ref.data()),
                                              as<int32_t>(d_cnt_ref.data()), 1, max_context, page_tokens, n_heads,
                                              idx_dim, top_k, lo, hi, {}, stream.get());
            kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                              as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                              as<int32_t>(d_sel_got.data()), as<float>(d_sc_got.data()),
                                              as<int32_t>(d_cnt_got.data()), 1, max_context, page_tokens, n_heads,
                                              idx_dim, top_k, lo, hi, split_ws, stream.get());
            const auto cnt_ref = download<int32_t>(d_cnt_ref, 1, stream);
            const auto cnt_got = download<int32_t>(d_cnt_got, 1, stream);
            CHECK(cnt_got == cnt_ref);
            CHECK(download<int32_t>(d_sel_got, size_t(top_k), stream) ==
                  download<int32_t>(d_sel_ref, size_t(top_k), stream));
            if (cnt_ref[0] > 0) {
                const auto sc_ref = download<float>(d_sc_ref, size_t(cnt_ref[0]), stream);
                const auto sc_got = download<float>(d_sc_got, size_t(cnt_ref[0]), stream);
                CHECK(sc_got == sc_ref);
            }
        }
    }

    // Massive cutoff tie at d=16384 (all-zero weights) exercises the bitset exact tie-break path.
    {
        const std::vector<float> w_zero(size_t(n_heads), 0.0f);
        auto d_wzero = upload(w_zero, stream);
        const std::vector<int32_t> cells{16383};
        auto d_cells = upload(cells, stream);
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_wzero.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_got.data()), as<int32_t>(d_cnt_got.data()), 1, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, split_ws, stream.get());
        const auto cnt = download<int32_t>(d_cnt_got, 1, stream);
        const auto sel = download<int32_t>(d_sel_got, size_t(top_k), stream);
        CHECK(cnt[0] == int32_t(top_k));
        for (int64_t j = 0; j < top_k; ++j)
            CHECK(sel[size_t(j)] == int32_t(j));
    }
}

TEST_CASE("dsa_indexer_tp_merge matches reference across total sizes, ties and large cell ids") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t top_k = 2048;
    const auto check_case = [&](int64_t n0, int64_t n1, int32_t cell_base, bool all_tie, uint32_t seed) {
        std::vector<float> ws(size_t(4 * top_k), 0.0f);
        struct Cand {
            int32_t cell;
            float score;
        };
        std::vector<Cand> cands;
        auto sc0 = random_range(size_t(n0), seed, -2.0f, 5.0f);
        auto sc1 = random_range(size_t(n1), seed + 17, -2.0f, 5.0f);
        for (int64_t i = 0; i < n0; ++i) {
            const int32_t cell = cell_base + int32_t(i * 2);
            const float score = all_tie ? 0.0f : sc0[size_t(i)];
            ws[size_t(i)] = float(cell + 1);
            ws[size_t(2 * top_k + i)] = score;
            cands.push_back({cell, score});
        }
        for (int64_t i = 0; i < n1; ++i) {
            const int32_t cell = cell_base + int32_t(i * 2 + 1);
            const float score = all_tie ? 0.0f : sc1[size_t(i)];
            ws[size_t(top_k + i)] = float(cell + 1);
            ws[size_t(3 * top_k + i)] = score;
            cands.push_back({cell, score});
        }
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.score != b.score)
                return a.score > b.score;
            return a.cell < b.cell;
        });
        const int64_t keep = std::min<int64_t>(int64_t(cands.size()), top_k);
        cands.resize(size_t(keep));
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.cell < b.cell; });
        std::vector<int32_t> expect(size_t(top_k), -1);
        for (int64_t j = 0; j < keep; ++j)
            expect[size_t(j)] = cands[size_t(j)].cell;

        auto d_ws = upload(ws, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        kernels::dsa_indexer_tp_merge(as<float>(d_ws.data()), top_k, as<int32_t>(d_sel.data()),
                                      as<int32_t>(d_cnt.data()), stream.get());
        CHECK(download<int32_t>(d_cnt, 1, stream) == std::vector<int32_t>{int32_t(keep)});
        CHECK(download<int32_t>(d_sel, size_t(top_k), stream) == expect);
    };

    check_case(0, 0, 0, false, 1);           // empty
    check_case(45, 0, 0, false, 2);          // total < top_k (d0)
    check_case(1024, 1024, 0, false, 3);     // total == top_k
    check_case(1500, 1200, 0, false, 4);     // total > top_k
    check_case(2048, 2048, 0, false, 5);     // total == 2 * top_k
    check_case(2048, 2048, 0, true, 6);      // total == 2 * top_k, 100% score tie
    check_case(500, 300, 70000, false, 7);    // cell >= 65536, total < top_k
    check_case(2048, 2048, 70000, false, 8);  // cell >= 65536, total == 2 * top_k
    check_case(2048, 2048, 70000, true, 9);   // cell >= 65536, 100% score tie
    check_case(500, 300, 131072, false, 10);  // cell >= 131072, total < top_k
    check_case(2048, 2048, 131072, false, 11); // cell >= 131072, total == 2 * top_k
    check_case(2048, 2048, 131072, true, 12);  // cell >= 131072, 100% score tie
}

TEST_CASE("dsa_indexer_select multi-token split-KV matches single-CTA and exact reference up to 131k") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t max_context = 131072;
    constexpr int64_t n_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t top_k = 2048;
    const int64_t n_pages = max_context / page_tokens;

    // Permuted page table covering two sequences with distinct pages.
    constexpr int64_t pages_per_seq = n_pages / 2;
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 37 + 11) % n_pages);
    auto keys = random_range(size_t(max_context * idx_dim), 7777, -1.0f, 1.0f);
    RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
    for (int64_t b = 0; b < max_context; ++b) {
        const int64_t pp = pt[size_t(b / page_tokens)];
        const int64_t off = b % page_tokens;
        for (int64_t d = 0; d < idx_dim; ++d)
            raw.host[size_t(pp * raw.page_stride + off * idx_dim + d)] = f16_bits(keys[size_t(b * idx_dim + d)]);
    }
    raw.commit(stream);

    auto d_pt = upload(pt, stream);
    const size_t ws_bytes = kernels::dsa_indexer_select_workspace_bytes(max_context);
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
    const kernels::Workspace split_ws{d_ws.data(), ws_bytes};

    // n_tokens = 2, 3, 4 with mixed depths and weights (including all-zero tie token) vs single-CTA reference.
    for (int64_t T : {int64_t(2), int64_t(3), int64_t(4)}) {
        auto q = random_range(size_t(T * n_heads * idx_dim), uint64_t(5000 + T), -1.0f, 1.0f);
        auto w = random_range(size_t(T * n_heads), uint64_t(6000 + T), -0.5f, 1.5f);
        // Force token 1 to be a complete ReLU-zero tie storm spanning > 65536 cells (exercises mode == 4 tie filter).
        for (int64_t h = 0; h < n_heads; ++h)
            w[size_t(n_heads + h)] = 0.0f;
        std::vector<int32_t> cells{131071, 70000, 16383, 1200};
        cells.resize(static_cast<size_t>(T));
        auto d_q = upload(q, stream);
        auto d_w = upload(w, stream);
        auto d_cells = upload(cells, stream);

        auto d_sel_ref = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_cnt_ref = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        auto d_sel_got = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_cnt_got = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));

        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_ref.data()), as<int32_t>(d_cnt_ref.data()), T, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, {}, stream.get());
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_got.data()), as<int32_t>(d_cnt_got.data()), T, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, split_ws, stream.get());
        CHECK(download<int32_t>(d_cnt_got, size_t(T), stream) == download<int32_t>(d_cnt_ref, size_t(T), stream));
        CHECK(download<int32_t>(d_sel_got, size_t(T * top_k), stream) ==
              download<int32_t>(d_sel_ref, size_t(T * top_k), stream));

        // Token 1 is all-zero weights at cell 70000 -> must select exact lowest cells [0..2047].
        const auto sel_got = download<int32_t>(d_sel_got, size_t(T * top_k), stream);
        for (int64_t j = 0; j < top_k; ++j)
            CHECK(sel_got[size_t(top_k + j)] == int32_t(j));
    }

    // Multi-sequence split-KV with scores (exercises seq_ids + t and uint64 radix sort > 65536).
    {
        constexpr int64_t T = 3;
        const std::vector<int32_t> seq_ids{0, 1, 0};
        const std::vector<int32_t> cells{65535, 65535, 4000};
        auto q = random_range(size_t(T * n_heads * idx_dim), 8123, -1.0f, 1.0f);
        auto w = random_range(size_t(T * n_heads), 8124, -0.5f, 1.5f);
        auto d_q = upload(q, stream);
        auto d_w = upload(w, stream);
        auto d_cells = upload(cells, stream);
        auto d_seqs = upload(seq_ids, stream);
        auto d_sel_ref = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_sc_ref = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));
        auto d_cnt_ref = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        auto d_sel_got = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
        auto d_sc_got = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));
        auto d_cnt_got = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));

        kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                          as<int32_t>(d_cells.data()), as<int32_t>(d_seqs.data()),
                                          as<int32_t>(d_pt.data()), pages_per_seq, as<int32_t>(d_sel_ref.data()),
                                          as<float>(d_sc_ref.data()), as<int32_t>(d_cnt_ref.data()), T,
                                          pages_per_seq * page_tokens, page_tokens, n_heads, idx_dim, top_k, 0,
                                          pages_per_seq * page_tokens, {}, stream.get());
        kernels::dsa_indexer_select_range(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                          as<int32_t>(d_cells.data()), as<int32_t>(d_seqs.data()),
                                          as<int32_t>(d_pt.data()), pages_per_seq, as<int32_t>(d_sel_got.data()),
                                          as<float>(d_sc_got.data()), as<int32_t>(d_cnt_got.data()), T,
                                          pages_per_seq * page_tokens, page_tokens, n_heads, idx_dim, top_k, 0,
                                          pages_per_seq * page_tokens, split_ws, stream.get());
        const auto cnt_ref = download<int32_t>(d_cnt_ref, size_t(T), stream);
        const auto cnt_got = download<int32_t>(d_cnt_got, size_t(T), stream);
        CHECK(cnt_got == cnt_ref);
        CHECK(download<int32_t>(d_sel_got, size_t(T * top_k), stream) ==
              download<int32_t>(d_sel_ref, size_t(T * top_k), stream));
        CHECK(download<float>(d_sc_got, size_t(T * top_k), stream) ==
              download<float>(d_sc_ref, size_t(T * top_k), stream));
    }

    // Tightly clustered scores differing only in low bits (exercises mode == 3 multi-pass refinement).
    {
        constexpr int64_t ctx = 131072;
        constexpr int64_t tk = 64;
        const int64_t np = ctx / page_tokens;
        std::vector<int32_t> pt_lin(static_cast<size_t>(np));
        for (int64_t p = 0; p < np; ++p)
            pt_lin[size_t(p)] = int32_t(p);
        RawKeys craw = RawKeys::create(np, page_tokens, idx_dim);
        for (int64_t b = 0; b < ctx; ++b) {
            const int64_t pp = b / page_tokens;
            const int64_t off = b % page_tokens;
            // All cells share the same coarse F16 component (2.0), plus tiny variation so pass 0 bin holds all ctx.
            craw.host[size_t(pp * craw.page_stride + off * idx_dim + 0)] = f16_bits(2.0f);
            craw.host[size_t(pp * craw.page_stride + off * idx_dim + 1)] = f16_bits(float((b * 29) % 101) * 1e-4f);
        }
        craw.commit(stream);
        std::vector<float> q(size_t(n_heads * idx_dim), 0.0f);
        q[0] = 1.0f;
        q[1] = 1.0f;
        std::vector<float> w(size_t(n_heads), 0.0f);
        w[0] = 1.0f;
        const std::vector<int32_t> cells{int32_t(ctx - 1)};
        auto d_q = upload(q, stream);
        auto d_w = upload(w, stream);
        auto d_pt_lin = upload(pt_lin, stream);
        auto d_cells = upload(cells, stream);
        auto d_sel_ref = must(gpu::DeviceBuffer::create(0, size_t(tk) * sizeof(int32_t)));
        auto d_cnt_ref = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        auto d_sel_got = must(gpu::DeviceBuffer::create(0, size_t(tk) * sizeof(int32_t)));
        auto d_cnt_got = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), craw.ptr(), craw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt_lin.data()), np,
                                    as<int32_t>(d_sel_ref.data()), as<int32_t>(d_cnt_ref.data()), 1, ctx, page_tokens,
                                    n_heads, idx_dim, tk, {}, stream.get());
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), craw.ptr(), craw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt_lin.data()), np,
                                    as<int32_t>(d_sel_got.data()), as<int32_t>(d_cnt_got.data()), 1, ctx, page_tokens,
                                    n_heads, idx_dim, tk, split_ws, stream.get());
        CHECK(download<int32_t>(d_cnt_got, 1, stream) == download<int32_t>(d_cnt_ref, 1, stream));
        CHECK(download<int32_t>(d_sel_got, size_t(tk), stream) == download<int32_t>(d_sel_ref, size_t(tk), stream));
    }
}

TEST_CASE("dsa_indexer_select_tp_split matches full selection bit-identically across depths up to 131k") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t max_context = 131072;
    constexpr int64_t n_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t top_k = 2048;
    const int64_t n_pages = max_context / page_tokens;

    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 19 + 3) % n_pages);
    auto keys = random_range(size_t(max_context * idx_dim), 9191, -1.0f, 1.0f);
    RawKeys raw = RawKeys::create(n_pages, page_tokens, idx_dim);
    for (int64_t b = 0; b < max_context; ++b) {
        const int64_t pp = pt[size_t(b / page_tokens)];
        const int64_t off = b % page_tokens;
        for (int64_t d = 0; d < idx_dim; ++d)
            raw.host[size_t(pp * raw.page_stride + off * idx_dim + d)] = f16_bits(keys[size_t(b * idx_dim + d)]);
    }
    raw.commit(stream);

    auto q = random_range(size_t(n_heads * idx_dim), 9292, -1.0f, 1.0f);
    auto w = random_range(size_t(n_heads), 9393, -0.5f, 1.5f);
    auto d_q = upload(q, stream);
    auto d_w = upload(w, stream);
    auto d_pt = upload(pt, stream);

    const size_t merge_bytes = kernels::dsa_indexer_tp_merge_workspace_bytes(top_k);
    const size_t select_bytes = kernels::dsa_indexer_select_workspace_bytes(max_context);
    auto d_ws = must(gpu::DeviceBuffer::create(0, select_bytes));
    const kernels::Workspace select_ws{d_ws.data(), select_bytes};
    auto d_merge0 = must(gpu::DeviceBuffer::create(0, merge_bytes));
    auto d_merge1 = must(gpu::DeviceBuffer::create(0, merge_bytes));

    auto d_sel_full = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt_full = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_sel0 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt0 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_sel1 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt1 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_sel_m = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt_m = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));

    for (int64_t depth : {int64_t(100), int64_t(4096), int64_t(16384), int64_t(70000), int64_t(131072)}) {
        const std::vector<int32_t> cells{int32_t(depth - 1)};
        auto d_cells = upload(cells, stream);

        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_full.data()), as<int32_t>(d_cnt_full.data()), 1, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, select_ws, stream.get());

        auto* m0 = as<float>(d_merge0.data());
        auto* m1 = as<float>(d_merge1.data());
        kernels::dsa_indexer_select_tp_split(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                             as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                             as<int32_t>(d_sel0.data()), m0 + 2 * top_k, as<int32_t>(d_cnt0.data()), 1,
                                             max_context, page_tokens, n_heads, idx_dim, top_k, 0, 2, select_ws,
                                             stream.get());
        kernels::dsa_indexer_tp_pack(m0, as<int32_t>(d_sel0.data()), top_k, 0, stream.get());
        kernels::dsa_indexer_select_tp_split(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                             as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                             as<int32_t>(d_sel1.data()), m1 + 3 * top_k, as<int32_t>(d_cnt1.data()), 1,
                                             max_context, page_tokens, n_heads, idx_dim, top_k, 1, 2, select_ws,
                                             stream.get());
        kernels::dsa_indexer_tp_pack(m1, as<int32_t>(d_sel1.data()), top_k, 1, stream.get());

        // Simulate TP=2 all_reduce_f32 over 4 * top_k floats.
        const auto h0 = download<float>(d_merge0, size_t(4 * top_k), stream);
        const auto h1 = download<float>(d_merge1, size_t(4 * top_k), stream);
        std::vector<float> combined(size_t(4 * top_k));
        for (size_t i = 0; i < combined.size(); ++i)
            combined[i] = h0[i] + h1[i];
        auto d_comb = upload(combined, stream);

        kernels::dsa_indexer_tp_merge(as<float>(d_comb.data()), top_k, as<int32_t>(d_sel_m.data()),
                                      as<int32_t>(d_cnt_m.data()), stream.get());
        CAPTURE(depth);
        CHECK(download<int32_t>(d_cnt_m, 1, stream) == download<int32_t>(d_cnt_full, 1, stream));
        CHECK(download<int32_t>(d_sel_m, size_t(top_k), stream) ==
              download<int32_t>(d_sel_full, size_t(top_k), stream));
    }

    // All-zero weights at depth 131072: massive exact tie spanning both dynamic halves.
    {
        const std::vector<float> w_zero(size_t(n_heads), 0.0f);
        auto d_wzero = upload(w_zero, stream);
        const std::vector<int32_t> cells{131071};
        auto d_cells = upload(cells, stream);
        auto* m0 = as<float>(d_merge0.data());
        auto* m1 = as<float>(d_merge1.data());
        kernels::dsa_indexer_select_tp_split(as<float>(d_q.data()), as<float>(d_wzero.data()), raw.ptr(),
                                             raw.page_stride, as<int32_t>(d_cells.data()), nullptr,
                                             as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel0.data()),
                                             m0 + 2 * top_k, as<int32_t>(d_cnt0.data()), 1, max_context, page_tokens,
                                             n_heads, idx_dim, top_k, 0, 2, select_ws, stream.get());
        kernels::dsa_indexer_tp_pack(m0, as<int32_t>(d_sel0.data()), top_k, 0, stream.get());
        kernels::dsa_indexer_select_tp_split(as<float>(d_q.data()), as<float>(d_wzero.data()), raw.ptr(),
                                             raw.page_stride, as<int32_t>(d_cells.data()), nullptr,
                                             as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel1.data()),
                                             m1 + 3 * top_k, as<int32_t>(d_cnt1.data()), 1, max_context, page_tokens,
                                             n_heads, idx_dim, top_k, 1, 2, select_ws, stream.get());
        kernels::dsa_indexer_tp_pack(m1, as<int32_t>(d_sel1.data()), top_k, 1, stream.get());
        const auto h0 = download<float>(d_merge0, size_t(4 * top_k), stream);
        const auto h1 = download<float>(d_merge1, size_t(4 * top_k), stream);
        std::vector<float> combined(size_t(4 * top_k));
        for (size_t i = 0; i < combined.size(); ++i)
            combined[i] = h0[i] + h1[i];
        auto d_comb = upload(combined, stream);
        kernels::dsa_indexer_tp_merge(as<float>(d_comb.data()), top_k, as<int32_t>(d_sel_m.data()),
                                      as<int32_t>(d_cnt_m.data()), stream.get());
        const auto sel_m = download<int32_t>(d_sel_m, size_t(top_k), stream);
        CHECK(download<int32_t>(d_cnt_m, 1, stream) == std::vector<int32_t>{int32_t(top_k)});
        for (int64_t j = 0; j < top_k; ++j)
            CHECK(sel_m[size_t(j)] == int32_t(j));
    }

    // Dynamic TP split with null workspace (falls back to k_dsa_indexer_select_tc).
    {
        const std::vector<int32_t> cells{4095};
        auto d_cells = upload(cells, stream);
        auto* m0 = as<float>(d_merge0.data());
        auto* m1 = as<float>(d_merge1.data());
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_full.data()), as<int32_t>(d_cnt_full.data()), 1, max_context,
                                    page_tokens, n_heads, idx_dim, top_k, {}, stream.get());
        kernels::dsa_indexer_select_tp_split(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                             as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                             as<int32_t>(d_sel0.data()), m0 + 2 * top_k, as<int32_t>(d_cnt0.data()), 1,
                                             max_context, page_tokens, n_heads, idx_dim, top_k, 0, 2, {}, stream.get());
        kernels::dsa_indexer_tp_pack(m0, as<int32_t>(d_sel0.data()), top_k, 0, stream.get());
        kernels::dsa_indexer_select_tp_split(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                             as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                             as<int32_t>(d_sel1.data()), m1 + 3 * top_k, as<int32_t>(d_cnt1.data()), 1,
                                             max_context, page_tokens, n_heads, idx_dim, top_k, 1, 2, {}, stream.get());
        kernels::dsa_indexer_tp_pack(m1, as<int32_t>(d_sel1.data()), top_k, 1, stream.get());
        const auto h0 = download<float>(d_merge0, size_t(4 * top_k), stream);
        const auto h1 = download<float>(d_merge1, size_t(4 * top_k), stream);
        std::vector<float> combined(size_t(4 * top_k));
        for (size_t i = 0; i < combined.size(); ++i)
            combined[i] = h0[i] + h1[i];
        auto d_comb = upload(combined, stream);
        kernels::dsa_indexer_tp_merge(as<float>(d_comb.data()), top_k, as<int32_t>(d_sel_m.data()),
                                      as<int32_t>(d_cnt_m.data()), stream.get());
        CHECK(download<int32_t>(d_cnt_m, 1, stream) == download<int32_t>(d_cnt_full, 1, stream));
        CHECK(download<int32_t>(d_sel_m, size_t(top_k), stream) ==
              download<int32_t>(d_sel_full, size_t(top_k), stream));
    }
}
