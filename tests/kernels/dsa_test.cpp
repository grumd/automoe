// DSA kernel tests: per-token F16 LayerNorm'ed indexer key append, weighted 4x128 indexer scoring against fp64
// reference, exact deterministic top-k selection (fast path, tie breaking, workspace chunking, top-2048 threshold)
// and sparse-MQA attention (16 Q / 1 KV x 256, no RoPE) against an fp64 causal reference.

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

TEST_CASE("DSA kernels handle zero tokens and report bounded workspace") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    CHECK(kernels::dsa_indexer_workspace_bytes(0, 8192, 2048) == 0);
    CHECK(kernels::dsa_indexer_workspace_bytes(16, 2048, 2048) == 0); // full-causal fast path
    CHECK(kernels::dsa_indexer_workspace_bytes(16, 2050, 2048) > 0);
    // 1M context x 128 queries: row is 4 MiB, 128 rows exceed the 128 MiB cap -> chunked workspace stays bounded.
    const size_t capped = kernels::dsa_indexer_workspace_bytes(128, 1048576, 2048);
    CHECK(capped == (size_t(128) << 20));
    CHECK(kernels::dsa_indexer_workspace_bytes(1, 1048576, 2048) >= size_t(4) << 20);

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

TEST_CASE("dsa_indexer_select fast path, exact deterministic top-k, ties, negative scores and chunking") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t idx_dim = 8;
    constexpr int64_t n_heads = 1;

    auto run_select = [&](int64_t page_tokens, int64_t n_pages, int64_t max_context, int64_t top_k,
                          const std::vector<int32_t>& pt, const std::vector<int32_t>& cells,
                          const std::vector<int32_t>& seq_ids, const std::vector<float>& keys,
                          const std::vector<float>& q_first, const std::vector<float>& weights,
                          size_t ws_override = 0) {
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
        const size_t ws_bytes = kernels::dsa_indexer_workspace_bytes(T, max_context, top_k);
        const size_t alloc = ws_override ? ws_override : std::max<size_t>(ws_bytes, 256);
        auto d_ws = must(gpu::DeviceBuffer::create(0, alloc));
        kernels::dsa_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), raw.ptr(), raw.page_stride,
                                    as<int32_t>(d_cells.data()), seq_ids.empty() ? nullptr : as<int32_t>(d_seqs.data()),
                                    as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel.data()),
                                    as<int32_t>(d_cnt.data()), T, max_context, page_tokens, n_heads, idx_dim, top_k,
                                    {d_ws.data(), ws_override ? ws_override : ws_bytes}, stream.get());
        return std::make_pair(download<int32_t>(d_sel, size_t(T * top_k), stream),
                              download<int32_t>(d_cnt, size_t(T), stream));
    };

    // Fast path: max_context <= top_k emits 0..cell directly without workspace.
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

    // Workspace-chunked query loop produces the same selection as a full-workspace call.
    {
        constexpr int64_t ctx = 64;
        std::vector<float> keys(size_t(ctx * idx_dim), 0.0f);
        for (int64_t b = 0; b < ctx; ++b)
            keys[size_t(b * idx_dim)] = float((b * 7) % 13);
        const std::vector<int32_t> cells{20, 31, 45, 55, 63};
        const std::vector<float> qf(5, 1.0f), w(5, 1.0f);
        const auto full = run_select(64, 1, 128, 8, {0}, cells, {}, keys, qf, w);
        // row_bytes = 128 * 4 = 512 B; passing 1024 B gives a 2-token chunk.
        const auto chunked = run_select(64, 1, 128, 8, {0}, cells, {}, keys, qf, w, size_t(1024));
        CHECK(full == chunked);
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
