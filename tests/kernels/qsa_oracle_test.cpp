// QSA oracle tests:
// - qsa_indexer_score against upstream ggml_lightning_indexer on real shapes (n_idx_heads=4, idx_dim=128)
// - Dense equivalence: context = 1, 7, 64, 512, 2051 against CPU fp64 causal GQA
// - Deep-context sparse selection + attention: context = 8192 (2048 blocks, top-512 + tail = 2048..2051 tokens)

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/qsa.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <doctest.h>
#include <ggml.h>
#include <numeric>
#include <set>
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

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_d2 = 0.0;
    double sum_r2 = 0.0;
    double max_a = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        sum_d2 += d * d;
        sum_r2 += double(ref[i]) * double(ref[i]);
        max_a = std::max(max_a, std::abs(d));
    }
    const double denom = std::sqrt(sum_r2);
    return {denom > 0.0 ? std::sqrt(sum_d2) / denom : std::sqrt(sum_d2), max_a};
}

// CPU fp64 GQA attention over an explicit list of selected token positions (using F16-rounded K and V).
std::vector<float> cpu_gqa_fp64(const std::vector<float>& q, const std::vector<float>& k_f16_rt,
                                const std::vector<float>& v_f16_rt, const std::vector<int32_t>& sel_pos,
                                const std::vector<int32_t>& sel_cnt, int64_t n_tokens, int64_t n_sel_max,
                                int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim) {
    const int64_t group = n_q_heads / n_kv_heads;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    std::vector<float> out(size_t(n_tokens * n_q_heads * head_dim), 0.0f);

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t cnt = sel_cnt[size_t(t)];
        const int32_t* srow = sel_pos.data() + t * n_sel_max;
        std::vector<double> scores(static_cast<size_t>(cnt));
        for (int64_t qh = 0; qh < n_q_heads; ++qh) {
            const int64_t kvh = qh / group;
            const float* qp = q.data() + (t * n_q_heads + qh) * head_dim;
            double max_s = -1e300;
            for (int64_t i = 0; i < cnt; ++i) {
                const int64_t pos = srow[i];
                const float* kp = k_f16_rt.data() + (pos * n_kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int64_t d = 0; d < head_dim; ++d)
                    dot += double(qp[d]) * double(kp[d]);
                scores[size_t(i)] = dot * scale;
                max_s = std::max(max_s, scores[size_t(i)]);
            }
            double sum_p = 0.0;
            std::vector<double> acc(size_t(head_dim), 0.0);
            for (int64_t i = 0; i < cnt; ++i) {
                const double p = std::exp(scores[size_t(i)] - max_s);
                sum_p += p;
                const int64_t pos = srow[i];
                const float* vp = v_f16_rt.data() + (pos * n_kv_heads + kvh) * head_dim;
                for (int64_t d = 0; d < head_dim; ++d)
                    acc[size_t(d)] += p * double(vp[d]);
            }
            float* op = out.data() + (t * n_q_heads + qh) * head_dim;
            for (int64_t d = 0; d < head_dim; ++d)
                op[d] = sum_p > 0.0 ? float(acc[size_t(d)] / sum_p) : 0.0f;
        }
    }
    return out;
}

} // namespace

TEST_CASE("QSA indexer scoring oracle against ggml_lightning_indexer") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t blocks_per_page = page_tokens / compress_ratio; // 16

    struct Case {
        int64_t T;
        int64_t n_pool;
    };
    const std::vector<Case> cases{{1, 16},   {7, 16},   {8, 16},   {9, 16},     {1, 1024},
                                  {7, 1024}, {8, 1024}, {9, 2048}, {512, 1024}, {513, 2048}};

    for (const Case& c : cases) {
        CAPTURE(c.T);
        CAPTURE(c.n_pool);

        const int64_t n_pages = (c.n_pool + blocks_per_page - 1) / blocks_per_page;
        const int64_t pool_page_stride = blocks_per_page * idx_dim; // multiple of 128

        // Non-trivial page permutation.
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t((p * 5 + 1) % n_pages);

        // Random pooled keys -> F16 -> paged cache + F32 round-trip for ggml.
        const auto k_f32_raw = random_floats(size_t(c.n_pool * idx_dim), uint64_t(1000 + c.T + c.n_pool));
        std::vector<uint16_t> k_paged(size_t(n_pages * pool_page_stride), 0);
        std::vector<float> k_f32_rt(size_t(c.n_pool * idx_dim));
        for (int64_t b = 0; b < c.n_pool; ++b) {
            const int64_t pp = pt[size_t(b / blocks_per_page)];
            const int64_t bp = b % blocks_per_page;
            for (int64_t d = 0; d < idx_dim; ++d) {
                const uint16_t h = ggml_fp32_to_fp16(k_f32_raw[size_t(b * idx_dim + d)]);
                k_paged[size_t(pp * pool_page_stride + bp * idx_dim + d)] = h;
                k_f32_rt[size_t(b * idx_dim + d)] = ggml_fp16_to_fp32(h);
            }
        }

        const auto q = random_floats(size_t(c.T * n_idx_heads * idx_dim), uint64_t(2000 + c.T + c.n_pool));
        std::vector<int32_t> pos(static_cast<size_t>(c.T));
        for (int64_t t = 0; t < c.T; ++t) {
            // Spread positions across [0, c.n_pool * compress_ratio - 1] so visible blocks vary.
            const int64_t vis_blocks = std::max<int64_t>(1, ((t + 1) * c.n_pool) / c.T);
            pos[size_t(t)] = int32_t(vis_blocks * compress_ratio - 1);
        }

        // Run our kernel.
        auto d_q = upload(q, stream);
        auto d_k = upload(k_paged, stream);
        auto d_pos = upload(pos, stream);
        auto d_pt = upload(pt, stream);
        auto d_scores = must(gpu::DeviceBuffer::create(0, size_t(c.T * c.n_pool) * sizeof(float)));

        kernels::qsa_indexer_score(as<float>(d_q.data()), as<uint16_t>(d_k.data()), pool_page_stride,
                                   as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                   as<float>(d_scores.data()), c.T, c.n_pool, page_tokens, n_idx_heads, idx_dim,
                                   compress_ratio, stream.get());
        const auto got = download<float>(d_scores, size_t(c.T * c.n_pool), stream);

        // Run ggml_lightning_indexer oracle.
        const float w_scale = 1.0f / std::sqrt(float(idx_dim));
        const std::vector<float> weights(size_t(n_idx_heads * c.T), w_scale);
        std::vector<uint16_t> mask(size_t(c.n_pool * c.T));
        const uint16_t h_zero = ggml_fp32_to_fp16(0.0f);
        const uint16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int64_t t = 0; t < c.T; ++t) {
            const int64_t n_vis = (int64_t(pos[size_t(t)]) + 1) / compress_ratio;
            for (int64_t b = 0; b < c.n_pool; ++b)
                mask[size_t(t * c.n_pool + b)] = b < n_vis ? h_zero : h_ninf;
        }

        const oracle::Input in[4] = {
            {GGML_TYPE_F32, {idx_dim, n_idx_heads, c.T, 1}, q.data()},
            {GGML_TYPE_F32, {idx_dim, 1, c.n_pool, 1}, k_f32_rt.data()},
            {GGML_TYPE_F32, {n_idx_heads, c.T, 1, 1}, weights.data()},
            {GGML_TYPE_F16, {c.n_pool, c.T, 1, 1}, mask.data()},
        };
        const auto ref = oracle::run(in, [](ggml_context* ctx, std::span<ggml_tensor* const> t) {
            return ggml_lightning_indexer(ctx, t[0], t[1], t[2], t[3]);
        });

        REQUIRE(got.size() == ref.size());
        // Only the visible prefix is defined; the tail beyond n_visible is not written (qsa.h).
        std::vector<float> got_vis, ref_vis;
        for (int64_t t = 0; t < c.T; ++t) {
            const int64_t n_vis = (int64_t(pos[size_t(t)]) + 1) / compress_ratio;
            for (int64_t b = 0; b < n_vis; ++b) {
                got_vis.push_back(got[size_t(t * c.n_pool + b)]);
                ref_vis.push_back(ref[size_t(t * c.n_pool + b)]);
            }
        }
        const Metrics m = compare_f32(got_vis, ref_vis);
        std::printf("[oracle] qsa_indexer_score T=%-3lld n_pool=%-4lld rel_rms=%.3e max_abs=%.3e\n",
                    static_cast<long long>(c.T), static_cast<long long>(c.n_pool), m.rel_rms, m.max_abs);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-4);
    }
}

TEST_CASE("QSA dense equivalence for context <= 2051 against CPU fp64 causal GQA") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_q_heads = 16;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 256;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t top_k = 2048;
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1; // 2051

    for (int64_t ctx : {1, 7, 64, 512, 2051}) {
        CAPTURE(ctx);
        const int64_t n_pages = (ctx + page_tokens - 1) / page_tokens;
        const int64_t k_page_stride = page_tokens * n_kv_heads * head_dim;

        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p)
            pt[size_t(p)] = int32_t((n_pages - 1) - p);

        const auto k = random_floats(size_t(ctx * n_kv_heads * head_dim), uint64_t(3000 + ctx));
        const auto v = random_floats(size_t(ctx * n_kv_heads * head_dim), uint64_t(4000 + ctx));
        std::vector<float> k_rt(k.size()), v_rt(v.size());
        for (size_t i = 0; i < k.size(); ++i) {
            k_rt[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[i]));
            v_rt[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v[i]));
        }

        // Test query tokens at several causal positions (up to 4 tokens per context length to keep fp64 ref fast).
        std::vector<int32_t> q_pos;
        if (ctx == 1) {
            q_pos = {0};
        } else if (ctx <= 64) {
            q_pos.resize(size_t(ctx));
            std::iota(q_pos.begin(), q_pos.end(), 0);
        } else {
            q_pos = {0, 3, int32_t(ctx / 2), int32_t(ctx - 1)};
        }
        const int64_t nq = int64_t(q_pos.size());
        const auto q = random_floats(size_t(nq * n_q_heads * head_dim), uint64_t(5000 + ctx));

        std::vector<int32_t> all_pos(static_cast<size_t>(ctx));
        std::iota(all_pos.begin(), all_pos.end(), 0);

        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_q = upload(q, stream);
        auto d_all_pos = upload(all_pos, stream);
        auto d_q_pos = upload(q_pos, stream);
        auto d_pt = upload(pt, stream);
        auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride) * sizeof(uint16_t)));
        auto d_v_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride) * sizeof(uint16_t)));
        auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(nq * n_sel_max) * sizeof(int32_t)));
        auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(nq) * sizeof(int32_t)));
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(nq * n_q_heads * head_dim) * sizeof(float)));

        const int64_t k_page_stride_bytes = k_page_stride * int64_t(sizeof(uint16_t));
        kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), nullptr, as<int32_t>(d_all_pos.data()),
                               nullptr, as<int32_t>(d_pt.data()), n_pages, d_k_cache.data(), k_page_stride_bytes,
                               d_v_cache.data(), k_page_stride_bytes, nullptr, 0, ctx, page_tokens, n_kv_heads,
                               head_dim, 0, stream.get());

        // Fast-path selection (ctx <= 2051 -> 0 workspace).
        CHECK(kernels::qsa_indexer_workspace_bytes(nq, ctx, compress_ratio, top_k) == 0);
        kernels::qsa_indexer_select(nullptr, nullptr, 0, as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()),
                                    n_pages, as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx,
                                    page_tokens, 4, 128, compress_ratio, top_k, {}, stream.get());

        const size_t att_ws = kernels::qsa_attend_workspace_bytes(nq, n_q_heads, n_kv_heads, head_dim, n_sel_max);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(att_ws, 256)));
        auto run_attend = [&](kernels::AttendPath path) {
            kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, d_k_cache.data(), k_page_stride_bytes,
                                       d_v_cache.data(), k_page_stride_bytes, as<int32_t>(d_sel_pos.data()),
                                       as<int32_t>(d_sel_cnt.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                       as<float>(d_out.data()), nq, n_sel_max, page_tokens, n_q_heads, n_kv_heads,
                                       head_dim, 0.0f, {d_ws.data(), att_ws}, stream.get(), path);
            return download<float>(d_out, size_t(nq * n_q_heads * head_dim), stream);
        };

        const auto got = run_attend(kernels::AttendPath::simt);
        const auto sel_pos = download<int32_t>(d_sel_pos, size_t(nq * n_sel_max), stream);
        const auto sel_cnt = download<int32_t>(d_sel_cnt, size_t(nq), stream);

        // Verify dense selection selected every token 0..pos.
        for (int64_t i = 0; i < nq; ++i) {
            CHECK(sel_cnt[size_t(i)] == q_pos[size_t(i)] + 1);
            for (int32_t j = 0; j < sel_cnt[size_t(i)]; ++j)
                CHECK(sel_pos[size_t(i * n_sel_max + j)] == j);
        }

        const auto ref = cpu_gqa_fp64(q, k_rt, v_rt, sel_pos, sel_cnt, nq, n_sel_max, n_q_heads, n_kv_heads, head_dim);
        const Metrics m = compare_f32(got, ref);
        // The tensor-core path keeps Q and the probabilities in fp32 through an f16 hi/lo split (K/V are exactly f16
        // in both paths), so against the fp64 reference it differs only by the operands' ~2^-22 residue and the fp32
        // accumulation order. Gated on the dispatch's own predicate: where it is false, forcing the tensor-core path
        // silently runs the SIMT kernel (`qsa.h`) and the bound would compare SIMT with itself.
        std::printf("[oracle] qsa_dense_equiv   ctx=%-4lld nq=%-2lld rel_rms=%.3e max_abs=%.3e",
                    static_cast<long long>(ctx), static_cast<long long>(nq), m.rel_rms, m.max_abs);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-4);
        if (kernels::qsa_attend_tensor_core_supported()) {
            const Metrics m_tc = compare_f32(run_attend(kernels::AttendPath::tensor_core), ref);
            std::printf(" | tc rel_rms=%.3e max_abs=%.3e", m_tc.rel_rms, m_tc.max_abs);
            CHECK(m_tc.rel_rms < 2e-6);
            CHECK(m_tc.max_abs < 1e-5);
        }
        std::printf("\n");
    }
}

TEST_CASE("QSA sparse selection and attention at deep context (8192 tokens -> top 512 blocks + tail)") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t ctx = 8192;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_pages = ctx / page_tokens; // 128
    constexpr int64_t n_q_heads = 16;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 256;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t top_k = 2048;
    constexpr int64_t n_top_blocks = top_k / compress_ratio;  // 512
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1; // 2051
    constexpr int64_t blocks_per_page = page_tokens / compress_ratio;
    constexpr int64_t k_page_stride = page_tokens * n_kv_heads * head_dim;
    constexpr int64_t idx_raw_page_stride = page_tokens * idx_dim;
    constexpr int64_t idx_pool_page_stride = blocks_per_page * idx_dim;

    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 17 + 5) % n_pages);

    const auto k = random_floats(size_t(ctx * n_kv_heads * head_dim), 6001);
    const auto v = random_floats(size_t(ctx * n_kv_heads * head_dim), 6002);
    const auto ik = random_floats(size_t(ctx * idx_dim), 6003);
    std::vector<float> k_rt(k.size()), v_rt(v.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k_rt[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[i]));
        v_rt[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v[i]));
    }

    std::vector<int32_t> all_pos(static_cast<size_t>(ctx));
    std::iota(all_pos.begin(), all_pos.end(), 0);

    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_ik = upload(ik, stream);
    auto d_all_pos = upload(all_pos, stream);
    auto d_pt = upload(pt, stream);
    auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride) * sizeof(uint16_t)));
    auto d_v_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride) * sizeof(uint16_t)));
    auto d_idx_raw = must(gpu::DeviceBuffer::create(0, size_t(n_pages * idx_raw_page_stride) * sizeof(uint16_t)));
    auto d_idx_pool = must(gpu::DeviceBuffer::create(0, size_t(n_pages * idx_pool_page_stride) * sizeof(uint16_t)));

    constexpr int64_t k_page_stride_bytes = k_page_stride * int64_t(sizeof(uint16_t));
    kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik.data()),
                           as<int32_t>(d_all_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages, d_k_cache.data(),
                           k_page_stride_bytes, d_v_cache.data(), k_page_stride_bytes, as<uint16_t>(d_idx_raw.data()),
                           idx_raw_page_stride, ctx, page_tokens, n_kv_heads, head_dim, idx_dim, stream.get());
    kernels::qsa_pool_keys(as<uint16_t>(d_idx_raw.data()), idx_raw_page_stride, nullptr, 1e-6f, 64, 1e7f,
                           as<int32_t>(d_all_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                           as<uint16_t>(d_idx_pool.data()), idx_pool_page_stride, ctx, page_tokens, idx_dim,
                           compress_ratio, nullptr, 0, nullptr, stream.get());

    // 4 query positions covering all 4 tail lengths: 1, 2, 3, 0 -> 2049, 2050, 2051, 2048 selected tokens.
    const std::vector<int32_t> q_pos{8188, 8189, 8190, 8191};
    constexpr int64_t nq = 4;
    const auto q = random_floats(size_t(nq * n_q_heads * head_dim), 6004);
    const auto iq = random_floats(size_t(nq * n_idx_heads * idx_dim), 6005);
    auto d_q = upload(q, stream);
    auto d_iq = upload(iq, stream);
    auto d_q_pos = upload(q_pos, stream);
    auto d_scores = must(gpu::DeviceBuffer::create(0, size_t(nq * (ctx / compress_ratio)) * sizeof(float)));
    auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(nq * n_sel_max) * sizeof(int32_t)));
    auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(nq) * sizeof(int32_t)));
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(nq * n_q_heads * head_dim) * sizeof(float)));

    // Score explicitly so we can verify exact top-k against scores on host.
    kernels::qsa_indexer_score(as<float>(d_iq.data()), as<uint16_t>(d_idx_pool.data()), idx_pool_page_stride,
                               as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                               as<float>(d_scores.data()), nq, ctx / compress_ratio, page_tokens, n_idx_heads, idx_dim,
                               compress_ratio, stream.get());

    const size_t idx_ws = kernels::qsa_indexer_workspace_bytes(nq, ctx, compress_ratio, top_k);
    const size_t att_ws = kernels::qsa_attend_workspace_bytes(nq, n_q_heads, n_kv_heads, head_dim, n_sel_max);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max(idx_ws, att_ws)));
    // The score kernel leaves the row beyond n_visible untouched. Fill the workspace with a hostile value first: a
    // radix pass that read the tail would select those cells and fail the exact top-k check below.
    {
        const std::vector<float> junk(idx_ws / sizeof(float) + 1, 3.0e38f);
        gpu::copy_async(d_ws.data(), junk.data(), junk.size() * sizeof(float), stream);
        stream.sync();
    }

    kernels::qsa_indexer_select(as<float>(d_iq.data()), as<uint16_t>(d_idx_pool.data()), idx_pool_page_stride,
                                as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx, page_tokens,
                                n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), idx_ws}, stream.get());

    auto run_attend = [&](kernels::AttendPath path) {
        kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, d_k_cache.data(), k_page_stride_bytes, d_v_cache.data(),
                                   k_page_stride_bytes, as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()),
                                   nullptr, as<int32_t>(d_pt.data()), n_pages, as<float>(d_out.data()), nq, n_sel_max,
                                   page_tokens, n_q_heads, n_kv_heads, head_dim, 0.0f, {d_ws.data(), att_ws},
                                   stream.get(), path);
        return download<float>(d_out, size_t(nq * n_q_heads * head_dim), stream);
    };

    const auto scores = download<float>(d_scores, size_t(nq * (ctx / compress_ratio)), stream);
    const auto sel_pos = download<int32_t>(d_sel_pos, size_t(nq * n_sel_max), stream);
    const auto sel_cnt = download<int32_t>(d_sel_cnt, size_t(nq), stream);
    const auto got = run_attend(kernels::AttendPath::simt);

    constexpr int64_t n_blocks_total = ctx / compress_ratio; // 2048
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t pos = q_pos[size_t(i)];
        const int64_t n_vis = (int64_t(pos) + 1) / compress_ratio;
        const int64_t tail_len = (int64_t(pos) + 1) % compress_ratio;
        CHECK(sel_cnt[size_t(i)] == int32_t(top_k + tail_len));

        // Exact reference top-512 blocks on host (ties broken by lower block index).
        std::vector<int32_t> order(static_cast<size_t>(n_vis));
        std::iota(order.begin(), order.end(), 0);
        const float* srow = scores.data() + i * n_blocks_total;
        std::stable_sort(order.begin(), order.end(), [srow](int32_t a, int32_t b) { return srow[a] > srow[b]; });
        std::set<int32_t> ref_blocks(order.begin(), order.begin() + n_top_blocks);

        std::set<int32_t> got_blocks;
        const int32_t* prow = sel_pos.data() + i * n_sel_max;
        for (int64_t j = 0; j < n_top_blocks; ++j) {
            const int32_t base = prow[j * compress_ratio];
            REQUIRE(base % compress_ratio == 0);
            for (int64_t r = 0; r < compress_ratio; ++r)
                CHECK(prow[j * compress_ratio + r] == base + int32_t(r));
            got_blocks.insert(base / int32_t(compress_ratio));
        }
        CHECK(got_blocks == ref_blocks);

        for (int64_t r = 0; r < tail_len; ++r)
            CHECK(prow[top_k + r] == int32_t(n_vis * compress_ratio + r));
        for (int64_t j = top_k + tail_len; j < n_sel_max; ++j)
            CHECK(prow[j] == -1);
    }

    const auto ref = cpu_gqa_fp64(q, k_rt, v_rt, sel_pos, sel_cnt, nq, n_sel_max, n_q_heads, n_kv_heads, head_dim);
    const Metrics m = compare_f32(got, ref);
    std::printf("[oracle] qsa_sparse_8192   nq=4  rel_rms=%.3e max_abs=%.3e", m.rel_rms, m.max_abs);
    CHECK(m.rel_rms < 1e-5);
    CHECK(m.max_abs < 1e-4);
    // Gated on the dispatch's own predicate: where it is false, forcing the tensor-core path silently runs the SIMT
    // kernel (`qsa.h`) and the bound would compare SIMT with itself.
    if (kernels::qsa_attend_tensor_core_supported()) {
        const Metrics m_tc = compare_f32(run_attend(kernels::AttendPath::tensor_core), ref);
        std::printf(" | tc rel_rms=%.3e max_abs=%.3e", m_tc.rel_rms, m_tc.max_abs);
        CHECK(m_tc.rel_rms < 2e-6);
        CHECK(m_tc.max_abs < 1e-5);
    }
    std::printf("\n");
}

namespace {

// CPU fp64 indexer score rows: sum_h relu(q[t,h] . k[s,b]) / sqrt(dim) over b < min(n_visible, max_blocks).
std::vector<float> cpu_indexer_scores(const std::vector<float>& q, const std::vector<float>& keys,
                                      const std::vector<int32_t>& seq_ids, const std::vector<int32_t>& pos,
                                      int64_t n_blocks, int64_t max_blocks, int64_t heads, int64_t dim,
                                      int64_t compress_ratio) {
    const int64_t T = int64_t(pos.size());
    std::vector<float> out(size_t(T * max_blocks), 0.0f);
    const double scale = 1.0 / std::sqrt(double(dim));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t s = seq_ids.empty() ? 0 : seq_ids[size_t(t)];
        int64_t nv = std::min<int64_t>((int64_t(pos[size_t(t)]) + 1) / compress_ratio, max_blocks);
        for (int64_t b = 0; b < nv; ++b) {
            double total = 0.0;
            for (int64_t h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int64_t d = 0; d < dim; ++d)
                    dot += double(q[size_t((t * heads + h) * dim + d)]) *
                           double(keys[size_t((s * n_blocks + b) * dim + d)]);
                total += std::max(dot * scale, 0.0);
            }
            out[size_t(t * max_blocks + b)] = float(total);
        }
    }
    return out;
}

} // namespace

TEST_CASE("QSA indexer score tiling, tails and multi-sequence batch against fp64") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t bpp = page_tokens / compress_ratio; // 16
    constexpr int64_t pool_page_stride = bpp * idx_dim;

    struct Case {
        int64_t n_seqs;
        int64_t n_seq_tokens;
        int64_t base_pos;
        int64_t pos_step;
        int64_t n_blocks;
        int64_t n_heads;
    };
    // Covers: 1-token and partial token tiles, tiles with 1..3 block tiles, a block-tile tail, a depth-0 row inside a
    // live tile, tiles that straddle sequences (non-uniform), a multi-sequence decode batch where every tile is
    // non-uniform, and a 2-head geometry whose two padded head slots must stay zero.
    const std::vector<Case> cases{
        {1, 9, 0, 0, 16, 4},         {1, 129, 0, 0, 40, 4},      {1, 600, 0, 0, 160, 4},
        {1, 600, 5000, 0, 1401, 4},  {2, 5, 900, 2000, 1000, 4}, {3, 9, 4000, 3000, 2510, 4},
        {8, 1, 10000, 500, 3380, 4}, {1, 600, 0, 0, 160, 2},
    };

    for (const Case& c : cases) {
        CAPTURE(c.n_seqs);
        CAPTURE(c.n_seq_tokens);
        CAPTURE(c.base_pos);
        const int64_t T = c.n_seqs * c.n_seq_tokens;
        const int64_t n_pages = (c.n_blocks + bpp - 1) / bpp;
        const int64_t pt_stride = n_pages;

        std::vector<int32_t> seq_ids(static_cast<size_t>(T));
        std::vector<int32_t> pos(static_cast<size_t>(T));
        int64_t max_nv = 0;
        for (int64_t s = 0; s < c.n_seqs; ++s) {
            for (int64_t i = 0; i < c.n_seq_tokens; ++i) {
                const size_t t = size_t(s * c.n_seq_tokens + i);
                seq_ids[t] = int32_t(s);
                pos[t] = int32_t(c.base_pos + s * c.pos_step + i);
                max_nv = std::max<int64_t>(max_nv, (int64_t(pos[t]) + 1) / compress_ratio);
            }
        }
        REQUIRE(max_nv <= c.n_blocks);
        const int64_t max_blocks = max_nv + 3;

        std::vector<int32_t> pt(static_cast<size_t>(c.n_seqs * pt_stride));
        std::vector<uint16_t> k_paged(size_t(c.n_seqs * n_pages * pool_page_stride), 0);
        std::vector<float> keys_rt(size_t(c.n_seqs * c.n_blocks * idx_dim));
        const auto keys_raw = random_floats(size_t(c.n_seqs * c.n_blocks * idx_dim), uint64_t(7000 + c.n_blocks));
        for (int64_t s = 0; s < c.n_seqs; ++s) {
            // A rotation is a permutation for any page count, unlike a modular stride (63 = 7 * 9 would collide).
            for (int64_t p = 0; p < n_pages; ++p)
                pt[size_t(s * pt_stride + p)] = int32_t(s * n_pages + (p + 1 + n_pages / 2) % n_pages);
            for (int64_t b = 0; b < c.n_blocks; ++b) {
                const int64_t pp = int64_t(pt[size_t(s * pt_stride + b / bpp)]);
                for (int64_t d = 0; d < idx_dim; ++d) {
                    const size_t src = size_t((s * c.n_blocks + b) * idx_dim + d);
                    const uint16_t h = ggml_fp32_to_fp16(keys_raw[src]);
                    k_paged[size_t(pp * pool_page_stride + (b % bpp) * idx_dim + d)] = h;
                    keys_rt[src] = ggml_fp16_to_fp32(h);
                }
            }
        }

        const auto q = random_floats(size_t(T * c.n_heads * idx_dim), uint64_t(8000 + T));
        const std::vector<float> sentinel(size_t(T * max_blocks), -12345.0f);
        auto d_q = upload(q, stream);
        auto d_k = upload(k_paged, stream);
        auto d_pt = upload(pt, stream);
        auto d_pos = upload(pos, stream);
        auto d_seq = upload(seq_ids, stream);
        auto d_scores = upload(sentinel, stream);

        kernels::qsa_indexer_score(as<float>(d_q.data()), as<uint16_t>(d_k.data()), pool_page_stride,
                                   as<int32_t>(d_pos.data()), c.n_seqs > 1 ? as<int32_t>(d_seq.data()) : nullptr,
                                   as<int32_t>(d_pt.data()), pt_stride, as<float>(d_scores.data()), T, max_blocks,
                                   page_tokens, c.n_heads, idx_dim, compress_ratio, stream.get());
        const auto got = download<float>(d_scores, size_t(T * max_blocks), stream);

        std::vector<float> got_vis, ref_vis;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t nv = std::min<int64_t>((int64_t(pos[size_t(t)]) + 1) / compress_ratio, max_blocks);
            for (int64_t b = 0; b < nv; ++b) {
                const float g = got[size_t(t * max_blocks + b)];
                CHECK(g != -12345.0f);
                got_vis.push_back(g);
            }
            // The tail beyond n_visible is not written, including a depth-0 row's whole row.
            for (int64_t b = nv; b < max_blocks; ++b)
                CHECK(got[size_t(t * max_blocks + b)] == -12345.0f);
        }
        const auto ref = cpu_indexer_scores(q, keys_rt, c.n_seqs > 1 ? seq_ids : std::vector<int32_t>{}, pos,
                                            c.n_blocks, max_blocks, c.n_heads, idx_dim, compress_ratio);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t nv = std::min<int64_t>((int64_t(pos[size_t(t)]) + 1) / compress_ratio, max_blocks);
            for (int64_t b = 0; b < nv; ++b)
                ref_vis.push_back(ref[size_t(t * max_blocks + b)]);
        }
        const Metrics m = compare_f32(got_vis, ref_vis);
        std::printf("[oracle] qsa_idx_tiles    seqs=%lld t/seq=%-4lld T=%-4lld blocks=%-5lld rel_rms=%.3e "
                    "max_abs=%.3e\n",
                    static_cast<long long>(c.n_seqs), static_cast<long long>(c.n_seq_tokens), static_cast<long long>(T),
                    static_cast<long long>(max_blocks), m.rel_rms, m.max_abs);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-4);
    }
}

TEST_CASE("QSA indexer score skips whole token tiles before the first live tile") {
    // 8,192 tokens at depth 0 with top_k = 2,048, so the select launches the score kernel with skip_if_le_blocks =
    // top_k / compress_ratio = 512: token tiles 0..255 (n_visible <= 512) exit at the skipped-tile continue and
    // tile 256 (tokens 2,048..2,055, n_visible 512..514) is the first live tile. The persistent grid strides token
    // tiles by Gx = min(1,024, 2 * SMs), so a CTA runs a skipped tile and then a live one (at Gx = 136: CTA 120 does
    // tiles 120 then 256). That is the geometry where the skipped-tile continue must not let the next tile's s_nv
    // write race the previous tile's read.
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_tokens = 8192;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t top_k = 2048;
    constexpr int64_t n_top_blocks = top_k / compress_ratio; // 512
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1;
    constexpr int64_t bpp = page_tokens / compress_ratio; // 16
    constexpr int64_t pool_page_stride = bpp * idx_dim;
    constexpr int64_t max_blocks = n_tokens / compress_ratio; // 2,048
    constexpr int64_t n_pages = max_blocks / bpp;             // 128

    static_assert((n_tokens + 8 - 1) / 8 > 256, "the geometry must contain skipped tiles before the first live one");
    static_assert((2051 + 1) / compress_ratio == n_top_blocks + 1, "token 2051 is the first live token");

    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 37 + 11) % n_pages);

    const auto keys = random_floats(size_t(max_blocks * idx_dim), 11001);
    std::vector<float> keys_rt(keys.size());
    std::vector<uint16_t> k_paged(size_t(n_pages * pool_page_stride), 0);
    for (int64_t b = 0; b < max_blocks; ++b) {
        const int64_t pp = int64_t(pt[size_t(b / bpp)]);
        for (int64_t d = 0; d < idx_dim; ++d) {
            const uint16_t h = ggml_fp32_to_fp16(keys[size_t(b * idx_dim + d)]);
            k_paged[size_t(pp * pool_page_stride + (b % bpp) * idx_dim + d)] = h;
            keys_rt[size_t(b * idx_dim + d)] = ggml_fp16_to_fp32(h);
        }
    }

    std::vector<int32_t> pos(static_cast<size_t>(n_tokens));
    std::iota(pos.begin(), pos.end(), 0);
    const auto q = random_floats(size_t(n_tokens * n_idx_heads * idx_dim), 11002);

    auto d_q = upload(q, stream);
    auto d_k = upload(k_paged, stream);
    auto d_pt = upload(pt, stream);
    auto d_pos = upload(pos, stream);
    auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * n_sel_max) * sizeof(int32_t)));
    auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * sizeof(int32_t)));

    const size_t ws_bytes = kernels::qsa_indexer_workspace_bytes(n_tokens, n_tokens, compress_ratio, top_k);
    REQUIRE(ws_bytes >= size_t(n_tokens * max_blocks) * sizeof(float));
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
    // Hostile fill: a live tile that was skipped (or a radix pass that read the tail) would select these cells.
    {
        const std::vector<float> junk(ws_bytes / sizeof(float), 3.0e38f);
        gpu::copy_async(d_ws.data(), junk.data(), junk.size() * sizeof(float), stream);
        stream.sync();
    }

    kernels::qsa_indexer_select(
        as<float>(d_q.data()), as<uint16_t>(d_k.data()), pool_page_stride, as<int32_t>(d_pos.data()), nullptr,
        as<int32_t>(d_pt.data()), n_pages, as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), n_tokens,
        n_tokens, page_tokens, n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), ws_bytes}, stream.get());

    const auto sel_cnt = download<int32_t>(d_sel_cnt, size_t(n_tokens), stream);
    const auto row = [&](int64_t t) {
        std::vector<int32_t> out(static_cast<size_t>(n_sel_max));
        gpu::copy_async(out.data(), as<int32_t>(d_sel_pos.data()) + t * n_sel_max, out.size() * sizeof(int32_t),
                        stream);
        stream.sync();
        return out;
    };

    // Neither needs scores: token 0 has no visible complete block, token 2,048 has exactly n_top_blocks, so the radix
    // emits the dense prefix without reading the workspace.
    for (const int64_t t : {int64_t(0), int64_t(2048)}) {
        CAPTURE(t);
        const int64_t count = std::min<int64_t>(t + 1, n_sel_max);
        CHECK(sel_cnt[size_t(t)] == int32_t(count));
        const auto r = row(t);
        for (int64_t j = 0; j < count; ++j)
            CHECK(r[size_t(j)] == int32_t(j));
        for (int64_t j = count; j < n_sel_max; ++j)
            CHECK(r[size_t(j)] == -1);
    }

    // Live tokens: tile 256's first token, the exact skip boundary, a later tile, and the last token. Compare the
    // selected block set against the exact top-512 on host from the fp64 score formula.
    const std::vector<int64_t> live{2051, 2055, 2176, 4096, 8191};
    std::vector<int32_t> q_pos;
    std::vector<float> q_sub;
    for (const int64_t t : live) {
        q_pos.push_back(int32_t(t));
        q_sub.insert(q_sub.end(), q.begin() + t * n_idx_heads * idx_dim, q.begin() + (t + 1) * n_idx_heads * idx_dim);
    }
    const auto ref =
        cpu_indexer_scores(q_sub, keys_rt, {}, q_pos, max_blocks, max_blocks, n_idx_heads, idx_dim, compress_ratio);
    for (size_t i = 0; i < live.size(); ++i) {
        const int64_t t = live[i];
        CAPTURE(t);
        const int64_t nv = (t + 1) / compress_ratio;
        const int64_t tail_len = (t + 1) % compress_ratio;
        CHECK(sel_cnt[size_t(t)] == int32_t(top_k + tail_len));

        std::vector<int32_t> order(static_cast<size_t>(nv));
        std::iota(order.begin(), order.end(), 0);
        const float* srow = ref.data() + i * max_blocks;
        std::stable_sort(order.begin(), order.end(), [srow](int32_t a, int32_t b) { return srow[a] > srow[b]; });
        const std::set<int32_t> ref_blocks(order.begin(), order.begin() + n_top_blocks);

        const auto r = row(t);
        std::set<int32_t> got_blocks;
        for (int64_t j = 0; j < n_top_blocks; ++j) {
            const int32_t base = r[size_t(j * compress_ratio)];
            REQUIRE(base % compress_ratio == 0);
            for (int64_t e = 0; e < compress_ratio; ++e)
                CHECK(r[size_t(j * compress_ratio + e)] == base + int32_t(e));
            got_blocks.insert(base / int32_t(compress_ratio));
        }
        CHECK(got_blocks == ref_blocks);
        for (int64_t e = 0; e < tail_len; ++e)
            CHECK(r[size_t(top_k + e)] == int32_t(nv * compress_ratio + e));
        for (int64_t j = top_k + tail_len; j < n_sel_max; ++j)
            CHECK(r[size_t(j)] == -1);
    }
    std::printf("[oracle] qsa_idx_skip     T=%lld first_live_tile=256 live_sampled=%zu\n",
                static_cast<long long>(n_tokens), live.size());
}

TEST_CASE("QSA indexer score replays a graph captured at depth 0 at a deep context") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t bpp = page_tokens / compress_ratio;
    constexpr int64_t pool_page_stride = bpp * idx_dim;
    constexpr int64_t deep_pos = 30000; // n_visible = 7500 blocks, 117 block tiles
    constexpr int64_t max_blocks = 8192;
    const int64_t n_blocks = (deep_pos + 1) / compress_ratio;
    const int64_t n_pages = (n_blocks + bpp - 1) / bpp;

    // Capture-time positions put all tokens at depth 0, where the device-side bound is 0 blocks.
    const std::vector<int32_t> shallow{0};
    const std::vector<int32_t> deep{int32_t(deep_pos)};
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p + 1 + n_pages / 2) % n_pages);
    std::vector<uint16_t> k_paged(size_t(n_pages * pool_page_stride), 0);
    const auto keys = random_floats(size_t(n_blocks * idx_dim), 9001);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t pp = int64_t(pt[size_t(b / bpp)]);
        for (int64_t d = 0; d < idx_dim; ++d)
            k_paged[size_t(pp * pool_page_stride + (b % bpp) * idx_dim + d)] =
                ggml_fp32_to_fp16(keys[size_t(b * idx_dim + d)]);
    }
    const auto q = random_floats(size_t(n_idx_heads * idx_dim), 9002);

    auto d_q = upload(q, stream);
    auto d_k = upload(k_paged, stream);
    auto d_pt = upload(pt, stream);
    auto d_pos = upload(shallow, stream);
    auto d_cap_scores = must(gpu::DeviceBuffer::create(0, size_t(max_blocks) * sizeof(float)));
    auto d_ref_scores = must(gpu::DeviceBuffer::create(0, size_t(max_blocks) * sizeof(float)));

    gpu::Graph::begin_capture(stream);
    kernels::qsa_indexer_score(as<float>(d_q.data()), as<uint16_t>(d_k.data()), pool_page_stride,
                               as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                               as<float>(d_cap_scores.data()), 1, max_blocks, page_tokens, n_idx_heads, idx_dim,
                               compress_ratio, stream.get());
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));

    // Reprogram the positions buffer; the captured grid is one token tile, so only the device-side bound moves.
    gpu::copy_async(as<int32_t>(d_pos.data()), deep.data(), sizeof(int32_t), stream);
    graph.launch(stream, 0);
    stream.sync();

    kernels::qsa_indexer_score(as<float>(d_q.data()), as<uint16_t>(d_k.data()), pool_page_stride,
                               as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                               as<float>(d_ref_scores.data()), 1, max_blocks, page_tokens, n_idx_heads, idx_dim,
                               compress_ratio, stream.get());
    const auto cap = download<float>(d_cap_scores, size_t(max_blocks), stream);
    const auto ref = download<float>(d_ref_scores, size_t(max_blocks), stream);

    const int64_t nv = (deep_pos + 1) / compress_ratio;
    bool same = true;
    for (int64_t b = 0; b < nv; ++b)
        same = same && cap[size_t(b)] == ref[size_t(b)];
    std::printf("[oracle] qsa_idx_graph    captured_depth=0 replay_depth=%lld visible=%lld same=%d\n",
                static_cast<long long>(deep_pos), static_cast<long long>(nv), int(same));
    CHECK(same);
}
