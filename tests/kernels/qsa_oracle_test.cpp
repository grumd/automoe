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
#include "kernels/qsa.h"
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
    const std::vector<Case> cases{{1, 16}, {7, 16}, {1, 1024}, {7, 1024}, {512, 1024}};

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
        std::vector<float> got_vis, ref_vis;
        for (int64_t t = 0; t < c.T; ++t) {
            const int64_t n_vis = (int64_t(pos[size_t(t)]) + 1) / compress_ratio;
            for (int64_t b = 0; b < c.n_pool; ++b) {
                const size_t idx = size_t(t * c.n_pool + b);
                if (b < n_vis) {
                    got_vis.push_back(got[idx]);
                    ref_vis.push_back(ref[idx]);
                } else {
                    CHECK(std::isinf(got[idx]));
                    CHECK(got[idx] < 0.0f);
                }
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

        kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), nullptr, as<int32_t>(d_all_pos.data()),
                               nullptr, as<int32_t>(d_pt.data()), n_pages, as<uint16_t>(d_k_cache.data()),
                               k_page_stride, as<uint16_t>(d_v_cache.data()), k_page_stride, nullptr, 0, ctx,
                               page_tokens, n_kv_heads, head_dim, 0, stream.get());

        // Fast-path selection (ctx <= 2051 -> 0 workspace).
        CHECK(kernels::qsa_indexer_workspace_bytes(nq, ctx, compress_ratio, top_k) == 0);
        kernels::qsa_indexer_select(nullptr, nullptr, 0, as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()),
                                    n_pages, as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx,
                                    page_tokens, 4, 128, compress_ratio, top_k, {}, stream.get());

        const size_t att_ws = kernels::qsa_attend_workspace_bytes(nq, n_q_heads, n_kv_heads, head_dim, n_sel_max);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(att_ws, 256)));
        auto run_attend = [&](kernels::AttendPath path) {
            kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, as<uint16_t>(d_k_cache.data()), k_page_stride,
                                       as<uint16_t>(d_v_cache.data()), k_page_stride, as<int32_t>(d_sel_pos.data()),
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

    kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik.data()),
                           as<int32_t>(d_all_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                           as<uint16_t>(d_k_cache.data()), k_page_stride, as<uint16_t>(d_v_cache.data()), k_page_stride,
                           as<uint16_t>(d_idx_raw.data()), idx_raw_page_stride, ctx, page_tokens, n_kv_heads, head_dim,
                           idx_dim, stream.get());
    kernels::qsa_pool_keys(as<uint16_t>(d_idx_raw.data()), idx_raw_page_stride, nullptr, 1e-6f, 64, 1e7f,
                           as<int32_t>(d_all_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                           as<uint16_t>(d_idx_pool.data()), idx_pool_page_stride, ctx, page_tokens, idx_dim,
                           compress_ratio, stream.get());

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

    kernels::qsa_indexer_select(as<float>(d_iq.data()), as<uint16_t>(d_idx_pool.data()), idx_pool_page_stride,
                                as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx, page_tokens,
                                n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), idx_ws}, stream.get());

    auto run_attend = [&](kernels::AttendPath path) {
        kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, as<uint16_t>(d_k_cache.data()), k_page_stride,
                                   as<uint16_t>(d_v_cache.data()), k_page_stride, as<int32_t>(d_sel_pos.data()),
                                   as<int32_t>(d_sel_cnt.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                   as<float>(d_out.data()), nq, n_sel_max, page_tokens, n_q_heads, n_kv_heads, head_dim,
                                   0.0f, {d_ws.data(), att_ws}, stream.get(), path);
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
