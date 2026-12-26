// Paged attention (kernels::attend) against ggml_flash_attn_ext on the CUDA backend. Each sequence's K/V is written
// through kv_write into a shuffled, NaN-poisoned page pool; ggml reads the same f16 K/V gathered contiguously, padded
// to its 256-row KV stride, with the equivalent causal / sliding-window mask. Reports rel-RMS and max-abs against
// ggml, and both kernels' rel-RMS against an fp64 host reference on a few rows.

#include "attention_test_util.h"
#include "ggml_oracle.h"
#include "gpu/device.h"

#include <cstdio>
#include <doctest.h>
#include <ggml.h>
#include <map>

using namespace am;
using am::test::as;
using am::test::must;

namespace {

struct Case {
    const char* name = "";
    int D = 0;
    int n_kv_heads = 0;
    int gqa = 0;
    int window = 0;
    std::vector<test::AttnSeq> seqs;
    bool interleave = false; // decode tokens of several sequences in mixed order
    bool spike = false;      // V rows at the window boundary cells are large, so an off-by-one shows
    KvType kv_type = KvType::F16;
};

struct Batch {
    std::vector<float> q; // [n_tokens][n_q][D]
    std::vector<int32_t> cells, seq_ids;
    std::vector<int> token_of; // batch row -> (seq, index) flattened: seq * 1e6 + i
};

// ggml's output for one sequence's tokens (rows in sequence order).
std::vector<float> ggml_reference(const Case& c, const test::HostKv& kv, int ctx, const std::vector<float>& q_rows,
                                  const std::vector<int>& cells, float scale) {
    const int n_q = c.n_kv_heads * c.gqa;
    const int n_tok = int(cells.size());
    const int ctx_pad = (ctx + 255) / 256 * 256;
    const size_t per_cell = size_t(c.n_kv_heads) * size_t(c.D);
    std::vector<ggml_fp16_t> k16(size_t(ctx_pad) * per_cell, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> v16(k16.size(), ggml_fp32_to_fp16(0.0f));
    for (size_t i = 0; i < size_t(ctx) * per_cell; ++i) {
        k16[i] = ggml_fp32_to_fp16(kv.k[i]);
        v16[i] = ggml_fp32_to_fp16(kv.v[i]);
    }
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> mask(size_t(ctx_pad) * size_t(n_tok), ninf);
    for (int t = 0; t < n_tok; ++t) {
        const int lo = c.window > 0 ? std::max(0, cells[size_t(t)] - c.window + 1) : 0;
        for (int j = lo; j <= cells[size_t(t)]; ++j)
            mask[size_t(t) * size_t(ctx_pad) + size_t(j)] = zero;
    }
    const oracle::Input in[] = {
        {GGML_TYPE_F32, {c.D, n_q, n_tok, 1}, q_rows.data()},
        {GGML_TYPE_F16, {c.D, c.n_kv_heads, ctx_pad, 1}, k16.data()},
        {GGML_TYPE_F16, {c.D, c.n_kv_heads, ctx_pad, 1}, v16.data()},
        {GGML_TYPE_F16, {ctx_pad, n_tok, 1, 1}, mask.data()},
    };
    return oracle::run(in, [scale](ggml_context* ctx_g, std::span<ggml_tensor* const> t) {
        ggml_tensor* qp = ggml_permute(ctx_g, t[0], 0, 2, 1, 3);
        ggml_tensor* kp = ggml_permute(ctx_g, t[1], 0, 2, 1, 3);
        ggml_tensor* vp = ggml_permute(ctx_g, t[2], 0, 2, 1, 3);
        return ggml_flash_attn_ext(ctx_g, qp, kp, vp, t[3], scale, 0.0f, 0.0f);
    });
}

void run_case(const Case& c, const gpu::Stream& stream) {
    const int n_q = c.n_kv_heads * c.gqa;
    const int D = c.D;
    const float scale = 1.0f / std::sqrt(float(D));
    const size_t row = size_t(n_q) * size_t(D);

    std::vector<int> ctx;
    for (const test::AttnSeq& s : c.seqs)
        ctx.push_back(s.ctx);
    test::PagedCache cache = test::make_cache(D, c.n_kv_heads, ctx, 17 + uint64_t(D), stream, 64, 3, c.kv_type);
    std::vector<test::HostKv> kv, ref_kv;
    for (size_t s = 0; s < c.seqs.size(); ++s) {
        kv.push_back(test::random_kv(c.seqs[s].ctx, c.n_kv_heads, D, 1000 * s + uint64_t(c.seqs[s].ctx)));
        if (c.spike && c.window > 0) {
            // The first cell each step token can and cannot see.
            const int first = c.seqs[s].ctx - c.seqs[s].n_tokens;
            for (int t = first; t < c.seqs[s].ctx; ++t) {
                for (int cell : {t - c.window, t - c.window + 1}) {
                    if (cell < 0)
                        continue;
                    for (size_t i = 0; i < size_t(c.n_kv_heads) * D; ++i)
                        kv[s].v[size_t(cell) * size_t(c.n_kv_heads) * D + i] = 64.0f;
                }
            }
        }
        test::fill_cache(cache, int(s), kv[s], c.seqs[s].ctx, stream);
        ref_kv.push_back(c.kv_type == KvType::Q8_0 ? test::q8_0_host_kv(kv[s], D) : kv[s]);
    }

    // The batch: each sequence's step tokens, optionally interleaved round-robin.
    std::vector<std::pair<int, int>> order; // (seq, token index)
    if (c.interleave) {
        int max_n = 0;
        for (const test::AttnSeq& s : c.seqs)
            max_n = std::max(max_n, s.n_tokens);
        for (int i = 0; i < max_n; ++i)
            for (size_t s = 0; s < c.seqs.size(); ++s)
                if (i < c.seqs[s].n_tokens)
                    order.push_back({int(s), i});
    } else {
        for (size_t s = 0; s < c.seqs.size(); ++s)
            for (int i = 0; i < c.seqs[s].n_tokens; ++i)
                order.push_back({int(s), i});
    }
    const int n_tokens = int(order.size());
    std::vector<float> q = test::random_floats(size_t(n_tokens) * row, 99 + uint64_t(n_tokens));
    for (float& x : q)
        x *= 3.0f;
    std::vector<int32_t> cells(static_cast<size_t>(n_tokens)), seq_ids(static_cast<size_t>(n_tokens));
    int max_ctx = 1;
    for (int r = 0; r < n_tokens; ++r) {
        const auto [s, i] = order[size_t(r)];
        cells[size_t(r)] = c.seqs[size_t(s)].ctx - c.seqs[size_t(s)].n_tokens + i;
        seq_ids[size_t(r)] = s;
        max_ctx = std::max(max_ctx, c.seqs[size_t(s)].ctx);
    }

    gpu::DeviceBuffer qd = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    gpu::DeviceBuffer od = must(gpu::DeviceBuffer::create(0, q.size() * sizeof(float)));
    gpu::DeviceBuffer cd = must(gpu::DeviceBuffer::create(0, cells.size() * sizeof(int32_t)));
    gpu::DeviceBuffer sd = must(gpu::DeviceBuffer::create(0, cells.size() * sizeof(int32_t)));
    gpu::copy_async(qd.data(), q.data(), q.size() * sizeof(float), stream);
    gpu::copy_async(cd.data(), cells.data(), cells.size() * sizeof(int32_t), stream);
    gpu::copy_async(sd.data(), seq_ids.data(), seq_ids.size() * sizeof(int32_t), stream);
    const size_t ws_bytes = kernels::attend_workspace_bytes(n_tokens, n_q, cache.view, max_ctx, c.window);
    gpu::DeviceBuffer ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    kernels::attend(as<float>(qd.data()), int64_t(row), cache.view, as<int32_t>(cd.data()), as<int32_t>(sd.data()),
                    as<float>(od.data()), n_tokens, n_q, max_ctx, c.window, scale, {ws.data(), ws_bytes},
                    stream.get());
    std::vector<float> got(q.size());
    gpu::copy_async(got.data(), od.data(), got.size() * sizeof(float), stream);
    stream.sync();

    // ggml per sequence, scattered back to batch rows.
    std::vector<float> ref(q.size());
    for (size_t s = 0; s < c.seqs.size(); ++s) {
        std::vector<int> rows_s;
        for (int r = 0; r < n_tokens; ++r)
            if (seq_ids[size_t(r)] == int(s))
                rows_s.push_back(r);
        std::vector<float> q_s(rows_s.size() * row);
        std::vector<int> cells_s(rows_s.size());
        for (size_t i = 0; i < rows_s.size(); ++i) {
            std::copy_n(q.begin() + std::ptrdiff_t(size_t(rows_s[i]) * row), row, q_s.begin() + std::ptrdiff_t(i * row));
            cells_s[i] = cells[size_t(rows_s[i])];
        }
        const std::vector<float> out_s = ggml_reference(c, ref_kv[s], c.seqs[s].ctx, q_s, cells_s, scale);
        REQUIRE(out_s.size() == q_s.size());
        for (size_t i = 0; i < rows_s.size(); ++i)
            std::copy_n(out_s.begin() + std::ptrdiff_t(i * row), row, ref.begin() + std::ptrdiff_t(size_t(rows_s[i]) * row));
    }
    const test::ErrMetrics m = test::compare_rows(got.data(), ref.data(), got.size());

    // fp64 on the first, middle and last batch rows.
    std::vector<int> check_rows = {0, n_tokens / 2, n_tokens - 1};
    std::sort(check_rows.begin(), check_rows.end());
    check_rows.erase(std::unique(check_rows.begin(), check_rows.end()), check_rows.end());
    std::vector<double> exact(check_rows.size() * row);
    std::vector<float> got_rows(exact.size()), ref_rows(exact.size());
    for (size_t i = 0; i < check_rows.size(); ++i) {
        const size_t r = size_t(check_rows[i]);
        test::reference_row(q.data() + r * row, ref_kv[size_t(seq_ids[r])], n_q, c.n_kv_heads, D, cells[r], c.window, scale,
                            exact.data() + i * row);
        std::copy_n(got.begin() + std::ptrdiff_t(r * row), row, got_rows.begin() + std::ptrdiff_t(i * row));
        std::copy_n(ref.begin() + std::ptrdiff_t(r * row), row, ref_rows.begin() + std::ptrdiff_t(i * row));
    }
    const test::ErrMetrics e_ours = test::compare_rows(got_rows.data(), exact.data(), exact.size());
    const test::ErrMetrics e_ggml = test::compare_rows(ref_rows.data(), exact.data(), exact.size());

    std::string shape;
    for (const test::AttnSeq& s : c.seqs)
        shape += (shape.empty() ? "" : "+") + std::to_string(s.n_tokens) + "@" + std::to_string(s.ctx);
    std::printf("[oracle] attend %-10s D=%-3d gqa=%d kvh=%d win=%-4d kv=%-4s %-28s vs ggml rel_rms=%.2e max_abs=%.2e "
                "| vs fp64 ours=%.2e ggml=%.2e\n",
                c.name, D, c.gqa, c.n_kv_heads, c.window, kv_type_name(c.kv_type), shape.c_str(), m.rel_rms, m.max_abs,
                e_ours.rel_rms, e_ggml.rel_rms);
    std::fflush(stdout);
    CAPTURE(c.name);
    CAPTURE(shape);
    CHECK(std::isfinite(m.rel_rms));
    // Both kernels round Q*scale, P and the VKQ accumulator to f16, so where their tiling or context split differs
    // they differ by up to their own error against fp64 (about 1e-2 at 33k cells).
    CHECK(m.rel_rms < 1e-2);
    // As exact as ggml.
    CHECK(e_ours.rel_rms < 2.0 * e_ggml.rel_rms + 2e-4);
}

} // namespace

TEST_CASE("attend matches ggml_flash_attn_ext: head dims x GQA x context x step") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::attention_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const std::pair<int, int> shapes[] = {{1, 1},       {63, 1},       {63, 2},       {63, 8},       {63, 16},
                                          {64, 1},      {64, 16},      {1025, 1},     {1025, 2},     {1025, 8},
                                          {1025, 16},   {1025, 512},   {4096, 4096},  {33000, 1},    {33000, 16},
                                          {33000, 512}, {33000, 4096}};
    for (const int D : {128, 256, 512}) {
        for (const int gqa : {2, 8}) {
            for (const auto& [ctx, n] : shapes) {
                Case c;
                c.name = "causal";
                c.D = D;
                c.gqa = gqa;
                c.n_kv_heads = gqa == 2 ? 4 : 2;
                c.seqs = {{ctx, n}};
                run_case(c, stream);
            }
        }
    }
}

TEST_CASE("attend matches ggml_flash_attn_ext: sliding window edges") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::attention_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    // Gemma's sliding layers: D 256, 16 Q heads over 8 KV heads, window 1024. Tokens at cells 1023, 1024 and 1025:
    // the first still sees cell 0, the others drop cells 0 and 1.
    const std::vector<std::vector<test::AttnSeq>> steps = {
        {{1026, 3}}, {{1024, 1}}, {{1025, 1}}, {{1026, 1}}, {{1600, 512}}, {{4096, 4096}}, {{33000, 1}}, {{33000, 16}}};
    for (const auto& seqs : steps) {
        Case c;
        c.name = "window";
        c.D = 256;
        c.gqa = 2;
        c.n_kv_heads = 8;
        c.window = 1024;
        c.spike = true;
        c.seqs = seqs;
        run_case(c, stream);
    }
    for (const int D : {128, 512}) {
        Case c;
        c.name = "window";
        c.D = D;
        c.gqa = 8;
        c.n_kv_heads = 2;
        c.window = 1024;
        c.spike = true;
        c.seqs = {{1026, 3}};
        run_case(c, stream);
        c.seqs = {{2100, 512}};
        run_case(c, stream);
    }
}

TEST_CASE("attend matches ggml_flash_attn_ext: several sequences with their own page tables") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::attention_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    {
        Case c;
        c.name = "multi-seq";
        c.D = 256;
        c.gqa = 2;
        c.n_kv_heads = 8;
        c.window = 1024;
        c.interleave = true;
        c.seqs = {{700, 1}, {2000, 8}, {100, 100}, {1500, 1}};
        run_case(c, stream);
    }
    {
        Case c;
        c.name = "multi-seq";
        c.D = 512;
        c.gqa = 8;
        c.n_kv_heads = 2;
        c.seqs = {{33000, 1}, {64, 1}, {1025, 16}, {4100, 512}};
        run_case(c, stream);
        c.interleave = true;
        c.seqs = {{9000, 1}, {64, 1}, {300, 1}, {5000, 1}, {1, 1}, {130, 2}};
        run_case(c, stream);
    }
    {
        Case c;
        c.name = "multi-seq";
        c.D = 128;
        c.gqa = 2;
        c.n_kv_heads = 4;
        c.interleave = true;
        c.seqs = {{500, 4}, {70, 4}, {3000, 4}};
        run_case(c, stream);
    }
}

TEST_CASE("attend matches ggml_flash_attn_ext: Q8_0 KV cache") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::attention_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const std::pair<int, int> shapes[] = {{1, 1}, {63, 1}, {1025, 1}, {1025, 16}, {4096, 4096}};
    for (const int D : {64, 128, 256, 512}) {
        for (const int gqa : {2, 8}) {
            for (const auto& [ctx, n] : shapes) {
                Case c;
                c.name = "q8_0";
                c.D = D;
                c.gqa = gqa;
                c.n_kv_heads = gqa == 2 ? 4 : 2;
                c.seqs = {{ctx, n}};
                c.kv_type = KvType::Q8_0;
                run_case(c, stream);
            }
        }
    }
    // Gemma's sliding shape at the window edges and several sequences with their own page tables.
    {
        Case c;
        c.name = "q8_0-win";
        c.D = 256;
        c.gqa = 2;
        c.n_kv_heads = 8;
        c.window = 1024;
        c.spike = true;
        c.kv_type = KvType::Q8_0;
        c.seqs = {{1026, 3}};
        run_case(c, stream);
        c.seqs = {{2100, 512}};
        run_case(c, stream);
    }
    {
        Case c;
        c.name = "q8_0-multi";
        c.D = 512;
        c.gqa = 8;
        c.n_kv_heads = 2;
        c.interleave = true;
        c.kv_type = KvType::Q8_0;
        c.seqs = {{9000, 1}, {64, 1}, {300, 1}, {5000, 1}, {1, 1}, {130, 2}};
        run_case(c, stream);
    }
}
