// Fast synthetic tests for absorbed MLA SWA and sparse attention (src/kernels/arch/mla_attend.cu):
// - SWA (64 heads, window 512, sinks, boundary spike at cell - window vs cell - window + 1)
// - Sparse (32 heads, sinks, up to 2048 selected cells, -1 padding, sel_count vs nullptr, empty selections)
// - F16 and Q8_0 KV (written via mla_append_kv, verifying V aliases the first 512 dims of K and 16 Q8_0 scales)
// - FP64 CPU reference checks, split-K vs single-block, SIMT vs tensor-core parity
// - Flat-indexed tiered VRAM mode (page_table == nullptr) for F16 and Q8_0
// - Multi-sequence & non-trivial page tables, zero-token guards, cells < 0
// - CUDA graph capture/replay across varying contexts (shallow capture -> deep replay)

#include "../gpu/gpu_test.h"
#include "gguf/quant.h"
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
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <doctest.h>
#include <numeric>
#include <vector>

using namespace am;
using am::test::as;
using am::test::must;
using am::test::random_floats;

namespace {

constexpr int64_t kKvLoraRank = 512;
constexpr int64_t kQkRopeDim = 64;
constexpr int64_t kQkHeadDim = 576;
constexpr float kModelScale = 1.0f / 16.0f; // 1 / sqrt(256)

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

struct ErrorMetrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

ErrorMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_d2 = 0.0;
    double sum_r2 = 0.0;
    double max_a = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]));
        const double d = double(got[i]) - double(ref[i]);
        sum_d2 += d * d;
        sum_r2 += double(ref[i]) * double(ref[i]);
        max_a = std::max(max_a, std::abs(d));
    }
    const double denom = std::sqrt(sum_r2);
    return {denom > 0.0 ? std::sqrt(sum_d2) / denom : std::sqrt(sum_d2), max_a};
}

// Round-trip a 576-wide K row through F16 or Q8_0 (matching kv_encode.cuh).
std::vector<float> quant_rt_k(const std::vector<float>& k_all, int64_t n_rows, KvType kv_type) {
    std::vector<float> rt(k_all.size(), 0.0f);
    if (kv_type == KvType::F16) {
        for (size_t i = 0; i < k_all.size(); ++i)
            rt[i] = __half2float(__float2half(k_all[i]));
    } else {
        for (int64_t r = 0; r < n_rows; ++r) {
            const float* src = k_all.data() + r * kQkHeadDim;
            float* dst = rt.data() + r * kQkHeadDim;
            for (int64_t g = 0; g < kQkHeadDim / kKvQ8GroupSize; ++g) {
                float amax = 0.0f;
                for (int64_t i = 0; i < kKvQ8GroupSize; ++i)
                    amax = std::max(amax, std::abs(src[g * kKvQ8GroupSize + i]));
                const __half dh = __float2half(std::min(amax / 127.0f, 65504.0f));
                const float df = __half2float(dh);
                const float inv = df != 0.0f ? (1.0f / df) : 0.0f;
                for (int64_t i = 0; i < kKvQ8GroupSize; ++i) {
                    const int q = std::clamp(int(std::nearbyint(src[g * kKvQ8GroupSize + i] * inv)), -127, 127);
                    dst[g * kKvQ8GroupSize + i] = float(q) * df;
                }
            }
        }
    }
    return rt;
}

// CPU FP64 absorbed MLA attention over per-token lists of key rows in k_rt [total_rows, 576], V = first 512 dims.
std::vector<float> cpu_mla_fp64(const std::vector<float>& q, const std::vector<float>& k_rt,
                                const std::vector<std::vector<int64_t>>& key_rows, const std::vector<float>& sinks,
                                int64_t n_tokens, int64_t n_q_heads, float scale) {
    std::vector<float> out(size_t(n_tokens * n_q_heads * kKvLoraRank), 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const auto& rows = key_rows[size_t(t)];
        if (rows.empty())
            continue;
        std::vector<double> scores(rows.size());
        for (int64_t h = 0; h < n_q_heads; ++h) {
            const float* qp = q.data() + (t * n_q_heads + h) * kQkHeadDim;
            double max_s = -1e300;
            for (size_t i = 0; i < rows.size(); ++i) {
                const float* kp = k_rt.data() + rows[i] * kQkHeadDim;
                double dot = 0.0;
                for (int64_t d = 0; d < kQkHeadDim; ++d)
                    dot += double(qp[d]) * double(kp[d]);
                scores[i] = dot * double(scale);
                max_s = std::max(max_s, scores[i]);
            }
            if (!sinks.empty())
                max_s = std::max(max_s, double(sinks[size_t(h)]));
            double sum_p = !sinks.empty() ? std::exp(double(sinks[size_t(h)]) - max_s) : 0.0;
            std::vector<double> acc(size_t(kKvLoraRank), 0.0);
            for (size_t i = 0; i < rows.size(); ++i) {
                const double p = std::exp(scores[i] - max_s);
                sum_p += p;
                const float* vp = k_rt.data() + rows[i] * kQkHeadDim;
                for (int64_t d = 0; d < kKvLoraRank; ++d)
                    acc[size_t(d)] += p * double(vp[d]);
            }
            float* op = out.data() + (t * n_q_heads + h) * kKvLoraRank;
            for (int64_t d = 0; d < kKvLoraRank; ++d)
                op[d] = sum_p > 0.0 ? float(acc[size_t(d)] / sum_p) : 0.0f;
        }
    }
    return out;
}

// Helper to append [total_rows, 576] into a paged K-only cache via mla_append_kv.
void populate_paged_k(const std::vector<float>& k_all, const std::vector<int32_t>& cells,
                      const std::vector<int32_t>& seq_ids, const std::vector<int32_t>& pt, int64_t pt_stride,
                      int64_t page_tokens, KvType kv_type, gpu::DeviceBuffer& d_k_cache, int64_t k_page_stride_bytes,
                      const gpu::Stream& stream) {
    const int64_t n = int64_t(cells.size());
    std::vector<float> cmpr(size_t(n * kKvLoraRank));
    std::vector<float> pe(size_t(n * kQkRopeDim));
    for (int64_t i = 0; i < n; ++i) {
        std::memcpy(cmpr.data() + i * kKvLoraRank, k_all.data() + i * kQkHeadDim, size_t(kKvLoraRank) * sizeof(float));
        std::memcpy(pe.data() + i * kQkRopeDim, k_all.data() + i * kQkHeadDim + kKvLoraRank,
                    size_t(kQkRopeDim) * sizeof(float));
    }
    auto d_cmpr = upload(cmpr, stream);
    auto d_pe = upload(pe, stream);
    auto d_cells = upload(cells, stream);
    auto d_seq = upload(seq_ids, stream);
    auto d_pt = upload(pt, stream);
    kernels::mla_append_kv(as<float>(d_cmpr.data()), as<float>(d_pe.data()), nullptr, nullptr,
                           as<int32_t>(d_cells.data()), seq_ids.empty() ? nullptr : as<int32_t>(d_seq.data()),
                           as<int32_t>(d_pt.data()), pt_stride, d_k_cache.data(), k_page_stride_bytes, nullptr, 0, n,
                           page_tokens, 0, kv_type, stream.get());
    stream.sync();
}

} // namespace

TEST_CASE("mla_attend_swa: 64 heads, window 512, sinks, F16 and Q8_0, split-K and TC parity") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_q_heads = 64;
    constexpr int64_t window = 512;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t ctx = 700;
    constexpr int64_t n_pages = (ctx + page_tokens - 1) / page_tokens; // 11

    // Shuffled page table.
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 7 + 3) % n_pages);

    std::vector<float> k_all = random_floats(size_t(ctx * kQkHeadDim), 101);
    // Spike K/V at window boundary cells for cell = 699 (window = 512 -> visible [188..699], invisible 187).
    for (int64_t c : {int64_t(187), int64_t(188)}) {
        for (int64_t d = 0; d < kKvLoraRank; ++d)
            k_all[size_t(c * kQkHeadDim + d)] = (c == 187 ? 50.0f : -12.0f);
    }

    std::vector<int32_t> all_cells(static_cast<size_t>(ctx));
    std::iota(all_cells.begin(), all_cells.end(), 0);

    // Sinks with varied signs, including a large positive sink and a very negative sink.
    std::vector<float> sinks = random_floats(size_t(n_q_heads), 102);
    for (float& s : sinks)
        s *= 4.0f;
    sinks[0] = 25.0f;
    sinks[1] = -30.0f;

    for (KvType kv_type : {KvType::F16, KvType::Q8_0}) {
        const int64_t row_bytes = int64_t(am::kv_row_bytes(kv_type, kQkHeadDim));
        const int64_t k_page_stride_bytes = page_tokens * row_bytes;
        auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride_bytes)));
        populate_paged_k(k_all, all_cells, {}, pt, n_pages, page_tokens, kv_type, d_k_cache, k_page_stride_bytes,
                         stream);
        const auto k_rt = quant_rt_k(k_all, ctx, kv_type);
        auto d_pt = upload(pt, stream);
        auto d_sinks = upload(sinks, stream);

        // Decode batch (T=4 -> split-K) and prefill batch (T=20 -> TC auto path, fewer/single split).
        for (int64_t T : {int64_t(4), int64_t(20)}) {
            std::vector<int32_t> q_cells(static_cast<size_t>(T));
            for (int64_t t = 0; t < T; ++t) {
                if (t == 0)
                    q_cells[size_t(t)] = -1; // degenerate cell < 0 -> zeros even with sinks
                else if (t == 1)
                    q_cells[size_t(t)] = 0;
                else if (t == 2)
                    q_cells[size_t(t)] = 511;
                else
                    q_cells[size_t(t)] = int32_t(ctx - 1 - ((t - 3) % 10));
            }
            const auto q = random_floats(size_t(T * n_q_heads * kQkHeadDim), uint64_t(200 + T + int(kv_type)));

            std::vector<std::vector<int64_t>> key_rows(static_cast<size_t>(T));
            for (int64_t t = 0; t < T; ++t) {
                const int64_t c = q_cells[size_t(t)];
                if (c < 0)
                    continue;
                const int64_t lo = std::max<int64_t>(0, c - window + 1);
                for (int64_t j = lo; j <= c; ++j)
                    key_rows[size_t(t)].push_back(j);
            }

            auto d_q = upload(q, stream);
            auto d_cells = upload(q_cells, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * kKvLoraRank) * sizeof(float)));
            const size_t ws_bytes = kernels::mla_attend_swa_workspace_bytes(T, n_q_heads, ctx, window);
            if (T == 4)
                CHECK(ws_bytes > 0); // verify split-K path is exercised
            auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
            const kernels::Workspace ws =
                ws_bytes > 0 ? kernels::Workspace{d_ws.data(), ws_bytes} : kernels::Workspace{};

            for (bool use_sinks : {false, true}) {
                CAPTURE(int(kv_type));
                CAPTURE(T);
                CAPTURE(use_sinks);
                const auto ref = cpu_mla_fp64(q, k_rt, key_rows, use_sinks ? sinks : std::vector<float>{}, T, n_q_heads,
                                              kModelScale);
                const float* sinks_ptr = use_sinks ? as<float>(d_sinks.data()) : nullptr;

                kernels::mla_attend_swa(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes, sinks_ptr,
                                        as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                        as<float>(d_out.data()), T, ctx, window, page_tokens, n_q_heads, kModelScale,
                                        kv_type, ws, stream.get(), kernels::MlaAttendPath::simt);
                const auto got_simt = download<float>(d_out, ref.size(), stream);
                const ErrorMetrics ms = compare_f32(got_simt, ref);
                // Cell 187 has a 50.0 spike (visible to cell 511), so max_abs scales with ~50x output magnitude.
                CHECK(ms.rel_rms < 1e-5);
                CHECK(ms.max_abs < 1e-3);

                // Degenerate token 0 (cell < 0) must be exact zeros even with sinks.
                for (int64_t i = 0; i < n_q_heads * kKvLoraRank; ++i)
                    CHECK(got_simt[size_t(i)] == 0.0f);

                if (kernels::mla_attend_tensor_core_supported()) {
                    kernels::mla_attend_swa(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes, sinks_ptr,
                                            as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                            as<float>(d_out.data()), T, ctx, window, page_tokens, n_q_heads,
                                            kModelScale, kv_type, ws, stream.get(),
                                            kernels::MlaAttendPath::tensor_core);
                    const auto got_tc = download<float>(d_out, ref.size(), stream);
                    const ErrorMetrics mt = compare_f32(got_tc, ref);
                    // Q8_0 TC dequantizes int8*d to f16 before MMA, adding ~1 f16 ULP (~0.03125 at magnitude 50.0).
                    // F16 max_abs also scales with the 50.0 boundary spike visible to cell 511.
                    CHECK(mt.rel_rms < (kv_type == KvType::F16 ? 2e-6 : 5e-4));
                    CHECK(mt.max_abs < (kv_type == KvType::F16 ? 1e-3 : 5e-2));
                    for (int64_t i = 0; i < n_q_heads * kKvLoraRank; ++i)
                        CHECK(got_tc[size_t(i)] == 0.0f);
                }
            }
        }
    }
}

TEST_CASE("mla_attend_swa: single-split vs multi-split parity with sinks and multi-sequence paging") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_q_heads = 64;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_seqs = 2;
    constexpr int64_t seq_ctx = 192;
    constexpr int64_t pages_per_seq = seq_ctx / page_tokens; // 3
    constexpr int64_t total_pages = n_seqs * pages_per_seq;

    std::vector<int32_t> pt(static_cast<size_t>(total_pages));
    for (int64_t i = 0; i < total_pages; ++i)
        pt[size_t(i)] = int32_t((i * 5 + 1) % total_pages);

    const auto k_all = random_floats(size_t(n_seqs * seq_ctx * kQkHeadDim), 301);
    std::vector<int32_t> all_cells(size_t(n_seqs * seq_ctx));
    std::vector<int32_t> all_seqs(size_t(n_seqs * seq_ctx));
    for (int64_t s = 0; s < n_seqs; ++s) {
        for (int64_t c = 0; c < seq_ctx; ++c) {
            all_cells[size_t(s * seq_ctx + c)] = int32_t(c);
            all_seqs[size_t(s * seq_ctx + c)] = int32_t(s);
        }
    }

    const int64_t row_bytes = int64_t(am::kv_row_bytes(KvType::F16, kQkHeadDim));
    const int64_t k_page_stride_bytes = page_tokens * row_bytes;
    auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(total_pages * k_page_stride_bytes)));
    populate_paged_k(k_all, all_cells, all_seqs, pt, pages_per_seq, page_tokens, KvType::F16, d_k_cache,
                     k_page_stride_bytes, stream);
    const auto k_rt = quant_rt_k(k_all, n_seqs * seq_ctx, KvType::F16);

    // Interleaved multi-seq query tokens, window = 128.
    constexpr int64_t window = 128;
    const std::vector<int32_t> q_cells{15, 190, 185, 64};
    const std::vector<int32_t> q_seqs{0, 1, 0, 1};
    const int64_t T = int64_t(q_cells.size());
    const auto q = random_floats(size_t(T * n_q_heads * kQkHeadDim), 302);
    auto sinks = random_floats(size_t(n_q_heads), 303);
    for (float& s : sinks)
        s *= 3.0f;

    std::vector<std::vector<int64_t>> key_rows(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t s = q_seqs[size_t(t)];
        const int64_t c = q_cells[size_t(t)];
        const int64_t lo = std::max<int64_t>(0, c - window + 1);
        for (int64_t j = lo; j <= c; ++j)
            key_rows[size_t(t)].push_back(s * seq_ctx + j);
    }
    const auto ref = cpu_mla_fp64(q, k_rt, key_rows, sinks, T, n_q_heads, kModelScale);

    auto d_q = upload(q, stream);
    auto d_cells = upload(q_cells, stream);
    auto d_seqs = upload(q_seqs, stream);
    auto d_pt = upload(pt, stream);
    auto d_sinks = upload(sinks, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));

    const size_t ws_bytes = kernels::mla_attend_swa_workspace_bytes(T, n_q_heads, seq_ctx, window);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    kernels::mla_attend_swa(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes, as<float>(d_sinks.data()),
                            as<int32_t>(d_cells.data()), as<int32_t>(d_seqs.data()), as<int32_t>(d_pt.data()),
                            pages_per_seq, as<float>(d_out.data()), T, seq_ctx, window, page_tokens, n_q_heads,
                            kModelScale, KvType::F16, {d_ws.data(), ws_bytes}, stream.get());
    const auto got = download<float>(d_out, ref.size(), stream);
    const ErrorMetrics m = compare_f32(got, ref);
    CHECK(m.rel_rms < 1e-5);
    CHECK(m.max_abs < 1e-4);

    // Zero-token guard: must not touch output.
    kernels::mla_attend_swa(nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, seq_ctx, window,
                            page_tokens, n_q_heads, kModelScale, KvType::F16, {}, stream.get());
    CHECK(kernels::mla_attend_swa_workspace_bytes(0, n_q_heads, seq_ctx, window) == 0);
    stream.sync();
}

TEST_CASE("mla_attend_sparse: 32 heads, up to 2048 cells, sinks, F16/Q8_0, flat tiered mode and edge cases") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_q_heads = 32;
    constexpr int64_t n_sel_max = 2048;
    constexpr int64_t page_tokens = 64;
    constexpr int64_t ctx = 2560;
    constexpr int64_t n_pages = ctx / page_tokens; // 40

    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 13 + 7) % n_pages);

    const auto k_all = random_floats(size_t(ctx * kQkHeadDim), 401);
    std::vector<int32_t> all_cells(static_cast<size_t>(ctx));
    std::iota(all_cells.begin(), all_cells.end(), 0);

    std::vector<float> sinks = random_floats(size_t(n_q_heads), 402);
    for (float& s : sinks)
        s *= 3.5f;
    sinks[0] = 20.0f;

    // 4 tokens: empty (sel_count=0), tiny with -1 holes, medium (37), full 2048 cells.
    constexpr int64_t T = 4;
    std::vector<int32_t> sel_pos(size_t(T * n_sel_max), -1);
    std::vector<int32_t> sel_cnt{0, 10, 37, 2048};
    // Token 1: 10 entries in sel_cnt, with -1 holes inside [0..9].
    for (int64_t j = 0; j < 10; ++j)
        sel_pos[size_t(1 * n_sel_max + j)] = (j % 3 == 0) ? -1 : int32_t(j * 17 + 5);
    // Token 2: 37 scattered cells.
    for (int64_t j = 0; j < 37; ++j)
        sel_pos[size_t(2 * n_sel_max + j)] = int32_t(j * 61 + 3);
    // Token 3: 2048 cells spanning the full context.
    for (int64_t j = 0; j < 2048; ++j)
        sel_pos[size_t(3 * n_sel_max + j)] = int32_t((j * 5) % ctx);

    std::vector<std::vector<int64_t>> key_rows(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < sel_cnt[size_t(t)]; ++j) {
            const int32_t p = sel_pos[size_t(t * n_sel_max + j)];
            if (p >= 0)
                key_rows[size_t(t)].push_back(p);
        }
    }

    const auto q = random_floats(size_t(T * n_q_heads * kQkHeadDim), 403);
    auto d_q = upload(q, stream);
    auto d_sel = upload(sel_pos, stream);
    auto d_cnt = upload(sel_cnt, stream);
    auto d_pt = upload(pt, stream);
    auto d_sinks = upload(sinks, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * kKvLoraRank) * sizeof(float)));

    const size_t ws_bytes = kernels::mla_attend_sparse_workspace_bytes(T, n_q_heads, n_sel_max);
    CHECK(ws_bytes > 0);
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
    const kernels::Workspace ws{d_ws.data(), ws_bytes};

    for (KvType kv_type : {KvType::F16, KvType::Q8_0}) {
        const int64_t row_bytes = int64_t(am::kv_row_bytes(kv_type, kQkHeadDim));
        const int64_t k_page_stride_bytes = page_tokens * row_bytes;
        auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride_bytes)));
        populate_paged_k(k_all, all_cells, {}, pt, n_pages, page_tokens, kv_type, d_k_cache, k_page_stride_bytes,
                         stream);
        const auto k_rt = quant_rt_k(k_all, ctx, kv_type);
        const auto ref = cpu_mla_fp64(q, k_rt, key_rows, sinks, T, n_q_heads, kModelScale);

        // Paged mode with sel_count and with sel_count == nullptr (relying on -1 padding).
        for (bool pass_cnt : {true, false}) {
            CAPTURE(int(kv_type));
            CAPTURE(pass_cnt);
            kernels::mla_attend_sparse(
                as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes, as<float>(d_sinks.data()),
                as<int32_t>(d_sel.data()), pass_cnt ? as<int32_t>(d_cnt.data()) : nullptr, nullptr,
                as<int32_t>(d_pt.data()), n_pages, as<float>(d_out.data()), T, n_sel_max, page_tokens, n_q_heads,
                kModelScale, kv_type, ws, stream.get(), kernels::MlaAttendPath::simt);
            const auto got = download<float>(d_out, ref.size(), stream);
            const ErrorMetrics m = compare_f32(got, ref);
            CHECK(m.rel_rms < 1e-5);
            CHECK(m.max_abs < 1e-4);
            for (int64_t i = 0; i < n_q_heads * kKvLoraRank; ++i)
                CHECK(got[size_t(i)] == 0.0f); // token 0 is empty
        }

        if (kernels::mla_attend_tensor_core_supported()) {
            kernels::mla_attend_sparse(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes,
                                       as<float>(d_sinks.data()), as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()),
                                       nullptr, as<int32_t>(d_pt.data()), n_pages, as<float>(d_out.data()), T,
                                       n_sel_max, page_tokens, n_q_heads, kModelScale, kv_type, ws, stream.get(),
                                       kernels::MlaAttendPath::tensor_core);
            const auto got_tc = download<float>(d_out, ref.size(), stream);
            const ErrorMetrics mt = compare_f32(got_tc, ref);
            CHECK(mt.rel_rms < (kv_type == KvType::F16 ? 2e-6 : 5e-4));
            CHECK(mt.max_abs < (kv_type == KvType::F16 ? 2e-5 : 5e-3));
        }

        // Flat-indexed tiered VRAM mode (page_table == nullptr): populate flat slab using identity 1-page table.
        auto d_flat_k = must(gpu::DeviceBuffer::create(0, size_t(ctx * row_bytes)));
        const std::vector<int32_t> id_pt{0};
        populate_paged_k(k_all, all_cells, {}, id_pt, 1, ctx, kv_type, d_flat_k, ctx * row_bytes, stream);

        for (kernels::MlaAttendPath path : {kernels::MlaAttendPath::simt, kernels::MlaAttendPath::tensor_core}) {
            if (path == kernels::MlaAttendPath::tensor_core && !kernels::mla_attend_tensor_core_supported())
                continue;
            kernels::mla_attend_sparse(as<float>(d_q.data()), d_flat_k.data(), 0, as<float>(d_sinks.data()),
                                       as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), nullptr, nullptr, 0,
                                       as<float>(d_out.data()), T, n_sel_max, 0, n_q_heads, kModelScale, kv_type, ws,
                                       stream.get(), path);
            const auto got_flat = download<float>(d_out, ref.size(), stream);
            const ErrorMetrics mf = compare_f32(got_flat, ref);
            const bool is_tc_q8 = path == kernels::MlaAttendPath::tensor_core && kv_type == KvType::Q8_0;
            CHECK(mf.rel_rms < (is_tc_q8 ? 5e-4 : 1e-5));
            CHECK(mf.max_abs < (is_tc_q8 ? 5e-3 : 1e-4));
        }
    }

    // Zero-token guard.
    kernels::mla_attend_sparse(nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0,
                               n_sel_max, 0, n_q_heads, kModelScale, KvType::F16, {}, stream.get());
    CHECK(kernels::mla_attend_sparse_workspace_bytes(0, n_q_heads, n_sel_max) == 0);
    stream.sync();
}

TEST_CASE("mla_attend_swa and mla_attend_sparse: CUDA graph capture and replay across varying contexts") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t ctx = 1024;
    constexpr int64_t n_pages = ctx / page_tokens;
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t p = 0; p < n_pages; ++p)
        pt[size_t(p)] = int32_t((p * 11 + 5) % n_pages);

    const auto k_all = random_floats(size_t(ctx * kQkHeadDim), 501);
    std::vector<int32_t> all_cells(static_cast<size_t>(ctx));
    std::iota(all_cells.begin(), all_cells.end(), 0);
    const int64_t row_bytes = int64_t(am::kv_row_bytes(KvType::F16, kQkHeadDim));
    const int64_t k_page_stride_bytes = page_tokens * row_bytes;
    auto d_k_cache = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_page_stride_bytes)));
    populate_paged_k(k_all, all_cells, {}, pt, n_pages, page_tokens, KvType::F16, d_k_cache, k_page_stride_bytes,
                     stream);
    const auto k_rt = quant_rt_k(k_all, ctx, KvType::F16);
    auto d_pt = upload(pt, stream);

    // 1. SWA decode graph: capture at cell = 3, replay at cell = 900 (window = 512).
    {
        constexpr int64_t n_q_heads = 64;
        constexpr int64_t window = 512;
        const auto q = random_floats(size_t(n_q_heads * kQkHeadDim), 502);
        const auto sinks = random_floats(size_t(n_q_heads), 503);
        auto d_q = upload(q, stream);
        auto d_sinks = upload(sinks, stream);
        auto d_cell = upload(std::vector<int32_t>{3}, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_q_heads * kKvLoraRank) * sizeof(float)));
        const size_t ws_bytes = kernels::mla_attend_swa_workspace_bytes(1, n_q_heads, ctx, window);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
        stream.sync();

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        REQUIRE(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal) == cudaSuccess);
        kernels::mla_attend_swa(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes, as<float>(d_sinks.data()),
                                as<int32_t>(d_cell.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<float>(d_out.data()), 1, ctx, window, page_tokens, n_q_heads, kModelScale,
                                KvType::F16, {d_ws.data(), ws_bytes}, stream.get());
        REQUIRE(cudaStreamEndCapture(stream.get(), &graph) == cudaSuccess);
        REQUIRE(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

        for (int32_t c : {int32_t(3), int32_t(900)}) {
            gpu::copy_async(d_cell.data(), &c, sizeof(int32_t), stream);
            REQUIRE(cudaGraphLaunch(exec, stream.get()) == cudaSuccess);
            const auto got = download<float>(d_out, size_t(n_q_heads * kKvLoraRank), stream);
            std::vector<std::vector<int64_t>> rows(1);
            for (int64_t j = std::max<int64_t>(0, c - window + 1); j <= c; ++j)
                rows[0].push_back(j);
            const auto ref = cpu_mla_fp64(q, k_rt, rows, sinks, 1, n_q_heads, kModelScale);
            const ErrorMetrics m = compare_f32(got, ref);
            CHECK(m.rel_rms < 1e-5);
            CHECK(m.max_abs < 1e-4);
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // 2. Sparse decode graph: capture at 4 selected cells, replay at 1024 selected cells.
    {
        constexpr int64_t n_q_heads = 32;
        constexpr int64_t n_sel_max = 1024;
        const auto q = random_floats(size_t(n_q_heads * kQkHeadDim), 504);
        const auto sinks = random_floats(size_t(n_q_heads), 505);
        std::vector<int32_t> sel_shallow(size_t(n_sel_max), -1);
        for (int32_t i = 0; i < 4; ++i)
            sel_shallow[size_t(i)] = i * 10;
        auto d_q = upload(q, stream);
        auto d_sinks = upload(sinks, stream);
        auto d_sel = upload(sel_shallow, stream);
        auto d_cnt = upload(std::vector<int32_t>{4}, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_q_heads * kKvLoraRank) * sizeof(float)));
        const size_t ws_bytes = kernels::mla_attend_sparse_workspace_bytes(1, n_q_heads, n_sel_max);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
        stream.sync();

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        REQUIRE(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal) == cudaSuccess);
        kernels::mla_attend_sparse(as<float>(d_q.data()), d_k_cache.data(), k_page_stride_bytes,
                                   as<float>(d_sinks.data()), as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()),
                                   nullptr, as<int32_t>(d_pt.data()), n_pages, as<float>(d_out.data()), 1, n_sel_max,
                                   page_tokens, n_q_heads, kModelScale, KvType::F16, {d_ws.data(), ws_bytes},
                                   stream.get());
        REQUIRE(cudaStreamEndCapture(stream.get(), &graph) == cudaSuccess);
        REQUIRE(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

        // Replay with 1024 selected cells.
        std::vector<int32_t> sel_deep(static_cast<size_t>(n_sel_max));
        std::iota(sel_deep.begin(), sel_deep.end(), 0);
        const int32_t cnt_deep = int32_t(n_sel_max);
        gpu::copy_async(d_sel.data(), sel_deep.data(), sel_deep.size() * sizeof(int32_t), stream);
        gpu::copy_async(d_cnt.data(), &cnt_deep, sizeof(int32_t), stream);
        REQUIRE(cudaGraphLaunch(exec, stream.get()) == cudaSuccess);
        const auto got = download<float>(d_out, size_t(n_q_heads * kKvLoraRank), stream);

        std::vector<std::vector<int64_t>> rows(1);
        for (int32_t p : sel_deep)
            rows[0].push_back(p);
        const auto ref = cpu_mla_fp64(q, k_rt, rows, sinks, 1, n_q_heads, kModelScale);
        const ErrorMetrics m = compare_f32(got, ref);
        CHECK(m.rel_rms < 1e-5);
        CHECK(m.max_abs < 1e-4);

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
}
