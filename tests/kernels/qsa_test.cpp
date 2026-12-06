// QSA kernel unit/GPU tests:
// - T = 0 guards
// - incomplete tail edge cases (pos % 4 == 0, 1, 2, 3) on fast and sparse paths
// - exact tie-breaking (lower block index wins) & workspace-bounded query chunking
// - strided Q ([q | gate] interleaved per head) bit-exact with contiguous Q
// - split-K vs single-block consistency
// - CUDA graph capture and replay of decode (T = 1, n_seqs = 1..8)

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/qsa.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <numeric>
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

// Simple aligned paged slab for kernel-only tests (without depending on runtime).
struct PagedSlabs {
    int64_t page_tokens = 0;
    int64_t n_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t idx_dim = 0;
    int64_t compress_ratio = 0;
    int64_t k_page_stride = 0;
    int64_t idx_raw_page_stride = 0;
    int64_t idx_pool_page_stride = 0;
    gpu::DeviceBuffer k_buf;
    gpu::DeviceBuffer v_buf;
    gpu::DeviceBuffer idx_raw_buf;
    gpu::DeviceBuffer idx_pool_buf;

    static PagedSlabs create(int64_t n_pages, int64_t page_tokens, int64_t n_kv_heads, int64_t head_dim,
                             int64_t idx_dim, int64_t compress_ratio) {
        auto pad128 = [](int64_t n) { return (n + 127) / 128 * 128; };
        const int64_t k_stride = pad128(page_tokens * n_kv_heads * head_dim);
        const int64_t raw_stride = pad128(page_tokens * idx_dim);
        const int64_t pool_stride = pad128((page_tokens / compress_ratio) * idx_dim);
        return PagedSlabs{
            .page_tokens = page_tokens,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .idx_dim = idx_dim,
            .compress_ratio = compress_ratio,
            .k_page_stride = k_stride,
            .idx_raw_page_stride = raw_stride,
            .idx_pool_page_stride = pool_stride,
            .k_buf = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_stride) * sizeof(uint16_t))),
            .v_buf = must(gpu::DeviceBuffer::create(0, size_t(n_pages * k_stride) * sizeof(uint16_t))),
            .idx_raw_buf = must(gpu::DeviceBuffer::create(0, size_t(n_pages * raw_stride) * sizeof(uint16_t))),
            .idx_pool_buf = must(gpu::DeviceBuffer::create(0, size_t(n_pages * pool_stride) * sizeof(uint16_t))),
        };
    }

    uint16_t* k() const { return as<uint16_t>(k_buf.data()); }
    uint16_t* v() const { return as<uint16_t>(v_buf.data()); }
    uint16_t* idx_raw() const { return as<uint16_t>(idx_raw_buf.data()); }
    uint16_t* idx_pool() const { return as<uint16_t>(idx_pool_buf.data()); }
};

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    return m;
}

} // namespace

TEST_CASE("QSA kernels T=0 guards") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    CHECK(kernels::qsa_indexer_workspace_bytes(0, 8192, 4, 2048) == 0);
    CHECK(kernels::qsa_indexer_workspace_bytes(16, 2051, 4, 2048) == 0);
    CHECK(kernels::qsa_attend_workspace_bytes(0, 16, 2, 256, 2051) == 0);

    kernels::qsa_append_kv(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 128, nullptr, 128, nullptr,
                           128, 0, 64, 2, 256, 128, stream.get());
    kernels::qsa_pool_keys(nullptr, 128, nullptr, 1e-6f, 64, 1e7f, nullptr, nullptr, nullptr, 1, nullptr, 128, 0, 64,
                           128, 4, stream.get());
    kernels::qsa_indexer_score(nullptr, nullptr, 128, nullptr, nullptr, nullptr, 1, nullptr, 0, 16, 64, 4, 128, 4,
                               stream.get());
    kernels::qsa_indexer_select(nullptr, nullptr, 128, nullptr, nullptr, nullptr, 1, nullptr, nullptr, 0, 8192, 64, 4,
                                128, 4, 2048, {}, stream.get());
    kernels::qsa_attend_sparse(nullptr, 0, 0, nullptr, 128, nullptr, 128, nullptr, nullptr, nullptr, nullptr, 1,
                               nullptr, 0, 2051, 64, 16, 2, 256, 0.0f, {}, stream.get());
    stream.sync();
}

TEST_CASE("QSA indexer tail edge cases (pos % 4 == 0, 1, 2, 3), tie-breaking, and chunked workspace") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t top_k = 16; // 4 blocks + up to 3 tail = 19 tokens
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1;
    constexpr int64_t n_pages = 2; // 128 tokens = 32 blocks
    constexpr int64_t ctx = 128;

    auto slabs = PagedSlabs::create(n_pages, page_tokens, 2, 64, idx_dim, compress_ratio);
    const std::vector<int32_t> pt{1, 0}; // reversed page order
    auto d_pt = upload(pt, stream);

    // Fill 128 tokens with identical raw keys -> every pooled block gets identical score (pure tie test!).
    // Wait: RoPE at first_pos differs per block, so to get exact ties on scores, set idx_q = 0 (all scores == 0.0f).
    std::vector<int32_t> all_pos(static_cast<size_t>(ctx));
    std::iota(all_pos.begin(), all_pos.end(), 0);
    auto d_all_pos = upload(all_pos, stream);
    auto d_k = upload(random_floats(size_t(ctx * 2 * 64), 11), stream);
    auto d_v = upload(random_floats(size_t(ctx * 2 * 64), 12), stream);
    auto d_ik = upload(random_floats(size_t(ctx * idx_dim), 13), stream);
    kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik.data()),
                           as<int32_t>(d_all_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages, slabs.k(),
                           slabs.k_page_stride, slabs.v(), slabs.k_page_stride, slabs.idx_raw(),
                           slabs.idx_raw_page_stride, ctx, page_tokens, 2, 64, idx_dim, stream.get());
    kernels::qsa_pool_keys(slabs.idx_raw(), slabs.idx_raw_page_stride, nullptr, 1e-6f, 64, 1e7f,
                           as<int32_t>(d_all_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages, slabs.idx_pool(),
                           slabs.idx_pool_page_stride, ctx, page_tokens, idx_dim, compress_ratio, stream.get());

    // Query positions covering fast-path (pos = 0,1,2,3,18) and sparse-path (pos = 40,41,42,43 -> pos%4 == 0,1,2,3).
    const std::vector<int32_t> q_pos{0, 1, 2, 3, 18, 40, 41, 42, 43};
    const int64_t nq = int64_t(q_pos.size());
    auto d_q_pos = upload(q_pos, stream);

    // All-zero queries -> every visible block scores 0.0f -> exact ties must select lowest blocks 0, 1, 2, 3!
    const std::vector<float> zero_q(size_t(nq * n_idx_heads * idx_dim), 0.0f);
    auto d_zero_q = upload(zero_q, stream);
    auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(nq * n_sel_max) * sizeof(int32_t)));
    auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(nq) * sizeof(int32_t)));

    const size_t full_ws = kernels::qsa_indexer_workspace_bytes(nq, ctx, compress_ratio, top_k);
    REQUIRE(full_ws > 0);
    auto d_ws = must(gpu::DeviceBuffer::create(0, full_ws));

    kernels::qsa_indexer_select(as<float>(d_zero_q.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx, page_tokens,
                                n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), full_ws}, stream.get());

    const auto sel_pos = download<int32_t>(d_sel_pos, size_t(nq * n_sel_max), stream);
    const auto sel_cnt = download<int32_t>(d_sel_cnt, size_t(nq), stream);

    for (int64_t i = 0; i < nq; ++i) {
        const int32_t pos = q_pos[size_t(i)];
        const int32_t n_vis_blocks = (pos + 1) / compress_ratio;
        const int32_t tail_len = (pos + 1) % compress_ratio;
        const int32_t expected_cnt = std::min<int32_t>(n_vis_blocks, 4) * 4 + tail_len;
        CHECK(sel_cnt[size_t(i)] == expected_cnt);

        const int32_t* row = sel_pos.data() + i * n_sel_max;
        if (pos + 1 <= n_sel_max) {
            for (int32_t j = 0; j < pos + 1; ++j)
                CHECK(row[j] == j);
        } else {
            // Ties broken by lower block index -> blocks 0,1,2,3 (tokens 0..15) + tail [n_vis_blocks*4 .. pos].
            for (int32_t j = 0; j < 16; ++j)
                CHECK(row[j] == j);
            for (int32_t r = 0; r < tail_len; ++r)
                CHECK(row[16 + r] == n_vis_blocks * 4 + r);
        }
        for (int32_t j = expected_cnt; j < n_sel_max; ++j)
            CHECK(row[j] == -1);
    }

    // Verify chunked workspace (only 2 rows of scores at a time) gives identical results to full workspace on random Q.
    auto d_rand_q = upload(random_floats(size_t(nq * n_idx_heads * idx_dim), 14), stream);
    kernels::qsa_indexer_select(as<float>(d_rand_q.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx, page_tokens,
                                n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), full_ws}, stream.get());
    const auto full_sel = download<int32_t>(d_sel_pos, size_t(nq * n_sel_max), stream);
    const auto full_cnt = download<int32_t>(d_sel_cnt, size_t(nq), stream);

    const size_t tiny_ws = size_t(2) * size_t(ctx / compress_ratio) * sizeof(float);
    kernels::qsa_indexer_select(as<float>(d_rand_q.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), nq, ctx, page_tokens,
                                n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), tiny_ws}, stream.get());
    const auto chunk_sel = download<int32_t>(d_sel_pos, size_t(nq * n_sel_max), stream);
    const auto chunk_cnt = download<int32_t>(d_sel_cnt, size_t(nq), stream);
    CHECK(chunk_sel == full_sel);
    CHECK(chunk_cnt == full_cnt);
}

TEST_CASE("QSA strided Q ([q|gate]) and split-K vs single-block consistency") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_q_heads = 16;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 256;
    constexpr int64_t n_pages = 33; // 2112 tokens
    constexpr int64_t ctx = 2051;

    auto slabs = PagedSlabs::create(n_pages, page_tokens, n_kv_heads, head_dim, 128, 4);
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    for (int64_t i = 0; i < n_pages; ++i)
        pt[size_t(i)] = int32_t((i * 7 + 3) % n_pages);
    auto d_pt = upload(pt, stream);

    std::vector<int32_t> kv_pos(static_cast<size_t>(ctx));
    std::iota(kv_pos.begin(), kv_pos.end(), 0);
    auto d_kv_pos = upload(kv_pos, stream);
    auto d_k = upload(random_floats(size_t(ctx * n_kv_heads * head_dim), 21), stream);
    auto d_v = upload(random_floats(size_t(ctx * n_kv_heads * head_dim), 22), stream);
    kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), nullptr, as<int32_t>(d_kv_pos.data()), nullptr,
                           as<int32_t>(d_pt.data()), n_pages, slabs.k(), slabs.k_page_stride, slabs.v(),
                           slabs.k_page_stride, nullptr, 0, ctx, page_tokens, n_kv_heads, head_dim, 0, stream.get());

    // Single token (T = 1) -> split-K (num_splits > 1).
    const auto q1 = random_floats(size_t(n_q_heads * head_dim), 23);
    auto d_q1 = upload(q1, stream);

    // Interleaved [q | gate] per head: [1, n_q_heads, 2, head_dim].
    std::vector<float> q1_interleaved(size_t(n_q_heads * 2 * head_dim), -99.0f);
    for (int64_t h = 0; h < n_q_heads; ++h)
        std::memcpy(q1_interleaved.data() + h * 2 * head_dim, q1.data() + h * head_dim, size_t(head_dim) * 4);
    auto d_q1_strided = upload(q1_interleaved, stream);

    std::vector<int32_t> sel1(static_cast<size_t>(ctx));
    std::iota(sel1.begin(), sel1.end(), 0);
    const std::vector<int32_t> cnt1{int32_t(ctx)};
    auto d_sel1 = upload(sel1, stream);
    auto d_cnt1 = upload(cnt1, stream);

    const size_t ws1_bytes = kernels::qsa_attend_workspace_bytes(1, n_q_heads, n_kv_heads, head_dim, ctx);
    CHECK(ws1_bytes > 0); // confirms split-K path is exercised
    auto d_ws1 = must(gpu::DeviceBuffer::create(0, ws1_bytes));
    auto d_out1 = must(gpu::DeviceBuffer::create(0, size_t(n_q_heads * head_dim) * sizeof(float)));
    auto d_out1_strided = must(gpu::DeviceBuffer::create(0, size_t(n_q_heads * head_dim) * sizeof(float)));

    kernels::qsa_attend_sparse(as<float>(d_q1.data()), 0, 0, slabs.k(), slabs.k_page_stride, slabs.v(),
                               slabs.k_page_stride, as<int32_t>(d_sel1.data()), as<int32_t>(d_cnt1.data()), nullptr,
                               as<int32_t>(d_pt.data()), n_pages, as<float>(d_out1.data()), 1, ctx, page_tokens,
                               n_q_heads, n_kv_heads, head_dim, 0.0f, {d_ws1.data(), ws1_bytes}, stream.get());

    kernels::qsa_attend_sparse(as<float>(d_q1_strided.data()), n_q_heads * 2 * head_dim, 2 * head_dim, slabs.k(),
                               slabs.k_page_stride, slabs.v(), slabs.k_page_stride, as<int32_t>(d_sel1.data()),
                               as<int32_t>(d_cnt1.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                               as<float>(d_out1_strided.data()), 1, ctx, page_tokens, n_q_heads, n_kv_heads, head_dim,
                               0.0f, {d_ws1.data(), ws1_bytes}, stream.get());

    const auto out_split = download<float>(d_out1, size_t(n_q_heads * head_dim), stream);
    const auto out_strided = download<float>(d_out1_strided, size_t(n_q_heads * head_dim), stream);
    CHECK(out_split == out_strided); // bit-exact!

    // Batch T = 256 -> single-block (num_splits == 1); token 0 has identical q1 and sel1.
    constexpr int64_t T_big = 256;
    const size_t ws_big = kernels::qsa_attend_workspace_bytes(T_big, n_q_heads, n_kv_heads, head_dim, ctx);
    CHECK(ws_big == 0); // confirms single-block path is exercised
    std::vector<float> q_big(size_t(T_big * n_q_heads * head_dim), 0.0f);
    std::memcpy(q_big.data(), q1.data(), q1.size() * sizeof(float));
    std::vector<int32_t> sel_big(size_t(T_big * ctx), -1);
    std::memcpy(sel_big.data(), sel1.data(), sel1.size() * sizeof(int32_t));
    std::vector<int32_t> cnt_big(size_t(T_big), 0);
    cnt_big[0] = int32_t(ctx);

    auto d_q_big = upload(q_big, stream);
    auto d_sel_big = upload(sel_big, stream);
    auto d_cnt_big = upload(cnt_big, stream);
    auto d_out_big = must(gpu::DeviceBuffer::create(0, size_t(T_big * n_q_heads * head_dim) * sizeof(float)));

    kernels::qsa_attend_sparse(as<float>(d_q_big.data()), 0, 0, slabs.k(), slabs.k_page_stride, slabs.v(),
                               slabs.k_page_stride, as<int32_t>(d_sel_big.data()), as<int32_t>(d_cnt_big.data()),
                               nullptr, as<int32_t>(d_pt.data()), n_pages, as<float>(d_out_big.data()), T_big, ctx,
                               page_tokens, n_q_heads, n_kv_heads, head_dim, 0.0f, {}, stream.get());

    const auto out_single_all = download<float>(d_out_big, size_t(n_q_heads * head_dim), stream);
    CHECK(max_abs_diff(out_split, out_single_all) < 1e-5);
}

TEST_CASE("QSA decode CUDA graph capture and replay (n_seqs = 1..8)") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_q_heads = 16;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 256;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t top_k = 64; // 16 blocks + 3 tail = 67 tokens
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1;
    constexpr int64_t pages_per_seq = 2; // 128 tokens per seq
    constexpr int64_t max_seqs = 8;
    constexpr int64_t max_ctx = pages_per_seq * page_tokens;

    auto slabs =
        PagedSlabs::create(max_seqs * pages_per_seq, page_tokens, n_kv_heads, head_dim, idx_dim, compress_ratio);

    std::vector<int32_t> pt(size_t(max_seqs * pages_per_seq));
    std::iota(pt.begin(), pt.end(), 0);
    auto d_pt = upload(pt, stream);

    // Pre-populate 100 tokens for each of 8 sequences so both sparse selection and tail are active.
    for (int s = 0; s < max_seqs; ++s) {
        std::vector<int32_t> p(100), sid(100, s);
        std::iota(p.begin(), p.end(), 0);
        auto dp = upload(p, stream);
        auto ds = upload(sid, stream);
        auto dk = upload(random_floats(size_t(100 * n_kv_heads * head_dim), uint64_t(100 + s)), stream);
        auto dv = upload(random_floats(size_t(100 * n_kv_heads * head_dim), uint64_t(200 + s)), stream);
        auto dik = upload(random_floats(size_t(100 * idx_dim), uint64_t(300 + s)), stream);
        kernels::qsa_append_kv(as<float>(dk.data()), as<float>(dv.data()), as<float>(dik.data()),
                               as<int32_t>(dp.data()), as<int32_t>(ds.data()), as<int32_t>(d_pt.data()), pages_per_seq,
                               slabs.k(), slabs.k_page_stride, slabs.v(), slabs.k_page_stride, slabs.idx_raw(),
                               slabs.idx_raw_page_stride, 100, page_tokens, n_kv_heads, head_dim, idx_dim,
                               stream.get());
        kernels::qsa_pool_keys(slabs.idx_raw(), slabs.idx_raw_page_stride, nullptr, 1e-6f, 64, 1e7f,
                               as<int32_t>(dp.data()), as<int32_t>(ds.data()), as<int32_t>(d_pt.data()), pages_per_seq,
                               slabs.idx_pool(), slabs.idx_pool_page_stride, 100, page_tokens, idx_dim, compress_ratio,
                               stream.get());
    }
    stream.sync();

    for (int n_seqs : {1, 4, 8}) {
        std::vector<int32_t> pos(static_cast<size_t>(n_seqs));
        std::vector<int32_t> sid(static_cast<size_t>(n_seqs));
        for (int s = 0; s < n_seqs; ++s) {
            pos[size_t(s)] = 100 + (s % 4); // exercises all 4 tail residues simultaneously
            sid[size_t(s)] = s;
        }
        auto d_pos = upload(pos, stream);
        auto d_sid = upload(sid, stream);
        auto d_q = upload(random_floats(size_t(n_seqs * n_q_heads * head_dim), uint64_t(400 + n_seqs)), stream);
        auto d_k = upload(random_floats(size_t(n_seqs * n_kv_heads * head_dim), uint64_t(500 + n_seqs)), stream);
        auto d_v = upload(random_floats(size_t(n_seqs * n_kv_heads * head_dim), uint64_t(600 + n_seqs)), stream);
        auto d_ik = upload(random_floats(size_t(n_seqs * idx_dim), uint64_t(700 + n_seqs)), stream);
        auto d_iq = upload(random_floats(size_t(n_seqs * n_idx_heads * idx_dim), uint64_t(800 + n_seqs)), stream);
        auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * n_sel_max) * sizeof(int32_t)));
        auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(n_seqs) * sizeof(int32_t)));
        auto d_out_eager = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * n_q_heads * head_dim) * sizeof(float)));
        auto d_out_graph = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * n_q_heads * head_dim) * sizeof(float)));

        const size_t idx_ws = kernels::qsa_indexer_workspace_bytes(n_seqs, max_ctx, compress_ratio, top_k);
        const size_t att_ws = kernels::qsa_attend_workspace_bytes(n_seqs, n_q_heads, n_kv_heads, head_dim, n_sel_max);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>({idx_ws, att_ws, 256})));

        auto run_decode = [&](float* out_ptr) {
            kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik.data()),
                                   as<int32_t>(d_pos.data()), as<int32_t>(d_sid.data()), as<int32_t>(d_pt.data()),
                                   pages_per_seq, slabs.k(), slabs.k_page_stride, slabs.v(), slabs.k_page_stride,
                                   slabs.idx_raw(), slabs.idx_raw_page_stride, n_seqs, page_tokens, n_kv_heads,
                                   head_dim, idx_dim, stream.get());
            kernels::qsa_pool_keys(slabs.idx_raw(), slabs.idx_raw_page_stride, nullptr, 1e-6f, 64, 1e7f,
                                   as<int32_t>(d_pos.data()), as<int32_t>(d_sid.data()), as<int32_t>(d_pt.data()),
                                   pages_per_seq, slabs.idx_pool(), slabs.idx_pool_page_stride, n_seqs, page_tokens,
                                   idx_dim, compress_ratio, stream.get());
            kernels::qsa_indexer_select(as<float>(d_iq.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                        as<int32_t>(d_pos.data()), as<int32_t>(d_sid.data()), as<int32_t>(d_pt.data()),
                                        pages_per_seq, as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()),
                                        n_seqs, max_ctx, page_tokens, n_idx_heads, idx_dim, compress_ratio, top_k,
                                        {d_ws.data(), idx_ws}, stream.get());
            kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, slabs.k(), slabs.k_page_stride, slabs.v(),
                                       slabs.k_page_stride, as<int32_t>(d_sel_pos.data()),
                                       as<int32_t>(d_sel_cnt.data()), as<int32_t>(d_sid.data()),
                                       as<int32_t>(d_pt.data()), pages_per_seq, out_ptr, n_seqs, n_sel_max, page_tokens,
                                       n_q_heads, n_kv_heads, head_dim, 0.0f, {d_ws.data(), att_ws}, stream.get());
        };

        run_decode(as<float>(d_out_eager.data()));
        const auto eager = download<float>(d_out_eager, size_t(n_seqs * n_q_heads * head_dim), stream);

        gpu::Graph::begin_capture(stream);
        run_decode(as<float>(d_out_graph.data()));
        gpu::Graph g = must(gpu::Graph::end_capture(stream));
        g.launch(stream, 1);
        const auto graphed = download<float>(d_out_graph, size_t(n_seqs * n_q_heads * head_dim), stream);

        CHECK(graphed == eager);
    }
}
