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
#include "kernels/arch/qsa.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <numeric>
#include <random>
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
                           128, 4, nullptr, 0, nullptr, stream.get());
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
                           slabs.idx_pool_page_stride, ctx, page_tokens, idx_dim, compress_ratio, nullptr, 0, nullptr,
                           stream.get());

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

TEST_CASE("QSA cells drive pages, visibility, pooling and gathering; rotation uses the block-first position") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t idx_dim = 64;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t top_k = 8; // 2 blocks + up to 3 tail = 11 cells, so max_context forces the radix path
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1;
    constexpr int64_t n_cells = 16;
    constexpr int64_t ctx = 64; // cells; > n_sel_max and 16 pooled blocks

    auto slabs = PagedSlabs::create(1, page_tokens, 2, 64, idx_dim, compress_ratio);
    const std::vector<int32_t> page_table{0};
    auto d_pt = upload(page_table, stream);

    std::vector<int32_t> cells(static_cast<size_t>(n_cells));
    std::iota(cells.begin(), cells.end(), 0);
    auto d_cells = upload(cells, stream);

    // Cells 4..7 are one image-like 2x2 block: one temporal position, y/x from the grid.
    std::vector<int32_t> pos(static_cast<size_t>(4 * n_cells));
    for (int64_t t = 0; t < n_cells; ++t) {
        const bool image = t >= 4 && t < 8;
        const std::array<int32_t, 4> p = image ? std::array<int32_t, 4>{2, int32_t(2 + (t - 4) / 2),
                                                                        int32_t(2 + (t - 4) % 2), 0}
                                               : std::array<int32_t, 4>{int32_t(t), int32_t(t), int32_t(t), int32_t(t)};
        for (int sec = 0; sec < 4; ++sec)
            pos[size_t(sec * n_cells + t)] = p[size_t(sec)];
    }
    auto d_pos = upload(pos, stream);

    const size_t kv_elems = size_t(2 * 64);
    std::vector<float> k_all(static_cast<size_t>(n_cells) * kv_elems);
    std::vector<float> v_all(static_cast<size_t>(n_cells) * kv_elems);
    for (int64_t t = 0; t < n_cells; ++t)
        for (int64_t d = 0; d < 2 * 64; ++d) {
            k_all[size_t(t * 2 * 64 + d)] = float(t + 1);
            v_all[size_t(t * 2 * 64 + d)] = float(100 + t);
        }
    auto d_k = upload(k_all, stream);
    auto d_v = upload(v_all, stream);

    // Page writes are at cells: append only cells 4..7 into a K cache pre-filled with 0xFFFF. Rows 4..7 must be
    // written and rows 0..3, 8..15 untouched; a position-based append would write the shared t = 2 at rows 2..5.
    {
        const std::vector<uint16_t> sentinel(size_t(slabs.k_buf.bytes() / sizeof(uint16_t)), 0xFFFFu);
        gpu::copy_async(slabs.k_buf.data(), sentinel.data(), sentinel.size() * sizeof(uint16_t), stream);
        const std::vector<int32_t> image_cells{4, 5, 6, 7};
        auto d_image_cells = upload(image_cells, stream);
        kernels::qsa_append_kv(as<float>(d_k.data()) + 4 * 2 * 64, as<float>(d_v.data()) + 4 * 2 * 64, nullptr,
                               as<int32_t>(d_image_cells.data()), nullptr, as<int32_t>(d_pt.data()), 1, slabs.k(),
                               slabs.k_page_stride, slabs.v(), slabs.k_page_stride, nullptr, 0, 4, page_tokens, 2, 64,
                               0, stream.get());
        const auto k_page = download<uint16_t>(slabs.k_buf, size_t(slabs.k_page_stride), stream);
        for (int64_t t = 0; t < n_cells; ++t) {
            const uint16_t first = k_page[size_t(t * kv_elems)];
            const bool written = first != 0xFFFFu;
            CHECK(written == (t >= 4 && t < 8));
            if (written)
                for (size_t d = 0; d < kv_elems; ++d)
                    CHECK(k_page[size_t(t * kv_elems + d)] == first); // one constant row per cell
        }
        CHECK(k_page[size_t(4 * kv_elems)] != k_page[size_t(5 * kv_elems)]); // rows 4 and 5 are distinct inputs
    }

    // Append every cell and pool the raw indexer keys. Block 1 is cells 4..7.
    std::vector<float> idx_raw(static_cast<size_t>(n_cells * idx_dim));
    for (size_t i = 0; i < idx_raw.size(); ++i)
        idx_raw[i] = float((i % 23) + 1) * 0.03125f;
    auto d_idx_raw = upload(idx_raw, stream);
    kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_idx_raw.data()),
                           as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), 1, slabs.k(),
                           slabs.k_page_stride, slabs.v(), slabs.k_page_stride, slabs.idx_raw(),
                           slabs.idx_raw_page_stride, n_cells, page_tokens, 2, 64, idx_dim, stream.get());

    int sections[4] = {11, 11, 10, 0};
    const auto pool = [&](const int32_t* table) {
        kernels::qsa_pool_keys(slabs.idx_raw(), slabs.idx_raw_page_stride, nullptr, 1e-6f, 64, 1e7f,
                               as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                               slabs.idx_pool(), slabs.idx_pool_page_stride, n_cells, page_tokens, idx_dim,
                               compress_ratio, table, table == nullptr ? 0 : n_cells,
                               table == nullptr ? nullptr : sections, stream.get());
        const auto key = download<uint16_t>(slabs.idx_pool_buf, size_t(slabs.idx_pool_page_stride), stream);
        return std::vector<uint16_t>(key.begin() + long(idx_dim), key.begin() + long(2 * idx_dim));
    };
    const auto pool_with = [&](const std::vector<int32_t>& table) {
        auto d_table = upload(table, stream);
        return pool(as<int32_t>(d_table.data()));
    };
    // Block 1's pooled key uses the block-first cell (4)'s tuple, not the completing cell (7) or the shared t (2).
    const std::vector<uint16_t> text = pool(nullptr);
    const auto table_of = [&](int32_t t, int32_t y, int32_t x) {
        std::vector<int32_t> table(static_cast<size_t>(4 * n_cells));
        for (int64_t tok = 0; tok < n_cells; ++tok) {
            const int64_t first = (tok / compress_ratio) * compress_ratio;
            const std::array<int32_t, 4> tuple =
                first == 4 ? std::array<int32_t, 4>{t, y, x, 0}
                           : std::array<int32_t, 4>{int32_t(first), int32_t(first), int32_t(first), int32_t(first)};
            for (int sec = 0; sec < 4; ++sec)
                table[size_t(sec * n_cells + tok)] = tuple[size_t(sec)];
        }
        return table;
    };
    CHECK(pool_with(table_of(4, 4, 4)) == text); // the block-first position, not the completing cell 7
    CHECK(pool_with(table_of(9, 9, 9)) != text);
    // Section mapping: changing only t, only y or only x changes exactly the p % 3 == 0, 1 or 2 pairs.
    const std::vector<uint16_t> base_key = pool_with(table_of(7, 11, 13));
    const std::vector<uint16_t> moved[3] = {pool_with(table_of(9, 11, 13)), pool_with(table_of(7, 17, 13)),
                                            pool_with(table_of(7, 11, 19))};
    for (int moved_sec = 0; moved_sec < 3; ++moved_sec) {
        bool changed = false;
        for (int p = 0; p < 32; ++p) {
            const bool pair_changed = base_key[size_t(p)] != moved[moved_sec][size_t(p)] ||
                                      base_key[size_t(p + 32)] != moved[moved_sec][size_t(p + 32)];
            if (p % 3 == moved_sec)
                changed = changed || pair_changed;
            else
                CHECK_FALSE(pair_changed);
        }
        CHECK(changed);
    }

    // Visibility and selection are cells: cell 7 sees two complete blocks (0..7), cell 5 one block plus tail (0..5).
    // A position-based kernel would see (t + 1) / 4 = 0 complete blocks at either cell.
    const std::vector<int32_t> query_cells{5, 7};
    auto d_query_cells = upload(query_cells, stream);
    auto d_iq = upload(random_floats(size_t(2 * n_idx_heads * idx_dim), 31), stream);
    auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(2 * n_sel_max) * sizeof(int32_t)));
    auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(2) * sizeof(int32_t)));
    const size_t idx_ws = kernels::qsa_indexer_workspace_bytes(2, ctx, compress_ratio, top_k);
    auto d_idx_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(idx_ws, 256)));
    kernels::qsa_indexer_select(as<float>(d_iq.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                as<int32_t>(d_query_cells.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                                as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), 2, ctx, page_tokens,
                                n_idx_heads, idx_dim, compress_ratio, top_k, {d_idx_ws.data(), idx_ws}, stream.get());
    const auto sel_pos = download<int32_t>(d_sel_pos, size_t(2 * n_sel_max), stream);
    const auto sel_cnt = download<int32_t>(d_sel_cnt, 2, stream);
    CHECK(sel_cnt[0] == 6); // block 0 (cells 0..3) + tail cells 4, 5
    CHECK(sel_cnt[1] == 8); // blocks 0 and 1 (cells 0..7), no tail
    for (int32_t j = 0; j < 6; ++j)
        CHECK(sel_pos[size_t(j)] == j);
    for (int32_t j = 0; j < 8; ++j)
        CHECK(sel_pos[size_t(n_sel_max + j)] == j);

    // Attention gathers the selected cells, not their positions: rows 4..7 stay the answer after rows 0..3 change.
    const std::vector<int32_t> gather_cells{4, 5, 6, 7};
    const std::vector<int32_t> gather_cnt{4};
    auto d_gather = upload(gather_cells, stream);
    auto d_gather_cnt = upload(gather_cnt, stream);
    auto d_q = upload(random_floats(size_t(4 * 64), 33), stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(4 * 64) * sizeof(float)));
    const auto attend = [&] {
        kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, slabs.k(), slabs.k_page_stride, slabs.v(),
                                   slabs.k_page_stride, as<int32_t>(d_gather.data()), as<int32_t>(d_gather_cnt.data()),
                                   nullptr, as<int32_t>(d_pt.data()), 1, as<float>(d_out.data()), 1, 4, page_tokens, 4,
                                   2, 64, 0.0f, {}, stream.get(), kernels::AttendPath::simt);
        return download<float>(d_out, size_t(4 * 64), stream);
    };
    const auto out_before = attend();
    std::vector<float> k_other(static_cast<size_t>(4) * kv_elems, -1000.0f);
    std::vector<float> v_other(static_cast<size_t>(4) * kv_elems, 500.0f);
    const std::vector<int32_t> other_cells{0, 1, 2, 3};
    auto d_k_other = upload(k_other, stream);
    auto d_v_other = upload(v_other, stream);
    auto d_other_cells = upload(other_cells, stream);
    kernels::qsa_append_kv(as<float>(d_k_other.data()), as<float>(d_v_other.data()), nullptr,
                           as<int32_t>(d_other_cells.data()), nullptr, as<int32_t>(d_pt.data()), 1, slabs.k(),
                           slabs.k_page_stride, slabs.v(), slabs.k_page_stride, nullptr, 0, 4, page_tokens, 2, 64, 0,
                           stream.get());
    CHECK(attend() == out_before);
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
                               page_tokens, n_q_heads, n_kv_heads, head_dim, 0.0f, {}, stream.get(),
                               kernels::AttendPath::simt);

    const auto out_single_all = download<float>(d_out_big, size_t(n_q_heads * head_dim), stream);
    CHECK(max_abs_diff(out_split, out_single_all) < 1e-5);
}

TEST_CASE("QSA tensor-core attention matches the SIMT path (full tiles, tails, GQA groups, split-K)") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    if (!kernels::qsa_attend_tensor_core_supported()) {
        MESSAGE("this build and device have no tensor-core attention kernel; the SIMT path covers them");
        return;
    }

    constexpr int64_t page_tokens = 64;

    // Runs one input shape through both kernels with identical inputs and reports the per-row difference. `counts`
    // are cycled over the tokens so one call covers full 16-cell tiles, partial tails, empty selections and counts
    // past the split boundaries.
    auto run_case = [&](const char* name, int64_t head_dim, int64_t n_q_heads, int64_t n_kv_heads, int64_t ctx,
                        int64_t T, std::vector<int64_t> counts, uint64_t seed) {
        const uint64_t n_pages = uint64_t((ctx + page_tokens - 1) / page_tokens);
        const int64_t n_sel_max = ctx;
        auto slabs = PagedSlabs::create(int64_t(n_pages), page_tokens, n_kv_heads, head_dim, 128, 4);
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (uint64_t i = 0; i < n_pages; ++i)
            pt[size_t(i)] = int32_t((i * 7 + 3) % n_pages);
        auto d_pt = upload(pt, stream);

        std::vector<int32_t> kv_pos(static_cast<size_t>(ctx));
        std::iota(kv_pos.begin(), kv_pos.end(), 0);
        auto d_kv_pos = upload(kv_pos, stream);
        auto d_k = upload(random_floats(size_t(ctx * n_kv_heads * head_dim), seed + 1), stream);
        auto d_v = upload(random_floats(size_t(ctx * n_kv_heads * head_dim), seed + 2), stream);
        kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), nullptr, as<int32_t>(d_kv_pos.data()),
                               nullptr, as<int32_t>(d_pt.data()), int64_t(n_pages), slabs.k(), slabs.k_page_stride,
                               slabs.v(), slabs.k_page_stride, nullptr, 0, ctx, page_tokens, n_kv_heads, head_dim, 0,
                               stream.get());

        std::mt19937 rng{uint32_t(seed)};
        std::vector<int32_t> all_pos(static_cast<size_t>(ctx));
        std::iota(all_pos.begin(), all_pos.end(), 0);
        std::vector<int32_t> sel(size_t(T * n_sel_max), -1);
        std::vector<int32_t> cnt(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t) {
            const int64_t n = std::min({counts[size_t(t) % counts.size()], ctx, n_sel_max});
            std::shuffle(all_pos.begin(), all_pos.end(), rng);
            std::copy(all_pos.begin(), all_pos.begin() + n, sel.begin() + t * n_sel_max);
            cnt[size_t(t)] = int32_t(n);
        }
        auto d_q = upload(random_floats(size_t(T * n_q_heads * head_dim), seed + 3), stream);
        auto d_sel = upload(sel, stream);
        auto d_cnt = upload(cnt, stream);

        const size_t ws_bytes =
            std::max<size_t>(kernels::qsa_attend_workspace_bytes(T, n_q_heads, n_kv_heads, head_dim, n_sel_max), 256);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        auto d_out_simt = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * head_dim) * sizeof(float)));
        auto d_out_tc = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * head_dim) * sizeof(float)));
        auto d_out_auto = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * head_dim) * sizeof(float)));

        auto run = [&](kernels::AttendPath path, float* out) {
            kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, slabs.k(), slabs.k_page_stride, slabs.v(),
                                       slabs.k_page_stride, as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()),
                                       nullptr, as<int32_t>(d_pt.data()), int64_t(n_pages), out, T, n_sel_max,
                                       page_tokens, n_q_heads, n_kv_heads, head_dim, 0.0f, {d_ws.data(), ws_bytes},
                                       stream.get(), path);
        };
        run(kernels::AttendPath::simt, as<float>(d_out_simt.data()));
        run(kernels::AttendPath::tensor_core, as<float>(d_out_tc.data()));
        run(kernels::AttendPath::auto_select, as<float>(d_out_auto.data()));

        const auto simt = download<float>(d_out_simt, size_t(T * n_q_heads * head_dim), stream);
        const auto tc = download<float>(d_out_tc, size_t(T * n_q_heads * head_dim), stream);
        const auto auto_out = download<float>(d_out_auto, size_t(T * n_q_heads * head_dim), stream);

        // Non-vacuity: forcing tensor_core must not be the SIMT kernel in disguise, or every bound below compares SIMT
        // with itself.
        CHECK(tc != simt);

        double worst_rel = 0.0;
        double worst_abs = 0.0;
        double pooled_err = 0.0;
        double pooled_ref = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < n_q_heads; ++h) {
                const float* a = simt.data() + (t * n_q_heads + h) * head_dim;
                const float* b = tc.data() + (t * n_q_heads + h) * head_dim;
                double err = 0.0;
                double ref = 0.0;
                double max_abs = 0.0;
                for (int64_t d = 0; d < head_dim; ++d) {
                    const double e = double(b[d]) - double(a[d]);
                    err += e * e;
                    ref += double(a[d]) * double(a[d]);
                    max_abs = std::max(max_abs, std::abs(e));
                }
                pooled_err += err;
                pooled_ref += ref;
                worst_rel = std::max(worst_rel, ref > 0.0 ? std::sqrt(err / ref) : (err > 0.0 ? 1.0 : 0.0));
                worst_abs = std::max(worst_abs, max_abs);
            }
        }
        const double pooled_rel = pooled_ref > 0.0 ? std::sqrt(pooled_err / pooled_ref) : 0.0;
        std::printf("[tc-parity] %-22s worst rel %.3e pooled rel %.3e max abs %.3e\n", name, worst_rel, pooled_rel,
                    worst_abs);
        // f16 Q and P are staged as hi/lo pairs, so what is left is the fp32 accumulation order: ~1e-6 rel-RMS here
        // against 2.5e-4 with a single f16 operand.
        CHECK(worst_rel < 3e-5);
        CHECK(worst_abs < 2e-5);
        CHECK(pooled_rel < 5e-6);

        // Dispatch: auto takes the tensor-core kernel from kQsaAttendTcMinTokens tokens on, the SIMT kernel below it.
        const auto& expect = T >= kernels::kQsaAttendTcMinTokens ? tc : simt;
        CHECK(auto_out == expect);
    };

    // Split-K with one query (64 splits), all tail residues, empty and full selections.
    run_case("t=1 hd=256 gqa8", 256, 16, 2, 2051, 1, {2051, 0, 15, 16, 17, 33}, 11);
    // A few tokens: split-K gives 9 splits; the selection lengths differ per token.
    run_case("t=8 hd=256 gqa8", 256, 16, 2, 2051, 8, {2051, 2048, 31, 17, 16, 1, 0, 432}, 12);
    // The dispatch boundary: the last SIMT step width and the first tensor-core one.
    run_case("t=15 hd=256 gqa8", 256, 16, 2, 2051, 15, {2051, 2048, 33}, 18);
    run_case("t=16 hd=256 gqa8", 256, 16, 2, 2051, 16, {2051, 2048, 33}, 19);
    // 64 tokens still split twice on this 68-SM device (the 2 x SM block target wants 136, the grid has 128).
    run_case("t=64 hd=256 gqa8", 256, 16, 2, 2051, 64, {2051, 2048, 33}, 13);
    // One CTA per token (single pass), a full GQA group and the 256 head dim.
    run_case("t=128 hd=256 gqa8", 256, 16, 2, 2051, 128, {2051, 2048, 33}, 20);
    // Partial GQA groups exercise the padded MMA columns; head dims 64 and 128 use fewer MMA steps.
    run_case("t=5 hd=128 gqa8", 128, 8, 1, 259, 5, {259, 16, 1}, 14);
    run_case("t=3 hd=64 gqa4", 64, 4, 1, 99, 3, {99, 15, 0}, 15);
    run_case("t=2 hd=256 gqa1", 256, 2, 2, 257, 2, {257, 33}, 16);
    run_case("t=2 hd=256 gqa3", 256, 3, 1, 257, 2, {257, 32}, 17);
};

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
                               nullptr, 0, nullptr, stream.get());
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
                                   idx_dim, compress_ratio, nullptr, 0, nullptr, stream.get());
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

TEST_CASE("KV RAM tier: mirror fills resident blocks, resolve fetches misses, invalidate drops them") {
    auto stream = must(gpu::Stream::create(0));
    constexpr int64_t page_tokens = 64, compress = 4;
    constexpr int64_t n_kv_heads = 1, head_dim = 8;
    constexpr int64_t tok_elems = n_kv_heads * head_dim;
    constexpr int64_t block_elems = compress * tok_elems; // 32 halves = 4 uint4
    constexpr int64_t blocks_per_page = page_tokens / compress;
    constexpr int64_t n_pages = 2, n_slots = 4;
    constexpr int64_t k_page_stride = page_tokens * tok_elems;

    std::vector<uint16_t> host_k(size_t(n_pages * k_page_stride)), host_v(size_t(n_pages * k_page_stride));
    for (int64_t p = 0; p < n_pages; ++p)
        for (int64_t t = 0; t < page_tokens; ++t)
            for (int64_t d = 0; d < tok_elems; ++d) {
                host_k[size_t(p * k_page_stride + t * tok_elems + d)] = uint16_t(1000 + p * 100 + t * 8 + d);
                host_v[size_t(p * k_page_stride + t * tok_elems + d)] = uint16_t(5000 + p * 100 + t * 8 + d);
            }
    auto d_k_host = upload(host_k, stream);
    auto d_v_host = upload(host_v, stream);
    auto d_k_vram = must(gpu::DeviceBuffer::create(0, size_t(n_slots * block_elems) * sizeof(uint16_t)));
    auto d_v_vram = must(gpu::DeviceBuffer::create(0, size_t(n_slots * block_elems) * sizeof(uint16_t)));

    std::vector<int32_t> b2s(size_t(n_pages * blocks_per_page), -1);
    std::vector<int32_t> slot_block(size_t(n_slots), -1), slot_stamp(size_t(n_slots), 0), slot_ref(size_t(n_slots), 0);
    std::vector<int32_t> ctl(4, 0), miss_block(size_t(n_slots), -1), miss_slot(size_t(n_slots), -1);
    auto d_b2s = upload(b2s, stream);
    auto d_slot_block = upload(slot_block, stream);
    auto d_slot_stamp = upload(slot_stamp, stream);
    auto d_slot_ref = upload(slot_ref, stream);
    auto d_ctl = upload(ctl, stream);
    auto d_miss_block = upload(miss_block, stream);
    auto d_miss_slot = upload(miss_slot, stream);

    const std::vector<int32_t> page_table{0, 1}; // seq 0 uses page 0, seq 1 page 1
    auto d_page_table = upload(page_table, stream);
    std::vector<int32_t> sel_pos{0, 1, 2, 3};
    auto d_sel_pos = upload(sel_pos, stream);
    auto d_sel_cache = upload(sel_pos, stream);

    const auto resolve = [&] {
        kernels::qsa_kv_tier_resolve(
            static_cast<const uint16_t*>(d_k_host.data()), k_page_stride, static_cast<const uint16_t*>(d_v_host.data()),
            k_page_stride, static_cast<const int32_t*>(d_sel_pos.data()), nullptr,
            static_cast<const int32_t*>(d_page_table.data()), 2, static_cast<int32_t*>(d_b2s.data()),
            static_cast<int32_t*>(d_slot_block.data()), static_cast<int32_t*>(d_slot_stamp.data()),
            static_cast<int32_t*>(d_slot_ref.data()), static_cast<int32_t*>(d_ctl.data()),
            static_cast<int32_t*>(d_miss_block.data()), static_cast<int32_t*>(d_miss_slot.data()),
            static_cast<uint16_t*>(d_k_vram.data()), static_cast<uint16_t*>(d_v_vram.data()),
            static_cast<int32_t*>(d_sel_cache.data()), 1, 4, page_tokens, compress, n_slots, n_kv_heads, head_dim,
            stream.get());
    };

    resolve(); // claims a slot, fetches block 0, rewrites the selection
    const auto b2s_after = download<int32_t>(d_b2s, b2s.size(), stream);
    const auto slot_block_after = download<int32_t>(d_slot_block, size_t(n_slots), stream);
    const auto cache_pos = download<int32_t>(d_sel_cache, 4, stream);
    REQUIRE(b2s_after[0] >= 0);
    CHECK(b2s_after[0] < n_slots);
    CHECK(slot_block_after[size_t(b2s_after[0])] == 0);
    for (int64_t t = 0; t < 4; ++t)
        CHECK(cache_pos[size_t(t)] == b2s_after[0] * compress + t);

    // The fetched block matches the host page's first 4 tokens.
    const auto k_vram = download<uint16_t>(d_k_vram, size_t(n_slots * block_elems), stream);
    const auto v_vram = download<uint16_t>(d_v_vram, size_t(n_slots * block_elems), stream);
    for (int64_t t = 0; t < 4; ++t)
        for (int64_t d = 0; d < tok_elems; ++d) {
            CHECK(k_vram[size_t(b2s_after[0] * block_elems + t * tok_elems + d)] == host_k[size_t(t * tok_elems + d)]);
            CHECK(v_vram[size_t(b2s_after[0] * block_elems + t * tok_elems + d)] == host_v[size_t(t * tok_elems + d)]);
        }

    // Stage all pages into a contiguous staging buffer and verify exact copy.
    const int64_t stage_stride = 2 * k_page_stride;
    auto d_stage = must(gpu::DeviceBuffer::create(0, size_t(n_pages * stage_stride) * sizeof(uint16_t)));
    kernels::qsa_kv_tier_stage_layer(
        static_cast<const uint16_t*>(d_k_host.data()), k_page_stride, static_cast<const uint16_t*>(d_v_host.data()),
        k_page_stride, static_cast<uint16_t*>(d_stage.data()),
        static_cast<uint16_t*>(d_stage.data()) + k_page_stride, stage_stride, n_pages, page_tokens, n_kv_heads,
        head_dim, stream.get());
    const auto staged = download<uint16_t>(d_stage, size_t(n_pages * stage_stride), stream);
    for (int64_t p = 0; p < n_pages; ++p)
        for (int64_t i = 0; i < k_page_stride; ++i) {
            CHECK(staged[size_t(p * stage_stride + i)] == host_k[size_t(p * k_page_stride + i)]);
            CHECK(staged[size_t(p * stage_stride + k_page_stride + i)] == host_v[size_t(p * k_page_stride + i)]);
        }

    // Invalidating page 0 drops the mapping and frees the slot for reuse.
    for (int32_t page : {0})
        kernels::qsa_kv_tier_invalidate_page(page, blocks_per_page, static_cast<int32_t*>(d_b2s.data()),
                                             static_cast<int32_t*>(d_slot_block.data()), stream.get());
    const auto b2s_inv = download<int32_t>(d_b2s, b2s.size(), stream);
    const auto slot_block_inv = download<int32_t>(d_slot_block, size_t(n_slots), stream);
    CHECK(b2s_inv[0] == -1);
    CHECK(slot_block_inv[size_t(b2s_after[0])] == -1);
    CHECK(b2s_inv[size_t(blocks_per_page)] == -1); // page 1's block 0 is untouched (never cached)
}

TEST_CASE("QSA multi-CTA top-k matches single-CTA radix on long context and exact ties") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t idx_dim = 64;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t top_k = 2048; // 512 blocks
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1;
    constexpr int64_t n_pages = 256; // 16384 tokens = 4096 blocks (> kTopkMinBlocks)
    constexpr int64_t ctx = n_pages * page_tokens;
    constexpr int64_t nq = 3;

    auto slabs = PagedSlabs::create(n_pages, page_tokens, 2, 64, idx_dim, compress_ratio);
    std::vector<int32_t> pt(static_cast<size_t>(n_pages));
    std::iota(pt.begin(), pt.end(), 0);
    auto d_pt = upload(pt, stream);

    // Fill pooled indexer keys directly with valid positive F16 bit patterns in [0.5, 2.0).
    const size_t pool_elems = size_t(n_pages) * size_t(slabs.idx_pool_page_stride);
    std::vector<uint16_t> pool_h(pool_elems, 0);
    size_t src = 0;
    for (int64_t p = 0; p < n_pages; ++p)
        for (int64_t i = 0; i < (page_tokens / compress_ratio) * idx_dim; ++i)
            pool_h[size_t(p * slabs.idx_pool_page_stride + i)] = uint16_t(0x3800u + ((++src * 2654435761u) & 0x07FFu));
    gpu::copy_async(slabs.idx_pool(), pool_h.data(), pool_elems * sizeof(uint16_t), stream);

    const std::vector<int32_t> q_pos{16383, 12345, 2049};
    auto d_q_pos = upload(q_pos, stream);
    auto d_sel_multi = must(gpu::DeviceBuffer::create(0, size_t(nq * n_sel_max) * sizeof(int32_t)));
    auto d_cnt_multi = must(gpu::DeviceBuffer::create(0, size_t(nq) * sizeof(int32_t)));
    auto d_sel_single = must(gpu::DeviceBuffer::create(0, size_t(nq * n_sel_max) * sizeof(int32_t)));
    auto d_cnt_single = must(gpu::DeviceBuffer::create(0, size_t(nq) * sizeof(int32_t)));

    const size_t full_ws = kernels::qsa_indexer_workspace_bytes(nq, ctx, compress_ratio, top_k);
    const size_t min_ws = size_t(nq) * size_t(ctx / compress_ratio) * sizeof(float);
    REQUIRE(full_ws > min_ws);
    auto d_ws = must(gpu::DeviceBuffer::create(0, full_ws));

    for (bool all_ties : {false, true}) {
        const std::vector<float> q_host =
            all_ties ? std::vector<float>(size_t(nq * n_idx_heads * idx_dim), 0.0f)
                     : random_floats(size_t(nq * n_idx_heads * idx_dim), 92);
        auto d_q = upload(q_host, stream);

        kernels::qsa_indexer_select(as<float>(d_q.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                    as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_multi.data()), as<int32_t>(d_cnt_multi.data()), nq, ctx,
                                    page_tokens, n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), full_ws},
                                    stream.get());
        kernels::qsa_indexer_select(as<float>(d_q.data()), slabs.idx_pool(), slabs.idx_pool_page_stride,
                                    as<int32_t>(d_q_pos.data()), nullptr, as<int32_t>(d_pt.data()), n_pages,
                                    as<int32_t>(d_sel_single.data()), as<int32_t>(d_cnt_single.data()), nq, ctx,
                                    page_tokens, n_idx_heads, idx_dim, compress_ratio, top_k, {d_ws.data(), min_ws},
                                    stream.get());

        CHECK(download<int32_t>(d_cnt_multi, size_t(nq), stream) ==
              download<int32_t>(d_cnt_single, size_t(nq), stream));
        CHECK(download<int32_t>(d_sel_multi, size_t(nq * n_sel_max), stream) ==
              download<int32_t>(d_sel_single, size_t(nq * n_sel_max), stream));
    }
}
