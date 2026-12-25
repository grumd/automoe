// Unit/GPU tests for the MLA pooled lightning indexer selection and TP helpers:
// - workspace query / T=0 guards
// - fast all-visible path, tail residues (cells % kpool = 0..3), ties, negative weights/scores
// - multi-sequence page tables, non-trivial page mappings, vector and scalar key paths
// - large contexts (> 2048 cells), workspace split-K vs streaming parity
// - range and TP split pool candidates, pack/merge exact parity with single-rank selection
// - token-sharded prefill encode/decode simulated all-reduce
// - CUDA graph capture/replay across deeper contexts with updated cells/page tables

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/mla.h"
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
#include <numeric>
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

float f16_roundtrip(uint16_t bits) {
    const __half h = std::bit_cast<__half>(bits);
    return __half2float(h);
}

std::vector<float> random_range(size_t n, uint64_t seed, float lo, float hi) {
    auto v = random_floats(n, seed);
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    for (float& x : v)
        x = mid + half * x;
    return v;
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

struct PoolCache {
    int64_t page_tokens = 0;
    int64_t kpool = 0;
    int64_t blocks_per_page = 0;
    int64_t idx_dim = 0;
    int64_t pool_page_stride = 0; // F16 elements
    int64_t n_pages = 0;
    int64_t page_table_stride = 0;
    int64_t n_seqs = 1;
    std::vector<int32_t> page_table;
    std::vector<uint16_t> host;
    std::optional<gpu::DeviceBuffer> buf;

    static PoolCache create(int64_t n_seqs, int64_t page_tokens, int64_t kpool, int64_t idx_dim, int64_t max_pools,
                            int64_t stride_pad, int64_t pt_stride_extra, int64_t page_mult, int64_t max_context) {
        PoolCache c;
        c.page_tokens = page_tokens;
        c.kpool = kpool;
        c.blocks_per_page = page_tokens / kpool;
        c.idx_dim = idx_dim;
        c.pool_page_stride = c.blocks_per_page * idx_dim + stride_pad;
        const int64_t pages_per_seq = std::max<int64_t>(
            1, (std::max(max_pools, max_context / kpool) + c.blocks_per_page - 1) / c.blocks_per_page);
        c.n_pages = pages_per_seq * n_seqs;
        c.n_seqs = n_seqs;
        c.page_table_stride = pages_per_seq + pt_stride_extra;
        c.page_table.assign(size_t(n_seqs * c.page_table_stride), 0);
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int64_t i = 0; i < pages_per_seq; ++i) {
                const int64_t perm = ((i * page_mult + s * 3) % pages_per_seq + pages_per_seq) % pages_per_seq;
                c.page_table[size_t(s * c.page_table_stride + i)] = int32_t(s * pages_per_seq + perm);
            }
        }
        c.host.assign(size_t(c.n_pages * c.pool_page_stride), 0);
        c.buf.emplace(must(gpu::DeviceBuffer::create(0, c.host.size() * sizeof(uint16_t))));
        return c;
    }

    // Fills logical pools [0, max_pools) of every sequence from keys[seq][pool * idx_dim + d] (raw floats rounded
    // to F16), returning the F16-rounded logical values for the CPU reference.
    std::vector<std::vector<float>> fill(int64_t max_pools, int64_t idx_dim_,
                                         const std::vector<std::vector<float>>& keys) {
        REQUIRE(idx_dim == idx_dim_);
        std::vector<std::vector<float>> rt(static_cast<size_t>(n_seqs));
        const int64_t needed_seq_keys = max_pools * idx_dim;
        for (int64_t s = 0; s < n_seqs; ++s) {
            rt[size_t(s)].resize(size_t(needed_seq_keys));
            for (int64_t p = 0; p < max_pools; ++p) {
                const int64_t lp = p / blocks_per_page;
                const int64_t off = p % blocks_per_page;
                const int64_t pp = page_table[size_t(s * page_table_stride + lp)];
                for (int64_t d = 0; d < idx_dim; ++d) {
                    const uint16_t h = f16_bits(keys[size_t(s)][size_t(p * idx_dim + d)]);
                    host[size_t(pp * pool_page_stride + off * idx_dim + d)] = h;
                    rt[size_t(s)][size_t(p * idx_dim + d)] = f16_roundtrip(h);
                }
            }
        }
        return rt;
    }

    void commit(const gpu::Stream& stream) {
        gpu::copy_async(buf->data(), host.data(), host.size() * sizeof(uint16_t), stream);
    }

    uint16_t* ptr() { return as<uint16_t>(buf->data()); }
};

struct RefToken {
    std::vector<int32_t> pools; // ascending selected local history pools (or full visible in range)
    std::vector<double> pool_scores;
};

struct RefData {
    int64_t T = 0;
    int64_t n_heads = 16;
    int64_t idx_dim = 128;
    int64_t kpool = 4;
    int64_t top_k = 2048;
    int64_t max_context = 0;
    bool select_tail = true;
    std::vector<float> q;                 // [T, n_heads, idx_dim]
    std::vector<float> w;                 // [T, n_heads]
    std::vector<std::vector<float>> keys; // F16-rounded logical keys per seq
    std::vector<int32_t> cells;
    std::vector<int32_t> seq_ids;    // empty = all sequence 0
    std::vector<int32_t> page_table; // host copy for reference? not needed, keys already logical
    int64_t max_pools() const { return max_context / kpool; }
    int64_t n_pool_slots() const { return top_k / kpool; }
    int64_t pool_cap() const { return top_k / kpool - (select_tail ? 1 : 0); }

    double score(int64_t t, int64_t seq, int64_t pool) const {
        const double scale = 1.0 / std::sqrt(double(idx_dim * n_heads));
        double s = 0.0;
        for (int64_t h = 0; h < n_heads; ++h) {
            double dot = 0.0;
            for (int64_t d = 0; d < idx_dim; ++d)
                dot += double(q[size_t((t * n_heads + h) * idx_dim + d)]) *
                       double(keys[size_t(seq)][size_t(pool * idx_dim + d)]);
            s += double(w[size_t(t * n_heads + h)]) * std::max(dot, 0.0);
        }
        return s * scale;
    }

    std::vector<RefToken> select_range(int64_t pool_begin, int64_t pool_end, int split_rank, int split_size) const {
        std::vector<RefToken> out(static_cast<size_t>(T));
        const int64_t max_p = max_pools();
        const int64_t rbegin = std::clamp<int64_t>(pool_begin, 0, max_p);
        const int64_t rend = std::max<int64_t>(rbegin, std::clamp<int64_t>(pool_end, 0, max_p));
        for (int64_t t = 0; t < T; ++t) {
            const int32_t cell = cells[size_t(t)];
            if (cell < 0)
                continue;
            const int64_t seq = seq_ids.empty() ? 0 : seq_ids[size_t(t)];
            const int64_t n_vis = std::min<int64_t>(int64_t(cell) / kpool, max_p);
            int64_t eff_begin = 0;
            int64_t loc_nv = 0;
            if (split_size > 1) {
                eff_begin = (n_vis * split_rank) / split_size;
                const int64_t eff_end = (n_vis * (split_rank + 1)) / split_size;
                loc_nv = std::max<int64_t>(0, eff_end - eff_begin);
            } else {
                eff_begin = rbegin;
                const int64_t hi = std::min<int64_t>(n_vis, rend);
                loc_nv = std::max<int64_t>(0, hi - rbegin);
            }
            if (loc_nv <= 0)
                continue;
            struct Cand {
                double score;
                int32_t pool;
            };
            std::vector<Cand> cands;
            cands.reserve(static_cast<size_t>(loc_nv));
            for (int64_t i = 0; i < loc_nv; ++i) {
                const int32_t p = int32_t(eff_begin + i);
                cands.push_back({score(t, seq, p), p});
            }
            std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.score != b.score)
                    return a.score > b.score;
                return a.pool < b.pool;
            });
            const int64_t keep = std::min<int64_t>(loc_nv, pool_cap());
            cands.resize(static_cast<size_t>(keep));
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.pool < b.pool; });
            RefToken& rt = out[size_t(t)];
            for (const Cand& c : cands) {
                rt.pools.push_back(c.pool);
                rt.pool_scores.push_back(c.score);
            }
        }
        return out;
    }

    struct RefCells {
        std::vector<int32_t> pos;
        int32_t count = 0;
    };

    RefCells cells_for_token(int64_t t, const RefToken& tok) const {
        RefCells rc;
        rc.pos.assign(static_cast<size_t>(top_k), -1);
        int64_t total = 0;
        for (int32_t p : tok.pools) {
            for (int64_t r = 0; r < kpool; ++r)
                rc.pos[size_t(total++)] = int32_t(int64_t(p) * kpool + r);
        }
        const int32_t cell = cells[size_t(t)];
        if (select_tail && cell >= 0) {
            const int64_t group = int64_t(cell) / kpool;
            const int64_t tail_len = int64_t(cell) % kpool + 1;
            for (int64_t r = 0; r < tail_len; ++r)
                rc.pos[size_t(total++)] = int32_t(group * kpool + r);
        }
        rc.count = int32_t(total);
        return rc;
    }
};

std::vector<int32_t> pad_pool_candidates(const RefToken& tok, int64_t n_pool_slots) {
    std::vector<int32_t> out(static_cast<size_t>(n_pool_slots), -1);
    for (size_t i = 0; i < tok.pools.size() && int64_t(i) < n_pool_slots; ++i)
        out[i] = tok.pools[i];
    return out;
}

void check_scores_close(const std::vector<uint32_t>& got_bits, const std::vector<double>& ref, double abs_tol,
                        double rel_tol) {
    REQUIRE(got_bits.size() == ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const float got = std::bit_cast<float>(got_bits[i]);
        const double diff = std::abs(double(got) - ref[i]);
        CHECK(diff <= abs_tol + rel_tol * std::abs(ref[i]));
    }
}

struct SelectRun {
    std::vector<int32_t> sel;
    std::vector<int32_t> cnt;
};

SelectRun run_select(const gpu::Stream& stream, const RefData& rd, PoolCache& cache, int64_t n_tokens,
                     int64_t max_context, bool use_ws, int64_t pool_begin = 0, int64_t pool_end = -1,
                     int split_rank = 0, int split_size = 1, bool range_pools = false, bool check_scores = false) {
    REQUIRE(rd.T == n_tokens);
    (void)split_rank;
    (void)split_size;
    auto d_q = upload(rd.q, stream);
    auto d_w = upload(rd.w, stream);
    auto d_cells = upload(rd.cells, stream);
    const bool has_seqs = !rd.seq_ids.empty();
    std::optional<gpu::DeviceBuffer> d_seqs;
    if (has_seqs)
        d_seqs.emplace(upload(rd.seq_ids, stream));
    auto d_pt = upload(cache.page_table, stream);
    const int64_t out_w = range_pools ? rd.n_pool_slots() : rd.top_k;
    auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * out_w) * sizeof(int32_t)));
    auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * sizeof(int32_t)));
    const size_t ws_bytes = kernels::mla_indexer_select_workspace_bytes(n_tokens, max_context, cache.page_tokens,
                                                                        rd.kpool, rd.top_k, rd.select_tail);
    std::optional<gpu::DeviceBuffer> d_ws;
    kernels::Workspace ws{};
    if (use_ws && ws_bytes > 0) {
        d_ws.emplace(must(gpu::DeviceBuffer::create(0, ws_bytes)));
        ws = {d_ws->data(), ws_bytes};
    }
    const int64_t end = pool_end < 0 ? max_context : pool_end;
    if (range_pools) {
        auto d_scores = must(gpu::DeviceBuffer::create(0, size_t(n_tokens * rd.n_pool_slots()) * sizeof(float)));
        kernels::mla_indexer_select_range(
            as<float>(d_q.data()), as<float>(d_w.data()), cache.ptr(), cache.pool_page_stride,
            as<int32_t>(d_cells.data()), has_seqs ? as<int32_t>(d_seqs->data()) : nullptr, as<int32_t>(d_pt.data()),
            cache.page_table_stride, as<int32_t>(d_sel.data()), as<float>(d_scores.data()), as<int32_t>(d_cnt.data()),
            n_tokens, max_context, cache.page_tokens, rd.n_heads, rd.idx_dim, rd.kpool, rd.top_k, rd.select_tail,
            pool_begin, end, ws, stream.get());
        stream.sync();
        auto sel = download<int32_t>(d_sel, size_t(n_tokens * out_w), stream);
        auto cnt = download<int32_t>(d_cnt, size_t(n_tokens), stream);
        auto scores = download<uint32_t>(d_scores, size_t(n_tokens * rd.n_pool_slots()), stream);
        if (check_scores) {
            const auto refs = rd.select_range(pool_begin, end, 0, 1);
            for (int64_t t = 0; t < n_tokens; ++t) {
                const auto exp_sel = pad_pool_candidates(refs[size_t(t)], rd.n_pool_slots());
                CHECK(std::vector<int32_t>(sel.begin() + t * out_w, sel.begin() + (t + 1) * out_w) == exp_sel);
                CHECK(cnt[size_t(t)] == int32_t(refs[size_t(t)].pools.size()));
                std::vector<uint32_t> got_sc(static_cast<size_t>(refs[size_t(t)].pools.size()));
                for (size_t i = 0; i < got_sc.size(); ++i)
                    got_sc[i] = scores[size_t(t * out_w + i)];
                check_scores_close(got_sc, refs[size_t(t)].pool_scores, 2e-4, 2e-4);
            }
        }
        return {std::move(sel), std::move(cnt)};
    }
    kernels::mla_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), cache.ptr(), cache.pool_page_stride,
                                as<int32_t>(d_cells.data()), has_seqs ? as<int32_t>(d_seqs->data()) : nullptr,
                                as<int32_t>(d_pt.data()), cache.page_table_stride, as<int32_t>(d_sel.data()),
                                as<int32_t>(d_cnt.data()), n_tokens, max_context, cache.page_tokens, rd.n_heads,
                                rd.idx_dim, rd.kpool, rd.top_k, rd.select_tail, ws, stream.get());
    stream.sync();
    return {download<int32_t>(d_sel, size_t(n_tokens * out_w), stream),
            download<int32_t>(d_cnt, size_t(n_tokens), stream)};
}

RefData make_ref(int64_t T, int64_t n_heads, int64_t idx_dim, int64_t kpool, int64_t top_k, int64_t max_context,
                 bool select_tail, int64_t n_seqs, uint64_t seed, const std::vector<int32_t>& cells,
                 const std::vector<int32_t>& seq_ids, PoolCache& cache, int64_t stride_pad = 0,
                 int64_t pt_stride_extra = 0, int64_t page_mult = 1) {
    RefData rd;
    rd.T = T;
    rd.n_heads = n_heads;
    rd.idx_dim = idx_dim;
    rd.kpool = kpool;
    rd.top_k = top_k;
    rd.max_context = max_context;
    rd.select_tail = select_tail;
    rd.cells = cells;
    rd.seq_ids = seq_ids;
    cache = PoolCache::create(n_seqs, 64, kpool, idx_dim, rd.max_pools(), stride_pad, pt_stride_extra, page_mult,
                              max_context);
    rd.q = random_range(size_t(T * n_heads * idx_dim), seed + 1, -1.0f, 1.0f);
    rd.w = random_range(size_t(T * n_heads), seed + 2, -0.5f, 1.5f);
    std::vector<std::vector<float>> raw_keys(static_cast<size_t>(n_seqs));
    for (int64_t s = 0; s < n_seqs; ++s)
        raw_keys[size_t(s)] = random_range(size_t(rd.max_pools() * idx_dim), seed + 100 + uint64_t(s), -1.0f, 1.0f);
    rd.keys = cache.fill(rd.max_pools(), idx_dim, raw_keys);
    return rd;
}

} // namespace

TEST_CASE("MLA indexer zero-token guards and workspace sizing") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    CHECK(kernels::mla_indexer_select_workspace_bytes(0, 8192, 64, 4, 2048, true) == 0);
    CHECK(kernels::mla_indexer_select_workspace_bytes(-3, 8192, 64, 4, 2048, true) == 0);
    CHECK(kernels::mla_indexer_select_workspace_bytes(1, 0, 64, 4, 2048, true) == 0);
    // Fast path: max_pools <= pool_cap never scores.
    CHECK(kernels::mla_indexer_select_workspace_bytes(1, 2044, 64, 4, 2048, true) == 0);  // 511 pools == cap 511
    CHECK(kernels::mla_indexer_select_workspace_bytes(1, 2048, 64, 4, 2048, false) == 0); // 512 pools == cap 512
    const size_t ws_true = kernels::mla_indexer_select_workspace_bytes(1, 2600, 64, 4, 2048, true);
    CHECK(ws_true >= size_t(650) * sizeof(float));
    CHECK(ws_true % 256 == 0);
    const size_t ws_false = kernels::mla_indexer_select_workspace_bytes(1, 2600, 64, 4, 2048, false);
    CHECK(ws_false == ws_true);
    CHECK(kernels::mla_indexer_tp_merge_workspace_bytes(0, 4) == 0);
    CHECK(kernels::mla_indexer_tp_merge_workspace_bytes(2048, 4) ==
          ((size_t(4 * (2048 / 4)) * sizeof(float) + 255) / 256 * 256));

    kernels::mla_indexer_select(nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 1, nullptr, nullptr, 0, 8192,
                                64, 16, 128, 4, 2048, true, {}, stream.get());
    kernels::mla_indexer_select_range(nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 1, nullptr, nullptr,
                                      nullptr, 0, 8192, 64, 16, 128, 4, 2048, true, 0, 0, {}, stream.get());
    kernels::mla_indexer_select_tp_split(nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 1, nullptr, nullptr,
                                         nullptr, 0, 8192, 64, 16, 128, 4, 2048, true, 0, 2, {}, stream.get());
    kernels::mla_indexer_tp_encode_inplace(nullptr, 0, 2048, 0, 0, stream.get());
    kernels::mla_indexer_tp_decode_inplace(nullptr, nullptr, 0, 2048, stream.get());
    kernels::mla_indexer_tp_pack(nullptr, nullptr, 0, 4, 0, stream.get());
    kernels::mla_indexer_tp_merge(nullptr, 0, 4, true, nullptr, nullptr, nullptr, stream.get());
    stream.sync();
}

TEST_CASE("MLA indexer fast all-visible path and tail cells") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // select_tail true: top_k = 16, kpool = 4 -> pool_cap = 3; max_context = 12 cells -> 3 pools, always all visible.
    {
        const std::vector<int32_t> cells{-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        const int64_t T = int64_t(cells.size());
        PoolCache cache;
        RefData rd = make_ref(T, 16, 128, 4, 16, 12, true, 1, 700, cells, {}, cache);
        // Poison the pooled cache so any accidental scoring on the fast path would read garbage.
        std::fill(cache.host.begin(), cache.host.end(), uint16_t(0x7E00));
        cache.commit(stream);
        const auto got = run_select(stream, rd, cache, T, 12, false);
        const auto refs = rd.select_range(0, 12, 0, 1);
        for (int64_t t = 0; t < T; ++t) {
            const auto exp = rd.cells_for_token(t, refs[size_t(t)]);
            CHECK(got.cnt[size_t(t)] == exp.count);
            CHECK(std::vector<int32_t>(got.sel.begin() + t * 16, got.sel.begin() + (t + 1) * 16) == exp.pos);
        }
    }
    // select_tail false: max_context = 16 cells -> 4 pools == pool_cap 4, always fast.
    {
        const std::vector<int32_t> cells{-1, 0, 3, 4, 7, 8, 11, 15};
        const int64_t T = int64_t(cells.size());
        PoolCache cache;
        RefData rd = make_ref(T, 16, 128, 4, 16, 16, false, 1, 710, cells, {}, cache, 3, 2, 3);
        cache.commit(stream);
        const auto got = run_select(stream, rd, cache, T, 16, false);
        const auto refs = rd.select_range(0, 16, 0, 1);
        for (int64_t t = 0; t < T; ++t) {
            const auto exp = rd.cells_for_token(t, refs[size_t(t)]);
            CHECK(got.cnt[size_t(t)] == exp.count);
            CHECK(std::vector<int32_t>(got.sel.begin() + t * 16, got.sel.begin() + (t + 1) * 16) == exp.pos);
        }
        // Range pool candidates over the fast geometry (all local pools selected, scores still computed).
        const auto rgot = run_select(stream, rd, cache, T, 16, false, 2, 11, 0, 1, true, true);
        const auto rrefs = rd.select_range(2, 11, 0, 1);
        for (int64_t t = 0; t < T; ++t) {
            CHECK(rgot.cnt[size_t(t)] == int32_t(rrefs[size_t(t)].pools.size()));
            CHECK(std::vector<int32_t>(rgot.sel.begin() + t * 4, rgot.sel.begin() + (t + 1) * 4) ==
                  pad_pool_candidates(rrefs[size_t(t)], 4));
        }
    }
}

TEST_CASE("MLA indexer exact top-k with ties, negative weights, multi-sequence page tables and tail residues") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    for (bool select_tail : {true, false}) {
        CAPTURE(select_tail);
        constexpr int64_t kpool = 4;
        constexpr int64_t top_k = 16;
        constexpr int64_t max_context = 512; // 128 pools, page_tokens=64 -> 16 pools/page -> 8 pages/seq
        const std::vector<int32_t> cells{0, 1, 2, 3, 15, 16, 17, 18, 63, 64, 65, 66, 255, 256, 257, 511};
        const int64_t T = int64_t(cells.size());
        std::vector<int32_t> seq_ids(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t)
            seq_ids[size_t(t)] = int32_t(t & 1);
        PoolCache cache;
        RefData rd = make_ref(T, 16, 128, kpool, top_k, max_context, select_tail, 2, 800 + uint64_t(select_tail), cells,
                              seq_ids, cache, 5, 3, 5);
        // Negative weights on some heads/rows; all-zero weights and zero queries on deep tokens (> pool_cap) force
        // exact cutoff tie paths.
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < 16; ++h)
                if (((t + h) % 5) == 0)
                    rd.w[size_t(t * 16 + h)] = -std::abs(rd.w[size_t(t * 16 + h)]);
        for (int64_t h = 0; h < 16; ++h)
            rd.w[size_t(14 * 16 + h)] = 0.0f;
        for (int64_t d = 0; d < 16 * 128; ++d)
            rd.q[size_t(15 * 16 * 128 + d)] = 0.0f;
        cache.commit(stream);

        const auto refs = rd.select_range(0, max_context, 0, 1);
        for (bool use_ws : {false, true}) {
            CAPTURE(use_ws);
            const auto got = run_select(stream, rd, cache, T, max_context, use_ws);
            for (int64_t t = 0; t < T; ++t) {
                const auto exp = rd.cells_for_token(t, refs[size_t(t)]);
                CHECK(got.cnt[size_t(t)] == exp.count);
                CHECK(std::vector<int32_t>(got.sel.begin() + t * top_k, got.sel.begin() + (t + 1) * top_k) == exp.pos);
            }
        }
        // Range candidates over several slices, including empty and full ranges, with scores.
        const std::pair<int64_t, int64_t> ranges[] = {{0, max_context}, {7, 73}, {40, 40}, {60, 96}, {100, 10}, {0, 5}};
        for (const auto& [b, e] : ranges) {
            CAPTURE(b);
            CAPTURE(e);
            const auto rgot = run_select(stream, rd, cache, T, max_context, false, b, e, 0, 1, true, true);
            const auto rrefs = rd.select_range(b, e, 0, 1);
            for (int64_t t = 0; t < T; ++t) {
                CHECK(rgot.cnt[size_t(t)] == int32_t(rrefs[size_t(t)].pools.size()));
                const int64_t out_w = rd.n_pool_slots();
                CHECK(std::vector<int32_t>(rgot.sel.begin() + t * out_w, rgot.sel.begin() + (t + 1) * out_w) ==
                      pad_pool_candidates(rrefs[size_t(t)], out_w));
            }
        }
    }
}

TEST_CASE("MLA indexer scalar narrow-dim path and workspace split chunking parity") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // Narrow dims + odd page stride force the scalar key path and KDim=16.
    {
        const std::vector<int32_t> cells{7, 63, 127, 255};
        const int64_t T = int64_t(cells.size());
        PoolCache cache;
        RefData rd = make_ref(T, 7, 13, 4, 8, 256, true, 1, 900, cells, {}, cache, 3, 2, 1);
        cache.commit(stream);
        const auto refs = rd.select_range(0, 256, 0, 1);
        for (bool use_ws : {false, true}) {
            CAPTURE(use_ws);
            const auto got = run_select(stream, rd, cache, T, 256, use_ws);
            for (int64_t t = 0; t < T; ++t) {
                const auto exp = rd.cells_for_token(t, refs[size_t(t)]);
                CHECK(got.cnt[size_t(t)] == exp.count);
                CHECK(std::vector<int32_t>(got.sel.begin() + t * 8, got.sel.begin() + (t + 1) * 8) == exp.pos);
            }
        }
    }
    // > 2048-cell context (2600 cells -> 650 pools > 511/512 pool caps) with 16x128.
    for (bool select_tail : {true, false}) {
        CAPTURE(select_tail);
        constexpr int64_t kpool = 4;
        constexpr int64_t top_k = 2048;
        constexpr int64_t max_context = 2600; // 650 pools; page_tokens=64 -> 16 pools/page -> 41 pages
        const std::vector<int32_t> cells{3, 7, 2047, 2048, 2049, 2599};
        const int64_t T = int64_t(cells.size());
        PoolCache cache;
        RefData rd = make_ref(T, 16, 128, kpool, top_k, max_context, select_tail, 1, 1000 + uint64_t(select_tail),
                              cells, {}, cache, 0, 2, 3);
        cache.commit(stream);
        const auto refs = rd.select_range(0, max_context, 0, 1);
        const auto got_stream = run_select(stream, rd, cache, T, max_context, false);
        const auto got_ws = run_select(stream, rd, cache, T, max_context, true);
        CHECK(got_stream.sel == got_ws.sel);
        CHECK(got_stream.cnt == got_ws.cnt);
        for (int64_t t = 0; t < T; ++t) {
            const auto exp = rd.cells_for_token(t, refs[size_t(t)]);
            CHECK(got_ws.cnt[size_t(t)] == exp.count);
            CHECK(std::vector<int32_t>(got_ws.sel.begin() + t * top_k, got_ws.sel.begin() + (t + 1) * top_k) ==
                  exp.pos);
        }
        // Range and TP split candidates with/without workspace match CPU reference and each other.
        const auto r_stream = run_select(stream, rd, cache, T, max_context, false, 0, max_context, 0, 1, true, true);
        const auto r_ws = run_select(stream, rd, cache, T, max_context, true, 0, max_context, 0, 1, true, true);
        CHECK(r_stream.sel == r_ws.sel);
        CHECK(r_stream.cnt == r_ws.cnt);
    }
}

TEST_CASE("MLA indexer TP range/split, pack/merge parity and token-sharded encode/decode") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t kpool = 4;
    constexpr int64_t top_k = 2048;
    constexpr int64_t max_context = 2600;
    constexpr int64_t n_pool_slots = top_k / kpool;
    const size_t merge_bytes = kernels::mla_indexer_tp_merge_workspace_bytes(top_k, kpool);
    REQUIRE(merge_bytes >= size_t(4 * n_pool_slots) * sizeof(float));
    const size_t select_bytes = kernels::mla_indexer_select_workspace_bytes(1, max_context, 64, kpool, top_k, true);
    REQUIRE(select_bytes > 0);

    for (bool select_tail : {true, false}) {
        CAPTURE(select_tail);
        const std::vector<int32_t> cells_cases[] = {{3}, {2047}, {2048}, {2599}, {2599}};
        for (size_t ci = 0; ci < sizeof(cells_cases) / sizeof(cells_cases[0]); ++ci) {
            CAPTURE(ci);
            const auto& cells = cells_cases[ci];
            const int64_t T = 1;
            PoolCache cache;
            RefData rd = make_ref(T, 16, 128, kpool, top_k, max_context, select_tail, 1,
                                  1200 + uint64_t(ci) + (select_tail ? 50 : 0), cells, {}, cache, 0, 1, 3);
            cache.commit(stream);
            // Ties token for one case.
            if (ci == 4) {
                for (float& v : rd.w)
                    v = 0.0f;
            }
            const auto refs = rd.select_range(0, max_context, 0, 1);
            const auto exp_cells = rd.cells_for_token(0, refs[0]);

            auto d_q = upload(rd.q, stream);
            auto d_w = upload(rd.w, stream);
            auto d_cells = upload(rd.cells, stream);
            auto d_pt = upload(cache.page_table, stream);
            auto d_sel_ws = must(gpu::DeviceBuffer::create(0, select_bytes));

            auto run_full = [&](bool use_ws) {
                auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
                auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
                kernels::Workspace ws =
                    use_ws ? kernels::Workspace{d_sel_ws.data(), select_bytes} : kernels::Workspace{};
                kernels::mla_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), cache.ptr(),
                                            cache.pool_page_stride, as<int32_t>(d_cells.data()), nullptr,
                                            as<int32_t>(d_pt.data()), cache.page_table_stride,
                                            as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), T, max_context,
                                            cache.page_tokens, 16, 128, kpool, top_k, select_tail, ws, stream.get());
                return std::make_pair(download<int32_t>(d_sel, size_t(top_k), stream),
                                      download<int32_t>(d_cnt, 1, stream));
            };
            const auto full_ws = run_full(true);
            const auto full_stream = run_full(false);
            CHECK(full_ws.first == full_stream.first);
            CHECK(full_ws.second == full_stream.second);
            CHECK(full_ws.second == std::vector<int32_t>{exp_cells.count});
            CHECK(full_ws.first == exp_cells.pos);

            // Merge workspace per rank starts zeroed (only local score region written by tp_split).
            auto d_m0 = must(gpu::DeviceBuffer::create(0, merge_bytes));
            auto d_m1 = must(gpu::DeviceBuffer::create(0, merge_bytes));
            gpu::memset_async(d_m0.data(), 0, merge_bytes, stream);
            gpu::memset_async(d_m1.data(), 0, merge_bytes, stream);
            const auto rank_run = [&](int rank, gpu::DeviceBuffer& d_m, gpu::DeviceBuffer& d_sel,
                                      gpu::DeviceBuffer& d_cnt, bool use_ws) {
                kernels::Workspace ws =
                    use_ws ? kernels::Workspace{d_sel_ws.data(), select_bytes} : kernels::Workspace{};
                auto* m = as<float>(d_m.data());
                kernels::mla_indexer_select_tp_split(
                    as<float>(d_q.data()), as<float>(d_w.data()), cache.ptr(), cache.pool_page_stride,
                    as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()), cache.page_table_stride,
                    as<int32_t>(d_sel.data()), m + (2 + rank) * n_pool_slots, as<int32_t>(d_cnt.data()), T, max_context,
                    cache.page_tokens, 16, 128, kpool, top_k, select_tail, rank, 2, ws, stream.get());
                kernels::mla_indexer_tp_pack(m, as<int32_t>(d_sel.data()), top_k, kpool, rank, stream.get());
            };
            auto d_sel0 = must(gpu::DeviceBuffer::create(0, size_t(n_pool_slots) * sizeof(int32_t)));
            auto d_cnt0 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
            auto d_sel1 = must(gpu::DeviceBuffer::create(0, size_t(n_pool_slots) * sizeof(int32_t)));
            auto d_cnt1 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
            rank_run(0, d_m0, d_sel0, d_cnt0, true);
            rank_run(1, d_m1, d_sel1, d_cnt1, true);

            const auto refs0 = rd.select_range(0, max_context, 0, 2);
            const auto refs1 = rd.select_range(0, max_context, 1, 2);
            CHECK(download<int32_t>(d_cnt0, 1, stream) == std::vector<int32_t>{int32_t(refs0[0].pools.size())});
            CHECK(download<int32_t>(d_cnt1, 1, stream) == std::vector<int32_t>{int32_t(refs1[0].pools.size())});
            CHECK(download<int32_t>(d_sel0, size_t(n_pool_slots), stream) ==
                  pad_pool_candidates(refs0[0], n_pool_slots));
            CHECK(download<int32_t>(d_sel1, size_t(n_pool_slots), stream) ==
                  pad_pool_candidates(refs1[0], n_pool_slots));

            auto h0 = download<float>(d_m0, size_t(4 * n_pool_slots), stream);
            auto h1 = download<float>(d_m1, size_t(4 * n_pool_slots), stream);
            std::vector<float> sum(size_t(4 * n_pool_slots));
            for (size_t i = 0; i < sum.size(); ++i)
                sum[i] = h0[i] + h1[i];
            auto d_comb = upload(sum, stream);
            auto d_merged_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
            auto d_merged_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
            kernels::mla_indexer_tp_merge(as<float>(d_comb.data()), top_k, kpool, select_tail,
                                          as<int32_t>(d_cells.data()), as<int32_t>(d_merged_sel.data()),
                                          as<int32_t>(d_merged_cnt.data()), stream.get());
            CHECK(download<int32_t>(d_merged_sel, size_t(top_k), stream) == exp_cells.pos);
            CHECK(download<int32_t>(d_merged_cnt, 1, stream) == std::vector<int32_t>{exp_cells.count});

            // Streaming fallback tp_split with an empty workspace must merge identically.
            gpu::memset_async(d_m0.data(), 0, merge_bytes, stream);
            gpu::memset_async(d_m1.data(), 0, merge_bytes, stream);
            rank_run(0, d_m0, d_sel0, d_cnt0, false);
            rank_run(1, d_m1, d_sel1, d_cnt1, false);
            h0 = download<float>(d_m0, size_t(4 * n_pool_slots), stream);
            h1 = download<float>(d_m1, size_t(4 * n_pool_slots), stream);
            for (size_t i = 0; i < sum.size(); ++i)
                sum[i] = h0[i] + h1[i];
            auto d_comb2 = upload(sum, stream);
            auto d_m2 = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
            auto d_c2 = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
            kernels::mla_indexer_tp_merge(as<float>(d_comb2.data()), top_k, kpool, select_tail,
                                          as<int32_t>(d_cells.data()), as<int32_t>(d_m2.data()),
                                          as<int32_t>(d_c2.data()), stream.get());
            CHECK(download<int32_t>(d_m2, size_t(top_k), stream) == exp_cells.pos);
            CHECK(download<int32_t>(d_c2, 1, stream) == std::vector<int32_t>{exp_cells.count});
        }
    }

    // Merge with cells < 0 yields an empty selection (no history pools and no tail cells).
    {
        constexpr int64_t mk = 8;
        constexpr int64_t mkpool = 4;
        constexpr int64_t mslots = mk / mkpool;
        std::vector<float> ws_host(size_t(4 * mslots), 0.0f);
        auto d_ws = upload(ws_host, stream);
        const std::vector<int32_t> neg_cells{-1};
        auto d_cells = upload(neg_cells, stream);
        auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(mk) * sizeof(int32_t)));
        auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        kernels::mla_indexer_tp_merge(as<float>(d_ws.data()), mk, mkpool, true, as<int32_t>(d_cells.data()),
                                      as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), stream.get());
        CHECK(download<int32_t>(d_sel, size_t(mk), stream) == std::vector<int32_t>(size_t(mk), -1));
        CHECK(download<int32_t>(d_cnt, 1, stream) == std::vector<int32_t>{0});
    }

    // Pack zeros stale NaN scores in unused slots and peer regions.
    {
        constexpr int64_t small_k = 8;
        constexpr int64_t small_kpool = 4;
        constexpr int64_t small_slots = small_k / small_kpool;
        std::vector<float> ws_host(size_t(4 * small_slots), 7.0f);
        ws_host[size_t(2 * small_slots + 0)] = 1.5f;
        ws_host[size_t(2 * small_slots + 1)] = std::numeric_limits<float>::quiet_NaN();
        auto d_ws = upload(ws_host, stream);
        const std::vector<int32_t> local_sel{3, -1};
        auto d_sel = upload(local_sel, stream);
        kernels::mla_indexer_tp_pack(as<float>(d_ws.data()), as<int32_t>(d_sel.data()), small_k, small_kpool, 0,
                                     stream.get());
        const auto got = download<float>(d_ws, size_t(4 * small_slots), stream);
        for (int64_t j = 0; j < small_slots; ++j) {
            const bool valid = local_sel[size_t(j)] >= 0;
            CHECK(got[size_t(j)] == (valid ? float(local_sel[size_t(j)] + 1) : 0.0f));
            CHECK(got[size_t(small_slots + j)] == 0.0f);
            CHECK(got[size_t(3 * small_slots + j)] == 0.0f);
            CHECK(got[size_t(2 * small_slots + j)] == (valid ? 1.5f : 0.0f));
        }
    }

    // Token-sharded prefill encode/decode simulated all-reduce over final selected cells.
    {
        constexpr int64_t T = 7;
        constexpr int64_t enc_top_k = 32;
        std::vector<int32_t> local_sel(size_t(T * enc_top_k), -1);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t cnt = (t * 5) % (enc_top_k + 1);
            for (int64_t j = 0; j < cnt; ++j)
                local_sel[size_t(t * enc_top_k + j)] = int32_t((t * 17 + j * 3) % 1000);
        }
        auto d_a = upload(local_sel, stream);
        auto d_b = upload(local_sel, stream);
        constexpr int64_t split_tokens = 3;
        kernels::mla_indexer_tp_encode_inplace(as<int32_t>(d_a.data()), T, enc_top_k, split_tokens, 0, stream.get());
        kernels::mla_indexer_tp_encode_inplace(as<int32_t>(d_b.data()), T, enc_top_k, split_tokens, 1, stream.get());
        const auto ea = download<float>(d_a, size_t(T * enc_top_k), stream);
        const auto eb = download<float>(d_b, size_t(T * enc_top_k), stream);
        std::vector<float> combined(size_t(T * enc_top_k));
        for (int64_t t = 0; t < T; ++t) {
            const bool row0 = t < split_tokens;
            for (int64_t j = 0; j < enc_top_k; ++j) {
                const size_t i = size_t(t * enc_top_k + j);
                const float enc_val = local_sel[i] >= 0 ? float(local_sel[i] + 1) : 0.0f;
                if (row0) {
                    CHECK(ea[i] == enc_val);
                    CHECK(eb[i] == 0.0f);
                } else {
                    CHECK(ea[i] == 0.0f);
                    CHECK(eb[i] == enc_val);
                }
                combined[i] = ea[i] + eb[i];
            }
        }
        auto d_comb = upload(combined, stream);
        auto d_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
        kernels::mla_indexer_tp_decode_inplace(as<int32_t>(d_comb.data()), as<int32_t>(d_cnt.data()), T, enc_top_k,
                                               stream.get());
        CHECK(download<int32_t>(d_comb, size_t(T * enc_top_k), stream) == local_sel);
        std::vector<int32_t> expect_cnt(size_t(T), 0);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t j = 0; j < enc_top_k; ++j)
                expect_cnt[size_t(t)] += local_sel[size_t(t * enc_top_k + j)] >= 0 ? 1 : 0;
        CHECK(download<int32_t>(d_cnt, size_t(T), stream) == expect_cnt);
    }
}

TEST_CASE("MLA indexer captures and replays in a CUDA graph across deeper updated contexts") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t T = 1;
    constexpr int64_t kpool = 4;
    constexpr int64_t top_k = 2048;
    constexpr int64_t max_context = 2600;
    const int64_t max_pools = max_context / kpool;

    // Two cache/page-table versions to exercise updated device pointers during replay.
    auto make_cache_version = [&](uint64_t seed, int64_t mult, int64_t shift, std::vector<float>& keys_out) {
        PoolCache c = PoolCache::create(1, 64, kpool, 128, max_pools, 0, 2, mult, max_context);
        for (size_t i = 0; i < c.page_table.size(); ++i) {
            const int64_t val = (int64_t(c.page_table[i]) + shift) % c.n_pages;
            c.page_table[i] = int32_t(val < 0 ? val + c.n_pages : val);
        }
        std::vector<std::vector<float>> raw(1, random_range(size_t(max_pools * 128), seed, -1.0f, 1.0f));
        keys_out = c.fill(max_pools, 128, raw)[0];
        return c;
    };
    std::vector<float> keys_v0, keys_v1;
    PoolCache c0 = make_cache_version(2000, 3, 0, keys_v0);
    PoolCache c1 = make_cache_version(2100, 5, 1, keys_v1);
    c0.commit(stream);
    c1.commit(stream);

    RefData rd;
    rd.T = T;
    rd.n_heads = 16;
    rd.idx_dim = 128;
    rd.kpool = kpool;
    rd.top_k = top_k;
    rd.max_context = max_context;
    rd.select_tail = true;
    rd.q = random_range(size_t(16 * 128), 2200, -1.0f, 1.0f);
    rd.w = random_range(size_t(16), 2201, -0.5f, 1.5f);
    rd.cells = {3};
    rd.keys = {keys_v0};

    auto d_q = upload(rd.q, stream);
    auto d_w = upload(rd.w, stream);
    std::vector<int32_t> cells_host{3};
    auto d_cells = upload(cells_host, stream);
    auto d_pt = upload(c0.page_table, stream);
    auto d_cache = must(gpu::DeviceBuffer::create(0, c0.host.size() * sizeof(uint16_t)));
    gpu::copy_async(d_cache.data(), c0.host.data(), c0.host.size() * sizeof(uint16_t), stream);

    const size_t ws_bytes = kernels::mla_indexer_select_workspace_bytes(T, max_context, 64, kpool, top_k, true);
    REQUIRE(ws_bytes > 0);
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
    auto d_sel = must(gpu::DeviceBuffer::create(0, size_t(top_k) * sizeof(int32_t)));
    auto d_cnt = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));

    auto launch = [&] {
        kernels::mla_indexer_select(as<float>(d_q.data()), as<float>(d_w.data()), as<uint16_t>(d_cache.data()),
                                    c0.pool_page_stride, as<int32_t>(d_cells.data()), nullptr, as<int32_t>(d_pt.data()),
                                    c0.page_table_stride, as<int32_t>(d_sel.data()), as<int32_t>(d_cnt.data()), T,
                                    max_context, 64, 16, 128, kpool, top_k, true, {d_ws.data(), ws_bytes},
                                    stream.get());
    };

    // Capture at a shallow depth (own tail only, fast path).
    launch();
    stream.sync();
    gpu::Graph::begin_capture(stream);
    launch();
    gpu::Graph g = must(gpu::Graph::end_capture(stream));

    struct Replay {
        int version;
        int32_t cell;
        int64_t mult;
    };
    const Replay replays[] = {{0, 3, 3},    {0, 2047, 3}, {0, 2048, 3}, {0, 2599, 3},
                              {1, 2047, 5}, {1, 2048, 5}, {1, 2599, 5}};
    for (const Replay& r : replays) {
        CAPTURE(r.version);
        CAPTURE(r.cell);
        if (r.version == 0) {
            gpu::copy_async(d_cache.data(), c0.host.data(), c0.host.size() * sizeof(uint16_t), stream);
            gpu::copy_async(d_pt.data(), c0.page_table.data(), c0.page_table.size() * sizeof(int32_t), stream);
            rd.keys = {keys_v0};
        } else {
            gpu::copy_async(d_cache.data(), c1.host.data(), c1.host.size() * sizeof(uint16_t), stream);
            gpu::copy_async(d_pt.data(), c1.page_table.data(), c1.page_table.size() * sizeof(int32_t), stream);
            rd.keys = {keys_v1};
        }
        cells_host[0] = r.cell;
        gpu::copy_async(d_cells.data(), cells_host.data(), sizeof(int32_t), stream);
        rd.cells = cells_host;
        g.launch(stream, 1);
        stream.sync();
        const auto refs = rd.select_range(0, max_context, 0, 1);
        const auto exp = rd.cells_for_token(0, refs[0]);
        const auto got_sel = download<int32_t>(d_sel, size_t(top_k), stream);
        const auto got_cnt = download<int32_t>(d_cnt, 1, stream);
        CHECK(got_cnt == std::vector<int32_t>{exp.count});
        CHECK(got_sel == exp.pos);
    }
}
