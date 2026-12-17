#pragma once

// Shared by the attention tests and the attention benchmark: a paged F16 KV cache filled through kv_write, random
// K/V/Q, and an fp64 host reference.

#include "matmul_test_util.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <numeric>
#include <random>
#include <vector>

namespace am::test {

// One sequence of a step: cells 0..ctx-1 are in the cache, the step's tokens are the last n_tokens of them.
struct AttnSeq {
    int ctx = 0;
    int n_tokens = 0;
};

// K/V of one KV-head layer for one sequence, [ctx][n_kv_heads][D], rounded to f16 and back (what the cache holds).
struct HostKv {
    std::vector<float> k, v;
};

inline float f16_round(float x) {
    return __half2float(__float2half(x));
}

inline HostKv random_kv(int ctx, int n_kv_heads, int D, uint64_t seed) {
    HostKv kv;
    kv.k.resize(size_t(ctx) * size_t(n_kv_heads) * size_t(D));
    kv.v.resize(kv.k.size());
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < kv.k.size(); ++i) {
        kv.k[i] = f16_round(dist(rng));
        kv.v[i] = f16_round(dist(rng));
    }
    return kv;
}

// A paged cache with shuffled physical pages; every byte not written by kv_write is f16 NaN, so a read of an
// unwritten cell poisons the result.
struct PagedCache {
    gpu::DeviceBuffer k, v, page_table;
    kernels::PagedKv view{};
    int n_pages = 0;
    int max_pages = 0; // per sequence (page table stride)
};

inline PagedCache make_cache(int D, int n_kv_heads, const std::vector<int>& ctx, uint64_t seed,
                             const gpu::Stream& stream, int page_tokens = 64, int spare_pages = 3,
                             KvType kv_type = KvType::F16) {
    int max_pages = 1;
    int total = spare_pages;
    for (int n : ctx) {
        max_pages = std::max(max_pages, (n + page_tokens - 1) / page_tokens);
        total += (n + page_tokens - 1) / page_tokens;
    }
    const int64_t page_stride = int64_t(page_tokens) * n_kv_heads * int64_t(kv_row_bytes(kv_type, D));
    const size_t pool_bytes = static_cast<size_t>(total) * static_cast<size_t>(page_stride);

    std::vector<int32_t> perm(static_cast<size_t>(total));
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> pt(ctx.size() * static_cast<size_t>(max_pages), -1);
    size_t next = 0;
    for (size_t s = 0; s < ctx.size(); ++s) {
        for (int p = 0; p < (ctx[s] + page_tokens - 1) / page_tokens; ++p)
            pt[s * static_cast<size_t>(max_pages) + static_cast<size_t>(p)] = perm[next++];
    }

    PagedCache c{must(gpu::DeviceBuffer::create(0, pool_bytes)), must(gpu::DeviceBuffer::create(0, pool_bytes)),
                 must(gpu::DeviceBuffer::create(0, pt.size() * sizeof(int32_t)))};
    c.n_pages = total;
    c.max_pages = max_pages;
    gpu::memset_async(c.k.data(), 0xFF, c.k.bytes(), stream);
    gpu::memset_async(c.v.data(), 0xFF, c.v.bytes(), stream);
    gpu::copy_async(c.page_table.data(), pt.data(), pt.size() * sizeof(int32_t), stream);
    stream.sync();

    c.view.k = c.k.data();
    c.view.v = c.v.data();
    c.view.page_stride_bytes = page_stride;
    c.view.page_table = static_cast<const int32_t*>(c.page_table.data());
    c.view.page_table_stride = max_pages;
    c.view.page_tokens = page_tokens;
    c.view.n_kv_heads = n_kv_heads;
    c.view.head_dim = D;
    c.view.type = kv_type;
    return c;
}

// The host value of one Q8_0-encoded group of kKvQ8GroupSize values, as kv_encode.cuh encodes and load_tile_q8_0
// decodes it. Q8_0 attention reads the cache, so the references compare against these values.
inline float q8_0_round(float v, float amax) {
    const float dh = f16_round(std::min(amax / 127.0f, 65504.0f));
    const float inv = dh != 0.0f ? 1.0f / dh : 0.0f;
    const int q = std::max(-127, std::min(127, int(std::nearbyint(v * inv))));
    return f16_round(float(q) * dh);
}

inline HostKv q8_0_host_kv(const HostKv& in, int D) {
    HostKv out;
    out.k.resize(in.k.size());
    out.v.resize(in.v.size());
    const auto round_rows = [&](const std::vector<float>& src, std::vector<float>& dst) {
        for (size_t row = 0; row < src.size() / size_t(D); ++row) {
            const float* s = src.data() + row * size_t(D);
            float* d = dst.data() + row * size_t(D);
            for (int g = 0; g < D; g += kKvQ8GroupSize) {
                float amax = 0.0f;
                for (int j = 0; j < kKvQ8GroupSize; ++j)
                    amax = std::max(amax, std::fabs(s[g + j]));
                for (int j = 0; j < kKvQ8GroupSize; ++j)
                    d[g + j] = q8_0_round(s[g + j], amax);
            }
        }
    };
    round_rows(in.k, out.k);
    round_rows(in.v, out.v);
    return out;
}

// Writes cells [0, ctx) of sequence `seq` through kv_write, in chunks.
inline void fill_cache(const PagedCache& c, int seq, const HostKv& kv, int ctx, const gpu::Stream& stream) {
    const int per_cell = c.view.n_kv_heads * c.view.head_dim;
    const int chunk = 4096;
    gpu::DeviceBuffer kd = must(gpu::DeviceBuffer::create(0, size_t(chunk) * size_t(per_cell) * sizeof(float)));
    gpu::DeviceBuffer vd = must(gpu::DeviceBuffer::create(0, size_t(chunk) * size_t(per_cell) * sizeof(float)));
    gpu::DeviceBuffer cd = must(gpu::DeviceBuffer::create(0, size_t(chunk) * sizeof(int32_t)));
    gpu::DeviceBuffer sd = must(gpu::DeviceBuffer::create(0, size_t(chunk) * sizeof(int32_t)));
    std::vector<int32_t> cells(static_cast<size_t>(chunk)), seqs(static_cast<size_t>(chunk), seq);
    for (int c0 = 0; c0 < ctx; c0 += chunk) {
        const int n = std::min(chunk, ctx - c0);
        std::iota(cells.begin(), cells.begin() + n, c0);
        gpu::copy_async(kd.data(), kv.k.data() + size_t(c0) * size_t(per_cell), size_t(n) * per_cell * sizeof(float),
                        stream);
        gpu::copy_async(vd.data(), kv.v.data() + size_t(c0) * size_t(per_cell), size_t(n) * per_cell * sizeof(float),
                        stream);
        gpu::copy_async(cd.data(), cells.data(), size_t(n) * sizeof(int32_t), stream);
        gpu::copy_async(sd.data(), seqs.data(), size_t(n) * sizeof(int32_t), stream);
        kernels::kv_write(as<float>(kd.data()), as<float>(vd.data()), as<int32_t>(cd.data()), as<int32_t>(sd.data()),
                          c.view, n, stream.get());
        stream.sync();
    }
}

// fp64 attention of one token row (all its heads) over its visible cells.
inline void reference_row(const float* q, const HostKv& kv, int n_q_heads, int n_kv_heads, int D, int cell, int window,
                          float scale, double* out) {
    const int gqa = n_q_heads / n_kv_heads;
    const int lo = window > 0 ? std::max(0, cell - window + 1) : 0;
    std::vector<double> s(size_t(cell - lo + 1));
    for (int h = 0; h < n_q_heads; ++h) {
        const int kvh = h / gqa;
        const float* qh = q + size_t(h) * D;
        double mx = -1e300;
        for (int c = lo; c <= cell; ++c) {
            const float* kr = kv.k.data() + (size_t(c) * n_kv_heads + kvh) * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d)
                dot += double(qh[d]) * double(kr[d]);
            s[size_t(c - lo)] = dot * scale;
            mx = std::max(mx, s[size_t(c - lo)]);
        }
        double sum = 0.0;
        std::vector<double> acc(size_t(D), 0.0);
        for (int c = lo; c <= cell; ++c) {
            const double p = std::exp(s[size_t(c - lo)] - mx);
            sum += p;
            const float* vr = kv.v.data() + (size_t(c) * n_kv_heads + kvh) * D;
            for (int d = 0; d < D; ++d)
                acc[size_t(d)] += p * double(vr[d]);
        }
        for (int d = 0; d < D; ++d)
            out[size_t(h) * D + d] = acc[size_t(d)] / sum;
    }
}

struct ErrMetrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

template <class A, class B>
ErrMetrics compare_rows(const A* got, const B* ref, size_t n) {
    double d2 = 0.0, r2 = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(ref[i]);
        d2 += d * d;
        r2 += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, std::abs(d));
    }
    return {r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2), mx};
}

} // namespace am::test
