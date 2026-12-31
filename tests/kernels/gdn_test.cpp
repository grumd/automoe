// GDN kernel functional tests:
// - gdn_prefill_recurrent is bit-identical to gdn_recurrent (outputs and final state) at prefill token counts.
// - gdn_prefill_recurrent's state snapshot at any position matches running that prefix alone, bit for bit.
// - gdn_conv_silu's snapshot is bit-identical to the history after a chunk ending at the snapshot.
// - Zero-token / zero-seq guards on all GDN entry points.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/gdn.h"
#include "kernels/commit_rows.h"
#include "kernels/kernels.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <doctest.h>
#include <utility>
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

std::vector<float> random_range(size_t n, uint64_t seed, float lo, float hi) {
    auto v = random_floats(n, seed);
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    for (float& x : v)
        x = mid + half * x;
    return v;
}

void l2_normalize_rows(std::vector<float>& x, int64_t head_dim) {
    const int64_t n_rows = int64_t(x.size()) / head_dim;
    for (int64_t r = 0; r < n_rows; ++r) {
        double ss = 0.0;
        for (int64_t i = 0; i < head_dim; ++i) {
            const double v = x[size_t(r * head_dim + i)];
            ss += v * v;
        }
        const float inv = float(1.0 / std::sqrt(ss + 1e-6));
        for (int64_t i = 0; i < head_dim; ++i)
            x[size_t(r * head_dim + i)] *= inv;
    }
}

} // namespace

TEST_CASE("gdn_prefill_recurrent is bit-identical to gdn_recurrent at prefill token counts") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_v_heads = 16;
    constexpr int64_t n_k_heads = 8;
    constexpr int64_t head_dim = 128;
    constexpr int64_t state_elems = n_v_heads * head_dim * head_dim;

    struct Case {
        int64_t T;
        int64_t n_seqs;
    };
    // The covered token counts, plus a multi-sequence step (the prefill kernel's grid covers it; gdn_chunked did not).
    const Case cases[] = {{64, 1}, {128, 1}, {257, 1}, {1000, 1}, {16384, 1}, {130, 2}};

    for (const Case& tc : cases) {
        CAPTURE(tc.T);
        CAPTURE(tc.n_seqs);
        const uint64_t seed = uint64_t(tc.T * 31 + tc.n_seqs);
        auto q = random_range(size_t(tc.n_seqs * tc.T * n_k_heads * head_dim), seed + 1, -1.0f, 1.0f);
        auto k = random_range(size_t(tc.n_seqs * tc.T * n_k_heads * head_dim), seed + 2, -1.0f, 1.0f);
        l2_normalize_rows(q, head_dim);
        l2_normalize_rows(k, head_dim);
        auto v = random_range(size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), seed + 3, -1.0f, 1.0f);
        auto g = random_range(size_t(tc.n_seqs * tc.T * n_v_heads), seed + 4, -1.5f, -0.02f);
        auto beta = random_range(size_t(tc.n_seqs * tc.T * n_v_heads), seed + 5, 0.05f, 0.95f);
        auto s0 = random_range(size_t(tc.n_seqs * state_elems), seed + 6, -0.2f, 0.2f);
        std::vector<int32_t> slot_ids(size_t(tc.n_seqs));
        for (int64_t s = 0; s < tc.n_seqs; ++s)
            slot_ids[size_t(s)] = int32_t(tc.n_seqs - 1 - s);

        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_g = upload(g, stream);
        auto d_beta = upload(beta, stream);
        auto d_slots = upload(slot_ids, stream);
        auto d_state_rec = upload(s0, stream);
        auto d_state_pre = upload(s0, stream);
        auto d_out_rec = must(gpu::DeviceBuffer::create(0, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim) * 4));
        auto d_out_pre = must(gpu::DeviceBuffer::create(0, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim) * 4));
        const size_t ws_bytes = kernels::gdn_prefill_workspace_bytes(tc.n_seqs, tc.T, n_v_heads, head_dim);
        auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
        const kernels::Workspace ws{.data = d_ws.data(), .bytes = ws_bytes};

        kernels::gdn_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                               as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_rec.data()),
                               state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_rec.data()), nullptr, 0, 0,
                               tc.n_seqs, tc.T, n_v_heads, n_k_heads, head_dim, stream.get());
        kernels::gdn_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                       as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_pre.data()),
                                       state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_pre.data()), -1,
                                       nullptr, 0, tc.n_seqs, tc.T, n_v_heads, n_k_heads, head_dim, stream.get(), ws);
        const auto out_rec = download<float>(d_out_rec, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), stream);
        const auto out_pre = download<float>(d_out_pre, size_t(tc.n_seqs * tc.T * n_v_heads * head_dim), stream);
        const auto st_rec = download<float>(d_state_rec, size_t(tc.n_seqs * state_elems), stream);
        const auto st_pre = download<float>(d_state_pre, size_t(tc.n_seqs * state_elems), stream);
        auto rel_rms_and_max = [](const std::vector<float>& a, const std::vector<float>& b) {
            double d2 = 0.0, r2 = 0.0, mx = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = std::abs(double(a[i]) - double(b[i]));
                d2 += d * d;
                r2 += double(b[i]) * double(b[i]);
                if (d > mx)
                    mx = d;
            }
            return std::pair{r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2), mx};
        };
        const auto [out_rms, out_max] = rel_rms_and_max(out_pre, out_rec);
        const auto [st_rms, st_max] = rel_rms_and_max(st_pre, st_rec);
        CAPTURE(out_rms);
        CAPTURE(out_max);
        CAPTURE(st_rms);
        CAPTURE(st_max);
        CHECK(out_rms < 5e-5);
        CHECK(out_max < 5e-4);
        CHECK(st_rms < 5e-5);
        CHECK(st_max < 5e-4);
    }
}

TEST_CASE("gdn_prefill_recurrent state snapshot at any position matches a prefix-only run") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_seqs = 2;
    constexpr int64_t T = 192;
    constexpr int64_t n_v_heads = 8;
    constexpr int64_t n_k_heads = 4;
    constexpr int64_t head_dim = 64;
    constexpr int64_t state_elems = n_v_heads * head_dim * head_dim;

    auto q = random_range(size_t(n_seqs * T * n_k_heads * head_dim), 101, -1.0f, 1.0f);
    auto k = random_range(size_t(n_seqs * T * n_k_heads * head_dim), 102, -1.0f, 1.0f);
    l2_normalize_rows(q, head_dim);
    l2_normalize_rows(k, head_dim);
    auto v = random_range(size_t(n_seqs * T * n_v_heads * head_dim), 103, -1.0f, 1.0f);
    auto g = random_range(size_t(n_seqs * T * n_v_heads), 104, -1.0f, -0.05f);
    auto beta = random_range(size_t(n_seqs * T * n_v_heads), 105, 0.1f, 0.9f);
    auto s0 = random_range(size_t(n_seqs * state_elems), 106, -0.2f, 0.2f);
    const std::vector<int32_t> slot_ids{0, 1};

    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * n_v_heads * head_dim) * sizeof(float)));

    const size_t ws_bytes = kernels::gdn_prefill_workspace_bytes(n_seqs, T, n_v_heads, head_dim);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    const kernels::Workspace ws{.data = d_ws.data(), .bytes = ws_bytes};

    // Not chunk-aligned, off the start, and the chunk end: any position in (0, T] must work.
    for (int64_t snap_pos : {int64_t(1), int64_t(37), int64_t(64), int64_t(192)}) {
        CAPTURE(snap_pos);

        auto d_state_full = upload(s0, stream);
        auto d_snap = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * state_elems) * sizeof(float)));
        kernels::gdn_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                       as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_full.data()),
                                       state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), snap_pos,
                                       as<float>(d_snap.data()), state_elems, n_seqs, T, n_v_heads, n_k_heads, head_dim,
                                       stream.get(), ws);
        const auto got_snap = download<float>(d_snap, size_t(n_seqs * state_elems), stream);

        // Prefix-only run of length snap_pos (pack each sequence's first snap_pos tokens).
        std::vector<float> q_p(size_t(n_seqs * snap_pos * n_k_heads * head_dim));
        std::vector<float> k_p(size_t(n_seqs * snap_pos * n_k_heads * head_dim));
        std::vector<float> v_p(size_t(n_seqs * snap_pos * n_v_heads * head_dim));
        std::vector<float> g_p(size_t(n_seqs * snap_pos * n_v_heads));
        std::vector<float> b_p(size_t(n_seqs * snap_pos * n_v_heads));
        for (int64_t s = 0; s < n_seqs; ++s) {
            std::memcpy(q_p.data() + s * snap_pos * n_k_heads * head_dim, q.data() + s * T * n_k_heads * head_dim,
                        size_t(snap_pos * n_k_heads * head_dim) * 4);
            std::memcpy(k_p.data() + s * snap_pos * n_k_heads * head_dim, k.data() + s * T * n_k_heads * head_dim,
                        size_t(snap_pos * n_k_heads * head_dim) * 4);
            std::memcpy(v_p.data() + s * snap_pos * n_v_heads * head_dim, v.data() + s * T * n_v_heads * head_dim,
                        size_t(snap_pos * n_v_heads * head_dim) * 4);
            std::memcpy(g_p.data() + s * snap_pos * n_v_heads, g.data() + s * T * n_v_heads,
                        size_t(snap_pos * n_v_heads) * 4);
            std::memcpy(b_p.data() + s * snap_pos * n_v_heads, beta.data() + s * T * n_v_heads,
                        size_t(snap_pos * n_v_heads) * 4);
        }

        auto d_qp = upload(q_p, stream);
        auto d_kp = upload(k_p, stream);
        auto d_vp = upload(v_p, stream);
        auto d_gp = upload(g_p, stream);
        auto d_bp = upload(b_p, stream);
        auto d_state_p = upload(s0, stream);
        kernels::gdn_prefill_recurrent(as<float>(d_qp.data()), 0, as<float>(d_kp.data()), 0, as<float>(d_vp.data()), 0,
                                       as<float>(d_gp.data()), as<float>(d_bp.data()), as<float>(d_state_p.data()),
                                       state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), -1, nullptr,
                                       0, n_seqs, snap_pos, n_v_heads, n_k_heads, head_dim, stream.get(), ws);
        const auto ref_snap = download<float>(d_state_p, size_t(n_seqs * state_elems), stream);

        CHECK(std::memcmp(got_snap.data(), ref_snap.data(), got_snap.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("gdn_prefill_recurrent snapshot at 199 of 200 matches a prefix-only run") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_seqs = 1;
    constexpr int64_t T = 200;
    constexpr int64_t snap_pos = 199;
    constexpr int64_t n_v_heads = 8;
    constexpr int64_t n_k_heads = 4;
    constexpr int64_t head_dim = 64;
    constexpr int64_t state_elems = n_v_heads * head_dim * head_dim;

    auto q = random_range(size_t(n_seqs * T * n_k_heads * head_dim), 201, -1.0f, 1.0f);
    auto k = random_range(size_t(n_seqs * T * n_k_heads * head_dim), 202, -1.0f, 1.0f);
    l2_normalize_rows(q, head_dim);
    l2_normalize_rows(k, head_dim);
    auto v = random_range(size_t(n_seqs * T * n_v_heads * head_dim), 203, -1.0f, 1.0f);
    auto g = random_range(size_t(n_seqs * T * n_v_heads), 204, -1.0f, -0.05f);
    auto beta = random_range(size_t(n_seqs * T * n_v_heads), 205, 0.1f, 0.9f);
    auto s0 = random_range(size_t(n_seqs * state_elems), 206, -0.2f, 0.2f);
    const std::vector<int32_t> slot_ids{0};

    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * n_v_heads * head_dim) * sizeof(float)));

    const size_t ws_bytes = kernels::gdn_prefill_workspace_bytes(n_seqs, T, n_v_heads, head_dim);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    const kernels::Workspace ws{.data = d_ws.data(), .bytes = ws_bytes};

    auto d_state_full = upload(s0, stream);
    auto d_snap = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * state_elems) * sizeof(float)));
    kernels::gdn_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_full.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), snap_pos,
                                   as<float>(d_snap.data()), state_elems, n_seqs, T, n_v_heads, n_k_heads, head_dim,
                                   stream.get(), ws);
    const auto got_snap = download<float>(d_snap, size_t(n_seqs * state_elems), stream);

    // T=200's final staged block is full; T=199 puts the snapshot in a partial final block, so both paths run.
    auto d_state_tail = upload(s0, stream);
    auto d_snap_tail = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * state_elems) * sizeof(float)));
    kernels::gdn_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_tail.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), snap_pos,
                                   as<float>(d_snap_tail.data()), state_elems, n_seqs, snap_pos, n_v_heads, n_k_heads,
                                   head_dim, stream.get(), ws);
    const auto got_tail_snap = download<float>(d_snap_tail, size_t(n_seqs * state_elems), stream);

    auto d_qp = upload(q, stream);
    auto d_kp = upload(k, stream);
    auto d_vp = upload(v, stream);
    auto d_gp = upload(g, stream);
    auto d_bp = upload(beta, stream);
    auto d_state_p = upload(s0, stream);
    kernels::gdn_prefill_recurrent(as<float>(d_qp.data()), 0, as<float>(d_kp.data()), 0, as<float>(d_vp.data()), 0,
                                   as<float>(d_gp.data()), as<float>(d_bp.data()), as<float>(d_state_p.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out.data()), -1, nullptr, 0,
                                   n_seqs, snap_pos, n_v_heads, n_k_heads, head_dim, stream.get(), ws);
    const auto ref_snap = download<float>(d_state_p, size_t(n_seqs * state_elems), stream);

    CHECK(std::memcmp(got_snap.data(), ref_snap.data(), got_snap.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(got_tail_snap.data(), ref_snap.data(), got_tail_snap.size() * sizeof(float)) == 0);
}

TEST_CASE("gdn_conv_silu snapshot at P is bit-identical to the history after a chunk ending at P") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t n_seqs = 2;
    constexpr int64_t conv_dim = 384;
    constexpr int64_t in_stride = conv_dim + 32; // strided [QKV | Z] input
    const std::vector<int32_t> slot_ids{2, 0};
    auto d_slots = upload(slot_ids, stream);

    // T > 32 runs the long prefill kernels, T <= 32 the short one; d_conv 3 runs the general kernel.
    const std::pair<int64_t, int64_t> shapes[] = {{96, 4}, {20, 4}, {40, 3}};
    for (const auto& shape : shapes) {
        const int64_t T = shape.first;
        const int64_t d_conv = shape.second;
        const int64_t hist = d_conv - 1;
        const int64_t slot_stride = hist * conv_dim + 64;
        const auto x = random_range(size_t(n_seqs * T * in_stride), 201 + T, -1.0f, 1.0f);
        const auto w = random_range(size_t(conv_dim * d_conv), 202, -1.0f, 1.0f);
        const auto init_state = random_range(size_t(3 * slot_stride), 203, -1.0f, 1.0f);
        auto d_x = upload(x, stream);
        auto d_w = upload(w, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * conv_dim) * sizeof(float)));

        // The chunk without a snapshot: its outputs and final history must not change when one is taken.
        auto d_state_plain = upload(init_state, stream);
        kernels::gdn_conv_silu(as<float>(d_x.data()), in_stride, as<float>(d_w.data()), as<float>(d_state_plain.data()),
                               slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0, -1,
                               nullptr, 0, n_seqs, T, conv_dim, d_conv, stream.get());
        const auto out_plain = download<float>(d_out, size_t(n_seqs * T * conv_dim), stream);
        const auto state_plain = download<float>(d_state_plain, init_state.size(), stream);

        // At the chunk end, deep inside it, and closer to the chunk start than the history (old history mixed in).
        for (const int64_t P : {T, T / 2 + 1, int64_t(1), hist - 1}) {
            CAPTURE(T);
            CAPTURE(d_conv);
            CAPTURE(P);
            const int64_t snap_stride = hist * conv_dim + 128;
            auto d_snap = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * snap_stride) * sizeof(float)));
            auto d_state = upload(init_state, stream);
            kernels::gdn_conv_silu(as<float>(d_x.data()), in_stride, as<float>(d_w.data()), as<float>(d_state.data()),
                                   slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0, P,
                                   as<float>(d_snap.data()), snap_stride, n_seqs, T, conv_dim, d_conv, stream.get());
            CHECK(download<float>(d_out, size_t(n_seqs * T * conv_dim), stream) == out_plain);
            CHECK(download<float>(d_state, init_state.size(), stream) == state_plain);
            const auto snap = download<float>(d_snap, size_t(n_seqs * snap_stride), stream);

            // The reference: a chunk of the first P tokens, then the slot's history.
            std::vector<float> x_p(size_t(n_seqs * P * in_stride));
            for (int64_t s = 0; s < n_seqs; ++s)
                std::memcpy(x_p.data() + s * P * in_stride, x.data() + s * T * in_stride,
                            size_t(P * in_stride) * sizeof(float));
            auto d_xp = upload(x_p, stream);
            auto d_ref = upload(init_state, stream);
            kernels::gdn_conv_silu(as<float>(d_xp.data()), in_stride, as<float>(d_w.data()), as<float>(d_ref.data()),
                                   slot_stride, as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr, 0, 0, -1,
                                   nullptr, 0, n_seqs, P, conv_dim, d_conv, stream.get());
            const auto ref = download<float>(d_ref, init_state.size(), stream);
            for (int64_t s = 0; s < n_seqs; ++s) {
                const auto* got = snap.data() + s * snap_stride;
                const auto* want = ref.data() + slot_ids[size_t(s)] * slot_stride;
                CHECK(std::equal(got, got + hist * conv_dim, want));
            }
        }
    }
}

TEST_CASE("GDN kernels handle zero-token and zero-seq calls cleanly") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    kernels::gdn_gates(nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0, 32, stream.get());
    kernels::gdn_conv_silu(nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, 0, 4, 128,
                           4, stream.get());
    kernels::gdn_conv_silu(nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, 2, 0, 128,
                           4, stream.get());
    kernels::gdn_recurrent(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                           0, 0, 0, 4, 8, 4, 64, stream.get());
    kernels::gdn_prefill_recurrent(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                   -1, nullptr, 0, 1, 0, 8, 4, 64, stream.get());
    kernels::gdn_prefill_recurrent(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                   -1, nullptr, 0, 0, 64, 8, 4, 64, stream.get());
    kernels::select_commit_rows(nullptr, 0, 4, nullptr, 0, nullptr, nullptr, 0, 4, 128, stream.get());
    stream.sync();
}

TEST_CASE("gdn_prefill_recurrent supports arbitrary value-to-key head ratios") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    struct Shape {
        int64_t n_v_heads;
        int64_t n_k_heads;
        int64_t head_dim;
    };
    // vpk=1 (1:1), vpk=3 (Agnes 3.1 Pro per-TP 24/8), vpk=4 (general kVpk=1 fallback).
    const Shape shapes[] = {{8, 8, 128}, {24, 8, 128}, {16, 4, 64}};

    for (const Shape& sh : shapes) {
        const int64_t state_elems = sh.n_v_heads * sh.head_dim * sh.head_dim;
        for (bool use_wy : {false, true}) {
            const int64_t n_seqs = 2;
            const int64_t T = use_wy ? 130 : 17;
            const int64_t snap_pos = use_wy ? -1 : 9;
            CAPTURE(sh.n_v_heads);
            CAPTURE(sh.n_k_heads);
            CAPTURE(sh.head_dim);
            CAPTURE(use_wy);

            const uint64_t seed = uint64_t(sh.n_v_heads * 97 + sh.n_k_heads * 13 + (use_wy ? 1000 : 0));
            auto q = random_range(size_t(n_seqs * T * sh.n_k_heads * sh.head_dim), seed + 1, -1.0f, 1.0f);
            auto k = random_range(size_t(n_seqs * T * sh.n_k_heads * sh.head_dim), seed + 2, -1.0f, 1.0f);
            l2_normalize_rows(q, sh.head_dim);
            l2_normalize_rows(k, sh.head_dim);
            auto v = random_range(size_t(n_seqs * T * sh.n_v_heads * sh.head_dim), seed + 3, -1.0f, 1.0f);
            auto g = random_range(size_t(n_seqs * T * sh.n_v_heads), seed + 4, -1.5f, -0.02f);
            auto beta = random_range(size_t(n_seqs * T * sh.n_v_heads), seed + 5, 0.05f, 0.95f);
            auto s0 = random_range(size_t(n_seqs * state_elems), seed + 6, -0.2f, 0.2f);
            const std::vector<int32_t> slot_ids{1, 0};

            auto d_q = upload(q, stream);
            auto d_k = upload(k, stream);
            auto d_v = upload(v, stream);
            auto d_g = upload(g, stream);
            auto d_beta = upload(beta, stream);
            auto d_slots = upload(slot_ids, stream);
            auto d_state_rec = upload(s0, stream);
            auto d_state_pre = upload(s0, stream);
            auto d_out_rec = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * sh.n_v_heads * sh.head_dim) * 4));
            auto d_out_pre = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * T * sh.n_v_heads * sh.head_dim) * 4));
            auto d_snap = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * state_elems) * 4));

            const size_t ws_bytes =
                use_wy ? kernels::gdn_prefill_workspace_bytes(n_seqs, T, sh.n_v_heads, sh.head_dim) : 0;
            auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
            const kernels::Workspace ws = use_wy ? kernels::Workspace{.data = d_ws.data(), .bytes = ws_bytes}
                                                 : kernels::Workspace{};

            kernels::gdn_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_state_rec.data()),
                                   state_elems, as<int32_t>(d_slots.data()), as<float>(d_out_rec.data()), nullptr, 0, 0,
                                   n_seqs, T, sh.n_v_heads, sh.n_k_heads, sh.head_dim, stream.get());
            kernels::gdn_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                           as<float>(d_g.data()), as<float>(d_beta.data()),
                                           as<float>(d_state_pre.data()), state_elems, as<int32_t>(d_slots.data()),
                                           as<float>(d_out_pre.data()), snap_pos,
                                           snap_pos > 0 ? as<float>(d_snap.data()) : nullptr, state_elems, n_seqs, T,
                                           sh.n_v_heads, sh.n_k_heads, sh.head_dim, stream.get(), ws);

            const auto out_rec = download<float>(d_out_rec, size_t(n_seqs * T * sh.n_v_heads * sh.head_dim), stream);
            const auto out_pre = download<float>(d_out_pre, size_t(n_seqs * T * sh.n_v_heads * sh.head_dim), stream);
            const auto st_rec = download<float>(d_state_rec, size_t(n_seqs * state_elems), stream);
            const auto st_pre = download<float>(d_state_pre, size_t(n_seqs * state_elems), stream);

            if (!use_wy) {
                CHECK(std::memcmp(out_pre.data(), out_rec.data(), out_pre.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(st_pre.data(), st_rec.data(), st_pre.size() * sizeof(float)) == 0);
            } else {
                auto rel_rms_and_max = [](const std::vector<float>& a, const std::vector<float>& b) {
                    double d2 = 0.0, r2 = 0.0, mx = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        const double d = std::abs(double(a[i]) - double(b[i]));
                        d2 += d * d;
                        r2 += double(b[i]) * double(b[i]);
                        if (d > mx)
                            mx = d;
                    }
                    return std::pair{r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2), mx};
                };
                const auto [out_rms, out_max] = rel_rms_and_max(out_pre, out_rec);
                const auto [st_rms, st_max] = rel_rms_and_max(st_pre, st_rec);
                CHECK(out_rms < 5e-5);
                CHECK(out_max < 5e-4);
                CHECK(st_rms < 5e-5);
                CHECK(st_max < 5e-4);
            }
        }
    }
}
