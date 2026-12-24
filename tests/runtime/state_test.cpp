// StateSlots and VerifyScratch tests:
// - allocate / release / exhaustion / reuse / reset / copy
// - non-mutating speculative verify (W = 4, n_seqs = 3 with mixed L = 0, 2, 4 on device) + commit(L)
//   for GDN recurrent state, GDN conv history, and PLE conv history (including CUDA graph replay).

#include "../gpu/gpu_test.h"
#include "../kernels/matmul_test_util.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/gdn.h"
#include "kernels/kernels.h"
#include "kernels/arch/ple.h"
#include "kernels/arch/qsa.h"
#include "runtime/host_tier.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <unistd.h>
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

std::vector<float> download_ptr(const float* dev_ptr, size_t n, const gpu::Stream& stream) {
    std::vector<float> v(n);
    if (n > 0)
        gpu::copy_async(v.data(), dev_ptr, n * sizeof(float), stream);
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

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    return m;
}

constexpr int kRegState = 0;
constexpr int kRegConv = 1;
constexpr int kRegPle = 2;

// One-group geometry (every layer the same shape), the shape every pool had before groups.
KvGeometry geom1(int n_layers, int page_tokens, int n_kv_heads, int head_dim, KvType kv_type = KvType::F16,
                 int side_raw_dim = 0, int side_pool_dim = 0, int block_tokens = 0) {
    return KvGeometry{.groups = {{.n_layers = n_layers,
                                  .n_kv_heads = n_kv_heads,
                                  .head_dim = head_dim,
                                  .side_raw_dim = side_raw_dim,
                                  .side_pool_dim = side_pool_dim}},
                      .page_tokens = page_tokens,
                      .kv_type = kv_type,
                      .block_tokens = block_tokens};
}

StateLayout make_layout(int n_gdn, int64_t gdn_state, int64_t gdn_conv, int n_ple, int64_t ple_conv) {
    return StateLayout{.regions = {
                           StateRegionSpec{.n_layers = n_gdn, .elems_per_layer = gdn_state},
                           StateRegionSpec{.n_layers = n_gdn, .elems_per_layer = gdn_conv},
                           StateRegionSpec{.n_layers = n_ple, .elems_per_layer = ple_conv},
                       }};
}

} // namespace

TEST_CASE("StateSlots allocate, release, exhaustion, reset, and copy") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // Invalid creation arguments return errors.
    CHECK(!StateSlots::create(0, make_layout(-1, 64, 64, 0, 0), 4).ok());
    CHECK(!StateSlots::create(0, make_layout(1, 64, 64, 0, 0), 0).ok());
    CHECK(!VerifyScratch::create(0, make_layout(1, 64, 64, 0, 0), 0, 4).ok());

    // Overflowing layouts / allocation sizes return errors rather than wrapping.
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    CHECK(!StateSlots::create(0, make_layout(1, kMaxI64, 0, 0, 0), 1).ok());
    CHECK(!StateSlots::create(0, make_layout(1000000, kMaxI64 / 100, 0, 0, 0), 1).ok());
    CHECK(!StateSlots::create(0, make_layout(1, kMaxI64 / 4, 0, 0, 0), 8).ok());
    CHECK(!VerifyScratch::create(0, make_layout(1, kMaxI64 / 4, 0, 0, 0), 4, 4).ok());

    const StateLayout layout = make_layout(2, 4 * 16 * 16, 3 * 128, 1, 9 * 128);
    StateSlots slots = must(StateSlots::create(0, layout, 3));
    CHECK(slots.n_slots() == 3);
    CHECK(slots.bytes_per_slot() >=
          size_t(2 * layout.regions[kRegState].elems_per_layer + 2 * layout.regions[kRegConv].elems_per_layer + layout.regions[kRegPle].elems_per_layer) * sizeof(float));

    // Allocate until exhausted, then release and re-allocate.
    const int s0 = slots.allocate();
    const int s1 = slots.allocate();
    const int s2 = slots.allocate();
    CHECK(slots.allocate() == -1);
    const std::set<int> allocated{s0, s1, s2};
    CHECK(allocated.size() == 3);

    slots.release(s1);
    CHECK(slots.allocate() == s1);
    CHECK(slots.allocate() == -1);

    // Fill slot s0 across all GDN state, GDN conv, and PLE conv buffers, copy to s2, verify exact match, then reset s0.
    const auto gdn0 = random_floats(size_t(layout.regions[kRegState].elems_per_layer), 1);
    const auto gdn1 = random_floats(size_t(layout.regions[kRegState].elems_per_layer), 2);
    const auto conv0 = random_floats(size_t(layout.regions[kRegConv].elems_per_layer), 3);
    const auto conv1 = random_floats(size_t(layout.regions[kRegConv].elems_per_layer), 4);
    const auto ple0 = random_floats(size_t(layout.regions[kRegPle].elems_per_layer), 5);

    gpu::copy_async(slots.region_base(kRegState, 0) + int64_t(s0) * slots.region_slot_stride(kRegState), gdn0.data(),
                    gdn0.size() * sizeof(float), stream);
    gpu::copy_async(slots.region_base(kRegState, 1) + int64_t(s0) * slots.region_slot_stride(kRegState), gdn1.data(),
                    gdn1.size() * sizeof(float), stream);
    gpu::copy_async(slots.region_base(kRegConv, 0) + int64_t(s0) * slots.region_slot_stride(kRegConv), conv0.data(),
                    conv0.size() * sizeof(float), stream);
    gpu::copy_async(slots.region_base(kRegConv, 1) + int64_t(s0) * slots.region_slot_stride(kRegConv), conv1.data(),
                    conv1.size() * sizeof(float), stream);
    gpu::copy_async(slots.region_base(kRegPle, 0) + int64_t(s0) * slots.region_slot_stride(kRegPle), ple0.data(),
                    ple0.size() * sizeof(float), stream);

    slots.copy(s2, s0, stream);
    CHECK(download_ptr(slots.region_base(kRegState, 0) + int64_t(s2) * slots.region_slot_stride(kRegState), gdn0.size(), stream) ==
          gdn0);
    CHECK(download_ptr(slots.region_base(kRegState, 1) + int64_t(s2) * slots.region_slot_stride(kRegState), gdn1.size(), stream) ==
          gdn1);
    CHECK(download_ptr(slots.region_base(kRegConv, 0) + int64_t(s2) * slots.region_slot_stride(kRegConv), conv0.size(), stream) ==
          conv0);
    CHECK(download_ptr(slots.region_base(kRegConv, 1) + int64_t(s2) * slots.region_slot_stride(kRegConv), conv1.size(), stream) ==
          conv1);
    CHECK(download_ptr(slots.region_base(kRegPle, 0) + int64_t(s2) * slots.region_slot_stride(kRegPle), ple0.size(), stream) ==
          ple0);

    slots.reset(s0, stream);
    const auto z_gdn =
        download_ptr(slots.region_base(kRegState, 0) + int64_t(s0) * slots.region_slot_stride(kRegState), gdn0.size(), stream);
    const auto z_conv =
        download_ptr(slots.region_base(kRegConv, 1) + int64_t(s0) * slots.region_slot_stride(kRegConv), conv1.size(), stream);
    const auto z_ple =
        download_ptr(slots.region_base(kRegPle, 0) + int64_t(s0) * slots.region_slot_stride(kRegPle), ple0.size(), stream);
    CHECK(std::all_of(z_gdn.begin(), z_gdn.end(), [](float x) { return x == 0.0f; }));
    CHECK(std::all_of(z_conv.begin(), z_conv.end(), [](float x) { return x == 0.0f; }));
    CHECK(std::all_of(z_ple.begin(), z_ple.end(), [](float x) { return x == 0.0f; }));
    // s2 must be unaffected by resetting s0.
    CHECK(download_ptr(slots.region_base(kRegPle, 0) + int64_t(s2) * slots.region_slot_stride(kRegPle), ple0.size(), stream) ==
          ple0);
}

TEST_CASE("Non-mutating verify (W=4, n_seqs=3, mixed L={0,2,4}) + commit(L) matches step-by-step execution") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int n_seqs = 3;
    constexpr int W = 4;
    constexpr int64_t n_v_heads = 4;
    constexpr int64_t n_k_heads = 2;
    constexpr int64_t head_dim = 32;
    constexpr int64_t key_dim = n_k_heads * head_dim;
    constexpr int64_t value_dim = n_v_heads * head_dim;
    constexpr int64_t conv_dim = 2 * key_dim + value_dim;
    constexpr int64_t d_conv = 4;
    constexpr int64_t hist_len = d_conv - 1;
    constexpr int64_t ple_conv_elems = 3 * 128;

    const StateLayout layout = make_layout(1, n_v_heads * head_dim * head_dim, hist_len * conv_dim, 1, ple_conv_elems);

    // Allocate two pools: one for verify+commit, one for step-by-step reference.
    StateSlots slots = must(StateSlots::create(0, layout, n_seqs + 1));
    StateSlots ref_slots = must(StateSlots::create(0, layout, n_seqs));
    VerifyScratch scratch = must(VerifyScratch::create(0, layout, n_seqs, W));

    // Use non-trivial slot mapping (slots 2, 0, 3) to verify device-indexed slot_ids.
    const std::vector<int32_t> slot_ids{2, 0, 3};
    const std::vector<int32_t> ref_slot_ids{0, 1, 2};
    const std::vector<int32_t> accepted_L{0, 2, 4};

    // Random initial committed states for all 3 sequences.
    std::vector<std::vector<float>> init_gdn(n_seqs), init_conv(n_seqs), init_ple(n_seqs);
    for (int s = 0; s < n_seqs; ++s) {
        init_gdn[size_t(s)] = random_range(size_t(layout.regions[kRegState].elems_per_layer), uint64_t(10 + s), -0.2f, 0.2f);
        init_conv[size_t(s)] = random_range(size_t(layout.regions[kRegConv].elems_per_layer), uint64_t(20 + s), -1.0f, 1.0f);
        init_ple[size_t(s)] = random_range(size_t(layout.regions[kRegPle].elems_per_layer), uint64_t(30 + s), -1.0f, 1.0f);

        auto write_init = [&](const StateSlots& pool, int slot) {
            gpu::copy_async(pool.region_base(kRegState, 0) + int64_t(slot) * pool.region_slot_stride(kRegState),
                            init_gdn[size_t(s)].data(), init_gdn[size_t(s)].size() * 4, stream);
            gpu::copy_async(pool.region_base(kRegConv, 0) + int64_t(slot) * pool.region_slot_stride(kRegConv),
                            init_conv[size_t(s)].data(), init_conv[size_t(s)].size() * 4, stream);
            gpu::copy_async(pool.region_base(kRegPle, 0) + int64_t(slot) * pool.region_slot_stride(kRegPle),
                            init_ple[size_t(s)].data(), init_ple[size_t(s)].size() * 4, stream);
        };
        write_init(slots, slot_ids[size_t(s)]);
        write_init(ref_slots, ref_slot_ids[size_t(s)]);
    }

    // Inputs for W = 4 tokens per sequence.
    auto qkv_in = random_range(size_t(n_seqs * W * conv_dim), 100, -1.0f, 1.0f);
    auto conv_w = random_range(size_t(conv_dim * d_conv), 101, -0.5f, 0.5f);
    auto g = random_range(size_t(n_seqs * W * n_v_heads), 102, -1.0f, -0.05f);
    auto beta = random_range(size_t(n_seqs * W * n_v_heads), 103, 0.1f, 0.9f);
    // Synthetic PLE conv stashed histories for each (seq, w).
    std::vector<std::vector<std::vector<float>>> ple_steps(n_seqs, std::vector<std::vector<float>>(W));
    for (int s = 0; s < n_seqs; ++s) {
        for (int w = 0; w < W; ++w) {
            ple_steps[size_t(s)][size_t(w)] =
                random_range(size_t(ple_conv_elems), uint64_t(200 + s * 10 + w), -1.0f, 1.0f);
            gpu::copy_async(scratch.region_base(kRegPle, 0) + int64_t(s * W + w) * scratch.entry_stride(),
                            ple_steps[size_t(s)][size_t(w)].data(), size_t(ple_conv_elems) * 4, stream);
        }
    }

    auto d_qkv_in = upload(qkv_in, stream);
    auto d_conv_w = upload(conv_w, stream);
    auto d_g = upload(g, stream);
    auto d_beta = upload(beta, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_acc = upload(accepted_L, stream);
    auto d_qkv_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * W * conv_dim) * 4));
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs * W * n_v_heads * head_dim) * 4));

    // 1. Run non-mutating verify pass (conv + recurrent) into scratch.
    kernels::gdn_conv_silu(as<float>(d_qkv_in.data()), conv_dim, as<float>(d_conv_w.data()), slots.region_base(kRegConv, 0),
                           slots.region_slot_stride(kRegConv), as<int32_t>(d_slots.data()), as<float>(d_qkv_out.data()),
                           scratch.region_base(kRegConv, 0), scratch.entry_stride(), W, -1, nullptr, 0, n_seqs, W, conv_dim,
                           d_conv, stream.get());

    // Normalize q and k slices of qkv_out on host for simplicity (same q, k fed to step-by-step reference).
    auto qkv_post = download_ptr(as<float>(d_qkv_out.data()), size_t(n_seqs * W * conv_dim), stream);
    std::vector<float> q_all(size_t(n_seqs * W * key_dim));
    std::vector<float> k_all(size_t(n_seqs * W * key_dim));
    std::vector<float> v_all(size_t(n_seqs * W * value_dim));
    for (int tok = 0; tok < n_seqs * W; ++tok) {
        const float* row = qkv_post.data() + int64_t(tok) * conv_dim;
        std::memcpy(q_all.data() + int64_t(tok) * key_dim, row, size_t(key_dim) * 4);
        std::memcpy(k_all.data() + int64_t(tok) * key_dim, row + key_dim, size_t(key_dim) * 4);
        std::memcpy(v_all.data() + int64_t(tok) * value_dim, row + 2 * key_dim, size_t(value_dim) * 4);
    }
    l2_normalize_rows(q_all, head_dim);
    l2_normalize_rows(k_all, head_dim);
    auto d_q = upload(q_all, stream);
    auto d_k = upload(k_all, stream);
    auto d_v = upload(v_all, stream);

    kernels::gdn_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                           as<float>(d_g.data()), as<float>(d_beta.data()), slots.region_base(kRegState, 0),
                           slots.region_slot_stride(kRegState), as<int32_t>(d_slots.data()), as<float>(d_out.data()),
                           scratch.region_base(kRegState, 0), scratch.entry_stride(), W, n_seqs, W, n_v_heads, n_k_heads,
                           head_dim, stream.get());

    // 2. Verify committed state is COMPLETELY untouched before commit().
    for (int s = 0; s < n_seqs; ++s) {
        const int slot = slot_ids[size_t(s)];
        CHECK(download_ptr(slots.region_base(kRegState, 0) + int64_t(slot) * slots.region_slot_stride(kRegState),
                           size_t(layout.regions[kRegState].elems_per_layer), stream) == init_gdn[size_t(s)]);
        CHECK(download_ptr(slots.region_base(kRegConv, 0) + int64_t(slot) * slots.region_slot_stride(kRegConv),
                           size_t(layout.regions[kRegConv].elems_per_layer), stream) == init_conv[size_t(s)]);
        CHECK(download_ptr(slots.region_base(kRegPle, 0) + int64_t(slot) * slots.region_slot_stride(kRegPle),
                           size_t(layout.regions[kRegPle].elems_per_layer), stream) == init_ple[size_t(s)]);
    }

    // 3. Commit inside a CUDA graph (proves commit(L) is graph-capturable with L on device).
    gpu::Graph::begin_capture(stream);
    slots.commit(as<int32_t>(d_slots.data()), as<int32_t>(d_acc.data()), n_seqs, W, scratch, stream);
    gpu::Graph commit_graph = must(gpu::Graph::end_capture(stream));
    commit_graph.launch(stream, 1);

    // 4. Run step-by-step reference for each sequence s over its accepted_L[s] tokens.
    auto d_ref_qkv_out = must(gpu::DeviceBuffer::create(0, size_t(conv_dim) * 4));
    auto d_ref_out = must(gpu::DeviceBuffer::create(0, size_t(n_v_heads * head_dim) * 4));
    for (int s = 0; s < n_seqs; ++s) {
        const std::vector<int32_t> one_slot{ref_slot_ids[size_t(s)]};
        auto d_one_slot = upload(one_slot, stream);
        for (int w = 0; w < accepted_L[size_t(s)]; ++w) {
            const int64_t tok = int64_t(s) * W + w;
            kernels::gdn_conv_silu(as<float>(d_qkv_in.data()) + tok * conv_dim, conv_dim, as<float>(d_conv_w.data()),
                                   ref_slots.region_base(kRegConv, 0), ref_slots.region_slot_stride(kRegConv),
                                   as<int32_t>(d_one_slot.data()), as<float>(d_ref_qkv_out.data()), nullptr, 0, 0, -1,
                                   nullptr, 0, 1, 1, conv_dim, d_conv, stream.get());
            kernels::gdn_recurrent(as<float>(d_q.data()) + tok * key_dim, 0, as<float>(d_k.data()) + tok * key_dim, 0,
                                   as<float>(d_v.data()) + tok * value_dim, 0, as<float>(d_g.data()) + tok * n_v_heads,
                                   as<float>(d_beta.data()) + tok * n_v_heads, ref_slots.region_base(kRegState, 0),
                                   ref_slots.region_slot_stride(kRegState), as<int32_t>(d_one_slot.data()),
                                   as<float>(d_ref_out.data()), nullptr, 0, 0, 1, 1, n_v_heads, n_k_heads, head_dim,
                                   stream.get());
        }
    }

    // 5. Compare committed slots against step-by-step reference for all 3 state types.
    for (int s = 0; s < n_seqs; ++s) {
        CAPTURE(s);
        const int slot = slot_ids[size_t(s)];
        const int rslot = ref_slot_ids[size_t(s)];
        const int L = accepted_L[size_t(s)];

        const auto got_gdn = download_ptr(slots.region_base(kRegState, 0) + int64_t(slot) * slots.region_slot_stride(kRegState),
                                          size_t(layout.regions[kRegState].elems_per_layer), stream);
        const auto ref_gdn =
            download_ptr(ref_slots.region_base(kRegState, 0) + int64_t(rslot) * ref_slots.region_slot_stride(kRegState),
                         size_t(layout.regions[kRegState].elems_per_layer), stream);
        CHECK(max_abs_diff(got_gdn, ref_gdn) == 0.0);

        const auto got_conv = download_ptr(slots.region_base(kRegConv, 0) + int64_t(slot) * slots.region_slot_stride(kRegConv),
                                           size_t(layout.regions[kRegConv].elems_per_layer), stream);
        const auto ref_conv =
            download_ptr(ref_slots.region_base(kRegConv, 0) + int64_t(rslot) * ref_slots.region_slot_stride(kRegConv),
                         size_t(layout.regions[kRegConv].elems_per_layer), stream);
        CHECK(max_abs_diff(got_conv, ref_conv) == 0.0);

        const auto got_ple = download_ptr(slots.region_base(kRegPle, 0) + int64_t(slot) * slots.region_slot_stride(kRegPle),
                                          size_t(layout.regions[kRegPle].elems_per_layer), stream);
        const auto& expected_ple = (L == 0) ? init_ple[size_t(s)] : ple_steps[size_t(s)][size_t(L - 1)];
        CHECK(got_ple == expected_ple);
    }
}

TEST_CASE("StateSlots::commit handles W < scratch.max_width() with n_seqs > 1 and rejects out-of-range L") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int n_seqs = 3;
    constexpr int scratch_W = 6;
    constexpr int call_W = 3;
    const StateLayout layout = make_layout(1, 64, 64, 1, 64);

    StateSlots slots = must(StateSlots::create(0, layout, n_seqs));
    VerifyScratch scratch = must(VerifyScratch::create(0, layout, n_seqs, scratch_W));

    // Distinct initial values per slot so untouched slots are verifiable.
    std::vector<std::vector<float>> init_vals(n_seqs);
    for (int s = 0; s < n_seqs; ++s) {
        init_vals[size_t(s)] = random_range(64, uint64_t(1000 + s), -1.0f, 1.0f);
        gpu::copy_async(slots.region_base(kRegState, 0) + int64_t(s) * slots.region_slot_stride(kRegState),
                        init_vals[size_t(s)].data(), 64 * sizeof(float), stream);
        gpu::copy_async(slots.region_base(kRegConv, 0) + int64_t(s) * slots.region_slot_stride(kRegConv), init_vals[size_t(s)].data(),
                        64 * sizeof(float), stream);
        gpu::copy_async(slots.region_base(kRegPle, 0) + int64_t(s) * slots.region_slot_stride(kRegPle), init_vals[size_t(s)].data(),
                        64 * sizeof(float), stream);
    }

    // Populate scratch entries indexed by (seq * scratch_W + w).
    std::vector<std::vector<std::vector<float>>> stashed(n_seqs, std::vector<std::vector<float>>(scratch_W));
    for (int s = 0; s < n_seqs; ++s) {
        for (int w = 0; w < scratch_W; ++w) {
            stashed[size_t(s)][size_t(w)] = random_range(64, uint64_t(2000 + s * 10 + w), -1.0f, 1.0f);
            const int64_t off = int64_t(s * scratch_W + w) * scratch.entry_stride();
            gpu::copy_async(scratch.region_base(kRegState, 0) + off, stashed[size_t(s)][size_t(w)].data(), 64 * sizeof(float),
                            stream);
            gpu::copy_async(scratch.region_base(kRegConv, 0) + off, stashed[size_t(s)][size_t(w)].data(), 64 * sizeof(float),
                            stream);
            gpu::copy_async(scratch.region_base(kRegPle, 0) + off, stashed[size_t(s)][size_t(w)].data(), 64 * sizeof(float),
                            stream);
        }
    }

    // seq 0: L = 2 (valid), seq 1: L = 3 (valid, at call_W), seq 2: L = 5 (> call_W, must be a no-op).
    const std::vector<int32_t> slot_ids{0, 1, 2};
    const std::vector<int32_t> accepted{2, 3, 5};
    auto d_slots = upload(slot_ids, stream);
    auto d_acc = upload(accepted, stream);

    slots.commit(as<int32_t>(d_slots.data()), as<int32_t>(d_acc.data()), n_seqs, call_W, scratch, stream);

    for (int s = 0; s < n_seqs; ++s) {
        const auto& expected = (accepted[size_t(s)] <= call_W) ? stashed[size_t(s)][size_t(accepted[size_t(s)] - 1)]
                                                               : init_vals[size_t(s)];
        CHECK(download_ptr(slots.region_base(kRegState, 0) + int64_t(s) * slots.region_slot_stride(kRegState), 64, stream) ==
              expected);
        CHECK(download_ptr(slots.region_base(kRegConv, 0) + int64_t(s) * slots.region_slot_stride(kRegConv), 64, stream) == expected);
        CHECK(download_ptr(slots.region_base(kRegPle, 0) + int64_t(s) * slots.region_slot_stride(kRegPle), 64, stream) == expected);
    }
}

TEST_CASE("KvPool validation, allocate/release/exhaustion, alignment, and multi-sequence page table") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // Invalid creation arguments return errors.
    CHECK(!KvPool::create(0, KvGeometry{}, 4).ok());
    CHECK(!KvPool::create(0, geom1(2, 64, 2, 256, KvType::F16, 128, 128, 4), 0).ok());
    // page_tokens % block_tokens != 0
    CHECK(!KvPool::create(0, geom1(2, 65, 2, 256, KvType::F16, 128, 128, 4), 4).ok());
    CHECK(!KvPool::create(0, geom1(0, 64, 2, 256, KvType::F16, 128, 128, 4), 4).ok());
    CHECK(!KvPool::create(0, geom1(2, 64, 0, 256, KvType::F16, 128, 128, 4), 4).ok());

    // Overflowing dimensions return errors rather than wrapping.
    constexpr int kMaxInt = std::numeric_limits<int>::max();
    CHECK(!KvPool::create(0, geom1(kMaxInt, kMaxInt, kMaxInt, kMaxInt, KvType::F16, 128, 128, 1), 4).ok());
    CHECK(!KvPool::create(0, geom1(1000000, 64, 1000000, 1000000, KvType::F16, 128, 128, 4), 1000000).ok());

    const KvGeometry geom = geom1(2, 16, 2, 64, KvType::F16, 32, 32, 4);
    const KvGroup& grp = geom.groups[0];
    KvPool pool = must(KvPool::create(0, geom, 6));
    CHECK(pool.n_pages() == 6);
    CHECK(pool.geometry() == geom);
    CHECK(pool.page_stride_bytes() / 2 >= size_t(16 * 2 * 64 * 2 + 16 * 32 + 4 * 32) * sizeof(uint16_t));

    // Every per-layer slab base is 256-byte aligned and non-overlapping within page 0, and page_stride covers all
    // layers of a page.
    CHECK(size_t(static_cast<const std::byte*>(pool.k_base(1)) - static_cast<const std::byte*>(pool.k_base(0))) * 2 ==
          pool.page_stride_bytes());
    for (int l = 0; l < 2; ++l) {
        CHECK((reinterpret_cast<uintptr_t>(pool.k_base(l)) & 255u) == 0);
        CHECK((reinterpret_cast<uintptr_t>(pool.v_base(l)) & 255u) == 0);
        CHECK((reinterpret_cast<uintptr_t>(pool.side_raw_base(l)) & 255u) == 0);
        CHECK((reinterpret_cast<uintptr_t>(pool.side_pool_base(l)) & 255u) == 0);
        CHECK(static_cast<const std::byte*>(pool.v_base(l)) > static_cast<const std::byte*>(pool.k_base(l)));
        CHECK(reinterpret_cast<const std::byte*>(pool.side_raw_base(l)) >
              static_cast<const std::byte*>(pool.v_base(l)));
        CHECK(pool.side_pool_base(l) > pool.side_raw_base(l));
        CHECK(pool.k_page_stride_bytes() == pool.v_page_stride_bytes());
        CHECK(pool.k_page_stride_bytes() == pool.side_raw_page_stride() * int64_t(sizeof(uint16_t)));
        CHECK(pool.k_page_stride_bytes() == pool.side_pool_page_stride() * int64_t(sizeof(uint16_t)));
    }
    CHECK(static_cast<const std::byte*>(pool.k_base(1)) > reinterpret_cast<const std::byte*>(pool.side_pool_base(0)));
    CHECK(static_cast<const std::byte*>(pool.k_base(0)) + pool.k_page_stride_bytes() >
          reinterpret_cast<const std::byte*>(pool.side_pool_base(1)));

    // Allocate until exhausted, release and re-allocate.
    std::vector<int> pages;
    for (int i = 0; i < 6; ++i) {
        const int p = pool.allocate();
        REQUIRE(p >= 0);
        pages.push_back(p);
    }
    CHECK(pool.allocate() == -1);
    const std::set<int> uniq(pages.begin(), pages.end());
    CHECK(uniq.size() == 6);

    pool.release(pages[2]);
    CHECK(pool.allocate() == pages[2]);
    CHECK(pool.allocate() == -1);

    // Multi-sequence non-contiguous page table: 2 sequences, 2 pages each (non-contiguous physical ids).
    // seq 0 -> pages [4, 1], seq 1 -> pages [5, 0].
    constexpr int max_pages_per_seq = 2;
    const std::vector<int32_t> page_table{4, 1, 5, 0};
    auto d_pt = upload(page_table, stream);

    // Append 20 tokens for seq 0 and 18 tokens for seq 1 (interleaved).
    std::vector<int32_t> positions;
    std::vector<int32_t> seq_ids;
    for (int p = 0; p < 20; ++p) {
        positions.push_back(p);
        seq_ids.push_back(0);
    }
    for (int p = 0; p < 18; ++p) {
        positions.push_back(p);
        seq_ids.push_back(1);
    }
    const int64_t T = int64_t(positions.size());
    const auto k_in = random_range(size_t(T * grp.n_kv_heads * grp.head_dim), 301, -1.0f, 1.0f);
    const auto v_in = random_range(size_t(T * grp.n_kv_heads * grp.head_dim), 302, -1.0f, 1.0f);
    const auto idx_k = random_range(size_t(T * grp.side_raw_dim), 303, -1.0f, 1.0f);
    const auto q_in = random_range(size_t(T * 4 * grp.head_dim), 304, -1.0f, 1.0f);
    const auto idx_q = random_range(size_t(T * 2 * grp.side_raw_dim), 305, -1.0f, 1.0f);

    auto d_pos = upload(positions, stream);
    auto d_seq = upload(seq_ids, stream);
    auto d_k = upload(k_in, stream);
    auto d_v = upload(v_in, stream);
    auto d_ik = upload(idx_k, stream);
    auto d_q = upload(q_in, stream);
    auto d_iq = upload(idx_q, stream);

    constexpr int64_t top_k = 8; // 2 blocks + up to 3 tail = 11 tokens (< 20, exercises sparse selection)
    constexpr int64_t n_sel_max = top_k + 4 - 1;
    auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(T * n_sel_max) * sizeof(int32_t)));
    auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * 4 * grp.head_dim) * sizeof(float)));

    const size_t idx_ws_bytes = kernels::qsa_indexer_workspace_bytes(T, 32, geom.block_tokens, top_k);
    const size_t att_ws_bytes = kernels::qsa_attend_workspace_bytes(T, 4, grp.n_kv_heads, grp.head_dim, n_sel_max);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>({idx_ws_bytes, att_ws_bytes, 256})));

    kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik.data()),
                           as<int32_t>(d_pos.data()), as<int32_t>(d_seq.data()), as<int32_t>(d_pt.data()),
                           max_pages_per_seq, pool.k_base(1), pool.k_page_stride_bytes(), pool.v_base(1),
                           pool.v_page_stride_bytes(), pool.side_raw_base(1), pool.side_raw_page_stride(), T,
                           geom.page_tokens, grp.n_kv_heads, grp.head_dim, grp.side_raw_dim, stream.get());
    kernels::qsa_pool_keys(pool.side_raw_base(1), pool.side_raw_page_stride(), nullptr, 1e-6f, 16, 1e7f,
                           as<int32_t>(d_pos.data()), as<int32_t>(d_seq.data()), as<int32_t>(d_pt.data()),
                           max_pages_per_seq, pool.side_pool_base(1), pool.side_pool_page_stride(), T, geom.page_tokens,
                           grp.side_raw_dim, geom.block_tokens, nullptr, 0, nullptr, stream.get());
    kernels::qsa_indexer_select(as<float>(d_iq.data()), pool.side_pool_base(1), pool.side_pool_page_stride(),
                                as<int32_t>(d_pos.data()), as<int32_t>(d_seq.data()), as<int32_t>(d_pt.data()),
                                max_pages_per_seq, as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), T, 32,
                                geom.page_tokens, 2, grp.side_raw_dim, geom.block_tokens, top_k,
                                {d_ws.data(), idx_ws_bytes}, stream.get());
    kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, pool.k_base(1), pool.k_page_stride_bytes(), pool.v_base(1),
                               pool.v_page_stride_bytes(), as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()),
                               as<int32_t>(d_seq.data()), as<int32_t>(d_pt.data()), max_pages_per_seq,
                               as<float>(d_out.data()), T, n_sel_max, geom.page_tokens, 4, grp.n_kv_heads,
                               grp.head_dim, 0.0f, {d_ws.data(), att_ws_bytes}, stream.get());

    const auto out = download_ptr(as<float>(d_out.data()), size_t(T * 4 * grp.head_dim), stream);
    CHECK(std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); }));

    std::vector<int32_t> sel_cnt(static_cast<size_t>(T));
    gpu::copy_async(sel_cnt.data(), d_sel_cnt.data(), sel_cnt.size() * sizeof(int32_t), stream);
    stream.sync();
    // Token at pos=19 (seq 0) has 5 complete blocks (> 2) and 0 tail -> 8 selected tokens.
    CHECK(sel_cnt[19] == 8);
    // Token at pos=17 (seq 1) has 4 complete blocks (> 2) and 2 tail -> 10 selected tokens.
    CHECK(sel_cnt[20 + 17] == 10);
    // Token at pos=0 (seq 0) has 1 selected token.
    CHECK(sel_cnt[0] == 1);
}

TEST_CASE("StateSlots::commit(L) with ple_conv_silu verify (W=4, L={0,2,4}) matches step-by-step") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int n_seqs = 3;
    constexpr int W = 4;
    constexpr int64_t C = 256;
    constexpr int64_t K = 4;
    constexpr int64_t D = 3;
    constexpr int64_t H = (K - 1) * D;

    const StateLayout layout = make_layout(0, 0, 0, 1, H * C);

    StateSlots slots = must(StateSlots::create(0, layout, n_seqs + 1));
    StateSlots ref_slots = must(StateSlots::create(0, layout, n_seqs));
    VerifyScratch scratch = must(VerifyScratch::create(0, layout, n_seqs, W));

    const std::vector<int32_t> slot_ids{2, 0, 3};
    const std::vector<int32_t> ref_slot_ids{0, 1, 2};
    const std::vector<int32_t> accepted_L{0, 2, 4};

    // Random initial committed PLE conv histories.
    std::vector<std::vector<float>> init_hist(static_cast<size_t>(n_seqs));
    for (int s = 0; s < n_seqs; ++s) {
        init_hist[size_t(s)] = random_floats(size_t(H * C), uint64_t(800 + s));
        gpu::copy_async(slots.region_base(kRegPle, 0) + int64_t(slot_ids[size_t(s)]) * slots.region_slot_stride(kRegPle),
                        init_hist[size_t(s)].data(), init_hist[size_t(s)].size() * sizeof(float), stream);
        gpu::copy_async(ref_slots.region_base(kRegPle, 0) +
                            int64_t(ref_slot_ids[size_t(s)]) * ref_slots.region_slot_stride(kRegPle),
                        init_hist[size_t(s)].data(), init_hist[size_t(s)].size() * sizeof(float), stream);
    }

    const auto x = random_floats(size_t(n_seqs * W * C), 810);
    // Simple F16 weights (exact binary16 values: 0x3C00 = 1.0, 0x3800 = 0.5, 0xB800 = -0.5, 0x3400 = 0.25).
    std::vector<uint16_t> w_fp16(size_t(C * K));
    const uint16_t vals[4] = {0x3C00U, 0x3800U, 0xB800U, 0x3400U};
    for (size_t i = 0; i < w_fp16.size(); ++i)
        w_fp16[i] = vals[i % 4];

    auto d_x = upload(x, stream);
    auto d_w = upload(w_fp16, stream);
    auto d_slots = upload(slot_ids, stream);
    auto d_L = upload(accepted_L, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)));

    // Verify pass: must NOT mutate committed slots.
    kernels::ple_conv_silu(as<float>(d_x.data()), as<uint16_t>(d_w.data()), QuantType::F16, slots.region_base(kRegPle, 0),
                           slots.region_slot_stride(kRegPle), as<int32_t>(d_slots.data()), as<float>(d_out.data()), nullptr,
                           nullptr, scratch.region_base(kRegPle, 0), scratch.entry_stride(), scratch.max_width(), -1, nullptr,
                           0, n_seqs, W, C, K, D, stream.get());

    for (int s = 0; s < n_seqs; ++s) {
        const auto cur =
            download_ptr(slots.region_base(kRegPle, 0) + int64_t(slot_ids[size_t(s)]) * slots.region_slot_stride(kRegPle),
                         size_t(H * C), stream);
        CHECK(cur == init_hist[size_t(s)]);
    }

    // Commit via StateSlots::commit(L).
    slots.commit(as<int32_t>(d_slots.data()), as<int32_t>(d_L.data()), n_seqs, W, scratch, stream);

    // Reference: advance each seq s by L[s] tokens one token at a time.
    auto d_ref_out = must(gpu::DeviceBuffer::create(0, size_t(C) * sizeof(float)));
    for (int s = 0; s < n_seqs; ++s) {
        const std::vector<int32_t> one_slot{ref_slot_ids[size_t(s)]};
        auto d_one_slot = upload(one_slot, stream);
        for (int t = 0; t < accepted_L[size_t(s)]; ++t) {
            const float* xt = as<float>(d_x.data()) + (int64_t(s) * W + t) * C;
            kernels::ple_conv_silu(xt, as<uint16_t>(d_w.data()), QuantType::F16, ref_slots.region_base(kRegPle, 0),
                                   ref_slots.region_slot_stride(kRegPle), as<int32_t>(d_one_slot.data()),
                                   as<float>(d_ref_out.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, 1, 1,
                                   C, K, D, stream.get());
        }
        const auto got =
            download_ptr(slots.region_base(kRegPle, 0) + int64_t(slot_ids[size_t(s)]) * slots.region_slot_stride(kRegPle),
                         size_t(H * C), stream);
        const auto exp = download_ptr(ref_slots.region_base(kRegPle, 0) +
                                          int64_t(ref_slot_ids[size_t(s)]) * ref_slots.region_slot_stride(kRegPle),
                                      size_t(H * C), stream);
        CHECK(max_abs_diff(got, exp) == 0.0);
    }
}

TEST_CASE("elastic KvPool and StateSlots grow, shrink, preserve data, and guard in-use pages/slots") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    const size_t total_chunks = chunks.total_chunks();

    SUBCASE("KvPool") {
        // Large enough that 64 pages span multiple 2 MiB chunks (~4.1 MiB for 64 pages).
        const KvGeometry geom = geom1(2, 64, 2, 128, KvType::F16, 64, 64, 4);
        KvPool kv = must(KvPool::create(chunks, geom, /*max_pages=*/128, /*initial_pages=*/4));
        CHECK(kv.n_pages() == 4);
        CHECK(kv.max_pages() == 128);
        CHECK(kv.used_pages() == 0);
        const void* k0 = kv.k_base(0);
        const void* v1 = kv.v_base(1);
        const int64_t stride = kv.k_page_stride_bytes();

        // Allocate page 0, write a pattern to it.
        const int p0 = kv.allocate();
        REQUIRE(p0 == 0);
        CHECK(kv.used_pages() == 1);
        std::vector<uint16_t> pat(256);
        for (size_t i = 0; i < pat.size(); ++i)
            pat[i] = uint16_t(0x1000 + i);
        gpu::copy_async(static_cast<std::byte*>(kv.k_base(0)) + int64_t(p0) * stride, pat.data(),
                        pat.size() * sizeof(uint16_t), stream);
        stream.sync();

        // Grow to 64 pages: base pointers and strides stay fixed, more chunks mapped, live data preserved.
        const size_t mapped_before = kv.mapped_bytes();
        must(kv.resize(64));
        CHECK(kv.n_pages() == 64);
        CHECK(kv.k_base(0) == k0);
        CHECK(kv.v_base(1) == v1);
        CHECK(kv.k_page_stride_bytes() == stride);
        CHECK(kv.mapped_bytes() > mapped_before);

        // Allocate up to a high page (> 4) so shrinking across it must fail without mutating.
        std::vector<int> extra;
        for (int i = 0; i < 10; ++i)
            extra.push_back(kv.allocate());
        CHECK(kv.used_pages() == 11);
        CHECK(!kv.resize(4).ok());
        CHECK(kv.n_pages() == 64);

        // Release the extra pages, shrink back to 4: chunks return to ChunkPool, page 0 data intact.
        for (int p : extra)
            kv.release(p);
        CHECK(kv.used_pages() == 1);
        must(kv.resize(4));
        CHECK(kv.n_pages() == 4);
        CHECK(kv.mapped_bytes() == mapped_before);
        CHECK(kv.k_base(0) == k0);

        std::vector<uint16_t> got(pat.size());
        gpu::copy_async(got.data(), static_cast<const std::byte*>(kv.k_base(0)) + int64_t(p0) * stride,
                        got.size() * sizeof(uint16_t), stream);
        stream.sync();
        CHECK(got == pat);

        kv.release(p0);
        must(kv.resize(0));
        CHECK(kv.mapped_bytes() == 0);
        CHECK(chunks.free_chunks() == total_chunks);
    }

    SUBCASE("StateSlots") {
        // ~4 MiB per slot so each slot spans multiple 2 MiB chunks.
        const StateLayout layout = make_layout(4, 16 * 128 * 128, 3 * 256, 1, 9 * 256);
        StateSlots st = must(StateSlots::create(chunks, layout, /*max_slots=*/4, /*initial_slots=*/1));
        CHECK(st.n_slots() == 1);
        CHECK(st.max_slots() == 4);
        CHECK(st.used_slots() == 0);
        const float* base0 = st.region_base(kRegState, 0);
        const int64_t stride = st.region_slot_stride(kRegState);

        const int s0 = st.allocate();
        REQUIRE(s0 == 0);
        CHECK(st.used_slots() == 1);
        const auto pat = random_floats(256, 42);
        gpu::copy_async(st.region_base(kRegState, 0), pat.data(), pat.size() * sizeof(float), stream);
        stream.sync();

        const size_t mapped_1 = st.mapped_bytes();
        must(st.resize(3));
        CHECK(st.n_slots() == 3);
        CHECK(st.region_base(kRegState, 0) == base0);
        CHECK(st.region_slot_stride(kRegState) == stride);
        CHECK(st.mapped_bytes() > mapped_1);

        const int s1 = st.allocate();
        const int s2 = st.allocate();
        CHECK(s1 == 1);
        CHECK(s2 == 2);
        CHECK(st.used_slots() == 3);
        CHECK(!st.resize(1).ok());
        CHECK(st.n_slots() == 3);

        st.release(s1);
        st.release(s2);
        must(st.resize(1));
        CHECK(st.n_slots() == 1);
        CHECK(st.mapped_bytes() == mapped_1);
        CHECK(download_ptr(st.region_base(kRegState, 0), pat.size(), stream) == pat);

        st.release(s0);
        must(st.resize(0));
        CHECK(st.mapped_bytes() == 0);
        CHECK(chunks.free_chunks() == total_chunks);
    }
}

TEST_CASE("KvPool and StateSlots allocate the lowest free id, so held ids pack low and an idle shrink stops above "
          "the highest one") {
    gpu::set_device(0);
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    const KvGeometry geom = geom1(1, 64, 1, 64, KvType::F16, 16, 16, 4);
    KvPool kv = must(KvPool::create(chunks, geom, /*max_pages=*/64, /*initial_pages=*/8));
    const StateLayout layout = make_layout(1, 4096, 64, 1, 64);
    StateSlots st = must(StateSlots::create(chunks, layout, /*max_slots=*/16, /*initial_slots=*/8));

    const auto check_pool = [](auto& pool, int n) {
        std::vector<int> ids;
        for (int i = 0; i < n; ++i)
            ids.push_back(pool.allocate());
        for (int i = 0; i < n; ++i)
            CHECK(ids[size_t(i)] == i);
        // Released in any order, ids come back lowest first.
        for (int id : {5, 1, 6, 3})
            pool.release(id);
        CHECK(pool.allocate() == 1);
        CHECK(pool.allocate() == 3);
        pool.release(0);
        CHECK(pool.allocate() == 0);
        CHECK(pool.allocate() == 5);
        CHECK(pool.allocate() == 6);
        // Hold only ids 0 and 2: the pool shrinks to 3, not below, and then grows back with ids 3.. reused in order.
        for (int id : {1, 3, 4, 5, 6, 7})
            pool.release(id);
        CHECK(!pool.resize(2).ok());
        must(pool.resize(3));
        CHECK(pool.allocate() == 1);
        CHECK(pool.allocate() == -1);
        must(pool.resize(6));
        CHECK(pool.allocate() == 3);
        CHECK(pool.allocate() == 4);
    };
    SUBCASE("KvPool") {
        check_pool(kv, 8);
    }
    SUBCASE("StateSlots") {
        check_pool(st, 8);
    }
}

TEST_CASE("the RAM tier: KV pages and state slots round-trip bit-exactly, within the block budget") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    const KvGeometry geom = geom1(2, 64, 1, 64, KvType::F16, 16, 16, 4);
    KvPool kv = must(KvPool::create(chunks, geom, /*max_pages=*/32, /*initial_pages=*/16));
    const StateLayout layout = make_layout(2, 16384, 192, 1, 64);
    StateSlots st = must(StateSlots::create(chunks, layout, /*max_slots=*/8, /*initial_slots=*/4));
    const size_t page = kv.page_stride_bytes();
    const size_t slot = st.bytes_per_slot();
    // A block holds one slot or a few whole pages; the budget holds 3 blocks.
    const size_t block = (slot + page - 1) / page * page;
    const int pages_per_block = int(block / page);
    HostTier tier(3 * block + block / 2, block);
    kv.attach_host(tier);
    st.attach_host(tier);
    CHECK(tier.pinned_bytes() == 0); // pinned on first use

    // Fill 8 VRAM pages and 2 slots with distinct bytes.
    const size_t n_pages = 8;
    std::vector<uint8_t> src(n_pages * page);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = uint8_t(i * 131 + i / 977);
    std::vector<int32_t> vram;
    for (size_t i = 0; i < n_pages; ++i)
        vram.push_back(kv.allocate());
    std::vector<int32_t> scattered = {7, 2, 3, 4, 0, 1, 5, 6}; // runs and jumps
    auto* kv_base = reinterpret_cast<uint8_t*>(kv.k_base(0));
    for (size_t i = 0; i < n_pages; ++i)
        gpu::copy_async(kv_base + size_t(scattered[i]) * page, src.data() + i * page, page, stream);
    std::vector<uint8_t> slot_src(2 * slot);
    for (size_t i = 0; i < slot_src.size(); ++i)
        slot_src[i] = uint8_t(i * 7 + 3);
    const int s0 = st.allocate();
    const int s1 = st.allocate();
    auto* st_base = reinterpret_cast<uint8_t*>(st.region_base(kRegState, 0));
    gpu::copy_async(st_base + size_t(s0) * slot, slot_src.data(), slot, stream);
    gpu::copy_async(st_base + size_t(s1) * slot, slot_src.data() + slot, slot, stream);

    // To RAM: pages take ceil(8 / per_block) blocks, the slot one more; the budget then refuses another block.
    std::vector<int32_t> host;
    for (size_t i = 0; i < n_pages; ++i) {
        const int h = kv.allocate_host();
        REQUIRE(h >= 0);
        host.push_back(h);
    }
    const int blocks_for_pages = (int(n_pages) + pages_per_block - 1) / pages_per_block;
    REQUIRE(blocks_for_pages == 2);
    const int hs = st.allocate_host();
    REQUIRE(hs >= 0);
    CHECK(kv.used_host_pages() == int(n_pages));
    CHECK(st.used_host_slots() == 1);
    CHECK(tier.used_bytes() == uint64_t(blocks_for_pages + 1) * block);
    CHECK(tier.pinned_bytes() == tier.used_bytes());
    CHECK(st.allocate_host() == -1);
    kv.copy_to_host(scattered, host, stream);
    st.copy_to_host(s0, hs, stream);

    // Clobber VRAM, then back into other ids.
    gpu::memset_async(kv_base, 0, 16 * page, stream);
    gpu::memset_async(st_base, 0, 4 * slot, stream);
    std::vector<int32_t> back = {15, 14, 13, 12, 3, 4, 5, 6};
    kv.copy_to_vram(host, back, stream);
    st.copy_to_vram(hs, s1, stream);
    std::vector<uint8_t> got(n_pages * page);
    for (size_t i = 0; i < n_pages; ++i)
        gpu::copy_async(got.data() + i * page, kv_base + size_t(back[i]) * page, page, stream);
    std::vector<uint8_t> got_slot(slot);
    gpu::copy_async(got_slot.data(), st_base + size_t(s1) * slot, slot, stream);
    stream.sync();
    CHECK(got == src);
    CHECK(std::equal(got_slot.begin(), got_slot.end(), slot_src.begin()));

    // Freed units give their blocks back (still pinned), and the other pool reuses them.
    const uint64_t pinned = tier.pinned_bytes();
    for (int32_t h : host)
        kv.release_host(h);
    st.release_host(hs);
    CHECK(tier.used_bytes() == 0);
    CHECK(kv.used_host_pages() == 0);
    std::vector<int> slots;
    for (int i = 0; i < 3; ++i) {
        const int h = st.allocate_host();
        REQUIRE(h >= 0);
        slots.push_back(h);
    }
    CHECK(st.allocate_host() == -1); // 3 blocks: the budget's whole
    CHECK(kv.allocate_host() == -1);
    CHECK(tier.pinned_bytes() == 3 * block);
    CHECK(tier.pinned_bytes() >= pinned);
    st.release_host(slots[1]);
    CHECK(kv.allocate_host() >= 0);
}

TEST_CASE("RowStore: async doorbell ring on completion, I/O error, and watchdog timeout") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t kCols = 128; // Q8_0: 136 B/row
    constexpr int64_t kRows = 64;
    const uint64_t rb = row_bytes(*quant_info(QuantType::Q8_0), kCols);
    std::vector<uint8_t> file_bytes(size_t(uint64_t(kRows) * rb));
    for (size_t i = 0; i < file_bytes.size(); ++i)
        file_bytes[i] = uint8_t((i * 17 + 3) & 0xFF);

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("automoe_row_store_gpu_" + std::to_string(::getpid()) + ".bin");
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        REQUIRE(f.good());
        f.write(reinterpret_cast<const char*>(file_bytes.data()), std::streamsize(file_bytes.size()));
    }
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } rm{path};

    TensorInfo info{};
    info.name = "per_layer_token_embd.weight";
    info.type = QuantType::Q8_0;
    info.n_dims = 2;
    info.ne = {kCols, kRows, 1, 1};
    info.bytes = file_bytes.size();
    info.file_offset = 0;

    gpu::Doorbell db = must(gpu::Doorbell::create());
    const std::vector<int64_t> rows{3, 1, 3, 15, 63, 1};
    const size_t out_bytes = rows.size() * size_t(rb);
    gpu::PinnedBuffer pinned = must(gpu::PinnedBuffer::create(out_bytes));
    gpu::DeviceBuffer dev = must(gpu::DeviceBuffer::create(0, out_bytes));

    // 1. Normal completion: GPU waits on doorbell 1, copies from pinned buffer, sees exact bytes.
    {
        RowStore store = must(RowStore::open(info, path.string(), 2));
        std::memset(pinned.host(), 0, out_bytes);
        must(store.start_async(rows, pinned.host(), &db, 1));
        db.gpu_wait(stream.get(), 1);
        gpu::copy_async(dev.data(), pinned.host(), out_bytes, stream);
        must(store.wait_async());
        stream.sync();
        CHECK(db.load() == 1);

        std::vector<uint8_t> got(out_bytes);
        gpu::copy_async(got.data(), dev.data(), out_bytes, stream);
        stream.sync();
        for (size_t i = 0; i < rows.size(); ++i) {
            const uint8_t* exp = file_bytes.data() + size_t(rows[i]) * size_t(rb);
            CHECK(std::memcmp(got.data() + i * size_t(rb), exp, size_t(rb)) == 0);
        }
    }

    // 2. Watchdog timeout: rings doorbell 2 so waiting GPU stream unblocks cleanly before failing.
    {
        RowStore store = must(RowStore::open(info, path.string(), 1));
        store.set_io_delay_for_test(std::chrono::milliseconds(150));
        must(store.start_async(rows, pinned.host(), &db, 2));
        db.gpu_wait(stream.get(), 2);
        const Status st = store.wait_async(std::chrono::milliseconds(20));
        CHECK(!st.ok());
        CHECK(db.load() == 2);
        stream.sync(); // unblocked by watchdog ring
    }

    // 3. I/O error (truncated file): still rings doorbell 3 so waiting GPU stream unblocks cleanly.
    {
        RowStore store = must(RowStore::open(info, path.string(), 2));
        REQUIRE(::truncate(path.c_str(), 0) == 0);
        must(store.start_async(rows, pinned.host(), &db, 3));
        db.gpu_wait(stream.get(), 3);
        const Status st = store.wait_async();
        CHECK(!st.ok());
        CHECK(db.load() == 3);
        stream.sync(); // unblocked by error ring
    }
}

TEST_CASE("KvPool without side rows allocates only K and V slabs") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // Invalid kv_type, head_dim not multiple of 32 for Q8_0, or mismatched block_tokens/side rows fail.
    CHECK(!KvPool::create(0, geom1(2, 64, 2, 128, static_cast<KvType>(99), 0, 0, 0), 4).ok());
    CHECK(!KvPool::create(0, geom1(2, 64, 2, 48, KvType::Q8_0, 0, 0, 0), 4).ok());
    CHECK(!KvPool::create(0, geom1(2, 64, 2, 128, KvType::F16, 0, 0, 4), 4).ok());
    CHECK(!KvPool::create(0, geom1(2, 64, 2, 128, KvType::F16, 64, 64, 0), 4).ok());

    const KvGeometry geom = geom1(2, 64, 2, 128);
    CHECK(!geom.has_side_rows());
    CHECK(!KvPool::tier_capable(geom));

    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(16) << 20));
    CHECK(!KvPool::create_tiered(chunks, geom, 4, 2, 4).ok());
    CHECK(KvPool::tier_vram_bytes_for(geom, 4, 4) == 0);

    KvPool kv = must(KvPool::create(0, geom, 4));
    const size_t expected_kv_page_bytes = 2 * size_t(64) * 2 * 128 * sizeof(uint16_t);
    CHECK(kv.page_stride_bytes() == 2 * expected_kv_page_bytes);
    CHECK(KvPool::kv_page_stride_bytes(geom) == kv.page_stride_bytes());
    CHECK(KvPool::side_page_stride_bytes(geom) == 0);
    CHECK(kv.side_raw_base(0) == nullptr);
    CHECK(kv.side_pool_base(0) == nullptr);
    CHECK(kv.side_raw_page_stride() == 0);
    CHECK(kv.side_pool_page_stride() == 0);

    const int p0 = kv.allocate();
    REQUIRE(p0 == 0);
    std::vector<uint16_t> k_pat(256), v_pat(256);
    for (size_t i = 0; i < k_pat.size(); ++i) {
        k_pat[i] = uint16_t(0x2000 + i);
        v_pat[i] = uint16_t(0x3000 + i);
    }
    gpu::copy_async(static_cast<std::byte*>(kv.k_base(1)) + int64_t(p0) * kv.k_page_stride_bytes(), k_pat.data(),
                    k_pat.size() * sizeof(uint16_t), stream);
    gpu::copy_async(static_cast<std::byte*>(kv.v_base(1)) + int64_t(p0) * kv.v_page_stride_bytes(), v_pat.data(),
                    v_pat.size() * sizeof(uint16_t), stream);
    std::vector<uint16_t> k_got(k_pat.size()), v_got(v_pat.size());
    gpu::copy_async(k_got.data(), static_cast<const std::byte*>(kv.k_base(1)) + int64_t(p0) * kv.k_page_stride_bytes(),
                    k_got.size() * sizeof(uint16_t), stream);
    gpu::copy_async(v_got.data(), static_cast<const std::byte*>(kv.v_base(1)) + int64_t(p0) * kv.v_page_stride_bytes(),
                    v_got.size() * sizeof(uint16_t), stream);
    stream.sync();
    CHECK(k_got == k_pat);
    CHECK(v_got == v_pat);
}

TEST_CASE("KvPool with one group keeps the page-major layout: [K | V | side raw | side pooled] per layer") {
    gpu::set_device(0);
    const KvGeometry geom = geom1(3, 64, 2, 128, KvType::F16, 64, 64, 4);
    KvPool kv = must(KvPool::create(0, geom, 2));
    const auto* base = static_cast<const std::byte*>(kv.k_base(0));
    const int64_t k_bytes = 64 * 2 * 128 * 2;   // 256-aligned already
    const int64_t raw_bytes = 64 * 64 * 2;
    const int64_t pool_bytes = (64 / 4) * 64 * 2;
    const int64_t layer = 2 * k_bytes + raw_bytes + pool_bytes;
    CHECK(kv.page_stride_bytes() == size_t(3 * layer));
    for (int l = 0; l < 3; ++l) {
        CAPTURE(l);
        CHECK(static_cast<const std::byte*>(kv.k_base(l)) - base == l * layer);
        CHECK(static_cast<const std::byte*>(kv.v_base(l)) - base == l * layer + k_bytes);
        CHECK(reinterpret_cast<const std::byte*>(kv.side_raw_base(l)) - base == l * layer + 2 * k_bytes);
        CHECK(reinterpret_cast<const std::byte*>(kv.side_pool_base(l)) - base == l * layer + 2 * k_bytes + raw_bytes);
    }
    CHECK(KvPool::kv_page_stride_bytes(geom) == size_t(3 * 2 * k_bytes));
    CHECK(KvPool::side_page_stride_bytes(geom) == size_t(3 * (raw_bytes + pool_bytes)));
    CHECK(KvPool::tier_capable(geom));
}

TEST_CASE("KvPool with two groups of different shapes: bases, strides, resize, and host copy") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));
    // Three layers of 8 x 32 then one of 2 x 512, sharing one page id space.
    const KvGeometry geom{.groups = {{.n_layers = 3, .n_kv_heads = 8, .head_dim = 32},
                                     {.n_layers = 1, .n_kv_heads = 2, .head_dim = 512}},
                          .page_tokens = 64};
    CHECK(geom.n_layers() == 4);
    CHECK(!geom.has_side_rows());
    CHECK(!KvPool::tier_capable(geom));
    const int64_t k0 = 64 * 8 * 32 * 2;
    const int64_t k1 = 64 * 2 * 512 * 2;
    const int64_t page = 3 * 2 * k0 + 2 * k1;
    CHECK(KvPool::page_stride_bytes(geom) == size_t(page));
    CHECK(KvPool::kv_page_stride_bytes(geom) == size_t(page));
    CHECK(KvPool::side_page_stride_bytes(geom) == 0);

    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    KvPool kv = must(KvPool::create(chunks, geom, /*max_pages=*/32, /*initial_pages=*/2));
    CHECK(kv.geometry() == geom);
    CHECK(kv.page_stride_bytes() == size_t(page));
    CHECK(kv.k_page_stride_bytes() == page);
    CHECK(kv.v_page_stride_bytes() == page);
    const auto* base = static_cast<const std::byte*>(kv.k_base(0));
    const int64_t k_off[4] = {0, 2 * k0, 4 * k0, 6 * k0};
    const int64_t v_off[4] = {k0, 3 * k0, 5 * k0, 6 * k0 + k1};
    for (int l = 0; l < 4; ++l) {
        CAPTURE(l);
        CHECK(static_cast<const std::byte*>(kv.k_base(l)) - base == k_off[l]);
        CHECK(static_cast<const std::byte*>(kv.v_base(l)) - base == v_off[l]);
        CHECK((reinterpret_cast<uintptr_t>(kv.k_base(l)) & 255u) == 0);
        CHECK(kv.side_raw_base(l) == nullptr);
    }

    // Resize keeps the bases and the data of a live page in the last group.
    const int p0 = kv.allocate();
    const int p1 = kv.allocate();
    REQUIRE(p1 == 1);
    std::vector<uint8_t> pat(static_cast<size_t>(k1));
    for (size_t i = 0; i < pat.size(); ++i)
        pat[i] = uint8_t(i * 29 + 5);
    auto* v3 = static_cast<std::byte*>(kv.v_base(3));
    gpu::copy_async(v3 + int64_t(p1) * page, pat.data(), pat.size(), stream);
    must(kv.resize(16));
    CHECK(kv.v_base(3) == v3);
    CHECK(kv.k_base(0) == base);
    std::vector<uint8_t> got(pat.size());
    gpu::copy_async(got.data(), v3 + int64_t(p1) * page, got.size(), stream);
    stream.sync();
    CHECK(got == pat);
    must(kv.resize(2));

    // Whole pages round-trip through the RAM tier, every layer of every group included.
    HostTier tier(size_t(8) * size_t(page), size_t(page));
    kv.attach_host(tier);
    std::vector<uint8_t> src(size_t(2 * page));
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = uint8_t(i * 131 + i / 977);
    auto* kv_base = static_cast<std::byte*>(kv.k_base(0));
    gpu::copy_async(kv_base, src.data(), src.size(), stream);
    const std::vector<int32_t> pages = {p0, p1};
    const std::vector<int32_t> host = {kv.allocate_host(), kv.allocate_host()};
    REQUIRE(host[0] >= 0);
    REQUIRE(host[1] >= 0);
    kv.copy_to_host(pages, host, stream);
    gpu::memset_async(kv_base, 0, src.size(), stream);
    const std::vector<int32_t> swapped = {p1, p0};
    kv.copy_to_vram(host, swapped, stream);
    std::vector<uint8_t> back(src.size());
    gpu::copy_async(back.data(), kv_base, back.size(), stream);
    stream.sync();
    CHECK(std::equal(back.begin(), back.begin() + page, src.begin() + page));
    CHECK(std::equal(back.begin() + page, back.end(), src.begin()));
    kv.release_host(host[0]);
    kv.release_host(host[1]);
}

TEST_CASE("KvPool groups: side rows on some groups only, and validation") {
    gpu::set_device(0);
    // Side rows on the first group only: the second group's side bases are null, the stride is shared.
    const KvGeometry geom{
        .groups = {{.n_layers = 1, .n_kv_heads = 2, .head_dim = 64, .side_raw_dim = 32, .side_pool_dim = 32},
                   {.n_layers = 2, .n_kv_heads = 1, .head_dim = 128}},
        .page_tokens = 64,
        .block_tokens = 4};
    CHECK(geom.has_side_rows());
    CHECK(!KvPool::tier_capable(geom)); // the tier is keyed by one group's blocks
    KvPool kv = must(KvPool::create(0, geom, 2));
    const int64_t k0 = 64 * 2 * 64 * 2;
    const int64_t side0 = 64 * 32 * 2 + 16 * 32 * 2;
    const int64_t k1 = 64 * 1 * 128 * 2;
    CHECK(kv.page_stride_bytes() == size_t(2 * k0 + side0 + 2 * 2 * k1));
    CHECK(kv.side_raw_base(0) != nullptr);
    CHECK(kv.side_raw_base(1) == nullptr);
    CHECK(kv.side_pool_base(2) == nullptr);
    CHECK(kv.side_raw_page_stride() * 2 == kv.k_page_stride_bytes());
    const auto* base = static_cast<const std::byte*>(kv.k_base(0));
    CHECK(static_cast<const std::byte*>(kv.k_base(1)) - base == 2 * k0 + side0);
    CHECK(static_cast<const std::byte*>(kv.k_base(2)) - base == 2 * k0 + side0 + 2 * k1);
    CHECK(static_cast<const std::byte*>(kv.v_base(2)) - base == 2 * k0 + side0 + 3 * k1);

    KvGeometry bad = geom;
    bad.groups[1].n_layers = 0;
    CHECK(!KvPool::create(0, bad, 2).ok());
    bad = geom;
    bad.block_tokens = 0;
    CHECK(!KvPool::create(0, bad, 2).ok());
    bad = geom;
    bad.kv_type = KvType::Q8_0;
    bad.groups[1].head_dim = 48;
    CHECK(!KvPool::create(0, bad, 2).ok());
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(16) << 20));
    CHECK(!KvPool::create_tiered(chunks, geom, 4, 2, 4).ok());
    CHECK(KvPool::tier_vram_bytes_for(geom, 4, 4) == 0);
}

TEST_CASE("KvPool asymmetric side rows: validation, layer offsets, and tier capability") {
    gpu::set_device(0);
    const KvGeometry geom{
        .groups = {{.n_layers = 2, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 256, .side_pool_dim = 128}},
        .page_tokens = 64,
        .block_tokens = 4,
    };
    CHECK(geom.has_side_rows());
    CHECK(geom.has_pooled_side_rows());
    const int64_t k_bytes = 64 * 1 * 256 * 2;
    const int64_t raw_bytes = 64 * 256 * 2;
    const int64_t pool_bytes = (64 / 4) * 128 * 2;
    const int64_t side_bytes = raw_bytes + pool_bytes;
    const int64_t layer_bytes = 2 * k_bytes + side_bytes;
    CHECK(KvPool::kv_page_stride_bytes(geom) == size_t(2 * 2 * k_bytes));
    CHECK(KvPool::side_page_stride_bytes(geom) == size_t(2 * side_bytes));
    CHECK(KvPool::page_stride_bytes(geom) == size_t(2 * layer_bytes));
    CHECK(KvPool::tier_capable(geom));

    // Invalid dims and block geometry are rejected.
    KvGeometry bad = geom;
    bad.groups[0].side_raw_dim = -1;
    CHECK(!KvPool::create(0, bad, 2).ok());
    bad = geom;
    bad.groups[0].side_pool_dim = -1;
    CHECK(!KvPool::create(0, bad, 2).ok());
    bad = geom;
    bad.groups[0].side_raw_dim = 0; // pooled width requires raw rows
    CHECK(!KvPool::create(0, bad, 2).ok());
    bad = geom;
    bad.block_tokens = 0; // pooled rows require block_tokens
    CHECK(!KvPool::create(0, bad, 2).ok());
    bad = geom;
    bad.page_tokens = 65; // not a multiple of block_tokens
    CHECK(!KvPool::create(0, bad, 2).ok());

    // Raw-only side rows stay valid without blocks and are tier-capable only with block_tokens > 0.
    KvGeometry raw_only = geom;
    raw_only.groups[0].side_pool_dim = 0;
    raw_only.block_tokens = 0;
    CHECK(raw_only.has_side_rows());
    CHECK(!raw_only.has_pooled_side_rows());
    CHECK(!KvPool::tier_capable(raw_only));
    CHECK(KvPool::page_stride_bytes(raw_only) == size_t(2 * (2 * k_bytes + raw_bytes)));

    // Mixed groups: pooled rows on group B only, while group A stays raw-only with the same raw width.
    const KvGeometry mixed{
        .groups = {{.n_layers = 1, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 256, .side_pool_dim = 0},
                   {.n_layers = 1, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 256, .side_pool_dim = 128}},
        .page_tokens = 64,
        .block_tokens = 4,
    };
    CHECK(mixed.has_side_rows());
    CHECK(mixed.has_pooled_side_rows());
    CHECK(!KvPool::tier_capable(mixed));
    const int64_t raw_only_layer_bytes = 2 * k_bytes + raw_bytes;
    CHECK(KvPool::page_stride_bytes(mixed) == size_t(raw_only_layer_bytes + layer_bytes));
    CHECK(KvPool::side_page_stride_bytes(mixed) == size_t(raw_bytes + side_bytes));
    KvPool kv_mixed = must(KvPool::create(0, mixed, 1));
    const auto* mixed_base = static_cast<const std::byte*>(kv_mixed.k_base(0));
    CHECK(kv_mixed.side_raw_base(0) != nullptr);
    CHECK(kv_mixed.side_pool_base(0) == nullptr);
    CHECK(reinterpret_cast<const std::byte*>(kv_mixed.side_raw_base(0)) - mixed_base == 2 * k_bytes);
    CHECK(static_cast<const std::byte*>(kv_mixed.k_base(1)) - mixed_base == raw_only_layer_bytes);
    CHECK(reinterpret_cast<const std::byte*>(kv_mixed.side_raw_base(1)) - mixed_base ==
          raw_only_layer_bytes + 2 * k_bytes);
    CHECK(kv_mixed.side_pool_base(1) != nullptr);
    CHECK(reinterpret_cast<const std::byte*>(kv_mixed.side_pool_base(1)) - mixed_base ==
          raw_only_layer_bytes + 2 * k_bytes + raw_bytes);

    KvPool kv = must(KvPool::create(0, geom, 2));
    CHECK(kv.page_stride_bytes() == size_t(2 * layer_bytes));
    const auto* base = static_cast<const std::byte*>(kv.k_base(0));
    for (int l = 0; l < 2; ++l) {
        CAPTURE(l);
        CHECK(static_cast<const std::byte*>(kv.k_base(l)) - base == l * layer_bytes);
        CHECK(static_cast<const std::byte*>(kv.v_base(l)) - base == l * layer_bytes + k_bytes);
        CHECK(reinterpret_cast<const std::byte*>(kv.side_raw_base(l)) - base == l * layer_bytes + 2 * k_bytes);
        CHECK(reinterpret_cast<const std::byte*>(kv.side_pool_base(l)) - base ==
              l * layer_bytes + 2 * k_bytes + raw_bytes);
    }
    CHECK(kv.side_raw_page_stride() == int64_t(kv.page_stride_bytes() / sizeof(uint16_t)));
    CHECK(kv.side_pool_page_stride() == kv.side_raw_page_stride());
}

TEST_CASE("KvPool asymmetric side rows: tiered layout keeps raw and pooled widths separate") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const KvGeometry geom{
        .groups = {{.n_layers = 2, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 256, .side_pool_dim = 128}},
        .page_tokens = 64,
        .block_tokens = 4,
    };
    const int64_t k_bytes = 64 * 1 * 256 * 2;
    const int64_t raw_bytes = 64 * 256 * 2;
    const int64_t pool_bytes = (64 / 4) * 128 * 2;
    const int64_t side_bytes = raw_bytes + pool_bytes;
    const int64_t kv_layer_bytes = 2 * k_bytes;
    const int64_t kv_page_bytes = 2 * kv_layer_bytes;
    REQUIRE(KvPool::tier_capable(geom));
    CHECK(KvPool::tier_vram_bytes_for(geom, 4, 4) > 0);
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(64) << 20));
    KvPool tiered = must(KvPool::create_tiered(chunks, geom, /*max_pages=*/4, /*initial_pages=*/2,
                                               /*cache_blocks_per_layer=*/4));
    CHECK(tiered.is_tiered());
    CHECK(tiered.page_stride_bytes() == size_t(2 * side_bytes)); // VRAM holds side rows only
    CHECK(tiered.k_page_stride_bytes() == kv_page_bytes);
    CHECK(tiered.k_base(0) == nullptr);
    CHECK(tiered.v_base(0) == nullptr);
    const auto* side_base = reinterpret_cast<const std::byte*>(tiered.side_raw_base(0));
    CHECK(reinterpret_cast<const std::byte*>(tiered.side_raw_base(1)) - side_base == side_bytes);
    CHECK(reinterpret_cast<const std::byte*>(tiered.side_pool_base(0)) - side_base == raw_bytes);
    CHECK(reinterpret_cast<const std::byte*>(tiered.side_pool_base(1)) - side_base == side_bytes + raw_bytes);
    CHECK(tiered.side_raw_page_stride() == int64_t(tiered.page_stride_bytes() / sizeof(uint16_t)));
    CHECK(tiered.side_pool_page_stride() == tiered.side_raw_page_stride());
    CHECK(tiered.tier_host_max_bytes() >= size_t(4) * size_t(kv_page_bytes));
    for (int l = 0; l < 2; ++l) {
        CAPTURE(l);
        const kernels::KvHostSlabs slabs = tiered.tier_host_slabs(l);
        CHECK(slabs.page_stride_bytes == kv_page_bytes);
        CHECK(slabs.k_off_bytes == l * kv_layer_bytes);
        CHECK(slabs.v_off_bytes == l * kv_layer_bytes + k_bytes);
    }

    // Stage layer 0 and layer 1 from pinned host K/V; each layer uses its KV layer offset.
    const int page = tiered.allocate();
    REQUIRE(page == 0);
    std::vector<uint8_t> host_page(static_cast<size_t>(kv_page_bytes));
    for (size_t i = 0; i < host_page.size(); ++i)
        host_page[i] = uint8_t((i * 37 + 11) & 0xFFu);
    std::memcpy(tiered.tier_host_page_ptr(page), host_page.data(), host_page.size());
    CHECK(tiered.prefill_stage_chunks_for(1, 1) >= 1);
    must(tiered.resize_prefill_stage(1, 1));
    for (int l = 0; l < 2; ++l) {
        CAPTURE(l);
        tiered.tier_stage_layer(l, 1, stream.get());
        std::vector<uint8_t> staged(static_cast<size_t>(tiered.tier_stage_page_stride_bytes()));
        gpu::copy_async(staged.data(), tiered.tier_stage_k(), staged.size(), stream);
        stream.sync();
        CHECK(staged == std::vector<uint8_t>(host_page.begin() + l * kv_layer_bytes,
                                             host_page.begin() + (l + 1) * kv_layer_bytes));
    }
    CHECK(tiered.tier_stage_page_stride_bytes() == kv_layer_bytes);
    tiered.release(page);
}

TEST_CASE("StateSlots and VerifyScratch support empty StateLayout as a 0-byte no-op") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const StateLayout empty_layout{};
    CHECK(empty_layout.empty());

    StateSlots slots = must(StateSlots::create(0, empty_layout, 4));
    VerifyScratch scratch = must(VerifyScratch::create(0, empty_layout, 2, 4));
    CHECK(slots.bytes_per_slot() == 0);
    CHECK(slots.mapped_bytes() == 0);
    CHECK(scratch.entry_stride() == 0);
    CHECK(scratch.raw_base() == nullptr);

    const int s0 = slots.allocate();
    const int s1 = slots.allocate();
    CHECK(s0 == 0);
    CHECK(s1 == 1);
    slots.reset(s0, stream);
    slots.copy(s1, s0, stream);
    slots.commit(nullptr, nullptr, 2, 4, scratch, stream);
    slots.release(s1);
    slots.release(s0);
    must(slots.resize(2));
    CHECK(slots.n_slots() == 2);
    CHECK(slots.mapped_bytes() == 0);
    stream.sync();
}

TEST_CASE("KvPool Q8_0 layout, alignment, resize, host tier copy, and tiered VRAM cache") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const KvGeometry f16_geom = geom1(2, 64, 2, 256, KvType::F16, 128, 128, 4);
    KvGeometry q8_geom = f16_geom;
    q8_geom.kv_type = KvType::Q8_0;

    // Q8_0 K/V page size is ~53% of F16 (272 B vs 512 B per row), while indexer stays F16.
    CHECK(KvPool::kv_page_stride_bytes(q8_geom) < KvPool::kv_page_stride_bytes(f16_geom));
    CHECK(KvPool::side_page_stride_bytes(q8_geom) == KvPool::side_page_stride_bytes(f16_geom));
    CHECK(KvPool::page_stride_bytes(q8_geom) < KvPool::page_stride_bytes(f16_geom));
    CHECK(KvPool::tier_vram_bytes_for(q8_geom, 16, 64) < KvPool::tier_vram_bytes_for(f16_geom, 16, 64));

    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    KvPool kv = must(KvPool::create(chunks, q8_geom, /*max_pages=*/32, /*initial_pages=*/4));
    CHECK(kv.geometry() == q8_geom);
    for (int l = 0; l < 2; ++l) {
        CHECK((reinterpret_cast<uintptr_t>(kv.k_base(l)) & 255u) == 0);
        CHECK((reinterpret_cast<uintptr_t>(kv.v_base(l)) & 255u) == 0);
        CHECK((reinterpret_cast<uintptr_t>(kv.side_raw_base(l)) & 255u) == 0);
        CHECK((reinterpret_cast<uintptr_t>(kv.side_pool_base(l)) & 255u) == 0);
    }
    CHECK((kv.k_page_stride_bytes() & 255) == 0);
    CHECK(kv.k_page_stride_bytes() == kv.v_page_stride_bytes());

    // Resize preserves Q8_0 data, and host tier copy round-trips it cleanly.
    const int p0 = kv.allocate();
    REQUIRE(p0 == 0);
    std::vector<uint8_t> pat(544);
    for (size_t i = 0; i < pat.size(); ++i)
        pat[i] = uint8_t((i * 37 + 11) & 0xFFu);
    gpu::copy_async(kv.k_base(0), pat.data(), pat.size(), stream);
    stream.sync();

    must(kv.resize(16));
    CHECK(kv.n_pages() == 16);
    HostTier host_tier(size_t(16) << 20, size_t(2) << 20);
    kv.attach_host(host_tier);
    const int hp = kv.allocate_host();
    REQUIRE(hp >= 0);
    const int32_t vp_arr[1] = {int32_t(p0)};
    const int32_t hp_arr[1] = {int32_t(hp)};
    kv.copy_to_host(vp_arr, hp_arr, stream);
    gpu::memset_async(kv.k_base(0), 0, pat.size(), stream);
    kv.copy_to_vram(hp_arr, vp_arr, stream);
    std::vector<uint8_t> got(pat.size());
    gpu::copy_async(got.data(), kv.k_base(0), got.size(), stream);
    stream.sync();
    CHECK(got == pat);
    kv.release_host(hp);
    kv.release(p0);
    must(kv.resize(0));

    // Tiered Q8_0 KvPool: resolve & elastic prefill staging work end-to-end with Q8_0 row bytes.
    KvPool tiered = must(KvPool::create_tiered(chunks, q8_geom, /*max_pages=*/8, /*initial_pages=*/2,
                                               /*cache_blocks_per_layer=*/16));
    CHECK(tiered.is_tiered());
    CHECK(tiered.mapped_prefill_bytes() == 0);
    CHECK(tiered.tier_stage_capacity_pages() == 0);
    const int tp = tiered.allocate();
    REQUIRE(tp == 0);
    std::memcpy(tiered.tier_host_page_ptr(tp), pat.data(), pat.size());

    const std::vector<int32_t> pt{0};
    const std::vector<int32_t> sel{0, 1, 2, 3};
    auto d_pt = upload(pt, stream);
    auto d_sel = upload(sel, stream);
    auto d_sel_out = must(gpu::DeviceBuffer::create(0, sel.size() * sizeof(int32_t)));
    tiered.tier_resolve(0, as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                        as<int32_t>(d_sel_out.data()), 1, 4, stream.get());
    int32_t b2s_before = -1;
    gpu::copy_async(&b2s_before, tiered.tier_block_to_slot(0), sizeof(b2s_before), stream);
    stream.sync();
    REQUIRE(b2s_before >= 0);

    // Map 1-slot elastic staging buffer for 2 pages, stage layer 0, verify contents.
    CHECK(tiered.prefill_stage_chunks_for(2, 1) >= 1);
    must(tiered.resize_prefill_stage(2, 1));
    CHECK(tiered.mapped_prefill_bytes() > 0);
    CHECK(tiered.tier_stage_capacity_pages(1) == 2);
    CHECK(tiered.tier_stage_capacity_pages(2) == 0);
    tiered.tier_stage_layer(0, 1, stream.get());
    std::vector<uint8_t> staged_k(pat.size());
    gpu::copy_async(staged_k.data(), tiered.tier_stage_k(), staged_k.size(), stream);
    stream.sync();
    CHECK(staged_k == pat);

    // Two-slot staging (used by the TP=2 prefill pipeline): disjoint, 256-byte aligned regions.
    must(tiered.resize_prefill_stage(2, 2));
    CHECK(tiered.tier_stage_capacity_pages(2) == 2);
    const auto k0 = reinterpret_cast<uintptr_t>(tiered.tier_stage_k(0, 2));
    const auto k1 = reinterpret_cast<uintptr_t>(tiered.tier_stage_k(1, 2));
    CHECK(k0 % 256 == 0);
    CHECK(k1 % 256 == 0);
    CHECK(k1 >= k0 + size_t(2) * size_t(tiered.tier_stage_page_stride_bytes()));
    tiered.tier_stage_layer(0, 1, stream.get(), /*slot=*/1, /*n_slots=*/2);
    std::vector<uint8_t> staged_k1(pat.size(), 0);
    gpu::copy_async(staged_k1.data(), tiered.tier_stage_k(1, 2), staged_k1.size(), stream);
    stream.sync();
    CHECK(staged_k1 == pat);
    must(tiered.resize_prefill_stage(0));
    CHECK(tiered.mapped_prefill_bytes() == 0);
    CHECK(tiered.tier_stage_capacity_pages(1) == 0);

    // Prefill staging uses its own elastic VirtualBuffer, so the prior tier block-cache mapping and cached bytes
    // remain intact and a subsequent decode tier_resolve() hits without re-fetching from host.
    std::memset(tiered.tier_host_page_ptr(tp), 0, pat.size());
    int32_t b2s_after = -1;
    gpu::copy_async(&b2s_after, tiered.tier_block_to_slot(0), sizeof(b2s_after), stream);
    tiered.tier_resolve(0, as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                        as<int32_t>(d_sel_out.data()), 1, 4, stream.get());
    const size_t block_k_bytes = size_t(q8_geom.block_tokens) * size_t(q8_geom.groups[0].n_kv_heads) *
                                 kv_row_bytes(q8_geom.kv_type, q8_geom.groups[0].head_dim);
    std::vector<uint8_t> cached_k(pat.size());
    gpu::copy_async(cached_k.data(),
                    static_cast<const std::byte*>(tiered.tier_k_vram(0)) + size_t(b2s_before) * block_k_bytes,
                    cached_k.size(), stream);
    stream.sync();
    CHECK(b2s_after == b2s_before);
    CHECK(cached_k == pat);
    tiered.release(tp);
}

TEST_CASE("KvPool raw-only F16 side rows omit the pooled slab and support tiered block caching") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    KvGeometry raw_only{
        .groups = {{.n_layers = 2, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 128, .side_pool_dim = 0}},
        .page_tokens = 64};
    CHECK(raw_only.has_side_rows());
    CHECK(!raw_only.has_pooled_side_rows());
    CHECK(!KvPool::tier_capable(raw_only)); // tier needs positive block_tokens
    const int64_t k_bytes = 64 * 1 * 256 * 2;
    const int64_t raw_bytes = 64 * 128 * 2;
    CHECK(KvPool::kv_page_stride_bytes(raw_only) == size_t(2 * 2 * k_bytes));
    CHECK(KvPool::side_page_stride_bytes(raw_only) == size_t(2 * raw_bytes));
    CHECK(KvPool::page_stride_bytes(raw_only) == size_t(2 * (2 * k_bytes + raw_bytes)));

    KvPool kv = must(KvPool::create(0, raw_only, 3));
    const auto* base = static_cast<const std::byte*>(kv.k_base(0));
    const int64_t layer = 2 * k_bytes + raw_bytes;
    for (int l = 0; l < 2; ++l) {
        CAPTURE(l);
        CHECK(kv.side_raw_base(l) != nullptr);
        CHECK(kv.side_pool_base(l) == nullptr);
        CHECK(static_cast<const std::byte*>(kv.k_base(l)) - base == l * layer);
        CHECK(static_cast<const std::byte*>(kv.v_base(l)) - base == l * layer + k_bytes);
        CHECK(reinterpret_cast<const std::byte*>(kv.side_raw_base(l)) - base == l * layer + 2 * k_bytes);
        CHECK((reinterpret_cast<uintptr_t>(kv.side_raw_base(l)) & 255u) == 0);
    }
    CHECK(kv.side_raw_page_stride() * 2 == kv.k_page_stride_bytes());
    CHECK(kv.side_pool_page_stride() == 0);
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(64) << 20));
    CHECK(!KvPool::create_tiered(chunks, raw_only, 4, 2, 8).ok());
    CHECK(KvPool::tier_vram_bytes_for(raw_only, 4, 8) == 0);

    // With a tier block granularity and no pooled rows, the pool is tier-capable and resolves selected cells.
    raw_only.block_tokens = 4;
    CHECK(KvPool::tier_capable(raw_only));
    CHECK(KvPool::side_page_stride_bytes(raw_only) == size_t(2 * raw_bytes));
    KvPool tiered = must(KvPool::create_tiered(chunks, raw_only, /*max_pages=*/4, /*initial_pages=*/2,
                                               /*cache_blocks_per_layer=*/16));
    CHECK(tiered.is_tiered());
    for (int l = 0; l < 2; ++l) {
        CHECK(tiered.side_raw_base(l) != nullptr);
        CHECK(tiered.side_pool_base(l) == nullptr);
    }
    CHECK(tiered.side_pool_page_stride() == 0);
    CHECK(tiered.prefill_stage_chunks_for(2, 1) >= 1);

    // Fill one page of pinned host K/V and resolve two blocks, checking the mapped cells and fetch contents.
    const int page = tiered.allocate();
    REQUIRE(page == 0);
    const int64_t kv_page_bytes = tiered.k_page_stride_bytes();
    std::vector<uint8_t> host_data(static_cast<size_t>(kv_page_bytes));
    for (size_t i = 0; i < host_data.size(); ++i)
        host_data[i] = uint8_t((i * 37 + 11) & 0xFFu);
    std::memcpy(tiered.tier_host_page_ptr(page), host_data.data(), host_data.size());
    const std::vector<int32_t> pt{0};
    const std::vector<int32_t> sel{0, 3, 4, 63};
    auto d_pt = upload(pt, stream);
    auto d_sel = upload(sel, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, sel.size() * sizeof(int32_t)));
    tiered.tier_resolve(0, as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                        as<int32_t>(d_out.data()), 1, 4, stream.get());
    std::vector<int32_t> mapped(sel.size());
    gpu::copy_async(mapped.data(), d_out.data(), mapped.size() * sizeof(int32_t), stream);
    stream.sync();
    for (int32_t v : mapped) {
        CHECK(v >= 0);
        CHECK(v < 16 * 4);
    }
    CHECK(mapped[0] / 4 == mapped[1] / 4); // cells 0 and 3 share block 0
    CHECK(mapped[0] % 4 == 0);
    CHECK(mapped[1] % 4 == 3);
    CHECK(mapped[2] / 4 != mapped[1] / 4);
    // Fetch the first K block and compare against its host bytes.
    std::vector<uint8_t> got_k(size_t(4) * 1 * 512);
    gpu::copy_async(got_k.data(), tiered.tier_k_vram(0), got_k.size(), stream);
    stream.sync();
    CHECK(got_k == std::vector<uint8_t>(host_data.begin(), host_data.begin() + got_k.size()));
    tiered.release(page);
}

TEST_CASE("KvPool tier cache resolves concurrent top-2048 selections without dropping tokens") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int max_seqs = 8;
    constexpr int top_k = 2048;
    constexpr int max_pages = 256; // 16,384 cells of 64 tokens with block_tokens = 1
    constexpr int cache_blocks = max_seqs * top_k; // 16,384 blocks: one per selected cell per sequence
    const KvGeometry geom{
        .groups = {{.n_layers = 1, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 128, .side_pool_dim = 0}},
        .page_tokens = 64,
        .block_tokens = 1};
    REQUIRE(KvPool::tier_capable(geom));
    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    KvPool tiered = must(KvPool::create_tiered(chunks, geom, max_pages, /*initial_pages=*/max_pages, cache_blocks));
    const int page = tiered.allocate();
    REQUIRE(page == 0);

    std::vector<int32_t> page_table;
    page_table.reserve(size_t(max_seqs * max_pages));
    for (int s = 0; s < max_seqs; ++s)
        for (int p = 0; p < max_pages; ++p)
            page_table.push_back(p);
    std::vector<int32_t> seq_ids(static_cast<size_t>(max_seqs));
    std::vector<int32_t> sel_pos(size_t(max_seqs * top_k));
    for (int s = 0; s < max_seqs; ++s) {
        seq_ids[size_t(s)] = s;
        for (int i = 0; i < top_k; ++i)
            sel_pos[size_t(s * top_k + i)] = s * top_k + i; // disjoint 2048-cell ranges across sequences
    }
    auto d_pt = upload(page_table, stream);
    auto d_seqs = upload(seq_ids, stream);
    auto d_sel = upload(sel_pos, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, sel_pos.size() * sizeof(int32_t)));
    tiered.tier_resolve(0, as<int32_t>(d_sel.data()), as<int32_t>(d_seqs.data()), as<int32_t>(d_pt.data()),
                        max_pages, as<int32_t>(d_out.data()), max_seqs, top_k, stream.get());
    std::vector<int32_t> mapped(sel_pos.size());
    gpu::copy_async(mapped.data(), d_out.data(), mapped.size() * sizeof(int32_t), stream);
    stream.sync();
    std::vector<uint8_t> seen(static_cast<size_t>(cache_blocks), 0);
    size_t n_valid = 0;
    for (int32_t v : mapped) {
        CHECK(v >= 0);
        CHECK(v < cache_blocks);
        if (v >= 0 && v < cache_blocks) {
            ++n_valid;
            seen[size_t(v)] = 1;
        }
    }
    CHECK(n_valid == mapped.size());
    // All 16,384 uniquely selected cells occupy distinct cache slots (none dropped or aliased).
    CHECK(std::count(seen.begin(), seen.end(), uint8_t(1)) == cache_blocks);
    tiered.release(page);
}

TEST_CASE("KvSlabTable grows lazily across slabs, preserves fixed slab_ptrs VA, shrinks, and respects RAM guard") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const KvGeometry geom{
        .groups = {{.n_layers = 2, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 128, .side_pool_dim = 0}},
        .page_tokens = 64,
        .block_tokens = 1,
        .sharing = KvSharing::Replicated};
    const size_t kv_page = KvPool::kv_page_stride_bytes(geom);
    REQUIRE(kv_page > 0);
    CHECK(KvPool::tier_host_bytes_for(geom, 10, 2) == 10 * kv_page); // Replicated: 1x across TP=2
    KvGeometry sharded = geom;
    sharded.sharing = KvSharing::Sharded;
    CHECK(KvPool::tier_host_bytes_for(sharded, 10, 2) == 20 * kv_page); // Sharded: 2x across TP=2

    // Force 2 pages per slab so 8 max pages spans 4 distinct slabs.
    auto shared = must(KvSlabTable::create(kv_page, /*max_pages=*/8, /*initial_pages=*/2,
                                           /*keep_free_ram_bytes=*/0, /*target_slab_bytes=*/2 * kv_page));
    CHECK(shared->pages_per_slab() == 2);
    CHECK(shared->capacity_pages() == 2);
    const size_t pinned_1 = shared->pinned_bytes();
    CHECK(pinned_1 < shared->max_bytes());
    void* const* ptrs_va = shared->slab_ptrs();

    gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(32) << 20));
    KvPool r0 = must(KvPool::create_tiered(chunks, geom, 8, 2, 16, shared, /*is_writer=*/true));
    KvPool r1 = must(KvPool::create_tiered(chunks, geom, 8, 2, 16, shared, /*is_writer=*/false));
    CHECK(r0.is_replicated());
    CHECK(r0.is_host_writer());
    CHECK(!r1.is_host_writer());
    CHECK(r0.tier_host_id() == r1.tier_host_id());
    CHECK(r0.k_base(0) == nullptr);

    // Grow past slab 0 -> slab 2 (6 pages): VA of slab_ptrs stays fixed so captured graphs remain valid.
    must(r0.resize(6));
    must(r1.resize(6));
    CHECK(shared->slab_ptrs() == ptrs_va);
    CHECK(shared->capacity_pages() == 6);
    CHECK(shared->pinned_bytes() > pinned_1);

    // Write distinct patterns on page 5 (slab 2), resolve from rank 1, and verify rank 1 fetches rank 0's bytes.
    std::vector<int> pages;
    for (int i = 0; i < 6; ++i) {
        pages.push_back(r0.allocate());
        REQUIRE(r1.allocate() == pages.back());
    }
    const int p5 = pages[5];
    REQUIRE(p5 == 5);
    std::vector<uint8_t> pat(kv_page);
    for (size_t i = 0; i < pat.size(); ++i)
        pat[i] = uint8_t((i * 19 + 7) & 0xFFu);
    std::memcpy(r0.tier_host_page_ptr(p5), pat.data(), pat.size());

    const std::vector<int32_t> pt{0, 1, 2, 3, 4, 5};
    const std::vector<int32_t> sel{5 * 64 + 3}; // page 5, token 3
    auto d_pt = upload(pt, stream);
    auto d_sel = upload(sel, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    r1.tier_resolve(0, as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_pt.data()), 6, as<int32_t>(d_out.data()), 1, 1,
                    stream.get());
    int32_t slot_pos = -1;
    gpu::copy_async(&slot_pos, d_out.data(), sizeof(slot_pos), stream);
    stream.sync();
    REQUIRE(slot_pos >= 0);
    const size_t tok_b = 256 * 2;
    std::vector<uint8_t> got_k(tok_b);
    gpu::copy_async(got_k.data(), static_cast<const std::byte*>(r1.tier_k_vram(0)) + size_t(slot_pos) * tok_b, tok_b,
                    stream);
    stream.sync();
    CHECK(std::memcmp(got_k.data(), pat.data() + 3 * tok_b, tok_b) == 0);

    // Replicated prefix-cache HostTier split: rank 0 saves side + shared KV; rank 1 saves side only (same host id).
    const size_t side_b = KvPool::side_page_stride_bytes(geom);
    HostTier ht0(size_t(8) << 20, side_b * 4);
    HostTier ht1(size_t(8) << 20, side_b * 4);
    HostTier shared_kv_ht(size_t(8) << 20, kv_page * 4);
    r0.attach_host(ht0, &shared_kv_ht);
    r1.attach_host(ht1, nullptr);
    const int hp0 = r0.allocate_host();
    const int hp1 = r1.allocate_host();
    REQUIRE(hp0 >= 0);
    CHECK(hp0 == hp1);
    const int32_t vp[1] = {p5};
    const int32_t hp[1] = {hp0};
    r0.copy_to_host(vp, hp, stream);
    r1.copy_to_host(vp, hp, stream);
    stream.sync();
    // Overwrite host page 5 with zeros, then restore via copy_to_vram and check bytes come back.
    std::memset(r0.tier_host_page_ptr(p5), 0, kv_page);
    r0.copy_to_vram(hp, vp, stream);
    r1.copy_to_vram(hp, vp, stream);
    stream.sync();
    CHECK(std::memcmp(r0.tier_host_page_ptr(p5), pat.data(), kv_page) == 0);
    CHECK(ht0.pinned_bytes() == side_b * 4);
    CHECK(ht1.pinned_bytes() == side_b * 4);
    CHECK(shared_kv_ht.pinned_bytes() == kv_page * 4);
    r0.release_host(hp0);
    r1.release_host(hp1);

    // Shrink releases trailing slabs cleanly.
    for (int p : pages) {
        r0.release(p);
        r1.release(p);
    }
    must(r0.resize(2, stream.get()));
    must(r1.resize(2, stream.get()));
    stream.sync();
    CHECK(shared->capacity_pages() == 2);
    CHECK(shared->pinned_bytes() == pinned_1);

    // Live keep_free_ram_bytes guard rejects allocations that would breach the free-RAM reserve.
    auto guarded = must(KvSlabTable::create(kv_page, 8, 0, /*keep_free_ram_bytes=*/uint64_t(1) << 60, 2 * kv_page));
    CHECK(!guarded->ensure_pages(2).ok());
    CHECK(guarded->capacity_pages() == 0);

    HostTier guarded_ht(size_t(16) << 20, size_t(1) << 20, /*keep_free_ram_bytes=*/uint64_t(1) << 60);
    CHECK(guarded_ht.acquire() == -1);
    CHECK(guarded_ht.pinned_bytes() == 0);
}

TEST_CASE("KvPool V-aliases-K VRAM layout: single K slab, aliased V, and reduced page strides") {
    gpu::set_device(0);
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const auto check_type = [&](KvType type, size_t expected_row_bytes) {
        CAPTURE(int(type));
        const KvGeometry geom{
            .groups = {{.n_layers = 2, .n_kv_heads = 1, .head_dim = 576, .v_head_dim = 512, .k_only_mla = true}},
            .page_tokens = 64,
            .kv_type = type};
        KvGeometry normal = geom;
        normal.groups[0].k_only_mla = false;
        normal.groups[0].v_head_dim = 0;

        CHECK(kv_row_bytes(type, 576) == expected_row_bytes);
        const int64_t k_bytes = (int64_t(64) * expected_row_bytes + 255) / 256 * 256;
        const size_t alias_page = size_t(2 * k_bytes);
        CHECK(KvPool::kv_page_stride_bytes(geom) == alias_page);
        CHECK(KvPool::page_stride_bytes(geom) == alias_page);
        CHECK(KvPool::side_page_stride_bytes(geom) == 0);
        CHECK((alias_page & 255) == 0);
        // Non-alias groups still allocate both K and V slabs of the same size.
        CHECK(KvPool::kv_page_stride_bytes(normal) == 2 * alias_page);
        CHECK(KvPool::page_stride_bytes(normal) == 2 * alias_page);

        KvPool pool = must(KvPool::create(0, geom, 3));
        CHECK(pool.geometry() == geom);
        CHECK(pool.page_stride_bytes() == alias_page);
        CHECK(pool.k_page_stride_bytes() == int64_t(alias_page));
        CHECK(pool.v_page_stride_bytes() == pool.k_page_stride_bytes());

        const int p0 = pool.allocate();
        REQUIRE(p0 == 0);
        for (int l = 0; l < 2; ++l) {
            CAPTURE(l);
            CHECK(pool.v_base(l) == pool.k_base(l));
            CHECK((reinterpret_cast<uintptr_t>(pool.k_base(l)) & 255u) == 0);
            CHECK((reinterpret_cast<uintptr_t>(pool.v_base(l)) & 255u) == 0);
        }
        CHECK(size_t(static_cast<const std::byte*>(pool.k_base(1)) - static_cast<const std::byte*>(pool.k_base(0))) ==
              size_t(k_bytes));

        // Writing K is readable through the V alias, and the write stays inside the single K slab.
        const size_t pat_len = size_t(64) * expected_row_bytes;
        std::vector<uint8_t> pat(pat_len);
        for (size_t i = 0; i < pat.size(); ++i)
            pat[i] = uint8_t((i * 37 + 11) & 0xFFu);
        auto* k0 = static_cast<std::byte*>(pool.k_base(0)) + int64_t(p0) * pool.k_page_stride_bytes();
        auto* v0 = static_cast<std::byte*>(pool.v_base(0)) + int64_t(p0) * pool.v_page_stride_bytes();
        CHECK(k0 == v0);
        gpu::copy_async(k0, pat.data(), pat.size(), stream);
        std::vector<uint8_t> got_v(pat.size());
        gpu::copy_async(got_v.data(), v0, got_v.size(), stream);
        stream.sync();
        CHECK(got_v == pat);
        pool.release(p0);
    };

    check_type(KvType::F16, 576 * 2);
    check_type(KvType::Q8_0, 624); // align16(576 + 18 * 2)
}

TEST_CASE("KvPool V-aliases-K validation rejects invalid geometry") {
    gpu::set_device(0);
    const KvGeometry good{
        .groups = {{.n_layers = 2, .n_kv_heads = 1, .head_dim = 576, .v_head_dim = 512, .k_only_mla = true}},
        .page_tokens = 64};
    CHECK(KvPool::create(0, good, 1).ok());

    KvGeometry bad = good;
    bad.groups[0].v_head_dim = 0;
    CHECK(!KvPool::create(0, bad, 1).ok());
    bad = good;
    bad.groups[0].v_head_dim = -1;
    CHECK(!KvPool::create(0, bad, 1).ok());
    bad = good;
    bad.groups[0].v_head_dim = 577;
    CHECK(!KvPool::create(0, bad, 1).ok());
    bad = good;
    bad.groups[0].k_only_mla = false;
    CHECK(!KvPool::create(0, bad, 1).ok()); // v_head_dim must be 0 without k_only_mla
    bad = good;
    bad.groups[0].k_only_mla = false;
    bad.groups[0].v_head_dim = 0;
    CHECK(KvPool::create(0, bad, 1).ok());

    bad = good;
    bad.kv_type = KvType::Q8_0;
    CHECK(KvPool::create(0, bad, 1).ok());
    bad.groups[0].v_head_dim = 500; // not a multiple of kKvQ8GroupSize
    CHECK(!KvPool::create(0, bad, 1).ok());
    bad = good;
    bad.kv_type = KvType::Q8_0;
    bad.groups[0].head_dim = 570; // head_dim itself not a multiple of 32
    CHECK(!KvPool::create(0, bad, 1).ok());

    // Overflow checks still reject oversized aliased geometries.
    constexpr int kMaxInt = std::numeric_limits<int>::max();
    const KvGeometry huge{.groups = {{.n_layers = kMaxInt,
                                      .n_kv_heads = kMaxInt,
                                      .head_dim = kMaxInt,
                                      .v_head_dim = kMaxInt,
                                      .k_only_mla = true}},
                          .page_tokens = kMaxInt};
    CHECK(!KvPool::create(0, huge, 4).ok());

    // Alias geometry becomes tier-capable when it has side rows and positive block_tokens.
    KvGeometry tiered = good;
    CHECK(!KvPool::tier_capable(tiered));
    tiered.groups[0].side_raw_dim = 128;
    tiered.block_tokens = 4;
    CHECK(KvPool::tier_capable(tiered));
}

TEST_CASE("KvPool V-aliases-K tiered host KV resolves and stages only K") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const auto check_type = [&](KvType type) {
        CAPTURE(int(type));
        const KvGeometry geom{.groups = {{.n_layers = 2,
                                          .n_kv_heads = 1,
                                          .head_dim = 576,
                                          .v_head_dim = 512,
                                          .k_only_mla = true,
                                          .side_raw_dim = 128,
                                          .side_pool_dim = 0}},
                              .page_tokens = 64,
                              .kv_type = type,
                              .block_tokens = 4};
        KvGeometry normal = geom;
        normal.groups[0].k_only_mla = false;
        normal.groups[0].v_head_dim = 0;
        REQUIRE(KvPool::tier_capable(geom));

        const int64_t row_b = int64_t(kv_row_bytes(type, 576));
        const int64_t k_layer_bytes = (int64_t(64) * row_b + 255) / 256 * 256;
        const int64_t host_page_bytes = 2 * k_layer_bytes;
        const int64_t side_layer_bytes = int64_t(64) * 128 * sizeof(uint16_t);
        const size_t cache_blocks = 8;
        const size_t cache_block_bytes = cache_blocks * size_t(geom.block_tokens) * row_b;
        const size_t cache_k_bytes = (cache_block_bytes + 255) / 256 * 256;
        const size_t alias_vram = KvPool::tier_vram_bytes_for(geom, 4, int(cache_blocks));
        const size_t normal_vram = KvPool::tier_vram_bytes_for(normal, 4, int(cache_blocks));
        REQUIRE(alias_vram > 0);
        CHECK(alias_vram < normal_vram);
        CHECK(normal_vram - alias_vram == size_t(2) * cache_k_bytes);
        CHECK(KvPool::kv_page_stride_bytes(geom) == size_t(host_page_bytes));
        CHECK(KvPool::kv_page_stride_bytes(normal) == size_t(2 * host_page_bytes));
        CHECK(KvPool::tier_host_bytes_for(geom, 4, 1) == size_t(4) * size_t(host_page_bytes));
        CHECK(KvPool::tier_host_bytes_for(normal, 4, 1) == size_t(4) * size_t(2 * host_page_bytes));

        gpu::ChunkPool chunks = must(gpu::ChunkPool::create(0, size_t(64) << 20));
        KvPool tiered = must(KvPool::create_tiered(chunks, geom, /*max_pages=*/4, /*initial_pages=*/2,
                                                   /*cache_blocks_per_layer=*/int(cache_blocks)));
        CHECK(tiered.is_tiered());
        CHECK(tiered.tier_vram_bytes() == alias_vram);
        CHECK(tiered.page_stride_bytes() == size_t(2 * side_layer_bytes)); // VRAM holds side rows only
        CHECK(tiered.k_page_stride_bytes() == host_page_bytes);
        CHECK(tiered.k_base(0) == nullptr);
        CHECK(tiered.v_base(0) == nullptr);
        CHECK(tiered.tier_stage_page_stride_bytes() == k_layer_bytes);
        for (int l = 0; l < 2; ++l) {
            CAPTURE(l);
            const kernels::KvHostSlabs slabs = tiered.tier_host_slabs(l);
            CHECK(slabs.page_stride_bytes == host_page_bytes);
            CHECK(slabs.k_off_bytes == int64_t(l) * k_layer_bytes);
            CHECK(slabs.v_off_bytes == slabs.k_off_bytes);
            CHECK(slabs.v_aliases_k);
            CHECK(tiered.tier_k_vram(l) != nullptr);
            CHECK(tiered.tier_k_vram(l) == tiered.tier_v_vram(l));
        }

        const int page = tiered.allocate();
        REQUIRE(page == 0);
        std::vector<uint8_t> host_page(static_cast<size_t>(host_page_bytes));
        for (size_t i = 0; i < host_page.size(); ++i)
            host_page[i] = uint8_t((i * 37 + 11) & 0xFFu);
        std::memcpy(tiered.tier_host_page_ptr(page), host_page.data(), host_page.size());

        // Fill the whole cache slab with a sentinel to verify fetch writes only the missed K blocks.
        std::vector<uint8_t> sentinel(static_cast<size_t>(2) * cache_k_bytes, 0xAA);
        gpu::copy_async(tiered.tier_k_vram(0), sentinel.data(), sentinel.size(), stream);
        stream.sync();

        const std::vector<int32_t> pt{0};
        const std::vector<int32_t> sel{0, 1, 2, 3, 16, 17, 18, 19};
        auto d_pt = upload(pt, stream);
        auto d_sel = upload(sel, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, sel.size() * sizeof(int32_t)));
        tiered.tier_resolve(0, as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                            as<int32_t>(d_out.data()), 1, int64_t(sel.size()), stream.get());
        std::vector<int32_t> mapped(sel.size());
        gpu::copy_async(mapped.data(), d_out.data(), mapped.size() * sizeof(int32_t), stream);
        stream.sync();
        REQUIRE(mapped[0] >= 0);
        REQUIRE(mapped[4] >= 0);
        CHECK(mapped[0] / 4 == mapped[1] / 4);
        CHECK(mapped[4] / 4 != mapped[0] / 4);
        const int32_t slot0 = mapped[0] / 4;
        const int32_t slot4 = mapped[4] / 4;

        const size_t block_bytes = size_t(geom.block_tokens) * size_t(row_b);
        std::vector<uint8_t> got_slab(static_cast<size_t>(2) * cache_k_bytes);
        gpu::copy_async(got_slab.data(), tiered.tier_k_vram(0), got_slab.size(), stream);
        stream.sync();
        for (int32_t s = 0; s < int32_t(cache_blocks); ++s) {
            CAPTURE(s);
            const uint8_t* got = got_slab.data() + size_t(s) * block_bytes;
            if (s == slot0)
                CHECK(std::memcmp(got, host_page.data(), block_bytes) == 0);
            else if (s == slot4)
                CHECK(std::memcmp(got, host_page.data() + 4 * block_bytes, block_bytes) == 0);
            else
                CHECK(std::all_of(got, got + block_bytes, [](uint8_t b) { return b == 0xAA; }));
        }
        CHECK(std::all_of(got_slab.begin() + int64_t(cache_k_bytes), got_slab.end(),
                          [](uint8_t b) { return b == 0xAA; }));

        // Staging copies only K; the aliased V pointer reads the same staged bytes and layer 1 is separate.
        CHECK(tiered.prefill_stage_chunks_for(1, 1) >= 1);
        must(tiered.resize_prefill_stage(1, 1));
        CHECK(tiered.tier_stage_k(0, 1) == tiered.tier_stage_v(0, 1));
        for (int l = 0; l < 2; ++l) {
            CAPTURE(l);
            tiered.tier_stage_layer(l, 1, stream.get());
            std::vector<uint8_t> staged(static_cast<size_t>(k_layer_bytes));
            gpu::copy_async(staged.data(), tiered.tier_stage_k(), staged.size(), stream);
            std::vector<uint8_t> staged_v(static_cast<size_t>(k_layer_bytes));
            gpu::copy_async(staged_v.data(), tiered.tier_stage_v(), staged_v.size(), stream);
            stream.sync();
            CHECK(staged == std::vector<uint8_t>(host_page.begin() + l * k_layer_bytes,
                                                 host_page.begin() + (l + 1) * k_layer_bytes));
            CHECK(staged_v == staged);
        }
        must(tiered.resize_prefill_stage(0));
        tiered.release(page);
    };

    check_type(KvType::F16);
    check_type(KvType::Q8_0);
}

TEST_CASE("KvSlabTable::view carries the V-alias flag and defaults to separate K/V") {
    gpu::set_device(0);
    must(kernels::init());
    auto table = must(KvSlabTable::create(/*page_stride_bytes=*/4096, /*max_pages=*/4, /*initial_pages=*/1));
    const kernels::KvHostSlabs plain = table->view(64, 128);
    CHECK(!plain.v_aliases_k);
    CHECK(plain.k_off_bytes == 64);
    CHECK(plain.v_off_bytes == 128);
    CHECK(plain.page_stride_bytes == 4096);
    const kernels::KvHostSlabs alias = table->view(64, 64, /*v_aliases_k=*/true);
    CHECK(alias.v_aliases_k);
    CHECK(alias.k_off_bytes == 64);
    CHECK(alias.v_off_bytes == 64);
    CHECK(alias.page_stride_bytes == 4096);
}

TEST_CASE("Kv tier kernels skip V copy when V aliases K") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int64_t page_tokens = 64;
    constexpr int64_t block_tokens = 4;
    constexpr int64_t n_kv_heads = 1;
    constexpr int64_t head_dim = 512; // F16 row 1024 B -> 4-token block 4096 B (same size as non-alias fast path)
    const int64_t row_bytes = int64_t(kv_row_bytes(KvType::F16, head_dim));
    const int64_t block_bytes = block_tokens * n_kv_heads * row_bytes;
    const int64_t page_bytes = page_tokens * n_kv_heads * row_bytes;
    constexpr int64_t n_slots = 8;
    const int64_t blocks_per_page = page_tokens / block_tokens;

    auto h_slab = must(gpu::PinnedBuffer::create(size_t(2) * size_t(page_bytes)));
    auto* slab = static_cast<std::byte*>(h_slab.host());
    std::vector<uint8_t> host_k(static_cast<size_t>(page_bytes));
    for (size_t i = 0; i < host_k.size(); ++i)
        host_k[i] = uint8_t((i * 37 + 11) & 0xFFu);
    std::memcpy(slab, host_k.data(), host_k.size());
    std::memset(slab + page_bytes, 0x55, static_cast<size_t>(page_bytes)); // distinct host V plane
    auto h_ptrs = must(gpu::PinnedBuffer::create(sizeof(void*)));
    *static_cast<void**>(h_ptrs.host()) = h_slab.device_ptr();
    const kernels::KvHostSlabs host_slabs{.slab_ptrs = static_cast<void* const*>(h_ptrs.device_ptr()),
                                          .page_stride_bytes = 2 * page_bytes,
                                          .k_off_bytes = 0,
                                          .v_off_bytes = page_bytes,
                                          .slab_shift = 0,
                                          .slab_mask = 0,
                                          .v_aliases_k = true};

    const size_t cache_bytes = size_t(n_slots) * size_t(block_bytes);
    const std::vector<uint8_t> k_fill(cache_bytes, 0xAA);
    const std::vector<uint8_t> v_fill(cache_bytes, 0xCC);
    const std::vector<uint8_t> stage_k_fill(static_cast<size_t>(page_bytes), 0xBB);
    const std::vector<uint8_t> stage_v_fill(static_cast<size_t>(page_bytes), 0xDD);
    auto d_k_vram = upload(k_fill, stream);
    auto d_v_vram = upload(v_fill, stream);
    auto d_stage_k = upload(stage_k_fill, stream);
    auto d_stage_v = upload(stage_v_fill, stream);

    std::vector<int32_t> b2s(static_cast<size_t>(blocks_per_page), -1);
    const std::vector<int32_t> neg_slots(static_cast<size_t>(n_slots), -1);
    const std::vector<int32_t> zeros(static_cast<size_t>(n_slots), 0);
    const std::vector<int32_t> ctl(4, 0);
    const std::vector<int32_t> sel{0, 1, 2, 3};
    const std::vector<int32_t> pt{0};
    const std::vector<int32_t> sel_cache(4, -1);
    auto d_b2s = upload(b2s, stream);
    auto d_slot_block = upload(neg_slots, stream);
    auto d_slot_stamp = upload(zeros, stream);
    auto d_slot_ref = upload(zeros, stream);
    auto d_ctl = upload(ctl, stream);
    auto d_miss_block = upload(neg_slots, stream);
    auto d_miss_slot = upload(neg_slots, stream);
    auto d_sel = upload(sel, stream);
    auto d_pt = upload(pt, stream);
    auto d_sel_cache = upload(sel_cache, stream);

    kernels::kv_tier_resolve(
        host_slabs, as<int32_t>(d_sel.data()), nullptr, as<int32_t>(d_pt.data()), 1, as<int32_t>(d_b2s.data()),
        as<int32_t>(d_slot_block.data()), as<int32_t>(d_slot_stamp.data()), as<int32_t>(d_slot_ref.data()),
        as<int32_t>(d_ctl.data()), as<int32_t>(d_miss_block.data()), as<int32_t>(d_miss_slot.data()), d_k_vram.data(),
        d_v_vram.data(), as<int32_t>(d_sel_cache.data()), 1, 4, page_tokens, block_tokens, n_slots, n_kv_heads,
        row_bytes, stream.get());
    stream.sync();
    gpu::copy_async(b2s.data(), d_b2s.data(), b2s.size() * sizeof(int32_t), stream);
    std::vector<uint8_t> got_k(cache_bytes), got_v(cache_bytes);
    gpu::copy_async(got_k.data(), d_k_vram.data(), got_k.size(), stream);
    gpu::copy_async(got_v.data(), d_v_vram.data(), got_v.size(), stream);
    stream.sync();
    REQUIRE(b2s[0] >= 0);
    const size_t slot = size_t(b2s[0]);
    CHECK(std::memcmp(got_k.data() + slot * size_t(block_bytes), host_k.data(), size_t(block_bytes)) == 0);
    for (size_t s = 0; s < size_t(n_slots); ++s) {
        if (s == slot)
            continue;
        CHECK(std::all_of(got_k.begin() + int64_t(s * size_t(block_bytes)),
                          got_k.begin() + int64_t((s + 1) * size_t(block_bytes)), [](uint8_t b) { return b == 0xAA; }));
    }
    CHECK(std::all_of(got_v.begin(), got_v.end(), [](uint8_t b) { return b == 0xCC; }));

    kernels::kv_tier_stage_layer(host_slabs, d_stage_k.data(), d_stage_v.data(), page_bytes, 1, page_tokens, n_kv_heads,
                                 row_bytes, stream.get());
    stream.sync();
    std::vector<uint8_t> got_stage_k(static_cast<size_t>(page_bytes)), got_stage_v(static_cast<size_t>(page_bytes));
    gpu::copy_async(got_stage_k.data(), d_stage_k.data(), got_stage_k.size(), stream);
    gpu::copy_async(got_stage_v.data(), d_stage_v.data(), got_stage_v.size(), stream);
    stream.sync();
    CHECK(got_stage_k == host_k);
    CHECK(std::all_of(got_stage_v.begin(), got_stage_v.end(), [](uint8_t b) { return b == 0xDD; }));
}
