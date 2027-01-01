// Hy4.1-flash TP=2 and Table 0 KV RAM tier tests:
//   1. TP=1 Table 0 KV RAM tier parity vs VRAM KV (prefill staging > kKvTierStageMinTokens + decode past top_k &
//   window)
//   2. TP=1 vs TP=2 logit parity (VRAM KV: prefill > top_k, short prefill <= top_k, decode past top_k & window, Engram)
//   3. TP=2 CUDA-graph capture and replay on both ranks across shallow, sparse top_k, and SWA window contexts
//   4. TP=2 Table 0 KV RAM tier parity with shared replicated KvSlabTable + TpComm::barrier
#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/hy_v4_flash/hy_v4_flash.h"
#include "runtime/kv_pool.h"
#include "runtime/kv_slab_table.h"
#include "runtime/moe.h"
#include "runtime/tp_comm.h"
#include "tiny_hy_v4_flash.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <doctest.h>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

using am::test::must;
using namespace std::chrono_literals;

namespace {

constexpr int kPageTokens = 64;

bool have_two_p2p_gpus() {
    auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2)
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

double rel_rms(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        d2 += d * d;
        r2 += double(b[i]) * double(b[i]);
    }
    const double den = std::sqrt(r2);
    return den > 0.0 ? std::sqrt(d2) / den : std::sqrt(d2);
}

std::vector<float> read_f32(const float* dev, size_t n, const am::gpu::Stream& stream) {
    std::vector<float> out(n);
    am::gpu::copy_async(out.data(), dev, n * sizeof(float), stream);
    stream.sync();
    return out;
}

struct HeldPlan {
    std::vector<int32_t> pages0;
    std::vector<int32_t> pages1;
    std::array<std::span<const int32_t>, 2> tables{};
    am::StepPlan plan;

    HeldPlan(std::span<const int32_t> tokens, int64_t start_pos, std::span<const int32_t> pg0,
             std::span<const int32_t> pg1, bool all_logits, const am::SequenceView* seq = nullptr)
        : pages0(pg0.begin(), pg0.end()), pages1(pg1.begin(), pg1.end()) {
        tables[0] = pages0;
        tables[1] = pages1;
        plan.tokens = tokens;
        plan.seqs = {{.state_slot = 0,
                      .first_token = 0,
                      .n_tokens = int(tokens.size()),
                      .start_pos = start_pos,
                      .start_tok = start_pos,
                      .kv_pages = tables,
                      .seq = seq}};
        plan.all_logits = all_logits;
    }
    HeldPlan(HeldPlan&& o) noexcept
        : pages0(std::move(o.pages0)), pages1(std::move(o.pages1)), plan(std::move(o.plan)) {
        tables[0] = pages0;
        tables[1] = pages1;
        plan.seqs[0].kv_pages = tables;
    }
    HeldPlan(const HeldPlan&) = delete;
    HeldPlan& operator=(const HeldPlan&) = delete;
    operator const am::StepPlan&() const { return plan; }
};

struct DeviceRig {
    std::optional<am::ExpertStore> store;
    std::optional<am::MoeExecutor> moe;
    std::optional<am::gpu::ChunkPool> chunks;
    std::vector<am::KvPool> kv;
    std::optional<am::gpu::Stream> stream;

    std::pair<std::vector<int32_t>, std::vector<int32_t>> alloc_pages(int n_pages) {
        std::vector<int32_t> p0(static_cast<size_t>(n_pages));
        std::vector<int32_t> p1(static_cast<size_t>(n_pages));
        for (int i = 0; i < n_pages; ++i) {
            p0[size_t(i)] = kv[0].allocate();
            p1[size_t(i)] = kv[1].allocate();
            REQUIRE(p0[size_t(i)] >= 0);
            REQUIRE(p1[size_t(i)] >= 0);
        }
        return {std::move(p0), std::move(p1)};
    }
};

DeviceRig make_rig(am::HyV4Flash& model, int device, int tp_rank, int tp_size, int max_tokens, int max_seqs,
                   int64_t max_context, bool tiered_table0 = false,
                   std::shared_ptr<am::KvSlabTable> shared_host = nullptr, int cache_blocks = 16) {
    DeviceRig r;
    const am::CpuInfo cpu = am::detect_cpu();
    const uint64_t ram = am::test::default_ram_budget();
    r.store.emplace(must(am::ExpertStore::load(model.moe_layers(), cpu, ram, tp_rank, tp_size)));
    const size_t cache = am::MoeExecutor::cache_floor_bytes(*r.store);
    r.moe.emplace(must(am::MoeExecutor::create(*r.store, device, max_tokens, cache)));

    const am::KvLayout layout = model.spec().kv;
    const int n_pages = std::max(8, int((max_context + kPageTokens - 1) / kPageTokens) * max_seqs);
    r.kv.reserve(layout.size());
    if (tiered_table0) {
        r.chunks.emplace(must(am::gpu::ChunkPool::create(device, size_t(128) << 20)));
        const bool is_writer = (tp_rank == 0);
        am::KvPool t0 = must(am::KvPool::create_tiered(*r.chunks, layout[0], n_pages, n_pages, cache_blocks,
                                                       std::move(shared_host), is_writer));
        must(t0.resize_prefill_stage(n_pages, 1));
        r.kv.push_back(std::move(t0));
    } else {
        r.kv.push_back(must(am::KvPool::create(device, layout[0], n_pages)));
    }
    r.kv.push_back(must(am::KvPool::create(device, layout[1], n_pages)));
    r.stream.emplace(must(am::gpu::Stream::create(device)));

    must(model.reserve({.max_tokens = max_tokens,
                        .max_seqs = max_seqs,
                        .max_context = max_context,
                        .max_logit_rows = max_tokens,
                        .page_tokens = kPageTokens}));
    return r;
}

am::ModelRuntime rt_of(DeviceRig& r, const am::TpComm* tp = nullptr, uint64_t step_seq = 0) {
    return {.moe = &*r.moe,
            .kv = std::span<am::KvPool>(r.kv.data(), r.kv.size()),
            .states = nullptr,
            .step_seq = step_seq,
            .tp = tp};
}

} // namespace

TEST_CASE("HyV4Flash TP=1: Table 0 KV RAM tier matches VRAM KV across staged prefill and decode") {
    am::gpu::set_device(0);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_tiny_hy_v4_flash(dir, {.expert_ffn = 64});
    const am::GgufModel gguf = must(am::GgufModel::open(std::vector<std::string>{path}));

    constexpr int kPrefill = int(am::kKvTierStageMinTokens) + 12; // 140 > 128 -> exercises tier_stage_layer
    constexpr int kDecode = 12;
    constexpr int kTotal = kPrefill + kDecode;
    constexpr int64_t kMaxContext = 256;

    am::HyV4Flash m_vram = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16, 0, 1));
    am::HyV4Flash m_tier = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16, 0, 1));
    DeviceRig r_vram = make_rig(m_vram, 0, 0, 1, kPrefill, 1, kMaxContext, /*tiered_table0=*/false);
    DeviceRig r_tier = make_rig(m_tier, 0, 0, 1, kPrefill, 1, kMaxContext, /*tiered_table0=*/true);
    REQUIRE(r_tier.kv[0].is_tiered());
    REQUIRE(!r_vram.kv[0].is_tiered());

    const int vocab = m_vram.config().n_vocab;
    const int n_pages = int((kMaxContext + kPageTokens - 1) / kPageTokens);
    const auto [pv0, pv1] = r_vram.alloc_pages(n_pages);
    const auto [pt0, pt1] = r_tier.alloc_pages(n_pages);

    std::vector<int32_t> tokens(kTotal);
    for (int i = 0; i < kTotal; ++i)
        tokens[size_t(i)] = int32_t((i * 7 + 3) % vocab);
    const am::SequenceView seq_view{.id = 1, .tokens = tokens};

    // Staged prefill (T = 140 > kKvTierStageMinTokens, > top_k, > SWA window)
    {
        const std::span<const int32_t> pref(tokens.data(), kPrefill);
        HeldPlan pv(pref, 0, pv0, pv1, /*all_logits=*/false, &seq_view);
        HeldPlan pt(pref, 0, pt0, pt1, /*all_logits=*/false, &seq_view);
        const float* dv = must(m_vram.forward(pv, rt_of(r_vram), r_vram.stream->get()));
        const float* dt = must(m_tier.forward(pt, rt_of(r_tier), r_tier.stream->get()));
        const std::vector<float> lv = read_f32(dv, size_t(vocab), *r_vram.stream);
        const std::vector<float> lt = read_f32(dt, size_t(vocab), *r_tier.stream);
        const double rms = rel_rms(lt, lv);
        MESSAGE("HyV4Flash TP=1 tier prefill rel-RMS ", rms);
        CHECK(rms < 1e-3);
    }

    // Decode past prefill via tier_resolve + flat mla_attend_sparse
    for (int d = 0; d < kDecode; ++d) {
        const int pos = kPrefill + d;
        const std::span<const int32_t> tok(tokens.data() + pos, 1);
        HeldPlan pv(tok, pos, pv0, pv1, /*all_logits=*/false, &seq_view);
        HeldPlan pt(tok, pos, pt0, pt1, /*all_logits=*/false, &seq_view);
        const float* dv = must(m_vram.forward(pv, rt_of(r_vram), r_vram.stream->get()));
        const float* dt = must(m_tier.forward(pt, rt_of(r_tier), r_tier.stream->get()));
        const std::vector<float> lv = read_f32(dv, size_t(vocab), *r_vram.stream);
        const std::vector<float> lt = read_f32(dt, size_t(vocab), *r_tier.stream);
        const double rms = rel_rms(lt, lv);
        CAPTURE(pos);
        CAPTURE(rms);
        CHECK(rms < 1e-3);
    }
}

TEST_CASE("HyV4Flash TP=2: VRAM parity, CUDA-graph capture/replay, and Table 0 KV RAM tier parity") {
    if (!have_two_p2p_gpus())
        return;
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_tiny_hy_v4_flash(dir, {.expert_ffn = 64});
    const am::GgufModel gguf = must(am::GgufModel::open(std::vector<std::string>{path}));

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));

    constexpr int kMaxTokens = 32;
    constexpr int64_t kMaxContext = 128;
    constexpr int kPages = int(kMaxContext / kPageTokens);

    // ---- Test 2: TP=1 vs TP=2 logit parity (VRAM KV) ----
    {
        am::HyV4Flash ref = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16, 0, 1));
        am::HyV4Flash q0 = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16, 0, 2));
        am::HyV4Flash q1 = must(am::HyV4Flash::load(gguf, 1, kPageTokens, am::KvType::F16, 1, 2));
        must(q1.read_step_inputs_from(q0));

        CHECK(q0.dense_bytes() < ref.dense_bytes());
        CHECK(q1.dense_bytes() < ref.dense_bytes());

        DeviceRig r_ref = make_rig(ref, 0, 0, 1, kMaxTokens, 1, kMaxContext);
        DeviceRig r0 = make_rig(q0, 0, 0, 2, kMaxTokens, 1, kMaxContext);
        DeviceRig r1 = make_rig(q1, 1, 1, 2, kMaxTokens, 1, kMaxContext);
        CHECK(q0.logits_ptr() != nullptr);
        CHECK(q1.logits_ptr() == nullptr);
        comm.set_rank0_logits(q0.logits_ptr());

        const int vocab = ref.config().n_vocab;
        const int local_vocab = int(q0.weights().global.output.n_out);
        const int64_t rank1_offset = local_vocab;

        const auto [pr0, pr1] = r_ref.alloc_pages(kPages);
        const auto [p0_0, p0_1] = r0.alloc_pages(kPages);
        const auto [p1_0, p1_1] = r1.alloc_pages(kPages);

        constexpr int kTotal = 28; // > top_k (8) and > SWA window (16)
        std::vector<int32_t> tokens(kTotal);
        for (int i = 0; i < kTotal; ++i)
            tokens[size_t(i)] = int32_t((i * 5 + 3) % vocab);
        const am::SequenceView seq_view{.id = 10, .tokens = tokens};

        // 2a. Prefill 12 tokens (> top_k = 8): exercises T > 1 token-sharded mla_indexer_tp_encode/decode
        {
            constexpr int kPref = 12;
            const std::span<const int32_t> pref(tokens.data(), kPref);
            HeldPlan pr(pref, 0, pr0, pr1, /*all_logits=*/true, &seq_view);
            HeldPlan p0(pref, 0, p0_0, p0_1, /*all_logits=*/true, &seq_view);
            HeldPlan p1(pref, 0, p1_0, p1_1, /*all_logits=*/true, &seq_view);

            const am::ModelRuntime rtr = rt_of(r_ref);
            const am::ModelRuntime rt0 = rt_of(r0, &comm, 1);
            const am::ModelRuntime rt1 = rt_of(r1, &comm, 1);

            const float* dref = must(ref.forward(pr, rtr, r_ref.stream->get()));
            const std::vector<float> ref_logits = read_f32(dref, size_t(kPref * vocab), *r_ref.stream);

            const am::StepShape s0 = must(q0.prepare(p0, rt0));
            const am::StepShape s1 = must(q1.prepare(p1, rt1));
            const float* l0 = must(q0.enqueue(s0, rt0, r0.stream->get()));
            const float* l1 = must(q1.enqueue(s1, rt1, r1.stream->get()));
            q0.fence_staging(r0.stream->get());
            q1.fence_staging(r1.stream->get());
            must(q0.await_io(10s));
            must(q1.await_io(10s));

            const std::vector<float> got0 = read_f32(l0, size_t(kPref * vocab), *r0.stream);
            const std::vector<float> got1 = read_f32(l1, size_t(kPref * local_vocab), *r1.stream);
            const double rms = rel_rms(got0, ref_logits);
            MESSAGE("HyV4Flash TP=2 prefill (T=12 > top_k) rel-RMS ", rms);
            CHECK(rms < 1e-3);

            std::vector<float> ref_shard(size_t(kPref * local_vocab));
            for (int t = 0; t < kPref; ++t)
                std::copy_n(ref_logits.data() + size_t(t * vocab) + size_t(rank1_offset), size_t(local_vocab),
                            ref_shard.data() + size_t(t * local_vocab));
            CHECK(rel_rms(got1, ref_shard) < 1e-3);
        }

        // 2b. Decode from pos = 12..27 (> top_k and crossing SWA window = 16): exercises T == 1 split/pack/merge
        uint64_t step_seq = 1;
        for (int pos = 12; pos < kTotal; ++pos) {
            const std::span<const int32_t> tok(tokens.data() + pos, 1);
            HeldPlan pr(tok, pos, pr0, pr1, /*all_logits=*/false, &seq_view);
            HeldPlan p0(tok, pos, p0_0, p0_1, /*all_logits=*/false, &seq_view);
            HeldPlan p1(tok, pos, p1_0, p1_1, /*all_logits=*/false, &seq_view);

            const am::ModelRuntime rtr = rt_of(r_ref);
            ++step_seq;
            const am::ModelRuntime rt0 = rt_of(r0, &comm, step_seq);
            const am::ModelRuntime rt1 = rt_of(r1, &comm, step_seq);

            const float* dref = must(ref.forward(pr, rtr, r_ref.stream->get()));
            const std::vector<float> ref_logits = read_f32(dref, size_t(vocab), *r_ref.stream);

            const am::StepShape s0 = must(q0.prepare(p0, rt0));
            const am::StepShape s1 = must(q1.prepare(p1, rt1));
            const float* l0 = must(q0.enqueue(s0, rt0, r0.stream->get()));
            const float* l1 = must(q1.enqueue(s1, rt1, r1.stream->get()));
            q0.fence_staging(r0.stream->get());
            q1.fence_staging(r1.stream->get());
            must(q0.await_io(10s));
            must(q1.await_io(10s));

            const std::vector<float> got0 = read_f32(l0, size_t(vocab), *r0.stream);
            const std::vector<float> got1 = read_f32(l1, size_t(local_vocab), *r1.stream);
            const double rms = rel_rms(got0, ref_logits);
            CAPTURE(pos);
            CAPTURE(rms);
            CHECK(rms < 1e-3);
            std::vector<float> ref_shard(ref_logits.begin() + rank1_offset, ref_logits.end());
            CHECK(rel_rms(got1, ref_shard) < 1e-3);
        }

        // ---- Test 3: TP=2 CUDA-graph capture & replay on both ranks ----
        {
            const auto [ge0_0, ge0_1] = r0.alloc_pages(kPages);
            const auto [ge1_0, ge1_1] = r1.alloc_pages(kPages);
            std::vector<std::vector<float>> eager_logits(kTotal);

            // Eager TP=2 reference across pos 0..27 (shallow <= top_k, > top_k, > SWA window)
            for (int pos = 0; pos < kTotal; ++pos) {
                const std::span<const int32_t> tok(tokens.data() + pos, 1);
                HeldPlan p0(tok, pos, ge0_0, ge0_1, false, &seq_view);
                HeldPlan p1(tok, pos, ge1_0, ge1_1, false, &seq_view);
                ++step_seq;
                const am::ModelRuntime rt0 = rt_of(r0, &comm, step_seq);
                const am::ModelRuntime rt1 = rt_of(r1, &comm, step_seq);
                const am::StepShape s0 = must(q0.prepare(p0, rt0));
                const am::StepShape s1 = must(q1.prepare(p1, rt1));
                const float* l0 = must(q0.enqueue(s0, rt0, r0.stream->get()));
                must(q1.enqueue(s1, rt1, r1.stream->get()));
                q0.fence_staging(r0.stream->get());
                q1.fence_staging(r1.stream->get());
                must(q0.await_io(10s));
                must(q1.await_io(10s));
                eager_logits[size_t(pos)] = read_f32(l0, size_t(vocab), *r0.stream);
                r1.stream->sync();
            }

            // Capture at pos = 2 (shallow < top_k < window) with bucket max_context = kMaxContext.
            const auto [gg0_0, gg0_1] = r0.alloc_pages(kPages);
            const auto [gg1_0, gg1_1] = r1.alloc_pages(kPages);
            for (int pos = 0; pos < 2; ++pos) {
                const std::span<const int32_t> tok(tokens.data() + pos, 1);
                HeldPlan p0(tok, pos, gg0_0, gg0_1, false, &seq_view);
                HeldPlan p1(tok, pos, gg1_0, gg1_1, false, &seq_view);
                ++step_seq;
                const am::ModelRuntime rt0 = rt_of(r0, &comm, step_seq);
                const am::ModelRuntime rt1 = rt_of(r1, &comm, step_seq);
                const am::StepShape s0 = must(q0.prepare(p0, rt0));
                const am::StepShape s1 = must(q1.prepare(p1, rt1));
                must(q0.enqueue(s0, rt0, r0.stream->get()));
                must(q1.enqueue(s1, rt1, r1.stream->get()));
                q0.fence_staging(r0.stream->get());
                q1.fence_staging(r1.stream->get());
                must(q0.await_io(10s));
                must(q1.await_io(10s));
                r0.stream->sync();
                r1.stream->sync();
            }

            std::optional<am::gpu::Graph> g0;
            std::optional<am::gpu::Graph> g1;
            {
                const std::span<const int32_t> tok(tokens.data() + 2, 1);
                HeldPlan p0(tok, 2, gg0_0, gg0_1, false, &seq_view);
                HeldPlan p1(tok, 2, gg1_0, gg1_1, false, &seq_view);
                ++step_seq;
                const am::ModelRuntime rt0 = rt_of(r0, &comm, step_seq);
                const am::ModelRuntime rt1 = rt_of(r1, &comm, step_seq);
                const am::StepShape s0 = must(q0.prepare(p0, rt0));
                const am::StepShape s1 = must(q1.prepare(p1, rt1));
                am::StepShape cs0 = s0;
                am::StepShape cs1 = s1;
                cs0.max_context = kMaxContext;
                cs1.max_context = kMaxContext;

                am::gpu::set_device(0);
                am::gpu::Graph::begin_capture(*r0.stream);
                must(q0.enqueue(cs0, rt0, r0.stream->get()));
                g0.emplace(must(am::gpu::Graph::end_capture(*r0.stream)));

                am::gpu::set_device(1);
                am::gpu::Graph::begin_capture(*r1.stream);
                must(q1.enqueue(cs1, rt1, r1.stream->get()));
                g1.emplace(must(am::gpu::Graph::end_capture(*r1.stream)));

                g0->launch(*r0.stream, step_seq);
                g1->launch(*r1.stream, step_seq);
                q0.fence_staging(r0.stream->get());
                q1.fence_staging(r1.stream->get());
                must(q0.await_io(10s));
                must(q1.await_io(10s));
                const std::vector<float> got = read_f32(q0.logits_ptr(), size_t(vocab), *r0.stream);
                r1.stream->sync();
                CHECK(rel_rms(got, eager_logits[2]) < 1e-3);
            }

            // Replay both graphs across pos 3..kTotal-1 (crossing top_k = 8 and SWA window = 16).
            for (int pos = 3; pos < kTotal; ++pos) {
                const std::span<const int32_t> tok(tokens.data() + pos, 1);
                HeldPlan p0(tok, pos, gg0_0, gg0_1, false, &seq_view);
                HeldPlan p1(tok, pos, gg1_0, gg1_1, false, &seq_view);
                ++step_seq;
                const am::ModelRuntime rt0 = rt_of(r0, &comm, step_seq);
                const am::ModelRuntime rt1 = rt_of(r1, &comm, step_seq);
                (void)must(q0.prepare(p0, rt0));
                (void)must(q1.prepare(p1, rt1));
                g0->launch(*r0.stream, step_seq);
                g1->launch(*r1.stream, step_seq);
                q0.fence_staging(r0.stream->get());
                q1.fence_staging(r1.stream->get());
                must(q0.await_io(10s));
                must(q1.await_io(10s));
                const std::vector<float> got = read_f32(q0.logits_ptr(), size_t(vocab), *r0.stream);
                r1.stream->sync();
                const double rms = rel_rms(got, eager_logits[size_t(pos)]);
                CAPTURE(pos);
                CAPTURE(rms);
                CHECK(rms < 1e-3);
            }
        }
    }

    // ---- Test 4: TP=2 Table 0 KV RAM tier parity (shared replicated KvSlabTable + barrier) ----
    {
        constexpr int kPrefill = int(am::kKvTierStageMinTokens) + 12; // 140
        constexpr int kDecode = 10;
        constexpr int kTotal = kPrefill + kDecode;
        constexpr int64_t kTierCtx = 256;
        constexpr int kTierPages = int(kTierCtx / kPageTokens);

        am::HyV4Flash v0 = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16, 0, 2));
        am::HyV4Flash v1 = must(am::HyV4Flash::load(gguf, 1, kPageTokens, am::KvType::F16, 1, 2));
        must(v1.read_step_inputs_from(v0));
        DeviceRig rv0 = make_rig(v0, 0, 0, 2, kPrefill, 1, kTierCtx, /*tiered_table0=*/false);
        DeviceRig rv1 = make_rig(v1, 1, 1, 2, kPrefill, 1, kTierCtx, /*tiered_table0=*/false);

        am::HyV4Flash t0 = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16, 0, 2));
        am::HyV4Flash t1 = must(am::HyV4Flash::load(gguf, 1, kPageTokens, am::KvType::F16, 1, 2));
        must(t1.read_step_inputs_from(t0));

        const am::KvGeometry& g0 = t0.spec().kv[0];
        const int tier_pool_pages = std::max(8, kTierPages);
        auto shared_host =
            must(am::KvSlabTable::create(am::KvPool::kv_page_stride_bytes(g0), tier_pool_pages, tier_pool_pages));
        DeviceRig rt_rig0 = make_rig(t0, 0, 0, 2, kPrefill, 1, kTierCtx, /*tiered_table0=*/true, shared_host);
        DeviceRig rt_rig1 = make_rig(t1, 1, 1, 2, kPrefill, 1, kTierCtx, /*tiered_table0=*/true, shared_host);
        REQUIRE(rt_rig0.kv[0].is_tiered());
        REQUIRE(rt_rig1.kv[0].is_tiered());
        REQUIRE(rt_rig0.kv[0].is_host_writer());
        REQUIRE(!rt_rig1.kv[0].is_host_writer());
        REQUIRE(rt_rig0.kv[0].tier_host_id() == rt_rig1.kv[0].tier_host_id());

        const int vocab = v0.config().n_vocab;
        std::vector<int32_t> tokens(kTotal);
        for (int i = 0; i < kTotal; ++i)
            tokens[size_t(i)] = int32_t((i * 11 + 1) % vocab);
        const am::SequenceView seq_view{.id = 77, .tokens = tokens};

        const auto [pv0_0, pv0_1] = rv0.alloc_pages(kTierPages);
        const auto [pv1_0, pv1_1] = rv1.alloc_pages(kTierPages);
        const auto [pt0_0, pt0_1] = rt_rig0.alloc_pages(kTierPages);
        const auto [pt1_0, pt1_1] = rt_rig1.alloc_pages(kTierPages);

        uint64_t seq = 0;
        const auto run_pair = [&](am::HyV4Flash& m0, am::HyV4Flash& m1, DeviceRig& d0, DeviceRig& d1,
                                  std::span<const int32_t> toks, int64_t pos, std::span<const int32_t> pg0_0,
                                  std::span<const int32_t> pg0_1, std::span<const int32_t> pg1_0,
                                  std::span<const int32_t> pg1_1) {
            comm.set_rank0_logits(m0.logits_ptr());
            HeldPlan p0(toks, pos, pg0_0, pg0_1, false, &seq_view);
            HeldPlan p1(toks, pos, pg1_0, pg1_1, false, &seq_view);
            ++seq;
            const am::ModelRuntime r0 = rt_of(d0, &comm, seq);
            const am::ModelRuntime r1 = rt_of(d1, &comm, seq);
            const am::StepShape s0 = must(m0.prepare(p0, r0));
            const am::StepShape s1 = must(m1.prepare(p1, r1));
            const float* l0 = must(m0.enqueue(s0, r0, d0.stream->get()));
            must(m1.enqueue(s1, r1, d1.stream->get()));
            m0.fence_staging(d0.stream->get());
            m1.fence_staging(d1.stream->get());
            must(m0.await_io(10s));
            must(m1.await_io(10s));
            std::vector<float> out = read_f32(l0, size_t(vocab), *d0.stream);
            d1.stream->sync();
            return out;
        };

        // Staged prefill (T = 140 > kKvTierStageMinTokens)
        {
            const std::span<const int32_t> pref(tokens.data(), kPrefill);
            const std::vector<float> lv = run_pair(v0, v1, rv0, rv1, pref, 0, pv0_0, pv0_1, pv1_0, pv1_1);
            const std::vector<float> lt = run_pair(t0, t1, rt_rig0, rt_rig1, pref, 0, pt0_0, pt0_1, pt1_0, pt1_1);
            const double rms = rel_rms(lt, lv);
            MESSAGE("HyV4Flash TP=2 tier prefill rel-RMS ", rms);
            CHECK(rms < 1e-3);
        }

        // Decode steps (tier_resolve + flat mla_attend_sparse + TpComm::barrier)
        for (int d = 0; d < kDecode; ++d) {
            const int pos = kPrefill + d;
            const std::span<const int32_t> tok(tokens.data() + pos, 1);
            const std::vector<float> lv = run_pair(v0, v1, rv0, rv1, tok, pos, pv0_0, pv0_1, pv1_0, pv1_1);
            const std::vector<float> lt = run_pair(t0, t1, rt_rig0, rt_rig1, tok, pos, pt0_0, pt0_1, pt1_0, pt1_1);
            const double rms = rel_rms(lt, lv);
            CAPTURE(pos);
            CAPTURE(rms);
            CHECK(rms < 1e-3);
        }
    }
}
