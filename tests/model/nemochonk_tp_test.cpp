// 2-GPU tensor-parallel forward parity for the tiny NemoChonk model: every block kind, the sharded LM head,
// local GDP state/KV geometry, and the inline MTP block, plus iteration-order-changed logits against 1 GPU.
#include "../gpu/gpu_test.h"
#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/sampler.h"
#include "model/nemochonk/mtp_draft.h"
#include "model/nemochonk/nemochonk.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/p2p.h"
#include "runtime/state_slots.h"
#include "tiny_nemochonk.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <doctest.h>
#include <optional>
#include <string>
#include <vector>

using am::test::must;

namespace {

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
    return r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
}

std::vector<float> read_f32(const float* dev, size_t n, const am::gpu::Stream& stream) {
    std::vector<float> out(n);
    am::gpu::copy_async(out.data(), dev, n * sizeof(float), stream);
    stream.sync();
    return out;
}

struct HeldPlan {
    std::vector<int32_t> page;
    std::array<std::span<const int32_t>, 1> table{};
    am::StepPlan plan;

    HeldPlan(std::span<const int32_t> tokens, int slot, int64_t start_pos, int64_t start_tok, int32_t pg,
             bool all_logits) {
        page = {pg};
        table[0] = page;
        plan.tokens = tokens;
        plan.seqs = {{.state_slot = slot,
                      .first_token = 0,
                      .n_tokens = int(tokens.size()),
                      .start_pos = start_pos,
                      .start_tok = start_tok,
                      .kv_pages = table}};
        plan.all_logits = all_logits;
    }
    HeldPlan(HeldPlan&& o) noexcept : page(std::move(o.page)), plan(std::move(o.plan)) {
        table[0] = page;
        plan.seqs[0].kv_pages = table;
    }
    HeldPlan(const HeldPlan&) = delete;
    HeldPlan& operator=(const HeldPlan&) = delete;
    operator const am::StepPlan&() const { return plan; }
};

struct DeviceRig {
    std::optional<am::ExpertStore> store;
    std::optional<am::gpu::ChunkPool> pool;
    std::optional<am::MoeExecutor> moe;
    std::optional<am::KvPool> kv;
    std::optional<am::StateSlots> states;
    std::optional<am::gpu::Stream> stream;
};

DeviceRig make_rig(am::Nemochonk& model, int device, int tp_rank, int tp_size, int max_tokens, int max_seqs,
                   bool with_mtp, bool stream_prefill = false, int64_t max_context = 256) {
    DeviceRig r;
    const am::CpuInfo cpu = am::detect_cpu();
    const uint64_t ram = am::test::default_ram_budget();
    r.store.emplace(must(am::ExpertStore::load(model.moe_layers(), cpu, ram, tp_rank, tp_size)));
    const size_t cache = am::MoeExecutor::cache_floor_bytes(*r.store);
    if (stream_prefill) {
        r.pool.emplace(must(am::gpu::ChunkPool::create(device, size_t(128) << 20)));
        r.moe.emplace(must(am::MoeExecutor::create(*r.store, *r.pool, /*max_decode_tokens=*/8, cache, cache,
                                                   max_tokens)));
        must(r.moe->resize_prefill(std::min(max_tokens, 4096), /*need_stream_buf=*/true));
    } else {
        r.moe.emplace(must(am::MoeExecutor::create(*r.store, device, max_tokens, cache)));
    }
    const int pages = std::max(16, int((max_context + 63) / 64));
    r.kv.emplace(must(am::KvPool::create(device, model.config().kv_geometry(64, with_mtp, am::KvType::F16), pages)));
    r.states.emplace(must(am::StateSlots::create(device, model.config().state_layout(), max_seqs * 2)));
    r.stream.emplace(must(am::gpu::Stream::create(device)));
    must(model.reserve({.max_tokens = max_tokens,
                        .max_seqs = max_seqs,
                        .max_context = max_context,
                        .max_logit_rows = max_tokens,
                        .page_tokens = 64}));
    return r;
}

am::ModelRuntime rt_of(DeviceRig& r, const am::TpComm* tp = nullptr) {
    return {.moe = &*r.moe, .kv = std::span(&*r.kv, 1), .states = &*r.states, .tp = tp};
}

} // namespace

TEST_CASE("NemoChonk TP=2 matches 1-GPU text forward and reduces per-rank dense/state memory") {
    if (!have_two_p2p_gpus())
        return;
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path =
        am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true,
                                               /*index_top_k=*/4);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    am::Nemochonk ref = must(am::Nemochonk::load(gguf, 0, 0, 1, /*load_mtp=*/false));
    const am::NemochonkConfig rc = ref.config();
    DeviceRig rig_ref = make_rig(ref, 0, 0, 1, 16, 2, false);

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));
    am::Nemochonk q0 = must(am::Nemochonk::load(gguf, 0, 0, 2, /*load_mtp=*/false));
    am::Nemochonk q1 = must(am::Nemochonk::load(gguf, 1, 1, 2, /*load_mtp=*/false));

    // Local config dimensions and smaller per-rank dense/state memory.
    CHECK(q0.config().n_embd == rc.n_embd);
    CHECK(q0.config().n_stream == rc.n_stream);
    CHECK(q0.config().n_head == rc.n_head / 2);
    CHECK(q0.config().ssm_n_k_head == rc.ssm_n_k_head / 2);
    CHECK(q0.config().ssm_n_v_head == rc.ssm_n_v_head / 2);
    CHECK(q0.config().ssm_inner == rc.ssm_inner / 2);
    CHECK(q0.config().dense_ffn == rc.dense_ffn / 2);
    CHECK(q0.config().expert_ffn == rc.expert_ffn / 2);
    CHECK(q0.config().moe_latent == rc.moe_latent);
    CHECK(q0.config().index_n_head == rc.index_n_head);
    CHECK(q1.config().n_head == q0.config().n_head);
    CHECK(q0.config().state_bytes_per_slot() < rc.state_bytes_per_slot());
    CHECK(q0.config().state_bytes_per_slot() * 2 == rc.state_bytes_per_slot());
    CHECK(q0.dense_bytes() < ref.dense_bytes());
    CHECK(q1.dense_bytes() < ref.dense_bytes());
    CHECK(q0.spec().state == q0.config().state_layout());
    const am::KvGeometry kv_ref = rc.kv_geometry(64, false, am::KvType::F16);
    const am::KvGeometry kv_tp = q0.config().kv_geometry(64, false, am::KvType::F16);
    CHECK(kv_tp.groups.size() == kv_ref.groups.size());
    CHECK(kv_tp.groups[0].n_kv_heads == kv_ref.groups[0].n_kv_heads);
    CHECK(kv_tp.groups[0].n_layers == kv_ref.groups[0].n_layers);
    CHECK(kv_tp.groups[0].head_dim == kv_ref.groups[0].head_dim);

    DeviceRig rig0 = make_rig(q0, 0, 0, 2, 16, 2, false);
    DeviceRig rig1 = make_rig(q1, 1, 1, 2, 16, 2, false);
    comm.set_rank0_logits(q0.logits_ptr());
    CHECK(q0.logits_ptr() != nullptr);
    CHECK(q1.logits_ptr() == nullptr);
    const am::ModelRuntime rtr = rt_of(rig_ref);
    const am::ModelRuntime rt0 = rt_of(rig0, &comm);
    const am::ModelRuntime rt1 = rt_of(rig1, &comm);

    const int32_t page_ref = rig_ref.kv->allocate();
    const int32_t page0 = rig0.kv->allocate();
    const int32_t page1 = rig1.kv->allocate();
    const int slot_ref = rig_ref.states->allocate();
    const int slot0 = rig0.states->allocate();
    const int slot1 = rig1.states->allocate();
    rig_ref.states->reset(slot_ref, *rig_ref.stream);
    rig0.states->reset(slot0, *rig0.stream);
    rig1.states->reset(slot1, *rig1.stream);

    const int vocab = rc.n_vocab;
    const int local_vocab = int(q0.weights().global.output.n_out);
    // Rank 0's vocab slice is [0, local_vocab), rank 1's is [local_vocab, 2 * local_vocab) for even tiny vocab.
    const int64_t rank1_offset = local_vocab;

    std::vector<int32_t> tokens(8);
    for (size_t i = 0; i < tokens.size(); ++i)
        tokens[i] = int32_t((i * 5 + 3) % vocab);

    // Prefill 8 tokens with all logits: compare rank 0's full rows and rank 1's local shard.
    {
        HeldPlan pr(tokens, slot_ref, 0, 0, page_ref, true);
        const float* ref_dev = must(ref.forward(pr.plan, rtr, rig_ref.stream->get()));
        const std::vector<float> ref_logits = read_f32(ref_dev, size_t(tokens.size() * vocab), *rig_ref.stream);

        HeldPlan p0(tokens, slot0, 0, 0, page0, true);
        HeldPlan p1(tokens, slot1, 0, 0, page1, true);
        const am::StepShape s0 = must(q0.prepare(p0.plan, rt0));
        const am::StepShape s1 = must(q1.prepare(p1.plan, rt1));
        const float* l0 = must(q0.enqueue(s0, rt0, rig0.stream->get()));
        const float* l1 = must(q1.enqueue(s1, rt1, rig1.stream->get()));
        q0.fence_staging(rig0.stream->get());
        q1.fence_staging(rig1.stream->get());
        const std::vector<float> got0 = read_f32(l0, size_t(tokens.size() * vocab), *rig0.stream);
        const std::vector<float> got1 = read_f32(l1, size_t(tokens.size() * local_vocab), *rig1.stream);
        const double rms = rel_rms(got0, ref_logits);
        MESSAGE("NemoChonk TP=2 prefill rel-RMS ", rms);
        CHECK(rms < 1e-3);
        std::vector<float> ref_shard(size_t(tokens.size() * local_vocab));
        for (size_t t = 0; t < tokens.size(); ++t)
            std::copy_n(ref_logits.data() + t * size_t(vocab) + size_t(rank1_offset), size_t(local_vocab),
                        ref_shard.data() + t * size_t(local_vocab));
        CHECK(rel_rms(got1, ref_shard) < 1e-3);
    }

    // One-token decode after the prefill: full logits parity.
    {
        const std::vector<int32_t> next{tokens[0]};
        HeldPlan pr(next, slot_ref, int64_t(tokens.size()), int64_t(tokens.size()), page_ref, false);
        const float* ref_dev = must(ref.forward(pr.plan, rtr, rig_ref.stream->get()));
        const std::vector<float> ref_logits = read_f32(ref_dev, size_t(vocab), *rig_ref.stream);

        HeldPlan p0(next, slot0, int64_t(tokens.size()), int64_t(tokens.size()), page0, false);
        HeldPlan p1(next, slot1, int64_t(tokens.size()), int64_t(tokens.size()), page1, false);
        const am::StepShape s0 = must(q0.prepare(p0.plan, rt0));
        const am::StepShape s1 = must(q1.prepare(p1.plan, rt1));
        const float* l0 = must(q0.enqueue(s0, rt0, rig0.stream->get()));
        const float* l1 = must(q1.enqueue(s1, rt1, rig1.stream->get()));
        q0.fence_staging(rig0.stream->get());
        q1.fence_staging(rig1.stream->get());
        const std::vector<float> got = read_f32(l0, size_t(vocab), *rig0.stream);
        const std::vector<float> got1 = read_f32(l1, size_t(local_vocab), *rig1.stream);
        const double rms = rel_rms(got, ref_logits);
        MESSAGE("NemoChonk TP=2 decode rel-RMS ", rms);
        CHECK(rms < 1e-3);
        std::vector<float> ref_shard(ref_logits.begin() + rank1_offset, ref_logits.end());
        CHECK(rel_rms(got1, ref_shard) < 1e-3);
    }

    // Short TP prefill whose whole context fits top_k takes the local causal fast path (no exchange) on both ranks.
    {
        const std::vector<int32_t> short_tokens(tokens.begin(), tokens.begin() + 3);
        rig_ref.states->reset(slot_ref, *rig_ref.stream);
        rig0.states->reset(slot0, *rig0.stream);
        rig1.states->reset(slot1, *rig1.stream);
        HeldPlan pr(short_tokens, slot_ref, 0, 0, page_ref, true);
        const float* ref_dev = must(ref.forward(pr.plan, rtr, rig_ref.stream->get()));
        const std::vector<float> ref_logits = read_f32(ref_dev, size_t(short_tokens.size() * vocab), *rig_ref.stream);

        HeldPlan p0(short_tokens, slot0, 0, 0, page0, true);
        HeldPlan p1(short_tokens, slot1, 0, 0, page1, true);
        const am::StepShape s0 = must(q0.prepare(p0.plan, rt0));
        const am::StepShape s1 = must(q1.prepare(p1.plan, rt1));
        const float* l0 = must(q0.enqueue(s0, rt0, rig0.stream->get()));
        const float* l1 = must(q1.enqueue(s1, rt1, rig1.stream->get()));
        q0.fence_staging(rig0.stream->get());
        q1.fence_staging(rig1.stream->get());
        const std::vector<float> got0 = read_f32(l0, size_t(short_tokens.size() * vocab), *rig0.stream);
        const std::vector<float> got1 = read_f32(l1, size_t(short_tokens.size() * local_vocab), *rig1.stream);
        const double rms = rel_rms(got0, ref_logits);
        MESSAGE("NemoChonk TP=2 short-prefill rel-RMS ", rms);
        CHECK(rms < 1e-3);
        std::vector<float> ref_shard(size_t(short_tokens.size() * local_vocab));
        for (size_t t = 0; t < short_tokens.size(); ++t)
            std::copy_n(ref_logits.data() + t * size_t(vocab) + size_t(rank1_offset), size_t(local_vocab),
                        ref_shard.data() + t * size_t(local_vocab));
        CHECK(rel_rms(got1, ref_shard) < 1e-3);
    }
}

TEST_CASE("NemoChonk TP=2 span prefill matches 1-GPU span logits") {
    if (!have_two_p2p_gpus())
        return;
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path =
        am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true,
                                               /*index_top_k=*/4);
    const am::GgufModel gguf = must(am::GgufModel::open(std::vector<std::string>{path}));
    constexpr int64_t kT = 4130;
    constexpr int64_t kContext = 8192;
    am::Nemochonk ref = must(am::Nemochonk::load(gguf, 0, 0, 1, /*load_mtp=*/false));
    const am::NemochonkConfig rc = ref.config();
    DeviceRig rig_ref = make_rig(ref, 0, 0, 1, int(kT), 2, false, /*stream_prefill=*/true, kContext);
    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));
    am::Nemochonk q0 = must(am::Nemochonk::load(gguf, 0, 0, 2, /*load_mtp=*/false));
    am::Nemochonk q1 = must(am::Nemochonk::load(gguf, 1, 1, 2, /*load_mtp=*/false));
    DeviceRig rig0 = make_rig(q0, 0, 0, 2, int(kT), 2, false, /*stream_prefill=*/true, kContext);
    DeviceRig rig1 = make_rig(q1, 1, 1, 2, int(kT), 2, false, /*stream_prefill=*/true, kContext);
    comm.set_rank0_logits(q0.logits_ptr());
    const am::ModelRuntime rtr = rt_of(rig_ref);
    const am::ModelRuntime rt0 = rt_of(rig0, &comm);
    const am::ModelRuntime rt1 = rt_of(rig1, &comm);

    std::vector<int32_t> tokens(static_cast<size_t>(kT), 0);
    for (int64_t i = 0; i < kT; ++i)
        tokens[size_t(i)] = int32_t((i * 7 + 3) % rc.n_vocab);
    const int n_pages = int((kT + 63) / 64);
    auto alloc_pages = [&](DeviceRig& rig) {
        std::vector<int32_t> pages(static_cast<size_t>(n_pages), 0);
        for (int i = 0; i < n_pages; ++i)
            pages[size_t(i)] = rig.kv->allocate();
        return pages;
    };
    std::vector<int32_t> pages_ref = alloc_pages(rig_ref);
    std::vector<int32_t> pages0 = alloc_pages(rig0);
    std::vector<int32_t> pages1 = alloc_pages(rig1);
    const int slot_ref = rig_ref.states->allocate();
    const int slot0 = rig0.states->allocate();
    const int slot1 = rig1.states->allocate();
    rig_ref.states->reset(slot_ref, *rig_ref.stream);
    rig0.states->reset(slot0, *rig0.stream);
    rig1.states->reset(slot1, *rig1.stream);
    std::array<std::span<const int32_t>, 1> table_ref{std::span<const int32_t>(pages_ref)};
    std::array<std::span<const int32_t>, 1> table0{std::span<const int32_t>(pages0)};
    std::array<std::span<const int32_t>, 1> table1{std::span<const int32_t>(pages1)};
    am::StepPlan pr;
    pr.tokens = tokens;
    pr.seqs = {{.state_slot = slot_ref,
                .first_token = 0,
                .n_tokens = int(kT),
                .start_pos = 0,
                .start_tok = 0,
                .kv_pages = am::KvPageTables(table_ref.data(), 1)}};
    const float* ref_dev = must(ref.forward(pr, rtr, rig_ref.stream->get()));
    const std::vector<float> ref_logits = read_f32(ref_dev, size_t(rc.n_vocab), *rig_ref.stream);

    am::StepPlan p0 = pr;
    p0.seqs[0].state_slot = slot0;
    p0.seqs[0].kv_pages = am::KvPageTables(table0.data(), 1);
    am::StepPlan p1 = pr;
    p1.seqs[0].state_slot = slot1;
    p1.seqs[0].kv_pages = am::KvPageTables(table1.data(), 1);
    const am::StepShape s0 = must(q0.prepare(p0, rt0));
    const am::StepShape s1 = must(q1.prepare(p1, rt1));
    const float* l0 = must(q0.enqueue(s0, rt0, rig0.stream->get()));
    const float* l1 = must(q1.enqueue(s1, rt1, rig1.stream->get()));
    q0.fence_staging(rig0.stream->get());
    q1.fence_staging(rig1.stream->get());
    const std::vector<float> got0 = read_f32(l0, size_t(rc.n_vocab), *rig0.stream);
    const int local_vocab = int(q0.weights().global.output.n_out);
    const std::vector<float> got1 = read_f32(l1, size_t(local_vocab), *rig1.stream);
    const double rms = rel_rms(got0, ref_logits);
    MESSAGE("NemoChonk TP=2 span rel-RMS ", rms);
    CHECK(rms < 1e-3);
    std::vector<float> ref_shard(ref_logits.begin() + local_vocab, ref_logits.end());
    CHECK(rel_rms(got1, ref_shard) < 1e-3);
}

TEST_CASE("NemoChonk TP=2 matches 1-GPU inline MTP forward") {
    if (!have_two_p2p_gpus())
        return;
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/true, /*mtp_pre_norm=*/true,
                                                                    /*all_f32=*/true, /*index_top_k=*/4);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    am::Nemochonk ref = must(am::Nemochonk::load(gguf, 0, 0, 1, /*load_mtp=*/true));
    const am::NemochonkConfig rc = ref.config();
    DeviceRig rig_ref = make_rig(ref, 0, 0, 1, 16, 2, true);

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));
    am::Nemochonk q0 = must(am::Nemochonk::load(gguf, 0, 0, 2, /*load_mtp=*/true));
    am::Nemochonk q1 = must(am::Nemochonk::load(gguf, 1, 1, 2, /*load_mtp=*/true));
    REQUIRE(q0.has_mtp());
    REQUIRE(q1.has_mtp());
    CHECK(q0.moe_layers().size() == ref.moe_layers().size());

    DeviceRig rig0 = make_rig(q0, 0, 0, 2, 16, 2, true);
    DeviceRig rig1 = make_rig(q1, 1, 1, 2, 16, 2, true);
    comm.set_rank0_logits(q0.logits_ptr());
    const am::ModelRuntime rtr = rt_of(rig_ref);
    const am::ModelRuntime rt0 = rt_of(rig0, &comm);
    const am::ModelRuntime rt1 = rt_of(rig1, &comm);

    const int32_t page_ref = rig_ref.kv->allocate();
    const int32_t page0 = rig0.kv->allocate();
    const int32_t page1 = rig1.kv->allocate();
    const int slot_ref = rig_ref.states->allocate();
    const int slot0 = rig0.states->allocate();
    const int slot1 = rig1.states->allocate();
    rig_ref.states->reset(slot_ref, *rig_ref.stream);
    rig0.states->reset(slot0, *rig0.stream);
    rig1.states->reset(slot1, *rig1.stream);

    const int T = 5;
    std::vector<int32_t> tokens(T);
    for (int i = 0; i < T; ++i)
        tokens[size_t(i)] = int32_t((i * 7 + 2) % rc.n_vocab);
    HeldPlan pr(tokens, slot_ref, 0, 0, page_ref, false);
    must(ref.forward(pr.plan, rtr, rig_ref.stream->get()));
    HeldPlan p0(tokens, slot0, 0, 0, page0, false);
    HeldPlan p1(tokens, slot1, 0, 0, page1, false);
    const am::StepShape ts0 = must(q0.prepare(p0.plan, rt0));
    const am::StepShape ts1 = must(q1.prepare(p1.plan, rt1));
    must(q0.enqueue(ts0, rt0, rig0.stream->get()));
    must(q1.enqueue(ts1, rt1, rig1.stream->get()));
    q0.fence_staging(rig0.stream->get());
    q1.fence_staging(rig1.stream->get());
    rig0.stream->sync();
    rig1.stream->sync();

    const int64_t E = rc.n_embd;
    const std::vector<int32_t> next{tokens[0]};
    HeldPlan mp_ref(next, slot_ref, T, T, page_ref, false);
    HeldPlan mp0(next, slot0, T, T, page0, false);
    HeldPlan mp1(next, slot1, T, T, page1, false);
    auto h_ref_buf = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto h0_buf = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto h1_buf = must(am::gpu::DeviceBuffer::create(1, size_t(E) * sizeof(float)));

    const float* l_ref = must(ref.mtp_forward(mp_ref.plan, ref.h_nextn_ptr() + int64_t(T - 1) * E, rtr,
                                              rig_ref.stream->get(), true, static_cast<float*>(h_ref_buf.data())));
    const std::vector<float> ref_logits = read_f32(l_ref, size_t(rc.n_vocab), *rig_ref.stream);
    const std::vector<float> ref_h = read_f32(static_cast<const float*>(h_ref_buf.data()), size_t(E), *rig_ref.stream);

    // Both ranks run the MTP block: rank 0's gather waits for rank 1's vocab slice, so enqueue both before syncing.
    const float* l0 = must(q0.mtp_forward(mp0.plan, q0.h_nextn_ptr() + int64_t(T - 1) * E, rt0, rig0.stream->get(),
                                          true, static_cast<float*>(h0_buf.data())));
    const float* l1 = must(q1.mtp_forward(mp1.plan, q1.h_nextn_ptr() + int64_t(T - 1) * E, rt1, rig1.stream->get(),
                                          true, static_cast<float*>(h1_buf.data())));
    const std::vector<float> got_logits = read_f32(l0, size_t(rc.n_vocab), *rig0.stream);
    const std::vector<float> got_h = read_f32(static_cast<const float*>(h0_buf.data()), size_t(E), *rig0.stream);
    const int local_vocab = int(q0.weights().global.output.n_out);
    const std::vector<float> got_local = read_f32(l1, size_t(local_vocab), *rig1.stream);
    const std::vector<float> got_h1 = read_f32(static_cast<const float*>(h1_buf.data()), size_t(E), *rig1.stream);
    const double logits_rms = rel_rms(got_logits, ref_logits);
    const double h_rms = rel_rms(got_h, ref_h);
    MESSAGE("NemoChonk TP=2 MTP logits rel-RMS ", logits_rms, ", h rel-RMS ", h_rms);
    CHECK(logits_rms < 1e-3);
    CHECK(h_rms < 1e-3);
    CHECK(rel_rms(got_h1, ref_h) < 1e-3);
    std::vector<float> ref_shard(ref_logits.begin() + local_vocab, ref_logits.end());
    CHECK(rel_rms(got_local, ref_shard) < 1e-3);
}

TEST_CASE("NemoChonk TP=2 shards nextn.output.weight and runs graphed MtpDraft bit-exactly") {
    if (!have_two_p2p_gpus())
        return;
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string target_path =
        am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true,
                                               /*index_top_k=*/4);
    const std::string draft_path = am::test::write_forward_tiny_nemochonk(
        dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true,
        /*index_top_k=*/4, /*mtp_only=*/true, /*draft_shared_tensors=*/true, /*q8_output=*/true);
    const am::GgufModel target_gguf = must(am::GgufModel::open(std::vector<std::string>{target_path}));
    const am::GgufModel draft_gguf = must(am::GgufModel::open(std::vector<std::string>{draft_path}));

    am::Nemochonk ref = must(am::Nemochonk::load(target_gguf, 0, 0, 1, /*load_mtp=*/true, 64, am::KvType::F16,
                                                 &draft_gguf));
    const am::NemochonkConfig rc = ref.config();
    DeviceRig rig_ref = make_rig(ref, 0, 0, 1, 16, 2, true);

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));
    am::Nemochonk q0 = must(am::Nemochonk::load(target_gguf, 0, 0, 2, /*load_mtp=*/true, 64, am::KvType::F16,
                                                &draft_gguf));
    am::Nemochonk q1 = must(am::Nemochonk::load(target_gguf, 1, 1, 2, /*load_mtp=*/true, 64, am::KvType::F16,
                                                &draft_gguf));
    REQUIRE(q0.weights().mtp.output.tensor != nullptr);
    REQUIRE(q1.weights().mtp.output.tensor != nullptr);
    CHECK(q0.weights().mtp.output.n_out == q0.weights().global.output.n_out);
    CHECK(q1.weights().mtp.output.n_out == q1.weights().global.output.n_out);
    CHECK(q0.weights().mtp.output.tensor->type == am::QuantType::Q8_0);
    CHECK(q0.weights().global.output.tensor->type == am::QuantType::F32);

    DeviceRig rig0 = make_rig(q0, 0, 0, 2, 16, 2, true);
    DeviceRig rig1 = make_rig(q1, 1, 1, 2, 16, 2, true);
    comm.set_rank0_logits(q0.logits_ptr());
    const am::ModelRuntime rtr = rt_of(rig_ref);
    const am::ModelRuntime rt0 = rt_of(rig0, &comm);
    const am::ModelRuntime rt1 = rt_of(rig1, &comm);
    const std::array<am::ModelRuntime, 2> tp_rts{rt0, rt1};

    const int32_t page_ref = rig_ref.kv->allocate();
    const int32_t page0 = rig0.kv->allocate();
    const int32_t page1 = rig1.kv->allocate();
    const int slot_ref = rig_ref.states->allocate();
    const int slot0 = rig0.states->allocate();
    const int slot1 = rig1.states->allocate();
    rig_ref.states->reset(slot_ref, *rig_ref.stream);
    rig0.states->reset(slot0, *rig0.stream);
    rig1.states->reset(slot1, *rig1.stream);

    const std::vector<int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t E = rc.n_embd;
    const int64_t V = rc.n_vocab;
    const int n_cand = std::min(am::kernels::kDraftCandidates, int(V));

    // Prefill 4 tokens on TP=1 and TP=2, then compare sharded nextn.output.weight MTP forward parity.
    const std::span<const int32_t> prefill_toks = std::span<const int32_t>(tokens).first(4);
    const std::span<const int32_t> next_tok = std::span<const int32_t>(tokens).subspan(4, 1);
    HeldPlan pr(prefill_toks, slot_ref, 0, 0, page_ref, false);
    HeldPlan p0(prefill_toks, slot0, 0, 0, page0, false);
    HeldPlan p1(prefill_toks, slot1, 0, 0, page1, false);
    must(ref.forward(pr.plan, rtr, rig_ref.stream->get()));
    const am::StepShape s0 = must(q0.prepare(p0.plan, rt0));
    const am::StepShape s1 = must(q1.prepare(p1.plan, rt1));
    must(q0.enqueue(s0, rt0, rig0.stream->get()));
    must(q1.enqueue(s1, rt1, rig1.stream->get()));
    q0.fence_staging(rig0.stream->get());
    q1.fence_staging(rig1.stream->get());
    rig_ref.stream->sync();
    rig0.stream->sync();
    rig1.stream->sync();

    auto h_ref_in = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto h0_in = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto h1_in = must(am::gpu::DeviceBuffer::create(1, size_t(E) * sizeof(float)));
    am::gpu::copy_async(h_ref_in.data(), ref.h_nextn_ptr() + 3 * E, size_t(E) * sizeof(float), *rig_ref.stream);
    am::gpu::copy_async(h0_in.data(), q0.h_nextn_ptr() + 3 * E, size_t(E) * sizeof(float), *rig0.stream);
    am::gpu::copy_async(h1_in.data(), q1.h_nextn_ptr() + 3 * E, size_t(E) * sizeof(float), *rig1.stream);
    rig_ref.stream->sync();
    rig0.stream->sync();
    rig1.stream->sync();

    HeldPlan mp_ref(next_tok, slot_ref, 4, 4, page_ref, false);
    HeldPlan mp0(next_tok, slot0, 4, 4, page0, false);
    HeldPlan mp1(next_tok, slot1, 4, 4, page1, false);
    const float* l_ref = must(
        ref.mtp_forward(mp_ref.plan, static_cast<const float*>(h_ref_in.data()), rtr, rig_ref.stream->get(), true));
    const float* l0 =
        must(q0.mtp_forward(mp0.plan, static_cast<const float*>(h0_in.data()), rt0, rig0.stream->get(), true));
    const float* l1 =
        must(q1.mtp_forward(mp1.plan, static_cast<const float*>(h1_in.data()), rt1, rig1.stream->get(), true));
    const std::vector<float> ref_logits = read_f32(l_ref, size_t(V), *rig_ref.stream);
    const std::vector<float> got_logits = read_f32(l0, size_t(V), *rig0.stream);
    const int local_vocab = int(q0.weights().mtp.output.n_out);
    const std::vector<float> got_local = read_f32(l1, size_t(local_vocab), *rig1.stream);
    CHECK(rel_rms(got_logits, ref_logits) < 1e-3);
    std::vector<float> ref_shard(ref_logits.begin() + local_vocab, ref_logits.end());
    CHECK(rel_rms(got_local, ref_shard) < 1e-3);

    // Graphed TP=2 MtpDraft (draft + catchup, no std::thread spawn) matches eager TP=2 bit-exactly.
    std::array<am::gpu::Stream*, 2> streams{&*rig0.stream, &*rig1.stream};
    std::unique_ptr<am::nemochonk::MtpDraft> drafter =
        must(am::nemochonk::MtpDraft::create({{.model = &q0, .device = 0}, {.model = &q1, .device = 1}},
                                             {.kind = "mtp", .n_max = 2, .p_min = 0.0f}));
    must(drafter->bind({.streams = streams, .tp = &comm, .max_seqs = 2, .max_step_tokens = 16, .shared_rounds = true}));
    must(drafter->on_admit(0, 0));

    // Re-run prefill from a clean state so h_nextn_ptr() holds the trunk readout, then run MtpDraft (T=1 catchup graph + T=3 eager).
    rig0.states->reset(slot0, *rig0.stream);
    rig1.states->reset(slot1, *rig1.stream);
    must(q0.enqueue(must(q0.prepare(p0.plan, rt0)), rt0, rig0.stream->get()));
    must(q1.enqueue(must(q1.prepare(p1.plan, rt1)), rt1, rig1.stream->get()));
    q0.fence_staging(rig0.stream->get());
    q1.fence_staging(rig1.stream->get());
    rig0.stream->sync();
    rig1.stream->sync();

    const uint64_t c0 = am::gpu::Graph::capture_count();
    must(drafter->on_target_step({.kind = am::TargetStep::Kind::Prefill,
                                  .seq = 0,
                                  .state_slot = slot0,
                                  .cell = 0,
                                  .pos = 0,
                                  .n_tokens = 4,
                                  .plan = &p0.plan,
                                  .rts = tp_rts}));
    const uint64_t c1 = am::gpu::Graph::capture_count();
    CHECK(c1 == c0 + 2); // 1 catchup graph per rank

    const am::kernels::SamplingParams sampling{.temperature = 0.7f, .top_k = 8, .top_p = 0.9f, .seed = 77, .step = 2};
    std::array<int32_t, 2> st_toks{};
    std::vector<int32_t> st_cids(size_t(2 * n_cand));
    std::vector<float> st_cq(size_t(2 * n_cand));
    am::DraftStaging staging{.tokens = st_toks.data(),
                             .cand_ids = st_cids.data(),
                             .cand_q = st_cq.data(),
                             .n_cand = n_cand};
    am::DraftQuery dq{.seq = 0,
                      .state_slot = slot0,
                      .n_done = 4,
                      .next_pos = 4,
                      .max_k = 2,
                      .tokens = tokens,
                      .sampling = sampling,
                      .rts = tp_rts,
                      .map_cells = [&](int64_t) { return am::KvPageTables(p0.table.data(), 1); }};
    const am::Proposal prop = drafter->propose(dq, staging);
    REQUIRE(prop.outcome == am::DraftOutcome::Proposed);
    REQUIRE(prop.n == 2);
    const uint64_t c2 = am::gpu::Graph::capture_count();
    CHECK(c2 == c1 + 2); // 1 draft graph per rank

    const std::array<int32_t, 2> saved_toks = st_toks;
    const std::vector<int32_t> saved_cids = st_cids;
    const std::vector<float> saved_cq = st_cq;

    // Replaying catchup + draft must not capture any extra graphs.
    rig0.states->reset(slot0, *rig0.stream);
    rig1.states->reset(slot1, *rig1.stream);
    must(q0.enqueue(must(q0.prepare(p0.plan, rt0)), rt0, rig0.stream->get()));
    must(q1.enqueue(must(q1.prepare(p1.plan, rt1)), rt1, rig1.stream->get()));
    q0.fence_staging(rig0.stream->get());
    q1.fence_staging(rig1.stream->get());
    rig0.stream->sync();
    rig1.stream->sync();
    must(drafter->on_admit(0, 0));
    must(drafter->on_target_step({.kind = am::TargetStep::Kind::Prefill,
                                  .seq = 0,
                                  .state_slot = slot0,
                                  .cell = 0,
                                  .pos = 0,
                                  .n_tokens = 4,
                                  .plan = &p0.plan,
                                  .rts = tp_rts}));
    const am::Proposal prop2 = drafter->propose(dq, staging);
    REQUIRE(prop2.outcome == am::DraftOutcome::Proposed);
    CHECK(am::gpu::Graph::capture_count() == c2);
    CHECK(st_toks == saved_toks);

    // Compare step j=0 proposal against eager TP=2 prepare_mtp + enqueue_mtp + sample_draft bit-exactly.
    auto e_params = must(am::gpu::PinnedBuffer::create(sizeof(am::kernels::SamplingParams)));
    auto e_id = must(am::gpu::PinnedBuffer::create(sizeof(int32_t)));
    auto e_cands = must(am::gpu::PinnedBuffer::create(size_t(n_cand) * (sizeof(int32_t) + sizeof(float))));
    auto e_ws = must(am::gpu::DeviceBuffer::create(0, am::kernels::draft_sample_workspace_bytes(1, int(V))));
    *static_cast<am::kernels::SamplingParams*>(e_params.host()) = sampling;
    const am::StepShape es0 = must(q0.prepare_mtp(mp0.plan, rt0, true));
    const am::StepShape es1 = must(q1.prepare_mtp(mp1.plan, rt1, true));
    am::gpu::set_device(0);
    const float* el0 = must(q0.enqueue_mtp(es0, static_cast<const float*>(h0_in.data()), rt0, rig0.stream->get(), true));
    am::kernels::sample_draft(el0, 1, int(V),
                              static_cast<const am::kernels::SamplingParams*>(e_params.device_ptr()),
                              static_cast<int32_t*>(e_id.device_ptr()), nullptr,
                              static_cast<int32_t*>(e_cands.device_ptr()),
                              reinterpret_cast<float*>(static_cast<int32_t*>(e_cands.device_ptr()) + n_cand), n_cand,
                              e_ws.data(), e_ws.bytes(), rig0.stream->get());
    q0.fence_staging(rig0.stream->get());
    am::gpu::set_device(1);
    must(q1.enqueue_mtp(es1, static_cast<const float*>(h1_in.data()), rt1, rig1.stream->get(), true));
    q1.fence_staging(rig1.stream->get());
    rig0.stream->sync();
    rig1.stream->sync();

    const auto* e_cids = static_cast<const int32_t*>(e_cands.host());
    const auto* e_cq = reinterpret_cast<const float*>(e_cids + n_cand);
    CHECK(saved_toks[0] == *static_cast<const int32_t*>(e_id.host()));
    for (int c = 0; c < n_cand; ++c) {
        CHECK(saved_cids[size_t(c)] == e_cids[c]);
        CHECK(saved_cq[size_t(c)] == e_cq[c]);
    }
}
