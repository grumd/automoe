// 2-GPU tensor-parallel forward parity against 1-GPU on the tiny synthetic qwen4exp model (GDN, QSA, PLE, MoE, LM head).
#include "../gpu/gpu_test.h"
#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "../support/text_view.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/vision/vision.h"
#include "model/vision_image.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/tp_comm.h"
#include "runtime/state_slots.h"
#include "tiny_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <span>
#include <string>
#include <thread>
#include <vector>

using am::test::as;
using am::test::must;

namespace {

bool have_two_gpus() {
    auto devs = am::gpu::list_devices();
    return devs && devs.value().size() >= 2;
}

double rel_rms(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        diff2 += d * d;
        ref2 += double(b[i]) * double(b[i]);
    }
    return ref2 > 0.0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
    return worst;
}

int argmax_of(const std::vector<float>& v) {
    return int(std::max_element(v.begin(), v.end()) - v.begin());
}

std::vector<int> top_k_indices(const std::vector<float>& v, size_t k) {
    std::vector<int> idx(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        idx[i] = int(i);
    const size_t n = std::min(k, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(),
                      [&](int a, int b) { return v[size_t(a)] > v[size_t(b)]; });
    idx.resize(n);
    return idx;
}

// KL(p || q) over the two rows' softmaxes, with the max shifted out for stability.
double kl_divergence(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
    REQUIRE(p_logits.size() == q_logits.size());
    const auto softmax = [](const std::vector<float>& x) {
        const float m = *std::max_element(x.begin(), x.end());
        std::vector<double> out(x.size());
        double sum = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            out[i] = std::exp(double(x[i]) - double(m));
            sum += out[i];
        }
        for (double& v : out)
            v /= sum;
        return out;
    };
    const auto p = softmax(p_logits);
    const auto q = softmax(q_logits);
    double kl = 0.0;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i] > 0.0)
            kl += p[i] * std::log(p[i] / q[i]);
    return kl;
}

void run_qwen4_tp2_forward_parity(am::test::TinyPairs pairs, am::CommMode mode, int64_t logits_stage_elems) {
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2, /*with_mtp=*/false,
                                                               /*index_top_k=*/64, /*n_expert=*/4, pairs);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));
    const am::CpuInfo cpu = am::detect_cpu();
    const uint64_t ram = am::test::default_ram_budget();

    constexpr int page_tokens = 64;
    constexpr int max_tokens = 128;
    constexpr int max_context = 256;
    const am::StepLimits lim{.max_tokens = max_tokens,
                             .max_seqs = 2,
                             .max_context = max_context,
                             .max_logit_rows = max_tokens,
                             .page_tokens = page_tokens};

    // --- 1-GPU reference ---
    am::Qwen4 q_ref = must(am::Qwen4::load(gguf, 0));
    must(q_ref.reserve(lim));
    am::ExpertStore store_ref = must(am::ExpertStore::load(q_ref.moe_layers(), cpu, ram));
    am::MoeExecutor moe_ref =
        must(am::MoeExecutor::create(store_ref, 0, max_tokens, am::MoeExecutor::cache_floor_bytes(store_ref) * 4));
    am::KvPool kv_ref = must(am::KvPool::create(0, q_ref.config().kv_geometry(page_tokens), 8));
    am::StateSlots st_ref = must(am::StateSlots::create(0, q_ref.config().state_layout(), 2));
    am::gpu::Stream s_ref = must(am::gpu::Stream::create(0));

    // --- 2-GPU TP=2 ---
    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs, {.stage_elems = am::TpComm::kStageElems,
                                                      .broadcast_bytes = 8 * 256 * 4,
                                                      .logits_stage_elems = logits_stage_elems,
                                                      .mode = mode}));
    if (mode == am::CommMode::Host) {
        CHECK(comm.transport() == am::CommTransport::Host);
        CHECK(comm.rank0_logits_access_devices() == std::vector<int>{0});
    }
    am::Qwen4 q0 = must(am::Qwen4::load(gguf, 0, 0, 2));
    am::Qwen4 q1 = must(am::Qwen4::load(gguf, 1, 1, 2));
    must(q1.read_step_inputs_from(q0));
    must(q0.reserve(lim));
    must(q1.reserve(lim));
    comm.set_rank0_logits(q0.logits_ptr());

    am::ExpertStore store0 = must(am::ExpertStore::load(q0.moe_layers(), cpu, ram, 0, 2));
    am::ExpertStore store1 = must(am::ExpertStore::load(q1.moe_layers(), cpu, ram, 1, 2));
    am::MoeExecutor moe0 =
        must(am::MoeExecutor::create(store0, 0, max_tokens, am::MoeExecutor::cache_floor_bytes(store0) * 4));
    am::MoeExecutor moe1 =
        must(am::MoeExecutor::create(store1, 1, max_tokens, am::MoeExecutor::cache_floor_bytes(store1) * 4));
    am::KvPool kv0 = must(am::KvPool::create(0, q0.config().kv_geometry(page_tokens), 8));
    am::KvPool kv1 = must(am::KvPool::create(1, q1.config().kv_geometry(page_tokens), 8));
    am::StateSlots st0 = must(am::StateSlots::create(0, q0.config().state_layout(), 2));
    am::StateSlots st1 = must(am::StateSlots::create(1, q1.config().state_layout(), 2));
    am::gpu::Stream s0 = must(am::gpu::Stream::create(0));
    am::gpu::Stream s1 = must(am::gpu::Stream::create(1));

    const am::ModelRuntime rt_ref{.moe = &moe_ref, .kv = std::span(&kv_ref, 1), .states = &st_ref};
    const am::ModelRuntime rt0{.moe = &moe0, .kv = std::span(&kv0, 1), .states = &st0, .tp = &comm};
    const am::ModelRuntime rt1{.moe = &moe1, .kv = std::span(&kv1, 1), .states = &st1, .tp = &comm};

    // The shared LM head over TP=2. Rank 0 hands 8 hidden rows to rank 1 via broadcast, each rank
    // computes its vocab shard and rank 0 gathers them; the 1-GPU head is the reference.
    {
        constexpr int kHeadRows = 8;
        const int64_t n_embd = q_ref.config().n_embd;
        const int64_t head_n_vocab = q_ref.config().n_vocab;
        std::vector<float> h(size_t(kHeadRows) * size_t(n_embd));
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = std::sin(float(i) * 0.017f) * 0.5f;
        std::vector<int32_t> ids_host(size_t(kHeadRows), 0);
        for (size_t i = 0; i < ids_host.size(); ++i)
            ids_host[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);
        auto h_ref = must(am::gpu::DeviceBuffer::create(0, h.size() * sizeof(float)));
        auto h0 = must(am::gpu::DeviceBuffer::create(0, h.size() * sizeof(float)));
        const auto ids = must(am::gpu::DeviceBuffer::create(0, ids_host.size() * sizeof(int32_t)));
        am::gpu::copy_async(h_ref.data(), h.data(), h.size() * sizeof(float), s_ref);
        am::gpu::copy_async(h0.data(), h.data(), h.size() * sizeof(float), s0);
        am::gpu::copy_async(ids.data(), ids_host.data(), ids_host.size() * sizeof(int32_t), s0);

        const float* ref_logits =
            must(q_ref.project_logits(as<const float>(h_ref.data()), kHeadRows, rt_ref, s_ref.get()));
        const float* tp_logits = must(q0.project_logits(as<const float>(h0.data()), kHeadRows, rt0, s0.get()));
        must(q1.project_logits(nullptr, kHeadRows, rt1, s1.get()));
        std::vector<float> ref_host(size_t(kHeadRows) * size_t(head_n_vocab));
        std::vector<float> tp_host(ref_host.size());
        am::gpu::copy_async(ref_host.data(), ref_logits, ref_host.size() * sizeof(float), s_ref);
        am::gpu::copy_async(tp_host.data(), tp_logits, tp_host.size() * sizeof(float), s0);
        s_ref.sync();
        s0.sync();
        s1.sync();
        MESSAGE("TP=2 shared head: rel-RMS ", rel_rms(tp_host, ref_host), ", max-abs ", max_abs_diff(tp_host, ref_host));
        CHECK(rel_rms(tp_host, ref_host) <= 1e-5);

        const auto d_emb_ref = must(am::gpu::DeviceBuffer::create(0, h.size() * sizeof(float)));
        const auto d_emb0 = must(am::gpu::DeviceBuffer::create(0, h.size() * sizeof(float)));
        q_ref.embed_tokens(as<const int32_t>(ids.data()), as<float>(d_emb_ref.data()), kHeadRows, s_ref.get());
        q0.embed_tokens(as<const int32_t>(ids.data()), as<float>(d_emb0.data()), kHeadRows, s0.get());
        std::vector<float> ref_emb(h.size());
        std::vector<float> tp_emb(h.size());
        am::gpu::copy_async(ref_emb.data(), d_emb_ref.data(), ref_emb.size() * sizeof(float), s_ref);
        am::gpu::copy_async(tp_emb.data(), d_emb0.data(), tp_emb.size() * sizeof(float), s0);
        s_ref.sync();
        s0.sync();
        CHECK(std::memcmp(tp_emb.data(), ref_emb.data(), tp_emb.size() * sizeof(float)) == 0);
    }

    std::vector<int32_t> prompt(70);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 7 + 3) % am::test::kForwardTinyVocab);
    const std::vector<int32_t> page_ids = {0, 1};
    const am::test::OneTable pages(page_ids);
    const int64_t n_vocab = q_ref.config().n_vocab;

    // 1. Short steps (T=1, T=8): both 1-GPU and 2-GPU run mmvq -> bit-exact parity.
    for (int test_t : {1, 8}) {
        st_ref.reset(1, s_ref);
        st0.reset(1, s0);
        st1.reset(1, s1);
        am::StepPlan sp{
            .tokens = std::span(prompt).first(size_t(test_t)),
            .seqs = {{.state_slot = 1, .first_token = 0, .n_tokens = test_t, .start_pos = 0, .kv_pages = pages}},
            .all_logits = true};
        const float* r_dev = must(q_ref.forward(sp, rt_ref, s_ref.get()));
        std::vector<float> r_out(size_t(test_t) * size_t(n_vocab));
        am::gpu::copy_async(r_out.data(), r_dev, r_out.size() * sizeof(float), s_ref);
        s_ref.sync();

        const am::StepShape s_0 = must(q0.prepare(sp, rt0));
        const am::StepShape s_1 = must(q1.prepare(sp, rt1));
        const float* t_dev = must(q0.enqueue(s_0, rt0, s0.get()));
        must(q1.enqueue(s_1, rt1, s1.get()));
        q0.fence_staging(s0.get());
        q1.fence_staging(s1.get());
        std::vector<float> t_out(r_out.size());
        am::gpu::copy_async(t_out.data(), t_dev, t_out.size() * sizeof(float), s0);
        s0.sync();
        s1.sync();

        CHECK(rel_rms(t_out, r_out) < 1e-5);
    }

    // 2. Prefill 70 tokens (chunked GDN >= 64, QSA, PLE, MoE, LM head) + 4 decode steps.
    st_ref.reset(0, s_ref);
    st0.reset(0, s0);
    st1.reset(0, s1);
    am::StepPlan pf_plan{
        .tokens = prompt,
        .seqs =
            {{.state_slot = 0, .first_token = 0, .n_tokens = int(prompt.size()), .start_pos = 0, .kv_pages = pages}},
        .all_logits = true};

    const float* ref_pf_dev = must(q_ref.forward(pf_plan, rt_ref, s_ref.get()));
    std::vector<float> ref_pf(size_t(prompt.size()) * size_t(n_vocab));
    am::gpu::copy_async(ref_pf.data(), ref_pf_dev, ref_pf.size() * sizeof(float), s_ref);
    s_ref.sync();

    const am::StepShape sh0 = must(q0.prepare(pf_plan, rt0));
    const am::StepShape sh1 = must(q1.prepare(pf_plan, rt1));
    const float* tp_pf_dev = must(q0.enqueue(sh0, rt0, s0.get()));
    must(q1.enqueue(sh1, rt1, s1.get()));
    q0.fence_staging(s0.get());
    q1.fence_staging(s1.get());
    std::vector<float> tp_pf(ref_pf.size());
    am::gpu::copy_async(tp_pf.data(), tp_pf_dev, tp_pf.size() * sizeof(float), s0);
    s0.sync();
    s1.sync();
    CHECK(rel_rms(tp_pf, ref_pf) < 1e-2);

    std::vector<int32_t> history = prompt;
    for (int step = 0; step < 4; ++step) {
        history.push_back(int32_t((step * 5 + 1) % am::test::kForwardTinyVocab));
        const am::SequenceView view = am::test::text_view(history);
        am::StepPlan dec_plan{.tokens = std::span<const int32_t>(history).last(1),
                              .seqs = {{.state_slot = 0,
                                        .first_token = 0,
                                        .n_tokens = 1,
                                        .start_pos = int64_t(prompt.size()) + step,
                                        .kv_pages = pages,
                                        .seq = &view}},
                              .all_logits = false};

        const size_t uv = size_t(n_vocab);
        const float* ref_d = must(q_ref.forward(dec_plan, rt_ref, s_ref.get()));
        std::vector<float> ref_dec(uv);
        am::gpu::copy_async(ref_dec.data(), ref_d, ref_dec.size() * sizeof(float), s_ref);
        s_ref.sync();

        const am::StepShape dsh0 = must(q0.prepare(dec_plan, rt0));
        const am::StepShape dsh1 = must(q1.prepare(dec_plan, rt1));
        const float* tp_d = must(q0.enqueue(dsh0, rt0, s0.get()));
        must(q1.enqueue(dsh1, rt1, s1.get()));
        q0.fence_staging(s0.get());
        q1.fence_staging(s1.get());
        std::vector<float> tp_dec(uv);
        am::gpu::copy_async(tp_dec.data(), tp_d, tp_dec.size() * sizeof(float), s0);
        s0.sync();
        s1.sync();
        CHECK(rel_rms(tp_dec, ref_dec) < 1e-2);
    }
}

} // namespace

TEST_CASE("Qwen4 TP=2 forward pass matches 1-GPU (prefill + decode)") {
    if (!have_two_gpus())
        return;

    auto pairs = am::test::TinyPairs::Default;
    SUBCASE("fused pairs") {}
    SUBCASE("unfused pairs with a .scale per half") {
        pairs = am::test::TinyPairs::SplitScaled;
    }
    run_qwen4_tp2_forward_parity(pairs, am::CommMode::Auto, /*logits_stage_elems=*/0);
}

TEST_CASE("Qwen4 TP=2 CommMode::Host forward, broadcast, and chunked gather_logits_f32 match 1-GPU") {
    if (!have_two_gpus())
        return;

    // Small logits_stage_elems forces multi-chunk host logits gather on kHeadRows=8, T=8, and T=70.
    run_qwen4_tp2_forward_parity(am::test::TinyPairs::Default, am::CommMode::Host,
                                 /*logits_stage_elems=*/4 * am::test::kForwardTinyVocab);
}

TEST_CASE("Qwen4 TP=2: two-chunk prefill pipeline matches the eager schedule") {
    if (!have_two_gpus())
        return;

    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));
    const am::CpuInfo cpu = am::detect_cpu();
    const uint64_t ram = am::test::default_ram_budget();

    // A full plan chunk at the measured profitability floor: two equal halves, one layer apart.
    constexpr int page_tokens = 64;
    constexpr int N = 2048;
    constexpr int half = N / 2;
    constexpr int max_pages = N / page_tokens;
    const am::StepLimits dec{.max_tokens = 8,
                             .max_seqs = 2,
                             .max_context = N,
                             .max_logit_rows = 8,
                             .page_tokens = page_tokens};
    const am::StepLimits pre{.max_tokens = N,
                             .max_seqs = 1,
                             .max_context = N,
                             .max_logit_rows = 1, // the pipeline returns the last token; reuse the decode logits
                             .page_tokens = page_tokens};

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm_a = must(am::TpComm::create(devs));
    am::TpComm comm_b = must(am::TpComm::create(devs));
    am::Qwen4 q0 = must(am::Qwen4::load(gguf, 0, 0, 2));
    am::Qwen4 q1 = must(am::Qwen4::load(gguf, 1, 1, 2));
    must(q1.read_step_inputs_from(q0));
    // DFlash taps: two blocks and a window in (half, 2*half), so the A half keeps only its tail (a nonzero source
    // offset) and the B half lands at a nonzero scratch row. Only rank 0 owns the scratch.
    constexpr int kTapWindow = 3 * half / 2;
    must(q0.enable_dflash_taps(std::array<int32_t, 2>{1, 3}, kTapWindow));
    must(q1.enable_dflash_taps(std::array<int32_t, 2>{1, 3}, kTapWindow));
    CHECK(q0.dflash_bytes() == size_t(kTapWindow) * size_t(2) * size_t(q0.config().n_embd) * sizeof(float));
    CHECK(q1.dflash_bytes() == 0);
    CHECK(q1.dflash_taps() == nullptr);
    am::gpu::ChunkPool pool0 = must(am::gpu::ChunkPool::create(0, size_t(512) << 20));
    am::gpu::ChunkPool pool1 = must(am::gpu::ChunkPool::create(1, size_t(512) << 20));
    must(q0.reserve_elastic(pool0, dec, pre));
    must(q1.reserve_elastic(pool1, dec, pre));
    comm_a.set_rank0_logits(q0.logits_ptr());
    comm_b.set_rank0_logits(q0.logits_ptr());

    am::ExpertStore store0 = must(am::ExpertStore::load(q0.moe_layers(), cpu, ram, 0, 2));
    am::ExpertStore store1 = must(am::ExpertStore::load(q1.moe_layers(), cpu, ram, 1, 2));
    // The pipeline serialises MoE calls across its two streams, which needs the elastic executor's serial event.
    am::gpu::ChunkPool moe_pool0 = must(am::gpu::ChunkPool::create(0, size_t(256) << 20));
    am::gpu::ChunkPool moe_pool1 = must(am::gpu::ChunkPool::create(1, size_t(256) << 20));
    const size_t moe_cache0 = am::MoeExecutor::cache_floor_bytes(store0);
    const size_t moe_cache1 = am::MoeExecutor::cache_floor_bytes(store1);
    am::MoeExecutor moe0 =
        must(am::MoeExecutor::create(store0, moe_pool0, /*max_decode_tokens=*/8, moe_cache0, moe_cache0, N));
    am::MoeExecutor moe1 =
        must(am::MoeExecutor::create(store1, moe_pool1, /*max_decode_tokens=*/8, moe_cache1, moe_cache1, N));
    must(moe0.resize_prefill(N, /*need_stream_buf=*/false));
    must(moe1.resize_prefill(N, /*need_stream_buf=*/false));
    am::KvPool kv0 = must(am::KvPool::create(0, q0.config().kv_geometry(page_tokens), 40));
    am::KvPool kv1 = must(am::KvPool::create(1, q1.config().kv_geometry(page_tokens), 40));
    am::StateSlots st0 = must(am::StateSlots::create(0, q0.config().state_layout(), 2));
    am::StateSlots st1 = must(am::StateSlots::create(1, q1.config().state_layout(), 2));

    am::gpu::Stream s0 = must(am::gpu::Stream::create(0));
    am::gpu::Stream s1 = must(am::gpu::Stream::create(1));
    am::gpu::Stream s0b = must(am::gpu::Stream::create(0));
    am::gpu::Stream s1b = must(am::gpu::Stream::create(1));

    const am::ModelRuntime rt0{.moe = &moe0,
                               .kv = std::span(&kv0, 1),
                               .states = &st0,
                               .tp = &comm_a,
                               .tp_b = &comm_b,
                               .stream_b = s0b.get()};
    const am::ModelRuntime rt1{.moe = &moe1,
                               .kv = std::span(&kv1, 1),
                               .states = &st1,
                               .tp = &comm_a,
                               .tp_b = &comm_b,
                               .stream_b = s1b.get()};

    std::vector<int32_t> prompt(static_cast<size_t>(N));
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 11 + 5) % am::test::kForwardTinyVocab);
    std::vector<int32_t> page_ids(static_cast<size_t>(max_pages));
    for (int i = 0; i < max_pages; ++i)
        page_ids[size_t(i)] = i;
    const am::test::OneTable pages(page_ids);

    const int64_t n_vocab = q0.config().n_vocab;
    const am::SequenceView view = am::test::text_view(prompt);
    uint64_t pipeline_steps = q0.pipelined_steps_for_test();
    const auto reset_states = [&] {
        st0.reset(0, s0);
        st0.reset(1, s0);
        st1.reset(0, s1);
        st1.reset(1, s1);
    };
    // Maps `mapped_tokens` of workspace and runs `pieces` consecutive prompt segments. split=false runs each piece
    // eagerly; split=true maps the two half sets and runs the whole prompt as one pipelined step. A snapshot at
    // `snap` is taken by the piece that contains it. Returns the last piece's last-token logits.
    const auto run = [&](int mapped_tokens, bool split, std::initializer_list<int> pieces, int snap) {
        reset_states();
        must(q0.resize_prefill(mapped_tokens, split));
        must(q1.resize_prefill(mapped_tokens, split));
        int64_t start = 0;
        std::vector<float> out(static_cast<size_t>(n_vocab));
        for (const int n : pieces) {
            const bool here = snap > start && snap <= start + n;
            const am::StepPlan plan{.tokens = std::span<const int32_t>(prompt).subspan(size_t(start), size_t(n)),
                                    .seqs = {{.state_slot = 0,
                                              .first_token = 0,
                                              .n_tokens = n,
                                              .start_pos = start,
                                              .kv_pages = pages,
                                              .seq = &view,
                                              .snapshot_slot = here ? 1 : -1,
                                              .snapshot_tok = here ? int64_t(snap) : -1}},
                                    .all_logits = false};
            const am::StepShape sh0 = must(q0.prepare(plan, rt0));
            const am::StepShape sh1 = must(q1.prepare(plan, rt1));
            const float* lg = must(q0.enqueue(sh0, rt0, s0.get()));
            must(q1.enqueue(sh1, rt1, s1.get()));
            q0.fence_staging(s0.get());
            q1.fence_staging(s1.get());
            am::gpu::copy_async(out.data(), lg, out.size() * sizeof(float), s0);
            s0.sync();
            s1.sync();
            start += n;
        }
        return out;
    };
    // Rank 0's whole state slot (every slab is float and slots are contiguous). The slot lives in rank 0's mapped
    // virtual buffer, so make device 0 current; the last enqueue left device 1 current.
    const auto state_of = [&](int slot) {
        am::gpu::set_device(0);
        const size_t bytes = st0.bytes_per_slot();
        std::vector<float> out(bytes / sizeof(float));
        const auto* base = reinterpret_cast<const std::byte*>(st0.region_base(am::Qwen4Config::kRegionGdnState, 0));
        am::gpu::copy_async(out.data(), base + size_t(slot) * bytes, bytes, s0);
        s0.sync();
        return out;
    };

    // Legality: an even TP=2 chunk at or above the floor, not an odd one or one below the floor.
    CHECK(q0.pipeline_capable(N, half));
    CHECK_FALSE(q0.pipeline_capable(N, N + 2));
    CHECK_FALSE(q0.pipeline_capable(N - 1, 1));

    // With the split sets mapped there is no full-size set, so a shape between one half and the exact solo 2*half
    // must be rejected rather than served by an empty buffer set (which drifted to a null prefill_b in round 1).
    must(q0.resize_prefill(N, /*split=*/true));
    {
        const am::StepPlan between{
            .tokens = std::span<const int32_t>(prompt).first(size_t(half + 1)),
            .seqs = {{.state_slot = 0, .first_token = 0, .n_tokens = half + 1, .start_pos = 0, .kv_pages = pages}},
            .all_logits = false};
        const auto between_res = q0.prepare(between, rt0);
        REQUIRE_FALSE(between_res.ok());
        CHECK(between_res.error().message.find("split prefill buffers") != std::string::npos);
    }

    for (const int snap : {-1, half, half + half / 2}) {
        const std::vector<float> one_chunk = run(N, /*split=*/false, {N}, snap);
        const size_t tap_width = 2 * size_t(q0.config().n_embd);
        // The first half alone: its 1024 rows sit at scratch row 0 (T < window).
        (void)run(half, /*split=*/false, {half}, snap);
        std::vector<float> a_taps(size_t(half) * tap_width);
        am::gpu::set_device(0);
        am::gpu::copy_async(a_taps.data(), q0.dflash_taps(), a_taps.size() * sizeof(float), s0);
        s0.sync();
        const std::vector<float> eager_halves = run(half, /*split=*/false, {half, half}, snap);
        // After the two eager halves the scratch holds the second half, also at row 0.
        std::vector<float> b_taps(size_t(half) * tap_width);
        am::gpu::set_device(0);
        am::gpu::copy_async(b_taps.data(), q0.dflash_taps(), b_taps.size() * sizeof(float), s0);
        s0.sync();
        const std::vector<float> pipe = run(N, /*split=*/true, {N}, snap);
        std::vector<float> pipe_taps(size_t(kTapWindow) * tap_width);
        am::gpu::set_device(0);
        am::gpu::copy_async(pipe_taps.data(), q0.dflash_taps(), pipe_taps.size() * sizeof(float), s0);
        s0.sync();
        // Whole-step window: keep0 = N - window. A keeps its tail [keep0, half) at row 0; B keeps all of its rows,
        // starting at row half - keep0. Both must match the eager halves bit for bit.
        const size_t keep0 = size_t(N - kTapWindow);
        const size_t n_a = size_t(half) - keep0;
        CHECK(n_a > 0);
        CHECK(std::memcmp(pipe_taps.data(), a_taps.data() + keep0 * tap_width, n_a * tap_width * sizeof(float)) == 0);
        CHECK(std::memcmp(pipe_taps.data() + n_a * tap_width, b_taps.data(),
                          size_t(half) * tap_width * sizeof(float)) == 0);
        const uint64_t after = q0.pipelined_steps_for_test();
        CHECK(after > pipeline_steps);
        pipeline_steps = after;

        // The pipeline must be transparent at its own chunk boundaries: identical to the eager schedule that maps the
        // same two halves.
        const double same_rms = rel_rms(pipe, eager_halves);
        MESSAGE("snapshot " << snap << ": pipelined vs eager same halves rel-RMS " << same_rms);
        CHECK(same_rms == 0.0);

        // The difference from one eager chunk is the pre-existing chunk-size effect (rel-RMS 0.26-0.27 on
        // the real model), not a pipeline rounding. Snapshots must not perturb the last token.
        const double rms = rel_rms(pipe, one_chunk);
        const double worst = max_abs_diff(pipe, one_chunk);
        const double kl = kl_divergence(pipe, one_chunk);
        const auto top_pipe = top_k_indices(pipe, 10);
        const auto top_one = top_k_indices(one_chunk, 10);
        int overlap = 0;
        for (int i : top_pipe)
            overlap += std::ranges::find(top_one, i) != top_one.end() ? 1 : 0;
        MESSAGE("snapshot " << snap << ": one chunk vs two halves rel-RMS " << rms << ", max-abs " << worst
                            << ", KL " << kl << ", argmax " << argmax_of(pipe) << "/" << argmax_of(one_chunk)
                            << ", top-10 overlap " << overlap << "/10");
        CHECK(rms < 2e-2);
        CHECK(worst < 0.5);
        CHECK(argmax_of(pipe) == argmax_of(one_chunk));
        CHECK(overlap >= 8);
        CHECK(kl < 2e-2);

        // A snapshot must hold the state the prefix alone produces, at the same chunk boundaries. It was captured
        // before the prefix run overwrote the slots.
        if (snap > 0) {
            const std::vector<float> snap_state = state_of(1);
            if (snap == half)
                run(half, /*split=*/false, {half}, -1);
            else
                run(half, /*split=*/false, {half, snap - half}, -1);
            const std::vector<float> prefix_state = state_of(0);
            const double snap_rms = rel_rms(snap_state, prefix_state);
            const double snap_abs = max_abs_diff(snap_state, prefix_state);
            MESSAGE("snapshot " << snap << ": snapshot vs prefix-only state rel-RMS " << snap_rms << ", max-abs "
                                << snap_abs);
            CHECK(snap_rms < 1e-3);
        }
    }

    // A read-ahead of the whole chunk serves both pipeline halves on both ranks: rank 1 reads rank 0's buffer, and
    // each half reads its own offset into it.
    {
        const std::vector<float> pipe_ref = run(N, /*split=*/true, {N}, -1);
        const uint64_t hits = q0.lookahead_hits();
        q0.prefetch({.seq = &view, .first_cell = 0, .n_tokens = N});
        const std::vector<float> pipe_ahead = run(N, /*split=*/true, {N}, -1);
        CHECK(q0.lookahead_hits() == hits + 1);
        CHECK(q1.lookahead_hits() == 0);
        CHECK(std::memcmp(pipe_ahead.data(), pipe_ref.data(), pipe_ref.size() * sizeof(float)) == 0);
    }

    q0.release_elastic();
    q1.release_elastic();
}

TEST_CASE("vision::Model TP=2 matches 1-GPU on real mmproj") {
    if (!have_two_gpus())
        return;
    const char* model_dir_env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    if (model_dir_env == nullptr || *model_dir_env == '\0')
        return;

    namespace fs = std::filesystem;
    const fs::path dir(model_dir_env);
    std::vector<std::string> base_shards;
    const fs::path q4_dir = dir / "UD-Q4_K_XL";
    if (!fs::is_directory(q4_dir))
        return;
    for (const auto& entry : fs::directory_iterator(q4_dir)) {
        if (entry.path().extension() == ".gguf")
            base_shards.push_back(entry.path().string());
    }
    std::ranges::sort(base_shards);
    if (base_shards.empty())
        return;

    const std::array<const char*, 2> mmprojs = {"mmproj-BF16.gguf", "mmproj-F16.gguf"};
    for (const char* name : mmprojs) {
        const fs::path mmproj_path = dir / name;
        if (!fs::is_regular_file(mmproj_path))
            continue;

        std::vector<std::string> files = base_shards;
        files.push_back(mmproj_path.string());
        const am::GgufModel gguf = must(am::GgufModel::open(files));

        // 32x32 image tokens = 1024 image tokens = 4096 patches (4096 * 1152 = 4.7M floats > kStageElems = 2M,
        // so this also exercises chunked TpComm::all_reduce_f32).
        constexpr int nx = 32;
        constexpr int ny = 32;
        constexpr int side = 32;
        am::vision::Preprocessed img;
        img.grid = {.nx = nx, .ny = ny};
        img.width = nx * side;
        img.height = ny * side;
        img.data.resize(size_t(img.width) * size_t(img.height) * 3);
        for (size_t i = 0; i < img.data.size(); ++i)
            img.data[i] = std::sin(float(i % 4093) * 0.013f);

        am::gpu::set_device(0);
        am::gpu::Stream s0 = must(am::gpu::Stream::create(0));
        am::gpu::Stream s1 = must(am::gpu::Stream::create(1));

        // TP=1 reference on GPU 0.
        std::vector<float> ref, ref_l0;
        size_t tp1_vram = 0;
        float tp1_ms = 0.0f;
        {
            am::vision::Model tower1 = must(am::vision::Model::load(gguf, 0, 0, 1));
            tp1_vram = tower1.vram_bytes();
            const size_t n_embd = size_t(img.image_tokens()) * size_t(tower1.config().projection_dim);
            const size_t n_patch_elems =
                size_t(img.image_tokens()) * 4 * size_t(tower1.config().hidden);
            am::gpu::DeviceBuffer l0_buf = must(am::gpu::DeviceBuffer::create(0, n_patch_elems * sizeof(float)));
            std::vector<float*> layer_ptrs(size_t(tower1.config().block_count), nullptr);
            layer_ptrs[0] = static_cast<float*>(l0_buf.data());
            am::vision::EncodeCapture cap{.layer_out = layer_ptrs.data()};
            am::gpu::Event e0 = must(am::gpu::Event::create(0, true));
            am::gpu::Event e1 = must(am::gpu::Event::create(0, true));
            e0.record(s0);
            const float* out = must(tower1.encode(img, s0.get(), &cap));
            e1.record(s0);
            ref.resize(n_embd);
            ref_l0.resize(n_patch_elems);
            am::gpu::copy_async(ref.data(), out, n_embd * sizeof(float), s0);
            am::gpu::copy_async(ref_l0.data(), l0_buf.data(), n_patch_elems * sizeof(float), s0);
            s0.sync();
            tp1_ms = e1.elapsed_ms_since(e0);
        }

        // TP=2 on GPU 0 + GPU 1.
        const std::array<int, 2> devs = {0, 1};
        am::TpComm comm = must(am::TpComm::create(devs));
        am::gpu::set_device(0);
        am::vision::Model tower_r0 = must(am::vision::Model::load(gguf, 0, 0, 2));
        am::gpu::set_device(1);
        am::vision::Model tower_r1 = must(am::vision::Model::load(gguf, 1, 1, 2));

        CHECK(tower_r0.vram_bytes() < tp1_vram);
        CHECK(tower_r1.vram_bytes() < tp1_vram);

        const size_t n_embd = ref.size();
        const size_t n_patch_elems = ref_l0.size();
        std::vector<float> got0(n_embd), got1(n_embd), got_l0(n_patch_elems);
        am::Status r1_st;
        am::gpu::set_device(0);
        am::gpu::DeviceBuffer l0_buf = must(am::gpu::DeviceBuffer::create(0, n_patch_elems * sizeof(float)));
        std::vector<float*> layer_ptrs(size_t(tower_r0.config().block_count), nullptr);
        layer_ptrs[0] = static_cast<float*>(l0_buf.data());
        am::vision::EncodeCapture cap0{.layer_out = layer_ptrs.data()};
        am::gpu::Event t0 = must(am::gpu::Event::create(0, true));
        am::gpu::Event t1 = must(am::gpu::Event::create(0, true));
        t0.record(s0);
        std::thread worker([&] {
            am::gpu::set_device(1);
            auto res = tower_r1.encode(img, s1.get(), nullptr, &comm);
            if (!res) {
                r1_st = res.error();
                return;
            }
            am::gpu::copy_async(got1.data(), res.value(), n_embd * sizeof(float), s1);
            s1.sync();
        });
        const float* out0 = must(tower_r0.encode(img, s0.get(), &cap0, &comm));
        t1.record(s0);
        am::gpu::copy_async(got0.data(), out0, n_embd * sizeof(float), s0);
        am::gpu::copy_async(got_l0.data(), l0_buf.data(), n_patch_elems * sizeof(float), s0);
        s0.sync();
        worker.join();
        REQUIRE(r1_st.ok());
        const float tp2_ms = t1.elapsed_ms_since(t0);

        const double l0_rms = rel_rms(got_l0, ref_l0);
        const double l0_max = max_abs_diff(got_l0, ref_l0);
        const double rms = rel_rms(got0, ref);
        const double max_abs = max_abs_diff(got0, ref);
        const bool ranks_identical = std::memcmp(got0.data(), got1.data(), n_embd * sizeof(float)) == 0;
        std::printf("vision TP=2 (%s, %dx%d): TP=1 %.1f ms (%.2f GiB) -> TP=2 %.1f ms (%.2f GiB/GPU), "
                    "blk0 rel-RMS %.3e (max %.3e), embd rel-RMS %.3e (max %.3e), r0==r1 %s\n",
                    name, nx, ny, tp1_ms, double(tp1_vram) / double(1 << 30), tp2_ms,
                    double(tower_r0.vram_bytes()) / double(1 << 30), l0_rms, l0_max, rms, max_abs,
                    ranks_identical ? "yes" : "no");
        CHECK(ranks_identical);
        CHECK(l0_rms < 1e-4);
        CHECK(rms < 2.5e-2);
    }
}
