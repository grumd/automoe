// 2-GPU tensor-parallel forward parity against 1-GPU on the tiny synthetic qwen4exp model (GDN, QSA, PLE, MoE, LM head).
#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "model/qwen4.h"
#include "runtime/moe.h"
#include "runtime/p2p.h"
#include "runtime/state.h"
#include "tiny_model.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <doctest.h>
#include <span>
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
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        diff2 += d * d;
        ref2 += double(b[i]) * double(b[i]);
    }
    return ref2 > 0.0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
}

} // namespace

TEST_CASE("Qwen4 TP=2 forward pass matches 1-GPU (prefill + decode)") {
    if (!have_two_p2p_gpus())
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
    am::RowStore ple_ref = must(am::RowStore::open(*q_ref.weights().global.ple_table, path, 2));
    am::gpu::Stream s_ref = must(am::gpu::Stream::create(0));

    // --- 2-GPU TP=2 ---
    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));
    am::Qwen4 q0 = must(am::Qwen4::load(gguf, 0, 0, 2));
    am::Qwen4 q1 = must(am::Qwen4::load(gguf, 1, 1, 2));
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

    const am::ModelRuntime rt_ref{.moe = &moe_ref, .kv = &kv_ref, .states = &st_ref, .ple_rows = &ple_ref};
    const am::ModelRuntime rt0{.moe = &moe0, .kv = &kv0, .states = &st0, .ple_rows = &ple_ref, .tp = &comm};
    const am::ModelRuntime rt1{.moe = &moe1,
                               .kv = &kv1,
                               .states = &st1,
                               .ple_rows = &ple_ref,
                               .ple_prefetched_raw = q0.ple_raw_ptr(),
                               .tp = &comm};

    std::vector<int32_t> prompt(70);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 7 + 3) % am::test::kForwardTinyVocab);
    const std::vector<int32_t> pages = {0, 1};
    const int64_t n_vocab = q_ref.config().n_vocab;

    // 1. Short steps (T=1, T=8): both 1-GPU and 2-GPU run mmvq -> bit-exact parity.
    for (int test_t : {1, 8}) {
        st_ref.reset(1, s_ref);
        st0.reset(1, s0);
        st1.reset(1, s1);
        am::StepPlan sp{.tokens = std::span(prompt).first(size_t(test_t)),
                        .seqs = {{.state_slot = 1,
                                  .first_token = 0,
                                  .n_tokens = test_t,
                                  .start_pos = 0,
                                  .kv_pages = pages,
                                  .ple_prev_tokens = {}}},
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
    // Note: at T=70, 1-GPU n_in=512 dispatches mmq_few while 2-GPU n_in=256 dispatches mmq (different quantization
    // rounding), so tolerance is 1e-2 on the tiny synthetic model.
    st_ref.reset(0, s_ref);
    st0.reset(0, s0);
    st1.reset(0, s1);
    am::StepPlan pf_plan{.tokens = prompt,
                         .seqs = {{.state_slot = 0,
                                   .first_token = 0,
                                   .n_tokens = int(prompt.size()),
                                   .start_pos = 0,
                                   .kv_pages = pages,
                                   .ple_prev_tokens = {}}},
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

    for (int step = 0; step < 4; ++step) {
        const std::vector<int32_t> tok = {int32_t((step * 5 + 1) % am::test::kForwardTinyVocab)};
        const std::vector<int32_t> prev = {prompt[prompt.size() - 2], prompt[prompt.size() - 1]};
        am::StepPlan dec_plan{.tokens = tok,
                              .seqs = {{.state_slot = 0,
                                        .first_token = 0,
                                        .n_tokens = 1,
                                        .start_pos = int64_t(prompt.size()) + step,
                                        .kv_pages = pages,
                                        .ple_prev_tokens = prev}},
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
