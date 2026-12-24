// Gemma 4 per-layer isolation parity against llama.cpp dumps (tools/fixtures/gemma4_model_fixtures.py): every layer of
// dump/short fed llama.cpp's own input, with each intermediate activation compared; layers 4, 5 and 11 of dump/code
// (2072 tokens, past the 1024-cell window); and the final norm, LM head and softcap in isolation.

#include "../support/dump_reader.h"
#include "../support/gemma4_env.h"
#include "../support/gguf_writer.h"
#include "../support/parity_metrics.h"
#include "gemma4_rig.h"

#include <cstdio>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

using namespace am;
using am::test::as;
using am::test::compare_f32;
using am::test::compare_router;
using am::test::DumpReader;
using am::test::Metrics;
using am::test::must;
using am::test::RouterCompare;
using am::test::top1_matches;

namespace {

struct LayerResult {
    double worst_rel = 0; // over the intermediate tensors
    std::string worst_name;
    Metrics l_out;
    RouterCompare router;
};

// Runs layer `il` on llama.cpp's input rows and compares every tensor of `names` the layer dumped, plus the router.
LayerResult run_isolated(test::Gemma4Rig& rig, const DumpReader& ref, int il, const StepPlan& plan,
                         const std::vector<const char*>& names, const gpu::Stream& stream, const test::TempDir& tmp) {
    const Gemma4Config& c = rig.model->config();
    const int64_t T = int64_t(plan.tokens.size());
    const std::vector<float> in = ref.read_f32(il == 0 ? std::string("inp_scaled") : std::format("l_out-{}", il - 1));
    REQUIRE(int64_t(in.size()) == T * c.n_embd);
    auto d_res = must(gpu::DeviceBuffer::create(0, in.size() * sizeof(float)));
    gpu::copy_async(d_res.data(), in.data(), in.size() * sizeof(float), stream);
    const std::string dir = tmp.file(std::format("layer{}", il));
    must(rig.model->forward_layer_for_test(il, plan, rig.rt, as<float>(d_res.data()), stream.get(), nullptr, nullptr,
                                           dir.c_str()));
    const DumpReader got = must(DumpReader::open(dir));

    LayerResult r;
    for (const char* n : names) {
        const std::string name = std::format("{}-{}", n, il);
        const Metrics m = compare_f32(got.read_f32(name), ref.read_f32(name));
        if (std::string_view(n) == "l_out")
            r.l_out = m;
        else if (m.rel_rms > r.worst_rel) {
            r.worst_rel = m.rel_rms;
            r.worst_name = n;
        }
    }
    const std::string topk = std::format("ffn_moe_topk-{}", il);
    r.router = compare_router(got.read_i32(topk), ref.read_i32(topk),
                              ref.read_f32(std::format("ffn_moe_logits-{}", il)), T, c.n_expert, c.n_expert_used);
    std::filesystem::remove_all(dir);
    return r;
}

// llama.cpp's activations within a layer are bit-different (other kernels, fusion off), so the bounds are qwen4's:
// 5e-3 relative RMS, or 2e-2 when a near-tie flipped the router.
void check_layer(const LayerResult& r) {
    const double bound = r.router.near_tie_tokens == 0 ? 5e-3 : 2e-2;
    CHECK(r.l_out.rel_rms < bound);
    CHECK_MESSAGE(r.worst_rel < bound, r.worst_name);
    CHECK(r.router.non_tie_mismatches == 0);
}

} // namespace

TEST_CASE("gemma4 per-layer isolation and head parity vs llama.cpp") {
    const std::optional<std::string> path = test::gemma4_model_path();
    const std::optional<std::filesystem::path> short_dir = test::gemma4_fixture("dump/short");
    const std::optional<std::filesystem::path> code_dir = test::gemma4_fixture("dump/code");
    if (!path || !short_dir || !code_dir) {
        test::skip("AUTOMOE_TEST_GEMMA4_DIR and the gemma4 short/code dumps under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader short_dump = must(DumpReader::open(*short_dir));
    const DumpReader code_dump = must(DumpReader::open(*code_dir));
    const int64_t T_short = short_dump.n_tokens();
    const int64_t T_code = code_dump.n_tokens();
    REQUIRE(T_code > 2048);

    // Keep both pools below 100% residency (evictions still run) while giving L29's Q5_K/Q8_0 pool > 64 slots so
    // T=44 stays above the 8-token mmvq cutoff and runs the same MMQ q8_1 rounding as llama.cpp's dump/short.
    auto rig = test::Gemma4Rig::create(*path, int(T_code), (T_code + 63) / 64 * 64, 64, size_t(4) << 30);
    const Gemma4Config& c = rig->model->config();
    REQUIRE(c.n_layer == 30);
    const gpu::Stream stream = must(gpu::Stream::create(0));
    const test::TempDir tmp;

    // 1. Every layer on dump/short, every intermediate tensor
    const std::vector<int32_t>& short_tokens = short_dump.tokens();
    const StepPlan short_plan = rig->plan(short_tokens, 0, T_short, /*all_logits=*/true);
    const std::vector<const char*> all = {"attn_norm",      "Qcur_pos",       "Kcur_pos", "Vcur_normed",
                                          "attn_post_norm", "attn_out",       "ffn_mlp",  "ffn_moe",
                                          "ffn_post_norm",  "ffn_moe_logits", "l_out"};
    std::printf("\n[gemma4_layer] isolation on dump/short (T=%lld)\n  layer kind    l_out rel   l_out max   worst "
                "intermediate          router exact/near/non\n",
                (long long)T_short);
    double worst = 0;
    int worst_layer = -1;
    int exact = 0, near = 0, non = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        CAPTURE(il);
        const LayerResult r = run_isolated(*rig, short_dump, il, short_plan, all, stream, tmp);
        std::printf("  L%02d   %s  %.3e   %.3e   %-15s %.3e   %2d/%2d/%d\n", il,
                    c.layers[size_t(il)].sliding ? "sliding" : "global ", r.l_out.rel_rms, r.l_out.max_abs,
                    r.worst_name.c_str(), r.worst_rel, r.router.exact_tokens, r.router.near_tie_tokens,
                    r.router.non_tie_mismatches);
        if (std::max(r.l_out.rel_rms, r.worst_rel) > worst) {
            worst = std::max(r.l_out.rel_rms, r.worst_rel);
            worst_layer = il;
        }
        exact += r.router.exact_tokens;
        near += r.router.near_tie_tokens;
        non += r.router.non_tie_mismatches;
        check_layer(r);
    }
    std::printf("[gemma4_layer] short: worst rel_rms %.3e (L%02d); router exact %d/%lld, near-tie %d, non-tie %d\n",
                worst, worst_layer, exact, (long long)(T_short * c.n_layer), near, non);

    // 2. The head in isolation: result_norm, LM head and softcap from llama.cpp's last layer output
    {
        const std::vector<float> in = short_dump.read_f32("l_out-29");
        const std::vector<float> ref = short_dump.read_f32("result_output");
        auto d_res = must(gpu::DeviceBuffer::create(0, in.size() * sizeof(float)));
        gpu::copy_async(d_res.data(), in.data(), in.size() * sizeof(float), stream);
        const float* d_logits =
            must(rig->model->forward_head_for_test(short_plan, as<float>(d_res.data()), stream.get()));
        std::vector<float> got(ref.size());
        gpu::copy_async(got.data(), d_logits, got.size() * sizeof(float), stream);
        stream.sync();
        const Metrics m = compare_f32(got, ref);
        const int t1 = top1_matches(got, ref, T_short, c.n_vocab);
        std::printf("[gemma4_layer] isolated head (short): rel_rms %.3e max_abs %.3e top1 %d/%lld\n", m.rel_rms,
                    m.max_abs, t1, (long long)T_short);
        CHECK(m.rel_rms < 2e-3);
        CHECK(t1 == int(T_short));
    }

    // 3. dump/code: a sliding layer past its window and two global layers, at the full 2072-token width
    const std::vector<int32_t>& code_tokens = code_dump.tokens();
    const StepPlan code_plan = rig->plan(code_tokens, 0, T_code, /*all_logits=*/false);
    const std::vector<const char*> some = {"Kcur_pos", "attn_out", "ffn_moe_logits", "l_out"};
    for (const int il : {4, 5, 11}) {
        CAPTURE(il);
        const LayerResult r = run_isolated(*rig, code_dump, il, code_plan, some, stream, tmp);
        std::printf("[gemma4_layer] code L%02d (%s, T=%lld): l_out rel %.3e max %.3e, worst %s %.3e, router "
                    "%d/%d/%d\n",
                    il, c.layers[size_t(il)].sliding ? "sliding" : "global", (long long)T_code, r.l_out.rel_rms,
                    r.l_out.max_abs, r.worst_name.c_str(), r.worst_rel, r.router.exact_tokens, r.router.near_tie_tokens,
                    r.router.non_tie_mismatches);
        check_layer(r);
    }
}
