// Per-layer isolation parity (all 40 trunk layers), full end-to-end forward parity
// (single-shot vs chunked prefill + decode), code-dump spot-check (GDN chunked, QSA, head),
// and --debug dump=layers smoke test against the llama.cpp dumps.
// All of it with the expert cache at its floor, and an evicting cache bit-identical to one that never
// evicts.

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/gguf_writer.h"
#include "../support/ram_budget.h"
#include "../support/reference_model.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/sampler.h"
#include "model/qwen4/qwen4.h"
#include "runtime/moe.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

using namespace am;
using am::test::as;
using am::test::DumpReader;
using am::test::must;

namespace {

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n) {
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs};
}

Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    return compare_f32(got.data(), ref.data(), got.size());
}

int argmax_row(const float* row, int64_t n) {
    int best = 0;
    float best_v = row[0];
    for (int64_t i = 1; i < n; ++i) {
        if (row[i] > best_v) {
            best_v = row[i];
            best = int(i);
        }
    }
    return best;
}

int top1_matches(const std::vector<float>& a, const std::vector<float>& b, int64_t T, int64_t n_vocab) {
    REQUIRE(a.size() == size_t(T * n_vocab));
    REQUIRE(b.size() == size_t(T * n_vocab));
    int match = 0;
    for (int64_t t = 0; t < T; ++t) {
        if (argmax_row(a.data() + t * n_vocab, n_vocab) == argmax_row(b.data() + t * n_vocab, n_vocab))
            ++match;
    }
    return match;
}

struct KldStats {
    double mean = 0.0;
    double median = 0.0;
    double max = 0.0;
};

// KL(ref || got) per position over full softmax.
KldStats compute_kld(const std::vector<float>& got, const std::vector<float>& ref, int64_t T, int64_t n_vocab) {
    REQUIRE(got.size() == size_t(T * n_vocab));
    REQUIRE(ref.size() == size_t(T * n_vocab));
    std::vector<double> per_tok(static_cast<size_t>(T), 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const float* g = got.data() + t * n_vocab;
        const float* r = ref.data() + t * n_vocab;
        double mg = g[0], mr = r[0];
        for (int64_t i = 1; i < n_vocab; ++i) {
            mg = std::max(mg, double(g[i]));
            mr = std::max(mr, double(r[i]));
        }
        double zg = 0.0, zr = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            zg += std::exp(double(g[i]) - mg);
            zr += std::exp(double(r[i]) - mr);
        }
        const double lzg = mg + std::log(zg);
        const double lzr = mr + std::log(zr);
        double kl = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            const double log_pr = double(r[i]) - lzr;
            const double pr = std::exp(log_pr);
            const double log_pg = double(g[i]) - lzg;
            if (pr > 0.0)
                kl += pr * (log_pr - log_pg);
        }
        per_tok[size_t(t)] = std::max(0.0, kl);
    }
    double sum = 0.0, mx = 0.0;
    for (double v : per_tok) {
        sum += v;
        mx = std::max(mx, v);
    }
    std::sort(per_tok.begin(), per_tok.end());
    const double med =
        (T % 2 == 1) ? per_tok[size_t(T / 2)] : 0.5 * (per_tok[size_t(T / 2 - 1)] + per_tok[size_t(T / 2)]);
    return {sum / double(T), med, mx};
}

struct RouterCompare {
    int exact_tokens = 0;
    int near_tie_tokens = 0;
    int non_tie_mismatches = 0;
};

RouterCompare compare_router(const std::vector<int32_t>& got_ids, const std::vector<int32_t>& ref_ids,
                             const std::vector<float>& ref_logits, int64_t T, int n_expert, int top_k) {
    RouterCompare rc;
    for (int64_t t = 0; t < T; ++t) {
        std::set<int32_t> got_set(got_ids.begin() + std::ptrdiff_t(t * top_k),
                                  got_ids.begin() + std::ptrdiff_t((t + 1) * top_k));
        std::set<int32_t> ref_set(ref_ids.begin() + std::ptrdiff_t(t * top_k),
                                  ref_ids.begin() + std::ptrdiff_t((t + 1) * top_k));
        if (got_set == ref_set) {
            ++rc.exact_tokens;
            continue;
        }
        // Check logit gap at the top-k boundary in reference logits.
        float min_ref = 1e30f;
        float max_got_only = -1e30f;
        for (int32_t e : ref_set)
            min_ref = std::min(min_ref, ref_logits[size_t(t * n_expert + e)]);
        for (int32_t e : got_set)
            if (!ref_set.count(e))
                max_got_only = std::max(max_got_only, ref_logits[size_t(t * n_expert + e)]);
        if (std::abs(min_ref - max_got_only) < 1e-2f)
            ++rc.near_tie_tokens;
        else
            ++rc.non_tie_mismatches;
    }
    return rc;
}

} // namespace

TEST_CASE("40-layer isolation parity, full forward parity, code spot-check, and dump_dir") {
    const std::optional<std::filesystem::path> short_dir = am::test::fixture_dump_dir("short");
    const std::optional<std::filesystem::path> code_dir = am::test::fixture_dump_dir("code");
    const std::optional<std::vector<std::string>> model_paths = am::test::reference_paths();
    if (!short_dir || !code_dir || !model_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and the short/code dumps under AUTOMOE_TEST_DATA are required");
        return;
    }

    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const DumpReader short_dump = must(DumpReader::open(*short_dir));
    const DumpReader code_dump = must(DumpReader::open(*code_dir));
    const int64_t T_short = short_dump.n_tokens();
    REQUIRE(T_short == 54);
    REQUIRE(int64_t(short_dump.tokens().size()) == T_short);

    const GgufModel model = must(GgufModel::open(*model_paths));
    Qwen4 q = must(Qwen4::load(model, 0));
    const Qwen4Config& c = q.config();
    REQUIRE(c.n_layer == 40);

    ExpertStore store = must(ExpertStore::load(q.moe_layers(), detect_cpu(), am::test::default_ram_budget()));
    constexpr int kMaxTokens = 64; // covers short (54) and code spot-check (64)
    // The expert cache at its floor, so every section below also runs through evictions.
    MoeExecutor moe = must(MoeExecutor::create(store, 0, kMaxTokens, MoeExecutor::cache_floor_bytes(store)));
    KvPool kv = must(KvPool::create(0, c.kv_geometry(64), 4));
    StateSlots states = must(StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve({.max_tokens = kMaxTokens,
                    .max_seqs = 2,
                    .max_context = 4 * 64,
                    .max_logit_rows = kMaxTokens,
                    .page_tokens = 64}));
    RowStore ple_rows = must(RowStore::open(*q.weights().global.ple_table, (*model_paths)[1], 4));

    const ModelRuntime rt{.moe = &moe, .kv = &kv, .states = &states, .ple_rows = &ple_rows};
    const int slot0 = states.allocate();
    const int slot1 = states.allocate();
    const int page0 = kv.allocate();
    const int page1 = kv.allocate();
    REQUIRE(slot0 >= 0);
    REQUIRE(slot1 >= 0);
    REQUIRE(page0 >= 0);
    REQUIRE(page1 >= 0);
    const int32_t pages0[1] = {page0};
    const int32_t pages1[1] = {page1};

    // -------------------------------------------------------------------------
    // 1. Per-layer isolation parity across all 40 trunk layers on dump/short
    // -------------------------------------------------------------------------
    const int64_t res_elems_short = T_short * c.hc_count * c.n_embd;
    auto d_res = must(gpu::DeviceBuffer::create(0, size_t(kMaxTokens * c.hc_count * c.n_embd) * sizeof(float)));
    auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T_short * c.n_expert_used) * sizeof(int32_t)));
    auto d_w = must(gpu::DeviceBuffer::create(0, size_t(T_short * c.n_expert_used) * sizeof(float)));

    StepPlan short_plan;
    short_plan.tokens = short_dump.tokens();
    short_plan.seqs = {{.state_slot = slot0,
                        .first_token = 0,
                        .n_tokens = int(T_short),
                        .start_pos = 0,
                        .kv_pages = pages0,
                        .ple_prev_tokens = {}}};
    short_plan.all_logits = true;

    double worst_layer_rel_rms = 0.0;
    int worst_layer_idx = -1;
    int total_router_exact = 0;
    int total_router_near_tie = 0;
    int total_router_non_tie = 0;

    std::printf("\n[layer_parity] Per-layer isolation on dump/short (T=%lld):\n", (long long)T_short);
    std::printf("  layer kind    rel_rms     max_abs     router_exact  near_tie  non_tie\n");
    for (int il = 0; il < c.n_layer; ++il) {
        CAPTURE(il);
        const std::string in_name = (il == 0) ? std::string("hc_init") : std::format("l_last-{}", il - 1);
        const std::vector<float> res_in = short_dump.read_f32(in_name);
        const std::vector<float> res_ref = short_dump.read_f32(std::format("l_last-{}", il));
        const std::vector<int32_t> ref_ids = short_dump.read_i32(std::format("ffn_moe_topk-{}", il));
        const std::vector<float> ref_rlogits = short_dump.read_f32(std::format("ffn_moe_logits-{}", il));

        states.reset(slot0, stream);
        gpu::copy_async(d_res.data(), res_in.data(), size_t(res_elems_short) * sizeof(float), stream);
        must(q.forward_layer_for_test(il, short_plan, rt, as<float>(d_res.data()), stream.get(),
                                      as<int32_t>(d_ids.data()), as<float>(d_w.data())));

        std::vector<float> res_got(static_cast<size_t>(res_elems_short));
        std::vector<int32_t> ids_got(size_t(T_short * c.n_expert_used));
        gpu::copy_async(res_got.data(), d_res.data(), res_got.size() * sizeof(float), stream);
        gpu::copy_async(ids_got.data(), d_ids.data(), ids_got.size() * sizeof(int32_t), stream);
        stream.sync();

        const Metrics m = compare_f32(res_got, res_ref);
        const RouterCompare rc = compare_router(ids_got, ref_ids, ref_rlogits, T_short, c.n_expert, c.n_expert_used);
        if (m.rel_rms > worst_layer_rel_rms) {
            worst_layer_rel_rms = m.rel_rms;
            worst_layer_idx = il;
        }
        total_router_exact += rc.exact_tokens;
        total_router_near_tie += rc.near_tie_tokens;
        total_router_non_tie += rc.non_tie_mismatches;

        const char* kind = c.layers[size_t(il)].ple                       ? "GDN+PLE"
                           : c.layers[size_t(il)].mixer == MixerKind::Qsa ? "QSA    "
                                                                          : "GDN    ";
        std::printf("  L%02d   %s %.3e   %.3e   %2d/%lld         %2d        %2d\n", il, kind, m.rel_rms, m.max_abs,
                    rc.exact_tokens, (long long)T_short, rc.near_tie_tokens, rc.non_tie_mismatches);

        // Tighter bound when all 54 tokens pick the exact same top-8 set; allow up to 2e-2 when near-ties flip.
        if (rc.near_tie_tokens == 0)
            CHECK(m.rel_rms < 5e-3);
        else
            CHECK(m.rel_rms < 2e-2);
        CHECK(rc.non_tie_mismatches == 0);
    }
    std::printf("[layer_parity] Worst layer: L%02d rel_rms=%.3e | Router exact: %d/%lld (near_tie=%d, non_tie=%d)\n",
                worst_layer_idx, worst_layer_rel_rms, total_router_exact, (long long)(T_short * c.n_layer),
                total_router_near_tie, total_router_non_tie);

    // Isolated final head on dump/short
    {
        const std::vector<float> res_in = short_dump.read_f32("l_last-39");
        const std::vector<float> ref_logits = short_dump.read_f32("result_output");
        gpu::copy_async(d_res.data(), res_in.data(), size_t(res_elems_short) * sizeof(float), stream);
        const float* d_logits = must(q.forward_head_for_test(short_plan, as<float>(d_res.data()), stream.get()));
        std::vector<float> got_logits(ref_logits.size());
        gpu::copy_async(got_logits.data(), d_logits, got_logits.size() * sizeof(float), stream);
        stream.sync();
        const Metrics m = compare_f32(got_logits, ref_logits);
        const int t1 = top1_matches(got_logits, ref_logits, T_short, c.n_vocab);
        std::printf("[layer_parity] Isolated head (short): rel_rms=%.3e max_abs=%.3e top1=%d/%lld\n", m.rel_rms,
                    m.max_abs, t1, (long long)T_short);
        CHECK(m.rel_rms < 2e-3);
        CHECK(t1 == int(T_short));
    }

    // -------------------------------------------------------------------------
    // 2. Full end-to-end forward on dump/short: single-shot + dump_dir, and
    //    chunked prefill (32) + token-by-token decode (22)
    // -------------------------------------------------------------------------
    const std::vector<float> ref_logits_short = short_dump.read_f32("result_output");
    am::test::TempDir tmp;
    const std::filesystem::path dump_out_dir = std::filesystem::path(tmp.file("short_dump"));

    states.reset(slot0, stream);
    const float* d_full_logits = must(q.forward(short_plan, rt, stream.get(), dump_out_dir.c_str()));
    std::vector<float> full_logits(ref_logits_short.size());
    gpu::copy_async(full_logits.data(), d_full_logits, full_logits.size() * sizeof(float), stream);
    stream.sync();

    const Metrics m_full = compare_f32(full_logits, ref_logits_short);
    const int t1_full = top1_matches(full_logits, ref_logits_short, T_short, c.n_vocab);
    const KldStats kl_full = compute_kld(full_logits, ref_logits_short, T_short, c.n_vocab);
    std::printf("[layer_parity] E2E single-shot vs dump/short: rel_rms=%.3e max_abs=%.3e top1=%d/%lld "
                "KLD(mean=%.4f med=%.4f max=%.3f)\n",
                m_full.rel_rms, m_full.max_abs, t1_full, (long long)T_short, kl_full.mean, kl_full.median, kl_full.max);
    // Measured llama.cpp fused vs unfused on short: rel-RMS 0.17, top-1 52/54, KLD mean 0.21, med 0.014.
    // Base 8968015 for all three comparisons below is in the comment on the chunked one.
    CHECK(m_full.rel_rms < 0.25);
    CHECK(t1_full >= 47);
    CHECK(kl_full.median < 0.05);

    // Verify --debug dump=layers output via DumpReader
    {
        const DumpReader dr = must(DumpReader::open(dump_out_dir));
        CHECK(dr.n_tokens() == T_short);
        CHECK(dr.tokens() == short_dump.tokens());
        CHECK(dr.has("model.input_embed"));
        CHECK(dr.has("hc_init"));
        CHECK(dr.has("ple_embd"));
        CHECK(dr.has("l_last-0"));
        CHECK(dr.has("l_last-39"));
        CHECK(dr.has("ffn_moe_topk-0"));
        CHECK(dr.has("ffn_moe_topk-39"));
        CHECK(dr.has("result_norm"));
        CHECK(dr.has("result_output"));
        CHECK(compare_f32(dr.read_f32("result_output"), full_logits).max_abs == 0.0);
    }

    // Chunked prefill (32 tokens) + decode token-by-token (22 steps)
    states.reset(slot1, stream);
    std::vector<float> chunked_logits(ref_logits_short.size());
    constexpr int kPrefillChunk = 32;
    {
        StepPlan p;
        p.tokens = std::span(short_dump.tokens()).subspan(0, kPrefillChunk);
        p.seqs = {{.state_slot = slot1,
                   .first_token = 0,
                   .n_tokens = kPrefillChunk,
                   .start_pos = 0,
                   .kv_pages = pages1,
                   .ple_prev_tokens = {}}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        gpu::copy_async(chunked_logits.data(), d_out, size_t(kPrefillChunk * c.n_vocab) * sizeof(float), stream);
    }
    const int prev_k = c.ple_ngram - 1;
    for (int pos = kPrefillChunk; pos < int(T_short); ++pos) {
        StepPlan p;
        p.tokens = std::span(short_dump.tokens()).subspan(size_t(pos), 1);
        const int prev_start = std::max(0, pos - prev_k);
        p.seqs = {{
            .state_slot = slot1,
            .first_token = 0,
            .n_tokens = 1,
            .start_pos = pos,
            .kv_pages = pages1,
            .ple_prev_tokens = std::span(short_dump.tokens()).subspan(size_t(prev_start), size_t(pos - prev_start)),
        }};
        p.all_logits = false;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        gpu::copy_async(chunked_logits.data() + size_t(pos * c.n_vocab), d_out, size_t(c.n_vocab) * sizeof(float),
                        stream);
    }
    stream.sync();

    const Metrics m_chk_vs_full = compare_f32(chunked_logits, full_logits);
    const int t1_chk_vs_full = top1_matches(chunked_logits, full_logits, T_short, c.n_vocab);
    const KldStats kl_chk_vs_full = compute_kld(chunked_logits, full_logits, T_short, c.n_vocab);
    const Metrics m_chk_vs_ref = compare_f32(chunked_logits, ref_logits_short);
    const int t1_chk_vs_ref = top1_matches(chunked_logits, ref_logits_short, T_short, c.n_vocab);
    const KldStats kl_chk_vs_ref = compute_kld(chunked_logits, ref_logits_short, T_short, c.n_vocab);
    std::printf("[layer_parity] Chunked(32)+decode vs single-shot: rel_rms=%.3e max_abs=%.3e top1=%d/%lld "
                "KLD(mean=%.4f med=%.4f max=%.3f)\n",
                m_chk_vs_full.rel_rms, m_chk_vs_full.max_abs, t1_chk_vs_full, (long long)T_short, kl_chk_vs_full.mean,
                kl_chk_vs_full.median, kl_chk_vs_full.max);
    std::printf("[layer_parity] Chunked(32)+decode vs dump/short:  rel_rms=%.3e max_abs=%.3e top1=%d/%lld "
                "KLD(mean=%.4f med=%.4f max=%.3f)\n",
                m_chk_vs_ref.rel_rms, m_chk_vs_ref.max_abs, t1_chk_vs_ref, (long long)T_short, kl_chk_vs_ref.mean,
                kl_chk_vs_ref.median, kl_chk_vs_ref.max);
    CHECK(m_chk_vs_full.rel_rms < 0.25);
    // Top-1 bounds sit 2 below the measured value on this branch. Base 8968015 / branch, three comparisons:
    //   single-shot vs dump/short:        top1 49/54 (rel-RMS 1.92e-1, KLD med 0.019) -> 49/54 (1.99e-1, 0.021)
    //   chunked(32)+decode vs single:     top1 52/54 (rel-RMS 1.96e-1, KLD med 0.024) -> 45/54 (1.92e-1, 0.018)
    //   chunked(32)+decode vs dump/short: top1 48/54 (rel-RMS 1.90e-1, KLD med 0.018) -> 49/54 (1.96e-1, 0.012)
    // The chunked run puts its 32-token prefill on the tensor-core attention kernel and its 22 decode steps on the
    // SIMT one, so that comparison now also carries the two kernels' fp32 accumulation order (the hi/lo
    // split removes the f16 rounding, kernel test rel-RMS ~1e-6). Its rel-RMS and KLD are unchanged; the top-1 count
    // moves because this comparison's near-ties are chaotic - forcing the SIMT path on this branch reproduces the
    // base column exactly (52/54, 1.96e-1, 0.024), and the isolated per-layer table against the dump matches base to
    // four digits (L23 1.245e-2 and router 2148/2160 on both).
    CHECK(t1_chk_vs_full >= 43);
    CHECK(kl_chk_vs_full.median < 0.05);
    CHECK(m_chk_vs_ref.rel_rms < 0.25);
    CHECK(t1_chk_vs_ref >= 47);
    CHECK(kl_chk_vs_ref.median < 0.05);

    // -------------------------------------------------------------------------
    // 3. Spot-check dump/code: L01 (GDN+PLE, T=64 chunked), L02 (GDN, T=64
    //    chunked), L03 (QSA, T=64), and final head (last 64 positions)
    // -------------------------------------------------------------------------
    constexpr int64_t kCodeWin = 64;
    const int64_t res_elems_code = kCodeWin * c.hc_count * c.n_embd;
    StepPlan code_plan;
    code_plan.tokens = std::span(code_dump.tokens()).subspan(0, kCodeWin);
    code_plan.seqs = {{.state_slot = slot0,
                       .first_token = 0,
                       .n_tokens = int(kCodeWin),
                       .start_pos = 0,
                       .kv_pages = pages0,
                       .ple_prev_tokens = {}}};
    code_plan.all_logits = true;

    for (int il : {1, 2, 3}) {
        CAPTURE(il);
        const std::vector<float> in_all = code_dump.read_f32(std::format("l_last-{}", il - 1));
        const std::vector<float> ref_all = code_dump.read_f32(std::format("l_last-{}", il));
        REQUIRE(in_all.size() == size_t(2 * res_elems_code));
        REQUIRE(ref_all.size() == size_t(2 * res_elems_code));

        states.reset(slot0, stream);
        gpu::copy_async(d_res.data(), in_all.data(), size_t(res_elems_code) * sizeof(float), stream);
        must(q.forward_layer_for_test(il, code_plan, rt, as<float>(d_res.data()), stream.get()));

        std::vector<float> got(static_cast<size_t>(res_elems_code));
        gpu::copy_async(got.data(), d_res.data(), got.size() * sizeof(float), stream);
        stream.sync();

        const Metrics m = compare_f32(got.data(), ref_all.data(), size_t(res_elems_code));
        const char* kind = c.layers[size_t(il)].ple                       ? "GDN+PLE"
                           : c.layers[size_t(il)].mixer == MixerKind::Qsa ? "QSA"
                                                                          : "GDN";
        std::printf("[layer_parity] Code spot-check L%02d (%s, T=64): rel_rms=%.3e max_abs=%.3e\n", il, kind, m.rel_rms,
                    m.max_abs);
        CHECK(m.rel_rms < 5e-3);
    }

    // Final head on dump/code last 64 positions (rows 1771..1834)
    {
        const std::vector<float> in_all = code_dump.read_f32("l_last-39");
        const std::vector<float> ref_logits = code_dump.read_f32("result_output");
        REQUIRE(in_all.size() == size_t(2 * res_elems_code));
        REQUIRE(ref_logits.size() == size_t(kCodeWin * c.n_vocab));

        gpu::copy_async(d_res.data(), in_all.data() + res_elems_code, size_t(res_elems_code) * sizeof(float), stream);
        const float* d_logits = must(q.forward_head_for_test(code_plan, as<float>(d_res.data()), stream.get()));
        std::vector<float> got_logits(ref_logits.size());
        gpu::copy_async(got_logits.data(), d_logits, got_logits.size() * sizeof(float), stream);
        stream.sync();

        const Metrics m = compare_f32(got_logits, ref_logits);
        const int t1 = top1_matches(got_logits, ref_logits, kCodeWin, c.n_vocab);
        std::printf("[layer_parity] Code spot-check head (last 64):  rel_rms=%.3e max_abs=%.3e top1=%d/%lld\n",
                    m.rel_rms, m.max_abs, t1, (long long)kCodeWin);
        CHECK(m.rel_rms < 2e-3);
        CHECK(t1 == int(kCodeWin));
    }

    // -------------------------------------------------------------------------
    // 4. End-to-end generation smoke test: ChatTemplate -> Tokenizer -> prefill
    //    + 16 greedy decode steps via kernels::sample_tokens -> Detokenizer
    // -------------------------------------------------------------------------
    {
        const Tokenizer tok = must(Tokenizer::from_gguf(model));
        const ChatTemplate tmpl = must(ChatTemplate::from_gguf(model, tok));
        const nlohmann::ordered_json req = {
            {"messages",
             {{{"role", "user"}, {"content", "What is the capital of France? Answer in one short sentence."}}}},
            {"chat_template_kwargs", {{"enable_thinking", false}}},
        };
        const std::string rendered = must(tmpl.apply(req, /*add_generation_prompt=*/true));
        std::vector<int32_t> seq_tokens = tok.encode(rendered, /*parse_special=*/true);
        REQUIRE(!seq_tokens.empty());
        REQUIRE(int64_t(seq_tokens.size()) + 16 <= 128);

        states.reset(slot0, stream);
        const std::vector<int32_t> gen_pages{page0, page1};
        const size_t ws_bytes = kernels::sample_workspace_bytes(1, c.n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        auto d_params = must(gpu::DeviceBuffer::create(0, sizeof(kernels::SamplingParams)));
        const kernels::SamplingParams greedy{.temperature = 0.0f};
        gpu::copy_async(d_params.data(), &greedy, sizeof(greedy), stream);
        auto pinned_id = must(gpu::PinnedBuffer::create(sizeof(int32_t)));

        // Prefill prompt (all_logits=false -> returns logits for the last prompt token)
        StepPlan pre;
        pre.tokens = seq_tokens;
        pre.seqs = {{.state_slot = slot0,
                     .first_token = 0,
                     .n_tokens = int(seq_tokens.size()),
                     .start_pos = 0,
                     .kv_pages = gen_pages,
                     .ple_prev_tokens = {}}};
        pre.all_logits = false;
        const float* d_logits = must(q.forward(pre, rt, stream.get()));

        std::vector<float> h_logits(size_t(c.n_vocab));
        gpu::copy_async(h_logits.data(), d_logits, h_logits.size() * sizeof(float), stream);
        kernels::sample_tokens(d_logits, 1, c.n_vocab, as<const kernels::SamplingParams>(d_params.data()),
                               static_cast<int32_t*>(pinned_id.device_ptr()), d_ws.data(), ws_bytes, stream.get());
        stream.sync();
        for (float v : h_logits)
            REQUIRE(std::isfinite(v));

        Detokenizer detok(tok);
        std::string generated;
        constexpr int kGenSteps = 16;
        for (int step = 0; step < kGenSteps; ++step) {
            const int32_t next_id = *static_cast<const int32_t*>(pinned_id.host());
            REQUIRE(next_id >= 0);
            REQUIRE(next_id < c.n_vocab);
            generated += detok.push(next_id);
            seq_tokens.push_back(next_id);
            if (step + 1 == kGenSteps)
                break;

            const int pos = int(seq_tokens.size()) - 1;
            const int prev_start = std::max(0, pos - prev_k);
            StepPlan dec;
            dec.tokens = std::span(seq_tokens).subspan(size_t(pos), 1);
            dec.seqs = {{
                .state_slot = slot0,
                .first_token = 0,
                .n_tokens = 1,
                .start_pos = pos,
                .kv_pages = gen_pages,
                .ple_prev_tokens = std::span(seq_tokens).subspan(size_t(prev_start), size_t(pos - prev_start)),
            }};
            dec.all_logits = false;
            const float* d_step_logits = must(q.forward(dec, rt, stream.get()));
            gpu::copy_async(h_logits.data(), d_step_logits, h_logits.size() * sizeof(float), stream);
            kernels::sample_tokens(d_step_logits, 1, c.n_vocab, as<const kernels::SamplingParams>(d_params.data()),
                                   static_cast<int32_t*>(pinned_id.device_ptr()), d_ws.data(), ws_bytes, stream.get());
            stream.sync();
            for (float v : h_logits)
                REQUIRE(std::isfinite(v));
        }
        generated += detok.flush();
        std::printf("[layer_parity] Generation smoke (16 greedy tokens): \"%s\"\n", generated.c_str());
        CHECK(!generated.empty());
        CHECK(generated.find("Paris") != std::string::npos);
    }

    // -------------------------------------------------------------------------
    // 5. Expert cache: 4 prefill + 8 decode tokens through the floor cache (warm from the sections above, evicting)
    //    and through a 9 GiB cache that never evicts (each pool's share holds 12 tokens x 8 routes per layer) give
    //    bit-identical logits.
    // -------------------------------------------------------------------------
    {
        constexpr int kPrefill = 4, kDecode = 8, kSeq = kPrefill + kDecode;
        MoeExecutor big = must(MoeExecutor::create(store, 0, kMaxTokens, size_t(9) << 30));
        const auto run_seq = [&](MoeExecutor& exec) {
            const ModelRuntime r{.moe = &exec, .kv = &kv, .states = &states, .ple_rows = &ple_rows};
            states.reset(slot1, stream);
            std::vector<float> logits(size_t(kSeq * c.n_vocab));
            StepPlan p;
            p.tokens = std::span(short_dump.tokens()).subspan(0, kPrefill);
            p.seqs = {{.state_slot = slot1,
                       .first_token = 0,
                       .n_tokens = kPrefill,
                       .start_pos = 0,
                       .kv_pages = pages1,
                       .ple_prev_tokens = {}}};
            p.all_logits = true;
            gpu::copy_async(logits.data(), must(q.forward(p, r, stream.get())),
                            size_t(kPrefill * c.n_vocab) * sizeof(float), stream);
            for (int pos = kPrefill; pos < kSeq; ++pos) {
                p.tokens = std::span(short_dump.tokens()).subspan(size_t(pos), 1);
                p.seqs = {
                    {.state_slot = slot1,
                     .first_token = 0,
                     .n_tokens = 1,
                     .start_pos = pos,
                     .kv_pages = pages1,
                     .ple_prev_tokens = std::span(short_dump.tokens()).subspan(size_t(pos - prev_k), size_t(prev_k))}};
                p.all_logits = false;
                gpu::copy_async(logits.data() + size_t(pos * c.n_vocab), must(q.forward(p, r, stream.get())),
                                size_t(c.n_vocab) * sizeof(float), stream);
            }
            stream.sync();
            return logits;
        };
        // Misses per pool between two snapshots. A pool that missed more than its slots evicted; a fresh pool fills its
        // empty slots first, so one that missed at most its slots never evicted.
        const auto pool_misses = [](const MoeCacheStats& before, const MoeCacheStats& after) {
            std::vector<uint64_t> m(after.pools.size(), 0);
            for (size_t l = 0; l < after.layers.size(); ++l)
                if (after.layers[l].pool >= 0)
                    m[size_t(after.layers[l].pool)] += after.layers[l].misses - before.layers[l].misses;
            return m;
        };
        const MoeCacheStats floor0 = moe.stats(stream.get());
        const MoeCacheStats big0 = big.stats(stream.get());
        const std::vector<float> at_floor = run_seq(moe);
        const std::vector<float> never = run_seq(big);
        const MoeCacheStats floor1 = moe.stats(stream.get());
        const MoeCacheStats big1 = big.stats(stream.get());
        const auto mf = pool_misses(floor0, floor1);
        const auto mb = pool_misses(big0, big1);
        bool floor_evicted = false;
        for (size_t pi = 0; pi < big1.pools.size(); ++pi) {
            CAPTURE(pi);
            std::printf("[layer_parity] Cache pool %s: floor %d slots, %llu misses; 9 GiB %d slots, %llu misses\n",
                        big1.pools[pi].layout.c_str(), floor1.pools[pi].slots, (unsigned long long)mf[pi],
                        big1.pools[pi].slots, (unsigned long long)mb[pi]);
            floor_evicted = floor_evicted || mf[pi] > uint64_t(floor1.pools[pi].slots);
            CHECK(mb[pi] <= uint64_t(big1.pools[pi].slots));
        }
        // Pigeonhole: a pool that missed more often than it has slots in one run must have reused a slot. The floor
        // gives a pool only 28-34 slots per layer, fewer than the experts these 12 tokens route to in a layer that the
        // earlier sections left uncached (measured: 470 misses on 453 slots in the Q5_K/Q5_K/Q6_K pool).
        CHECK(floor_evicted);
        CHECK(std::memcmp(at_floor.data(), never.data(), at_floor.size() * sizeof(float)) == 0);
    }
}
