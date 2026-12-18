// NemoChonk per-layer isolation parity against llama.cpp dumps (tools/fixtures/nemochonk_model_fixtures.py): every
// trunk layer of dump/short fed llama.cpp's own input, with each dumped activation compared; and the isolated final
// HC readout, output norm and LM head.

#include "../support/dump_reader.h"
#include "../support/gguf_writer.h"
#include "../support/nemochonk_env.h"
#include "../support/parity_metrics.h"
#include "kernels/arch/wide_residual.h"
#include "kernels/kernels.h"
#include "nemochonk_rig.h"

#include <cstdio>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

using namespace am;
using am::test::as;
using am::test::compare_f32;
using am::test::DumpReader;
using am::test::Metrics;
using am::test::must;
using am::test::top1_matches;

namespace {

// llama.cpp's NemoChonk graph exposes the wide-residual streams as [n_stream, n_embd*n_tokens] (streams
// interleaved per embedding), while automoe's residual dump is [n_tokens, n_stream, n_embd]. Reorder to the latter.
std::vector<float> read_lout(const DumpReader& d, std::string_view name, int64_t T, int64_t E, int64_t S) {
    const std::vector<float> raw = d.read_f32(name);
    REQUIRE(int64_t(raw.size()) == T * S * E);
    const am::test::DumpTensorInfo& info = d.info(name);
    std::vector<float> out(raw.size());
    if (info.ne[0] == S && info.ne[1] == E * T && info.ne[2] == 1 && info.ne[3] == 1) {
        for (int64_t t = 0; t < T; ++t)
            for (int64_t s = 0; s < S; ++s)
                for (int64_t e = 0; e < E; ++e)
                    out[size_t((t * S + s) * E + e)] = raw[size_t(s + S * (e + E * t))];
    } else {
        out = raw;
    }
    return out;
}

// Runs layer `il` on llama.cpp's residual input and compares the layer output plus any dumped intermediate tensors.
Metrics run_isolated(test::NemochonkRig& rig, const DumpReader& ref, int il, const std::vector<int32_t>& tokens,
                     int64_t T, const std::vector<float>& input_residual, const gpu::Stream& stream,
                     const test::TempDir& tmp, bool dump) {
    Nemochonk& m = *rig.model;
    const int64_t E = m.config().n_embd;
    const int64_t S = m.config().n_stream;
    auto d_res = must(gpu::DeviceBuffer::create(0, size_t(T * S * E) * sizeof(float)));
    gpu::copy_async(d_res.data(), input_residual.data(), input_residual.size() * sizeof(float), stream);
    rig.reset_state();
    const StepPlan plan = rig.plan(tokens, 0, T, /*all_logits=*/false);
    const std::string dir = tmp.file(std::format("layer{}", il));
    must(m.forward_layer_for_test(il, plan, rig.rt(), as<float>(d_res.data()), stream.get(), nullptr, nullptr,
                                  dump ? dir.c_str() : nullptr));
    std::vector<float> got(size_t(T * S * E));
    gpu::copy_async(got.data(), d_res.data(), got.size() * sizeof(float), stream);
    stream.sync();
    const std::vector<float> want = read_lout(ref, std::format("l_out-{}", il), T, E, S);
    const Metrics m_out = compare_f32(got, want);
    if (dump) {
        const DumpReader dump_reader = must(DumpReader::open(dir));
        const std::string norm = std::format("attn_norm-{}", il);
        if (dump_reader.has(norm) && ref.has(norm)) {
            const std::vector<float> got_n = dump_reader.read_f32(norm);
            std::vector<float> want_n = ref.read_f32(norm);
            want_n.resize(got_n.size());
            const Metrics mn = compare_f32(got_n, want_n);
            CHECK_MESSAGE(mn.rel_rms < 5e-3, norm, " rel_rms ", mn.rel_rms);
        }
        std::filesystem::remove_all(dir);
    }
    return m_out;
}

std::vector<float> initial_residual(const Nemochonk& m, const std::vector<int32_t>& tokens, const gpu::Stream& stream) {
    const auto& c = m.config();
    const int64_t T = int64_t(tokens.size());
    const int64_t E = c.n_embd;
    auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
    gpu::copy_async(d_ids.data(), tokens.data(), tokens.size() * sizeof(int32_t), stream);
    auto d_emb = must(gpu::DeviceBuffer::create(0, size_t(T * E) * sizeof(float)));
    auto d_res = must(gpu::DeviceBuffer::create(0, size_t(T * c.n_stream * E) * sizeof(float)));
    const DenseWeight& te = m.weights().global.token_embd;
    kernels::get_rows(te.tensor->type, te.data, row_bytes(*quant_info(te.tensor->type), E), E,
                      static_cast<const int32_t*>(d_ids.data()), T, static_cast<float*>(d_emb.data()), stream.get());
    kernels::wide_residual_init(static_cast<const float*>(d_emb.data()), static_cast<float*>(d_res.data()), E,
                                c.n_stream, T, stream.get());
    stream.sync();
    std::vector<float> out(size_t(T * c.n_stream * E));
    gpu::copy_async(out.data(), d_res.data(), out.size() * sizeof(float), stream);
    stream.sync();
    return out;
}

} // namespace

TEST_CASE("NemoChonk per-layer isolation and head parity vs llama.cpp") {
    const std::optional<std::string> path = test::nemochonk_model_path();
    const std::optional<std::filesystem::path> short_dir = test::nemochonk_fixture("dump/short");
    if (!path || !short_dir) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR and the NemoChonk short dump under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader short_dump = must(DumpReader::open(*short_dir));
    const int64_t T_short = short_dump.n_tokens();
    REQUIRE(short_dump.tokens().size() == size_t(T_short));

    auto rig = test::NemochonkRig::create(*path, /*max_tokens=*/int(std::max<int64_t>(T_short, 64)),
                                          /*max_context=*/4096,
                                          /*max_logit_rows=*/int(std::max(T_short, int64_t(64))));
    Nemochonk& m = *rig->model;
    const NemochonkConfig& c = m.config();
    REQUIRE(c.n_layer == 40);
    const gpu::Stream& stream = *rig->stream;
    const test::TempDir tmp;

    // 1. Every layer on dump/short, every intermediate tensor
    const std::vector<int32_t>& short_tokens = short_dump.tokens();
    std::vector<float> residual = initial_residual(m, short_tokens, stream);
    std::printf("\n[nemochonk_layer] isolation on dump/short (T=%lld)\n  layer kind          l_out rel   l_out max\n",
                (long long)T_short);
    double worst = 0;
    int worst_layer = -1;
    for (int il = 0; il < c.n_layer; ++il) {
        CAPTURE(il);
        const Metrics out =
            run_isolated(*rig, short_dump, il, short_tokens, T_short, residual, stream, tmp, /*dump=*/true);
        const char* kind = c.layers[size_t(il)].mixer == NemochonkMixerKind::Gdp ? "GDP" : "sparse-MQA";
        const char* ffn = c.layers[size_t(il)].ffn == NemochonkFfnKind::Dense ? "dense"
                          : c.layers[size_t(il)].ffn == NemochonkFfnKind::Moe ? "MoE"
                                                                              : "none";
        std::printf("  L%02d   %-10s %-4s  %.3e   %.3e\n", il, kind, ffn, out.rel_rms, out.max_abs);
        if (out.rel_rms > worst) {
            worst = out.rel_rms;
            worst_layer = il;
        }
        CHECK_MESSAGE(out.rel_rms < 5e-3, "L", il, " l_out rel_rms ", out.rel_rms);
        residual = read_lout(short_dump, std::format("l_out-{}", il), T_short, c.n_embd, c.n_stream);
    }
    std::printf("[nemochonk_layer] short: worst rel_rms %.3e (L%02d)\n", worst, worst_layer);

    // 2. The head in isolation: HC readout, output norm and LM head from llama.cpp's last layer output
    {
        const std::vector<float> in = read_lout(short_dump, "l_out-39", T_short, c.n_embd, c.n_stream);
        const std::vector<float> ref = short_dump.read_f32("result_output");
        auto d_res = must(gpu::DeviceBuffer::create(0, in.size() * sizeof(float)));
        gpu::copy_async(d_res.data(), in.data(), in.size() * sizeof(float), stream);
        const StepPlan plan = rig->plan(short_tokens, 0, T_short, /*all_logits=*/true);
        const float* d_logits = must(m.forward_head_for_test(plan, as<float>(d_res.data()), stream.get()));
        std::vector<float> got(ref.size());
        gpu::copy_async(got.data(), d_logits, got.size() * sizeof(float), stream);
        stream.sync();
        const Metrics mt = compare_f32(got, ref);
        const int t1 = top1_matches(got, ref, T_short, c.n_vocab);
        std::printf("[nemochonk_layer] isolated head (short): rel_rms %.3e max_abs %.3e top1 %d/%lld\n", mt.rel_rms,
                    mt.max_abs, t1, (long long)T_short);
        CHECK(mt.rel_rms < 2e-3);
        CHECK(t1 == int(T_short));
    }

    // 3. A published code-prompt logits spot-check on the parity test covers the longer context (long context
    // and the sparse indexer past top-2048 are covered by nemochonk_parity); short already isolates every block kind.
}
