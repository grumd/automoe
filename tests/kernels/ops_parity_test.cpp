// Ops parity against the short activation dump of Qwen4-35B-A3B-UD-Q4_K_XL
// ($AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl/dump/short) on 3 layers:
// layer 0 (GDN), layer 3 (QSA), and layer 39 (QSA).

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "gguf/gguf.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "kernels/norm.h"
#include "kernels/rope.h"
#include "kernels/router.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace am;
using am::test::as;
using am::test::DumpReader;
using am::test::must;

namespace {

constexpr float kRmsEps = 1e-6f;
constexpr float kRopeBase = 1e7f;

std::filesystem::path reference_gguf_path() {
    const char* env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    const std::filesystem::path dir =
        env != nullptr && *env != '\0'
            ? std::filesystem::path(env)
            : std::filesystem::path("<hf-hub>/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
                                    "85a51187d937d87d799be9a10fa30732ee31432c");
    const std::filesystem::path p = dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!std::filesystem::exists(p))
        FAIL("reference model file not found: ", p.string(), " (set AUTOMOE_TEST_MODEL_DIR)");
    return p;
}

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    size_t exact_mismatches = 0;
};

Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0)
            ++exact;
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs, exact};
}

template <class T>
gpu::DeviceBuffer upload(const std::vector<T>& v, const gpu::Stream& stream) {
    auto buf = must(gpu::DeviceBuffer::create(0, std::max<size_t>(v.size(), 1) * sizeof(T)));
    if (!v.empty())
        gpu::copy_async(buf.data(), v.data(), v.size() * sizeof(T), stream);
    return buf;
}

gpu::DeviceBuffer upload_tensor_f32(const GgufModel& model, std::string_view name, const gpu::Stream& stream) {
    const TensorInfo* t = model.tensor(name);
    REQUIRE(t != nullptr);
    REQUIRE(t->type == QuantType::F32);
    auto buf = must(gpu::DeviceBuffer::create(0, t->bytes));
    gpu::copy_async(buf.data(), t->data, t->bytes, stream);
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

void check_router_layer(const DumpReader& dump, int il, const gpu::Stream& stream) {
    const int64_t T = dump.n_tokens();
    constexpr int n_expert = 256;
    constexpr int top_k = 8;

    const auto logits = dump.read_f32(std::format("ffn_moe_logits-{}", il));
    const auto ref_ids = dump.read_i32(std::format("ffn_moe_topk-{}", il));
    const auto ref_w = dump.read_f32(std::format("ffn_moe_weights_norm-{}", il));

    auto d_logits = upload(logits, stream);
    auto d_ids = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(int32_t)));
    auto d_w = must(gpu::DeviceBuffer::create(0, size_t(T * top_k) * sizeof(float)));
    kernels::router_topk(as<float>(d_logits.data()), as<int32_t>(d_ids.data()), as<float>(d_w.data()), T, n_expert,
                         top_k, n_expert, stream.get());
    const auto got_ids = download<int32_t>(d_ids, size_t(T * top_k), stream);
    const auto got_w = download<float>(d_w, size_t(T * top_k), stream);

    int set_mismatches = 0;
    int near_tie_flips = 0;
    double max_w_diff = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        std::set<int32_t> got_set(got_ids.begin() + std::ptrdiff_t(t * top_k),
                                  got_ids.begin() + std::ptrdiff_t((t + 1) * top_k));
        std::set<int32_t> ref_set(ref_ids.begin() + std::ptrdiff_t(t * top_k),
                                  ref_ids.begin() + std::ptrdiff_t((t + 1) * top_k));
        if (got_set != ref_set) {
            // Check whether the swapped experts are within 1e-5 logit gap (near-tie).
            float min_ref_logit = 1e30f;
            float max_got_only = -1e30f;
            for (int32_t e : ref_set)
                min_ref_logit = std::min(min_ref_logit, logits[size_t(t * n_expert + e)]);
            for (int32_t e : got_set)
                if (!ref_set.count(e))
                    max_got_only = std::max(max_got_only, logits[size_t(t * n_expert + e)]);
            if (std::abs(min_ref_logit - max_got_only) < 1e-5f)
                ++near_tie_flips;
            else
                ++set_mismatches;
        }
        for (int j = 0; j < top_k; ++j)
            max_w_diff = std::max(
                max_w_diff, std::abs(double(got_w[size_t(t * top_k + j)]) - double(ref_w[size_t(t * top_k + j)])));
    }
    const Metrics mw = compare_f32(got_w, ref_w);
    std::printf("[parity] L%02d router          rel_rms=%.3e max_abs=%.3e set_diffs=%d near_ties=%d\n", il, mw.rel_rms,
                max_w_diff, set_mismatches, near_tie_flips);
    CHECK(set_mismatches == 0);
    CHECK(mw.rel_rms < 1e-5);
}

void check_moe_ffn_layer(const DumpReader& dump, int il, const gpu::Stream& stream) {
    const int64_t T = dump.n_tokens();
    constexpr int top_k = 8;
    constexpr int64_t n_embd = 2048;

    // SwiGLU (routed and shared)
    {
        const auto gate = dump.read_f32(std::format("ffn_moe_gate-{}", il));
        const auto up = dump.read_f32(std::format("ffn_moe_up-{}", il));
        const auto ref = dump.read_f32(std::format("ffn_moe_swiglu-{}", il));
        auto d_gate = upload(gate, stream);
        auto d_up = upload(up, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
        kernels::swiglu(as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_out.data()), T * top_k, 512,
                        stream.get());
        const auto got = download<float>(d_out, ref.size(), stream);
        const Metrics m = compare_f32(got, ref);
        std::printf("[parity] L%02d swiglu_routed   rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, m.rel_rms,
                    m.max_abs, m.exact_mismatches);
        CHECK(m.rel_rms < 1e-6);
    }
    {
        const auto gate = dump.read_f32(std::format("ffn_gate-{}", il));
        const auto up = dump.read_f32(std::format("ffn_up-{}", il));
        const auto ref = dump.read_f32(std::format("ffn_swiglu-{}", il));
        auto d_gate = upload(gate, stream);
        auto d_up = upload(up, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
        kernels::swiglu(as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_out.data()), T, 512,
                        stream.get());
        const auto got = download<float>(d_out, ref.size(), stream);
        const Metrics m = compare_f32(got, ref);
        std::printf("[parity] L%02d swiglu_shared   rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, m.rel_rms,
                    m.max_abs, m.exact_mismatches);
        CHECK(m.rel_rms < 1e-6);
    }

    // MoE combine: routed-only (ffn_moe_out) and full with gated shared expert (ffn_out)
    const auto routed = dump.read_f32(std::format("ffn_moe_down-{}", il));
    const auto weights = dump.read_f32(std::format("ffn_moe_weights_norm-{}", il));
    const auto shared = dump.read_f32(std::format("ffn_shexp-{}", il));
    const auto sh_gate = dump.read_f32(std::format("shared_expert_gate-{}", il));
    const auto ref_routed = dump.read_f32(std::format("ffn_moe_out-{}", il));
    const auto ref_full = dump.read_f32(std::format("ffn_out-{}", il));

    auto d_routed = upload(routed, stream);
    auto d_w = upload(weights, stream);
    auto d_sh = upload(shared, stream);
    auto d_shg = upload(sh_gate, stream);
    auto d_out = must(gpu::DeviceBuffer::create(0, ref_full.size() * sizeof(float)));

    kernels::moe_combine(as<float>(d_routed.data()), as<float>(d_w.data()), nullptr, nullptr, nullptr, 1,
                         as<float>(d_out.data()), T, top_k, n_embd, stream.get());
    const auto got_routed = download<float>(d_out, ref_routed.size(), stream);
    const Metrics mr = compare_f32(got_routed, ref_routed);
    std::printf("[parity] L%02d moe_comb_routed rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mr.rel_rms, mr.max_abs,
                mr.exact_mismatches);
    CHECK(mr.rel_rms < 1e-6);

    kernels::moe_combine(as<float>(d_routed.data()), as<float>(d_w.data()), nullptr, as<float>(d_sh.data()),
                         as<float>(d_shg.data()), 1, as<float>(d_out.data()), T, top_k, n_embd, stream.get());
    const auto got_full = download<float>(d_out, ref_full.size(), stream);
    const Metrics mf = compare_f32(got_full, ref_full);
    std::printf("[parity] L%02d moe_comb_full   rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mf.rel_rms, mf.max_abs,
                mf.exact_mismatches);
    CHECK(mf.rel_rms < 1e-6);
}

void check_qsa_layer(const DumpReader& dump, const GgufModel& model, int il, const gpu::Stream& stream) {
    const int64_t T = dump.n_tokens();
    std::vector<int32_t> pos(static_cast<size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);
    auto d_pos = upload(pos, stream);

    // Q norm + RoPE: Qcur_reshaped -> Qcur_normed -> Qcur
    {
        const auto q_in = dump.read_f32(std::format("Qcur_reshaped-{}", il));
        const auto q_norm_ref = dump.read_f32(std::format("Qcur_normed-{}", il));
        const auto q_rope_ref = dump.read_f32(std::format("Qcur-{}", il));
        auto d_q = upload(q_in, stream);
        auto d_gamma = upload_tensor_f32(model, std::format("blk.{}.attn_q_norm.weight", il), stream);
        auto d_norm = must(gpu::DeviceBuffer::create(0, q_in.size() * sizeof(float)));
        auto d_rope = must(gpu::DeviceBuffer::create(0, q_in.size() * sizeof(float)));

        kernels::rms_norm(as<float>(d_q.data()), as<float>(d_gamma.data()), as<float>(d_norm.data()), T * 16, 256, 1,
                          kRmsEps, stream.get());
        const auto got_norm = download<float>(d_norm, q_norm_ref.size(), stream);
        const Metrics mn = compare_f32(got_norm, q_norm_ref);
        std::printf("[parity] L%02d Q_norm          rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mn.rel_rms,
                    mn.max_abs, mn.exact_mismatches);
        CHECK(mn.rel_rms < 1e-6);

        // Feed dumped Qcur_normed directly to isolate RoPE parity.
        auto d_q_normed = upload(q_norm_ref, stream);
        kernels::rope_neox(as<float>(d_q_normed.data()), as<int32_t>(d_pos.data()), as<float>(d_rope.data()), T, 16,
                           256, 64, kRopeBase, stream.get());
        const auto got_rope = download<float>(d_rope, q_rope_ref.size(), stream);
        const Metrics mr = compare_f32(got_rope, q_rope_ref);
        std::printf("[parity] L%02d Q_rope          rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mr.rel_rms,
                    mr.max_abs, mr.exact_mismatches);
        CHECK(mr.exact_mismatches == 0);
    }

    // K norm + RoPE: Kcur -> Kcur_normed -> Kcur#1
    {
        const auto k_in = dump.read_f32(std::format("Kcur-{}", il));
        const auto k_norm_ref = dump.read_f32(std::format("Kcur_normed-{}", il));
        const auto k_rope_ref = dump.read_f32(std::format("Kcur-{}#1", il));
        auto d_k = upload(k_in, stream);
        auto d_gamma = upload_tensor_f32(model, std::format("blk.{}.attn_k_norm.weight", il), stream);
        auto d_norm = must(gpu::DeviceBuffer::create(0, k_in.size() * sizeof(float)));
        auto d_rope = must(gpu::DeviceBuffer::create(0, k_in.size() * sizeof(float)));

        kernels::rms_norm(as<float>(d_k.data()), as<float>(d_gamma.data()), as<float>(d_norm.data()), T * 2, 256, 1,
                          kRmsEps, stream.get());
        const auto got_norm = download<float>(d_norm, k_norm_ref.size(), stream);
        const Metrics mn = compare_f32(got_norm, k_norm_ref);
        std::printf("[parity] L%02d K_norm          rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mn.rel_rms,
                    mn.max_abs, mn.exact_mismatches);
        CHECK(mn.rel_rms < 1e-6);

        auto d_k_normed = upload(k_norm_ref, stream);
        kernels::rope_neox(as<float>(d_k_normed.data()), as<int32_t>(d_pos.data()), as<float>(d_rope.data()), T, 2, 256,
                           64, kRopeBase, stream.get());
        const auto got_rope = download<float>(d_rope, k_rope_ref.size(), stream);
        const Metrics mr = compare_f32(got_rope, k_rope_ref);
        std::printf("[parity] L%02d K_rope          rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mr.rel_rms,
                    mr.max_abs, mr.exact_mismatches);
        CHECK(mr.exact_mismatches == 0);
    }

    // Indexer Q RoPE: norm-#3 is ggml_rms_norm before multiplying by indexer.q_norm.weight.
    {
        auto iq_norm = dump.read_f32(std::format("norm-{}#3", il));
        const TensorInfo* qn = model.tensor(std::format("blk.{}.indexer.q_norm.weight", il));
        REQUIRE(qn != nullptr);
        const auto* qn_w = reinterpret_cast<const float*>(qn->data);
        for (size_t i = 0; i < iq_norm.size(); ++i)
            iq_norm[i] *= qn_w[i % 128];
        const auto iq_rope_ref = dump.read_f32(std::format("indexer_q-{}", il));
        auto d_iq = upload(iq_norm, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, iq_norm.size() * sizeof(float)));
        kernels::rope_neox(as<float>(d_iq.data()), as<int32_t>(d_pos.data()), as<float>(d_out.data()), T, 4, 128, 64,
                           kRopeBase, stream.get());
        const auto got = download<float>(d_out, iq_rope_ref.size(), stream);
        const Metrics m = compare_f32(got, iq_rope_ref);
        std::printf("[parity] L%02d idx_Q_rope      rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, m.rel_rms,
                    m.max_abs, m.exact_mismatches);
        CHECK(m.exact_mismatches == 0);
    }

    // Attention output gate: attn_pregate * sigmoid(gate_reshaped) -> attn_gated
    {
        const auto pre = dump.read_f32(std::format("attn_pregate-{}", il));
        const auto gate = dump.read_f32(std::format("gate_reshaped-{}", il));
        const auto ref = dump.read_f32(std::format("attn_gated-{}", il));
        auto d_pre = upload(pre, stream);
        auto d_gate = upload(gate, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
        kernels::sigmoid_mul(as<float>(d_pre.data()), as<float>(d_gate.data()), as<float>(d_out.data()),
                             int64_t(ref.size()), stream.get());
        const auto got = download<float>(d_out, ref.size(), stream);
        const Metrics m = compare_f32(got, ref);
        std::printf("[parity] L%02d attn_sig_mul    rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, m.rel_rms,
                    m.max_abs, m.exact_mismatches);
        CHECK(m.exact_mismatches == 0);
    }
}

} // namespace

TEST_CASE("ops match short activation dump on layers 0 (GDN), 3 (QSA), 39 (QSA)") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const DumpReader dump = must(DumpReader::open(am::test::fixture_dump_dir("short")));
    const std::vector<std::string> model_paths{reference_gguf_path().string()};
    const GgufModel model = must(GgufModel::open(model_paths));
    const int64_t T = dump.n_tokens();
    REQUIRE(T == 54);

    // Layer 0 (GDN): HC norm, GDN q/k L2 norm, GDN out norm, router, SwiGLU, MoE combine
    {
        // HC grouped RMS norm: hc_init [2048, 4, T] * blk.0.hc_attn_norm.weight [2048, 4] -> hc_norm-0
        const auto hc_in = dump.read_f32("hc_init");
        const auto hc_ref = dump.read_f32("hc_norm-0");
        auto d_in = upload(hc_in, stream);
        auto d_gamma = upload_tensor_f32(model, "blk.0.hc_attn_norm.weight", stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, hc_ref.size() * sizeof(float)));
        kernels::rms_norm(as<float>(d_in.data()), as<float>(d_gamma.data()), as<float>(d_out.data()), T * 4, 2048, 4,
                          kRmsEps, stream.get());
        const auto got = download<float>(d_out, hc_ref.size(), stream);
        const Metrics m = compare_f32(got, hc_ref);
        std::printf("[parity] L00 hc_norm         rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", m.rel_rms, m.max_abs,
                    m.exact_mismatches);
        CHECK(m.exact_mismatches == 0);
    }
    {
        // GDN q/k L2 norm: q_conv-0 -> q_conv_predelta-0, k_conv-0 -> k_conv_predelta-0
        const float eps_l2 = kRmsEps / 128.0f;
        const float scale_l2 = 1.0f / std::sqrt(128.0f);
        for (const char* kind : {"q", "k"}) {
            const auto in = dump.read_f32(std::format("{}_conv-0", kind));
            const auto ref = dump.read_f32(std::format("{}_conv_predelta-0", kind));
            auto d_in = upload(in, stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
            kernels::rms_norm(as<float>(d_in.data()), nullptr, as<float>(d_out.data()), T * 16, 128, 0, eps_l2,
                              kernels::RmsNormEpilogue{nullptr, scale_l2, 0}, stream.get());
            const auto got = download<float>(d_out, ref.size(), stream);
            const Metrics m = compare_f32(got, ref);
            std::printf("[parity] L00 gdn_%s_l2        rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", kind, m.rel_rms,
                        m.max_abs, m.exact_mismatches);
            CHECK(m.rel_rms < 1e-6);
        }
    }
    {
        // GDN out norm (gated RMS norm): attn_output-0 + ssm_norm.weight + z-0 -> final_output-0
        const auto x = dump.read_f32("attn_output-0");
        const auto z = dump.read_f32("z-0");
        const auto ref = dump.read_f32("final_output-0");
        auto d_x = upload(x, stream);
        auto d_z = upload(z, stream);
        auto d_gamma = upload_tensor_f32(model, "blk.0.ssm_norm.weight", stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
        kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_out.data()), T * 32, 128, 1,
                          kRmsEps, kernels::RmsNormEpilogue{as<float>(d_z.data()), 1.0f, 0}, stream.get());
        const auto got = download<float>(d_out, ref.size(), stream);
        const Metrics m = compare_f32(got, ref);
        std::printf("[parity] L00 gdn_out_norm    rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", m.rel_rms, m.max_abs,
                    m.exact_mismatches);
        CHECK(m.rel_rms < 1e-6);
    }
    check_router_layer(dump, 0, stream);
    check_moe_ffn_layer(dump, 0, stream);

    // Layer 3 (QSA) and Layer 39 (QSA)
    for (int il : {3, 39}) {
        check_qsa_layer(dump, model, il, stream);
        check_router_layer(dump, il, stream);
        check_moe_ffn_layer(dump, il, stream);
    }
}
