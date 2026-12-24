// Ops parity against the short activation dump of Qwen4-35B-A3B-UD-Q4_K_XL
// ($AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl/dump/short) on 3 layers:
// layer 0 (GDN), layer 3 (QSA), and layer 39 (QSA).

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/reference_model.h"
#include "gguf/gguf.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/gdn.h"
#include "kernels/arch/hc.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "kernels/norm.h"
#include "kernels/arch/ple.h"
#include "kernels/arch/qsa.h"
#include "kernels/rope.h"
#include "kernels/router.h"
#include "model/qwen4/ple_hash.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"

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
    std::vector<std::byte> host(t->bytes);
    must(read_tensor_range(*t, 0, host.data(), host.size()));
    auto buf = must(gpu::DeviceBuffer::create(0, t->bytes));
    gpu::copy_async(buf.data(), host.data(), host.size(), stream);
    stream.sync();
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
        kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_out.data()),
                     T * top_k, 512, stream.get());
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
        kernels::glu(kernels::GluAct::Silu, as<float>(d_gate.data()), as<float>(d_up.data()), as<float>(d_out.data()),
                     T, 512, stream.get());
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
        std::vector<float> qn_w(size_t(qn->bytes / sizeof(float)));
        REQUIRE(am::read_tensor_range(*qn, 0, qn_w.data(), size_t(qn->bytes)).ok());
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
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const std::optional<std::filesystem::path> dump_dir = am::test::fixture_dump_dir("short");
    const std::optional<std::vector<std::string>> model_paths = am::test::reference_paths();
    if (!dump_dir || !model_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and the short dump under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader dump = must(DumpReader::open(*dump_dir));
    const GgufModel model = must(GgufModel::open(*model_paths));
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

TEST_CASE("HC ops match short activation dump on layers 0 (GDN), 3 (QSA), 39 (QSA)") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const std::optional<std::filesystem::path> dump_dir = am::test::fixture_dump_dir("short");
    const std::optional<std::vector<std::string>> model_paths = am::test::reference_paths();
    if (!dump_dir || !model_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and the short dump under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader dump = must(DumpReader::open(*dump_dir));
    const GgufModel model = must(GgufModel::open(*model_paths));
    const int64_t T = dump.n_tokens();
    REQUIRE(T == 54);
    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc = 4;

    // hc_init: model.input_embed [2048, T] -> hc_init [2048, 4, T]
    {
        const auto embd = dump.read_f32("model.input_embed");
        const auto ref = dump.read_f32("hc_init");
        auto d_embd = upload(embd, stream);
        auto d_res = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
        kernels::hc_init(as<float>(d_embd.data()), as<float>(d_res.data()), n_embd, hc, T, stream.get());
        const auto got = download<float>(d_res, ref.size(), stream);
        const Metrics m = compare_f32(got, ref);
        std::printf("[parity] init hc_init        rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", m.rel_rms, m.max_abs,
                    m.exact_mismatches);
        CHECK(m.exact_mismatches == 0);
    }

    auto check_hc_pre = [&](const std::string& label, const std::string& norm_name, const std::string& gate_name,
                            const std::string& mixed_name) {
        const auto xn = dump.read_f32(norm_name);
        const auto gate = dump.read_f32(gate_name);
        const auto ref = dump.read_f32(mixed_name);
        auto d_xn = upload(xn, stream);
        auto d_gate = upload(gate, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
        kernels::hc_pre_gated(as<float>(d_xn.data()), as<float>(d_gate.data()), as<float>(d_out.data()), n_embd, hc, T,
                              stream.get());
        const auto got = download<float>(d_out, ref.size(), stream);
        const Metrics m = compare_f32(got, ref);
        std::printf("[parity] %-19s rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", label.c_str(), m.rel_rms, m.max_abs,
                    m.exact_mismatches);
        CHECK(m.rel_rms < 1e-6);
    };

    // Dumped hc_inject tensors are already scaled by 1/hc, so inject_scale = 1.0f.
    auto check_hc_post = [&](const std::string& label, const std::string& res_in_name, const std::string& blk_name,
                             const std::string& inj_name, const std::string& res_ref_name,
                             const std::string& next_gamma_name, const std::string& next_norm_name) {
        const auto res_in = dump.read_f32(res_in_name);
        const auto blk = dump.read_f32(blk_name);
        const auto inj = dump.read_f32(inj_name);
        const auto res_ref = dump.read_f32(res_ref_name);

        auto d_res = upload(res_in, stream);
        auto d_blk = upload(blk, stream);
        auto d_inj = upload(inj, stream);

        kernels::hc_post(as<float>(d_res.data()), as<float>(d_blk.data()), as<float>(d_inj.data()), hc, 1.0f, n_embd,
                         hc, T, stream.get());
        const auto got_res = download<float>(d_res, res_ref.size(), stream);
        const Metrics mr = compare_f32(got_res, res_ref);
        std::printf("[parity] %-19s rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", (label + "_post").c_str(), mr.rel_rms,
                    mr.max_abs, mr.exact_mismatches);
        CHECK(mr.rel_rms < 1e-6);

        if (!next_gamma_name.empty()) {
            const auto norm_ref = dump.read_f32(next_norm_name);
            auto d_res_f = upload(res_in, stream);
            auto d_gamma = upload_tensor_f32(model, next_gamma_name, stream);
            auto d_xn = must(gpu::DeviceBuffer::create(0, norm_ref.size() * sizeof(float)));
            kernels::hc_post_rms_norm(as<float>(d_res_f.data()), as<float>(d_blk.data()), as<float>(d_inj.data()), hc,
                                      1.0f, as<float>(d_gamma.data()), kRmsEps, as<float>(d_xn.data()), n_embd, hc, T,
                                      stream.get());
            const auto got_res_f = download<float>(d_res_f, res_ref.size(), stream);
            const auto got_xn = download<float>(d_xn, norm_ref.size(), stream);
            CHECK(compare_f32(got_res_f, got_res).exact_mismatches == 0);
            const Metrics mn = compare_f32(got_xn, norm_ref);
            std::printf("[parity] %-19s rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", (label + "_post_norm").c_str(),
                        mn.rel_rms, mn.max_abs, mn.exact_mismatches);
            CHECK(mn.rel_rms < 1e-6);
        }
    };

    // Layer 0 (GDN): FFN combine does not fuse into layer 1 because layer 1 is the PLE layer.
    check_hc_pre("L00 attn_pre", "hc_norm-0", "hc_gate-0", "hc_mixed-0");
    check_hc_post("L00 attn", "hc_init", "linear_attn_out-0", "hc_inject-0", "hc_combine-0", "blk.0.hc_ffn_norm.weight",
                  "hc_norm-0#1");
    check_hc_pre("L00 ffn_pre", "hc_norm-0#1", "hc_gate-0#1", "hc_mixed-0#1");
    check_hc_post("L00 ffn", "hc_combine-0", "ffn_out-0", "hc_inject-0#1", "l_last-0", "", "");

    // Layer 3 (QSA): FFN combine fuses across the layer boundary into layer 4 attn norm.
    check_hc_pre("L03 attn_pre", "hc_norm-3", "hc_gate-3", "hc_mixed-3");
    check_hc_post("L03 attn", "l_last-2", "attn_output-3", "hc_inject-3", "hc_combine-3", "blk.3.hc_ffn_norm.weight",
                  "hc_norm-3#1");
    check_hc_pre("L03 ffn_pre", "hc_norm-3#1", "hc_gate-3#1", "hc_mixed-3#1");
    check_hc_post("L03 ffn", "hc_combine-3", "ffn_out-3", "hc_inject-3#1", "l_last-3", "blk.4.hc_attn_norm.weight",
                  "hc_norm-4");

    // Layer 39 (QSA): FFN combine fuses into final head norm; final head pre-mix produces result_norm.
    check_hc_pre("L39 attn_pre", "hc_norm-39", "hc_gate-39", "hc_mixed-39");
    check_hc_post("L39 attn", "l_last-38", "attn_output-39", "hc_inject-39", "hc_combine-39",
                  "blk.39.hc_ffn_norm.weight", "hc_norm-39#1");
    check_hc_pre("L39 ffn_pre", "hc_norm-39#1", "hc_gate-39#1", "hc_mixed-39#1");
    check_hc_post("L39 ffn", "hc_combine-39", "ffn_out-39", "hc_inject-39#1", "l_last-39", "output_hc_norm.weight",
                  "hc_norm");
    check_hc_pre("head pre", "hc_norm", "hc_gate", "result_norm");
}

TEST_CASE("GDN ops match short activation dump on layers 0, 1, 38") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const std::optional<std::filesystem::path> dump_dir = am::test::fixture_dump_dir("short");
    const std::optional<std::vector<std::string>> model_paths = am::test::reference_paths();
    if (!dump_dir || !model_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and the short dump under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader dump = must(DumpReader::open(*dump_dir));
    const GgufModel model = must(GgufModel::open(*model_paths));
    const int64_t T = dump.n_tokens();
    REQUIRE(T == 54);

    constexpr int64_t n_v_heads = 32;
    constexpr int64_t n_k_heads = 16;
    constexpr int64_t head_dim = 128;
    constexpr int64_t key_dim = n_k_heads * head_dim;
    constexpr int64_t value_dim = n_v_heads * head_dim;
    constexpr int64_t conv_dim = 2 * key_dim + value_dim; // 8192
    constexpr int64_t qkvz_stride = conv_dim + value_dim; // 12288
    constexpr int64_t d_conv = 4;
    constexpr int64_t state_elems = n_v_heads * head_dim * head_dim;

    const std::vector<int32_t> slot0{0};
    auto d_slot0 = upload(slot0, stream);

    for (int il : {0, 1, 38}) {
        CAPTURE(il);

        // 1. gdn_gates: strided beta_alpha [64, T] -> beta_sigmoid [32, T], gate [32, T]
        {
            const auto ba = dump.read_f32(std::format("beta_alpha-{}", il));
            const auto ref_beta = dump.read_f32(std::format("beta_sigmoid-{}", il));
            const auto ref_g = dump.read_f32(std::format("gate-{}", il));

            auto d_ba = upload(ba, stream);
            auto d_dt = upload_tensor_f32(model, std::format("blk.{}.ssm_dt.bias", il), stream);
            auto d_a = upload_tensor_f32(model, std::format("blk.{}.ssm_a", il), stream);
            auto d_beta = must(gpu::DeviceBuffer::create(0, ref_beta.size() * sizeof(float)));
            auto d_g = must(gpu::DeviceBuffer::create(0, ref_g.size() * sizeof(float)));

            kernels::gdn_gates(as<float>(d_ba.data()), as<float>(d_ba.data()) + n_v_heads, 2 * n_v_heads,
                               as<float>(d_dt.data()), as<float>(d_a.data()), as<float>(d_beta.data()),
                               as<float>(d_g.data()), T, n_v_heads, stream.get());
            const auto got_beta = download<float>(d_beta, ref_beta.size(), stream);
            const auto got_g = download<float>(d_g, ref_g.size(), stream);

            const Metrics mb = compare_f32(got_beta, ref_beta);
            const Metrics mg = compare_f32(got_g, ref_g);
            std::printf("[parity] L%02d gdn_beta        rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mb.rel_rms,
                        mb.max_abs, mb.exact_mismatches);
            std::printf("[parity] L%02d gdn_gate        rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, mg.rel_rms,
                        mg.max_abs, mg.exact_mismatches);
            CHECK(mb.rel_rms < 1e-6);
            CHECK(mg.rel_rms < 1e-6);
        }

        // 2. gdn_conv_silu: strided linear_attn_qkvz [12288, T] -> conv_output_silu [8192, T]
        {
            const auto qkvz = dump.read_f32(std::format("linear_attn_qkvz-{}", il));
            const auto ref_conv = dump.read_f32(std::format("conv_output_silu-{}", il));

            auto d_qkvz = upload(qkvz, stream);
            auto d_w = upload_tensor_f32(model, std::format("blk.{}.ssm_conv1d.weight", il), stream);
            auto d_cstate = must(gpu::DeviceBuffer::create(0, size_t((d_conv - 1) * conv_dim) * sizeof(float)));
            gpu::memset_async(d_cstate.data(), 0, size_t((d_conv - 1) * conv_dim) * sizeof(float), stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, ref_conv.size() * sizeof(float)));

            kernels::gdn_conv_silu(as<float>(d_qkvz.data()), qkvz_stride, as<float>(d_w.data()),
                                   as<float>(d_cstate.data()), (d_conv - 1) * conv_dim, as<int32_t>(d_slot0.data()),
                                   as<float>(d_out.data()), nullptr, 0, 0, -1, nullptr, 0, 1, T, conv_dim, d_conv,
                                   stream.get());
            const auto got = download<float>(d_out, ref_conv.size(), stream);
            const Metrics m = compare_f32(got, ref_conv);
            std::printf("[parity] L%02d gdn_conv_silu   rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, m.rel_rms,
                        m.max_abs, m.exact_mismatches);
            CHECK(m.rel_rms < 1e-6);
        }

        // 3. q/k L2 norm: q_conv -> q_conv_predelta, k_conv -> k_conv_predelta
        {
            const float eps_l2 = kRmsEps / float(head_dim);
            const float scale_l2 = 1.0f / std::sqrt(float(head_dim));
            for (const char* kind : {"q", "k"}) {
                const auto in = dump.read_f32(std::format("{}_conv-{}", kind, il));
                const auto ref = dump.read_f32(std::format("{}_conv_predelta-{}", kind, il));
                auto d_in = upload(in, stream);
                auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
                kernels::rms_norm(as<float>(d_in.data()), nullptr, as<float>(d_out.data()), T * n_k_heads, head_dim, 0,
                                  eps_l2, kernels::RmsNormEpilogue{nullptr, scale_l2, 0}, stream.get());
                const auto got = download<float>(d_out, ref.size(), stream);
                const Metrics m = compare_f32(got, ref);
                std::printf("[parity] L%02d gdn_%s_l2        rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, kind,
                            m.rel_rms, m.max_abs, m.exact_mismatches);
                CHECK(m.rel_rms < 1e-6);
            }
        }

        // 4. GDN core (gdn_recurrent, and gdn_prefill_recurrent which now serves prefill): output + final state
        {
            const auto q = dump.read_f32(std::format("q_conv_predelta-{}", il));
            const auto k = dump.read_f32(std::format("k_conv_predelta-{}", il));
            const auto v = dump.read_f32(std::format("v_conv_predelta-{}", il));
            const auto g = dump.read_f32(std::format("gate-{}", il));
            const auto beta = dump.read_f32(std::format("beta_sigmoid-{}", il));
            const auto s0 = dump.read_f32(std::format("state_predelta-{}", il));
            const auto ref_out = dump.read_f32(std::format("attn_output-{}", il));
            const auto ref_st = dump.read_f32(std::format("new_state-{}", il));

            auto d_q = upload(q, stream);
            auto d_k = upload(k, stream);
            auto d_v = upload(v, stream);
            auto d_g = upload(g, stream);
            auto d_beta = upload(beta, stream);

            // gdn_recurrent
            auto d_s_rec = upload(s0, stream);
            auto d_o_rec = must(gpu::DeviceBuffer::create(0, ref_out.size() * sizeof(float)));
            kernels::gdn_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                   as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_s_rec.data()),
                                   state_elems, as<int32_t>(d_slot0.data()), as<float>(d_o_rec.data()), nullptr, 0, 0,
                                   1, T, n_v_heads, n_k_heads, head_dim, stream.get());
            const auto got_o_rec = download<float>(d_o_rec, ref_out.size(), stream);
            const auto got_s_rec = download<float>(d_s_rec, ref_st.size(), stream);
            const Metrics m_ro = compare_f32(got_o_rec, ref_out);
            const Metrics m_rs = compare_f32(got_s_rec, ref_st);
            std::printf("[parity] L%02d gdn_rec_out     rel_rms=%.3e max_abs=%.3e\n", il, m_ro.rel_rms, m_ro.max_abs);
            std::printf("[parity] L%02d gdn_rec_state   rel_rms=%.3e max_abs=%.3e\n", il, m_rs.rel_rms, m_rs.max_abs);
            CHECK(m_ro.rel_rms < 1e-4);
            CHECK(m_rs.rel_rms < 1e-4);

            // gdn_prefill_recurrent with workspace exercises the Ampere+ Chunked WY prefill path.
            auto d_s_pre = upload(s0, stream);
            auto d_o_pre = must(gpu::DeviceBuffer::create(0, ref_out.size() * sizeof(float)));
            const size_t gdn_ws_bytes =
                kernels::gdn_prefill_workspace_bytes(1, std::max<int64_t>(T, 64), n_v_heads, head_dim);
            auto d_gdn_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(gdn_ws_bytes, 256)));
            const kernels::Workspace gdn_ws{.data = d_gdn_ws.data(), .bytes = gdn_ws_bytes};
            kernels::gdn_prefill_recurrent(as<float>(d_q.data()), 0, as<float>(d_k.data()), 0, as<float>(d_v.data()), 0,
                                           as<float>(d_g.data()), as<float>(d_beta.data()), as<float>(d_s_pre.data()),
                                           state_elems, as<int32_t>(d_slot0.data()), as<float>(d_o_pre.data()), -1,
                                           nullptr, 0, 1, T, n_v_heads, n_k_heads, head_dim, stream.get(), gdn_ws);
            const auto got_o_pre = download<float>(d_o_pre, ref_out.size(), stream);
            const auto got_s_pre = download<float>(d_s_pre, ref_st.size(), stream);
            const Metrics m_po = compare_f32(got_o_pre, ref_out);
            const Metrics m_ps = compare_f32(got_s_pre, ref_st);
            std::printf("[parity] L%02d gdn_pre_out     rel_rms=%.3e max_abs=%.3e bit_diffs=%zu (vs recurrent %zu)\n",
                        il, m_po.rel_rms, m_po.max_abs, m_po.exact_mismatches,
                        compare_f32(got_o_pre, got_o_rec).exact_mismatches);
            std::printf("[parity] L%02d gdn_pre_state   rel_rms=%.3e max_abs=%.3e bit_diffs=%zu (vs recurrent %zu)\n",
                        il, m_ps.rel_rms, m_ps.max_abs, m_ps.exact_mismatches,
                        compare_f32(got_s_pre, got_s_rec).exact_mismatches);
            CHECK(m_po.rel_rms < 5e-5);
            CHECK(m_ps.rel_rms < 5e-5);
        }

        // 5. Gated out norm: attn_output + ssm_norm.weight + z -> final_output
        {
            const auto x = dump.read_f32(std::format("attn_output-{}", il));
            const auto z = dump.read_f32(std::format("z-{}", il));
            const auto ref = dump.read_f32(std::format("final_output-{}", il));
            auto d_x = upload(x, stream);
            auto d_z = upload(z, stream);
            auto d_gamma = upload_tensor_f32(model, std::format("blk.{}.ssm_norm.weight", il), stream);
            auto d_out = must(gpu::DeviceBuffer::create(0, ref.size() * sizeof(float)));
            kernels::rms_norm(as<float>(d_x.data()), as<float>(d_gamma.data()), as<float>(d_out.data()), T * n_v_heads,
                              head_dim, 1, kRmsEps, kernels::RmsNormEpilogue{as<float>(d_z.data()), 1.0f, 0},
                              stream.get());
            const auto got = download<float>(d_out, ref.size(), stream);
            const Metrics m = compare_f32(got, ref);
            std::printf("[parity] L%02d gdn_out_norm    rel_rms=%.3e max_abs=%.3e bit_diffs=%zu\n", il, m.rel_rms,
                        m.max_abs, m.exact_mismatches);
            CHECK(m.rel_rms < 1e-6);
        }
    }
}

namespace {

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (uint32_t(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

} // namespace

TEST_CASE("QSA indexer, pooling, and sparse attention parity on Qwen4-35B-A3B short dump") {
    const std::optional<std::filesystem::path> dump_dir = am::test::fixture_dump_dir("short");
    const std::optional<std::vector<std::string>> model_paths = am::test::reference_paths();
    if (!dump_dir || !model_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and the short dump under AUTOMOE_TEST_DATA are required");
        return;
    }

    const DumpReader dump = must(DumpReader::open(*dump_dir));
    const GgufModel model = must(GgufModel::open(*model_paths));

    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const int64_t T = dump.n_tokens(); // 54
    constexpr int64_t page_tokens = 64;
    constexpr int64_t n_q_heads = 16;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 256;
    constexpr int64_t n_idx_heads = 4;
    constexpr int64_t idx_dim = 128;
    constexpr int64_t compress_ratio = 4;
    constexpr int64_t top_k = 2048;
    constexpr int64_t n_sel_max = top_k + compress_ratio - 1;
    const int64_t n_complete = T / compress_ratio; // 13

    const KvGeometry geom{
        .groups = {{.n_layers = 1,
                    .n_kv_heads = int(n_kv_heads),
                    .head_dim = int(head_dim),
                    .side_raw_dim = int(idx_dim),
                    .side_pool_dim = int(idx_dim)}},
        .page_tokens = int(page_tokens),
        .block_tokens = int(compress_ratio),
    };
    KvPool pool = must(KvPool::create(0, geom, 2));
    const int page0 = pool.allocate();
    REQUIRE(page0 >= 0);

    std::vector<int32_t> pos(static_cast<size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);
    const std::vector<int32_t> pt{page0};
    auto d_pos = upload(pos, stream);
    auto d_pt = upload(pt, stream);

    const size_t att_ws = kernels::qsa_attend_workspace_bytes(T, n_q_heads, n_kv_heads, head_dim, n_sel_max);
    auto d_ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(att_ws, 256)));
    auto d_scores = must(gpu::DeviceBuffer::create(0, size_t(T * n_complete) * sizeof(float)));
    auto d_sel_pos = must(gpu::DeviceBuffer::create(0, size_t(T * n_sel_max) * sizeof(int32_t)));
    auto d_sel_cnt = must(gpu::DeviceBuffer::create(0, size_t(T) * sizeof(int32_t)));
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(T * n_q_heads * head_dim) * sizeof(float)));

    for (int il : {3, 19, 39}) {
        CAPTURE(il);
        const auto idx_k_raw = dump.read_f32(std::format("indexer_k_raw-{}", il));
        const auto idx_q = dump.read_f32(std::format("indexer_q-{}", il));
        const auto q = dump.read_f32(std::format("Qcur-{}", il));
        const auto k = dump.read_f32(std::format("Kcur-{}#1", il));
        const auto v = dump.read_f32(std::format("Vcur-{}", il));

        const auto ref_pool_new = dump.read_f32(std::format("indexer_pool_k_new-{}", il));
        const auto ref_pool_k = dump.read_f32(std::format("indexer_k-{}", il));
        const auto ref_score = dump.read_f32(std::format("indexer_score-{}", il));
        const auto ref_attn = dump.read_f32(std::format("attn_pregate-{}", il));
        const int64_t dump_n_pool = dump.info(std::format("indexer_score-{}", il)).ne[0];

        auto d_ik_raw = upload(idx_k_raw, stream);
        auto d_iq = upload(idx_q, stream);
        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        auto d_k_norm = upload_tensor_f32(model, std::format("blk.{}.indexer.k_norm.weight", il), stream);

        // 1. Append KV + raw indexer keys into KvPool.
        kernels::qsa_append_kv(as<float>(d_k.data()), as<float>(d_v.data()), as<float>(d_ik_raw.data()),
                               as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), 1, pool.k_base(0),
                               pool.k_page_stride_bytes(), pool.v_base(0), pool.v_page_stride_bytes(),
                               pool.side_raw_base(0), pool.side_raw_page_stride(), T, page_tokens, n_kv_heads, head_dim,
                               idx_dim, stream.get());

        // 2. Pool completed blocks -> verify against indexer_pool_k_new and indexer_k (first 13 blocks).
        kernels::qsa_pool_keys(pool.side_raw_base(0), pool.side_raw_page_stride(), as<float>(d_k_norm.data()), kRmsEps,
                               64, kRopeBase, as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                               pool.side_pool_base(0), pool.side_pool_page_stride(), T, page_tokens, idx_dim,
                               compress_ratio, nullptr, 0, nullptr, stream.get());

        std::vector<uint16_t> pool_h(size_t(n_complete * idx_dim));
        gpu::copy_async(pool_h.data(), pool.side_pool_base(0) + int64_t(page0) * pool.side_pool_page_stride(),
                        pool_h.size() * sizeof(uint16_t), stream);
        stream.sync();
        std::vector<float> got_pool(pool_h.size());
        for (size_t i = 0; i < pool_h.size(); ++i)
            got_pool[i] = fp16_bits_to_f32(pool_h[i]);

        const std::vector<float> ref_pool_new_slice(ref_pool_new.begin(),
                                                    ref_pool_new.begin() + std::ptrdiff_t(n_complete * idx_dim));
        const std::vector<float> ref_pool_k_slice(ref_pool_k.begin(),
                                                  ref_pool_k.begin() + std::ptrdiff_t(n_complete * idx_dim));
        const Metrics mp_new = compare_f32(got_pool, ref_pool_new_slice);
        const Metrics mp_k = compare_f32(got_pool, ref_pool_k_slice);
        std::printf("[parity] L%02d qsa_pool_k_new  rel_rms=%.3e max_abs=%.3e (vs f16 indexer_k: rel_rms=%.3e)\n", il,
                    mp_new.rel_rms, mp_new.max_abs, mp_k.rel_rms);
        CHECK(mp_new.rel_rms < 5e-4);
        CHECK(mp_k.rel_rms < 1e-5);

        // 3. Indexer scoring -> verify against indexer_score on all visible complete blocks.
        kernels::qsa_indexer_score(as<float>(d_iq.data()), pool.side_pool_base(0), pool.side_pool_page_stride(),
                                   as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                                   as<float>(d_scores.data()), T, n_complete, page_tokens, n_idx_heads, idx_dim,
                                   compress_ratio, stream.get());
        const auto got_scores = download<float>(d_scores, size_t(T * n_complete), stream);

        std::vector<float> vis_got, vis_ref;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t n_vis = (t + 1) / compress_ratio;
            for (int64_t b = 0; b < n_vis; ++b) {
                vis_got.push_back(got_scores[size_t(t * n_complete + b)]);
                vis_ref.push_back(ref_score[size_t(t * dump_n_pool + b)]);
            }
        }
        const Metrics ms = compare_f32(vis_got, vis_ref);
        std::printf("[parity] L%02d qsa_idx_score   rel_rms=%.3e max_abs=%.3e\n", il, ms.rel_rms, ms.max_abs);
        CHECK(ms.rel_rms < 1e-4);

        // 4. Selection + sparse GQA attention -> verify selected cells and attn_pregate.
        kernels::qsa_indexer_select(as<float>(d_iq.data()), pool.side_pool_base(0), pool.side_pool_page_stride(),
                                    as<int32_t>(d_pos.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                                    as<int32_t>(d_sel_pos.data()), as<int32_t>(d_sel_cnt.data()), T, T, page_tokens,
                                    n_idx_heads, idx_dim, compress_ratio, top_k, {}, stream.get());

        const auto sel_pos = download<int32_t>(d_sel_pos, size_t(T * n_sel_max), stream);
        const auto sel_cnt = download<int32_t>(d_sel_cnt, size_t(T), stream);
        for (int64_t t = 0; t < T; ++t) {
            CHECK(sel_cnt[size_t(t)] == int32_t(t + 1));
            for (int64_t j = 0; j <= t; ++j)
                CHECK(sel_pos[size_t(t * n_sel_max + j)] == int32_t(j));
        }

        kernels::qsa_attend_sparse(as<float>(d_q.data()), 0, 0, pool.k_base(0), pool.k_page_stride_bytes(),
                                   pool.v_base(0), pool.v_page_stride_bytes(), as<int32_t>(d_sel_pos.data()),
                                   as<int32_t>(d_sel_cnt.data()), nullptr, as<int32_t>(d_pt.data()), 1,
                                   as<float>(d_out.data()), T, n_sel_max, page_tokens, n_q_heads, n_kv_heads, head_dim,
                                   0.0f, {d_ws.data(), att_ws}, stream.get());
        const auto got_attn = download<float>(d_out, ref_attn.size(), stream);
        const Metrics ma = compare_f32(got_attn, ref_attn);
        std::printf("[parity] L%02d qsa_attn_out    rel_rms=%.3e max_abs=%.3e\n", il, ma.rel_rms, ma.max_abs);
        CHECK(ma.rel_rms < 5e-4);
    }
}

TEST_CASE("PLE ops parity on Qwen4-35B-A3B dump/short layer 1") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const std::optional<std::filesystem::path> dump_dir = am::test::fixture_dump_dir("short");
    const std::optional<std::vector<std::string>> reference = am::test::reference_paths();
    if (!dump_dir || !reference) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and the short dump under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader dump = must(DumpReader::open(*dump_dir));
    const int64_t T = dump.n_tokens();
    REQUIRE(int64_t(dump.tokens().size()) == T);

    const std::vector<std::string>& paths = *reference;
    const GgufModel model = must(GgufModel::open(paths));

    // Read PLE hash config from GGUF metadata.
    const int ngram = int(must(model.i64("qwen4exp.ple.ngram_size")));
    const int heads_per_ngram = int(must(model.i64("qwen4exp.ple.heads_per_ngram")));
    const int conv_kernel = int(must(model.i64("qwen4exp.ple.conv_kernel")));
    const int head_dim = int(must(model.i64("qwen4exp.embedding_length_per_layer_input")));
    const uint32_t eos = uint32_t(must(model.u64("qwen4exp.ple.eos_token_id")));
    const auto mult_i64 = must(model.ints("qwen4exp.ple.layer_multipliers"));
    const auto vocab_i64 = must(model.ints("qwen4exp.ple.head_vocab_sizes"));
    const auto off_i64 = must(model.ints("qwen4exp.ple.head_offsets"));

    std::vector<uint64_t> mult(mult_i64.size());
    for (size_t i = 0; i < mult_i64.size(); ++i)
        mult[i] = uint64_t(mult_i64[i]);
    std::vector<uint32_t> vocab(vocab_i64.size());
    std::vector<uint32_t> offs(off_i64.size());
    for (size_t i = 0; i < vocab_i64.size(); ++i) {
        vocab[i] = uint32_t(vocab_i64[i]);
        offs[i] = uint32_t(off_i64[i]);
    }
    const PleHashConfig hcfg{
        .ngram_size = ngram,
        .heads_per_ngram = heads_per_ngram,
        .eos_token_id = eos,
        .multipliers = mult,
        .head_vocab_sizes = vocab,
        .head_offsets = offs,
    };
    const int64_t n_heads = hcfg.n_heads();
    const int64_t emb_dim = n_heads * head_dim;
    constexpr int64_t hc = 4;
    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc_dim = hc * n_embd;

    // 1. Prompt tokens -> ple_hash_tokens -> RowStore::gather -> byte parity vs mmap -> get_rows -> ple_embd.
    const TensorInfo* ple_table = model.tensor("per_layer_token_embd.weight");
    REQUIRE(ple_table != nullptr);
    const std::string& ple_path = model.files()[size_t(ple_table->file_index)];
    const RowStore store = must(RowStore::open(*ple_table, ple_path, 8));

    std::vector<int64_t> row_ids(size_t(T * n_heads));
    REQUIRE(ple_hash_tokens(hcfg, dump.tokens(), {}, row_ids).ok());

    const uint64_t rb = store.row_bytes();
    auto pinned = must(gpu::PinnedBuffer::create(size_t(T * n_heads) * size_t(rb)));
    REQUIRE(store.gather(row_ids, pinned.host()).ok());

    // Verify RowStore bytes match GgufModel file bytes byte-for-byte.
    size_t byte_mismatches = 0;
    const auto* gathered_bytes = static_cast<const std::byte*>(pinned.host());
    std::vector<std::byte> file_row(static_cast<size_t>(rb));
    for (size_t i = 0; i < row_ids.size(); ++i) {
        REQUIRE(am::read_tensor_range(*ple_table, uint64_t(row_ids[i]) * rb, file_row).ok());
        if (std::memcmp(gathered_bytes + i * size_t(rb), file_row.data(), size_t(rb)) != 0)
            ++byte_mismatches;
    }
    CHECK(byte_mismatches == 0);

    // Dequant gathered rows from pinned host memory via kernels::get_rows with sequential indices 0..T*n_heads-1.
    std::vector<int32_t> seq_ids(size_t(T * n_heads));
    std::iota(seq_ids.begin(), seq_ids.end(), 0);
    auto d_seq_ids = upload(seq_ids, stream);
    auto d_ple_embd = must(gpu::DeviceBuffer::create(0, size_t(T * emb_dim) * sizeof(float)));
    kernels::get_rows(ple_table->type, pinned.device_ptr(), rb, head_dim, as<int32_t>(d_seq_ids.data()), T * n_heads,
                      as<float>(d_ple_embd.data()), stream.get());

    const auto ref_embd = dump.read_f32("ple_embd");
    const auto got_embd = download<float>(d_ple_embd, ref_embd.size(), stream);
    const Metrics me = compare_f32(got_embd, ref_embd);
    std::printf("[parity] PLE ple_embd        rel_rms=%.3e max_abs=%.3e bit_diffs=%zu (row_byte_diffs=%zu)\n",
                me.rel_rms, me.max_abs, me.exact_mismatches, byte_mismatches);
    CHECK(me.exact_mismatches == 0);

    // 2. Dumped ple_embd + l_last-0 -> ple_key/ple_value BF16 matmul -> grouped RMS norm -> ple_gate ->
    //    verify ple_gate-1 and ple_gated_value-1.
    auto upload_raw = [&](std::string_view name) {
        const TensorInfo* t = model.tensor(name);
        REQUIRE(t != nullptr);
        std::vector<std::byte> host(t->bytes);
        must(read_tensor_range(*t, 0, host.data(), host.size()));
        auto buf = must(gpu::DeviceBuffer::create(0, t->bytes));
        gpu::copy_async(buf.data(), host.data(), host.size(), stream);
        stream.sync();
        return std::pair{std::move(buf), t};
    };

    auto [d_w_key, t_w_key] = upload_raw("blk.1.ple_key.weight");
    auto [d_w_val, t_w_val] = upload_raw("blk.1.ple_value.weight");
    auto d_norm_key = upload_tensor_f32(model, "blk.1.ple_norm_key.weight", stream);
    auto d_norm_qry = upload_tensor_f32(model, "blk.1.ple_norm_query.weight", stream);
    auto d_norm_conv = upload_tensor_f32(model, "blk.1.ple_norm_conv.weight", stream);
    auto [d_w_conv, t_w_conv] = upload_raw("blk.1.ple_conv1d.weight");
    REQUIRE(t_w_conv->type == QuantType::F16);

    const auto hidden_in = dump.read_f32("l_last-0");
    auto d_embd = upload(ref_embd, stream);
    auto d_hidden = upload(hidden_in, stream);
    auto d_key = must(gpu::DeviceBuffer::create(0, size_t(T * hc_dim) * sizeof(float)));
    auto d_val = must(gpu::DeviceBuffer::create(0, size_t(T * n_embd) * sizeof(float)));
    auto d_qry = must(gpu::DeviceBuffer::create(0, size_t(T * hc_dim) * sizeof(float)));
    auto d_gate = must(gpu::DeviceBuffer::create(0, size_t(T * hc) * sizeof(float)));
    auto d_gated = must(gpu::DeviceBuffer::create(0, size_t(T * hc_dim) * sizeof(float)));

    const kernels::WeightView wv_key{d_w_key.data(), t_w_key->type, t_w_key->ne[0], t_w_key->ne[1],
                                     row_bytes(*quant_info(t_w_key->type), t_w_key->ne[0])};
    const kernels::WeightView wv_val{d_w_val.data(), t_w_val->type, t_w_val->ne[0], t_w_val->ne[1],
                                     row_bytes(*quant_info(t_w_val->type), t_w_val->ne[0])};
    const size_t key_ws_bytes = kernels::matmul_workspace_bytes(wv_key.type, wv_key.n_in, T);
    const size_t val_ws_bytes = kernels::matmul_workspace_bytes(wv_val.type, wv_val.n_in, T);
    auto d_ws_key = must(gpu::DeviceBuffer::create(0, std::max<size_t>(key_ws_bytes, 1)));
    auto d_ws_val = must(gpu::DeviceBuffer::create(0, std::max<size_t>(val_ws_bytes, 1)));
    kernels::matmul(wv_key, as<float>(d_embd.data()), as<float>(d_key.data()), T,
                    {d_ws_key.data(), d_ws_key.bytes()}, stream.get());
    kernels::matmul(wv_val, as<float>(d_embd.data()), as<float>(d_val.data()), T,
                    {d_ws_val.data(), d_ws_val.bytes()}, stream.get());

    kernels::rms_norm(as<float>(d_key.data()), as<float>(d_norm_key.data()), as<float>(d_key.data()), T * hc, n_embd,
                      hc, kRmsEps, stream.get());
    kernels::rms_norm(as<float>(d_hidden.data()), as<float>(d_norm_qry.data()), as<float>(d_qry.data()), T * hc, n_embd,
                      hc, kRmsEps, stream.get());
    kernels::ple_gate(as<float>(d_key.data()), as<float>(d_qry.data()), as<float>(d_val.data()),
                      as<float>(d_gated.data()), as<float>(d_gate.data()), T, hc, n_embd, stream.get());

    const auto ref_gate = dump.read_f32("ple_gate-1");
    const auto ref_gated = dump.read_f32("ple_gated_value-1");
    const auto got_gate = download<float>(d_gate, ref_gate.size(), stream);
    const auto got_gated = download<float>(d_gated, ref_gated.size(), stream);
    const Metrics mg = compare_f32(got_gate, ref_gate);
    const Metrics mgv = compare_f32(got_gated, ref_gated);
    std::printf("[parity] L01 ple_gate        rel_rms=%.3e max_abs=%.3e\n", mg.rel_rms, mg.max_abs);
    std::printf("[parity] L01 ple_gated_value rel_rms=%.3e max_abs=%.3e\n", mgv.rel_rms, mgv.max_abs);
    CHECK(mg.rel_rms < 5e-4);
    CHECK(mgv.rel_rms < 5e-4);

    // 3. Dumped ple_gated_value-1 -> grouped RMS norm (ple_norm_conv) -> ple_conv_silu -> verify ple_conv_out-1.
    auto d_gated_ref = upload(ref_gated, stream);
    auto d_normed = must(gpu::DeviceBuffer::create(0, size_t(T * hc_dim) * sizeof(float)));
    auto d_conv_out = must(gpu::DeviceBuffer::create(0, size_t(T * hc_dim) * sizeof(float)));

    kernels::rms_norm(as<float>(d_gated_ref.data()), as<float>(d_norm_conv.data()), as<float>(d_normed.data()), T * hc,
                      n_embd, hc, kRmsEps, stream.get());

    const int64_t hist = int64_t(conv_kernel - 1) * int64_t(ngram);
    const StateLayout layout{.regions = {StateRegionSpec{.n_layers = 1, .elems_per_layer = hist * hc_dim}}};
    StateSlots slots = must(StateSlots::create(0, layout, 1));
    const int slot = slots.allocate();
    REQUIRE(slot == 0);
    slots.reset(slot, stream);
    const std::vector<int32_t> slot_ids{slot};
    auto d_slot_ids = upload(slot_ids, stream);

    kernels::ple_conv_silu(as<float>(d_normed.data()), as<uint16_t>(d_w_conv.data()), QuantType::F16,
                           slots.region_base(0, 0), slots.region_slot_stride(0), as<int32_t>(d_slot_ids.data()),
                           as<float>(d_conv_out.data()), nullptr, nullptr, nullptr, 0, 0, -1, nullptr, 0, 1, T, hc_dim,
                           conv_kernel, ngram, stream.get());

    const auto ref_conv = dump.read_f32("ple_conv_out-1");
    const auto got_conv = download<float>(d_conv_out, ref_conv.size(), stream);
    const Metrics mc = compare_f32(got_conv, ref_conv);
    std::printf("[parity] L01 ple_conv_out    rel_rms=%.3e max_abs=%.3e\n", mc.rel_rms, mc.max_abs);
    // llama.cpp runs im2col + ggml_mul_mat(F16, F32) which casts x to F16 for cuBLAS at T=54 (~2e-4);
    // our kernel keeps x in fp32 (verified < 1e-6 against CPU fp64 in ple_test.cpp).
    CHECK(mc.rel_rms < 5e-4);
}
