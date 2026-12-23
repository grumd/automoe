// NemoChonk Nano config parsing, validation, weight binding, KV/state layouts and loader pre-GPU rejections on tiny
// synthetic GGUFs, plus the full Nano metadata shape. No GPU.
#include "../support/gguf_writer.h"
#include "model/nemochonk/nemochonk.h"
#include "model/nemochonk/nemochonk_config.h"
#include "model/nemochonk/nemochonk_loader.h"
#include "model/nemochonk/nemochonk_weights.h"

#include <array>
#include <cmath>
#include <doctest.h>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

using namespace am;
using am::test::GgufWriter;
using am::test::TempDir;

namespace {

constexpr NemochonkMixerKind kGdp = NemochonkMixerKind::Gdp;
constexpr NemochonkMixerKind kMqa = NemochonkMixerKind::SparseMqa;
constexpr NemochonkFfnKind kFfnNone = NemochonkFfnKind::None;
constexpr NemochonkFfnKind kFfnDense = NemochonkFfnKind::Dense;
constexpr NemochonkFfnKind kFfnMoe = NemochonkFfnKind::Moe;

struct TinyNemochonk {
    struct Layer {
        NemochonkMixerKind mixer = kGdp;
        NemochonkFfnKind ffn = kFfnNone;
    };

    // Covers every Nano block kind: GDP+dense, GDP-only, GDP+MoE, sparse-MQA+MoE.
    std::vector<Layer> trunk = {{kGdp, kFfnDense}, {kGdp, kFfnNone}, {kGdp, kFfnMoe}, {kMqa, kFfnMoe}};
    bool mtp_meta = false;   // nextn_predict_layers=1 and block_count includes the MTP block
    bool write_trunk = true; // write trunk layer tensors
    bool write_mtp = false;  // write blk.<n_trunk> MTP tensors + nextn heads
    bool mtp_pre_norm = true;
    bool write_token_embd = true;
    bool write_output = true;
    bool write_output_norm = true;
    bool write_hc_head_read = true;

    int64_t n_embd = 64;
    int64_t n_stream = 3;
    int64_t n_head = 4;
    int64_t head_dim = 64;
    int64_t index_heads = 2;
    int64_t index_dim = 16;
    int64_t index_top_k = 32;
    int64_t ssm_conv = 4;
    int64_t ssm_state = 16;
    int64_t ssm_k_heads = 2;
    int64_t ssm_v_heads = 2;
    int64_t ssm_inner = 32;
    int64_t n_expert = 4;
    int64_t expert_used = 2;
    int64_t expert_shared = 1;
    int64_t expert_ffn = 32;
    int64_t dense_ffn = 64;
    int64_t moe_latent = 32;
    int64_t n_vocab = 32;
    int64_t context = 4096;
    std::string arch = "nemochonk";
    float rms_eps = 1e-5f;
    float index_eps = 1e-6f;
    float expert_scale = 3.16f;
    bool expert_norm = true;
    int64_t expert_gating = 2;
    std::string bias_space = "score";
    bool has_decay_min = false;
    double decay_min = 0.0;
    bool write_vocab_size = true;

    std::set<std::string> drop;                                      // metadata keys or tensor names
    std::map<std::string, int64_t> int_override;                     // scalar metadata overrides
    std::map<std::string, bool> bool_override;                       // bool metadata overrides
    std::map<std::string, std::string> str_override;                 // string metadata overrides
    std::map<std::string, std::vector<int32_t>> arr_override;        // per-block array overrides
    std::map<std::string, QuantType> types;                          // tensor type overrides
    std::map<std::string, std::vector<int64_t>> shapes;              // tensor shape overrides
    std::vector<std::pair<std::string, std::vector<int64_t>>> extra; // extra F32 tensors
    std::function<void(GgufWriter&)> extra_meta;

    int n_meta_blocks() const { return int(trunk.size()) + (mtp_meta ? 1 : 0); }

    GgufWriter writer() const {
        GgufWriter w;
        const auto key = [](std::string_view name) { return std::string("nemochonk.") + std::string(name); };
        const auto present = [&](const std::string& k) { return !drop.contains(k); };
        const auto u32 = [&](std::string_view name, int64_t def) {
            const std::string k = key(name);
            if (!present(k))
                return;
            const auto it = int_override.find(k);
            w.u32(k, uint32_t(it != int_override.end() ? it->second : def));
        };
        const auto boolean = [&](std::string_view name, bool def) {
            const std::string k = key(name);
            if (!present(k))
                return;
            const auto it = bool_override.find(k);
            w.scalar<uint8_t>(k, GgufType::Bool, (it != bool_override.end() ? it->second : def) ? 1 : 0);
        };
        const auto string = [&](std::string_view name, std::string_view def) {
            const std::string k = key(name);
            if (!present(k))
                return;
            const auto it = str_override.find(k);
            w.str(k, it != str_override.end() ? it->second : std::string(def));
        };
        const auto arr = [&](std::string_view name, std::vector<int32_t> def) {
            const std::string k = key(name);
            if (!present(k))
                return;
            const auto it = arr_override.find(k);
            w.array<int32_t>(k, GgufType::I32, it != arr_override.end() ? it->second : def);
        };

        w.str("general.architecture", arch);
        u32("block_count", n_meta_blocks());
        if (mtp_meta || int_override.contains(key("nextn_predict_layers")))
            u32("nextn_predict_layers", mtp_meta ? 1 : 0);
        u32("context_length", context);
        u32("embedding_length", n_embd);
        u32("attention.head_count", n_head);
        u32("attention.key_length", head_dim);
        u32("attention.value_length", head_dim);
        w.scalar<float>(key("attention.layer_norm_rms_epsilon"), GgufType::F32, rms_eps);
        w.scalar<float>(key("attention.layer_norm_epsilon"), GgufType::F32, index_eps);
        u32("attention.indexer.head_count", index_heads);
        u32("attention.indexer.key_length", index_dim);
        u32("attention.indexer.top_k", index_top_k);
        u32("ssm.conv_kernel", ssm_conv);
        u32("ssm.state_size", ssm_state);
        u32("ssm.group_count", ssm_k_heads);
        u32("ssm.time_step_rank", ssm_v_heads);
        u32("ssm.inner_size", ssm_inner);
        if (has_decay_min || int_override.contains(key("ssm.decay_min")))
            w.scalar<float>(key("ssm.decay_min"), GgufType::F32, float(decay_min));
        u32("hyper_connection.count", n_stream);
        u32("expert_count", n_expert);
        u32("expert_used_count", expert_used);
        u32("expert_shared_count", expert_shared);
        u32("moe_latent_size", moe_latent);
        w.scalar<float>(key("expert_weights_scale"), GgufType::F32, expert_scale);
        boolean("expert_weights_norm", expert_norm);
        u32("expert_gating_func", expert_gating);
        string("router_bias_space", bias_space);
        arr("attention.head_count_kv", [&] {
            std::vector<int32_t> v;
            for (const Layer& l : trunk)
                v.push_back(l.mixer == kMqa ? 1 : 0);
            if (mtp_meta)
                v.push_back(1);
            return v;
        }());
        arr("feed_forward_length", [&] {
            std::vector<int32_t> v;
            for (const Layer& l : trunk)
                v.push_back(l.ffn == kFfnDense ? int32_t(dense_ffn) : 0);
            if (mtp_meta)
                v.push_back(0);
            return v;
        }());
        arr("expert_feed_forward_length", [&] {
            std::vector<int32_t> v;
            for (const Layer& l : trunk)
                v.push_back(l.ffn == kFfnMoe ? int32_t(expert_ffn) : 0);
            if (mtp_meta)
                v.push_back(int32_t(expert_ffn));
            return v;
        }());
        if (write_vocab_size)
            u32("vocab_size", n_vocab);

        std::vector<std::string> tokens;
        tokens.reserve(size_t(n_vocab));
        for (int64_t i = 0; i < n_vocab; ++i)
            tokens.push_back("t" + std::to_string(i));
        w.str_array("tokenizer.ggml.tokens", tokens);
        if (extra_meta)
            extra_meta(w);

        const auto t = [&](const std::string& name, QuantType def_type, std::vector<int64_t> def_shape) {
            if (drop.contains(name))
                return;
            const auto ty = types.find(name);
            const auto sh = shapes.find(name);
            w.tensor(name, ty != types.end() ? ty->second : def_type, sh != shapes.end() ? sh->second : def_shape);
        };
        using Q = QuantType;
        if (write_token_embd)
            t("token_embd.weight", Q::Q8_0, {n_embd, n_vocab});
        if (write_output)
            t("output.weight", Q::Q8_0, {n_embd, n_vocab});
        if (write_output_norm)
            t("output_norm.weight", Q::F32, {n_embd});
        if (write_hc_head_read)
            t("hc_head_read.weight", Q::F32, {n_stream});

        const int64_t q_dim = n_head * head_dim;
        const int64_t kv_dim = head_dim; // n_head_kv = 1
        const int64_t idx_q_dim = index_heads * index_dim;
        const int64_t gdp_q = ssm_k_heads * ssm_state;
        const int64_t gdp_conv = gdp_q + 3 * (gdp_q + ssm_inner);

        const auto write_layer = [&](int il, const Layer& lc, bool is_mtp) {
            const auto n = [&](std::string_view part) { return "blk." + std::to_string(il) + "." + std::string(part); };
            t(n("attn_norm.weight"), Q::F32, {n_embd});
            if (!is_mtp) {
                t(n("hc_attn_read.weight"), Q::F32, {n_stream});
                t(n("hc_attn_write.weight"), Q::F32, {n_stream});
                t(n("hc_attn_mix.weight"), Q::F32, {n_stream, n_stream});
            }
            if (lc.mixer == kGdp) {
                t(n("attn_q.weight"), Q::Q8_0, {n_embd, gdp_q});
                t(n("attn_k.weight"), Q::Q8_0, {n_embd, 3 * gdp_q});
                t(n("attn_v.weight"), Q::Q8_0, {n_embd, 3 * ssm_inner});
                t(n("attn_output.weight"), Q::Q8_0, {ssm_inner, n_embd});
                t(n("attn_gate.weight"), Q::Q8_0, {n_embd, ssm_inner});
                t(n("ssm_conv1d.weight"), Q::F32, {ssm_conv, gdp_conv});
                t(n("ssm_alpha.weight"), Q::BF16, {n_embd, ssm_k_heads});
                t(n("ssm_beta.weight"), Q::BF16, {n_embd, 3 * ssm_k_heads});
                t(n("ssm_a.weight"), Q::F32, {ssm_k_heads});
                t(n("ssm_dt.bias"), Q::F32, {ssm_k_heads});
                t(n("ssm_norm.weight"), Q::F32, {ssm_inner});
            } else {
                t(n("attn_q.weight"), Q::Q8_0, {n_embd, q_dim});
                t(n("attn_k.weight"), Q::Q8_0, {n_embd, kv_dim});
                t(n("attn_v.weight"), Q::Q8_0, {n_embd, kv_dim});
                t(n("attn_output.weight"), Q::Q8_0, {q_dim, n_embd});
                t(n("indexer.q_norm.weight"), Q::F32, {n_embd});
                t(n("indexer.q_norm.bias"), Q::F32, {n_embd});
                t(n("indexer.k_norm.weight"), Q::F32, {index_dim});
                t(n("indexer.k_norm.bias"), Q::F32, {index_dim});
                t(n("indexer.attn_q_b.weight"), Q::Q8_0, {n_embd, idx_q_dim});
                t(n("indexer.attn_k.weight"), Q::Q8_0, {n_embd, index_dim});
                t(n("indexer.proj.weight"), Q::F32, {n_embd, index_heads});
            }
            if (lc.ffn == kFfnNone)
                return;
            t(n("ffn_norm.weight"), Q::F32, {n_embd});
            if (!is_mtp) {
                t(n("hc_ffn_read.weight"), Q::F32, {n_stream});
                t(n("hc_ffn_write.weight"), Q::F32, {n_stream});
                t(n("hc_ffn_mix.weight"), Q::F32, {n_stream, n_stream});
            }
            if (lc.ffn == kFfnDense) {
                t(n("ffn_up.weight"), Q::Q8_0, {n_embd, dense_ffn});
                t(n("ffn_down.weight"), Q::Q8_0, {dense_ffn, n_embd});
                return;
            }
            if (!is_mtp)
                t(n("hc_moe_read.weight"), Q::F32, {n_stream});
            if (!is_mtp || mtp_pre_norm)
                t(n("ffn_pre_exp_norm.weight"), Q::F32, {n_embd});
            t(n("ffn_gate_inp.weight"), Q::F32, {n_embd, n_expert});
            t(n("exp_probs_b.bias"), Q::F32, {n_expert});
            t(n("ffn_latent_down.weight"), Q::Q8_0, {n_embd, moe_latent});
            t(n("ffn_latent_up.weight"), Q::Q8_0, {moe_latent, n_embd});
            t(n("ffn_routed_norm.weight"), Q::F32, {moe_latent});
            t(n("ffn_up_shexp.weight"), Q::Q8_0, {n_embd, expert_ffn});
            t(n("ffn_down_shexp.weight"), Q::Q8_0, {expert_ffn, n_embd});
            t(n("ffn_up_exps.weight"), Q::MXFP4, {moe_latent, expert_ffn, n_expert});
            t(n("ffn_down_exps.weight"), Q::MXFP4, {expert_ffn, moe_latent, n_expert});
        };

        if (write_trunk)
            for (int il = 0; il < int(trunk.size()); ++il)
                write_layer(il, trunk[size_t(il)], /*is_mtp=*/false);
        if (write_mtp) {
            const int il = int(trunk.size());
            write_layer(il, {kMqa, kFfnMoe}, /*is_mtp=*/true);
            const auto n = [&](std::string_view part) {
                return "blk." + std::to_string(il) + ".nextn." + std::string(part);
            };
            t(n("eh_proj.weight"), Q::Q8_0, {2 * n_embd, n_embd});
            t(n("enorm.weight"), Q::F32, {n_embd});
            t(n("hnorm.weight"), Q::F32, {n_embd});
            t(n("shared_head_norm.weight"), Q::F32, {n_embd});
        }
        for (const auto& [name, ne] : extra)
            w.tensor(name, Q::F32, ne);
        return w;
    }

    std::string write(const TempDir& dir, const std::string& name = "tiny_nemochonk.gguf") const {
        const std::string path = dir.file(name);
        writer().write(path);
        return path;
    }
};

GgufModel open_files(std::initializer_list<std::string> paths) {
    std::vector<std::string> v(paths);
    auto r = GgufModel::open(v);
    if (!r.ok())
        FAIL(r.error().message);
    return std::move(r).value();
}

GgufModel open_model(const TinyNemochonk& tiny, const TempDir& dir, const std::string& name = "tiny.gguf") {
    return open_files({tiny.write(dir, name)});
}

NemochonkConfig parse(const TinyNemochonk& tiny) {
    TempDir dir;
    GgufModel m = open_model(tiny, dir);
    auto c = NemochonkConfig::from_gguf(m);
    if (!c.ok())
        FAIL(c.error().message);
    return std::move(c).value();
}

std::string load_error(const TinyNemochonk& tiny, bool load_mtp = false, bool draft_only = false) {
    TempDir dir;
    GgufModel m = open_model(tiny, dir);
    auto c = NemochonkConfig::from_gguf(m);
    if (!c)
        return c.error().message;
    NemochonkWeights w;
    auto b =
        draft_only ? bind_nemochonk_mtp_weights(m, c.value(), w) : bind_nemochonk_weights(m, c.value(), w, load_mtp);
    return b ? std::string() : b.error().message;
}

void check_fails(const TinyNemochonk& tiny, std::initializer_list<std::string_view> needles) {
    const std::string e = load_error(tiny);
    REQUIRE_MESSAGE(!e.empty(), "expected an error mentioning ", *needles.begin());
    for (std::string_view n : needles)
        CHECK_MESSAGE(e.find(n) != std::string::npos, "'", n, "' not in: ", e);
}

GgufWriter nano_metadata(bool with_mtp = false) {
    GgufWriter w;
    const int n_trunk = 40;
    const int n_meta = n_trunk + (with_mtp ? 1 : 0);
    const std::vector<int32_t> head_count_kv = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
                                                0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    // Rebuild the 40-block Nano pattern from the measured arrays: dense FFN on 0,1,38,39; MoE on every 'E' block.
    const std::vector<int32_t> expert_ffn = {
        0,    0, 0,    4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0,    4096, 4096, 4096,
        4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 0,    4096, 4096, 0,    0};
    std::vector<int32_t> dense_ffn(size_t(n_trunk), 0);
    dense_ffn[0] = dense_ffn[1] = dense_ffn[38] = dense_ffn[39] = 12288;
    std::vector<int32_t> n_kv = head_count_kv;
    std::vector<int32_t> exp = expert_ffn;
    if (with_mtp) {
        n_kv.push_back(1);
        dense_ffn.push_back(0);
        exp.push_back(4096);
    }
    w.str("general.architecture", "nemochonk");
    w.u32("nemochonk.block_count", uint32_t(n_meta));
    if (with_mtp)
        w.u32("nemochonk.nextn_predict_layers", 1);
    w.u32("nemochonk.context_length", 1048576);
    w.u32("nemochonk.embedding_length", 3072);
    w.array<int32_t>("nemochonk.feed_forward_length", GgufType::I32, dense_ffn);
    w.u32("nemochonk.attention.head_count", 16);
    w.array<int32_t>("nemochonk.attention.head_count_kv", GgufType::I32, n_kv);
    w.scalar<float>("nemochonk.rope.freq_base", GgufType::F32, 10000.0f);
    w.scalar<float>("nemochonk.attention.layer_norm_rms_epsilon", GgufType::F32, 1e-5f);
    w.u32("nemochonk.attention.key_length", 256);
    w.u32("nemochonk.attention.value_length", 256);
    w.u32("nemochonk.expert_count", 512);
    w.u32("nemochonk.expert_used_count", 10);
    w.u32("nemochonk.expert_shared_count", 1);
    w.array<int32_t>("nemochonk.expert_feed_forward_length", GgufType::I32, exp);
    w.scalar<float>("nemochonk.expert_weights_scale", GgufType::F32, 3.1600000858306885f);
    w.scalar<uint8_t>("nemochonk.expert_weights_norm", GgufType::Bool, 1);
    w.u32("nemochonk.expert_gating_func", 2);
    w.u32("nemochonk.moe_latent_size", 768);
    w.u32("nemochonk.attention.indexer.head_count", 4);
    w.u32("nemochonk.attention.indexer.key_length", 128);
    w.u32("nemochonk.attention.indexer.top_k", 2048);
    w.scalar<float>("nemochonk.attention.layer_norm_epsilon", GgufType::F32, 1e-6f);
    w.u32("nemochonk.ssm.conv_kernel", 4);
    w.u32("nemochonk.ssm.group_count", 24);
    w.u32("nemochonk.ssm.state_size", 128);
    w.u32("nemochonk.ssm.time_step_rank", 24);
    w.u32("nemochonk.ssm.inner_size", 1536);
    w.str("nemochonk.router_bias_space", "score");
    w.u32("nemochonk.hyper_connection.count", 3);
    w.u32("nemochonk.vocab_size", 262144);
    std::vector<std::string> tokens(262144);
    w.str_array("tokenizer.ggml.tokens", tokens);
    return w;
}

} // namespace

TEST_CASE("NemoChonk Nano metadata parses the full configuration and layouts") {
    TempDir dir;
    GgufWriter w = nano_metadata();
    const std::string path = dir.file("nano_meta.gguf");
    w.write(path);
    GgufModel m = open_files({path});
    auto r = NemochonkConfig::from_gguf(m);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    const NemochonkConfig& c = r.value();
    CHECK(c.n_layer == 40);
    CHECK_FALSE(c.has_mtp);
    CHECK(c.n_embd == 3072);
    CHECK(c.n_vocab == 262144);
    CHECK(c.n_ctx_train == 1048576);
    CHECK(c.rms_eps == doctest::Approx(1e-5f));
    CHECK(c.index_norm_eps == doctest::Approx(1e-6f));
    CHECK(c.n_stream == 3);
    CHECK(c.n_head == 16);
    CHECK(c.n_head_kv == 1);
    CHECK(c.head_dim == 256);
    CHECK(c.index_n_head == 4);
    CHECK(c.index_head_dim == 128);
    CHECK(c.index_top_k == 2048);
    CHECK(c.ssm_conv_kernel == 4);
    CHECK(c.ssm_state == 128);
    CHECK(c.ssm_n_k_head == 24);
    CHECK(c.ssm_n_v_head == 24);
    CHECK(c.ssm_inner == 1536);
    CHECK(c.gdp_value_dim() == 64);
    CHECK(c.gdp_householder == 3);
    CHECK(c.n_expert == 512);
    CHECK(c.n_expert_used == 10);
    CHECK(c.n_expert_shared == 1);
    CHECK(c.dense_ffn == 12288);
    CHECK(c.expert_ffn == 4096);
    CHECK(c.moe_latent == 768);
    CHECK(c.expert_scale == doctest::Approx(3.16f));
    CHECK(c.router_bias_space == kernels::RouterBiasSpace::Score);
    CHECK(c.n_gdp_layers() == 32);
    CHECK(c.n_sparse_layers() == 8);
    CHECK(c.n_dense_ffn_layers() == 4);
    CHECK(c.n_moe_ffn_layers() == 28);
    CHECK(c.n_gdp_only_layers() == 8);

    const KvGeometry kv = c.kv_geometry(64);
    CHECK(kv.page_tokens == 64);
    CHECK(kv.kv_type == KvType::F16);
    CHECK(kv.block_tokens == 1);
    CHECK(kv.window == 0);
    REQUIRE(kv.groups.size() == 1);
    CHECK(kv.groups[0].n_layers == 8);
    CHECK(kv.groups[0].n_kv_heads == 1);
    CHECK(kv.groups[0].head_dim == 256);
    CHECK(kv.groups[0].side_dim == 128);
    CHECK_FALSE(kv.groups[0].side_pooled);
    CHECK(kv.has_side_rows());
    CHECK_FALSE(kv.has_pooled_side_rows());
    CHECK(KvPool::tier_capable(kv));
    CHECK(c.kv_geometry(64, true).groups[0].n_layers == 8); // no MTP block in this file

    const StateLayout st = c.state_layout();
    REQUIRE(st.regions.size() == 2);
    CHECK(st.regions[0].n_layers == 32);
    CHECK(st.regions[0].elems_per_layer == 24 * 64 * 128);
    CHECK(st.regions[1].n_layers == 32);
    CHECK(st.regions[1].elems_per_layer == 3 * 16896);
    CHECK(c.state_bytes_per_slot() == size_t(32) * size_t(24 * 64 * 128 + 3 * 16896) * sizeof(float));

    // Inline MTP metadata adds the MTP block after the 40 trunk layers.
    GgufWriter wm = nano_metadata(/*with_mtp=*/true);
    const std::string pm = dir.file("nano_meta_mtp.gguf");
    wm.write(pm);
    GgufModel mm = open_files({pm});
    auto rm = NemochonkConfig::from_gguf(mm);
    REQUIRE_MESSAGE(rm.ok(), rm.error().message);
    CHECK(rm.value().n_layer == 40);
    CHECK(rm.value().has_mtp);
    CHECK(rm.value().mtp_block == 40);
    CHECK(rm.value().mtp_layer.mixer == kMqa);
    CHECK(rm.value().mtp_layer.ffn == kFfnMoe);
    CHECK(rm.value().n_gdp_layers() == 32);
    CHECK(rm.value().n_sparse_layers() == 8);
    CHECK(rm.value().kv_geometry(64, false).groups[0].n_layers == 8);
    CHECK(rm.value().kv_geometry(64, true).groups[0].n_layers == 9);
    CHECK(rm.value().state_layout().regions[0].n_layers == 32); // MTP has no recurrent state
}

TEST_CASE("the tiny NemoChonk config covers all block kinds") {
    const NemochonkConfig c = parse(TinyNemochonk{});
    CHECK(c.n_layer == 4);
    CHECK_FALSE(c.has_mtp);
    CHECK(c.n_embd == 64);
    CHECK(c.n_vocab == 32);
    CHECK(c.n_ctx_train == 4096);
    CHECK(c.n_stream == 3);
    CHECK(c.n_head == 4);
    CHECK(c.n_head_kv == 1);
    CHECK(c.head_dim == 64);
    CHECK(c.index_n_head == 2);
    CHECK(c.index_head_dim == 16);
    CHECK(c.index_top_k == 32);
    CHECK(c.ssm_state == 16);
    CHECK(c.gdp_value_dim() == 16);
    CHECK(c.n_gdp_layers() == 3);
    CHECK(c.n_sparse_layers() == 1);
    CHECK(c.n_dense_ffn_layers() == 1);
    CHECK(c.n_moe_ffn_layers() == 2);
    CHECK(c.n_gdp_only_layers() == 1);
    REQUIRE(c.layers.size() == 4);
    CHECK(c.layers[0].mixer == kGdp);
    CHECK(c.layers[0].ffn == kFfnDense);
    CHECK(c.layers[1].mixer == kGdp);
    CHECK(c.layers[1].ffn == kFfnNone);
    CHECK(c.layers[2].mixer == kGdp);
    CHECK(c.layers[2].ffn == kFfnMoe);
    CHECK(c.layers[3].mixer == kMqa);
    CHECK(c.layers[3].ffn == kFfnMoe);
    CHECK(c.gdp_conv_dim() == 224);
    CHECK_FALSE(c.gdp_decay_clamp);

    const KvGeometry kv = c.kv_geometry(64);
    REQUIRE(kv.groups.size() == 1);
    CHECK(kv.groups[0].n_layers == 1);
    CHECK(kv.groups[0].n_kv_heads == 1);
    CHECK(kv.groups[0].head_dim == 64);
    CHECK(kv.groups[0].side_dim == 16);
    CHECK_FALSE(kv.groups[0].side_pooled);
    CHECK(kv.block_tokens == 1);
    const StateLayout st = c.state_layout();
    REQUIRE(st.regions.size() == 2);
    CHECK(st.regions[0].n_layers == 3);
    CHECK(st.regions[0].elems_per_layer == 2 * 16 * 16);
    CHECK(st.regions[1].n_layers == 3);
    CHECK(st.regions[1].elems_per_layer == 3 * 224);

    TinyNemochonk decay;
    decay.has_decay_min = true;
    decay.decay_min = -0.25;
    const NemochonkConfig dc = parse(decay);
    CHECK(dc.gdp_decay_clamp);
    CHECK(dc.gdp_decay_min == doctest::Approx(-0.25));
    TinyNemochonk no_clamp;
    no_clamp.has_decay_min = true;
    no_clamp.decay_min = 0.0;
    CHECK_FALSE(parse(no_clamp).gdp_decay_clamp);
}

TEST_CASE("NemoChonk config rejects missing and unsupported metadata by key") {
    SUBCASE("another architecture") {
        TinyNemochonk t;
        t.arch = "gemma4";
        check_fails(t, {"gemma4", "nemochonk"});
    }
    SUBCASE("missing key") {
        TinyNemochonk t;
        t.drop.insert("nemochonk.ssm.state_size");
        check_fails(t, {"nemochonk.ssm.state_size", "missing"});
    }
    SUBCASE("nextn_predict_layers above 1") {
        TinyNemochonk t;
        t.mtp_meta = true;
        t.int_override["nemochonk.nextn_predict_layers"] = 2;
        check_fails(t, {"nemochonk.nextn_predict_layers", "1"});
    }
    SUBCASE("block arrays of the wrong length") {
        TinyNemochonk t;
        t.arr_override["nemochonk.attention.head_count_kv"] = {0, 0, 1};
        check_fails(t, {"nemochonk.attention.head_count_kv", "3", "4"});
    }
    SUBCASE("sparse MQA with more than one KV head") {
        TinyNemochonk t;
        t.arr_override["nemochonk.attention.head_count_kv"] = {0, 0, 0, 2};
        check_fails(t, {"nemochonk.attention.head_count_kv", "block 3", "2"});
    }
    SUBCASE("a block with both dense and expert widths") {
        TinyNemochonk t;
        t.arr_override["nemochonk.feed_forward_length"] = {64, 0, 0, 0};
        t.arr_override["nemochonk.expert_feed_forward_length"] = {32, 0, 32, 32};
        check_fails(t, {"block 0", "both", "feed_forward_length"});
    }
    SUBCASE("sparse MQA without a MoE FFN") {
        TinyNemochonk t;
        t.trunk[3].ffn = kFfnNone;
        check_fails(t, {"block 3", "sparse MQA", "expert_feed_forward_length"});
    }
    SUBCASE("sparse MQA with a dense FFN") {
        TinyNemochonk t;
        t.trunk[3].ffn = kFfnDense;
        check_fails(t, {"block 3", "sparse MQA"});
    }
    SUBCASE("two different dense widths") {
        TinyNemochonk t;
        t.trunk.push_back({kGdp, kFfnDense});
        t.arr_override["nemochonk.feed_forward_length"] = {64, 0, 0, 0, 96};
        t.arr_override["nemochonk.expert_feed_forward_length"] = {0, 0, 32, 32, 0};
        check_fails(t, {"nemochonk.feed_forward_length", "block 4", "96", "64"});
    }
    SUBCASE("two different expert widths") {
        TinyNemochonk t;
        t.arr_override["nemochonk.expert_feed_forward_length"] = {0, 0, 32, 64};
        check_fails(t, {"nemochonk.expert_feed_forward_length", "block 3", "64", "32"});
    }
    SUBCASE("an MTP block that is not sparse MQA + MoE") {
        TinyNemochonk t;
        t.mtp_meta = true;
        t.arr_override["nemochonk.attention.head_count_kv"] = {0, 0, 0, 1, 0};
        t.arr_override["nemochonk.expert_feed_forward_length"] = {0, 0, 32, 32, 32};
        check_fails(t, {"MTP block 4", "sparse MQA"});
    }
    SUBCASE("residual streams other than 3") {
        TinyNemochonk t;
        t.int_override["nemochonk.hyper_connection.count"] = 2;
        check_fails(t, {"nemochonk.hyper_connection.count", "2", "3"});
    }
    SUBCASE("GDP conv width other than 4") {
        TinyNemochonk t;
        t.int_override["nemochonk.ssm.conv_kernel"] = 3;
        check_fails(t, {"nemochonk.ssm.conv_kernel", "3", "4"});
    }
    SUBCASE("an unsupported GDP state size") {
        TinyNemochonk t;
        t.int_override["nemochonk.ssm.state_size"] = 96;
        check_fails(t, {"nemochonk.ssm.state_size", "96"});
    }
    SUBCASE("GDP inner size not divisible by the heads") {
        TinyNemochonk t;
        t.int_override["nemochonk.ssm.inner_size"] = 31;
        check_fails(t, {"nemochonk.ssm.inner_size", "31"});
    }
    SUBCASE("GDP head counts incompatible") {
        TinyNemochonk t;
        t.int_override["nemochonk.ssm.time_step_rank"] = 3;
        check_fails(t, {"nemochonk.ssm.time_step_rank", "3", "2"});
    }
    SUBCASE("an unsupported sparse attention head dim") {
        TinyNemochonk t;
        t.int_override["nemochonk.attention.key_length"] = 96;
        t.int_override["nemochonk.attention.value_length"] = 96;
        check_fails(t, {"nemochonk.attention.key_length", "96"});
    }
    SUBCASE("key and value head dims differ") {
        TinyNemochonk t;
        t.int_override["nemochonk.attention.value_length"] = 32;
        check_fails(t, {"nemochonk.attention.value_length", "32", "nemochonk.attention.key_length", "64"});
    }
    SUBCASE("too many indexer heads") {
        TinyNemochonk t;
        t.int_override["nemochonk.attention.indexer.head_count"] = 5;
        check_fails(t, {"nemochonk.attention.indexer.head_count", "5", "4"});
    }
    SUBCASE("a shared expert count other than 1") {
        TinyNemochonk t;
        t.int_override["nemochonk.expert_shared_count"] = 2;
        check_fails(t, {"nemochonk.expert_shared_count", "2", "1"});
    }
    SUBCASE("unnormalized routing") {
        TinyNemochonk t;
        t.bool_override["nemochonk.expert_weights_norm"] = false;
        check_fails(t, {"nemochonk.expert_weights_norm", "false"});
    }
    SUBCASE("a gating function other than sigmoid") {
        TinyNemochonk t;
        t.int_override["nemochonk.expert_gating_func"] = 1;
        check_fails(t, {"nemochonk.expert_gating_func", "1", "2"});
    }
    SUBCASE("a router bias space other than score/logit") {
        TinyNemochonk t;
        t.str_override["nemochonk.router_bias_space"] = "value";
        check_fails(t, {"nemochonk.router_bias_space", "value"});
    }
    SUBCASE("top-k beyond the experts") {
        TinyNemochonk t;
        t.int_override["nemochonk.expert_used_count"] = 5;
        check_fails(t, {"nemochonk.expert_used_count", "5", "nemochonk.expert_count"});
    }
    SUBCASE("a vocab size that disagrees with the tokenizer") {
        TinyNemochonk t;
        t.int_override["nemochonk.vocab_size"] = 48;
        check_fails(t, {"nemochonk.vocab_size", "48", "32"});
    }
    SUBCASE("the logit bias space is accepted") {
        TinyNemochonk t;
        t.str_override["nemochonk.router_bias_space"] = "logit";
        CHECK(parse(t).router_bias_space == kernels::RouterBiasSpace::Logit);
    }
}

TEST_CASE("the tiny NemoChonk weights bind every role") {
    TempDir dir;
    TinyNemochonk tiny;
    GgufModel m = open_model(tiny, dir);
    const NemochonkConfig c = NemochonkConfig::from_gguf(m).value();
    NemochonkWeights w;
    auto dense = bind_nemochonk_weights(m, c, w);
    REQUIRE_MESSAGE(dense.ok(), dense.error().message);
    CHECK(dense.value().size() == 96); // global 4 + layers 21 + 15 + 28 + 28
    CHECK(w.layers.size() == 4);
    CHECK(w.moe.size() == 2);
    CHECK(w.global.token_embd.tensor != nullptr);
    CHECK(w.global.output.tensor != nullptr);
    CHECK(w.global.output_norm.tensor != nullptr);
    CHECK(w.global.hc_head_read.tensor != nullptr);
    CHECK(w.layers[0].dense_ffn.up.tensor != nullptr);
    CHECK(w.layers[0].dense_ffn.down.tensor != nullptr);
    CHECK(w.layers[0].moe.router.tensor == nullptr);
    CHECK(w.layers[1].ffn_norm.tensor == nullptr);
    CHECK(w.layers[1].hc_ffn_read.tensor == nullptr);
    CHECK(w.layers[1].gdp.q.tensor != nullptr);
    CHECK(w.layers[2].moe.router.tensor != nullptr);
    CHECK(w.layers[2].moe.pre_exp_norm.tensor != nullptr);
    CHECK(w.layers[2].moe.latent_down.tensor != nullptr);
    CHECK(w.layers[2].moe.shared_up.tensor != nullptr);
    CHECK(w.layers[3].mqa.q.tensor != nullptr);
    CHECK(w.layers[3].mqa.index_q.tensor->ne == std::array<int64_t, 4>{64, 32, 1, 1});
    CHECK(w.layers[3].mqa.index_proj.tensor->type == QuantType::F32);
    CHECK(w.layers[3].gdp.q.tensor == nullptr);
    CHECK(w.moe[0].layer == 2);
    CHECK(w.moe[0].n_expert == 4);
    CHECK(w.moe[0].top_k == 2);
    CHECK(w.moe[0].ungated);
    CHECK(w.moe[0].unary_act == kernels::UnaryAct::ClampedSqrRelu);
    CHECK(w.moe[0].gate == nullptr);
    CHECK(w.moe[0].gate_up == nullptr);
    REQUIRE(w.moe[0].up != nullptr);
    REQUIRE(w.moe[0].down != nullptr);
    CHECK(w.moe[0].up->name == "blk.2.ffn_up_exps.weight");
    CHECK(w.moe[0].down->name == "blk.2.ffn_down_exps.weight");
    CHECK(w.moe[0].up->ne == std::array<int64_t, 4>{32, 32, 4, 1});
    CHECK(w.moe[0].down->ne == std::array<int64_t, 4>{32, 32, 4, 1});
    CHECK(w.moe[1].layer == 3);
    std::set<const DenseWeight*> unique(dense.value().begin(), dense.value().end());
    CHECK(unique.size() == dense.value().size());
    CHECK_FALSE(w.has_mtp);
}

TEST_CASE("NemoChonk MTP binding covers inline, companion-pack and standalone draft forms") {
    SUBCASE("inline MTP is loaded only when requested") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.mtp_meta = true;
        tiny.write_mtp = true;
        GgufModel m = open_model(tiny, dir);
        const NemochonkConfig c = NemochonkConfig::from_gguf(m).value();
        CHECK(c.has_mtp);

        NemochonkWeights without;
        auto r0 = bind_nemochonk_weights(m, c, without, /*load_mtp=*/false);
        REQUIRE_MESSAGE(r0.ok(), r0.error().message);
        CHECK_FALSE(without.has_mtp);
        CHECK(without.moe.size() == 2);

        NemochonkWeights with;
        auto r1 = bind_nemochonk_weights(m, c, with, /*load_mtp=*/true);
        REQUIRE_MESSAGE(r1.ok(), r1.error().message);
        CHECK(with.has_mtp);
        CHECK(with.mtp.layer.mqa.q.tensor != nullptr);
        CHECK(with.mtp.layer.hc_attn_read.tensor == nullptr);
        CHECK(with.mtp.layer.moe.pre_exp_norm.tensor != nullptr);
        CHECK(with.mtp.eh_proj.tensor->ne == std::array<int64_t, 4>{128, 64, 1, 1});
        CHECK(with.mtp.shared_head_norm.tensor != nullptr);
        CHECK(with.moe.size() == 3);
        CHECK(with.moe.back().layer == 4);
    }
    SUBCASE("the MTP pre-norm is optional on the MTP block") {
        TinyNemochonk tiny;
        tiny.mtp_meta = true;
        tiny.write_mtp = true;
        tiny.mtp_pre_norm = false;
        CHECK(load_error(tiny, /*load_mtp=*/true).empty());
        TinyNemochonk missing_trunk_norm;
        missing_trunk_norm.mtp_meta = true;
        missing_trunk_norm.write_mtp = true;
        missing_trunk_norm.drop.insert("blk.2.ffn_pre_exp_norm.weight");
        check_fails(missing_trunk_norm, {"missing tensor", "blk.2.ffn_pre_exp_norm.weight"});
    }
    SUBCASE("a companion MTP pack adds the MTP block without its own metadata") {
        TempDir dir;
        TinyNemochonk target;
        target.write_mtp = false;
        const std::string target_path = target.write(dir, "target.gguf");
        TinyNemochonk pack;
        pack.mtp_meta = false;
        pack.write_trunk = false;
        pack.write_token_embd = false;
        pack.write_output = false;
        pack.write_output_norm = false;
        pack.write_hc_head_read = false;
        pack.write_mtp = true;
        // The pack file's own metadata is not used as a companion, but GgufModel::open needs valid tensors.
        const std::string pack_path = pack.write(dir, "pack.gguf");
        GgufModel m = open_files({target_path, pack_path});
        const NemochonkConfig c = NemochonkConfig::from_gguf(m).value();
        CHECK(c.has_mtp);
        CHECK(c.mtp_block == 4);
        CHECK(c.n_layer == 4);
        NemochonkWeights w;
        auto r = bind_nemochonk_weights(m, c, w, /*load_mtp=*/true);
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(w.has_mtp);
        CHECK(w.mtp.layer.mqa.q.tensor != nullptr);
        CHECK(w.moe.size() == 3);
    }
    SUBCASE("a standalone MTP draft binds only its MTP block and nextn heads") {
        TempDir dir;
        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        GgufModel m = open_model(draft, dir, "draft.gguf");
        const NemochonkConfig c = NemochonkConfig::from_gguf(m).value();
        CHECK(c.has_mtp);
        NemochonkWeights w;
        auto r = bind_nemochonk_mtp_weights(m, c, w);
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(w.layers.empty());
        CHECK(w.moe.size() == 1);
        CHECK(w.moe[0].layer == 4);
        CHECK(w.mtp.layer.mqa.q.tensor != nullptr);
        CHECK(w.global.token_embd.tensor == nullptr);
    }
    SUBCASE("a draft with no MTP block fails") {
        TinyNemochonk draft;
        draft.write_trunk = false;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        CHECK(load_error(draft, true, true).find("no MTP block") != std::string::npos);
    }
    SUBCASE("nextn.output.weight binds with load_mtp and is ignored without it") {
        TempDir dir;
        TinyNemochonk trunk;
        trunk.types["output.weight"] = QuantType::BF16;
        trunk.write_mtp = false;
        GgufWriter pk;
        pk.str("general.architecture", "nemochonk");
        TinyNemochonk full;
        full.mtp_meta = true;
        full.write_mtp = true;
        // Build a trunk GGUF and a companion pack with a narrower Q8_0 output.weight + blk.4 MTP block.
        const std::string trunk_path = dir.file("trunk_bf16.gguf");
        {
            GgufModel tm = open_model(trunk, dir, "trunk_bf16.gguf");
            (void)tm;
        }
        pk.tensor("output.weight", QuantType::Q8_0, {trunk.n_embd, trunk.n_vocab});
        pk.tensor("blk.4.attn_norm.weight", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.attn_q.weight", QuantType::Q8_0, {trunk.n_embd, int64_t(trunk.n_head) * trunk.head_dim});
        pk.tensor("blk.4.attn_k.weight", QuantType::Q8_0, {trunk.n_embd, trunk.head_dim});
        pk.tensor("blk.4.attn_v.weight", QuantType::Q8_0, {trunk.n_embd, trunk.head_dim});
        pk.tensor("blk.4.attn_output.weight", QuantType::Q8_0, {int64_t(trunk.n_head) * trunk.head_dim, trunk.n_embd});
        pk.tensor("blk.4.indexer.q_norm.weight", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.indexer.q_norm.bias", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.indexer.k_norm.weight", QuantType::F32, {trunk.index_dim});
        pk.tensor("blk.4.indexer.k_norm.bias", QuantType::F32, {trunk.index_dim});
        pk.tensor("blk.4.indexer.attn_q_b.weight", QuantType::Q8_0,
                  {trunk.n_embd, int64_t(trunk.index_heads) * trunk.index_dim});
        pk.tensor("blk.4.indexer.attn_k.weight", QuantType::Q8_0, {trunk.n_embd, trunk.index_dim});
        pk.tensor("blk.4.indexer.proj.weight", QuantType::F32, {trunk.n_embd, trunk.index_heads});
        pk.tensor("blk.4.ffn_norm.weight", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.ffn_pre_exp_norm.weight", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.ffn_gate_inp.weight", QuantType::F32, {trunk.n_embd, trunk.n_expert});
        pk.tensor("blk.4.exp_probs_b.bias", QuantType::F32, {trunk.n_expert});
        pk.tensor("blk.4.ffn_latent_down.weight", QuantType::Q8_0, {trunk.n_embd, trunk.moe_latent});
        pk.tensor("blk.4.ffn_latent_up.weight", QuantType::Q8_0, {trunk.moe_latent, trunk.n_embd});
        pk.tensor("blk.4.ffn_routed_norm.weight", QuantType::F32, {trunk.moe_latent});
        pk.tensor("blk.4.ffn_up_shexp.weight", QuantType::Q8_0, {trunk.n_embd, trunk.expert_ffn});
        pk.tensor("blk.4.ffn_down_shexp.weight", QuantType::Q8_0, {trunk.expert_ffn, trunk.n_embd});
        pk.tensor("blk.4.ffn_up_exps.weight", QuantType::MXFP4, {trunk.moe_latent, trunk.expert_ffn, trunk.n_expert});
        pk.tensor("blk.4.ffn_down_exps.weight", QuantType::MXFP4, {trunk.expert_ffn, trunk.moe_latent, trunk.n_expert});
        pk.tensor("blk.4.nextn.eh_proj.weight", QuantType::Q8_0, {2 * trunk.n_embd, trunk.n_embd});
        pk.tensor("blk.4.nextn.enorm.weight", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.nextn.hnorm.weight", QuantType::F32, {trunk.n_embd});
        pk.tensor("blk.4.nextn.shared_head_norm.weight", QuantType::F32, {trunk.n_embd});
        const std::string pack_path = dir.file("pack_q8.gguf");
        pk.write(pack_path);

        const std::vector<std::string> paths{trunk_path, pack_path};
        GgufModel merged = GgufModel::open(paths).value();
        REQUIRE(merged.tensor("nextn.output.weight") != nullptr);
        const NemochonkConfig c = NemochonkConfig::from_gguf(merged).value();
        CHECK(c.has_mtp);

        NemochonkWeights w_no_mtp;
        auto r0 = bind_nemochonk_weights(merged, c, w_no_mtp, /*load_mtp=*/false);
        REQUIRE_MESSAGE(r0.ok(), r0.error().message);
        CHECK_FALSE(w_no_mtp.has_mtp);
        CHECK(w_no_mtp.mtp.output.tensor == nullptr);

        NemochonkWeights w_mtp;
        auto r1 = bind_nemochonk_weights(merged, c, w_mtp, /*load_mtp=*/true);
        REQUIRE_MESSAGE(r1.ok(), r1.error().message);
        CHECK(w_mtp.has_mtp);
        REQUIRE(w_mtp.mtp.output.tensor != nullptr);
        CHECK(w_mtp.mtp.output.tensor->name == "nextn.output.weight");
        CHECK(w_mtp.mtp.output.tensor->type == QuantType::Q8_0);
        CHECK(w_mtp.global.output.tensor->type == QuantType::BF16);
    }
    SUBCASE("a standalone draft binds output.weight only when strictly narrower than the target") {
        TempDir dir;
        TinyNemochonk trunk_bf16;
        trunk_bf16.types["output.weight"] = QuantType::BF16;
        GgufModel target_bf16 = open_model(trunk_bf16, dir, "target_bf16.gguf");
        const NemochonkConfig tc_bf16 = NemochonkConfig::from_gguf(target_bf16).value();

        TinyNemochonk trunk_q8;
        trunk_q8.types["output.weight"] = QuantType::Q8_0;
        GgufModel target_q8 = open_model(trunk_q8, dir, "target_q8.gguf");
        const NemochonkConfig tc_q8 = NemochonkConfig::from_gguf(target_q8).value();

        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        draft.types["output.weight"] = QuantType::Q8_0;
        GgufModel draft_m = open_model(draft, dir, "draft_q8.gguf");
        const NemochonkConfig dc = NemochonkConfig::from_gguf(draft_m).value();

        NemochonkWeights w_narrow;
        REQUIRE(bind_nemochonk_weights(target_bf16, tc_bf16, w_narrow, false).ok());
        auto r_narrow = bind_nemochonk_mtp_weights(draft_m, dc, w_narrow);
        REQUIRE_MESSAGE(r_narrow.ok(), r_narrow.error().message);
        REQUIRE(w_narrow.mtp.output.tensor != nullptr);
        CHECK(w_narrow.mtp.output.tensor->type == QuantType::Q8_0);
        CHECK(w_narrow.mtp.output.tensor->file_index == 0);

        NemochonkWeights w_equal;
        REQUIRE(bind_nemochonk_weights(target_q8, tc_q8, w_equal, false).ok());
        auto r_equal = bind_nemochonk_mtp_weights(draft_m, dc, w_equal);
        REQUIRE_MESSAGE(r_equal.ok(), r_equal.error().message);
        CHECK(w_equal.mtp.output.tensor == nullptr);
    }
}

TEST_CASE("NemoChonk tensor errors name the tensor") {
    SUBCASE("a missing tensor") {
        TinyNemochonk t;
        t.drop.insert("blk.3.indexer.k_norm.weight");
        check_fails(t, {"missing tensor", "blk.3.indexer.k_norm.weight"});
    }
    SUBCASE("a shape mismatch") {
        TinyNemochonk t;
        t.shapes["blk.2.ffn_latent_up.weight"] = {32, 32};
        check_fails(t, {"blk.2.ffn_latent_up.weight", "[32, 32]", "[32, 64]"});
    }
    SUBCASE("a norm that is not F32") {
        TinyNemochonk t;
        t.types["blk.0.ssm_norm.weight"] = QuantType::F16;
        check_fails(t, {"blk.0.ssm_norm.weight", "F16", "expected F32"});
    }
    SUBCASE("a GDP conv that is not F32") {
        TinyNemochonk t;
        t.types["blk.0.ssm_conv1d.weight"] = QuantType::F16;
        check_fails(t, {"blk.0.ssm_conv1d.weight", "F16", "expected F32", "GDP conv1d"});
    }
    SUBCASE("a router that is not F32") {
        TinyNemochonk t;
        t.types["blk.2.ffn_gate_inp.weight"] = QuantType::BF16;
        check_fails(t, {"blk.2.ffn_gate_inp.weight", "BF16", "expected F32"});
    }
    SUBCASE("a matmul weight without GPU kernels") {
        TinyNemochonk t;
        t.types["blk.3.attn_q.weight"] = QuantType::Q4_1;
        check_fails(t, {"blk.3.attn_q.weight", "Q4_1"});
    }
    SUBCASE("an expert bank of an unsupported shape") {
        TinyNemochonk t;
        t.shapes["blk.2.ffn_down_exps.weight"] = {32, 32, 3};
        check_fails(t, {"blk.2.ffn_down_exps.weight"});
    }
    SUBCASE("an unknown tensor") {
        TinyNemochonk t;
        t.extra.push_back({"blk.0.mystery.weight", {4}});
        check_fails(t, {"unknown tensor", "blk.0.mystery.weight"});
    }
    SUBCASE("an unknown tensor in a draft-only file") {
        TinyNemochonk t;
        t.mtp_meta = true;
        t.write_trunk = true;
        t.write_mtp = true;
        CHECK(load_error(t, true).empty()); // full target loads with inline MTP
        CHECK(load_error(t, true, true).find("unknown tensor") != std::string::npos);
    }
    SUBCASE("a missing MTP tensor when it is requested") {
        TinyNemochonk t;
        t.mtp_meta = true;
        t.write_mtp = true;
        t.drop.insert("blk.4.nextn.eh_proj.weight");
        CHECK(load_error(t, true).find("blk.4.nextn.eh_proj.weight") != std::string::npos);
    }
    SUBCASE("mmproj tensors are ignored by the text binder") {
        TempDir dir;
        TinyNemochonk t;
        const std::string main_path = t.write(dir, "main.gguf");
        GgufWriter mm;
        mm.str("general.architecture", "clip");
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
        mm.u32("clip.projector_type", 0); // not parsed here; just mark a vision encoder
        mm.tensor("v.mystery.weight", QuantType::F32, {4});
        const std::string mm_path = dir.file("mm.gguf");
        mm.write(mm_path);
        GgufModel m = open_files({main_path, mm_path});
        const NemochonkConfig c = NemochonkConfig::from_gguf(m).value();
        NemochonkWeights w;
        auto r = bind_nemochonk_weights(m, c, w);
        REQUIRE_MESSAGE(r.ok(), r.error().message);
    }
}

TEST_CASE("NemoChonk loader rejects bad drafter combinations and TP before GPU work") {
    const ModelLoader& loader = nemochonk_loader();
    CHECK(loader.arch() == "nemochonk");

    SUBCASE("unknown spec kind") {
        TempDir dir;
        GgufModel m = open_model(TinyNemochonk{}, dir);
        const int devs[1] = {0};
        const DraftConfig d{.kind = "dflash", .n_max = 1};
        auto r = loader.load(m, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("--spec dflash") != std::string::npos);
        CHECK(r.error().message.find("mtp") != std::string::npos);
    }
    SUBCASE("mtp depth above 3") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.mtp_meta = true;
        tiny.write_mtp = true;
        GgufModel m = open_model(tiny, dir);
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 4, .p_min = 0.5f};
        auto r = loader.load(m, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("--spec-mtp-n-max") != std::string::npos);
        CHECK(r.error().message.find("4") != std::string::npos);
    }
    SUBCASE("mtp without an MTP block or draft model") {
        TempDir dir;
        GgufModel m = open_model(TinyNemochonk{}, dir);
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f};
        auto r = loader.load(m, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("no MTP block") != std::string::npos);
        CHECK(r.error().message.find("--draft-model") != std::string::npos);
    }
    SUBCASE("inline MTP plus a separate draft model conflicts") {
        TempDir dir;
        TinyNemochonk inline_target;
        inline_target.mtp_meta = true;
        inline_target.write_mtp = true;
        GgufModel target = open_model(inline_target, dir, "target.gguf");
        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        GgufModel draft_model = open_model(draft, dir, "draft.gguf");
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &draft_model};
        auto r = loader.load(target, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("inline MTP") != std::string::npos);
        CHECK(r.error().message.find("--draft-model") != std::string::npos);
    }
    SUBCASE("a separate draft of another architecture") {
        TempDir dir;
        GgufModel target = open_model(TinyNemochonk{}, dir, "target.gguf");
        TinyNemochonk draft;
        draft.arch = "qwen4exp";
        GgufModel draft_model = open_model(draft, dir, "draft.gguf");
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &draft_model};
        auto r = loader.load(target, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("qwen4exp") != std::string::npos);
    }
    SUBCASE("a separate draft without an MTP block") {
        TempDir dir;
        GgufModel target = open_model(TinyNemochonk{}, dir, "target.gguf");
        TinyNemochonk draft;
        draft.write_trunk = false;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        GgufModel draft_model = open_model(draft, dir, "draft.gguf");
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &draft_model};
        auto r = loader.load(target, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("no MTP block") != std::string::npos);
    }
    SUBCASE("a separate draft with mismatched dimensions") {
        TempDir dir;
        GgufModel target = open_model(TinyNemochonk{}, dir, "target.gguf");
        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        draft.n_embd = 128;
        GgufModel draft_model = open_model(draft, dir, "draft.gguf");
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &draft_model};
        auto r = loader.load(target, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("embedding length") != std::string::npos);
        CHECK(r.error().message.find("128") != std::string::npos);
        CHECK(r.error().message.find("64") != std::string::npos);
    }
    SUBCASE("a separate draft with a missing MTP tensor") {
        TempDir dir;
        GgufModel target = open_model(TinyNemochonk{}, dir, "target.gguf");
        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        draft.drop.insert("blk.4.nextn.shared_head_norm.weight");
        GgufModel draft_model = open_model(draft, dir, "draft.gguf");
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &draft_model};
        auto r = loader.load(target, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("blk.4.nextn.shared_head_norm.weight") != std::string::npos);
    }
    SUBCASE("an inline mtp request with non-divisible TP dimensions fails before GPU work") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.mtp_meta = true;
        tiny.write_mtp = true;
        tiny.n_head = 3; // TP=2 needs an even head count
        GgufModel m = open_model(tiny, dir);
        const int devs[2] = {0, 1};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f};
        auto r = loader.load(m, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("tensor parallelism") != std::string::npos);
        CHECK(r.error().message.find("attention.head_count") != std::string::npos);
        CHECK(r.error().message.find("3") != std::string::npos);
    }
    SUBCASE("duplicate pair-rank devices are rejected before GPU work") {
        TempDir dir;
        GgufModel target = open_model(TinyNemochonk{}, dir, "target.gguf");
        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        GgufModel draft_model = open_model(draft, dir, "draft.gguf");
        const int devs[2] = {0, 0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &draft_model};
        auto r = loader.load(target, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("duplicate device") != std::string::npos);
    }
    SUBCASE("a broken target missing output_norm is not called an MTP-only draft") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.write_output_norm = false;
        GgufModel m = open_model(tiny, dir);
        const int devs[1] = {0};
        auto r = loader.load(m, {.devices = devs, .drafts = {}});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("output_norm.weight") != std::string::npos);
        CHECK(r.error().message.find("MTP-only") == std::string::npos);
    }
    SUBCASE("a stray tensor at the next block does not create a companion MTP block") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.extra.push_back({"blk.4.mystery.weight", {4}});
        GgufModel m = open_model(tiny, dir);
        const NemochonkConfig c = NemochonkConfig::from_gguf(m).value();
        CHECK_FALSE(c.has_mtp);
        NemochonkWeights w;
        auto r = bind_nemochonk_weights(m, c, w);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("blk.4.mystery.weight") != std::string::npos);
    }
    SUBCASE("NaN p_min is rejected") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.mtp_meta = true;
        tiny.write_mtp = true;
        GgufModel m = open_model(tiny, dir);
        const int devs[1] = {0};
        const DraftConfig d{.kind = "mtp", .n_max = 2, .p_min = std::numeric_limits<float>::quiet_NaN()};
        auto r = loader.load(m, {.devices = devs, .drafts = std::span(&d, 1)});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("--spec-mtp-p-min") != std::string::npos);
    }
    SUBCASE("a target that is an MTP-only draft") {
        TempDir dir;
        TinyNemochonk draft;
        draft.mtp_meta = true;
        draft.write_trunk = false;
        draft.write_mtp = true;
        draft.write_output_norm = false;
        draft.write_hc_head_read = false;
        GgufModel m = open_model(draft, dir);
        const int devs[1] = {0};
        auto r = loader.load(m, {.devices = devs, .drafts = {}});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("MTP-only") != std::string::npos);
        CHECK(r.error().message.find("--draft-model") != std::string::npos);
    }
    SUBCASE("GPUs other than one or two") {
        TempDir dir;
        GgufModel m = open_model(TinyNemochonk{}, dir);
        const int devs[3] = {0, 1, 2};
        auto r = loader.load(m, {.devices = devs, .drafts = {}});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("1 or 2") != std::string::npos);
    }
    SUBCASE("TP=2 with non-divisible shard dimensions is rejected before uploading") {
        TempDir dir;
        TinyNemochonk tiny;
        tiny.n_head = 3; // odd head count: TP=2 cannot split the Q heads evenly
        GgufModel m = open_model(tiny, dir);
        const int devs[2] = {0, 1};
        auto r = loader.load(m, {.devices = devs, .drafts = {}});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("tensor parallelism") != std::string::npos);
        CHECK(r.error().message.find("attention.head_count") != std::string::npos);
        CHECK(r.error().message.find("3") != std::string::npos);
    }
}

TEST_CASE("NemoChonk TP config validation rejects non-divisible sharded dimensions") {
    const NemochonkConfig base = parse(TinyNemochonk{});
    CHECK(validate_nemochonk_tp_config(base, 1).ok());
    CHECK(validate_nemochonk_tp_config(base, 2).ok());
    CHECK_FALSE(validate_nemochonk_tp_config(base, 3).ok());

    auto check_bad = [&](NemochonkConfig c, std::string_view needle) {
        const auto r = validate_nemochonk_tp_config(c, 2);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("tensor parallelism") != std::string::npos);
        CHECK_MESSAGE(r.error().message.find(needle) != std::string::npos, "'", needle, "' not in: ",
                      r.error().message);
    };
    {
        NemochonkConfig c = base;
        c.n_head = 3;
        check_bad(c, "attention.head_count");
    }
    {
        NemochonkConfig c = base;
        c.ssm_n_k_head = 3;
        c.ssm_n_v_head = 3;
        c.ssm_inner = 30;
        check_bad(c, "ssm.group_count");
    }
    {
        NemochonkConfig c = base;
        c.dense_ffn = 27;
        check_bad(c, "feed_forward_length");
    }
    {
        NemochonkConfig c = base;
        c.expert_ffn = 27;
        check_bad(c, "expert_feed_forward_length");
    }
    {
        NemochonkConfig c = base;
        c.n_vocab = 1;
        check_bad(c, "vocabulary");
    }
}
