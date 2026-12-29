#include "model/hy_v4_flash/engram_hash.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"
#include "model/hy_v4_flash/hy_v4_flash_weights.h"
#include "tiny_hy_v4_flash.h"

#include <array>
#include <cstdint>
#include <doctest.h>
#include <set>
#include <string>
#include <vector>

using namespace am;
using am::test::GgufWriter;
using am::test::TempDir;
using am::test::TinyHyV4FlashOptions;

namespace {

GgufModel open_single(const std::string& path) {
    const std::vector<std::string> paths{path};
    auto r = GgufModel::open(paths);
    if (!r.ok())
        FAIL(r.error().message);
    return std::move(r).value();
}

} // namespace

TEST_CASE("hy_v4_flash config parses tiny GGUF and builds 2-table KvLayout + ModelSpec") {
    TempDir dir;
    const std::string path = test::write_tiny_hy_v4_flash(dir);
    GgufModel m = open_single(path);

    auto r = HyV4FlashConfig::from_gguf(m);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    const HyV4FlashConfig& c = r.value();

    CHECK(c.n_layer == 4);
    CHECK(c.n_layer_all == 4);
    CHECK(c.n_layer_dense_lead == 1);
    CHECK(c.n_embd == 64);
    CHECK(c.n_vocab == 32);
    CHECK(c.n_ctx_train == 4096);
    CHECK(c.rms_eps == doctest::Approx(1e-5f));
    CHECK(c.q_lora_rank == 32);
    CHECK(c.kv_lora_rank == 512);
    CHECK(c.head_dim_k == 256);
    CHECK(c.head_dim_v == 256);
    CHECK(c.n_rot == 64);
    CHECK(c.head_dim_qk_nope() == 192);
    CHECK(c.kv_head_dim_k() == 576);
    CHECK(c.kv_head_dim_v() == 512);
    CHECK(c.window == 16);
    CHECK(c.hc_count == 2);
    CHECK(c.n_expert == 4);
    CHECK(c.n_expert_used == 2);
    CHECK(c.n_expert_shared == 1);
    CHECK(c.n_expert_latent == 32);
    CHECK(c.indexer_top_k == 8);
    CHECK(c.indexer_kpool == 4);
    CHECK(c.indexer_kpool_select_tail);
    CHECK(c.n_engram_modules() == 1);
    CHECK(c.engram_n_heads() == 4);
    CHECK(c.engram_total_rows() == 64);

    CHECK(c.n_sparse_layers() == 2);
    CHECK(c.n_swa_layers() == 2);

    // L0: SWA, dense
    CHECK(c.layers[0].is_swa);
    CHECK_FALSE(c.layers[0].has_indexer);
    CHECK(c.layers[0].n_head == 4);
    CHECK(c.layers[0].engram_index == -1);
    CHECK(c.layers[0].kv_table == 1);
    CHECK(c.layers[0].kv_layer == 0);

    // L1: Sparse, indexer, Engram 0, LatentMoE
    CHECK_FALSE(c.layers[1].is_swa);
    CHECK(c.layers[1].has_indexer);
    CHECK(c.layers[1].n_head == 2);
    CHECK(c.layers[1].engram_index == 0);
    CHECK(c.layers[1].kv_table == 0);
    CHECK(c.layers[1].kv_layer == 0);
    CHECK(c.layers[1].swiglu_clamp_exp == doctest::Approx(7.0f));

    // L2: SWA
    CHECK(c.layers[2].is_swa);
    CHECK(c.layers[2].kv_table == 1);
    CHECK(c.layers[2].kv_layer == 1);

    // L3: Sparse
    CHECK_FALSE(c.layers[3].is_swa);
    CHECK(c.layers[3].has_indexer);
    CHECK(c.layers[3].kv_table == 0);
    CHECK(c.layers[3].kv_layer == 1);

    const KvLayout kv = c.kv_layout(64);
    REQUIRE(kv.size() == 2);

    // Table 0: Sparse MLA
    CHECK(kv[0].window == 0);
    CHECK(kv[0].page_tokens == 64);
    CHECK(kv[0].block_tokens == 4);
    REQUIRE(kv[0].groups.size() == 1);
    CHECK(kv[0].groups[0].n_layers == 2);
    CHECK(kv[0].groups[0].n_kv_heads == 1);
    CHECK(kv[0].groups[0].head_dim == 576);
    CHECK(kv[0].groups[0].v_head_dim == 512);
    CHECK(kv[0].groups[0].k_only_mla);
    CHECK(kv[0].groups[0].side_raw_dim == 256);
    CHECK(kv[0].groups[0].side_pool_dim == 128);

    // Table 1: SWA MLA
    CHECK(kv[1].window == 16);
    CHECK(kv[1].page_tokens == 64);
    REQUIRE(kv[1].groups.size() == 1);
    CHECK(kv[1].groups[0].n_layers == 2);
    CHECK(kv[1].groups[0].n_kv_heads == 1);
    CHECK(kv[1].groups[0].head_dim == 576);
    CHECK(kv[1].groups[0].v_head_dim == 512);
    CHECK(kv[1].groups[0].k_only_mla);
    CHECK(kv[1].groups[0].side_raw_dim == 0);
    CHECK(kv[1].groups[0].side_pool_dim == 0);

    const ModelSpec spec = c.model_spec(64, {});
    CHECK(spec.arch == "hy_v4_flash");
    CHECK(spec.kv.size() == 2);
    CHECK(spec.state.regions.empty());
    CHECK(spec.max_select_blocks == 2);
}

TEST_CASE("hy_v4_flash weights bind all roles and skip NextN/MTP blocks cleanly") {
    TempDir dir;
    TinyHyV4FlashOptions opts;
    opts.with_mtp = true;
    opts.filename = "tiny_hy_v4_flash_mtp.gguf";
    const std::string path = test::write_tiny_hy_v4_flash(dir, opts);
    GgufModel m = open_single(path);

    auto cfg_r = HyV4FlashConfig::from_gguf(m);
    REQUIRE_MESSAGE(cfg_r.ok(), cfg_r.error().message);
    const HyV4FlashConfig& c = cfg_r.value();
    CHECK(c.n_layer == 4);
    CHECK(c.n_layer_all == 5);

    HyV4FlashWeights w;
    auto dense = bind_hy_v4_flash_weights(m, c, w);
    REQUIRE_MESSAGE(dense.ok(), dense.error().message);

    CHECK(w.global.token_embd.tensor != nullptr);
    CHECK(w.global.output.tensor != nullptr);
    CHECK(w.global.hc_head_fn.tensor != nullptr);
    CHECK(w.global.hc_head_base.tensor != nullptr);
    CHECK(w.global.hc_head_scale.tensor != nullptr);
    REQUIRE(w.per_layer_tok_embd != nullptr);
    CHECK(w.per_layer_tok_embd->ne == std::array<int64_t, 4>{32, 64, 1, 1});

    // Ensure no duplicate DenseWeight pointers in upload list.
    std::set<const DenseWeight*> unique(dense.value().begin(), dense.value().end());
    CHECK(unique.size() == dense.value().size());

    // L0 dense, no indexer, no engram
    CHECK(w.layers[0].dense_ffn.gate.tensor != nullptr);
    CHECK(w.layers[0].dense_ffn.up.tensor != nullptr);
    CHECK(w.layers[0].dense_ffn.down.tensor != nullptr);
    CHECK(w.layers[0].moe.gate_inp.tensor == nullptr);
    CHECK(w.layers[0].indexer.attn_k.tensor == nullptr);
    CHECK(w.layers[0].engram.kv.tensor == nullptr);

    // L1 sparse + indexer + engram + LatentMoE
    CHECK(w.layers[1].indexer.attn_k.tensor != nullptr);
    CHECK(w.layers[1].indexer.kpool_ape.tensor != nullptr);
    CHECK(w.layers[1].engram.kv.tensor != nullptr);
    CHECK(w.layers[1].engram.hc_scale.tensor != nullptr);
    CHECK(w.layers[1].moe.gate_inp.tensor != nullptr);
    CHECK(w.layers[1].moe.exp_probs_b.tensor != nullptr);
    CHECK(w.layers[1].moe.routed_down.tensor != nullptr);
    CHECK(w.layers[1].moe.routed_up.tensor != nullptr);
    CHECK(w.layers[1].moe.gate_shexp.tensor != nullptr);

    // Routed experts carry glu_clamp = swiglu_clamp_exp
    REQUIRE(w.moe.size() == 3);
    for (int i = 0; i < 3; ++i) {
        CHECK(w.moe[size_t(i)].layer == i + 1);
        CHECK(w.moe[size_t(i)].n_expert == 4);
        CHECK(w.moe[size_t(i)].top_k == 2);
        CHECK(w.moe[size_t(i)].act == kernels::GluAct::Silu);
        CHECK(w.moe[size_t(i)].glu_clamp == doctest::Approx(7.0f));
        CHECK_FALSE(w.moe[size_t(i)].ungated);
        CHECK(w.moe[size_t(i)].gate != nullptr);
        CHECK(w.moe[size_t(i)].up != nullptr);
        CHECK(w.moe[size_t(i)].down != nullptr);
    }
}

TEST_CASE("engram_hash_tokens matches rolling XOR bigram/trigram reference including dead tokens") {
    TempDir dir;
    const std::string path = test::write_tiny_hy_v4_flash(dir);
    GgufModel m = open_single(path);
    const HyV4FlashConfig c = HyV4FlashConfig::from_gguf(m).value();

    const std::vector<int32_t> tokens = {5, 7, 30, 9}; // token 30 is mapped to -1 (dead)
    const std::vector<int64_t> positions = {0, 1, 2, 3};
    std::vector<int32_t> ids(tokens.size() * 4);
    std::vector<float> valid(tokens.size() * 4);

    auto st = engram_hash_tokens(c, 0, tokens, {}, positions, ids, valid);
    REQUIRE_MESSAGE(st.ok(), st.error().message);

    // Verify manually against llama.cpp formula.
    const auto& mult = c.engram_multipliers;
    const auto& primes = c.engram_head_vocab_sizes;
    const auto& offs = c.engram_head_offsets;
    const uint64_t pad = uint64_t(c.engram_token_map[c.engram_pad_id]);

    const auto expected_for = [&](uint64_t t0, uint64_t t1, uint64_t t2) {
        std::array<int32_t, 4> e{};
        uint64_t r1 = (t0 * mult[0]) ^ (t1 * mult[1]);
        e[0] = int32_t((r1 % primes[0]) + offs[0]);
        e[1] = int32_t((r1 % primes[1]) + offs[1]);
        uint64_t r2 = r1 ^ (t2 * mult[2]);
        e[2] = int32_t((r2 % primes[2]) + offs[2]);
        e[3] = int32_t((r2 % primes[3]) + offs[3]);
        return e;
    };

    // i=0: tok=5, pos=0 -> t0=5, t1=pad, t2=pad, valid=1
    {
        auto e = expected_for(5, pad, pad);
        for (int h = 0; h < 4; ++h) {
            CHECK(ids[size_t(h)] == e[size_t(h)]);
            CHECK(valid[size_t(h)] == 1.0f);
        }
    }
    // i=1: tok=7, pos=1 -> t0=7, t1=5, t2=pad, valid=1
    {
        auto e = expected_for(7, 5, pad);
        for (int h = 0; h < 4; ++h) {
            CHECK(ids[4 + size_t(h)] == e[size_t(h)]);
            CHECK(valid[4 + size_t(h)] == 1.0f);
        }
    }
    // i=2: tok=30 (dead), pos=2 -> t0=pad, t1=7, t2=5, valid=0
    {
        auto e = expected_for(pad, 7, 5);
        for (int h = 0; h < 4; ++h) {
            CHECK(ids[8 + size_t(h)] == e[size_t(h)]);
            CHECK(valid[8 + size_t(h)] == 0.0f);
        }
    }
    // i=3: tok=9, pos=3 -> t0=9, t1=pad (from dead tok 30), t2=7, valid=1
    {
        auto e = expected_for(9, pad, 7);
        for (int h = 0; h < 4; ++h) {
            CHECK(ids[12 + size_t(h)] == e[size_t(h)]);
            CHECK(valid[12 + size_t(h)] == 1.0f);
        }
    }

    // is_embd marks an otherwise valid token dead with valid=0 and pad in hash.
    const std::vector<uint8_t> is_embd = {0, 1, 0, 0};
    REQUIRE(engram_hash_tokens(c, 0, tokens, {}, positions, ids, valid, is_embd).ok());
    {
        auto e = expected_for(pad, 5, pad);
        for (int h = 0; h < 4; ++h) {
            CHECK(ids[4 + size_t(h)] == e[size_t(h)]);
            CHECK(valid[4 + size_t(h)] == 0.0f);
        }
    }

    // Explicit predecessors shift history cleanly.
    const std::vector<int32_t> single_tok = {9};
    const std::vector<int32_t> preds = {11, 12}; // oldest-first: t-2=11, t-1=12
    const std::vector<int64_t> single_pos = {5};
    std::vector<int32_t> s_ids(4);
    std::vector<float> s_valid(4);
    REQUIRE(engram_hash_tokens(c, 0, single_tok, preds, single_pos, s_ids, s_valid).ok());
    {
        auto e = expected_for(9, 12, 11);
        for (int h = 0; h < 4; ++h) {
            CHECK(s_ids[size_t(h)] == e[size_t(h)]);
            CHECK(s_valid[size_t(h)] == 1.0f);
        }
    }
}

TEST_CASE("hy_v4_flash config rejects invalid metadata") {
    TempDir dir;
    GgufWriter w;
    w.str("general.architecture", "gemma4");
    const std::string bad_arch = dir.file("bad_arch.gguf");
    w.write(bad_arch);
    GgufModel m = open_single(bad_arch);
    auto r = HyV4FlashConfig::from_gguf(m);
    CHECK_FALSE(r.ok());
    CHECK(r.error().message.find("hy_v4_flash") != std::string::npos);
}

TEST_CASE("hy_v4_flash binds optional per_layer_token_embd.scale for Engram tables") {
    TempDir dir;
    const std::string base_path = test::write_tiny_hy_v4_flash(dir);
    GgufModel base = open_single(base_path);
    HyV4FlashConfig c = HyV4FlashConfig::from_gguf(base).value();
    HyV4FlashWeights w_plain;
    REQUIRE(bind_hy_v4_flash_weights(base, c, w_plain).ok());
    CHECK(w_plain.per_layer_tok_embd != nullptr);
    CHECK(w_plain.per_layer_tok_embd_scale == 1.0f);

    // A scaled F8_E4M3 Engram companion replaces per_layer_token_embd.weight and supplies its .scale.
    GgufWriter engram;
    engram.tensor("per_layer_token_embd.weight", QuantType::F8_E4M3, {int64_t(c.ple_head_dim), c.engram_total_rows()});
    engram.tensor("per_layer_token_embd.scale", QuantType::F32, {1});
    const std::string comp_path = dir.file("engram_fp8.gguf");
    engram.write(comp_path);

    const std::vector<std::string> paths{base_path, comp_path};
    auto combined = GgufModel::open(paths);
    REQUIRE_MESSAGE(combined.ok(), combined.error().message);
    const TensorInfo* sc = combined.value().tensor("per_layer_token_embd.scale");
    REQUIRE(sc != nullptr);
    float want_scale = 0.0f;
    REQUIRE(read_tensor_range(*sc, 0, &want_scale, sizeof(want_scale)).ok());
    HyV4FlashWeights w_scaled;
    auto b = bind_hy_v4_flash_weights(combined.value(), c, w_scaled);
    REQUIRE_MESSAGE(b.ok(), b.error().message);
    CHECK(w_scaled.per_layer_tok_embd->type == QuantType::F8_E4M3);
    CHECK(w_scaled.per_layer_tok_embd_scale == want_scale);
}
