#pragma once

// A tiny deterministic forward-valid Hy4.1-flash GGUF builder for unit, GPU, and engine tests:
// 4 trunk layers:
//   L0: SWA MLA + dense SwiGLU FFN (n_layer_dense_lead = 1)
//   L1: Sparse MLA + pooled indexer + Engram module 0 + LatentMoE
//   L2: SWA MLA + LatentMoE
//   L3: Sparse MLA + pooled indexer + LatentMoE
// Uses the real MLA geometry (key_length_mla = 256, value_length_mla = 256, kv_lora_rank = 512, n_rot = 64 ->
// KV K=576, V=512, qk_nope=192, indexer_head_size = 128) so Phase 4.3 GPU/engine tests can reuse it directly.
// Includes per_layer_token_embd.weight for Engram disk I/O testing.
#include "../support/gguf_writer.h"
#include "gguf/gguf.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace am::test {

struct TinyDflyOptions {
    bool enabled = false;
    int64_t n_layer = 2; // tiny_hy_v4_flash has 2 non-SWA sparse layers (L1, L3)
    int64_t block_size = 8;
    int64_t mask_token_id = 31;
    int64_t n_ff = 64;
    float rms_eps = 1e-5f;
    std::vector<int32_t> target_kv_layers = {1, 3};
    std::vector<int32_t> target_index_layers = {1, 3};
    int64_t target_index_top_k = 8;
    bool sample_from_anchor = true;
    bool fuse012 = true;
    bool attn_post_proj_norm = true;
    bool attn_sinks = true;
    bool lc_enabled = true;
    int64_t lc_rank = 16;
    int64_t lc_intermediate = 32;
    int64_t lc_num_slots = 8;
    bool lc_slot_scale = true;
    bool conf_enabled = true;
    bool conf_with_lc = true;
    bool conf_bias = true;
    std::string filename = "tiny_hy_v4_flash_dfly.gguf";
};

struct TinyHyV4FlashOptions {
    bool with_mtp = false; // writes blk.4.* NextN tensors and sets block_count=5, nextn_predict_layers=1
    bool with_engram = true;
    bool with_exp_probs_bias = true;
    bool all_f32 = false;
    float swiglu_clamp_exp = 7.0f;
    int64_t indexer_kpool = 4;
    int64_t indexer_top_k = 8;
    bool indexer_select_tail = true;
    int64_t sliding_window = 16;
    int64_t expert_ffn = 32;
    TinyDflyOptions dfly = {};
    std::string filename = "tiny_hy_v4_flash.gguf";
};

namespace detail {

constexpr int64_t kTinyHyV4E = 64;
constexpr int64_t kTinyHyV4Vocab = 32;
constexpr int64_t kTinyHyV4QLoraRank = 32;
constexpr int64_t kTinyHyV4KvLoraRank = 512;
constexpr int64_t kTinyHyV4HeadDimK = 256;
constexpr int64_t kTinyHyV4HeadDimV = 256;
constexpr int64_t kTinyHyV4NRot = 64;
constexpr int64_t kTinyHyV4NNope = kTinyHyV4HeadDimK - kTinyHyV4NRot; // 192
constexpr int64_t kTinyHyV4NHeadSparse = 2;

inline void append_tiny_dfly(GgufWriter& w, const TinyDflyOptions& d) {
    const auto dk = [](std::string_view s) { return std::string("hy_v4_flash.dfly.") + std::string(s); };
    w.u32(dk("block_count"), uint32_t(d.n_layer));
    w.u32(dk("block_size"), uint32_t(d.block_size));
    w.u32(dk("mask_token_id"), uint32_t(d.mask_token_id));
    w.u32(dk("feed_forward_length"), uint32_t(d.n_ff));
    w.scalar<float>(dk("rms_norm_eps"), GgufType::F32, d.rms_eps);
    w.array<int32_t>(dk("target_kv_layers"), GgufType::I32, d.target_kv_layers);
    w.array<int32_t>(dk("target_index_layers"), GgufType::I32, d.target_index_layers);
    w.u32(dk("target_index_top_k"), uint32_t(d.target_index_top_k));
    w.scalar<uint8_t>(dk("sample_from_anchor"), GgufType::Bool, d.sample_from_anchor ? 1 : 0);
    w.str(dk("mtp_fusion"), d.fuse012 ? "fuse012" : "slot0");

    if (d.lc_enabled) {
        w.scalar<uint8_t>(dk("logit_correction.enabled"), GgufType::Bool, 1);
        w.u32(dk("logit_correction.rank"), uint32_t(d.lc_rank));
        w.u32(dk("logit_correction.intermediate_size"), uint32_t(d.lc_intermediate));
        w.u32(dk("logit_correction.num_slots"), uint32_t(d.lc_num_slots));
    }
    if (d.conf_enabled) {
        w.scalar<uint8_t>(dk("confidence_head.enabled"), GgufType::Bool, 1);
        w.scalar<uint8_t>(dk("confidence_head.with_lc"), GgufType::Bool, d.conf_with_lc ? 1 : 0);
    }

    using Q = QuantType;
    constexpr int64_t E = kTinyHyV4E;
    constexpr int64_t V = kTinyHyV4Vocab;
    constexpr int64_t q_lora = kTinyHyV4QLoraRank;
    constexpr int64_t kv_lora = kTinyHyV4KvLoraRank;
    constexpr int64_t head_k = kTinyHyV4HeadDimK;
    constexpr int64_t head_v = kTinyHyV4HeadDimV;
    constexpr int64_t n_rot = kTinyHyV4NRot;
    constexpr int64_t n_nope = kTinyHyV4NNope;
    constexpr int64_t n_head = kTinyHyV4NHeadSparse;

    for (int64_t il = 0; il < d.n_layer; ++il) {
        const auto n = [&](std::string_view part) { return "dfly.blk." + std::to_string(il) + "." + std::string(part); };
        w.tensor(n("attn_norm.weight"), Q::F32, {E});
        w.tensor(n("attn_q_a.weight"), Q::F32, {E, q_lora});
        w.tensor(n("attn_q_a_norm.weight"), Q::F32, {q_lora});
        w.tensor(n("attn_q_b.weight"), Q::F32, {q_lora, n_head * head_k});
        w.tensor(n("attn_kv_a_mqa.weight"), Q::F32, {E, kv_lora + n_rot});
        w.tensor(n("attn_kv_a_norm.weight"), Q::F32, {kv_lora});
        w.tensor(n("attn_k_b.weight"), Q::F32, {n_nope, kv_lora, n_head});
        w.tensor(n("attn_v_b.weight"), Q::F32, {kv_lora, head_v, n_head});
        w.tensor(n("attn_gate.weight"), Q::F32, {E, n_head * head_v});
        w.tensor(n("attn_output.weight"), Q::F32, {n_head * head_v, E});
        if (d.attn_post_proj_norm)
            w.tensor(n("attn_post_proj_norm.weight"), Q::F32, {E});
        if (d.attn_sinks)
            w.tensor(n("attn_sinks.weight"), Q::F32, {n_head});
        w.tensor(n("ffn_norm.weight"), Q::F32, {E});
        w.tensor(n("ffn_gate.weight"), Q::F32, {E, d.n_ff});
        w.tensor(n("ffn_up.weight"), Q::F32, {E, d.n_ff});
        w.tensor(n("ffn_down.weight"), Q::F32, {d.n_ff, E});
    }

    w.tensor("dfly.output_norm.weight", Q::F32, {E});
    w.tensor("dfly.mtp_fusion.enorm.weight", Q::F32, {E});
    w.tensor("dfly.mtp_fusion.hnorm.weight", Q::F32, {E});
    w.tensor("dfly.mtp_fusion.eh_proj.weight", Q::F32, {2 * E, E});
    w.tensor("dfly.mtp_fusion.gate", Q::F32, {E});
    if (d.fuse012) {
        w.tensor("dfly.mtp_fusion.gate1", Q::F32, {E});
        w.tensor("dfly.mtp_fusion.gate2", Q::F32, {E});
    }
    if (d.lc_enabled) {
        w.tensor("dfly.lc.hidden_norm.weight", Q::F32, {E});
        w.tensor("dfly.lc.embed_norm.weight", Q::F32, {E});
        w.tensor("dfly.lc.gate_proj.weight", Q::F32, {2 * E, d.lc_intermediate});
        w.tensor("dfly.lc.up_proj.weight", Q::F32, {2 * E, d.lc_intermediate});
        w.tensor("dfly.lc.down_proj.weight", Q::F32, {d.lc_intermediate, d.lc_rank});
        w.tensor("dfly.lc.out_proj.weight", Q::F32, {d.lc_rank, V});
        if (d.lc_slot_scale)
            w.tensor("dfly.lc.slot_scale", Q::F32, {d.lc_num_slots});
    }
    if (d.conf_enabled) {
        const int64_t conf_dim = E + (d.conf_with_lc ? d.lc_rank : 0);
        w.tensor("dfly.conf.proj.weight", Q::F32, {conf_dim});
        if (d.conf_bias)
            w.tensor("dfly.conf.proj.bias", Q::F32, {1});
    }
}

inline std::string write_and_fill_gguf(const TempDir& dir, const std::string& filename, const GgufWriter& w) {
    using Q = QuantType;
    const std::string path = dir.file(filename);
    std::vector<std::byte> buf = w.bytes();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    }
    const std::vector<std::string> paths{path};
    auto opened = GgufModel::open(paths);
    if (!opened.ok())
        return path;
    const GgufModel m = std::move(opened).value();
    for (const TensorInfo& ti : m.tensors()) {
        std::byte* dst = buf.data() + ti.file_offset;
        if (ti.type == Q::F32) {
            auto* p = reinterpret_cast<float*>(dst);
            const size_t n = ti.bytes / sizeof(float);
            const bool is_norm = ti.name.find("norm") != std::string::npos && ti.name.ends_with(".weight");
            const bool is_gamma = ti.name.ends_with("pre_gamma.weight");
            const bool is_hc_scale = ti.name.ends_with("_scale.weight");
            const bool is_slot_scale = ti.name == "dfly.lc.slot_scale";
            for (size_t i = 0; i < n; ++i) {
                const float v = 0.01f * float(int((i * 13 + ti.file_offset) % 17) - 8);
                if (is_norm || is_gamma)
                    p[i] = 1.0f + v;
                else if (is_hc_scale || is_slot_scale)
                    p[i] = 0.1f;
                else
                    p[i] = v;
            }
        } else if (ti.type == Q::F16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < ti.bytes / sizeof(uint16_t); ++i)
                p[i] = (i % 2 == 0) ? uint16_t(0x211f) : uint16_t(0xa11f);
        } else if (ti.type == Q::Q8_0) {
            for (size_t b = 0; b < ti.bytes / 34; ++b) {
                std::byte* blk = dst + b * 34;
                const uint16_t scale = 0x1c00;
                std::memcpy(blk, &scale, 2);
                for (size_t j = 0; j < 32; ++j)
                    blk[2 + j] = std::byte(int8_t(int((b * 7 + j * 5 + ti.file_offset) % 11) - 5));
            }
        } else if (ti.type == Q::MXFP4) {
            for (size_t b = 0; b < ti.bytes / 17; ++b)
                dst[b * 17] = std::byte{0x7c};
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return path;
}

} // namespace detail

inline std::string write_tiny_hy_v4_flash_dfly_companion(const TempDir& dir, const TinyDflyOptions& opts = {}) {
    GgufWriter w;
    w.str("general.architecture", "hy_v4_flash");
    detail::append_tiny_dfly(w, opts);
    return detail::write_and_fill_gguf(dir, opts.filename, w);
}

inline std::string write_tiny_hy_v4_flash(const TempDir& dir, const TinyHyV4FlashOptions& opts = {}) {
    constexpr int64_t n_trunk = 4;
    constexpr int64_t E = 64;
    constexpr int64_t hc = 2;
    constexpr int64_t n_vocab = 32;
    constexpr int64_t n_ctx_train = 4096;

    // MLA geometry matching llama.cpp/src/models/hy-v4-flash.cpp and kernels_arch/mla.h
    constexpr int64_t q_lora_rank = 32;
    constexpr int64_t kv_lora_rank = 512;
    constexpr int64_t head_dim_k = 256;
    constexpr int64_t head_dim_v = 256;
    constexpr int64_t n_rot = 64;
    constexpr int64_t n_nope = head_dim_k - n_rot; // 192
    constexpr int64_t n_head_sparse = 2;
    constexpr int64_t n_head_swa = 4;

    // Indexer geometry
    constexpr int64_t idx_n_head = 2;
    constexpr int64_t idx_head_size = 128;

    // FFN / LatentMoE geometry
    constexpr int64_t dense_ffn = 64;
    constexpr int64_t n_expert = 4;
    constexpr int64_t n_expert_used = 2;
    constexpr int64_t n_expert_shared = 1;
    constexpr int64_t n_expert_latent = 32;
    const int64_t expert_ffn = opts.expert_ffn;

    // Engram geometry (1 module on L1, bigram + trigram, 2 heads per ngram -> 4 cols)
    constexpr int64_t ple_ngram = 3;
    constexpr int64_t ple_heads_per_ngram = 2;
    constexpr int64_t ple_head_dim = 32;
    constexpr int64_t ple_n_cols = (ple_ngram - 1) * ple_heads_per_ngram; // 4
    constexpr int64_t engram_total_rows = 64;
    constexpr uint32_t engram_pad_id = 0;

    using Q = QuantType;
    GgufWriter w;
    const auto key = [](std::string_view s) { return std::string("hy_v4_flash.") + std::string(s); };
    const int64_t n_meta_blocks = n_trunk + (opts.with_mtp ? 1 : 0);

    w.str("general.architecture", "hy_v4_flash");
    w.u32(key("block_count"), uint32_t(n_meta_blocks));
    if (opts.with_mtp)
        w.u32(key("nextn_predict_layers"), 1);
    w.u32(key("context_length"), uint32_t(n_ctx_train));
    w.u32(key("embedding_length"), uint32_t(E));
    w.u32(key("leading_dense_block_count"), 1);
    w.scalar<float>(key("attention.layer_norm_rms_epsilon"), GgufType::F32, 1e-5f);

    w.u32(key("attention.q_lora_rank"), uint32_t(q_lora_rank));
    w.u32(key("attention.kv_lora_rank"), uint32_t(kv_lora_rank));
    w.u32(key("attention.key_length_mla"), uint32_t(head_dim_k));
    w.u32(key("attention.value_length_mla"), uint32_t(head_dim_v));
    w.u32(key("rope.dimension_count"), uint32_t(n_rot));
    w.scalar<float>(key("rope.freq_base"), GgufType::F32, 10000.0f);
    w.scalar<float>(key("rope.freq_base_swa"), GgufType::F32, 10000.0f);
    w.array<int32_t>(key("rope.dimension_sections"), GgufType::I32, {12, 10, 10, 0});

    w.u32(key("hyper_connection.count"), uint32_t(hc));
    w.scalar<float>(key("hyper_connection.epsilon"), GgufType::F32, 1e-6f);
    w.scalar<float>(key("hyper_connection.magnitude"), GgufType::F32, 1.0f);

    w.u32(key("expert_count"), uint32_t(n_expert));
    w.u32(key("expert_used_count"), uint32_t(n_expert_used));
    w.u32(key("expert_shared_count"), uint32_t(n_expert_shared));
    w.u32(key("expert_latent_length"), uint32_t(n_expert_latent));
    w.scalar<float>(key("expert_weights_scale"), GgufType::F32, 2.5f);
    w.scalar<uint8_t>(key("expert_weights_norm"), GgufType::Bool, 1);
    w.u32(key("expert_gating_func"), 2);
    w.scalar<float>(key("swiglu_clamp_exp"), GgufType::F32, opts.swiglu_clamp_exp);

    w.u32(key("attention.sliding_window"), uint32_t(opts.sliding_window));
    std::vector<uint8_t> swa_pattern = {1, 0, 1, 0};
    if (opts.with_mtp)
        swa_pattern.push_back(0);
    w.array<uint8_t>(key("attention.sliding_window_pattern"), GgufType::Bool, swa_pattern);

    std::vector<int32_t> n_head_arr = {int32_t(n_head_swa), int32_t(n_head_sparse), int32_t(n_head_swa),
                                       int32_t(n_head_sparse)};
    std::vector<int32_t> n_kv_arr = {1, 1, 1, 1};
    std::vector<int32_t> n_ff_arr = {int32_t(dense_ffn), 0, 0, 0};
    std::vector<int32_t> n_ff_exp_arr = {0, int32_t(expert_ffn), int32_t(expert_ffn), int32_t(expert_ffn)};
    if (opts.with_mtp) {
        n_head_arr.push_back(int32_t(n_head_sparse));
        n_kv_arr.push_back(1);
        n_ff_arr.push_back(0);
        n_ff_exp_arr.push_back(int32_t(expert_ffn));
    }
    w.array<int32_t>(key("attention.head_count"), GgufType::I32, n_head_arr);
    w.array<int32_t>(key("attention.head_count_kv"), GgufType::I32, n_kv_arr);
    w.array<int32_t>(key("feed_forward_length"), GgufType::I32, n_ff_arr);
    w.array<int32_t>(key("expert_feed_forward_length"), GgufType::I32, n_ff_exp_arr);

    w.u32(key("attention.indexer.top_k"), uint32_t(opts.indexer_top_k));
    w.u32(key("attention.indexer.head_count"), uint32_t(idx_n_head));
    w.u32(key("attention.indexer.key_length"), uint32_t(idx_head_size));
    w.u32(key("attention.indexer.kpool"), uint32_t(opts.indexer_kpool));
    w.scalar<uint8_t>(key("attention.indexer.kpool_select_tail"), GgufType::Bool, opts.indexer_select_tail ? 1 : 0);
    w.array<uint8_t>(key("attention.indexer.types"), GgufType::Bool, {0, 1, 0, 1});

    if (opts.with_engram) {
        w.array<uint32_t>(key("ple.layers"), GgufType::U32, {1});
        w.u32(key("ple.ngram_size"), uint32_t(ple_ngram));
        w.u32(key("ple.heads_per_ngram"), uint32_t(ple_heads_per_ngram));
        w.u32(key("embedding_length_per_layer_input"), uint32_t(ple_head_dim));
        w.array<uint64_t>(key("ple.layer_multipliers"), GgufType::U64,
                          {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL});
        w.array<uint64_t>(key("ple.head_offsets"), GgufType::U64, {0, 13, 30, 47});
        w.array<uint64_t>(key("ple.head_vocab_sizes"), GgufType::U64, {13, 17, 17, 17});
        w.u32(key("engram.pad_token_id"), engram_pad_id);
        std::vector<int64_t> token_map(static_cast<size_t>(n_vocab));
        for (int64_t i = 0; i < n_vocab; ++i)
            token_map[size_t(i)] = (i == 30) ? -1 : i; // token 30 simulates a dead/image token
        w.array<int64_t>(key("engram.token_map"), GgufType::I64, token_map);
    }

    std::vector<std::string> tokens(static_cast<size_t>(n_vocab));
    for (int64_t i = 0; i < n_vocab; ++i)
        tokens[size_t(i)] = "t" + std::to_string(i);
    w.str_array("tokenizer.ggml.tokens", tokens);

    const auto add = [&](const std::string& name, QuantType type, std::vector<int64_t> ne) {
        const bool keep_type = name == "token_embd.weight" || name == "per_layer_token_embd.weight";
        w.tensor(name, opts.all_f32 && !keep_type ? Q::F32 : type, std::move(ne));
    };

    add("token_embd.weight", Q::Q8_0, {E, n_vocab});
    add("output_norm.weight", Q::F32, {E});
    add("output.weight", Q::Q8_0, {E, n_vocab});
    add("output_hc_fn.weight", Q::F32, {hc * E, hc});
    add("output_hc_base.weight", Q::F32, {hc});
    add("output_hc_scale.weight", Q::F32, {1});

    if (opts.with_engram)
        add("per_layer_token_embd.weight", Q::Q8_0, {ple_head_dim, engram_total_rows});

    for (int il = 0; il < n_meta_blocks; ++il) {
        const bool is_nextn = il >= n_trunk;
        const bool is_swa = !is_nextn && swa_pattern[size_t(il)] != 0;
        const bool has_idx = is_nextn || (!is_swa);
        const int64_t n_head_l = is_swa ? n_head_swa : n_head_sparse;
        const auto n = [&](std::string_view part) { return "blk." + std::to_string(il) + "." + std::string(part); };

        add(n("attn_norm.weight"), Q::F32, {E});
        add(n("attn_sinks.weight"), Q::F32, {n_head_l});
        add(n("attn_q_a.weight"), Q::F32, {E, q_lora_rank});
        add(n("attn_q_a_norm.weight"), Q::F32, {q_lora_rank});
        add(n("attn_q_b.weight"), Q::F32, {q_lora_rank, n_head_l * head_dim_k});
        add(n("attn_kv_a_mqa.weight"), Q::F32, {E, kv_lora_rank + n_rot});
        add(n("attn_kv_a_norm.weight"), Q::F32, {kv_lora_rank});
        add(n("attn_k_b.weight"), Q::F32, {n_nope, kv_lora_rank, n_head_l});
        add(n("attn_v_b.weight"), Q::F32, {kv_lora_rank, head_dim_v, n_head_l});
        add(n("attn_output.weight"), Q::F32, {n_head_l * head_dim_v, E});
        add(n("attn_gate.weight"), Q::F32, {E, n_head_l * head_dim_v});
        add(n("post_attention_norm.weight"), Q::F32, {E});

        if (!is_nextn) {
            add(n("hc_attn_fn.weight"), Q::F32, {hc * E, 2 * hc});
            add(n("hc_attn_base.weight"), Q::F32, {2 * hc});
            add(n("hc_attn_scale.weight"), Q::F32, {2});
            add(n("hc_ffn_fn.weight"), Q::F32, {hc * E, 2 * hc});
            add(n("hc_ffn_base.weight"), Q::F32, {2 * hc});
            add(n("hc_ffn_scale.weight"), Q::F32, {2});
        } else {
            add(n("nextn.enorm.weight"), Q::F32, {E});
            add(n("nextn.hnorm.weight"), Q::F32, {E});
            add(n("nextn.eh_proj.weight"), Q::F32, {2 * E, E});
            add(n("nextn.shared_head_norm.weight"), Q::F32, {E});
        }

        add(n("ffn_norm.weight"), Q::F32, {E});
        add(n("post_ffw_norm.weight"), Q::F32, {E});

        if (has_idx) {
            add(n("indexer.attn_k.weight"), Q::F32, {E, idx_head_size});
            add(n("indexer.k_norm.weight"), Q::F32, {idx_head_size});
            add(n("indexer_compressor_value.weight"), Q::F32, {idx_head_size, idx_head_size});
            add(n("indexer_compressor_gate.weight"), Q::F32, {idx_head_size, idx_head_size});
            add(n("indexer_compressor_ape.weight"), Q::F32, {idx_head_size, opts.indexer_kpool});
            add(n("indexer_compressor_norm.weight"), Q::F32, {idx_head_size});
            add(n("indexer.attn_q_b.weight"), Q::F32, {q_lora_rank, idx_head_size * idx_n_head});
            add(n("indexer.proj.weight"), Q::F32, {E, idx_n_head});
        }

        if (!is_nextn && opts.with_engram && il == 1) {
            add(n("engram_kv.weight"), Q::F32, {ple_n_cols * ple_head_dim, E * (hc + 1)});
            add(n("engram_kv_b.weight"), Q::F32, {E, hc + 1});
            add(n("engram_gate.weight"), Q::F32, {E, hc});
            add(n("engram_lookup_norm.weight"), Q::F32, {ple_head_dim, ple_n_cols});
            add(n("engram_pre_gamma.weight"), Q::F32, {E});
            add(n("engram_hc_scale.weight"), Q::F32, {E, hc});
        }

        if (!is_nextn && il == 0) {
            add(n("ffn_gate.weight"), Q::F32, {E, dense_ffn});
            add(n("ffn_down.weight"), Q::F32, {dense_ffn, E});
            add(n("ffn_up.weight"), Q::F32, {E, dense_ffn});
        } else {
            add(n("ffn_gate_inp.weight"), Q::F32, {E, n_expert});
            if (opts.with_exp_probs_bias)
                add(n("exp_probs_b.bias"), Q::F32, {n_expert});
            add(n("ffn_routed_down.weight"), Q::F32, {E, n_expert_latent});
            add(n("ffn_routed_up.weight"), Q::F32, {n_expert_latent, E});
            add(n("ffn_gate_exps.weight"), Q::MXFP4, {n_expert_latent, expert_ffn, n_expert});
            add(n("ffn_up_exps.weight"), Q::MXFP4, {n_expert_latent, expert_ffn, n_expert});
            add(n("ffn_down_exps.weight"), Q::MXFP4, {expert_ffn, n_expert_latent, n_expert});
            add(n("ffn_gate_shexp.weight"), Q::F32, {E, expert_ffn * n_expert_shared});
            add(n("ffn_down_shexp.weight"), Q::F32, {expert_ffn * n_expert_shared, E});
            add(n("ffn_up_shexp.weight"), Q::F32, {E, expert_ffn * n_expert_shared});
        }
    }

    if (opts.dfly.enabled)
        detail::append_tiny_dfly(w, opts.dfly);

    return detail::write_and_fill_gguf(dir, opts.filename, w);
}

} // namespace am::test
