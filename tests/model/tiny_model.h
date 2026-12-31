#pragma once

// A tiny synthetic qwen4exp GGUF for the model tests: 4 trunk layers (GDN, GDN, GDN, QSA), PLE on layer 1,
// 8 experts of width 32, an optional MTP block. Tests adjust the fields before write().
// write_forward_tiny_gguf() writes one that the forward pass runs on (the model and engine tests).
#include "../gpu/gpu_test.h"
#include "../support/gguf_writer.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace am::test {

struct TinyModel {
    static constexpr int n_embd = 64, hc = 2, hc_dim = hc * n_embd, hc_rank = 32;
    static constexpr int n_head = 4, n_head_kv = 2, head_dim = 32, index_heads = 2, index_dim = 16, ratio = 4;
    static constexpr int ssm_conv = 4, ssm_state = 16, ssm_k_heads = 2, ssm_v_heads = 4;
    static constexpr int key_dim = ssm_k_heads * ssm_state, value_dim = ssm_v_heads * ssm_state;
    static constexpr int conv_dim = 2 * key_dim + value_dim;
    static constexpr int n_expert = 8, expert_ffn = 32, shared_ffn = 32, n_vocab = 32;
    static constexpr int ple_ngram = 3, ple_heads_per_ngram = 2, ple_heads = 4, ple_dim = 32, ple_conv = 4;
    static constexpr int ple_rows = 48; // the heads address 40, the rest is padding

    std::string arch = "qwen4exp";
    std::vector<bool> gdn = {true, true, true, false}; // trunk layer kinds
    bool mtp = false;                                  // a QSA + MoE block after the trunk, with nextn.* tensors
    bool recurrent_key = true; // write attention.recurrent_layers; otherwise rely on full_attention_interval
    int ple_layer = 1;
    std::vector<int64_t> ple_offsets = {0, 10, 20, 30};
    std::set<std::string> drop;                                      // metadata keys or tensor names to leave out
    std::map<std::string, int64_t> ints;                             // u32 metadata by key: overrides and additions
    std::map<std::string, float> floats;                             // f32 metadata to add
    std::map<std::string, std::string> strs;                         // string metadata to add
    std::map<std::string, std::vector<int64_t>> shapes;              // tensor shape overrides
    std::map<std::string, QuantType> types;                          // tensor type overrides
    std::vector<std::pair<std::string, std::vector<int64_t>>> extra; // extra F32 tensors

    int n_block() const { return int(gdn.size()) + (mtp ? 1 : 0); }

    GgufWriter writer() const {
        GgufWriter w;
        std::set<std::string> written;
        auto u32 = [&](const std::string& k, int64_t v) {
            written.insert(k);
            if (drop.contains(k))
                return;
            auto it = ints.find(k);
            w.u32(k, uint32_t(it != ints.end() ? it->second : v));
        };
        auto q = [](const char* s) { return std::string("qwen4exp.") + s; };
        w.str("general.architecture", arch);
        u32(q("block_count"), n_block());
        if (mtp)
            u32(q("nextn_predict_layers"), 1);
        u32(q("context_length"), 4096);
        u32(q("embedding_length"), n_embd);
        u32(q("attention.head_count"), n_head);
        u32(q("attention.head_count_kv"), n_head_kv);
        w.array<int32_t>(q("rope.dimension_sections"), GgufType::I32, {3, 3, 2, 0});
        w.scalar<float>(q("rope.freq_base"), GgufType::F32, 1e7f);
        w.scalar<float>(q("attention.layer_norm_rms_epsilon"), GgufType::F32, 1e-6f);
        u32(q("expert_count"), n_expert);
        u32(q("expert_used_count"), 2);
        u32(q("attention.key_length"), head_dim);
        u32(q("attention.value_length"), head_dim);
        u32(q("expert_feed_forward_length"), expert_ffn);
        u32(q("expert_shared_feed_forward_length"), shared_ffn);
        u32(q("ssm.conv_kernel"), ssm_conv);
        u32(q("ssm.state_size"), ssm_state);
        u32(q("ssm.group_count"), ssm_k_heads);
        u32(q("ssm.time_step_rank"), ssm_v_heads);
        u32(q("ssm.inner_size"), value_dim);
        std::vector<uint8_t> recurrent;
        std::vector<int32_t> ratios;
        for (int il = 0; il < n_block(); ++il) {
            const bool is_gdn = il < int(gdn.size()) && gdn[size_t(il)];
            recurrent.push_back(is_gdn ? 1 : 0);
            ratios.push_back(is_gdn ? 0 : ratio);
        }
        if (recurrent_key)
            w.array<uint8_t>(q("attention.recurrent_layers"), GgufType::Bool, recurrent);
        u32(q("rope.dimension_count"), 16);
        u32(q("hyper_connection.count"), hc);
        u32(q("hyper_connection.low_rank"), hc_rank);
        u32(q("attention.indexer.head_count"), index_heads);
        u32(q("attention.indexer.key_length"), index_dim);
        u32(q("attention.indexer.top_k"), 64);
        w.array<int32_t>(q("attention.compress_ratios"), GgufType::I32, ratios);
        w.array<int32_t>(q("ple.layers"), GgufType::I32, {ple_layer});
        u32(q("ple.ngram_size"), ple_ngram);
        u32(q("ple.heads_per_ngram"), ple_heads_per_ngram);
        u32(q("ple.conv_kernel"), ple_conv);
        u32(q("ple.eos_token_id"), 5);
        u32(q("ple.image_token_id"), 6);
        u32(q("embedding_length_per_layer_input"), ple_dim);
        w.array<uint64_t>(q("ple.layer_multipliers"), GgufType::U64, {3, 5, 7});
        std::vector<uint64_t> offsets(ple_offsets.begin(), ple_offsets.end());
        w.array<uint64_t>(q("ple.head_offsets"), GgufType::U64, offsets);
        w.array<uint64_t>(q("ple.head_vocab_sizes"), GgufType::U64, {10, 10, 10, 10});
        std::vector<std::string> tokens;
        for (int i = 0; i < n_vocab; ++i)
            tokens.push_back("t" + std::to_string(i));
        w.str_array("tokenizer.ggml.tokens", tokens);
        for (const auto& [k, v] : ints)
            if (!written.contains(k))
                w.u32(k, uint32_t(v));
        for (const auto& [k, v] : floats)
            w.scalar<float>(k, GgufType::F32, v);
        for (const auto& [k, v] : strs)
            w.str(k, v);

        auto t = [&](const std::string& name, QuantType type, std::vector<int64_t> ne) {
            if (drop.contains(name))
                return;
            auto shape = shapes.find(name);
            auto ty = types.find(name);
            w.tensor(name, ty != types.end() ? ty->second : type,
                     shape != shapes.end() ? shape->second : std::move(ne));
        };
        using Q = QuantType;
        t("token_embd.weight", Q::Q8_0, {n_embd, n_vocab});
        t("output.weight", Q::Q8_0, {n_embd, n_vocab});
        t("output_hc_norm.weight", Q::F32, {hc_dim});
        t("output_hc_down.weight", Q::Q8_0, {hc_dim, hc_rank});
        t("output_hc_up.weight", Q::Q8_0, {hc_rank, hc_dim});
        t("per_layer_token_embd.weight", Q::Q8_0, {ple_dim, ple_rows});
        for (int il = 0; il < n_block(); ++il) {
            const auto n = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
            for (const char* mixer : {"attn", "ffn"}) {
                const std::string hcn = std::string("hc_") + mixer;
                t(n((hcn + "_norm.weight").c_str()), Q::F32, {hc_dim});
                t(n((hcn + "_down_inject.weight").c_str()), Q::Q8_0, {hc_dim, hc_rank + hc});
                t(n((hcn + "_up.weight").c_str()), Q::Q8_0, {hc_rank, hc_dim});
            }
            if (il < int(gdn.size()) && gdn[size_t(il)]) {
                t(n("attn_qkv_gate.weight"), Q::Q8_0, {n_embd, conv_dim + value_dim});
                t(n("ssm_beta_alpha.weight"), Q::Q8_0, {n_embd, 2 * ssm_v_heads});
                t(n("ssm_conv1d.weight"), Q::F32, {ssm_conv, conv_dim});
                t(n("ssm_dt.bias"), Q::F32, {ssm_v_heads});
                t(n("ssm_a"), Q::F32, {ssm_v_heads});
                t(n("ssm_norm.weight"), Q::F32, {ssm_state});
                t(n("ssm_out.weight"), Q::Q8_0, {value_dim, n_embd});
            } else {
                t(n("attn_q.weight"), Q::Q8_0, {n_embd, 2 * n_head * head_dim});
                t(n("attn_k.weight"), Q::Q8_0, {n_embd, n_head_kv * head_dim});
                t(n("attn_v.weight"), Q::Q8_0, {n_embd, n_head_kv * head_dim});
                t(n("attn_output.weight"), Q::Q8_0, {n_head * head_dim, n_embd});
                t(n("attn_q_norm.weight"), Q::F32, {head_dim});
                t(n("attn_k_norm.weight"), Q::F32, {head_dim});
                t(n("indexer.q_proj.weight"), Q::BF16, {n_embd, index_heads * index_dim});
                t(n("indexer.k_proj.weight"), Q::BF16, {n_embd, index_dim});
                t(n("indexer.q_norm.weight"), Q::F32, {index_dim});
                t(n("indexer.k_norm.weight"), Q::F32, {index_dim});
            }
            if (il == ple_layer) {
                t(n("ple_key.weight"), Q::BF16, {ple_heads * ple_dim, hc_dim});
                t(n("ple_value.weight"), Q::BF16, {ple_heads * ple_dim, n_embd});
                t(n("ple_norm_key.weight"), Q::F32, {hc_dim});
                t(n("ple_norm_query.weight"), Q::F32, {hc_dim});
                t(n("ple_norm_conv.weight"), Q::F32, {hc_dim});
                t(n("ple_conv1d.weight"), Q::F16, {ple_conv, hc_dim});
            }
            const bool is_dense = ints.contains("qwen4exp.expert_count") && ints.at("qwen4exp.expert_count") == 0;
            if (is_dense) {
                const int64_t df = ints.contains("qwen4exp.feed_forward_length") ? ints.at("qwen4exp.feed_forward_length") : 128;
                t(n("ffn_gate.weight"), Q::Q8_0, {n_embd, df});
                t(n("ffn_up.weight"), Q::Q8_0, {n_embd, df});
                t(n("ffn_down.weight"), Q::Q8_0, {df, n_embd});
            } else {
                t(n("ffn_gate_inp.weight"), Q::F32, {n_embd, n_expert});
                t(n("ffn_gate_inp_shexp.weight"), Q::F32, {n_embd});
                t(n("ffn_gate_shexp.weight"), Q::Q8_0, {n_embd, shared_ffn});
                t(n("ffn_up_shexp.weight"), Q::Q8_0, {n_embd, shared_ffn});
                t(n("ffn_down_shexp.weight"), Q::Q8_0, {shared_ffn, n_embd});
                t(n("ffn_gate_exps.weight"), Q::Q8_0, {n_embd, expert_ffn, n_expert});
                t(n("ffn_up_exps.weight"), Q::Q8_0, {n_embd, expert_ffn, n_expert});
                t(n("ffn_down_exps.weight"), Q::Q8_0, {expert_ffn, n_embd, n_expert});
            }
            if (il >= int(gdn.size())) {
                t(n("nextn.eh_proj.weight"), Q::Q8_0, {2 * n_embd, n_embd});
                t(n("nextn.enorm.weight"), Q::F32, {n_embd});
                t(n("nextn.hnorm.weight"), Q::F32, {hc_dim});
                t(n("nextn.hc_head_norm.weight"), Q::F32, {hc_dim});
                t(n("nextn.hc_head_down.weight"), Q::Q8_0, {hc_dim, hc_rank});
                t(n("nextn.hc_head_up.weight"), Q::Q8_0, {hc_rank, hc_dim});
            }
        }
        for (const auto& [name, ne] : extra)
            w.tensor(name, types.contains(name) ? types.at(name) : Q::F32, ne);
        return w;
    }

    std::string write(const TempDir& dir, const std::string& name = "tiny.gguf") const {
        const std::string path = dir.file(name);
        writer().write(path);
        return path;
    }
};

constexpr int kForwardTinyVocab = 32;

// How write_forward_tiny_gguf stores the matrices that a file may hold fused or as two halves. Fused and SplitScaled
// describe the same model: the halves have smaller blocks and make up for it with a different .scale each.
enum class TinyPairs { Default, Fused, SplitScaled };

// Writes a small but matmul-valid synthetic qwen4exp GGUF (n_in multiples of 256, finite weights) for forward tests.
// Pass `tp_scale = 2` to double sharded head/FFN dimensions so TP=2 local n_in stays a multiple of 256.
// Pass `with_mtp = true` to append the inline MTP block (blk.<n_layer> QSA + MoE) and its nextn.* head.
inline std::string write_forward_tiny_gguf(const TempDir& dir, int tp_scale = 1, bool with_mtp = false,
                                           int index_top_k = 64, int n_expert = 4,
                                           TinyPairs pairs = TinyPairs::Default) {
    constexpr int n_embd = 256, hc = 2, hc_dim = hc * n_embd, hc_rank = 256;
    const int n_head = 4 * tp_scale, n_head_kv = 2 * tp_scale;
    constexpr int head_dim = 64, index_heads = 2, index_dim = 64, ratio = 4;
    constexpr int ssm_conv = 4, ssm_state = 64;
    const int ssm_k_heads = 2 * tp_scale, ssm_v_heads = 4 * tp_scale;
    const int key_dim = ssm_k_heads * ssm_state, value_dim = ssm_v_heads * ssm_state;
    const int conv_dim = 2 * key_dim + value_dim;
    constexpr int n_vocab = kForwardTinyVocab;
    const int expert_ffn = 256 * tp_scale, shared_ffn = 256 * tp_scale;
    constexpr int ple_ngram = 3, ple_heads_per_ngram = 2, ple_heads = 4, ple_dim = 64, ple_conv = 4;
    constexpr int ple_rows = 48;
    const std::vector<bool> gdn = {true, true, true, false};

    GgufWriter w;
    auto q = [](const char* s) { return std::string("qwen4exp.") + s; };
    w.str("general.architecture", "qwen4exp");
    w.u32(q("block_count"), uint32_t(gdn.size()) + (with_mtp ? 1u : 0u));
    if (with_mtp)
        w.u32(q("nextn_predict_layers"), 1);
    w.u32(q("context_length"), 4096);
    w.u32(q("embedding_length"), n_embd);
    w.u32(q("attention.head_count"), n_head);
    w.u32(q("attention.head_count_kv"), n_head_kv);
    w.array<int32_t>(q("rope.dimension_sections"), am::GgufType::I32, {3, 3, 2, 0});
    w.scalar<float>(q("rope.freq_base"), am::GgufType::F32, 1e7f);
    w.scalar<float>(q("attention.layer_norm_rms_epsilon"), am::GgufType::F32, 1e-6f);
    w.u32(q("expert_count"), n_expert);
    w.u32(q("expert_used_count"), 2);
    w.u32(q("attention.key_length"), head_dim);
    w.u32(q("attention.value_length"), head_dim);
    w.u32(q("expert_feed_forward_length"), expert_ffn);
    w.u32(q("expert_shared_feed_forward_length"), shared_ffn);
    w.u32(q("ssm.conv_kernel"), ssm_conv);
    w.u32(q("ssm.state_size"), ssm_state);
    w.u32(q("ssm.group_count"), ssm_k_heads);
    w.u32(q("ssm.time_step_rank"), ssm_v_heads);
    w.u32(q("ssm.inner_size"), value_dim);
    std::vector<uint8_t> recurrent;
    std::vector<int32_t> ratios;
    for (bool is_gdn : gdn) {
        recurrent.push_back(is_gdn ? 1 : 0);
        ratios.push_back(is_gdn ? 0 : ratio);
    }
    if (with_mtp) {
        recurrent.push_back(0);
        ratios.push_back(ratio);
    }
    w.array<uint8_t>(q("attention.recurrent_layers"), am::GgufType::Bool, recurrent);
    w.u32(q("rope.dimension_count"), 16);
    w.u32(q("hyper_connection.count"), hc);
    w.u32(q("hyper_connection.low_rank"), hc_rank);
    w.u32(q("attention.indexer.head_count"), index_heads);
    w.u32(q("attention.indexer.key_length"), index_dim);
    w.u32(q("attention.indexer.top_k"), uint32_t(index_top_k));
    w.array<int32_t>(q("attention.compress_ratios"), am::GgufType::I32, ratios);
    w.array<int32_t>(q("ple.layers"), am::GgufType::I32, {1});
    w.u32(q("ple.ngram_size"), ple_ngram);
    w.u32(q("ple.heads_per_ngram"), ple_heads_per_ngram);
    w.u32(q("ple.conv_kernel"), ple_conv);
    w.u32(q("ple.eos_token_id"), 5);
    w.u32(q("ple.image_token_id"), 6);
    w.u32(q("embedding_length_per_layer_input"), ple_dim);
    w.array<uint64_t>(q("ple.layer_multipliers"), am::GgufType::U64, {3, 5, 7});
    w.array<uint64_t>(q("ple.head_offsets"), am::GgufType::U64, {0, 10, 20, 30});
    w.array<uint64_t>(q("ple.head_vocab_sizes"), am::GgufType::U64, {10, 10, 10, 10});
    std::vector<std::string> toks;
    for (int i = 0; i < n_vocab; ++i)
        toks.push_back("t" + std::to_string(i));
    w.str_array("tokenizer.ggml.tokens", toks);

    using Q = am::QuantType;
    struct Half {
        std::string fused;
        size_t first_block = 0; // of the fused matrix
        float scale = 1.0f;
        uint8_t block_scale = 0; // UE4M3; times `scale` it is the fused matrix's 0x20 (2^-3)
    };
    std::map<std::string, Half> halves;
    const auto pair = [&](const std::string& prefix, const char* fused, const char* first, const char* second,
                          int64_t n_in, int64_t n_out1, int64_t n_out2) {
        const std::string whole = prefix + fused + ".weight";
        if (pairs == TinyPairs::Default) {
            w.tensor(whole, Q::Q8_0, {n_in, n_out1 + n_out2});
            return;
        }
        if (pairs == TinyPairs::Fused) {
            w.tensor(whole, Q::NVFP4, {n_in, n_out1 + n_out2});
            return;
        }
        halves[prefix + first] = {whole, 0, 2.0f, 0x18};                         // 2^-4 * 2 = 2^-3
        halves[prefix + second] = {whole, size_t(n_out1 * n_in / 64), 4.0f, 0x10}; // 2^-5 * 4 = 2^-3
        w.tensor(prefix + first + ".weight", Q::NVFP4, {n_in, n_out1});
        w.tensor(prefix + first + ".scale", Q::F32, {1});
        w.tensor(prefix + second + ".weight", Q::NVFP4, {n_in, n_out2});
        w.tensor(prefix + second + ".scale", Q::F32, {1});
    };
    w.tensor("token_embd.weight", Q::Q8_0, {n_embd, n_vocab});
    w.tensor("output.weight", Q::Q8_0, {n_embd, n_vocab});
    w.tensor("output_hc_norm.weight", Q::F32, {hc_dim});
    w.tensor("output_hc_down.weight", Q::Q8_0, {hc_dim, hc_rank});
    w.tensor("output_hc_up.weight", Q::Q8_0, {hc_rank, hc_dim});
    w.tensor("per_layer_token_embd.weight", Q::Q8_0, {ple_dim, ple_rows});
    for (int il = 0; il < int(gdn.size()) + (with_mtp ? 1 : 0); ++il) {
        const auto n = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
        const bool is_gdn = il < int(gdn.size()) && gdn[size_t(il)];
        for (const char* mixer : {"attn", "ffn"}) {
            const std::string hcn = std::string("hc_") + mixer;
            w.tensor(n((hcn + "_norm.weight").c_str()), Q::F32, {hc_dim});
            pair(n((hcn + "_").c_str()), "down_inject", "down", "inject", hc_dim, hc_rank, hc);
            w.tensor(n((hcn + "_up.weight").c_str()), Q::Q8_0, {hc_rank, hc_dim});
        }
        if (is_gdn) {
            pair(n("attn_"), "qkv_gate", "qkv", "gate", n_embd, conv_dim, value_dim);
            pair(n("ssm_"), "beta_alpha", "beta", "alpha", n_embd, ssm_v_heads, ssm_v_heads);
            w.tensor(n("ssm_conv1d.weight"), Q::F32, {ssm_conv, conv_dim});
            w.tensor(n("ssm_dt.bias"), Q::F32, {ssm_v_heads});
            w.tensor(n("ssm_a"), Q::F32, {ssm_v_heads});
            w.tensor(n("ssm_norm.weight"), Q::F32, {ssm_state});
            w.tensor(n("ssm_out.weight"), Q::Q8_0, {value_dim, n_embd});
        } else {
            w.tensor(n("attn_q.weight"), Q::Q8_0, {n_embd, 2 * n_head * head_dim});
            w.tensor(n("attn_k.weight"), Q::Q8_0, {n_embd, n_head_kv * head_dim});
            w.tensor(n("attn_v.weight"), Q::Q8_0, {n_embd, n_head_kv * head_dim});
            w.tensor(n("attn_output.weight"), Q::Q8_0, {n_head * head_dim, n_embd});
            w.tensor(n("attn_q_norm.weight"), Q::F32, {head_dim});
            w.tensor(n("attn_k_norm.weight"), Q::F32, {head_dim});
            w.tensor(n("indexer.q_proj.weight"), Q::BF16, {n_embd, index_heads * index_dim});
            w.tensor(n("indexer.k_proj.weight"), Q::BF16, {n_embd, index_dim});
            w.tensor(n("indexer.q_norm.weight"), Q::F32, {index_dim});
            w.tensor(n("indexer.k_norm.weight"), Q::F32, {index_dim});
        }
        if (il == 1) {
            w.tensor(n("ple_key.weight"), Q::BF16, {ple_heads * ple_dim, hc_dim});
            w.tensor(n("ple_value.weight"), Q::BF16, {ple_heads * ple_dim, n_embd});
            w.tensor(n("ple_norm_key.weight"), Q::F32, {hc_dim});
            w.tensor(n("ple_norm_query.weight"), Q::F32, {hc_dim});
            w.tensor(n("ple_norm_conv.weight"), Q::F32, {hc_dim});
            w.tensor(n("ple_conv1d.weight"), Q::F16, {ple_conv, hc_dim});
        }
        w.tensor(n("ffn_gate_inp.weight"), Q::F32, {n_embd, n_expert});
        w.tensor(n("ffn_gate_inp_shexp.weight"), Q::F32, {n_embd});
        w.tensor(n("ffn_gate_shexp.weight"), Q::Q8_0, {n_embd, shared_ffn});
        w.tensor(n("ffn_up_shexp.weight"), Q::Q8_0, {n_embd, shared_ffn});
        w.tensor(n("ffn_down_shexp.weight"), Q::Q8_0, {shared_ffn, n_embd});
        w.tensor(n("ffn_gate_exps.weight"), Q::Q8_0, {n_embd, expert_ffn, n_expert});
        w.tensor(n("ffn_up_exps.weight"), Q::Q8_0, {n_embd, expert_ffn, n_expert});
        w.tensor(n("ffn_down_exps.weight"), Q::Q8_0, {expert_ffn, n_embd, n_expert});
    }
    if (with_mtp) {
        const int il = int(gdn.size());
        const auto n = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
        w.tensor(n("nextn.eh_proj.weight"), Q::Q8_0, {2 * n_embd, n_embd});
        w.tensor(n("nextn.enorm.weight"), Q::F32, {n_embd});
        w.tensor(n("nextn.hnorm.weight"), Q::F32, {hc_dim});
        w.tensor(n("nextn.hc_head_norm.weight"), Q::F32, {hc_dim});
        w.tensor(n("nextn.hc_head_down.weight"), Q::Q8_0, {hc_dim, hc_rank});
        w.tensor(n("nextn.hc_head_up.weight"), Q::Q8_0, {hc_rank, hc_dim});
    }

    // Write once, then overwrite tensor payloads with clean finite small weights.
    const std::string path = dir.file("forward_tiny.gguf");
    std::vector<std::byte> buf = w.bytes();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    }
    const std::vector<std::string> paths{path};
    const am::GgufModel m = must(am::GgufModel::open(paths));
    for (const am::TensorInfo& ti : m.tensors()) {
        std::byte* dst = buf.data() + ti.file_offset;
        const auto half = halves.find(ti.name.substr(0, ti.name.rfind('.')));
        const bool is_half = half != halves.end();
        if (is_half && ti.name.ends_with(".scale")) {
            std::memcpy(dst, &half->second.scale, sizeof(float));
            continue;
        }
        // The values depend on the file offset, or on the name where two layouts must hold the same model.
        uint64_t seed = ti.file_offset;
        if (pairs != TinyPairs::Default) {
            seed = 0;
            for (const char ch : is_half ? half->second.fused : ti.name)
                seed = (seed * 31 + uint64_t(ch)) % 1000003;
        }
        if (ti.type == Q::F32) {
            auto* p = reinterpret_cast<float*>(dst);
            const size_t n = ti.bytes / sizeof(float);
            const bool is_ssm_a = ti.name.ends_with(".ssm_a");
            for (size_t i = 0; i < n; ++i) {
                const float v = is_ssm_a ? -0.5f : (0.02f * float(int((i * 13 + seed) % 17) - 8));
                p[i] = (ti.name.find("norm") != std::string::npos) ? (1.0f + v) : v;
            }
        } else if (ti.type == Q::F16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            const size_t n = ti.bytes / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i)
                p[i] = (i % 2 == 0) ? uint16_t(0x211f) : uint16_t(0xa11f); // +/- 0.01
        } else if (ti.type == Q::BF16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            const size_t n = ti.bytes / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i)
                p[i] = (i % 3 == 0) ? uint16_t(0x3c24) : uint16_t(0xbc24); // +/- 0.01
        } else if (ti.type == Q::Q8_0) {
            // Q8_0 block: 2-byte fp16 scale + 32 int8 quants (34 bytes)
            const size_t n_blocks = ti.bytes / 34;
            for (size_t b = 0; b < n_blocks; ++b) {
                std::byte* blk = dst + b * 34;
                const uint16_t scale = 0x1c00; // ~0.0039
                std::memcpy(blk, &scale, 2);
                for (size_t j = 0; j < 32; ++j)
                    blk[2 + j] = std::byte(int8_t(int((b * 7 + j * 5 + seed) % 11) - 5));
            }
        } else if (ti.type == Q::NVFP4) {
            // NVFP4 block: 4 UE4M3 scales + 32 bytes of E2M1 nibbles (36 bytes)
            const size_t n_blocks = ti.bytes / 36;
            const uint8_t d = is_half ? half->second.block_scale : uint8_t(0x20); // 2^-3
            for (size_t b = 0; b < n_blocks; ++b) {
                std::byte* blk = dst + b * 36;
                const size_t fb = b + (is_half ? half->second.first_block : 0);
                for (size_t s = 0; s < 4; ++s)
                    blk[s] = std::byte(d);
                for (size_t j = 0; j < 32; ++j) {
                    const uint8_t lo = uint8_t((fb * 7 + j * 5 + seed) & 0x0Fu);
                    const uint8_t hi = uint8_t((fb * 11 + j * 3 + seed) & 0x0Fu);
                    blk[4 + j] = std::byte(lo | (hi << 4));
                }
            }
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return path;
}

} // namespace am::test
