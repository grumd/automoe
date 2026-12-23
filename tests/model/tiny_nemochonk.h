#pragma once

// A tiny forward-valid NemoChonk GGUF for GPU/engine tests: 4 trunk layers covering every block kind
// (GDP+dense, GDP-only, GDP+MoE, sparse-MQA+MoE), with an optional inline MTP block after them. With `mtp_only`,
// writes just the standalone MTP draft block and nextn heads (same metadata layout, no trunk tensors/output norm),
// optionally carrying copies of the shared token_embd/output tensors. Payloads are overwritten with finite, small
// weights so matmuls and RMS/LayerNorm stay well conditioned.
#include "../support/gguf_writer.h"
#include "gguf/gguf.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace am::test {

inline std::string write_forward_tiny_nemochonk(const TempDir& dir, bool with_mtp = false, bool mtp_pre_norm = true,
                                                bool all_f32 = false, int64_t index_top_k = 32, bool mtp_only = false,
                                                bool draft_shared_tensors = false, bool q8_output = false) {
    constexpr int64_t E = 64, S = 3;
    constexpr int64_t n_head = 4, head_dim = 64, index_heads = 2, index_dim = 16;
    constexpr int64_t ssm_conv = 4, ssm_state = 16, ssm_heads = 2, ssm_inner = 32;
    constexpr int64_t n_expert = 4, expert_used = 2, expert_ffn = 32, dense_ffn = 64, moe_latent = 32;
    constexpr int64_t n_vocab = 32, context = 4096;

    using Q = QuantType;
    GgufWriter w;
    const auto key = [](std::string_view s) { return std::string("nemochonk.") + std::string(s); };
    const bool mtp_present = with_mtp || mtp_only;
    w.str("general.architecture", "nemochonk");
    w.u32(key("block_count"), uint32_t(4 + (mtp_present ? 1 : 0)));
    if (mtp_present)
        w.u32(key("nextn_predict_layers"), 1);
    w.u32(key("context_length"), uint32_t(context));
    w.u32(key("embedding_length"), uint32_t(E));
    w.u32(key("attention.head_count"), uint32_t(n_head));
    w.u32(key("attention.key_length"), uint32_t(head_dim));
    w.u32(key("attention.value_length"), uint32_t(head_dim));
    w.scalar<float>(key("attention.layer_norm_rms_epsilon"), GgufType::F32, 1e-5f);
    w.scalar<float>(key("attention.layer_norm_epsilon"), GgufType::F32, 1e-6f);
    w.u32(key("attention.indexer.head_count"), uint32_t(index_heads));
    w.u32(key("attention.indexer.key_length"), uint32_t(index_dim));
    w.u32(key("attention.indexer.top_k"), uint32_t(index_top_k));
    w.u32(key("ssm.conv_kernel"), uint32_t(ssm_conv));
    w.u32(key("ssm.state_size"), uint32_t(ssm_state));
    w.u32(key("ssm.group_count"), uint32_t(ssm_heads));
    w.u32(key("ssm.time_step_rank"), uint32_t(ssm_heads));
    w.u32(key("ssm.inner_size"), uint32_t(ssm_inner));
    w.u32(key("hyper_connection.count"), uint32_t(S));
    w.u32(key("expert_count"), uint32_t(n_expert));
    w.u32(key("expert_used_count"), uint32_t(expert_used));
    w.u32(key("expert_shared_count"), 1);
    w.u32(key("moe_latent_size"), uint32_t(moe_latent));
    w.scalar<float>(key("expert_weights_scale"), GgufType::F32, 3.16f);
    w.scalar<uint8_t>(key("expert_weights_norm"), GgufType::Bool, 1);
    w.u32(key("expert_gating_func"), 2);
    w.str(key("router_bias_space"), "score");
    w.u32(key("vocab_size"), uint32_t(n_vocab));
    const std::vector<int32_t> kv = {0, 0, 0, 1};
    const std::vector<int32_t> dense = {int32_t(dense_ffn), 0, 0, 0};
    const std::vector<int32_t> expert = {0, 0, int32_t(expert_ffn), int32_t(expert_ffn)};
    w.array<int32_t>(key("attention.head_count_kv"), GgufType::I32,
                     mtp_present ? std::vector<int32_t>{0, 0, 0, 1, 1} : kv);
    w.array<int32_t>(key("feed_forward_length"), GgufType::I32,
                     mtp_present ? std::vector<int32_t>{int32_t(dense_ffn), 0, 0, 0, 0} : dense);
    w.array<int32_t>(key("expert_feed_forward_length"), GgufType::I32,
                     mtp_present
                         ? std::vector<int32_t>{0, 0, int32_t(expert_ffn), int32_t(expert_ffn), int32_t(expert_ffn)}
                         : expert);
    std::vector<std::string> tokens(static_cast<size_t>(n_vocab));
    for (int64_t i = 0; i < n_vocab; ++i)
        tokens[static_cast<size_t>(i)] = "t" + std::to_string(i);
    w.str_array("tokenizer.ggml.tokens", tokens);

    const auto add = [&](const std::string& name, QuantType type, std::vector<int64_t> ne) {
        // The embedding table stays Q8_0: F32 has no row-gather kernel.
        const bool keep_type = name == "token_embd.weight" || (q8_output && name == "output.weight");
        w.tensor(name, all_f32 && !keep_type ? Q::F32 : type, std::move(ne));
    };
    if (!mtp_only || draft_shared_tensors) {
        add("token_embd.weight", Q::Q8_0, {E, n_vocab});
        add("output.weight", Q::Q8_0, {E, n_vocab});
    }
    if (!mtp_only) {
        add("output_norm.weight", Q::F32, {E});
        add("hc_head_read.weight", Q::F32, {S});
    }

    const int64_t q_dim = n_head * head_dim;
    const int64_t kv_dim = head_dim;
    const int64_t idx_q_dim = index_heads * index_dim;
    const int64_t gdp_q = ssm_heads * ssm_state;
    const int64_t gdp_conv = gdp_q + 3 * (gdp_q + ssm_inner);

    const auto write_layer = [&](int il, int kind, bool is_mtp) {
        const auto n = [&](std::string_view part) { return "blk." + std::to_string(il) + "." + std::string(part); };
        add(n("attn_norm.weight"), Q::F32, {E});
        if (!is_mtp) {
            add(n("hc_attn_read.weight"), Q::F32, {S});
            add(n("hc_attn_write.weight"), Q::F32, {S});
            add(n("hc_attn_mix.weight"), Q::F32, {S, S});
        }
        if (kind != 3) { // GDP (dense, GDP-only or MoE)
            add(n("attn_q.weight"), Q::Q8_0, {E, gdp_q});
            add(n("attn_k.weight"), Q::Q8_0, {E, 3 * gdp_q});
            add(n("attn_v.weight"), Q::Q8_0, {E, 3 * ssm_inner});
            add(n("attn_output.weight"), Q::Q8_0, {ssm_inner, E});
            add(n("attn_gate.weight"), Q::Q8_0, {E, ssm_inner});
            add(n("ssm_conv1d.weight"), Q::F32, {ssm_conv, gdp_conv});
            add(n("ssm_alpha.weight"), Q::BF16, {E, ssm_heads});
            add(n("ssm_beta.weight"), Q::BF16, {E, 3 * ssm_heads});
            add(n("ssm_a.weight"), Q::F32, {ssm_heads});
            add(n("ssm_dt.bias"), Q::F32, {ssm_heads});
            add(n("ssm_norm.weight"), Q::F32, {ssm_inner});
        } else { // sparse MQA
            add(n("attn_q.weight"), Q::Q8_0, {E, q_dim});
            add(n("attn_k.weight"), Q::Q8_0, {E, kv_dim});
            add(n("attn_v.weight"), Q::Q8_0, {E, kv_dim});
            add(n("attn_output.weight"), Q::Q8_0, {q_dim, E});
            add(n("indexer.q_norm.weight"), Q::F32, {E});
            add(n("indexer.q_norm.bias"), Q::F32, {E});
            add(n("indexer.k_norm.weight"), Q::F32, {index_dim});
            add(n("indexer.k_norm.bias"), Q::F32, {index_dim});
            add(n("indexer.attn_q_b.weight"), Q::Q8_0, {E, idx_q_dim});
            add(n("indexer.attn_k.weight"), Q::Q8_0, {E, index_dim});
            add(n("indexer.proj.weight"), Q::F32, {E, index_heads});
        }
        if (kind == 1) // GDP-only, no FFN
            return;
        add(n("ffn_norm.weight"), Q::F32, {E});
        if (!is_mtp) {
            add(n("hc_ffn_read.weight"), Q::F32, {S});
            add(n("hc_ffn_write.weight"), Q::F32, {S});
            add(n("hc_ffn_mix.weight"), Q::F32, {S, S});
        }
        if (kind == 0) { // dense FFN
            add(n("ffn_up.weight"), Q::Q8_0, {E, dense_ffn});
            add(n("ffn_down.weight"), Q::Q8_0, {dense_ffn, E});
            return;
        }
        if (!is_mtp)
            add(n("hc_moe_read.weight"), Q::F32, {S});
        if (!is_mtp || mtp_pre_norm)
            add(n("ffn_pre_exp_norm.weight"), Q::F32, {E});
        add(n("ffn_gate_inp.weight"), Q::F32, {E, n_expert});
        add(n("exp_probs_b.bias"), Q::F32, {n_expert});
        add(n("ffn_latent_down.weight"), Q::Q8_0, {E, moe_latent});
        add(n("ffn_latent_up.weight"), Q::Q8_0, {moe_latent, E});
        add(n("ffn_routed_norm.weight"), Q::F32, {moe_latent});
        add(n("ffn_up_shexp.weight"), Q::Q8_0, {E, expert_ffn});
        add(n("ffn_down_shexp.weight"), Q::Q8_0, {expert_ffn, E});
        add(n("ffn_up_exps.weight"), Q::MXFP4, {moe_latent, expert_ffn, n_expert});
        add(n("ffn_down_exps.weight"), Q::MXFP4, {expert_ffn, moe_latent, n_expert});
    };
    if (!mtp_only) {
        write_layer(0, 0, false);
        write_layer(1, 1, false);
        write_layer(2, 2, false);
        write_layer(3, 3, false);
    }
    if (mtp_present) {
        write_layer(4, 3, true);
        const auto n = [&](std::string_view part) { return "blk.4.nextn." + std::string(part); };
        add(n("eh_proj.weight"), Q::Q8_0, {2 * E, E});
        add(n("enorm.weight"), Q::F32, {E});
        add(n("hnorm.weight"), Q::F32, {E});
        add(n("shared_head_norm.weight"), Q::F32, {E});
    }

    const std::string path =
        dir.file(mtp_only   ? (draft_shared_tensors ? "tiny_nemochonk_draft_shared.gguf" : "tiny_nemochonk_draft.gguf")
                 : with_mtp ? "tiny_nemochonk_mtp.gguf"
                 : all_f32  ? "tiny_nemochonk_f32.gguf"
                            : "tiny_nemochonk.gguf");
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
            if (ti.name.ends_with("_mix.weight")) {
                for (size_t i = 0; i < n; ++i)
                    p[i] = 0.0f;
                for (size_t s = 0; s < size_t(S); ++s)
                    p[s * size_t(S) + s] = 0.9f;
            } else if (ti.name.ends_with("hc_attn_read.weight") || ti.name.ends_with("hc_ffn_read.weight") ||
                       ti.name.ends_with("hc_moe_read.weight") || ti.name == "hc_head_read.weight") {
                for (size_t i = 0; i < n; ++i)
                    p[i] = 0.33f;
            } else if (ti.name.ends_with("hc_attn_write.weight") || ti.name.ends_with("hc_ffn_write.weight")) {
                for (size_t i = 0; i < n; ++i)
                    p[i] = 0.5f;
            } else if (ti.name.ends_with(".ssm_a.weight")) {
                for (size_t i = 0; i < n; ++i)
                    p[i] = -0.5f;
            } else if (ti.name.ends_with(".ssm_dt.bias")) {
                for (size_t i = 0; i < n; ++i)
                    p[i] = 0.1f;
            } else if (ti.name.ends_with(".ssm_conv1d.weight")) {
                for (size_t i = 0; i < n; ++i)
                    p[i] = 0.05f * float(int((i * 7 + 3) % 9) - 4);
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const bool norm = ti.name.find("norm") != std::string::npos && ti.name.ends_with(".weight");
                    const float v = 0.02f * float(int((i * 13 + ti.file_offset) % 17) - 8);
                    p[i] = norm ? (1.0f + v) : v;
                }
            }
        } else if (ti.type == Q::F16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < ti.bytes / sizeof(uint16_t); ++i)
                p[i] = (i % 2 == 0) ? uint16_t(0x211f) : uint16_t(0xa11f);
        } else if (ti.type == Q::BF16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < ti.bytes / sizeof(uint16_t); ++i)
                p[i] = (i % 3 == 0) ? uint16_t(0x3c24) : uint16_t(0xbc24);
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
                dst[b * 17] = std::byte{0x7c}; // finite E8M0 E2M1 block scale
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return path;
}

} // namespace am::test
