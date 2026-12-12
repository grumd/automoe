#pragma once

// A tiny synthetic DFlash2 draft GGUF: 2 blocks, 2 target taps, small widths. Tests adjust the fields before
// write(). Test code only.
#include "../gpu/gpu_test.h"
#include "../support/gguf_writer.h"
#include "gguf/gguf.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace am::test {

// The parameterized widths let the engine test match the 256-wide forward tiny target while keeping every quantized
// matmul's n_in a multiple of 256 (MMQ_ITER_K).
template <int NEmbd = 64, int NHead = 2, int NHeadDim = 16, int NFf = 128>
struct TinyDflashT {
    static constexpr int n_layer = 2, n_embd = NEmbd, n_ff = NFf;
    static constexpr int n_head = NHead, n_head_kv = 1, head_dim = NHeadDim;
    static constexpr int rank = 32, top_k = 4;
    static constexpr int conv_kernel = 2, conv_group = 8;
    static constexpr int n_vocab = 32, mask_token = 31, n_ctx = 64, n_swa = 16;
    int block_size = 2; // 2 rows by default; the engine test asks for the published block of 8
    std::vector<std::string> tokens; // empty: t0..t31
    static constexpr int q_dim = n_head * head_dim, kv_dim = n_head_kv * head_dim;
    static constexpr int conv_groups = n_embd / conv_group, conv_proj = 2 * conv_kernel * conv_groups;
    static constexpr int tap_dim = n_layer * n_embd;

    std::string arch = "dflash";
    bool causal = true;
    std::vector<bool> swa_pattern = {true, true};
    std::vector<int32_t> target_layers = {3, 5};
    std::set<std::string> drop;          // metadata keys or tensor names to leave out
    std::map<std::string, int64_t> ints; // u32 metadata overrides and additions
    std::map<std::string, std::string> strs;
    std::map<std::string, std::vector<int64_t>> shapes;
    std::map<std::string, am::QuantType> types;
    struct Extra {
        std::string name;
        am::QuantType type;
        std::vector<int64_t> ne;
    };
    std::vector<Extra> extra;

    am::test::GgufWriter writer() const {
        using am::GgufType;
        using am::QuantType;
        GgufWriter w;
        std::set<std::string> written;
        const auto q = [](const char* s) { return std::string("dflash.") + s; };
        const auto u32 = [&](const std::string& k, int64_t v) {
            written.insert(k);
            if (drop.contains(k))
                return;
            const auto it = ints.find(k);
            w.u32(k, uint32_t(it != ints.end() ? it->second : v));
        };
        w.str("general.architecture", arch);
        u32(q("block_count"), n_layer);
        u32(q("context_length"), n_ctx);
        u32(q("embedding_length"), n_embd);
        u32(q("feed_forward_length"), n_ff);
        u32(q("attention.head_count"), n_head);
        u32(q("attention.head_count_kv"), n_head_kv);
        u32(q("attention.key_length"), head_dim);
        u32(q("attention.value_length"), head_dim);
        w.scalar<float>(q("attention.layer_norm_rms_epsilon"), GgufType::F32, 1e-6f);
        w.scalar<float>(q("rope.freq_base"), GgufType::F32, 1e7f);
        u32(q("rope.dimension_count"), head_dim);
        w.array<int32_t>(q("rope.dimension_sections"), GgufType::I32, {head_dim / 2, 0, 0, 0});
        u32(q("block_size"), block_size);
        u32(q("conv_kernel_size"), conv_kernel);
        u32(q("conv_group_size"), conv_group);
        u32(q("selector_rank"), rank);
        u32(q("selector_top_k"), top_k);
        w.scalar<float>(q("logit_scale"), GgufType::F32, 1.0f);
        w.array<int32_t>(q("target_layers"), GgufType::I32, target_layers);
        u32(q("attention.sliding_window"), n_swa);
        std::vector<uint8_t> pattern;
        for (bool v : swa_pattern)
            pattern.push_back(v ? 1 : 0);
        w.array<uint8_t>(q("attention.sliding_window_pattern"), GgufType::Bool, pattern);
        w.scalar<uint8_t>(q("attention.causal"), GgufType::Bool, causal ? 1 : 0);

        std::vector<std::string> vocab = tokens;
        if (vocab.empty())
            for (int i = 0; i < n_vocab; ++i)
                vocab.push_back("t" + std::to_string(i));
        w.str_array("tokenizer.ggml.tokens", vocab);
        u32("tokenizer.ggml.mask_token_id", mask_token);

        for (const auto& [k, v] : ints)
            if (!written.contains(k))
                w.u32(k, uint32_t(v));
        for (const auto& [k, v] : strs)
            w.str(k, v);

        const auto t = [&](std::string name, QuantType type, std::vector<int64_t> ne) {
            if (drop.contains(name))
                return;
            const auto shape = shapes.find(name);
            const auto ty = types.find(name);
            w.tensor(std::move(name), ty != types.end() ? ty->second : type,
                     shape != shapes.end() ? shape->second : std::move(ne));
        };

        t("fc.weight", QuantType::Q8_0, {tap_dim, n_embd});
        t("enc.output_norm.weight", QuantType::F32, {n_embd});
        t("output_norm.weight", QuantType::F32, {n_embd});
        t("selector_hidden.weight", QuantType::Q8_0, {n_embd, rank});
        t("selector_predecessor.weight", QuantType::Q8_0, {rank, n_vocab});
        t("selector_successor.weight", QuantType::Q8_0, {rank, n_vocab});
        for (int il = 0; il < n_layer; ++il) {
            const auto n = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
            t(n("attn_norm.weight"), QuantType::F32, {n_embd});
            t(n("attn_q.weight"), QuantType::Q8_0, {n_embd, q_dim});
            t(n("attn_k.weight"), QuantType::Q8_0, {n_embd, kv_dim});
            t(n("attn_v.weight"), QuantType::Q8_0, {n_embd, kv_dim});
            t(n("attn_q_norm.weight"), QuantType::F32, {head_dim});
            t(n("attn_k_norm.weight"), QuantType::F32, {head_dim});
            t(n("attn_output.weight"), QuantType::Q8_0, {q_dim, n_embd});
            t(n("attn_conv_base"), QuantType::F32, {n_embd, conv_kernel, 2});
            t(n("attn_conv_proj.weight"), QuantType::Q8_0, {n_embd, conv_proj});
            t(n("ffn_norm.weight"), QuantType::F32, {n_embd});
            t(n("ffn_gate.weight"), QuantType::Q8_0, {n_embd, n_ff});
            t(n("ffn_up.weight"), QuantType::Q8_0, {n_embd, n_ff});
            t(n("ffn_down.weight"), QuantType::Q8_0, {n_ff, n_embd});
            t(n("ffn_conv_base"), QuantType::F32, {n_embd, conv_kernel, 2});
            t(n("ffn_conv_proj.weight"), QuantType::Q8_0, {n_embd, conv_proj});
        }
        for (const Extra& e : extra)
            t(e.name, e.type, e.ne);
        return w;
    }

    std::string write(const TempDir& dir, std::string_view name = "dflash.gguf") const {
        const std::string path = dir.file(std::string(name));
        writer().write(path);
        return path;
    }

    // The pattern bytes make F32 norms and Q8_0 scales non-finite; rewrite them small and finite so a forward runs
    // (the load-only tests do not care either way).
    std::string write_finite(const TempDir& dir, std::string_view name = "dflash.gguf") const {
        const std::string path = write(dir, name);
        std::ifstream in(path, std::ios::binary);
        std::vector<char> buf{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        auto* file_base = reinterpret_cast<std::byte*>(buf.data());
        const std::vector<std::string> paths{path};
        const am::GgufModel m = must(am::GgufModel::open(paths));
        for (const am::TensorInfo& ti : m.tensors()) {
            std::byte* dst = file_base + ti.file_offset;
            if (ti.type == am::QuantType::F32) {
                auto* p = reinterpret_cast<float*>(dst);
                const size_t n = ti.bytes / sizeof(float);
                for (size_t i = 0; i < n; ++i) {
                    const float v = 0.02f * float(int((i * 13 + ti.file_offset) % 17) - 8);
                    p[i] = (ti.name.find("norm") != std::string::npos) ? (1.0f + v) : v;
                }
            } else if (ti.type == am::QuantType::Q8_0) {
                const size_t n_blocks = ti.bytes / 34;
                for (size_t b = 0; b < n_blocks; ++b) {
                    std::byte* blk = dst + b * 34;
                    const uint16_t scale = 0x1c00; // ~0.0039
                    std::memcpy(blk, &scale, 2);
                    for (size_t j = 0; j < 32; ++j)
                        blk[2 + j] = std::byte(int8_t(int((b * 7 + j * 5 + ti.file_offset) % 11) - 5));
                }
            }
        }
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
        return path;
    }
};

using TinyDflash = TinyDflashT<>;

} // namespace am::test
