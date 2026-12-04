#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <array>
#include <cstdint>
#include <vector>

namespace am {

enum class MixerKind { Gdn, Qsa };
enum class FfnKind { Moe, Dense };

struct LayerConfig {
    MixerKind mixer = MixerKind::Gdn;
    FfnKind ffn = FfnKind::Moe;
    bool ple = false;
};

// Everything the qwen4exp forward pass needs, read from GGUF metadata (the keys llama.cpp's
// load_arch_hparams reads in src/models/qwen4exp.cpp). Optional parts are plain fields: a variant
// is a flag, not a subclass (ARCHITECTURE.md section 8).
struct Qwen4Config {
    int n_layer = 0;
    int n_embd = 0;
    int n_vocab = 0;
    float rms_eps = 0;

    // Hyper-connections
    int hc_count = 0;
    int hc_rank = 0;

    // QSA attention and its indexer
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    float rope_base = 0;
    int rope_dims = 0;
    std::array<int, 4> rope_sections{};
    int index_n_head = 0;
    int index_head_dim = 0;
    int index_top_k = 0;          // tokens selected per query
    int index_compress_ratio = 0; // tokens pooled per indexer key

    // GDN (linear attention)
    int ssm_conv_kernel = 0;
    int ssm_inner = 0;
    int ssm_state = 0;    // key head dim
    int ssm_n_v_head = 0; // time_step_rank
    int ssm_n_k_head = 0; // group_count

    // FFN
    int n_expert = 0; // 0 for dense models
    int n_expert_used = 0;
    int expert_ffn = 0;
    int shared_ffn = 0;
    int dense_ffn = 0;
    float expert_weights_scale = 1;

    // PLE n-gram embeddings (absent when ple_layers is empty)
    int ple_ngram = 0;
    int ple_heads_per_ngram = 0;
    int ple_conv_kernel = 0;
    int ple_head_dim = 0;
    uint32_t ple_eos_token = 0;
    uint32_t ple_image_token = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab;

    std::vector<LayerConfig> layers;
    bool has_mtp = false;

    // Validates everything the forward pass relies on and fails with the offending key.
    static Result<Qwen4Config> from_gguf(const GgufModel& model);
};

} // namespace am
