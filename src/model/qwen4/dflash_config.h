#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <array>
#include <cstdint>
#include <vector>

namespace am {

// Everything the DFlash2 draft forward needs, read from the draft GGUF's `dflash.*` metadata
// (tools/dflash_inventory.py lists them). The draft has no token embeddings and no LM head: it uses the
// target's, so n_vocab is the draft tokenizer's size and mask_token must be one of its ids.
struct DflashConfig {
    int n_layer = 0; // draft blocks
    int n_embd = 0;
    int n_ff = 0;
    int64_t n_ctx_train = 0;
    float rms_eps = 0;

    // Attention: GQA with one head dim, plain RoPE on the temporal axis only (degenerate M-RoPE sections).
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0; // key and value
    float rope_base = 0;
    int rope_dims = 0;
    std::array<int, 4> rope_sections{};
    int n_swa = 0; // every layer slides (the pattern is all true)
    bool causal = true;

    // Noise block and dynamic conv
    int block_size = 0; // the anchor plus block_size - 1 MASK rows
    int conv_kernel = 0;
    int conv_group = 0;

    // Selector and output transforms
    int selector_rank = 0;
    int selector_top_k = 0;
    float logit_scale = 0;             // 0: none, as llama.cpp
    float final_logit_softcapping = 0; // 0: none
    bool selector_softcap_post = false;

    std::vector<int> target_layers; // 0-based target block indices, one per tap
    int n_vocab = 0;
    int mask_token = 0;

    int64_t q_dim() const { return int64_t(n_head) * head_dim; }
    int64_t kv_dim() const { return int64_t(n_head_kv) * head_dim; }
    int64_t conv_groups() const { return int64_t(n_embd) / conv_group; }
    int64_t conv_proj_dim() const { return 2 * int64_t(conv_kernel) * conv_groups(); }
    int64_t tap_dim() const { return int64_t(target_layers.size()) * n_embd; }

    // Validates the whole `dflash.*` configuration and fails with the offending key. No target model is needed:
    // target_layers is checked for a usable shape, not against the target's block count (the target wiring does
    // that when both models are present).
    static Result<DflashConfig> from_gguf(const GgufModel& model);
};

} // namespace am
