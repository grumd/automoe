#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "runtime/kv_pool.h"

#include <cstdint>
#include <vector>

namespace am {

// One layer's attention: a sliding-window layer or a global (full-context) one. The two kinds differ in KV heads,
// head dim and RoPE, so each kind has one shape and its own KV page table.
struct Gemma4LayerConfig {
    bool sliding = false;
};

// The attention shape of one layer kind.
struct Gemma4Attention {
    int n_head_kv = 0;
    int head_dim = 0;  // key and value head dim
    int rope_dims = 0; // rotated dims (NEOX, pairing j with j + rope_dims / 2)
    float rope_base = 0;
};

// Everything the gemma4 forward pass needs, read from GGUF metadata (the keys llama.cpp's load_hparams and
// llama_model_gemma4::load_arch_hparams read). The variants this engine does not implement (KV sharing, per-layer
// embeddings, a dense FFN without experts, RoPE scaling, non-causal attention) fail with the offending key.
struct Gemma4Config {
    int n_layer = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int64_t n_ctx_train = 0;
    float rms_eps = 0;

    int n_head = 0;          // query heads, the same on every layer
    Gemma4Attention global;  // full-context layers
    Gemma4Attention sliding; // sliding-window layers
    int window = 0;          // a sliding layer's token at cell p reads cells (p - window, p]

    // FFN: a dense GeGLU MLP and the routed experts side by side on every layer
    int dense_ffn = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int expert_ffn = 0;

    float final_logit_softcap = 0; // 0 = none

    std::vector<Gemma4LayerConfig> layers; // n_layer entries

    int n_global_layers() const;
    int n_sliding_layers() const;
    const Gemma4Attention& attention(int il) const { return layers[size_t(il)].sliding ? sliding : global; }
    // The layer's index inside its KV page table (its kind's running index).
    int kv_layer(int il) const;

    // The KV page tables: the global layers' (every cell kept) first, then the sliding layers' (window `window`),
    // each one group of one shape. A model with layers of one kind has only that table.
    KvLayout kv_layout(int page_tokens, KvType kv_type = KvType::F16) const;
    // The page table a layer's cache lives in (an index into kv_layout()).
    size_t kv_table(int il) const;

    static Result<Gemma4Config> from_gguf(const GgufModel& model);
};

} // namespace am
