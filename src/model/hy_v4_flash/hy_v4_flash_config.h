#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "model/model.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace am {

// Per-layer metadata derived from hy_v4_flash.* GGUF keys.
struct HyV4FlashLayerConfig {
    bool is_swa = false;
    bool has_indexer = false;
    int n_head = 0;
    int n_ff = 0;
    int n_ff_exp = 0;
    float swiglu_clamp_exp = 0.0f; // routed experts only; 0 disables clamping
    int engram_index = -1;         // -1 or 0..n_engram_modules()-1
    int kv_table = 0;              // 0 = sparse MLA, 1 = SWA MLA
    int kv_layer = 0;              // layer index within its KV table
};

// Everything the hy_v4_flash forward pass and runtime services need, parsed and validated from GGUF metadata
// matching llama.cpp's load_arch_hparams (src/models/hy-v4-flash.cpp).
struct HyV4FlashConfig {
    int n_layer = 0;            // trunk layers (excluding NextN/MTP blocks)
    int n_layer_all = 0;        // block_count in GGUF (trunk + optional NextN/MTP)
    int n_layer_dense_lead = 0; // leading dense FFN layers
    int n_embd = 0;
    int n_vocab = 0;
    int64_t n_ctx_train = 0;
    float rms_eps = 0.0f;

    // MLA attention (shared geometry across sparse and SWA layers; only n_head differs per layer)
    int q_lora_rank = 0;
    int kv_lora_rank = 0; // compressed KV latent width (512); also V width in KV cache
    int head_dim_k = 0;   // key_length_mla = qk_nope + n_rot (256 = 192 + 64)
    int head_dim_v = 0;   // value_length_mla = v_head_dim (256)
    int n_rot = 0;        // rope.dimension_count (64)
    float rope_freq_base = 0.0f;
    float rope_freq_base_swa = 0.0f;
    std::array<int, 4> rope_sections{0, 0, 0, 0};
    bool use_mrope = false;
    int window = 0; // sliding window length for SWA layers

    // Hyper-connections (iHC)
    int hc_count = 0;
    float hc_eps = 0.0f;
    float hc_magnitude = 0.0f;

    // LatentMoE
    int n_expert = 0;
    int n_expert_used = 0;
    int n_expert_shared = 0;
    int n_expert_latent = 0; // 0 in metadata means no latent down/up projection (uses n_embd)
    float expert_weights_scale = 1.0f;
    bool expert_weights_norm = false;
    int expert_gating_func = 0;

    // Sparse pooled indexer
    int indexer_top_k = 0;
    int indexer_n_head = 0;
    int indexer_head_size = 0;
    int indexer_kpool = 0;
    bool indexer_kpool_select_tail = false;

    // Engram (optional n-gram hash table shared across Engram layers)
    std::vector<int> engram_layers; // sorted trunk layer indices owning an Engram module
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_head_dim = 0;
    uint32_t engram_pad_id = 0;
    std::vector<uint64_t> engram_multipliers;      // [n_engram * ple_ngram_size]
    std::vector<uint32_t> engram_head_offsets;     // [n_engram * engram_n_heads()]
    std::vector<uint32_t> engram_head_vocab_sizes; // [n_engram * engram_n_heads()]
    std::vector<int64_t> engram_token_map;         // [vocab_or_map_len], -1 = dead/image token

    std::vector<HyV4FlashLayerConfig> layers; // n_layer trunk entries
    SamplingDefaults sampling_defaults;

    int head_dim_qk_nope() const { return head_dim_k - n_rot; }
    int kv_head_dim_k() const { return kv_lora_rank + n_rot; }
    int kv_head_dim_v() const { return kv_lora_rank; }
    int expert_latent_dim() const { return n_expert_latent > 0 ? n_expert_latent : n_embd; }
    int n_engram_modules() const { return int(engram_layers.size()); }
    int engram_n_heads() const { return ple_ngram_size >= 2 ? (ple_ngram_size - 1) * ple_heads_per_ngram : 0; }
    int64_t engram_total_rows() const;
    int n_sparse_layers() const;
    int n_swa_layers() const;
    size_t kv_table(int il) const { return size_t(layers[size_t(il)].kv_table); }
    int kv_layer(int il) const { return layers[size_t(il)].kv_layer; }

    // 2 KV tables:
    //   Table 0 (Sparse): k_only_mla=true, head_dim=head_dim_k, v_head_dim=head_dim_v, n_kv_heads=1,
    //                     side_raw_dim=2*indexer_head_size, side_pool_dim=indexer_head_size,
    //                     block_tokens=indexer_kpool, window=0.
    //   Table 1 (SWA):    k_only_mla=true, head_dim=head_dim_k, v_head_dim=head_dim_v, n_kv_heads=1,
    //                     window=sliding_window.
    KvLayout kv_layout(int page_tokens, KvType kv_type = KvType::F16) const;
    ModelSpec model_spec(int page_tokens, std::vector<MoeLayerDesc> moe_layers, KvType kv_type = KvType::F16) const;

    static Result<HyV4FlashConfig> from_gguf(const GgufModel& model);
};

// Checks that the model's shardable dimensions split evenly across `tp_size` ranks (1 or 2). Quant block
// alignment of column-sharded weights and expert banks is checked from the bound tensor types in HyV4Flash::load.
Status validate_hy_v4_flash_tp_config(const HyV4FlashConfig& c, int tp_size);

} // namespace am
