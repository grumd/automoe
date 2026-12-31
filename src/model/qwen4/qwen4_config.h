#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/rope.h"
#include "runtime/kv_pool.h"
#include "runtime/state_slots.h"

#include <array>
#include <cstddef>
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

// The inline MTP block: one QSA + MoE (or Dense for dense models) layer with no PLE. Binding (qwen4_weights) and
// the draft forward (qwen4) must agree on it, so it is defined once here.
inline LayerConfig mtp_layer_config(FfnKind ffn = FfnKind::Moe) { return {.mixer = MixerKind::Qsa, .ffn = ffn, .ple = false}; }

// Everything the qwen4exp forward pass needs, read from GGUF metadata (the keys llama.cpp's
// load_hparams and load_arch_hparams read for qwen4exp). Optional parts are plain fields: a variant
// is a flag, not a subclass (ARCHITECTURE.md section 8). Optional keys the engine doesn't implement
// (rope scaling, grouped routing, non-causal attention) must hold their defaults, or parsing fails.
struct Qwen4Config {
    int n_layer = 0; // trunk layers: block_count - nextn_predict_layers
    int n_embd = 0;  // one residual stream
    int n_vocab = 0;
    int64_t n_ctx_train = 0;
    float rms_eps = 0;

    // Hyper-connections
    int hc_count = 0;
    int hc_rank = 0;

    // QSA attention and its indexer
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0; // key and value head dim
    float rope_base = 0;
    int rope_dims = 0;
    std::array<int, 4> rope_sections{};
    kernels::RopeYarn rope_yarn{};
    int index_n_head = 0;
    int index_head_dim = 0;
    int index_top_k = 0;          // tokens selected per query
    int index_compress_ratio = 0; // tokens pooled per indexer key; the same on every QSA layer

    // GDN (linear attention)
    int ssm_conv_kernel = 0;
    int ssm_inner = 0;    // value dim: ssm_n_v_head x ssm_state
    int ssm_state = 0;    // key and value head dim
    int ssm_n_v_head = 0; // time_step_rank
    int ssm_n_k_head = 0; // group_count

    // FFN
    int n_expert = 0; // 0 for dense models
    int n_expert_used = 0;
    int expert_ffn = 0;
    int shared_ffn = 0;
    int dense_ffn = 0;

    // PLE n-gram embeddings (no layer has ple set when the file has no ple.layers)
    int ple_ngram = 0;
    int ple_heads_per_ngram = 0;
    int ple_conv_kernel = 0;
    int ple_head_dim = 0;
    uint32_t ple_eos_token = 0;
    uint32_t ple_image_token = 0;           // the EOS token when the file doesn't set one, as in llama.cpp
    std::vector<uint64_t> ple_multipliers;  // ple_ngram entries
    std::vector<uint32_t> ple_head_offsets; // ple_n_heads() entries
    std::vector<uint32_t> ple_head_vocab;   // ple_n_heads() entries

    std::vector<LayerConfig> layers; // the trunk, n_layer entries
    bool has_mtp = false;            // MTP blocks follow the trunk in the same file (nextn_predict_layers > 0)

    int ple_n_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }

    // KV rows of the trunk's QSA layers (plus the MTP QSA layer when include_mtp && has_mtp) in `kv_type`.
    // page_tokens must be a multiple of index_compress_ratio.
    KvGeometry kv_geometry(int page_tokens, bool include_mtp = false, KvType kv_type = KvType::F16) const;
    // Recurrent state of one sequence at fp32: per GDN layer the delta-rule state and the conv history,
    // plus the PLE conv history of each PLE layer.
    static constexpr int kRegionGdnState = 0;
    static constexpr int kRegionGdnConv = 1;
    static constexpr int kRegionPleConv = 2;

    StateLayout state_layout() const;
    size_t state_bytes_per_slot() const;

    // Validates everything the forward pass relies on and fails with the offending key.
    static Result<Qwen4Config> from_gguf(const GgufModel& model);
};

} // namespace am
