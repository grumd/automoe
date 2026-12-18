#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/router.h"
#include "runtime/kv_pool.h"
#include "runtime/state_slots.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace am {

enum class NemochonkMixerKind { Gdp, SparseMqa };
enum class NemochonkFfnKind { None, Dense, Moe };

// One decoder block's shape: the mixer kind and the FFN kind. The converter no longer writes a
// hybrid_layer_pattern metadata key; from_gguf derives both from the per-layer arrays (and tensor presence for
// companion MTP packs).
struct NemochonkLayerConfig {
    NemochonkMixerKind mixer = NemochonkMixerKind::Gdp;
    NemochonkFfnKind ffn = NemochonkFfnKind::None;
};

// Everything the NemoChonk (Mistral 5 Nano) forward pass and runtime services need, parsed from GGUF metadata.
// Structural invariants are checked here and unsupported variants fail naming the offending key; dimensions stay
// parameterized so synthetic tests can use small shapes.
struct NemochonkConfig {
    int n_layer = 0; // trunk layers (the MTP block is not part of this count)
    int n_embd = 0;
    int n_vocab = 0;
    int64_t n_ctx_train = 0;
    float rms_eps = 0;        // nemochonk.attention.layer_norm_rms_epsilon
    float index_norm_eps = 0; // nemochonk.attention.layer_norm_epsilon (indexer LayerNorm)

    // Wide residual streams (hyper_connection.count == 3)
    int n_stream = 0;

    // Sparse MQA attention and its per-token layer-normed indexer (no RoPE)
    int n_head = 0;
    int n_head_kv = 0; // 1 on every sparse-MQA layer
    int head_dim = 0;  // key and value head dim
    int index_n_head = 0;
    int index_head_dim = 0;
    int index_top_k = 0;

    // GDP linear attention
    int ssm_conv_kernel = 0; // 4
    int ssm_inner = 0;       // n_v_heads * value_dim
    int ssm_state = 0;       // key/value head dim
    int ssm_n_v_head = 0;    // time_step_rank
    int ssm_n_k_head = 0;    // group_count
    int gdp_householder = 3;
    bool gdp_decay_clamp = false; // only when ssm.decay_min is present and negative
    float gdp_decay_min = 0;

    // FFN / MoE
    int n_expert = 0;
    int n_expert_used = 0;
    int n_expert_shared = 0; // 1
    int dense_ffn = 0;       // uniform width of the dense FFN layers (0 when there are none)
    int expert_ffn = 0;      // uniform width of the routed/shared expert FFNs (0 when there are none)
    int moe_latent = 0;
    float expert_scale = 0; // routed scale
    bool expert_norm = true;
    int expert_gating = 0;
    kernels::RouterBiasSpace router_bias_space = kernels::RouterBiasSpace::Score;
    float relu_clamp = 16.0f;

    bool has_mtp = false; // one MTP block follows the trunk (nextn_predict_layers == 1 or a companion pack)
    int mtp_block = -1;   // n_layer when has_mtp
    NemochonkLayerConfig mtp_layer{.mixer = NemochonkMixerKind::SparseMqa, .ffn = NemochonkFfnKind::Moe};

    std::vector<NemochonkLayerConfig> layers; // the trunk, n_layer entries

    int gdp_value_dim() const { return ssm_n_v_head > 0 ? ssm_inner / ssm_n_v_head : 0; }
    int64_t gdp_q_dim() const { return int64_t(ssm_n_k_head) * ssm_state; }
    int64_t gdp_k_dim() const { return int64_t(gdp_householder) * gdp_q_dim(); }
    int64_t gdp_v_dim() const { return int64_t(gdp_householder) * ssm_inner; }
    int64_t gdp_conv_dim() const { return gdp_q_dim() + int64_t(gdp_householder) * (gdp_q_dim() + ssm_inner); }
    int64_t mqa_q_dim() const { return int64_t(n_head) * head_dim; }
    int64_t mqa_kv_dim() const { return int64_t(n_head_kv) * head_dim; }
    int64_t index_q_dim() const { return int64_t(index_n_head) * index_head_dim; }

    int n_gdp_layers() const;
    int n_sparse_layers() const;
    int n_dense_ffn_layers() const;
    int n_moe_ffn_layers() const;
    int n_gdp_only_layers() const;

    // One sparse-MQA table: every sparse layer (plus the MTP block when include_mtp && has_mtp) shares raw F16
    // side rows of index_head_dim. block_tokens is 1 (per-token keys; the KV RAM tier keys by cell).
    KvGeometry kv_geometry(int page_tokens, bool include_mtp = false, KvType kv_type = KvType::F16) const;

    static constexpr int kRegionGdpState = 0;
    static constexpr int kRegionGdpConv = 1;

    // GDP recurrent state and conv history of one sequence at fp32, per GDP layer.
    StateLayout state_layout() const;
    size_t state_bytes_per_slot() const;

    static Result<NemochonkConfig> from_gguf(const GgufModel& model);
};

// True when the GGUF carries the target model's trunk layout (a first block and the final output norm) rather than
// an MTP-only draft file.
bool has_target_layout(const GgufModel& model);

// Checks that a standalone MTP draft config matches the target's dimensions and block layout. Shape/type/tokenizer
// checks of the draft tensors belong to the loader before upload.
Status validate_nemochonk_mtp_config(const NemochonkConfig& target, const NemochonkConfig& draft);

// Checks that the model's shardable dimensions split evenly across `tp_size` ranks (1 or 2). Quant block
// alignment of the sliced rows is checked from the bound tensor types in Nemochonk::load.
Status validate_nemochonk_tp_config(const NemochonkConfig& c, int tp_size);

} // namespace am
