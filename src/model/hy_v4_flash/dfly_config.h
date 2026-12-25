#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"

#include <algorithm>
#include <vector>

namespace am {

// Parsed and validated hy_v4_flash.dfly.* configuration for the checkpoint-native DFly2.1 drafter.
struct DflyConfig {
    int n_layer = 0;       // hy_v4_flash.dfly.block_count (>= 1, e.g. 5)
    int block_size = 0;    // hy_v4_flash.dfly.block_size (>= 2, e.g. 8)
    int mask_token_id = 0; // hy_v4_flash.dfly.mask_token_id in [0, target.n_vocab)
    int n_ff = 0;          // hy_v4_flash.dfly.feed_forward_length (>= 1, e.g. 9216)
    float rms_eps = 0.0f;  // hy_v4_flash.dfly.rms_norm_eps (default: target.rms_eps)

    std::vector<int> target_kv_layers;    // length n_layer: distinct non-SWA sparse layers in [0, target.n_layer)
    std::vector<int> target_index_layers; // length n_layer: layers in [0, target.n_layer) with has_indexer
    int target_index_top_k = 0;           // default: target.indexer_top_k

    bool sample_from_anchor = true; // true -> slot_offset=0, width=n_steps; false -> slot_offset=1, width=n_steps+1
    bool fuse012 = true;            // hy_v4_flash.dfly.mtp_fusion: "fuse012" (default) or "slot0"

    // Logit correction head (optional)
    bool lc_enabled = false;
    int lc_rank = 0;
    int lc_intermediate = 0;
    int lc_num_slots = 0;

    // Confidence head for early draft stopping (optional)
    bool conf_enabled = false;
    bool conf_with_lc = false;

    int slot_offset() const { return sample_from_anchor ? 0 : 1; }
    int max_block_drafts() const {
        int cap = sample_from_anchor ? block_size : block_size - 1;
        if (lc_enabled && lc_num_slots > 0)
            cap = std::min(cap, lc_num_slots);
        return cap;
    }
    int n_head_of(const HyV4FlashConfig& target, int dfly_layer) const {
        return target.layers[size_t(target_kv_layers[size_t(dfly_layer)])].n_head;
    }

    static bool present_in(const GgufModel& model);
    static Result<DflyConfig> from_gguf(const GgufModel& model, const HyV4FlashConfig& target);
};

// Validates that DFly2.1 shardable dimensions split evenly across `tp_size` ranks (1 or 2).
Status validate_dfly_tp_config(const DflyConfig& dc, const HyV4FlashConfig& target, int tp_size);

} // namespace am
