#include "model/hy_v4_flash/dfly_config.h"

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>

namespace am {

namespace {

std::string dfly_key(std::string_view name) {
    return std::format("hy_v4_flash.dfly.{}", name);
}

Result<int> checked_int(std::string_view k, int64_t v, int64_t min) {
    if (v < min || v > std::numeric_limits<int>::max())
        return make_error("{} is {}, expected at least {}", k, v, min);
    return int(v);
}

Result<int> get_int(const GgufModel& m, std::string_view name, int64_t min) {
    const std::string k = dfly_key(name);
    AM_TRY(int64_t v, m.i64(k));
    return checked_int(k, v, min);
}

Result<int> get_int_or(const GgufModel& m, std::string_view name, int64_t def, int64_t min) {
    const std::string k = dfly_key(name);
    if (!m.has(k))
        return int(def);
    AM_TRY(int64_t v, m.i64(k));
    return checked_int(k, v, min);
}

Result<float> get_positive_float_or(const GgufModel& m, std::string_view name, float def) {
    const std::string k = dfly_key(name);
    if (!m.has(k))
        return def;
    AM_TRY(double v, m.f64(k));
    if (!(v > 0.0) || !std::isfinite(v))
        return make_error("{} is {}, expected a positive finite value", k, v);
    return float(v);
}

Result<bool> get_bool_or(const GgufModel& m, std::string_view name, bool def) {
    const std::string k = dfly_key(name);
    if (!m.has(k))
        return def;
    return m.boolean(k);
}

} // namespace

bool DflyConfig::present_in(const GgufModel& model) {
    return model.has(dfly_key("block_count"));
}

Result<DflyConfig> DflyConfig::from_gguf(const GgufModel& m, const HyV4FlashConfig& target) {
    if (!present_in(m))
        return make_error("dfly: model does not contain hy_v4_flash.dfly.* metadata (pass a GGUF with DFly2.1 "
                          "weights or a DFly companion GGUF)");

    DflyConfig dc;
    AM_TRY(dc.n_layer, get_int(m, "block_count", 1));
    AM_TRY(dc.block_size, get_int(m, "block_size", 2));
    AM_TRY(dc.mask_token_id, get_int(m, "mask_token_id", 0));
    if (dc.mask_token_id >= target.n_vocab)
        return make_error("{} is {}, expected in [0, {})", dfly_key("mask_token_id"), dc.mask_token_id, target.n_vocab);
    AM_TRY(dc.n_ff, get_int(m, "feed_forward_length", 1));
    AM_TRY(dc.rms_eps, get_positive_float_or(m, "rms_norm_eps", target.rms_eps));

    // target_kv_layers: distinct non-SWA sparse layers in [0, target.n_layer)
    {
        const std::string k = dfly_key("target_kv_layers");
        AM_TRY(std::vector<int64_t> raw, m.ints(k));
        if (raw.size() != size_t(dc.n_layer))
            return make_error("{} has {} entries, expected {} ({})", k, raw.size(), dc.n_layer,
                              dfly_key("block_count"));
        std::unordered_set<int> seen;
        dc.target_kv_layers.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] < 0 || raw[i] >= target.n_layer)
                return make_error("{}[{}] is {}, expected in [0, {})", k, i, raw[i], target.n_layer);
            const int il = int(raw[i]);
            if (target.layers[size_t(il)].is_swa)
                return make_error("{}[{}] = {} is a sliding-window layer, expected a non-SWA sparse layer", k, i, il);
            if (!seen.insert(il).second)
                return make_error("{} contains duplicate layer {}", k, il);
            dc.target_kv_layers.push_back(il);
        }
    }

    // target_index_layers: layers in [0, target.n_layer) with has_indexer
    {
        const std::string k = dfly_key("target_index_layers");
        AM_TRY(std::vector<int64_t> raw, m.ints(k));
        if (raw.size() != size_t(dc.n_layer))
            return make_error("{} has {} entries, expected {} ({})", k, raw.size(), dc.n_layer,
                              dfly_key("block_count"));
        dc.target_index_layers.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] < 0 || raw[i] >= target.n_layer)
                return make_error("{}[{}] is {}, expected in [0, {})", k, i, raw[i], target.n_layer);
            const int il = int(raw[i]);
            if (!target.layers[size_t(il)].has_indexer)
                return make_error("{}[{}] = {} does not have a sparse indexer", k, i, il);
            dc.target_index_layers.push_back(il);
        }
    }

    AM_TRY(dc.target_index_top_k, get_int_or(m, "target_index_top_k", target.indexer_top_k, 1));
    if (dc.target_index_top_k > target.indexer_top_k)
        return make_error("{} is {}, which exceeds the target's attention.indexer.top_k ({})",
                          dfly_key("target_index_top_k"), dc.target_index_top_k, target.indexer_top_k);

    AM_TRY(dc.sample_from_anchor, get_bool_or(m, "sample_from_anchor", true));

    if (const std::string k = dfly_key("mtp_fusion"); m.has(k)) {
        AM_TRY(std::string_view mode, m.str(k));
        if (mode == "fuse012")
            dc.fuse012 = true;
        else if (mode == "slot0")
            dc.fuse012 = false;
        else
            return make_error("{} is '{}', expected 'fuse012' or 'slot0'", k, mode);
    }

    AM_TRY(dc.lc_enabled, get_bool_or(m, "logit_correction.enabled", false));
    if (dc.lc_enabled) {
        AM_TRY(dc.lc_rank, get_int(m, "logit_correction.rank", 1));
        AM_TRY(dc.lc_intermediate, get_int(m, "logit_correction.intermediate_size", 1));
        AM_TRY(dc.lc_num_slots, get_int(m, "logit_correction.num_slots", 1));
    }

    AM_TRY(dc.conf_enabled, get_bool_or(m, "confidence_head.enabled", false));
    if (dc.conf_enabled) {
        AM_TRY(dc.conf_with_lc, get_bool_or(m, "confidence_head.with_lc", false));
        if (dc.conf_with_lc && !dc.lc_enabled)
            return make_error("{} is true, which requires {} to be true", dfly_key("confidence_head.with_lc"),
                              dfly_key("logit_correction.enabled"));
    }

    if (dc.max_block_drafts() < 1)
        return make_error("dfly: max_block_drafts is {} (block_size {})", dc.max_block_drafts(), dc.block_size);

    return dc;
}

Status validate_dfly_tp_config(const DflyConfig& dc, const HyV4FlashConfig& target, int tp_size) {
    if (tp_size == 1)
        return {};
    if (tp_size < 1 || tp_size > 2)
        return make_error("dfly: tensor parallelism supports tp_size 1 or 2, got {}", tp_size);
    for (int i = 0; i < dc.n_layer; ++i) {
        const int n_head = dc.n_head_of(target, i);
        if (n_head % tp_size != 0)
            return make_error("dfly: tensor parallelism (tp_size {}) requires layer {} head count {} to be divisible "
                              "by {}",
                              tp_size, i, n_head, tp_size);
    }
    if (dc.n_ff % tp_size != 0)
        return make_error("dfly: tensor parallelism (tp_size {}) requires feed_forward_length {} to be divisible by {}",
                          tp_size, dc.n_ff, tp_size);
    if (dc.lc_enabled && dc.lc_intermediate % tp_size != 0)
        return make_error("dfly: tensor parallelism (tp_size {}) requires logit_correction.intermediate_size {} to be "
                          "divisible by {}",
                          tp_size, dc.lc_intermediate, tp_size);
    return {};
}

} // namespace am
