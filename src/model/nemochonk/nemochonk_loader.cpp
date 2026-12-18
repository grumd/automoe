#include "model/nemochonk/nemochonk_loader.h"

#include "model/nemochonk/nemochonk.h"
#include "model/nemochonk/nemochonk_config.h"
#include "model/nemochonk/nemochonk_weights.h"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

namespace am {

namespace {

Status validate_mtp_draft(const GgufModel& target, const NemochonkConfig& tc, const GgufModel& draft) {
    NemochonkConfig dc;
    AM_TRY(dc, NemochonkConfig::from_gguf(draft));
    if (!dc.has_mtp)
        return make_error("--draft-model: the draft GGUF has no MTP block (nextn_predict_layers is 0)");
    if (dc.n_layer != tc.n_layer)
        return make_error("--draft-model: the draft has {} trunk layers, the target has {}", dc.n_layer, tc.n_layer);
    const auto mismatch = [&](const char* what, auto a, auto b) -> Status {
        if (a == b)
            return {};
        return make_error("--draft-model: the draft's {} ({}) differs from the target's ({})", what, a, b);
    };
    AM_CHECK(mismatch("embedding length", dc.n_embd, tc.n_embd));
    AM_CHECK(mismatch("vocabulary", dc.n_vocab, tc.n_vocab));
    AM_CHECK(mismatch("context length", dc.n_ctx_train, tc.n_ctx_train));
    AM_CHECK(mismatch("RMS epsilon", dc.rms_eps, tc.rms_eps));
    AM_CHECK(mismatch("indexer LayerNorm epsilon", dc.index_norm_eps, tc.index_norm_eps));
    AM_CHECK(mismatch("residual stream count", dc.n_stream, tc.n_stream));
    AM_CHECK(mismatch("attention head count", dc.n_head, tc.n_head));
    AM_CHECK(mismatch("attention KV head count", dc.n_head_kv, tc.n_head_kv));
    AM_CHECK(mismatch("attention head dim", dc.head_dim, tc.head_dim));
    AM_CHECK(mismatch("indexer head count", dc.index_n_head, tc.index_n_head));
    AM_CHECK(mismatch("indexer head dim", dc.index_head_dim, tc.index_head_dim));
    AM_CHECK(mismatch("indexer top-k", dc.index_top_k, tc.index_top_k));
    AM_CHECK(mismatch("GDP conv width", dc.ssm_conv_kernel, tc.ssm_conv_kernel));
    AM_CHECK(mismatch("GDP inner size", dc.ssm_inner, tc.ssm_inner));
    AM_CHECK(mismatch("GDP state size", dc.ssm_state, tc.ssm_state));
    AM_CHECK(mismatch("GDP time-step rank", dc.ssm_n_v_head, tc.ssm_n_v_head));
    AM_CHECK(mismatch("GDP group count", dc.ssm_n_k_head, tc.ssm_n_k_head));
    AM_CHECK(mismatch("expert count", dc.n_expert, tc.n_expert));
    AM_CHECK(mismatch("expert used count", dc.n_expert_used, tc.n_expert_used));
    AM_CHECK(mismatch("expert shared count", dc.n_expert_shared, tc.n_expert_shared));
    AM_CHECK(mismatch("dense FFN width", dc.dense_ffn, tc.dense_ffn));
    AM_CHECK(mismatch("expert FFN width", dc.expert_ffn, tc.expert_ffn));
    AM_CHECK(mismatch("MoE latent size", dc.moe_latent, tc.moe_latent));
    AM_CHECK(mismatch("expert scale", dc.expert_scale, tc.expert_scale));
    const auto bias_name = [](kernels::RouterBiasSpace space) {
        return space == kernels::RouterBiasSpace::Score ? "score" : "logit";
    };
    AM_CHECK(mismatch("router bias space", bias_name(dc.router_bias_space), bias_name(tc.router_bias_space)));

    // The draft shares the target's embedding table, LM head and tokenizer. The MTP-only file may omit the
    // embedding/head tensors or carry copies; when present they must match the target's shape and type.
    for (std::string_view name : {"token_embd.weight", "output.weight"}) {
        const TensorInfo* dt = draft.tensor(name);
        if (dt == nullptr)
            continue;
        const TensorInfo* tt = target.tensor(name);
        if (tt == nullptr)
            return make_error("--draft-model: the draft carries '{}', but the target has no such tensor", name);
        const auto shape = [](const TensorInfo& t) {
            std::string s = "[";
            for (int i = 0; i < t.n_dims; ++i)
                s += std::format("{}{}", i ? ", " : "", t.ne[size_t(i)]);
            return s + "]";
        };
        if (dt->ne != tt->ne || dt->type != tt->type)
            return make_error("--draft-model: the draft's '{}' ({}, {}) differs from the target's ({}, {})", name,
                              quant_info(dt->type)->name, shape(*dt), quant_info(tt->type)->name, shape(*tt));
    }
    AM_TRY(std::vector<std::string> target_tokens, target.strs("tokenizer.ggml.tokens"));
    AM_TRY(std::vector<std::string> draft_tokens, draft.strs("tokenizer.ggml.tokens"));
    if (target_tokens != draft_tokens) {
        size_t at = 0;
        while (at < target_tokens.size() && at < draft_tokens.size() && target_tokens[at] == draft_tokens[at])
            ++at;
        return make_error("--draft-model: the draft tokenizer differs from the target's ({} vs {} tokens, first "
                          "difference at {})",
                          draft_tokens.size(), target_tokens.size(), at);
    }

    NemochonkWeights w;
    AM_TRY(auto draft_dense, bind_nemochonk_weights(draft, dc, w, /*load_mtp=*/true, /*draft_only=*/true));
    (void)draft_dense;
    return {};
}

class NemochonkLoader final : public ModelLoader {
public:
    std::string_view arch() const override { return "nemochonk"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        if (req.devices.empty() || req.devices.size() > 2)
            return make_error("nemochonk: expected 1 or 2 GPUs, got {}", req.devices.size());

        const DraftConfig* want_mtp = nullptr;
        for (const DraftConfig& d : req.drafts) {
            if (d.kind == "mtp")
                want_mtp = &d;
            else
                return make_error("--spec {}: not a drafter of the {} family (mtp)", d.kind, arch());
        }
        if (want_mtp != nullptr) {
            if (want_mtp->n_max < 1 || want_mtp->n_max > 3)
                return make_error("--spec-mtp-n-max {}: expected an integer in [1, 3]", want_mtp->n_max);
            if (!(want_mtp->p_min >= 0.0f && want_mtp->p_min <= 1.0f))
                return make_error("--spec-mtp-p-min {}: expected a float in [0, 1]", want_mtp->p_min);
        }

        // All family/config/draft checks happen before any weight is uploaded.
        NemochonkConfig tc;
        AM_TRY(tc, NemochonkConfig::from_gguf(gguf));
        if (tc.has_mtp && !has_target_layout(gguf))
            return make_error("nemochonk: {} is an MTP-only draft GGUF; load it with --draft-model alongside a text "
                              "target model",
                              gguf.files().front());
        if (want_mtp != nullptr && tc.has_mtp && want_mtp->model != nullptr)
            return make_error("--spec mtp: the target already carries an inline MTP block; do not also pass "
                              "--draft-model (conflicting MTP packaging)");
        if (want_mtp != nullptr && !tc.has_mtp && want_mtp->model == nullptr)
            return make_error("--spec mtp: the target GGUF has no MTP block; load an inline-MTP GGUF or pass "
                              "--draft-model PATH");
        if (want_mtp != nullptr && want_mtp->model != nullptr)
            AM_CHECK(validate_mtp_draft(gguf, tc, *want_mtp->model));

        if (want_mtp != nullptr) {
            // Validate the MTP tensors of an inline/companion block before upload.
            if (tc.has_mtp) {
                NemochonkWeights probe;
                AM_TRY(auto probe_dense,
                       bind_nemochonk_weights(gguf, tc, probe, /*load_mtp=*/true, /*draft_only=*/false));
                (void)probe_dense;
            }
            // The drafter itself is wired in the MTP phase; fail clearly instead of silently ignoring --spec mtp.
            return make_error("--spec mtp: the nemochonk MTP drafter is not available yet");
        }

        const int tp_size = int(req.devices.size());
        if (tp_size != 1)
            return make_error("nemochonk: tensor parallelism (--gpus {}) is not supported yet", tp_size);
        AM_TRY(Nemochonk m,
               Nemochonk::load(gguf, req.devices[0], 0, 1, /*load_mtp=*/false, req.page_tokens, req.kv_type));
        LoadedModel out;
        out.ranks.push_back(std::make_unique<Nemochonk>(std::move(m)));
        return out;
    }
};

} // namespace

const ModelLoader& nemochonk_loader() {
    static const NemochonkLoader loader;
    return loader;
}

} // namespace am
