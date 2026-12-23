#include "model/nemochonk/nemochonk_loader.h"

#include "model/nemochonk/mtp_draft.h"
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
    AM_CHECK(validate_nemochonk_mtp_config(tc, dc));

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
        if (dt->ne != tt->ne || (name != "output.weight" && dt->type != tt->type))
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
    AM_TRY(auto draft_dense, bind_nemochonk_mtp_weights(draft, dc, w));
    (void)draft_dense;
    return {};
}

class NemochonkLoader final : public ModelLoader {
public:
    std::string_view arch() const override { return "nemochonk"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        const int tp_size = int(req.devices.size());
        if (req.devices.empty() || req.devices.size() > 2)
            return make_error("nemochonk: expected 1 or 2 GPUs, got {}", req.devices.size());
        for (int r = 0; r < tp_size; ++r)
            for (int s = 0; s < r; ++s)
                if (req.devices[size_t(r)] == req.devices[size_t(s)])
                    return make_error("nemochonk: duplicate device ordinal {} in --gpus", req.devices[size_t(r)]);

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
        AM_CHECK(validate_nemochonk_tp_config(tc, tp_size));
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

        if (want_mtp != nullptr && tc.has_mtp) {
            // Validate the MTP tensors of an inline/companion block before upload.
            NemochonkWeights probe;
            AM_TRY(auto probe_dense, bind_nemochonk_weights(gguf, tc, probe, /*load_mtp=*/true));
            (void)probe_dense;
        }

        const GgufModel* mtp_draft = want_mtp != nullptr && want_mtp->model != nullptr ? want_mtp->model : nullptr;
        std::vector<std::unique_ptr<Nemochonk>> ranks;
        ranks.reserve(size_t(tp_size));
        for (int r = 0; r < tp_size; ++r) {
            AM_TRY(Nemochonk m, Nemochonk::load(gguf, req.devices[size_t(r)], r, tp_size, /*load_mtp=*/want_mtp != nullptr,
                                                req.page_tokens, req.kv_type, mtp_draft));
            ranks.push_back(std::make_unique<Nemochonk>(std::move(m)));
        }
        LoadedModel out;
        if (want_mtp != nullptr) {
            std::vector<nemochonk::MtpDraft::Rank> views;
            views.reserve(size_t(tp_size));
            for (int r = 0; r < tp_size; ++r)
                views.push_back({.model = ranks[size_t(r)].get(), .device = req.devices[size_t(r)]});
            AM_TRY(std::unique_ptr<nemochonk::MtpDraft> d, nemochonk::MtpDraft::create(std::move(views), *want_mtp));
            out.drafters.push_back(std::move(d));
        }
        out.ranks.reserve(ranks.size());
        for (std::unique_ptr<Nemochonk>& m : ranks)
            out.ranks.push_back(std::move(m));
        return out;
    }
};

} // namespace

const ModelLoader& nemochonk_loader() {
    static const NemochonkLoader loader;
    return loader;
}

} // namespace am
