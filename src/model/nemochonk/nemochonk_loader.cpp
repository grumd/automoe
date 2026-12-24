#include "model/nemochonk/nemochonk_loader.h"

#include "model/nemochonk/mtp_draft.h"
#include "model/nemochonk/nemochonk.h"
#include "model/nemochonk/nemochonk_config.h"
#include "model/nemochonk/nemochonk_weights.h"

#include <memory>
#include <string_view>
#include <vector>

namespace am {

namespace {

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
            if (want_mtp->model != nullptr)
                return make_error("--spec mtp: pass an MTP companion GGUF via --model alongside the target model");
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
            return make_error("nemochonk: {} is an MTP-only GGUF; pass it via --model alongside a target model",
                              gguf.files().front());
        if (want_mtp != nullptr && !tc.has_mtp)
            return make_error("--spec mtp: the model has no MTP block; load an inline-MTP GGUF or add an MTP "
                              "companion via --model");

        if (want_mtp != nullptr) {
            // Validate the MTP tensors before upload.
            NemochonkWeights probe;
            AM_TRY(auto probe_dense, bind_nemochonk_weights(gguf, tc, probe, /*load_mtp=*/true));
            (void)probe_dense;
        }

        std::vector<std::unique_ptr<Nemochonk>> ranks;
        ranks.reserve(size_t(tp_size));
        for (int r = 0; r < tp_size; ++r) {
            AM_TRY(Nemochonk m, Nemochonk::load(gguf, req.devices[size_t(r)], r, tp_size, /*load_mtp=*/want_mtp != nullptr,
                                                req.page_tokens, req.kv_type));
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
