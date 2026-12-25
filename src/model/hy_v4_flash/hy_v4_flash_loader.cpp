#include "model/hy_v4_flash/hy_v4_flash_loader.h"

#include "model/hy_v4_flash/dfly_config.h"
#include "model/hy_v4_flash/dfly_drafter.h"
#include "model/hy_v4_flash/hy_v4_flash.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"

#include <memory>
#include <string_view>
#include <vector>

namespace am {

namespace {

class HyV4FlashLoader final : public ModelLoader {
public:
    std::string_view arch() const override { return "hy_v4_flash"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        const DraftConfig* want_dfly = nullptr;
        for (const DraftConfig& d : req.drafts) {
            if (d.kind == "dfly")
                want_dfly = &d;
            else
                return make_error("--spec {}: not a drafter of the {} family (dfly)", d.kind, arch());
        }
        for (const DraftConfig& d : req.drafts)
            if (d.model != nullptr)
                return make_error("a separate standalone draft model is not used with hy_v4_flash (pass a DFly "
                                  "companion GGUF via --model)");

        const int tp_size = int(req.devices.size());
        if (req.devices.empty() || req.devices.size() > 2)
            return make_error("hy_v4_flash: expected 1 or 2 GPUs, got {}", req.devices.size());
        for (int r = 0; r < tp_size; ++r)
            for (int s = 0; s < r; ++s)
                if (req.devices[size_t(r)] == req.devices[size_t(s)])
                    return make_error("hy_v4_flash: duplicate device ordinal {} in --gpus", req.devices[size_t(r)]);

        AM_TRY(const HyV4FlashConfig tc, HyV4FlashConfig::from_gguf(gguf));
        AM_CHECK(validate_hy_v4_flash_tp_config(tc, tp_size));

        // Fail fast before uploading target weights if --spec dfly is requested without valid DFly metadata.
        if (want_dfly != nullptr) {
            AM_TRY(const DflyConfig dc, DflyConfig::from_gguf(gguf, tc));
            AM_CHECK(validate_dfly_tp_config(dc, tc, tp_size));
        }

        std::vector<std::unique_ptr<HyV4Flash>> ranks;
        ranks.reserve(size_t(tp_size));
        for (int r = 0; r < tp_size; ++r) {
            AM_TRY(HyV4Flash m,
                   HyV4Flash::load(gguf, req.devices[size_t(r)], req.page_tokens, req.kv_type, r, tp_size));
            ranks.push_back(std::make_unique<HyV4Flash>(std::move(m)));
        }
        if (tp_size > 1 && tc.n_engram_modules() > 0) {
            for (int r = 1; r < tp_size; ++r)
                AM_CHECK(ranks[size_t(r)]->read_step_inputs_from(*ranks[0]));
        }

        LoadedModel out;
        if (want_dfly != nullptr) {
            std::vector<HyV4Flash*> raw_ranks;
            raw_ranks.reserve(ranks.size());
            for (const std::unique_ptr<HyV4Flash>& m : ranks)
                raw_ranks.push_back(m.get());
            AM_TRY(std::unique_ptr<DflyDrafter> drafter,
                   DflyDrafter::create(gguf, *want_dfly, raw_ranks, req.devices));
            out.drafters.push_back(std::move(drafter));
        }
        out.ranks.reserve(ranks.size());
        for (std::unique_ptr<HyV4Flash>& m : ranks)
            out.ranks.push_back(std::move(m));
        return out;
    }
};

} // namespace

const ModelLoader& hy_v4_flash_loader() {
    static const HyV4FlashLoader loader;
    return loader;
}

} // namespace am
