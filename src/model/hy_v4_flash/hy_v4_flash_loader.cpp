#include "model/hy_v4_flash/hy_v4_flash_loader.h"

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
        if (!req.drafts.empty())
            return make_error("--spec {}: hy_v4_flash has no drafters of its own yet (only the engine's ngram)",
                              req.drafts.front().kind);
        const int tp_size = int(req.devices.size());
        if (req.devices.empty() || req.devices.size() > 2)
            return make_error("hy_v4_flash: expected 1 or 2 GPUs, got {}", req.devices.size());
        for (int r = 0; r < tp_size; ++r)
            for (int s = 0; s < r; ++s)
                if (req.devices[size_t(r)] == req.devices[size_t(s)])
                    return make_error("hy_v4_flash: duplicate device ordinal {} in --gpus", req.devices[size_t(r)]);

        AM_TRY(const HyV4FlashConfig tc, HyV4FlashConfig::from_gguf(gguf));
        AM_CHECK(validate_hy_v4_flash_tp_config(tc, tp_size));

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
