#include "model/hy_v4_flash/hy_v4_flash_loader.h"

#include "model/hy_v4_flash/hy_v4_flash.h"

#include <memory>
#include <string_view>

namespace am {

namespace {

class HyV4FlashLoader final : public ModelLoader {
public:
    std::string_view arch() const override { return "hy_v4_flash"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        if (!req.drafts.empty())
            return make_error("--spec {}: hy_v4_flash has no drafters of its own yet (only the engine's ngram)",
                              req.drafts.front().kind);
        if (req.devices.size() != 1)
            return make_error("hy_v4_flash runs on one GPU: tensor parallelism (--tp {}) is not supported yet",
                              req.devices.size());
        AM_TRY(HyV4Flash m, HyV4Flash::load(gguf, req.devices[0], req.page_tokens, req.kv_type));
        LoadedModel out;
        out.ranks.push_back(std::make_unique<HyV4Flash>(std::move(m)));
        return out;
    }
};

} // namespace

const ModelLoader& hy_v4_flash_loader() {
    static const HyV4FlashLoader loader;
    return loader;
}

} // namespace am
