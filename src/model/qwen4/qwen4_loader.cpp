#include "model/qwen4/qwen4_loader.h"

#include "model/qwen4/qwen4.h"

#include <utility>

namespace am {

namespace {

class Qwen4Loader final : public ModelLoader {
public:
    std::string_view arch() const override { return "qwen4exp"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        const int tp_size = int(req.devices.size());
        LoadedModel out;
        out.ranks.reserve(req.devices.size());
        for (int r = 0; r < tp_size; ++r) {
            AM_TRY(Qwen4 q,
                   Qwen4::load(gguf, req.devices[size_t(r)], r, tp_size, req.load_mtp, req.page_tokens, req.kv_type));
            out.ranks.push_back(std::make_unique<Qwen4>(std::move(q)));
        }
        return out;
    }
};

} // namespace

const ModelLoader& qwen4_loader() {
    static const Qwen4Loader loader;
    return loader;
}

} // namespace am
