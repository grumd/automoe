#include "model/qwen4/qwen4_loader.h"

#include "model/qwen4/qwen4.h"

#include <utility>

namespace am {

namespace {

class Qwen4Loader final : public ModelLoader {
public:
    std::string_view arch() const override { return "qwen4exp"; }

    Result<std::unique_ptr<Model>> load(const GgufModel& gguf, const LoadRequest& req) const override {
        AM_TRY(Qwen4 q, Qwen4::load(gguf, req.device, req.tp_rank, req.tp_size, req.load_mtp, req.page_tokens,
                                    req.kv_type));
        return std::unique_ptr<Model>(std::make_unique<Qwen4>(std::move(q)));
    }
};

} // namespace

const ModelLoader& qwen4_loader() {
    static const Qwen4Loader loader;
    return loader;
}

} // namespace am
