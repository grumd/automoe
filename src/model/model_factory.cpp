#include "model/model_factory.h"

#include "model/qwen4/qwen4.h"

#include <utility>

namespace am {

Result<std::unique_ptr<Model>> load_model(const GgufModel& model, int device, int tp_rank, int tp_size,
                                          const ModelLoadOptions& opts) {
    if (model.arch() == "qwen4exp") {
        AM_TRY(Qwen4 q, Qwen4::load(model, device, tp_rank, tp_size, opts.load_mtp, opts.page_tokens, opts.kv_type));
        return std::unique_ptr<Model>(std::make_unique<Qwen4>(std::move(q)));
    }
    return make_error("{}: unsupported architecture '{}'", model.files().front(), model.arch());
}

} // namespace am
