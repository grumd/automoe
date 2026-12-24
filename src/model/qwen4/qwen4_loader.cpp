#include "model/qwen4/qwen4_loader.h"

#include "model/qwen4/dflash_drafter.h"
#include "model/qwen4/mtp_draft.h"
#include "model/qwen4/qwen4.h"

#include <utility>
#include <vector>

namespace am {

namespace {

class Qwen4Loader final : public ModelLoader {
public:
    std::string_view arch() const override { return "qwen4exp"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        const DraftConfig* want_mtp = nullptr;
        const DraftConfig* want_dflash = nullptr;
        for (const DraftConfig& d : req.drafts) {
            if (d.kind == "mtp")
                want_mtp = &d;
            else if (d.kind == "dflash")
                want_dflash = &d;
            else
                return make_error("--spec {}: not a drafter of the {} family (mtp, dflash)", d.kind, arch());
        }
        // Misuse fails before any weight is uploaded; a misplaced draft model before the MTP block check.
        for (const DraftConfig& d : req.drafts)
            if (d.model != nullptr && &d != want_dflash)
                return make_error("a separate draft model is only valid with --spec dflash");
        if (want_dflash != nullptr && want_dflash->model == nullptr)
            return make_error("--spec dflash requires a DFlash2 GGUF passed via --model");
        if (want_dflash != nullptr && want_mtp != nullptr)
            return make_error("--spec dflash cannot be combined with mtp or ngram");
        if (want_dflash != nullptr && want_dflash->n_max > 7)
            return make_error("--spec-dflash-n-max {}: expected an integer in [1, 7]", want_dflash->n_max);

        const int tp_size = int(req.devices.size());
        std::vector<std::unique_ptr<Qwen4>> ranks;
        ranks.reserve(req.devices.size());
        for (int r = 0; r < tp_size; ++r) {
            AM_TRY(Qwen4 q, Qwen4::load(gguf, req.devices[size_t(r)], r, tp_size, want_mtp != nullptr,
                                        req.page_tokens, req.kv_type));
            ranks.push_back(std::make_unique<Qwen4>(std::move(q)));
        }
        for (int r = 1; r < tp_size; ++r)
            AM_CHECK(ranks[size_t(r)]->read_step_inputs_from(*ranks[0]));
        LoadedModel out;
        if (want_mtp != nullptr) {
            std::vector<MtpDraft::Rank> views;
            for (int r = 0; r < tp_size; ++r)
                views.push_back({.model = ranks[size_t(r)].get(), .device = req.devices[size_t(r)]});
            AM_TRY(std::unique_ptr<MtpDraft> d, MtpDraft::create(std::move(views), *want_mtp));
            out.drafters.push_back(std::move(d));
        }
        if (want_dflash != nullptr) {
            Qwen4* peer = tp_size > 1 ? ranks[1].get() : nullptr;
            AM_TRY(std::unique_ptr<DflashDrafter> d,
                   DflashDrafter::create(gguf, *want_dflash, *ranks[0], peer, req.devices[0]));
            out.drafters.push_back(std::move(d));
        }
        out.ranks.reserve(ranks.size());
        for (std::unique_ptr<Qwen4>& q : ranks)
            out.ranks.push_back(std::move(q));
        return out;
    }
};

} // namespace

const ModelLoader& qwen4_loader() {
    static const Qwen4Loader loader;
    return loader;
}

} // namespace am
