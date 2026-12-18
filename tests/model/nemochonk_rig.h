#pragma once

// A NemoChonk model driven directly (no engine): the model on GPU 0, its packed experts pinned and cached, one
// raw-only sparse-MQA KV pool and one sequence's GDP state/conv slot.

#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/nemochonk/nemochonk.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/state_slots.h"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace am::test {

struct NemochonkRig {
    std::optional<GgufModel> gguf;
    std::optional<Nemochonk> model;
    std::optional<ExpertStore> store;
    std::optional<MoeExecutor> moe;
    std::optional<KvPool> kv;
    std::optional<StateSlots> states;
    std::optional<gpu::Stream> stream;
    std::vector<int32_t> pages;
    std::array<std::span<const int32_t>, 1> tables{};
    int slot = 0;

    // `max_tokens` per step, `max_context` cells, `max_logit_rows` logits per step; the expert cache at
    // `cache_bytes` (0 = its floor).
    static std::unique_ptr<NemochonkRig> create(const std::string& path, int max_tokens, int64_t max_context,
                                                int max_logit_rows, size_t cache_bytes = 0,
                                                KvType kv_type = KvType::F16, int page_tokens = 64) {
        auto r = std::make_unique<NemochonkRig>();
        gpu::set_device(0);
        must(kernels::init());
        r->gguf.emplace(must(GgufModel::open(std::vector<std::string>{path})));
        r->model.emplace(must(Nemochonk::load(*r->gguf, 0, 0, 1, /*load_mtp=*/false, page_tokens, kv_type)));
        Nemochonk& m = *r->model;
        if (!m.moe_layers().empty()) {
            r->store.emplace(must(ExpertStore::load(m.moe_layers(), detect_cpu(), default_ram_budget())));
            const size_t cache = cache_bytes > 0 ? cache_bytes : MoeExecutor::cache_floor_bytes(*r->store);
            r->moe.emplace(must(MoeExecutor::create(*r->store, 0, max_tokens, cache)));
        }
        const int64_t context = (max_context + page_tokens - 1) / page_tokens * page_tokens;
        const int n_pages = int(context / page_tokens);
        r->kv.emplace(must(KvPool::create(0, m.config().kv_geometry(page_tokens, m.has_mtp(), kv_type), n_pages)));
        r->pages.reserve(size_t(n_pages));
        for (int i = 0; i < n_pages; ++i)
            r->pages.push_back(r->kv->allocate());
        r->tables[0] = r->pages;
        r->states.emplace(must(StateSlots::create(0, m.config().state_layout(), 2)));
        r->slot = r->states->allocate();
        r->stream.emplace(must(gpu::Stream::create(0)));
        must(m.reserve({.max_tokens = max_tokens,
                        .max_seqs = 1,
                        .max_context = context,
                        .max_logit_rows = max_logit_rows,
                        .page_tokens = page_tokens}));
        r->states->reset(r->slot, *r->stream);
        r->stream->sync();
        return r;
    }

    KvPageTables page_tables() const { return std::span(tables.data(), 1); }

    void reset_state() {
        states->reset(slot, *stream);
        stream->sync();
    }

    // One sequence's chunk: tokens [first, first + n) of `tokens` at cells [first, first + n).
    StepPlan plan(std::span<const int32_t> tokens, int64_t first, int64_t n, bool all_logits) const {
        StepPlan p;
        p.tokens = tokens.subspan(size_t(first), size_t(n));
        p.seqs = {{.state_slot = slot,
                   .first_token = 0,
                   .n_tokens = int(n),
                   .start_pos = first,
                   .start_tok = first,
                   .kv_pages = page_tables()}};
        p.all_logits = all_logits;
        return p;
    }

    ModelRuntime rt(VerifyScratch* scratch = nullptr) {
        return {.moe = moe ? &*moe : nullptr, .kv = std::span(&*kv, 1), .states = &*states, .verify_scratch = scratch};
    }
};

} // namespace am::test
