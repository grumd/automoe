#pragma once

// A Gemma 4 model driven directly (no engine): the model on GPU 0, its experts pinned and cached, one KV pool per
// page table and one sequence's pages covering `max_context` cells in each.

#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/gemma4/gemma4.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace am::test {

struct Gemma4Rig {
    std::optional<GgufModel> gguf;
    std::optional<Gemma4> model;
    std::optional<ExpertStore> store;
    std::optional<MoeExecutor> moe;
    std::vector<KvPool> kv;
    std::vector<std::vector<int32_t>> pages; // per table
    std::array<std::span<const int32_t>, 2> tables{};
    ModelRuntime rt;

    // `max_tokens` per step, `max_context` cells, `max_logit_rows` logits per step; the expert cache at
    // `cache_bytes` (0 = its floor, so every step also runs through evictions).
    static std::unique_ptr<Gemma4Rig> create(const std::string& path, int max_tokens, int64_t max_context,
                                             int max_logit_rows, size_t cache_bytes = 0) {
        auto r = std::make_unique<Gemma4Rig>();
        gpu::set_device(0);
        must(kernels::init());
        r->gguf.emplace(must(GgufModel::open(std::vector<std::string>{path})));
        r->model.emplace(must(Gemma4::load(*r->gguf, 0)));
        r->store.emplace(must(ExpertStore::load(r->model->moe_layers(), detect_cpu(), default_ram_budget())));
        const size_t cache = cache_bytes > 0 ? cache_bytes : MoeExecutor::cache_floor_bytes(*r->store);
        r->moe.emplace(must(MoeExecutor::create(*r->store, 0, max_tokens, cache)));
        const KvLayout& layout = r->model->spec().kv;
        const int n_pages = int((max_context + 63) / 64);
        for (size_t t = 0; t < layout.size(); ++t) {
            r->kv.push_back(must(KvPool::create(0, layout[t], n_pages)));
            std::vector<int32_t> p;
            for (int i = 0; i < n_pages; ++i)
                p.push_back(r->kv.back().allocate());
            r->pages.push_back(std::move(p));
        }
        for (size_t t = 0; t < layout.size(); ++t)
            r->tables[t] = r->pages[t];
        must(r->model->reserve({.max_tokens = max_tokens,
                                .max_seqs = 1,
                                .max_context = max_context,
                                .max_logit_rows = max_logit_rows,
                                .page_tokens = 64}));
        r->rt = {.moe = &*r->moe, .kv = std::span(r->kv)};
        return r;
    }

    KvPageTables page_tables() const { return std::span(tables.data(), kv.size()); }

    // One sequence's chunk: tokens [first, first + n) of `tokens` at cells [first, first + n).
    StepPlan plan(std::span<const int32_t> tokens, int64_t first, int64_t n, bool all_logits) const {
        StepPlan p;
        p.tokens = tokens.subspan(size_t(first), size_t(n));
        p.seqs = {{.first_token = 0, .n_tokens = int(n), .start_pos = first, .kv_pages = page_tables()}};
        p.all_logits = all_logits;
        return p;
    }
};

} // namespace am::test
