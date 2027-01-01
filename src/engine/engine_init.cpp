#include "base/cpu.h"
#include "base/host_memory.h"
#include "engine/engine_internal.h"

#include <algorithm>
#include <format>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace am {

using namespace engine_detail;

namespace {

const DraftConfig* find_draft(std::span<const DraftConfig> drafts, std::string_view kind) {
    for (const DraftConfig& d : drafts)
        if (d.kind == kind)
            return &d;
    return nullptr;
}

} // namespace

Result<Engine> Engine::create(const GgufModel& model, const ModelLoader& loader, const EngineOptions& options) {
    const EngineOptions& o = options;
    if (o.max_seqs < 1 || o.max_chunk < 1 || o.concurrent_max_chunk < 1 || o.max_context < 0 || o.kv_step_tokens < 1 ||
        o.max_context > std::numeric_limits<int>::max() - kPageTokens || o.older_snapshot_spacing < 0)
        return make_error("Engine::create: invalid limits: {} sequences, {}-token chunks, {} max_context, {} kv_step",
                          o.max_seqs, o.max_chunk, o.max_context, o.kv_step_tokens);
    // Speculation is opt-in (--spec): one config per drafter kind.
    for (size_t i = 0; i < o.drafts.size(); ++i) {
        const DraftConfig& d = o.drafts[i];
        if (find_draft(std::span(o.drafts).first(i), d.kind) != nullptr)
            return make_error("--spec {}: listed twice", d.kind);
        if (d.n_max < 1)
            return make_error("--spec {}: {} drafts per round, expected at least 1", d.kind, d.n_max);
        if (d.p_min < 0.0f || d.p_min > 1.0f)
            return make_error("--spec {}: p_min {} is outside [0, 1]", d.kind, d.p_min);
    }
    const DraftConfig* want_ngram = find_draft(o.drafts, "ngram");
    // The family's loader validates its own kinds; the engine's n-gram drafter has no weights.
    if (want_ngram && want_ngram->model != nullptr)
        return make_error("a separate draft model is not valid with --spec ngram");
    AM_TRY(const std::vector<gpu::DeviceInfo> devices, gpu::list_devices());
    const std::vector<int> devs = o.devices.empty() ? std::vector<int>{o.device} : o.devices;
    if (devs.empty() || devs.size() > 2)
        return make_error("Engine::create: expected 1 or 2 GPUs, got {}", devs.size());
    if (devs.size() == 2 && devs[0] == devs[1])
        return make_error("Engine::create: duplicate device ordinal {}", devs[0]);
    for (int d : devs) {
        if (d < 0 || d >= int(devices.size()))
            return make_error("Engine::create: device {} doesn't exist ({} visible)", d, devices.size());
        gpu::set_device(d);
        AM_CHECK(kernels::init());
    }
    const int tp_size = int(devs.size());
    const size_t unit = devices[size_t(devs[0])].vram_granularity;
    for (int d : devs) {
        if (devices[size_t(d)].vram_granularity != unit)
            return make_error("Engine::create: GPU {} has VMM granularity {} != GPU {}'s {}", d,
                              devices[size_t(d)].vram_granularity, devs[0], unit);
    }

    auto impl = std::make_unique<Impl>();
    Impl& m = *impl;
    using Rank = Impl::Rank;
    MemoryPlan& plan = m.plan;
    m.device = devs[0];
    m.dump_dir = o.dump_dir;
    m.cache_cap_bytes = o.cache_bytes;
    m.window_free = o.window_free;
    m.kv_step_pages = std::max(1, (o.kv_step_tokens + kPageTokens - 1) / kPageTokens);
    m.ranks.resize(devs.size());
    for (size_t r = 0; r < devs.size(); ++r)
        m.ranks[r].device = devs[r];

    // 1. Budgets. Measure each GPU independently so heterogeneous GPUs can size their own elastic ChunkPools.
    std::vector<uint64_t> keep_free_vram(devs.size());
    if (o.keep_free_vram_bytes_per_gpu.empty()) {
        std::ranges::fill(keep_free_vram, o.keep_free_vram_bytes);
    } else if (o.keep_free_vram_bytes_per_gpu.size() == 1) {
        std::ranges::fill(keep_free_vram, o.keep_free_vram_bytes_per_gpu[0]);
    } else if (o.keep_free_vram_bytes_per_gpu.size() == devs.size()) {
        keep_free_vram = o.keep_free_vram_bytes_per_gpu;
    } else {
        if (devs.size() == 1)
            return make_error("--keep-free-vram-mib: expected 1 value for 1 GPU, got {}",
                              o.keep_free_vram_bytes_per_gpu.size());
        return make_error("--keep-free-vram-mib: expected 1 or {} values for {} GPUs, got {}", devs.size(), devs.size(),
                          o.keep_free_vram_bytes_per_gpu.size());
    }
    std::vector<uint64_t> vram_free_init(devs.size());
    std::vector<int64_t> rank_engine_budget(devs.size(), 0);
    plan.ranks.resize(devs.size());
    int64_t min_engine_budget = std::numeric_limits<int64_t>::max();
    for (size_t r = 0; r < devs.size(); ++r) {
        const int d = devs[r];
        const uint64_t d_total = devices[size_t(d)].vram_total;
        const uint64_t d_free = gpu::vram_free(d);
        const uint64_t d_ctx = gpu::context_bytes(d);
        const uint64_t d_alloc = o.probe_vram ? gpu::vram_allocatable(d) : d_free;
        vram_free_init[r] = d_free;
        if (keep_free_vram[r] >= d_total)
            return make_error("too little memory for the minimum configuration: --keep-free-vram-mib {} keeps all of "
                              "device {}'s {:.0f} MiB free",
                              keep_free_vram[r] >> 20, d, mib(int64_t(d_total)));
        const uint64_t vram_by_reserve = d_total - keep_free_vram[r];
        const uint64_t vram_by_free = d_ctx + d_alloc;
        const uint64_t d_budget = std::min(vram_by_reserve, vram_by_free);
        const int64_t d_eng = int64_t(d_budget) - int64_t(d_ctx);
        rank_engine_budget[r] = d_eng;
        plan.ranks[r] = {
            .device = d,
            .vram_total = d_total,
            .vram_free = d_free,
            .vram_allocatable = d_alloc,
            .context = d_ctx,
            .budget = d_budget,
        };
        if (r == 0 || d_eng < min_engine_budget) {
            plan.vram_total = d_total;
            plan.vram_free = d_free;
            plan.context = d_ctx;
            plan.vram_allocatable = d_alloc;
            plan.budget = d_budget;
            min_engine_budget = d_eng;
        }
        log_info("memory plan: VRAM {:.2f} GiB (device {}), reserve {:.2f} GiB, budget {:.2f} GiB; context {:.2f} "
                 "GiB, driver grants {:.2f} GiB; {}",
                 gib(int64_t(d_total)), d, gib(int64_t(keep_free_vram[r])), gib(int64_t(d_budget)), gib(int64_t(d_ctx)),
                 gib(int64_t(d_alloc)),
                 vram_by_reserve <= vram_by_free ? "reserve bounds it"
                                                 : std::format("free VRAM bounds it ({:.2f} GiB short)",
                                                               gib(int64_t(vram_by_reserve - vram_by_free))));
    }
    const auto used_rank = [&](size_t r) {
        return std::max<int64_t>(0, int64_t(vram_free_init[r]) - int64_t(gpu::vram_free(devs[r])));
    };

    AM_TRY(const uint64_t ram_total, total_ram_bytes());
    if (o.keep_free_ram_bytes >= ram_total)
        return make_error("too little memory for the minimum configuration: --keep-free-ram-mib {} keeps all of the "
                          "{:.0f} MiB of RAM free",
                          o.keep_free_ram_bytes >> 20, mib(int64_t(ram_total)));
    const uint64_t ram_budget = ram_total - o.keep_free_ram_bytes;
    plan.ram_budget = ram_budget;
    log_info("memory plan: RAM {:.2f} GiB, reserve {:.2f} GiB, budget {:.2f} GiB", gib(int64_t(ram_total)),
             gib(int64_t(o.keep_free_ram_bytes)), gib(int64_t(ram_budget)));

    // 2. The model and its experts in pinned RAM.
    // Dumps are per-step, so they disable speculation; warn rather than surprise.
    if (!o.dump_dir.empty() && !o.drafts.empty())
        log_warn("speculative decoding is disabled while --debug dump is on (dumps are per-step)");
    const bool spec = o.dump_dir.empty() && !o.drafts.empty();
    std::vector<DraftConfig> family_drafts;
    for (const DraftConfig& d : o.drafts)
        if (spec && &d != want_ngram)
            family_drafts.push_back(d);
    const CpuInfo cpu = detect_cpu();
    uint64_t ram_left = ram_budget;
    plan.ram_pinned = 0;
    AM_TRY(LoadedModel loaded, loader.load(model, LoadRequest{.devices = devs,
                                                              .page_tokens = kPageTokens,
                                                              .kv_type = o.kv_type,
                                                              .drafts = family_drafts}));
    if (loaded.ranks.size() != devs.size())
        return make_error("Engine::create: the {} loader returned {} ranks for {} GPUs", loader.arch(),
                          loaded.ranks.size(), devs.size());
    for (size_t r = 0; r < devs.size(); ++r) {
        m.ranks[r].model = std::move(loaded.ranks[r]);
        const auto& moe_layers = m.ranks[r].model->spec().moe_layers;
        if (!moe_layers.empty()) {
            AM_TRY(ExpertStore store, ExpertStore::describe(moe_layers, int(r), tp_size));
            m.ranks[r].store.emplace(std::move(store));
        }
    }
    const ModelSpec& sp = m.r0().model->spec();
    const bool has_moe = !sp.moe_layers.empty();
    const bool has_state = !sp.state.empty();
    m.sampling_defaults = sp.sampling_defaults;
    m.n_vocab = sp.n_vocab;
    if (has_moe) {
        m.n_expert = sp.moe_layers[0].n_expert;
        m.n_expert_used = sp.moe_layers[0].top_k;
    }
    // The engine's n-gram drafter first, then the family's.
    AM_TRY(m.drafts, DraftArbiter::create(std::move(loaded.drafters), spec ? want_ngram : nullptr));
    m.verify_max_w = m.drafts.verify_width();
    m.spec_stats = m.drafts.new_stats();
    plan.dense = m.r0().model->dense_bytes();
    // 3. Validate KV geometry and explicit --max-context against model limits.
    if (Status st = validate_kv_layout(sp.kv, kPageTokens); !st)
        return make_error("Engine::create: {}", st.error().message);
    m.kv_layout = sp.kv;
    const size_t n_kv_tables = sp.kv.size();
    for (size_t t = 0; t < n_kv_tables; ++t)
        if (sp.kv[t].window == 0)
            m.cache_full_table = int(t);
    // A snapshot is the optional recurrent state plus every windowed table's window pages at a page boundary.
    const bool use_prefix_cache = o.prefix_cache;
    const int model_max_pages =
        int(std::min<int64_t>(sp.n_ctx_train, std::numeric_limits<int>::max() - kPageTokens) / kPageTokens);
    if (model_max_pages < 1)
        return make_error("Engine::create: model context length {} is smaller than one KV page ({})", sp.n_ctx_train,
                          kPageTokens);
    if (o.max_context > 0) {
        if (o.max_context < kPageTokens)
            return make_error("--max-context {}: must be at least one KV page ({} tokens)", o.max_context, kPageTokens);
        if (int64_t(o.max_context) > sp.n_ctx_train)
            return make_error("--max-context {}: exceeds the model's context length ({} tokens)", o.max_context,
                              sp.n_ctx_train);
    }
    const int est_max_pages = o.max_context > 0 ? o.max_context / kPageTokens : model_max_pages;
    const int est_max_context = est_max_pages * kPageTokens;

    plan.max_chunk = o.max_chunk;
    m.concurrent_max_chunk = std::min(o.concurrent_max_chunk, o.max_chunk);
    m.prefill_max_tokens = std::min(o.max_chunk, est_max_context);
    // Plan-derived profitability floor for the two-chunk prefill pipeline: the largest chunk the scheduler
    // can hand over, gated by the chunk length at which the fill/drain layer is paid for by the hidden reduces.
    if (tp_size == 2) {
        m.pipeline_min_tokens =
            plan.max_chunk >= kPrefillPipelineMinTokens ? kPrefillPipelineMinTokens : plan.max_chunk + 1;
        // The first communicator serves every TP prefill reduce; the second only half chunks. Create it when any even
        // chunk at or above the floor fits the plan (the scheduler trims an odd prompt chunk to the even size).
        const int split_chunk = m.prefill_max_tokens % 2 == 0 ? m.prefill_max_tokens : m.prefill_max_tokens - 1;
        const bool split = m.r0().model->pipeline_capable(split_chunk, m.pipeline_min_tokens);
        log_info("engine: prefill pipeline from {} tokens (max chunk {}, context {}): {}", m.pipeline_min_tokens,
                 plan.max_chunk, est_max_context, split ? "enabled" : "never engages");
        // One stage slot holds a whole reduced tensor (one per parity slot), so the model's consumer can fold the
        // peer add into its next kernel instead of a separate pass. The first context serves every TP prefill
        // reduce; the second only serves the pipeline's half chunks, so it costs VRAM only when the plan can split.
        const int64_t stage_elems = int64_t(m.prefill_max_tokens) * int64_t(sp.n_embd);
        const int max_dec_tok_req = m.decode_max_tokens(o.max_seqs);
        const int64_t ll_slot_lines =
            std::max(TpComm::kLlSlotLines, int64_t(max_dec_tok_req) * std::max<int64_t>(sp.n_embd, 4096));
        const int64_t max_dec_logit_rows = std::max(max_dec_tok_req, m.drafts.min_logit_rows());
        const int64_t logits_stage_elems =
            std::max(TpComm::kDefaultLogitsStageElems, max_dec_logit_rows * int64_t(sp.n_vocab));
        // The fixed rank 0 -> peers broadcast slot a drafter sends its hidden rows through (none without one).
        AM_TRY(TpComm comm, TpComm::create(devs, {.stage_elems = stage_elems,
                                                  .broadcast_bytes = m.drafts.peer_broadcast_bytes(),
                                                  .ll_slot_lines = ll_slot_lines,
                                                  .logits_stage_elems = logits_stage_elems,
                                                  .mode = o.tp_comm_mode}));
        m.tp.emplace(std::move(comm));
        if (split) {
            AM_TRY(TpComm comm_b, TpComm::create(devs, {.stage_elems = stage_elems / 2, .mode = o.tp_comm_mode}));
            m.tp_b.emplace(std::move(comm_b));
        }
    }

    // Bytes of one page of context across every table, and each table's page.
    const size_t full_kv_page_bytes = size_t(kv_bytes_for(sp.kv, kPageTokens));
    std::vector<size_t> table_page_bytes(n_kv_tables);
    for (size_t t = 0; t < n_kv_tables; ++t)
        table_page_bytes[t] = KvPool::page_stride_bytes(sp.kv[t]);
    // The KV RAM tier serves a layout of one table whose layers all carry side rows: side rows stay in VRAM, K/V go to
    // pinned host RAM.
    const bool tier_capable = n_kv_tables == 1 && KvPool::tier_capable(sp.kv[0]);
    const size_t side_kv_page_bytes = tier_capable ? KvPool::side_page_stride_bytes(sp.kv[0]) : 0;
    const size_t host_kv_page_bytes = tier_capable ? KvPool::kv_page_stride_bytes(sp.kv[0]) : 0;
    if (full_kv_page_bytes == 0)
        return make_error("Engine::create: invalid KV geometry");
    if (o.kv_ram_offload == KvRamOffload::On && !tier_capable)
        return make_error("--kv-ram-offload on: the KV RAM tier needs a model with one KV page table whose layers all "
                          "carry side rows (sparse-read keys); this model has none, pass --kv-ram-offload off or auto");
    const size_t state_bytes = state_layout_bytes(sp.state);
    const size_t max_cache_req = o.cache_bytes > 0 ? o.cache_bytes : size_t(1) << 44;
    std::vector<size_t> min_cache_floor(devs.size(), 0);
    std::vector<size_t> min_floor_chunks(devs.size(), 0);
    std::vector<size_t> full_expert_chunks(devs.size(), 0);
    std::vector<uint64_t> full_expert_vram_bytes(devs.size(), 0);
    for (size_t r = 0; r < devs.size() && has_moe; ++r) {
        min_cache_floor[r] = MoeExecutor::cache_floor_bytes(*m.ranks[r].store);
        min_floor_chunks[r] = MoeExecutor::cache_chunks_for(*m.ranks[r].store, min_cache_floor[r], unit);
        if (o.cache_bytes > 0 && o.cache_bytes < min_cache_floor[r])
            return make_error("--debug cache-mib {}: below the expert cache floor ({:.0f} MiB)", o.cache_bytes >> 20,
                              mib(int64_t(min_cache_floor[r])));
        if (min_floor_chunks[r] == SIZE_MAX)
            return make_error("Engine::create: failed to size MoeExecutor");
        full_expert_chunks[r] = MoeExecutor::cache_chunks_for(*m.ranks[r].store, max_cache_req, unit);
        if (full_expert_chunks[r] == SIZE_MAX)
            return make_error("Engine::create: failed to size MoeExecutor");
        full_expert_vram_bytes[r] = uint64_t(full_expert_chunks[r]) * uint64_t(unit);
    }

    // Decide expert placement (VRAM-resident vs. RAM-backed) per GPU and KV RAM tier before pinning ExpertStore.
    // The drafters' fixed VRAM goes before the pool and the sequence-cap fit, so both see the cost.
    AM_TRY(plan.drafters,
           m.drafts.reserve_fixed({.max_seqs = o.max_seqs, .max_prefill_tokens = m.prefill_max_tokens}));
    const int tier_cache_blocks = kv_tier_cache_blocks(o.max_seqs, sp.max_select_blocks);
    std::vector<int64_t> left_after_dense(devs.size(), 0);
    for (size_t r = 0; r < devs.size(); ++r)
        left_after_dense[r] = rank_engine_budget[r] - used_rank(r);
    AM_TRY(const uint64_t avail_ram_before_experts_now, available_ram_bytes());
    const uint64_t avail_ram_before_experts = std::min(ram_left, avail_ram_before_experts_now);
    const uint64_t full_kv_bytes = uint64_t(est_max_pages) * full_kv_page_bytes;
    const uint64_t tier_slab_est =
        tier_capable ? KvPool::tier_vram_bytes_for(sp.kv[0], est_max_pages, tier_cache_blocks) : 0;
    const uint64_t tier_kv_vram_bytes = uint64_t(est_max_pages) * side_kv_page_bytes + tier_slab_est;
    const uint64_t fixed_vram_reserve = uint64_t(2) * state_bytes + (1024ull << 20);
    const uint64_t host_kv_copies =
        (tier_capable && sp.kv[0].sharing == KvSharing::Replicated) ? 1 : uint64_t(tp_size);
    const uint64_t min_tier_ram =
        tier_capable ? uint64_t(KvPool::tier_host_bytes_for(sp.kv[0], est_max_pages, tp_size)) : 0;
    const uint64_t auto_ram_headroom = 4ull << 30;
    const int min_pf_tok = std::min({plan.max_chunk, est_max_context, 1024});
    const int min_dec_tok = m.decode_max_tokens(o.max_seqs);
    const auto moe_prefill_tokens = [&](int tokens) { return m.r0().model->prefill_moe_tokens(tokens); };
    std::vector<size_t> min_prefill_chunks(devs.size(), 0);
    std::vector<uint64_t> min_prefill_vram(devs.size(), 0);
    for (size_t r = 0; r < devs.size(); ++r) {
        const size_t min_pf_model_chunks =
            min_pf_tok > min_dec_tok
                ? m.ranks[r].model->prefill_chunks_for(m.prefill_limits(min_pf_tok, est_max_context), unit)
                : 0;
        const size_t min_pf_moe_chunks =
            has_moe ? MoeExecutor::prefill_chunks_for(*m.ranks[r].store, min_dec_tok, moe_prefill_tokens(min_pf_tok),
                                                      max_cache_req, /*need_stream_buf=*/false, unit)
                    : 0;
        min_prefill_chunks[r] = (min_pf_model_chunks == SIZE_MAX || min_pf_moe_chunks == SIZE_MAX)
                                    ? 0
                                    : min_pf_model_chunks + min_pf_moe_chunks;
        min_prefill_vram[r] = uint64_t(min_prefill_chunks[r]) * uint64_t(unit);
    }

    const bool per_token_tier_blocks = tier_capable && sp.kv[0].block_tokens == 1;
    const int working_kv_pages = std::min(est_max_pages, 262144 / kPageTokens);
    const uint64_t working_kv_bytes = uint64_t(working_kv_pages) * full_kv_page_bytes;
    const auto make_kv_tier_input = [&](size_t r, uint64_t avail_ram, uint64_t expert_floor_vram) {
        uint64_t min_ram_to_beat_vram = 0;
        if (o.max_context == 0 && left_after_dense[r] > 0) {
            const uint64_t used_vram = fixed_vram_reserve + expert_floor_vram + min_prefill_vram[r];
            if (uint64_t(left_after_dense[r]) > used_vram) {
                const uint64_t vram_only_pages = (uint64_t(left_after_dense[r]) - used_vram) / full_kv_page_bytes;
                min_ram_to_beat_vram = vram_only_pages * host_kv_page_bytes * host_kv_copies;
            }
        }
        return KvTierDecisionInput{
            .mode = o.kv_ram_offload,
            .tier_capable = tier_capable,
            .auto_max_context = (o.max_context == 0),
            .per_token_tier_blocks = per_token_tier_blocks,
            .vram_after_dense = left_after_dense[r],
            .full_expert_bytes = full_expert_vram_bytes[r],
            .expert_floor_bytes = expert_floor_vram,
            .fixed_vram_reserve = fixed_vram_reserve,
            .min_prefill_vram = min_prefill_vram[r],
            .full_kv_bytes = full_kv_bytes,
            .working_kv_bytes = working_kv_bytes,
            .tier_kv_vram_bytes = tier_kv_vram_bytes,
            .tier_host_ram_bytes = min_tier_ram,
            .min_kv_ram_to_beat_vram = min_ram_to_beat_vram,
            .avail_ram_bytes = avail_ram,
            .auto_ram_headroom = auto_ram_headroom,
        };
    };

    const bool cpu_force_pool = (o.decode_fetch_share && *o.decode_fetch_share >= 0.0f) ||
                                (o.routed_fetch_share && *o.routed_fetch_share >= 0.0f);
    const bool force_host_store = cpu_force_pool || o.cache_bytes > 0 || o.max_pool_bytes > 0 ||
                                  o.stream_cutoff.has_value();
    uint64_t total_expert_ram = 0;
    for (size_t r = 0; r < devs.size() && has_moe; ++r)
        total_expert_ram += m.ranks[r].store->bytes();

    std::vector<bool> rank_vram_resident(devs.size(), false);
    for (size_t r = 0; r < devs.size(); ++r) {
        const bool kv_tier_if_vram =
            should_enable_kv_tier(make_kv_tier_input(r, avail_ram_before_experts, full_expert_vram_bytes[r]));
        rank_vram_resident[r] = should_use_vram_resident_experts(ExpertPlacementInput{
            .has_moe = has_moe,
            .force_host_store = force_host_store,
            .vram_after_dense = left_after_dense[r],
            .full_expert_bytes = full_expert_vram_bytes[r],
            .fixed_vram_reserve = fixed_vram_reserve,
            .min_prefill_vram = min_prefill_vram[r],
            .kv_vram_at_max = kv_tier_if_vram ? tier_kv_vram_bytes : full_kv_bytes,
            .min_kv_vram = kv_tier_if_vram ? (side_kv_page_bytes + tier_slab_est) : full_kv_page_bytes,
            .total_expert_ram = total_expert_ram,
            .avail_ram_before_experts = avail_ram_before_experts,
        });
        m.ranks[r].vram_resident_experts = rank_vram_resident[r];
        m.ranks[r].cache_floor = min_cache_floor[r];
        plan.ranks[r].vram_resident_experts = rank_vram_resident[r];
    }

    bool any_pinned_moe = false;
    for (size_t r = 0; r < devs.size(); ++r) {
        if (has_moe && !rank_vram_resident[r]) {
            any_pinned_moe = true;
            AM_CHECK(m.ranks[r].store->pin(cpu, ram_left));
            const uint64_t sb = m.ranks[r].store->pinned_bytes();
            plan.ram_pinned += sb;
            ram_left = ram_left > sb ? ram_left - sb : 0;
        }
    }

    AM_TRY(const uint64_t avail_ram_now, available_ram_bytes());
    const uint64_t ram_for_kv_and_prefix = std::min(ram_left, avail_ram_now);
    bool use_kv_tier = false;
    for (size_t r = 0; r < devs.size(); ++r) {
        const uint64_t floor_vram_r =
            rank_vram_resident[r] ? full_expert_vram_bytes[r] : uint64_t(min_floor_chunks[r]) * unit;
        if (should_enable_kv_tier(make_kv_tier_input(r, ram_for_kv_and_prefix, floor_vram_r)))
            use_kv_tier = true;
    }

    plan.cache_floor = min_cache_floor[0];
    std::vector<size_t> floor_chunks(devs.size(), 0);
    for (size_t r = 0; r < devs.size(); ++r)
        floor_chunks[r] = rank_vram_resident[r] ? full_expert_chunks[r] : min_floor_chunks[r];
    const size_t kv_page_bytes = use_kv_tier ? side_kv_page_bytes : full_kv_page_bytes;
    // VRAM chunks of a context of `pages` pages and a prefill chunk of `chunk_tokens` tokens: each pool maps whole
    // chunks of its own. Windowed tables count only their live pages (context_table_pages).
    const auto kv_chunks_at = [&](int pages, int64_t chunk_tokens) {
        if (use_kv_tier)
            return ceil_div(size_t(pages) * side_kv_page_bytes, unit);
        return kv_chunks_for(o.window_free ? context_table_pages(sp.kv, pages, chunk_tokens)
                                           : TablePages(n_kv_tables, pages),
                             table_page_bytes, unit);
    };
    // The prefill chunk a context of `pages` pages can have at most.
    const auto chunk_for = [&](int pages) {
        return std::min<int64_t>(plan.max_chunk, int64_t(pages) * kPageTokens);
    };
    const size_t tier_vram_est = use_kv_tier ? size_t(tier_slab_est) : 0;

    // 4. Sequence cap: the default cap, lowered until warm-up (cap states + minimal KV + cache floor + fixed decode
    // step buffers) fits the VRAM budget.
    const int warm_kv_pages =
        std::max(1, (std::min({plan.max_chunk, est_max_context, 1024}) + kPageTokens - 1) / kPageTokens);
    const size_t warm_kv_chunks = kv_chunks_for(TablePages(n_kv_tables, warm_kv_pages), table_page_bytes, unit);
    const size_t prefill_fixed = m.r0().model->prefill_fixed_bytes(m.prefill_max_tokens);
    const size_t verify_scratch_bytes =
        (m.verify_max_w > 1 && has_state) ? size_t(o.max_seqs) * size_t(m.verify_max_w) * state_bytes : 0;
    // Free VRAM kept for the per-request image embedding buffers: each admitted sequence may hold the largest image's
    // rows. They are allocated outside the elastic pool, so the plan must not map this headroom.
    const bool has_vision = m.r0().model->vision() != nullptr;
    const size_t vision_max_tokens = m.r0().model->vision_max_image_tokens();
    const auto image_reserve_bytes = [&](int n) {
        return has_vision ? size_t(n) * vision_max_tokens * size_t(sp.n_embd) * sizeof(float) : 0;
    };
    const auto min_needed_for_seqs = [&](size_t r, int n) -> int64_t {
        const int dec_tok = m.decode_max_tokens(n);
        const size_t steps = m.ranks[r].model->step_bytes(m.decode_limits(n, est_max_context));
        const size_t ms = has_moe ? MoeExecutor::scratch_bytes_for(*m.ranks[r].store, dec_tok, max_cache_req) : 0;
        const size_t st_chunks = has_state ? ceil_div(size_t(n) * state_bytes, unit) : 0;
        const size_t elastic_min = (floor_chunks[r] + st_chunks + warm_kv_chunks) * unit;
        const size_t samp = r == 0 ? sampler_bytes(n, m.verify_max_w, m.n_vocab) : 0;
        size_t total = 0;
        if (steps == SIZE_MAX || ms == SIZE_MAX || __builtin_add_overflow(steps, prefill_fixed, &total) ||
            __builtin_add_overflow(total, samp, &total) ||
            __builtin_add_overflow(total, verify_scratch_bytes, &total) ||
            __builtin_add_overflow(total, image_reserve_bytes(n), &total) ||
            __builtin_add_overflow(total, ms, &total) || __builtin_add_overflow(total, elastic_min, &total) ||
            total > size_t(std::numeric_limits<int64_t>::max()))
            return std::numeric_limits<int64_t>::max();
        return int64_t(total);
    };
    const int cap = o.max_seqs;
    for (size_t r = 0; r < devs.size(); ++r) {
        if (min_needed_for_seqs(r, cap) > left_after_dense[r])
            return make_error("too little memory on device {} for --max-seqs {}: needs {:.0f} MiB of VRAM for step "
                              "buffers, state, minimal KV and expert cache floor, but {:.0f} MiB of the {:.0f} MiB "
                              "budget is left after dense weights; lower --max-seqs or --keep-free-vram-mib",
                              devs[r], cap, mib(min_needed_for_seqs(r, cap)), mib(left_after_dense[r]),
                              mib(int64_t(plan.ranks[r].budget)));
    }
    plan.max_seqs = cap;
    const int decode_max_tok = m.decode_max_tokens(cap);
    // State slots a running sequence holds: its live state and, with the prefix cache, the snapshot at its tip.
    const int seq_slots = has_state ? (use_prefix_cache ? 2 : 1) : 0;
    std::vector<size_t> moe_scratch(devs.size(), 0);
    for (size_t r = 0; r < devs.size() && has_moe; ++r) {
        moe_scratch[r] = MoeExecutor::scratch_bytes_for(*m.ranks[r].store, decode_max_tok, max_cache_req);
        if (moe_scratch[r] == SIZE_MAX)
            return make_error("Engine::create: failed to size MoeExecutor");
    }

    // 5. Reserve fixed decode buffers (sampler on rank 0, streams on all ranks) and run warm-up on a temporary minimal
    // ChunkPool so kernel local memory and decode graph memory are reserved and measured before sizing the elastic
    // pool.
    AM_CHECK(m.carve_sampler(cap));
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        Rank& rk = m.ranks[r];
        AM_TRY(gpu::Stream stream, gpu::Stream::create(rk.device));
        rk.stream.emplace(std::move(stream));
        if (m.ranks.size() == 2) {
            AM_TRY(gpu::Stream stream_b, gpu::Stream::create(rk.device));
            rk.stream_b.emplace(std::move(stream_b));
        }
        AM_TRY(gpu::Event done, gpu::Event::create(rk.device, /*timing=*/false));
        rk.step_done.emplace(std::move(done));
        if (m.verify_max_w > 1 && has_state) {
            AM_TRY(VerifyScratch vs, VerifyScratch::create(rk.device, sp.state, cap, m.verify_max_w));
            rk.verify_scratch.emplace(std::move(vs));
            if (r > 0) {
                AM_TRY(gpu::DeviceBuffer sc,
                       gpu::DeviceBuffer::create(rk.device, 2 * size_t(cap) * sizeof(int32_t)));
                rk.spec_commit.emplace(std::move(sc));
            }
        }
    }
    {
        std::vector<gpu::Stream*> streams;
        for (Rank& rk : m.ranks)
            streams.push_back(&*rk.stream);
        AM_CHECK(m.drafts.bind({.streams = streams,
                                .tp = m.tp ? &*m.tp : nullptr,
                                .max_seqs = cap,
                                .max_step_tokens = decode_max_tok}));
    }
    m.running.reserve(size_t(cap));
    m.step_batch.reserve(size_t(cap));
    m.step_tokens.reserve(size_t(decode_max_tok));
    m.step_views.reserve(size_t(cap));
    m.step_params.reserve(size_t(cap));
    m.use_graphs = o.decode_graphs && o.dump_dir.empty();
    m.pipeline_enabled = o.prefill_pipeline;
    m.logit_dump = o.logit_dump;
    m.decode_share_cfg.store(o.decode_fetch_share.value_or(-1.0f), std::memory_order_release);
    const bool default_routed_cpu = o.routed_fetch_share.value_or(0.35f) >= 0.0f && o.dump_dir.empty();
    for (Rank& rk : m.ranks)
        rk.routed_use_cpu = default_routed_cpu;

    // CPU expert offload is sized by residency, not topology: one pool per rank over that rank's
    // sliced store, created only when the experts cannot fit at the target context (the conservative bound
    // below, the pre-warmup estimate of cache_fully_resident()). TP=1 and TP=2 only - this engine rejects
    // more than two GPUs above. An explicit --debug CPU share forces creation so the A/B switches stay
    // meaningful on a fully resident config.
    const bool cpu_has_moe = has_moe && any_pinned_moe && m.r0().store && m.r0().store->layer_end() > 0;
    // Conservative cache-bound sizing for the CPU offload pool; the advertised context itself follows plan.max_context.
    const int cpu_target_context = o.max_context > 0 ? est_max_context : std::min(est_max_context, 262144);
    std::vector<int64_t> cpu_cache_bound(devs.size(), 0);
    std::vector<bool> cpu_experts_fit(devs.size(), true);
    for (size_t r = 0; r < devs.size(); ++r) {
        const size_t step_est = m.ranks[r].model->step_bytes(m.decode_limits(cap, est_max_context));
        if (step_est != SIZE_MAX && moe_scratch[r] != SIZE_MAX) {
            const uint64_t target_kv_bytes = uint64_t(cpu_target_context / kPageTokens) * uint64_t(kv_page_bytes);
            const uint64_t state_bytes_total = uint64_t(cap) * uint64_t(seq_slots) * uint64_t(state_bytes);
            int64_t b = rank_engine_budget[r] - used_rank(r) - int64_t(step_est) - int64_t(prefill_fixed) -
                        int64_t(moe_scratch[r]) - int64_t(target_kv_bytes) - int64_t(state_bytes_total) -
                        int64_t(kEstSplitGraphReserveBytes);
            if (target_kv_bytes > uint64_t(std::numeric_limits<int64_t>::max()) ||
                state_bytes_total > uint64_t(std::numeric_limits<int64_t>::max()))
                b = -1;
            if (o.cache_bytes > 0)
                b = std::min(b, int64_t(o.cache_bytes));
            if (o.max_pool_bytes > 0)
                b = std::min(b, int64_t(o.max_pool_bytes));
            cpu_cache_bound[r] = std::max<int64_t>(0, b);
        }
        if (m.ranks[r].store)
            cpu_experts_fit[r] = m.ranks[r].store->bytes() <= uint64_t(cpu_cache_bound[r]);
    }
    // Check CPU kernel support per pinned rank.
    std::string cpu_unsupported;
    for (size_t r = 0; r < m.ranks.size() && cpu_unsupported.empty() && cpu_has_moe; ++r) {
        if (rank_vram_resident[r])
            continue;
        const ExpertStore& store = *m.ranks[r].store;
        for (int l = 0; l < store.layer_end() && cpu_unsupported.empty(); ++l) {
            if (!store.has_layer(l))
                continue;
            const ExpertStore::LayerBanks& b = store.host_banks(l);
            const auto unsupported = [&](const char* what, QuantType t) {
                const QuantInfo* q = quant_info(t);
                cpu_unsupported = std::format("rank {} layer {} {} type {} has no CPU kernel", r, l, what,
                                              q != nullptr ? std::string(q->name) : std::string("unknown"));
            };
            if (b.ungated) {
                if (!kernels::cpu_supports(b.up.type))
                    unsupported("up", b.up.type);
            } else if (b.gate_up.data != nullptr) {
                if (!kernels::cpu_supports(b.gate_up.type))
                    unsupported("gate_up", b.gate_up.type);
            } else if (!kernels::cpu_supports(b.gate.type)) {
                unsupported("gate", b.gate.type);
            } else if (!kernels::cpu_supports(b.up.type)) {
                unsupported("up", b.up.type);
            }
            if (cpu_unsupported.empty() && !kernels::cpu_supports(b.down.type))
                unsupported("down", b.down.type);
        }
    }
    // Core partition: weight physical cores proportionally to each eligible GPU's PCIe miss-fetch demand
    // (uncached_bytes / measured_h2d_gb_s). When only one rank needs CPU offload, it gets all available worker cores;
    // when two identical GPUs on identical links need CPU offload, this reduces to a 50/50 split.
    std::vector<bool> rank_needs_cpu(size_t(tp_size), false);
    int n_cpu_ranks = 0;
    if (cpu_has_moe && cpu_unsupported.empty()) {
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            if (!rank_vram_resident[r] && (!cpu_experts_fit[r] || cpu_force_pool)) {
                rank_needs_cpu[r] = true;
                ++n_cpu_ranks;
            }
        }
    }
    std::vector<std::optional<H2dProbe>> premeasured_h2d(static_cast<size_t>(tp_size));
    if (n_cpu_ranks >= 2 && o.autotune && o.dump_dir.empty()) {
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            if (!rank_needs_cpu[r])
                continue;
            if (auto h2d = probe_h2d(*m.ranks[r].store, m.ranks[r].device, o.probe_min_h2d_s))
                premeasured_h2d[r].emplace(h2d.value());
        }
    }
    std::vector<double> cpu_weights(size_t(tp_size), 0.0);
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        if (!rank_needs_cpu[r])
            continue;
        const double store_b = double(m.ranks[r].store->bytes());
        const double uncached = std::max(store_b - double(cpu_cache_bound[r]), store_b * 0.05);
        const double bw =
            (premeasured_h2d[r] && premeasured_h2d[r]->h2d_gb_s > 0.0) ? premeasured_h2d[r]->h2d_gb_s : 1.0;
        cpu_weights[r] = uncached / bw;
    }
    const std::vector<std::vector<int>> cpu_lanes = partition_cpu_lanes(cpu, cpu_weights);
    m.cpu_pools.resize(size_t(tp_size));
    std::string cpu_pool_fail;
    if (n_cpu_ranks > 0) {
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            if (!rank_needs_cpu[r])
                continue;
            auto pool = CpuMoePool::create(*m.ranks[r].store, cpu, o.cpu_threads, decode_max_tok, cpu_lanes[r]);
            if (!pool) {
                cpu_pool_fail = std::format("rank {}: {}", r, pool.error().message);
                for (auto& p : m.cpu_pools)
                    p.reset();
                break;
            }
            m.cpu_pools[r].emplace(std::move(pool).value());
        }
        if (!cpu_pool_fail.empty())
            log_warn("engine: CPU MoE offload disabled on all ranks ({})", cpu_pool_fail);
    }
    const auto cpu_pool_off_reason = [&](size_t r) -> std::string {
        if (!has_moe)
            return "no MoE layers";
        if (rank_vram_resident[r])
            return "experts resident in VRAM";
        if (!cpu_unsupported.empty())
            return cpu_unsupported;
        if (!cpu_pool_fail.empty())
            return cpu_pool_fail;
        if (cpu_experts_fit[r] && !cpu_force_pool)
            return "experts fit at the target context";
        return "disabled";
    };

    const Stopwatch warm;
    std::vector<int64_t> graph_reserve(devs.size(), 0);
    {
        const size_t warm_st_chunks = has_state ? ceil_div(size_t(cap) * state_bytes, unit) : 0;
        int warm_prefill = std::min({plan.max_chunk, est_max_context, 1024});
        bool warm_stream = has_moe && any_pinned_moe && warm_prefill > MoeExecutor::kDefaultStreamCutoff;
        const auto warm_extra_chunks = [&](size_t r, int t, bool st) -> size_t {
            const size_t mc = t > decode_max_tok
                                  ? m.ranks[r].model->prefill_chunks_for(m.prefill_limits(t, est_max_context), unit)
                                  : 0;
            const bool want_st = st && !rank_vram_resident[r];
            const size_t ec =
                has_moe ? MoeExecutor::prefill_chunks_for(*m.ranks[r].store, decode_max_tok, moe_prefill_tokens(t),
                                                          min_cache_floor[r], want_st, unit)
                        : 0;
            return (mc == SIZE_MAX || ec == SIZE_MAX) ? SIZE_MAX : mc + ec;
        };
        std::vector<size_t> temp_chunks(devs.size(), 0);
        bool warm_fits = true;
        for (size_t r = 0; r < devs.size(); ++r) {
            const size_t base_temp = min_floor_chunks[r] + warm_st_chunks + warm_kv_chunks;
            const size_t fixed_est =
                m.ranks[r].model->step_bytes(m.decode_limits(cap, est_max_context)) + prefill_fixed +
                (has_moe ? MoeExecutor::scratch_bytes_for(*m.ranks[r].store, decode_max_tok, min_cache_floor[r]) : 0);
            const int64_t avail_warm = std::max<int64_t>(0, rank_engine_budget[r] - used_rank(r) - int64_t(fixed_est));
            const size_t extra = warm_extra_chunks(r, warm_prefill, warm_stream);
            if (extra == SIZE_MAX || (base_temp + extra) * unit > size_t(avail_warm)) {
                warm_fits = false;
                break;
            }
            temp_chunks[r] = base_temp + extra;
        }
        if (!warm_fits) {
            warm_stream = false;
            warm_prefill = std::min(warm_prefill, decode_max_tok);
            for (size_t r = 0; r < devs.size(); ++r)
                temp_chunks[r] = min_floor_chunks[r] + warm_st_chunks + warm_kv_chunks;
        }
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            Rank& rk = m.ranks[r];
            AM_TRY(gpu::ChunkPool temp_pool, gpu::ChunkPool::create(rk.device, temp_chunks[r] * unit));
            rk.chunk_pool.emplace(std::move(temp_pool));
            AM_CHECK(
                rk.model->reserve_elastic(*rk.chunk_pool, m.decode_limits(cap, est_max_context),
                                          m.prefill_limits(std::max(warm_prefill, decode_max_tok), est_max_context)));
            for (const KvGeometry& g : sp.kv) {
                AM_TRY(KvPool temp_kv, KvPool::create(*rk.chunk_pool, g, est_max_pages, warm_kv_pages));
                rk.kv.push_back(std::move(temp_kv));
            }
            if (has_state) {
                AM_TRY(StateSlots temp_st, StateSlots::create(*rk.chunk_pool, sp.state, cap, cap));
                rk.states.emplace(std::move(temp_st));
            }
            if (has_moe) {
                AM_TRY(MoeExecutor temp_moe,
                       MoeExecutor::create(*rk.store, *rk.chunk_pool, decode_max_tok, min_cache_floor[r],
                                           min_cache_floor[r], warm_prefill, /*upload_cpu=*/nullptr,
                                           /*populate_vram=*/false));
                rk.moe.emplace(std::move(temp_moe));
                rk.moe->set_stream_cutoff(o.stream_cutoff.value_or(MoeExecutor::kDefaultStreamCutoff));
                rk.moe->set_routed_use_cpu(false);
                if (m.cpu_pools[r])
                    AM_CHECK(rk.moe->attach_cpu_pool(&*m.cpu_pools[r]));
            }
        }
        if (m.tp)
            m.tp->set_rank0_logits(m.r0().model->logits_ptr());
        if (m.tp_b)
            m.tp_b->set_rank0_logits(m.r0().model->logits_ptr());
        AM_CHECK(m.warm_up(est_max_context, warm_prefill, warm_stream));
        std::vector<int64_t> free_with_graphs(devs.size());
        for (size_t r = 0; r < devs.size(); ++r) {
            free_with_graphs[r] = int64_t(gpu::vram_free(devs[r]));
            m.ranks[r].decode_graphs.clear();
            m.ranks[r].decode_split_graphs.clear();
            m.ranks[r].verify_graphs.clear();
            m.ranks[r].verify_split_graphs.clear();
        }
        for (size_t r = 0; r < devs.size(); ++r)
            graph_reserve[r] = std::max<int64_t>(0, int64_t(gpu::vram_free(devs[r])) - free_with_graphs[r]);
        for (Rank& rk : m.ranks) {
            rk.model->release_elastic();
            rk.moe.reset();
            rk.states.reset();
            rk.kv.clear();
            rk.chunk_pool.reset();
        }
    }
    const double warm_ms = warm.elapsed_ms();

    // 6. Create one elastic ChunkPool per GPU covering all remaining VRAM in that GPU's budget.
    // Tiered KV adds 20 graph nodes per decode/verify graph beyond the non-tiered warm-up graphs.
    const size_t tier_graph_pad = use_kv_tier ? (64ull << 20) : 0;
    const size_t image_reserve = image_reserve_bytes(cap);
    plan.vision = image_reserve;
    const int even_chunk = m.prefill_max_tokens % 2 == 0 ? m.prefill_max_tokens : m.prefill_max_tokens - 1;
    const bool can_split = m.r0().model->pipeline_capable(even_chunk, m.pipeline_min_tokens);
    const int bound_chunk = can_split ? even_chunk : m.prefill_max_tokens;
    const size_t one_state_chunks = has_state ? ceil_div(size_t(seq_slots) * state_bytes, unit) : 0;
    const size_t min_kv_chunks = kv_chunks_at(1, kPageTokens);
    std::vector<size_t> pool_chunks(devs.size(), 0);
    for (size_t r = 0; r < devs.size(); ++r) {
        Rank& rk = m.ranks[r];
        const size_t fixed_reserve =
            ceil_div(moe_scratch[r] + prefill_fixed + tier_vram_est + tier_graph_pad + image_reserve, unit) * unit;
        const size_t graph_reserve_aligned = ceil_div(size_t(graph_reserve[r]), unit) * unit;
        const int64_t avail_for_pool = std::max<int64_t>(
            0, rank_engine_budget[r] - used_rank(r) - int64_t(fixed_reserve) - int64_t(graph_reserve_aligned));
        const size_t max_pf_model_chunks =
            m.prefill_max_tokens > decode_max_tok
                ? rk.model->prefill_chunks_for(m.prefill_limits(bound_chunk, est_max_context), unit, can_split)
                : 0;
        const size_t max_pf_moe_chunks =
            has_moe ? MoeExecutor::prefill_chunks_for(
                          *rk.store, decode_max_tok, moe_prefill_tokens(m.prefill_max_tokens), max_cache_req,
                          !rank_vram_resident[r] && m.prefill_max_tokens > MoeExecutor::kDefaultStreamCutoff, unit)
                    : 0;
        const size_t max_pf_chunks = (max_pf_model_chunks == SIZE_MAX || max_pf_moe_chunks == SIZE_MAX)
                                         ? 0
                                         : max_pf_model_chunks + max_pf_moe_chunks;
        const size_t max_useful_chunks = kv_chunks_at(est_max_pages, chunk_for(est_max_pages)) +
                                         (has_state ? ceil_div(size_t(cap * seq_slots) * state_bytes, unit) : 0) +
                                         (has_moe ? MoeExecutor::cache_chunks_for(*rk.store, max_cache_req, unit) : 0) +
                                         max_pf_chunks;
        size_t chunks = std::min(size_t(avail_for_pool) / unit, max_useful_chunks);
        if (o.max_pool_bytes > 0)
            chunks = std::min(chunks, size_t(o.max_pool_bytes / unit));
        const size_t min_pool_chunks = floor_chunks[r] + one_state_chunks + min_kv_chunks;
        if (chunks < min_pool_chunks)
            return make_error("too little memory on device {} for the minimum configuration: the elastic pool needs at "
                              "least {:.0f} MiB (expert cache floor + {} state slots + 1 KV page), but {:.0f} MiB of "
                              "the {:.0f} MiB budget is left after dense weights, step buffers and warm-up; lower "
                              "--keep-free-vram-mib",
                              rk.device, mib(int64_t(min_pool_chunks * unit)), seq_slots, mib(int64_t(chunks * unit)),
                              mib(int64_t(plan.ranks[r].budget)));

        for (;;) {
            auto res = gpu::ChunkPool::create(rk.device, chunks * unit);
            if (res) {
                rk.chunk_pool.emplace(std::move(res).value());
                const int64_t rem = rank_engine_budget[r] - used_rank(r);
                if (rem >= int64_t(fixed_reserve + graph_reserve_aligned) || chunks <= min_pool_chunks)
                    break;
                const size_t over = ceil_div(size_t(int64_t(fixed_reserve + graph_reserve_aligned) - rem), unit);
                rk.chunk_pool.reset();
                chunks = chunks > min_pool_chunks + over ? chunks - over : min_pool_chunks;
                continue;
            }
            if (chunks <= min_pool_chunks)
                return make_error("too little memory on device {} for the minimum configuration: elastic pool "
                                  "allocation ({:.0f} MiB) failed: {}; lower --keep-free-vram-mib",
                                  rk.device, mib(int64_t(chunks * unit)), res.error().message);
            const size_t step = std::max<size_t>(1, std::min<size_t>(16, chunks - min_pool_chunks));
            chunks -= step;
        }
        pool_chunks[r] = rk.chunk_pool->total_chunks();
        plan.ranks[r].elastic_pool = pool_chunks[r] * rk.chunk_pool->chunk_bytes();
    }
    plan.elastic_pool = plan.ranks[0].elastic_pool;

    // 7. Determine lockstep max_context (auto or explicit --max-context) bounded by the tightest GPU's elastic pool.
    int max_kv_pages_by_vram = model_max_pages;
    size_t min_pool_chunks_all = pool_chunks[0];
    size_t bottleneck_r = 0;
    for (size_t r = 0; r < devs.size(); ++r) {
        min_pool_chunks_all = std::min(min_pool_chunks_all, pool_chunks[r]);
        const size_t pf_reserve_chunks = (rank_vram_resident[r] && o.max_context == 0) ? min_prefill_chunks[r] : 0;
        const size_t avail_kv_chunks = pool_chunks[r] > floor_chunks[r] + one_state_chunks + pf_reserve_chunks
                                           ? pool_chunks[r] - floor_chunks[r] - one_state_chunks - pf_reserve_chunks
                                           : (pool_chunks[r] > floor_chunks[r] + one_state_chunks
                                                  ? pool_chunks[r] - floor_chunks[r] - one_state_chunks
                                                  : 0);
        int lo = 0, hi = model_max_pages;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (kv_chunks_at(mid, chunk_for(mid)) <= avail_kv_chunks)
                lo = mid;
            else
                hi = mid - 1;
        }
        if (lo < max_kv_pages_by_vram) {
            max_kv_pages_by_vram = lo;
            bottleneck_r = r;
        }
    }
    int max_pages = 0;
    if (o.max_context > 0) {
        const int req_pages = o.max_context / kPageTokens;
        const size_t req_kv_chunks = kv_chunks_at(req_pages, chunk_for(req_pages));
        for (size_t r = 0; r < devs.size(); ++r) {
            if (floor_chunks[r] + one_state_chunks + req_kv_chunks > pool_chunks[r])
                return make_error("--max-context {} ({} pages, {:.2f} GiB KV) does not fit in device {}'s {:.2f} GiB "
                                  "elastic VRAM pool alongside the {:.2f} GiB expert cache floor and {} state slots "
                                  "(max fitting context: {} tokens); lower --max-context or --keep-free-vram-mib",
                                  o.max_context, req_pages, gib(int64_t(req_kv_chunks * unit)), devs[r],
                                  gib(int64_t(plan.ranks[r].elastic_pool)), gib(int64_t(floor_chunks[r] * unit)),
                                  seq_slots, max_kv_pages_by_vram * kPageTokens);
        }
        max_pages = req_pages;
    } else {
        if (max_kv_pages_by_vram < 1)
            return make_error("too little memory on device {} for the minimum configuration: no KV page fits in the "
                              "{:.2f} GiB elastic pool alongside the expert cache floor; lower --keep-free-vram-mib",
                              devs[bottleneck_r], gib(int64_t(plan.ranks[bottleneck_r].elastic_pool)));
        max_pages = max_kv_pages_by_vram;
        if (use_kv_tier) {
            const uint64_t kv_ram_cap =
                (o.kv_ram_offload == KvRamOffload::Auto && ram_for_kv_and_prefix > auto_ram_headroom)
                    ? (ram_for_kv_and_prefix - auto_ram_headroom)
                    : ram_for_kv_and_prefix;
            const int max_kv_pages_by_ram = int(std::min<uint64_t>(
                kv_ram_cap / (uint64_t(host_kv_page_bytes) * host_kv_copies), uint64_t(model_max_pages)));
            max_pages = std::min(max_pages, max_kv_pages_by_ram);
            if (max_pages < 1)
                return make_error("too little RAM for --kv-ram-offload: available RAM after pinning experts ({:.2f} "
                                  "GiB) cannot hold 1 KV page; lower --keep-free-ram-mib or pass --kv-ram-offload off",
                                  gib(int64_t(ram_for_kv_and_prefix)));
        }
    }
    if (use_kv_tier && o.max_context > 0) {
        const uint64_t need_ram = uint64_t(max_pages) * uint64_t(host_kv_page_bytes) * host_kv_copies;
        if (need_ram > ram_for_kv_and_prefix)
            return make_error("--max-context {} with --kv-ram-offload needs {:.2f} GiB of pinned RAM, but only {:.2f} "
                              "GiB is available after experts; lower --max-context or --keep-free-ram-mib",
                              o.max_context, gib(int64_t(need_ram)), gib(int64_t(ram_for_kv_and_prefix)));
    }
    plan.max_context = max_pages * kPageTokens;
    m.prefill_max_tokens = std::min(plan.max_chunk, plan.max_context);
    m.initial_kv_pages = std::min(m.kv_step_pages, max_pages);
    plan.initial_kv_tokens = m.initial_kv_pages * kPageTokens;

    // 8. Reserve fixed decode + elastic prefill buffers on the permanent ChunkPool, plus elastic KvPool, StateSlots,
    // and MoeExecutor on every rank.
    const int max_slots =
        !has_state
            ? 0
            : (use_prefix_cache
                   ? std::max(cap * seq_slots, int(std::min<size_t>(min_pool_chunks_all * unit / state_bytes, 1 << 20)))
                   : cap);
    // Live MemAvailable floor for lazy host pinning (KvSlabTable / HostTier). Honors keep_free_ram_bytes directly
    // unless a test set keep_free_ram_bytes near MemTotal (above current MemAvailable) just to cap ram_budget.
    const uint64_t live_ram_floor = o.keep_free_ram_bytes <= avail_ram_now / 2 ? o.keep_free_ram_bytes : 0;
    const bool replicated_kv_tier = use_kv_tier && sp.kv[0].sharing == KvSharing::Replicated && tp_size > 1;
    std::shared_ptr<KvSlabTable> shared_kv_host;
    if (replicated_kv_tier) {
        AM_TRY(shared_kv_host,
               KvSlabTable::create(host_kv_page_bytes, max_pages, m.initial_kv_pages, live_ram_floor));
    }
    std::vector<const KvSlabTable*> seen_tables;
    uint64_t kv_host_pinned_now = 0;
    uint64_t kv_host_max_reserve = 0;
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        Rank& rk = m.ranks[r];
        AM_CHECK(rk.model->reserve_elastic(
            *rk.chunk_pool, m.decode_limits(cap, plan.max_context),
            m.prefill_limits(std::max(m.prefill_max_tokens, decode_max_tok), plan.max_context)));
        if (use_kv_tier) {
            const bool is_writer = !replicated_kv_tier || r == 0;
            AM_TRY(KvPool kv,
                   KvPool::create_tiered(*rk.chunk_pool, sp.kv[0], max_pages, m.initial_kv_pages, tier_cache_blocks,
                                         shared_kv_host, is_writer, live_ram_floor));
            const KvSlabTable* tbl = kv.tier_host_table().get();
            if (tbl != nullptr && std::ranges::find(seen_tables, tbl) == seen_tables.end()) {
                seen_tables.push_back(tbl);
                kv_host_pinned_now += tbl->pinned_bytes();
                kv_host_max_reserve += tbl->max_bytes();
            }
            rk.kv.push_back(std::move(kv));
        } else {
            for (const KvGeometry& g : sp.kv) {
                AM_TRY(KvPool kv, KvPool::create(*rk.chunk_pool, g, max_pages, m.initial_kv_pages));
                rk.kv.push_back(std::move(kv));
            }
        }
        if (has_state) {
            AM_TRY(StateSlots states, StateSlots::create(*rk.chunk_pool, sp.state, max_slots, /*initial_slots=*/1));
            rk.states.emplace(std::move(states));
        }
    }
    plan.ram_pinned += kv_host_pinned_now;
    if (m.tp)
        m.tp->set_rank0_logits(m.r0().model->logits_ptr());
    if (m.tp_b)
        m.tp_b->set_rank0_logits(m.r0().model->logits_ptr());
    if (use_prefix_cache) {
        AM_TRY(const uint64_t available, available_ram_bytes());
        // Reserve worst-case lazy KvSlabTable growth ahead of the prefix cache so HostTier cannot starve active KV.
        const uint64_t kv_future_growth =
            kv_host_max_reserve > kv_host_pinned_now ? kv_host_max_reserve - kv_host_pinned_now : 0;
        const uint64_t reserved_pinned = plan.ram_pinned + kv_future_growth;
        const uint64_t budget_left = plan.ram_budget > reserved_pinned ? plan.ram_budget - reserved_pinned : 0;
        const uint64_t avail_left = available > kv_future_growth ? available - kv_future_growth : 0;
        const uint64_t ram_left_for_tier = std::min(budget_left, avail_left);
        plan.ram_tier =
            o.prefix_cache_ram_bytes ? std::min(ram_left_for_tier, *o.prefix_cache_ram_bytes) : ram_left_for_tier;
        // The cache's blocks must hold whole units of every table's pages and at least one state slot. Make the
        // block a multiple of every table page unit (LCM), then round up to cover a slot; a shared block size that
        // is not a multiple of a smaller table's page wastes its tail in per-block allocation.
        size_t page_lcm = 1;
        for (size_t t = 0; t < n_kv_tables; ++t) {
            const size_t bytes = use_kv_tier
                                     ? (replicated_kv_tier ? side_kv_page_bytes : side_kv_page_bytes + host_kv_page_bytes)
                                     : table_page_bytes[t];
            if (bytes == 0)
                continue;
            const size_t g = std::gcd(page_lcm, bytes);
            if (page_lcm > std::numeric_limits<size_t>::max() / (bytes / g))
                return make_error("Engine::create: KV page sizes are too large for a shared RAM-tier block");
            page_lcm = page_lcm / g * bytes;
        }
        const size_t st_b = has_state ? m.r0().states->bytes_per_slot() : 0;
        const size_t slots_per_block = st_b == 0 ? 0 : ceil_div(st_b, page_lcm);
        if (slots_per_block > 0 && page_lcm > std::numeric_limits<size_t>::max() / slots_per_block)
            return make_error("Engine::create: RAM-tier block size overflows");
        const size_t block = std::max(page_lcm, slots_per_block * page_lcm);
        if (replicated_kv_tier) {
            const uint64_t page_total = uint64_t(tp_size) * side_kv_page_bytes + host_kv_page_bytes;
            const uint64_t shared_kv_ram =
                page_total > 0 ? uint64_t((__uint128_t(plan.ram_tier) * host_kv_page_bytes) / page_total) : 0;
            const uint64_t per_rank_ram = (plan.ram_tier - shared_kv_ram) / uint64_t(tp_size);
            const size_t kv_pages_per_blk = std::max<size_t>(1, (size_t(8) << 20) / host_kv_page_bytes);
            const size_t shared_kv_block = kv_pages_per_blk * host_kv_page_bytes;
            m.shared_kv_host_tier.emplace(shared_kv_ram, shared_kv_block, live_ram_floor);
            for (size_t r = 0; r < m.ranks.size(); ++r) {
                Rank& rk = m.ranks[r];
                rk.host_tier.emplace(per_rank_ram, block, live_ram_floor);
                rk.kv[0].attach_host(*rk.host_tier, r == 0 ? &*m.shared_kv_host_tier : nullptr);
                if (rk.states)
                    rk.states->attach_host(*rk.host_tier);
            }
        } else {
            const uint64_t per_rank_ram = plan.ram_tier / uint64_t(tp_size);
            for (Rank& rk : m.ranks) {
                rk.host_tier.emplace(per_rank_ram, block, live_ram_floor);
                for (KvPool& kv : rk.kv)
                    kv.attach_host(*rk.host_tier);
                if (rk.states)
                    rk.states->attach_host(*rk.host_tier);
            }
        }
        std::vector<int> windows;
        windows.reserve(n_kv_tables);
        for (const KvGeometry& g : sp.kv)
            windows.push_back(g.window);
        m.cache.emplace(kPageTokens, o.older_snapshot_spacing, std::move(windows));
    }

    if (has_moe) {
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            Rank& rk = m.ranks[r];
            const size_t free_for_cache = rk.chunk_pool->free_chunks();
            if (floor_chunks[r] > free_for_cache)
                return make_error("too little memory on device {} for the minimum configuration: expert cache floor "
                                  "({:.2f} GiB) does not fit in the {:.2f} GiB left in the elastic pool after initial "
                                  "KV and 1 state slot; lower --keep-free-vram-mib",
                                  rk.device, gib(int64_t(floor_chunks[r] * unit)), gib(int64_t(free_for_cache * unit)));

            size_t init_cache_lo = min_cache_floor[r];
            size_t init_cache_hi = std::max(init_cache_lo, plan.ranks[r].elastic_pool * 2) + 1;
            while (init_cache_hi - init_cache_lo > 1) {
                const size_t mid = init_cache_lo + (init_cache_hi - init_cache_lo) / 2;
                (MoeExecutor::cache_chunks_for(*rk.store, mid, unit) <= free_for_cache ? init_cache_lo
                                                                                       : init_cache_hi) = mid;
            }
            if (rank_vram_resident[r])
                init_cache_lo = max_cache_req;
            if (o.cache_bytes > 0) {
                if (MoeExecutor::cache_chunks_for(*rk.store, o.cache_bytes, unit) > free_for_cache)
                    return make_error("--debug cache-mib {}: on device {}, the expert cache must be between its floor "
                                      "{:.0f} MiB and the {:.0f} MiB that fit the elastic pool",
                                      o.cache_bytes >> 20, rk.device, mib(int64_t(min_cache_floor[r])),
                                      mib(int64_t(init_cache_lo)));
                init_cache_lo = o.cache_bytes;
            }
            AM_TRY(MoeExecutor moe, MoeExecutor::create(*rk.store, *rk.chunk_pool, decode_max_tok, max_cache_req,
                                                        init_cache_lo, m.prefill_max_tokens, &cpu,
                                                        /*populate_vram=*/true));
            rk.moe.emplace(std::move(moe));
            if (m.cpu_pools[r])
                AM_CHECK(rk.moe->attach_cpu_pool(&*m.cpu_pools[r]));
        }
    }
    // Every weight tensor has been read into VRAM or pinned RAM; drop any remaining OS page-cache tail.
    model.drop_page_cache();
    for (const DraftConfig& d : o.drafts)
        if (d.model != nullptr)
            d.model->drop_page_cache();

    // One line per rank: store, cache bound at the target context, residency, pool and why, cores.
    for (size_t r = 0; r < m.ranks.size() && has_moe; ++r) {
        const Rank& rk = m.ranks[r];
        const double residency =
            rk.store->bytes() > 0 ? double(rk.moe->cache_bytes()) / double(rk.store->bytes()) : 1.0;
        std::string pool_state;
        if (m.cpu_pools[r]) {
            pool_state = std::format("on ({} workers{})", m.cpu_pools[r]->n_threads(),
                                     cpu_force_pool && cpu_experts_fit[r] ? ", --debug" : ", store > cache bound");
        } else {
            pool_state = std::format("off ({})", cpu_pool_off_reason(r));
        }
        log_info("cpu offload rank {}/{}: {:.2f} GiB store, {:.2f} GiB cache bound at {} tokens, {:.0f}% residency, "
                 "pool {}",
                 r, m.ranks.size(), gib(int64_t(rk.store->bytes())), gib(cpu_cache_bound[r]), cpu_target_context,
                 residency * 100.0, pool_state);
    }

    // Startup HostProfile probe and initial TunedParams derivation per rank with an attached CPU pool.
    const bool run_probe = has_moe && m.has_cpu_pools() && o.autotune && o.dump_dir.empty();
    std::vector<TunedParams> tp_params(m.ranks.size());
    std::vector<double> init_residency(m.ranks.size(), 1.0);
    bool any_probed = false;
    for (size_t r = 0; r < m.ranks.size() && has_moe; ++r) {
        Rank& rk = m.ranks[r];
        if (rk.store && rk.store->bytes() > 0)
            init_residency[r] = double(rk.moe->cache_bytes()) / double(rk.store->bytes());
        tp_params[r] = {
            .cpu_workers = m.cpu_pools[r] ? m.cpu_pools[r]->n_threads() : 0,
            .decode_share = std::nullopt,
            .routed_share = 0.35f,
            .stream_cutoff = MoeExecutor::kDefaultStreamCutoff,
        };
        if (run_probe && m.cpu_pools[r]) {
            const H2dProbe* pre = premeasured_h2d[r] ? &*premeasured_h2d[r] : nullptr;
            if (auto prof = probe_host(*rk.store, *m.cpu_pools[r], rk.device, cpu, o.probe_min_h2d_s, 1.0, pre)) {
                const HostProfile& hp = prof.value();
                rk.host_profile.emplace(hp);
                any_probed = true;
                rk.moe->set_span_cpu_cost(hp.cpu_us, hp.cpu_token_us, hp.fetch_us);
                tp_params[r] = derive_initial_params(hp, init_residency[r], m.n_expert, m.n_expert_used);
                log_info("host profile (GPU {}): PCIe {}.0 x{}, H2D {:.1f} GB/s ({:.0f} us/exp); CPU {} {} workers, "
                         "{:.1f} GB/s ({:.0f} us/exp, spin {:.0f} us/exp, +{:.1f} us/tok); concurrent H2D {:.1f} + CPU "
                         "{:.1f} GB/s",
                         rk.device, hp.pcie.gen, hp.pcie.width, hp.h2d_gb_s, hp.fetch_us, cpu_isa_name(hp.cpu_isa),
                         hp.cpu_workers, hp.cpu_gb_s, hp.cpu_us, hp.cpu_service_us, hp.cpu_token_us,
                         hp.concurrent_h2d_gb_s, hp.concurrent_cpu_gb_s);
            } else {
                log_warn("autotune: host probe skipped on GPU {} ({})", rk.device, prof.error().message);
            }
        }
    }

    if (has_moe) {
        // Choose which rank(s) ShareTuner drives: lockstep (-1) when both GPUs are symmetric, or the single
        // bottleneck (lower residency, tie-break lower H2D) rank when asymmetric.
        std::vector<size_t> probed_ranks;
        for (size_t r = 0; r < m.ranks.size(); ++r)
            if (m.ranks[r].host_profile)
                probed_ranks.push_back(r);
        if (probed_ranks.size() == 1) {
            m.decode_tuner_rank = int(probed_ranks[0]);
        } else if (probed_ranks.size() == 2) {
            const double res_diff = std::abs(init_residency[0] - init_residency[1]);
            const bool same_workers = m.ranks[0].host_profile->cpu_workers == m.ranks[1].host_profile->cpu_workers;
            if (res_diff <= 0.05 && same_workers) {
                m.decode_tuner_rank = -1;
            } else {
                const bool r1_bottleneck = (init_residency[1] < init_residency[0] - 1e-6) ||
                                           (std::abs(init_residency[1] - init_residency[0]) <= 1e-6 &&
                                            m.ranks[1].host_profile->h2d_gb_s < m.ranks[0].host_profile->h2d_gb_s);
                m.decode_tuner_rank = r1_bottleneck ? 1 : 0;
            }
        }

        // Apply each knob: explicit --debug override locks that knob; otherwise autotune owns it.
        if (o.decode_fetch_share.has_value()) {
            m.tune_decode.store(false, std::memory_order_release);
            m.decode_share_cfg.store(*o.decode_fetch_share, std::memory_order_release);
            if (m.has_cpu_pools() && *o.decode_fetch_share >= 0.0f) {
                for (size_t r = 0; r < m.ranks.size(); ++r) {
                    if (!m.rank_has_cpu_pool(r))
                        continue;
                    Rank& rk = m.ranks[r];
                    gpu::set_device(rk.device);
                    rk.moe->set_decode_fetch_share(*o.decode_fetch_share, rk.stream->get());
                    rk.applied_decode_share = *o.decode_fetch_share;
                }
            }
        } else if (run_probe && any_probed) {
            const size_t seed_r = m.decode_tuner_rank >= 0 ? size_t(m.decode_tuner_rank) : probed_ranks[0];
            m.decode_seed_index = ShareTuner::snap(tp_params[seed_r].decode_share);
            m.tune_decode.store(true, std::memory_order_release);
            for (size_t r = 0; r < m.ranks.size(); ++r) {
                Rank& rk = m.ranks[r];
                rk.seeded_decode_share = tp_params[r].decode_share;
                if (m.rank_has_cpu_pool(r) && tp_params[r].decode_share) {
                    gpu::set_device(rk.device);
                    rk.moe->set_decode_fetch_share(*tp_params[r].decode_share, rk.stream->get());
                    rk.applied_decode_share = *tp_params[r].decode_share;
                }
            }
        }

        if (o.routed_fetch_share.has_value()) {
            m.tune_routed = false;
            const bool want_routed = *o.routed_fetch_share >= 0.0f && o.dump_dir.empty();
            for (size_t r = 0; r < m.ranks.size(); ++r) {
                Rank& rk = m.ranks[r];
                rk.routed_use_cpu = m.rank_has_cpu_pool(r) && want_routed;
                rk.moe->set_routed_use_cpu(rk.routed_use_cpu);
                if (rk.routed_use_cpu) {
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_fetch_share(*o.routed_fetch_share, rk.stream->get());
                    rk.applied_routed_share = *o.routed_fetch_share;
                }
            }
        } else if (run_probe && any_probed) {
            m.tune_routed = true;
            for (size_t r = 0; r < m.ranks.size(); ++r) {
                Rank& rk = m.ranks[r];
                rk.routed_use_cpu = rk.host_profile && tp_params[r].routed_share.has_value();
                rk.moe->set_routed_use_cpu(rk.routed_use_cpu);
                if (rk.routed_use_cpu && tp_params[r].routed_share) {
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_fetch_share(*tp_params[r].routed_share, rk.stream->get());
                    rk.applied_routed_share = *tp_params[r].routed_share;
                }
            }
        } else {
            for (Rank& rk : m.ranks) {
                rk.routed_use_cpu = false;
                rk.moe->set_routed_use_cpu(false);
            }
        }

        int init_cutoff = o.stream_cutoff.value_or(MoeExecutor::kDefaultStreamCutoff);
        if (!o.stream_cutoff.has_value() && any_probed) {
            const size_t cut_r = m.decode_tuner_rank >= 0 ? size_t(m.decode_tuner_rank) : probed_ranks[0];
            init_cutoff = tp_params[cut_r].stream_cutoff;
        }
        for (Rank& rk : m.ranks) {
            rk.moe->set_stream_cutoff(init_cutoff);
            rk.last_tuned_cache_bytes = rk.moe->cache_bytes();
        }
        if (!o.stream_cutoff.has_value() && o.autotune && o.dump_dir.empty() &&
            (tp_size > 1 || (run_probe && any_probed))) {
            m.tune_cutoff = true;
            const int cutoff_hi = std::max(4096, std::min({plan.max_chunk, m.prefill_max_tokens, 16384}));
            m.cutoff_tuner.emplace(init_cutoff, 512, cutoff_hi);
        }
        m.sync_all_streams();

        for (size_t r = 0; r < m.ranks.size(); ++r) {
            const Rank& rk = m.ranks[r];
            const bool has_pool = m.rank_has_cpu_pool(r);
            const std::string decode_desc =
                o.decode_fetch_share
                    ? (*o.decode_fetch_share < 0.0f ? std::string("plain (--debug)")
                                                    : std::format("split {:.2f} (--debug)", *o.decode_fetch_share))
                    : (!has_pool
                           ? std::string("plain (no CPU pool)")
                           : (!rk.host_profile
                                  ? std::string("plain (autotune off)")
                                  : (m.tune_decode.load() && (m.decode_tuner_rank < 0 || m.decode_tuner_rank == int(r))
                                         ? (tp_params[r].decode_share
                                                ? std::format("split {:.2f} (online)", *tp_params[r].decode_share)
                                                : std::string("plain (online)"))
                                         : (rk.seeded_decode_share
                                                ? std::format("split {:.2f} (probe)", *rk.seeded_decode_share)
                                                : std::string("plain (probe)")))));
            const std::string routed_desc =
                o.routed_fetch_share
                    ? (*o.routed_fetch_share < 0.0f ? std::string("GPU-only (--debug)")
                                                    : std::format("hybrid {:.2f} (--debug)", *o.routed_fetch_share))
                    : (!rk.host_profile
                           ? (has_pool ? std::string("GPU-only (autotune off)") : std::string("GPU-only (no CPU pool)"))
                           : (rk.routed_use_cpu ? std::format("hybrid {:.2f} (probe)", *tp_params[r].routed_share)
                                                : std::string("GPU-only (high residency)")));
            log_info("autotune (GPU {}): decode {}, routed prefill {}, cutoff {} tokens ({}), cache residency {:.0f}%",
                     rk.device, decode_desc, routed_desc, init_cutoff,
                     o.stream_cutoff ? "--debug" : (m.tune_cutoff ? "online" : "default"), init_residency[r] * 100.0);
        }
    }

    // 9. Capture final decode graphs once over the permanent fixed decode + VirtualBuffer addresses.
    const Stopwatch capture;
    if (m.use_graphs)
        AM_CHECK(m.capture_decode_graphs(plan.max_context));
    const double capture_ms = capture.elapsed_ms();

    // 10. Finalize and log the memory plan (per GPU when TP=2).
    plan.kv = m.mapped_kv_bytes();
    plan.states = has_state ? m.r0().states->mapped_bytes() : 0;
    const size_t p2p_bytes = (m.tp ? m.tp->device_bytes() : 0) + (m.tp_b ? m.tp_b->device_bytes() : 0);
    plan.workspace = m.r0().model->fixed_step_bytes() + (has_moe ? m.r0().moe->scratch_bytes() : 0) +
                     m.sampler_dev->bytes() + p2p_bytes + verify_scratch_bytes + m.r0().kv[0].tier_vram_bytes();
    plan.cache = has_moe ? m.r0().moe->cache_bytes() : 0;
    plan.cache_mapped = has_moe ? m.r0().moe->mapped_cache_bytes() : 0;
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        const Rank& rk = m.ranks[r];
        RankMemoryPlan& rp = plan.ranks[r];
        rp.dense = rk.model->dense_bytes();
        rp.cache = rk.moe ? rk.moe->cache_bytes() : 0;
        rp.cache_mapped = rk.moe ? rk.moe->mapped_cache_bytes() : 0;
        rp.cache_floor = rk.cache_floor;
        const size_t r_workspace = rk.model->fixed_step_bytes() + (rk.moe ? rk.moe->scratch_bytes() : 0) +
                                   (r == 0 ? m.sampler_dev->bytes() : 0) + p2p_bytes + verify_scratch_bytes +
                                   rk.kv[0].tier_vram_bytes();
        const uint64_t r_drafters = r == 0 ? plan.drafters : 0;
        const int64_t r_used = used_rank(r);
        rp.unaccounted = r_used - int64_t(rp.dense + r_drafters + rp.elastic_pool + r_workspace + plan.graphs);
        rp.left = rank_engine_budget[r] - r_used;
    }
    plan.unaccounted = plan.ranks[0].unaccounted;
    plan.left = plan.ranks[0].left;
    m.record_snapshot();

    log_info("engine: {} GPU{}, {} sequences{}, context {} ({}), prefill chunk {} solo / {} concurrent", tp_size,
             tp_size == 1 ? "" : "s", cap,
             cap == o.max_seqs ? std::string() : std::format(" (lowered from {})", o.max_seqs), plan.max_context,
             o.max_context > 0 ? "from --max-context" : "auto", m.prefill_max_tokens, m.concurrent_max_chunk);
    if (m.use_graphs)
        log_info("engine: decode graphs 1..{} sequences x {} bucket{}, {:.0f} ms capture, {}; prefill eager", cap,
                 m.graph_buckets.size(), m.graph_buckets.size() == 1 ? "" : "s", capture_ms,
                 m.has_cpu_pools() ? "plain + CPU-split" : "plain");
    else
        log_info("engine: decode eager ({})", o.decode_graphs ? "dump syncs in-step" : "--debug graphs=off");
    log_info("memory plan: context {:.2f} GiB, dense {:.2f} GiB/GPU, drafters {:.2f} GiB (rank 0), workspace {:.0f} "
             "MiB, graphs {:.0f} MiB",
             gib(int64_t(plan.context)), gib(int64_t(plan.dense)), gib(int64_t(plan.drafters)),
             mib(int64_t(plan.workspace)), mib(int64_t(plan.graphs)));
    if (plan.vision > 0)
        log_info("memory plan: vision headroom {:.0f} MiB for image embedding buffers", mib(int64_t(plan.vision)));
    if (tp_size == 1) {
        log_info("memory plan: elastic pool {:.2f} GiB ({} x {} MiB, sized after {:.0f} ms warm-up): KV {:.2f} GiB "
                 "mapped ({}/{} tokens, {}), states {:.2f} GiB ({} slots), expert cache {:.2f} GiB logical / {:.2f} "
                 "GiB mapped ({}, floor {:.2f} GiB), {} chunks free",
                 gib(int64_t(plan.elastic_pool)), m.r0().chunk_pool->total_chunks(), unit >> 20, warm_ms,
                 gib(int64_t(plan.kv)), plan.initial_kv_tokens, plan.max_context, kv_type_name(sp.kv[0].kv_type),
                 gib(int64_t(plan.states)), max_slots, gib(int64_t(plan.cache)), gib(int64_t(plan.cache_mapped)),
                 o.cache_bytes > 0 ? "capped by --debug cache-mib" : "all remaining chunks",
                 gib(int64_t(plan.cache_floor)), m.r0().chunk_pool->free_chunks());
        log_info("memory plan: unaccounted {:.0f} MiB, {:.0f} MiB free", mib(plan.unaccounted), mib(plan.left));
    } else {
        log_info("memory plan: shared elastic layout (sized after {:.0f} ms warm-up): KV {:.2f} GiB/GPU mapped "
                 "({}/{} tokens, {}), states {:.2f} GiB/GPU ({} slots)",
                 warm_ms, gib(int64_t(plan.kv)), plan.initial_kv_tokens, plan.max_context,
                 kv_type_name(sp.kv[0].kv_type), gib(int64_t(plan.states)), max_slots);
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            const Rank& rk = m.ranks[r];
            const RankMemoryPlan& rp = plan.ranks[r];
            log_info("memory plan: GPU {} (rank {}) elastic pool {:.2f} GiB ({} x {} MiB): expert cache {:.2f} GiB "
                     "logical / {:.2f} GiB mapped ({}, floor {:.2f} GiB), {} chunks free, unaccounted {:.0f} MiB, "
                     "{:.0f} MiB free",
                     rp.device, r, gib(int64_t(rp.elastic_pool)), rk.chunk_pool->total_chunks(), unit >> 20,
                     gib(int64_t(rp.cache)), gib(int64_t(rp.cache_mapped)),
                     rp.vram_resident_experts
                         ? "VRAM-resident"
                         : (o.cache_bytes > 0 ? "capped by --debug cache-mib" : "all remaining chunks"),
                     gib(int64_t(rp.cache_floor)), rk.chunk_pool->free_chunks(), mib(rp.unaccounted), mib(rp.left));
        }
    }
    if (m.cache) {
        log_info("prefix cache: snapshot per request at turn edge (>= {} tokens), {:.1f} MiB/GPU; older snapshots in "
                 "RAM, >= {} tokens apart",
                 PrefixCache::kTurnEdgeMargin, mib(int64_t(has_state ? m.r0().states->bytes_per_slot() : 0)),
                 o.older_snapshot_spacing);
        log_info("prefix cache: RAM tier {:.2f} GiB (cap {}, {:.2f} GiB budget), {:.1f} MiB blocks pinned on first use",
                 gib(int64_t(plan.ram_tier)),
                 o.prefix_cache_ram_bytes ? std::format("{:.2f} GiB", gib(int64_t(*o.prefix_cache_ram_bytes)))
                                          : std::string("auto"),
                 gib(int64_t(plan.ram_budget)), mib(int64_t(m.r0().host_tier->block_bytes())));
    } else {
        log_info("prefix cache: off (--debug prefix-cache=off)");
    }
    if (m.verify_max_w > 1) {
        log_info("speculative decoding: {}, W={}, max_seqs={}, scratch {:.0f} MiB/GPU", m.drafts.config_text(),
                 m.verify_max_w, cap, mib(int64_t(verify_scratch_bytes)));
    } else {
        log_info("speculative decoding: off (--spec not set)");
    }
    if (use_kv_tier) {
        log_info("KV RAM tier: on ({}), {:.2f}/{:.2f} GiB pinned host K/V ({}), {:.0f} MiB VRAM cache ({} blocks x {} "
                 "tok/layer)",
                 o.kv_ram_offload == KvRamOffload::On ? "--kv-ram-offload on" : "auto",
                 gib(int64_t(m.r0().kv[0].tier_host_bytes())), gib(int64_t(m.r0().kv[0].tier_host_max_bytes())),
                 replicated_kv_tier ? std::format("shared across {} GPUs", tp_size) : std::string("per GPU"),
                 mib(int64_t(m.r0().kv[0].tier_vram_bytes())), tier_cache_blocks, sp.kv[0].block_tokens);
    } else {
        log_info("KV RAM tier: off ({})", o.kv_ram_offload == KvRamOffload::Off ? "--kv-ram-offload off" : "auto");
    }
    return Engine(std::move(impl));
}

} // namespace am
