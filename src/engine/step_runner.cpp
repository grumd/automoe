#include "engine/engine_internal.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace am {

using namespace engine_detail;

Status Engine::Impl::carve_sampler(int max_seqs) {
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(device, sampler_bytes(max_seqs, verify_max_w, n_vocab)));
    const size_t params_bytes = align_up(size_t(max_seqs) * sizeof(kernels::SamplingParams));
    const size_t sampled_bytes = align_up(size_t(max_seqs) * sizeof(int32_t));
    const size_t spec_draft_bytes =
        verify_max_w > 1 ? align_up(size_t(max_seqs) * size_t(verify_max_w) * sizeof(int32_t)) : 0;
    const size_t spec_i32_bytes = verify_max_w > 1 ? align_up(size_t(max_seqs) * sizeof(int32_t)) : 0;
    const size_t spec_cand_n =
        verify_max_w > 1 ? size_t(max_seqs) * size_t(verify_max_w - 1) * size_t(kernels::kDraftCandidates) : 0;
    const size_t spec_cand_id_bytes = verify_max_w > 1 ? align_up(spec_cand_n * sizeof(int32_t)) : 0;
    const size_t spec_cand_q_bytes = verify_max_w > 1 ? align_up(spec_cand_n * sizeof(float)) : 0;
    const size_t spec_cand_bytes = spec_cand_id_bytes + spec_cand_q_bytes;
    const size_t host_bytes = params_bytes + sampled_bytes +
                              (verify_max_w > 1 ? 2 * (spec_draft_bytes + spec_i32_bytes + spec_cand_bytes) : 0);
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    auto* d = static_cast<std::byte*>(dev.data());
    auto* h = static_cast<std::byte*>(host.host());
    params_dev = reinterpret_cast<kernels::SamplingParams*>(d);
    size_t doff = params_bytes;
    if (verify_max_w > 1) {
        spec_drafts_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_draft_bytes;
        spec_slot_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_i32_bytes;
        spec_n_acc_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_i32_bytes;
        spec_cand_ids_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_cand_id_bytes;
        spec_cand_q_dev = reinterpret_cast<float*>(d + doff);
        doff += spec_cand_q_bytes;
    }
    sample_ws = d + doff;
    sample_ws_bytes = dev.bytes() - doff;

    params_host = reinterpret_cast<kernels::SamplingParams*>(h);
    size_t hoff = params_bytes;
    sampled_ids = reinterpret_cast<int32_t*>(h + hoff);
    hoff += sampled_bytes;
    if (verify_max_w > 1) {
        spec_drafts_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_draft_bytes;
        spec_out_tokens_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_draft_bytes;
        spec_slot_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_i32_bytes;
        spec_n_acc_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_i32_bytes;
        spec_cand_ids_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_cand_id_bytes;
        spec_cand_q_host = reinterpret_cast<float*>(h + hoff);
        hoff += spec_cand_q_bytes;
    }
    sampler_dev.emplace(std::move(dev));
    sampler_host.emplace(std::move(host));
    return {};
}

// The capturable part of a step on rank `r`: the model, and on rank 0 one token per sampled row.
Status Engine::Impl::enqueue_step(size_t r, const StepShape& shape, int n_sampled, const char* dump,
                                  const ModelRuntime& rt) {
    Rank& rk = ranks[r];
    AM_TRY(const float* logits, rk.model->enqueue(shape, rt, rk.stream->get(), r == 0 ? dump : nullptr));
    if (r == 0)
        last_logits = logits;
    if (r == 0 && n_sampled > 0) {
        gpu::copy_async(params_dev, params_host, size_t(n_sampled) * sizeof(kernels::SamplingParams), *rk.stream);
        kernels::sample_tokens(logits, n_sampled, n_vocab, params_dev, sampled_ids, sample_ws, sample_ws_bytes,
                               rk.stream->get());
    }
    return {};
}

// The capturable part of a batched verify step (n_seqs x W) on rank `r`:
// non-mutating trunk forward + speculative acceptance + on-device StateSlots::commit(L) (rank 0).
Status Engine::Impl::enqueue_verify(size_t r, const StepShape& shape, const ModelRuntime& rt) {
    Rank& rk = ranks[r];
    AM_TRY(const float* logits, rk.model->enqueue(shape, rt, rk.stream->get(), nullptr));
    if (r == 0) {
        const int n_seqs = int(shape.n_seqs);
        const int W = int(shape.n_seq_tokens);
        gpu::copy_async(params_dev, params_host, size_t(n_seqs) * sizeof(kernels::SamplingParams), *rk.stream);
        if (W > 1)
            gpu::copy_async(spec_drafts_dev, spec_drafts_host, size_t(n_seqs) * size_t(W - 1) * sizeof(int32_t),
                            *rk.stream);
        gpu::copy_async(spec_slot_dev, spec_slot_host, size_t(n_seqs) * sizeof(int32_t), *rk.stream);
        const size_t n_cand = size_t(std::min(kernels::kDraftCandidates, int(n_vocab)));
        const size_t cand_n = size_t(n_seqs) * size_t(W - 1) * n_cand;
        if (cand_n > 0) {
            gpu::copy_async(spec_cand_ids_dev, spec_cand_ids_host, cand_n * sizeof(int32_t), *rk.stream);
            gpu::copy_async(spec_cand_q_dev, spec_cand_q_host, cand_n * sizeof(float), *rk.stream);
        }
        kernels::speculative_accept(logits, n_seqs, W, n_vocab, params_dev, spec_drafts_dev, spec_cand_ids_dev,
                                    spec_cand_q_dev, int64_t(n_cand), spec_out_tokens_host, spec_n_acc_dev, sample_ws,
                                    sample_ws_bytes, rk.stream->get(), /*block_verify=*/drafts.block_verify());
        if (rk.states && rk.verify_scratch)
            rk.states->commit(spec_slot_dev, spec_n_acc_dev, n_seqs, W, *rk.verify_scratch, *rk.stream);
        gpu::copy_async(spec_n_acc_host, spec_n_acc_dev, size_t(n_seqs) * sizeof(int32_t), *rk.stream);
    }
    return {};
}

// Decode graphs for every (context bucket, sequence count) on every rank. They hold the VirtualBuffers' fixed
// addresses, so they stay valid across elastic resizes. The driver keeps a destroyed graph's memory for the next one,
// so the first capture measures what the graphs cost.
Status Engine::Impl::capture_decode_graphs(int max_context) {
    const bool first = plan.graphs == 0 && r0().decode_graphs.empty();
    for (Rank& rk : ranks) {
        rk.decode_graphs.clear();
        rk.decode_split_graphs.clear();
        rk.verify_graphs.clear();
        rk.verify_split_graphs.clear();
    }
    graph_buckets.clear();
    if (max_context > kShortGraphContext)
        graph_buckets.push_back(kShortGraphContext);
    graph_buckets.push_back(max_context);

    std::vector<int64_t> free_before(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r)
        free_before[r] = int64_t(gpu::vram_free(ranks[r].device));

    for (size_t r = 0; r < ranks.size(); ++r) {
        Rank& rk = ranks[r];
        gpu::set_device(rk.device);
        // Placeholder seq 1 for doorbell wait nodes; Graph::launch patches them to each step's monotonic seq.
        const ModelRuntime capture_rt = runtime(r, 1);
        auto capture_arm = [&](bool split, std::vector<gpu::Graph>& out_graphs) -> Status {
            if (rk.moe) {
                rk.moe->set_decode_use_cpu(split);
                if (split)
                    rk.moe->begin_decode_step(1, /*use_cpu=*/false);
            }
            for (int bucket_ctx : graph_buckets) {
                for (int n = 1; n <= plan.max_seqs; ++n) {
                    gpu::Graph::begin_capture(*rk.stream);
                    const Status enqueued = enqueue_step(r, decode_shape(n, bucket_ctx), n, nullptr, capture_rt);
                    Result<gpu::Graph> graph = gpu::Graph::end_capture(*rk.stream);
                    AM_CHECK(enqueued);
                    if (!graph)
                        return graph.error();
                    out_graphs.push_back(std::move(graph).value());
                }
            }
            return {};
        };
        if (rk.moe) {
            rk.moe->set_routed_use_cpu(false);
            rk.moe->set_prefill_streamed(false);
        }
        AM_CHECK(capture_arm(false, rk.decode_graphs));
        if (r < cpu_pools.size() && cpu_pools[r].has_value())
            AM_CHECK(capture_arm(true, rk.decode_split_graphs));
        if (verify_max_w > 1) {
            const ModelRuntime verify_rt = runtime(r, 1, /*verify=*/true);
            auto capture_verify_arm = [&](bool split, std::vector<gpu::Graph>& out_graphs) -> Status {
                if (rk.moe) {
                    rk.moe->set_decode_use_cpu(split);
                    if (split)
                        rk.moe->begin_decode_step(1, /*use_cpu=*/false);
                }
                for (int n = 1; n <= plan.max_seqs; ++n) {
                    for (int w = 2; w <= verify_max_w; ++w) {
                        for (int bucket_ctx : graph_buckets) {
                            gpu::Graph::begin_capture(*rk.stream);
                            const Status enqueued = enqueue_verify(r, verify_shape(n, w, bucket_ctx), verify_rt);
                            Result<gpu::Graph> graph = gpu::Graph::end_capture(*rk.stream);
                            AM_CHECK(enqueued);
                            if (!graph)
                                return graph.error();
                            out_graphs.push_back(std::move(graph).value());
                        }
                    }
                }
                return {};
            };
            AM_CHECK(capture_verify_arm(false, rk.verify_graphs));
            if (r < cpu_pools.size() && cpu_pools[r].has_value())
                AM_CHECK(capture_verify_arm(true, rk.verify_split_graphs));
        }
        if (rk.moe) {
            rk.moe->set_decode_use_cpu(false);
            rk.moe->set_routed_use_cpu(rk.routed_use_cpu);
        }
    }
    if (first) {
        uint64_t max_graph_bytes = 0;
        for (size_t r = 0; r < ranks.size(); ++r)
            max_graph_bytes = std::max<uint64_t>(
                max_graph_bytes,
                uint64_t(std::max<int64_t>(0, free_before[r] - int64_t(gpu::vram_free(ranks[r].device)))));
        plan.graphs = max_graph_bytes;
    }
    return {};
}

void Engine::Impl::await_step_io() {
    for (Rank& rk : ranks)
        if (Status st = rk.model->await_io(kStepIoTimeout); !st)
            log_warn("engine: step input read failed: {}", st.error().message);
}

Status Engine::Impl::await_enqueued_io() {
    Status first;
    for (Rank& rk : ranks)
        if (Status st = rk.model->await_io(kStepIoTimeout); !st && first.ok())
            first = std::move(st);
    return first;
}

// One step on the engine's stream and, with params, one sampled token per sequence: the host work (the models may
// start async input reads that the step's doorbell sequence orders), then a decode graph's replay or the eager
// enqueue. With `next`, hints the models at the following step while the GPU finishes this one.
Result<std::span<const int32_t>> Engine::Impl::run_step(const StepPlan& step,
                                                        std::span<const kernels::SamplingParams> params, bool decode,
                                                        int max_context, bool served, const StepLookahead* next) {
    const char* dump = served && !dump_dir.empty() ? dump_dir.c_str() : nullptr;
    await_step_io();
    const Stopwatch step_sw;
    const uint64_t seq = ++step_seq;
    std::vector<ModelRuntime> rts;
    rts.reserve(ranks.size());
    StepShape shape{};
    for (size_t r = 0; r < ranks.size(); ++r) {
        rts.push_back(runtime(r, seq));
        AM_TRY(const StepShape sh, ranks[r].model->prepare(step, rts[r]));
        if (r == 0)
            shape = sh;
    }
    if (decode && params.size() != size_t(shape.n_seqs))
        fatal("Engine: a decode step of {} sequences samples {} rows", shape.n_seqs, params.size());
    std::copy(params.begin(), params.end(), params_host);

    const bool active_decode_tuner =
        decode && served && has_cpu_pools() && tune_decode.load(std::memory_order_acquire) && dump == nullptr;
    const float locked_share = decode_share_cfg.load(std::memory_order_acquire);
    const std::optional<float> tuner_arm = active_decode_tuner ? share_tuner_for(shape.n_seqs, 1).arm() : std::nullopt;

    // Multiple activation sub-chunks of one layer share a step sequence but consume the routed CPU mailbox once per
    // layer; keep routed prefill CPU offload to steps whose MoE calls are whole-step.
    const bool routed_single_call =
        r0().model->prefill_moe_tokens(int(step.tokens.size())) == int(step.tokens.size());

    std::array<bool, 2> use_cpu_rank{false, false};
    if (has_moe()) {
        for (size_t r = 0; r < ranks.size(); ++r) {
            Rank& rk = ranks[r];
            const bool has_pool = rank_has_cpu_pool(r);
            float rank_share = locked_share;
            if (active_decode_tuner) {
                if (decode_tuner_rank < 0 || decode_tuner_rank == int(r))
                    rank_share = tuner_arm.has_value() ? *tuner_arm : -1.0f;
                else
                    rank_share = rk.seeded_decode_share.value_or(-1.0f);
            }
            const bool use_cpu_r = decode && has_pool && rank_share >= 0.0f && dump == nullptr;
            use_cpu_rank[r] = use_cpu_r;

            const bool streamed_r = !decode && rk.cur_prefill_streamed;
            rk.moe->set_prefill_streamed(streamed_r);
            if (streamed_r) {
                // Streamed span prefills share the routed_use_cpu gate; do not inherit a prior routed chunk's
                // temporary GPU-only selection from derive_routed_share().
                rk.moe->set_routed_use_cpu(rk.routed_use_cpu);
            }
            if (use_cpu_r && rank_share != rk.applied_decode_share) {
                gpu::set_device(rk.device);
                rk.moe->set_decode_fetch_share(rank_share, rk.stream->get());
                rk.applied_decode_share = rank_share;
            }

            bool prefill_routed_cpu_r = !decode && has_pool && rk.routed_use_cpu && dump == nullptr && !streamed_r &&
                                        !cur_prefill_split && routed_single_call;
            std::optional<float> chunk_routed_share_r;
            if (!decode && has_pool && tune_routed && rk.host_profile && dump == nullptr && !streamed_r &&
                !cur_prefill_split && routed_single_call && rk.store && rk.store->bytes() > 0) {
                const double res = double(rk.moe->cache_bytes()) / double(rk.store->bytes());
                chunk_routed_share_r = derive_routed_share(*rk.host_profile, res, int(step.tokens.size()), n_expert,
                                                           n_expert_used, int(rk.model->spec().n_embd));
                prefill_routed_cpu_r = chunk_routed_share_r.has_value();
            }
            if (!decode && tune_routed && !streamed_r && !cur_prefill_split && dump == nullptr) {
                rk.moe->set_routed_use_cpu(prefill_routed_cpu_r);
                if (chunk_routed_share_r && *chunk_routed_share_r != rk.applied_routed_share) {
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_fetch_share(*chunk_routed_share_r, rk.stream->get());
                    rk.applied_routed_share = *chunk_routed_share_r;
                }
            }
            if (decode)
                rk.moe->begin_decode_step(seq, use_cpu_r);
            else
                rk.moe->begin_prefill_step(seq, prefill_routed_cpu_r);
        }
    }

    Status enqueued;
    // A decode step with a position table cannot replay a captured graph: the graph was captured with pool_pos null
    // (text) and would rotate the completed indexer block at a cell. Nor can a step whose inputs are in another
    // staging set than the one graphs read. Such steps run eagerly on the prepared shape.
    if (decode && use_graphs && !shape.position_table && shape.staging_set == 0) {
        const size_t bucket = graph_bucket_for(shape);
        const size_t idx = bucket * size_t(plan.max_seqs) + size_t(shape.n_seqs - 1);
        launch_graph_ranks(seq, [&](size_t r) -> gpu::Graph& {
            Rank& rk = ranks[r];
            return (use_cpu_rank[r] && !rk.decode_split_graphs.empty()) ? rk.decode_split_graphs[idx]
                                                                        : rk.decode_graphs[idx];
        });
    } else {
        StepShape launch_shape = decode && !shape.position_table ? decode_shape(shape.n_seqs, max_context) : shape;
        launch_shape.staging_set = shape.staging_set;
        enqueued = launch_eager_ranks(
            launch_shape, std::span<const bool>(use_cpu_rank.data(), ranks.size()), [&](size_t r, const StepShape& sh) {
                return enqueue_step(r, sh, int(params.size()), r == 0 ? dump : nullptr, rts[r]);
            });
    }
    record_step_done();
    const Status io = await_enqueued_io();
    if (enqueued.ok() && io.ok() && next != nullptr)
        for (Rank& rk : ranks)
            rk.model->prefetch(*next);
    sync_step_done();
    const double step_ms = step_sw.elapsed_ms();
    if (enqueued.ok() && io.ok()) {
        if (decode && served && shape.n_seqs == 1)
            drafts.observe_plain(step_ms);
        if (active_decode_tuner) {
            ShareTuner& st = share_tuner_for(shape.n_seqs, 1);
            if (st.observe_step(step_ms)) {
                const auto cur = st.current();
                log_info("autotune: decode (batch={}) -> {}", shape.n_seqs,
                         cur ? std::format("split share {:.2f}", *cur) : std::string("plain (GPU-only)"));
            }
        } else if (!decode && served && has_moe() && tune_cutoff && cutoff_tuner && dump == nullptr &&
                   !cur_prefill_split) {
            if (cutoff_tuner->observe_chunk(int(step.tokens.size()), !cur_prefill_streamed, step_ms)) {
                for (Rank& rk : ranks)
                    rk.moe->set_stream_cutoff(cutoff_tuner->cutoff());
                log_info("autotune: prefill stream cutoff -> {} tokens", cutoff_tuner->cutoff());
            }
        }
    }
    AM_CHECK(enqueued);
    AM_CHECK(io);
    return std::span<const int32_t>(sampled_ids, params.size());
}

// A warm-up prefill chunk at position 0 (mapping and releasing elastic prefill buffers), then a decode step of every
// sequence count at the deepest positions with greedy and stochastic rows, through the decode graphs when they are on.
// Uses mapped pages modulo each table's n_pages() so warm-up exercises the full max_context path without mapping the
// entire KV VA.
Status Engine::Impl::warm_up(int max_context, int warm_prefill, bool warm_stream) {
    const int n_seqs = plan.max_seqs;
    const size_t n_tables = r0().kv.size();
    int mapped_pages = r0().kv[0].n_pages();
    std::vector<std::vector<int32_t>> tables(n_tables);
    for (size_t t = 0; t < n_tables; ++t) {
        const int mapped = r0().kv[t].n_pages();
        mapped_pages = std::min(mapped_pages, mapped);
        tables[t].resize(size_t(table_pages_for(kv_layout, t, max_context)));
        for (size_t i = 0; i < tables[t].size(); ++i)
            tables[t][i] = int32_t(int(i) % mapped);
    }
    // Every table's whole warm-up table, and its first `cells` cells' worth.
    std::vector<std::span<const int32_t>> pages(tables.begin(), tables.end());
    std::vector<std::span<const int32_t>> head(n_tables);
    const auto first_cells = [&](int64_t cells) {
        for (size_t t = 0; t < n_tables; ++t)
            head[t] = std::span<const int32_t>(tables[t]).first(size_t(table_pages_for(kv_layout, t, cells)));
        return KvPageTables(head);
    };
    for (int slot = 0; slot < n_seqs; ++slot)
        reset_state_slot(slot);

    const int n = std::min(warm_prefill, mapped_pages * kPageTokens);
    std::vector<int32_t> tokens(size_t(std::max(n, n_seqs)), 0);
    std::vector<kernels::SamplingParams> sampling(static_cast<size_t>(n_seqs));
    for (size_t i = 0; i < sampling.size(); i += 2)
        sampling[i] = {.temperature = 1.0f, .top_k = 0, .top_p = 0.95f, .min_p = 0.05f, .seed = 1, .step = 0};

    for (size_t r = 0; r < ranks.size(); ++r) {
        Rank& rk = ranks[r];
        const bool want_stream_r = rank_want_streamed(r, warm_stream);
        AM_CHECK(rk.model->resize_prefill(n));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(n, want_stream_r));
        rk.cur_prefill_streamed = want_stream_r;
    }
    StepPlan p;
    p.tokens = std::span(tokens).first(size_t(n));
    p.seqs = {{.state_slot = 0,
               .first_token = 0,
               .n_tokens = n,
               .start_pos = 0,
               .kv_pages = first_cells(n),
               .seq = nullptr}};
    if (auto r = run_step(p, std::span(sampling).first(1), /*decode=*/false, max_context, /*served=*/false); !r)
        return r.error();
    // The drafters warm their own kernels while the prefill workspace is mapped.
    AM_CHECK(drafts.warm_up(WarmPhase::Prefill, {.tokens = tokens, .max_tokens = n, .kv_pages = KvPageTables(pages)},
                            draft_runtimes()));
    // Release elastic prefill buffers before decode graph capture and replay.
    sync_all_streams();
    AM_CHECK(release_prefill_buffers());

    if (use_graphs)
        AM_CHECK(capture_decode_graphs(max_context));
    // Distinct positions in the last page, so no two sequences write the same KV row.
    for (int batch = 1; batch <= n_seqs; ++batch) {
        p.tokens = std::span(tokens).first(size_t(batch));
        p.seqs.clear();
        for (int i = 0; i < batch; ++i)
            p.seqs.push_back({.state_slot = i,
                              .first_token = i,
                              .n_tokens = 1,
                              .start_pos = max_context - 1 - i,
                              .kv_pages = KvPageTables(pages),
                              .seq = nullptr});
        if (auto r = run_step(p, std::span(sampling).first(size_t(batch)), /*decode=*/true, max_context,
                              /*served=*/false);
            !r)
            return r.error();
    }
    AM_CHECK(drafts.warm_up(WarmPhase::Decode, {.tokens = tokens, .max_tokens = 1, .kv_pages = KvPageTables(pages)},
                            draft_runtimes()));
    if (verify_max_w > 1) {
        // Warm speculative_accept + StateSlots::commit local memory so served requests allocate 0 bytes.
        const int W = drafts.warm_verify_width();
        std::vector<int32_t> wtoks(size_t(W), 0);
        StepPlan vp;
        vp.tokens = wtoks;
        vp.all_logits = true;
        vp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = W,
                    .start_pos = 0,
                    .kv_pages = first_cells(1),
                    .seq = nullptr}};
        params_host[0] = sampling[0];
        const DraftStaging staging = draft_staging();
        for (int j = 0; j < W - 1; ++j)
            stage_one_hot(staging, j, 0);
        spec_slot_host[0] = 0;
        std::vector<ModelRuntime> rts;
        for (size_t r = 0; r < ranks.size(); ++r) {
            rts.push_back(runtime(r, 0, /*verify=*/true));
            AM_TRY(const StepShape sh, ranks[r].model->prepare(vp, rts[r]));
            (void)sh;
        }
        const StepShape vsh = verify_shape(1, W, max_context);
        if (use_graphs && drafts.warm_verify_graphed() && !r0().verify_graphs.empty()) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.verify_graphs[verify_graph_index(1, W, 0)].launch(*rk.stream, 1);
            }
        } else if (ranks.size() == 2) {
            Status r1_st;
            std::thread t1([&] {
                gpu::set_device(ranks[1].device);
                if (ranks[1].moe)
                    ranks[1].moe->set_decode_use_cpu(false);
                r1_st = enqueue_verify(1, vsh, rts[1]);
            });
            gpu::set_device(ranks[0].device);
            if (ranks[0].moe)
                ranks[0].moe->set_decode_use_cpu(false);
            Status r0_st = enqueue_verify(0, vsh, rts[0]);
            t1.join();
            AM_CHECK(r0_st);
            AM_CHECK(r1_st);
        } else {
            gpu::set_device(ranks[0].device);
            if (ranks[0].moe)
                ranks[0].moe->set_decode_use_cpu(false);
            AM_CHECK(enqueue_verify(0, vsh, rts[0]));
        }
        for (Rank& rk : ranks)
            rk.model->fence_staging(rk.stream->get());
        sync_all_streams();
    }
    return {};
}

void Engine::Impl::prefill_step(Sequence& s) {
    const Stopwatch chunk_sw;
    const int64_t start = s.n_done;
    bool others_decoding = false;
    for (const Sequence& other : running) {
        if (&other != &s && !other.done && !other.prefilling()) {
            others_decoding = true;
            break;
        }
    }
    auto prep = prepare_prefill_step(s, others_decoding);
    if (!prep) {
        log_error("engine: prefill workspace resize failed: {}", prep.error().message);
        finish(s, FinishReason::Error, prep.error().message);
        return;
    }
    if (prep.value().out_of_context) {
        finish(s, FinishReason::Length);
        return;
    }
    const int n = prep.value().tokens;
    const bool hook = prep.value().hook_tip;
    const bool table = !s.prompt_positions.empty();

    const int64_t end_pos = start + n;
    // A request with a position table stages its chunk's 4-tuples (AoS); text stages none: cell == position.
    std::span<const int32_t> positions;
    if (table)
        positions = {reinterpret_cast<const int32_t*>(s.prompt_positions.data()) + 4 * start, size_t(4 * n)};
    step_views.assign(1, s.view());
    step_plan.all_logits = false;
    step_plan.tokens = std::span(s.tokens).subspan(size_t(start), size_t(n));
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = n,
                       .start_pos = s.next_pos,
                       .start_tok = start,
                       .positions = positions,
                       .kv_pages = s.pages.spans(),
                       .seq = &step_views[0],
                       .snapshot_slot = hook && s.tip_slot >= 0 ? s.tip_slot : -1,
                       .snapshot_tok = hook && s.tip_slot >= 0 ? s.tip : -1,
                       .images = s.image_slices}};
    // The chunk the scheduler would pick next, if nothing changes meanwhile: the models may start reading its inputs.
    StepLookahead next;
    const StepLookahead* next_ptr = nullptr;
    if (end_pos < s.n_prompt) {
        const PrefillChoice c =
            choose_prefill_chunk(end_pos, s.n_prompt, others_decoding, /*allow_split=*/!table && s.image_slices.empty());
        if (c.tokens > 0) {
            next = {.seq = &step_views[0], .first_cell = end_pos, .n_tokens = c.tokens};
            next_ptr = &next;
        }
    }
    const bool last = end_pos == s.n_prompt;
    step_params.assign(last ? 1 : 0, sampling_of(s));
    auto ids = run_step(step_plan, step_params, /*decode=*/false, plan.max_context, /*served=*/true, next_ptr);
    if (!ids) {
        log_error("engine: prefill step failed: {}", ids.error().message);
        finish(s, FinishReason::Error, ids.error().message);
        return;
    }
    if (last && !logit_dump.empty() && last_logits != nullptr) {
        std::vector<float> row(static_cast<size_t>(n_vocab));
        gpu::copy_async(row.data(), last_logits, row.size() * sizeof(float), *r0().stream);
        r0().stream->sync();
        std::ofstream out(logit_dump, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
        if (!out)
            log_warn("engine: could not write the logit dump to {}", logit_dump);
    }
    s.n_done += n;
    if (s.image_encode_end && s.image_encode_start) {
        log_info("req {}: vision encode {:.0f} ms for {} image tokens", s.id,
                 s.image_encode_end->elapsed_ms_since(*s.image_encode_start), s.image_rows);
        s.image_encode_start.reset();
        s.image_encode_end.reset();
    }
    if (s.n_done == s.n_prompt && !s.image_buffers.empty()) {
        // The last chunk's image copies are enqueued and the step is fenced: decode never carries image spans.
        release_images(s);
    }
    const int64_t start_pos = s.next_pos;
    s.next_pos = s.pos4_of_cell(s.n_done)[0];
    if (s.draft_slot >= 0) {
        const std::vector<ModelRuntime> rts = draft_runtimes();
        drafts.after_step({.kind = TargetStep::Kind::Prefill,
                           .seq = s.draft_slot,
                           .state_slot = s.slot,
                           .cell = start,
                           .pos = start_pos,
                           .n_tokens = n,
                           .tokens = s.tokens,
                           .kv_pages = s.pages.spans(),
                           .plan = &step_plan,
                           .rts = rts});
    }
    s.prefill_speed.observe(n, chunk_sw.elapsed_ms());
    log_prefill(s);
    s.tip_written = s.tip_written || hook;
    reclaim_kv_pages(s);
    if (last)
        take_token(s, ids.value()[0]);
}

Status Engine::Impl::ensure_prefill_logits_capacity(int logit_rows) {
    if (logit_rows <= 0 || logit_rows <= prefill_logits_cap)
        return {};
    sync_all_streams();
    AM_CHECK(release_prefill_buffers());
    if (tp_logits_buf)
        AM_CHECK(tp_logits_buf->resize(0));

    const int decode_max_tok = decode_max_tokens(plan.max_seqs);
    const StepLimits dec_lim = decode_limits(plan.max_seqs, plan.max_context);
    const StepLimits pf_lim = {.max_tokens = std::max(prefill_max_tokens, decode_max_tok),
                               .max_seqs = 1,
                               .max_context = plan.max_context,
                               .max_logit_rows = std::min(logit_rows, std::max(prefill_max_tokens, decode_max_tok)),
                               .page_tokens = kPageTokens};
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->reserve_elastic(*rk.chunk_pool, dec_lim, pf_lim));
        rk.decode_graphs.clear();
        rk.decode_split_graphs.clear();
        rk.verify_graphs.clear();
        rk.verify_split_graphs.clear();
    }
    if (ranks.size() == 2) {
        const size_t bytes = size_t(pf_lim.max_logit_rows) * size_t(n_vocab) * sizeof(float);
        AM_TRY(gpu::VirtualBuffer vb,
               gpu::VirtualBuffer::reserve(*r0().chunk_pool, bytes, {ranks[0].device, ranks[1].device}));
        tp_logits_buf.emplace(std::move(vb));
    }
    if (tp)
        tp->set_rank0_logits(r0().model->logits_ptr());
    if (tp_b)
        tp_b->set_rank0_logits(r0().model->logits_ptr());
    prefill_logits_cap = pf_lim.max_logit_rows;
    return {};
}

Result<void> Engine::Impl::prefill_logits(const Request& request, int64_t first_logit_tok,
                                          const LogitCallback& on_chunk) {
    if (running_loop.load(std::memory_order_acquire))
        return make_error("Engine::prefill_logits cannot be called while run() is active");
    if (!running.empty())
        return make_error("Engine::prefill_logits cannot be called while sequences are active");
    if (!on_chunk)
        return make_error("Engine::prefill_logits requires a non-empty callback");
    if (request.prompt.empty())
        return make_error("the prompt is empty");
    if (request.prompt.size() > size_t(plan.max_context))
        return make_error("the prompt has {} tokens, more than the {}-token context", request.prompt.size(),
                          plan.max_context);
    for (int32_t t : request.prompt)
        if (t < 0 || t >= n_vocab)
            return make_error("prompt token {} is outside the vocabulary [0, {})", t, n_vocab);
    if (request.next_pos < -1)
        return make_error("next_pos is {}, must be -1 or non-negative", request.next_pos);
    if (!request.prompt_positions.empty()) {
        if (request.prompt_positions.size() != request.prompt.size())
            return make_error("{} prompt positions for {} prompt cells", request.prompt_positions.size(),
                              request.prompt.size());
        for (size_t i = 0; i < request.prompt_positions.size(); ++i)
            for (int32_t v : request.prompt_positions[i])
                if (v < 0)
                    return make_error("prompt position {} at cell {} is negative", v, i);
    }
    if (request.images.size() != request.image_spans.size())
        return make_error("{} images but {} image spans", request.images.size(), request.image_spans.size());
    if (!request.images.empty()) {
        if (r0().model->vision() == nullptr)
            return make_error("the model does not support image input");
        int64_t previous_last = -1;
        for (size_t i = 0; i < request.images.size(); ++i) {
            const ImageSpan& span = request.image_spans[i];
            const int tokens = request.images[i].image_tokens();
            if (tokens <= 0)
                return make_error("image {} has an empty {}x{} token grid", i, request.images[i].grid.nx,
                                  request.images[i].grid.ny);
            if (int64_t(span.cells.size()) != tokens)
                return make_error("image {} span has {} cells, the {}x{} grid has {}", i, span.cells.size(),
                                  request.images[i].grid.nx, request.images[i].grid.ny, tokens);
            int64_t previous = -1;
            for (size_t row = 0; row < span.cells.size(); ++row) {
                const int32_t cell = span.cells[row];
                if (cell < 0 || size_t(cell) >= request.prompt.size())
                    return make_error("image {} cell {} (row {}) is outside the {}-token prompt", i, cell, row,
                                      request.prompt.size());
                if (int64_t(cell) <= previous)
                    return make_error("image {} cells are not strictly increasing: cell {} (row {}) follows {}", i,
                                      cell, row, previous);
                previous = cell;
            }
            if (i > 0 && span.cells.front() <= previous_last)
                return make_error("image spans {} and {} overlap", i - 1, i);
            previous_last = span.cells.back();
        }
    }

    gpu::set_device(device);
    const int64_t n_prompt = int64_t(request.prompt.size());
    const int64_t first_tok = std::clamp<int64_t>(first_logit_tok, 0, n_prompt);

    const bool need_logits = first_tok < n_prompt;
    int logit_cap = 0;
    if (need_logits) {
        const int decode_max_tok = decode_max_tokens(plan.max_seqs);
        const int max_pf_tok = std::max(prefill_max_tokens, decode_max_tok);
        // Cap all_logits chunks at 2048 tokens: keeps the [n_tokens, n_vocab] logit buffer <= 2 GiB on 262k-vocab
        // models and stays below span-prefill thresholds that do not support all_logits.
        logit_cap = int(std::min<int64_t>({n_prompt - first_tok, int64_t(max_pf_tok), 2048}));
        logit_cap = std::max(1, logit_cap);
        if (logit_cap > prefill_logits_cap)
            AM_CHECK(ensure_prefill_logits_capacity(logit_cap));
    }

    const PrefixCache::Match empty_hit{};
    if (!reserve_for_admission(n_prompt, empty_hit))
        return make_error("prompt does not fit in elastic VRAM");

    EncodedImages images;
    AM_CHECK(encode_images(request, images));

    Sequence s;
    s.id = ++next_seq_id;
    s.tokens = request.prompt;
    s.n_prompt = int(n_prompt);
    s.image_buffers = std::move(images.buffers);
    s.image_cells = std::move(images.cells);
    s.image_slices = std::move(images.slices);
    for (size_t i = 0; i < s.image_slices.size(); ++i)
        s.image_slices[i].cells = s.image_cells[i];
    s.image_rows = images.rows;
    s.image_encode_start = std::move(images.encode_start);
    s.image_encode_end = std::move(images.encode_end);
    image_rows_in_use += s.image_rows;
    s.prompt_positions = request.prompt_positions;
    if (!s.prompt_positions.empty())
        s.gen_pos0 = request.next_pos >= 0 ? request.next_pos : int64_t(s.prompt_positions.back()[0]) + 1;
    else
        s.gen_pos0 = request.next_pos >= 0 ? request.next_pos : n_prompt;
    s.cache_this_request = false;
    s.slot = alloc_state_slot();
    if (has_state() && s.slot < 0) {
        release_images(s);
        return make_error("no free state slot for prefill_logits");
    }
    if (has_state())
        reset_state_slot(s.slot);
    s.pages.reset(kv_layout.size());
    s.n_done = 0;
    s.next_pos = s.pos4_of_cell(0)[0];

    struct Cleanup {
        Engine::Impl& m;
        Sequence& s;
        ~Cleanup() {
            m.sync_all_streams();
            if (m.tp)
                m.tp->set_rank0_logits(m.r0().model->logits_ptr());
            if (m.tp_b)
                m.tp_b->set_rank0_logits(m.r0().model->logits_ptr());
            // Release tp_logits_buf only after syncing streams and resetting tp pointers, and before returning
            // prefill workspace / regrowing the expert cache so those chunks are reclaimed immediately.
            const bool had_tp_logits = m.tp_logits_buf && m.tp_logits_buf->mapped_bytes() > 0;
            if (had_tp_logits) {
                if (Status st = m.tp_logits_buf->resize(0); !st)
                    fatal("elastic: release TP logits buffer failed: {}", st.error().message);
            }
            s.pages.release_own_from(m.kv_layout.size(), 0,
                                     [&](size_t t, int32_t page) { m.release_kv_page(t, page); });
            if (s.slot >= 0) {
                m.release_state_slot(s.slot);
                s.slot = -1;
            }
            m.release_images(s);
            m.return_prefill_workspace();
            // return_prefill_workspace() early-returns when no prefill workspace was mapped; still return any chunks
            // borrowed exclusively for tp_logits_buf (e.g. tiny prompts or early exits).
            if (had_tp_logits)
                m.regrow_expert_cache("return TP logits buffer");
            m.record_snapshot();
        }
    } cleanup{*this, s};

    // Reserve TP=2 gather buffer inside ChunkPool when all_logits chunks are needed.
    const bool use_tp_gather = need_logits && ranks.size() == 2 && tp_logits_buf.has_value();
    int tp_gather_cap = prefill_logits_cap;
    if (use_tp_gather) {
        const size_t chunk = r0().chunk_pool->chunk_bytes();
        sync_all_streams();
        AM_CHECK(release_prefill_buffers());

        // Pick the largest gather capacity whose gather buffer (rank 0 only) + prefill workspace fit on every rank.
        const size_t avail0 = prefill_avail_chunks(0);
        const auto fits_gather = [&](int rows) {
            const size_t g_chunks = ceil_div(size_t(rows) * size_t(n_vocab) * sizeof(float), chunk);
            const size_t p0 = prefill_workspace_chunks(0, rows, false, false);
            if (p0 == SIZE_MAX || g_chunks + p0 > avail0)
                return false;
            for (size_t r = 1; r < ranks.size(); ++r) {
                const size_t pr = prefill_workspace_chunks(r, rows, false, false);
                if (pr == SIZE_MAX || pr > prefill_avail_chunks(r))
                    return false;
            }
            return true;
        };
        int chosen = 0;
        if (fits_gather(prefill_logits_cap)) {
            chosen = prefill_logits_cap;
        } else {
            constexpr int kCandidates[] = {1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1};
            for (int cand : kCandidates) {
                if (cand < prefill_logits_cap && fits_gather(cand)) {
                    chosen = cand;
                    break;
                }
            }
        }
        if (chosen <= 0)
            return make_error("elastic: not enough VRAM for TP=2 prefill_logits gather buffer ({} chunks available)",
                              avail0);
        tp_gather_cap = chosen;
        const size_t want_bytes = size_t(tp_gather_cap) * size_t(n_vocab) * sizeof(float);
        const size_t need_chunks = ceil_div(want_bytes, chunk);
        const size_t free = r0().chunk_pool->free_chunks();
        if (need_chunks > free && has_moe())
            AM_CHECK(borrow_cache_chunks(0, need_chunks - free, tp_gather_cap));
        AM_CHECK(tp_logits_buf->resize(want_bytes));
    }

    const bool table = !s.prompt_positions.empty();
    const ModelSpec& mspec = r0().model->spec();
    int max_cap = std::min(plan.max_chunk, prefill_max_tokens);
    if (mspec.prefill_span_tokens > 0)
        max_cap = std::min(max_cap, mspec.prefill_span_tokens);
    max_cap = std::max(1, max_cap);

    while (s.n_done < n_prompt) {
        const int64_t start = s.n_done;
        const bool all_logits = start >= first_tok;
        const int64_t limit_end = all_logits ? n_prompt : first_tok;
        int cap = max_cap;
        if (all_logits)
            cap = std::min({cap, tp_gather_cap, 2048});
        const int64_t end_cap = std::min<int64_t>(limit_end, start + cap);
        if (!grow_pages(s, end_cap))
            return make_error("prompt chunk [{}, {}) does not fit in KV context", start, end_cap);

        int n = 0;
        if (!all_logits) {
            const PrefillChoice c =
                choose_prefill_chunk(start, end_cap, /*others_decoding=*/false, /*allow_split=*/false);
            AM_CHECK(prepare_prefill_workspace(c.tokens, c.streamed, c.split));
            n = c.tokens;
        } else {
            const int64_t want = end_cap - start;
            const auto fits_all = [&](int t) {
                for (size_t r = 0; r < ranks.size(); ++r) {
                    const size_t need = prefill_workspace_chunks(r, t, false, false);
                    if (need == SIZE_MAX || need > prefill_avail_chunks(r))
                        return false;
                }
                return true;
            };
            int chosen = 0;
            if (fits_all(int(want))) {
                chosen = int(want);
            } else {
                constexpr int kCandidates[] = {2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1};
                for (int cand : kCandidates) {
                    if (cand >= want)
                        continue;
                    if (fits_all(cand)) {
                        chosen = cand;
                        break;
                    }
                }
            }
            if (chosen <= 0)
                return make_error("prefill_logits: no chunk size fits elastic VRAM at pos {}", start);
            AM_CHECK(prepare_prefill_workspace(chosen, false, false));
            n = chosen;
        }

        if (all_logits && use_tp_gather && tp)
            tp->set_rank0_logits(static_cast<float*>(tp_logits_buf->data()));
        else if (tp)
            tp->set_rank0_logits(r0().model->logits_ptr());

        std::span<const int32_t> positions;
        if (table)
            positions = {reinterpret_cast<const int32_t*>(s.prompt_positions.data()) + 4 * start, size_t(4 * n)};
        step_views.assign(1, s.view());
        step_plan.all_logits = all_logits;
        step_plan.tokens = std::span(s.tokens).subspan(size_t(start), size_t(n));
        step_plan.seqs = {{.state_slot = s.slot,
                           .first_token = 0,
                           .n_tokens = n,
                           .start_pos = s.next_pos,
                           .start_tok = start,
                           .positions = positions,
                           .kv_pages = s.pages.spans(),
                           .seq = &step_views[0],
                           .snapshot_slot = -1,
                           .snapshot_tok = -1,
                           .images = s.image_slices}};
        step_params.clear();
        auto r = run_step(step_plan, step_params, /*decode=*/false, plan.max_context, /*served=*/true, nullptr);
        if (!r)
            return r.error();

        if (all_logits) {
            const float* d_logits =
                use_tp_gather ? static_cast<const float*>(tp_logits_buf->data()) : last_logits;
            if (d_logits == nullptr)
                return make_error("prefill_logits: model returned null logits pointer at pos {}", start);
            AM_CHECK(on_chunk(d_logits, n, start, r0().stream->get()));
        }

        s.n_done += n;
        s.next_pos = s.pos4_of_cell(s.n_done)[0];
        reclaim_kv_pages(s);
        if (s.n_done == s.n_prompt && !s.image_buffers.empty())
            release_images(s);
    }
    return {};
}


void Engine::Impl::decode_step() {
    // Return 100% of elastic prefill workspace to the expert cache before decode step 1.
    return_prefill_workspace();
    std::vector<Sequence*>& batch = step_batch;
    batch.clear();
    for (Sequence& s : running) {
        if (s.done || s.prefilling())
            continue;
        if (!grow_pages(s, s.n_done + 1)) {
            finish(s, FinishReason::Length);
            continue;
        }
        batch.push_back(&s);
    }
    if (batch.empty())
        return;
    // A table request runs as a plain batched decode in v1: the MTP/n-gram draft and verify plans would need the
    // same per-cell pool table before they can be exact (the image API wires image requests end to end).
    const bool table = std::ranges::any_of(batch, [](const Sequence* s) { return !s->prompt_positions.empty(); });
    const bool all_have_draft = std::ranges::all_of(batch, [](const Sequence* s) { return s->draft_slot >= 0; });
    if (!table && all_have_draft && verify_max_w > 1 && dump_dir.empty() &&
        (batch.size() == 1 || drafts.can_batch())) {
        spec_decode_batch(batch);
        return;
    }
    // If any sequence in this step carries a position table, every sequence stages one: a table can complete an
    // indexer block whose first cell is in an earlier step, which the model derives from each slice's history. Text
    // slices get equal positions, so IMROPE is bit-identical to rope_neox.
    std::vector<int32_t> positions;
    if (table) {
        positions.resize(4 * batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto p4 = batch[i]->pos4_of_cell(batch[i]->n_done);
            std::copy(p4.begin(), p4.end(), positions.begin() + 4 * std::ptrdiff_t(i));
        }
    }
    step_tokens.clear();
    step_views.resize(batch.size());
    step_params.clear();
    step_plan.all_logits = false;
    step_plan.seqs.clear();
    for (size_t i = 0; i < batch.size(); ++i) {
        const Sequence& s = *batch[i];
        step_tokens.push_back(s.tokens[size_t(s.n_done)]);
        step_params.push_back(sampling_of(s));
        step_views[i] = s.view();
        step_plan.seqs.push_back(
            {.state_slot = s.slot,
             .first_token = int(i),
             .n_tokens = 1,
             .start_pos = s.next_pos,
             .start_tok = s.n_done,
             .positions = table ? std::span<const int32_t>(positions).subspan(4 * i, 4) : std::span<const int32_t>{},
             .kv_pages = s.pages.spans(),
             .seq = &step_views[i]});
    }
    step_plan.tokens = step_tokens;
    const Stopwatch step_sw;
    auto ids = run_step(step_plan, step_params, /*decode=*/true, plan.max_context);
    if (!ids) {
        log_error("engine: decode step failed: {}", ids.error().message);
        for (Sequence* s : batch)
            finish(*s, FinishReason::Error, ids.error().message);
        return;
    }
    const double step_ms = step_sw.elapsed_ms();
    if (drafts.active()) {
        std::vector<ModelRuntime> rts = draft_runtimes();
        std::vector<TargetStep> steps;
        steps.reserve(batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
            const Sequence& s = *batch[i];
            if (s.draft_slot < 0)
                continue;
            steps.push_back({.kind = TargetStep::Kind::Decode,
                             .seq = s.draft_slot,
                             .state_slot = s.slot,
                             .cell = s.n_done,
                             .pos = s.next_pos,
                             .n_tokens = 1,
                             .row = int(i),
                             .batch_rows = int(batch.size()),
                             .tokens = s.tokens,
                             .kv_pages = s.pages.spans(),
                             .rts = rts});
        }
        drafts.after_step_batch(steps);
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        note_decode(*batch[i], 1, step_ms);
        ++batch[i]->n_done;
        batch[i]->next_pos = batch[i]->pos4_of_cell(batch[i]->n_done)[0];
        reclaim_kv_pages(*batch[i]);
        take_token(*batch[i], ids.value()[i]);
    }
}

// A prefill chunk of the oldest sequence still prefilling, or a decode step over every other running sequence;
// when both are waiting they alternate, so running sequences keep producing tokens during a long prefill.
void Engine::Impl::step() {
    Sequence* prefill = nullptr;
    bool decode = false;
    for (Sequence& s : running) {
        if (s.prefilling() && prefill == nullptr)
            prefill = &s;
        decode = decode || !s.prefilling();
    }
    if (prefill != nullptr && (!decode || !last_was_prefill)) {
        prefill_step(*prefill);
        last_was_prefill = true;
    } else if (decode) {
        decode_step();
        last_was_prefill = false;
    }
    std::erase_if(running, [](const Sequence& s) { return s.done; });
    check_kv_accounting();
}


} // namespace am
