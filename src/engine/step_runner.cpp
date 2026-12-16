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
    const size_t spec_draft_bytes = verify_max_w > 1 ? align_up(size_t(verify_max_w) * sizeof(int32_t)) : 0;
    const size_t spec_i32_bytes = verify_max_w > 1 ? align_up(sizeof(int32_t)) : 0;
    const size_t spec_cand_n = verify_max_w > 1 ? size_t(verify_max_w - 1) * size_t(kernels::kDraftCandidates) : 0;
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

// The capturable part of a single-sequence verify step of width W on rank `r`:
// non-mutating trunk forward + speculative acceptance + on-device StateSlots::commit(L) (rank 0).
Status Engine::Impl::enqueue_verify(size_t r, const StepShape& shape, const ModelRuntime& rt) {
    Rank& rk = ranks[r];
    AM_TRY(const float* logits, rk.model->enqueue(shape, rt, rk.stream->get(), nullptr));
    if (r == 0) {
        const int W = int(shape.n_seq_tokens);
        gpu::copy_async(params_dev, params_host, sizeof(kernels::SamplingParams), *rk.stream);
        if (W > 1)
            gpu::copy_async(spec_drafts_dev, spec_drafts_host, size_t(W - 1) * sizeof(int32_t), *rk.stream);
        gpu::copy_async(spec_slot_dev, spec_slot_host, sizeof(int32_t), *rk.stream);
        const size_t n_cand = size_t(std::min(kernels::kDraftCandidates, int(n_vocab)));
        const size_t cand_n = size_t(W - 1) * n_cand;
        if (cand_n > 0) {
            gpu::copy_async(spec_cand_ids_dev, spec_cand_ids_host, cand_n * sizeof(int32_t), *rk.stream);
            gpu::copy_async(spec_cand_q_dev, spec_cand_q_host, cand_n * sizeof(float), *rk.stream);
        }
        kernels::speculative_accept(logits, 1, W, n_vocab, params_dev, spec_drafts_dev, spec_cand_ids_dev,
                                    spec_cand_q_dev, int64_t(n_cand), spec_out_tokens_host, spec_n_acc_dev, sample_ws,
                                    sample_ws_bytes, rk.stream->get(), /*block_verify=*/drafts.block_verify());
        if (rk.states && rk.verify_scratch)
            rk.states->commit(spec_slot_dev, spec_n_acc_dev, 1, W, *rk.verify_scratch, *rk.stream);
        gpu::copy_async(spec_n_acc_host, spec_n_acc_dev, sizeof(int32_t), *rk.stream);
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
        const ModelRuntime capture_rt = runtime(r, ple_ready ? 1 : 0, nullptr);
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
            const ModelRuntime verify_rt = runtime(r, ple_ready ? 1 : 0, nullptr, /*verify=*/true);
            auto capture_verify_arm = [&](bool split, std::vector<std::vector<gpu::Graph>>& out_graphs) -> Status {
                if (rk.moe) {
                    rk.moe->set_decode_use_cpu(split);
                    if (split)
                        rk.moe->begin_decode_step(1, /*use_cpu=*/false);
                }
                for (int w = 2; w <= verify_max_w; ++w) {
                    out_graphs.emplace_back();
                    for (int bucket_ctx : graph_buckets) {
                        gpu::Graph::begin_capture(*rk.stream);
                        const Status enqueued = enqueue_verify(r, verify_shape(w, bucket_ctx), verify_rt);
                        Result<gpu::Graph> graph = gpu::Graph::end_capture(*rk.stream);
                        AM_CHECK(enqueued);
                        if (!graph)
                            return graph.error();
                        out_graphs.back().push_back(std::move(graph).value());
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
            rk.moe->set_routed_use_cpu(routed_use_cpu);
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

Status Engine::Impl::drain_ple_ahead() {
    if (!ple_ahead.in_flight)
        return {};
    ple_ahead.in_flight = false;
    Status st = ple_rows->wait_async(kPleWatchdogTimeout);
    if (!st)
        ple_ahead.valid = false;
    return st;
}

void Engine::Impl::cancel_ple_ahead() {
    if (ple_ahead.in_flight) {
        if (Status st = drain_ple_ahead(); !st)
            log_warn("engine: PLE read-ahead drain failed: {}", st.error().message);
    }
    ple_ahead.valid = false;
}

void Engine::Impl::start_ple_ahead(const NextPleAhead& next) {
    if (!ple_rows || next.seq == nullptr || next.n_tokens <= 0)
        return;
    const int64_t n_heads = r0().model->ple_n_heads();
    const size_t need_bytes = size_t(prefill_max_tokens) * size_t(n_heads) * size_t(ple_rows->row_bytes());
    auto& buf = ple_ahead_buf[size_t(next.buf_idx)];
    if (!buf) {
        auto created = gpu::PinnedBuffer::create(need_bytes);
        if (!created) {
            log_warn("engine: PLE read-ahead buffer allocation ({:.1f} MiB) failed: {}", mib(int64_t(need_bytes)),
                     created.error().message);
            return;
        }
        buf.emplace(std::move(created).value());
    }
    std::vector<int64_t> row_ids(size_t(next.n_tokens) * size_t(n_heads));
    ahead_prev.resize(size_t(n_prev));
    const auto tok_span = std::span(next.seq->tokens).subspan(size_t(next.start_tok), size_t(next.n_tokens));
    const auto prev_span = predecessors(*next.seq, next.start_tok, ahead_prev.data());
    if (Status st = r0().model->ple_hash_tokens(tok_span, prev_span, row_ids); !st) {
        log_warn("engine: PLE read-ahead hash failed: {}", st.error().message);
        return;
    }
    if (Status st = ple_rows->start_async(std::move(row_ids), buf->host(), nullptr, 0); !st) {
        log_warn("engine: PLE read-ahead start failed: {}", st.error().message);
        return;
    }
    ple_ahead = {.valid = true,
                 .in_flight = true,
                 .seq_id = next.seq->id,
                 .start_tok = next.start_tok,
                 .n_tokens = next.n_tokens,
                 .buf_idx = next.buf_idx};
}

// One step on the engine's stream and, with params, one sampled token per sequence: the host work (and async PLE
// dispatch), then a decode graph's replay or the eager enqueue. Overlaps PLE I/O with layers before the PLE layer,
// and optionally starts the next prefill chunk's PLE read-ahead while the GPU finishes the current chunk.
Result<std::span<const int32_t>> Engine::Impl::run_step(const StepPlan& step,
                                                        std::span<const kernels::SamplingParams> params, bool decode,
                                                        int max_context, bool served, const void* ple_prefetched_raw,
                                                        const NextPleAhead* next_ahead) {
    const char* dump = served && !dump_dir.empty() ? dump_dir.c_str() : nullptr;
    const bool async_ple = ple_rows.has_value() && ple_prefetched_raw == nullptr;
    if (async_ple) {
        if (Status st = drain_ple_ahead(); !st)
            log_warn("engine: PLE read-ahead drain failed: {}", st.error().message);
    }
    const Stopwatch step_sw;
    const uint64_t seq = ++ple_seq;
    const uint64_t wait_seq = async_ple ? seq : 0;
    std::vector<ModelRuntime> rts;
    rts.reserve(ranks.size());
    StepShape shape{};
    for (size_t r = 0; r < ranks.size(); ++r) {
        rts.push_back(runtime(r, wait_seq, ple_prefetched_raw));
        AM_TRY(const StepShape sh, ranks[r].model->prepare(step, rts[r]));
        if (r == 0)
            shape = sh;
    }
    if (decode && params.size() != size_t(shape.n_seqs))
        fatal("Engine: a decode step of {} sequences samples {} rows", shape.n_seqs, params.size());
    std::copy(params.begin(), params.end(), params_host);

    const bool active_decode_tuner =
        decode && served && has_cpu_pools() && tune_decode.load(std::memory_order_acquire) && dump == nullptr;
    float chosen_share = decode_share_cfg.load(std::memory_order_acquire);
    if (active_decode_tuner) {
        const std::optional<float> arm = share_tuner_for(shape.n_seqs, 1).arm();
        chosen_share = arm.has_value() ? *arm : -1.0f;
    }
    const bool use_cpu = decode && has_cpu_pools() && chosen_share >= 0.0f && dump == nullptr;
    bool prefill_routed_cpu = !decode && has_cpu_pools() && routed_use_cpu && dump == nullptr &&
                              !cur_prefill_streamed && !cur_prefill_split;
    std::optional<float> chunk_routed_share;
    if (!decode && has_moe() && has_cpu_pools() && tune_routed && host_profile && dump == nullptr &&
        !cur_prefill_streamed && !cur_prefill_split && r0().store && r0().store->bytes() > 0) {
        const double res = double(r0().moe->cache_bytes()) / double(r0().store->bytes());
        chunk_routed_share = derive_routed_share(*host_profile, res, int(step.tokens.size()), n_expert, n_expert_used,
                                                 int(r0().model->spec().n_embd));
        prefill_routed_cpu = chunk_routed_share.has_value();
    }
    if (has_moe()) {
        for (Rank& rk : ranks)
            rk.moe->set_prefill_streamed(!decode && cur_prefill_streamed);
        if (use_cpu && chosen_share != applied_decode_share) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.moe->set_decode_fetch_share(chosen_share, rk.stream->get());
            }
            applied_decode_share = chosen_share;
        }
        if (!decode && tune_routed && !cur_prefill_streamed && !cur_prefill_split && dump == nullptr) {
            for (Rank& rk : ranks) {
                rk.moe->set_routed_use_cpu(prefill_routed_cpu);
                if (chunk_routed_share && *chunk_routed_share != applied_routed_share) {
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_fetch_share(*chunk_routed_share, rk.stream->get());
                }
            }
            if (chunk_routed_share)
                applied_routed_share = *chunk_routed_share;
        }
        for (Rank& rk : ranks)
            rk.moe->begin_decode_step(seq, use_cpu || prefill_routed_cpu);
    }

    Status enqueued;
    // A decode step with a position table cannot replay a captured graph: the graph was captured with pool_pos null
    // (text) and would rotate the completed indexer block at a cell. Such steps run eagerly on the prepared shape.
    if (decode && use_graphs && !shape.position_table) {
        const size_t bucket = graph_bucket_for(shape);
        const size_t idx = bucket * size_t(plan.max_seqs) + size_t(shape.n_seqs - 1);
        launch_graph_ranks(seq, [&](size_t r) -> gpu::Graph& {
            Rank& rk = ranks[r];
            return (use_cpu && !rk.decode_split_graphs.empty()) ? rk.decode_split_graphs[idx] : rk.decode_graphs[idx];
        });
    } else {
        const StepShape launch_shape =
            decode && !shape.position_table ? decode_shape(shape.n_seqs, max_context) : shape;
        enqueued = launch_eager_ranks(launch_shape, use_cpu, [&](size_t r, const StepShape& sh) {
            return enqueue_step(r, sh, int(params.size()), r == 0 ? dump : nullptr, rts[r]);
        });
    }
    record_step_done();
    Status ple_io;
    if (async_ple)
        ple_io = ple_rows->wait_async(kPleWatchdogTimeout);
    if (enqueued.ok() && ple_io.ok() && next_ahead != nullptr)
        start_ple_ahead(*next_ahead);
    sync_step_done();
    const double step_ms = step_sw.elapsed_ms();
    if (enqueued.ok() && ple_io.ok()) {
        if (decode && served && use_ngram && shape.n_seqs == 1)
            draft_policy.observe_cost(1, step_ms);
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
    AM_CHECK(ple_io);
    return std::span<const int32_t>(sampled_ids, params.size());
}

// A warm-up prefill chunk at position 0 (mapping and releasing elastic prefill buffers), then a decode step of every
// sequence count at the deepest positions with greedy and stochastic rows, through the decode graphs when they are on.
// Uses mapped pages modulo kv->n_pages() so warm-up exercises the full max_context indexer path without mapping the
// entire KV VA.
Status Engine::Impl::warm_up(int max_context, int warm_prefill, bool warm_stream) {
    const int n_seqs = plan.max_seqs;
    const int mapped_pages = r0().kv->n_pages();
    const int total_pages = (max_context + kPageTokens - 1) / kPageTokens;
    std::vector<int32_t> pages(static_cast<size_t>(total_pages));
    for (int i = 0; i < total_pages; ++i)
        pages[size_t(i)] = i % mapped_pages;
    for (int slot = 0; slot < n_seqs; ++slot)
        reset_state_slot(slot);

    const int n = std::min(warm_prefill, mapped_pages * kPageTokens);
    std::vector<int32_t> tokens(size_t(std::max(n, n_seqs)), 0);
    const std::vector<int32_t> prev(size_t(n_prev), 0);
    std::vector<kernels::SamplingParams> sampling(static_cast<size_t>(n_seqs));
    for (size_t i = 0; i < sampling.size(); i += 2)
        sampling[i] = {.temperature = 1.0f, .top_k = 0, .top_p = 0.95f, .min_p = 0.05f, .seed = 1, .step = 0};

    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(n));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(n, warm_stream));
    }
    StepPlan p;
    p.tokens = std::span(tokens).first(size_t(n));
    p.seqs = {{.state_slot = 0,
               .first_token = 0,
               .n_tokens = n,
               .start_pos = 0,
               .kv_pages = std::span(pages).first(size_t((n + kPageTokens - 1) / kPageTokens)),
               .ple_prev_tokens = {}}};
    if (auto r = run_step(p, std::span(sampling).first(1), /*decode=*/false, max_context, /*served=*/false); !r)
        return r.error();
    if (use_mtp) {
        // Warm MTP Q5_K dense MMQ (T > 8) and MMVQ (T = 1) while prefill workspace is mapped.
        const int mtp_n = std::min(n, 32);
        StepPlan mp;
        mp.tokens = std::span(tokens).first(size_t(mtp_n));
        mp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = mtp_n,
                    .start_pos = 0,
                    .kv_pages = std::span(pages).first(1),
                    .ple_prev_tokens = {}}};
        AM_CHECK(mtp_warm_up_prefill(mp));
    }
    // Release elastic prefill buffers before decode graph capture and replay.
    sync_all_streams();
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(0));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(0, false));
    }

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
                              .kv_pages = pages,
                              .ple_prev_tokens = prev});
        if (auto r = run_step(p, std::span(sampling).first(size_t(batch)), /*decode=*/true, max_context,
                              /*served=*/false);
            !r)
            return r.error();
    }
    if (use_mtp) {
        StepPlan mp;
        mp.tokens = std::span(tokens).first(1);
        mp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = 0,
                    .kv_pages = std::span(pages).first(1),
                    .ple_prev_tokens = {}}};
        AM_CHECK(mtp_warm_up_decode(mp));
    }
    if (verify_max_w > 1) {
        // Warm speculative_accept + StateSlots::commit local memory so served requests allocate 0 bytes.
        const int W = use_mtp ? (mtp_k + 1) : drafts.warm_verify_width();
        std::vector<int32_t> wtoks(size_t(W), 0);
        StepPlan vp;
        vp.tokens = wtoks;
        vp.all_logits = true;
        vp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = W,
                    .start_pos = 0,
                    .kv_pages = std::span(pages).first(1),
                    .ple_prev_tokens = prev}};
        params_host[0] = sampling[0];
        const DraftStaging staging = draft_staging();
        for (int j = 0; j < W - 1; ++j)
            stage_one_hot(staging, j, 0);
        spec_slot_host[0] = 0;
        std::vector<ModelRuntime> rts;
        for (size_t r = 0; r < ranks.size(); ++r) {
            rts.push_back(runtime(r, 0, nullptr, /*verify=*/true));
            AM_TRY(const StepShape sh, ranks[r].model->prepare(vp, rts[r]));
            (void)sh;
        }
        const StepShape vsh = verify_shape(W, max_context);
        if (use_graphs && (use_mtp || drafts.warm_verify_graphed()) && !r0().verify_graphs.empty()) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.verify_graphs[size_t(W - 2)][0].launch(*rk.stream, 1);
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

    const void* prefetched_raw = nullptr;
    int used_ahead_buf = -1;
    if (ple_rows && ple_ahead.valid) {
        if (ple_ahead.seq_id == s.id && ple_ahead.start_tok == start && ple_ahead.n_tokens == n) {
            if (Status st = drain_ple_ahead(); !st) {
                log_error("engine: PLE read-ahead failed: {}", st.error().message);
                finish(s, FinishReason::Error, st.error().message);
                return;
            }
            prefetched_raw = ple_ahead_buf[size_t(ple_ahead.buf_idx)]->host();
            used_ahead_buf = ple_ahead.buf_idx;
            ple_ahead.valid = false;
        } else {
            cancel_ple_ahead();
        }
    }

    NextPleAhead next_ahead;
    const NextPleAhead* next_ahead_ptr = nullptr;
    const int64_t end_pos = start + n;
    if (ple_rows && end_pos < s.n_prompt) {
        const PrefillChoice next =
            choose_prefill_chunk(end_pos, s.n_prompt, others_decoding, /*allow_split=*/!table);
        if (next.tokens > 0) {
            next_ahead = {.seq = &s,
                          .start_tok = end_pos,
                          .n_tokens = next.tokens,
                          .buf_idx = used_ahead_buf >= 0 ? (1 - used_ahead_buf) : 0};
            next_ahead_ptr = &next_ahead;
        }
    }

    // A request with a position table stages its chunk's 4-tuples (AoS) plus, for each token, the 4-tuple of the
    // block-first cell that qsa_pool_keys rotates the completed block with. Text stages neither: cell == position.
    std::span<const int32_t> positions;
    std::vector<int32_t> pool_positions;
    if (table) {
        const auto* prompt_pos = reinterpret_cast<const int32_t*>(s.prompt_positions.data());
        positions = {prompt_pos + 4 * start, size_t(4 * n)};
        const int ratio = std::max(1, r0().model->spec().kv.compress_ratio);
        pool_positions.resize(size_t(4 * n));
        for (int64_t j = 0; j < n; ++j)
            std::copy_n(prompt_pos + 4 * (((start + j) / ratio) * ratio), 4, pool_positions.begin() + 4 * j);
    }
    step_prev.resize(size_t(n_prev));
    step_plan.all_logits = false;
    step_plan.tokens = std::span(s.tokens).subspan(size_t(start), size_t(n));
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = n,
                       .start_pos = s.next_pos,
                       .start_tok = start,
                       .positions = positions,
                       .pool_positions = pool_positions,
                       .kv_pages = s.pages,
                       .ple_prev_tokens = predecessors(s, start, step_prev.data()),
                       .snapshot_slot = hook ? s.tip_slot : -1,
                       .snapshot_tok = hook ? s.tip : -1,
                       .images = s.image_slices}};
    const bool last = end_pos == s.n_prompt;
    step_params.assign(last ? 1 : 0, sampling_of(s));
    auto ids = run_step(step_plan, step_params, /*decode=*/false, plan.max_context, /*served=*/true, prefetched_raw,
                        next_ahead_ptr);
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
                           .kv_pages = s.pages,
                           .plan = &step_plan,
                           .rts = rts});
    }
    if (use_mtp && s.mtp_slot >= 0) {
        if (Status st = mtp_after_prefill(s, step_plan, start, n); !st)
            log_warn("engine: MTP prefill KV update failed: {}", st.error().message);
    }
    s.prefill_speed.observe(n, chunk_sw.elapsed_ms());
    log_prefill(s);
    s.tip_written = s.tip_written || hook;
    if (last)
        take_token(s, ids.value()[0]);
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
    if (batch.size() == 1 && verify_max_w > 1 && dump_dir.empty() && batch[0]->prompt_positions.empty()) {
        spec_decode_single(*batch[0]);
        return;
    }
    // If any sequence in this step carries a position table, every sequence stages one: a table can complete an
    // indexer block whose first cell is in an earlier step, which stage() cannot derive from the step alone. Text
    // slices get equal positions and their block-first cell's position, so IMROPE is bit-identical to rope_neox.
    const bool table = std::ranges::any_of(batch, [](const Sequence* s) { return !s->prompt_positions.empty(); });
    std::vector<int32_t> positions;
    std::vector<int32_t> pool_positions;
    if (table) {
        const int ratio = std::max(1, r0().model->spec().kv.compress_ratio);
        positions.resize(4 * batch.size());
        pool_positions.resize(4 * batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto p4 = batch[i]->pos4_of_cell(batch[i]->n_done);
            const auto b4 = batch[i]->pos4_of_cell((batch[i]->n_done / ratio) * ratio);
            std::copy(p4.begin(), p4.end(), positions.begin() + 4 * std::ptrdiff_t(i));
            std::copy(b4.begin(), b4.end(), pool_positions.begin() + 4 * std::ptrdiff_t(i));
        }
    }
    step_tokens.clear();
    step_prev.resize(batch.size() * size_t(n_prev));
    step_params.clear();
    step_plan.all_logits = false;
    step_plan.seqs.clear();
    for (size_t i = 0; i < batch.size(); ++i) {
        const Sequence& s = *batch[i];
        step_tokens.push_back(s.tokens[size_t(s.n_done)]);
        step_params.push_back(sampling_of(s));
        step_plan.seqs.push_back(
            {.state_slot = s.slot,
             .first_token = int(i),
             .n_tokens = 1,
             .start_pos = s.next_pos,
             .start_tok = s.n_done,
             .positions = table ? std::span<const int32_t>(positions).subspan(4 * i, 4) : std::span<const int32_t>{},
             .pool_positions =
                 table ? std::span<const int32_t>(pool_positions).subspan(4 * i, 4) : std::span<const int32_t>{},
             .kv_pages = s.pages,
             .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data() + i * size_t(n_prev))});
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
    std::vector<ModelRuntime> rts;
    if (drafts.active())
        rts = draft_runtimes();
    for (size_t i = 0; i < batch.size(); ++i) {
        const Sequence& s = *batch[i];
        drafts.after_step({.kind = TargetStep::Kind::Decode,
                           .seq = s.draft_slot,
                           .state_slot = s.slot,
                           .cell = s.n_done,
                           .pos = s.next_pos,
                           .n_tokens = 1,
                           .row = int(i),
                           .batch_rows = int(batch.size()),
                           .tokens = s.tokens,
                           .kv_pages = s.pages,
                           .rts = rts});
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        note_decode(*batch[i], 1, step_ms);
        ++batch[i]->n_done;
        batch[i]->next_pos = batch[i]->pos4_of_cell(batch[i]->n_done)[0];
        mtp_after_decode(*batch[i]);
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
}


} // namespace am
