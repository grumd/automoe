// DFlash2 draft: weight upload, target-tap injection, the eager noise block, the selector walk and the target head
// view. The forward math and the selector formulas are copied from llama.cpp (https://github.com/ggml-org/llama.cpp)
// at commit c59af87cb91392d754ec61674829e3cd2644682c, files src/models/dflash.cpp and src/models/dflash2.cpp; MIT
// license, Copyright (c) 2023-2026 the ggml authors. The ring/GQA attention and the selector kernels are ours (see
// kernels/dflash.h).
#include "model/qwen4/dflash_draft.h"

#include "base/log.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/norm.h"
#include "kernels/rope.h"
#include "model/qwen4/qwen4.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace am {

namespace {

constexpr uint64_t kTensorAlign = 256;
constexpr int kRingSlack = 64; // the ring holds the window plus this many slots (2 x 2 x 128 x 2112 per layer)

size_t align_up(size_t n, size_t align) {
    return (n + align - 1) / align * align;
}

// A DeviceBuffer that a default-constructed Impl can hold: the factory allocates into it.
struct Buf {
    std::optional<gpu::DeviceBuffer> buf;

    Status alloc(int device, size_t bytes) {
        auto b = gpu::DeviceBuffer::create(device, std::max<size_t>(bytes, 1));
        if (!b.ok())
            return b.error();
        buf.emplace(std::move(b).value());
        return {};
    }
    void* data() const { return buf ? buf->data() : nullptr; }
    size_t bytes() const { return buf ? buf->bytes() : 0; }
};

void copy_dump(float* dst, const void* src, size_t floats, cudaStream_t stream) {
    if (dst != nullptr && floats > 0)
        gpu::copy_async(dst, src, floats * sizeof(float), stream);
}

// The first index of the row's maximum: ties go to the lower candidate index, the canonical token-id order.
int argmax_first(const float* row, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (row[i] > row[best])
            best = i;
    return best;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// DflashHead

Result<DflashHead> DflashHead::create(Qwen4& target, ModelRuntime rt, int max_tokens, int64_t draft_vocab,
                                 Qwen4* peer, ModelRuntime peer_rt, cudaStream_t peer_stream, int target_device) {
    if (max_tokens <= 0)
        return make_error("dflash head: token rows {} is invalid", max_tokens);
    if (draft_vocab <= 0 || draft_vocab > target.config().n_vocab)
        return make_error("dflash head: draft vocabulary {} does not fit the target's {} rows", draft_vocab,
                          target.config().n_vocab);
    if ((peer == nullptr) != (peer_stream == nullptr))
        return make_error("dflash head: the TP peer model and stream must be given together");
    DflashHead h;
    h.target_ = &target;
    h.rt_ = rt;
    h.max_tokens_ = max_tokens;
    h.peer_ = peer;
    h.peer_rt_ = peer_rt;
    h.peer_stream_ = peer_stream;
    h.device_ = target_device >= 0 ? target_device : gpu::current_device_info().ordinal;
    return h;
}

void DflashHead::embed_tokens(const int32_t* ids, float* out, int n_tokens, cudaStream_t stream) const {
    target_->embed_tokens(ids, out, n_tokens, stream);
}

Result<const float*> DflashHead::project_logits(const float* h, int n_tokens, cudaStream_t stream) {
    if (h == nullptr || n_tokens <= 0)
        return make_error("dflash head: project_logits needs hidden rows");
    if (n_tokens > max_tokens_)
        return make_error("dflash head: {} rows exceed the {} allocated", n_tokens, max_tokens_);
    Result<const float*> logits = target_->project_logits(h, n_tokens, rt_, stream);
    if (!logits)
        return logits;
    if (peer_ != nullptr) {
        // Rank 0's call stored its hidden rows in the fixed peer slot and recorded the event; rank 1 waits, multiplies
        // its vocab shard and writes it into rank 0's logits buffer. Rank 0's gather waits on rank 1's signal.
        Result<const float*> peer_logits = peer_->project_logits(h, n_tokens, peer_rt_, peer_stream_);
        if (!peer_logits)
            return peer_logits;
        gpu::set_device(device_);
    }
    return logits;
}

// ---------------------------------------------------------------------------------------------------------------------
// DflashModel

struct DflashModel::Impl {
    DflashConfig config;
    DflashWeights weights;
    int device = 0;
    int max_seqs = 0;
    int max_inject_rows = 0;
    int ring_tokens = 0;
    int n_vocab = 0;
    int top_k = 0;
    int64_t tap_dim = 0;
    int64_t kv_dim = 0;

    Buf arena;
    std::vector<Buf> ring_k, ring_v;
    Buf g_buf, k_buf, v_buf, positions, valid_from, committed, matmul_ws;
    Buf inp_noise, noise_norm, attn_coeff, attn_conv_in, q_raw, k_raw, v_raw, attn_ws, attn_out, attn_proj,
        attn_conv_out;
    Buf ffn_inp, ffn_norm, ffn_coeff, ffn_conv_in, ffn_gate, ffn_up, ffn_out, ffn_conv_out, l_out, result_norm;
    Buf sel_ids, sel_values, sel_gate, sel_pred, sel_score, sel_ws;
    Buf block_ids;
    size_t selector_ws_bytes = 0;
    size_t scratch_bytes = 0;

    std::vector<int32_t> pos_host, valid_host, committed_host, ids_host, anchor_row;
    std::vector<float> score_host, probs, lattice_host;

    std::optional<DflashHead> head;
    DflashDump dump;
    struct Slot {
        int64_t committed = 0;
        int64_t valid_from = 0;
    };
    std::vector<Slot> slots;
    DflashTiming timing;

    int n_pos() const { return config.block_size - 1; }
    int64_t ring_seq_stride() const { return int64_t(ring_tokens) * kv_dim; }
    size_t ring_bytes() const {
        return size_t(config.n_layer) * 2 * size_t(max_seqs) * size_t(ring_tokens) * size_t(kv_dim) *
               sizeof(uint16_t);
    }

    Status alloc(Buf& b, size_t bytes) {
        AM_CHECK(b.alloc(device, bytes));
        scratch_bytes += b.bytes();
        return {};
    }

    template <class F>
    void each_weight(F&& f) {
        f(weights.fc);
        f(weights.enc_output_norm);
        f(weights.output_norm);
        f(weights.selector_hidden);
        f(weights.selector_predecessor);
        f(weights.selector_successor);
        for (DflashLayerWeights& l : weights.layers) {
            f(l.attn_norm);
            f(l.attn_q);
            f(l.attn_k);
            f(l.attn_v);
            f(l.attn_q_norm);
            f(l.attn_k_norm);
            f(l.attn_output);
            f(l.attn_conv_base);
            f(l.attn_conv_proj);
            f(l.ffn_norm);
            f(l.ffn_gate);
            f(l.ffn_up);
            f(l.ffn_down);
            f(l.ffn_conv_base);
            f(l.ffn_conv_proj);
        }
    }

    Status upload_weights(cudaStream_t stream);
    Status run_block(int slot, int64_t n_done, int32_t anchor, cudaStream_t stream);
    void walk(int k_wanted, const kernels::SamplingParams& sampling, float p_min, DflashProposal& out);
    void publish_state(cudaStream_t stream);
};

Status DflashModel::Impl::upload_weights(cudaStream_t stream) {
    std::vector<DenseWeight*> dense;
    each_weight([&](DenseWeight& d) { dense.push_back(&d); });

    std::vector<uint64_t> offsets(dense.size());
    uint64_t total = 0;
    for (size_t i = 0; i < dense.size(); ++i) {
        total = align_up(total, kTensorAlign);
        offsets[i] = total;
        total += dense[i]->tensor->bytes;
    }
    AM_CHECK(arena.alloc(device, total));
    auto* base = static_cast<std::byte*>(arena.data());

    size_t i = 0;
    each_weight([&](DenseWeight& d) {
        gpu::copy_async(base + offsets[i], d.tensor->data, d.tensor->bytes, stream);
        d.data = base + offsets[i];
        ++i;
    });
    gpu::sync_stream(stream);
    return {};
}

void DflashModel::Impl::publish_state(cudaStream_t stream) {
    for (int s = 0; s < max_seqs; ++s) {
        valid_host[size_t(s)] = int32_t(slots[size_t(s)].valid_from);
        committed_host[size_t(s)] = int32_t(slots[size_t(s)].committed);
    }
    gpu::copy_async(valid_from.data(), valid_host.data(), size_t(max_seqs) * sizeof(int32_t), stream);
    gpu::copy_async(committed.data(), committed_host.data(), size_t(max_seqs) * sizeof(int32_t), stream);
}

Result<DflashModel> DflashModel::create(const DflashDraft& draft, const Options& opts) {
    const DflashConfig& c = draft.config();
    if (opts.max_seqs <= 0 || opts.max_seqs > 64)
        return make_error("dflash: max_seqs {} is outside 1..64", opts.max_seqs);
    if (opts.max_inject_rows <= 0)
        return make_error("dflash: max_inject_rows must be positive");
    if (c.rope_dims != c.head_dim)
        return make_error("dflash: rope_dims {} must equal head_dim {}: the attention kernel rotates the whole head",
                          c.rope_dims, c.head_dim);
    if (c.selector_top_k > kernels::kDflashMaxTopK)
        return make_error("dflash: selector top-k {} exceeds the kernel's {}", c.selector_top_k,
                          kernels::kDflashMaxTopK);
    if (c.block_size < 2 || c.block_size > 64)
        return make_error("dflash: block size {} is outside 2..64", c.block_size);
    if (draft.weights().layers.size() != size_t(c.n_layer))
        return make_error("dflash: {} layer weight sets for {} blocks", draft.weights().layers.size(), c.n_layer);

    auto impl = std::make_unique<Impl>();
    impl->config = c;
    impl->weights = draft.weights();
    impl->device = opts.device;
    impl->max_seqs = opts.max_seqs;
    impl->max_inject_rows = opts.max_inject_rows;
    impl->ring_tokens = c.n_swa + kRingSlack;
    impl->n_vocab = c.n_vocab;
    impl->top_k = c.selector_top_k;
    impl->tap_dim = c.tap_dim();
    impl->kv_dim = c.kv_dim();
    impl->slots.assign(size_t(opts.max_seqs), {});
    impl->valid_host.assign(size_t(opts.max_seqs), 0);
    impl->committed_host.assign(size_t(opts.max_seqs), 0);
    impl->pos_host.resize(size_t(std::max(opts.max_inject_rows, c.block_size)));
    impl->ids_host.resize(size_t(impl->n_pos() * c.selector_top_k));
    impl->anchor_row.resize(size_t(c.selector_top_k));
    impl->score_host.resize(size_t(impl->n_pos() * c.selector_top_k * c.selector_top_k));
    impl->probs.resize(size_t(c.selector_top_k));
    impl->lattice_host.assign(size_t(c.n_embd) * size_t(c.block_size), 0.0f);

    const size_t n_embd = size_t(c.n_embd);
    const size_t n_ff = size_t(c.n_ff);
    const size_t block = size_t(c.block_size);
    const size_t n_pos = size_t(impl->n_pos());
    const size_t top_k = size_t(c.selector_top_k);
    const size_t kv_dim = size_t(c.kv_dim());

    impl->ring_k.resize(size_t(c.n_layer));
    impl->ring_v.resize(size_t(c.n_layer));
    const size_t ring_bytes =
        size_t(opts.max_seqs) * size_t(impl->ring_tokens) * kv_dim * sizeof(uint16_t);
    for (int il = 0; il < c.n_layer; ++il) {
        AM_CHECK(impl->ring_k[size_t(il)].alloc(opts.device, ring_bytes));
        AM_CHECK(impl->ring_v[size_t(il)].alloc(opts.device, ring_bytes));
    }

    AM_CHECK(impl->alloc(impl->g_buf, size_t(opts.max_inject_rows) * n_embd * sizeof(float)));
    AM_CHECK(impl->alloc(impl->k_buf, size_t(opts.max_inject_rows) * kv_dim * sizeof(float)));
    AM_CHECK(impl->alloc(impl->v_buf, size_t(opts.max_inject_rows) * kv_dim * sizeof(float)));
    AM_CHECK(impl->alloc(impl->positions, std::max<size_t>(size_t(opts.max_inject_rows), block) * sizeof(int32_t)));
    AM_CHECK(impl->alloc(impl->valid_from, size_t(opts.max_seqs) * sizeof(int32_t)));
    AM_CHECK(impl->alloc(impl->committed, size_t(opts.max_seqs) * sizeof(int32_t)));

    size_t ws_bytes = 0;
    const auto ws_for = [&](const DenseWeight& d, size_t n_tokens) {
        ws_bytes =
            std::max(ws_bytes, kernels::matmul_workspace_bytes(d.tensor->type, d.tensor->ne[0], int64_t(n_tokens)));
    };
    ws_for(impl->weights.fc, size_t(opts.max_inject_rows));
    for (const DflashLayerWeights& l : impl->weights.layers)
        for (const DenseWeight* d : {&l.attn_k, &l.attn_v})
            ws_for(*d, size_t(opts.max_inject_rows));
    for (const DflashLayerWeights& l : impl->weights.layers)
        for (const DenseWeight* d :
             {&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_output, &l.attn_conv_proj, &l.ffn_gate, &l.ffn_up,
              &l.ffn_down, &l.ffn_conv_proj})
            ws_for(*d, block);
    ws_for(impl->weights.selector_hidden, n_pos);
    AM_CHECK(impl->alloc(impl->matmul_ws, ws_bytes));

    const auto alloc_f32 = [&](Buf& b, size_t rows, size_t width) {
        return impl->alloc(b, rows * width * sizeof(float));
    };
    AM_CHECK(alloc_f32(impl->inp_noise, block, n_embd));
    AM_CHECK(alloc_f32(impl->noise_norm, block, n_embd));
    AM_CHECK(alloc_f32(impl->attn_coeff, block, size_t(c.conv_proj_dim())));
    AM_CHECK(alloc_f32(impl->attn_conv_in, block, n_embd));
    AM_CHECK(alloc_f32(impl->q_raw, block, size_t(c.q_dim())));
    AM_CHECK(alloc_f32(impl->k_raw, block, kv_dim));
    AM_CHECK(alloc_f32(impl->v_raw, block, kv_dim));
    AM_CHECK(impl->alloc(impl->attn_ws, kernels::dflash_attn_workspace_bytes(int64_t(block), c.n_head, c.n_head_kv,
                                                                             c.head_dim)));
    AM_CHECK(alloc_f32(impl->attn_out, block, size_t(c.q_dim())));
    AM_CHECK(alloc_f32(impl->attn_proj, block, n_embd));
    AM_CHECK(alloc_f32(impl->attn_conv_out, block, n_embd));
    AM_CHECK(alloc_f32(impl->ffn_inp, block, n_embd));
    AM_CHECK(alloc_f32(impl->ffn_norm, block, n_embd));
    AM_CHECK(alloc_f32(impl->ffn_coeff, block, size_t(c.conv_proj_dim())));
    AM_CHECK(alloc_f32(impl->ffn_conv_in, block, n_embd));
    AM_CHECK(alloc_f32(impl->ffn_gate, block, n_ff));
    AM_CHECK(alloc_f32(impl->ffn_up, block, n_ff));
    AM_CHECK(alloc_f32(impl->ffn_out, block, n_embd));
    AM_CHECK(alloc_f32(impl->ffn_conv_out, block, n_embd));
    AM_CHECK(alloc_f32(impl->l_out, block, n_embd));
    AM_CHECK(alloc_f32(impl->result_norm, block, n_embd));
    AM_CHECK(impl->alloc(impl->sel_ids, n_pos * top_k * sizeof(int32_t)));
    AM_CHECK(alloc_f32(impl->sel_values, n_pos, top_k));
    AM_CHECK(alloc_f32(impl->sel_gate, n_pos, size_t(c.selector_rank)));
    AM_CHECK(impl->alloc(impl->sel_pred, n_pos * top_k * sizeof(int32_t)));
    AM_CHECK(alloc_f32(impl->sel_score, n_pos * top_k, top_k));
    AM_CHECK(impl->alloc(impl->block_ids, block * sizeof(int32_t)));
    impl->selector_ws_bytes =
        kernels::dflash_selector_workspace_bytes(int64_t(n_pos), int64_t(top_k), int64_t(top_k), c.selector_rank);
    AM_CHECK(impl->alloc(impl->sel_ws, impl->selector_ws_bytes));

    if (impl->weights.selector_predecessor.tensor->type != impl->weights.selector_successor.tensor->type)
        return make_error("dflash: the selector tables differ in type ({} vs {})",
                          quant_info(impl->weights.selector_predecessor.tensor->type)->name,
                          quant_info(impl->weights.selector_successor.tensor->type)->name);

    AM_TRY(gpu::Stream stream, gpu::Stream::create(opts.device));
    AM_CHECK(impl->upload_weights(stream.get()));

    log_info("dflash: {} blocks on device {}: {:.1f} MiB weights, {:.1f} MiB ring ({} seqs x {} tokens), "
             "{:.1f} MiB scratch",
             c.n_layer, opts.device, double(impl->arena.bytes()) / (1024.0 * 1024.0),
             double(impl->ring_bytes()) / (1024.0 * 1024.0), opts.max_seqs, impl->ring_tokens,
             double(impl->scratch_bytes) / (1024.0 * 1024.0));
    return DflashModel(std::move(impl));
}

Status DflashModel::after_step(int slot, int64_t pos0, int n, int64_t first_row, const float* features,
                               cudaStream_t stream) {
    Impl& d = *impl_;
    if (slot < 0 || slot >= d.max_seqs)
        return make_error("dflash: slot {} is outside 0..{}", slot, d.max_seqs - 1);
    if (n < 0 || n > d.max_inject_rows)
        return make_error("dflash: after_step got {} rows, the scratch holds {}", n, d.max_inject_rows);
    if (n == 0)
        return {};
    if (features == nullptr)
        return make_error("dflash: after_step got no target features");
    if (pos0 < 0 || first_row < 0)
        return make_error("dflash: negative position {} or first row {}", pos0, first_row);
    if (pos0 + n > std::numeric_limits<int32_t>::max())
        return make_error("dflash: position {} is past the int32 range", pos0 + n);

    // A step that starts at 0 begins a new sequence in this slot (a reused request or a reset prefix cache): drop the
    // old committed range so attention never reads its rows. A prompt that starts past 0 (a prefix-cache hit) calls
    // reset_slot() first; its first after_step's gap then sets valid_from to pos0.
    if (pos0 == 0)
        d.slots[size_t(slot)] = {};

    // A row older than the ring's live floor would overwrite the slot of a newer row: the caller must pass the
    // retained tail (the target tap scratch holds only the window). Re-writing live rows is idempotent and allowed.
    const int64_t oldest = d.slots[size_t(slot)].committed - d.ring_tokens;
    if (pos0 < oldest)
        return make_error("dflash: positions from {} are no longer in the ring (committed {}, ring {} tokens)", pos0,
                          d.slots[size_t(slot)].committed, d.ring_tokens);

    const DflashConfig& c = d.config;
    for (int i = 0; i < n; ++i)
        d.pos_host[size_t(i)] = int32_t(pos0 + i);
    gpu::copy_async(d.positions.data(), d.pos_host.data(), size_t(n) * sizeof(int32_t), stream);

    const float* feats = features + first_row * d.tap_dim;
    kernels::matmul(d.weights.fc.view(), feats, static_cast<float*>(d.g_buf.data()), n,
                    {d.matmul_ws.data(), d.matmul_ws.bytes()}, stream);
    kernels::rms_norm(static_cast<const float*>(d.g_buf.data()), d.weights.enc_output_norm.f32(),
                      static_cast<float*>(d.g_buf.data()), n, c.n_embd, 1, c.rms_eps, stream);
    copy_dump(d.dump.g, d.g_buf.data(), size_t(n) * size_t(c.n_embd), stream);

    auto* k = static_cast<float*>(d.k_buf.data());
    auto* v = static_cast<float*>(d.v_buf.data());
    const auto* positions = static_cast<const int32_t*>(d.positions.data());
    for (int il = 0; il < c.n_layer; ++il) {
        const DflashLayerWeights& l = d.weights.layers[size_t(il)];
        kernels::matmul(l.attn_k.view(), static_cast<const float*>(d.g_buf.data()), k, n,
                        {d.matmul_ws.data(), d.matmul_ws.bytes()}, stream);
        kernels::matmul(l.attn_v.view(), static_cast<const float*>(d.g_buf.data()), v, n,
                        {d.matmul_ws.data(), d.matmul_ws.bytes()}, stream);
        kernels::rms_norm(k, l.attn_k_norm.f32(), k, int64_t(n) * c.n_head_kv, c.head_dim, 1, c.rms_eps, stream);
        kernels::rope_neox(k, positions, k, n, c.n_head_kv, c.head_dim, c.rope_dims, c.rope_base, stream);
        if (d.dump.k_injected != nullptr)
            copy_dump(d.dump.k_injected[il], k, size_t(n) * size_t(d.kv_dim), stream);
        if (d.dump.v_injected != nullptr)
            copy_dump(d.dump.v_injected[il], v, size_t(n) * size_t(d.kv_dim), stream);
        kernels::dflash_ring_write(
            k, v, static_cast<uint16_t*>(d.ring_k[size_t(il)].data()) + slot * d.ring_seq_stride(),
            static_cast<uint16_t*>(d.ring_v[size_t(il)].data()) + slot * d.ring_seq_stride(), d.ring_seq_stride(),
            positions, nullptr, n, d.kv_dim, d.ring_tokens, stream);
    }

    auto& s = d.slots[size_t(slot)];
    const bool gap = pos0 > s.committed;
    s.committed = std::max(s.committed, pos0 + n);
    if (gap)
        s.valid_from = std::max(s.valid_from, pos0);
    s.valid_from = std::max(s.valid_from, s.committed - d.ring_tokens);
    s.valid_from = std::min(s.valid_from, s.committed);
    d.publish_state(stream);
    return {};
}

Status DflashModel::Impl::run_block(int slot, int64_t n_done, int32_t anchor, cudaStream_t stream) {
    if (!head)
        return make_error("dflash: draft() needs the target head; call set_head first");
    const DflashConfig& c = config;
    const int B = c.block_size;
    const int npos = n_pos();
    const size_t n_embd = size_t(c.n_embd);
    const size_t vocab = size_t(n_vocab);
    const size_t kk = size_t(top_k);
    const size_t kv = size_t(kv_dim);
    const int64_t stride = ring_seq_stride();

    // The block ids and their absolute positions.
    auto* ids = static_cast<int32_t*>(block_ids.data());
    std::array<int32_t, 64> block{}; // B <= 64
    block[0] = anchor;
    for (int i = 1; i < B; ++i)
        block[size_t(i)] = c.mask_token;
    gpu::copy_async(ids, block.data(), size_t(B) * sizeof(int32_t), stream);
    for (int i = 0; i < B; ++i)
        pos_host[size_t(i)] = int32_t(n_done + i);
    gpu::copy_async(positions.data(), pos_host.data(), size_t(B) * sizeof(int32_t), stream);
    const auto* positions_dev = static_cast<const int32_t*>(positions.data());
    const auto* vf = static_cast<const int32_t*>(valid_from.data()) + slot;
    const auto* committed_seq = static_cast<const int32_t*>(committed.data()) + slot;

    head->embed_tokens(ids, static_cast<float*>(inp_noise.data()), B, stream);
    copy_dump(dump.inp_noise, inp_noise.data(), size_t(B) * n_embd, stream);

    const kernels::Workspace ws{matmul_ws.data(), matmul_ws.bytes()};
    const float* inpL = static_cast<const float*>(inp_noise.data());
    for (int il = 0; il < c.n_layer; ++il) {
        const DflashLayerWeights& l = weights.layers[size_t(il)];
        const DflashLayerDump* ld = dump.layers != nullptr ? &dump.layers[il] : nullptr;
        auto* noise_norm_p = static_cast<float*>(noise_norm.data());
        auto* conv_in_p = static_cast<float*>(attn_conv_in.data());

        kernels::rms_norm(inpL, l.attn_norm.f32(), noise_norm_p, B, c.n_embd, 1, c.rms_eps, stream);
        if (ld != nullptr)
            copy_dump(ld->noise_norm, noise_norm_p, size_t(B) * n_embd, stream);
        kernels::matmul(l.attn_conv_proj.view(), noise_norm_p, static_cast<float*>(attn_coeff.data()), B, ws, stream);
        kernels::dflash_conv(noise_norm_p, static_cast<const float*>(attn_coeff.data()), l.attn_conv_base.f32(),
                             conv_in_p, B, B, c.n_embd, c.conv_kernel, c.conv_group, 0, stream);
        if (ld != nullptr)
            copy_dump(ld->attn_conv_in, conv_in_p, size_t(B) * n_embd, stream);

        auto* q = static_cast<float*>(q_raw.data());
        auto* k = static_cast<float*>(k_raw.data());
        auto* v = static_cast<float*>(v_raw.data());
        kernels::matmul(l.attn_q.view(), conv_in_p, q, B, ws, stream);
        kernels::matmul(l.attn_k.view(), conv_in_p, k, B, ws, stream);
        kernels::matmul(l.attn_v.view(), conv_in_p, v, B, ws, stream);
        kernels::dflash_attn(q, k, v, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
                             static_cast<const uint16_t*>(ring_k[size_t(il)].data()) + slot * stride,
                             static_cast<const uint16_t*>(ring_v[size_t(il)].data()) + slot * stride, stride,
                             positions_dev, vf, committed_seq, static_cast<float*>(attn_out.data()), B, B,
                             ring_tokens, c.n_head, c.n_head_kv, c.head_dim, c.n_swa, c.rms_eps, c.rope_base, 0.0f,
                             {attn_ws.data(), attn_ws.bytes()}, stream);
        if (ld != nullptr) {
            // dflash_attn leaves the normed+rotated Q then K at the front of its workspace.
            const auto* qn = static_cast<const float*>(attn_ws.data());
            const auto* kn = qn + size_t(B) * size_t(c.q_dim());
            copy_dump(ld->q, qn, size_t(B) * size_t(c.q_dim()), stream);
            copy_dump(ld->k, kn, size_t(B) * kv, stream);
            copy_dump(ld->v, v, size_t(B) * kv, stream);
        }

        auto* attn_proj_p = static_cast<float*>(attn_proj.data());
        kernels::matmul(l.attn_output.view(), static_cast<const float*>(attn_out.data()), attn_proj_p, B, ws, stream);
        auto* attn_conv_out_p = static_cast<float*>(attn_conv_out.data());
        kernels::dflash_conv(attn_proj_p, static_cast<const float*>(attn_coeff.data()), l.attn_conv_base.f32(),
                             attn_conv_out_p, B, B, c.n_embd, c.conv_kernel, c.conv_group, 1, stream);
        if (ld != nullptr)
            copy_dump(ld->attn_conv_out, attn_conv_out_p, size_t(B) * n_embd, stream);

        auto* ffn_inp_p = static_cast<float*>(ffn_inp.data());
        gpu::copy_async(ffn_inp_p, attn_conv_out_p, size_t(B) * n_embd * sizeof(float), stream);
        kernels::add_inplace(ffn_inp_p, inpL, int64_t(B) * c.n_embd, stream);
        if (ld != nullptr)
            copy_dump(ld->ffn_inp, ffn_inp_p, size_t(B) * n_embd, stream);

        auto* ffn_norm_p = static_cast<float*>(ffn_norm.data());
        kernels::rms_norm(ffn_inp_p, l.ffn_norm.f32(), ffn_norm_p, B, c.n_embd, 1, c.rms_eps, stream);
        if (ld != nullptr)
            copy_dump(ld->ffn_norm, ffn_norm_p, size_t(B) * n_embd, stream);
        kernels::matmul(l.ffn_conv_proj.view(), ffn_norm_p, static_cast<float*>(ffn_coeff.data()), B, ws, stream);
        auto* ffn_conv_in_p = static_cast<float*>(ffn_conv_in.data());
        kernels::dflash_conv(ffn_norm_p, static_cast<const float*>(ffn_coeff.data()), l.ffn_conv_base.f32(),
                             ffn_conv_in_p, B, B, c.n_embd, c.conv_kernel, c.conv_group, 0, stream);
        if (ld != nullptr)
            copy_dump(ld->ffn_conv_in, ffn_conv_in_p, size_t(B) * n_embd, stream);

        auto* gate = static_cast<float*>(ffn_gate.data());
        auto* up = static_cast<float*>(ffn_up.data());
        kernels::matmul(l.ffn_gate.view(), ffn_conv_in_p, gate, B, ws, stream);
        kernels::matmul(l.ffn_up.view(), ffn_conv_in_p, up, B, ws, stream);
        // up holds silu(gate) * up, read before write
        kernels::glu(kernels::GluAct::Silu, gate, up, up, B, c.n_ff, stream);
        auto* ffn_out_p = static_cast<float*>(ffn_out.data());
        kernels::matmul(l.ffn_down.view(), up, ffn_out_p, B, ws, stream);
        if (ld != nullptr)
            copy_dump(ld->ffn_out, ffn_out_p, size_t(B) * n_embd, stream);

        auto* ffn_conv_out_p = static_cast<float*>(ffn_conv_out.data());
        kernels::dflash_conv(ffn_out_p, static_cast<const float*>(ffn_coeff.data()), l.ffn_conv_base.f32(),
                             ffn_conv_out_p, B, B, c.n_embd, c.conv_kernel, c.conv_group, 1, stream);
        if (ld != nullptr)
            copy_dump(ld->ffn_conv_out, ffn_conv_out_p, size_t(B) * n_embd, stream);

        auto* l_out_p = static_cast<float*>(l_out.data());
        gpu::copy_async(l_out_p, ffn_conv_out_p, size_t(B) * n_embd * sizeof(float), stream);
        kernels::add_inplace(l_out_p, ffn_inp_p, int64_t(B) * c.n_embd, stream);
        if (ld != nullptr)
            copy_dump(ld->l_out, l_out_p, size_t(B) * n_embd, stream);
        inpL = l_out_p;
    }

    auto* result = static_cast<float*>(result_norm.data());
    kernels::rms_norm(inpL, weights.output_norm.f32(), result, B, c.n_embd, 1, c.rms_eps, stream);
    copy_dump(dump.result_norm, result, size_t(B) * n_embd, stream);

    auto logits_r = head->project_logits(result, B, stream);
    if (!logits_r.ok())
        return logits_r.error();
    const float* logits = logits_r.value();
    copy_dump(dump.logits, logits, size_t(B) * vocab, stream);

    // The selector reads block positions 1..npos, not the anchor row.
    const float logit_scale = c.logit_scale > 0.0f ? c.logit_scale : 1.0f;
    const float logit_softcap =
        (!c.selector_softcap_post && c.final_logit_softcapping > 0.0f) ? c.final_logit_softcapping : 0.0f;
    auto* sel_ids_p = static_cast<int32_t*>(sel_ids.data());
    auto* sel_values_p = static_cast<float*>(sel_values.data());
    kernels::dflash_top_k(logits + vocab, sel_ids_p, sel_values_p, npos, int64_t(vocab), int(kk), logit_scale,
                          logit_softcap, stream);

    const kernels::Workspace selector_ws{sel_ws.data(), sel_ws.bytes()};
    kernels::matmul(weights.selector_hidden.view(), result + n_embd, static_cast<float*>(sel_gate.data()), npos, ws,
                    stream);

    auto* pred = static_cast<int32_t*>(sel_pred.data());
    for (int s = 0; s < int(kk); ++s)
        anchor_row[size_t(s)] = anchor;
    gpu::copy_async(pred, anchor_row.data(), kk * sizeof(int32_t), stream);
    if (npos > 1)
        gpu::copy_async(pred + kk, sel_ids_p, size_t(npos - 1) * kk * sizeof(int32_t), stream);

    const kernels::WeightView pred_table = weights.selector_predecessor.view();
    const kernels::WeightView succ_table = weights.selector_successor.view();
    kernels::dflash_selector_score(pred_table.type, pred_table.data, pred_table.row_bytes, succ_table.data,
                                   succ_table.row_bytes, pred, sel_ids_p, npos, int64_t(kk), int64_t(kk),
                                   c.selector_rank, static_cast<const float*>(sel_gate.data()), sel_values_p,
                                   static_cast<float*>(sel_score.data()), selector_ws, stream,
                                   c.selector_softcap_post ? c.final_logit_softcapping : 0.0f);

    gpu::copy_async(ids_host.data(), sel_ids_p, size_t(npos) * kk * sizeof(int32_t), stream);
    gpu::copy_async(score_host.data(), sel_score.data(), size_t(npos) * kk * kk * sizeof(float), stream);
    gpu::sync_stream(stream);

    // The fixture's packed lattice: row 0 zero, then per position the ids as f32, the score block, zero padding.
    std::fill(lattice_host.begin(), lattice_host.end(), 0.0f);
    for (int q = 0; q < npos; ++q) {
        float* row = lattice_host.data() + size_t(q + 1) * n_embd;
        for (int s = 0; s < int(kk); ++s)
            row[size_t(s)] = float(ids_host[size_t(q) * kk + size_t(s)]);
        for (int p = 0; p < int(kk); ++p)
            for (int s = 0; s < int(kk); ++s)
                row[kk + size_t(p) * kk + size_t(s)] =
                    score_host[(size_t(q) * kk + size_t(p)) * kk + size_t(s)];
    }
    copy_dump(dump.lattice, lattice_host.data(), lattice_host.size(), stream);
    return {};
}

void DflashModel::Impl::walk(int k_wanted, const kernels::SamplingParams& sampling, float p_min,
                            DflashProposal& out) {
    out.tokens.clear();
    out.cand_ids.clear();
    out.cand_q.clear();
    out.token_p.clear();

    const int npos = n_pos();
    const int n = std::min(k_wanted, npos);
    if (n <= 0)
        return;

    const bool sample = sampling.temperature > 0.0f;
    const float temp = sample ? sampling.temperature : 1.0f;
    std::mt19937 rng(uint32_t(sampling.seed) ^ 0x85ebca6bu);
    rng.discard(sampling.step);

    out.cand_ids.reserve(size_t(n) * size_t(top_k));
    out.cand_q.reserve(size_t(n) * size_t(top_k));
    out.token_p.reserve(size_t(n));

    int predecessor = 0;
    for (int q = 0; q < n; ++q) {
        const float* scores = score_host.data() + (size_t(q) * top_k + size_t(predecessor)) * top_k;
        const int best = argmax_first(scores, top_k);

        // The driver's p_min gate: the max probability of softmax(scores / temp), at the argmax.
        float sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            probs[size_t(s)] = std::exp((scores[s] - scores[best]) / temp);
            sum += probs[size_t(s)];
        }
        const float q_max = 1.0f / sum;
        if (p_min > 0.0f && q_max < p_min)
            break;

        int chosen = best;
        if (sample) {
            for (int s = 0; s < top_k; ++s)
                probs[size_t(s)] /= sum;
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            for (int s = 0; s < top_k; ++s) {
                u -= probs[size_t(s)];
                if (u < 0.0) {
                    chosen = s;
                    break;
                }
            }
        }

        const int32_t* row = ids_host.data() + size_t(q) * top_k;
        for (int s = 0; s < top_k; ++s) {
            out.cand_ids.push_back(row[s]);
            out.cand_q.push_back(sample ? probs[size_t(s)] : (s == chosen ? 1.0f : 0.0f));
        }
        out.tokens.push_back(row[chosen]);
        out.token_p.push_back(q_max);
        predecessor = chosen;
    }
}

Status DflashModel::draft(int slot, int64_t n_done, int32_t anchor, int k, const kernels::SamplingParams& sampling,
                          float p_min, DflashProposal& out, cudaStream_t stream) {
    Impl& d = *impl_;
    if (slot < 0 || slot >= d.max_seqs)
        return make_error("dflash: slot {} is outside 0..{}", slot, d.max_seqs - 1);
    if (k < 0 || k > d.n_pos())
        return make_error("dflash: {} proposals exceed the block's {}", k, d.n_pos());
    if (n_done != d.slots[size_t(slot)].committed)
        return make_error("dflash: draft at position {}, but the slot holds {} committed positions", n_done,
                          d.slots[size_t(slot)].committed);
    if (anchor < 0 || anchor >= d.n_vocab)
        return make_error("dflash: anchor token {} is outside the vocab", anchor);
    if (!d.head)
        return make_error("dflash: draft() needs the target head; call set_head first");
    if (n_done + d.config.block_size > std::numeric_limits<int32_t>::max())
        return make_error("dflash: position {} is past the int32 range", n_done);

    const Stopwatch block_timer;
    AM_CHECK(d.run_block(slot, n_done, anchor, stream));
    d.timing.block_ms = block_timer.elapsed_ms();

    const Stopwatch selector_timer;
    d.walk(k, sampling, p_min, out);
    d.timing.selector_ms = selector_timer.elapsed_ms();
    for (int32_t t : out.tokens)
        if (t < 0 || t >= d.n_vocab)
            return make_error("dflash: the selector produced token {} outside the vocab (non-finite logits?)", t);
    return {};
}

Status DflashModel::reset_slot(int slot, cudaStream_t stream) {
    Impl& d = *impl_;
    if (slot < 0 || slot >= d.max_seqs)
        return make_error("dflash: slot {} is outside 0..{}", slot, d.max_seqs - 1);
    d.slots[size_t(slot)] = {};
    d.publish_state(stream);
    return {};
}

const DflashConfig& DflashModel::config() const {
    return impl_->config;
}

void DflashModel::set_head(DflashHead head) {
    impl_->head.emplace(std::move(head));
}

bool DflashModel::has_head() const {
    return impl_->head.has_value();
}

void DflashModel::set_dump(const DflashDump& dump) {
    impl_->dump = dump;
}

const DflashTiming& DflashModel::timing() const {
    return impl_->timing;
}

size_t DflashModel::ring_bytes() const {
    return impl_->ring_bytes();
}

size_t DflashModel::scratch_bytes() const {
    return impl_->scratch_bytes;
}

uint64_t DflashModel::weight_bytes() const {
    return impl_->arena.bytes();
}

int DflashModel::ring_tokens() const {
    return impl_->ring_tokens;
}

int DflashModel::max_seqs() const {
    return impl_->max_seqs;
}

DflashModel::DflashModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DflashModel::DflashModel(DflashModel&&) noexcept = default;
DflashModel& DflashModel::operator=(DflashModel&&) noexcept = default;
DflashModel::~DflashModel() = default;

} // namespace am