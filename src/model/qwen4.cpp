#include "model/qwen4.h"

#include "base/log.h"
#include "base/time.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/gdn.h"
#include "kernels/hc.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/ple.h"
#include "kernels/qsa.h"
#include "kernels/rope.h"
#include "kernels/router.h"
#include "runtime/ple_hash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace am {

namespace {

constexpr uint64_t kTensorAlign = 256; // every dense tensor starts 256-byte aligned in the arena
constexpr size_t kScratchAlign = 256;

double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

size_t align_up(size_t n, size_t align) {
    return ((n + align - 1) / align) * align;
}

class Carver {
public:
    explicit Carver(std::byte* base) : base_(base) {}

    template <class T>
    T* take(size_t count) {
        const size_t bytes = count * sizeof(T);
        T* ptr = base_ ? reinterpret_cast<T*>(base_ + used_) : nullptr;
        used_ += align_up(std::max(bytes, size_t(1)), kScratchAlign);
        return ptr;
    }

    void* take_bytes(size_t bytes) {
        void* ptr = base_ ? static_cast<void*>(base_ + used_) : nullptr;
        used_ += align_up(std::max(bytes, size_t(1)), kScratchAlign);
        return ptr;
    }

    size_t used() const { return used_; }

private:
    std::byte* base_;
    size_t used_ = 0;
};

// Writes activation dumps in the llama.cpp fixture format (tools/fixtures/README.md), readable by DumpReader.
class ActivationDumper {
public:
    static Result<ActivationDumper> open(const char* dir, int64_t n_tokens, std::span<const int32_t> tokens) {
        ActivationDumper d;
        std::error_code ec;
        const std::filesystem::path root(dir);
        std::filesystem::create_directories(root, ec);
        if (ec)
            return make_error("dump_dir '{}': create_directories failed: {}", dir, ec.message());

        d.bin_.open(root / "tensors.bin", std::ios::binary | std::ios::trunc);
        if (!d.bin_)
            return make_error("dump_dir '{}': failed to open tensors.bin", dir);

        d.idx_.open(root / "index.txt", std::ios::trunc);
        if (!d.idx_)
            return make_error("dump_dir '{}': failed to open index.txt", dir);
        d.idx_ << "# name type ne0 ne1 ne2 ne3 offset rows\n";
        d.idx_ << "# n_tokens " << n_tokens << "\n";

        std::ofstream tf(root / "tokens.txt", std::ios::trunc);
        if (!tf)
            return make_error("dump_dir '{}': failed to open tokens.txt", dir);
        for (size_t i = 0; i < tokens.size(); ++i)
            tf << (i ? " " : "") << tokens[i];
        tf << "\n";
        return d;
    }

    void write_f32(std::string_view name, const float* dev_ptr, std::array<int64_t, 4> ne, cudaStream_t stream) {
        write_impl(name, "f32", dev_ptr, ne, stream);
    }

    void write_i32(std::string_view name, const int32_t* dev_ptr, std::array<int64_t, 4> ne, cudaStream_t stream) {
        write_impl(name, "i32", dev_ptr, ne, stream);
    }

private:
    void write_impl(std::string_view name, const char* type_str, const void* dev_ptr, std::array<int64_t, 4> ne,
                    cudaStream_t stream) {
        const size_t nbytes = size_t(ne[0] * ne[1] * ne[2] * ne[3]) * 4;
        host_buf_.resize(nbytes);
        if (nbytes > 0) {
            gpu::copy_async(host_buf_.data(), dev_ptr, nbytes, stream);
            gpu::sync_stream(stream);
            bin_.write(reinterpret_cast<const char*>(host_buf_.data()), std::streamsize(nbytes));
        }
        idx_ << name << ' ' << type_str << ' ' << ne[0] << ' ' << ne[1] << ' ' << ne[2] << ' ' << ne[3] << ' '
             << offset_ << " all\n";
        offset_ += nbytes;
    }

    std::ofstream bin_;
    std::ofstream idx_;
    uint64_t offset_ = 0;
    std::vector<std::byte> host_buf_;
};

struct StepScratch {
    // Reusable activation & workspace buffers (grown lazily, never per-step on repeated decode).
    int64_t cap_tokens = 0;
    int64_t cap_context = 0;
    std::optional<gpu::DeviceBuffer> act_buf;

    // Pointers carved from act_buf
    float* residual = nullptr;
    float* xn = nullptr;
    float* x = nullptr;
    float* blk_out = nullptr;
    float* hc_down_inj = nullptr;
    float* hc_lo = nullptr;
    float* hc_gate = nullptr;
    float* router_all = nullptr;
    int32_t* topk_ids = nullptr;
    float* topk_weights = nullptr;
    float* sh_gate = nullptr;
    float* sh_up = nullptr;
    float* sh_act = nullptr;
    float* sh_out = nullptr;

    // Mixer sub-buffers (PLE, GDN, QSA share the same region since they never overlap in a layer)
    float* ple_embd = nullptr;
    float* ple_key = nullptr;
    float* ple_val = nullptr;
    float* ple_qry = nullptr;
    float* ple_gated = nullptr;
    float* ple_conv_in = nullptr;

    float* gdn_qkvz = nullptr;
    float* gdn_ba = nullptr;
    float* gdn_beta = nullptr;
    float* gdn_g = nullptr;
    float* gdn_conv = nullptr;
    float* gdn_q = nullptr;
    float* gdn_k = nullptr;
    float* gdn_out = nullptr;
    float* gdn_normed = nullptr;

    float* qsa_qg = nullptr;
    float* qsa_q = nullptr;
    float* qsa_k = nullptr;
    float* qsa_v = nullptr;
    float* qsa_idx_q = nullptr;
    float* qsa_idx_k_raw = nullptr;
    int32_t* qsa_sel_pos = nullptr;
    int32_t* qsa_sel_cnt = nullptr;
    float* qsa_attn_out = nullptr;

    void* ws = nullptr;
    size_t ws_bytes = 0;

    // Metadata staging (pinned host + device, grown lazily)
    size_t cap_meta_bytes = 0;
    std::optional<gpu::PinnedBuffer> meta_host;
    std::optional<gpu::DeviceBuffer> meta_dev;

    // PLE raw row staging (pinned host) + sequential index array [0..T*ple_n_heads-1] on device
    int64_t cap_ple_tokens = 0;
    std::optional<gpu::PinnedBuffer> ple_raw_host;
    std::optional<gpu::DeviceBuffer> ple_iota_dev;
    std::vector<int64_t> ple_row_ids;

    // Logits & last-token gather buffer (sized by n_out, independent of T for long prefills)
    int64_t cap_logits_tokens = 0;
    std::optional<gpu::DeviceBuffer> logits_buf;
    float* lm_in = nullptr;
    float* logits = nullptr;

    // Fence protecting pinned host buffers (meta_host, ple_raw_host) across back-to-back async calls
    std::optional<gpu::Event> host_staging_done;
    bool host_staging_pending = false;
};

struct StepMeta {
    int64_t T = 0;
    int64_t n_seqs = 0;
    int64_t n_seq_tokens = 0;
    int64_t max_context = 0;
    int64_t page_table_stride = 1;
    int64_t n_out = 0;

    const int32_t* d_tokens = nullptr;
    const int32_t* d_positions = nullptr;
    const int32_t* d_seq_ids = nullptr;
    const int32_t* d_slot_ids = nullptr;
    const int32_t* d_page_table = nullptr;
};

size_t compute_max_matmul_ws(const Qwen4Config& c, const Qwen4Weights& w, int64_t T) {
    size_t ws = 0;
    auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor == nullptr)
            return;
        const QuantType t = dw.tensor->type;
        if (t == QuantType::F32 || t == QuantType::BF16 || t == QuantType::F16)
            return;
        ws = std::max(ws, kernels::matmul_workspace_bytes(t, dw.tensor->ne[0], n_tok));
    };
    consider(w.global.output, T);
    consider(w.global.output_hc_down, T);
    consider(w.global.output_hc_up, T);
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights& lw = w.layers[size_t(il)];
        consider(lw.hc_attn.down_inject, T);
        consider(lw.hc_attn.up, T);
        consider(lw.hc_ffn.down_inject, T);
        consider(lw.hc_ffn.up, T);
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn) {
            consider(lw.gdn.qkv_gate, T);
            consider(lw.gdn.beta_alpha, T);
            consider(lw.gdn.out, T);
        } else {
            consider(lw.qsa.q, T);
            consider(lw.qsa.k, T);
            consider(lw.qsa.v, T);
            consider(lw.qsa.out, T);
            consider(lw.qsa.index_q, T);
            consider(lw.qsa.index_k, T);
        }
        if (c.layers[size_t(il)].ple) {
            consider(lw.ple.key, T);
            consider(lw.ple.value, T);
        }
        consider(lw.ffn.shared_gate, T);
        consider(lw.ffn.shared_up, T);
        consider(lw.ffn.shared_down, T);
    }
    return ws;
}

Status ensure_act_scratch(StepScratch& s, const Qwen4Config& c, const Qwen4Weights& w, int device, int64_t T,
                          int64_t max_context) {
    if (T <= s.cap_tokens && max_context <= s.cap_context && s.act_buf)
        return {};

    const int64_t new_T = std::max(T, s.cap_tokens);
    const int64_t new_ctx = std::max(max_context, s.cap_context);
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;
    const int64_t key_dim = int64_t(c.ssm_n_k_head) * c.ssm_state;
    const int64_t value_dim = c.ssm_inner;
    const int64_t conv_dim = 2 * key_dim + value_dim;
    const int64_t qkvz_dim = conv_dim + value_dim;
    const int64_t q_dim = int64_t(c.n_head) * c.head_dim;
    const int64_t kv_dim = int64_t(c.n_head_kv) * c.head_dim;
    const int64_t idx_q_dim = int64_t(c.index_n_head) * c.index_head_dim;
    const int64_t n_sel_max = int64_t(c.index_top_k) + c.index_compress_ratio - 1;
    const bool has_ple = std::ranges::any_of(c.layers, &LayerConfig::ple);
    const bool has_gdn = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Gdn; });
    const bool has_qsa = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Qsa; });

    size_t ws_bytes = compute_max_matmul_ws(c, w, new_T);
    if (has_gdn && new_T >= 64) {
        ws_bytes = std::max(ws_bytes, kernels::gdn_chunked_workspace_bytes(1, new_T, c.ssm_n_v_head, c.ssm_state));
    }
    if (has_qsa) {
        ws_bytes = std::max(
            ws_bytes, kernels::qsa_indexer_workspace_bytes(new_T, new_ctx, c.index_compress_ratio, c.index_top_k));
        ws_bytes = std::max(ws_bytes,
                            kernels::qsa_attend_workspace_bytes(new_T, c.n_head, c.n_head_kv, c.head_dim, n_sel_max));
    }
    ws_bytes = align_up(std::max(ws_bytes, kScratchAlign), kScratchAlign);

    auto layout = [&](std::byte* base) -> size_t {
        Carver cv(base);
        s.residual = cv.take<float>(size_t(new_T * hc_dim));
        s.xn = cv.take<float>(size_t(new_T * hc_dim));
        s.x = cv.take<float>(size_t(new_T * c.n_embd));
        s.blk_out = cv.take<float>(size_t(new_T * c.n_embd));
        s.hc_down_inj = cv.take<float>(size_t(new_T * (c.hc_rank + c.hc_count)));
        s.hc_lo = cv.take<float>(size_t(new_T * c.hc_rank));
        s.hc_gate = cv.take<float>(size_t(new_T * hc_dim));
        s.router_all = cv.take<float>(size_t(new_T * (c.n_expert + 1)));
        s.topk_ids = cv.take<int32_t>(size_t(new_T * c.n_expert_used));
        s.topk_weights = cv.take<float>(size_t(new_T * c.n_expert_used));
        s.sh_gate = cv.take<float>(size_t(new_T * c.shared_ffn));
        s.sh_up = cv.take<float>(size_t(new_T * c.shared_ffn));
        s.sh_act = cv.take<float>(size_t(new_T * c.shared_ffn));
        s.sh_out = cv.take<float>(size_t(new_T * c.n_embd));

        const size_t mixer_base_off = cv.used();
        std::byte* mixer_base = base ? base + mixer_base_off : nullptr;

        size_t max_mixer = 0;
        if (has_ple) {
            Carver mp(mixer_base);
            const int64_t emb_dim = int64_t(c.ple_n_heads()) * c.ple_head_dim;
            s.ple_embd = mp.take<float>(size_t(new_T * emb_dim));
            s.ple_key = mp.take<float>(size_t(new_T * hc_dim));
            s.ple_val = mp.take<float>(size_t(new_T * c.n_embd));
            s.ple_qry = mp.take<float>(size_t(new_T * hc_dim));
            s.ple_gated = mp.take<float>(size_t(new_T * hc_dim));
            s.ple_conv_in = mp.take<float>(size_t(new_T * hc_dim));
            max_mixer = std::max(max_mixer, mp.used());
        }
        if (has_gdn) {
            Carver mg(mixer_base);
            s.gdn_qkvz = mg.take<float>(size_t(new_T * qkvz_dim));
            s.gdn_ba = mg.take<float>(size_t(new_T * 2 * c.ssm_n_v_head));
            s.gdn_beta = mg.take<float>(size_t(new_T * c.ssm_n_v_head));
            s.gdn_g = mg.take<float>(size_t(new_T * c.ssm_n_v_head));
            s.gdn_conv = mg.take<float>(size_t(new_T * conv_dim));
            s.gdn_q = mg.take<float>(size_t(new_T * key_dim));
            s.gdn_k = mg.take<float>(size_t(new_T * key_dim));
            s.gdn_out = mg.take<float>(size_t(new_T * value_dim));
            s.gdn_normed = mg.take<float>(size_t(new_T * value_dim));
            max_mixer = std::max(max_mixer, mg.used());
        }
        if (has_qsa) {
            Carver mq(mixer_base);
            s.qsa_qg = mq.take<float>(size_t(new_T * 2 * q_dim));
            s.qsa_q = mq.take<float>(size_t(new_T * q_dim));
            s.qsa_k = mq.take<float>(size_t(new_T * kv_dim));
            s.qsa_v = mq.take<float>(size_t(new_T * kv_dim));
            s.qsa_idx_q = mq.take<float>(size_t(new_T * idx_q_dim));
            s.qsa_idx_k_raw = mq.take<float>(size_t(new_T * c.index_head_dim));
            s.qsa_sel_pos = mq.take<int32_t>(size_t(new_T * n_sel_max));
            s.qsa_sel_cnt = mq.take<int32_t>(size_t(new_T));
            s.qsa_attn_out = mq.take<float>(size_t(new_T * q_dim));
            max_mixer = std::max(max_mixer, mq.used());
        }
        cv.take_bytes(max_mixer);
        s.ws = cv.take_bytes(ws_bytes);
        s.ws_bytes = ws_bytes;
        return cv.used();
    };

    const size_t total = layout(nullptr);
    AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(device, total));
    layout(static_cast<std::byte*>(buf.data()));
    s.act_buf.emplace(std::move(buf));
    s.cap_tokens = new_T;
    s.cap_context = new_ctx;
    return {};
}

Status ensure_logits_scratch(StepScratch& s, const Qwen4Config& c, int device, int64_t n_out) {
    if (n_out <= s.cap_logits_tokens && s.logits_buf)
        return {};
    const int64_t new_n = std::max(n_out, s.cap_logits_tokens);
    auto layout = [&](std::byte* base) -> size_t {
        Carver cv(base);
        s.lm_in = cv.take<float>(size_t(new_n * c.n_embd));
        s.logits = cv.take<float>(size_t(new_n * c.n_vocab));
        return cv.used();
    };
    const size_t total = layout(nullptr);
    AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(device, total));
    layout(static_cast<std::byte*>(buf.data()));
    s.logits_buf.emplace(std::move(buf));
    s.cap_logits_tokens = new_n;
    return {};
}

Status ensure_ple_scratch(StepScratch& s, const Qwen4Config& c, const RowStore& ple_rows, int device, int64_t T,
                          cudaStream_t stream) {
    if (T <= s.cap_ple_tokens && s.ple_raw_host && s.ple_iota_dev)
        return {};
    const int64_t new_T = std::max(T, s.cap_ple_tokens);
    const int64_t n_ids = new_T * c.ple_n_heads();
    const size_t raw_bytes = size_t(n_ids) * size_t(ple_rows.row_bytes());
    AM_TRY(gpu::PinnedBuffer raw, gpu::PinnedBuffer::create(std::max(raw_bytes, size_t(256))));
    AM_TRY(gpu::DeviceBuffer iota_dev, gpu::DeviceBuffer::create(device, size_t(n_ids) * sizeof(int32_t)));
    std::vector<int32_t> h_iota(static_cast<size_t>(n_ids));
    std::iota(h_iota.begin(), h_iota.end(), 0);
    gpu::copy_async(iota_dev.data(), h_iota.data(), h_iota.size() * sizeof(int32_t), stream);
    gpu::sync_stream(stream);
    s.ple_raw_host.emplace(std::move(raw));
    s.ple_iota_dev.emplace(std::move(iota_dev));
    s.cap_ple_tokens = new_T;
    return {};
}

} // namespace

struct Qwen4::Impl {
    int device = 0;
    Qwen4Config config;
    Qwen4Weights weights;
    std::optional<gpu::DeviceBuffer> arena;
    StepScratch scratch;

    Status validate_and_prepare(const StepPlan& plan, const ModelRuntime* rt, bool need_rt, bool need_logits,
                                StepMeta& meta, cudaStream_t stream);
    Status run_ple(int il, int ple_idx, const StepPlan& plan, const ModelRuntime& rt, const StepMeta& meta,
                   float* residual, cudaStream_t stream, ActivationDumper* dumper);
    void run_layer(int il, int gdn_idx, int qsa_idx, const ModelRuntime& rt, const StepMeta& meta, float* residual,
                   bool have_pre_norm, const float* next_norm_gamma, cudaStream_t stream, ActivationDumper* dumper,
                   int32_t* router_ids_out, float* router_weights_out);
    const float* run_head(const StepPlan& plan, const StepMeta& meta, const float* residual, bool have_pre_norm,
                          cudaStream_t stream, ActivationDumper* dumper);
};

Status Qwen4::Impl::validate_and_prepare(const StepPlan& plan, const ModelRuntime* rt, bool need_rt, bool need_logits,
                                         StepMeta& meta, cudaStream_t stream) {
    const Qwen4Config& c = config;
    if (plan.tokens.empty())
        return make_error("Qwen4::forward: plan.tokens is empty");
    if (plan.seqs.empty())
        return make_error("Qwen4::forward: plan.seqs is empty");

    const int64_t T = int64_t(plan.tokens.size());
    const int64_t n_seqs = int64_t(plan.seqs.size());
    const int64_t n_seq_tokens = int64_t(plan.seqs[0].n_tokens);
    if (n_seq_tokens <= 0)
        return make_error("Qwen4::forward: seq 0 has non-positive n_tokens ({})", n_seq_tokens);

    for (int64_t t = 0; t < T; ++t) {
        if (plan.tokens[size_t(t)] < 0 || plan.tokens[size_t(t)] >= c.n_vocab)
            return make_error("Qwen4::forward: token[{}] = {} out of vocab range [0, {})", t, plan.tokens[size_t(t)],
                              c.n_vocab);
    }

    int64_t max_context = 0;
    int64_t page_table_stride = 1;
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.n_tokens != n_seq_tokens)
            return make_error("Qwen4::forward: ragged multi-sequence step (seq {} has {} tokens, seq 0 has {})", s_idx,
                              sl.n_tokens, n_seq_tokens);
        if (sl.first_token != s_idx * n_seq_tokens)
            return make_error("Qwen4::forward: seq {} first_token {} != expected {}", s_idx, sl.first_token,
                              s_idx * n_seq_tokens);
        if (sl.start_pos < 0)
            return make_error("Qwen4::forward: seq {} has negative start_pos {}", s_idx, sl.start_pos);
        max_context = std::max(max_context, sl.start_pos + sl.n_tokens);
        page_table_stride = std::max(page_table_stride, int64_t(sl.kv_pages.size()));
    }
    if (n_seqs * n_seq_tokens != T)
        return make_error("Qwen4::forward: sum of seq n_tokens ({}) != plan.tokens.size() ({})", n_seqs * n_seq_tokens,
                          T);

    if (need_rt) {
        if (rt == nullptr || rt->moe == nullptr || rt->kv == nullptr || rt->states == nullptr)
            return make_error("Qwen4::forward: ModelRuntime requires non-null moe, kv, and states");
        if (T > rt->moe->max_tokens())
            return make_error("Qwen4::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", T,
                              rt->moe->max_tokens());

        const KvGeometry& kvg = rt->kv->geometry();
        const KvGeometry want_kv = c.kv_geometry(kvg.page_tokens);
        if (kvg.n_attn_layers != want_kv.n_attn_layers || kvg.n_kv_heads != want_kv.n_kv_heads ||
            kvg.head_dim != want_kv.head_dim || kvg.idx_dim != want_kv.idx_dim ||
            kvg.compress_ratio != want_kv.compress_ratio)
            return make_error("Qwen4::forward: KvPool geometry does not match Qwen4Config");

        if (rt->states->layout() != c.state_layout())
            return make_error("Qwen4::forward: StateSlots layout does not match Qwen4Config");

        const bool has_ple = std::ranges::any_of(c.layers, &LayerConfig::ple);
        if (has_ple && rt->ple_rows == nullptr)
            return make_error("Qwen4::forward: model has PLE layers but rt.ple_rows is null");

        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            if (sl.state_slot < 0 || sl.state_slot >= rt->states->n_slots())
                return make_error("Qwen4::forward: seq {} state_slot {} out of range [0, {})", s_idx, sl.state_slot,
                                  rt->states->n_slots());
            const int64_t end_pos = sl.start_pos + sl.n_tokens;
            const int64_t need_pages = (end_pos + kvg.page_tokens - 1) / kvg.page_tokens;
            if (int64_t(sl.kv_pages.size()) < need_pages)
                return make_error("Qwen4::forward: seq {} has {} KV pages, need {} for end_pos {}", s_idx,
                                  sl.kv_pages.size(), need_pages, end_pos);
            for (int64_t p = 0; p < need_pages; ++p) {
                if (sl.kv_pages[size_t(p)] < 0 || sl.kv_pages[size_t(p)] >= rt->kv->n_pages())
                    return make_error("Qwen4::forward: seq {} kv_pages[{}] = {} out of range [0, {})", s_idx, p,
                                      sl.kv_pages[size_t(p)], rt->kv->n_pages());
            }
        }
    }

    // Wait for any previous step's async use of scratch / pinned staging buffers before resizing or overwriting them.
    if (scratch.host_staging_pending && scratch.host_staging_done) {
        scratch.host_staging_done->sync();
        scratch.host_staging_pending = false;
    }
    if (!scratch.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(device, /*timing=*/false));
        scratch.host_staging_done.emplace(std::move(ev));
    }

    const int64_t n_out = plan.all_logits ? T : n_seqs;
    AM_CHECK(ensure_act_scratch(scratch, c, weights, device, T, std::max(max_context, int64_t(1))));
    if (need_logits)
        AM_CHECK(ensure_logits_scratch(scratch, c, device, n_out));

    // Stage metadata (tokens, positions, seq_ids, slot_ids, page_table) into pinned host buffer and copy to device.
    auto layout_meta = [&](std::byte* base, int32_t*& tok, int32_t*& pos, int32_t*& seq, int32_t*& slot,
                           int32_t*& pt) -> size_t {
        Carver cv(base);
        tok = cv.take<int32_t>(size_t(T));
        pos = cv.take<int32_t>(size_t(T));
        seq = cv.take<int32_t>(size_t(T));
        slot = cv.take<int32_t>(size_t(n_seqs));
        pt = cv.take<int32_t>(size_t(n_seqs * page_table_stride));
        return cv.used();
    };
    int32_t *h_tok = nullptr, *h_pos = nullptr, *h_seq = nullptr, *h_slot = nullptr, *h_pt = nullptr;
    const size_t meta_bytes = layout_meta(nullptr, h_tok, h_pos, h_seq, h_slot, h_pt);
    if (meta_bytes > scratch.cap_meta_bytes) {
        AM_TRY(gpu::PinnedBuffer ph, gpu::PinnedBuffer::create(meta_bytes));
        AM_TRY(gpu::DeviceBuffer pd, gpu::DeviceBuffer::create(device, meta_bytes));
        scratch.meta_host.emplace(std::move(ph));
        scratch.meta_dev.emplace(std::move(pd));
        scratch.cap_meta_bytes = meta_bytes;
    }

    layout_meta(static_cast<std::byte*>(scratch.meta_host->host()), h_tok, h_pos, h_seq, h_slot, h_pt);
    std::memcpy(h_tok, plan.tokens.data(), size_t(T) * sizeof(int32_t));
    std::fill_n(h_pt, size_t(n_seqs * page_table_stride), int32_t(0));
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        h_slot[s_idx] = sl.state_slot;
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            h_pos[t] = int32_t(sl.start_pos + j);
            h_seq[t] = int32_t(s_idx);
        }
        if (!sl.kv_pages.empty())
            std::memcpy(h_pt + s_idx * page_table_stride, sl.kv_pages.data(), sl.kv_pages.size() * sizeof(int32_t));
    }
    gpu::copy_async(scratch.meta_dev->data(), scratch.meta_host->host(), meta_bytes, stream);

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_seq = nullptr, *d_slot = nullptr, *d_pt = nullptr;
    layout_meta(static_cast<std::byte*>(scratch.meta_dev->data()), d_tok, d_pos, d_seq, d_slot, d_pt);

    meta.T = T;
    meta.n_seqs = n_seqs;
    meta.n_seq_tokens = n_seq_tokens;
    meta.max_context = max_context;
    meta.page_table_stride = page_table_stride;
    meta.n_out = n_out;
    meta.d_tokens = d_tok;
    meta.d_positions = d_pos;
    meta.d_seq_ids = d_seq;
    meta.d_slot_ids = d_slot;
    meta.d_page_table = d_pt;
    return {};
}

Status Qwen4::Impl::run_ple(int il, int ple_idx, const StepPlan& plan, const ModelRuntime& rt, const StepMeta& meta,
                            float* residual, cudaStream_t stream, ActivationDumper* dumper) {
    const Qwen4Config& c = config;
    const PleWeights& pw = weights.layers[size_t(il)].ple;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_dim = hc * c.n_embd;
    const int n_heads = c.ple_n_heads();

    AM_CHECK(ensure_ple_scratch(scratch, c, *rt.ple_rows, device, T, stream));

    const PleHashConfig hcfg{
        .ngram_size = c.ple_ngram,
        .heads_per_ngram = c.ple_heads_per_ngram,
        .eos_token_id = c.ple_eos_token,
        .multipliers = c.ple_multipliers,
        .head_vocab_sizes = c.ple_head_vocab,
        .head_offsets = c.ple_head_offsets,
    };
    scratch.ple_row_ids.resize(size_t(T * n_heads));
    for (const SeqSlice& sl : plan.seqs) {
        const auto tok_span = plan.tokens.subspan(size_t(sl.first_token), size_t(sl.n_tokens));
        const auto row_span =
            std::span(scratch.ple_row_ids).subspan(size_t(sl.first_token * n_heads), size_t(sl.n_tokens * n_heads));
        AM_CHECK(ple_hash_tokens(hcfg, tok_span, sl.ple_prev_tokens, row_span));
    }
    AM_CHECK(rt.ple_rows->gather(scratch.ple_row_ids, scratch.ple_raw_host->host()));

    kernels::get_rows(weights.global.ple_table->type, scratch.ple_raw_host->device_ptr(), rt.ple_rows->row_bytes(),
                      c.ple_head_dim, static_cast<const int32_t*>(scratch.ple_iota_dev->data()), T * n_heads,
                      scratch.ple_embd, stream);
    if (dumper != nullptr)
        dumper->write_f32("ple_embd", scratch.ple_embd, {int64_t(n_heads) * c.ple_head_dim, T, 1, 1}, stream);

    const kernels::Workspace ws{scratch.ws, scratch.ws_bytes};
    kernels::matmul(pw.key.view(), scratch.ple_embd, scratch.ple_key, T, ws, stream);
    kernels::matmul(pw.value.view(), scratch.ple_embd, scratch.ple_val, T, ws, stream);
    kernels::rms_norm(scratch.ple_key, pw.norm_key.f32(), scratch.ple_key, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::rms_norm(residual, pw.norm_query.f32(), scratch.ple_qry, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::ple_gate(scratch.ple_key, scratch.ple_qry, scratch.ple_val, scratch.ple_gated, nullptr, T, hc, c.n_embd,
                      stream);
    kernels::rms_norm(scratch.ple_gated, pw.norm_conv.f32(), scratch.ple_conv_in, T * hc, c.n_embd, hc, c.rms_eps,
                      stream);
    kernels::ple_conv_silu(scratch.ple_conv_in, static_cast<const uint16_t*>(pw.conv1d.data),
                           rt.states->ple_conv_base(ple_idx), rt.states->ple_conv_slot_stride(), meta.d_slot_ids,
                           nullptr, scratch.ple_gated, residual, nullptr, 0, 0, meta.n_seqs, meta.n_seq_tokens, hc_dim,
                           c.ple_conv_kernel, c.ple_ngram, stream);
    return {};
}

void Qwen4::Impl::run_layer(int il, int gdn_idx, int qsa_idx, const ModelRuntime& rt, const StepMeta& meta,
                            float* residual, bool have_pre_norm, const float* next_norm_gamma, cudaStream_t stream,
                            ActivationDumper* dumper, int32_t* router_ids_out, float* router_weights_out) {
    const Qwen4Config& c = config;
    const LayerConfig& lc = c.layers[size_t(il)];
    const LayerWeights& lw = weights.layers[size_t(il)];
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_rank = c.hc_rank;
    const float inv_hc = 1.0f / float(hc);
    const kernels::Workspace ws{scratch.ws, scratch.ws_bytes};

    // 1. Attention HC mix
    if (!have_pre_norm)
        kernels::rms_norm(residual, lw.hc_attn.norm.f32(), scratch.xn, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::matmul(lw.hc_attn.down_inject.view(), scratch.xn, scratch.hc_down_inj, T, ws, stream);
    kernels::hc_down_silu(scratch.hc_down_inj, hc_rank + hc, scratch.hc_lo, hc_rank, inv_hc, T, stream);
    kernels::matmul(lw.hc_attn.up.view(), scratch.hc_lo, scratch.hc_gate, T, ws, stream);
    kernels::hc_pre_gated(scratch.xn, scratch.hc_gate, scratch.x, c.n_embd, hc, T, stream);

    // 2. Token mixer (GDN or QSA)
    if (lc.mixer == MixerKind::Gdn) {
        const GdnWeights& gw = lw.gdn;
        const int64_t key_dim = int64_t(c.ssm_n_k_head) * c.ssm_state;
        const int64_t value_dim = c.ssm_inner;
        const int64_t conv_dim = 2 * key_dim + value_dim;
        const int64_t qkvz_stride = conv_dim + value_dim;

        kernels::matmul(gw.qkv_gate.view(), scratch.x, scratch.gdn_qkvz, T, ws, stream);
        kernels::matmul(gw.beta_alpha.view(), scratch.x, scratch.gdn_ba, T, ws, stream);
        kernels::gdn_gates(scratch.gdn_ba, scratch.gdn_ba + c.ssm_n_v_head, 2 * c.ssm_n_v_head, gw.dt_bias.f32(),
                           gw.a.f32(), scratch.gdn_beta, scratch.gdn_g, T, c.ssm_n_v_head, stream);
        kernels::gdn_conv_silu(scratch.gdn_qkvz, qkvz_stride, gw.conv1d.f32(), rt.states->gdn_conv_base(gdn_idx),
                               rt.states->gdn_conv_slot_stride(), meta.d_slot_ids, scratch.gdn_conv, nullptr, 0, 0,
                               meta.n_seqs, meta.n_seq_tokens, conv_dim, c.ssm_conv_kernel, stream);

        // q/k L2 norm directly from strided [Q | K | V] per token
        const float eps_l2 = c.rms_eps / float(c.ssm_state);
        const float scale_l2 = 1.0f / std::sqrt(float(c.ssm_state));
        kernels::RmsNormEpilogue qk_ep{};
        qk_ep.scale = scale_l2;
        qk_ep.group_rows = c.ssm_n_k_head;
        qk_ep.x_group_stride = conv_dim;
        kernels::rms_norm(scratch.gdn_conv, nullptr, scratch.gdn_q, T * c.ssm_n_k_head, c.ssm_state, 0, eps_l2, qk_ep,
                          stream);
        kernels::rms_norm(scratch.gdn_conv + key_dim, nullptr, scratch.gdn_k, T * c.ssm_n_k_head, c.ssm_state, 0,
                          eps_l2, qk_ep, stream);

        const float* v_ptr = scratch.gdn_conv + 2 * key_dim;
        if (meta.n_seqs == 1 && meta.n_seq_tokens >= 64) {
            kernels::gdn_chunked(scratch.gdn_q, 0, scratch.gdn_k, 0, v_ptr, conv_dim, scratch.gdn_g, scratch.gdn_beta,
                                 rt.states->gdn_state_base(gdn_idx), rt.states->gdn_state_slot_stride(),
                                 meta.d_slot_ids, scratch.gdn_out, -1, nullptr, 0, meta.n_seqs, meta.n_seq_tokens,
                                 c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, ws, stream);
        } else {
            kernels::gdn_recurrent(scratch.gdn_q, 0, scratch.gdn_k, 0, v_ptr, conv_dim, scratch.gdn_g, scratch.gdn_beta,
                                   rt.states->gdn_state_base(gdn_idx), rt.states->gdn_state_slot_stride(),
                                   meta.d_slot_ids, scratch.gdn_out, nullptr, 0, 0, meta.n_seqs, meta.n_seq_tokens,
                                   c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, stream);
        }

        // Gated RMS norm reading Z directly from strided [QKV | Z] per token
        kernels::RmsNormEpilogue z_ep{};
        z_ep.gate = scratch.gdn_qkvz + conv_dim;
        z_ep.group_rows = c.ssm_n_v_head;
        z_ep.x_group_stride = value_dim;
        z_ep.gate_group_stride = qkvz_stride;
        kernels::rms_norm(scratch.gdn_out, gw.norm.f32(), scratch.gdn_normed, T * c.ssm_n_v_head, c.ssm_state, 1,
                          c.rms_eps, z_ep, stream);
        kernels::matmul(gw.out.view(), scratch.gdn_normed, scratch.blk_out, T, ws, stream);
        if (dumper != nullptr)
            dumper->write_f32(std::format("linear_attn_out-{}", il), scratch.blk_out, {c.n_embd, T, 1, 1}, stream);
    } else {
        const QsaWeights& qw = lw.qsa;
        const int64_t page_tokens = rt.kv->geometry().page_tokens;
        const int64_t n_sel_max = int64_t(c.index_top_k) + c.index_compress_ratio - 1;
        const int32_t* seq_ids_arg = meta.n_seqs > 1 ? meta.d_seq_ids : nullptr;

        kernels::matmul(qw.q.view(), scratch.x, scratch.qsa_qg, T, ws, stream);
        kernels::matmul(qw.k.view(), scratch.x, scratch.qsa_k, T, ws, stream);
        kernels::matmul(qw.v.view(), scratch.x, scratch.qsa_v, T, ws, stream);
        kernels::matmul(qw.index_q.view(), scratch.x, scratch.qsa_idx_q, T, ws, stream);
        kernels::matmul(qw.index_k.view(), scratch.x, scratch.qsa_idx_k_raw, T, ws, stream);

        // Q norm (strided across interleaved [q | gate] per head) + RoPE
        kernels::RmsNormEpilogue q_ep{};
        q_ep.x_stride = 2 * c.head_dim;
        kernels::rms_norm(scratch.qsa_qg, qw.q_norm.f32(), scratch.qsa_q, T * c.n_head, c.head_dim, 1, c.rms_eps, q_ep,
                          stream);
        kernels::rope_neox(scratch.qsa_q, meta.d_positions, scratch.qsa_q, T, c.n_head, c.head_dim, c.rope_dims,
                           c.rope_base, stream);

        // K norm + RoPE
        kernels::rms_norm(scratch.qsa_k, qw.k_norm.f32(), scratch.qsa_k, T * c.n_head_kv, c.head_dim, 1, c.rms_eps,
                          stream);
        kernels::rope_neox(scratch.qsa_k, meta.d_positions, scratch.qsa_k, T, c.n_head_kv, c.head_dim, c.rope_dims,
                           c.rope_base, stream);

        // Indexer Q norm + RoPE
        kernels::rms_norm(scratch.qsa_idx_q, qw.index_q_norm.f32(), scratch.qsa_idx_q, T * c.index_n_head,
                          c.index_head_dim, 1, c.rms_eps, stream);
        kernels::rope_neox(scratch.qsa_idx_q, meta.d_positions, scratch.qsa_idx_q, T, c.index_n_head, c.index_head_dim,
                           c.rope_dims, c.rope_base, stream);

        // Append KV + raw indexer keys, pool newly completed blocks, select top-k blocks, attend sparsely
        kernels::qsa_append_kv(scratch.qsa_k, scratch.qsa_v, scratch.qsa_idx_k_raw, meta.d_positions, seq_ids_arg,
                               meta.d_page_table, meta.page_table_stride, rt.kv->k_base(qsa_idx),
                               rt.kv->k_page_stride(), rt.kv->v_base(qsa_idx), rt.kv->v_page_stride(),
                               rt.kv->idx_raw_base(qsa_idx), rt.kv->idx_raw_page_stride(), T, page_tokens, c.n_head_kv,
                               c.head_dim, c.index_head_dim, stream);
        kernels::qsa_pool_keys(rt.kv->idx_raw_base(qsa_idx), rt.kv->idx_raw_page_stride(), qw.index_k_norm.f32(),
                               c.rms_eps, c.rope_dims, c.rope_base, meta.d_positions, seq_ids_arg, meta.d_page_table,
                               meta.page_table_stride, rt.kv->idx_pool_base(qsa_idx), rt.kv->idx_pool_page_stride(), T,
                               page_tokens, c.index_head_dim, c.index_compress_ratio, stream);
        kernels::qsa_indexer_select(scratch.qsa_idx_q, rt.kv->idx_pool_base(qsa_idx), rt.kv->idx_pool_page_stride(),
                                    meta.d_positions, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                                    scratch.qsa_sel_pos, scratch.qsa_sel_cnt, T, meta.max_context, page_tokens,
                                    c.index_n_head, c.index_head_dim, c.index_compress_ratio, c.index_top_k, ws,
                                    stream);
        kernels::qsa_attend_sparse(scratch.qsa_q, 0, 0, rt.kv->k_base(qsa_idx), rt.kv->k_page_stride(),
                                   rt.kv->v_base(qsa_idx), rt.kv->v_page_stride(), scratch.qsa_sel_pos,
                                   scratch.qsa_sel_cnt, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                                   scratch.qsa_attn_out, T, n_sel_max, page_tokens, c.n_head, c.n_head_kv, c.head_dim,
                                   0.0f, ws, stream);

        // Output gate (strided gate from [q | gate] per head) + output projection
        kernels::sigmoid_mul(scratch.qsa_attn_out, scratch.qsa_qg + c.head_dim, scratch.qsa_attn_out, T * c.n_head,
                             c.head_dim, 2 * c.head_dim, stream);
        kernels::matmul(qw.out.view(), scratch.qsa_attn_out, scratch.blk_out, T, ws, stream);
        if (dumper != nullptr)
            dumper->write_f32(std::format("attn_output-{}", il), scratch.blk_out, {c.n_embd, T, 1, 1}, stream);
    }

    // 3. Attention HC combine + FFN HC norm
    kernels::hc_post_rms_norm(residual, scratch.blk_out, scratch.hc_down_inj + hc_rank, hc_rank + hc, inv_hc,
                              lw.hc_ffn.norm.f32(), c.rms_eps, scratch.xn, c.n_embd, hc, T, stream);
    if (dumper != nullptr)
        dumper->write_f32(std::format("hc_combine-{}", il), residual, {c.n_embd, hc, T, 1}, stream);

    // 4. FFN HC mix
    kernels::matmul(lw.hc_ffn.down_inject.view(), scratch.xn, scratch.hc_down_inj, T, ws, stream);
    kernels::hc_down_silu(scratch.hc_down_inj, hc_rank + hc, scratch.hc_lo, hc_rank, inv_hc, T, stream);
    kernels::matmul(lw.hc_ffn.up.view(), scratch.hc_lo, scratch.hc_gate, T, ws, stream);
    kernels::hc_pre_gated(scratch.xn, scratch.hc_gate, scratch.x, c.n_embd, hc, T, stream);

    // 5. MoE FFN (257-row router + shared scale, shared expert, routed experts + combine)
    const FfnWeights& fw = lw.ffn;
    kernels::matmul(fw.router_and_shared_scale(), scratch.x, scratch.router_all, T, ws, stream);
    int32_t* ids_dst = router_ids_out != nullptr ? router_ids_out : scratch.topk_ids;
    float* w_dst = router_weights_out != nullptr ? router_weights_out : scratch.topk_weights;
    kernels::router_topk(scratch.router_all, ids_dst, w_dst, T, c.n_expert, c.n_expert_used, c.n_expert + 1, stream);
    if (dumper != nullptr)
        dumper->write_i32(std::format("ffn_moe_topk-{}", il), ids_dst, {c.n_expert_used, T, 1, 1}, stream);

    kernels::matmul(fw.shared_gate.view(), scratch.x, scratch.sh_gate, T, ws, stream);
    kernels::matmul(fw.shared_up.view(), scratch.x, scratch.sh_up, T, ws, stream);
    kernels::swiglu(scratch.sh_gate, scratch.sh_up, scratch.sh_act, T, c.shared_ffn, stream);
    kernels::matmul(fw.shared_down.view(), scratch.sh_act, scratch.sh_out, T, ws, stream);

    rt.moe->run(il, scratch.x, ids_dst, w_dst, T, scratch.blk_out, stream, scratch.sh_out,
                scratch.router_all + c.n_expert, c.n_expert + 1);
    if (dumper != nullptr)
        dumper->write_f32(std::format("ffn_out-{}", il), scratch.blk_out, {c.n_embd, T, 1, 1}, stream);

    // 6. FFN HC combine (fused with next norm unless followed by PLE or running in isolation)
    if (next_norm_gamma != nullptr) {
        kernels::hc_post_rms_norm(residual, scratch.blk_out, scratch.hc_down_inj + hc_rank, hc_rank + hc, inv_hc,
                                  next_norm_gamma, c.rms_eps, scratch.xn, c.n_embd, hc, T, stream);
    } else {
        kernels::hc_post(residual, scratch.blk_out, scratch.hc_down_inj + hc_rank, hc_rank + hc, inv_hc, c.n_embd, hc,
                         T, stream);
    }
    if (dumper != nullptr)
        dumper->write_f32(std::format("l_last-{}", il), residual, {c.n_embd, hc, T, 1}, stream);
}

const float* Qwen4::Impl::run_head(const StepPlan& plan, const StepMeta& meta, const float* residual,
                                   bool have_pre_norm, cudaStream_t stream, ActivationDumper* dumper) {
    const Qwen4Config& c = config;
    const GlobalWeights& gw = weights.global;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const float inv_hc = 1.0f / float(hc);
    const kernels::Workspace ws{scratch.ws, scratch.ws_bytes};

    if (!have_pre_norm)
        kernels::rms_norm(residual, gw.output_hc_norm.f32(), scratch.xn, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::matmul(gw.output_hc_down.view(), scratch.xn, scratch.hc_lo, T, ws, stream);
    kernels::hc_down_silu(scratch.hc_lo, c.hc_rank, scratch.hc_lo, c.hc_rank, inv_hc, T, stream);
    kernels::matmul(gw.output_hc_up.view(), scratch.hc_lo, scratch.hc_gate, T, ws, stream);
    kernels::hc_pre_gated(scratch.xn, scratch.hc_gate, scratch.x, c.n_embd, hc, T, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_norm", scratch.x, {c.n_embd, T, 1, 1}, stream);

    const float* lm_in = scratch.x;
    if (!plan.all_logits) {
        if (meta.n_seqs == 1) {
            lm_in = scratch.x + (T - 1) * c.n_embd;
        } else {
            for (int64_t s_idx = 0; s_idx < meta.n_seqs; ++s_idx) {
                const SeqSlice& sl = plan.seqs[size_t(s_idx)];
                const int64_t last_t = sl.first_token + sl.n_tokens - 1;
                gpu::copy_async(scratch.lm_in + s_idx * c.n_embd, scratch.x + last_t * c.n_embd,
                                size_t(c.n_embd) * sizeof(float), stream);
            }
            lm_in = scratch.lm_in;
        }
    }
    kernels::matmul(gw.output.view(), lm_in, scratch.logits, meta.n_out, ws, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_output", scratch.logits, {c.n_vocab, meta.n_out, 1, 1}, stream);
    return scratch.logits;
}

Result<Qwen4> Qwen4::load(const GgufModel& model, int device) {
    const Stopwatch timer;
    auto impl = std::make_unique<Impl>();
    impl->device = device;
    AM_TRY(impl->config, Qwen4Config::from_gguf(model));
    const Qwen4Config& c = impl->config;
    AM_TRY(std::vector<DenseWeight*> dense, bind_qwen4_weights(model, c, impl->weights));

    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights& lw = impl->weights.layers[size_t(il)];
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn && lw.gdn.conv1d.tensor->type != QuantType::F32)
            return make_error("'{}' has type {}, expected F32 for GDN conv1d", lw.gdn.conv1d.tensor->name,
                              quant_info(lw.gdn.conv1d.tensor->type)->name);
        if (c.layers[size_t(il)].ple && lw.ple.conv1d.tensor->type != QuantType::F16)
            return make_error("'{}' has type {}, expected F16 for PLE conv1d", lw.ple.conv1d.tensor->name,
                              quant_info(lw.ple.conv1d.tensor->type)->name);
    }

    std::vector<uint64_t> offsets;
    uint64_t total = 0;
    uint64_t tensor_bytes = 0;
    for (const DenseWeight* w : dense) {
        total = (total + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
        offsets.push_back(total);
        total += w->tensor->bytes;
        tensor_bytes += w->tensor->bytes;
    }
    // The arena keeps binding order and the router is a whole number of alignment units, so each layer's shared scale
    // directly follows its router; checked before anything is allocated.
    const auto offset_of = [&](const DenseWeight& w) {
        return offsets[size_t(std::ranges::find(dense, &w) - dense.begin())];
    };
    for (const LayerWeights& l : impl->weights.layers) {
        const FfnWeights& f = l.ffn;
        if (offset_of(f.shared_scale) != offset_of(f.router) + f.router.tensor->bytes)
            return make_error("'{}' does not directly follow '{}' in VRAM, so they can't be one matmul",
                              f.shared_scale.tensor->name, f.router.tensor->name);
    }

    auto arena = gpu::DeviceBuffer::create(device, total);
    if (!arena)
        return make_error("dense weights need {:.2f} GiB of VRAM on device {}: {}", gib(total), device,
                          arena.error().message);
    impl->arena.emplace(std::move(arena).value());

    // Straight from the mmap: the driver stages pageable memory itself.
    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    auto* base = static_cast<std::byte*>(impl->arena->data());
    for (size_t i = 0; i < dense.size(); ++i) {
        gpu::copy_async(base + offsets[i], dense[i]->tensor->data, dense[i]->tensor->bytes, stream);
        dense[i]->data = base + offsets[i];
    }
    stream.sync();
    const double upload_ms = upload.elapsed_ms();

    const auto n_qsa = std::ranges::count(c.layers, MixerKind::Qsa, &LayerConfig::mixer);
    const auto n_ple = std::ranges::count(c.layers, true, &LayerConfig::ple);
    log_info("model: qwen4exp, {} layers ({} GDN, {} QSA, {} PLE){}, {} x {} residual streams, low rank {}, vocab {}",
             c.n_layer, c.n_layer - n_qsa, n_qsa, n_ple, c.has_mtp ? " + MTP (not loaded)" : "", c.hc_count, c.n_embd,
             c.hc_rank, c.n_vocab);
    log_info("model: {} routed experts (top {}, width {}), shared expert width {}, QSA {}/{} heads x {}, GDN {}/{} "
             "heads x {}",
             c.n_expert, c.n_expert_used, c.expert_ffn, c.shared_ffn, c.n_head, c.n_head_kv, c.head_dim, c.ssm_n_v_head,
             c.ssm_n_k_head, c.ssm_state);
    log_info("model: {} dense tensors, {} B ({:.2f} GiB) in VRAM on device {}, uploaded in {:.0f} ms ({:.1f} GB/s); "
             "load {:.0f} ms",
             dense.size(), tensor_bytes, gib(tensor_bytes), device, upload_ms, double(tensor_bytes) / (upload_ms * 1e6),
             timer.elapsed_ms());
    return Qwen4(std::move(impl));
}

Qwen4::Qwen4(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen4::Qwen4(Qwen4&&) noexcept = default;
Qwen4& Qwen4::operator=(Qwen4&&) noexcept = default;
Qwen4::~Qwen4() = default;

const Qwen4Config& Qwen4::config() const {
    return impl_->config;
}

const Qwen4Weights& Qwen4::weights() const {
    return impl_->weights;
}

std::span<const MoeLayerDesc> Qwen4::moe_layers() const {
    return impl_->weights.moe;
}

size_t Qwen4::dense_bytes() const {
    return impl_->arena->bytes();
}

Result<const float*> Qwen4::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                    const char* dump_dir) {
    gpu::set_device(impl_->device);
    StepMeta meta{};
    AM_CHECK(impl_->validate_and_prepare(plan, &rt, /*need_rt=*/true, /*need_logits=*/true, meta, stream));

    std::optional<ActivationDumper> dumper;
    if (dump_dir != nullptr) {
        AM_TRY(ActivationDumper d, ActivationDumper::open(dump_dir, meta.T, plan.tokens));
        dumper.emplace(std::move(d));
    }
    ActivationDumper* dump_ptr = dumper ? &*dumper : nullptr;

    const Qwen4Config& c = impl_->config;
    const Qwen4Weights& w = impl_->weights;
    StepScratch& s = impl_->scratch;

    // 1. Token embeddings -> HC init
    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, meta.d_tokens,
                      meta.T, s.x, stream);
    if (dump_ptr != nullptr)
        dump_ptr->write_f32("model.input_embed", s.x, {c.n_embd, meta.T, 1, 1}, stream);

    kernels::hc_init(s.x, s.residual, c.n_embd, c.hc_count, meta.T, stream);
    if (dump_ptr != nullptr)
        dump_ptr->write_f32("hc_init", s.residual, {c.n_embd, c.hc_count, meta.T, 1}, stream);

    // 2. Trunk layers 0 .. n_layer - 1
    bool have_pre_norm = false;
    int gdn_idx = 0;
    int qsa_idx = 0;
    int ple_idx = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerConfig& lc = c.layers[size_t(il)];
        if (lc.ple) {
            AM_CHECK(impl_->run_ple(il, ple_idx, plan, rt, meta, s.residual, stream, dump_ptr));
            ++ple_idx;
            have_pre_norm = false;
        }

        const float* next_gamma = nullptr;
        if (il + 1 < c.n_layer) {
            if (!c.layers[size_t(il + 1)].ple)
                next_gamma = w.layers[size_t(il + 1)].hc_attn.norm.f32();
        } else {
            next_gamma = w.global.output_hc_norm.f32();
        }

        impl_->run_layer(il, gdn_idx, qsa_idx, rt, meta, s.residual, have_pre_norm, next_gamma, stream, dump_ptr,
                         nullptr, nullptr);
        have_pre_norm = next_gamma != nullptr;
        if (lc.mixer == MixerKind::Gdn)
            ++gdn_idx;
        else
            ++qsa_idx;
    }

    // 3. Final HC mix + LM head
    const float* logits = impl_->run_head(plan, meta, s.residual, have_pre_norm, stream, dump_ptr);

    if (dump_ptr != nullptr) {
        gpu::sync_stream(stream);
        s.host_staging_pending = false;
    } else {
        s.host_staging_done->record(stream);
        s.host_staging_pending = true;
    }
    return logits;
}

Status Qwen4::forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                     cudaStream_t stream, int32_t* router_ids_out, float* router_weights_out) {
    const Qwen4Config& c = impl_->config;
    if (layer < 0 || layer >= c.n_layer)
        return make_error("Qwen4::forward_layer_for_test: layer {} out of range [0, {})", layer, c.n_layer);
    if (residual_dev == nullptr)
        return make_error("Qwen4::forward_layer_for_test: residual_dev is null");

    gpu::set_device(impl_->device);
    StepMeta meta{};
    AM_CHECK(impl_->validate_and_prepare(plan, &rt, /*need_rt=*/true, /*need_logits=*/false, meta, stream));

    int gdn_idx = 0;
    int qsa_idx = 0;
    int ple_idx = 0;
    for (int i = 0; i < layer; ++i) {
        if (c.layers[size_t(i)].mixer == MixerKind::Gdn)
            ++gdn_idx;
        else
            ++qsa_idx;
        if (c.layers[size_t(i)].ple)
            ++ple_idx;
    }

    if (c.layers[size_t(layer)].ple)
        AM_CHECK(impl_->run_ple(layer, ple_idx, plan, rt, meta, residual_dev, stream, nullptr));

    impl_->run_layer(layer, gdn_idx, qsa_idx, rt, meta, residual_dev, /*have_pre_norm=*/false,
                     /*next_norm_gamma=*/nullptr, stream, nullptr, router_ids_out, router_weights_out);
    impl_->scratch.host_staging_done->record(stream);
    impl_->scratch.host_staging_pending = true;
    return {};
}

Result<const float*> Qwen4::forward_head_for_test(const StepPlan& plan, const float* residual_dev,
                                                  cudaStream_t stream) {
    if (residual_dev == nullptr)
        return make_error("Qwen4::forward_head_for_test: residual_dev is null");
    gpu::set_device(impl_->device);
    StepMeta meta{};
    AM_CHECK(impl_->validate_and_prepare(plan, nullptr, /*need_rt=*/false, /*need_logits=*/true, meta, stream));
    const float* logits = impl_->run_head(plan, meta, residual_dev, /*have_pre_norm=*/false, stream, nullptr);
    impl_->scratch.host_staging_done->record(stream);
    impl_->scratch.host_staging_pending = true;
    return logits;
}

} // namespace am
