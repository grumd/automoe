#include "model/qwen4.h"

#include "base/log.h"
#include "base/time.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/dflash.h"
#include "kernels/gdn.h"
#include "kernels/hc.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/ple.h"
#include "kernels/qsa.h"
#include "kernels/rope.h"
#include "kernels/router.h"
#include "model/vision/vision.h"
#include "model/ple_hash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace am {

namespace {

constexpr uint64_t kTensorAlign = 256; // every dense tensor starts 256-byte aligned in the arena
constexpr size_t kScratchAlign = 256;
// Prefill steps from this many tokens run gdn_prefill_recurrent (the token-serial recurrence); shorter ones keep
// gdn_recurrent, so decode and verify shapes never change. It is the smallest chunk gdn_chunked ever served.
constexpr int64_t kGdnPrefillTokens = 64;
// Decode and verify steps (W <= 8) gather through the KV RAM tier's VRAM block cache; a longer prefill chunk reads
// host K/V directly, since it would evict every cached block per chunk and gain nothing from the cache.
constexpr int64_t kKvTierCachedStepMaxTokens = 16;

double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

size_t align_up(size_t n, size_t align) {
    return ((n + align - 1) / align) * align;
}

// Carves 256-byte aligned pieces out of one allocation. With no base it only measures; a size that overflows
// size_t marks the carver failed instead of wrapping.
class Carver {
public:
    explicit Carver(std::byte* base) : base_(base) {}

    template <class T>
    T* take(size_t count) {
        size_t bytes = 0;
        if (__builtin_mul_overflow(count, sizeof(T), &bytes))
            failed_ = true;
        return static_cast<T*>(take_bytes(bytes));
    }

    void* take_bytes(size_t bytes) {
        void* ptr = base_ ? static_cast<void*>(base_ + used_) : nullptr;
        size_t end = 0;
        if (failed_ || __builtin_add_overflow(used_, bytes, &end) || end > SIZE_MAX - kScratchAlign) {
            failed_ = true;
            return nullptr;
        }
        used_ = align_up(std::max(end, used_ + 1), kScratchAlign);
        return ptr;
    }

    size_t used() const { return used_; }
    bool failed() const { return failed_; }

private:
    std::byte* base_;
    size_t used_ = 0;
    bool failed_ = false;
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

    // Rows of `ne[0]` floats separated by `row_stride` floats: the interleaved tap scratch dumps as a contiguous
    // [n_embd, rows] tensor, the fixture's layout.
    Status write_f32_strided(std::string_view name, const float* dev_ptr, int64_t row_stride,
                             std::array<int64_t, 4> ne, cudaStream_t stream) {
        const int64_t rows = ne[1] * ne[2] * ne[3];
        const size_t row_bytes = size_t(ne[0]) * sizeof(float);
        const size_t nbytes = row_bytes * size_t(rows);
        host_buf_.resize(nbytes);
        if (nbytes > 0) {
            // A failed copy leaves no index entry or binary rows behind: the step fails instead.
            AM_CHECK(gpu::copy_2d_async(host_buf_.data(), row_bytes, dev_ptr, size_t(row_stride) * sizeof(float),
                                        row_bytes, size_t(rows), stream));
            gpu::sync_stream(stream);
        }
        write_host(name, "f32", ne, nbytes);
        return {};
    }

private:
    void write_host(std::string_view name, const char* type_str, std::array<int64_t, 4> ne, size_t nbytes) {
        if (nbytes > 0)
            bin_.write(reinterpret_cast<const char*>(host_buf_.data()), std::streamsize(nbytes));
        idx_ << name << ' ' << type_str << ' ' << ne[0] << ' ' << ne[1] << ' ' << ne[2] << ' ' << ne[3] << ' '
             << offset_ << " all\n";
        offset_ += nbytes;
    }

    void write_impl(std::string_view name, const char* type_str, const void* dev_ptr, std::array<int64_t, 4> ne,
                    cudaStream_t stream) {
        const size_t nbytes = size_t(ne[0] * ne[1] * ne[2] * ne[3]) * 4;
        host_buf_.resize(nbytes);
        if (nbytes > 0) {
            gpu::copy_async(host_buf_.data(), dev_ptr, nbytes, stream);
            gpu::sync_stream(stream);
        }
        write_host(name, type_str, ne, nbytes);
    }

    std::ofstream bin_;
    std::ofstream idx_;
    uint64_t offset_ = 0;
    std::vector<std::byte> host_buf_;
};

// Pointers into the step buffers, carved by layout_step_buffers().
struct StepBuffers {
    float* residual = nullptr;
    float* xn = nullptr;
    float* x = nullptr;
    // The producers' shared q8_1 copies (kernels::Q8_1Out), one per live range: xn until its HC down matmul, x
    // until the layer's last consumer, tmp right after its producer. `rows` is min(T, q8_1_shared_max_tokens()),
    // so prefill shapes keep small buffers and the fusion off.
    struct Q8_1Copy {
        void* data = nullptr;
        size_t bytes = 0;
        int64_t n_in = 0;
    };
    Q8_1Copy q8_1_xn;
    Q8_1Copy q8_1_x;
    Q8_1Copy q8_1_tmp;
    int64_t q8_1_rows = 0;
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
    float* mtp_eh = nullptr;

    void* ws = nullptr;
    size_t ws_bytes = 0;

    // Logits and the last-token gather (sized by max_logit_rows, independent of T for long prefills)
    float* lm_in = nullptr;
    float* logits = nullptr;       // full [max_logit_rows, n_vocab] (rank 0 or tp_size == 1)
    float* local_logits = nullptr; // sharded [max_logit_rows, local_vocab] (tp_size > 1 only)

    // Step metadata (tokens, positions, seq ids, slot ids, page table): the device copy of meta_host
    std::byte* meta_dev = nullptr;
    size_t meta_bytes = 0;
    // PLE: sequential row indices [0, max_tokens * ple_n_heads) for get_rows over the staged rows
    int32_t* ple_iota = nullptr;

    // Pinned host memory: metadata staging, then the PLE rows read from disk
    std::byte* meta_host = nullptr;
    void* ple_raw = nullptr;
};

// Step buffers, allocated once by Qwen4::reserve() or Qwen4::reserve_elastic(); forward() never allocates.
struct StepScratch {
    StepLimits limits;             // fixed decode (or standalone) limits; max_tokens == 0 until reserve()
    StepLimits prefill_max_limits; // elastic prefill VA limits; max_tokens == 0 when not elastic
    int prefill_mapped_tokens = 0; // currently mapped elastic prefill token capacity (0 when unmapped)
    size_t prefill_chunk_bytes = 0;
    int64_t max_pages = 0; // page table entries per sequence
    uint64_t ple_row_bytes = 0;
    std::optional<gpu::DeviceBuffer> device;
    std::optional<gpu::VirtualBuffer> prefill_device;
    std::optional<gpu::PinnedBuffer> host;
    StepBuffers b;
    StepBuffers prefill_b;
    // The two-chunk prefill pipeline: two half-size buffer sets in prefill_device, one per chunk, plus their metadata
    // staging (the PLE rows stay one full-chunk buffer, offset per half).
    std::array<StepBuffers, 2> prefill_split;
    int prefill_split_tokens = 0; // tokens per half (0 when the pipeline is not mapped)
    std::optional<gpu::PinnedBuffer> pipeline_meta_host;
    std::vector<gpu::Event> layer_events; // per-rank: A's layer l done, B's layer l waits
    std::optional<gpu::Event> pipeline_done; // B's stream, joined into the step stream
    std::vector<int64_t> ple_row_ids;
    // Image rows to copy into the step's token embeddings after get_rows: prompt row dst_row <- image row src_row.
    struct ImageCopy {
        int64_t dst_row = 0;
        int64_t src_row = 0;
        int64_t n_rows = 0;
        const float* embeddings = nullptr; // this rank's [n_tokens, n_embd] block
    };
    std::vector<ImageCopy> image_copies;
    uint64_t pipelined_steps = 0; // steps served by enqueue_pipelined (tests assert the schedule engaged)

    // Fence protecting pinned host buffers (meta_host, ple_raw) across back-to-back async calls
    std::optional<gpu::Event> host_staging_done;
    bool host_staging_pending = false;
};

// A step's launch configuration (from its StepShape) and its metadata on the device.
struct StepMeta {
    int64_t T = 0;
    int64_t n_seqs = 0;
    int64_t n_seq_tokens = 0;
    int64_t max_context = 0; // the shape's bound, not the staged step's context
    int64_t page_table_stride = 1;
    int64_t n_out = 0;
    bool all_logits = false;

    const int32_t* d_tokens = nullptr;
    const int32_t* d_cells = nullptr;   // KV cells: pages, indexer pool membership and selection
    const int32_t* d_pos[4] = {};       // IMROPE sections (t, y, x, z), each [T]
    const int32_t* d_pool_pos[4] = {};  // block-first 4-tuple per token for the pooled indexer key, each [T]
    bool mrope = false;                 // the staged positions may differ by section
    const int32_t* d_seq_ids = nullptr;
    const int32_t* d_slot_ids = nullptr;
    const int32_t* d_page_table = nullptr;
    int snapshot_slot = -1;
    int64_t snapshot_tokens = -1;
};

// Matmul workspaces cover every call with up to n_tokens tokens (kernels.h).
size_t compute_max_matmul_ws(const Qwen4Config& c, const Qwen4Weights& w, int64_t T) {
    size_t ws = 0;
    auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor == nullptr)
            return;
        const QuantType t = dw.tensor->type;
        if (t == QuantType::F32 || t == QuantType::BF16 || t == QuantType::F16)
            return;
        ws = std::max(ws, kernels::matmul_workspace_bytes(t, dw.view().n_in, n_tok));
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
    if (w.has_mtp) {
        consider(w.mtp.eh_proj, T * c.hc_count);
        consider(w.mtp.hc_head_down, T);
        consider(w.mtp.hc_head_up, T);
        const LayerWeights& lw = w.mtp.layer;
        consider(lw.hc_attn.down_inject, T);
        consider(lw.hc_attn.up, T);
        consider(lw.hc_ffn.down_inject, T);
        consider(lw.hc_ffn.up, T);
        consider(lw.qsa.q, T);
        consider(lw.qsa.k, T);
        consider(lw.qsa.v, T);
        consider(lw.qsa.out, T);
        consider(lw.qsa.index_q, T);
        consider(lw.qsa.index_k, T);
        consider(lw.ffn.shared_gate, T);
        consider(lw.ffn.shared_up, T);
        consider(lw.ffn.shared_down, T);
    }
    return ws;
}

// The shared workspace for every step within `L`. The QSA attend split count falls as T grows and the indexer's
// scoring rows are capped, so neither is largest at the largest step: both are maximized over their ranges.
size_t compute_step_ws(const Qwen4Config& c, const Qwen4Weights& w, const StepLimits& L) {
    const bool has_qsa = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Qsa; });
    const int64_t n_sel_max = int64_t(c.index_top_k) + c.index_compress_ratio - 1;
    size_t ws = compute_max_matmul_ws(c, w, L.max_tokens);
    for (int64_t t = 1; t <= L.max_tokens; ++t) {
        if (has_qsa)
            ws = std::max(ws, kernels::qsa_attend_workspace_bytes(t, c.n_head, c.n_head_kv, c.head_dim, n_sel_max));
    }
    if (has_qsa) {
        ws = std::max(ws, kernels::qsa_indexer_workspace_bytes(L.max_tokens, L.max_context, c.index_compress_ratio,
                                                               c.index_top_k));
    }
    return align_up(std::max(ws, kScratchAlign), kScratchAlign);
}

// Metadata for a step of T tokens and n_seqs sequences with page_stride pages each; SIZE_MAX when it overflows.
// The layout is fixed (cells and the four position sections always exist) so a captured shape's pointers stay valid.
size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, int32_t** tok, int32_t** cells,
                   int32_t** pos, int32_t** pool_pos, int32_t** seq, int32_t** slot, int32_t** pt) {
    Carver cv(base);
    size_t pt_count = 0;
    const bool overflow = __builtin_mul_overflow(size_t(n_seqs), size_t(page_stride), &pt_count);
    *tok = cv.take<int32_t>(size_t(T));
    *cells = cv.take<int32_t>(size_t(T));
    *pos = cv.take<int32_t>(size_t(4 * T));
    *pool_pos = cv.take<int32_t>(size_t(4 * T));
    *seq = cv.take<int32_t>(size_t(T));
    *slot = cv.take<int32_t>(size_t(n_seqs));
    *pt = cv.take<int32_t>(pt_count);
    return overflow || cv.failed() ? SIZE_MAX : cv.used();
}

// Carves the device buffers (dev) and pinned host buffers (host) for `L` into `b`; with null bases it only measures.
// `ple_iota_tokens`: -1 uses L.max_tokens, 0 omits ple_iota (for elastic prefill buffers sharing fixed ple_iota),
// >0 sizes ple_iota for that many tokens. Returns {device bytes, host bytes}, or an error when a size overflows.
Result<std::pair<size_t, size_t>> layout_step_buffers(const Qwen4Config& c, const StepLimits& L, int64_t max_pages,
                                                      uint64_t ple_row_bytes, size_t ws_bytes, std::byte* dev,
                                                      std::byte* host, StepBuffers& b, int64_t ple_iota_tokens = -1,
                                                      int tp_rank = 0, int tp_size = 1, int64_t local_vocab = 0,
                                                      bool reuse_fixed_logits = false, bool has_mtp = false,
                                                      bool omit_residual = false) {
    const size_t T = size_t(L.max_tokens);
    const size_t hc_dim = size_t(c.hc_count) * size_t(c.n_embd);
    const size_t key_dim = size_t(c.ssm_n_k_head) * size_t(c.ssm_state);
    const size_t value_dim = size_t(c.ssm_inner);
    const size_t conv_dim = 2 * key_dim + value_dim;
    const size_t qkvz_dim = conv_dim + value_dim;
    const size_t q_dim = size_t(c.n_head) * size_t(c.head_dim);
    const size_t kv_dim = size_t(c.n_head_kv) * size_t(c.head_dim);
    const size_t idx_q_dim = size_t(c.index_n_head) * size_t(c.index_head_dim);
    const size_t n_sel_max = size_t(c.index_top_k) + size_t(c.index_compress_ratio) - 1;
    const bool has_ple = std::ranges::any_of(c.layers, &LayerConfig::ple);
    const bool has_gdn = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Gdn; });
    const bool has_qsa = std::ranges::any_of(c.layers, [](const LayerConfig& l) { return l.mixer == MixerKind::Qsa; });
    const size_t iota_tok = ple_iota_tokens < 0 ? T : size_t(ple_iota_tokens);
    const size_t ple_ids = T * size_t(c.ple_n_heads());
    const size_t ple_iota_ids = iota_tok * size_t(c.ple_n_heads());

    Carver cv(dev);
    if (!omit_residual) // the two-chunk pipeline carves one chunk-wide residual outside the half layouts
        b.residual = cv.take<float>(T * hc_dim);
    b.xn = cv.take<float>(T * hc_dim);
    b.x = cv.take<float>(T * size_t(c.n_embd));
    b.blk_out = cv.take<float>(T * size_t(c.n_embd));
    b.hc_down_inj = cv.take<float>(T * size_t(c.hc_rank + c.hc_count));
    b.hc_lo = cv.take<float>(T * size_t(c.hc_rank));
    b.hc_gate = cv.take<float>(T * hc_dim);
    b.router_all = cv.take<float>(T * size_t(c.n_expert + 1));
    b.topk_ids = cv.take<int32_t>(T * size_t(c.n_expert_used));
    b.topk_weights = cv.take<float>(T * size_t(c.n_expert_used));
    b.sh_gate = cv.take<float>(T * size_t(c.shared_ffn));
    b.sh_up = cv.take<float>(T * size_t(c.shared_ffn));
    b.sh_act = cv.take<float>(T * size_t(c.shared_ffn));
    b.sh_out = cv.take<float>(T * size_t(c.n_embd));

    std::byte* mixer_base = dev ? dev + cv.used() : nullptr;
    size_t max_mixer = 0;
    bool failed = false;
    if (has_ple) {
        Carver mp(mixer_base);
        b.ple_embd = mp.take<float>(T * size_t(c.ple_n_heads()) * size_t(c.ple_head_dim));
        b.ple_key = mp.take<float>(T * hc_dim);
        b.ple_val = mp.take<float>(T * size_t(c.n_embd));
        b.ple_qry = mp.take<float>(T * hc_dim);
        b.ple_gated = mp.take<float>(T * hc_dim);
        b.ple_conv_in = mp.take<float>(T * hc_dim);
        max_mixer = std::max(max_mixer, mp.used());
        failed = failed || mp.failed();
    }
    if (has_gdn) {
        Carver mg(mixer_base);
        b.gdn_qkvz = mg.take<float>(T * qkvz_dim);
        b.gdn_ba = mg.take<float>(T * 2 * size_t(c.ssm_n_v_head));
        b.gdn_beta = mg.take<float>(T * size_t(c.ssm_n_v_head));
        b.gdn_g = mg.take<float>(T * size_t(c.ssm_n_v_head));
        b.gdn_conv = mg.take<float>(T * conv_dim);
        b.gdn_q = mg.take<float>(T * key_dim);
        b.gdn_k = mg.take<float>(T * key_dim);
        b.gdn_out = mg.take<float>(T * value_dim);
        b.gdn_normed = mg.take<float>(T * value_dim);
        max_mixer = std::max(max_mixer, mg.used());
        failed = failed || mg.failed();
    }
    if (has_qsa) {
        Carver mq(mixer_base);
        b.qsa_qg = mq.take<float>(T * 2 * q_dim);
        b.qsa_q = mq.take<float>(T * q_dim);
        b.qsa_k = mq.take<float>(T * kv_dim);
        b.qsa_v = mq.take<float>(T * kv_dim);
        b.qsa_idx_q = mq.take<float>(T * idx_q_dim);
        b.qsa_idx_k_raw = mq.take<float>(T * size_t(c.index_head_dim));
        b.qsa_sel_pos = mq.take<int32_t>(T * n_sel_max);
        b.qsa_sel_cnt = mq.take<int32_t>(T);
        b.qsa_attn_out = mq.take<float>(T * q_dim);
        max_mixer = std::max(max_mixer, mq.used());
        failed = failed || mq.failed();
    }
    if (has_mtp) {
        Carver mm(mixer_base);
        b.mtp_eh = mm.take<float>(T * hc_dim * 2);
        max_mixer = std::max(max_mixer, mm.used());
        failed = failed || mm.failed();
    }
    cv.take_bytes(max_mixer);
    b.ws = cv.take_bytes(ws_bytes);
    b.ws_bytes = ws_bytes;
    b.lm_in = cv.take<float>(size_t(L.max_logit_rows) * size_t(c.n_embd));
    b.logits = (!reuse_fixed_logits && (tp_size == 1 || tp_rank == 0))
                   ? cv.take<float>(size_t(L.max_logit_rows) * size_t(c.n_vocab))
                   : nullptr;
    b.local_logits = (tp_size > 1) ? cv.take<float>(size_t(L.max_logit_rows) * size_t(local_vocab)) : nullptr;
    int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool_pos = nullptr, *seq = nullptr, *slot = nullptr,
            *pt = nullptr;
    b.meta_bytes =
        layout_meta(nullptr, L.max_tokens, L.max_seqs, max_pages, &tok, &cells, &pos, &pool_pos, &seq, &slot, &pt);
    failed = failed || b.meta_bytes == SIZE_MAX;
    b.meta_dev = static_cast<std::byte*>(cv.take_bytes(b.meta_bytes));
    b.ple_iota = (has_ple && ple_iota_ids > 0) ? cv.take<int32_t>(ple_iota_ids) : nullptr;
    // Last, so the other buffers keep the addresses they had before they existed. xn and tmp only hold a producer's
    // fused copy (decode/verify widths). x keeps the shared copy for every width: at prefill the fused producer is
    // off, but the first consumer still quantizes it into this buffer and the rest reuse it, as before.
    b.q8_1_rows = std::min<int64_t>(int64_t(T), kernels::q8_1_shared_max_tokens());
    const int64_t q8_1_tmp_n_in = std::max({int64_t(c.ssm_inner), int64_t(c.n_embd), int64_t(c.shared_ffn),
                                            int64_t(c.hc_rank), int64_t(c.n_head) * c.head_dim});
    const auto layout_q8_1 = [&](StepBuffers::Q8_1Copy& dst, int64_t n_in, int64_t rows) {
        dst.n_in = n_in;
        dst.bytes = kernels::q8_1_bytes(n_in, rows);
        dst.data = cv.take_bytes(dst.bytes);
    };
    layout_q8_1(b.q8_1_xn, hc_dim, b.q8_1_rows);
    layout_q8_1(b.q8_1_x, c.n_embd, int64_t(T));
    layout_q8_1(b.q8_1_tmp, q8_1_tmp_n_in, b.q8_1_rows);

    Carver ch(host);
    b.meta_host = static_cast<std::byte*>(ch.take_bytes(b.meta_bytes));
    size_t raw_bytes = 0;
    failed = failed || (has_ple && __builtin_mul_overflow(ple_ids, size_t(ple_row_bytes), &raw_bytes));
    b.ple_raw = has_ple ? ch.take_bytes(raw_bytes) : nullptr;

    if (failed || cv.failed() || ch.failed())
        return make_error("Qwen4::reserve: step buffers for {} tokens, {} sequences and context {} overflow size_t",
                          L.max_tokens, L.max_seqs, L.max_context);
    return std::pair{cv.used(), ch.used()};
}

Status check_limits(const StepLimits& L) {
    if (L.max_tokens <= 0 || L.max_seqs <= 0 || L.max_context <= 0 || L.max_logit_rows <= 0 || L.page_tokens <= 0)
        return make_error("Qwen4::reserve: every step limit must be positive (tokens {}, seqs {}, context {}, logit "
                          "rows {}, page tokens {})",
                          L.max_tokens, L.max_seqs, L.max_context, L.max_logit_rows, L.page_tokens);
    if (L.max_seqs > L.max_tokens || L.max_logit_rows > L.max_tokens)
        return make_error("Qwen4::reserve: {} sequences or {} logit rows can't exceed {} tokens per step", L.max_seqs,
                          L.max_logit_rows, L.max_tokens);
    if (L.max_context > std::numeric_limits<int32_t>::max())
        return make_error("Qwen4::reserve: context {} doesn't fit the int32 positions", L.max_context);
    return {};
}

int64_t max_pages_of(const StepLimits& L) {
    return (L.max_context + L.page_tokens - 1) / L.page_tokens;
}

uint64_t ple_row_bytes_of(const Qwen4Weights& w) {
    const TensorInfo* t = w.global.ple_table;
    return t != nullptr ? row_bytes(*quant_info(t->type), t->ne[0]) : 0;
}

} // namespace

struct Qwen4::Impl {
    int device = 0;
    int tp_rank = 0;
    int tp_size = 1;
    int64_t local_vocab = 0;
    int64_t vocab_offset = 0;
    Qwen4Config config;
    Qwen4Weights weights;
    std::optional<gpu::DeviceBuffer> arena;
    std::optional<vision::Model> vision;
    StepScratch scratch;
    const float* last_residual_dev = nullptr;
    // DFlash2 target taps: one scratch on rank 0, [window][layers][n_embd], plus the layer -> tap index map.
    std::vector<int32_t> tap_layers;
    std::vector<int> tap_of_layer;
    int tap_window = 0;
    std::optional<gpu::DeviceBuffer> tap_buf;

    size_t tap_dim() const { return tap_layers.size() * size_t(config.n_embd); }
    size_t tap_bytes() const { return tap_buf ? tap_buf->bytes() : 0; }
    // One tap: the last n_keep of `n_tokens` rows of the tapped layer's attention input (b.x after the HC mix: the PLE
    // add, the per-stream hc norm and the gated mix, the tensor SGLang's Qwen4 path captures for the DFlash2 drafter)
    // into scratch rows [dest_row, dest_row + n_keep) of tap `tap`. The kernel writes the tail of the given rows, so a
    // pipeline half writes its own tail at its share of the window.
    void capture_tap(const float* attn_in, int tap, int64_t n_tokens, int64_t n_keep, int64_t dest_row,
                     cudaStream_t stream);
    // The tap run_layer captures after its HC mix; set by the layer loop right before run_layer, consumed (reset) there.
    struct PendingTap {
        int tap = -1;
        int64_t n_keep = 0;
        int64_t dest_row = 0;
    };
    PendingTap pending_tap;

    Result<const StepBuffers*> select_buffers(const StepShape& shape, bool need_logits) const;
    Result<StepShape> stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits, bool skip_ple = false);
    StepMeta upload_meta(const StepBuffers& b, const StepShape& shape, cudaStream_t stream);
    Result<const float*> enqueue_pipelined(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream);
    void run_ple(const StepBuffers& b, int il, int ple_idx, const ModelRuntime& rt, const StepMeta& meta,
                 float* residual, cudaStream_t stream, ActivationDumper* dumper);
    void run_layer(const StepBuffers& b, int il, const LayerConfig& lc, const LayerWeights& lw, int gdn_idx,
                   int qsa_idx, const ModelRuntime& rt, const StepMeta& meta, float* residual, bool have_pre_norm,
                   const float* next_norm_gamma, cudaStream_t stream, ActivationDumper* dumper, int32_t* router_ids_out,
                   float* router_weights_out);
    const float* run_head(const StepBuffers& b, const StepMeta& meta, const float* residual, bool have_pre_norm,
                          const DenseWeight& hc_norm, const DenseWeight& hc_down, const DenseWeight& hc_up,
                          const ModelRuntime* rt, cudaStream_t stream, ActivationDumper* dumper);
};

Result<const StepBuffers*> Qwen4::Impl::select_buffers(const StepShape& shape, bool need_logits) const {
    const StepLimits& lim = scratch.limits;
    if (lim.max_tokens == 0)
        return make_error("Qwen4::forward: reserve() was not called");
    const int64_t T = int64_t(shape.n_seqs) * shape.n_seq_tokens;
    const int64_t n_out = shape.all_logits ? T : shape.n_seqs;
    if (shape.n_seqs <= 0 || shape.n_seq_tokens <= 0 || shape.max_context <= 0)
        return make_error("Qwen4::forward: a step needs sequences, tokens and context ({}, {}, {})", shape.n_seqs,
                          shape.n_seq_tokens, shape.max_context);
    if (T <= lim.max_tokens && shape.n_seqs <= lim.max_seqs && shape.max_context <= lim.max_context &&
        (!need_logits || n_out <= lim.max_logit_rows))
        return &scratch.b;
    const StepLimits& plim = scratch.prefill_max_limits;
    const auto fits_prefill = [&](int64_t cap) {
        return cap > 0 && T <= cap && shape.n_seqs <= plim.max_seqs && shape.max_context <= plim.max_context &&
               (!need_logits || n_out <= plim.max_logit_rows);
    };
    // While the split buffers are mapped there is no full-size prefill set. A step of at most one half runs eagerly
    // on the first set, and the exact solo 2*half shape is enqueued on both sets by enqueue_pipelined(). Every other
    // shape that fits the mapped limits is rejected here: there is no buffer set to serve it.
    if (scratch.prefill_split_tokens > 0 && fits_prefill(scratch.prefill_mapped_tokens)) {
        if (T <= scratch.prefill_split_tokens)
            return &scratch.prefill_split[0];
        if (T == 2 * scratch.prefill_split_tokens && shape.n_seqs == 1) {
            if (shape.position_table)
                return make_error("Qwen4::forward: a position table cannot use the two-chunk prefill pipeline");
            return static_cast<const StepBuffers*>(nullptr);
        }
        return make_error("Qwen4::forward: the split prefill buffers serve at most {} tokens, or their exact solo {} "
                          "shape with one sequence; this step has {} tokens and {} sequences",
                          scratch.prefill_split_tokens, 2 * scratch.prefill_split_tokens, T, shape.n_seqs);
    }
    if (scratch.prefill_mapped_tokens > 0 && fits_prefill(scratch.prefill_mapped_tokens))
        return &scratch.prefill_b;
    return make_error("Qwen4::forward: the step ({} tokens, {} sequences, context {}, {} logit rows) exceeds the "
                      "reserved limits (decode {}, {}, {}, {}; mapped prefill {})",
                      T, shape.n_seqs, shape.max_context, need_logits ? n_out : 0, lim.max_tokens, lim.max_seqs,
                      lim.max_context, lim.max_logit_rows, scratch.prefill_mapped_tokens);
}

// Validates `plan` (and, with `rt`, its runtime), waits for the previous step's staging fence, then writes the
// metadata and, with `rt`, the PLE rows into the pinned staging.
Result<StepShape> Qwen4::Impl::stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits, bool skip_ple) {
    const Qwen4Config& c = config;
    if (scratch.limits.max_tokens == 0)
        return make_error("Qwen4::forward: reserve() was not called");
    if (plan.tokens.empty())
        return make_error("Qwen4::forward: plan.tokens is empty");
    if (plan.seqs.empty())
        return make_error("Qwen4::forward: plan.seqs is empty");
    scratch.image_copies.clear();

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
    int64_t max_position = 0;
    int64_t page_table_stride = 1;
    bool position_table = false;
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
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        if (start_tok < 0)
            return make_error("Qwen4::forward: seq {} has negative start_tok {}", s_idx, start_tok);
        // Per-slice: a step may mix image-like sequences (a table) with text ones (cell == position). Any table
        // makes the step rotate with IMROPE; text slices then stage equal sections and stay bit-identical.
        if (!sl.positions.empty()) {
            if (sl.positions.size() != size_t(4 * n_seq_tokens) ||
                (!sl.pool_positions.empty() && sl.pool_positions.size() != sl.positions.size()))
                return make_error("Qwen4::forward: seq {} positions need 4 values per token and pool positions "
                                  "either none or the same count",
                                  s_idx);
            position_table = true;
            for (int32_t v : sl.positions)
                max_position = std::max(max_position, int64_t(v) + 1);
        } else {
            if (!sl.pool_positions.empty())
                return make_error("Qwen4::forward: seq {} has pool positions without a position table", s_idx);
            max_position = std::max(max_position, sl.start_pos + sl.n_tokens);
        }
        if (!sl.images.empty()) {
            if (sl.positions.empty())
                return make_error("Qwen4::forward: seq {} has image embeddings without a position table", s_idx);
            const int64_t image_start = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
            const int64_t image_end = image_start + sl.n_tokens;
            for (size_t k = 0; k < sl.images.size(); ++k) {
                const ImageSlice& image = sl.images[k];
                if (image.n_tokens <= 0 || image.first_token < 0 || image.embeddings[size_t(tp_rank)] == nullptr)
                    return make_error("Qwen4::forward: seq {} image {} has {} rows at cell {} on rank {} (null "
                                      "embeddings)",
                                      s_idx, k, image.n_tokens, image.first_token, tp_rank);
                if (k > 0 && sl.images[k - 1].first_token + sl.images[k - 1].n_tokens > image.first_token)
                    return make_error("Qwen4::forward: seq {} images {} and {} overlap", s_idx, k - 1, k);
                const int64_t begin = std::max(image.first_token, image_start);
                const int64_t stop = std::min(image.first_token + image.n_tokens, image_end);
                if (begin < stop)
                    scratch.image_copies.push_back({.dst_row = sl.first_token + (begin - image_start),
                                                    .src_row = begin - image.first_token,
                                                    .n_rows = stop - begin,
                                                    .embeddings = image.embeddings[size_t(tp_rank)]});
            }
        }
        max_context = std::max(max_context, start_tok + sl.n_tokens);
        page_table_stride = std::max(page_table_stride, int64_t(sl.kv_pages.size()));
    }
    if (n_seqs * n_seq_tokens != T)
        return make_error("Qwen4::forward: sum of seq n_tokens ({}) != plan.tokens.size() ({})", n_seqs * n_seq_tokens,
                          T);
    if (max_position > int64_t(std::numeric_limits<int32_t>::max()))
        return make_error("Qwen4::forward: position bound {} does not fit int32", max_position);
    const StepLimits& lim = scratch.limits;
    StepShape shape{.n_seqs = int(n_seqs),
                    .n_seq_tokens = int(n_seq_tokens),
                    .max_context = max_context,
                    .all_logits = plan.all_logits,
                    .position_table = position_table,
                    .max_position = max_position};
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        if (sl.snapshot_slot < 0 && sl.snapshot_tok < 0)
            continue;
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        const int64_t at = sl.snapshot_tok - start_tok;
        if (n_seqs != 1 || at <= 0 || at > n_seq_tokens || sl.snapshot_slot < 0 || sl.snapshot_slot == sl.state_slot ||
            (rt != nullptr && sl.snapshot_slot >= rt->states->n_slots()))
            return make_error(
                "Qwen4::forward: a snapshot at cell {} into slot {} needs one sequence with the cell in "
                "({}, {}), a positive offset into the chunk, and another valid slot",
                sl.snapshot_tok, sl.snapshot_slot, start_tok, start_tok + n_seq_tokens);
        shape.snapshot_slot = sl.snapshot_slot;
        shape.snapshot_tokens = at;
    }
    if (page_table_stride > scratch.max_pages)
        return make_error("Qwen4::forward: step needs {} KV pages, reserved max_pages is {}", page_table_stride,
                          scratch.max_pages);
    AM_TRY(const StepBuffers* sbuf, select_buffers(shape, need_logits));
    // The step's metadata and PLE staging live in the buffer set it will run on: the decode set, the single prefill
    // set, or (for a step that fits one half of the pipeline) that half. A 2*half pipeline step selects no single set;
    // its two halves' staging is written below.
    std::byte* meta_host = sbuf != nullptr ? sbuf->meta_host : scratch.b.meta_host;
    void* ple_raw = sbuf != nullptr ? sbuf->ple_raw : scratch.b.ple_raw;

    const bool has_ple = !skip_ple && std::ranges::any_of(c.layers, &LayerConfig::ple);
    if (rt != nullptr) {
        if (rt->moe == nullptr || rt->kv == nullptr || rt->states == nullptr)
            return make_error("Qwen4::forward: ModelRuntime requires non-null moe, kv, and states");
        if (T > rt->moe->max_tokens())
            return make_error("Qwen4::forward: n_tokens ({}) exceeds MoeExecutor::max_tokens ({})", T,
                              rt->moe->max_tokens());

        const KvGeometry& kvg = rt->kv->geometry();
        if (kvg.page_tokens != lim.page_tokens)
            return make_error("Qwen4::forward: KvPool pages hold {} tokens, but reserve() was given {}",
                              kvg.page_tokens, lim.page_tokens);
        const KvGeometry want_kv = c.kv_geometry(kvg.page_tokens, weights.has_mtp);
        if (kvg.n_attn_layers != want_kv.n_attn_layers || kvg.n_kv_heads != want_kv.n_kv_heads ||
            kvg.head_dim != want_kv.head_dim || kvg.idx_dim != want_kv.idx_dim ||
            kvg.compress_ratio != want_kv.compress_ratio)
            return make_error("Qwen4::forward: KvPool geometry does not match Qwen4Config");

        if (rt->states->layout() != c.state_layout())
            return make_error("Qwen4::forward: StateSlots layout does not match Qwen4Config");

        if (has_ple && rt->ple_rows == nullptr && rt->ple_prefetched_raw == nullptr)
            return make_error("Qwen4::forward: model has PLE layers but rt.ple_rows is null");
        if (has_ple && rt->ple_rows != nullptr && rt->ple_rows->row_bytes() != scratch.ple_row_bytes)
            return make_error("Qwen4::forward: rt.ple_rows reads {} B rows, the PLE table has {} B rows",
                              rt->ple_rows->row_bytes(), scratch.ple_row_bytes);

        for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
            const SeqSlice& sl = plan.seqs[size_t(s_idx)];
            if (sl.state_slot < 0 || sl.state_slot >= rt->states->n_slots())
                return make_error("Qwen4::forward: seq {} state_slot {} out of range [0, {})", s_idx, sl.state_slot,
                                  rt->states->n_slots());
            const int64_t end_tok = (sl.start_tok < 0 ? sl.start_pos : sl.start_tok) + sl.n_tokens;
            const int64_t need_pages = (end_tok + kvg.page_tokens - 1) / kvg.page_tokens;
            if (int64_t(sl.kv_pages.size()) < need_pages)
                return make_error("Qwen4::forward: seq {} has {} KV pages, need {} for end cell {}", s_idx,
                                  sl.kv_pages.size(), need_pages, end_tok);
            for (int64_t p = 0; p < need_pages; ++p) {
                if (sl.kv_pages[size_t(p)] < 0 || sl.kv_pages[size_t(p)] >= rt->kv->n_pages())
                    return make_error("Qwen4::forward: seq {} kv_pages[{}] = {} out of range [0, {})", s_idx, p,
                                      sl.kv_pages[size_t(p)], rt->kv->n_pages());
            }
        }
    }

    // Wait for the previous step's async use of the pinned staging buffers before overwriting them.
    if (scratch.host_staging_pending) {
        scratch.host_staging_done->sync();
        scratch.host_staging_pending = false;
    }

    // The metadata (tokens, cells, positions, seq ids, slot ids, page table) in the layout of its shape, with the
    // reserved page table width so that layout depends on the shape only. Text writes cell == position everywhere.
    int32_t *h_tok = nullptr, *h_cells = nullptr, *h_pos = nullptr, *h_pool = nullptr, *h_seq = nullptr,
            *h_slot = nullptr, *h_pt = nullptr;
    const int64_t pt_stride = scratch.max_pages;
    layout_meta(meta_host, T, n_seqs, pt_stride, &h_tok, &h_cells, &h_pos, &h_pool, &h_seq, &h_slot, &h_pt);
    std::memcpy(h_tok, plan.tokens.data(), size_t(T) * sizeof(int32_t));
    std::fill_n(h_pt, size_t(n_seqs * pt_stride), int32_t(0));
    for (int64_t s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const SeqSlice& sl = plan.seqs[size_t(s_idx)];
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        h_slot[s_idx] = sl.state_slot;
        const std::span<const int32_t> pool = sl.pool_positions.empty() ? sl.positions : sl.pool_positions;
        for (int64_t j = 0; j < n_seq_tokens; ++j) {
            const int64_t t = sl.first_token + j;
            h_cells[t] = int32_t(start_tok + j);
            h_seq[t] = int32_t(s_idx);
            if (!sl.positions.empty()) {
                for (int sec = 0; sec < 4; ++sec) {
                    h_pos[sec * T + t] = sl.positions[size_t(4 * j + sec)];
                    h_pool[sec * T + t] = pool[size_t(4 * j + sec)];
                }
            } else {
                for (int sec = 0; sec < 4; ++sec) {
                    h_pos[sec * T + t] = int32_t(sl.start_pos + j);
                    h_pool[sec * T + t] = int32_t(sl.start_pos + j);
                }
            }
        }
        if (!sl.kv_pages.empty())
            std::memcpy(h_pt + s_idx * pt_stride, sl.kv_pages.data(), sl.kv_pages.size() * sizeof(int32_t));
    }

    // The PLE rows of every token, read from disk; PLE layers read them from the pinned staging (or a
    // caller-provided read-ahead buffer).
    if (rt != nullptr && has_ple && rt->ple_prefetched_raw == nullptr) {
        const PleHashConfig hcfg{
            .ngram_size = c.ple_ngram,
            .heads_per_ngram = c.ple_heads_per_ngram,
            .eos_token_id = c.ple_eos_token,
            .multipliers = c.ple_multipliers,
            .head_vocab_sizes = c.ple_head_vocab,
            .head_offsets = c.ple_head_offsets,
        };
        const int64_t n_heads = c.ple_n_heads();
        scratch.ple_row_ids.resize(size_t(T * n_heads));
        for (const SeqSlice& sl : plan.seqs) {
            const auto tok_span = plan.tokens.subspan(size_t(sl.first_token), size_t(sl.n_tokens));
            const auto row_span =
                std::span(scratch.ple_row_ids).subspan(size_t(sl.first_token * n_heads), size_t(sl.n_tokens * n_heads));
            AM_CHECK(ple_hash_tokens(hcfg, tok_span, sl.ple_prev_tokens, row_span));
        }
        if (rt->ple_ready != nullptr) {
            AM_CHECK(rt->ple_rows->start_async(scratch.ple_row_ids, ple_raw, rt->ple_ready, rt->ple_wait_seq));
        } else {
            AM_CHECK(rt->ple_rows->gather(scratch.ple_row_ids, ple_raw));
        }
    }

    // Two-chunk prefill: stage each half's metadata into its own staging area. The PLE rows stay one full-chunk
    // buffer (each half's StepBuffers points at its own offset). A position table is prefill-only and the pipeline is
    // disabled for it, so these halves are always text (cell == position).
    const int64_t half = scratch.prefill_split_tokens;
    if (half > 0 && n_seqs == 1 && T == 2 * half && !position_table) {
        const SeqSlice& sl = plan.seqs[0];
        const int64_t split_pt_stride = scratch.max_pages;
        const int64_t start_tok = sl.start_tok < 0 ? sl.start_pos : sl.start_tok;
        for (int i = 0; i < 2; ++i) {
            int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool = nullptr, *seq = nullptr, *slot = nullptr,
                    *pt = nullptr;
            layout_meta(scratch.prefill_split[size_t(i)].meta_host, half, 1, split_pt_stride, &tok, &cells, &pos, &pool,
                        &seq, &slot, &pt);
            std::memcpy(tok, plan.tokens.data() + size_t(i) * size_t(half), size_t(half) * sizeof(int32_t));
            std::fill_n(pt, size_t(split_pt_stride), int32_t(0));
            for (int64_t j = 0; j < half; ++j) {
                cells[j] = int32_t(start_tok + int64_t(i) * half + j);
                for (int sec = 0; sec < 4; ++sec) {
                    pos[sec * half + j] = int32_t(sl.start_pos + int64_t(i) * half + j);
                    pool[sec * half + j] = int32_t(sl.start_pos + int64_t(i) * half + j);
                }
                seq[j] = 0;
            }
            slot[0] = sl.state_slot;
            if (!sl.kv_pages.empty())
                std::memcpy(pt, sl.kv_pages.data(), sl.kv_pages.size() * sizeof(int32_t));
        }
    }
    return shape;
}

// Enqueues the copy of the staged metadata; its layout follows from the shape alone.
StepMeta Qwen4::Impl::upload_meta(const StepBuffers& b, const StepShape& shape, cudaStream_t stream) {
    StepMeta meta;
    meta.n_seqs = shape.n_seqs;
    meta.n_seq_tokens = shape.n_seq_tokens;
    meta.T = meta.n_seqs * meta.n_seq_tokens;
    meta.max_context = shape.max_context;
    meta.page_table_stride = scratch.max_pages;
    meta.n_out = shape.all_logits ? meta.T : meta.n_seqs;
    meta.all_logits = shape.all_logits;
    meta.snapshot_slot = shape.snapshot_slot;
    meta.snapshot_tokens = shape.snapshot_tokens;
    meta.mrope = shape.position_table;
    int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool = nullptr, *seq = nullptr, *slot = nullptr,
            *pt = nullptr;
    const size_t bytes =
        layout_meta(b.meta_dev, meta.T, meta.n_seqs, meta.page_table_stride, &tok, &cells, &pos, &pool, &seq, &slot,
                    &pt);
    gpu::copy_async(b.meta_dev, b.meta_host, bytes, stream);
    meta.d_tokens = tok;
    meta.d_cells = cells;
    for (int sec = 0; sec < 4; ++sec) {
        meta.d_pos[sec] = pos + sec * meta.T;
        meta.d_pool_pos[sec] = pool + sec * meta.T;
    }
    meta.d_seq_ids = seq;
    meta.d_slot_ids = slot;
    meta.d_page_table = pt;
    return meta;
}

void Qwen4::Impl::capture_tap(const float* attn_in, int tap, int64_t n_tokens, int64_t n_keep, int64_t dest_row,
                               cudaStream_t stream) {
    if (!tap_buf || n_keep <= 0)
        return;
    const int64_t dim = int64_t(tap_dim());
    if (tap < 0 || tap >= int(tap_layers.size()) || dest_row < 0 || dest_row + n_keep > tap_window ||
        n_keep > n_tokens)
        fatal("dflash taps: tap {} rows [{}, {}) of {} do not fit the {} retained", tap, dest_row, dest_row + n_keep,
              n_tokens, tap_window);
    auto* base = static_cast<float*>(tap_buf->data());
    kernels::dflash_tap_mean(attn_in, base + dest_row * dim + int64_t(tap) * config.n_embd, n_tokens, n_keep,
                             /*n_streams=*/1, config.n_embd, stream, dim);
}

void Qwen4::Impl::run_ple(const StepBuffers& b, int il, int ple_idx, const ModelRuntime& rt, const StepMeta& meta,
                          float* residual, cudaStream_t stream, ActivationDumper* dumper) {
    const Qwen4Config& c = config;
    const PleWeights& pw = weights.layers[size_t(il)].ple;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_dim = hc * c.n_embd;
    const int n_heads = c.ple_n_heads();

    if (ple_idx == 0 && rt.ple_ready != nullptr)
        rt.ple_ready->gpu_wait(stream, rt.ple_wait_seq);
    const void* ple_src = rt.ple_prefetched_raw != nullptr ? rt.ple_prefetched_raw : b.ple_raw;
    kernels::get_rows(weights.global.ple_table->type, ple_src, scratch.ple_row_bytes, c.ple_head_dim, b.ple_iota,
                      T * n_heads, b.ple_embd, stream);
    if (dumper != nullptr)
        dumper->write_f32("ple_embd", b.ple_embd, {int64_t(n_heads) * c.ple_head_dim, T, 1, 1}, stream);

    const kernels::Workspace ws{b.ws, b.ws_bytes};
    kernels::matmul(pw.key.view(), b.ple_embd, b.ple_key, T, ws, stream);
    kernels::matmul(pw.value.view(), b.ple_embd, b.ple_val, T, ws, stream);
    kernels::rms_norm(b.ple_key, pw.norm_key.f32(), b.ple_key, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::rms_norm(residual, pw.norm_query.f32(), b.ple_qry, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::ple_gate(b.ple_key, b.ple_qry, b.ple_val, b.ple_gated, nullptr, T, hc, c.n_embd, stream);
    kernels::rms_norm(b.ple_gated, pw.norm_conv.f32(), b.ple_conv_in, T * hc, c.n_embd, hc, c.rms_eps, stream);
    float* conv_snap = meta.snapshot_slot < 0
                           ? nullptr
                           : rt.states->region_base(Qwen4Config::kRegionPleConv, ple_idx) +
                                 meta.snapshot_slot * rt.states->region_slot_stride(Qwen4Config::kRegionPleConv);
    float* stash_ple = rt.verify_scratch != nullptr
                           ? rt.verify_scratch->region_base(Qwen4Config::kRegionPleConv, ple_idx)
                           : nullptr;
    const int64_t stash_stride = rt.verify_scratch != nullptr ? rt.verify_scratch->entry_stride() : 0;
    const int64_t stash_w = rt.verify_scratch != nullptr ? rt.verify_scratch->max_width() : 0;
    kernels::ple_conv_silu(b.ple_conv_in, static_cast<const uint16_t*>(pw.conv1d.data), pw.conv1d.tensor->type,
                           rt.states->region_base(Qwen4Config::kRegionPleConv, ple_idx),
                           rt.states->region_slot_stride(Qwen4Config::kRegionPleConv), meta.d_slot_ids, nullptr,
                           b.ple_gated, residual, stash_ple, stash_stride, stash_w, meta.snapshot_tokens, conv_snap, 0,
                           meta.n_seqs, meta.n_seq_tokens, hc_dim, c.ple_conv_kernel, c.ple_ngram, stream);
}

void Qwen4::Impl::run_layer(const StepBuffers& b, int il, const LayerConfig& lc, const LayerWeights& lw, int gdn_idx,
                            int qsa_idx, const ModelRuntime& rt, const StepMeta& meta, float* residual,
                            bool have_pre_norm, const float* next_norm_gamma, cudaStream_t stream,
                            ActivationDumper* dumper, int32_t* router_ids_out, float* router_weights_out) {
    const Qwen4Config& c = config;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_rank = c.hc_rank;
    const int64_t hc_dim = hc * c.n_embd;
    const int64_t q_dim = c.n_head * c.head_dim;
    const float inv_hc = 1.0f / float(hc);
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    // The producers below write their activation's q8_1 copy in the same launch when the step's consumers all take
    // the mmvq path (decode/verify widths); the first consumer then skips its own quantize. Prefill keeps the
    // separate quantize (the buffers only hold the fused row cap).
    const bool q8_1_fused = b.q8_1_rows > 0 && T <= b.q8_1_rows;
    // The producer's own row width, not the copy's capacity: the consumers request their weight's n_in.
    const auto q8_1_out = [&](const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        return q8_1_fused ? kernels::Q8_1Out{copy.data, n_in} : kernels::Q8_1Out{};
    };
    const auto make_q8_1 = [&](const float* x, const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        kernels::Q8_1Activations qx(x, copy.data, copy.bytes);
        if (q8_1_fused)
            qx.set_filled_mmvq({copy.data, n_in}, T);
        return qx;
    };
    const auto mm = [&](const kernels::WeightView& w, const float* x, float* y, int64_t n) {
        kernels::matmul(w, x, y, n, ws, stream);
    };
    // b.x is one producer feeding several Q8_0 matmuls on the same path; the first fills the shared q8_1 copy and
    // the rest read it (kernels/matmul.cu). A new `qx` starts a new producer's copy.
    const auto mm_x = [&](kernels::Q8_1Activations& qx, const kernels::WeightView& w, float* y) {
        kernels::matmul(w, qx, y, T, ws, stream);
    };

    // 1. Attention HC mix
    if (!have_pre_norm)
        kernels::rms_norm(residual, lw.hc_attn.norm.f32(), b.xn, T * hc, c.n_embd, hc, c.rms_eps, stream,
                          q8_1_out(b.q8_1_xn, hc_dim));
    kernels::Q8_1Activations xq_xn = make_q8_1(b.xn, b.q8_1_xn, hc_dim);
    mm_x(xq_xn, lw.hc_attn.down_inject.view(), b.hc_down_inj);
    kernels::hc_down_silu(b.hc_down_inj, hc_rank + hc, b.hc_lo, hc_rank, inv_hc, T, stream,
                          q8_1_out(b.q8_1_tmp, hc_rank));
    kernels::Q8_1Activations xq_lo = make_q8_1(b.hc_lo, b.q8_1_tmp, hc_rank);
    mm_x(xq_lo, lw.hc_attn.up.view(), b.hc_gate);
    kernels::hc_pre_gated(b.xn, b.hc_gate, b.x, c.n_embd, hc, T, stream, q8_1_out(b.q8_1_x, c.n_embd));
    kernels::Q8_1Activations xq_x = make_q8_1(b.x, b.q8_1_x, c.n_embd);
    if (pending_tap.tap >= 0) {
        const PendingTap t = std::exchange(pending_tap, PendingTap{});
        capture_tap(b.x, t.tap, T, t.n_keep, t.dest_row, stream);
        if (dumper != nullptr)
            dumper->write_f32(std::format("attn_mix-{}", il), b.x, {c.n_embd, T, 1, 1}, stream);
    }

    // 2. Token mixer (GDN or QSA)
    const float* mixer_peer = nullptr;
    if (lc.mixer == MixerKind::Gdn) {
        const GdnWeights& gw = lw.gdn;
        const int64_t key_dim = int64_t(c.ssm_n_k_head) * c.ssm_state;
        const int64_t value_dim = c.ssm_inner;
        const int64_t conv_dim = 2 * key_dim + value_dim;
        const int64_t qkvz_stride = conv_dim + value_dim;

        kernels::matmul_pair(gw.qkv_gate.view(), gw.beta_alpha.view(), xq_x, b.gdn_qkvz, b.gdn_ba, T, ws, stream);
        kernels::gdn_gates(b.gdn_ba, b.gdn_ba + c.ssm_n_v_head, 2 * c.ssm_n_v_head, gw.dt_bias.f32(), gw.a.f32(),
                           b.gdn_beta, b.gdn_g, T, c.ssm_n_v_head, stream);
        float* conv_snap = meta.snapshot_slot < 0
                               ? nullptr
                               : rt.states->region_base(Qwen4Config::kRegionGdnConv, gdn_idx) +
                                     meta.snapshot_slot * rt.states->region_slot_stride(Qwen4Config::kRegionGdnConv);
        float* stash_conv = rt.verify_scratch != nullptr
                                ? rt.verify_scratch->region_base(Qwen4Config::kRegionGdnConv, gdn_idx)
                                : nullptr;
        const int64_t stash_stride = rt.verify_scratch != nullptr ? rt.verify_scratch->entry_stride() : 0;
        const int64_t stash_w = rt.verify_scratch != nullptr ? rt.verify_scratch->max_width() : 0;
        kernels::gdn_conv_silu(b.gdn_qkvz, qkvz_stride, gw.conv1d.f32(),
                               rt.states->region_base(Qwen4Config::kRegionGdnConv, gdn_idx),
                               rt.states->region_slot_stride(Qwen4Config::kRegionGdnConv), meta.d_slot_ids, b.gdn_conv,
                               stash_conv, stash_stride, stash_w, meta.snapshot_tokens, conv_snap, 0, meta.n_seqs,
                               meta.n_seq_tokens, conv_dim, c.ssm_conv_kernel, stream);

        // q/k L2 norm directly from strided [Q | K | V] per token; both in one launch (one block per row each).
        const float eps_l2 = c.rms_eps / float(c.ssm_state);
        const float scale_l2 = 1.0f / std::sqrt(float(c.ssm_state));
        kernels::RmsNormEpilogue qk_ep{};
        qk_ep.scale = scale_l2;
        qk_ep.group_rows = c.ssm_n_k_head;
        qk_ep.x_group_stride = conv_dim;
        kernels::rms_norm_pair(b.gdn_conv, b.gdn_conv + key_dim, nullptr, b.gdn_q, b.gdn_k, T * c.ssm_n_k_head,
                               c.ssm_state, 0, eps_l2, qk_ep, stream);

        const float* v_ptr = b.gdn_conv + 2 * key_dim;
        // gdn_recurrent has no snapshot hook, so a step that must write a snapshot runs the prefill kernel even when
        // shorter than 64 tokens.
        if (rt.verify_scratch == nullptr && (meta.n_seq_tokens >= kGdnPrefillTokens || meta.snapshot_slot >= 0)) {
            float* state_snap = meta.snapshot_slot < 0
                                    ? nullptr
                                    : rt.states->region_base(Qwen4Config::kRegionGdnState, gdn_idx) +
                                          meta.snapshot_slot *
                                              rt.states->region_slot_stride(Qwen4Config::kRegionGdnState);
            kernels::gdn_prefill_recurrent(b.gdn_q, 0, b.gdn_k, 0, v_ptr, conv_dim, b.gdn_g, b.gdn_beta,
                                           rt.states->region_base(Qwen4Config::kRegionGdnState, gdn_idx),
                                           rt.states->region_slot_stride(Qwen4Config::kRegionGdnState), meta.d_slot_ids,
                                           b.gdn_out, meta.snapshot_tokens, state_snap, 0, meta.n_seqs,
                                           meta.n_seq_tokens, c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, stream);
        } else {
            float* stash_state = rt.verify_scratch != nullptr
                                     ? rt.verify_scratch->region_base(Qwen4Config::kRegionGdnState, gdn_idx)
                                     : nullptr;
            kernels::gdn_recurrent(b.gdn_q, 0, b.gdn_k, 0, v_ptr, conv_dim, b.gdn_g, b.gdn_beta,
                                   rt.states->region_base(Qwen4Config::kRegionGdnState, gdn_idx),
                                   rt.states->region_slot_stride(Qwen4Config::kRegionGdnState), meta.d_slot_ids,
                                   b.gdn_out, stash_state, stash_stride, stash_w, meta.n_seqs, meta.n_seq_tokens,
                                   c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, stream);
        }

        // Gated RMS norm reading Z directly from strided [QKV | Z] per token
        kernels::RmsNormEpilogue z_ep{};
        z_ep.gate = b.gdn_qkvz + conv_dim;
        z_ep.group_rows = c.ssm_n_v_head;
        z_ep.x_group_stride = value_dim;
        z_ep.gate_group_stride = qkvz_stride;
        kernels::rms_norm(b.gdn_out, gw.norm.f32(), b.gdn_normed, T * c.ssm_n_v_head, c.ssm_state, 1, c.rms_eps, z_ep,
                          stream, q8_1_out(b.q8_1_tmp, c.ssm_inner));
        kernels::Q8_1Activations xq_normed = make_q8_1(b.gdn_normed, b.q8_1_tmp, c.ssm_inner);
        mm_x(xq_normed, gw.out.view(), b.blk_out);
        const float* mix_peer =
            rt.tp != nullptr ? rt.tp->reduce_f32(tp_rank, b.blk_out, T * c.n_embd, stream) : nullptr;
        if (dumper != nullptr && mix_peer != nullptr) {
            // Dump the reduced mixer output, not this rank's partial: add the peer partial here and pass none on.
            kernels::add_inplace(b.blk_out, mix_peer, T * c.n_embd, stream);
            mix_peer = nullptr;
        }
        if (dumper != nullptr)
            dumper->write_f32(std::format("linear_attn_out-{}", il), b.blk_out, {c.n_embd, T, 1, 1}, stream);
        mixer_peer = mix_peer;
    } else {
        const QsaWeights& qw = lw.qsa;
        const int64_t page_tokens = rt.kv->geometry().page_tokens;
        const int64_t n_sel_max = int64_t(c.index_top_k) + c.index_compress_ratio - 1;
        const int32_t* seq_ids_arg = meta.n_seqs > 1 ? meta.d_seq_ids : nullptr;

        mm_x(xq_x, qw.q.view(), b.qsa_qg);
        kernels::matmul_pair(qw.k.view(), qw.v.view(), xq_x, b.qsa_k, b.qsa_v, T, ws, stream);
        mm(qw.index_q.view(), b.x, b.qsa_idx_q, T);
        mm(qw.index_k.view(), b.x, b.qsa_idx_k_raw, T);

        // Staged 4-tuples rotate with IMROPE; text (one position per token) keeps rope_neox's exact path.
        const auto rope = [&](float* x, int64_t n_heads, int64_t head_dim) {
            if (meta.mrope)
                kernels::rope_mrope(x, meta.d_pos[0], x, T, n_heads, head_dim, c.rope_dims, c.rope_sections.data(),
                                    c.rope_base, stream);
            else
                kernels::rope_neox(x, meta.d_pos[0], x, T, n_heads, head_dim, c.rope_dims, c.rope_base, stream);
        };

        // Q norm (strided across interleaved [q | gate] per head) + RoPE
        kernels::RmsNormEpilogue q_ep{};
        q_ep.x_stride = 2 * c.head_dim;
        kernels::rms_norm(b.qsa_qg, qw.q_norm.f32(), b.qsa_q, T * c.n_head, c.head_dim, 1, c.rms_eps, q_ep, stream);
        rope(b.qsa_q, c.n_head, c.head_dim);

        // K norm + RoPE
        kernels::rms_norm(b.qsa_k, qw.k_norm.f32(), b.qsa_k, T * c.n_head_kv, c.head_dim, 1, c.rms_eps, stream);
        rope(b.qsa_k, c.n_head_kv, c.head_dim);

        // Indexer Q norm + RoPE
        kernels::rms_norm(b.qsa_idx_q, qw.index_q_norm.f32(), b.qsa_idx_q, T * c.index_n_head, c.index_head_dim, 1,
                          c.rms_eps, stream);
        rope(b.qsa_idx_q, c.index_n_head, c.index_head_dim);

        // Append KV + raw indexer keys, pool newly completed blocks, select top-k blocks, attend sparsely
        kernels::qsa_append_kv(b.qsa_k, b.qsa_v, b.qsa_idx_k_raw, meta.d_cells, seq_ids_arg, meta.d_page_table,
                               meta.page_table_stride, rt.kv->k_base(qsa_idx), rt.kv->k_page_stride(),
                               rt.kv->v_base(qsa_idx), rt.kv->v_page_stride(), rt.kv->idx_raw_base(qsa_idx),
                               rt.kv->idx_raw_page_stride(), T, page_tokens, c.n_head_kv, c.head_dim, c.index_head_dim,
                               stream);
        if (rt.kv->is_tiered()) {
            rt.kv->tier_mirror(qsa_idx, meta.d_cells, seq_ids_arg, meta.d_page_table, meta.page_table_stride, T,
                               stream);
        }
        kernels::qsa_pool_keys(rt.kv->idx_raw_base(qsa_idx), rt.kv->idx_raw_page_stride(), qw.index_k_norm.f32(),
                               c.rms_eps, c.rope_dims, c.rope_base, meta.d_cells, seq_ids_arg, meta.d_page_table,
                               meta.page_table_stride, rt.kv->idx_pool_base(qsa_idx), rt.kv->idx_pool_page_stride(), T,
                               page_tokens, c.index_head_dim, c.index_compress_ratio,
                               meta.mrope ? meta.d_pool_pos[0] : nullptr, meta.mrope ? T : 0,
                               meta.mrope ? c.rope_sections.data() : nullptr, stream);
        kernels::qsa_indexer_select(b.qsa_idx_q, rt.kv->idx_pool_base(qsa_idx), rt.kv->idx_pool_page_stride(),
                                    meta.d_cells, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                                    b.qsa_sel_pos, b.qsa_sel_cnt, T, meta.max_context, page_tokens, c.index_n_head,
                                    c.index_head_dim, c.index_compress_ratio, c.index_top_k, ws, stream);
        if (rt.kv->is_tiered() && T <= kKvTierCachedStepMaxTokens) {
            rt.kv->tier_resolve(qsa_idx, b.qsa_sel_pos, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                                b.qsa_sel_pos, T, n_sel_max, stream);
            const int64_t cache_tokens = int64_t(rt.kv->tier_cache_blocks()) * c.index_compress_ratio;
            kernels::qsa_attend_sparse(b.qsa_q, 0, 0, rt.kv->tier_k_vram(qsa_idx), 0, rt.kv->tier_v_vram(qsa_idx), 0,
                                       b.qsa_sel_pos, b.qsa_sel_cnt, nullptr, rt.kv->tier_zero_page(), 1,
                                       b.qsa_attn_out, T, n_sel_max, cache_tokens, c.n_head, c.n_head_kv, c.head_dim,
                                       0.0f, ws, stream);
        } else {
            kernels::qsa_attend_sparse(b.qsa_q, 0, 0, rt.kv->k_base(qsa_idx), rt.kv->k_page_stride(),
                                       rt.kv->v_base(qsa_idx), rt.kv->v_page_stride(), b.qsa_sel_pos, b.qsa_sel_cnt,
                                       seq_ids_arg, meta.d_page_table, meta.page_table_stride, b.qsa_attn_out, T,
                                       n_sel_max, page_tokens, c.n_head, c.n_head_kv, c.head_dim, 0.0f, ws, stream);
        }

        // Output gate (strided gate from [q | gate] per head) + output projection
        kernels::sigmoid_mul(b.qsa_attn_out, b.qsa_qg + c.head_dim, b.qsa_attn_out, T * c.n_head, c.head_dim,
                             2 * c.head_dim, stream, q8_1_out(b.q8_1_tmp, q_dim));
        kernels::Q8_1Activations xq_out = make_q8_1(b.qsa_attn_out, b.q8_1_tmp, q_dim);
        mm_x(xq_out, qw.out.view(), b.blk_out);
        mixer_peer = rt.tp != nullptr ? rt.tp->reduce_f32(tp_rank, b.blk_out, T * c.n_embd, stream) : nullptr;
        if (dumper != nullptr && mixer_peer != nullptr) {
            kernels::add_inplace(b.blk_out, mixer_peer, T * c.n_embd, stream);
            mixer_peer = nullptr;
        }
        if (dumper != nullptr)
            dumper->write_f32(std::format("attn_output-{}", il), b.blk_out, {c.n_embd, T, 1, 1}, stream);
    }

    // 3. Attention HC combine + FFN HC norm
    kernels::hc_post_rms_norm(residual, b.blk_out, b.hc_down_inj + hc_rank, hc_rank + hc, inv_hc, lw.hc_ffn.norm.f32(),
                              c.rms_eps, b.xn, c.n_embd, hc, T, stream, mixer_peer, q8_1_out(b.q8_1_xn, hc_dim));
    if (dumper != nullptr)
        dumper->write_f32(std::format("hc_combine-{}", il), residual, {c.n_embd, hc, T, 1}, stream);

    // 4. FFN HC mix
    kernels::Q8_1Activations xq_xn2 = make_q8_1(b.xn, b.q8_1_xn, hc_dim);
    mm_x(xq_xn2, lw.hc_ffn.down_inject.view(), b.hc_down_inj);
    kernels::hc_down_silu(b.hc_down_inj, hc_rank + hc, b.hc_lo, hc_rank, inv_hc, T, stream,
                          q8_1_out(b.q8_1_tmp, hc_rank));
    kernels::Q8_1Activations xq_lo2 = make_q8_1(b.hc_lo, b.q8_1_tmp, hc_rank);
    mm_x(xq_lo2, lw.hc_ffn.up.view(), b.hc_gate);
    kernels::hc_pre_gated(b.xn, b.hc_gate, b.x, c.n_embd, hc, T, stream, q8_1_out(b.q8_1_x, c.n_embd));
    kernels::Q8_1Activations xq_x2 = make_q8_1(b.x, b.q8_1_x, c.n_embd);

    // 5. MoE FFN (257-row router + shared scale, shared expert, routed experts + combine)
    const FfnWeights& fw = lw.ffn;
    mm(fw.router_and_shared_scale(), b.x, b.router_all, T);
    int32_t* ids_dst = router_ids_out != nullptr ? router_ids_out : b.topk_ids;
    float* w_dst = router_weights_out != nullptr ? router_weights_out : b.topk_weights;
    kernels::router_topk(b.router_all, ids_dst, w_dst, T, c.n_expert, c.n_expert_used, c.n_expert + 1, stream);
    if (dumper != nullptr)
        dumper->write_i32(std::format("ffn_moe_topk-{}", il), ids_dst, {c.n_expert_used, T, 1, 1}, stream);

    kernels::matmul_pair(fw.shared_gate.view(), fw.shared_up.view(), xq_x2, b.sh_gate, b.sh_up, T, ws, stream);
    kernels::swiglu(b.sh_gate, b.sh_up, b.sh_act, T, c.shared_ffn, stream, q8_1_out(b.q8_1_tmp, c.shared_ffn));
    kernels::Q8_1Activations xq_act = make_q8_1(b.sh_act, b.q8_1_tmp, c.shared_ffn);
    mm_x(xq_act, fw.shared_down.view(), b.sh_out);

    rt.moe->run(il, b.x, ids_dst, w_dst, T, b.blk_out, stream, b.sh_out, b.router_all + c.n_expert, c.n_expert + 1,
                &xq_x2);
    const float* ffn_peer = rt.tp != nullptr ? rt.tp->reduce_f32(tp_rank, b.blk_out, T * c.n_embd, stream) : nullptr;
    if (dumper != nullptr && ffn_peer != nullptr) {
        kernels::add_inplace(b.blk_out, ffn_peer, T * c.n_embd, stream);
        ffn_peer = nullptr;
    }
    if (dumper != nullptr)
        dumper->write_f32(std::format("ffn_out-{}", il), b.blk_out, {c.n_embd, T, 1, 1}, stream);

    // 6. FFN HC combine (fused with next norm unless followed by PLE or running in isolation)
    if (next_norm_gamma != nullptr) {
        kernels::hc_post_rms_norm(residual, b.blk_out, b.hc_down_inj + hc_rank, hc_rank + hc, inv_hc, next_norm_gamma,
                                  c.rms_eps, b.xn, c.n_embd, hc, T, stream, ffn_peer, q8_1_out(b.q8_1_xn, hc_dim));
    } else {
        kernels::hc_post(residual, b.blk_out, b.hc_down_inj + hc_rank, hc_rank + hc, inv_hc, c.n_embd, hc, T, stream,
                         ffn_peer);
    }
    if (dumper != nullptr)
        dumper->write_f32(std::format("l_last-{}", il), residual, {c.n_embd, hc, T, 1}, stream);
}

const float* Qwen4::Impl::run_head(const StepBuffers& b, const StepMeta& meta, const float* residual,
                                   bool have_pre_norm, const DenseWeight& hc_norm, const DenseWeight& hc_down,
                                   const DenseWeight& hc_up, const ModelRuntime* rt, cudaStream_t stream,
                                   ActivationDumper* dumper) {
    const Qwen4Config& c = config;
    const GlobalWeights& gw = weights.global;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_rank = c.hc_rank;
    const int64_t hc_dim = hc * c.n_embd;
    const float inv_hc = 1.0f / float(hc);
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const bool q8_1_fused = b.q8_1_rows > 0 && T <= b.q8_1_rows;
    // The producer's own row width, not the copy's capacity: the consumers request their weight's n_in.
    const auto q8_1_out = [&](const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        return q8_1_fused ? kernels::Q8_1Out{copy.data, n_in} : kernels::Q8_1Out{};
    };
    const auto make_q8_1 = [&](const float* x, const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        kernels::Q8_1Activations qx(x, copy.data, copy.bytes);
        if (q8_1_fused)
            qx.set_filled_mmvq({copy.data, n_in}, T);
        return qx;
    };

    if (!have_pre_norm)
        kernels::rms_norm(residual, hc_norm.f32(), b.xn, T * hc, c.n_embd, hc, c.rms_eps, stream,
                          q8_1_out(b.q8_1_xn, hc_dim));
    kernels::Q8_1Activations xq_xn = make_q8_1(b.xn, b.q8_1_xn, hc_dim);
    kernels::matmul(hc_down.view(), xq_xn, b.hc_lo, T, ws, stream);
    kernels::hc_down_silu(b.hc_lo, c.hc_rank, b.hc_lo, c.hc_rank, inv_hc, T, stream, q8_1_out(b.q8_1_tmp, hc_rank));
    kernels::Q8_1Activations xq_lo = make_q8_1(b.hc_lo, b.q8_1_tmp, hc_rank);
    kernels::matmul(hc_up.view(), xq_lo, b.hc_gate, T, ws, stream);
    kernels::hc_pre_gated(b.xn, b.hc_gate, b.x, c.n_embd, hc, T, stream, q8_1_out(b.q8_1_x, c.n_embd));
    kernels::Q8_1Activations xq_x = make_q8_1(b.x, b.q8_1_x, c.n_embd);
    if (dumper != nullptr)
        dumper->write_f32("result_norm", b.x, {c.n_embd, T, 1, 1}, stream);

    const float* lm_in = b.x;
    if (!meta.all_logits) {
        if (meta.n_seqs == 1) {
            lm_in = b.x + (T - 1) * c.n_embd;
        } else {
            for (int64_t s_idx = 0; s_idx < meta.n_seqs; ++s_idx) {
                const int64_t last_t = (s_idx + 1) * meta.n_seq_tokens - 1;
                gpu::copy_async(b.lm_in + s_idx * c.n_embd, b.x + last_t * c.n_embd, size_t(c.n_embd) * sizeof(float),
                                stream);
            }
            lm_in = b.lm_in;
        }
    }
    if (rt != nullptr && rt->tp != nullptr) {
        if (lm_in == b.x)
            kernels::matmul(gw.output.view(), xq_x, b.local_logits, meta.n_out, ws, stream);
        else
            kernels::matmul(gw.output.view(), lm_in, b.local_logits, meta.n_out, ws, stream);
        rt->tp->gather_logits_f32(tp_rank, b.local_logits, meta.n_out, local_vocab, vocab_offset, c.n_vocab, stream);
        if (dumper != nullptr && tp_rank == 0)
            dumper->write_f32("result_output", b.logits, {c.n_vocab, meta.n_out, 1, 1}, stream);
        return tp_rank == 0 ? b.logits : b.local_logits;
    }
    if (lm_in == b.x)
        kernels::matmul(gw.output.view(), xq_x, b.logits, meta.n_out, ws, stream);
    else
        kernels::matmul(gw.output.view(), lm_in, b.logits, meta.n_out, ws, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_output", b.logits, {c.n_vocab, meta.n_out, 1, 1}, stream);
    return b.logits;
}

// Two token chunks of one prefill step, one layer apart, on two streams. A's layer l runs first, then B's layer l-1
// waits for A's layer l-1's state (GDN, KV) and runs while A's layer l (including its all-reduce) is on the wire.
// Every buffer is per chunk, so only the layer state, the KV pages and the MoE executor are shared; the executor
// serialises its calls and takes the routed path (no streaming double buffer) for this step.
Result<const float*> Qwen4::Impl::enqueue_pipelined(const StepShape& shape, const ModelRuntime& rt,
                                                    cudaStream_t stream) {
    StepScratch& s = scratch;
    if (shape.n_seqs != 1 || s.prefill_split_tokens <= 0 ||
        shape.n_seq_tokens != 2 * s.prefill_split_tokens)
        return make_error("Qwen4::enqueue_pipelined: step ({} seqs, {} tokens) does not fit the split buffers ({} per "
                          "half)",
                          shape.n_seqs, shape.n_seq_tokens, s.prefill_split_tokens);
    if (shape.position_table)
        return make_error("Qwen4::enqueue_pipelined: a position table cannot use the two-chunk prefill pipeline");
    if (rt.stream_b == nullptr || rt.tp == nullptr || rt.tp_b == nullptr)
        return make_error("Qwen4::enqueue_pipelined: TP=2 needs a second stream and communicator");
    const Qwen4Config& c = config;
    const Qwen4Weights& w = weights;
    const int64_t half = s.prefill_split_tokens;
    if (s.layer_events.size() < size_t(c.n_layer) || !s.pipeline_done)
        return make_error("Qwen4::enqueue_pipelined: pipeline events were not reserved");
    const StepBuffers& ba = s.prefill_split[0];
    const StepBuffers& bb = s.prefill_split[1];
    const cudaStream_t stream_b = rt.stream_b;

    StepShape sa = shape;
    sa.n_seq_tokens = int(half);
    StepShape sb = shape;
    sb.n_seq_tokens = int(half);
    const int64_t snap = shape.snapshot_slot >= 0 ? shape.snapshot_tokens : -1;
    sa.snapshot_slot = snap > 0 && snap <= half ? shape.snapshot_slot : -1;
    sa.snapshot_tokens = sa.snapshot_slot >= 0 ? snap : -1;
    sb.snapshot_slot = snap > half ? shape.snapshot_slot : -1;
    sb.snapshot_tokens = sb.snapshot_slot >= 0 ? snap - half : -1;

    StepMeta ma = upload_meta(ba, sa, stream);
    StepMeta mb = upload_meta(bb, sb, stream_b);

    // Per-layer constants: mixer indices, whether the mixer itself consumes a pre-normalized residual, and the norm
    // fused into the previous layer's combine.
    std::vector<int> gdn_of(size_t(c.n_layer)), qsa_of(size_t(c.n_layer)), ple_of(size_t(c.n_layer));
    std::vector<const float*> next_gamma(size_t(c.n_layer));
    std::vector<bool> have_pre_norm(size_t(c.n_layer));
    int gdn = 0, qsa = 0, ple = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        gdn_of[size_t(il)] = gdn;
        qsa_of[size_t(il)] = qsa;
        ple_of[size_t(il)] = ple;
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn)
            ++gdn;
        else
            ++qsa;
        if (c.layers[size_t(il)].ple)
            ++ple;
        have_pre_norm[size_t(il)] = il > 0 && !c.layers[size_t(il)].ple;
        if (il + 1 < c.n_layer)
            next_gamma[size_t(il)] =
                c.layers[size_t(il + 1)].ple ? nullptr : w.layers[size_t(il + 1)].hc_attn.norm.f32();
        else
            next_gamma[size_t(il)] = w.global.output_hc_norm.f32();
    }

    ModelRuntime ra = rt;
    ra.stream_b = nullptr;
    ra.tp_b = nullptr;
    ModelRuntime rb = rt;
    rb.stream_b = nullptr;
    rb.tp = rt.tp_b;
    rb.tp_b = nullptr;
    if (rt.ple_prefetched_raw != nullptr) {
        const size_t half_ple = size_t(half) * size_t(c.ple_n_heads()) * size_t(s.ple_row_bytes);
        rb.ple_prefetched_raw = static_cast<const std::byte*>(rt.ple_prefetched_raw) + half_ple;
    }

    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, ma.d_tokens,
                      half, ba.x, stream);
    kernels::hc_init(ba.x, ba.residual, c.n_embd, c.hc_count, half, stream);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, mb.d_tokens,
                      half, bb.x, stream_b);
    kernels::hc_init(bb.x, bb.residual, c.n_embd, c.hc_count, half, stream_b);

    // The taps of the whole step keep its last window; each pipeline half writes the tail of its own rows that falls
    // inside that window, at its place in the scratch.
    const int64_t tap_keep0 = tap_buf ? std::max<int64_t>(0, 2 * half - tap_window) : 0;
    const auto run_one = [&](const StepBuffers& b, const StepMeta& meta, const ModelRuntime& r, cudaStream_t st,
                             int il, int64_t global_start) {
        const int tap = tap_buf && il < int(tap_of_layer.size()) ? tap_of_layer[size_t(il)] : -1;
        if (tap >= 0) {
            const int64_t begin = std::max(tap_keep0, global_start);
            const int64_t end = global_start + meta.T;
            if (begin < end)
                pending_tap = {tap, end - begin, begin - tap_keep0};
        }
        if (c.layers[size_t(il)].ple)
            run_ple(b, il, ple_of[size_t(il)], r, meta, b.residual, st, nullptr);
        run_layer(b, il, c.layers[size_t(il)], w.layers[size_t(il)], gdn_of[size_t(il)], qsa_of[size_t(il)], r, meta,
                  b.residual, have_pre_norm[size_t(il)], next_gamma[size_t(il)], st, nullptr, nullptr, nullptr);
    };

    rt.moe->set_prefill_pipeline(true);
    // begin/end_prefill are no-ops while the pipeline is active (force_routed, no streaming double buffer), but call
    // them so the executor's per-pass contract is the same as the eager path.
    rt.moe->begin_prefill(half, stream);
    for (int il = 0; il < c.n_layer; ++il) {
        run_one(ba, ma, ra, stream, il, 0);
        s.layer_events[size_t(il)].record(stream);
        if (il >= 1) {
            s.layer_events[size_t(il - 1)].make_wait(stream_b);
            run_one(bb, mb, rb, stream_b, il - 1, half);
        }
    }
    s.layer_events[size_t(c.n_layer - 1)].make_wait(stream_b);
    run_one(bb, mb, rb, stream_b, c.n_layer - 1, half);
    rt.moe->end_prefill(stream_b);
    const float* logits =
        run_head(bb, mb, bb.residual, /*have_pre_norm=*/true, w.global.output_hc_norm, w.global.output_hc_down,
                 w.global.output_hc_up, &rb, stream_b, nullptr);
    s.pipeline_done->record(stream_b);
    s.pipeline_done->make_wait(stream);
    ++s.pipelined_steps;
    rt.moe->set_prefill_pipeline(false);
    // residual_ptr() stays the chunk-wide start (A's half) so MTP's after_prefill reads the whole chunk.
    last_residual_dev = ba.residual;
    return logits;
}

namespace {

enum class TpShardKind { Full, RowRange, ColRange, GdnQkvz, GdnConv, GdnBetaAlpha, GdnVec, GdnOut };

struct TpShard {
    TpShardKind kind = TpShardKind::Full;
    int64_t start = 0; // row_start or col_start
    int64_t count = 0; // row_count or col_count
};

void copy_tiled_rows(std::byte* dst, const std::byte* src, uint64_t row_b, int64_t src_base_row, int64_t fk,
                     int64_t lk, int64_t v_per_k, int64_t rows_per_head, int tp_rank) {
    const uint64_t tile_b = uint64_t(lk * rows_per_head) * row_b;
    for (int64_t t = 0; t < v_per_k; ++t) {
        const int64_t src_row = src_base_row + (t * fk + int64_t(tp_rank) * lk) * rows_per_head;
        std::memcpy(dst + uint64_t(t) * tile_b, src + uint64_t(src_row) * row_b, tile_b);
    }
}

} // namespace

Result<Qwen4> Qwen4::load(const GgufModel& model, int device, int tp_rank, int tp_size, bool load_mtp) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("Qwen4::load: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    auto impl = std::make_unique<Impl>();
    impl->device = device;
    impl->tp_rank = tp_rank;
    impl->tp_size = tp_size;
    AM_TRY(impl->config, Qwen4Config::from_gguf(model));
    const Qwen4Config& c = impl->config;
    AM_TRY(std::vector<DenseWeight*> dense, bind_qwen4_weights(model, c, impl->weights, load_mtp));

    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights& lw = impl->weights.layers[size_t(il)];
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn && lw.gdn.conv1d.tensor->type != QuantType::F32)
            return make_error("'{}' has type {}, expected F32 for GDN conv1d", lw.gdn.conv1d.tensor->name,
                              quant_info(lw.gdn.conv1d.tensor->type)->name);
        if (c.layers[size_t(il)].ple) {
            const QuantType ple_conv = lw.ple.conv1d.tensor->type;
            if (ple_conv != QuantType::F16 && ple_conv != QuantType::BF16)
                return make_error("'{}' has type {}, expected F16 or BF16 for PLE conv1d", lw.ple.conv1d.tensor->name,
                                  quant_info(ple_conv)->name);
        }
    }

    // Vocab slice (full vocab when tp_size == 1).
    const int64_t base_vocab = c.n_vocab / tp_size;
    const int64_t rem_vocab = c.n_vocab % tp_size;
    impl->local_vocab = base_vocab + (tp_rank < rem_vocab ? 1 : 0);
    impl->vocab_offset = int64_t(tp_rank) * base_vocab + std::min<int64_t>(tp_rank, rem_vocab);

    std::unordered_map<const DenseWeight*, TpShard> shards;
    if (tp_size > 1) {
        if (c.n_head % tp_size != 0 || c.n_head_kv % tp_size != 0 || c.ssm_n_k_head % tp_size != 0 ||
            c.ssm_n_v_head % tp_size != 0 || c.shared_ffn % tp_size != 0 || c.expert_ffn % tp_size != 0)
            return make_error("Qwen4::load: model dimensions (QSA {}/{}, GDN {}/{}, shared {}, expert {}) are not "
                              "divisible by tp_size {}",
                              c.n_head, c.n_head_kv, c.ssm_n_k_head, c.ssm_n_v_head, c.shared_ffn, c.expert_ffn,
                              tp_size);
        if (c.ssm_n_v_head % c.ssm_n_k_head != 0)
            return make_error("Qwen4::load: ssm_n_v_head {} is not a multiple of ssm_n_k_head {}", c.ssm_n_v_head,
                              c.ssm_n_k_head);

        const int64_t local_q_dim = (int64_t(c.n_head) / tp_size) * c.head_dim;
        const int64_t local_kv_dim = (int64_t(c.n_head_kv) / tp_size) * c.head_dim;
        const int64_t local_shared = int64_t(c.shared_ffn) / tp_size;
        const int64_t local_k_dim = (int64_t(c.ssm_n_k_head) / tp_size) * c.ssm_state;

        shards[&impl->weights.global.output] = {TpShardKind::RowRange, impl->vocab_offset, impl->local_vocab};
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerWeights& lw = impl->weights.layers[size_t(il)];
            if (c.layers[size_t(il)].mixer == MixerKind::Gdn) {
                const int64_t bs = quant_info(lw.gdn.out.tensor->type)->block_elems;
                if (local_k_dim % bs != 0)
                    return make_error("Qwen4::load: '{}' tiled col width {} is not a multiple of block_size {}",
                                      lw.gdn.out.tensor->name, local_k_dim, bs);
                shards[&lw.gdn.qkv_gate] = {TpShardKind::GdnQkvz, 0, 0};
                shards[&lw.gdn.beta_alpha] = {TpShardKind::GdnBetaAlpha, 0, 0};
                shards[&lw.gdn.conv1d] = {TpShardKind::GdnConv, 0, 0};
                shards[&lw.gdn.dt_bias] = {TpShardKind::GdnVec, 0, 0};
                shards[&lw.gdn.a] = {TpShardKind::GdnVec, 0, 0};
                shards[&lw.gdn.out] = {TpShardKind::GdnOut, 0, 0};
            } else {
                const int64_t bs = quant_info(lw.qsa.out.tensor->type)->block_elems;
                if (local_q_dim % bs != 0)
                    return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                      lw.qsa.out.tensor->name, local_q_dim, bs);
                shards[&lw.qsa.q] = {TpShardKind::RowRange, int64_t(tp_rank) * 2 * local_q_dim, 2 * local_q_dim};
                shards[&lw.qsa.k] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
                shards[&lw.qsa.v] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
                shards[&lw.qsa.out] = {TpShardKind::ColRange, int64_t(tp_rank) * local_q_dim, local_q_dim};
            }
            const int64_t sbs = quant_info(lw.ffn.shared_down.tensor->type)->block_elems;
            if (local_shared % sbs != 0)
                return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                  lw.ffn.shared_down.tensor->name, local_shared, sbs);
            shards[&lw.ffn.shared_gate] = {TpShardKind::RowRange, int64_t(tp_rank) * local_shared, local_shared};
            shards[&lw.ffn.shared_up] = {TpShardKind::RowRange, int64_t(tp_rank) * local_shared, local_shared};
            shards[&lw.ffn.shared_down] = {TpShardKind::ColRange, int64_t(tp_rank) * local_shared, local_shared};
        }
        if (impl->weights.has_mtp) {
            const LayerWeights& lw = impl->weights.mtp.layer;
            const int64_t bs = quant_info(lw.qsa.out.tensor->type)->block_elems;
            if (local_q_dim % bs != 0)
                return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                  lw.qsa.out.tensor->name, local_q_dim, bs);
            shards[&lw.qsa.q] = {TpShardKind::RowRange, int64_t(tp_rank) * 2 * local_q_dim, 2 * local_q_dim};
            shards[&lw.qsa.k] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
            shards[&lw.qsa.v] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
            shards[&lw.qsa.out] = {TpShardKind::ColRange, int64_t(tp_rank) * local_q_dim, local_q_dim};
            const int64_t sbs = quant_info(lw.ffn.shared_down.tensor->type)->block_elems;
            if (local_shared % sbs != 0)
                return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                  lw.ffn.shared_down.tensor->name, local_shared, sbs);
            shards[&lw.ffn.shared_gate] = {TpShardKind::RowRange, int64_t(tp_rank) * local_shared, local_shared};
            shards[&lw.ffn.shared_up] = {TpShardKind::RowRange, int64_t(tp_rank) * local_shared, local_shared};
            shards[&lw.ffn.shared_down] = {TpShardKind::ColRange, int64_t(tp_rank) * local_shared, local_shared};
        }
    }

    const int64_t fk = c.ssm_n_k_head;
    const int64_t fv = c.ssm_n_v_head;
    const int64_t lk = fk / tp_size;
    const int64_t lv = fv / tp_size;
    const int64_t v_per_k = fk > 0 ? fv / fk : 1;
    const int64_t sd = c.ssm_state;

    // Determine sharded dimensions and byte sizes for every dense weight.
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> byte_sizes;
    offsets.reserve(dense.size());
    byte_sizes.reserve(dense.size());
    uint64_t total = 0;
    uint64_t tensor_bytes = 0;
    for (DenseWeight* w : dense) {
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        int64_t n_in = w->tensor->ne[0];
        int64_t n_out = w->tensor->ne[1];
        switch (sh.kind) {
        case TpShardKind::Full:
            break;
        case TpShardKind::RowRange:
            n_out = sh.count;
            break;
        case TpShardKind::ColRange:
            n_in = sh.count;
            break;
        case TpShardKind::GdnQkvz:
            n_out = 2 * lk * sd + 2 * lv * sd;
            break;
        case TpShardKind::GdnConv:
            n_out = 2 * lk * sd + lv * sd;
            break;
        case TpShardKind::GdnBetaAlpha:
            n_out = 2 * lv;
            break;
        case TpShardKind::GdnVec:
            n_in = lv;
            break;
        case TpShardKind::GdnOut:
            n_in = lv * sd;
            break;
        }
        w->n_in = n_in;
        w->n_out = n_out;
        const uint64_t nb = row_bytes(*quant_info(w->tensor->type), n_in) * uint64_t(n_out);
        total = (total + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
        offsets.push_back(total);
        byte_sizes.push_back(nb);
        total += nb;
        tensor_bytes += nb;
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
    if (impl->weights.has_mtp) {
        const FfnWeights& f = impl->weights.mtp.layer.ffn;
        if (offset_of(f.shared_scale) != offset_of(f.router) + f.router.tensor->bytes)
            return make_error("'{}' does not directly follow '{}' in VRAM, so they can't be one matmul",
                              f.shared_scale.tensor->name, f.router.tensor->name);
    }

    auto arena = gpu::DeviceBuffer::create(device, total);
    if (!arena)
        return make_error("dense weights need {:.2f} GiB of VRAM on device {}: {}", gib(total), device,
                          arena.error().message);
    impl->arena.emplace(std::move(arena).value());

    // Straight from the mmap for full/contiguous row shards; strided/tiled shards stage through a host buffer.
    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    auto* base = static_cast<std::byte*>(impl->arena->data());
    std::vector<std::vector<std::byte>> staged;
    for (size_t i = 0; i < dense.size(); ++i) {
        DenseWeight* w = dense[i];
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        const auto* src = static_cast<const std::byte*>(w->tensor->data);
        const uint64_t full_rb = row_bytes(*quant_info(w->tensor->type), w->tensor->ne[0]);
        const uint64_t local_rb = row_bytes(*quant_info(w->tensor->type), w->n_in);
        std::byte* dst_dev = base + offsets[i];

        if (sh.kind == TpShardKind::Full) {
            gpu::copy_async(dst_dev, src, byte_sizes[i], stream);
        } else if (sh.kind == TpShardKind::RowRange) {
            gpu::copy_async(dst_dev, src + uint64_t(sh.start) * full_rb, byte_sizes[i], stream);
        } else {
            auto& buf = staged.emplace_back(byte_sizes[i]);
            std::byte* dst = buf.data();
            if (sh.kind == TpShardKind::ColRange) {
                const uint64_t col_off = row_bytes(*quant_info(w->tensor->type), sh.start);
                for (int64_t r = 0; r < w->n_out; ++r)
                    std::memcpy(dst + uint64_t(r) * local_rb, src + uint64_t(r) * full_rb + col_off, local_rb);
            } else if (sh.kind == TpShardKind::GdnQkvz || sh.kind == TpShardKind::GdnConv) {
                const uint64_t k_bytes = uint64_t(lk * sd) * full_rb;
                const uint64_t v_bytes = uint64_t(lv * sd) * full_rb;
                std::memcpy(dst, src + uint64_t(int64_t(tp_rank) * lk * sd) * full_rb, k_bytes);
                std::memcpy(dst + k_bytes, src + uint64_t((fk + int64_t(tp_rank) * lk) * sd) * full_rb, k_bytes);
                copy_tiled_rows(dst + 2 * k_bytes, src, full_rb, 2 * fk * sd, fk, lk, v_per_k, sd, tp_rank);
                if (sh.kind == TpShardKind::GdnQkvz) {
                    copy_tiled_rows(dst + 2 * k_bytes + v_bytes, src, full_rb, 2 * fk * sd + fv * sd, fk, lk, v_per_k,
                                    sd, tp_rank);
                }
            } else if (sh.kind == TpShardKind::GdnBetaAlpha) {
                const uint64_t seg_b = uint64_t(lv) * full_rb;
                copy_tiled_rows(dst, src, full_rb, 0, fk, lk, v_per_k, 1, tp_rank);
                copy_tiled_rows(dst + seg_b, src, full_rb, fv, fk, lk, v_per_k, 1, tp_rank);
            } else if (sh.kind == TpShardKind::GdnVec) {
                copy_tiled_rows(dst, src, sizeof(float), 0, fk, lk, v_per_k, 1, tp_rank);
            } else if (sh.kind == TpShardKind::GdnOut) {
                const uint64_t tile_b = row_bytes(*quant_info(w->tensor->type), lk * sd);
                for (int64_t r = 0; r < w->n_out; ++r) {
                    const std::byte* srow = src + uint64_t(r) * full_rb;
                    std::byte* drow = dst + uint64_t(r) * local_rb;
                    for (int64_t t = 0; t < v_per_k; ++t) {
                        const uint64_t src_off =
                            row_bytes(*quant_info(w->tensor->type), (t * fk + int64_t(tp_rank) * lk) * sd);
                        std::memcpy(drow + uint64_t(t) * tile_b, srow + src_off, tile_b);
                    }
                }
            }
            gpu::copy_async(dst_dev, dst, byte_sizes[i], stream);
        }
        w->data = dst_dev;
    }
    stream.sync();
    const double upload_ms = upload.elapsed_ms();

    // The tower runs on rank 0 only; rank 1's VRAM stays with the expert cache.
    if (model.has_mmproj() && tp_rank == 0) {
        AM_TRY(vision::Model projector, vision::Model::load(model, device));
        impl->vision.emplace(std::move(projector));
    }

    // Update impl->config to this rank's local dimensions so KV, StateSlots, and step buffers follow automatically.
    if (tp_size > 1) {
        impl->config.n_head /= tp_size;
        impl->config.n_head_kv /= tp_size;
        impl->config.ssm_n_k_head /= tp_size;
        impl->config.ssm_n_v_head /= tp_size;
        impl->config.ssm_inner /= tp_size;
        impl->config.shared_ffn /= tp_size;
        impl->config.expert_ffn /= tp_size;
    }

    const Qwen4Config& lc = impl->config;
    const auto n_qsa = std::ranges::count(lc.layers, MixerKind::Qsa, &LayerConfig::mixer);
    const auto n_ple = std::ranges::count(lc.layers, true, &LayerConfig::ple);
    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    if (tp_rank == 0) {
        const char* mtp_str = impl->weights.has_mtp ? " + MTP" : (lc.has_mtp ? " + MTP (not loaded)" : "");
        log_info("model: qwen4exp, {} layers ({} GDN, {} QSA, {} PLE){}, {} x {} residual streams, low rank {}, vocab {}",
                 lc.n_layer, lc.n_layer - n_qsa, n_qsa, n_ple, mtp_str, lc.hc_count, lc.n_embd, lc.hc_rank, lc.n_vocab);
        if (impl->vision) {
            const vision::Model& v = *impl->vision;
            log_info("model: vision projector {}, {}, {} blocks, hidden {}, {}, {:.2f} GiB", v.path(),
                     v.config().projector_type, v.config().block_count, v.config().hidden, v.type_summary(),
                     gib(v.weight_bytes()));
        }
    }
    log_info("model{}: {} routed experts (top {}, local width {}), shared width {}, QSA {}/{} heads x {}, GDN {}/{} "
             "heads x {}",
             tp_tag, lc.n_expert, lc.n_expert_used, lc.expert_ffn, lc.shared_ffn, lc.n_head, lc.n_head_kv,
             lc.head_dim, lc.ssm_n_v_head, lc.ssm_n_k_head, lc.ssm_state);
    log_info("model{}: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", tp_tag, gib(tensor_bytes), device,
             upload_ms, double(tensor_bytes) / (upload_ms * 1e6));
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

bool Qwen4::has_mtp() const {
    return impl_->weights.has_mtp;
}

std::span<const MoeLayerDesc> Qwen4::moe_layers() const {
    return impl_->weights.moe;
}

size_t Qwen4::dense_bytes() const {
    return impl_->arena->bytes() + (impl_->vision ? impl_->vision->vram_bytes() : 0) + impl_->tap_bytes();
}

bool Qwen4::has_vision() const {
    return impl_->vision.has_value();
}

const vision::Model* Qwen4::vision() const {
    return impl_->vision ? &*impl_->vision : nullptr;
}

Result<const float*> Qwen4::encode_image(const vision::Preprocessed& image, cudaStream_t stream) {
    if (!impl_->vision)
        return make_error("encode_image: no vision projector is loaded on this rank");
    return impl_->vision->encode(image, stream);
}

Result<const float*> Qwen4::encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream) {
    if (image.image_tokens() <= 0)
        return make_error("encode_image_copy: image has an empty token grid");
    AM_TRY(const float* embeddings, encode_image(image, stream));
    const size_t n = size_t(image.image_tokens()) * size_t(impl_->config.n_embd);
    gpu::copy_async(dst, embeddings, n * sizeof(float), stream);
    // The next encode overwrites the tower's single pinned image/position staging buffer; wait until this step's
    // host-to-device copy has read it.
    gpu::sync_stream(stream);
    return dst;
}

Status Qwen4::enable_dflash_taps(std::span<const int32_t> layers, int window) {
    Impl& m = *impl_;
    if (window <= 0)
        return make_error("Qwen4::enable_dflash_taps: window {} must be positive", window);
    if (layers.empty())
        return make_error("Qwen4::enable_dflash_taps: no tapped layers");
    int32_t prev = -1;
    for (int32_t il : layers) {
        if (il < 0 || il >= m.config.n_layer)
            return make_error("Qwen4::enable_dflash_taps: layer {} is outside [0, {})", il, m.config.n_layer);
        if (il <= prev)
            return make_error("Qwen4::enable_dflash_taps: layers must be strictly increasing ({} after {})", il, prev);
        prev = il;
    }
    if (m.scratch.device || m.scratch.limits.max_tokens != 0)
        return make_error("Qwen4::enable_dflash_taps: call it before reserve()");
    m.tap_layers.assign(layers.begin(), layers.end());
    m.tap_of_layer.assign(size_t(m.config.n_layer), -1);
    for (size_t k = 0; k < m.tap_layers.size(); ++k)
        m.tap_of_layer[size_t(m.tap_layers[k])] = int(k);
    m.tap_window = window;
    m.tap_buf.reset();
    if (m.tp_rank == 0) {
        const uint64_t elems = uint64_t(window) * uint64_t(m.tap_layers.size()) * uint64_t(m.config.n_embd);
        if (elems > SIZE_MAX / sizeof(float))
            return make_error("Qwen4::enable_dflash_taps: {} x {} x {} floats overflow", window, m.tap_layers.size(),
                              m.config.n_embd);
        AM_TRY(gpu::DeviceBuffer tap, gpu::DeviceBuffer::create(m.device, size_t(elems) * sizeof(float)));
        m.tap_buf.emplace(std::move(tap));
        log_info("dflash taps: {} layers x {} rows x {}, {:.1f} MiB on rank 0", m.tap_layers.size(), window,
                 m.config.n_embd, double(m.tap_bytes()) / (1024.0 * 1024.0));
    }
    return {};
}

const float* Qwen4::dflash_taps() const {
    return impl_->tap_buf ? static_cast<const float*>(impl_->tap_buf->data()) : nullptr;
}

size_t Qwen4::dflash_bytes() const {
    return impl_->tap_bytes();
}

void Qwen4::embed_tokens(const int32_t* ids_dev, float* out, int n_tokens, cudaStream_t stream) const {
    if (ids_dev == nullptr || out == nullptr || n_tokens <= 0)
        return;
    gpu::set_device(impl_->device);
    const Qwen4Config& c = impl_->config;
    const DenseWeight& e = impl_->weights.global.token_embd;
    const uint64_t row_b = row_bytes(*quant_info(e.tensor->type), c.n_embd);
    kernels::get_rows(e.tensor->type, e.data, row_b, c.n_embd, ids_dev, n_tokens, out, stream);
}

Result<const float*> Qwen4::project_logits(const float* h, int n_tokens, const ModelRuntime& rt,
                                           cudaStream_t stream) {
    Impl& m = *impl_;
    gpu::set_device(m.device);
    if (n_tokens <= 0)
        return make_error("Qwen4::project_logits: {} rows", n_tokens);
    if (m.scratch.limits.max_tokens == 0)
        return make_error("Qwen4::project_logits: reserve() was not called");
    if (n_tokens > m.scratch.limits.max_logit_rows)
        return make_error("Qwen4::project_logits: {} rows exceed the {} reserved logit rows", n_tokens,
                          m.scratch.limits.max_logit_rows);
    const Qwen4Config& c = m.config;
    const DenseWeight& out = m.weights.global.output;
    const kernels::Workspace ws{m.scratch.b.ws, m.scratch.b.ws_bytes};

    if (m.tp_size == 1) {
        if (m.scratch.b.logits == nullptr)
            return make_error("Qwen4::project_logits: no full logits buffer was reserved");
        kernels::matmul(out.view(), h, m.scratch.b.logits, n_tokens, ws, stream);
        return static_cast<const float*>(m.scratch.b.logits);
    }

    if (rt.tp == nullptr)
        return make_error("Qwen4::project_logits: TP=2 needs rt.tp");
    if (m.scratch.b.local_logits == nullptr)
        return make_error("Qwen4::project_logits: no local logits buffer was reserved");
    if (m.tp_rank == 0 && (m.scratch.b.logits == nullptr || rt.tp->rank0_logits() == nullptr ||
                           static_cast<float*>(m.scratch.b.logits) != rt.tp->rank0_logits()))
        return make_error("Qwen4::project_logits: TpComm does not write rank 0's logits buffer");
    AM_TRY(const float* local_h,
           rt.tp->share_hidden_f32(m.tp_rank, h, int64_t(n_tokens) * c.n_embd, stream));
    kernels::matmul(out.view(), local_h, m.scratch.b.local_logits, n_tokens, ws, stream);
    rt.tp->gather_logits_f32(m.tp_rank, m.scratch.b.local_logits, n_tokens, m.local_vocab, m.vocab_offset, c.n_vocab,
                             stream);
    // The gather leaves rank 1's slice in rank 0's buffer behind a stream-side wait; rank 0 cannot host-sync here
    // because rank 1's call is enqueued next by the same host thread. The caller syncs after driving both ranks.
    return m.tp_rank == 0 ? static_cast<const float*>(m.scratch.b.logits)
                          : static_cast<const float*>(m.scratch.b.local_logits);
}

float* Qwen4::logits_ptr() const {
    return impl_->scratch.b.logits;
}

void* Qwen4::ple_raw_ptr() const {
    return impl_->scratch.b.ple_raw;
}

const float* Qwen4::residual_ptr() const {
    return impl_->last_residual_dev;
}

const float* Qwen4::decode_residual_ptr() const {
    return impl_->scratch.b.residual;
}

uint64_t Qwen4::pipelined_steps_for_test() const {
    return impl_->scratch.pipelined_steps;
}

size_t Qwen4::step_bytes(const StepLimits& limits) const {
    if (!check_limits(limits).ok())
        return SIZE_MAX;
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, limits);
    auto sizes =
        layout_step_buffers(impl_->config, limits, max_pages_of(limits), ple_row_bytes_of(impl_->weights), ws, nullptr,
                            nullptr, b, -1, impl_->tp_rank, impl_->tp_size, impl_->local_vocab, false,
                            impl_->weights.has_mtp);
    return sizes ? sizes.value().first : SIZE_MAX;
}

size_t Qwen4::prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split) const {
    if (chunk_bytes == 0 || !check_limits(limits).ok())
        return SIZE_MAX;
    StepLimits cur = limits;
    size_t shared_residual_bytes = 0;
    if (split) {
        if (cur.max_tokens < 2 || cur.max_tokens % 2 != 0)
            return SIZE_MAX;
        const size_t hc_dim = size_t(impl_->config.hc_count) * size_t(impl_->config.n_embd);
        shared_residual_bytes =
            align_up(size_t(limits.max_tokens) * hc_dim * sizeof(float), kScratchAlign); // both halves, contiguous
        cur.max_tokens /= 2;
    }
    StepBuffers b;
    const size_t ws = compute_step_ws(impl_->config, impl_->weights, cur);
    auto sizes = layout_step_buffers(impl_->config, cur, max_pages_of(limits), ple_row_bytes_of(impl_->weights), ws,
                                     nullptr, nullptr, b, /*ple_iota_tokens=*/0, impl_->tp_rank, impl_->tp_size,
                                     impl_->local_vocab, /*reuse_fixed_logits=*/true, impl_->weights.has_mtp, split);
    if (!sizes)
        return SIZE_MAX;
    size_t bytes = sizes.value().first;
    if (split) {
        if (bytes > (SIZE_MAX - shared_residual_bytes) / 2)
            return SIZE_MAX;
        bytes = shared_residual_bytes + 2 * bytes;
    }
    return bytes == 0 ? 0 : (bytes - 1) / chunk_bytes + 1;
}

size_t Qwen4::prefill_chunks_for(int max_tokens, bool split) const {
    const StepScratch& s = impl_->scratch;
    if (max_tokens < 0)
        return SIZE_MAX;
    if (max_tokens <= s.limits.max_tokens)
        return 0;
    if (s.prefill_max_limits.max_tokens == 0 || max_tokens > s.prefill_max_limits.max_tokens ||
        s.prefill_chunk_bytes == 0)
        return SIZE_MAX;
    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = max_tokens;
    return prefill_chunks_for(cur, s.prefill_chunk_bytes, split);
}

size_t Qwen4::mapped_prefill_bytes() const {
    return impl_->scratch.prefill_device ? impl_->scratch.prefill_device->mapped_bytes() : 0;
}

int64_t Qwen4::prefill_step_capacity() const {
    const StepScratch& s = impl_->scratch;
    return std::max<int64_t>(s.limits.max_tokens, s.prefill_split_tokens > 0 ? s.prefill_split_tokens
                                                                               : s.prefill_mapped_tokens);
}

bool Qwen4::pipeline_capable(int64_t n, int64_t min_tokens) const {
    const Impl& m = *impl_;
    // Legality and profitability only. Two equal contiguous halves need an even token count and TP=2 (the second
    // stream and communicator); `min_tokens` is the chunk length at which the first chunk's fill and the last
    // chunk's drain are known to be paid for by the hidden reduces. Which kernel launch decompositions differ
    // between the two halves is a quality question measured against KLD, not a scheduling gate.
    return m.tp_size == 2 && n > 0 && n % 2 == 0 && n >= min_tokens;
}

size_t Qwen4::fixed_step_bytes() const {
    return impl_->scratch.device ? impl_->scratch.device->bytes() : 0;
}

void Qwen4::release_elastic() {
    StepScratch& s = impl_->scratch;
    if (s.host_staging_pending) {
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_split_tokens = 0;
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
}

Status Qwen4::reserve(const StepLimits& limits) {
    AM_CHECK(check_limits(limits));
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    if (s.host_staging_pending) { // the old buffers may still be in use
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }
    const int64_t max_pages = max_pages_of(limits);
    const uint64_t ple_row_bytes = ple_row_bytes_of(m.weights);
    const size_t ws = compute_step_ws(m.config, m.weights, limits);
    StepBuffers b;
    AM_TRY(const auto sizes, layout_step_buffers(m.config, limits, max_pages, ple_row_bytes, ws, nullptr, nullptr, b,
                                                 -1, m.tp_rank, m.tp_size, m.local_vocab, false, m.weights.has_mtp));

    // Free the old reservation first, so the two never coexist.
    s.limits = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_split_tokens = 0;
    s.device.reset();
    s.host.reset();
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(sizes.second));
    AM_CHECK(layout_step_buffers(m.config, limits, max_pages, ple_row_bytes, ws, static_cast<std::byte*>(dev.data()),
                                 static_cast<std::byte*>(host.host()), b, -1, m.tp_rank, m.tp_size, m.local_vocab,
                                 false, m.weights.has_mtp));
    if (b.ple_iota != nullptr) {
        std::vector<int32_t> iota(size_t(limits.max_tokens) * size_t(m.config.ple_n_heads()));
        std::iota(iota.begin(), iota.end(), 0);
        AM_TRY(const gpu::Stream stream, gpu::Stream::create(m.device));
        gpu::copy_async(b.ple_iota, iota.data(), iota.size() * sizeof(int32_t), stream);
        stream.sync();
    }
    if (!s.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.host_staging_done.emplace(std::move(ev));
    }
    s.device.emplace(std::move(dev));
    s.host.emplace(std::move(host));
    s.b = b;
    s.max_pages = max_pages;
    s.ple_row_bytes = ple_row_bytes;
    s.ple_row_ids.reserve(size_t(limits.max_tokens) * size_t(m.config.ple_n_heads()));
    s.limits = limits;
    return {};
}

Status Qwen4::reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                              const StepLimits& max_prefill_limits) {
    AM_CHECK(check_limits(decode_limits));
    AM_CHECK(check_limits(max_prefill_limits));
    if (decode_limits.page_tokens != max_prefill_limits.page_tokens)
        return make_error("Qwen4::reserve_elastic: decode page_tokens ({}) != prefill page_tokens ({})",
                          decode_limits.page_tokens, max_prefill_limits.page_tokens);
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    gpu::set_device(m.device);
    if (s.host_staging_pending) {
        s.host_staging_done->sync();
        s.host_staging_pending = false;
    }

    const int64_t max_pages = std::max(max_pages_of(decode_limits), max_pages_of(max_prefill_limits));
    const uint64_t ple_row_bytes = ple_row_bytes_of(m.weights);
    const int64_t max_tok = std::max(decode_limits.max_tokens, max_prefill_limits.max_tokens);
    const bool reuse_pf_logits = max_prefill_limits.max_logit_rows <= decode_limits.max_logit_rows;
    const size_t dec_ws = compute_step_ws(m.config, m.weights, decode_limits);
    StepBuffers dec_b;
    AM_TRY(const auto dec_sizes,
           layout_step_buffers(m.config, decode_limits, max_pages, ple_row_bytes, dec_ws, nullptr, nullptr, dec_b,
                               /*ple_iota_tokens=*/max_tok, m.tp_rank, m.tp_size, m.local_vocab, false,
                               m.weights.has_mtp));

    size_t prefill_va_bytes = 0;
    size_t prefill_host_bytes = 0;
    size_t split_meta_bytes = 0;
    if (max_prefill_limits.max_tokens > decode_limits.max_tokens) {
        const size_t pf_ws = compute_step_ws(m.config, m.weights, max_prefill_limits);
        StepBuffers pf_b;
        AM_TRY(const auto pf_sizes,
               layout_step_buffers(m.config, max_prefill_limits, max_pages, ple_row_bytes, pf_ws, nullptr, nullptr,
                                   pf_b, /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                   m.weights.has_mtp));
        prefill_va_bytes = pf_sizes.first;
        prefill_host_bytes = pf_sizes.second;
        // The two-chunk pipeline maps two half-size buffer sets and one chunk-wide residual instead of one full-size
        // set, so `--spec mtp` can read the whole chunk's residual contiguously in after_prefill.
        if (m.tp_size == 2 && max_prefill_limits.max_tokens >= 256) {
            StepLimits half = max_prefill_limits;
            half.max_tokens /= 2;
            const size_t hc_dim = size_t(m.config.hc_count) * size_t(m.config.n_embd);
            const size_t shared_residual =
                align_up(size_t(max_prefill_limits.max_tokens) * hc_dim * sizeof(float), kScratchAlign);
            const size_t half_ws = compute_step_ws(m.config, m.weights, half);
            StepBuffers hb;
            AM_TRY(const auto half_sizes,
                   layout_step_buffers(m.config, half, max_pages, ple_row_bytes, half_ws, nullptr, nullptr, hb,
                                       /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                       m.weights.has_mtp, /*omit_residual=*/true));
            const size_t split_va =
                shared_residual + align_up(half_sizes.first, kScratchAlign) + align_up(half_sizes.first, kScratchAlign);
            prefill_va_bytes = std::max(prefill_va_bytes, split_va);
            int32_t *a, *b2, *c2, *d2, *e2, *f2, *g2;
            split_meta_bytes =
                layout_meta(nullptr, half.max_tokens, half.max_seqs, max_pages, &a, &b2, &c2, &d2, &e2, &f2, &g2);
        }
    }

    const size_t host_bytes = std::max(dec_sizes.second, prefill_host_bytes);

    s.limits = {};
    s.prefill_max_limits = {};
    s.prefill_mapped_tokens = 0;
    s.prefill_chunk_bytes = 0;
    s.prefill_device.reset();
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_split_tokens = 0;
    s.device.reset();
    s.host.reset();

    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(m.device, dec_sizes.first));
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    AM_CHECK(layout_step_buffers(m.config, decode_limits, max_pages, ple_row_bytes, dec_ws,
                                 static_cast<std::byte*>(dev.data()), static_cast<std::byte*>(host.host()), dec_b,
                                 /*ple_iota_tokens=*/max_tok, m.tp_rank, m.tp_size, m.local_vocab, false,
                                 m.weights.has_mtp));
    // Re-carve host pointers so meta_host and ple_raw cover the larger of decode and prefill staging.
    {
        const size_t max_meta = std::max(dec_b.meta_bytes, [&]() {
            int32_t *a, *b2, *c2, *d2, *e2, *f2, *g2;
            return layout_meta(nullptr, max_prefill_limits.max_tokens, max_prefill_limits.max_seqs, max_pages, &a,
                               &b2, &c2, &d2, &e2, &f2, &g2);
        }());
        Carver ch(static_cast<std::byte*>(host.host()));
        dec_b.meta_host = static_cast<std::byte*>(ch.take_bytes(max_meta));
        const bool has_ple = std::ranges::any_of(m.config.layers, &LayerConfig::ple);
        size_t raw_bytes = 0;
        if (has_ple &&
            __builtin_mul_overflow(size_t(max_tok) * size_t(m.config.ple_n_heads()), size_t(ple_row_bytes), &raw_bytes))
            return make_error("Qwen4::reserve_elastic: PLE host staging overflows");
        dec_b.ple_raw = has_ple ? ch.take_bytes(raw_bytes) : nullptr;
        if (ch.failed())
            return make_error("Qwen4::reserve_elastic: host staging overflows");
        if (ch.used() > host.bytes()) {
            // Reallocate host staging to exact combined size if decode had more seqs and prefill had more tokens.
            AM_TRY(host, gpu::PinnedBuffer::create(ch.used()));
            Carver ch2(static_cast<std::byte*>(host.host()));
            dec_b.meta_host = static_cast<std::byte*>(ch2.take_bytes(max_meta));
            dec_b.ple_raw = has_ple ? ch2.take_bytes(raw_bytes) : nullptr;
            if (ch2.failed())
                return make_error("Qwen4::reserve_elastic: host staging overflows");
        }
    }
    if (dec_b.ple_iota != nullptr) {
        std::vector<int32_t> iota(size_t(max_tok) * size_t(m.config.ple_n_heads()));
        std::iota(iota.begin(), iota.end(), 0);
        AM_TRY(const gpu::Stream stream, gpu::Stream::create(m.device));
        gpu::copy_async(dec_b.ple_iota, iota.data(), iota.size() * sizeof(int32_t), stream);
        stream.sync();
    }
    if (prefill_va_bytes > 0) {
        AM_TRY(gpu::VirtualBuffer vb, gpu::VirtualBuffer::reserve(pool, prefill_va_bytes, {m.device}));
        s.prefill_device.emplace(std::move(vb));
    }
    if (!s.host_staging_done) {
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.host_staging_done.emplace(std::move(ev));
    }
    s.device.emplace(std::move(dev));
    s.host.emplace(std::move(host));
    s.b = dec_b;
    s.max_pages = max_pages;
    s.ple_row_bytes = ple_row_bytes;
    s.ple_row_ids.reserve(size_t(max_tok) * size_t(m.config.ple_n_heads()));
    s.limits = decode_limits;
    s.prefill_max_limits = max_prefill_limits;
    s.prefill_mapped_tokens = 0;
    s.prefill_split_tokens = 0;
    s.prefill_b = {};
    s.prefill_split = {};
    s.prefill_chunk_bytes = pool.chunk_bytes();
    if (m.tp_size == 2) {
        if (split_meta_bytes > 0) {
            AM_TRY(gpu::PinnedBuffer meta, gpu::PinnedBuffer::create(2 * split_meta_bytes));
            s.pipeline_meta_host.emplace(std::move(meta));
        }
        s.layer_events.clear();
        s.layer_events.reserve(size_t(m.config.n_layer));
        for (int i = 0; i < m.config.n_layer; ++i) {
            AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
            s.layer_events.emplace_back(std::move(ev));
        }
        AM_TRY(gpu::Event ev, gpu::Event::create(m.device, /*timing=*/false));
        s.pipeline_done.emplace(std::move(ev));
    }
    return {};
}

Status Qwen4::resize_prefill(int max_tokens, bool split) {
    Impl& m = *impl_;
    StepScratch& s = m.scratch;
    if (max_tokens < 0)
        return make_error("Qwen4::resize_prefill: max_tokens ({}) must be non-negative", max_tokens);
    if (split && (max_tokens % 2 != 0 || max_tokens < 2))
        return make_error("Qwen4::resize_prefill: split needs an even token count, got {}", max_tokens);
    if (max_tokens <= s.limits.max_tokens) {
        if (s.prefill_device && s.prefill_device->mapped_bytes() > 0)
            AM_CHECK(s.prefill_device->resize(0));
        s.prefill_mapped_tokens = 0;
        s.prefill_split_tokens = 0;
        s.prefill_b = {};
        s.prefill_split = {};
        return {};
    }
    if (!s.prefill_device || max_tokens > s.prefill_max_limits.max_tokens)
        return make_error("Qwen4::resize_prefill: max_tokens ({}) exceeds elastic limit ({})", max_tokens,
                          s.prefill_max_limits.max_tokens);
    const int half = split ? max_tokens / 2 : 0;
    if (max_tokens == s.prefill_mapped_tokens && (split ? half == s.prefill_split_tokens : s.prefill_split_tokens == 0))
        return {};

    StepLimits cur = s.prefill_max_limits;
    cur.max_tokens = split ? half : max_tokens;
    const bool reuse_pf_logits = cur.max_logit_rows <= s.limits.max_logit_rows;
    const size_t ws = compute_step_ws(m.config, m.weights, cur);
    const size_t hc_dim = size_t(m.config.hc_count) * size_t(m.config.n_embd);
    // The two halves share one contiguous [max_tokens, hc, n_embd] residual so MTP's after_prefill can read the whole
    // chunk unchanged. Each half writes its own range; the residual is not carved inside the half layouts.
    const size_t shared_residual = split ? align_up(size_t(max_tokens) * hc_dim * sizeof(float), kScratchAlign) : 0;
    StepBuffers a;
    StepBuffers b;
    AM_TRY(const auto sizes_a, layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, nullptr, nullptr, a,
                                                   /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab,
                                                   reuse_pf_logits, m.weights.has_mtp, /*omit_residual=*/split));
    size_t va_bytes = sizes_a.first;
    if (split) {
        AM_TRY(const auto sizes_b,
               layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, nullptr, nullptr, b,
                                   /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                   m.weights.has_mtp, /*omit_residual=*/true));
        va_bytes = shared_residual + align_up(sizes_a.first, kScratchAlign) + sizes_b.first;
    }
    AM_CHECK(s.prefill_device->resize(va_bytes));
    auto* base = static_cast<std::byte*>(s.prefill_device->data());
    std::byte* a_base = split ? base + shared_residual : base;
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, a_base, nullptr, a,
                                 /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                 m.weights.has_mtp, /*omit_residual=*/split));
    if (split)
        a.residual = reinterpret_cast<float*>(base);
    if (reuse_pf_logits)
        a.logits = s.b.logits;
    if (!split) {
        a.meta_host = s.b.meta_host;
        a.ple_raw = s.b.ple_raw;
        a.ple_iota = s.b.ple_iota;
        s.prefill_b = a;
        s.prefill_split = {};
        s.prefill_split_tokens = 0;
        s.prefill_mapped_tokens = max_tokens;
        return {};
    }

    std::byte* b_base = a_base + align_up(sizes_a.first, kScratchAlign);
    AM_CHECK(layout_step_buffers(m.config, cur, s.max_pages, s.ple_row_bytes, ws, b_base, nullptr, b,
                                 /*ple_iota_tokens=*/0, m.tp_rank, m.tp_size, m.local_vocab, reuse_pf_logits,
                                 m.weights.has_mtp, /*omit_residual=*/true));
    b.residual = a.residual + size_t(half) * hc_dim;
    if (reuse_pf_logits)
        b.logits = s.b.logits;
    if (!s.pipeline_meta_host)
        return make_error("Qwen4::resize_prefill: no pipeline metadata staging was reserved");
    auto* meta = static_cast<std::byte*>(s.pipeline_meta_host->host());
    const size_t meta_bytes = a.meta_bytes;
    if (s.pipeline_meta_host->bytes() < 2 * meta_bytes)
        return make_error("Qwen4::resize_prefill: pipeline metadata staging is too small");
    a.meta_host = meta;
    b.meta_host = meta + meta_bytes;
    a.ple_raw = s.b.ple_raw;
    b.ple_raw = s.b.ple_raw;
    if (s.b.ple_raw != nullptr) {
        const size_t half_ple = size_t(half) * size_t(m.config.ple_n_heads()) * size_t(s.ple_row_bytes);
        b.ple_raw = static_cast<std::byte*>(s.b.ple_raw) + half_ple;
    }
    a.ple_iota = s.b.ple_iota;
    b.ple_iota = s.b.ple_iota;
    s.prefill_split = {a, b};
    s.prefill_split_tokens = half;
    s.prefill_b = {};
    s.prefill_mapped_tokens = max_tokens;
    return {};
}

Result<const float*> Qwen4::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                    const char* dump_dir) {
    AM_TRY(const StepShape shape, prepare(plan, rt));
    auto logits = enqueue(shape, rt, stream, dump_dir);
    fence_staging(stream); // even after a failed enqueue: what it did enqueue may read the staging
    return logits;
}

Result<StepShape> Qwen4::prepare(const StepPlan& plan, const ModelRuntime& rt) {
    return impl_->stage(plan, &rt, /*need_logits=*/true);
}

Result<const float*> Qwen4::enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                    const char* dump_dir) {
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, /*need_logits=*/true));
    if (rt.moe == nullptr || rt.kv == nullptr || rt.states == nullptr)
        return make_error("Qwen4::forward: ModelRuntime requires non-null moe, kv, and states");
    gpu::set_device(impl_->device);
    if (s_ptr == nullptr) {
        // The full two-half pipeline shape: only the two-stream path can serve it.
        if (rt.stream_b == nullptr || rt.tp == nullptr || rt.tp_b == nullptr)
            return make_error("Qwen4::forward: the two-half prefill shape needs a second stream and TP=2 communicator");
        if (dump_dir != nullptr)
            return make_error("Qwen4::forward: activation dumps run the unpipelined schedule");
        return impl_->enqueue_pipelined(shape, rt, stream);
    }
    const StepBuffers& s = *s_ptr;
    const StepMeta meta = impl_->upload_meta(s, shape, stream);

    std::optional<ActivationDumper> dumper;
    if (dump_dir != nullptr) {
        int32_t *tok = nullptr, *cells = nullptr, *pos = nullptr, *pool = nullptr, *seq = nullptr, *slot = nullptr,
                *pt = nullptr;
        layout_meta(s.meta_host, meta.T, meta.n_seqs, meta.page_table_stride, &tok, &cells, &pos, &pool, &seq, &slot,
                    &pt);
        AM_TRY(ActivationDumper d, ActivationDumper::open(dump_dir, meta.T, std::span(tok, size_t(meta.T))));
        dumper.emplace(std::move(d));
    }
    ActivationDumper* dump_ptr = dumper ? &*dumper : nullptr;

    const Qwen4Config& c = impl_->config;
    const Qwen4Weights& w = impl_->weights;

    // 1. Token embeddings -> HC init
    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, meta.d_tokens,
                      meta.T, s.x, stream);
    if (!impl_->scratch.image_copies.empty()) {
        // Image tokens take the tower's embeddings instead of the token-embedding table rows, which were just
        // gathered for every cell (the image_pad ids only feed PLE hashing). Each copy stays on the device.
        if (dump_ptr != nullptr)
            dump_ptr->write_f32("model.input_embed_tokens", s.x, {c.n_embd, meta.T, 1, 1}, stream);
        for (const auto& copy : impl_->scratch.image_copies) {
            if (copy.dst_row < 0 || copy.dst_row + copy.n_rows > meta.T || copy.src_row < 0)
                return make_error("Qwen4::forward: image copy rows [{}, {}) -> [{}, {}) outside the step", copy.src_row,
                                  copy.src_row + copy.n_rows, copy.dst_row, copy.dst_row + copy.n_rows);
            gpu::copy_async(s.x + copy.dst_row * c.n_embd, copy.embeddings + copy.src_row * c.n_embd,
                            size_t(copy.n_rows * c.n_embd) * sizeof(float), stream);
        }
    }
    if (dump_ptr != nullptr)
        dump_ptr->write_f32("model.input_embed", s.x, {c.n_embd, meta.T, 1, 1}, stream);

    kernels::hc_init(s.x, s.residual, c.n_embd, c.hc_count, meta.T, stream);
    if (dump_ptr != nullptr)
        dump_ptr->write_f32("hc_init", s.residual, {c.n_embd, c.hc_count, meta.T, 1}, stream);

    // 2. Trunk layers 0 .. n_layer - 1 (start N+1 MoE layer prefetch for streamed prefills before layer 0)
    rt.moe->begin_prefill(meta.T, stream);
    const int64_t tap_keep = impl_->tap_buf ? std::min<int64_t>(meta.T, impl_->tap_window) : 0;
    bool have_pre_norm = false;
    int gdn_idx = 0;
    int qsa_idx = 0;
    int ple_idx = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerConfig& lc = c.layers[size_t(il)];
        const int tap =
            impl_->tap_buf && il < int(impl_->tap_of_layer.size()) ? impl_->tap_of_layer[size_t(il)] : -1;
        // run_layer captures the tap from its attention input (after this block's PLE and HC mix). A step longer than
        // the window keeps only its tail; the dump carries those rows.
        if (tap >= 0)
            impl_->pending_tap = {tap, tap_keep, 0};
        if (lc.ple) {
            impl_->run_ple(s, il, ple_idx, rt, meta, s.residual, stream, dump_ptr);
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

        impl_->run_layer(s, il, lc, w.layers[size_t(il)], gdn_idx, qsa_idx, rt, meta, s.residual, have_pre_norm,
                         next_gamma, stream, dump_ptr, nullptr, nullptr);
        if (tap >= 0 && dump_ptr != nullptr)
            AM_CHECK(dump_ptr->write_f32_strided(
                std::format("layer_inp-{}", il),
                static_cast<const float*>(impl_->tap_buf->data()) + int64_t(tap) * c.n_embd,
                int64_t(impl_->tap_dim()), {c.n_embd, tap_keep, 1, 1}, stream));
        have_pre_norm = next_gamma != nullptr;
        if (lc.mixer == MixerKind::Gdn)
            ++gdn_idx;
        else
            ++qsa_idx;
    }
    rt.moe->end_prefill(stream);
    impl_->last_residual_dev = s.residual;

    // 3. Final HC mix + LM head
    return impl_->run_head(s, meta, s.residual, have_pre_norm, w.global.output_hc_norm, w.global.output_hc_down,
                           w.global.output_hc_up, &rt, stream, dump_ptr);
}

void Qwen4::fence_staging(cudaStream_t stream) {
    StepScratch& s = impl_->scratch;
    if (!s.host_staging_done) // never reserved, so nothing was staged
        return;
    s.host_staging_done->record(stream);
    s.host_staging_pending = true;
}

Result<const float*> Qwen4::mtp_forward(const StepPlan& plan, const float* h_dev, const ModelRuntime& rt,
                                        cudaStream_t stream, bool need_logits, float* h_out_dev) {
    if (!impl_->weights.has_mtp)
        return make_error("Qwen4::mtp_forward: model was not loaded with MTP weights");
    if (h_dev == nullptr)
        return make_error("Qwen4::mtp_forward: h_dev is null");
    if (rt.moe == nullptr || rt.kv == nullptr || rt.states == nullptr)
        return make_error("Qwen4::mtp_forward: ModelRuntime requires non-null moe, kv, and states");

    AM_TRY(const StepShape shape, impl_->stage(plan, &rt, need_logits, /*skip_ple=*/true));
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, need_logits));
    if (s_ptr == nullptr)
        return make_error("Qwen4::mtp_forward: the two-half pipeline shape is not an MTP draft step");
    gpu::set_device(impl_->device);
    const StepBuffers& s = *s_ptr;
    const StepMeta meta = impl_->upload_meta(s, shape, stream);

    const Qwen4Config& c = impl_->config;
    const Qwen4Weights& w = impl_->weights;
    const MtpWeights& mtp = w.mtp;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const kernels::Workspace ws{s.ws, s.ws_bytes};

    // 1. Token embedding -> enorm; trunk/prev-draft residual -> hnorm; concat [e_norm ; h_norm] -> eh_proj
    const uint64_t embd_rb = row_bytes(*quant_info(w.global.token_embd.tensor->type), c.n_embd);
    kernels::get_rows(w.global.token_embd.tensor->type, w.global.token_embd.data, embd_rb, c.n_embd, meta.d_tokens, T,
                      s.x, stream);
    kernels::rms_norm(s.x, mtp.enorm.f32(), s.blk_out, T, c.n_embd, 1, c.rms_eps, stream);
    kernels::rms_norm(h_dev, mtp.hnorm.f32(), s.xn, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::mtp_concat_eh(s.blk_out, s.xn, s.mtp_eh, c.n_embd, hc, T, stream);
    kernels::matmul(mtp.eh_proj.view(), s.mtp_eh, s.residual, T * hc, ws, stream);

    // 2. Single MTP QSA + MoE layer (blk.<n_layer>, QSA slab index = n_trunk_qsa)
    int n_trunk_qsa = 0;
    for (const LayerConfig& lc : c.layers)
        n_trunk_qsa += lc.mixer == MixerKind::Qsa ? 1 : 0;
    const LayerConfig mtp_lc = mtp_layer_config();
    const float* next_gamma = need_logits ? mtp.hc_head_norm.f32() : nullptr;
    impl_->run_layer(s, c.n_layer, mtp_lc, mtp.layer, /*gdn_idx=*/0, n_trunk_qsa, rt, meta, s.residual,
                     /*have_pre_norm=*/false, next_gamma, stream, nullptr, nullptr, nullptr);

    if (h_out_dev != nullptr && h_out_dev != s.residual) {
        gpu::copy_async(h_out_dev, s.residual, size_t(T) * size_t(hc) * size_t(c.n_embd) * sizeof(float), stream);
    }

    const float* logits = nullptr;
    if (need_logits) {
        logits = impl_->run_head(s, meta, s.residual, /*have_pre_norm=*/true, mtp.hc_head_norm, mtp.hc_head_down,
                                 mtp.hc_head_up, &rt, stream, nullptr);
    }
    fence_staging(stream);
    return logits;
}

Status Qwen4::forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                     cudaStream_t stream, int32_t* router_ids_out, float* router_weights_out) {
    const Qwen4Config& c = impl_->config;
    if (layer < 0 || layer >= c.n_layer)
        return make_error("Qwen4::forward_layer_for_test: layer {} out of range [0, {})", layer, c.n_layer);
    if (residual_dev == nullptr)
        return make_error("Qwen4::forward_layer_for_test: residual_dev is null");

    AM_TRY(const StepShape shape, impl_->stage(plan, &rt, /*need_logits=*/false));
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, /*need_logits=*/false));
    if (s_ptr == nullptr)
        return make_error("Qwen4::forward_layer_for_test: the two-half pipeline shape is not a single-layer step");
    gpu::set_device(impl_->device);
    const StepMeta meta = impl_->upload_meta(*s_ptr, shape, stream);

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
        impl_->run_ple(*s_ptr, layer, ple_idx, rt, meta, residual_dev, stream, nullptr);

    impl_->run_layer(*s_ptr, layer, c.layers[size_t(layer)], impl_->weights.layers[size_t(layer)], gdn_idx, qsa_idx, rt,
                     meta, residual_dev, /*have_pre_norm=*/false, /*next_norm_gamma=*/nullptr, stream, nullptr,
                     router_ids_out, router_weights_out);
    fence_staging(stream);
    return {};
}

Result<const float*> Qwen4::forward_head_for_test(const StepPlan& plan, const float* residual_dev,
                                                  cudaStream_t stream) {
    if (residual_dev == nullptr)
        return make_error("Qwen4::forward_head_for_test: residual_dev is null");
    AM_TRY(const StepShape shape, impl_->stage(plan, nullptr, /*need_logits=*/true));
    AM_TRY(const StepBuffers* s_ptr, impl_->select_buffers(shape, /*need_logits=*/true));
    if (s_ptr == nullptr)
        return make_error("Qwen4::forward_head_for_test: the two-half pipeline shape is not a single-head step");
    gpu::set_device(impl_->device);
    const StepMeta meta = impl_->upload_meta(*s_ptr, shape, stream);
    const GlobalWeights& gw = impl_->weights.global;
    const float* logits =
        impl_->run_head(*s_ptr, meta, residual_dev, /*have_pre_norm=*/false, gw.output_hc_norm, gw.output_hc_down,
                        gw.output_hc_up, nullptr, stream, nullptr);
    fence_staging(stream);
    return logits;
}

} // namespace am
