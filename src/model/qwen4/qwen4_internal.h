#pragma once

#include "model/qwen4/qwen4.h"

#include "base/log.h"
#include "base/time.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dflash.h"
#include "kernels/arch/gdn.h"
#include "kernels/arch/hc.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/arch/ple.h"
#include "kernels/arch/qsa.h"
#include "kernels/rope.h"
#include "kernels/router.h"
#include "model/qwen4/ple_hash.h"
#include "model/qwen4/ple_io.h"
#include "model/qwen4/step_history.h"
#include "model/qwen4/vision/vision.h"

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

namespace qwen4_detail {

constexpr uint64_t kTensorAlign = 256; // every dense tensor starts 256-byte aligned in the arena
constexpr size_t kScratchAlign = 256;
// Prefill steps from this many tokens run gdn_prefill_recurrent (the token-serial recurrence); shorter ones keep
// gdn_recurrent, so decode and verify shapes never change. It is the smallest chunk gdn_chunked ever served.
constexpr int64_t kGdnPrefillTokens = 64;
// Sub-chunk cap for KV RAM tier block-cache resolution (decode/verify and medium prefills).
// Large prefills above kKvTierStageMinTokens stage one full layer's active pages into the contiguous KV slab.
constexpr int64_t kKvTierCachedStepMaxTokens = 16;
constexpr int64_t kKvTierStageMinTokens = 128;

inline double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

inline size_t align_up(size_t n, size_t align) {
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
    // The PLE rows the step reads (pinned host memory, possibly the peer rank's) and, when an async read fills them,
    // the doorbell value the first PLE layer waits for.
    const void* ple_src = nullptr;
    const gpu::Doorbell* ple_wait = nullptr;
    uint64_t ple_wait_seq = 0;
};

// Matmul workspaces cover every call with up to n_tokens tokens (kernels.h).

size_t compute_max_matmul_ws(const Qwen4Config& c, const Qwen4Weights& w, int64_t T);
size_t compute_step_ws(const Qwen4Config& c, const Qwen4Weights& w, const StepLimits& L);
size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, int32_t** tok, int32_t** cells,
                   int32_t** pos, int32_t** pool_pos, int32_t** seq, int32_t** slot, int32_t** pt);
Result<std::pair<size_t, size_t>> layout_step_buffers(const Qwen4Config& c, const StepLimits& L, int64_t max_pages,
                                                      uint64_t ple_row_bytes, size_t ws_bytes, std::byte* dev,
                                                      std::byte* host, StepBuffers& b, int64_t ple_iota_tokens = -1,
                                                      int tp_rank = 0, int tp_size = 1, int64_t local_vocab = 0,
                                                      bool reuse_fixed_logits = false, bool has_mtp = false,
                                                      bool omit_residual = false);
Status check_limits(const StepLimits& L);

inline int64_t max_pages_of(const StepLimits& L) {
    return (L.max_context + L.page_tokens - 1) / L.page_tokens;
}

inline PleHashConfig ple_hash_config(const Qwen4Config& c) {
    return {.ngram_size = c.ple_ngram,
            .heads_per_ngram = c.ple_heads_per_ngram,
            .eos_token_id = c.ple_eos_token,
            .multipliers = c.ple_multipliers,
            .head_vocab_sizes = c.ple_head_vocab,
            .head_offsets = c.ple_head_offsets};
}

inline uint64_t ple_row_bytes_of(const Qwen4Weights& w) {
    const TensorInfo* t = w.global.ple_table;
    return t != nullptr ? row_bytes(*quant_info(t->type), t->ne[0]) : 0;
}


} // namespace qwen4_detail

struct Qwen4::Impl {
    int device = 0;
    int tp_rank = 0;
    int tp_size = 1;
    int64_t local_vocab = 0;
    int64_t vocab_offset = 0;
    ModelSpec spec;
    Qwen4Config config;
    Qwen4Weights weights;
    std::optional<gpu::DeviceBuffer> arena;
    std::optional<vision::Model> vision;
    qwen4_detail::StepScratch scratch;
    // After scratch, so it goes first: its I/O workers write scratch's pinned staging. Rank 0 with PLE layers only.
    std::unique_ptr<qwen4_detail::PleIo> ple_io;
    const Impl* ple_peer = nullptr; // rank > 0: rank 0, whose PLE staging and read-ahead this rank reads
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

    Result<const qwen4_detail::StepBuffers*> select_buffers(const StepShape& shape, bool need_logits) const;
    Result<StepShape> stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits, bool skip_ple = false);
    // The rank whose PleIo serves this rank's PLE layers (itself on rank 0), null without one.
    const Impl* ple_owner() const {
        return ple_io ? this : (ple_peer != nullptr && ple_peer->ple_io ? ple_peer : nullptr);
    }
    Status check_staging_set(const StepShape& shape) const;
    // `step_seq`: the doorbell value an async PLE read of staging set 0 rings (0 = the rows are already there).
    qwen4_detail::StepMeta upload_meta(const qwen4_detail::StepBuffers& b, const StepShape& shape, uint64_t step_seq,
                                       cudaStream_t stream);
    Result<const float*> enqueue_pipelined(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream);
    void run_ple(const qwen4_detail::StepBuffers& b, int il, int ple_idx, const ModelRuntime& rt, const qwen4_detail::StepMeta& meta,
                 float* residual, cudaStream_t stream, qwen4_detail::ActivationDumper* dumper);
    void run_layer(const qwen4_detail::StepBuffers& b, int il, const LayerConfig& lc, const LayerWeights& lw, int gdn_idx,
                   int qsa_idx, const ModelRuntime& rt, const qwen4_detail::StepMeta& meta, float* residual, bool have_pre_norm,
                   const float* next_norm_gamma, cudaStream_t stream, qwen4_detail::ActivationDumper* dumper, int32_t* router_ids_out,
                   float* router_weights_out, int tier_stage_slot = 0, int tier_stage_slots = 1);
    const float* run_head(const qwen4_detail::StepBuffers& b, const qwen4_detail::StepMeta& meta, const float* residual, bool have_pre_norm,
                          const DenseWeight& hc_norm, const DenseWeight& hc_down, const DenseWeight& hc_up,
                          const ModelRuntime* rt, cudaStream_t stream, qwen4_detail::ActivationDumper* dumper);
};


} // namespace am
