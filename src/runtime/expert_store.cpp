#include "base/host_memory.h"
#include "base/log.h"
#include "base/parallel.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "runtime/moe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace am {

namespace {

constexpr uint64_t kBankAlign = 256; // every bank starts 256-byte aligned in the pinned buffer

double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

enum class BankSliceKind { Full, RowShard, GateUpShard, ColShard };

struct BankCopy {
    int layer = -1;
    int part = 0; // 0=gate, 1=up, 2=gate_up, 3=down
    const TensorInfo* src = nullptr;
    kernels::BankView* view = nullptr;
    uint64_t offset = 0;
    BankSliceKind kind = BankSliceKind::Full;
    int tp_rank = 0;
    int tp_size = 1;
    uint64_t tail = 0; // zeroed bytes after the last matrix (kernels::matmul_tail_bytes)
};

Status read_expert_matrix(std::byte* dst, const BankCopy& c, int64_t e, std::vector<std::byte>& mat_buf) {
    const uint64_t full_row_bytes = row_bytes(*quant_info(c.src->type), c.src->ne[0]);
    const uint64_t full_mat_bytes = full_row_bytes * uint64_t(c.src->ne[1]);
    if (c.kind == BankSliceKind::Full)
        return read_tensor_range(*c.src, uint64_t(e) * c.view->matrix_bytes, dst, c.view->matrix_bytes);
    if (c.kind == BankSliceKind::RowShard) {
        const uint64_t shard_bytes = c.view->matrix_bytes;
        const uint64_t row_off = uint64_t(c.tp_rank) * shard_bytes;
        return read_tensor_range(*c.src, uint64_t(e) * full_mat_bytes + row_off, dst, shard_bytes);
    }
    if (c.kind == BankSliceKind::GateUpShard) {
        const uint64_t half_full = full_mat_bytes / 2;
        const uint64_t half_shard = c.view->matrix_bytes / 2;
        const uint64_t off = uint64_t(c.tp_rank) * half_shard;
        const uint64_t base = uint64_t(e) * full_mat_bytes;
        AM_CHECK(read_tensor_range(*c.src, base + off, dst, half_shard));
        return read_tensor_range(*c.src, base + half_full + off, dst + half_shard, half_shard);
    }
    // ColShard: read the whole expert matrix in one sequential pread, then extract this rank's columns.
    mat_buf.resize(size_t(full_mat_bytes));
    AM_CHECK(read_tensor_range(*c.src, uint64_t(e) * full_mat_bytes, mat_buf.data(), size_t(full_mat_bytes)));
    const int64_t n_out = c.view->n_out;
    const uint64_t local_row = c.view->row_bytes;
    const uint64_t col_off = uint64_t(c.tp_rank) * local_row;
    const std::byte* s_mat = mat_buf.data();
    for (int64_t r = 0; r < n_out; ++r)
        std::memcpy(dst + uint64_t(r) * local_row, s_mat + uint64_t(r) * full_row_bytes + col_off, local_row);
    return {};
}

Status read_bank_slice(std::byte* dst, const BankCopy& c) {
    const int64_t n_exp = c.view->n_matrices;
    if (c.kind == BankSliceKind::Full) {
        AM_CHECK(read_tensor_range(*c.src, 0, dst, size_t(c.src->bytes)));
    } else {
        std::vector<std::byte> mat_buf;
        for (int64_t e = 0; e < n_exp; ++e)
            AM_CHECK(read_expert_matrix(dst + uint64_t(e) * c.view->matrix_bytes, c, e, mat_buf));
    }
    std::memset(dst + uint64_t(n_exp) * c.view->matrix_bytes, 0, c.tail);
    drop_tensor_cache(*c.src);
    return {};
}

} // namespace

struct ExpertStore::Impl {
    std::optional<gpu::PinnedBuffer> buffer;
    std::optional<gpu::PinnedBuffer> scale_buffer; // tiny pinned buffer for per-expert F32 scales/input_scales
    std::vector<std::optional<LayerBanks>> layers; // indexed by model layer
    std::vector<BankCopy> copies;
    size_t total_bytes = 0;
    size_t n_layers = 0;
    int tp_rank = 0;
    int tp_size = 1;
};

Result<ExpertStore> ExpertStore::describe(std::span<const MoeLayerDesc> layers, int tp_rank, int tp_size) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("ExpertStore: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    auto impl = std::make_unique<Impl>();
    impl->n_layers = layers.size();
    impl->tp_rank = tp_rank;
    impl->tp_size = tp_size;
    int max_layer = -1;
    for (const MoeLayerDesc& d : layers)
        max_layer = std::max(max_layer, d.layer);
    impl->layers.resize(size_t(max_layer + 1));

    // Lay the banks out back to back; the views get their data pointers if pin() is called.
    struct ScaleCopy {
        const TensorInfo* src = nullptr;
        int64_t n_expert = 0;
        uint64_t offset = 0;
        const float** dev_dst = nullptr;
        const float** host_dst = nullptr;
    };
    std::vector<ScaleCopy> scale_copies;
    uint64_t scale_total = 0;
    uint64_t total = 0;
    for (const MoeLayerDesc& d : layers) {
        if (d.layer < 0 || impl->layers[size_t(d.layer)])
            return make_error("ExpertStore: layer {} is described twice or is negative", d.layer);
        if (d.n_expert < 1)
            return make_error("ExpertStore: layer {} has invalid n_expert {}", d.layer, d.n_expert);
        if (d.top_k < 1 || d.top_k > d.n_expert)
            return make_error("ExpertStore: layer {} has invalid top_k {} (n_expert {})", d.layer, d.top_k, d.n_expert);
        if (!(d.glu_clamp >= 0.0f) || !std::isfinite(d.glu_clamp))
            return make_error("ExpertStore: layer {} has invalid glu_clamp {} (must be finite and >= 0)", d.layer,
                              d.glu_clamp);
        if (d.glu_clamp > 0.0f && (d.ungated || d.act != kernels::GluAct::Silu))
            return make_error("ExpertStore: layer {} sets glu_clamp {}, which requires a gated Silu layer", d.layer,
                              d.glu_clamp);
        if (d.ungated) {
            if (d.gate != nullptr || d.gate_up != nullptr || d.up == nullptr || d.down == nullptr)
                return make_error("ExpertStore: layer {} ungated FFN must provide exactly (up, down)", d.layer);
            if (d.up->ne[0] != d.down->ne[1] || d.down->ne[0] != d.up->ne[1])
                return make_error("ExpertStore: layer {} up/down shapes do not match", d.layer);
        } else {
            const bool has_sep = d.gate != nullptr || d.up != nullptr;
            const bool has_fused = d.gate_up != nullptr;
            if (has_sep == has_fused || (has_sep && (d.gate == nullptr || d.up == nullptr)) || d.down == nullptr)
                return make_error("ExpertStore: layer {} must provide either (gate, up, down) or (gate_up, down)",
                                  d.layer);
            if (has_sep) {
                if (d.gate->ne[0] != d.up->ne[0] || d.gate->ne[1] != d.up->ne[1] || d.down->ne[0] != d.gate->ne[1])
                    return make_error("ExpertStore: layer {} gate/up/down shapes do not match", d.layer);
            } else {
                if (d.gate_up->ne[1] != 2 * d.down->ne[0])
                    return make_error("ExpertStore: layer {} gate_up n_out {} != 2 * down n_in {}", d.layer,
                                      d.gate_up->ne[1], d.down->ne[0]);
            }
        }
        if (tp_size > 1) {
            const int64_t ffn = d.down->ne[0];
            const int64_t bs = quant_info(d.down->type)->block_elems;
            if (ffn % tp_size != 0 || (ffn / tp_size) % bs != 0)
                return make_error("ExpertStore: layer {} expert_ffn {} is not divisible by tp_size {} x block_size {}",
                                  d.layer, ffn, tp_size, bs);
        }

        LayerBanks& banks = impl->layers[size_t(d.layer)].emplace();
        banks.top_k = d.top_k;
        banks.act = d.act;
        banks.glu_clamp = d.glu_clamp;
        banks.ungated = d.ungated;
        banks.unary_act = d.unary_act;
        const std::tuple<int, const TensorInfo*, const TensorInfo*, const TensorInfo*, kernels::BankView*, BankSliceKind>
            parts[] = {
                {0, d.gate, d.gate_scale, d.gate_input_scale, &banks.gate,
                 tp_size > 1 ? BankSliceKind::RowShard : BankSliceKind::Full},
                {1, d.up, d.up_scale, d.up_input_scale, &banks.up,
                 tp_size > 1 ? BankSliceKind::RowShard : BankSliceKind::Full},
                {2, d.gate_up, d.gate_up_scale, d.gate_up_input_scale, &banks.gate_up,
                 tp_size > 1 ? BankSliceKind::GateUpShard : BankSliceKind::Full},
                {3, d.down, d.down_scale, d.down_input_scale, &banks.down,
                 tp_size > 1 ? BankSliceKind::ColShard : BankSliceKind::Full},
            };
        for (const auto& [part, t, st, ist, view, kind] : parts) {
            if (t == nullptr)
                continue;
            if (!kernels::gpu_supports_ids(t->type))
                return make_error("expert bank '{}' has type {}, which has no GPU expert matmul", t->name,
                                  quant_info(t->type)->name);
            if (t->ne[2] != d.n_expert || t->ne[3] != 1)
                return make_error("expert bank '{}' holds {} x {} matrices, expected {}", t->name, t->ne[2], t->ne[3],
                                  d.n_expert);
            view->type = t->type;
            view->n_in = (kind == BankSliceKind::ColShard) ? t->ne[0] / tp_size : t->ne[0];
            view->n_out = (kind == BankSliceKind::RowShard || kind == BankSliceKind::GateUpShard) ? t->ne[1] / tp_size
                                                                                                  : t->ne[1];
            view->row_bytes = row_bytes(*quant_info(t->type), view->n_in);
            view->matrix_bytes = view->row_bytes * uint64_t(view->n_out);
            view->n_matrices = t->ne[2];
            const uint64_t tail = kernels::matmul_tail_bytes(view->type, view->n_in);
            const uint64_t shard_total = view->matrix_bytes * uint64_t(view->n_matrices);
            total = (total + kBankAlign - 1) / kBankAlign * kBankAlign;
            impl->copies.push_back({d.layer, part, t, view, total, kind, tp_rank, tp_size, tail});
            total += shard_total + tail;

            auto plan_scale = [&](const TensorInfo* s, const float** dev_dst, const float** host_dst) -> Status {
                if (s == nullptr)
                    return {};
                if (s->type != QuantType::F32)
                    return make_error("expert scale '{}' has type {}, expected F32", s->name,
                                      quant_info(s->type)->name);
                const bool is_vec = s->ne == std::array<int64_t, 4>{d.n_expert, 1, 1, 1};
                const bool is_scalar = s->ne == std::array<int64_t, 4>{1, 1, 1, 1};
                if (!is_vec && !is_scalar)
                    return make_error("expert scale '{}' has invalid shape, expected [{}] or [1]", s->name, d.n_expert);
                scale_total = (scale_total + kBankAlign - 1) / kBankAlign * kBankAlign;
                scale_copies.push_back({s, d.n_expert, scale_total, dev_dst, host_dst});
                scale_total += uint64_t(d.n_expert) * sizeof(float);
                return {};
            };
            AM_CHECK(plan_scale(st, &view->scales, &banks.host_scales[size_t(part)]));
            AM_CHECK(plan_scale(ist, &view->input_scales, nullptr));
        }
    }
    if (scale_total > 0) {
        AM_TRY(gpu::PinnedBuffer sbuf, gpu::PinnedBuffer::create(scale_total));
        auto* host_base = static_cast<std::byte*>(sbuf.host());
        auto* dev_base = static_cast<std::byte*>(sbuf.device_ptr());
        for (const ScaleCopy& sc : scale_copies) {
            auto* dst = reinterpret_cast<float*>(host_base + sc.offset);
            if (sc.src->ne[0] == 1) {
                float v = 1.0f;
                AM_CHECK(read_tensor_range(*sc.src, 0, &v, sizeof(v)));
                std::fill_n(dst, sc.n_expert, v);
            } else {
                AM_CHECK(read_tensor_range(*sc.src, 0, dst, size_t(sc.n_expert) * sizeof(float)));
            }
            for (int64_t e = 0; e < sc.n_expert; ++e) {
                if (!std::isfinite(dst[e]))
                    return make_error("expert scale '{}' has non-finite value at expert {}", sc.src->name, e);
            }
            *sc.dev_dst = reinterpret_cast<const float*>(dev_base + sc.offset);
            if (sc.host_dst != nullptr)
                *sc.host_dst = dst;
        }
        impl->scale_buffer.emplace(std::move(sbuf));
    }
    impl->total_bytes = size_t(total);
    return ExpertStore(std::move(impl));
}

Status ExpertStore::pin(const CpuInfo& cpu, uint64_t ram_budget_bytes) {
    if (impl_->buffer)
        return {};
    const uint64_t total = impl_->total_bytes;
    // Pinned pages can't be reclaimed, so the banks must fit the RAM budget, capped by what is free now.
    AM_TRY(const uint64_t available, available_ram_bytes());
    const uint64_t budget = std::min(ram_budget_bytes, available);
    if (total > budget)
        return make_error("too little memory for the minimum configuration: the routed experts need {:.2f} GiB of "
                          "pinned RAM, but the RAM budget is {:.2f} GiB ({}); lower --keep-free-ram-mib or free RAM",
                          gib(total), gib(budget),
                          budget < ram_budget_bytes ? std::format("{:.2f} GiB available now", gib(available))
                                                    : "total RAM minus --keep-free-ram-mib");
    const Stopwatch alloc;
    auto buffer = gpu::PinnedBuffer::create(total);
    if (!buffer)
        return make_error("pinning {:.2f} GiB for the routed experts: {}", gib(total), buffer.error().message);
    impl_->buffer.emplace(std::move(buffer).value());
    const double alloc_ms = alloc.elapsed_ms();

    // Whole banks are the work items: there are enough of them to balance the threads.
    const Stopwatch copy;
    auto* base = static_cast<std::byte*>(impl_->buffer->host());
    const int threads = std::max(1, int(cpu.physical_core_cpus.size()));
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    Status first_err;
    parallel_for(threads, impl_->copies.size(), [&](size_t i) {
        if (failed.load(std::memory_order_relaxed))
            return;
        if (Status st = read_bank_slice(base + impl_->copies[i].offset, impl_->copies[i]); !st) {
            std::lock_guard lk(err_mu);
            if (first_err.ok())
                first_err = std::move(st);
            failed.store(true, std::memory_order_relaxed);
        }
    });
    if (!first_err) {
        impl_->buffer.reset();
        return first_err;
    }
    for (const BankCopy& c : impl_->copies)
        c.view->data = base + c.offset;
    const double copy_ms = copy.elapsed_ms();

    // One line per (gate/up, down) layout: the expert cache keeps one slot pool per layout (ARCHITECTURE.md 4).
    std::map<std::string, std::pair<uint64_t, int>> layouts; // name -> bytes per expert, layers
    for (const auto& l : impl_->layers) {
        if (!l)
            continue;
        const kernels::BankView& gu = l->gate_up.matrix_bytes > 0 ? l->gate_up
                                      : l->gate.matrix_bytes > 0  ? l->gate
                                                                  : l->up;
        const uint64_t per_expert =
            l->gate.matrix_bytes + l->up.matrix_bytes + l->gate_up.matrix_bytes + l->down.matrix_bytes;
        auto& [bytes, n] = layouts[std::format("{}/{}", quant_info(gu.type)->name, quant_info(l->down.type)->name)];
        bytes = per_expert;
        ++n;
    }
    const std::string tp_tag =
        impl_->tp_size > 1 ? std::format(" [TP {}/{}]", impl_->tp_rank, impl_->tp_size) : std::string();
    log_info("experts{}: {} layers, {:.2f} GiB pinned of {:.2f} GiB budget ({})", tp_tag, impl_->n_layers, gib(total),
             gib(budget), budget < ram_budget_bytes ? "capped by available RAM" : "RAM minus reserve");
    for (const auto& [name, layout] : layouts)
        log_info("experts{}: layout {}: {} B per expert, {} layers", tp_tag, name, layout.first, layout.second);
    log_info("experts{}: pinned {:.0f} ms, copied {:.0f} ms ({:.1f} GB/s), {} I/O threads", tp_tag, alloc_ms, copy_ms,
             double(total) / (copy_ms * 1e6), threads);
    return {};
}

Result<ExpertStore> ExpertStore::load(std::span<const MoeLayerDesc> layers, const CpuInfo& cpu,
                                      uint64_t ram_budget_bytes, int tp_rank, int tp_size) {
    AM_TRY(ExpertStore store, describe(layers, tp_rank, tp_size));
    AM_CHECK(store.pin(cpu, ram_budget_bytes));
    return store;
}

Status ExpertStore::upload_to_vram(int device, std::span<const std::pair<int, std::array<void*, 4>>> layer_dsts,
                                   const CpuInfo& cpu, cudaStream_t stream) const {
    if (impl_->copies.empty())
        return {};
    std::vector<std::array<void*, 4>> dst_by_layer(impl_->layers.size(), std::array<void*, 4>{});
    for (const auto& [layer, ptrs] : layer_dsts) {
        if (layer < 0 || size_t(layer) >= dst_by_layer.size())
            return make_error("ExpertStore::upload_to_vram: invalid layer {}", layer);
        dst_by_layer[size_t(layer)] = ptrs;
    }
    size_t max_mat_bytes = 0;
    for (const BankCopy& c : impl_->copies)
        max_mat_bytes = std::max(max_mat_bytes, size_t(c.view->matrix_bytes));
    const size_t staging_bytes = std::min(impl_->total_bytes, std::max<size_t>(64ull << 20, max_mat_bytes));
    AM_TRY(gpu::PinnedBuffer staging0, gpu::PinnedBuffer::create(staging_bytes));
    AM_TRY(gpu::PinnedBuffer staging1, gpu::PinnedBuffer::create(staging_bytes));
    std::array<std::byte*, 2> stage = {static_cast<std::byte*>(staging0.host()),
                                       static_cast<std::byte*>(staging1.host())};
    AM_TRY(gpu::Event ev0, gpu::Event::create(device, /*timing=*/false));
    AM_TRY(gpu::Event ev1, gpu::Event::create(device, /*timing=*/false));
    std::array<gpu::Event*, 2> done = {&ev0, &ev1};
    std::array<bool, 2> in_flight = {false, false};
    const int threads = std::max(1, int(cpu.physical_core_cpus.size()));

    const Stopwatch sw;
    uint64_t uploaded = 0;
    int buf = 0;
    gpu::set_device(device);
    for (const BankCopy& c : impl_->copies) {
        auto* dst = static_cast<std::byte*>(dst_by_layer[size_t(c.layer)][size_t(c.part)]);
        if (dst == nullptr)
            return make_error("ExpertStore::upload_to_vram: missing destination for layer {} part {}", c.layer, c.part);
        const uint64_t mat_b = c.view->matrix_bytes;
        const int64_t n_exp = c.view->n_matrices;
        const int64_t batch_cap = std::max<int64_t>(1, int64_t(staging_bytes / mat_b));
        for (int64_t e0 = 0; e0 < n_exp; e0 += batch_cap) {
            const int64_t cnt = std::min(batch_cap, n_exp - e0);
            if (in_flight[size_t(buf)])
                done[size_t(buf)]->sync();
            std::byte* cur_stage = stage[size_t(buf)];
            // Partition into contiguous per-thread slices to preserve sequential OS readahead.
            const size_t n_parts = std::min<size_t>(size_t(threads), size_t(cnt));
            std::atomic<bool> failed{false};
            std::mutex err_mu;
            Status first_err;
            parallel_for(int(n_parts), n_parts, [&](size_t p) {
                std::vector<std::byte> mat_buf;
                const int64_t a = (cnt * int64_t(p)) / int64_t(n_parts);
                const int64_t b = (cnt * int64_t(p + 1)) / int64_t(n_parts);
                for (int64_t j = a; j < b; ++j) {
                    if (failed.load(std::memory_order_relaxed))
                        return;
                    if (Status st = read_expert_matrix(cur_stage + uint64_t(j) * mat_b, c, e0 + j, mat_buf); !st) {
                        std::lock_guard lk(err_mu);
                        if (first_err.ok())
                            first_err = std::move(st);
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            if (!first_err) {
                gpu::sync_stream(stream);
                return first_err;
            }
            const size_t bytes = size_t(cnt) * size_t(mat_b);
            gpu::copy_async(dst + uint64_t(e0) * mat_b, cur_stage, bytes, stream);
            done[size_t(buf)]->record(stream);
            in_flight[size_t(buf)] = true;
            buf ^= 1;
            uploaded += bytes;
        }
        drop_tensor_cache(*c.src);
    }
    gpu::sync_stream(stream);
    const double ms = sw.elapsed_ms();
    const std::string tp_tag =
        impl_->tp_size > 1 ? std::format(" [TP {}/{}]", impl_->tp_rank, impl_->tp_size) : std::string();
    log_info("experts{}: {} layers, {:.2f} GiB uploaded directly to VRAM in {:.0f} ms ({:.1f} GB/s), 0 GiB pinned RAM",
             tp_tag, impl_->n_layers, gib(uploaded), ms, ms > 0.0 ? double(uploaded) / (ms * 1e6) : 0.0);
    return {};
}

ExpertStore::ExpertStore(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ExpertStore::ExpertStore(ExpertStore&&) noexcept = default;
ExpertStore& ExpertStore::operator=(ExpertStore&&) noexcept = default;
ExpertStore::~ExpertStore() = default;

bool ExpertStore::is_pinned() const {
    return impl_->buffer.has_value();
}

bool ExpertStore::has_layer(int layer) const {
    return layer >= 0 && size_t(layer) < impl_->layers.size() && impl_->layers[size_t(layer)].has_value();
}

int ExpertStore::layer_end() const {
    return int(impl_->layers.size());
}

const ExpertStore::LayerBanks& ExpertStore::host_banks(int layer) const {
    if (!has_layer(layer))
        fatal("ExpertStore::host_banks: layer {} has no expert banks", layer);
    return *impl_->layers[size_t(layer)];
}

size_t ExpertStore::bytes() const {
    return impl_->total_bytes;
}

size_t ExpertStore::pinned_bytes() const {
    return impl_->buffer ? impl_->buffer->bytes() : 0;
}

} // namespace am
