#include "base/host_memory.h"
#include "base/log.h"
#include "base/parallel.h"
#include "base/time.h"
#include "gpu/memory.h"
#include "runtime/moe.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <map>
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
    const TensorInfo* src = nullptr;
    kernels::BankView* view = nullptr;
    uint64_t offset = 0;
    BankSliceKind kind = BankSliceKind::Full;
    int tp_rank = 0;
    int tp_size = 1;
};

void copy_bank_slice(std::byte* dst, const BankCopy& c) {
    const auto* src = static_cast<const std::byte*>(c.src->data);
    if (c.kind == BankSliceKind::Full) {
        std::memcpy(dst, src, c.src->bytes);
        return;
    }
    const int64_t n_exp = c.view->n_matrices;
    const uint64_t full_row_bytes = row_bytes(*quant_info(c.src->type), c.src->ne[0]);
    const uint64_t full_mat_bytes = full_row_bytes * uint64_t(c.src->ne[1]);

    if (c.kind == BankSliceKind::RowShard) {
        const uint64_t shard_bytes = c.view->matrix_bytes;
        const uint64_t row_off = uint64_t(c.tp_rank) * shard_bytes;
        for (int64_t e = 0; e < n_exp; ++e)
            std::memcpy(dst + uint64_t(e) * shard_bytes, src + uint64_t(e) * full_mat_bytes + row_off, shard_bytes);
    } else if (c.kind == BankSliceKind::GateUpShard) {
        const uint64_t half_full = full_mat_bytes / 2;
        const uint64_t half_shard = c.view->matrix_bytes / 2;
        const uint64_t off = uint64_t(c.tp_rank) * half_shard;
        for (int64_t e = 0; e < n_exp; ++e) {
            const std::byte* s = src + uint64_t(e) * full_mat_bytes;
            std::byte* d = dst + uint64_t(e) * c.view->matrix_bytes;
            std::memcpy(d, s + off, half_shard);
            std::memcpy(d + half_shard, s + half_full + off, half_shard);
        }
    } else { // ColShard
        const int64_t n_out = c.view->n_out;
        const uint64_t local_row = c.view->row_bytes;
        const uint64_t col_off = uint64_t(c.tp_rank) * local_row;
        for (int64_t e = 0; e < n_exp; ++e) {
            const std::byte* s_mat = src + uint64_t(e) * full_mat_bytes;
            std::byte* d_mat = dst + uint64_t(e) * c.view->matrix_bytes;
            for (int64_t r = 0; r < n_out; ++r)
                std::memcpy(d_mat + uint64_t(r) * local_row, s_mat + uint64_t(r) * full_row_bytes + col_off, local_row);
        }
    }
}

} // namespace

struct ExpertStore::Impl {
    std::optional<gpu::PinnedBuffer> buffer;
    std::vector<std::optional<LayerBanks>> layers; // indexed by model layer
};

Result<ExpertStore> ExpertStore::load(std::span<const MoeLayerDesc> layers, const CpuInfo& cpu,
                                      uint64_t ram_budget_bytes, int tp_rank, int tp_size) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("ExpertStore: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    const Stopwatch timer;
    auto impl = std::make_unique<Impl>();
    int max_layer = -1;
    for (const MoeLayerDesc& d : layers)
        max_layer = std::max(max_layer, d.layer);
    impl->layers.resize(size_t(max_layer + 1));

    // Lay the banks out back to back; the views get their data pointers once the buffer exists.
    std::vector<BankCopy> copies;
    uint64_t total = 0;
    for (const MoeLayerDesc& d : layers) {
        if (d.layer < 0 || impl->layers[size_t(d.layer)])
            return make_error("ExpertStore: layer {} is described twice or is negative", d.layer);
        if (d.n_expert < 1)
            return make_error("ExpertStore: layer {} has invalid n_expert {}", d.layer, d.n_expert);
        if (d.top_k < 1 || d.top_k > d.n_expert)
            return make_error("ExpertStore: layer {} has invalid top_k {} (n_expert {})", d.layer, d.top_k, d.n_expert);
        const bool has_sep = d.gate != nullptr || d.up != nullptr;
        const bool has_fused = d.gate_up != nullptr;
        if (has_sep == has_fused || (has_sep && (d.gate == nullptr || d.up == nullptr)) || d.down == nullptr)
            return make_error("ExpertStore: layer {} must provide either (gate, up, down) or (gate_up, down)", d.layer);
        if (has_sep) {
            if (d.gate->ne[0] != d.up->ne[0] || d.gate->ne[1] != d.up->ne[1] || d.down->ne[0] != d.gate->ne[1])
                return make_error("ExpertStore: layer {} gate/up/down shapes do not match", d.layer);
        } else {
            if (d.gate_up->ne[1] != 2 * d.down->ne[0])
                return make_error("ExpertStore: layer {} gate_up n_out {} != 2 * down n_in {}", d.layer,
                                  d.gate_up->ne[1], d.down->ne[0]);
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
        const std::tuple<const TensorInfo*, kernels::BankView*, BankSliceKind> parts[] = {
            {d.gate, &banks.gate, tp_size > 1 ? BankSliceKind::RowShard : BankSliceKind::Full},
            {d.up, &banks.up, tp_size > 1 ? BankSliceKind::RowShard : BankSliceKind::Full},
            {d.gate_up, &banks.gate_up, tp_size > 1 ? BankSliceKind::GateUpShard : BankSliceKind::Full},
            {d.down, &banks.down, tp_size > 1 ? BankSliceKind::ColShard : BankSliceKind::Full},
        };
        for (const auto& [t, view, kind] : parts) {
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
            const uint64_t shard_total = view->matrix_bytes * uint64_t(view->n_matrices);
            total = (total + kBankAlign - 1) / kBankAlign * kBankAlign;
            copies.push_back({t, view, total, kind, tp_rank, tp_size});
            total += shard_total;
        }
    }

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
    impl->buffer.emplace(std::move(buffer).value());
    const double alloc_ms = alloc.elapsed_ms();

    // Whole banks are the work items: there are enough of them to balance the threads.
    const Stopwatch copy;
    auto* base = static_cast<std::byte*>(impl->buffer->host());
    const int threads = std::max(1, int(cpu.physical_core_cpus.size()));
    parallel_for(threads, copies.size(), [&](size_t i) { copy_bank_slice(base + copies[i].offset, copies[i]); });
    for (const BankCopy& c : copies)
        c.view->data = base + c.offset;
    const double copy_ms = copy.elapsed_ms();

    // One line per (gate/up, down) layout: the expert cache keeps one slot pool per layout (ARCHITECTURE.md 4).
    std::map<std::string, std::pair<uint64_t, int>> layouts; // name -> bytes per expert, layers
    for (const auto& l : impl->layers) {
        if (!l)
            continue;
        const kernels::BankView& gu = l->gate_up.data ? l->gate_up : l->gate;
        const uint64_t per_expert =
            l->gate.matrix_bytes + l->up.matrix_bytes + l->gate_up.matrix_bytes + l->down.matrix_bytes;
        auto& [bytes, n] = layouts[std::format("{}/{}", quant_info(gu.type)->name, quant_info(l->down.type)->name)];
        bytes = per_expert;
        ++n;
    }
    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    log_info("experts{}: {} MoE layers, {} B ({:.2f} GiB) in pinned RAM; RAM budget {:.2f} GiB ({}, {:.2f} GiB was "
             "available)",
             tp_tag, layers.size(), total, gib(total), gib(budget),
             budget < ram_budget_bytes ? "capped by available RAM" : "total RAM minus the reserve", gib(available));
    for (const auto& [name, layout] : layouts)
        log_info("experts{}: layout {}: {} B per expert, {} layers", tp_tag, name, layout.first, layout.second);
    log_info("experts{}: pinned in {:.0f} ms, copied in {:.0f} ms ({:.1f} GB/s) by {} I/O threads (one per physical "
             "core, from CpuInfo); load {:.0f} ms",
             tp_tag, alloc_ms, copy_ms, double(total) / (copy_ms * 1e6), threads, timer.elapsed_ms());
    return ExpertStore(std::move(impl));
}

ExpertStore::ExpertStore(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ExpertStore::ExpertStore(ExpertStore&&) noexcept = default;
ExpertStore& ExpertStore::operator=(ExpertStore&&) noexcept = default;
ExpertStore::~ExpertStore() = default;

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
    return impl_->buffer->bytes();
}

} // namespace am
