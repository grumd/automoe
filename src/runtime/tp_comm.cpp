#include "runtime/tp_comm.h"

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/comm.h"
#include "runtime/tp_comm_internal.h"

#include <algorithm>
#include <format>
#include <string>
#include <utility>

namespace am {

const char* comm_mode_name(CommMode mode) {
    switch (mode) {
    case CommMode::Auto:
        return "auto";
    case CommMode::P2p:
        return "p2p";
    case CommMode::Host:
        return "host";
    }
    return "unknown";
}

const char* comm_transport_name(CommTransport transport) {
    switch (transport) {
    case CommTransport::P2p:
        return "p2p";
    case CommTransport::Host:
        return "host";
    }
    return "unknown";
}

namespace {

bool all_pairs_can_access_peer(std::span<const int> devices) {
    for (size_t i = 0; i < devices.size(); ++i) {
        for (size_t j = 0; j < devices.size(); ++j) {
            if (i != j && !gpu::can_access_peer(devices[i], devices[j]))
                return false;
        }
    }
    return true;
}

std::string format_device_list(std::span<const int> devices) {
    std::string out;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i > 0)
            out += " <-> ";
        out += std::format("GPU {}", devices[i]);
    }
    return out;
}

} // namespace

Result<TpComm> TpComm::create(std::span<const int> devices, const TpCommConfig& cfg) {
    if (devices.size() < 2 || devices.size() > size_t(kernels::kMaxTpRanks))
        return make_error("TpComm: expected 2..{} devices, got {}", kernels::kMaxTpRanks, devices.size());
    for (size_t i = 0; i < devices.size(); ++i) {
        for (size_t j = i + 1; j < devices.size(); ++j) {
            if (devices[i] == devices[j])
                return make_error("TpComm: duplicate device ordinal {}", devices[i]);
        }
    }
    if (cfg.stage_elems <= 0 || cfg.stage_elems > (int64_t(1) << 31))
        return make_error("TpComm: invalid stage size {}", cfg.stage_elems);
    if (cfg.broadcast_bytes > (size_t(1) << 22))
        return make_error("TpComm: invalid broadcast size {} bytes", cfg.broadcast_bytes);
    if (cfg.ll_slot_lines <= 0 || cfg.ll_slot_lines > (int64_t(1) << 26))
        return make_error("TpComm: invalid LL slot size {}", cfg.ll_slot_lines);
    if (cfg.logits_stage_elems < 0 || cfg.logits_stage_elems > (int64_t(1) << 30))
        return make_error("TpComm: invalid logits stage size {}", cfg.logits_stage_elems);

    TpCommConfig norm = cfg;
    norm.ll_slot_lines = std::max(cfg.ll_slot_lines, kLlSlotLines);
    norm.logits_stage_elems = cfg.logits_stage_elems > 0 ? cfg.logits_stage_elems : kDefaultLogitsStageElems;

    std::unique_ptr<Backend> backend;
    if (norm.mode == CommMode::P2p) {
        AM_TRY(backend, detail::create_p2p_backend(devices, norm));
    } else if (norm.mode == CommMode::Host) {
        AM_TRY(backend, detail::create_host_backend(devices, norm));
    } else {
        // Auto: use direct P2P when supported and enabled across every pair; otherwise fall back to Host.
        if (devices.size() == 2 && all_pairs_can_access_peer(devices)) {
            auto p2p = detail::create_p2p_backend(devices, norm);
            if (p2p.ok()) {
                backend = std::move(p2p).value();
            } else {
                log_warn("comm: P2P setup failed ({}), falling back to host transport", p2p.error().message);
            }
        }
        if (!backend) {
            AM_TRY(backend, detail::create_host_backend(devices, norm));
        }
    }

    if (backend->host_bytes() > 0) {
        log_info("comm: {} [{}], {:.1f} MiB/GPU fixed VRAM, {:.1f} MiB pinned host", format_device_list(devices),
                 comm_transport_name(backend->transport()), double(backend->device_bytes()) / double(1 << 20),
                 double(backend->host_bytes()) / double(1 << 20));
    } else {
        log_info("comm: {} [{}], {:.1f} MiB/GPU fixed VRAM", format_device_list(devices),
                 comm_transport_name(backend->transport()), double(backend->device_bytes()) / double(1 << 20));
    }
    return TpComm(std::move(backend));
}

TpComm::TpComm(std::unique_ptr<Backend> backend) : backend_(std::move(backend)) {}
TpComm::TpComm(TpComm&&) noexcept = default;
TpComm& TpComm::operator=(TpComm&&) noexcept = default;
TpComm::~TpComm() = default;

int TpComm::world_size() const {
    return backend_->world_size();
}
int TpComm::device(int rank) const {
    return backend_->device(rank);
}
CommTransport TpComm::transport() const {
    return backend_->transport();
}
const char* TpComm::transport_name() const {
    return comm_transport_name(backend_->transport());
}
size_t TpComm::device_bytes() const {
    return backend_->device_bytes();
}
size_t TpComm::host_bytes() const {
    return backend_->host_bytes();
}
int64_t TpComm::ll_slot_lines() const {
    return backend_->ll_slot_lines();
}
std::vector<int> TpComm::rank0_logits_access_devices() const {
    return backend_->rank0_logits_access_devices();
}

const uint16_t* TpComm::reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const {
    return backend_->reduce_f32(rank, x, n_elems, stream);
}

void TpComm::all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const {
    backend_->all_reduce_f32(rank, x, n_elems, stream);
}

void TpComm::all_reduce_f32_rms_norm(int rank, float* x, const float* gamma, int64_t n_rows, int64_t row_size,
                                     int64_t gamma_rows, float eps, cudaStream_t stream) const {
    backend_->all_reduce_f32_rms_norm(rank, x, gamma, n_rows, row_size, gamma_rows, eps, stream);
}

void TpComm::set_rank0_logits(float* ptr) {
    backend_->set_rank0_logits(ptr);
}

float* TpComm::rank0_logits() const {
    return backend_->rank0_logits();
}

void TpComm::gather_logits_f32(int rank, const float* local_logits, int64_t n_rows, int64_t local_vocab,
                               int64_t vocab_offset, int64_t full_vocab, cudaStream_t stream) const {
    backend_->gather_logits_f32(rank, local_logits, n_rows, local_vocab, vocab_offset, full_vocab, stream);
}

void TpComm::barrier(int rank, cudaStream_t stream) const {
    backend_->barrier(rank, stream);
}

Result<const void*> TpComm::broadcast(int rank, const void* src, size_t bytes, cudaStream_t stream) const {
    return backend_->broadcast(rank, src, bytes, stream);
}

} // namespace am
