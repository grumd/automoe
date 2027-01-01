#pragma once

#include "runtime/tp_comm.h"

#include <memory>
#include <span>
#include <vector>

namespace am {

struct TpComm::Backend {
    virtual ~Backend() = default;

    virtual int world_size() const = 0;
    virtual int device(int rank) const = 0;
    virtual CommTransport transport() const = 0;
    virtual size_t device_bytes() const = 0;
    virtual size_t host_bytes() const = 0;
    virtual int64_t ll_slot_lines() const = 0;
    virtual std::vector<int> rank0_logits_access_devices() const = 0;

    virtual const uint16_t* reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const = 0;
    virtual void all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const = 0;
    virtual void all_reduce_f32_rms_norm(int rank, float* x, const float* gamma, int64_t n_rows, int64_t row_size,
                                         int64_t gamma_rows, float eps, cudaStream_t stream) const = 0;
    virtual void set_rank0_logits(float* ptr) = 0;
    virtual float* rank0_logits() const = 0;
    virtual void gather_logits_f32(int rank, const float* local_logits, int64_t n_rows, int64_t local_vocab,
                                   int64_t vocab_offset, int64_t full_vocab, cudaStream_t stream) const = 0;
    virtual void barrier(int rank, cudaStream_t stream) const = 0;
    virtual Result<const void*> broadcast(int rank, const void* src, size_t bytes, cudaStream_t stream) const = 0;
};

namespace detail {

Result<std::unique_ptr<TpComm::Backend>> create_p2p_backend(std::span<const int> devices, const TpCommConfig& cfg);
Result<std::unique_ptr<TpComm::Backend>> create_host_backend(std::span<const int> devices, const TpCommConfig& cfg);

} // namespace detail

} // namespace am
