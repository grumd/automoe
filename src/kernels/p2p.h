#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace am::kernels {

// Two-rank FP32 all-reduce over GPU peer access (NCCL LL protocol in one CTA, derived from Lowtide
// kernel/csrc/jit/p2p_allreduce.cuh). Each float + 32-bit sequence flag is an 8-byte uint2 line;
// `n_elems` must be <= `slot_lines`. Graph-capturable: `seq_dev` advances on the device.
void p2p_allreduce_f32_ll(float* x, int64_t n_elems, uint64_t* seq_dev, const uint2* my_lines, uint2* peer_lines,
                          int64_t slot_lines, cudaStream_t stream);

// Two-rank FP16-wire all-reduce for arbitrarily large tensors via a 2-slot P2P staging buffer of `stage_elems` halfs
// per parity slot (`2 * stage_elems` halfs + `stage_elems` local send halfs per rank). The caller narrows its partial
// to FP16 (rounding `x` in place to the same FP16 values so rank 0 and rank 1 hold bit-identical sums), peer-copies
// the FP16 payload into the peer's stage slot, and calls p2p_stage_barrier; the consumer widens and adds the peer
// partial from its own stage slot in FP32. Full duplex, no host sync and no cross-stream CUDA events.
void p2p_narrow_f32_to_f16(float* x, uint16_t* dst, int64_t n_elems, cudaStream_t stream);
void p2p_add_f16_inplace(float* x, const uint16_t* peer_f16, int64_t n_elems, cudaStream_t stream);
void p2p_stage_barrier(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream);

// Fused staged-path wait + add: signals the peer flag, waits for the peer's signal (same protocol as
// p2p_stage_barrier), then adds the local stage slot into x in FP32 (bit-identical to p2p_stage_barrier followed by
// add_inplace). Multi-block with a capped persistent grid.
void p2p_stage_wait_add_f32(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag, float* x,
                            const float* stage, int64_t n_elems, cudaStream_t stream);

// Copies [n_rows, row_elems] from `src` (row stride `src_stride`) to `dst` (row stride `dst_stride`).
// Works for both local device-to-device and P2P writes.
void p2p_copy_rows_f32(float* dst, int64_t dst_stride, const float* src, int64_t src_stride, int64_t n_rows,
                       int64_t row_elems, cudaStream_t stream);

// One-way P2P completion signal/wait pair (2-slot LL flag, graph-capturable):
// sender calls p2p_signal after its P2P stores (fences system memory, writes peer_flag[seq & 1]);
// receiver calls p2p_wait before reading (polls my_flag[seq & 1], fences system memory).
void p2p_signal(uint64_t* seq_dev, uint2* peer_flag, cudaStream_t stream);
void p2p_wait(uint64_t* seq_dev, const uint2* my_flag, cudaStream_t stream);

// Symmetric two-rank system-memory barrier (2-slot LL flag, graph-capturable): fences system memory on entry and
// exit so mapped-pinned host writes on one rank are visible to the peer's subsequent reads.
void p2p_barrier_dev(uint64_t* seq_dev, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream);

} // namespace am::kernels
