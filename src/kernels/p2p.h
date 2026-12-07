#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace am::kernels {

// Two-rank FP32 all-reduce over GPU peer access (NCCL LL protocol in one CTA, derived from Lowtide
// kernel/csrc/jit/p2p_allreduce.cuh). Each float + 32-bit sequence flag is an 8-byte uint2 line;
// `n_elems` must be <= `slot_lines`. Graph-capturable: `seq_dev` advances on the device.
void p2p_allreduce_f32_ll(float* x, int64_t n_elems, uint64_t* seq_dev, const uint2* my_lines, uint2* peer_lines,
                          int64_t slot_lines, cudaStream_t stream);

// Two-rank FP32 all-reduce for arbitrarily large tensors via a 2-slot P2P staging buffer of `stage_elems` floats per
// parity slot (`2 * stage_elems` total per rank). Uses full-bandwidth float4 P2P stores + 2-slot LL barrier, with no
// host sync or cross-stream CUDA events.
void p2p_allreduce_f32_staged(float* x, int64_t n_elems, uint64_t* seq_dev, float* my_stage, float* peer_stage,
                              int64_t stage_elems, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream);

// Copies [n_rows, row_elems] from `src` (row stride `src_stride`) to `dst` (row stride `dst_stride`).
// Works for both local device-to-device and P2P writes.
void p2p_copy_rows_f32(float* dst, int64_t dst_stride, const float* src, int64_t src_stride, int64_t n_rows,
                       int64_t row_elems, cudaStream_t stream);

// One-way P2P completion signal/wait pair (2-slot LL flag, graph-capturable):
// sender calls p2p_signal after its P2P stores (fences system memory, writes peer_flag[seq & 1]);
// receiver calls p2p_wait before reading (polls my_flag[seq & 1], fences system memory).
void p2p_signal(uint64_t* seq_dev, uint2* peer_flag, cudaStream_t stream);
void p2p_wait(uint64_t* seq_dev, const uint2* my_flag, cudaStream_t stream);

} // namespace am::kernels
