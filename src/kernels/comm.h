#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace am::kernels {

// Upper bound on tensor-parallel ranks supported by the comm kernels.
constexpr int kMaxTpRanks = 8;
// Maximum CTAs launched by comm_allreduce_f32_host; flags are sized for this count per rank.
constexpr int kHostLlMaxBlocks = 8;
// Stride in uint64_t between independent host flags (128 bytes = isolated cache line, zero false sharing).
constexpr int kHostFlagStrideU64 = 16;

// CTA count for comm_allreduce_f32_host: pure function of n_elems (never sm_count) so heterogeneous GPUs
// always launch identical grids and synchronize 1:1 on per-CTA flags.
constexpr int host_ll_blocks(int64_t n_elems) {
    if (n_elems <= 4096)
        return 1;
    const int64_t b = (n_elems + 4095) / 4096;
    return b < kHostLlMaxBlocks ? int(b) : kHostLlMaxBlocks;
}

// --- Direct P2P kernels ---

// Two-rank FP32 all-reduce over GPU peer access (NCCL LL protocol in one CTA, derived from Lowtide
// kernel/csrc/jit/p2p_allreduce.cuh). Each float + 32-bit sequence flag is an 8-byte uint2 line;
// `n_elems` must be <= `slot_lines`. Graph-capturable: `seq_dev` advances on the device.
void comm_allreduce_f32_p2p_ll(float* x, int64_t n_elems, uint64_t* seq_dev, const uint2* my_lines, uint2* peer_lines,
                               int64_t slot_lines, cudaStream_t stream);

// FP16-wire helpers for large staged all-reduces: narrows `x` to `dst` in FP16 while rounding `x` in place to the
// exact same FP16 values so all ranks hold bit-identical sums.
void comm_narrow_f32_to_f16(float* x, uint16_t* dst, int64_t n_elems, cudaStream_t stream);
void comm_add_f16_inplace(float* x, const uint16_t* peer_f16, int64_t n_elems, cudaStream_t stream);

// Two-rank P2P staged barrier and fused wait+add (full duplex, no host sync).
void comm_stage_barrier_p2p(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream);
void comm_stage_wait_add_f32_p2p(uint32_t flag, int slot, const uint2* my_flag, uint2* peer_flag, float* x,
                                 const float* stage, int64_t n_elems, cudaStream_t stream);

// Copies [n_rows, row_elems] from `src` (row stride `src_stride`) to `dst` (row stride `dst_stride`).
// Works for local device-to-device, P2P, and mapped-pinned host pointers.
void comm_copy_rows_f32(float* dst, int64_t dst_stride, const float* src, int64_t src_stride, int64_t n_rows,
                        int64_t row_elems, cudaStream_t stream);

// One-way P2P completion signal/wait pair (2-slot LL flag, graph-capturable).
void comm_signal_p2p(uint64_t* seq_dev, uint2* peer_flag, cudaStream_t stream);
void comm_wait_p2p(uint64_t* seq_dev, const uint2* my_flag, cudaStream_t stream);

// Symmetric two-rank P2P system-memory barrier (2-slot LL flag, graph-capturable).
void comm_barrier_p2p(uint64_t* seq_dev, const uint2* my_flag, uint2* peer_flag, cudaStream_t stream);

// --- Host-backed (mapped pinned memory) kernels, N-rank (2..kMaxTpRanks) ---

// Exact-FP32 zero-copy all-reduce through a single mapped pinned host buffer (`host_data` of shape
// [world_size, 2, slot_stride] floats, 16-byte aligned per slot; `host_flags` of shape
// [world_size, kHostLlMaxBlocks, kHostFlagStrideU64] uint64_t, zero-initialized).
// Uses only single-writer stores + 64-bit release/acquire flags (zero PCIe host atomics), single-thread polling
// with backoff, and canonical 0..world_size-1 FP32 summation order (bit-identical across all ranks).
// Graph-capturable: `seq_dev` and `cta_done` live in local VRAM.
void comm_allreduce_f32_host(float* x, int64_t n_elems, int rank, int world_size, uint64_t* seq_dev,
                             uint32_t* cta_done, float* host_data, uint64_t* host_flags, int64_t slot_stride,
                             cudaStream_t stream);

// Graph-capturable one-way signal / wait over 64-bit monotonic flags in mapped pinned host memory.
// When `prior_seq` is true, wait checks `*flag_ptr >= seq - 1` (used as hidden backpressure on 1-slot DMA buffers;
// step 1 waits for >= 0 immediately).
void comm_signal_host(uint64_t* seq_dev, uint64_t* flag_ptr, cudaStream_t stream);
void comm_wait_host(uint64_t* seq_dev, const uint64_t* flag_ptr, bool prior_seq, cudaStream_t stream);
// Signals all ranks `r != my_rank` at `flags_base + r * kHostFlagStrideU64` with the next `seq`.
void comm_signal_all_host(uint64_t* seq_dev, uint64_t* flags_base, int my_rank, int world_size, cudaStream_t stream);
// Waits until all ranks `r != my_rank` at `flags_base + r * kHostFlagStrideU64` reach >= (prior_seq ? seq - 1 : seq).
void comm_wait_all_host(uint64_t* seq_dev, const uint64_t* flags_base, int my_rank, int world_size, bool prior_seq,
                        cudaStream_t stream);

// Symmetric N-rank system-memory barrier in mapped pinned host memory (`flags_base` holds `world_size` flags at
// stride `kHostFlagStrideU64`). Graph-capturable (`seq_dev` variant) and eager (`seq` variant).
void comm_barrier_host(uint64_t* seq_dev, uint64_t* flags_base, int my_rank, int world_size, cudaStream_t stream);
void comm_stage_barrier_host(uint64_t seq, uint64_t* flags_base, int my_rank, int world_size, cudaStream_t stream);

} // namespace am::kernels
