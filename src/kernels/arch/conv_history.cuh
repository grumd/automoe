#pragma once

// The conv history a causal 1D conv (GDN conv, PLE conv) holds at a position inside a chunk: shared by gdn.cu and
// ple.cu for their snapshot hooks (ARCHITECTURE.md 4, prefix cache).

#include "base/log.h"
#include "gpu/device.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// History at `pos` tokens into each sequence's chunk: the inputs [pos - hist_len, pos), time-major [hist_len,
// channels]; positions before the chunk come from the slot's history as it was before the chunk.
template <int kUnused = 0>
__global__ void k_conv_history_snapshot(const float* x, int64_t x_stride, const float* conv_state,
                                        int64_t conv_state_slot_stride, const int32_t* __restrict__ slot_ids,
                                        float* snapshot_out, int64_t snapshot_slot_stride, int64_t n_seq_tokens,
                                        int64_t pos, int64_t channels, int64_t hist_len) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const int64_t seq = blockIdx.y;
    const float* slot_state = conv_state + int64_t(slot_ids[seq]) * conv_state_slot_stride;
    float* dst = snapshot_out + seq * snapshot_slot_stride;
    const int64_t tok_base = seq * n_seq_tokens;
    for (int64_t j = 0; j < hist_len; ++j) {
        const int64_t p = pos - hist_len + j;
        dst[j * channels + c] = p < 0 ? slot_state[(p + hist_len) * channels + c] : x[(tok_base + p) * x_stride + c];
    }
}

// Launches k_conv_history_snapshot before the conv kernels of the chunk, which update the slot's history in place.
// `pos` must be in (0, n_seq_tokens].
inline void conv_history_snapshot(const char* what, const float* x, int64_t x_stride, const float* conv_state,
                                  int64_t conv_state_slot_stride, const int32_t* slot_ids, float* snapshot_out,
                                  int64_t snapshot_slot_stride, int64_t n_seqs, int64_t n_seq_tokens, int64_t pos,
                                  int64_t channels, int64_t hist_len, cudaStream_t stream) {
    if (pos <= 0 || pos > n_seq_tokens || snapshot_out == nullptr)
        fatal("{}: invalid snapshot at {} of {} tokens (must be -1 or in (0, n_seq_tokens] with snapshot_out)", what,
              pos, n_seq_tokens);
    if (hist_len <= 0)
        return;
    constexpr int kBlock = 128;
    const dim3 grid(unsigned((channels + kBlock - 1) / kBlock), unsigned(n_seqs));
    k_conv_history_snapshot<<<grid, kBlock, 0, stream>>>(x, x_stride, conv_state, conv_state_slot_stride, slot_ids,
                                                         snapshot_out, snapshot_slot_stride, n_seq_tokens, pos,
                                                         channels, hist_len);
    gpu::check_last_error(what);
}

} // namespace am::kernels
