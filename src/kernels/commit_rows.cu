// kernels::select_commit_rows: device-indexed copy of the accepted verify entry into a committed slot.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/commit_rows.h"

namespace am::kernels {

namespace {

constexpr int kBlockSize = 256;

__global__ void k_select_commit_rows(const float* scratch_base, int64_t scratch_entry_stride, int64_t scratch_max_width,
                                     float* dst_base, int64_t dst_slot_stride, const int32_t* __restrict__ slot_ids_dev,
                                     const int32_t* __restrict__ n_accepted_dev, int64_t max_accepted,
                                     int64_t n_elems) {
    const int64_t seq = blockIdx.y;
    const int32_t accepted = n_accepted_dev[seq];
    if (accepted <= 0 || int64_t(accepted) > max_accepted)
        return;

    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems)
        return;

    const int64_t slot = int64_t(slot_ids_dev[seq]);
    const int64_t w = int64_t(accepted - 1);
    const float* src = scratch_base + (seq * scratch_max_width + w) * scratch_entry_stride;
    float* dst = dst_base + slot * dst_slot_stride;
    dst[idx] = src[idx];
}

} // namespace

void select_commit_rows(const float* scratch_base, int64_t scratch_entry_stride, int64_t scratch_max_width,
                        float* dst_base, int64_t dst_slot_stride, const int32_t* slot_ids_dev,
                        const int32_t* n_accepted_dev, int64_t n_seqs, int64_t max_accepted, int64_t n_elems,
                        cudaStream_t stream) {
    if (n_seqs <= 0 || n_elems <= 0)
        return;
    if (scratch_max_width <= 0 || max_accepted <= 0 || max_accepted > scratch_max_width)
        fatal("select_commit_rows: invalid max_accepted={} / scratch_max_width={}", max_accepted, scratch_max_width);

    const dim3 grid{unsigned((n_elems + kBlockSize - 1) / kBlockSize), unsigned(n_seqs)};
    k_select_commit_rows<<<grid, kBlockSize, 0, stream>>>(scratch_base, scratch_entry_stride, scratch_max_width,
                                                          dst_base, dst_slot_stride, slot_ids_dev, n_accepted_dev,
                                                          max_accepted, n_elems);
    gpu::check_last_error("select_commit_rows");
}

} // namespace am::kernels
