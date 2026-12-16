#pragma once

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Copies the accepted stashed verify entry into committed slots on device (CUDA-graph capturable for any L in [0,
// max_accepted]). For each seq in [0, n_seqs): if L = n_accepted_dev[seq] is in [1, max_accepted], copies n_elems
// floats from scratch_base + (seq * scratch_max_width + (L - 1)) * scratch_entry_stride to dst_base + slot_ids_dev[seq]
// * dst_slot_stride. No-op when L <= 0 or L > max_accepted.
void select_commit_rows(const float* scratch_base, int64_t scratch_entry_stride, int64_t scratch_max_width,
                        float* dst_base, int64_t dst_slot_stride, const int32_t* slot_ids_dev,
                        const int32_t* n_accepted_dev, int64_t n_seqs, int64_t max_accepted, int64_t n_elems,
                        cudaStream_t stream);

} // namespace am::kernels
