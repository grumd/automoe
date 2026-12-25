#pragma once

// Arch-private MLA geometry shared by the MLA kernels. No public API.
// The absorbed MLA model geometry is:
//   kv_lora_rank = 512 (normed kv_cmpr), qk_nope = 192, qk_rope = 64 (K row 576), v_head_dim = 256 (V is the first
//   512 dims of K), indexer dim = 128 (raw side row is [iv | ig] = 256 F16 values per cell).

#include "gguf/quant.h"

#include <cstdint>

namespace am::kernels::mla_detail {

inline constexpr int64_t kQkNopeDim = 192;
inline constexpr int64_t kKvLoraRank = 512;
inline constexpr int64_t kQkRopeDim = 64;
inline constexpr int64_t kQkHeadDim = kKvLoraRank + kQkRopeDim; // 576
inline constexpr int64_t kVHeadDim = 256;
inline constexpr int64_t kIndexerDim = 128;

inline constexpr size_t kKvRowBytesF16 = am::kv_row_bytes(KvType::F16, kQkHeadDim);
inline constexpr size_t kKvRowBytesQ8_0 = am::kv_row_bytes(KvType::Q8_0, kQkHeadDim);

inline constexpr size_t kv_row_bytes(KvType type) {
    return am::kv_row_bytes(type, kQkHeadDim);
}

} // namespace am::kernels::mla_detail
