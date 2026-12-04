#pragma once

#include <cstdint>
#include <string_view>

namespace am {

// Values are ggml_type ids as stored in GGUF files (ggml.h). Ids not listed here fail at load.
enum class QuantType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
};

// The single table that describes every type's storage. Whether a type has kernels is a separate
// question answered by the kernels module (ARCHITECTURE.md section 3, variation points).
struct QuantInfo {
    std::string_view name;
    uint32_t block_elems; // weights per block
    uint32_t block_bytes; // bytes per block
};

// nullptr for ids this build doesn't know.
const QuantInfo* quant_info(QuantType type);

// Bytes of one row of n elements; n must be a multiple of block_elems.
inline uint64_t row_bytes(const QuantInfo& q, int64_t n) {
    return uint64_t(n) / q.block_elems * q.block_bytes;
}

} // namespace am
