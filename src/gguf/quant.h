#pragma once

#include <cstdint>
#include <string_view>

namespace am {

// The one list of quant types: X(name, ggml_type id, weights per block, bytes per block). Ids, block sizes
// and names match ggml's type_traits and gguf-py at llama.cpp c59af87cb. Ids not listed here fail at load.
#define AM_QUANT_TYPES(X)                                                                                              \
    X(F32, 0, 1, 4)                                                                                                    \
    X(F16, 1, 1, 2)                                                                                                    \
    X(Q4_0, 2, 32, 18)                                                                                                 \
    X(Q4_1, 3, 32, 20)                                                                                                 \
    X(Q5_0, 6, 32, 22)                                                                                                 \
    X(Q5_1, 7, 32, 24)                                                                                                 \
    X(Q8_0, 8, 32, 34)                                                                                                 \
    X(Q8_1, 9, 32, 36)                                                                                                 \
    X(Q2_K, 10, 256, 84)                                                                                               \
    X(Q3_K, 11, 256, 110)                                                                                              \
    X(Q4_K, 12, 256, 144)                                                                                              \
    X(Q5_K, 13, 256, 176)                                                                                              \
    X(Q6_K, 14, 256, 210)                                                                                              \
    X(Q8_K, 15, 256, 292)                                                                                              \
    X(IQ2_XXS, 16, 256, 66)                                                                                            \
    X(IQ2_XS, 17, 256, 74)                                                                                             \
    X(IQ3_XXS, 18, 256, 98)                                                                                            \
    X(IQ1_S, 19, 256, 50)                                                                                              \
    X(IQ4_NL, 20, 32, 18)                                                                                              \
    X(IQ3_S, 21, 256, 110)                                                                                             \
    X(IQ2_S, 22, 256, 82)                                                                                              \
    X(IQ4_XS, 23, 256, 136)                                                                                            \
    X(I8, 24, 1, 1)                                                                                                    \
    X(I16, 25, 1, 2)                                                                                                   \
    X(I32, 26, 1, 4)                                                                                                   \
    X(I64, 27, 1, 8)                                                                                                   \
    X(F64, 28, 1, 8)                                                                                                   \
    X(IQ1_M, 29, 256, 56)                                                                                              \
    X(BF16, 30, 1, 2)                                                                                                  \
    X(MXFP4, 39, 32, 17)                                                                                               \
    X(NVFP4, 40, 64, 36)                                                                                               \
    X(Q1_0, 41, 128, 18)                                                                                               \
    X(Q2_0, 42, 64, 18)                                                                                                \
    X(F8_E4M3, 43, 1, 1)

// Values are ggml_type ids as stored in GGUF files (ggml.h).
enum class QuantType : uint32_t {
#define AM_QUANT_ENUM_(name, id, elems, bytes) name = id,
    AM_QUANT_TYPES(AM_QUANT_ENUM_)
#undef AM_QUANT_ENUM_
};

// The single table that describes every type's storage. Whether a type has kernels is a separate
// question answered by the kernels module (ARCHITECTURE.md section 3, variation points).
struct QuantInfo {
    std::string_view name; // the enum name, as gguf-py spells it
    uint32_t block_elems;  // weights per block
    uint32_t block_bytes;  // bytes per block
};

// nullptr for ids this build doesn't know.
const QuantInfo* quant_info(QuantType type);

// Compile-time block geometry derived directly from AM_QUANT_TYPES.
constexpr uint32_t quant_block_elems(QuantType type) {
    switch (type) {
#define AM_QUANT_ELEMS_(name, id, elems, bytes)                                                                        \
    case QuantType::name:                                                                                              \
        return elems;
        AM_QUANT_TYPES(AM_QUANT_ELEMS_)
#undef AM_QUANT_ELEMS_
    }
    return 0;
}

constexpr uint32_t quant_block_bytes(QuantType type) {
    switch (type) {
#define AM_QUANT_BYTES_(name, id, elems, bytes)                                                                        \
    case QuantType::name:                                                                                              \
        return bytes;
        AM_QUANT_TYPES(AM_QUANT_BYTES_)
#undef AM_QUANT_BYTES_
    }
    return 0;
}

// Formats whose stored values lack a full-range block scale and may carry an external GGUF .scale / .input_scale
// tensor (matches ggml_needs_scale).
constexpr bool quant_has_tensor_scale(QuantType type) {
    return type == QuantType::NVFP4 || type == QuantType::F8_E4M3;
}

// Bytes of one row of n elements; n must be a multiple of block_elems.
inline uint64_t row_bytes(const QuantInfo& q, int64_t n) {
    return uint64_t(n) / q.block_elems * q.block_bytes;
}

// KV cache storage format for attention K/V slabs.
// Q8_0 packs each (token, kv_head) row as 16-byte-aligned:
//   [int8_t qs[head_dim] | half d[head_dim / 32] | pad_to_16B]
enum class KvType : uint8_t { F16, Q8_0 };

inline constexpr int64_t kKvQ8GroupSize = 32;

constexpr size_t kv_row_bytes(KvType type, int64_t head_dim) {
    switch (type) {
    case KvType::F16:
        return size_t(head_dim) * sizeof(uint16_t);
    case KvType::Q8_0:
        return (size_t(head_dim) + size_t(head_dim / kKvQ8GroupSize) * sizeof(uint16_t) + 15u) & ~size_t(15u);
    }
    return 0;
}

constexpr const char* kv_type_name(KvType type) {
    switch (type) {
    case KvType::F16:
        return "f16";
    case KvType::Q8_0:
        return "q8_0";
    }
    return "unknown";
}

} // namespace am
