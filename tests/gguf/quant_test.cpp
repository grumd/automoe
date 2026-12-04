#include "gguf/quant.h"

#include <doctest.h>
#include <string_view>

using am::QuantType;

namespace {

struct Want {
    QuantType type;
    std::string_view name;
    uint32_t id, elems, bytes;
};

// Written independently of AM_QUANT_TYPES: ids from ggml.h, block sizes from the static_asserts on
// sizeof(block_*) in ggml/src/ggml-common.h and from type_traits in ggml/src/ggml.c, at llama.cpp c59af87cb.
// ggml_half is 2 bytes, QK_K is 256, K_SCALE_SIZE is 12, IQ3S_N_SCALE is QK_K/64.
constexpr uint32_t QK_K = 256, half = 2;
constexpr Want kGgml[] = {
    {QuantType::F32, "F32", 0, 1, 4},
    {QuantType::F16, "F16", 1, 1, half},
    {QuantType::Q4_0, "Q4_0", 2, 32, half + 32 / 2},
    {QuantType::Q4_1, "Q4_1", 3, 32, 2 * half + 32 / 2},
    {QuantType::Q5_0, "Q5_0", 6, 32, half + 4 + 32 / 2},
    {QuantType::Q5_1, "Q5_1", 7, 32, 2 * half + 4 + 32 / 2},
    {QuantType::Q8_0, "Q8_0", 8, 32, half + 32},
    {QuantType::Q8_1, "Q8_1", 9, 32, 2 * half + 32},
    {QuantType::Q2_K, "Q2_K", 10, QK_K, 2 * half + QK_K / 16 + QK_K / 4},
    {QuantType::Q3_K, "Q3_K", 11, QK_K, half + QK_K / 4 + QK_K / 8 + 12},
    {QuantType::Q4_K, "Q4_K", 12, QK_K, 2 * half + 12 + QK_K / 2},
    {QuantType::Q5_K, "Q5_K", 13, QK_K, 2 * half + 12 + QK_K / 2 + QK_K / 8},
    {QuantType::Q6_K, "Q6_K", 14, QK_K, half + QK_K / 16 + 3 * QK_K / 4},
    {QuantType::Q8_K, "Q8_K", 15, QK_K, 4 + QK_K + QK_K / 16 * 2},
    {QuantType::IQ2_XXS, "IQ2_XXS", 16, QK_K, half + QK_K / 8 * 2},
    {QuantType::IQ2_XS, "IQ2_XS", 17, QK_K, half + QK_K / 8 * 2 + QK_K / 32},
    {QuantType::IQ3_XXS, "IQ3_XXS", 18, QK_K, half + 3 * (QK_K / 8)},
    {QuantType::IQ1_S, "IQ1_S", 19, QK_K, half + QK_K / 8 + QK_K / 16},
    {QuantType::IQ4_NL, "IQ4_NL", 20, 32, half + 32 / 2},
    {QuantType::IQ3_S, "IQ3_S", 21, QK_K, half + 13 * (QK_K / 32) + QK_K / 64},
    {QuantType::IQ2_S, "IQ2_S", 22, QK_K, half + QK_K / 4 + QK_K / 16},
    {QuantType::IQ4_XS, "IQ4_XS", 23, QK_K, half + 2 + QK_K / 64 + QK_K / 2},
    {QuantType::I8, "I8", 24, 1, 1},
    {QuantType::I16, "I16", 25, 1, 2},
    {QuantType::I32, "I32", 26, 1, 4},
    {QuantType::I64, "I64", 27, 1, 8},
    {QuantType::F64, "F64", 28, 1, 8},
    {QuantType::IQ1_M, "IQ1_M", 29, QK_K, QK_K / 8 + QK_K / 16 + QK_K / 32},
    {QuantType::BF16, "BF16", 30, 1, 2},
    {QuantType::MXFP4, "MXFP4", 39, 32, 1 + 32 / 2},
    {QuantType::NVFP4, "NVFP4", 40, 64, 1 * (64 / 16) + 64 / 2},
    {QuantType::Q1_0, "Q1_0", 41, 128, half + 128 / 8},
    {QuantType::Q2_0, "Q2_0", 42, 64, half + 64 / 4},
    {QuantType::F8_E4M3, "F8_E4M3", 43, 1, 1},
};

const Want* ggml_row(QuantType type) {
    for (const Want& w : kGgml)
        if (w.type == type)
            return &w;
    return nullptr;
}

} // namespace

TEST_CASE("the quant table matches ggml for every type") {
    for (const Want& w : kGgml) {
        INFO(w.name);
        CHECK(uint32_t(w.type) == w.id);
        const am::QuantInfo* q = am::quant_info(w.type);
        REQUIRE(q != nullptr);
        CHECK(q->name == w.name);
        CHECK(q->block_elems == w.elems);
        CHECK(q->block_bytes == w.bytes);
    }
}

// Adding a type to AM_QUANT_TYPES without adding it above fails here.
#define CHECK_LISTED(type, id, elems, bytes)                                                                           \
    CHECK_MESSAGE(ggml_row(QuantType::type) != nullptr, #type " is not in kGgml");
TEST_CASE("every enum value is in the independent list") {
    AM_QUANT_TYPES(CHECK_LISTED);
}
#undef CHECK_LISTED

TEST_CASE("ids missing from the list have no row") {
    // 4, 5, 31-33 and 36-38 are removed from ggml; 34, 35 (TQ1_0, TQ2_0) are not supported; 44 is GGML_TYPE_COUNT.
    for (uint32_t id : {4u, 5u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 44u, 1000u})
        CHECK(am::quant_info(QuantType(id)) == nullptr);
}

TEST_CASE("row_bytes") {
    CHECK(am::row_bytes(*am::quant_info(QuantType::Q4_K), 5120) == 20 * 144);
    CHECK(am::row_bytes(*am::quant_info(QuantType::F32), 7) == 28);
}
