#include "gguf/quant.h"

#include <doctest.h>

using am::QuantType;

// The enum and the table are both generated from AM_QUANT_TYPES, so this walks every enum value.
#define CHECK_ROW(type, id, elems, bytes)                                                                              \
    {                                                                                                                  \
        const am::QuantInfo* q = am::quant_info(QuantType::type);                                                      \
        REQUIRE(q != nullptr);                                                                                         \
        CHECK(uint32_t(QuantType::type) == id);                                                                        \
        CHECK(q->name == #type);                                                                                       \
        CHECK(q->block_elems == elems);                                                                                \
        CHECK(q->block_bytes == bytes);                                                                                \
    }

TEST_CASE("every quant type has a row that matches its list entry") {
    AM_QUANT_TYPES(CHECK_ROW);
}
#undef CHECK_ROW

TEST_CASE("ids missing from the list have no row") {
    // 4, 5, 31-33 and 36-38 are removed from ggml; 34, 35 (TQ1_0, TQ2_0) are not supported; 44 is GGML_TYPE_COUNT.
    for (uint32_t id : {4u, 5u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 44u, 1000u})
        CHECK(am::quant_info(QuantType(id)) == nullptr);
}

TEST_CASE("spot checks against ggml type_traits") {
    struct Want {
        QuantType type;
        uint32_t elems, bytes;
    };
    for (Want w : {Want{QuantType::F32, 1, 4}, Want{QuantType::F16, 1, 2}, Want{QuantType::Q8_0, 32, 34},
                   Want{QuantType::Q4_K, 256, 144}, Want{QuantType::Q5_K, 256, 176}, Want{QuantType::Q6_K, 256, 210},
                   Want{QuantType::IQ4_XS, 256, 136}, Want{QuantType::MXFP4, 32, 17}}) {
        const am::QuantInfo* q = am::quant_info(w.type);
        REQUIRE(q != nullptr);
        CHECK(q->block_elems == w.elems);
        CHECK(q->block_bytes == w.bytes);
    }
    CHECK(am::row_bytes(*am::quant_info(QuantType::Q4_K), 5120) == 20 * 144);
    CHECK(am::row_bytes(*am::quant_info(QuantType::F32), 7) == 28);
}
