// The attention kernel variants with 32 or 64 Q columns per block: prefill chunks, where a block's Q tile shares
// every K/V tile it loads.

#include "kernels/attention/attend_mma.cuh"

namespace am::kernels::attn {

std::span<const Variant> prefill_variants() {
    static const Variant variants[] = {
#define AM_ATTN_SHAPE(D, n1, n2) variant<D, n1, n2, KvType::F16>(), variant<D, n1, n2, KvType::Q8_0>()
#define AM_ATTN_D(D)                                                                                                  \
    AM_ATTN_SHAPE(D, 32, 1), AM_ATTN_SHAPE(D, 64, 1), AM_ATTN_SHAPE(D, 16, 2), AM_ATTN_SHAPE(D, 32, 2),               \
        AM_ATTN_SHAPE(D, 8, 4), AM_ATTN_SHAPE(D, 16, 4), AM_ATTN_SHAPE(D, 4, 8), AM_ATTN_SHAPE(D, 8, 8)
        AM_ATTN_D(64),
        AM_ATTN_D(128),
        AM_ATTN_D(256),
#undef AM_ATTN_D
        variant<512, 16, 2, KvType::F16>(), variant<512, 16, 2, KvType::Q8_0>(),
        variant<512, 32, 2, KvType::F16>(), variant<512, 32, 2, KvType::Q8_0>(),
        variant<512, 8, 4, KvType::F16>(), variant<512, 8, 4, KvType::Q8_0>(),
        variant<512, 16, 4, KvType::F16>(), variant<512, 16, 4, KvType::Q8_0>(),
        variant<512, 4, 8, KvType::F16>(), variant<512, 4, 8, KvType::Q8_0>(),
        variant<512, 8, 8, KvType::F16>(), variant<512, 8, 8, KvType::Q8_0>(),
    };
    return variants;
}

} // namespace am::kernels::attn
