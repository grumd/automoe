// The attention kernel variants with 32 or 64 Q columns per block: prefill chunks, where a block's Q tile shares
// every K/V tile it loads.

#include "kernels/attention/attend_mma.cuh"

namespace am::kernels::attn {

std::span<const Variant> prefill_variants() {
    static const Variant variants[] = {
#define AM_ATTN_D(D)                                                                                                  \
    variant<D, 32, 1>(), variant<D, 64, 1>(), variant<D, 16, 2>(), variant<D, 32, 2>(), variant<D, 8, 4>(),           \
        variant<D, 16, 4>(), variant<D, 4, 8>(), variant<D, 8, 8>()
        AM_ATTN_D(64),
        AM_ATTN_D(128),
        AM_ATTN_D(256),
#undef AM_ATTN_D
        variant<512, 16, 2>(),
        variant<512, 32, 2>(),
        variant<512, 8, 4>(),
        variant<512, 16, 4>(),
        variant<512, 4, 8>(),
        variant<512, 8, 8>(),
    };
    return variants;
}

} // namespace am::kernels::attn
