// The attention kernel variants with up to 16 Q columns per block: decode, speculative verify and short steps. Their
// small tiles split the context over blocks (attention.cu picks the split count).

#include "kernels/attention/attend_mma.cuh"

namespace am::kernels::attn {

std::span<const Variant> decode_variants() {
    static const Variant variants[] = {
#define AM_ATTN_D(D)                                                                                                  \
    variant<D, 8, 1>(), variant<D, 16, 1>(), variant<D, 4, 2>(), variant<D, 8, 2>(), variant<D, 2, 4>(),              \
        variant<D, 4, 4>(), variant<D, 1, 8>(), variant<D, 2, 8>()
        AM_ATTN_D(64),
        AM_ATTN_D(128),
        AM_ATTN_D(256),
#undef AM_ATTN_D
        // D = 512 has no single-head tiles (ggml neither): GQA 1 pads to 2 heads per tile.
        variant<512, 4, 2>(),
        variant<512, 8, 2>(),
        variant<512, 2, 4>(),
        variant<512, 4, 4>(),
        variant<512, 1, 8>(),
        variant<512, 2, 8>(),
    };
    return variants;
}

} // namespace am::kernels::attn
