#include "gguf/quant.h"

namespace am {

const QuantInfo* quant_info(QuantType type) {
    switch (type) {
#define AM_QUANT_CASE_(name, id, elems, bytes)                                                                         \
    case QuantType::name: {                                                                                            \
        static constexpr QuantInfo info{#name, elems, bytes};                                                          \
        return &info;                                                                                                  \
    }
        AM_QUANT_TYPES(AM_QUANT_CASE_)
#undef AM_QUANT_CASE_
    }
    return nullptr;
}

} // namespace am
