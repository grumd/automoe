#pragma once

// The q8_1 copy of a producer's activation, for the consumers that take the mmvq path.

#include <cstdint>

namespace am::kernels {

// A producer's optional q8_1 output: `n_tokens` rows of the mmvq q8_1 layout of an `n_in`-wide activation
// (kernels::q8_1_bytes). data == nullptr means the producer writes only its fp32 output, as before. The bytes are
// quantize_row_q8_1's, so a consumer whose path is mmvq takes this copy instead of quantizing its own.
struct Q8_1Out {
    void* data = nullptr;
    int64_t n_in = 0;
};

} // namespace am::kernels
