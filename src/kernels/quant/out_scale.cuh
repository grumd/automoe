#pragma once

#include <cstdint>

namespace am::kernels {

// What a matmul multiplies its output by (the .scale of NVFP4 weights): one value for a dense weight, one per expert
// for a bank. Passed to the kernels by value.
struct OutScale {
    float dense = 1.0f;
    const float* per_expert = nullptr;   // bank only, may be null
    const int32_t* expert_ids = nullptr; // the expert of each route, where the matmul's own ids are cache slots

    // Of the route at index `route` of the ids, which selected matrix `matrix` of the bank.
    __device__ __forceinline__ float routed(int64_t route, int matrix) const {
        return per_expert ? per_expert[expert_ids ? expert_ids[route] : matrix] : 1.0f;
    }
};

} // namespace am::kernels
