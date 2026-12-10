#pragma once

// The packed two-element operand types of the float tensor-core kernels (quant/mma.cuh's f16 and bf16 tiles), and the
// round-to-nearest conversion of two fp32 values those kernels use when staging activations.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace am::kernels {

template <typename T>
struct Packed2;

template <>
struct Packed2<nv_bfloat16> {
    using type = nv_bfloat162;
    static __device__ __forceinline__ type of(float lo, float hi) { return __floats2bfloat162_rn(lo, hi); }
};

template <>
struct Packed2<__half> {
    using type = __half2;
    static __device__ __forceinline__ type of(float lo, float hi) { return __floats2half2_rn(lo, hi); }
};

} // namespace am::kernels
