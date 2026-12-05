#pragma once

// The quant types that have GPU matmul kernels. gpu_supports(), every dispatch switch and the oracle test iterate
// this list, so adding a type means a row here and its QuantTraits specialization (quant_traits.cuh) with its
// ported device functions (ARCHITECTURE.md section 3, variation points).
#define AM_GPU_QUANT_TYPES(X) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K)
