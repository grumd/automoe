#pragma once

// The quant types that have GPU matmul kernels. Adding a type means: a row here, its QuantTraits specialization
// (quant_traits.cuh) with its ported device functions, and a line in the oracle test's type list
// (ARCHITECTURE.md section 3, variation points).
#define AM_GPU_QUANT_TYPES(X) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K)
