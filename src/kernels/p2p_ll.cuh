#pragma once

// Reusable device side of the 1-CTA Lowtide/direct P2P all-reduce (see kernels/comm.h): each float is sent to the
// peer's fixed inbox line as (bits, flag) and the peer value is read back from this rank's inbox. The sequence
// counter lives on the device so captures stay graph replayable; one call advances it and alternates 2 parity
// slots. Fused kernels (RMS norm, wide-residual write) use the same helpers so the all-reduce protocol has one
// implementation.

#include <cstdint>
#include <cuda_runtime.h>

namespace am::kernels {

struct P2pLlCall {
    uint64_t seq = 0;
    uint32_t flag = 0;
    int64_t off = 0;
};

__device__ __forceinline__ P2pLlCall p2p_ll_begin(uint64_t* seq_dev, int64_t slot_lines) {
    const uint64_t seq = *seq_dev + 1;
    uint32_t flag = static_cast<uint32_t>(seq);
    if (flag == 0u)
        flag = 1u; // never emit 0, the initial zeroed inbox state
    return {.seq = seq, .flag = flag, .off = static_cast<int64_t>(seq & 1u) * slot_lines};
}

__device__ __forceinline__ void p2p_ll_store(uint2* peer_lines, int64_t idx, uint32_t bits, uint32_t flag) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(peer_lines + idx), "r"(bits), "r"(flag) : "memory");
}

__device__ __forceinline__ float p2p_ll_wait_value(const uint2* my_lines, int64_t idx, uint32_t flag) {
    uint32_t d, f;
    do {
        asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                     : "=r"(d), "=r"(f)
                     : "l"(my_lines + idx)
                     : "memory");
    } while (f != flag);
    return __uint_as_float(d);
}

__device__ __forceinline__ void p2p_ll_end(uint64_t* seq_dev, uint64_t seq) {
    __syncthreads();
    if (threadIdx.x == 0)
        *seq_dev = seq;
}

} // namespace am::kernels
