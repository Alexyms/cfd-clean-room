// A block's reductions on the device (prompts 100 and 101): the largest of the
// threads' magnitudes, a NaN kept, and the last block of a grid to finish.
// Shared by the reduction plans (reductions.cu) and the class step
// (transport.cu).

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace cfdcore::cuda::detail {

// The larger of two magnitudes, a NaN kept: once either is a NaN the result is
// one, since every comparison with a NaN is false.
__device__ __forceinline__ double larger(double m, double v) {
    return (v > m || v != v) ? v : m;
}

// A block's largest by warp shuffles, then across the block's warps; the
// result is thread 0's. The block's blockDim.x is a multiple of 32. Every
// thread of the block calls it; a second call in one kernel needs a
// __syncthreads before it, since the warps' values share one array.
__device__ inline double block_largest(double v) {
    __shared__ double warp_values[32];
    for (int offset = 16; offset > 0; offset /= 2) {
        v = larger(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    if (lane == 0) {
        warp_values[warp] = v;
    }
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? warp_values[lane] : 0.0;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset /= 2) {
            v = larger(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
    }
    return v;
}

// Whether this block is the last of the grid to reach this call: each block's
// thread 0 counts its arrival on `counter` after a fence that makes the
// block's writes before the call visible to the grid, and the block that
// counts gridDim.x is the last; it sets the counter back to zero for the next
// launch, and its threads see every other block's writes. Every thread of the
// block calls it, after its own writes; the answer is the block's.
__device__ inline bool last_block(unsigned* counter) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned arrived = atomicAdd(counter, 1u);
        last = arrived + 1 == gridDim.x;
        if (last) {
            *counter = 0;
        }
    }
    __syncthreads();
    if (last) {
        __threadfence();
    }
    return last;
}

}  // namespace cfdcore::cuda::detail
