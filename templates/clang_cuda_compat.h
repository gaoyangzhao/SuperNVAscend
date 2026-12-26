#pragma once

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __forceinline__ inline __attribute__((always_inline))

struct SuperCudaDim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
};

extern __device__ SuperCudaDim3 blockIdx;
