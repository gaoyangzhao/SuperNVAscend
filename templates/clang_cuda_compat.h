#pragma once

#ifndef __CUDACC__
#define __CUDACC__ 1
#endif

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ static __attribute__((address_space(3)))
#define __forceinline__ inline __attribute__((always_inline))

struct SuperCudaDim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
};

extern __device__ SuperCudaDim3 blockIdx;
extern __device__ SuperCudaDim3 blockDim;
extern __device__ SuperCudaDim3 threadIdx;
extern __device__ SuperCudaDim3 gridDim;

extern "C" __device__ __attribute__((convergent)) void SuperCudaSyncThreads();
#define __syncthreads SuperCudaSyncThreads
