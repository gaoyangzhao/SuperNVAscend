// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

extern "C" __global__ void SharedReverseKernel(const uint64_t* input, uint64_t* output)
{
    __shared__ uint64_t tile[8];
    uint64_t thread = threadIdx.x;
    uint64_t index = blockIdx.x * blockDim.x + thread;
    tile[thread] = input[index] + 1;
    __syncthreads();
    output[index] = tile[blockDim.x - 1 - thread] * 2;
}
