// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

extern "C" __global__ void RightKernel(const uint64_t* input, uint64_t* output)
{
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    output[index] = input[index] * 2;
}
