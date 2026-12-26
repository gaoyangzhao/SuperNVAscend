// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

extern "C" __global__ void ConditionalScaleKernel(
    const uint64_t* input, volatile uint64_t* output, uint64_t scale, uint64_t count)
{
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    uint64_t value = input[index];
    if (value & 1)
        output[index] = value * scale;
    else
        output[index] = value + scale;
}

extern "C" __global__ void LoopSumKernel(
    const volatile uint64_t* input, uint64_t* output, uint64_t iterations)
{
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t sum = 0;
    for (uint64_t step = 0; step < iterations; ++step)
        sum += input[index] + step;
    output[index] = sum;
}
