// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

extern "C" __global__ void BadDivideKernel(
    const uint64_t* input, uint64_t* output, uint64_t divisor)
{
    uint64_t index = blockIdx.x;
    output[index] = input[index] / divisor;
}
