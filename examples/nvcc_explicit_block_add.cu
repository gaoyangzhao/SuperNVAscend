/*
 * SPDX-License-Identifier: Apache-2.0
 * Explicit logical-block-ID validation example.
 */

#include <stdint.h>

extern "C" __global__ void BlockAdd(
    const uint64_t* inputA, const uint64_t* inputB, uint64_t* output)
{
    uint64_t block = blockIdx.x;
    output[block] = inputA[block] + inputB[block];
}
