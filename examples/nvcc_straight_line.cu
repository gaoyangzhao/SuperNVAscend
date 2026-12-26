// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

extern "C" __global__ void CopyKernel(
    const uint64_t* input, uint64_t* output)
{
    output[blockIdx.x] = input[blockIdx.x];
}

extern "C" __global__ void VolatileCopyKernel(
    const volatile uint64_t* input, volatile uint64_t* output)
{
    output[blockIdx.x] = input[blockIdx.x];
}

extern "C" __global__ void ScaleKernel(
    const uint64_t* input, uint64_t* output, uint64_t scale)
{
    uint64_t block = blockIdx.x;
    output[block] = input[block] * scale;
}

extern "C" __global__ void AffineKernel(
    const uint64_t* input, uint64_t* output, uint64_t scale, uint64_t bias)
{
    uint64_t block = blockIdx.x;
    output[block] = input[block] * scale + bias;
}

extern "C" __global__ void AxpyKernel(
    const float* inputX, const float* inputY, float* output, float alpha)
{
    uint64_t block = blockIdx.x;
    output[block] = alpha * inputX[block] + inputY[block];
}
