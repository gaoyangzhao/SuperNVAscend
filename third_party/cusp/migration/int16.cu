// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void CuspAddInt16Kernel(
    const int16_t *in1, const int16_t *in2, int16_t *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in1[i] + in2[i];
}

extern "C" __global__ void CuspMultiplyInt16Kernel(
    const int16_t *in1, const int16_t *in2, int16_t *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in1[i] * in2[i];
}

extern "C" __global__ void CuspDivideInt16Kernel(
    const int16_t *in1, const int16_t *in2, int16_t *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in1[i] / in2[i];
}

extern "C" __global__ void CuspMultiplyConstInt16Kernel(
    const int16_t *in, int16_t *out, int16_t k, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] * k;
}
