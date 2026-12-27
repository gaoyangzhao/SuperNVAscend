// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

__device__ float CuspComplexMultiplyReal(float ar, float ai, float br, float bi);
__device__ float CuspComplexMultiplyImag(float ar, float ai, float br, float bi);

extern "C" __global__ void CuspAddComplexFloatKernel(
    const float *in1, const float *in2, float *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int j = 2 * i;
        out[j] = in1[j] + in2[j];
        out[j + 1] = in1[j + 1] + in2[j + 1];
    }
}

extern "C" __global__ void CuspMultiplyComplexFloatKernel(
    const float *in1, const float *in2, float *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int j = 2 * i;
        float ar = in1[j], ai = in1[j + 1];
        float br = in2[j], bi = in2[j + 1];
        out[j] = CuspComplexMultiplyReal(ar, ai, br, bi);
        out[j + 1] = CuspComplexMultiplyImag(ar, ai, br, bi);
    }
}

extern "C" __global__ void CuspDivideComplexFloatKernel(
    const float *in1, const float *in2, float *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int j = 2 * i;
        float ar = in1[j], ai = in1[j + 1];
        float br = in2[j], bi = in2[j + 1];
        float denominator = br * br + bi * bi;
        out[j] = (ar * br + ai * bi) / denominator;
        out[j + 1] = (ai * br - ar * bi) / denominator;
    }
}

extern "C" __global__ void CuspMultiplyConstComplexFloatKernel(
    const float *in, float *out, float k_real, float k_imag, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int j = 2 * i;
        float ar = in[j], ai = in[j + 1];
        out[j] = CuspComplexMultiplyReal(ar, ai, k_real, k_imag);
        out[j + 1] = CuspComplexMultiplyImag(ar, ai, k_real, k_imag);
    }
}
