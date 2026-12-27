/*
 * Copyright 2021 Josh Morman, Mark Bauer
 * SPDX-License-Identifier: Apache-2.0
 * Float specialization of upstream/kernels/multiply_const.cu.
 */
#include <cuda_runtime.h>

extern "C" __global__ void CuspMultiplyConstFloatKernel(
    const float *in, float *out, float k, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = in[i] * k;
    }
}
