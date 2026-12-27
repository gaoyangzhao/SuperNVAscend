/*
 * Copyright 2021 Mark Bauer
 * SPDX-License-Identifier: LGPL-3.0-or-later
 * Float two-input specialization of upstream/kernels/add.cu.
 */
#include <cuda_runtime.h>

extern "C" __global__ void CuspAddFloatKernel(
    const float *in1, const float *in2, float *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = in1[i] + in2[i];
    }
}
