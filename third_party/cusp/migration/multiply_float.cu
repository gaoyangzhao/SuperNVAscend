// SPDX-License-Identifier: Apache-2.0
// Float two-input specialization of upstream/kernels/multiply.cu.
#include <cuda_runtime.h>

extern "C" __global__ void CuspMultiplyFloatKernel(
    const float *in1, const float *in2, float *out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = in1[i] * in2[i];
    }
}
