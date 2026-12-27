// SPDX-License-Identifier: Apache-2.0
extern "C" __global__ void GridDimKernel(const float* input, float* output, int N)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        output[index] = input[index] + gridDim.x;
    }
}
