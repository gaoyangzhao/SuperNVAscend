// SPDX-License-Identifier: Apache-2.0
extern "C" __global__ void ThreeDKernel(const int* input, int* output, int N)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    int plane = gridDim.x * blockDim.x * gridDim.y * blockDim.y;
    int index = z * plane + y * gridDim.x * blockDim.x + x;
    if (index < N) output[index] = input[index] + 1;
}
