// SPDX-License-Identifier: Apache-2.0
__device__ __attribute__((noinline)) int DeviceRecursive(int value)
{
    if (value <= 1) return 1;
    return value * DeviceRecursive(value - 1);
}

extern "C" __global__ void RecursiveCallKernel(const int* input, int* output, int N)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) output[index] = DeviceRecursive(input[index]);
}
