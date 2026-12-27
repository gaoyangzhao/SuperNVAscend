// SPDX-License-Identifier: Apache-2.0
__device__ __attribute__((noinline)) int DeviceNested(int value);

extern "C" __global__ void NestedCallKernel(const int* input, int* output, int N)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        output[index] = DeviceNested(input[index]);
    }
}
