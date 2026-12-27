// SPDX-License-Identifier: Apache-2.0
__device__ __attribute__((noinline)) int DeviceNoInline(int value)
{
    return value + 1;
}

extern "C" __global__ void BadDeviceCallKernel(const int* input, int* output, int N)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        output[index] = DeviceNoInline(input[index]);
    }
}
