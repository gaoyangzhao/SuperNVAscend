// SPDX-License-Identifier: Apache-2.0
__device__ float DeviceAffine(float value, float scale, float bias);
__device__ int DevicePositive(int value);

extern "C" __global__ void DeviceCallF32Kernel(
    const float* input, float* output, float scale, float bias, int N)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        output[index] = DeviceAffine(input[index], scale, bias);
    }
}

extern "C" __global__ void DeviceCallI32Kernel(
    const int* input, int* output, int N)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        output[index] = DevicePositive(input[index]);
    }
}
