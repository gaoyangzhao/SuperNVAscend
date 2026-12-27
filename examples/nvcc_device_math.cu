// SPDX-License-Identifier: Apache-2.0
__device__ float DeviceAffine(float value, float scale, float bias)
{
    return value * scale + bias;
}

__device__ int DevicePositive(int value)
{
    return value > 0 ? value : 0;
}
