// SPDX-License-Identifier: Apache-2.0
__device__ __attribute__((noinline)) int DeviceDouble(int value)
{
    return value * 2;
}

__device__ __attribute__((noinline)) int DeviceNested(int value)
{
    if (value < 0) {
        return DeviceDouble(-value) + 3;
    }
    return DeviceDouble(value) + 1;
}
