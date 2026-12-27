// SPDX-License-Identifier: Apache-2.0
#include "super_launcher.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main()
{
    constexpr int N = 32;
    constexpr std::uint64_t count = N + 2;
    constexpr float guard = -777.0F;
    std::vector<float> input(count), output(count, guard);
    for (int i = 0; i < N; ++i) input[i] = 0.25F * i;
    SuperContext* context = nullptr;
    if (SuperOpen("grid_dim.o", 0, &context) != 0) return 1;
    void* raw_input = nullptr;
    void* raw_output = nullptr;
    std::size_t bytes = count * sizeof(float);
    if (aclrtMalloc(&raw_input, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&raw_output, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return 1;
    auto* device_input = static_cast<float*>(raw_input);
    auto* device_output = static_cast<float*>(raw_output);
    if (aclrtMemcpy(device_input, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        return 1;
    for (int grid : {4, 2}) {
        std::fill(output.begin(), output.end(), guard);
        if (aclrtMemcpy(device_output, bytes, output.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            SuperLaunchGridDimKernel(context, device_input, count, device_output, count,
                                     grid * 8, grid, 8) != 0 ||
            aclrtSynchronizeStream(SuperStream(context)) != ACL_SUCCESS ||
            aclrtMemcpy(output.data(), bytes, device_output, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
            return 1;
        for (int i = 0; i < grid * 8; ++i)
            if (std::fabs(output[i] - (input[i] + grid)) > 1e-6F) return 1;
        if (output[N] != guard || output[N + 1] != guard) return 1;
    }
    std::printf("PASS dynamic gridDim.x\n");
    aclrtFree(raw_input);
    aclrtFree(raw_output);
    SuperClose(context);
    return 0;
}
