// SPDX-License-Identifier: Apache-2.0
#include "super_launcher.h"

#include <cstdio>
#include <vector>

int main()
{
    constexpr int N = 32;
    constexpr std::uint64_t count = N + 2;
    constexpr int guard = 0x5A5A;
    std::vector<int> input(count), output(count, guard);
    for (int i = 0; i < N; ++i) input[i] = i - 16;
    SuperContext* context = nullptr;
    if (SuperOpen("nested_calls.o", 0, &context) != 0) return 1;
    void* raw_input = nullptr;
    void* raw_output = nullptr;
    std::size_t bytes = count * sizeof(int);
    if (aclrtMalloc(&raw_input, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&raw_output, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return 1;
    auto* device_input = static_cast<int*>(raw_input);
    auto* device_output = static_cast<int*>(raw_output);
    if (aclrtMemcpy(device_input, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(device_output, bytes, output.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        SuperLaunchNestedCallKernel(context, device_input, count, device_output, count, N, 4, 8) != 0 ||
        aclrtSynchronizeStream(SuperStream(context)) != ACL_SUCCESS ||
        aclrtMemcpy(output.data(), bytes, device_output, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        return 1;
    for (int i = 0; i < N; ++i) {
        int expected = input[i] < 0 ? -2 * input[i] + 3 : 2 * input[i] + 1;
        if (output[i] != expected) return 1;
    }
    if (output[N] != guard || output[N + 1] != guard) return 1;
    std::printf("PASS nested multi-block native device calls\n");
    aclrtFree(raw_input);
    aclrtFree(raw_output);
    SuperClose(context);
    return 0;
}
