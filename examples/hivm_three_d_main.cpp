// SPDX-License-Identifier: Apache-2.0
#include "super_launcher.h"

#include <algorithm>
#include <cstdio>
#include <vector>

int main()
{
    constexpr int N = 64;
    constexpr std::uint64_t count = N + 2;
    constexpr int guard = 0x5A5A;
    std::vector<int> input(count), output(count, guard);
    for (int i = 0; i < N; ++i) input[i] = i * 3;
    SuperContext* context = nullptr;
    int openStatus = SuperOpen("three_d.o", 0, &context);
    if (openStatus != 0) {
        std::fprintf(stderr, "SuperOpen failed: %d\n", openStatus);
        return 1;
    }
    void* raw_input = nullptr;
    void* raw_output = nullptr;
    std::size_t bytes = count * sizeof(int);
    if (aclrtMalloc(&raw_input, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&raw_output, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return 1;
    auto* device_input = static_cast<int*>(raw_input);
    auto* device_output = static_cast<int*>(raw_output);
    if (aclrtMemcpy(device_input, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        return 1;
    for (int mode = 0; mode < 2; ++mode) {
        std::fill(output.begin(), output.end(), guard);
        if (aclrtMemcpy(device_output, bytes, output.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
            return 1;
        int status = mode == 0
            ? SuperLaunchThreeDKernel3D(context, device_input, count, device_output, count, N,
                                        2, 2, 2, 2, 2, 2)
            : SuperLaunchThreeDKernel(context, device_input, count, device_output, count, N, 8, 8);
        if (status != 0) {
            std::fprintf(stderr, "launch failed for mode %d: %d\n", mode, status);
            return 1;
        }
        int syncStatus = aclrtSynchronizeStream(SuperStream(context));
        if (syncStatus != ACL_SUCCESS) {
            std::fprintf(stderr, "synchronization failed for mode %d: %d\n", mode, syncStatus);
            return 1;
        }
        if (aclrtMemcpy(output.data(), bytes, device_output, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            std::fprintf(stderr, "output copy failed for mode %d\n", mode);
            return 1;
        }
        for (int i = 0; i < N; ++i) {
            if (output[i] != input[i] + 1) {
                std::fprintf(stderr, "mode %d output[%d]=%d expected=%d\n",
                             mode, i, output[i], input[i] + 1);
                for (int j = 0; j < N; ++j)
                    std::fprintf(stderr, "%d%s", output[j], j % 8 == 7 ? "\n" : " ");
                return 1;
            }
        }
        if (output[N] != guard || output[N + 1] != guard) {
            std::fprintf(stderr, "mode %d guard mismatch: %d %d\n", mode, output[N], output[N + 1]);
            return 1;
        }
    }
    std::printf("PASS 3D grid/block coordinates and 1D launcher compatibility\n");
    aclrtFree(raw_input);
    aclrtFree(raw_output);
    SuperClose(context);
    return 0;
}
