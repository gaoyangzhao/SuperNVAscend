// SPDX-License-Identifier: Apache-2.0
#include "super_launcher.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define EXPECT_EQ(a, b, msg)               \
  do {                                     \
    if ((a) != (b)) {                      \
      std::fprintf(stderr, "%s\n", (msg)); \
      return 1;                            \
    }                                      \
  } while (false)

int main(int argc, char** argv)
{
    int device = 0;
    if (argc == 2) {
        char* end = nullptr;
        long parsed = std::strtol(argv[1], &end, 10);
        EXPECT_EQ(argv[1][0] != '\0' && end != nullptr && *end == '\0' &&
                      parsed >= 0 && parsed <= INT_MAX,
                  true, "device must be a non-negative integer");
        device = static_cast<int>(parsed);
    } else {
        EXPECT_EQ(argc, 1, "usage: hivm_shared_sync_host [device]");
    }
    SuperContext* context = nullptr;
    EXPECT_EQ(SuperOpen("hivm_shared_sync.o", device, &context), 0, "SuperOpen failed");

    constexpr std::uint64_t grid = 67;
    constexpr std::uint64_t blockSize = 8;
    constexpr std::uint64_t count = grid * blockSize;
    constexpr std::uint64_t allocatedCount = count + 2;
    constexpr std::uint64_t guard = 0xdeadbeefcafebabeULL;
    constexpr std::size_t bytes = allocatedCount * sizeof(std::uint64_t);
    std::vector<std::uint64_t> input(allocatedCount, 0);
    std::vector<std::uint64_t> initialOutput(allocatedCount, guard);
    for (std::size_t i = 0; i < count; ++i)
        input[i] = i;
    void* allocationInput = nullptr;
    void* allocationOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&allocationInput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input allocation failed");
    EXPECT_EQ(aclrtMalloc(&allocationOutput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "output allocation failed");
    auto* deviceInput = static_cast<std::uint64_t*>(allocationInput);
    auto* deviceOutput = static_cast<std::uint64_t*>(allocationOutput);
    EXPECT_EQ(aclrtMemcpy(deviceInput, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceOutput, bytes, initialOutput.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "output reset failed");
    EXPECT_EQ(SuperLaunchSharedReverseKernel(context, deviceInput, allocatedCount,
                                             deviceOutput, allocatedCount, grid, blockSize),
              0, "SharedReverseKernel launch failed");
    EXPECT_EQ(aclrtSynchronizeStream(SuperStream(context)), ACL_SUCCESS, "stream synchronization failed");
    std::vector<std::uint64_t> output(allocatedCount, 0);
    EXPECT_EQ(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "output copy failed");
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint64_t reversed = (i / blockSize) * blockSize + (blockSize - 1 - i % blockSize);
        EXPECT_EQ(output[i], (reversed + 1) * 2, "shared-memory reverse mismatch");
    }
    EXPECT_EQ(output[count], guard, "first output guard mismatch");
    EXPECT_EQ(output[count + 1], guard, "second output guard mismatch");
    std::printf("PASS shared memory and phased block barrier: 67 blocks x 8 threads\n");

    aclrtFree(allocationInput);
    aclrtFree(allocationOutput);
    SuperClose(context);
    return 0;
}
