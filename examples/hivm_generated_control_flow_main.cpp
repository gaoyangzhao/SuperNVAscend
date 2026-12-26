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
        EXPECT_EQ(argc, 1, "usage: hivm_generated_control_flow_host [device]");
    }
    SuperContext* context = nullptr;
    EXPECT_EQ(SuperOpen("hivm_control_flow.o", device, &context), 0, "SuperOpen failed");

    constexpr uint64_t grid = 4;
    constexpr uint64_t blockSize = 8;
    constexpr uint64_t count = grid * blockSize;
    constexpr uint64_t allocatedCount = count + 2;
    constexpr uint64_t guard = 0xdeadbeefcafebabeULL;
    constexpr size_t bytes = allocatedCount * sizeof(uint64_t);
    std::vector<uint64_t> input(count);
    std::vector<uint64_t> initialOutput(allocatedCount, guard);
    for (size_t i = 0; i < count; ++i)
        input[i] = i;
    void* allocationInput = nullptr;
    void* allocationOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&allocationInput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input allocation failed");
    EXPECT_EQ(aclrtMalloc(&allocationOutput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "output allocation failed");
    auto* deviceInput = static_cast<uint64_t*>(allocationInput);
    auto* deviceOutput = static_cast<uint64_t*>(allocationOutput);
    EXPECT_EQ(aclrtMemcpy(deviceInput, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input copy failed");

    constexpr uint64_t scale = 7;
    constexpr uint64_t validCount = count - 1;
    EXPECT_EQ(aclrtMemcpy(deviceOutput, bytes, initialOutput.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "conditional output reset failed");
    EXPECT_EQ(SuperLaunchConditionalScaleKernel(
                  context, deviceInput, allocatedCount, deviceOutput, allocatedCount,
                  scale, validCount, grid, blockSize),
              0, "generated ConditionalScaleKernel launch failed");
    EXPECT_EQ(aclrtSynchronizeStream(SuperStream(context)), ACL_SUCCESS, "conditional synchronization failed");
    std::vector<uint64_t> output(allocatedCount, 0);
    EXPECT_EQ(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "conditional output copy failed");
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t expected = i < validCount ? (i & 1 ? i * scale : i + scale) : guard;
        EXPECT_EQ(output[i], expected, "generated ConditionalScaleKernel result mismatch");
    }
    EXPECT_EQ(output[count], guard, "generated conditional first guard mismatch");
    EXPECT_EQ(output[count + 1], guard, "generated conditional second guard mismatch");
    std::printf("PASS generated host binding: ConditionalScaleKernel matched\n");

    for (uint64_t iterations : {0ULL, 5ULL}) {
        EXPECT_EQ(aclrtMemcpy(deviceOutput, bytes, initialOutput.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "loop output reset failed");
        EXPECT_EQ(SuperLaunchLoopSumKernel(
                      context, deviceInput, allocatedCount, deviceOutput, allocatedCount,
                      iterations, grid, blockSize),
                  0, "generated LoopSumKernel launch failed");
        EXPECT_EQ(aclrtSynchronizeStream(SuperStream(context)), ACL_SUCCESS, "loop synchronization failed");
        EXPECT_EQ(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "loop output copy failed");
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t expected = iterations * input[i] + (iterations * (iterations - 1)) / 2;
            EXPECT_EQ(output[i], expected, "generated LoopSumKernel result mismatch");
        }
        EXPECT_EQ(output[count], guard, "generated loop first guard mismatch");
        EXPECT_EQ(output[count + 1], guard, "generated loop second guard mismatch");
    }
    std::printf("PASS generated host binding: LoopSumKernel matched iterations 0 and 5\n");

    aclrtFree(allocationInput);
    aclrtFree(allocationOutput);
    SuperClose(context);
    return 0;
}
