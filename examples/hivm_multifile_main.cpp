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
        EXPECT_EQ(argc, 1, "usage: hivm_multifile_host [device]");
    }
    constexpr std::uint64_t grid = 4;
    constexpr std::uint64_t block_size = 8;
    constexpr std::uint64_t count = grid * block_size;
    constexpr std::uint64_t allocated_count = count + 2;
    constexpr std::uint64_t guard = 0xdeadbeefcafebabeULL;
    std::vector<std::uint64_t> input(count);
    std::vector<std::uint64_t> initial_output(allocated_count, guard);
    for (std::uint64_t i = 0; i < count; ++i)
        input[i] = i;
    SuperContext* context = nullptr;
    EXPECT_EQ(SuperOpen("hivm_multifile.o", device, &context), 0, "SuperOpen failed");
    void* raw_input = nullptr;
    void* raw_output = nullptr;
    const std::size_t bytes = allocated_count * sizeof(std::uint64_t);
    EXPECT_EQ(aclrtMalloc(&raw_input, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_output, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "output allocation failed");
    auto* device_input = static_cast<std::uint64_t*>(raw_input);
    auto* device_output = static_cast<std::uint64_t*>(raw_output);
    EXPECT_EQ(aclrtMemcpy(device_input, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input copy failed");
    EXPECT_EQ(aclrtMemcpy(device_output, bytes, initial_output.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "output reset failed");

    EXPECT_EQ(SuperLaunchLeftKernel(context, device_input, allocated_count,
                                    device_output, allocated_count, grid, block_size),
              0, "LeftKernel launch failed");
    EXPECT_EQ(SuperLaunchRightKernel(context, device_output, allocated_count,
                                     device_output, allocated_count, grid, block_size),
              0, "RightKernel launch failed");
    EXPECT_EQ(aclrtSynchronizeStream(SuperStream(context)), ACL_SUCCESS, "stream synchronization failed");
    std::vector<std::uint64_t> output(allocated_count, 0);
    EXPECT_EQ(aclrtMemcpy(output.data(), bytes, device_output, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "output copy failed");
    for (std::uint64_t i = 0; i < count; ++i)
        EXPECT_EQ(output[i], (i + 3) * 2, "multifile kernel result mismatch");
    EXPECT_EQ(output[count], guard, "first guard mismatch");
    EXPECT_EQ(output[count + 1], guard, "second guard mismatch");
    std::printf("PASS multifile linking and generated host bindings\n");
    aclrtFree(raw_input);
    aclrtFree(raw_output);
    SuperClose(context);
    return 0;
}
