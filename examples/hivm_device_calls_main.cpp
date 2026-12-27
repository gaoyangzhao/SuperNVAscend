// SPDX-License-Identifier: Apache-2.0
#include "super_launcher.h"

#include <climits>
#include <cmath>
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
        EXPECT_EQ(argc, 1, "usage: device_calls_host [device]");
    }
    constexpr int count = 32;
    constexpr std::uint64_t allocated_count = count + 2;
    constexpr float float_guard = -777.0F;
    constexpr int int_guard = 0x5A5A;
    std::vector<float> input(allocated_count);
    std::vector<float> float_output(allocated_count, float_guard);
    std::vector<int> int_input(allocated_count);
    std::vector<int> int_output(allocated_count, int_guard);
    for (int i = 0; i < count; ++i) {
        input[i] = 0.25F * static_cast<float>(i);
        int_input[i] = i - 16;
    }
    SuperContext* context = nullptr;
    EXPECT_EQ(SuperOpen("device_calls.o", device, &context), 0, "SuperOpen failed");
    void* raw_input = nullptr;
    void* raw_float_output = nullptr;
    void* raw_int_input = nullptr;
    void* raw_int_output = nullptr;
    const std::size_t float_bytes = allocated_count * sizeof(float);
    const std::size_t int_bytes = allocated_count * sizeof(int);
    EXPECT_EQ(aclrtMalloc(&raw_input, float_bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "float input allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_float_output, float_bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "float output allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_int_input, int_bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "int input allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_int_output, int_bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "int output allocation failed");
    auto* device_input = static_cast<float*>(raw_input);
    auto* device_float_output = static_cast<float*>(raw_float_output);
    auto* device_int_input = static_cast<int*>(raw_int_input);
    auto* device_int_output = static_cast<int*>(raw_int_output);
    EXPECT_EQ(aclrtMemcpy(device_input, float_bytes, input.data(), float_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "float input upload failed");
    EXPECT_EQ(aclrtMemcpy(device_float_output, float_bytes, float_output.data(), float_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "float output reset failed");
    EXPECT_EQ(aclrtMemcpy(device_int_input, int_bytes, int_input.data(), int_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "int input upload failed");
    EXPECT_EQ(aclrtMemcpy(device_int_output, int_bytes, int_output.data(), int_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "int output reset failed");
    EXPECT_EQ(SuperLaunchDeviceCallF32Kernel(context, device_input, allocated_count,
                                             device_float_output, allocated_count,
                                             2.0F, 3.0F, count, 4, 8),
              0, "DeviceCallF32Kernel launch failed");
    EXPECT_EQ(SuperLaunchDeviceCallI32Kernel(context, device_int_input, allocated_count,
                                             device_int_output, allocated_count, count, 4, 8),
              0, "DeviceCallI32Kernel launch failed");
    EXPECT_EQ(aclrtSynchronizeStream(SuperStream(context)), ACL_SUCCESS, "stream synchronization failed");
    EXPECT_EQ(aclrtMemcpy(float_output.data(), float_bytes, device_float_output, float_bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "float output download failed");
    EXPECT_EQ(aclrtMemcpy(int_output.data(), int_bytes, device_int_output, int_bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "int output download failed");
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(std::fabs(float_output[i] - (input[i] * 2.0F + 3.0F)) <= 1e-6F, true, "float device call mismatch");
        EXPECT_EQ(int_output[i], i - 16 > 0 ? i - 16 : 0, "int device call mismatch");
    }
    EXPECT_EQ(float_output[count], float_guard, "float guard mismatch");
    EXPECT_EQ(float_output[count + 1], float_guard, "float second guard mismatch");
    EXPECT_EQ(int_output[count], int_guard, "int guard mismatch");
    EXPECT_EQ(int_output[count + 1], int_guard, "int second guard mismatch");
    std::printf("PASS cross-TU direct device function calls\n");
    aclrtFree(raw_input);
    aclrtFree(raw_float_output);
    aclrtFree(raw_int_input);
    aclrtFree(raw_int_output);
    SuperClose(context);
    return 0;
}
