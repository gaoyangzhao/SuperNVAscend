// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"
#include "runtime/runtime/rt.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#define EXPECT_EQ(a, b, msg)               \
  do {                                     \
    if ((a) != (b)) {                      \
      std::fprintf(stderr, "%s\n", (msg)); \
      return 1;                            \
    }                                      \
  } while (false)

struct DynamicMemref {
    void* allocated;
    void* aligned;
    uint64_t offset;
    uint64_t size;
    uint64_t stride;
};

struct alignas(16) ConditionalParam {
    DynamicMemref input;
    DynamicMemref output;
    uint64_t scale;
    uint64_t count;
    uint64_t blockId;
    uint64_t blockSize;
};

struct alignas(16) LoopParam {
    DynamicMemref input;
    DynamicMemref output;
    uint64_t iterations;
    uint64_t blockId;
    uint64_t blockSize;
};

DynamicMemref descriptor(void* pointer, uint64_t size)
{
    return {pointer, pointer, 0, size, 1};
}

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
        EXPECT_EQ(argc, 1, "usage: hivm_control_flow_host [device]");
    }
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS, "aclInit failed");
    EXPECT_EQ(aclrtSetDevice(device), ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    EXPECT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS, "aclrtCreateStream failed");
    std::ifstream inputFile("hivm_control_flow.o", std::ios::binary | std::ios::ate);
    EXPECT_EQ(inputFile.good(), true, "cannot read hivm_control_flow.o");
    std::vector<char> binary(static_cast<size_t>(inputFile.tellg()));
    inputFile.seekg(0);
    inputFile.read(binary.data(), binary.size());
    rtDevBinary_t deviceBinary{};
    deviceBinary.data = binary.data();
    deviceBinary.length = binary.size();
    deviceBinary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    void* binHandle = nullptr;
    EXPECT_EQ(rtDevBinaryRegister(&deviceBinary, &binHandle), RT_ERROR_NONE, "binary registration failed");
    const char* conditionalName = "ConditionalScaleKernel";
    const char* loopName = "LoopSumKernel";
    for (const char* name : {conditionalName, loopName}) {
        EXPECT_EQ(rtFunctionRegister(binHandle, reinterpret_cast<const void*>(name), name,
                                     reinterpret_cast<void*>(const_cast<char*>(name)), 0),
                  RT_ERROR_NONE, "function registration failed");
    }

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
    void* deviceInput = nullptr;
    void* deviceOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceInput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceOutput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceInput, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input copy failed");

    constexpr uint64_t scale = 7;
    constexpr uint64_t validCount = count - 1;
    EXPECT_EQ(aclrtMemcpy(deviceOutput, bytes, initialOutput.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "conditional output reset failed");
    for (uint64_t block = 0; block < grid; ++block) {
        ConditionalParam param{descriptor(deviceInput, allocatedCount),
                               descriptor(deviceOutput, allocatedCount), scale, validCount,
                               block, blockSize};
        EXPECT_EQ(rtKernelLaunch(conditionalName, 1, &param, sizeof(param), nullptr, stream),
                  RT_ERROR_NONE, "ConditionalScaleKernel launch failed");
    }
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "conditional stream synchronization failed");
    std::vector<uint64_t> output(allocatedCount, 0);
    EXPECT_EQ(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "conditional output copy failed");
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t expected = i < validCount ? (i & 1 ? i * scale : i + scale) : guard;
        EXPECT_EQ(output[i], expected, "ConditionalScaleKernel result or early return mismatch");
    }
    EXPECT_EQ(output[count], guard, "conditional first guard mismatch");
    EXPECT_EQ(output[count + 1], guard, "conditional second guard mismatch");
    std::printf("PASS ConditionalScaleKernel: 4 blocks x 8 threads, boundary return and select matched\n");

    for (uint64_t iterations : {0ULL, 5ULL}) {
        EXPECT_EQ(aclrtMemcpy(deviceOutput, bytes, initialOutput.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "loop output reset failed");
        for (uint64_t block = 0; block < grid; ++block) {
            LoopParam param{descriptor(deviceInput, allocatedCount),
                            descriptor(deviceOutput, allocatedCount), iterations,
                            block, blockSize};
            EXPECT_EQ(rtKernelLaunch(loopName, 1, &param, sizeof(param), nullptr, stream),
                      RT_ERROR_NONE, "LoopSumKernel launch failed");
        }
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "loop stream synchronization failed");
        EXPECT_EQ(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "loop output copy failed");
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t expected = iterations * input[i] + (iterations * (iterations - 1)) / 2;
            EXPECT_EQ(output[i], expected, "LoopSumKernel result mismatch");
        }
        EXPECT_EQ(output[count], guard, "loop first guard mismatch");
        EXPECT_EQ(output[count + 1], guard, "loop second guard mismatch");
    }
    std::printf("PASS LoopSumKernel: 4 blocks x 8 threads, iterations 0 and 5 matched\n");

    aclrtFree(deviceInput);
    aclrtFree(deviceOutput);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return 0;
}
