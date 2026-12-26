// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"
#include "runtime/runtime/rt.h"

#include <climits>
#include <cmath>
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

struct alignas(16) SumParam {
    DynamicMemref inputA;
    DynamicMemref inputB;
    DynamicMemref output;
    uint64_t blockId;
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
        EXPECT_EQ(argc, 1, "usage: hivm_nccl_scalar_host [device]");
    }
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS, "aclInit failed");
    EXPECT_EQ(aclrtSetDevice(device), ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    EXPECT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS, "aclrtCreateStream failed");
    std::ifstream inputFile("hivm_nccl_scalar.o", std::ios::binary | std::ios::ate);
    EXPECT_EQ(inputFile.good(), true, "cannot read hivm_nccl_scalar.o");
    std::vector<char> binary(static_cast<size_t>(inputFile.tellg()));
    inputFile.seekg(0);
    inputFile.read(binary.data(), binary.size());
    rtDevBinary_t deviceBinary{};
    deviceBinary.data = binary.data();
    deviceBinary.length = binary.size();
    deviceBinary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    void* binHandle = nullptr;
    EXPECT_EQ(rtDevBinaryRegister(&deviceBinary, &binHandle), RT_ERROR_NONE, "binary registration failed");
    const char* integerName = "NcclSumU64Kernel";
    const char* floatName = "NcclSumF32Kernel";
    for (const char* name : {integerName, floatName}) {
        EXPECT_EQ(rtFunctionRegister(binHandle, reinterpret_cast<const void*>(name), name,
                                     reinterpret_cast<void*>(const_cast<char*>(name)), 0),
                  RT_ERROR_NONE, "function registration failed");
    }

    constexpr size_t count = 16;
    constexpr size_t allocatedCount = count + 2;
    constexpr uint64_t integerGuard = 0xdeadbeefcafebabeULL;
    constexpr size_t integerBytes = allocatedCount * sizeof(uint64_t);
    std::vector<uint64_t> inputA(allocatedCount, integerGuard);
    std::vector<uint64_t> inputB(allocatedCount, integerGuard);
    std::vector<uint64_t> initialIntegerOutput(allocatedCount, integerGuard);
    for (size_t i = 0; i < count; ++i) {
        inputA[i] = 5 * i + 3;
        inputB[i] = 7 * i + 1;
    }
    void* deviceA = nullptr;
    void* deviceB = nullptr;
    void* deviceOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceA, integerBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "integer A allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceB, integerBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "integer B allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceOutput, integerBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "integer output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceA, integerBytes, inputA.data(), integerBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "integer A copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceB, integerBytes, inputB.data(), integerBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "integer B copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceOutput, integerBytes, initialIntegerOutput.data(), integerBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "integer output reset failed");
    for (uint64_t block = 0; block < count; ++block) {
        SumParam param{descriptor(deviceA, allocatedCount), descriptor(deviceB, allocatedCount),
                       descriptor(deviceOutput, allocatedCount), block};
        EXPECT_EQ(rtKernelLaunch(integerName, 1, &param, sizeof(param), nullptr, stream), RT_ERROR_NONE, "integer kernel launch failed");
    }
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "integer stream synchronization failed");
    std::vector<uint64_t> integerResult(allocatedCount, 0);
    EXPECT_EQ(aclrtMemcpy(integerResult.data(), integerBytes, deviceOutput, integerBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "integer result copy failed");
    for (size_t i = 0; i < count; ++i)
        EXPECT_EQ(integerResult[i], inputA[i] + inputB[i], "NcclSumU64Kernel result mismatch");
    EXPECT_EQ(integerResult[count], integerGuard, "integer first guard mismatch");
    EXPECT_EQ(integerResult[count + 1], integerGuard, "integer second guard mismatch");
    std::printf("PASS NcclSumU64Kernel: 16 outputs and two guards matched\n");

    constexpr float floatGuard = -12345.0F;
    constexpr size_t floatBytes = allocatedCount * sizeof(float);
    std::vector<float> floatA(allocatedCount, floatGuard);
    std::vector<float> floatB(allocatedCount, floatGuard);
    std::vector<float> initialFloatOutput(allocatedCount, floatGuard);
    for (size_t i = 0; i < count; ++i) {
        floatA[i] = 0.25F * static_cast<float>(i + 1);
        floatB[i] = 2.5F - 0.5F * static_cast<float>(i);
    }
    void* deviceFloatA = nullptr;
    void* deviceFloatB = nullptr;
    void* deviceFloatOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceFloatA, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "float A allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceFloatB, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "float B allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceFloatOutput, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "float output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceFloatA, floatBytes, floatA.data(), floatBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "float A copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceFloatB, floatBytes, floatB.data(), floatBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "float B copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceFloatOutput, floatBytes, initialFloatOutput.data(), floatBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "float output reset failed");
    for (uint64_t block = 0; block < count; ++block) {
        SumParam param{descriptor(deviceFloatA, allocatedCount), descriptor(deviceFloatB, allocatedCount),
                       descriptor(deviceFloatOutput, allocatedCount), block};
        EXPECT_EQ(rtKernelLaunch(floatName, 1, &param, sizeof(param), nullptr, stream), RT_ERROR_NONE, "float kernel launch failed");
    }
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "float stream synchronization failed");
    std::vector<float> floatResult(allocatedCount, 0.0F);
    EXPECT_EQ(aclrtMemcpy(floatResult.data(), floatBytes, deviceFloatOutput, floatBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "float result copy failed");
    for (size_t i = 0; i < count; ++i)
        EXPECT_EQ(std::fabs(floatResult[i] - (floatA[i] + floatB[i])) <= 1e-6F, true, "NcclSumF32Kernel result mismatch");
    EXPECT_EQ(floatResult[count], floatGuard, "float first guard mismatch");
    EXPECT_EQ(floatResult[count + 1], floatGuard, "float second guard mismatch");
    std::printf("PASS NcclSumF32Kernel: 16 outputs and two guards matched\n");

    aclrtFree(deviceA);
    aclrtFree(deviceB);
    aclrtFree(deviceOutput);
    aclrtFree(deviceFloatA);
    aclrtFree(deviceFloatB);
    aclrtFree(deviceFloatOutput);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return 0;
}
