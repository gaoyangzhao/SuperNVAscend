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

struct alignas(16) CopyParam {
    DynamicMemref input;
    DynamicMemref output;
    uint64_t blockId;
};

struct alignas(16) ScaleParam {
    DynamicMemref input;
    DynamicMemref output;
    uint64_t scale;
    uint64_t blockId;
};

struct alignas(16) AffineParam {
    DynamicMemref input;
    DynamicMemref output;
    uint64_t scale;
    uint64_t bias;
    uint64_t blockId;
};

struct alignas(16) AxpyParam {
    DynamicMemref inputX;
    DynamicMemref inputY;
    DynamicMemref output;
    float alpha;
    uint32_t padding;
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
        EXPECT_EQ(argc, 1, "usage: hivm_straight_line_host [device]");
    }
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS, "aclInit failed");
    EXPECT_EQ(aclrtSetDevice(device), ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    EXPECT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS, "aclrtCreateStream failed");
    std::ifstream inputFile("hivm_straight_line.o", std::ios::binary | std::ios::ate);
    EXPECT_EQ(inputFile.good(), true, "cannot read hivm_straight_line.o");
    std::vector<char> binary(static_cast<size_t>(inputFile.tellg()));
    inputFile.seekg(0);
    inputFile.read(binary.data(), binary.size());
    rtDevBinary_t deviceBinary{};
    deviceBinary.data = binary.data();
    deviceBinary.length = binary.size();
    deviceBinary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    void* binHandle = nullptr;
    EXPECT_EQ(rtDevBinaryRegister(&deviceBinary, &binHandle), RT_ERROR_NONE,
              "binary registration failed");
    const char* copyName = "CopyKernel";
    const char* volatileCopyName = "VolatileCopyKernel";
    const char* scaleName = "ScaleKernel";
    const char* affineName = "AffineKernel";
    const char* axpyName = "AxpyKernel";
    for (const char* name : {copyName, volatileCopyName, scaleName, affineName, axpyName}) {
        EXPECT_EQ(rtFunctionRegister(binHandle, reinterpret_cast<const void*>(name), name,
                                     reinterpret_cast<void*>(const_cast<char*>(name)), 0),
                  RT_ERROR_NONE, "function registration failed");
    }

    constexpr size_t count = 16;
    constexpr size_t allocatedCount = count + 2;
    constexpr size_t integerBytes = allocatedCount * sizeof(uint64_t);
    constexpr uint64_t scale = 7;
    constexpr uint64_t bias = 11;
    constexpr uint64_t integerGuard = 0xdeadbeefcafebabeULL;
    std::vector<uint64_t> input(count);
    std::vector<uint64_t> integerOutput(allocatedCount, integerGuard);
    for (size_t i = 0; i < count; ++i)
        input[i] = 3 * i + 1;
    void* deviceInput = nullptr;
    void* deviceOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceInput, integerBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS,
              "integer input allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceOutput, integerBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS,
              "integer output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceInput, integerBytes, input.data(), integerBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "integer input copy failed");
    for (const char* kernelName : {copyName, volatileCopyName, scaleName, affineName}) {
        EXPECT_EQ(aclrtMemcpy(deviceOutput, integerBytes, integerOutput.data(), integerBytes,
                              ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "integer output reset failed");
        for (uint64_t block = 0; block < count; ++block) {
            if (kernelName == copyName || kernelName == volatileCopyName) {
                CopyParam param{descriptor(deviceInput, allocatedCount),
                                descriptor(deviceOutput, allocatedCount), block};
                EXPECT_EQ(rtKernelLaunch(kernelName, 1, &param, sizeof(param), nullptr, stream),
                          RT_ERROR_NONE, "CopyKernel launch failed");
            } else if (kernelName == scaleName) {
                ScaleParam param{descriptor(deviceInput, allocatedCount),
                                 descriptor(deviceOutput, allocatedCount), scale, block};
                EXPECT_EQ(rtKernelLaunch(kernelName, 1, &param, sizeof(param), nullptr, stream),
                          RT_ERROR_NONE, "ScaleKernel launch failed");
            } else {
                AffineParam param{descriptor(deviceInput, allocatedCount),
                                  descriptor(deviceOutput, allocatedCount), scale, bias, block};
                EXPECT_EQ(rtKernelLaunch(kernelName, 1, &param, sizeof(param), nullptr, stream),
                          RT_ERROR_NONE, "AffineKernel launch failed");
            }
        }
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "integer stream synchronization failed");
        std::vector<uint64_t> result(allocatedCount, 0);
        EXPECT_EQ(aclrtMemcpy(result.data(), integerBytes, deviceOutput, integerBytes,
                              ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "integer output copy failed");
        for (size_t i = 0; i < count; ++i) {
            uint64_t expected = input[i];
            if (kernelName == scaleName)
                expected *= scale;
            else if (kernelName == affineName)
                expected = expected * scale + bias;
            EXPECT_EQ(result[i], expected, "integer kernel result mismatch");
        }
        EXPECT_EQ(result[count], integerGuard, "integer kernel overwrote first output guard");
        EXPECT_EQ(result[count + 1], integerGuard, "integer kernel overwrote second output guard");
        std::printf("PASS %s: 16 outputs and two guards matched\n", kernelName);
    }

    constexpr float alpha = 1.75F;
    constexpr float floatGuard = -12345.0F;
    constexpr size_t floatBytes = allocatedCount * sizeof(float);
    std::vector<float> inputX(count);
    std::vector<float> inputY(count);
    std::vector<float> initialFloatOutput(allocatedCount, floatGuard);
    for (size_t i = 0; i < count; ++i) {
        inputX[i] = 0.25F * static_cast<float>(i + 1);
        inputY[i] = 2.5F - 0.5F * static_cast<float>(i);
    }
    void* deviceX = nullptr;
    void* deviceY = nullptr;
    void* deviceFloatOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceX, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS,
              "float input X allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceY, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS,
              "float input Y allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceFloatOutput, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS,
              "float output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceX, floatBytes, inputX.data(), floatBytes, ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_SUCCESS, "float input X copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceY, floatBytes, inputY.data(), floatBytes, ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_SUCCESS, "float input Y copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceFloatOutput, floatBytes, initialFloatOutput.data(), floatBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "float output reset failed");
    for (uint64_t block = 0; block < count; ++block) {
        AxpyParam param{descriptor(deviceX, allocatedCount), descriptor(deviceY, allocatedCount),
                        descriptor(deviceFloatOutput, allocatedCount), alpha, 0, block};
        EXPECT_EQ(rtKernelLaunch(axpyName, 1, &param, sizeof(param), nullptr, stream),
                  RT_ERROR_NONE, "AxpyKernel launch failed");
    }
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "float stream synchronization failed");
    std::vector<float> floatResult(allocatedCount, 0.0F);
    EXPECT_EQ(aclrtMemcpy(floatResult.data(), floatBytes, deviceFloatOutput, floatBytes,
                          ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "float output copy failed");
    for (size_t i = 0; i < count; ++i) {
        float expected = alpha * inputX[i] + inputY[i];
        EXPECT_EQ(std::fabs(floatResult[i] - expected) <= 1e-6F, true, "AxpyKernel result mismatch");
    }
    EXPECT_EQ(floatResult[count], floatGuard, "AxpyKernel overwrote first output guard");
    EXPECT_EQ(floatResult[count + 1], floatGuard, "AxpyKernel overwrote second output guard");
    std::printf("PASS AxpyKernel: 16 outputs and two guards matched\n");

    aclrtFree(deviceInput);
    aclrtFree(deviceOutput);
    aclrtFree(deviceX);
    aclrtFree(deviceY);
    aclrtFree(deviceFloatOutput);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return 0;
}
