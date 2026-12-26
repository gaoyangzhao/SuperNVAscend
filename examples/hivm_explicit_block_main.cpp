/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 * Modifications: validate explicit logical block IDs with dynamic memrefs.
 */

#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"
#include "runtime/runtime/rt.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

#define EXPECT_EQ(a, b, msg)                \
  do {                                      \
    if ((a) != (b)) {                       \
      std::fprintf(stderr, "%s\n", (msg));  \
      return 1;                             \
    }                                       \
  } while (false)

struct DynamicMemref {
    void* allocated;
    void* aligned;
    uint64_t offset;
    uint64_t size;
    uint64_t stride;
};

struct alignas(16) ExplicitBlockParam {
    DynamicMemref inputA;
    DynamicMemref inputB;
    DynamicMemref output;
    uint64_t blockId;
};

int main()
{
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS, "aclInit failed");
    EXPECT_EQ(aclrtSetDevice(0), ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    EXPECT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS, "aclrtCreateStream failed");
    std::ifstream input("hivm_explicit_block.o", std::ios::binary | std::ios::ate);
    std::vector<char> binary(static_cast<size_t>(input.tellg()));
    input.seekg(0);
    input.read(binary.data(), binary.size());
    rtDevBinary_t deviceBinary;
    deviceBinary.data = binary.data();
    deviceBinary.length = binary.size();
    deviceBinary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    deviceBinary.version = 0;
    void* binHandle = nullptr;
    EXPECT_EQ(rtDevBinaryRegister(&deviceBinary, &binHandle), RT_ERROR_NONE, "binary registration failed");
    const char* kernelName = "BlockAdd";
    EXPECT_EQ(rtFunctionRegister(binHandle, reinterpret_cast<const void*>(kernelName), kernelName,
                                 reinterpret_cast<void*>(const_cast<char*>(kernelName)), 0),
              RT_ERROR_NONE, "function registration failed");

    constexpr size_t count = 16;
    constexpr size_t bytes = count * sizeof(uint64_t);
    uint64_t inputA[count];
    uint64_t inputB[count];
    for (size_t i = 0; i < count; ++i) {
        inputA[i] = i;
        inputB[i] = 2 * i;
    }
    void* deviceA = nullptr;
    void* deviceB = nullptr;
    void* deviceOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceA, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input A allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceB, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input B allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceOutput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceA, bytes, inputA, bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input A copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceB, bytes, inputB, bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input B copy failed");

    for (uint64_t block = 0; block < count; ++block) {
        ExplicitBlockParam param{{deviceA, deviceA, 0, count, 1},
                                 {deviceB, deviceB, 0, count, 1},
                                 {deviceOutput, deviceOutput, 0, count, 1}, block};
        EXPECT_EQ(rtKernelLaunch(kernelName, 1, &param, sizeof(param), nullptr, stream),
                  RT_ERROR_NONE, "kernel launch failed");
    }
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "stream synchronization failed");
    uint64_t output[count] = {};
    EXPECT_EQ(aclrtMemcpy(output, bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "output copy failed");
    for (size_t i = 0; i < count; ++i) {
        if (output[i] != 3 * i) {
            std::fprintf(stderr, "mismatch at %zu: got %llu, expected %zu\n", i,
                         static_cast<unsigned long long>(output[i]), 3 * i);
            return 1;
        }
    }
    std::printf("PASS explicit blockId lowering: 16 outputs matched\n");
    return 0;
}
