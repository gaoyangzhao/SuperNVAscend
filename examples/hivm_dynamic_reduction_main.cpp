/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Modifications: launch PackedReductionKernel and check dynamic pack counts.
 */

#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"
#include "runtime/runtime/rt.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#define EXPECT_EQ(a, b, msg)                \
  do {                                      \
    if ((a) != (b)) {                       \
      std::fprintf(stderr, "%s\n", (msg));  \
      std::exit(1);                         \
    }                                       \
  } while (0)

struct DynamicMemref {
    void* allocated;
    void* aligned;
    uint64_t offset;
    uint64_t size;
    uint64_t stride;
};

struct alignas(16) DynamicParam {
    DynamicMemref input;
    DynamicMemref output;
    uint64_t nPacks;
};

static std::vector<char> readBinary(const char* path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        return {};
    }
    std::vector<char> buffer(static_cast<size_t>(input.tellg()));
    input.seekg(0);
    input.read(buffer.data(), buffer.size());
    return input ? buffer : std::vector<char>{};
}

int main()
{
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS, "aclInit failed");
    EXPECT_EQ(aclrtSetDevice(0), ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    EXPECT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS, "aclrtCreateStream failed");

    std::vector<char> binary = readBinary("hivm_reduction.o");
    if (binary.empty()) {
        std::fprintf(stderr, "cannot read hivm_reduction.o\n");
        return 1;
    }
    rtDevBinary_t deviceBinary;
    deviceBinary.data = binary.data();
    deviceBinary.length = binary.size();
    deviceBinary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    deviceBinary.version = 0;
    void* binHandle = nullptr;
    EXPECT_EQ(rtDevBinaryRegister(&deviceBinary, &binHandle), RT_ERROR_NONE, "rtDevBinaryRegister failed");
    const char* kernelName = "PackedReductionKernel";
    EXPECT_EQ(rtFunctionRegister(binHandle, reinterpret_cast<const void*>(kernelName), kernelName,
                                 reinterpret_cast<void*>(const_cast<char*>(kernelName)), 0),
              RT_ERROR_NONE, "rtFunctionRegister failed");

    constexpr uint64_t maxPacks = 1024;
    constexpr size_t inputBytes = maxPacks * 2 * sizeof(uint64_t);
    constexpr size_t outputBytes = 2 * sizeof(uint64_t);
    std::vector<uint64_t> input(maxPacks * 2);
    for (uint64_t i = 0; i < maxPacks; ++i) {
        input[2 * i] = i % 1000 + 1;
        input[2 * i + 1] = 2 * i % 1000 + 1;
    }
    void* deviceInput = nullptr;
    void* deviceOutput = nullptr;
    EXPECT_EQ(aclrtMalloc(&deviceInput, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "input allocation failed");
    EXPECT_EQ(aclrtMalloc(&deviceOutput, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "output allocation failed");
    EXPECT_EQ(aclrtMemcpy(deviceInput, inputBytes, input.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_SUCCESS, "input copy failed");

    constexpr uint64_t testSizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 31, 1023, 1024};
    for (uint64_t nPacks : testSizes) {
        uint64_t expected[2] = {0, 0};
        for (uint64_t i = 0; i < nPacks; ++i) {
            expected[0] += input[2 * i];
            expected[1] += input[2 * i + 1];
        }
        DynamicParam param{{deviceInput, deviceInput, 0, 2048, 1},
                           {deviceOutput, deviceOutput, 0, 2, 1}, nPacks};
        EXPECT_EQ(aclrtMemset(deviceOutput, outputBytes, 0, outputBytes), ACL_SUCCESS, "output reset failed");
        EXPECT_EQ(rtKernelLaunch(kernelName, 1, &param, sizeof(param), nullptr, stream),
                  RT_ERROR_NONE, "rtKernelLaunch failed");
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "stream synchronization failed");
        uint64_t output[2] = {};
        EXPECT_EQ(aclrtMemcpy(output, outputBytes, deviceOutput, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                  ACL_SUCCESS, "output copy failed");
        if (output[0] != expected[0] || output[1] != expected[1]) {
            std::fprintf(stderr, "mismatch at nPacks=%llu: got (%llu,%llu), expected (%llu,%llu)\n",
                         static_cast<unsigned long long>(nPacks),
                         static_cast<unsigned long long>(output[0]),
                         static_cast<unsigned long long>(output[1]),
                         static_cast<unsigned long long>(expected[0]),
                         static_cast<unsigned long long>(expected[1]));
            return 1;
        }
    }
    std::printf("PASS HIVM packed reduction: all pack counts matched\n");

    aclrtFree(deviceInput);
    aclrtFree(deviceOutput);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
