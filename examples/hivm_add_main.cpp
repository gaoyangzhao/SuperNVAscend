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
 * Modifications: use hivm_add.o and fail on launch or output mismatches.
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

static void* registerBinaryKernel(const char* path, std::vector<char>& buffer)
{
    buffer = readBinary(path);
    if (buffer.empty()) {
        std::fprintf(stderr, "cannot read %s\n", path);
        return nullptr;
    }
    rtDevBinary_t binary;
    binary.data = buffer.data();
    binary.length = buffer.size();
    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    binary.version = 0;
    void* binHandle = nullptr;
    rtError_t status = rtDevBinaryRegister(&binary, &binHandle);
    EXPECT_EQ(status, RT_ERROR_NONE, "rtDevBinaryRegister failed");
    status = rtFunctionRegister(binHandle, reinterpret_cast<const void*>("add"), "add", reinterpret_cast<void*>(const_cast<char*>("add")), 0);
    EXPECT_EQ(status, RT_ERROR_NONE, "rtFunctionRegister failed");
    return binHandle;
}

int main()
{
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS, "aclInit failed");
    EXPECT_EQ(aclrtSetDevice(0), ACL_SUCCESS, "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    EXPECT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS, "aclrtCreateStream failed");

    std::vector<char> binary;
    void* binHandle = registerBinaryKernel("hivm_add.o", binary);
    if (binHandle == nullptr) {
        return 1;
    }

    constexpr size_t count = 16;
    constexpr size_t bytes = count * sizeof(int16_t);
    int16_t input0[count];
    int16_t input1[count];
    for (size_t i = 0; i < count; ++i) {
        input0[i] = static_cast<int16_t>(i);
        input1[i] = 1;
    }
    void* deviceBuffers[3] = {nullptr, nullptr, nullptr};
    for (void*& buffer : deviceBuffers) {
        EXPECT_EQ(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "aclrtMalloc failed");
    }
    EXPECT_EQ(aclrtMemcpy(deviceBuffers[0], bytes, input0, bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input0 copy failed");
    EXPECT_EQ(aclrtMemcpy(deviceBuffers[1], bytes, input1, bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "input1 copy failed");

    rtError_t launchStatus = rtKernelLaunch("add", 1, deviceBuffers, sizeof(deviceBuffers), nullptr, stream);
    EXPECT_EQ(launchStatus, RT_ERROR_NONE, "rtKernelLaunch failed");
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS, "stream synchronization failed");

    int16_t output[count] = {};
    EXPECT_EQ(aclrtMemcpy(output, bytes, deviceBuffers[2], bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "output copy failed");
    for (size_t i = 0; i < count; ++i) {
        if (output[i] != static_cast<int16_t>(i + 1)) {
            std::fprintf(stderr, "mismatch at %zu: got %d, expected %zu\n", i, output[i], i + 1);
            return 1;
        }
    }
    std::printf("PASS HIVM add: 16 outputs matched\n");

    for (void* buffer : deviceBuffers) {
        aclrtFree(buffer);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
