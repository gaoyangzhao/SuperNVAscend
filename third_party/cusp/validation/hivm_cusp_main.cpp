#include "super_launcher.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define EXPECT_TRUE(value, message)         \
  do {                                      \
    if (!(value)) {                         \
      std::fprintf(stderr, "%s\n", message); \
      return 1;                             \
    }                                       \
  } while (false)

struct Buffer {
    void* pointer = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer(Buffer&& other) : pointer(other.pointer) { other.pointer = nullptr; }
    ~Buffer() { if (pointer) aclrtFree(pointer); }
};

struct Context {
    SuperContext* pointer = nullptr;
    ~Context() { SuperClose(pointer); }
};

Buffer make_buffer(const std::vector<float>& values)
{
    Buffer buffer;
    std::size_t bytes = values.size() * sizeof(float);
    if (aclrtMalloc(&buffer.pointer, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return buffer;
    if (aclrtMemcpy(buffer.pointer, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        aclrtFree(buffer.pointer);
        buffer.pointer = nullptr;
    }
    return buffer;
}

bool download(const Buffer& buffer, std::vector<float>& values)
{
    std::size_t bytes = values.size() * sizeof(float);
    return aclrtMemcpy(values.data(), bytes, buffer.pointer, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

int main(int argc, char** argv)
{
    int device = 0;
    if (argc == 2) {
        char* end = nullptr;
        long parsed = std::strtol(argv[1], &end, 10);
        EXPECT_TRUE(argv[1][0] != '\0' && end != nullptr && *end == '\0' &&
                    parsed >= 0 && parsed <= INT_MAX, "invalid device");
        device = static_cast<int>(parsed);
    } else {
        EXPECT_TRUE(argc == 1, "usage: cusp_arithmetic_host [device]");
    }
    constexpr int N = 300;
    constexpr std::uint64_t count = N + 2;
    constexpr float guard = -777.0F;
    std::vector<float> a(count), b(count), add(count, guard), multiply(count, guard);
    std::vector<float> divide(count, guard), constant(count, guard);
    for (int i = 0; i < N; ++i) {
        a[i] = 0.25F * static_cast<float>(i + 1);
        b[i] = 0.5F * static_cast<float>(i + 2);
    }
    Context context;
    EXPECT_TRUE(SuperOpen("cusp_arithmetic.o", device, &context.pointer) == 0, "SuperOpen failed");
    Buffer device_a = make_buffer(a);
    Buffer device_b = make_buffer(b);
    Buffer device_add = make_buffer(add);
    Buffer device_multiply = make_buffer(multiply);
    Buffer device_divide = make_buffer(divide);
    Buffer device_constant = make_buffer(constant);
    EXPECT_TRUE(device_a.pointer && device_b.pointer && device_add.pointer && device_multiply.pointer &&
                device_divide.pointer && device_constant.pointer, "device buffer setup failed");
    auto* a_ptr = static_cast<float*>(device_a.pointer);
    auto* b_ptr = static_cast<float*>(device_b.pointer);
    EXPECT_TRUE(SuperLaunchCuspAddFloatKernel(context.pointer, a_ptr, count, b_ptr, count,
                                              static_cast<float*>(device_add.pointer), count, N, 2, 256) == 0,
                "add launch failed");
    EXPECT_TRUE(SuperLaunchCuspMultiplyFloatKernel(context.pointer, a_ptr, count, b_ptr, count,
                                                   static_cast<float*>(device_multiply.pointer), count, N, 2, 256) == 0,
                "multiply launch failed");
    EXPECT_TRUE(SuperLaunchCuspDivideFloatKernel(context.pointer, a_ptr, count, b_ptr, count,
                                                 static_cast<float*>(device_divide.pointer), count, N, 2, 256) == 0,
                "divide launch failed");
    EXPECT_TRUE(SuperLaunchCuspMultiplyConstFloatKernel(context.pointer, a_ptr, count,
                                                        static_cast<float*>(device_constant.pointer), count,
                                                        3.0F, N, 2, 256) == 0,
                "multiply_const launch failed");
    EXPECT_TRUE(aclrtSynchronizeStream(SuperStream(context.pointer)) == ACL_SUCCESS, "synchronization failed");
    EXPECT_TRUE(download(device_add, add) && download(device_multiply, multiply) &&
                download(device_divide, divide) && download(device_constant, constant), "downloads failed");
    for (int i = 0; i < N; ++i) {
        EXPECT_TRUE(std::fabs(add[i] - (a[i] + b[i])) <= 1e-6F, "add mismatch");
        EXPECT_TRUE(std::fabs(multiply[i] - (a[i] * b[i])) <= 1e-6F, "multiply mismatch");
        EXPECT_TRUE(std::fabs(divide[i] - (a[i] / b[i])) <= 1e-6F, "divide mismatch");
        EXPECT_TRUE(std::fabs(constant[i] - 3.0F * a[i]) <= 1e-6F, "multiply_const mismatch");
    }
    for (const auto* output : {&add, &multiply, &divide, &constant}) {
        EXPECT_TRUE((*output)[N] == guard && (*output)[N + 1] == guard, "output guard mismatch");
    }
    std::printf("PASS CUSP arithmetic four-kernel device module\n");
    return 0;
}
