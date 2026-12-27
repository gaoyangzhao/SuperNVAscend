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
        EXPECT_EQ(argc, 1, "usage: kernel_host [device]");
    }
    constexpr int count = 300;
    constexpr std::uint64_t allocated_count = count + 2;
    constexpr float guard = -777.0F;
    std::vector<float> a(allocated_count);
    std::vector<float> b(allocated_count);
    std::vector<float> c(allocated_count, guard);
    std::vector<float> linked(allocated_count, guard);
    for (int i = 0; i < count; ++i) {
        a[i] = 0.25F * static_cast<float>(i);
        b[i] = 2.0F * static_cast<float>(i);
    }
    SuperContext* context = nullptr;
    EXPECT_EQ(SuperOpen("kernel.o", device, &context), 0, "SuperOpen failed");
    void* raw_a = nullptr;
    void* raw_b = nullptr;
    void* raw_c = nullptr;
    void* raw_linked = nullptr;
    const std::size_t bytes = allocated_count * sizeof(float);
    EXPECT_EQ(aclrtMalloc(&raw_a, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "A allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_b, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "B allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_c, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "C allocation failed");
    EXPECT_EQ(aclrtMalloc(&raw_linked, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS, "linked allocation failed");
    auto* device_a = static_cast<float*>(raw_a);
    auto* device_b = static_cast<float*>(raw_b);
    auto* device_c = static_cast<float*>(raw_c);
    auto* device_linked = static_cast<float*>(raw_linked);
    EXPECT_EQ(aclrtMemcpy(device_a, bytes, a.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "A upload failed");
    EXPECT_EQ(aclrtMemcpy(device_b, bytes, b.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "B upload failed");
    EXPECT_EQ(aclrtMemcpy(device_c, bytes, c.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "C reset failed");
    EXPECT_EQ(aclrtMemcpy(device_linked, bytes, linked.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS, "linked reset failed");
    EXPECT_EQ(SuperLaunch_Z9addKernelPKfS0_Pfi(context, device_a, allocated_count,
                                               device_b, allocated_count, device_c, allocated_count,
                                               count, 2, 256),
              0, "addKernel launch failed");
    EXPECT_EQ(SuperLaunchLibraryLinkKernel(context, device_a, allocated_count,
                                           device_linked, allocated_count, count, 2, 256),
              0, "LibraryLinkKernel launch failed");
    EXPECT_EQ(aclrtSynchronizeStream(SuperStream(context)), ACL_SUCCESS, "stream synchronization failed");
    EXPECT_EQ(aclrtMemcpy(c.data(), bytes, device_c, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "C download failed");
    EXPECT_EQ(aclrtMemcpy(linked.data(), bytes, device_linked, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS, "linked download failed");
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(std::fabs(c[i] - (a[i] + b[i])) <= 1e-6F, true, "addKernel result mismatch");
        EXPECT_EQ(std::fabs(linked[i] - (2.0F * a[i] + 1.0F)) <= 1e-6F, true, "LibraryLinkKernel result mismatch");
    }
    EXPECT_EQ(c[count], guard, "addKernel guard mismatch");
    EXPECT_EQ(c[count + 1], guard, "addKernel second guard mismatch");
    EXPECT_EQ(linked[count], guard, "LibraryLinkKernel guard mismatch");
    EXPECT_EQ(linked[count + 1], guard, "LibraryLinkKernel second guard mismatch");
    std::printf("PASS multi-file library device module\n");
    aclrtFree(raw_a);
    aclrtFree(raw_b);
    aclrtFree(raw_c);
    aclrtFree(raw_linked);
    SuperClose(context);
    return 0;
}
