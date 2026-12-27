#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace testing {

using TestFunction = void (*)();
struct TestRecord {
    std::string name;
    TestFunction function;
};
inline std::vector<TestRecord>& registry()
{
    static std::vector<TestRecord> tests;
    return tests;
}
inline int& current_failures()
{
    static int failures = 0;
    return failures;
}
struct Registrar {
    Registrar(const char* name, TestFunction function) { registry().push_back({name, function}); }
};
inline void expect(bool condition, const char* expression, const char* file, int line)
{
    if (!condition) {
        if (current_failures() < 20)
            std::fprintf(stderr, "%s:%d: expectation failed: %s\n", file, line, expression);
        ++current_failures();
    }
}

} // namespace testing

#define TEST(suite, name)                                                        \
    static void suite##_##name##_body();                                        \
    static ::testing::Registrar suite##_##name##_registrar(#suite "." #name,    \
                                                            &suite##_##name##_body); \
    static void suite##_##name##_body()

#define EXPECT_EQ(first, second)                                                  \
    do {                                                                          \
        const auto& gtest_first = (first);                                          \
        const auto& gtest_second = (second);                                        \
        ::testing::expect(gtest_first == gtest_second, #first " == " #second,      \
                          __FILE__, __LINE__);                                      \
    } while (false)

#define EXPECT_NEAR(first, second, error)                                         \
    do {                                                                          \
        const auto gtest_first = (first);                                           \
        const auto gtest_second = (second);                                         \
        const auto gtest_error = (error);                                           \
        if (std::fabs(gtest_first - gtest_second) > gtest_error &&                  \
            ::testing::current_failures() < 20)                                     \
            std::fprintf(stderr, "actual=%g expected=%g tolerance=%g\n",           \
                         static_cast<double>(gtest_first),                          \
                         static_cast<double>(gtest_second),                         \
                         static_cast<double>(gtest_error));                         \
        ::testing::expect(std::fabs(gtest_first - gtest_second) <= gtest_error,     \
                          #first " near " #second, __FILE__, __LINE__);            \
    } while (false)
