#include <gtest/gtest.h>

#include <exception>
#include <iostream>

int main()
{
    int failed_tests = 0;
    for (const auto& test : testing::registry()) {
        testing::current_failures() = 0;
        std::cout << "[ RUN      ] " << test.name << "\n";
        try {
            test.function();
        } catch (const std::exception& error) {
            std::cerr << "exception: " << error.what() << "\n";
            ++testing::current_failures();
        } catch (...) {
            std::cerr << "unknown exception\n";
            ++testing::current_failures();
        }
        if (testing::current_failures()) {
            ++failed_tests;
            std::cout << "[  FAILED  ] " << test.name << "\n";
        } else {
            std::cout << "[       OK ] " << test.name << "\n";
        }
    }
    std::cout << testing::registry().size() << " original CUSP QA tests, " << failed_tests << " failed\n";
    return failed_tests ? 1 : 0;
}
