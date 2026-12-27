#pragma once

#include <cusp_runtime.h>
#include <stdexcept>
#include <string>

template <typename T>
void check(T result, const char* expression, const char* file, int line)
{
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 ": " + expression + " failed with status " +
                                 std::to_string(static_cast<int>(result)));
    }
}

#define checkCudaErrors(value) check((value), #value, __FILE__, __LINE__)
