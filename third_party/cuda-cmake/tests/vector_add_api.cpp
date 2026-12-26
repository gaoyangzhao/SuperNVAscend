#include "kernel.cuh"
#include "cpu.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main()
{
#ifdef CUDA_AVAILABLE
    setenv("SUPER_NVASCEND_BINARY", "/does/not/exist/kernel.o", 1);
    bool missing_binary = false;
    try {
        float a = 1.0F;
        float b = 2.0F;
        float c = 0.0F;
        vectorAddCUDA(&a, &b, &c, 1);
    } catch (const std::runtime_error& error) {
        missing_binary = std::string(error.what()).find("SuperOpen") != std::string::npos;
    }
    unsetenv("SUPER_NVASCEND_BINARY");
    if (!missing_binary) {
        std::cerr << "missing kernel binary did not produce the expected diagnostic\n";
        return 1;
    }
#endif
    for (int n : {0, 1, 10, 300}) {
        std::vector<float> a(n);
        std::vector<float> b(n);
        std::vector<float> c(n, -1.0F);
        for (int i = 0; i < n; ++i) {
            a[i] = 0.25F * static_cast<float>(i);
            b[i] = 2.0F * static_cast<float>(i);
        }
#ifdef CUDA_AVAILABLE
        vectorAddCUDA(a.data(), b.data(), c.data(), n);
#else
        vectorAddCPU(a.data(), b.data(), c.data(), n);
#endif
        for (int i = 0; i < n; ++i) {
            if (std::fabs(c[i] - (a[i] + b[i])) > 1e-6F) {
                std::cerr << "result mismatch at " << i << "\n";
                return 1;
            }
        }
    }
#ifdef CUDA_AVAILABLE
    bool invalid_size = false;
    try {
        vectorAddCUDA(nullptr, nullptr, nullptr, -1);
    } catch (const std::invalid_argument& error) {
        invalid_size = std::string(error.what()).find("non-negative") != std::string::npos;
    }
    if (!invalid_size) {
        std::cerr << "negative size did not produce the expected diagnostic\n";
        return 1;
    }

#endif
    std::cout << "PASS public vector-add API, boundaries, and diagnostics\n";
    return 0;
}
