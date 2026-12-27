#include "cusp_arithmetic.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Binary = void (*)(const float*, const float*, float*, int);

bool close(float actual, float expected)
{
    return std::fabs(actual - expected) <= 1e-5F * std::max(1.0F, std::fabs(expected));
}

bool check_binary(Binary operation, char kind, int n)
{
    std::vector<float> a(n), b(n), output(n, -1.0F);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i + 1);
        b[i] = static_cast<float>(i + 2);
    }
    operation(a.data(), a.data(), output.data(), n);
    for (int i = 0; i < n; ++i) {
        float expected = kind == '+' ? 2.0F * a[i] : kind == '*' ? a[i] * a[i] : 1.0F;
        if (!close(output[i], expected))
            return false;
    }
    operation(a.data(), b.data(), output.data(), n);
    for (int i = 0; i < n; ++i) {
        float expected = kind == '+' ? a[i] + b[i] : kind == '*' ? a[i] * b[i] : a[i] / b[i];
        if (!close(output[i], expected))
            return false;
    }
    return true;
}

bool check_constant(int n)
{
    std::vector<float> input(n), output(n, -1.0F);
    for (int i = 0; i < n; ++i)
        input[i] = static_cast<float>(i);
    cuspMultiplyConstFloat(input.data(), output.data(), 3.0F, n);
    for (int i = 0; i < n; ++i)
        if (!close(output[i], 3.0F * input[i]))
            return false;
    return true;
}

int main()
{
    for (int n : {0, 1, 300, 102400}) {
        if (!check_binary(cuspAddFloat, '+', n) || !check_binary(cuspMultiplyFloat, '*', n)) {
            std::cerr << "add/multiply QA mismatch at N=" << n << "\n";
            return 1;
        }
        if (!check_constant(n)) {
            std::cerr << "multiply_const QA mismatch at N=" << n << "\n";
            return 1;
        }
    }
    for (int n : {0, 1, 300, 10240}) {
        if (!check_binary(cuspDivideFloat, '/', n)) {
            std::cerr << "divide QA mismatch at N=" << n << "\n";
            return 1;
        }
    }
    for (Binary operation : {cuspAddFloat, cuspMultiplyFloat, cuspDivideFloat}) {
        bool rejected = false;
        try {
            operation(nullptr, nullptr, nullptr, -1);
        } catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find("non-negative") != std::string::npos;
        }
        if (!rejected)
            return 1;
    }
    bool rejected = false;
    try {
        cuspMultiplyConstFloat(nullptr, nullptr, 2.0F, -1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        return 1;
    std::cout << "PASS CUSP original QA float port, four public APIs, boundaries, and diagnostics\n";
    return 0;
}
