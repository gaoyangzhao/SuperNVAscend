#include "cusp_arithmetic.h"
#include <cusp/multiply_const.cuh>
#include <cusp_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    std::vector<float> a{1.0F, 2.0F, 3.0F};
    std::vector<float> b{4.0F, 5.0F, 6.0F};
    std::vector<float> output(3, 0.0F);
    cuspAddFloat(a.data(), b.data(), output.data(), 3);
    for (int i = 0; i < 3; ++i)
        if (std::fabs(output[i] - (a[i] + b[i])) > 1e-6F)
            return 1;
    cuspMultiplyFloat(a.data(), b.data(), output.data(), 3);
    for (int i = 0; i < 3; ++i)
        if (std::fabs(output[i] - a[i] * b[i]) > 1e-6F)
            return 1;
    cuspDivideFloat(a.data(), b.data(), output.data(), 3);
    for (int i = 0; i < 3; ++i)
        if (std::fabs(output[i] - a[i] / b[i]) > 1e-6F)
            return 1;
    cuspMultiplyConstFloat(a.data(), output.data(), 2.0F, 3);
    for (int i = 0; i < 3; ++i)
        if (std::fabs(output[i] - 2.0F * a[i]) > 1e-6F)
            return 1;
    const std::size_t bytes = a.size() * sizeof(float);
    float* device_input = nullptr;
    float* device_output = nullptr;
    if (cudaMalloc(&device_input, bytes) != cudaSuccess ||
        cudaMalloc(&device_output, bytes) != cudaSuccess)
        return 1;
    cusp::multiply_const<float> operation(3.0F);
    if (cudaMemcpy(device_input, a.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        operation.launch_default_occupancy({device_input}, {device_output}, a.size()) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return 1;
    for (int i = 0; i < 3; ++i)
        if (std::fabs(output[i] - 3.0F * a[i]) > 1e-6F)
            return 1;
    cudaFree(device_input);
    cudaFree(device_output);
    std::cout << "PASS installed CUSP arithmetic subset and template-class consumer\n";
    return 0;
}
