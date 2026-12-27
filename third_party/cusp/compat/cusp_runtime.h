#pragma once

#include <complex>
#include <cmath>
#include <cstddef>
#include <cstdint>

using cudaError_t = int;
using std::abs;
using cudaStream_t = void*;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr cudaError_t cudaErrorInvalidValue = 1;
static constexpr cudaError_t cudaErrorMemoryAllocation = 2;
static constexpr cudaError_t cudaErrorNotSupported = 3;
static constexpr cudaError_t cudaErrorUnknown = 4;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost,
    cudaMemcpyHostToDevice,
    cudaMemcpyDeviceToHost,
    cudaMemcpyDeviceToDevice,
};

cudaError_t cudaMalloc(void** pointer, std::size_t bytes);
template <typename T>
cudaError_t cudaMalloc(T** pointer, std::size_t bytes)
{
    return cudaMalloc(reinterpret_cast<void**>(pointer), bytes);
}
cudaError_t cudaFree(void* pointer);
cudaError_t cudaMemcpy(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorName(cudaError_t error);

namespace cusp { namespace detail {

enum class ValueType { Float, Int16, ComplexFloat };

template <typename T>
struct TypeTag;
template <>
struct TypeTag<float> { static constexpr ValueType value = ValueType::Float; };
template <>
struct TypeTag<std::int16_t> { static constexpr ValueType value = ValueType::Int16; };
template <>
struct TypeTag<std::complex<float>> { static constexpr ValueType value = ValueType::ComplexFloat; };

enum class BinaryOperation { Add, Multiply, Divide };

cudaError_t binary_launch(BinaryOperation operation, ValueType type,
                          const void* first, const void* second, void* output,
                          std::size_t count, int grid_size, int block_size);
cudaError_t multiply_const_launch(ValueType type, const void* input, void* output,
                                  const void* scalar, std::size_t count,
                                  int grid_size, int block_size);

}} // namespace cusp::detail
