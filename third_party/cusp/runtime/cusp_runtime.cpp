#include "cusp_runtime.h"
#include "super_launcher.h"

#include <acl/acl.h>
#include <complex>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace {

struct RuntimeState {
    SuperContext* context = nullptr;
    RuntimeState()
    {
        const char* binary = std::getenv("SUPER_NVASCEND_BINARY");
        if (SuperOpen(binary ? binary : "cusp_arithmetic.o", 0, &context) != 0)
            throw std::runtime_error("CUSP compatibility runtime: SuperOpen failed");
    }
    ~RuntimeState() { if (context) SuperClose(context); }
};

SuperContext* context()
{
    static RuntimeState state;
    return state.context;
}

bool valid_launch(const void* first, const void* second, void* output,
                  std::size_t count, int grid_size, int block_size)
{
    return first && second && output && count > 0 && count <= 0x7FFFFFFFULL &&
           grid_size > 0 && block_size > 0;
}

} // namespace

cudaError_t cudaMalloc(void** pointer, std::size_t bytes)
{
    if (!pointer) return cudaErrorInvalidValue;
    *pointer = nullptr;
    if (bytes == 0) return cudaSuccess;
    context();
    return aclrtMalloc(pointer, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
}

cudaError_t cudaFree(void* pointer)
{
    if (!pointer) return cudaSuccess;
    return aclrtFree(pointer);
}

cudaError_t cudaMemcpy(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind)
{
    if (bytes == 0) return cudaSuccess;
    if (!destination || !source) return cudaErrorInvalidValue;
    context();
    aclrtMemcpyKind mapped;
    switch (kind) {
    case cudaMemcpyHostToHost: mapped = ACL_MEMCPY_HOST_TO_HOST; break;
    case cudaMemcpyHostToDevice: mapped = ACL_MEMCPY_HOST_TO_DEVICE; break;
    case cudaMemcpyDeviceToHost: mapped = ACL_MEMCPY_DEVICE_TO_HOST; break;
    case cudaMemcpyDeviceToDevice: mapped = ACL_MEMCPY_DEVICE_TO_DEVICE; break;
    default: return cudaErrorInvalidValue;
    }
    return aclrtMemcpy(destination, bytes, source, bytes, mapped);
}

cudaError_t cudaDeviceSynchronize()
{
    return aclrtSynchronizeStream(SuperStream(context()));
}

cudaError_t cudaPeekAtLastError()
{
    return cudaSuccess;
}

const char* cudaGetErrorName(cudaError_t error)
{
    switch (error) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    default: return "cudaErrorUnknown";
    }
}

namespace cusp { namespace detail {

cudaError_t binary_launch(BinaryOperation operation, ValueType type,
                          const void* first, const void* second, void* output,
                          std::size_t count, int grid_size, int block_size)
{
    if (!valid_launch(first, second, output, count, grid_size, block_size))
        return cudaErrorInvalidValue;
    const int N = static_cast<int>(count);
    const std::uint64_t elements = static_cast<std::uint64_t>(count) *
                                   (type == ValueType::ComplexFloat ? 2 : 1);
    if (type == ValueType::Float) {
        auto* a = static_cast<const float*>(first);
        auto* b = static_cast<const float*>(second);
        auto* c = static_cast<float*>(output);
        if (operation == BinaryOperation::Add)
            return SuperLaunchCuspAddFloatKernel(context(), a, elements, b, elements, c, elements,
                                                 N, grid_size, block_size);
        if (operation == BinaryOperation::Multiply)
            return SuperLaunchCuspMultiplyFloatKernel(context(), a, elements, b, elements, c, elements,
                                                      N, grid_size, block_size);
        return SuperLaunchCuspDivideFloatKernel(context(), a, elements, b, elements, c, elements,
                                                N, grid_size, block_size);
    }
    if (type == ValueType::Int16) {
        auto* a = static_cast<const std::int16_t*>(first);
        auto* b = static_cast<const std::int16_t*>(second);
        auto* c = static_cast<std::int16_t*>(output);
        if (operation == BinaryOperation::Add)
            return SuperLaunchCuspAddInt16Kernel(context(), a, elements, b, elements, c, elements,
                                                 N, grid_size, block_size);
        if (operation == BinaryOperation::Multiply)
            return SuperLaunchCuspMultiplyInt16Kernel(context(), a, elements, b, elements, c, elements,
                                                      N, grid_size, block_size);
        return SuperLaunchCuspDivideInt16Kernel(context(), a, elements, b, elements, c, elements,
                                                N, grid_size, block_size);
    }
    auto* a = static_cast<const float*>(first);
    auto* b = static_cast<const float*>(second);
    auto* c = static_cast<float*>(output);
    if (operation == BinaryOperation::Add)
        return SuperLaunchCuspAddComplexFloatKernel(context(), a, elements, b, elements, c, elements,
                                                    N, grid_size, block_size);
    if (operation == BinaryOperation::Multiply)
        return SuperLaunchCuspMultiplyComplexFloatKernel(context(), a, elements, b, elements, c, elements,
                                                         N, grid_size, block_size);
    return SuperLaunchCuspDivideComplexFloatKernel(context(), a, elements, b, elements, c, elements,
                                                   N, grid_size, block_size);
}

cudaError_t multiply_const_launch(ValueType type, const void* input, void* output,
                                  const void* scalar, std::size_t count,
                                  int grid_size, int block_size)
{
    if (!scalar || !valid_launch(input, input, output, count, grid_size, block_size))
        return cudaErrorInvalidValue;
    const int N = static_cast<int>(count);
    const std::uint64_t elements = static_cast<std::uint64_t>(count) *
                                   (type == ValueType::ComplexFloat ? 2 : 1);
    if (type == ValueType::Float) {
        return SuperLaunchCuspMultiplyConstFloatKernel(
            context(), static_cast<const float*>(input), elements, static_cast<float*>(output), elements,
            *static_cast<const float*>(scalar), N, grid_size, block_size);
    }
    if (type == ValueType::Int16) {
        return SuperLaunchCuspMultiplyConstInt16Kernel(
            context(), static_cast<const std::int16_t*>(input), elements,
            static_cast<std::int16_t*>(output), elements,
            *static_cast<const std::int16_t*>(scalar), N, grid_size, block_size);
    }
    const auto* value = static_cast<const std::complex<float>*>(scalar);
    return SuperLaunchCuspMultiplyConstComplexFloatKernel(
        context(), static_cast<const float*>(input), elements, static_cast<float*>(output), elements,
        value->real(), value->imag(), N, grid_size, block_size);
}

}} // namespace cusp::detail
