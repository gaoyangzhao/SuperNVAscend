#pragma once

#include <cusp/kernel.cuh>
#include <vector>

namespace cusp { namespace detail {

template <typename T>
cudaError_t launch_sequence(BinaryOperation operation,
                            const std::vector<const void*>& inputs, T* output,
                            int ninputs, int grid_size, int block_size,
                            std::size_t nitems, cudaStream_t stream)
{
    if (stream != 0 || ninputs < 2 || static_cast<std::size_t>(ninputs) > inputs.size())
        return cudaErrorNotSupported;
    if (nitems == 0)
        return cudaSuccess;
    if (grid_size <= 0 || block_size <= 0)
        return cudaErrorInvalidValue;
    cudaError_t status = binary_launch(operation, TypeTag<T>::value, inputs[0], inputs[1],
                                       output, nitems, grid_size, block_size);
    for (int index = 2; status == cudaSuccess && index < ninputs; ++index) {
        status = binary_launch(operation, TypeTag<T>::value, output, inputs[index],
                               output, nitems, grid_size, block_size);
    }
    return status;
}

inline cudaError_t fixed_occupancy(int* minBlock, int* minGrid)
{
    if (!minBlock || !minGrid)
        return cudaErrorInvalidValue;
    *minBlock = 256;
    *minGrid = 0;
    return cudaSuccess;
}

}} // namespace cusp::detail
