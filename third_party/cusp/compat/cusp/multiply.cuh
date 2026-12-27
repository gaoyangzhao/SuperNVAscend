#pragma once

#include <cusp/detail/binary.h>

namespace cusp {

template <typename T>
class multiply : public kernel {
    int _ninputs;
    void** _dev_ptr_array;
public:
    multiply(int ninputs = 2) : _ninputs(ninputs), _dev_ptr_array(nullptr) {}
    cudaError_t launch(const std::vector<const void*>& inputs, T* output,
                       int ninputs, int grid_size, int block_size,
                       std::size_t nitems, cudaStream_t stream = 0)
    {
        return detail::launch_sequence(detail::BinaryOperation::Multiply, inputs, output,
                                       ninputs, grid_size, block_size, nitems, stream);
    }
    cudaError_t launch(const std::vector<const void*>& inputs,
                       const std::vector<void*>& outputs, std::size_t nitems) override
    {
        if (outputs.empty()) return cudaErrorInvalidValue;
        return launch(inputs, static_cast<T*>(outputs[0]), _ninputs,
                      _grid_size, _block_size, nitems, _stream);
    }
    cudaError_t occupancy(int* minBlock, int* minGrid) override
    {
        return detail::fixed_occupancy(minBlock, minGrid);
    }
};

} // namespace cusp
