#pragma once

#include <cusp/detail/binary.h>

namespace cusp {

template <typename T>
class multiply_const : public kernel {
    T _k;
public:
    multiply_const(T k) : _k(k) {}
    void set_k(T k) { _k = k; }
    cudaError_t launch(const T* in, T* out, T k, int grid_size, int block_size,
                       int N, cudaStream_t stream = 0)
    {
        if (stream != 0) return cudaErrorNotSupported;
        if (N == 0) return cudaSuccess;
        if (N < 0 || grid_size <= 0 || block_size <= 0 || !in || !out)
            return cudaErrorInvalidValue;
        return detail::multiply_const_launch(detail::TypeTag<T>::value, in, out, &k,
                                             static_cast<std::size_t>(N), grid_size, block_size);
    }
    cudaError_t launch(const std::vector<const void*>& inputs,
                       const std::vector<void*>& outputs, std::size_t nitems) override
    {
        if (inputs.empty() || outputs.empty() || nitems > 0x7FFFFFFFULL)
            return cudaErrorInvalidValue;
        return launch(static_cast<const T*>(inputs[0]), static_cast<T*>(outputs[0]), _k,
                      _grid_size, _block_size, static_cast<int>(nitems), _stream);
    }
    cudaError_t occupancy(int* minBlock, int* minGrid) override
    {
        return detail::fixed_occupancy(minBlock, minGrid);
    }
};

} // namespace cusp
