#pragma once

#include <cusp_runtime.h>
#include <vector>

namespace cusp {

class kernel {
protected:
    int _block_size = 256;
    int _grid_size = 1;
    cudaStream_t _stream = 0;
    int _min_block = -1;
    int _min_grid = -1;

    virtual std::size_t threads_per_item() { return 1; }

public:
    kernel() = default;
    virtual ~kernel() = default;
    void set_stream(cudaStream_t stream) { _stream = stream; }
    void set_block_and_grid(int block_size, int grid_size)
    {
        _block_size = block_size;
        _grid_size = grid_size;
    }
    virtual cudaError_t launch(const std::vector<const void*>& inputs,
                               const std::vector<void*>& outputs, std::size_t nitems) = 0;
    virtual cudaError_t launch_default_occupancy(const std::vector<const void*>& inputs,
                                                 const std::vector<void*>& outputs,
                                                 std::size_t nitems)
    {
        if (_min_block < 0 || _min_grid < 0)
            occupancy_internal();
        int grid = (nitems * threads_per_item() + _min_block - 1) / _min_block;
        set_block_and_grid(_min_block, grid);
        return launch(inputs, outputs, nitems);
    }
    virtual cudaError_t occupancy(int* minBlock, int* minGrid) = 0;
    cudaError_t occupancy_internal() { return occupancy(&_min_block, &_min_grid); }
};

} // namespace cusp
