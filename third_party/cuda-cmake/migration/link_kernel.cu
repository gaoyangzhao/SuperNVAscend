#include <cuda_runtime.h>

extern "C" __global__ void LibraryLinkKernel(const float *input, float *output, int N)
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < N) {
        output[index] = 2.0F * input[index] + 1.0F;
    }
}
