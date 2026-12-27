// SPDX-License-Identifier: Apache-2.0
__device__ float CuspComplexMultiplyReal(float ar, float ai, float br, float bi)
{
    return ar * br - ai * bi;
}

__device__ float CuspComplexMultiplyImag(float ar, float ai, float br, float bi)
{
    return ar * bi + ai * br;
}
