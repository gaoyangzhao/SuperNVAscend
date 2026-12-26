/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Modifications: validate the extracted scalar NCCL FuncSum call chain.
 */

#include "nccl_scalar_reduce.h"

extern "C" __global__ void NcclSumU64Kernel(
    const uint64_t* inputA, const uint64_t* inputB, uint64_t* output)
{
    uint64_t block = blockIdx.x;
    output[block] = applyReduce(FuncSum<uint64_t>(), inputA[block], inputB[block]);
}

extern "C" __global__ void NcclSumF32Kernel(
    const float* inputA, const float* inputB, float* output)
{
    uint64_t block = blockIdx.x;
    output[block] = applyReduce(FuncSum<float>(), inputA[block], inputB[block]);
}
