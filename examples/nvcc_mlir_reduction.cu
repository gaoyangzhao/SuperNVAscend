/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Modifications: Use volatile C++ accesses for MLIR LLVM-import compatibility.
 */

#include <stdint.h>

struct alignas(16) PackedReductionParam {
    volatile uint64_t* input;
    volatile uint64_t* output;
    uint64_t nPacks;
};

extern "C" __global__ void PackedReductionKernel(PackedReductionParam param)
{
    uint64_t sum0 = 0;
    uint64_t sum1 = 0;
    for (uint64_t index = 0; index < param.nPacks; ++index) {
        uint64_t first = param.input[2 * index];
        uint64_t second = param.input[2 * index + 1];
        sum0 += first;
        sum1 += second;
    }
    param.output[0] = sum0;
    param.output[1] = sum1;
}
