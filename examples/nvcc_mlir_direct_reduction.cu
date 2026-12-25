/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Modifications: Use direct pointer and scalar kernel parameters.
 */

#include <stdint.h>

extern "C" __global__ void PackedReductionKernel(
    volatile uint64_t* input, volatile uint64_t* output, uint64_t nPacks)
{
    uint64_t sum0 = 0;
    uint64_t sum1 = 0;
    for (uint64_t index = 0; index < nPacks; ++index) {
        uint64_t first = input[2 * index];
        uint64_t second = input[2 * index + 1];
        sum0 += first;
        sum1 += second;
    }
    output[0] = sum0;
    output[1] = sum1;
}
