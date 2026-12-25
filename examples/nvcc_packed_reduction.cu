/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Modifications: Adapted as the SuperNVAscend packed-reduction validation kernel.
 */

#include <stdint.h>

struct alignas(16) PackedReductionParam {
    uint64_t* input;
    uint64_t* output;
    uint64_t nPacks;
};

extern "C" __global__ void PackedReductionKernel(PackedReductionParam param)
{
    uint64_t sum0 = 0;
    uint64_t sum1 = 0;
    for (uint64_t index = 0; index < param.nPacks; ++index) {
        uint64_t first;
        uint64_t second;
        asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(first), "=l"(second) : "l"(param.input + 2 * index) : "memory");
        sum0 += first;
        sum1 += second;
    }
    asm volatile("st.volatile.global.v2.u64 [%2], {%0,%1};" ::"l"(sum0), "l"(sum1), "l"(param.output) : "memory");
}
