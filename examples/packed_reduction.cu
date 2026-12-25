/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Modifications: Adapted as an Ascend source-migration validation kernel.
 */

struct alignas(16) PackedReductionParam {
    __gm__ uint64_t* input;
    __gm__ uint64_t* output;
    uint64_t nPacks;
};

inline __device__ void load128(const uint64_t* ptr, uint64_t& v0, uint64_t& v1)
{
    asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(v0), "=l"(v1) : "l"(ptr) : "memory");
}

inline __device__ void store128(uint64_t* ptr, uint64_t v0, uint64_t v1)
{
    asm volatile("st.volatile.global.v2.u64 [%2], {%0,%1};" ::"l"(v0), "l"(v1), "l"(ptr) : "memory");
}

extern "C" __global__ void PackedReductionKernel(PackedReductionParam param)
{
    uint64_t sum0 = 0;
    uint64_t sum1 = 0;
    for (uint64_t index = 0; index < param.nPacks; ++index) {
        uint64_t first;
        uint64_t second;
        load128(param.input + 2 * index, first, second);
        sum0 += first;
        sum1 += second;
    }
    store128(param.output, sum0, sum1);
}

#define EXPORT_AIV_META_INFO(kernel_name)                            \
    static const struct FunLevelKType kernel_name##_kernel_type_section \
        __attribute__((used, section(".ascend.meta." #kernel_name)))  \
        = {{F_TYPE_KTYPE, sizeof(unsigned int), K_TYPE_AIV}}

EXPORT_AIV_META_INFO(PackedReductionKernel);
