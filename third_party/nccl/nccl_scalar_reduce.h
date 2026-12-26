/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Scalar subset extracted from NCCL src/device/op128.h and reduce_kernel.h.
 * Upstream revision: 351f33fd087e0c4d0cfb99f1c61dc13da7996c28.
 * Only 32/64-bit scalar FuncSum operations are included; this is not the
 * complete NCCL device implementation.
 */

#ifndef SUPER_NVASCEND_NCCL_SCALAR_REDUCE_H
#define SUPER_NVASCEND_NCCL_SCALAR_REDUCE_H

#include <stdint.h>

template<int Size>
union BytePack;
template <>
union BytePack<0> {};
template <>
union BytePack<1> {
  uint8_t u8[1], native;
};
template <>
union BytePack<2> {
  BytePack<1> half[2];
  BytePack<1> b1[2];
  uint8_t u8[2];
  uint16_t u16[1], native;
};
template <>
union BytePack<4> {
  BytePack<2> half[2];
  BytePack<1> b1[4];
  BytePack<2> b2[2];
  uint8_t u8[4];
  uint16_t u16[2];
  uint32_t u32[1], native;
};
template <>
union BytePack<8> {
  BytePack<4> half[2];
  BytePack<1> b1[8];
  BytePack<2> b2[4];
  BytePack<4> b4[2];
  uint8_t u8[8];
  uint16_t u16[4];
  uint32_t u32[2];
  uint64_t u64[1], native;
};

template <typename T>
struct BytePackOf {
  static constexpr int Size = sizeof(T);
  using Pack = BytePack<Size>;
};

template <typename T>
__device__ __forceinline__ typename BytePackOf<T>::Pack toPack(T value) {
  union {
    typename BytePackOf<T>::Pack p;
    T v;
  };
  v = value;
  return p;
}

template <typename T>
__device__ __forceinline__ T fromPack(typename BytePackOf<T>::Pack pack) {
  union {
    typename BytePackOf<T>::Pack p;
    T v;
  };
  p = pack;
  return v;
}

template <typename T>
struct FuncSum {
  using EltType = T;
  __device__ __forceinline__ FuncSum(uint64_t opArg = 0) {};
};

template <typename Fn, int EltPerPack>
struct Apply_Reduce;

template <typename Fn, int EltPerPack>
struct Apply_Reduce_MaybeEmpty : Apply_Reduce<Fn, EltPerPack> {};

template <typename Fn, typename Pack>
__device__ __forceinline__ Pack applyReduce(Fn fn, Pack a, Pack b) {
  return fromPack<Pack>(Apply_Reduce_MaybeEmpty<Fn, BytePackOf<Pack>::Size / sizeof(typename Fn::EltType)>::reduce(
    fn, toPack(a), toPack(b)));
}

template <typename T>
struct Apply_Reduce<FuncSum<T>, /*EltPerPack=*/1> {
  __device__ __forceinline__ static BytePack<sizeof(T)> reduce(FuncSum<T> fn, BytePack<sizeof(T)> a,
                                                               BytePack<sizeof(T)> b) {
    return toPack<T>(fromPack<T>(a) + fromPack<T>(b));
  }
};

#endif
