// SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modifications: Lower the packed-reduction kernel to dynamic-trip-count HIVM.

module attributes {memref.memref_as_ptr} {
  func.func @PackedReductionKernel(
      %input: memref<?xi64, #hivm.address_space<gm>>,
      %output: memref<?xi64, #hivm.address_space<gm>>,
      %nPacks: i64)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init = arith.constant 0 : i64
    %n = arith.index_cast %nPacks : i64 to index
    %sums:2 = scf.for %iv = %c0 to %n step %c1
        iter_args(%sum0 = %init, %sum1 = %init) -> (i64, i64) {
      %offset0 = arith.muli %iv, %c2 : index
      %offset1 = arith.addi %offset0, %c1 : index
      %first = memref.load %input[%offset0] {disableDCache = 0 : i32} : memref<?xi64, #hivm.address_space<gm>>
      %second = memref.load %input[%offset1] {disableDCache = 0 : i32} : memref<?xi64, #hivm.address_space<gm>>
      %next0 = arith.addi %sum0, %first : i64
      %next1 = arith.addi %sum1, %second : i64
      scf.yield %next0, %next1 : i64, i64
    }
    memref.store %sums#0, %output[%c0] {disableDCache = 0 : i32} : memref<?xi64, #hivm.address_space<gm>>
    memref.store %sums#1, %output[%c1] {disableDCache = 0 : i32} : memref<?xi64, #hivm.address_space<gm>>
    return
  }
}
