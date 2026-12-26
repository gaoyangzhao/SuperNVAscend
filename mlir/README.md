# Native C++ NVVM/LLVM → AscendNPU IR pass

This directory contains `NVVMToHIVMPass`, a loadable C++ MLIR pass. It recognizes the fixed `PackedReductionKernel` control-flow structure and also lowers selected single-basic-block kernels through the SSA-based `StraightLine` module. Output contains real `func.func` operations and GM memref accesses.

## Verified input forms

- A by-value `PackedReductionParam` with two pointers and `nPacks`.
- Direct `ptr, ptr, i64` kernel parameters.
- Direct `BlockAdd` with `blockIdx.x` lowered to an explicit logical `blockId` parameter.
- Selected straight-line kernels with direct pointers, integer/`f32`/`f64` scalar parameters, and a final explicit `blockId`.
- One-dimensional `i64` GEP indexing and GM load/store operations.
- Integer add/sub/mul/and/or/xor/shl, floating add/sub/mul, and integer zext/sext/trunc.
- Dynamic `memref<?xi64>` and `memref<?xf32>` output with `memref.memref_as_ptr`.
- Volatile scalar GM accesses lowered with `disableDCache = 0 : i32`.

The pass rejects unsupported control flow, operations, address spaces, and pointer forms. It does not emit an unverified fallback. A module may contain multiple selected kernels; the placeholder `blockIdx` global is removed only after all of them have been lowered. An external declaration selected as a kernel produces a diagnostic rather than dereferencing an empty body.

## Build the matching BiShengIR toolchain

The verified build uses AscendNPU IR `v1.1.0-post2`, LLVM 19.1.7, GCC 14, CMake 3.31, and Ninja 1.13. Build in a dedicated directory; the existing CANN installation is not modified.

```bash
git clone --depth 1 --branch v1.1.0-post2 \
  https://github.com/Ascend/AscendNPU-IR.git npuir-src
cd npuir-src
git submodule update --init --depth 1 third-party/llvm-project
git submodule update --init --depth 1 third-party/torch-mlir
./build-tools/apply_patches.sh
patch -p1 < /path/to/SuperNVAscend/mlir/patches/0001-add-collapse-shape-instantiation.patch
```

The patch adds the missing `collapseAndReplace<CollapseShapeOp>` explicit instantiation required at the final link step.

Configure a minimal build:

```bash
cmake third-party/llvm-project/llvm -G Ninja -B /data/zgy/npuir-build \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS=-rdynamic \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_EXTERNAL_PROJECTS=bishengir \
  -DLLVM_EXTERNAL_BISHENGIR_SOURCE_DIR="$PWD" \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DLLVM_CCACHE_BUILD=OFF \
  -DLLVM_INSTALL_UTILS=ON \
  -DCMAKE_INSTALL_PREFIX=/data/zgy/npuir-install \
  -DLLVM_BSPUB_DAVINCI_BISHENGIR=ON \
  -DBSPUB_DAVINCI_BISHENGIR=ON \
  -DBISHENGIR_PUBLISH=ON \
  -DBISHENGIR_BUILD_TEMPLATE=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF

ninja -C /data/zgy/npuir-build -j 64 \
  bishengir-opt bishengir-compile mlir-translate
```

`-rdynamic` lets the plugin use the host's MLIR registry. The plugin is built with `-fno-rtti` to match the toolchain. Do not statically link a second MLIR registry into the plugin.

## Build and load the pass

```bash
cmake -S /path/to/SuperNVAscend/mlir \
  -B /data/zgy/super-nvascend-mlir-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR=/data/zgy/npuir-build/lib/cmake/mlir \
  -DLLVM_DIR=/data/zgy/npuir-build/lib/cmake/llvm
cmake --build /data/zgy/super-nvascend-mlir-build -j 16
```

Run the registered pass:

```bash
export PATH=/data/zgy/npuir-build/bin:/usr/local/Ascend/cann/bin:$PATH

/data/zgy/npuir-build/bin/bishengir-opt \
  /path/to/SuperNVAscend/mlir/tests/nvcc_mlir_reduction_O1.mlir \
  --load-pass-plugin=/data/zgy/super-nvascend-mlir-build/SuperNVAscendPass.so \
  --pass-pipeline="builtin.module(super-nvvm-to-hivm)" \
  -o hivm_reduction.mlir
```

Use `--pass-pipeline` because individual command-line pass options are constructed before the plugin is loaded. Select other straight-line kernel names explicitly:

```bash
--pass-pipeline="builtin.module(super-nvvm-to-hivm{straight-line-kernels=NcclSumU64Kernel,NcclSumF32Kernel})"
```

The default list covers the five kernels in `examples/nvcc_straight_line.cu`. The NCCL scalar example uses the custom list above. `nvvm_ascend.py` wraps Clang, `opt-14`, MLIR import, this pass, remote BiShengIR compilation, and an optional host validation program.

Compile the generated IR:

```bash
/data/zgy/npuir-build/bin/bishengir-compile \
  hivm_reduction.mlir -o hivm_reduction.o \
  --enable-hivm-compile --target=Ascend910B3
```

`hivmc` must also be available through `PATH`. The runtime host is `examples/hivm_dynamic_reduction_main.cpp`.

## Dynamic memref host ABI

Each dynamic memref is expanded to five fields in this order:

```text
allocated pointer, aligned pointer, offset, size[0], stride[0]
```

The reduction passes two descriptors followed by `nPacks`: 11 64-bit values total. Keep descriptor fields naturally aligned at 8 bytes. An outer `alignas(16)` parameter structure is valid, but applying it to the 40-byte descriptor itself would shift subsequent arguments.

`ScaleKernel` has two descriptors followed by `uint64_t scale` and `uint64_t blockId`. `AxpyKernel` has three descriptors followed by a 32-bit `float`, four bytes of natural padding, and `blockId`. See `examples/hivm_straight_line_main.cpp` and `examples/hivm_nccl_scalar_main.cpp`. These host-side layouts are currently supplied explicitly for each validation program.

## Explicit block-ID fallback

`examples/nvcc_explicit_block_add.cu` uses `blockIdx.x` through the frontend compatibility shim. The C++ pass replaces the `@blockIdx` global read with an explicit `blockId` parameter, removes the placeholder global, and emits a direct `BlockAdd` HIVM function. `examples/hivm_explicit_block_main.cpp` launches one logical block at a time and supplies `blockId` explicitly.

This is a correctness fallback for logical block indexing. It does not claim that native multi-block `get_block_idx` scheduling has been solved. All 16 output values have been verified on Ascend 910B3.

## Integration checks

Run reduction, explicit-block, straight-line, NCCL scalar, and diagnostic checks:

```bash
python3 /path/to/SuperNVAscend/mlir/tests/run_integration.py \
  --npuir-build /data/zgy/npuir-build \
  --plugin-build /data/zgy/super-nvascend-mlir-build
```

A successful run prints `PASS native C++ pass case:` for `struct`, `direct`, `explicit-block`, `straight-line`, and `nccl-scalar`, followed by the diagnostic check. The five straight-line and two NCCL scalar kernels each check 16 outputs and two output guards.

Useful options:

```bash
# Compile all cases without executing on an NPU.
python3 mlir/tests/run_integration.py --npuir-build /data/zgy/npuir-build \
  --plugin-build /data/zgy/super-nvascend-mlir-build --compile-only

# Run only selected cases; --device applies to straight-line and NCCL scalar hosts.
python3 mlir/tests/run_integration.py --npuir-build /data/zgy/npuir-build \
  --plugin-build /data/zgy/super-nvascend-mlir-build \
  --cases straight-line nccl-scalar diagnostics --device 0
```

The fixed reduction and original `BlockAdd` hosts currently select device 0 themselves.

## Current limits

The pass handles the verified reduction CFG, direct `BlockAdd`, and selected straight-line kernels. The generic path currently requires direct pointer parameters with typed GEP accesses, `i64` memory indices, scalar arithmetic, and a final void return. General control flow, structure parameters, pointer casts, thread indices, warp operations, shared memory, atomics, and complete CUDA memory ordering remain unsupported. Only integer and `f32` examples have been validated on hardware. The frontend uses Clang `-O1` and `opt-14 -opaque-pointers` before `mlir-translate --import-llvm`; general inline PTX import is not supported by this route. Native multi-block `get_block_idx` is not claimed as solved. The NCCL scalar subset is pinned to upstream revision `351f33fd087e0c4d0cfb99f1c61dc13da7996c28` and does not include the complete NCCL library.
