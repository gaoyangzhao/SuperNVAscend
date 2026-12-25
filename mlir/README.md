# Native C++ NVVM/LLVM → AscendNPU IR pass

This directory contains `NVVMToHIVMPass`, a loadable C++ MLIR pass. The current vertical slice recognizes the `PackedReductionKernel` control-flow structure and emits a real `func.func` containing `scf.for` and GM memref accesses.

## Verified input forms

- A by-value `PackedReductionParam` with two pointers and `nPacks`.
- Direct `ptr, ptr, i64` kernel parameters.
- Dynamic `memref<?xi64>` output with `memref.memref_as_ptr`.
- Volatile scalar GM accesses lowered with `disableDCache = 0 : i32`.

The pass rejects other control flow instead of emitting an unverified fallback.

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

Use `--pass-pipeline` because individual command-line pass options are constructed before the plugin is loaded.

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

## Integration checks

Run both the by-value-structure and direct-parameter cases, including NPU execution:

```bash
python3 /path/to/SuperNVAscend/mlir/tests/run_integration.py \
  --npuir-build /data/zgy/npuir-build \
  --plugin-build /data/zgy/super-nvascend-mlir-build
```

A successful run prints `PASS native C++ pass case: struct` and `PASS native C++ pass case: direct`.

## Current limits

The pass handles only the verified reduction CFG. It does not yet implement arbitrary signatures, thread/block indices, warp operations, shared memory, atomics, or complete CUDA memory ordering. The frontend currently uses Clang `-O1` and `opt-14 -opaque-pointers` before `mlir-translate --import-llvm`.
