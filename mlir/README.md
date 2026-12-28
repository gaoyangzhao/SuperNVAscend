# Native C++ NVVM/LLVM → AscendNPU IR pass

This directory contains `NVVMToHIVMPass`, a loadable C++ MLIR pass. It recognizes the fixed `PackedReductionKernel` control-flow structure and lowers selected generic kernels through the SSA-based `StraightLine` module. In addition to single-block kernels, thread-block mode supports scalar branch/loop CFG and logical `blockIdx.x`, `blockDim.x`, and `threadIdx.x`. Output contains real `func.func` operations and GM memref accesses. `KernelABI.cpp` exports the resulting parameter and execution metadata.

## Verified input forms

- A by-value `PackedReductionParam` with two pointers and `nPacks`.
- Direct `ptr, ptr, i64` kernel parameters.
- Direct `BlockAdd` with `blockIdx.x` lowered to an explicit logical `blockId` parameter.
- Selected straight-line kernels with direct pointers, integer/`f32`/`f64` scalar parameters, and a final explicit `blockId`.
- One-dimensional `i64` GEP indexing and GM load/store operations.
- Integer add/sub/mul/and/or/xor/shl, floating add/sub/mul, and integer zext/sext/trunc.
- Thread-block CFG with `br`, `cond_br`, scalar block arguments, integer `icmp`, scalar `select`, and void returns.
- Dynamic `memref<?xi64>` and `memref<?xf32>` output with `memref.memref_as_ptr`.
- Volatile scalar GM accesses lowered with `disableDCache = 0 : i32`.
- Optional ABI JSON containing execution mode, scalar types, memref element types, and pointer access attributes.

The pass rejects unsupported control flow, operations, address spaces, and pointer forms. It does not emit an unverified fallback. A module may contain multiple selected kernels; placeholder `blockIdx`, `blockDim`, and `threadIdx` globals are removed only after all of them have been lowered. An external declaration selected as a kernel produces a diagnostic rather than dereferencing an empty body.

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
cmake third-party/llvm-project/llvm -G Ninja -B /path/to/npuir-build \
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
  -DCMAKE_INSTALL_PREFIX=/path/to/npuir-install \
  -DLLVM_BSPUB_DAVINCI_BISHENGIR=ON \
  -DBSPUB_DAVINCI_BISHENGIR=ON \
  -DBISHENGIR_PUBLISH=ON \
  -DBISHENGIR_BUILD_TEMPLATE=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF

ninja -C /path/to/npuir-build -j 64 \
  bishengir-opt bishengir-compile mlir-translate
```

`-rdynamic` lets the plugin use the host's MLIR registry. The plugin is built with `-fno-rtti` to match the toolchain. Do not statically link a second MLIR registry into the plugin.

## Build and load the pass

```bash
cmake -S /path/to/SuperNVAscend/mlir \
  -B /path/to/super-nvascend-mlir-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR=/path/to/npuir-build/lib/cmake/mlir \
  -DLLVM_DIR=/path/to/npuir-build/lib/cmake/llvm
cmake --build /path/to/super-nvascend-mlir-build -j 16
```

Run the registered pass:

```bash
export PATH=/path/to/npuir-build/bin:/usr/local/Ascend/cann/bin:$PATH

/path/to/npuir-build/bin/bishengir-opt \
  /path/to/SuperNVAscend/mlir/tests/nvcc_mlir_reduction_O1.mlir \
  --load-pass-plugin=/path/to/super-nvascend-mlir-build/SuperNVAscendPass.so \
  --pass-pipeline="builtin.module(super-nvvm-to-hivm)" \
  -o hivm_reduction.mlir
```

Use `--pass-pipeline` because individual command-line pass options are constructed before the plugin is loaded. Select other straight-line kernel names explicitly:

```bash
--pass-pipeline="builtin.module(super-nvvm-to-hivm{straight-line-kernels=NcclSumU64Kernel,NcclSumF32Kernel})"
```

The default straight-line list covers the five kernels in `examples/nvcc_straight_line.cu`. The NCCL scalar example uses the custom list above. `nvvm_ascend.py` wraps Clang, `llvm-link-14`, `opt-14`, MLIR import, this pass, remote BiShengIR compilation, and an optional host validation program. Its `--thread-block` option selects `thread-block-kernels`, and `--emit-host` adds `abi-output` before generating host bindings.

A thread-block invocation with ABI export is:

```text
builtin.module(super-nvvm-to-hivm{
  thread-block-kernels=ConditionalScaleKernel,LoopSumKernel
  abi-output=build/hivm_control_flow.abi.json
})
```

The two execution-mode options are mutually exclusive for the same kernel name.

Compile the generated IR:

```bash
/path/to/npuir-build/bin/bishengir-compile \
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

`ScaleKernel` has two descriptors followed by `uint64_t scale` and `uint64_t blockId`. `AxpyKernel` has three descriptors followed by a 32-bit `float`, four bytes of natural padding, and `blockId`. Thread-block kernels append `blockId` and `blockSize`. See `examples/hivm_straight_line_main.cpp` and `examples/hivm_control_flow_main.cpp` for the explicit layouts, and `host_codegen.py` for generated equivalents.

## Explicit block-ID fallback

`examples/nvcc_explicit_block_add.cu` uses `blockIdx.x` through the frontend compatibility shim. The C++ pass replaces the `@blockIdx` global read with an explicit `blockId` parameter, removes the placeholder global, and emits a direct `BlockAdd` HIVM function. `examples/hivm_explicit_block_main.cpp` launches one logical block at a time and supplies `blockId` explicitly.

This is a correctness fallback for logical block indexing. All 16 output values have been verified on Ascend 910B3. For persistent native scheduling, use `--native-grid` as described below.

## Persistent native grid and bounded block cooperation

Native-grid lowering reads `hivm.hir.get_block_idx` and `get_block_num` at function entry. A device-side loop visits logical blocks with the physical worker count as its stride, and the existing thread loop executes inside that block loop. The generated host starts 40 AIV workers once on Ascend 910B3. The ABI uses `native_thread_block` with `blockSize` and grid dimensions instead of an explicit `blockId`. Ten consecutive 67-logical-block control-flow runs passed on 910B3. Only one-dimensional native grids are accepted; three-dimensional kernels retain the explicit per-block fallback.

Fixed scalar shared arrays are represented by UB `memref.alloc` operations. A single `SuperCudaSyncThreads` call in a single-basic-block kernel creates two ordered logical-thread phases. Each phase rebuilds its temporary scalar/pointer mappings while retaining the shared allocation. The lowering rejects volatile accesses and values loaded before the barrier that cannot be preserved through recomputation. Three consecutive 67-block shared-reversal runs passed on 910B3. Multiple barriers, divergent control flow, dynamic shared memory, cooperative native device calls, and general CUDA memory ordering are rejected.

## Logical threads, CFG, and generated host bindings

Thread-block lowering appends `blockId` and `blockSize` to the direct kernel parameters. The host launches one logical block at a time. A device-side `scf.for` iterates over `threadIdx.x`; `scf.execute_region` preserves the original scalar CFG, including branches, block arguments, loop backedges, and early returns. Outside the bounded cooperative subset above, the implementation is for independent logical threads without block synchronization or shared-memory cooperation.

The `abi-output` pass option writes JSON after lowering. `host_codegen.py` consumes that manifest:

```bash
python3 host_codegen.py out/control_flow/ir/hivm_control_flow.abi.json \
  --output out/control_flow/host
```

It generates `super_launcher.h` and `super_launcher.cpp` with runtime initialization, kernel registration, typed kernel launch functions, parameter structures, and dynamic memref descriptors. Each memref argument has a typed device pointer and element count. Launch functions accept `grid` and, for thread-block kernels, `block_size`. The `nvvm_ascend.py --emit-host` command performs this generation and compiles the bindings; `--run` additionally requires a host validation program.

NVVM integer types are signless, but the native CLI uses the Clang AST to recover original parameter names and source types for direct pointer/scalar kernels. For example, the real `addKernel` parameter `int N` remains `int` in the generated public launcher while its lowered field uses the matching fixed-width storage type. Aggregate/by-value structures are not supported by this generator.

The generated runtime caches one binary/device pair for the process lifetime and reuses its kernel registration. `SuperClose` leaves that shared registration alive; cleanup is registered with `atexit` after successful initialization. A process that needs a different binary or device must use a separate process in the current implementation. File-open and incompatible-context failures produce explicit diagnostics.

## Multi-file input and source diagnostics

`nvvm_ascend.py` accepts multiple CUDA inputs. It compiles each with Clang `-gline-tables-only` and combines them with `llvm-link`. The default `opt` pipeline applies opaque-pointer normalization, direct-call inlining, selected-kernel internalization, and globaldce before the module is imported remotely. `--native-device-calls` skips inlining, recursively collects direct callees in topological order, and lowers scalar helpers with conditional CFG and nested calls to `func.func`/`func.call`, including direct `noinline` helpers. Use `--name` to set the module and object name, and `--llvm-link` to select the linker. All source hashes, commands, and the device-call lowering method are recorded in the migration report. Recursive call graphs, indirect calls, pointer/aggregate helper signatures, and calls between selected kernels fail explicitly.

Pass diagnostics include the kernel name and unsupported operation. `source_diagnostics.py` uses linked LLVM `!dbg`, `DILocation`, and `DIFile` metadata to recover original source locations when available. If debug metadata is missing, no source location is invented. The real `examples/nvcc_bad_instruction.cu` failure is recovered at line 8, column 34. The default inline-mode residual `noinline` call is recovered at `examples/nvcc_bad_device_call.cu:11:25`; native-call mode compiles and executes that helper successfully.

## Integration checks

Run reduction, explicit-block, straight-line, NCCL scalar, control-flow, generated-host, native-grid, shared-sync, and diagnostic checks:

```bash
python3 /path/to/SuperNVAscend/mlir/tests/run_integration.py \
  --npuir-build /path/to/npuir-build \
  --plugin-build /path/to/super-nvascend-mlir-build
```

A successful run prints `PASS native C++ pass case:` for `struct`, `direct`, `explicit-block`, `straight-line`, `nccl-scalar`, `control-flow`, `generated-host`, `native-grid`, and `shared-sync`, followed by the diagnostic check. The five straight-line and two NCCL scalar kernels each check 16 outputs and two output guards. Control-flow tests use 4 logical blocks × 8 logical threads, a boundary early return, and loop counts 0 and 5. The generated-host case repeats these checks through ABI-derived launch functions. Native-grid uses 67 logical blocks × 8 threads, and shared-sync validates a UB-backed reversal across one phased block barrier plus the unsafe cross-barrier-value diagnostic.

Useful options:

```bash
# Compile all cases without executing on an NPU.
python3 mlir/tests/run_integration.py --npuir-build /path/to/npuir-build \
  --plugin-build /path/to/super-nvascend-mlir-build --compile-only

# Run only selected cases; --device applies to straight-line and NCCL scalar hosts.
python3 mlir/tests/run_integration.py --npuir-build /path/to/npuir-build \
  --plugin-build /path/to/super-nvascend-mlir-build \
  --cases straight-line nccl-scalar control-flow generated-host diagnostics --device 0
```

The fixed reduction and original `BlockAdd` hosts currently select device 0 themselves.

## Current limits

The pass handles the verified reduction CFG, direct `BlockAdd`, selected straight-line kernels, and the tested thread-block scalar CFG. Generic kernels require direct pointer parameters with typed GEP accesses, `i64` memory indices, supported scalar operations, and void returns. Native device helpers require scalar parameters/results and support conditional CFG plus nested direct calls. Structure parameters, pointer casts, pointer-valued CFG arguments, switch/indirect branches, indirect/recursive calls, warp operations, atomics, and complete CUDA memory ordering remain unsupported. Fixed scalar shared arrays and one phased uniform barrier are supported only under the cooperative restrictions above; logical threads otherwise run sequentially without synchronization. `gridDim.x` has a lightweight internal ABI; `--three-d` enables x/y/z for all four CUDA builtins and generates 3D plus 1D-compatible host launchers. Integer, `f32`, and complex-float storage kernels have been validated on hardware; `f64` execution is still unverified. The default frontend uses Clang `-O1` and `opt-14 -opaque-pointers -inline -internalize -globaldce`; native-call mode omits `-inline`. General inline PTX import is not supported by this route. Persistent one-dimensional native-grid scheduling has been validated with 67 logical blocks on 910B3, while direct `get_block_idx` without the logical-block loop is not a supported CUDA `blockIdx` mapping. Three-dimensional native-grid requests are rejected and use the explicit fallback. The NCCL scalar subset is pinned to upstream revision `351f33fd087e0c4d0cfb99f1c61dc13da7996c28` and does not include the complete NCCL library.
