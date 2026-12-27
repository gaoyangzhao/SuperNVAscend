# SuperNVAscend

An experimental CUDA migration toolkit with two verified paths: **NVVM/LLVM IR → AscendNPU IR** and **nvcc/PTX → Ascend C**. Both paths migrate an NCCL-derived packed 128-bit load/store kernel and run it on an Ascend 910B3.

## nvcc → PTX → Ascend C pipeline

```text
CUDA C++ source
    │
    ▼
NVIDIA nvcc 12.4 (-ptx -O3 -arch=compute_70)
    │
    ▼
PTX saved in frontend/*.ptx
    │
    ▼
PTXLowerer: registers, parameters, arithmetic, predicates,
            branches, labels, and global memory operations
    │
    ▼
Ascend C saved in kernel/*.asc
    │
    ▼
Huawei BiSheng (-x cce) + ld.lld
    │
    ▼
AscendCL host application on Ascend 910B3
```

In the verified CANN 9.0 environment, BiSheng rejects PTX as a direct input language. `nvcc_ascend.py` therefore performs an explicit PTX-to-Ascend-C lowering step. The front end is the real NVIDIA `nvcc`; the final device compilation uses the real `bisheng` executable.

## NVVM/LLVM IR → AscendNPU IR pipeline

`npuir_ascend.py` avoids reversing PTX back into NVVM IR. Clang compiles the CUDA device source directly to LLVM IR with an NVPTX target, and the structured lowering consumes the resulting SSA form and inline PTX:

```text
CUDA C++ source
    │
    ▼
Clang 14 CUDA device compilation (-O3, sm_70)
    │
    ▼
NVVM/LLVM IR saved in frontend/*.ll
    │
    ▼
Structured LLVM IR → HIVM lowering
    │
    ▼
HIVM MLIR saved in ir/hivm_reduction.mlir
    │
    ▼
bishengir-compile --enable-hivm-compile --target=Ascend910B3
    │
    ▼
CANN rtDevBinaryRegister + rtKernelLaunch on Ascend 910B3
```

The [AscendNPU IR architecture](https://ascendnpu-ir.readthedocs.io/en/latest/sources/introduction/architecture.html) uses `bishengir-compile` for MLIR compilation and `hivmc` for low-level LLVM IR and binary generation. The generated host harness uses the CANN runtime headers under `pkg_inc` and links `libruntime` and `libascendcl`.

The current lowering is a structured Python converter that produces real HIVM MLIR. It recognizes the verified reduction CFG, parameter loads, loop phis, packed inline PTX, and output dependencies, and rejects unsupported instructions. Static memref capacities preserve the runtime ABI while `nPacks` remains dynamic. Volatile scalar GM accesses use the verified `disableDCache = 0 : i32` cache-bypass form.

The native C++ MLIR pass in `mlir/NVVMToHIVMPass.cpp` supports both by-value parameter structures and direct `ptr, ptr, i64` parameters for the fixed reduction. The generic lowering handles selected single-block kernels with direct pointers, scalar parameters, one-dimensional `i64` indexing, integer arithmetic, `f32`/`f64` arithmetic, casts, and volatile GM accesses. The `thread-block-kernels` mode additionally supports scalar CFG branches, loop backedges and block arguments, `icmp`, `select`, and the `x` components of `blockIdx`, `blockDim`, and `threadIdx`. `blockIdx.x` is an explicit logical `blockId`; each logical block runs a `scf.for` over its logical threads. Dynamic memrefs use `memref_as_ptr`. See [the native pass build and integration guide](mlir/README.md).

Run the native integration checks after building the toolchain and plugin:

```bash
python3 mlir/tests/run_integration.py \
  --npuir-build /path/to/npuir-build \
  --plugin-build /path/to/super-nvascend-mlir-build
```

A successful run covers `struct`, `direct`, `explicit-block`, `straight-line`, `nccl-scalar`, `control-flow`, `generated-host`, and the diagnostic checks. Use `--compile-only` to run the pass, BiShengIR backend, and host compiler without allocating an NPU. `--cases` selects individual checks, and `--device` selects the device for the straight-line, NCCL scalar, and control-flow hosts.

Configure the native toolchain through command-line options or environment variables. The examples below use environment variables on the front-end machine; the paths name directories on the remote Ascend host:

```bash
export NPUIR_BUILD=/path/to/npuir-build
export SUPER_NVASCEND_PLUGIN_BUILD=/path/to/super-nvascend-mlir-build
```

For the complete-library driver, the default CMake executable is `cmake` from `PATH`. Use `--cmake /path/to/cmake` or `CMAKE=/path/to/cmake` for a different installation. `CMAKE_PYTHONPATH` or `--cmake-pythonpath` is available for Python-packaged CMake installations.

`nvvm_ascend.py` is the unified command for the native generic-kernel path. It accepts one or more CUDA source files, runs Clang and `llvm-link` on the front-end machine, generates a remote build, and can run a supplied host validation program:

```bash
./nvvm_ascend.py examples/nvcc_nccl_scalar.cu \
  --output out/native_nccl \
  --kernels NcclSumU64Kernel NcclSumF32Kernel \
  --include third_party/nccl \
  --host examples/hivm_nccl_scalar_main.cpp \
  --remote <ascend-host> \
  --remote-dir <remote-output-directory> \
  --run --device 0
```

The generated object is `build/hivm_nccl_scalar.o`. The command records frontend commands, versions, kernel selection, source/LLVM hashes, and build/run status in `migration_report.json`. A host program is required for execution and currently supplies the kernel-specific parameter descriptors. Omit `--run` for a remote build without NPU execution. The local Clang and remote BiShengIR locations can be overridden with `--clang`, `--opt`, `--npuir-build`, and `--plugin-build`.

For logical thread/block execution and generated host bindings:

```bash
./nvvm_ascend.py examples/nvcc_control_flow.cu \
  --output out/control_flow \
  --kernels ConditionalScaleKernel LoopSumKernel \
  --thread-block --emit-host \
  --host examples/hivm_generated_control_flow_main.cpp \
  --remote <ascend-host> \
  --remote-dir <remote-output-directory> \
  --run --device 0
```

`--emit-host` exports `ir/hivm_control_flow.abi.json` from the lowered signatures and generates `host/super_launcher.h` plus `host/super_launcher.cpp`. The generated API includes `SuperOpen`, `SuperStream`, `SuperClose`, and a typed `SuperLaunch<Kernel>` function for each kernel. Memref arguments become typed device pointers with element counts; the wrappers construct descriptors and launch the requested logical grid. The bindings are compiled even when no validation host is supplied. A validation host is still required for semantic correctness checks and `--run`. The generated launchers cover the selected generic kernels; the fixed reduction host remains handwritten.

For multiple CUDA translation units, pass all sources in one invocation. `--name` selects the module/object name used by the host program:

```bash
./nvvm_ascend.py \
  examples/nvcc_multifile_left.cu examples/nvcc_multifile_right.cu \
  --name hivm_multifile --output out/multifile \
  --kernels LeftKernel RightKernel --thread-block --emit-host \
  --host examples/hivm_multifile_main.cpp \
  --remote <ascend-host> --remote-dir <remote-output-directory> \
  --run --device 0
```

Each source is compiled with `-gline-tables-only`, then combined with `llvm-link` before opaque-pointer normalization and one MLIR import. The report records every source hash, frontend command, the link command, and final object hash. On failure, remote diagnostics are retained; when debug metadata is available, `source_locations` maps unsupported instructions back to the original CUDA file and line. For example, the deliberately unsupported division in `examples/nvcc_bad_instruction.cu` is reported at `examples/nvcc_bad_instruction.cu:8:34` with its kernel and `llvm.udiv` operation.

## Complete small-library migration

The repository includes the complete public API and CPU/CUDA sources of [`deependujha/cuda-cmake`](https://github.com/deependujha/cuda-cmake), pinned to `3f0420ebefb638a4464c3cc8490e02e78aaba60e` under `third_party/cuda-cmake` with its MIT license. The target library exposes `vectorAddCUDA` and `vectorAddCPU`. This is a deliberately small full-library target, not a partial NCCL migration.

Run the complete migration, original consumer tests, installation, and an independent installed-library consumer with:

```bash
python migrate_library.py \
  --library third_party/cuda-cmake \
  --spec third_party/cuda-cmake/migration/vector_add.json \
  --output out/cuda_cmake \
  --remote <ascend-host> \
  --remote-dir <remote-library-directory>
```

`source_abi.py` uses the Clang AST to recover original parameter names, signedness, and C++ types, including `int N`, while the native pass exports the actual lowered signature. `library_codegen.py` consumes the explicit semantic mapping in the JSON spec to generate buffer ownership, checked copies, launch, synchronization, and exception handling. The mapping describes input/output roles, element counts, and launch geometry; it is not an inference engine for arbitrary host APIs.

The library driver accepts `kernel_sources` and `device_kernels` for multi-file modules, while retaining `kernel_source` and `kernel_name` compatibility for single-source targets. An optional `host_validation` program compiles and executes every selected device kernel before library packaging. The vector-add specification links the original `addKernel` with `migration/link_kernel.cu` and runs both through generated bindings. `migration/bad_vector_add.json` is the negative library-level diagnostic case: it must fail during device compilation and preserve the unsupported operation's original CUDA source location.

The original `src/main.cc` is compiled unchanged. The CMake integration preserves the original `my_cuda_library`, `my_cpu_library`, and `cc_code` target names. The install tree contains `libmy_cuda_library.a`, `libmy_cpu_library.a`, `kernel.o`, and the public headers. The generated runtime caches the device binary and registration for the process lifetime, avoiding duplicate kernel registration, and registers cleanup through `atexit`.

`out/cuda_cmake/library_report.json` records source types, upstream revision, public symbols, device kernels, source files, structured source locations, artifacts, and test status. `verified` requires the multi-file device-module host check, original consumer, API/error tests, CPU comparison, installation, and the independent linked consumer to pass on 910B3. Both successful and failed library migrations retain native `source_files` and `source_locations`; remote compiler diagnostics are retained in the migration report on failure.

With the positive multi-file library report and the negative source-diagnostic report, **Milestone B is closed** for the explicitly mapped small-library target and supported kernel subset.

Run the Python lowering path:

```bash
./npuir_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/npuir_reduction \
  --remote <ascend-host> \
  --remote-dir <remote-project-directory>
```

Replace the host and directory for your environment. The generated project contains `frontend/*.ll`, `ir/hivm_reduction.mlir`, the runtime host, a `bishengir-compile` Makefile, and a migration report. Successful remote execution marks the report `verified`.

## Repository status

The packed example is derived from [NVIDIA NCCL `src/device/op128.h`](https://github.com/NVIDIA/nccl/blob/master/src/device/op128.h). The repository also contains an explicitly bounded NCCL scalar subset in `third_party/nccl/nccl_scalar_reduce.h`, pinned to upstream revision `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`. It preserves the `BytePack` → `FuncSum` → `Apply_Reduce` → `applyReduce` call chain for 32/64-bit scalar types. `examples/nvcc_nccl_scalar.cu` validates `uint64_t` and `float` instantiations. This subset does not constitute a complete NCCL migration.

Supported PTX constructs in this vertical slice:

- Scalar and two-component 64-bit global loads and stores used by the example.
- Kernel parameter loads for `input`, `output`, and `nPacks`.
- `mov`, `add`, `sub`, `and`, `shl`, and `neg` on the required 64-bit types.
- 64-bit `setp` comparisons, predicated branches, labels, and `ret`.
- The loop unrolling and remainder loops emitted by nvcc at `-O3`.

Two-component vector accesses are lowered to two scalar 64-bit accesses. Unsupported constructs, including `bar.sync`, thread indices, warp operations, shared-memory instructions, and atomics, produce a PTX-line diagnostic and block kernel generation.

## Requirements

### Front-end machine

- Linux x86_64.
- Python 3.9 or later.
- Conda for the project-local nvcc installation.
- Clang with NVPTX support for the NPU IR path (`clang` on Ubuntu 22.04 is verified), plus `opt-14` and `llvm-link-14` for the native C++ pass input.
- GNU Make and a C++17 compiler for CPU checks.

### Ascend machine

- Ascend 910B3 for the verified configuration.
- CANN installed at `/usr/local/Ascend/cann`.
- `bisheng`, `ld.lld`, AscendCL, and a C++17 host compiler.
- `bishengir-compile` for the NPU IR path, plus CANN `pkg_inc` headers and `libruntime` for the runtime host. The native C++ pass toolchain and plugin build are described in [mlir/README.md](mlir/README.md).
- SSH access from the front-end machine.

The nvcc front-end stage does not require an NVIDIA GPU.

## Setup

Clone the repository and install the CUDA front end inside the project:

```bash
git clone https://github.com/gaoyangzhao/SuperNVAscend.git
cd SuperNVAscend

conda create --prefix "$PWD/.nvcc" \
  --override-channels -c nvidia \
  cuda-nvcc=12.4.131 cuda-cudart-dev=12.4.127 -y
```

The `.nvcc` directory is excluded from Git. An existing nvcc can be selected with `--nvcc /path/to/nvcc`.

For the NPU IR path on Ubuntu 22.04, install the verified Clang front end with `sudo apt-get install clang llvm-14`, or select another NVPTX-capable binary with `--clang`.

## Run the nvcc → PTX → BiSheng pipeline

Generate PTX and the Ascend project locally:

```bash
./nvcc_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/nvcc_packed_reduction
```

Generate, deploy, compile with BiSheng, and run on the Ascend machine:

```bash
./nvcc_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/nvcc_packed_reduction \
  --remote <ascend-host> \
  --remote-dir <remote-project-directory>
```

Replace the SSH host and remote directory with values for your environment. A successful remote build and execution changes `migration_report.json` to `"status": "verified"`.

Generated project layout:

```text
out/nvcc_packed_reduction/
├── frontend/
│   └── nvcc_packed_reduction.ptx   # NVIDIA NVVM output
├── kernel/
│   ├── nvcc_packed_reduction.asc   # Lowered Ascend C
│   └── ascend_migration_runtime.h
├── host/main.cpp                   # AscendCL validation and benchmark
├── tests/cpu_reference.cpp
├── Makefile                        # Uses bisheng by default
└── migration_report.json           # Commands, hashes, findings, status
```

Run from the generated `build/` directory on an Ascend machine:

```bash
cd out/nvcc_packed_reduction
. /usr/local/Ascend/cann/set_env.sh
make
cd build
./cpu_reference
./nvcc_packed_reduction_host
```

## Verified result

The NPU IR path was verified with Clang 14, `bishengir-compile 0.1.0`, and Ascend 910B3:

- The minimal HIVM add example matched all 16 outputs.
- Automatically generated HIVM matched `(500800,500576)` at 1024 packs.
- All `nPacks = 0,1,2,3,4,5,7,8,31,1023,1024` checks passed.
- GM load/store cache-bypass lowering passed the same checks.
- The native C++ MLIR pass passed `struct`, `direct`, and explicit-logical-block-ID integration cases, including dynamic-memref ABI execution.
- `CopyKernel`, `VolatileCopyKernel`, `ScaleKernel`, `AffineKernel`, and `AxpyKernel` each matched 16 outputs and two output guards on Ascend 910B3.
- The NCCL-derived scalar `NcclSumU64Kernel` and `NcclSumF32Kernel` passed the same style of NPU validation. The unified `nvvm_ascend.py` command also completed remote compilation and execution with `status: verified`.
- `ConditionalScaleKernel` passed 4 logical blocks × 8 logical threads, including an out-of-range early return. `LoopSumKernel` passed loop counts 0 and 5, exercising scalar CFG block arguments and a backedge.
- ABI JSON export and generated host bindings were validated on both control-flow kernels through the complete `--thread-block --emit-host --run` command. Bindings-only generation and compilation also passed with `status: built`.
- Two CUDA translation units were compiled separately, combined with `llvm-link`, compiled into one Ascend module, and executed through generated bindings on 910B3. Both kernels matched the composed numerical result and preserved output guards. The unsupported-division diagnostic recovered its original source line from LLVM debug metadata.
- The complete `cuda-cmake` vector library linked the original `addKernel` and `LibraryLinkKernel` into one two-source Ascend module and passed both generated-binding executions on 910B3. It then passed its unchanged original consumer, API/boundary/error tests, CPU backend comparison, installation, and an independent installed-static-library consumer. `library_report.json` is `verified`, `multi_file_device_module` is `passed`, and both original public function symbols are exported. The negative library migration rejects `LibraryBadDivideKernel` and records `llvm.udiv` at `migration/bad_link_kernel.cu:7:34` in structured `source_locations`.

PTX/Ascend C reference environment: CUDA 12.4.131, CANN 9.0, BiSheng/Clang 15.0.5, and Ascend 910B3 (`dav-c220`).

- CPU and NPU results: `(500800,500576)`.
- Correctness checks passed for `nPacks = 0,1,2,3,4,5,7,8,31,1023`.
- The 1024-pack case completed 100 launch-and-synchronize iterations.
- One reference run averaged `0.0439208 ms` per launch-and-synchronize iteration.

These timings describe the Ascend launch-and-synchronize path only; they are not CUDA-versus-Ascend performance comparisons.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers inline-PTX migration, real nvcc PTX generation, PTX lowering, Clang NVVM/LLVM IR generation, structured HIVM lowering, unsupported-instruction blocking, generated artifacts, native CLI frontend generation, ABI-driven host binding generation, source-level API extraction, library backend generation, multi-file library specifications, native diagnostic propagation, multi-file LLVM linking, source-location recovery, and CPU reference execution. GitHub Actions installs Clang and nvcc for the hardware-independent tests. The native C++ pass additionally has an integration runner for reduction, straight-line kernels, the NCCL scalar subset, dynamic memref execution, and diagnostics. BiSheng/BiShengIR compilation and NPU execution require the remote Ascend environment.

## Secondary source-migration utility

`ascend_migrate.py` is a separate rule-based utility that translates supported inline PTX directly from CUDA-like source without invoking nvcc. It is retained for comparison and focused source rewriting:

```bash
./ascend_migrate.py analyze examples/packed_reduction.cu
./ascend_migrate.py migrate examples/packed_reduction.cu \
  --output out/packed_reduction
```

Use `nvcc_ascend.py` for the nvcc-front-end/BiSheng-back-end pipeline, `npuir_ascend.py` for the fixed Python NVVM reduction lowering, or `nvvm_ascend.py` for the native C++ generic-kernel pipeline.

## Current boundaries

- The reduction host harness and parameter layout remain specific to `PackedReductionKernel`. Selected generic kernels can export ABI JSON and typed host bindings. The native path uses the Clang AST to preserve source parameter names and signedness for direct pointer/scalar kernels. Aggregate/by-value structures and arbitrary host API inference remain unsupported; the complete small-library path uses an explicit semantic mapping.
- PTX support is limited to the instruction classes listed above.
- The Python NPU IR lowering accepts only the verified reduction CFG. The native straight-line mode requires one basic block. Thread-block mode supports scalar `br`/`cond_br` CFG, block arguments, integer comparisons, and select. Multi-file linking is implemented, but general device-function linking and calls remain unsupported. Switch/indirect branches, structure parameters in the generic path, pointer-valued block arguments, and general pointer manipulation are rejected.
- Integer and `f32` kernels have been executed on hardware. `f64` arithmetic lowering exists but has not been validated on hardware.
- The explicit logical `blockId` fallback is implemented and verified. Native multi-block `get_block_idx` mapping remains under investigation. Logical threads execute sequentially within each block; cross-thread synchronization and the associated CUDA memory semantics are not implemented.
- Only the `x` components of `blockIdx`, `blockDim`, and `threadIdx` are mapped. `gridDim`, `y`/`z` dimensions, warp collectives, shared memory, atomics, general inline PTX import, and full CUDA memory ordering require additional implementations.
- The examples use linear 64-bit or 32-bit storage and do not implement ND/NZ tensor-layout conversion. The vendored NCCL scalar subset is not the complete NCCL device library.
- Only Ascend 910B3 has been executed on hardware. Other SoC mappings require independent validation.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and validation guidelines.

## License and notices

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). NVIDIA and Huawei copyright notices are retained in the derived example sources.
