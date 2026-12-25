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

A separate native C++ MLIR pass is now implemented in `mlir/NVVMToHIVMPass.cpp`. It supports both by-value parameter structures and direct `ptr, ptr, i64` parameters, emits dynamic `memref<?xi64>` with `memref_as_ptr`, and has passed the same NPU checks in both forms. See [the native pass build and integration guide](mlir/README.md).

Run the native integration checks after building the toolchain and plugin:

```bash
python3 mlir/tests/run_integration.py \
  --npuir-build /data/zgy/npuir-build \
  --plugin-build /data/zgy/super-nvascend-mlir-build
```

A successful run prints `PASS native C++ pass case: struct` and `PASS native C++ pass case: direct`.

Run the Python lowering path:

```bash
./npuir_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/npuir_reduction \
  --remote 10.0.2.202 \
  --remote-dir /home/zgy/failslow_experiment.VRQ2VB/npuir_reduction
```

Replace the host and directory for your environment. The generated project contains `frontend/*.ll`, `ir/hivm_reduction.mlir`, the runtime host, a `bishengir-compile` Makefile, and a migration report. Successful remote execution marks the report `verified`.

## Repository status

The verified example is derived from the packed load/store operations in [NVIDIA NCCL `src/device/op128.h`](https://github.com/NVIDIA/nccl/blob/master/src/device/op128.h). The implementation currently covers one `PackedReductionKernel` and its fixed host-side parameter structure and test workload.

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
- Clang with NVPTX support for the NPU IR path (`clang` on Ubuntu 22.04 is verified).
- GNU Make and a C++17 compiler for CPU checks.

### Ascend machine

- Ascend 910B3 for the verified configuration.
- CANN installed at `/usr/local/Ascend/cann`.
- `bisheng`, `ld.lld`, AscendCL, and a C++17 host compiler.
- `bishengir-compile` for the NPU IR path, plus CANN `pkg_inc` headers and `libruntime` for the runtime host.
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

For the NPU IR path on Ubuntu 22.04, install the verified Clang front end with `sudo apt-get install clang`, or select another NVPTX-capable binary with `--clang`.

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
  --remote 10.0.2.200 \
  --remote-dir /home/zgy/failslow_experiment.VRQ2VB/nccl_port_nvcc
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
- The native C++ MLIR pass passed both `struct` and `direct` integration cases, including dynamic-memref ABI execution.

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

The suite covers inline-PTX migration, real nvcc PTX generation, PTX lowering, Clang NVVM/LLVM IR generation, structured HIVM lowering, unsupported-instruction blocking, generated artifacts, and CPU reference execution. GitHub Actions installs Clang and nvcc for the hardware-independent tests. The native C++ pass additionally has an integration runner for both parameter forms and dynamic memref execution. BiSheng/BiShengIR compilation and NPU execution require the remote Ascend environment.

## Secondary source-migration utility

`ascend_migrate.py` is a separate rule-based utility that translates supported inline PTX directly from CUDA-like source without invoking nvcc. It is retained for comparison and focused source rewriting:

```bash
./ascend_migrate.py analyze examples/packed_reduction.cu
./ascend_migrate.py migrate examples/packed_reduction.cu \
  --output out/packed_reduction
```

Use `nvcc_ascend.py` for the nvcc-front-end/BiSheng-back-end pipeline, or `npuir_ascend.py` for the NVVM/LLVM-to-AscendNPU-IR pipeline.

## Current boundaries

- The host harness, parameter layout, and expected workload are specific to `PackedReductionKernel`.
- PTX support is limited to the instruction classes listed above.
- The NPU IR lowering accepts only the verified reduction CFG. Arbitrary signatures and general control flow remain unsupported. The native C++ pass also accepts both structure and direct parameters with dynamic memref descriptors.
- Multi-block `blockIdx` mapping remains under investigation. Current reduction integration tests use one block.
- Thread/block mapping, shared memory, warp collectives, atomics, and full CUDA memory-ordering semantics require additional lowering implementations.
- The example uses linear 64-bit storage and does not implement ND/NZ tensor-layout conversion.
- Only Ascend 910B3 has been executed on hardware. Other SoC mappings require independent validation.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and validation guidelines.

## License and notices

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). NVIDIA and Huawei copyright notices are retained in the derived example sources.
