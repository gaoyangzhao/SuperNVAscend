# SuperNVAscend

An experimental CUDA C++/PTX migration pipeline that uses **NVIDIA nvcc as the front end** and **Huawei BiSheng as the compilation back end**. The current vertical slice migrates an NCCL-derived packed 128-bit load/store kernel and runs it on an Ascend 910B3.

## Architecture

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
- GNU Make and a C++17 compiler for CPU checks.

### Ascend machine

- Ascend 910B3 for the verified configuration.
- CANN installed at `/usr/local/Ascend/cann`.
- `bisheng`, `ld.lld`, AscendCL, and a C++17 host compiler.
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

Reference environment: CUDA 12.4.131, CANN 9.0, BiSheng/Clang 15.0.5, and Ascend 910B3 (`dav-c220`).

- CPU and NPU results: `(500800,500576)`.
- Correctness checks passed for `nPacks = 0,1,2,3,4,5,7,8,31,1023`.
- The 1024-pack case completed 100 launch-and-synchronize iterations.
- One reference run averaged `0.0439208 ms` per launch-and-synchronize iteration.

These timings describe the Ascend launch-and-synchronize path only; they are not CUDA-versus-Ascend performance comparisons.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers inline-PTX migration, real nvcc PTX generation, PTX lowering, unsupported-instruction blocking, generated artifacts, and CPU reference execution. The GitHub Actions workflow runs the hardware-independent tests. BiSheng compilation and NPU execution require the remote Ascend environment.

## Secondary source-migration utility

`ascend_migrate.py` is a separate rule-based utility that translates supported inline PTX directly from CUDA-like source without invoking nvcc. It is retained for comparison and focused source rewriting:

```bash
./ascend_migrate.py analyze examples/packed_reduction.cu
./ascend_migrate.py migrate examples/packed_reduction.cu \
  --output out/packed_reduction
```

Use `nvcc_ascend.py` for the nvcc-front-end/BiSheng-back-end pipeline.

## Current boundaries

- The host harness, parameter layout, and expected workload are specific to `PackedReductionKernel`.
- PTX support is limited to the instruction classes listed above.
- Thread/block mapping, shared memory, warp collectives, atomics, and full CUDA memory-ordering semantics require additional lowering implementations.
- The example uses linear 64-bit storage and does not implement ND/NZ tensor-layout conversion.
- Only Ascend 910B3 has been executed on hardware. Other SoC mappings require independent validation.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and validation guidelines.

## License and notices

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). NVIDIA copyright notices are retained in the derived example sources.
