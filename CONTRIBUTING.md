# Contributing

## Development setup

Follow the nvcc and Clang installation steps in [README.md](README.md). The Python sources and tests use only the standard library.

Run all hardware-independent checks before submitting a change:

```bash
python -m py_compile ascend_migrate.py nvcc_ascend.py npuir_ascend.py nvvm_ascend.py host_codegen.py library_codegen.py source_abi.py source_diagnostics.py migrate_library.py migrate_multi_library.py
python -m unittest discover -s tests -v
```

Do not commit `.nvcc`, `out`, `build`, `__pycache__`, or generated binaries.

## Adding a PTX instruction

1. Add parsing and lowering in `PTXLowerer.lower_instruction`.
2. Reject malformed operands and unsupported address spaces explicitly.
3. Add focused tests in `tests/test_nvcc_ascend.py`.
4. Test against PTX emitted by the real nvcc command, including optimized control flow where relevant.
5. Update the supported-construct list and boundaries in `README.md`.

A change that leaves unhandled PTX in generated Ascend C is incomplete. Unsupported input should produce a finding and a non-zero exit status.

## Extending the NPU IR lowering

1. Parse and validate the relevant LLVM SSA structure in `LLVMToHIVM`.
2. Generate valid HIVM MLIR and add focused tests in `tests/test_npuir_ascend.py`.
3. Reject unsupported control flow, parameters, address spaces, and inline PTX explicitly.
4. Verify memory-ordering and cache behavior instead of relying on numerical tests alone.
5. Compile the generated MLIR with `bishengir-compile` and validate it on the target NPU.

## Native C++ pass development

Follow [mlir/README.md](mlir/README.md) for the matching BiShengIR build, RTTI configuration, plugin loading, and dynamic-memref ABI. Run all native integration and diagnostic cases after changing the pass:

```bash
python3 mlir/tests/run_integration.py \
  --npuir-build <bishengir-build-directory> \
  --plugin-build <plugin-build-directory>
```

The expected results are `PASS native C++ pass case:` for `struct`, `direct`, `explicit-block`, `straight-line`, `nccl-scalar`, `control-flow`, `generated-host`, `native-grid`, and `shared-sync`, followed by the diagnostic check. Use `--compile-only` when no device is available; report that separately from NPU execution. ABI changes must exercise the real `abi-output` manifest and compile and execute the generated host bindings, not only compare generated text. Multi-file changes must run a real two-source build on the target NPU. Diagnostic changes must run `examples/nvcc_bad_instruction.cu` and check that the failure report recovers its original source location from LLVM debug metadata. Native-grid changes must execute the 67-logical-block case; shared-memory/barrier changes must execute the shared reversal and retain the unsafe cross-barrier-value diagnostic.

## Ascend validation

For changes affecting generated kernels or the host harness, also run the remote pipeline on an Ascend 910B3:

```bash
./nvcc_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/nvcc_packed_reduction \
  --remote <ascend-host> \
  --remote-dir <remote-project-directory>
```

For NPU IR changes, also run:

```bash
./npuir_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/npuir_reduction \
  --remote <ascend-host> \
  --remote-dir <remote-npuir-directory>
```

For the complete small-library target, run the full migration and installation check:

```bash
python migrate_library.py \
  --library third_party/cuda-cmake \
  --spec third_party/cuda-cmake/migration/vector_add.json \
  --output out/cuda_cmake \
  --remote <ascend-host> \
  --remote-dir <remote-library-directory>
```

The report is `verified` only after the multi-file device-module host check, unchanged original consumer, public API/error tests, CPU backend, installation, and an independent installed-library consumer pass. The semantic mapping must exactly cover every public API parameter. Library-level diagnostic changes must also run `migration/bad_vector_add.json` and verify that `library_report.json` contains `source_locations` with the original kernel, operation, file, line, and column. Keep the upstream revision and MIT license in the vendored source and [NOTICE](NOTICE).

For the bounded multi-source, multi-public-API CUSP target, run:

```bash
python migrate_multi_library.py \
  --library third_party/cusp \
  --spec third_party/cusp/migration/arithmetic.json \
  --output out/cusp_arithmetic \
  --remote <ascend-host> \
  --remote-dir <remote-library-directory>
```

Its report is `verified` only after the device module, generated free-function QA, four byte-identical original QA executables across float/int16/complex, installation, public and compatibility symbol checks, and the independent free-function/template-class consumer pass. Run the complete target again with `--native-device-calls` when changing device-function lowering. Device-call changes must run `examples/nvcc_device_math.cu` plus `examples/nvcc_device_kernels.cu`, the default-mode `examples/nvcc_bad_device_call.cu` residual-call diagnostic, native-call execution of the same `noinline` helper, and the nested conditional helper case in `examples/nvcc_nested_math.cu` plus `examples/nvcc_nested_kernels.cu`. Recursive call graphs must remain rejected. Three-dimensional ABI changes must run `examples/nvcc_three_d.cu` through both the generated 3D launcher and its 1D compatibility wrapper. Preserve the CUSP revision, selected upstream source/QA/header files, and Apache/LGPL notices under `third_party/cusp`.

Include the command, CANN version, SoC, correctness result, and any new diagnostics in the pull request. CPU-only checks do not cover BiSheng compilation, address-space correctness, binary loading, or NPU execution.

## Example sources

The packed load/store examples and scalar reduce subset are derived from NVIDIA NCCL, and the HIVM runtime hosts are derived from AscendNPU-IR integration examples. Retain the existing NVIDIA and Huawei notices, upstream revision identifiers, and substantive-change notices. Update [NOTICE](NOTICE) when adding third-party source or data. The NCCL subset is not evidence of complete NCCL support.
