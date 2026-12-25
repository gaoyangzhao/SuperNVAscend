# Contributing

## Development setup

Follow the nvcc installation steps in [README.md](README.md). The Python sources and tests use only the standard library.

Run all hardware-independent checks before submitting a change:

```bash
python -m py_compile ascend_migrate.py nvcc_ascend.py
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

## Ascend validation

For changes affecting generated kernels or the host harness, also run the remote pipeline on an Ascend 910B3:

```bash
./nvcc_ascend.py \
  examples/nvcc_packed_reduction.cu \
  --output out/nvcc_packed_reduction \
  --remote <ascend-host> \
  --remote-dir <remote-project-directory>
```

Include the command, CANN version, SoC, correctness result, and any new diagnostics in the pull request. CPU-only checks do not cover BiSheng compilation, address-space correctness, binary loading, or NPU execution.

## Example sources

The packed load/store examples are derived from NVIDIA NCCL. Retain the existing NVIDIA SPDX notices and document substantive changes. Update [NOTICE](NOTICE) when adding third-party source or data.
