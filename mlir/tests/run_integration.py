#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANN = Path("/usr/local/Ascend/cann")
sys.path.insert(0, str(ROOT))

from host_codegen import generate_bindings


def run(command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="Run native C++ pass and NPU integration checks")
    parser.add_argument("--npuir-build", type=Path, required=True)
    parser.add_argument("--plugin-build", type=Path, required=True)
    parser.add_argument("--cases", nargs="+",
                        choices=["reduction", "explicit-block", "straight-line", "nccl-scalar", "control-flow", "generated-host", "native-grid", "shared-sync", "diagnostics"],
                        default=["reduction", "explicit-block", "straight-line", "nccl-scalar", "control-flow", "generated-host", "native-grid", "shared-sync", "diagnostics"])
    parser.add_argument("--compile-only", action="store_true",
                        help="Exercise the pass and BiShengIR backend without NPU execution")
    parser.add_argument("--device", type=int, default=0,
                        help="Device for straight-line, NCCL scalar, and control-flow hosts")
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be non-negative")
    opt = args.npuir_build / "bin" / "bishengir-opt"
    compiler = args.npuir_build / "bin" / "bishengir-compile"
    plugin = args.plugin_build / "SuperNVAscendPass.so"
    environment = os.environ.copy()
    environment["PATH"] = ":".join([
        str(args.npuir_build / "bin"), str(CANN / "bin"), environment["PATH"],
    ])
    runtime_libraries = [
        str(CANN / "lib64"),
        "/usr/local/Ascend/driver/lib64",
        "/usr/local/Ascend/driver/lib64/common",
        "/usr/local/Ascend/driver/lib64/driver",
    ]
    environment["LD_LIBRARY_PATH"] = ":".join(runtime_libraries + [environment.get("LD_LIBRARY_PATH", "")])

    def build_host(source, destination, bindings=None):
        command = [
            "g++", "-std=c++17", "-O2", str(ROOT / "examples" / source),
        ]
        if bindings is not None:
            command.append(str(bindings / "super_launcher.cpp"))
            command.append("-I" + str(bindings))
        command.extend([
            "-I" + str(CANN / "include"),
            "-I" + str(CANN / "include" / "experiment" / "msprof"),
            "-I" + str(CANN / "pkg_inc"),
            "-L" + str(CANN / "lib64"), "-lruntime", "-lascendcl", "-o", str(destination),
        ])
        run(command, env=environment)

    def compile_kernel(fixture, output_stem, case, kernel_names=None,
                       thread_block_kernels=None, emit_abi=False, native_grid=False):
        case.mkdir()
        lowered = case / (output_stem + ".mlir")
        options = []
        if kernel_names is not None:
            options.append("straight-line-kernels=" + kernel_names)
        if thread_block_kernels is not None:
            options.append("thread-block-kernels=" + thread_block_kernels)
        if native_grid:
            options.append("native-grid")
        if emit_abi:
            options.append("abi-output=" + str(case / (output_stem + ".abi.json")))
        pipeline = "builtin.module(super-nvvm-to-hivm)"
        if options:
            pipeline = "builtin.module(super-nvvm-to-hivm{" + " ".join(options) + "})"
        run([
            str(opt), str(ROOT / "mlir" / "tests" / fixture),
            "--load-pass-plugin=" + str(plugin),
            "--pass-pipeline=" + pipeline,
            "-o", str(lowered),
        ], env=environment)
        run([
            str(compiler), str(lowered), "-o", str(case / (output_stem + ".o")),
            "--enable-hivm-compile", "--target=Ascend910B3",
        ], env=environment)

    def verify(host, case, name, device=None):
        if args.compile_only:
            print("PASS native C++ pass and BiShengIR compile:", name)
            return
        command = [str(host)]
        if device is not None:
            command.append(str(device))
        result = subprocess.run(command, cwd=case, env=environment,
                                text=True, capture_output=True)
        print(result.stdout, end="")
        if result.returncode:
            print(result.stderr, end="")
            raise SystemExit(result.returncode)
        print("PASS native C++ pass case:", name)

    def check_diagnostics(directory):
        source = directory / "unsupported_straight_line.mlir"
        source.write_text("""module {
  llvm.func @ScaleKernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64) {
    %0 = llvm.sdiv %arg2, %arg2 : i64
    %1 = llvm.getelementptr %arg0[%arg2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %2 = llvm.load %1 : !llvm.ptr -> i64
    %3 = llvm.getelementptr %arg1[%arg2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %2, %3 : i64, !llvm.ptr
    llvm.return
  }
}
""")
        result = subprocess.run([
            str(opt), str(source), "--load-pass-plugin=" + str(plugin),
            '--pass-pipeline=builtin.module(super-nvvm-to-hivm)',
        ], env=environment, text=True, capture_output=True)
        if result.returncode == 0 or "unsupported LLVM kernel instruction" not in result.stderr:
            print(result.stdout, end="")
            print(result.stderr, end="")
            raise SystemExit("unsupported instruction did not produce the expected diagnostic")
        declaration = directory / "external_kernel.mlir"
        declaration.write_text(
            "module { llvm.func @ScaleKernel(!llvm.ptr, !llvm.ptr, i64) }\n")
        result = subprocess.run([
            str(opt), str(declaration), "--load-pass-plugin=" + str(plugin),
            '--pass-pipeline=builtin.module(super-nvvm-to-hivm)',
        ], env=environment, text=True, capture_output=True)
        if result.returncode == 0 or "requires a non-empty body" not in result.stderr:
            print(result.stdout, end="")
            print(result.stderr, end="")
            raise SystemExit("external declaration did not produce the expected diagnostic")
        residual = directory / "residual_device_call.mlir"
        residual.write_text("""module {
  llvm.func @DeviceNoInline(i64) -> i64
  llvm.func @BadDeviceCallKernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64) {
    %0 = llvm.getelementptr %arg0[%arg2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %1 = llvm.load %0 : !llvm.ptr -> i64
    %2 = llvm.call @DeviceNoInline(%1) : (i64) -> i64
    %3 = llvm.getelementptr %arg1[%arg2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %2, %3 : i64, !llvm.ptr
    llvm.return
  }
}
""")
        result = subprocess.run([
            str(opt), str(residual), "--load-pass-plugin=" + str(plugin),
            '--pass-pipeline=builtin.module(super-nvvm-to-hivm{straight-line-kernels=BadDeviceCallKernel})',
        ], env=environment, text=True, capture_output=True)
        if result.returncode == 0 or "device call was not inlined" not in result.stderr:
            print(result.stdout, end="")
            print(result.stderr, end="")
            raise SystemExit("residual device call did not produce the expected diagnostic")
        print("PASS native C++ pass diagnostics: unsupported instruction, external declaration, and residual call")

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        if "reduction" in args.cases:
            host = directory / "hivm_reduction_host"
            build_host("hivm_dynamic_reduction_main.cpp", host)
            for name, fixture in [
                ("struct", "nvcc_mlir_reduction_O1.mlir"),
                ("direct", "nvcc_mlir_direct_reduction.mlir"),
            ]:
                case = directory / name
                compile_kernel(fixture, "hivm_reduction", case)
                verify(host, case, name)

        if "explicit-block" in args.cases:
            host = directory / "hivm_explicit_block_host"
            build_host("hivm_explicit_block_main.cpp", host)
            case = directory / "explicit-block"
            compile_kernel("nvcc_explicit_block_add.mlir", "hivm_explicit_block", case)
            verify(host, case, "explicit-block")

        if "straight-line" in args.cases:
            host = directory / "hivm_straight_line_host"
            build_host("hivm_straight_line_main.cpp", host)
            case = directory / "straight-line"
            compile_kernel("nvcc_straight_line.mlir", "hivm_straight_line", case)
            verify(host, case, "straight-line", args.device)

        if "nccl-scalar" in args.cases:
            host = directory / "hivm_nccl_scalar_host"
            build_host("hivm_nccl_scalar_main.cpp", host)
            case = directory / "nccl-scalar"
            compile_kernel("nvcc_nccl_scalar.mlir", "hivm_nccl_scalar", case,
                           "NcclSumU64Kernel,NcclSumF32Kernel")
            verify(host, case, "nccl-scalar", args.device)

        if "control-flow" in args.cases:
            host = directory / "hivm_control_flow_host"
            build_host("hivm_control_flow_main.cpp", host)
            case = directory / "control-flow"
            compile_kernel("nvcc_control_flow.mlir", "hivm_control_flow", case,
                           thread_block_kernels="ConditionalScaleKernel,LoopSumKernel")
            verify(host, case, "control-flow", args.device)

        if "generated-host" in args.cases:
            case = directory / "generated-host"
            compile_kernel("nvcc_control_flow.mlir", "hivm_control_flow", case,
                           thread_block_kernels="ConditionalScaleKernel,LoopSumKernel",
                           emit_abi=True)
            bindings = case / "bindings"
            generate_bindings(json.loads((case / "hivm_control_flow.abi.json").read_text()),
                              bindings)
            host = directory / "hivm_generated_control_flow_host"
            build_host("hivm_generated_control_flow_main.cpp", host, bindings)
            verify(host, case, "generated-host", args.device)

        if "native-grid" in args.cases:
            case = directory / "native-grid"
            compile_kernel("nvcc_control_flow.mlir", "hivm_control_flow", case,
                           thread_block_kernels="ConditionalScaleKernel,LoopSumKernel",
                           emit_abi=True, native_grid=True)
            result = subprocess.run([
                str(opt), str(ROOT / "mlir" / "tests" / "nvcc_control_flow.mlir"),
                "--load-pass-plugin=" + str(plugin),
                '--pass-pipeline=builtin.module(super-nvvm-to-hivm{thread-block-kernels=ConditionalScaleKernel native-grid three-d-kernels=ConditionalScaleKernel})',
            ], env=environment, text=True, capture_output=True)
            if result.returncode == 0 or "only one-dimensional grids" not in result.stderr:
                print(result.stdout, end="")
                print(result.stderr, end="")
                raise SystemExit("three-dimensional native-grid did not produce the expected diagnostic")
            bindings = case / "bindings"
            manifest = json.loads((case / "hivm_control_flow.abi.json").read_text())
            if any(kernel["execution"] != "native_thread_block" for kernel in manifest["kernels"]):
                raise SystemExit("native-grid ABI did not preserve its execution mode")
            generate_bindings(manifest, bindings)
            host = directory / "hivm_native_grid_host"
            build_host("hivm_native_grid_main.cpp", host, bindings)
            verify(host, case, "native-grid", args.device)

        if "shared-sync" in args.cases:
            case = directory / "shared-sync"
            compile_kernel("nvcc_shared_sync.mlir", "hivm_shared_sync", case,
                           thread_block_kernels="SharedReverseKernel",
                           emit_abi=True, native_grid=True)
            result = subprocess.run([
                str(opt), str(ROOT / "mlir" / "tests" / "nvcc_shared_sync_unsafe.mlir"),
                "--load-pass-plugin=" + str(plugin),
                '--pass-pipeline=builtin.module(super-nvvm-to-hivm{thread-block-kernels=UnsafeBarrierKernel native-grid})',
            ], env=environment, text=True, capture_output=True)
            if result.returncode == 0 or "pre-barrier memory value" not in result.stderr:
                print(result.stdout, end="")
                print(result.stderr, end="")
                raise SystemExit("unsafe cross-barrier value did not produce the expected diagnostic")
            bindings = case / "bindings"
            generate_bindings(json.loads((case / "hivm_shared_sync.abi.json").read_text()),
                              bindings)
            host = directory / "hivm_shared_sync_host"
            build_host("hivm_shared_sync_main.cpp", host, bindings)
            verify(host, case, "shared-sync", args.device)

        if "diagnostics" in args.cases:
            check_diagnostics(directory)

if __name__ == "__main__":
    main()
