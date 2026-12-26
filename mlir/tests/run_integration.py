#!/usr/bin/env python3
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANN = Path("/usr/local/Ascend/cann")


def run(command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="Run native C++ pass and NPU integration checks")
    parser.add_argument("--npuir-build", type=Path, required=True)
    parser.add_argument("--plugin-build", type=Path, required=True)
    parser.add_argument("--cases", nargs="+",
                        choices=["reduction", "explicit-block", "straight-line", "nccl-scalar", "diagnostics"],
                        default=["reduction", "explicit-block", "straight-line", "nccl-scalar", "diagnostics"])
    parser.add_argument("--compile-only", action="store_true",
                        help="Exercise the pass and BiShengIR backend without NPU execution")
    parser.add_argument("--device", type=int, default=0,
                        help="Device for straight-line and NCCL scalar hosts; other hosts currently use device 0")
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

    def build_host(source, destination):
        run([
            "g++", "-std=c++17", "-O2", str(ROOT / "examples" / source),
            "-I" + str(CANN / "include"),
            "-I" + str(CANN / "include" / "experiment" / "msprof"),
            "-I" + str(CANN / "pkg_inc"),
            "-L" + str(CANN / "lib64"), "-lruntime", "-lascendcl", "-o", str(destination),
        ], env=environment)

    def compile_kernel(fixture, output_stem, case, kernel_names=None):
        case.mkdir()
        lowered = case / (output_stem + ".mlir")
        pipeline = "builtin.module(super-nvvm-to-hivm)"
        if kernel_names is not None:
            pipeline = "builtin.module(super-nvvm-to-hivm{straight-line-kernels=" + kernel_names + "})"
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
    %0 = llvm.icmp \"eq\" %arg2, %arg2 : i64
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
        if result.returncode == 0 or "unsupported straight-line LLVM instruction" not in result.stderr:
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
        if result.returncode == 0 or "requires one basic block" not in result.stderr:
            print(result.stdout, end="")
            print(result.stderr, end="")
            raise SystemExit("external declaration did not produce the expected diagnostic")
        print("PASS native C++ pass diagnostics: unsupported instruction and external declaration")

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

        if "diagnostics" in args.cases:
            check_diagnostics(directory)


if __name__ == "__main__":
    main()
