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
    args = parser.parse_args()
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

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        host = directory / "hivm_reduction_host"
        run([
            "g++", "-std=c++17", "-O2", str(ROOT / "examples" / "hivm_dynamic_reduction_main.cpp"),
            "-I" + str(CANN / "include"),
            "-I" + str(CANN / "include" / "experiment" / "msprof"),
            "-I" + str(CANN / "pkg_inc"),
            "-L" + str(CANN / "lib64"), "-lruntime", "-lascendcl", "-o", str(host),
        ], env=environment)

        for name, fixture in [
            ("struct", "nvcc_mlir_reduction_O1.mlir"),
            ("direct", "nvcc_mlir_direct_reduction.mlir"),
        ]:
            case = directory / name
            case.mkdir()
            lowered = case / "hivm_reduction.mlir"
            run([
                str(opt), str(ROOT / "mlir" / "tests" / fixture),
                "--load-pass-plugin=" + str(plugin),
                '--pass-pipeline=builtin.module(super-nvvm-to-hivm)',
                "-o", str(lowered),
            ], env=environment)
            run([
                str(compiler), str(lowered), "-o", str(case / "hivm_reduction.o"),
                "--enable-hivm-compile", "--target=Ascend910B3",
            ], env=environment)
            result = subprocess.run([str(host)], cwd=case, env=environment,
                                    text=True, capture_output=True)
            print(result.stdout, end="")
            if result.returncode:
                raise SystemExit(result.returncode)
            print("PASS native C++ pass case:", name)


if __name__ == "__main__":
    main()
