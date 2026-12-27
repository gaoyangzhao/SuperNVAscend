#!/usr/bin/env python3
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from library_codegen import generate_library_backend
from source_abi import named_signature


def checked(command, capture=True, print_stdout=True):
    result = subprocess.run(command, text=True, capture_output=capture)
    if result.returncode:
        if capture:
            print(result.stdout, end="")
            print(result.stderr, end="", file=sys.stderr)
        raise subprocess.CalledProcessError(result.returncode, command,
                                            result.stdout, result.stderr)
    if capture and print_stdout and result.stdout:
        print(result.stdout, end="")
    return result


def remote_command(remote, command, print_stdout=True):
    return checked(["ssh", "-o", "BatchMode=yes", remote, command],
                   print_stdout=print_stdout)


def copy_tree(source, remote, destination):
    command = "mkdir -p " + shlex.quote(destination) + " && tar -xf - -C " + shlex.quote(destination)
    pack = subprocess.Popen(["tar", "-C", str(source), "-cf", "-", "."],
                            stdout=subprocess.PIPE)
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", remote, command],
                            stdin=pack.stdout, text=True, capture_output=True)
    pack.stdout.close()
    pack_status = pack.wait()
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode or pack_status:
        raise subprocess.CalledProcessError(result.returncode or pack_status,
                                            command, result.stdout, result.stderr)


def device_layout(spec):
    sources = spec.get("kernel_sources")
    if sources is None:
        sources = [spec.get("kernel_source")]
    kernels = spec.get("device_kernels")
    if kernels is None:
        kernels = [spec.get("kernel_name")]
    if (not isinstance(sources, list) or not sources
            or any(not isinstance(source, str) or not source for source in sources)):
        raise ValueError("kernel_sources must be a non-empty list of source paths")
    if (not isinstance(kernels, list) or not kernels
            or any(not isinstance(kernel, str) or not kernel for kernel in kernels)):
        raise ValueError("device_kernels must be a non-empty list of kernel names")
    if len(set(sources)) != len(sources) or len(set(kernels)) != len(kernels):
        raise ValueError("library source paths and device kernels must be unique")
    if "apis" in spec:
        for api in spec["apis"]:
            if api.get("kernel_name") not in kernels:
                raise ValueError("device_kernels must include every public API kernel")
    elif spec.get("kernel_name") not in kernels:
        raise ValueError("device_kernels must include the public API kernel")
    return sources, kernels


def copy_native_metadata(report, native_report):
    report["source_files"] = list(native_report.get("source_files", []))
    report["source_locations"] = list(native_report.get("source_locations", []))


def main():
    parser = argparse.ArgumentParser(description="Migrate the complete vector-add library and run its original consumer")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--remote-dir", required=True)
    parser.add_argument("--npuir-build", type=Path,
                        default=os.environ.get("NPUIR_BUILD"))
    parser.add_argument("--plugin-build", type=Path,
                        default=os.environ.get("SUPER_NVASCEND_PLUGIN_BUILD"))
    parser.add_argument("--cmake", type=Path,
                        default=os.environ.get("CMAKE", "cmake"))
    parser.add_argument("--cmake-pythonpath",
                        default=os.environ.get("CMAKE_PYTHONPATH"))
    parser.add_argument("--target", default="Ascend910B3")
    parser.add_argument("--device", type=int)
    parser.add_argument("--clang", type=Path)
    args = parser.parse_args()
    clang = args.clang or shutil.which("clang++")
    if not clang:
        parser.error("Clang is required for public API extraction")
    if not args.npuir_build or not args.plugin_build:
        parser.error("NPUIR_BUILD and SUPER_NVASCEND_PLUGIN_BUILD must be configured")
    root = Path(__file__).resolve().parent
    library = args.library.resolve()
    spec_path = args.spec.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "library_report.json"
    report = {"status": "in_progress", "upstream": {}, "tests": {}, "source_locations": []}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        spec = json.loads(spec_path.read_text())
        report["upstream"] = spec.get("upstream", {})
        if args.device is not None:
            if args.device < 0:
                raise ValueError("device must be non-negative")
            spec["device"] = args.device
        source_names, device_kernels = device_layout(spec)
        kernel_sources = [library / source for source in source_names]
        public_header = library / spec["public_header"]
        host_validation = library / spec["host_validation"] if spec.get("host_validation") else None
        if (any(not source.is_file() for source in kernel_sources) or not public_header.is_file()
                or (host_validation is not None and not host_validation.is_file())):
            raise ValueError("upstream kernel sources, host validation, or public header are missing")
        report["device_kernels"] = device_kernels
        remote_dir = args.remote_dir.rstrip("/")
        remote_generated = remote_dir + "/generated"
        native_command = [
            sys.executable, str(root / "nvvm_ascend.py"), *(str(source) for source in kernel_sources),
            "--name", spec.get("module_name", Path(spec.get("binary", "kernel.o")).stem),
            "--output", str(output), "--kernels", *device_kernels,
            "--thread-block", "--emit-host",
            "--include", str(root / "compat" / "cuda"),
            "--remote", args.remote, "--remote-dir", remote_generated,
            "--npuir-build", str(args.npuir_build),
            "--plugin-build", str(args.plugin_build), "--target", args.target,
        ]
        if host_validation is not None:
            native_command.extend(["--host", str(host_validation), "--run",
                                   "--device", str(spec.get("device", 0))])
        checked(native_command)
        native_report = json.loads((output / "migration_report.json").read_text())
        copy_native_metadata(report, native_report)
        expected_status = "verified" if host_validation is not None else "built"
        if native_report["status"] != expected_status:
            raise ValueError("native library build did not complete")
        report["native_build"] = native_report["status"]
        if host_validation is not None:
            report["tests"]["multi_file_device_module" if len(kernel_sources) > 1 else "device_module"] = "passed"
        abi = json.loads((output / "ir" / "kernel.abi.json").read_text())
        public_kernel = next((kernel for kernel in abi["kernels"] if kernel["name"] == spec["kernel"]), None)
        if public_kernel is None:
            raise ValueError("lowered ABI does not contain the public API kernel")
        report["source_parameters"] = [
            {key: parameter.get(key) for key in ("name", "source_type")}
            for parameter in public_kernel["parameters"]
            if parameter["kind"] in ("memref", "scalar")
        ]

        public_ast_command = [
            str(clang),
            "-x", "c++", "-std=c++17", "-I" + str(public_header.parent),
            "-fsyntax-only", "-Xclang", "-ast-dump=json", str(public_header),
        ]
        public_ast_result = checked(public_ast_command, print_stdout=False)
        (output / "frontend").mkdir(exist_ok=True)
        (output / "frontend" / "public_api.ast.json").write_text(public_ast_result.stdout)
        signature = named_signature(json.loads(public_ast_result.stdout), spec["name"])
        backend = output / "host" / spec["backend_source"]
        backend.write_text(generate_library_backend(spec, signature))
        report["public_api"] = signature
        report["backend"] = "host/" + spec["backend_source"]

        copy_tree(library, args.remote, remote_dir + "/upstream")
        checked(["scp", str(backend),
                 args.remote + ":" + shlex.quote(remote_generated + "/host/")])
        environment = ". /usr/local/Ascend/cann/set_env.sh"
        if args.cmake_pythonpath:
            environment += " && export PYTHONPATH=" + shlex.quote(args.cmake_pythonpath)
        cmake = shlex.quote(str(args.cmake))
        ctest = shlex.quote(str(args.cmake.with_name("ctest")))
        upstream = remote_dir + "/upstream"
        build = remote_dir + "/cmake-build"
        install = remote_dir + "/install"
        configure = (
            environment + " && " + cmake + " -S " + shlex.quote(upstream) + " -B " + shlex.quote(build) +
            " -DVECTOR_ADD_USE_ASCEND=ON -DVECTOR_ADD_ASCEND_GENERATED=" + shlex.quote(remote_generated) +
            " && " + cmake + " --build " + shlex.quote(build) + " -j 8" +
            " && " + ctest + " --test-dir " + shlex.quote(build) + " --output-on-failure" +
            " && " + cmake + " --install " + shlex.quote(build) + " --prefix " + shlex.quote(install)
        )
        remote_command(args.remote, configure)
        report["tests"]["original_main"] = "passed"
        report["tests"]["public_api_and_diagnostics"] = "passed"

        consumer = install + "/vector_add_install_consumer"
        compile_consumer = (
            environment + " && g++ -std=c++17 -O2 " +
            shlex.quote(upstream + "/tests/install_consumer.cpp") +
            " -I" + shlex.quote(install + "/include") +
            " -I/usr/local/Ascend/cann/include" +
            " -I/usr/local/Ascend/cann/include/experiment/msprof" +
            " -I/usr/local/Ascend/cann/pkg_inc" +
            " -L" + shlex.quote(install + "/lib") +
            " -L/usr/local/Ascend/cann/lib64" +
            " -lmy_cuda_library -lmy_cpu_library -lruntime -lascendcl -o " + shlex.quote(consumer) +
            " && cd " + shlex.quote(install + "/lib") + " && ../vector_add_install_consumer"
        )
        remote_command(args.remote, compile_consumer)
        report["tests"]["installed_consumer"] = "passed"
        symbols = remote_command(args.remote,
            "nm -C --defined-only " + shlex.quote(install + "/lib/libmy_cuda_library.a") +
            " " + shlex.quote(install + "/lib/libmy_cpu_library.a"),
            print_stdout=False).stdout
        if " vectorAddCUDA(" not in symbols or " vectorAddCPU(" not in symbols:
            raise ValueError("installed archives do not export both original public symbols")
        report["public_symbols"] = ["vectorAddCUDA", "vectorAddCPU"]

        cpu_build = remote_dir + "/cmake-cpu"
        cpu_command = (
            environment + " && " + cmake + " -S " + shlex.quote(upstream) + " -B " + shlex.quote(cpu_build) +
            " -DVECTOR_ADD_USE_ASCEND=OFF -DVECTOR_ADD_ENABLE_CUDA=OFF" +
            " && " + cmake + " --build " + shlex.quote(cpu_build) + " -j 8" +
            " && " + ctest + " --test-dir " + shlex.quote(cpu_build) + " --output-on-failure"
        )
        remote_command(args.remote, cpu_command)
        report["tests"]["original_cpu_backend"] = "passed"
        report["artifacts"] = {
            "cuda_static_library": "install/lib/libmy_cuda_library.a",
            "cpu_static_library": "install/lib/libmy_cpu_library.a",
            "kernel_object": "install/lib/kernel.o",
            "public_header": "install/include/kernel.cuh",
        }
        report["status"] = "verified"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        checked(["scp", str(report_path), args.remote + ":" + shlex.quote(remote_dir + "/library_report.json")])
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        report["status"] = "failed"
        native_path = output / "migration_report.json"
        try:
            native_failure = json.loads(native_path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
        else:
            copy_native_metadata(report, native_failure)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            report["diagnostic"] = error.stderr
        report["failure"] = str(error)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print("library migration failed: " + str(error), file=sys.stderr)
        sys.exit(getattr(error, "returncode", 1) or 1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
