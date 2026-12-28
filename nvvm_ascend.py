#!/usr/bin/env python3
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from ascend_migrate import sha
from host_codegen import generate_bindings
from nvcc_ascend import deploy
from source_abi import enrich_manifest, resolve_kernels
from source_diagnostics import locate_diagnostics


def kernel_pipeline(kernels, thread_block=False, abi_output=None, native_device_calls=False,
                    three_d=False, native_grid=False):
    option = "thread-block-kernels" if thread_block else "straight-line-kernels"
    options = option + "=" + ",".join(kernels)
    if native_device_calls:
        options += " native-device-calls"
    if native_grid:
        options += " native-grid"
    if three_d:
        options += " three-d-kernels=" + ",".join(kernels)
    if abi_output is not None:
        options += " abi-output=" + str(abi_output)
    return "builtin.module(super-nvvm-to-hivm{" + options + "})"


def frontend_version(executable):
    result = subprocess.run([str(executable), "--version"], text=True, capture_output=True)
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)
    return result.stdout.splitlines()[0]


def run_checked(command):
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Compile selected CUDA kernels through the native C++ NVVM-to-HIVM pass")
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--name", help="Output module name; defaults to the first input stem")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernels", nargs="+", required=True)
    parser.add_argument("--include", type=Path, action="append", default=[])
    parser.add_argument("--host", type=Path, help="Host validation program using the generated kernel object")
    parser.add_argument("--thread-block", action="store_true",
                        help="Lower selected kernels with logical block/thread indices and scalar CFG support")
    parser.add_argument("--native-device-calls", action="store_true",
                        help="Lower eligible direct scalar device calls without inlining")
    parser.add_argument("--native-grid", action="store_true",
                        help="Schedule logical blocks on persistent native Ascend workers")
    parser.add_argument("--three-d", action="store_true",
                        help="Enable the logical 3D grid/block ABI for selected thread-block kernels")
    parser.add_argument("--emit-host", action="store_true",
                        help="Export ABI JSON and generate typed host launcher bindings")
    parser.add_argument("--clang", type=Path)
    parser.add_argument("--opt", type=Path)
    parser.add_argument("--llvm-link", type=Path)
    parser.add_argument("--npuir-build", type=Path,
                        default=os.environ.get("NPUIR_BUILD"))
    parser.add_argument("--plugin-build", type=Path,
                        default=os.environ.get("SUPER_NVASCEND_PLUGIN_BUILD"))
    parser.add_argument("--target", default="Ascend910B3")
    parser.add_argument("--remote", help="Ascend host used for MLIR import, compilation, and optional execution")
    parser.add_argument("--remote-dir", default="/tmp/nvvm_ascend")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--run", action="store_true", help="Run the supplied host program after a remote build")
    args = parser.parse_args()

    inputs = [path.resolve() for path in args.inputs]
    if any(not path.is_file() for path in inputs):
        parser.error("every input CUDA source must exist")
    if any(re.fullmatch(r"[A-Za-z_]\w*", path.stem) is None for path in inputs):
        parser.error("input filename stems must be C++ identifiers")
    if len({path.stem for path in inputs}) != len(inputs):
        parser.error("input filename stems must be unique")
    if not args.kernels or any(re.fullmatch(r"[A-Za-z_]\w*", name) is None for name in args.kernels):
        parser.error("every kernel must be a C++ identifier")
    if args.three_d and not args.thread_block:
        parser.error("--three-d requires --thread-block")
    if args.native_grid and not args.thread_block:
        parser.error("--native-grid requires --thread-block")
    if args.native_grid and args.three_d:
        parser.error("--native-grid currently supports one-dimensional grids; use the explicit 3D fallback")
    if args.device < 0:
        parser.error("--device must be non-negative")
    if args.run and not args.host:
        parser.error("--run requires --host")
    if args.run and not args.remote:
        parser.error("--run currently requires --remote")
    if args.emit_host and not args.remote:
        parser.error("--emit-host currently requires --remote")
    if args.host and not args.host.is_file():
        parser.error("--host source does not exist")
    if args.remote and (not args.npuir_build or not args.plugin_build):
        parser.error("remote builds require NPUIR_BUILD and SUPER_NVASCEND_PLUGIN_BUILD, or their command-line options")

    clang = args.clang or shutil.which("clang++")
    opt = args.opt or shutil.which("opt-14")
    linker = args.llvm_link or shutil.which("llvm-link-14")
    if not clang or not Path(clang).is_file():
        parser.error("Clang with NVPTX support is required; use --clang")
    if not opt or not Path(opt).is_file():
        parser.error("opt-14 is required for opaque-pointer normalization; use --opt")
    if not linker or not Path(linker).is_file():
        parser.error("llvm-link-14 is required; use --llvm-link")
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    frontend_dir = output / "frontend"
    frontend_dir.mkdir(parents=True, exist_ok=True)
    (output / "build").mkdir(exist_ok=True)
    name = args.name or re.sub(r"^nvcc_", "hivm_", inputs[0].stem)
    if re.fullmatch(r"[A-Za-z_]\w*", name) is None:
        parser.error("module name must be a non-empty C++ identifier")

    clang_commands = []
    original_llvm = []
    for input_path in inputs:
        original = frontend_dir / (input_path.stem + "_O1.ll")
        command = [
            str(clang), "-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib",
            "--cuda-gpu-arch=sm_70", "-S", "-emit-llvm", "-O1", "-gline-tables-only",
            "-std=c++14", "-include", str(root / "templates" / "clang_cuda_compat.h"),
        ]
        for include in args.include:
            command.extend(["-I" + str(include.resolve())])
        command.extend([str(input_path), "-o", str(original)])
        run_checked(command)
        clang_commands.append(command)
        original_llvm.append(original)

    source_ast = None
    if args.thread_block or args.emit_host:
        ast_roots = []
        for input_path, command in zip(inputs, clang_commands):
            ast_command = [item for item in command[:-3]
                           if item not in ("-S", "-emit-llvm")]
            ast_command.extend(["-fsyntax-only", "-Xclang", "-ast-dump=json", str(input_path)])
            ast_result = run_checked(ast_command)
            ast_roots.append(json.loads(ast_result.stdout))
            (frontend_dir / (input_path.stem + ".ast.json")).write_text(ast_result.stdout)
        source_ast = {"kind": "TranslationUnitDecl", "inner": ast_roots}
        try:
            args.kernels = resolve_kernels(args.kernels, source_ast)
        except ValueError as error:
            parser.error(str(error))
        (frontend_dir / (name + ".ast.json")).write_text(json.dumps(source_ast))

    typed_llvm = frontend_dir / (name + ".typed.ll")
    link_command = [str(linker), "-S"] + [str(path) for path in original_llvm] + ["-o", str(typed_llvm)]
    run_checked(link_command)
    llvm = frontend_dir / (name + ".ll")
    opt_command = [str(opt), "-S", "-opaque-pointers"]
    if not args.native_device_calls:
        opt_command.append("-inline")
    opt_command.extend([
        "-internalize", "-internalize-public-api-list=" + ",".join(args.kernels), "-globaldce",
        str(typed_llvm), "-o", str(llvm),
    ])
    run_checked(opt_command)

    replacements = {
        "{{NAME}}": name,
        "{{INPUT_STEM}}": name,
        "{{KERNELS}}": ",".join(args.kernels),
        "{{NPUIR_BUILD}}": str(args.npuir_build or ""),
        "{{PLUGIN_BUILD}}": str(args.plugin_build or ""),
        "{{TARGET}}": args.target,
        "{{KERNEL_MODE}}": "thread-block-kernels" if args.thread_block else "straight-line-kernels",
        "{{ABI_OPTION}}": "abi-output=build/" + name + ".abi.json" if args.emit_host else "",
        "{{NATIVE_CALLS}}": "native-device-calls" if args.native_device_calls else "",
        "{{NATIVE_GRID}}": "native-grid" if args.native_grid else "",
        "{{THREE_D}}": "three-d-kernels=" + ",".join(args.kernels) if args.three_d else "",
    }
    makefile = (root / "templates" / "NativeMakefile.tmpl").read_text()
    for marker, value in replacements.items():
        makefile = makefile.replace(marker, value)
    (output / "Makefile").write_text(makefile)
    if args.host:
        (output / "host").mkdir(exist_ok=True)
        shutil.copyfile(args.host, output / "host" / "main.cpp")

    source_hashes = [{"path": str(path), "sha256": sha(path.read_bytes())} for path in inputs]
    report = {
        "status": "frontend-ready",
        "frontend": frontend_version(clang),
        "linker": frontend_version(linker),
        "opaque_pointer_normalization": frontend_version(opt),
        "device_call_lowering": ("native func.func/func.call scalar device functions"
                                 if args.native_device_calls else
                                 "LLVM inline + selected-kernel internalization + globaldce"),
        "lowering": "native C++ NVVM/LLVM IR to HIVM pass",
        "kernel_pipeline": kernel_pipeline(args.kernels, args.thread_block,
                                           native_device_calls=args.native_device_calls,
                                           three_d=args.three_d, native_grid=args.native_grid),
        "three_d": args.three_d,
        "native_grid": args.native_grid,
        "execution": ("native_thread_block" if args.native_grid else
                      "thread_block" if args.thread_block else "straight_line"),
        "backend": "bishengir-compile --enable-hivm-compile",
        "target": args.target,
        "input": str(inputs[0]),
        "source_files": source_hashes,
        "frontend_command": clang_commands[0],
        "frontend_commands": clang_commands,
        "llvm_link_command": link_command,
        "opaque_pointer_command": opt_command,
        "source_ast": "frontend/" + name + ".ast.json" if source_ast is not None else None,
        "input_sha256": sha(inputs[0].read_bytes()) if len(inputs) == 1 else source_hashes,
        "llvm_sha256": sha(llvm.read_bytes()),
        "npuir_build": str(args.npuir_build or ""),
        "plugin_build": str(args.plugin_build or ""),
        "host_validation_supplied": bool(args.host),
        "host_validation_program": str(args.host.resolve()) if args.host else None,
        "remote": args.remote,
        "remote_dir": args.remote_dir if args.remote else None,
        "findings": [],
    }
    report_path = output / "migration_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if args.remote:
        try:
            deploy(output, args.remote, args.remote_dir, name,
                   run=args.run and not args.emit_host, run_arguments=str(args.device),
                   make_target="device" if args.emit_host else "all")
            if args.emit_host:
                (output / "ir").mkdir(exist_ok=True)
                manifest = output / "ir" / (name + ".abi.json")
                remote_manifest = "{}/build/{}.abi.json".format(
                    args.remote_dir.rstrip("/"), name)
                subprocess.run(["scp", "{}:{}".format(args.remote, shlex.quote(remote_manifest)),
                                str(manifest)], check=True)
                manifest_data = json.loads(manifest.read_text())
                if source_ast is not None:
                    enrich_manifest(manifest_data, source_ast)
                manifest.write_text(json.dumps(manifest_data, indent=2) + "\n")
                generate_bindings(manifest_data, output / "host")
                report["abi_manifest"] = "ir/" + name + ".abi.json"
                report["abi_sha256"] = sha(manifest.read_bytes())
                report["host_bindings"] = ["host/super_launcher.h", "host/super_launcher.cpp"]
                deploy(output, args.remote, args.remote_dir, name,
                       run=args.run, run_arguments=str(args.device))
            kernel_object = output / "build" / (name + ".o")
            remote_object = "{}/build/{}.o".format(args.remote_dir.rstrip("/"), name)
            subprocess.run(["scp", "{}:{}".format(args.remote, shlex.quote(remote_object)),
                            str(kernel_object)], check=True)
            report["kernel_object"] = "build/" + name + ".o"
            report["kernel_object_sha256"] = sha(kernel_object.read_bytes())
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
            report["status"] = "failed"
            report["failure"] = str(error)
            if isinstance(error, subprocess.CalledProcessError):
                report["remote_command_returncode"] = error.returncode
                if error.stderr:
                    report["diagnostic"] = error.stderr
                    locations = locate_diagnostics(error.stderr, llvm.read_text(), args.kernels)
                    if locations:
                        report["source_locations"] = locations
                        for location in locations:
                            print("source: {file}:{line}:{column} ({kernel}, {operation})".format(
                                **location), file=sys.stderr)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            remote_report = "{}/migration_report.json".format(args.remote_dir.rstrip("/"))
            subprocess.run(["scp", str(report_path),
                            "{}:{}".format(args.remote, shlex.quote(remote_report))], check=True)
            print(str(error), file=sys.stderr)
            sys.exit(getattr(error, "returncode", 1))
        report["status"] = "verified" if args.run else "built"
        report["remote_build"] = "passed"
        if args.run:
            report["remote_build_and_run"] = "passed"
            report["device"] = args.device
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        remote_report = "{}/migration_report.json".format(args.remote_dir.rstrip("/"))
        subprocess.run(["scp", str(report_path), "{}:{}".format(args.remote, shlex.quote(remote_report))], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
