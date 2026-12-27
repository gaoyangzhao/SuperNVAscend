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

from library_codegen import api_specs, generate_library_backend
from migrate_library import checked, copy_native_metadata, copy_tree, device_layout, remote_command
from source_abi import named_signature


def cmake_project(spec, apis):
    target = spec["target_library"]
    binary = spec.get("binary", target + ".o")
    header = Path(spec["public_header"]).name
    backends = ["host/" + api["backend_source"] for api in apis]
    backends += ["host/" + Path(source).name for source in spec.get("extra_host_sources", [])]
    lines = [
        "cmake_minimum_required(VERSION 3.27)",
        "project(" + target + " LANGUAGES CXX)",
        "set(CMAKE_CXX_STANDARD 17)",
        "set(CMAKE_CXX_STANDARD_REQUIRED ON)",
        "set(CMAKE_POSITION_INDEPENDENT_CODE ON)",
        "set(CANN \"/usr/local/Ascend/cann\" CACHE PATH \"CANN installation directory\")",
        "add_library(" + target + " STATIC",
        *["    " + backend for backend in backends],
        "    host/super_launcher.cpp",
        ")",
        "target_include_directories(" + target + " PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)",
        "target_include_directories(" + target + " PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/host",
        "    ${CANN}/include ${CANN}/include/experiment/msprof ${CANN}/pkg_inc)",
        "target_link_directories(" + target + " PUBLIC ${CANN}/lib64)",
        "target_link_libraries(" + target + " PUBLIC runtime ascendcl)",
        "configure_file(${CMAKE_CURRENT_SOURCE_DIR}/build/" + binary +
        " ${CMAKE_BINARY_DIR}/" + binary + " COPYONLY)",
        "enable_testing()",
        "add_executable(" + target + "_qa validation/qa.cpp)",
        "target_link_libraries(" + target + "_qa PRIVATE " + target + ")",
        "add_test(NAME public_api COMMAND " + target + "_qa)",
        "set_tests_properties(public_api PROPERTIES WORKING_DIRECTORY ${CMAKE_BINARY_DIR})",
        "install(TARGETS " + target + " ARCHIVE DESTINATION lib)",
        "install(FILES build/" + binary + " DESTINATION lib)",
        "install(FILES include/" + header + " DESTINATION include)",
        "",
    ]
    if spec.get("compat_dir"):
        compat = spec["compat_dir"]
        lines.extend([
            "target_include_directories(" + target + " PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/" + compat + ")",
            "install(DIRECTORY " + compat + "/cusp DESTINATION include)",
            "install(FILES " + compat + "/cusp_runtime.h " + compat + "/helper_cuda.h DESTINATION include)",
        ])
    if spec.get("original_qa_sources"):
        for source in spec["original_qa_sources"]:
            stem = Path(source).stem
            qa_target = target + "_original_qa_" + stem
            lines.extend([
                "add_executable(" + qa_target + " validation/original_qa/" + stem + ".cpp",
                "    validation/original_qa_main.cpp)",
                "target_include_directories(" + qa_target + " PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/" +
                spec.get("compat_dir", "compat") + " ${CMAKE_CURRENT_SOURCE_DIR}/include)",
                "target_link_libraries(" + qa_target + " PRIVATE " + target + ")",
                "add_test(NAME original_qa_" + stem + " COMMAND " + qa_target + ")",
                "set_tests_properties(original_qa_" + stem + " PROPERTIES WORKING_DIRECTORY ${CMAKE_BINARY_DIR})",
            ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Migrate a multi-source, multi-public-API small CUDA library")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--remote-dir", required=True)
    parser.add_argument("--npuir-build", type=Path, default=os.environ.get("NPUIR_BUILD"))
    parser.add_argument("--plugin-build", type=Path,
                        default=os.environ.get("SUPER_NVASCEND_PLUGIN_BUILD"))
    parser.add_argument("--cmake", type=Path, default=os.environ.get("CMAKE", "cmake"))
    parser.add_argument("--cmake-pythonpath", default=os.environ.get("CMAKE_PYTHONPATH"))
    parser.add_argument("--target", default="Ascend910B3")
    parser.add_argument("--device", type=int)
    parser.add_argument("--native-device-calls", action="store_true")
    parser.add_argument("--clang", type=Path)
    args = parser.parse_args()
    clang = args.clang or shutil.which("clang++")
    if not clang:
        parser.error("Clang is required for public API extraction")
    if not args.npuir_build or not args.plugin_build:
        parser.error("NPUIR_BUILD and SUPER_NVASCEND_PLUGIN_BUILD must be configured")
    root = Path(__file__).resolve().parent
    library = args.library.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "library_report.json"
    report = {"status": "in_progress", "upstream": {}, "tests": {}, "source_locations": []}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        spec = json.loads(args.spec.resolve().read_text())
        report["upstream"] = spec.get("upstream", {})
        if args.device is not None:
            if args.device < 0:
                raise ValueError("device must be non-negative")
            spec["device"] = args.device
        source_names, device_kernels = device_layout(spec)
        apis = api_specs(spec)
        target = spec.get("target_library", "")
        binary = spec.get("binary", target + ".o")
        module_name = spec.get("module_name", Path(binary).stem)
        if re.fullmatch(r"[A-Za-z_]\w*", target) is None:
            raise ValueError("target_library must be a C++ identifier")
        if Path(binary).name != binary or not binary.endswith(".o"):
            raise ValueError("binary must be a plain object filename")
        sources = [library / source for source in source_names]
        public_header = library / spec["public_header"]
        host_validation = library / spec["host_validation"] if spec.get("host_validation") else None
        extra_host_sources = [library / source for source in spec.get("extra_host_sources", [])]
        original_qa_sources = [library / source for source in spec.get("original_qa_sources", [])]
        original_qa_main = library / spec["original_qa_main"] if spec.get("original_qa_main") else None
        qa_source = library / spec["qa_source"]
        consumer_source = library / spec["install_consumer"]
        required = [*sources, public_header, qa_source, consumer_source,
                    *extra_host_sources, *original_qa_sources]
        if original_qa_main is not None:
            required.append(original_qa_main)
        if host_validation is not None:
            required.append(host_validation)
        if any(not path.is_file() for path in required):
            raise ValueError("a library source, public header, or validation source is missing")
        if spec.get("compat_dir") and not (library / spec["compat_dir"]).is_dir():
            raise ValueError("compatibility include directory is missing")
        if len({path.stem for path in original_qa_sources}) != len(original_qa_sources):
            raise ValueError("original QA source stems must be unique")
        report["device_kernels"] = device_kernels
        remote_dir = args.remote_dir.rstrip("/")
        native_command = [
            sys.executable, str(root / "nvvm_ascend.py"), *(str(source) for source in sources),
            "--name", module_name, "--output", str(output),
            "--kernels", *device_kernels, "--thread-block", "--emit-host",
            "--include", str(root / "compat" / "cuda"),
            "--remote", args.remote, "--remote-dir", remote_dir,
            "--npuir-build", str(args.npuir_build),
            "--plugin-build", str(args.plugin_build), "--target", args.target,
        ]
        for include in spec.get("include_dirs", []):
            native_command.extend(["--include", str(library / include)])
        if host_validation is not None:
            native_command.extend(["--host", str(host_validation), "--run",
                                   "--device", str(spec.get("device", 0))])
        if args.native_device_calls:
            native_command.append("--native-device-calls")
        checked(native_command)
        native_report = json.loads((output / "migration_report.json").read_text())
        copy_native_metadata(report, native_report)
        expected = "verified" if host_validation is not None else "built"
        if native_report["status"] != expected:
            raise ValueError("native multi-library build did not complete")
        report["native_build"] = native_report["status"]
        if host_validation is not None:
            report["tests"]["multi_file_device_module" if len(sources) > 1 else "device_module"] = "passed"
        abi = json.loads((output / "ir" / (module_name + ".abi.json")).read_text())
        include_args = ["-I" + str(public_header.parent)]
        include_args += ["-I" + str(library / include) for include in spec.get("include_dirs", [])]
        ast_result = checked([
            str(clang), "-x", "c++", "-std=c++17", *include_args,
            "-fsyntax-only", "-Xclang", "-ast-dump=json", str(public_header),
        ], print_stdout=False)
        (output / "frontend").mkdir(exist_ok=True)
        (output / "frontend" / "public_api.ast.json").write_text(ast_result.stdout)
        public_ast = json.loads(ast_result.stdout)
        report["public_apis"] = []
        for api in apis:
            signature = named_signature(public_ast, api["name"])
            kernel_abi = next((kernel for kernel in abi["kernels"] if kernel["name"] == api["kernel"]), None)
            if kernel_abi is None:
                raise ValueError("lowered ABI does not contain public API kernel " + api["kernel"])
            backend = output / "host" / api["backend_source"]
            backend.write_text(generate_library_backend(api, signature))
            report["public_apis"].append({
                "signature": signature,
                "kernel": api["kernel"],
                "backend": "host/" + api["backend_source"],
                "source_parameters": [
                    {key: parameter.get(key) for key in ("name", "source_type")}
                    for parameter in kernel_abi["parameters"]
                    if parameter["kind"] in ("memref", "scalar")
                ],
            })
        (output / "include").mkdir(exist_ok=True)
        shutil.copyfile(public_header, output / "include" / public_header.name)
        (output / "validation").mkdir(exist_ok=True)
        shutil.copyfile(qa_source, output / "validation" / "qa.cpp")
        shutil.copyfile(consumer_source, output / "validation" / "install_consumer.cpp")
        for source in extra_host_sources:
            shutil.copyfile(source, output / "host" / source.name)
        if spec.get("compat_dir"):
            shutil.copytree(library / spec["compat_dir"], output / spec["compat_dir"], dirs_exist_ok=True)
        if original_qa_sources:
            original_output = output / "validation" / "original_qa"
            original_output.mkdir(exist_ok=True)
            for source in original_qa_sources:
                shutil.copyfile(source, original_output / (source.stem + ".cpp"))
            if original_qa_main is None:
                raise ValueError("original_qa_main is required with original_qa_sources")
            shutil.copyfile(original_qa_main, output / "validation" / "original_qa_main.cpp")
        (output / "CMakeLists.txt").write_text(cmake_project(spec, apis))
        copy_tree(output, args.remote, remote_dir)
        environment = ". /usr/local/Ascend/cann/set_env.sh"
        if args.cmake_pythonpath:
            environment += " && export PYTHONPATH=" + shlex.quote(args.cmake_pythonpath)
        cmake = shlex.quote(str(args.cmake))
        ctest = shlex.quote(str(args.cmake.with_name("ctest")))
        build = remote_dir + "/cmake-build"
        install = remote_dir + "/install"
        remote_command(args.remote,
            environment + " && " + cmake + " -S " + shlex.quote(remote_dir) + " -B " + shlex.quote(build) +
            " && " + cmake + " --build " + shlex.quote(build) + " -j 8" +
            " && " + ctest + " --test-dir " + shlex.quote(build) + " --output-on-failure" +
            " && " + cmake + " --install " + shlex.quote(build) + " --prefix " + shlex.quote(install))
        report["tests"][spec.get("qa_report_name", "public_api")] = "passed"
        if original_qa_sources:
            report["tests"]["original_qa_unmodified_sources"] = "passed"
        consumer = install + "/" + target + "_install_consumer"
        remote_command(args.remote,
            environment + " && g++ -std=c++17 -O2 " + shlex.quote(remote_dir + "/validation/install_consumer.cpp") +
            " -I" + shlex.quote(install + "/include") +
            " -I/usr/local/Ascend/cann/include -I/usr/local/Ascend/cann/include/experiment/msprof" +
            " -I/usr/local/Ascend/cann/pkg_inc -L" + shlex.quote(install + "/lib") +
            " -L/usr/local/Ascend/cann/lib64 -l" + target +
            " -lruntime -lascendcl -o " + shlex.quote(consumer) +
            " && cd " + shlex.quote(install + "/lib") + " && ../" + target + "_install_consumer")
        report["tests"]["installed_consumer"] = "passed"
        symbols = remote_command(args.remote,
            "nm -C --defined-only " + shlex.quote(install + "/lib/lib" + target + ".a"),
            print_stdout=False).stdout
        expected_symbols = [api["name"] for api in apis]
        if any(" " + name + "(" not in symbols for name in expected_symbols):
            raise ValueError("installed archive does not export every public API")
        compatibility_symbols = spec.get("required_symbol_fragments", [])
        if any(fragment not in symbols for fragment in compatibility_symbols):
            raise ValueError("installed archive does not export every compatibility symbol")
        report["public_symbols"] = expected_symbols
        report["compatibility_symbols"] = compatibility_symbols
        report["artifacts"] = {
            "static_library": "install/lib/lib" + target + ".a",
            "kernel_object": "install/lib/" + binary,
            "public_header": "install/include/" + public_header.name,
        }
        report["status"] = "verified"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        checked(["scp", str(report_path), args.remote + ":" + shlex.quote(remote_dir + "/library_report.json")])
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        report["status"] = "failed"
        try:
            native_failure = json.loads((output / "migration_report.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
        else:
            copy_native_metadata(report, native_failure)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            report["diagnostic"] = error.stderr
        report["failure"] = str(error)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print("multi-library migration failed: " + str(error), file=sys.stderr)
        sys.exit(getattr(error, "returncode", 1) or 1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
