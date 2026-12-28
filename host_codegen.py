#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

SCALAR_TYPES = {
    "i8": "std::uint8_t",
    "i16": "std::uint16_t",
    "i32": "std::uint32_t",
    "i64": "std::uint64_t",
    "f32": "float",
    "f64": "double",
}


def identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z_]\w*", value) is None:
        raise ValueError("ABI names must be C++ identifiers: " + repr(value))
    return value


def validate_kernel(kernel):
    identifier(kernel.get("name"))
    execution = kernel.get("execution")
    if execution not in ("straight_line", "thread_block", "native_thread_block"):
        raise ValueError("unsupported kernel execution mode: " + repr(execution))
    native_grid = execution == "native_thread_block"
    parameters = kernel.get("parameters")
    if not isinstance(parameters, list):
        raise ValueError("kernel parameters must be a list")
    execution_count = 2 if execution != "straight_line" else 1
    if not native_grid:
        if (execution == "thread_block" and len(parameters) >= 3 and
                parameters[-1].get("kind") == "grid_size"):
            execution_count = 3
        if (execution == "thread_block" and len(parameters) >= 8 and
                parameters[-1].get("kind") == "block_size_z"):
            execution_count = 8
    elif len(parameters) >= 7 and parameters[-1].get("kind") == "block_size_z":
        execution_count = 7
    if len(parameters) < execution_count:
        raise ValueError("missing logical block parameters")
    for parameter in parameters:
        if not isinstance(parameter, dict):
            raise ValueError("each ABI parameter must be an object")
        identifier(parameter.get("name"))
        source_type = parameter.get("source_type")
        if source_type is not None and (not isinstance(source_type, str) or not source_type.strip()):
            raise ValueError("source_type must be a non-empty C++ type")
        if parameter.get("type") not in SCALAR_TYPES:
            raise ValueError("unsupported host scalar type: " + repr(parameter.get("type")))
        if parameter.get("kind") == "memref" and parameter.get(
                "access", "read_write") not in ("read_only", "write_only", "read_write"):
            raise ValueError("unsupported memref access attribute")
    if native_grid:
        expected = ["block_size", "grid_size"]
        if execution_count == 7:
            expected = ["block_size", "grid_size", "grid_size_y", "grid_size_z",
                        "block_size_x", "block_size_y", "block_size_z"]
    else:
        expected = ["block_id", "block_size"][:2 if execution == "thread_block" else 1]
        if execution_count == 8:
            expected = ["block_id", "block_size", "grid_size", "grid_size_y", "grid_size_z",
                        "block_size_x", "block_size_y", "block_size_z"]
        elif execution_count == 3:
            expected.append("grid_size")
    if [parameter.get("kind") for parameter in parameters[-execution_count:]] != expected:
        raise ValueError("execution parameters must follow the original kernel arguments")
    for parameter in parameters[:-execution_count]:
        if parameter.get("kind") not in ("memref", "scalar"):
            raise ValueError("unexpected execution parameter in the original arguments")
    if len({parameter["name"] for parameter in parameters}) != len(parameters):
        raise ValueError("duplicate kernel parameter name")
    return parameters[:-execution_count], parameters[-execution_count:]


def signature(kernel, data_parameters):
    arguments = ["SuperContext* context"]
    for parameter in data_parameters:
        scalar = SCALAR_TYPES[parameter["type"]]
        name = parameter["name"]
        source_type = parameter.get("source_type")
        if parameter["kind"] == "memref":
            if source_type:
                arguments.append(source_type + " " + name)
            else:
                if parameter.get("access") == "read_only":
                    scalar = "const " + scalar
                arguments.append(scalar + "* " + name)
            arguments.append("std::uint64_t " + name + "_count")
        else:
            arguments.append((source_type or scalar) + " " + name)
    arguments.append("std::uint64_t grid")
    if kernel["execution"] != "straight_line":
        arguments.append("std::uint64_t block_size")
    return arguments


def generate_bindings(manifest, output_directory):
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise ValueError("unsupported ABI manifest format")
    kernels = manifest.get("kernels")
    if not isinstance(kernels, list) or not kernels:
        raise ValueError("ABI manifest contains no supported kernels")
    for kernel in kernels:
        if not isinstance(kernel, dict):
            raise ValueError("each ABI kernel must be an object")
        validate_kernel(kernel)
    names = [kernel.get("name") for kernel in kernels]
    if len(set(names)) != len(names):
        raise ValueError("duplicate kernel name")

    header = [
        "#pragma once",
        "",
        "#include \"acl/acl.h\"",
        "#include <cstdint>",
        "#include <cstddef>",
        "",
        "struct SuperContext;",
        "int SuperOpen(const char* binary_path, int device, SuperContext** context);",
        "void SuperClose(SuperContext* context);",
        "aclrtStream SuperStream(SuperContext* context);",
        "",
    ]
    source = [
        "#include \"super_launcher.h\"",
        "#include \"acl/error_codes/rt_error_codes.h\"",
        "#include \"runtime/runtime/rt.h\"",
        "",
        "#include <fstream>",
        "#include <new>",
        "#include <cstdlib>",
        "#include <cstdio>",
        "#include <mutex>",
        "#include <string>",
        "#include <vector>",
        "",
        "struct SuperContext {",
        "    int device = -1;",
        "    aclrtStream stream = nullptr;",
        "    void* binary_handle = nullptr;",
        "    std::vector<char> binary;",
        "    std::string binary_path;",
        "    bool initialized = false;",
        "};",
        "",
        "struct SuperDynamicMemref {",
        "    void* allocated;",
        "    void* aligned;",
        "    std::uint64_t offset;",
        "    std::uint64_t size;",
        "    std::uint64_t stride;",
        "};",
        "",
        "SuperDynamicMemref descriptor(const volatile void* pointer, std::uint64_t size)",
        "{",
        "    return {const_cast<void*>(pointer), const_cast<void*>(pointer), 0, size, 1};",
        "}",
        "",
        "bool multiply_dimension(std::uint64_t left, std::uint64_t right, std::uint64_t& result)",
        "{",
        "    if (left != 0 && right > ~0ULL / left)",
        "        return false;",
        "    result = left * right;",
        "    return true;",
        "}",
        "",
        "SuperContext* shared_context = nullptr;",
        "std::mutex& shared_mutex()",
        "{",
        "    static std::mutex mutex;",
        "    return mutex;",
        "}",
        "",
        "void cleanup_shared_context()",
        "{",
        "    if (!shared_context)",
        "        return;",
        "    if (shared_context->stream)",
        "        aclrtDestroyStream(shared_context->stream);",
        "    if (shared_context->device >= 0)",
        "        aclrtResetDevice(shared_context->device);",
        "    if (shared_context->initialized)",
        "        aclFinalize();",
        "    delete shared_context;",
        "    shared_context = nullptr;",
        "}",
        "",
        "void SuperClose(SuperContext* context)",
        "{",
        "    if (!context || context == shared_context)",
        "        return;",
        "    if (context->stream)",
        "        aclrtDestroyStream(context->stream);",
        "    if (context->device >= 0)",
        "        aclrtResetDevice(context->device);",
        "    if (context->initialized)",
        "        aclFinalize();",
        "    delete context;",
        "}",
        "",
        "int SuperOpen(const char* binary_path, int device, SuperContext** context)",
        "{",
        "    if (!binary_path || !context || device < 0)",
        "        return 1;",
        "    *context = nullptr;",
        "    std::lock_guard<std::mutex> guard(shared_mutex());",
        "    if (shared_context) {",
        "        if (shared_context->device != device || shared_context->binary_path != binary_path) {",
        "            std::fprintf(stderr, \"SuperOpen: binary path/device cannot change after initialization\\n\");",
        "            return 1;",
        "        }",
        "        int status = aclrtSetDevice(device);",
        "        if (status != ACL_SUCCESS)",
        "            return status;",
        "        *context = shared_context;",
        "        return 0;",
        "    }",
        "    SuperContext* state = new (std::nothrow) SuperContext;",
        "    if (!state)",
        "        return 1;",
        "    state->binary_path = binary_path;",
        "    std::ifstream input(binary_path, std::ios::binary | std::ios::ate);",
        "    if (!input) {",
        "        std::fprintf(stderr, \"SuperOpen: cannot open kernel binary: %s\\n\", binary_path);",
        "        delete state;",
        "        return 1;",
        "    }",
        "    state->binary.resize(static_cast<size_t>(input.tellg()));",
        "    input.seekg(0);",
        "    input.read(state->binary.data(), state->binary.size());",
        "    if (!input || state->binary.empty()) {",
        "        delete state;",
        "        return 1;",
        "    }",
        "    int status = aclInit(nullptr);",
        "    if (status != ACL_SUCCESS) {",
        "        delete state;",
        "        return status;",
        "    }",
        "    state->initialized = true;",
        "    state->device = device;",
        "    status = aclrtSetDevice(device);",
        "    if (status == ACL_SUCCESS)",
        "        status = aclrtCreateStream(&state->stream);",
        "    rtDevBinary_t binary{};",
        "    binary.data = state->binary.data();",
        "    binary.length = state->binary.size();",
        "    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;",
        "    if (status == ACL_SUCCESS)",
        "        status = rtDevBinaryRegister(&binary, &state->binary_handle);",
    ]
    for name in names:
        source.extend([
            "    if (status == ACL_SUCCESS) {",
            "        const char* name = \"" + name + "\";",
            "        status = rtFunctionRegister(state->binary_handle,",
            "            reinterpret_cast<const void*>(name), name,",
            "            reinterpret_cast<void*>(const_cast<char*>(name)), 0);",
            "    }",
        ])
    source.extend([
        "    if (status != ACL_SUCCESS) {",
        "        SuperClose(state);",
        "        return status;",
        "    }",
        "    if (std::atexit(cleanup_shared_context) != 0) {",
        "        SuperClose(state);",
        "        return 1;",
        "    }",
        "    shared_context = state;",
        "    *context = state;",
        "    return 0;",
        "}",
        "",
        "aclrtStream SuperStream(SuperContext* context)",
        "{",
        "    return context ? context->stream : nullptr;",
        "}",
        "",
    ])

    for kernel in kernels:
        name, execution = kernel["name"], kernel["execution"]
        native_grid = execution == "native_thread_block"
        data, execution_parameters = validate_kernel(kernel)
        three_d = any(parameter["kind"] == "block_size_z" for parameter in execution_parameters)
        arguments = signature(kernel, data)
        declaration = "int SuperLaunch" + name + "(\n    " + ",\n    ".join(arguments) + ")"
        implementation_declaration = declaration
        if three_d:
            dimensions = ["std::uint64_t grid_x", "std::uint64_t grid_y", "std::uint64_t grid_z",
                          "std::uint64_t block_x", "std::uint64_t block_y", "std::uint64_t block_z"]
            implementation_declaration = "int SuperLaunch" + name + "3D(\n    " + ",\n    ".join(
                arguments[:-2] + dimensions) + ")"
            header.append(implementation_declaration + ";")
            header.append("")
        header.append(declaration + ";")
        header.append("")
        source.append("struct alignas(16) SuperParam" + name + " {")
        for parameter in data + execution_parameters:
            if parameter["kind"] == "memref":
                type_name = "SuperDynamicMemref"
            else:
                type_name = SCALAR_TYPES[parameter["type"]]
            source.append("    " + type_name + " " + parameter["name"] + ";")
        source.extend(["};", "", implementation_declaration, "{"])
        if three_d:
            source.extend([
                "    if (!context || grid_x == 0 || grid_y == 0 || grid_z == 0 ||",
                "        block_x == 0 || block_y == 0 || block_z == 0)",
                "        return 1;",
                "    std::uint64_t grid_xy, grid, block_xy, block_size;",
                "    if (!multiply_dimension(grid_x, grid_y, grid_xy) ||",
                "        !multiply_dimension(grid_xy, grid_z, grid) ||",
                "        !multiply_dimension(block_x, block_y, block_xy) ||",
                "        !multiply_dimension(block_xy, block_z, block_size) ||",
                "        grid > 0xffffffffULL || block_size > 0xffffffffULL)",
                "        return 1;",
            ])
        else:
            if native_grid:
                source.extend([
                    "    if (!context || grid == 0 || grid > 0xffffffffULL)",
                    "        return 1;",
                ])
            else:
                source.extend([
                    "    if (!context || grid > 0xffffffffULL)",
                    "        return 1;",
                ])
            if execution != "straight_line":
                source.extend([
                    "    if (block_size == 0 || block_size > 0xffffffffULL)",
                    "        return 1;",
                ])
        if not native_grid:
            source.append("    for (std::uint64_t block = 0; block < grid; ++block) {")
        initializers = []
        for parameter in data:
            if parameter["kind"] == "memref":
                initializers.append("descriptor(" + parameter["name"] + ", " +
                                    parameter["name"] + "_count)")
            else:
                initializers.append("static_cast<" + SCALAR_TYPES[parameter["type"]] + ">(" +
                                    parameter["name"] + ")")
        for parameter in execution_parameters:
            kind = parameter["kind"]
            if kind == "block_size":
                initializers.append("block_size")
            elif kind == "grid_size":
                initializers.append("grid_x" if three_d else "grid")
            elif kind in ("grid_size_y", "grid_size_z", "block_size_x", "block_size_y", "block_size_z"):
                initializers.append({"grid_size_y": "grid_y", "grid_size_z": "grid_z",
                                     "block_size_x": "block_x", "block_size_y": "block_y",
                                     "block_size_z": "block_z"}[kind])
            else:
                initializers.append("block")
        indent = "    " if native_grid else "        "
        source.append(indent + "SuperParam" + name + " param{" + ", ".join(initializers) + "};")
        if native_grid:
            source.extend([
                "    constexpr std::uint64_t workers = 40;",
                "    auto status = rtKernelLaunch(\"" + name + "\", workers, &param, sizeof(param),",
                "        nullptr, context->stream);",
                "    if (status != RT_ERROR_NONE)",
                "        return static_cast<int>(status);",
            ])
        else:
            source.extend([
                "        auto status = rtKernelLaunch(\"" + name + "\", 1, &param, sizeof(param),",
                "            nullptr, context->stream);",
                "        if (status != RT_ERROR_NONE)",
                "            return static_cast<int>(status);",
                "    }",
            ])
        source.extend([
            "    return 0;",
            "}",
            "",
        ])
        if three_d:
            forwarded = ["context"]
            for parameter in data:
                forwarded.append(parameter["name"])
                if parameter["kind"] == "memref":
                    forwarded.append(parameter["name"] + "_count")
            forwarded += ["grid", "1", "1", "block_size", "1", "1"]
            source.extend([
                declaration,
                "{",
                "    return SuperLaunch" + name + "3D(" + ", ".join(forwarded) + ");",
                "}",
                "",
            ])

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    header_path = output_directory / "super_launcher.h"
    source_path = output_directory / "super_launcher.cpp"
    header_path.write_text("\n".join(header))
    source_path.write_text("\n".join(source))
    return header_path, source_path


def main():
    parser = argparse.ArgumentParser(description="Generate typed Ascend host bindings from kernel ABI JSON")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        paths = generate_bindings(json.loads(args.manifest.read_text()), args.output)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, "host binding generation failed: " + str(error) + "\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
