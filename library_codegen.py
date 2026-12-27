#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

from source_abi import named_signature


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("library migration spec must be a JSON object")
    name = spec.get("name")
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_]\w*", name) is None:
        raise ValueError("library API name must be a global C++ identifier")
    kernel = spec.get("kernel")
    if not isinstance(kernel, str) or re.fullmatch(r"[A-Za-z_]\w*", kernel) is None:
        raise ValueError("kernel symbol must be a C++ identifier")
    if not isinstance(spec.get("parameters"), list) or not spec["parameters"]:
        raise ValueError("library parameter mapping must not be empty")
    for parameter in spec["parameters"]:
        if not isinstance(parameter, dict):
            raise ValueError("each mapped parameter must be an object")
        if re.fullmatch(r"[A-Za-z_]\w*", parameter.get("name", "")) is None:
            raise ValueError("invalid mapped parameter name")
        if parameter.get("role") not in ("input", "output", "inout", "scalar"):
            raise ValueError("unsupported mapped parameter role")
        if parameter["role"] != "scalar":
            count = parameter.get("count")
            if not isinstance(count, str) or not count.strip() or any(c in count for c in ";{}\n"):
                raise ValueError("buffer count must be a single C++ expression")
    if not isinstance(spec.get("grid"), str) or not spec["grid"].strip():
        raise ValueError("a logical grid expression is required")
    if not isinstance(spec.get("block_size"), int) or spec["block_size"] <= 0:
        raise ValueError("block_size must be a positive integer")


def api_specs(spec):
    if not isinstance(spec, dict):
        raise ValueError("library migration spec must be a JSON object")
    if "apis" not in spec:
        validate_spec(spec)
        return [spec]
    declarations = spec["apis"]
    if not isinstance(declarations, list) or not declarations:
        raise ValueError("apis must be a non-empty list of public API mappings")
    common = {key: value for key, value in spec.items() if key != "apis"}
    result = []
    for declaration in declarations:
        if not isinstance(declaration, dict):
            raise ValueError("each public API mapping must be an object")
        merged = dict(common)
        merged.update(declaration)
        merged.setdefault("backend_source", declaration.get("name", "") + "_backend.cpp")
        validate_spec(merged)
        result.append(merged)
    names = [api["name"] for api in result]
    backends = [api.get("backend_source") for api in result]
    if len(set(names)) != len(names) or len(set(backends)) != len(backends):
        raise ValueError("public API names and backend sources must be unique")
    return result


def pointer_base(source_type):
    if "*" not in source_type:
        raise ValueError("mapped buffer type is not a pointer: " + source_type)
    base = re.sub(r"\bconst\b", "", source_type).replace("*", "").strip()
    if not base:
        raise ValueError("buffer pointer has no element type")
    return base


def generate_library_backend(spec, public_signature):
    validate_spec(spec)
    if public_signature["return_type"] != "void":
        raise ValueError("only void public library functions are supported")
    mapped = spec["parameters"]
    source = public_signature["parameters"]
    if [parameter["name"] for parameter in mapped] != [parameter["name"] for parameter in source]:
        raise ValueError("mapped parameters must exactly cover the public API in declaration order")
    for parameter, original in zip(mapped, source):
        parameter["source_type"] = original["source_type"]
        if parameter["role"] != "scalar":
            parameter["element_type"] = pointer_base(original["source_type"])

    function_name = spec["name"]
    lines = [
        "#include \"" + Path(spec.get("public_header", "kernel.cuh")).name + "\"",
        "#include \"super_launcher.h\"",
        "#include <cstdint>",
        "#include <cstdlib>",
        "#include <limits>",
        "#include <stdexcept>",
        "#include <string>",
        "",
        "namespace {",
        "void check(int status, const char* operation)",
        "{",
        "    if (status != 0)",
        "        throw std::runtime_error(std::string(\"" + function_name + ": \") + operation +",
        "                                 \" failed with status \" + std::to_string(status));",
        "}",
        "",
        "std::size_t checked_bytes(std::uint64_t count, std::size_t element_size)",
        "{",
        "    if (element_size != 0 && count > std::numeric_limits<std::size_t>::max() / element_size)",
        "        throw std::length_error(\"" + function_name + ": buffer byte count overflows size_t\");",
        "    return static_cast<std::size_t>(count) * element_size;",
        "}",
        "",
        "struct ContextGuard {",
        "    SuperContext* context;",
        "    ~ContextGuard() { SuperClose(context); }",
        "};",
        "",
        "struct Buffer {",
        "    void* pointer = nullptr;",
        "    ~Buffer() { if (pointer) aclrtFree(pointer); }",
        "};",
        "} // namespace",
        "",
        "void " + function_name + "(" + ", ".join(
            parameter["source_type"] + " " + parameter["name"] for parameter in mapped) + ")",
        "{",
    ]
    for name in spec.get("non_negative", []):
        lines.append("    if (" + name + " < 0)")
        lines.append("        throw std::invalid_argument(\"" + function_name + ": " + name + " must be non-negative\");")
    zero_parameter = spec.get("zero_parameter")
    if zero_parameter:
        lines.extend(["    if (" + zero_parameter + " == 0)", "        return;"])
    lines.extend([
        "    const char* binary = std::getenv(\"SUPER_NVASCEND_BINARY\");",
        "    SuperContext* context = nullptr;",
        "    check(SuperOpen(binary ? binary : " + json.dumps(spec.get("binary", "kernel.o")) +
        ", " + str(spec.get("device", 0)) + ", &context), \"SuperOpen\");",
        "    ContextGuard contextGuard{context};",
        "",
    ])
    for parameter in mapped:
        if parameter["role"] == "scalar":
            continue
        name = parameter["name"]
        element_type = parameter["element_type"]
        count_expression = parameter["count"]
        lines.extend([
            "    const std::uint64_t count_" + name + " = static_cast<std::uint64_t>(" + count_expression + ");",
            "    " + element_type + "* device_" + name + " = nullptr;",
            "    Buffer buffer_" + name + ";",
            "    check(aclrtMalloc(&buffer_" + name + ".pointer, checked_bytes(count_" + name +
            ", sizeof(" + element_type + ")), ACL_MEM_MALLOC_HUGE_FIRST), \"aclrtMalloc " + name + "\");",
            "    device_" + name + " = static_cast<" + element_type + "*>(buffer_" + name + ".pointer);",
        ])
        if parameter["role"] in ("input", "inout"):
            lines.append("    check(aclrtMemcpy(device_" + name + ", checked_bytes(count_" + name +
                         ", sizeof(" + element_type + ")), " + name + ", checked_bytes(count_" + name +
                         ", sizeof(" + element_type + ")), ACL_MEMCPY_HOST_TO_DEVICE), \"upload " + name + "\");")
    arguments = []
    for parameter in mapped:
        if parameter["role"] == "scalar":
            arguments.append(parameter["name"])
        else:
            arguments.extend(["device_" + parameter["name"], "count_" + parameter["name"]])
    arguments.extend(["static_cast<std::uint64_t>(" + spec["grid"] + ")",
                      str(spec["block_size"])])
    lines.extend([
        "",
        "    check(SuperLaunch" + spec["kernel"] + "(" + ", ".join(["context"] + arguments) +
        "), \"kernel launch\");",
        "    check(aclrtSynchronizeStream(SuperStream(context)), \"stream synchronization\");",
    ])
    for parameter in mapped:
        if parameter["role"] not in ("output", "inout"):
            continue
        name = parameter["name"]
        lines.append("    check(aclrtMemcpy(" + name + ", checked_bytes(count_" + name +
                     ", sizeof(" + parameter["element_type"] + ")), device_" + name +
                     ", checked_bytes(count_" + name + ", sizeof(" + parameter["element_type"] +
                     ")), ACL_MEMCPY_DEVICE_TO_HOST), \"download " + name + "\");")
    lines.extend(["}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate a checked Ascend backend for a small CUDA library")
    parser.add_argument("spec", type=Path)
    parser.add_argument("--public-ast", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text())
        public_ast = json.loads(args.public_ast.read_text())
        signature = named_signature(public_ast, spec["name"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(generate_library_backend(spec, signature))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.exit(1, "library backend generation failed: " + str(error) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
