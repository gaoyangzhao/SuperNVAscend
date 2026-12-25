#!/usr/bin/env python3
import argparse
import ast
import hashlib
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

VERSION = "0.1.0"
SOC_ARCH = {"Ascend910B3": "dav-c220", "Ascend950": "dav-c310-vec"}
UNSUPPORTED_PATTERNS = [
    (re.compile(r"\basm\b"), "inline assembly requires a verified PTX mapping"),
    (re.compile(r"__shfl\w*"), "warp shuffle requires an Ascend-specific reduction implementation"),
    (re.compile(r"__ballot\w*|__any_sync|__all_sync|__syncwarp"), "warp vote/synchronization requires backend-specific design"),
    (re.compile(r"multimem\."), "multimem instructions have no verified mapping"),
    (re.compile(r"fence\.acq_rel|ld\.acquire|st\.release|membar"), "memory ordering requires explicit fence review"),
    (re.compile(r"__nv_fp8|__CUDA_FP8_TYPES_EXIST__"), "FP8 types require a dedicated numeric implementation"),
    (re.compile(r"__funnelshift|__byte_perm"), "bit permute/shift requires a scalar helper implementation"),
    (re.compile(r"__cvta|cvta_to_shared|cvta_from_shared"), "shared address conversion requires explicit memory-space handling"),
    (re.compile(r"atomicAdd|atomicCAS|__ldg"), "atomic or cached-load intrinsic requires an Ascend-specific mapping"),
    (re.compile(r"__CUDA_ARCH__"), "CUDA architecture conditionals must be replaced by reviewed NPU feature checks"),
    (re.compile(r"\b(?:threadIdx|blockIdx|blockDim|gridDim|__syncthreads|__shared__)\b"), "CUDA thread/block mapping requires an Ascend-specific execution design"),
    (re.compile(r"\bcooperative_groups\b|__launch_bounds__"), "CUDA execution configuration requires explicit Ascend mapping"),
    (re.compile(r"[<\"](?:cuda_runtime|cuda)\.h[>\"]"), "CUDA headers are not available in the Ascend kernel compilation path"),
]

HOST_REPLACEMENTS = [
    ("cudaMemcpyAsync", "aclrtMemcpyAsync"),
    ("cudaStreamCreate", "aclrtCreateStream"),
    ("cudaStreamDestroy", "aclrtDestroyStream"),
    ("cudaDeviceSynchronize", "aclrtSynchronizeDevice"),
    ("cudaSetDevice", "aclrtSetDevice"),
    ("cudaGetDeviceCount", "aclrtGetDeviceCount"),
    ("cudaMallocHost", "aclrtMallocHost"),
    ("cudaMalloc", "aclrtMalloc"),
    ("cudaFreeHost", "aclrtFreeHost"),
    ("cudaFree", "aclrtFree"),
    ("cudaMemcpy", "aclrtMemcpy"),
    ("cudaError_t", "aclError"),
    ("cudaSuccess", "ACL_SUCCESS"),
    ("cudaMemcpyDeviceToHost", "ACL_MEMCPY_DEVICE_TO_HOST"),
    ("cudaMemcpyHostToDevice", "ACL_MEMCPY_HOST_TO_DEVICE"),
]

SCALAR_LOADS = {
    "ld.volatile.global.u64": "loadVolatileGlobalU64",
    "ld.volatile.global.b64": "loadVolatileGlobalU64",
    "ld.relaxed.gpu.global.u64": "loadGlobalU64",
    "ld.relaxed.gpu.global.b64": "loadGlobalU64",
    "ld.global.u64": "loadGlobalU64",
    "ld.global.b64": "loadGlobalU64",
    "ld.global.nc.u64": "loadGlobalU64",
    "ld.global.nc.b64": "loadGlobalU64",
}
SCALAR_STORES = {
    "st.volatile.global.u64": "storeGlobalU64",
    "st.volatile.global.b64": "storeGlobalU64",
    "st.relaxed.gpu.global.u64": "storeGlobalU64",
    "st.relaxed.gpu.global.b64": "storeGlobalU64",
    "st.global.u64": "storeGlobalU64",
    "st.global.b64": "storeGlobalU64",
}
VECTOR_LOADS = {
    "ld.volatile.global.v2.u64": "loadVolatileGlobalV2U64",
    "ld.volatile.global.v2.b64": "loadVolatileGlobalV2U64",
    "ld.relaxed.gpu.global.v2.u64": "loadGlobalV2U64",
    "ld.relaxed.gpu.global.v2.b64": "loadGlobalV2U64",
    "ld.global.v2.u64": "loadGlobalV2U64",
    "ld.global.v2.b64": "loadGlobalV2U64",
}
VECTOR_STORES = {
    "st.volatile.global.v2.u64": "storeGlobalV2U64",
    "st.volatile.global.v2.b64": "storeGlobalV2U64",
    "st.relaxed.gpu.global.v2.u64": "storeGlobalV2U64",
    "st.relaxed.gpu.global.v2.b64": "storeGlobalV2U64",
    "st.global.v2.u64": "storeGlobalV2U64",
    "st.global.v2.b64": "storeGlobalV2U64",
}
RUNTIME_HELPERS = r'''
#ifndef ASCEND_MIGRATION_RUNTIME_H
#define ASCEND_MIGRATION_RUNTIME_H
#define __aicore__ [aicore]
#include <cstdint>

__aicore__ inline uint64_t loadVolatileGlobalU64(const __gm__ uint64_t* ptr) {
    const volatile __gm__ uint64_t* source = ptr;
    return *source;
}
__aicore__ inline uint64_t loadVolatileGlobalU64(uintptr_t address) {
    return loadVolatileGlobalU64(reinterpret_cast<const __gm__ uint64_t*>(address));
}
__aicore__ inline uint64_t loadGlobalU64(const __gm__ uint64_t* ptr) { return *ptr; }
__aicore__ inline uint64_t loadGlobalU64(uintptr_t address) {
    return loadGlobalU64(reinterpret_cast<const __gm__ uint64_t*>(address));
}
__aicore__ inline void storeGlobalU64(__gm__ uint64_t* ptr, uint64_t value) {
    volatile __gm__ uint64_t* destination = ptr;
    *destination = value;
}
__aicore__ inline void storeGlobalU64(uintptr_t address, uint64_t value) {
    storeGlobalU64(reinterpret_cast<__gm__ uint64_t*>(address), value);
}
__aicore__ inline void loadVolatileGlobalV2U64(const __gm__ uint64_t* ptr, uint64_t* v0, uint64_t* v1) {
    const volatile __gm__ uint64_t* source = ptr;
    *v0 = *source;
    *v1 = *(source + 1);
}
__aicore__ inline void loadVolatileGlobalV2U64(uintptr_t address, uint64_t* v0, uint64_t* v1) {
    loadVolatileGlobalV2U64(reinterpret_cast<const __gm__ uint64_t*>(address), v0, v1);
}
__aicore__ inline void loadGlobalV2U64(const __gm__ uint64_t* ptr, uint64_t* v0, uint64_t* v1) {
    *v0 = *ptr;
    *v1 = *(ptr + 1);
}
__aicore__ inline void loadGlobalV2U64(uintptr_t address, uint64_t* v0, uint64_t* v1) {
    loadGlobalV2U64(reinterpret_cast<const __gm__ uint64_t*>(address), v0, v1);
}
__aicore__ inline void storeGlobalV2U64(__gm__ uint64_t* ptr, uint64_t v0, uint64_t v1) {
    volatile __gm__ uint64_t* destination = ptr;
    *destination = v0;
    *(destination + 1) = v1;
}
__aicore__ inline void storeGlobalV2U64(uintptr_t address, uint64_t v0, uint64_t v1) {
    storeGlobalV2U64(reinterpret_cast<__gm__ uint64_t*>(address), v0, v1);
}
#endif
'''


def iter_asm_calls(source):
    for marker in re.finditer(r"asm\s+volatile\s*\(\s*", source):
        depth = 1
        index = marker.end()
        quote = None
        escaped = False
        while index < len(source) and depth:
            char = source[index]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in ("\"", "'"):
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            index += 1
        if depth == 0:
            yield marker.start(), index, source[marker.end():index - 1]


def split_asm_groups(inner):
    groups = []
    start = 0
    depth = 0
    quote = None
    escaped = False
    for index, char in enumerate(inner):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in ("\"", "'"):
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ":" and depth == 0:
            groups.append(inner[start:index])
            start = index + 1
    if quote or depth != 0:
        raise ValueError("unbalanced inline PTX constraints")
    groups.append(inner[start:])
    return groups


def matching_paren(source, start):
    depth = 0
    quote = None
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in ("\"", "'"):
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def matching_brace(source, start):
    depth = 0
    quote = None
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in ("\"", "'"):
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def annotate_global_device_parameters(source):
    replacements = []
    pointer = re.compile(r"\b(?P<const>const\s+)?(?P<type>u?int(?:8|16|32|64)_t|void)\s*\*")
    for marker in re.finditer(r"\b__device__\b", source):
        parameters_start = source.find("(", marker.end())
        if parameters_start < 0:
            continue
        parameters_end = matching_paren(source, parameters_start)
        if parameters_end is None:
            continue
        body_start = parameters_end
        while body_start < len(source) and source[body_start].isspace():
            body_start += 1
        if body_start >= len(source) or source[body_start] != "{":
            continue
        body_end = matching_brace(source, body_start)
        if body_end is None or re.search(r"asm\s+volatile\s*\([^;]*\.global\.", source[body_start:body_end], re.S) is None:
            continue
        parameters = source[parameters_start + 1:parameters_end - 1]

        def add_global(match):
            if re.search(r"__gm__\s+$", parameters[:match.start()]):
                return match.group(0)
            return "{}__gm__ {}*".format(match.group("const") or "", match.group("type"))

        annotated = pointer.sub(add_global, parameters)
        if annotated != parameters:
            replacements.append((parameters_start + 1, parameters_end - 1, annotated))
    for start, end, replacement in reversed(replacements):
        source = source[:start] + replacement + source[end:]
    return source


def parse_constraint_group(group):
    operands = []
    cursor = 0
    pattern = re.compile(r"(\"(?:[^\"\\]|\\.)*\")\s*\(")
    while cursor < len(group):
        match = pattern.search(group, cursor)
        if match is None:
            if group[cursor:].strip(" \t\r\n,"):
                raise ValueError("cannot parse inline PTX constraint group")
            break
        if group[cursor:match.start()].strip(" \t\r\n,"):
            raise ValueError("cannot parse inline PTX constraint group")
        end = matching_paren(group, match.end() - 1)
        if end is None:
            raise ValueError("unbalanced inline PTX operand")
        constraint = ast.literal_eval(match.group(1))
        expression = group[match.end():end - 1].strip()
        if not expression:
            raise ValueError("empty inline PTX operand")
        operands.append(AsmOperand(constraint, expression))
        cursor = end
    return operands


@dataclass
class AsmOperand:
    constraint: str
    expression: str


@dataclass
class Finding:
    line: int
    construct: str
    reason: str


class Migrator:
    def __init__(self):
        self.findings = []
        self.uses_runtime_helpers = False

    @staticmethod
    def operand(operands, index, constraint):
        if index >= len(operands):
            raise ValueError("PTX operand %{} has no matching C++ expression".format(index))
        operand = operands[index]
        if operand.constraint.replace(" ", "") != constraint:
            raise ValueError("PTX operand %{} requires constraint {} but has {}".format(
                index, constraint, operand.constraint))
        return operand.expression

    @staticmethod
    def global_address(expression):
        match = re.match(r"\s*cvta_to_global\s*\(", expression)
        if match and matching_paren(expression, match.end() - 1) == len(expression):
            return expression[match.end():-1].strip()
        return expression

    def replace_asm(self, start, end, inner):
        instruction = ""
        try:
            groups = split_asm_groups(inner)
            if len(groups) > 4:
                raise ValueError("asm goto is not supported")
            assembly = ast.literal_eval(groups[0].strip())
            if not isinstance(assembly, str):
                raise ValueError("inline PTX must be a string literal")
            statements = [statement.strip() for statement in assembly.split(";") if statement.strip()]
            if len(statements) != 1:
                raise ValueError("only one PTX instruction per asm block is supported")
            instruction = " ".join(statements[0].split())
            opcode, _, body = instruction.partition(" ")
            operands = []
            for group in groups[1:3]:
                operands.extend(parse_constraint_group(group))

            if opcode in SCALAR_LOADS:
                match = re.fullmatch(r"%(\d+)\s*,\s*\[\s*%(\d+)\s*\]", body)
                if match is None:
                    raise ValueError("unsupported scalar-load PTX operand layout")
                destination = self.operand(operands, int(match.group(1)), "=l")
                address = self.operand(operands, int(match.group(2)), "l")
                replacement = "{} = {}({})".format(
                    destination, SCALAR_LOADS[opcode], self.global_address(address))
            elif opcode in SCALAR_STORES:
                match = re.fullmatch(r"\[\s*%(\d+)\s*\]\s*,\s*%(\d+)", body)
                if match is None:
                    raise ValueError("unsupported scalar-store PTX operand layout")
                address = self.operand(operands, int(match.group(1)), "l")
                value = self.operand(operands, int(match.group(2)), "l")
                replacement = "{}({}, {})".format(
                    SCALAR_STORES[opcode], self.global_address(address), value)
            elif opcode in VECTOR_LOADS:
                match = re.fullmatch(
                    r"\{\s*%(\d+)\s*,\s*%(\d+)\s*\}\s*,\s*\[\s*%(\d+)\s*\]", body)
                if match is None:
                    raise ValueError("unsupported vector-load PTX operand layout")
                v0 = self.operand(operands, int(match.group(1)), "=l")
                v1 = self.operand(operands, int(match.group(2)), "=l")
                address = self.operand(operands, int(match.group(3)), "l")
                replacement = "{}({}, &({}), &({}))".format(
                    VECTOR_LOADS[opcode], self.global_address(address), v0, v1)
            elif opcode in VECTOR_STORES:
                match = re.fullmatch(
                    r"\[\s*%(\d+)\s*\]\s*,\s*\{\s*%(\d+)\s*,\s*%(\d+)\s*\}", body)
                if match is None:
                    raise ValueError("unsupported vector-store PTX operand layout")
                address = self.operand(operands, int(match.group(1)), "l")
                v0 = self.operand(operands, int(match.group(2)), "l")
                v1 = self.operand(operands, int(match.group(3)), "l")
                replacement = "{}({}, {}, {})".format(
                    VECTOR_STORES[opcode], self.global_address(address), v0, v1)
            else:
                raise ValueError("unsupported inline PTX instruction: {}".format(opcode or "unknown"))
            self.uses_runtime_helpers = True
            return replacement
        except (ValueError, SyntaxError) as error:
            line = self.source[:start].count("\n") + 1
            self.findings.append(Finding(line, instruction or "asm volatile", str(error)))
            return self.source[start:end]

    def replace_asm_blocks(self, source):
        chunks = []
        last = 0
        for start, end, inner in iter_asm_calls(source):
            chunks.append(source[last:start])
            chunks.append(self.replace_asm(start, end, inner))
            last = end
        chunks.append(source[last:])
        return "".join(chunks)

    def process(self, source):
        source = annotate_global_device_parameters(source)
        self.source = source
        output = self.replace_asm_blocks(source)
        output = re.sub(r"\b__global__\b(?!\s*__aicore__)", "__global__ __aicore__", output)
        output = re.sub(r"\b__device__\b", "__aicore__ inline", output)
        output = re.sub(r"\b__forceinline__\b", "inline", output)
        output = re.sub(r"\binline\s+__aicore__\s+inline\b", "inline __aicore__", output)
        output = re.sub(r"\binline\s+inline\b", "inline", output)
        for old, new in HOST_REPLACEMENTS:
            output = re.sub(r"\b{}\b".format(re.escape(old)), new, output)
        for pattern, reason in UNSUPPORTED_PATTERNS:
            for match in pattern.finditer(output):
                line = output[:match.start()].count("\n") + 1
                self.findings.append(Finding(line, match.group(0), reason))
        unique_findings = []
        seen = set()
        for finding in self.findings:
            key = (finding.line, finding.construct, finding.reason)
            if key not in seen:
                seen.add(key)
                unique_findings.append(finding)
        self.findings = sorted(unique_findings, key=lambda item: item.line)
        prefix = "#include \"kernel_operator.h\"\n#define __aicore__ [aicore]\n"
        if self.uses_runtime_helpers:
            prefix += "#include \"ascend_migration_runtime.h\"\n"
        return prefix + output


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Rule-based migration of a verified CUDA C++/PTX subset to Ascend C",
        epilog="Supported PTX: scalar and v2 64-bit global load/store. "
               "The generated host harness and workload are specific to examples/packed_reduction.cu. "
               "Unsupported constructs produce findings and block migration.")
    parser.add_argument("command", choices=["analyze", "migrate"], help="inspect only or generate a project")
    parser.add_argument("input", type=Path, help="CUDA device source file")
    parser.add_argument("--output", type=Path, default=Path("ascend_migration"), help="generated project directory")
    parser.add_argument("--soc", choices=sorted(SOC_ARCH), default="Ascend910B3", help="target Ascend SoC")
    parser.add_argument("--remote", help="SSH host on which to build and run the demo")
    parser.add_argument("--remote-dir", default="/tmp/ascend_migration", help="remote project directory")
    args = parser.parse_args()
    source = args.input.read_text()
    migrator = Migrator()
    try:
        output = migrator.process(source)
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(2)
    report = {
        "tool_version": VERSION,
        "status": "blocked" if migrator.findings else "ready",
        "input": str(args.input),
        "input_sha256": sha(source.encode()),
        "output_sha256": sha(output.encode()),
        "soc": args.soc,
        "arch": SOC_ARCH[args.soc],
        "findings": [finding.__dict__ for finding in migrator.findings],
        "uses_runtime_helpers": migrator.uses_runtime_helpers,
    }
    if args.command == "analyze":
        print(json.dumps(report, indent=2))
        sys.exit(1 if migrator.findings else 0)
    args.output.mkdir(parents=True, exist_ok=True)
    if migrator.findings:
        (args.output / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), file=sys.stderr)
        print("migration stopped: resolve the reported constructs before building", file=sys.stderr)
        sys.exit(1)

    kernel_stem = args.input.stem
    if re.fullmatch(r"[A-Za-z_]\w*", kernel_stem) is None:
        print("input filename stem must be a C++ identifier for the demo build", file=sys.stderr)
        sys.exit(2)
    (args.output / "kernel").mkdir(exist_ok=True)
    (args.output / "host").mkdir(exist_ok=True)
    (args.output / "build").mkdir(exist_ok=True)
    (args.output / "tests").mkdir(exist_ok=True)
    (args.output / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "kernel" / (kernel_stem + ".asc")).write_text(output)
    (args.output / "kernel" / "ascend_migration_runtime.h").write_text(RUNTIME_HELPERS)
    template_dir = Path(__file__).parent / "templates"
    replacements = {
        "{{ARCH}}": SOC_ARCH[args.soc],
        "{{KERNEL_STEM}}": kernel_stem,
    }
    for template_name, destination in [
        ("Makefile.tmpl", args.output / "Makefile"),
        ("host_main.cpp.tmpl", args.output / "host" / "main.cpp"),
        ("cpu_reference.cpp.tmpl", args.output / "tests" / "cpu_reference.cpp"),
    ]:
        rendered = (template_dir / template_name).read_text()
        for marker, value in replacements.items():
            rendered = rendered.replace(marker, value)
        destination.write_text(rendered)
    if args.remote:
        remote_files = []
        remote_directories = {args.remote_dir}
        for path in args.output.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(args.output).as_posix()
            remote_path = "{}/{}".format(args.remote_dir.rstrip("/"), relative)
            remote_files.append((path, remote_path))
            remote_directories.add(remote_path.rsplit("/", 1)[0])
        mkdir = "mkdir -p " + " ".join(shlex.quote(path) for path in sorted(remote_directories))
        subprocess.run(["ssh", args.remote, mkdir], check=True)
        for local_path, remote_path in remote_files:
            subprocess.run(["scp", str(local_path), "{}:{}".format(args.remote, shlex.quote(remote_path))], check=True)
        command = "cd {} && . /usr/local/Ascend/cann/set_env.sh && make && cd build && ./{}_host".format(
            shlex.quote(args.remote_dir), kernel_stem)
        subprocess.run(["ssh", args.remote, command], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
