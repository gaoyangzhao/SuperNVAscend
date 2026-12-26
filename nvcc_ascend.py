#!/usr/bin/env python3
import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from ascend_migrate import RUNTIME_HELPERS, SOC_ARCH, sha


PARAM_STRUCT = r'''
struct alignas(16) PackedReductionParam {
    __gm__ uint64_t* input;
    __gm__ uint64_t* output;
    uint64_t nPacks;
};
'''

EXPORT_METADATA = r'''
#define EXPORT_AIV_META_INFO(kernel_name)                            \
    static const struct FunLevelKType kernel_name##_kernel_type_section \
        __attribute__((used, section(".ascend.meta." #kernel_name)))  \
        = {{F_TYPE_KTYPE, sizeof(unsigned int), K_TYPE_AIV}}
'''


class PTXError(ValueError):
    def __init__(self, line, message):
        self.line = line
        self.message = message
        super().__init__("PTX line {}: {}".format(line, message))


def split_operands(text):
    operands = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
        elif char == "," and depth == 0:
            operands.append(text[start:index].strip())
            start = index + 1
    if depth != 0:
        raise ValueError("unbalanced operands")
    operands.append(text[start:].strip())
    return operands


def symbol(token):
    token = token.strip()
    if re.fullmatch(r"-?\d+", token):
        return token
    if re.fullmatch(r"%[A-Za-z_]\w*", token):
        return token[1:]
    raise ValueError("unsupported operand: {}".format(token))


def label(token):
    if re.fullmatch(r"\$?[A-Za-z_]\w*", token) is None:
        raise ValueError("unsupported label: {}".format(token))
    return "L_" + token.lstrip("$")


class PTXLowerer:
    def __init__(self):
        self.registers = {}
        self.used_registers = set()

    def value(self, token):
        result = symbol(token)
        if token.strip().startswith("%"):
            name = result
            if name not in self.registers:
                raise ValueError("undeclared register: %{}".format(name))
            self.used_registers.add(name)
        return result

    def parse_registers(self, line):
        match = re.fullmatch(r"\.reg\s+\.(pred|b16|b32|b64)\s+%([A-Za-z_]\w*)(?:<(\d+)>)?;", line)
        if match is None:
            raise ValueError("unsupported register declaration")
        kind, prefix, count = match.groups()
        count = int(count or 2)
        cpp_type = {"pred": "bool", "b16": "uint16_t", "b32": "uint32_t", "b64": "uint64_t"}[kind]
        for index in range(1, count):
            self.registers[prefix + str(index)] = cpp_type

    def lower_instruction(self, instruction):
        predicate = None
        negate = False
        predicated = re.match(r"@(!?)(%[A-Za-z_]\w*)\s+(.+)$", instruction)
        if predicated:
            negate = predicated.group(1) == "!"
            predicate = self.value(predicated.group(2))
            instruction = predicated.group(3)
        if not instruction.endswith(";"):
            raise ValueError("PTX instruction must end with a semicolon")
        instruction = instruction[:-1].strip()
        opcode, _, operand_text = instruction.partition(" ")
        operands = split_operands(operand_text) if operand_text else []

        if opcode == "bra":
            if len(operands) != 1:
                raise ValueError("malformed branch")
            statement = "goto {};".format(label(operands[0]))
            if predicate is not None:
                condition = "!" + predicate if negate else predicate
                statement = "if ({}) {}".format(condition, statement)
            return statement
        if predicate is not None:
            raise ValueError("only predicated branches are supported")
        if opcode == "ret":
            return "return;"
        if opcode.startswith("ld.param."):
            if len(operands) != 2:
                raise ValueError("malformed parameter load")
            destination = self.value(operands[0])
            address = re.fullmatch(r"\[([A-Za-z_]\w+)(?:\+(\d+))?\]", operands[1])
            if address is None or not address.group(1).endswith("_param_0"):
                raise ValueError("unsupported parameter address")
            offset = int(address.group(2) or 0)
            fields = {
                0: "reinterpret_cast<uint64_t>(param.input)",
                8: "reinterpret_cast<uint64_t>(param.output)",
                16: "param.nPacks",
            }
            if opcode != "ld.param.u64" or offset not in fields:
                raise ValueError("unsupported PackedReductionParam field at offset {}".format(offset))
            return "{} = {};".format(destination, fields[offset])

        scalar_loads = {
            "ld.volatile.global.u64": "loadVolatileGlobalU64",
            "ld.volatile.global.b64": "loadVolatileGlobalU64",
            "ld.relaxed.gpu.global.u64": "loadGlobalU64",
            "ld.global.u64": "loadGlobalU64",
            "ld.global.b64": "loadGlobalU64",
        }
        if opcode in scalar_loads:
            if len(operands) != 2:
                raise ValueError("malformed scalar global load")
            address = re.fullmatch(r"\[(.*)\]", operands[1])
            if address is None:
                raise ValueError("global load requires a register address")
            return "{} = {}({});".format(
                self.value(operands[0]), scalar_loads[opcode], self.value(address.group(1)))

        vector_loads = {
            "ld.volatile.global.v2.u64": "loadVolatileGlobalV2U64",
            "ld.volatile.global.v2.b64": "loadVolatileGlobalV2U64",
            "ld.relaxed.gpu.global.v2.u64": "loadGlobalV2U64",
            "ld.global.v2.u64": "loadGlobalV2U64",
            "ld.global.v2.b64": "loadGlobalV2U64",
        }
        if opcode in vector_loads:
            if len(operands) != 2:
                raise ValueError("malformed vector global load")
            destinations = re.fullmatch(r"\{\s*(%\w+)\s*,\s*(%\w+)\s*\}", operands[0])
            address = re.fullmatch(r"\[(.*)\]", operands[1])
            if destinations is None or address is None:
                raise ValueError("unsupported vector global load layout")
            return "{}({}, &({}), &({}));".format(
                vector_loads[opcode], self.value(address.group(1)),
                self.value(destinations.group(1)), self.value(destinations.group(2)))

        scalar_stores = {
            "st.volatile.global.u64": "storeGlobalU64",
            "st.volatile.global.b64": "storeGlobalU64",
            "st.relaxed.gpu.global.u64": "storeGlobalU64",
            "st.global.u64": "storeGlobalU64",
            "st.global.b64": "storeGlobalU64",
        }
        if opcode in scalar_stores:
            if len(operands) != 2:
                raise ValueError("malformed scalar global store")
            address = re.fullmatch(r"\[(.*)\]", operands[0])
            if address is None:
                raise ValueError("global store requires a register address")
            return "{}({}, {});".format(
                scalar_stores[opcode], self.value(address.group(1)), self.value(operands[1]))

        vector_stores = {
            "st.volatile.global.v2.u64": "storeGlobalV2U64",
            "st.volatile.global.v2.b64": "storeGlobalV2U64",
            "st.relaxed.gpu.global.v2.u64": "storeGlobalV2U64",
            "st.global.v2.u64": "storeGlobalV2U64",
            "st.global.v2.b64": "storeGlobalV2U64",
        }
        if opcode in vector_stores:
            if len(operands) != 2:
                raise ValueError("malformed vector global store")
            address = re.fullmatch(r"\[(.*)\]", operands[0])
            values = re.fullmatch(r"\{\s*(%\w+)\s*,\s*(%\w+)\s*\}", operands[1])
            if address is None or values is None:
                raise ValueError("unsupported vector global store layout")
            return "{}({}, {}, {});".format(
                vector_stores[opcode], self.value(address.group(1)),
                self.value(values.group(1)), self.value(values.group(2)))

        if opcode.startswith("mov."):
            if len(operands) != 2:
                raise ValueError("malformed move")
            return "{} = {};".format(self.value(operands[0]), self.value(operands[1]))
        if opcode.startswith("neg."):
            if len(operands) != 2:
                raise ValueError("malformed negation")
            return "{} = -({});".format(self.value(operands[0]), self.value(operands[1]))

        binary = re.fullmatch(r"(add|sub|and|shl)\.(?:u64|s64|b64)", opcode)
        if binary:
            if len(operands) != 3:
                raise ValueError("malformed binary operation")
            operator = {"add": "+", "sub": "-", "and": "&", "shl": "<<"}[binary.group(1)]
            return "{} = {} {} {};".format(
                self.value(operands[0]), self.value(operands[1]), operator, self.value(operands[2]))

        comparison = re.fullmatch(r"setp\.(eq|ne|lt|le|gt|ge)\.(u64|s64|b64)", opcode)
        if comparison:
            if len(operands) != 3:
                raise ValueError("malformed comparison")
            left = self.value(operands[1])
            right = self.value(operands[2])
            if comparison.group(2) == "s64":
                left = "static_cast<int64_t>({})".format(left)
                right = "static_cast<int64_t>({})".format(right)
            operator = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[comparison.group(1)]
            return "{} = {} {} {};".format(self.value(operands[0]), left, operator, right)
        raise ValueError("unsupported PTX instruction: {}".format(opcode))

    def lower(self, source, kernel_name):
        header = re.search(
            r"\.visible\s+\.entry\s+" + re.escape(kernel_name) + r"\s*\((.*?)\)\s*\{", source, re.S)
        if header is None:
            raise PTXError(0, "entry {} was not found".format(kernel_name))
        parameters = re.findall(r"\.param\s+\.align\s+\d+\s+\.b8\s+([A-Za-z_]\w*)\[(\d+)\]", header.group(1))
        if len(parameters) != 1 or not parameters[0][0].endswith("_param_0"):
            raise PTXError(0, "the demo requires one PackedReductionParam kernel argument")
        body_start = header.end()
        body_end = source.rfind("}")
        if body_end < body_start:
            raise PTXError(0, "unterminated kernel body")
        body = source[body_start:body_end]
        statements = []
        for offset, raw_line in enumerate(body.splitlines()):
            line_number = source[:body_start].count("\n") + offset + 1
            line = raw_line.split("//", 1)[0].strip()
            if not line or line == '.pragma "nounroll";':
                continue
            try:
                if line.startswith(".reg"):
                    self.parse_registers(line)
                elif re.fullmatch(r"\$?[A-Za-z_]\w*:", line):
                    statements.append(label(line[:-1]) + ":;")
                elif line.startswith("."):
                    raise ValueError("unsupported PTX directive")
                else:
                    statements.append(self.lower_instruction(line))
            except ValueError as error:
                raise PTXError(line_number, str(error)) from error
        declarations = []
        for name in sorted(self.used_registers):
            cpp_type = self.registers[name]
            initial = "false" if cpp_type == "bool" else "0"
            declarations.append("    {} {} = {};".format(cpp_type, name, initial))
        return "\n".join(declarations + ["    " + statement for statement in statements])


def render_kernel(source, kernel_name):
    body = PTXLowerer().lower(source, kernel_name)
    return """#include \"kernel_operator.h\"
#include \"ascend_migration_runtime.h\"
{param}
extern \"C\" __global__ __aicore__ void {name}(PackedReductionParam param)
{{
{body}
}}
{metadata}
EXPORT_AIV_META_INFO({name});
""".format(param=PARAM_STRUCT, name=kernel_name, body=body, metadata=EXPORT_METADATA)


def deploy(output, remote, remote_dir, kernel_stem, run=True, run_arguments="", make_target="all"):
    remote_files = []
    remote_directories = {remote_dir}
    for path in output.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(output).as_posix()
        remote_path = "{}/{}".format(remote_dir.rstrip("/"), relative)
        remote_files.append((path, remote_path))
        remote_directories.add(remote_path.rsplit("/", 1)[0])
    mkdir = "mkdir -p " + " ".join(shlex.quote(path) for path in sorted(remote_directories))
    subprocess.run(["ssh", remote, mkdir], check=True)
    for local_path, remote_path in remote_files:
        subprocess.run(["scp", str(local_path), "{}:{}".format(remote, shlex.quote(remote_path))], check=True)
    command = "cd {} && . /usr/local/Ascend/cann/set_env.sh && make {}".format(
        shlex.quote(remote_dir), shlex.quote(make_target))
    if run:
        command += " && cd build && ./{}_host".format(kernel_stem)
        if run_arguments:
            command += " " + shlex.quote(run_arguments)
    process = subprocess.run(["ssh", remote, command], text=True, capture_output=True)
    print(process.stdout, end="")
    print(process.stderr, end="", file=sys.stderr)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, process.args,
                                            process.stdout, process.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Compile CUDA with nvcc, lower its PTX, and build the result with the Ascend BiSheng backend")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("nvcc_ascend_output"))
    parser.add_argument("--nvcc", type=Path)
    parser.add_argument("--kernel", default="PackedReductionKernel")
    parser.add_argument("--soc", choices=sorted(SOC_ARCH), default="Ascend910B3")
    parser.add_argument("--remote")
    parser.add_argument("--remote-dir", default="/tmp/nvcc_ascend")
    args = parser.parse_args()

    nvcc = args.nvcc or Path(__file__).parent / ".nvcc" / "bin" / "nvcc"
    if not nvcc.is_file():
        nvcc = shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file():
        print("nvcc was not found; use --nvcc or install the project-local CUDA frontend", file=sys.stderr)
        sys.exit(2)
    version_process = subprocess.run([str(nvcc), "--version"], text=True, capture_output=True)
    version_match = re.search(r"release\s+([0-9.]+)", version_process.stdout)
    frontend_version = version_match.group(1) if version_match else "unknown"
    kernel_stem = args.input.stem
    if re.fullmatch(r"[A-Za-z_]\w*", kernel_stem) is None:
        print("input filename stem must be a C++ identifier", file=sys.stderr)
        sys.exit(2)

    frontend_dir = args.output / "frontend"
    frontend_dir.mkdir(parents=True, exist_ok=True)
    ptx_path = frontend_dir / (kernel_stem + ".ptx")
    nvcc_command = [
        str(nvcc), "-ptx", "-O3", "-std=c++14", "-arch=compute_70",
        str(args.input.resolve()), "-o", str(ptx_path.resolve()),
    ]
    frontend = subprocess.run(nvcc_command, text=True, capture_output=True)
    if frontend.returncode:
        print(frontend.stderr, file=sys.stderr)
        sys.exit(frontend.returncode)
    ptx = ptx_path.read_text()
    try:
        kernel = render_kernel(ptx, args.kernel)
    except PTXError as error:
        report = {
            "status": "blocked",
            "frontend": "nvcc",
            "backend": "bisheng",
            "findings": [{"line": error.line, "reason": error.message}],
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), file=sys.stderr)
        sys.exit(1)

    for directory in ["kernel", "host", "tests", "build"]:
        (args.output / directory).mkdir(exist_ok=True)
    (args.output / "kernel" / (kernel_stem + ".asc")).write_text(kernel)
    (args.output / "kernel" / "ascend_migration_runtime.h").write_text(RUNTIME_HELPERS)
    replacements = {"{{ARCH}}": SOC_ARCH[args.soc], "{{KERNEL_STEM}}": kernel_stem}
    template_dir = Path(__file__).parent / "templates"
    for template_name, destination in [
        ("Makefile.tmpl", args.output / "Makefile"),
        ("host_main.cpp.tmpl", args.output / "host" / "main.cpp"),
        ("cpu_reference.cpp.tmpl", args.output / "tests" / "cpu_reference.cpp"),
    ]:
        rendered = (template_dir / template_name).read_text()
        for marker, value in replacements.items():
            rendered = rendered.replace(marker, value)
        destination.write_text(rendered)
    report = {
        "status": "ready",
        "frontend": "nvcc",
        "frontend_version": frontend_version,
        "frontend_command": nvcc_command,
        "backend": "bisheng -x cce",
        "soc": args.soc,
        "arch": SOC_ARCH[args.soc],
        "input_sha256": sha(args.input.read_bytes()),
        "ptx_sha256": sha(ptx.encode()),
        "kernel_sha256": sha(kernel.encode()),
        "findings": [],
    }
    report_path = args.output / "migration_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if args.remote:
        deploy(args.output, args.remote, args.remote_dir, kernel_stem)
        report["status"] = "verified"
        report["remote_build_and_run"] = "passed"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        remote_report = "{}/migration_report.json".format(args.remote_dir.rstrip("/"))
        subprocess.run(["scp", str(report_path), "{}:{}".format(args.remote, shlex.quote(remote_report))], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
