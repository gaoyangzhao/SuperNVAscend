#!/usr/bin/env python3
import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from ascend_migrate import sha
from nvcc_ascend import deploy


class LoweringError(ValueError):
    pass


def strip_comment(line):
    quote = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char in ("\"", "'"):
            if quote == char:
                quote = None
            elif quote is None:
                quote = char
        elif char == ";" and quote is None:
            return line[:index]
    return line


def result_name(line):
    match = re.match(r"\s*%(\d+)\s*=", line)
    return match.group(1) if match else None


def parse_phi(line, loop_name):
    match = re.match(
        r"\s*%(\d+)\s*=\s*phi\s+i64\s+"
        r"\[\s*(%\d+|-?\d+)\s*,\s*%(\d+)\s*\]\s*,\s*"
        r"\[\s*(%\d+|-?\d+)\s*,\s*%(\d+)\s*\]", line)
    if match is None:
        raise LoweringError("unsupported phi syntax: " + line)
    name, value0, pred0, value1, pred1 = match.groups()
    values = {pred0: value0, pred1: value1}
    if loop_name not in values:
        raise LoweringError("phi has no incoming value from the loop")
    initial = [value for pred, value in values.items() if pred != loop_name]
    if len(initial) != 1:
        raise LoweringError("phi must have one non-loop predecessor")
    return {"name": name, "initial": initial[0], "next": values[loop_name], "line": line}


class LLVMToHIVM:
    def parse_function(self, source, kernel_name):
        lines = source.splitlines()
        start = None
        for index, line in enumerate(lines):
            if line.startswith("define ") and "@" + kernel_name + "(" in line:
                start = index
                break
        if start is None:
            raise LoweringError("LLVM kernel definition not found: " + kernel_name)
        if "byval(%struct.PackedReductionParam)" not in lines[start] or "align 16" not in lines[start]:
            raise LoweringError("the verified ABI requires byval align-16 PackedReductionParam")
        blocks = {}
        current = "1"
        blocks[current] = []
        for raw in lines[start + 1:]:
            if raw.strip() == "}":
                return blocks
            line = strip_comment(raw).strip()
            if not line:
                continue
            label = re.fullmatch(r"(\d+):", line)
            if label:
                current = label.group(1)
                blocks[current] = []
            else:
                blocks[current].append(line)
        raise LoweringError("unterminated LLVM kernel")

    def lower(self, source, kernel_name="PackedReductionKernel"):
        if "%struct.PackedReductionParam = type { i64*, i64*, i64, [8 x i8] }" not in source:
            raise LoweringError("unexpected PackedReductionParam layout")
        blocks = self.parse_function(source, kernel_name)
        geps = {}
        params = {}
        for block_lines in blocks.values():
            for line in block_lines:
                gep = re.match(
                    r"%(\d+) = getelementptr inbounds %struct.PackedReductionParam, .*i32 ([012])", line)
                if gep:
                    geps[gep.group(1)] = int(gep.group(2))
                load = re.match(r"%(\d+) = load .*?%(\d+),", line)
                if load and load.group(2) in geps:
                    field = {0: "input", 1: "output", 2: "nPacks"}[geps[load.group(2)]]
                    params[field] = load.group(1)
        if set(params) != {"input", "output", "nPacks"}:
            raise LoweringError("could not recover input, output, and nPacks from LLVM IR")

        loop_candidates = []
        for name, lines in blocks.items():
            phi_lines = [line for line in lines if re.match(r"%\d+ = phi ", line)]
            self_branch = any(re.search(r"label %" + re.escape(name) + r"\b", line) and line.startswith("br i1") for line in lines)
            if len(phi_lines) == 3 and self_branch:
                loop_candidates.append(name)
        if len(loop_candidates) != 1:
            raise LoweringError("expected one three-phi reduction loop")
        loop_name = loop_candidates[0]
        loop = blocks[loop_name]
        phi_lines = {result_name(line): line for line in loop if re.match(r"%\d+ = phi ", line)}
        phis = {name: parse_phi(line, loop_name) for name, line in phi_lines.items()}
        if any(phi["initial"] != "0" for phi in phis.values()):
            raise LoweringError("only zero-initialized induction and accumulators are supported")

        covered = {phi["line"] for phi in phis.values()}
        shl_lines = [line for line in loop if re.match(r"%\d+ = shl i64 %\d+, 1", line)]
        if len(shl_lines) != 1:
            raise LoweringError("expected one packed-index shift")
        shl = re.match(r"%(\d+) = shl i64 %(\d+), 1", shl_lines[0])
        shifted_index, index_phi = shl.groups()
        if index_phi not in phis:
            raise LoweringError("shift source is not a loop phi")
        covered.add(shl_lines[0])

        asm_loads = [line for line in loop if 'asm sideeffect "ld.volatile.global.v2.u64' in line]
        if len(asm_loads) != 1:
            raise LoweringError("expected one volatile packed load")
        load_match = re.search(r"^%(\d+).*\(i64\* %(\d+)\)", asm_loads[0])
        if load_match is None:
            raise LoweringError("unsupported packed-load operands")
        pair, address = load_match.groups()
        covered.add(asm_loads[0])

        gep_lines = [line for line in loop if " = getelementptr inbounds i64" in line]
        if len(gep_lines) != 1:
            raise LoweringError("expected one input address calculation")
        gep = re.match(r"%(\d+) = getelementptr inbounds i64, i64\* %(\d+), i64 %(\d+)", gep_lines[0])
        if gep is None or gep.group(1) != address or gep.group(2) != params["input"] or gep.group(3) != shifted_index:
            raise LoweringError("packed-load address does not match input + 2 * index")
        covered.add(gep_lines[0])

        extracts = {}
        for line in loop:
            match = re.match(r"%(\d+) = extractvalue \{ i64, i64 \} %(\d+), ([01])", line)
            if match:
                if match.group(2) != pair:
                    raise LoweringError("extractvalue source is not the packed load")
                extracts[match.group(3)] = match.group(1)
                covered.add(line)
        if set(extracts) != {"0", "1"}:
            raise LoweringError("expected both packed-load components")

        increments = []
        sum_adds = {}
        comparisons = []
        for line in loop:
            match = re.match(r"%(\d+) = add(?:\s+\w+)* i64 (%\d+|-?\d+), (%\d+|-?\d+)", line)
            if match:
                destination, left, right = match.groups()
                if left == "%" + index_phi and right == "1":
                    increments.append((destination, line))
                    covered.add(line)
                elif left.lstrip("%") in extracts.values() and right.lstrip("%") in phis:
                    component = "0" if left.lstrip("%") == extracts["0"] else "1"
                    sum_adds[component] = (destination, right.lstrip("%"), line)
                    covered.add(line)
            compare = re.match(r"%(\d+) = icmp eq i64 %(\d+), (%\d+|-?\d+)", line)
            if compare:
                comparisons.append(compare.groups())
                covered.add(line)
        if len(increments) != 1 or phis[index_phi]["next"] != "%" + increments[0][0]:
            raise LoweringError("loop induction update is not index + 1")
        if set(sum_adds) != {"0", "1"}:
            raise LoweringError("expected two accumulator additions")
        for component, (_, phi_name, _) in sum_adds.items():
            if phis[phi_name]["next"] != "%" + sum_adds[component][0]:
                raise LoweringError("accumulator phi does not match its addition")
        if len(comparisons) != 1 or comparisons[0][1] != increments[0][0] or comparisons[0][2] != "%" + params["nPacks"]:
            raise LoweringError("loop bound does not compare index + 1 with nPacks")

        branches = [line for line in loop if line.startswith("br i1 ")]
        if len(branches) != 1:
            raise LoweringError("expected one conditional loop branch")
        branch = re.match(r"br i1 %(\d+), label %(\d+), label %(\d+)", branches[0])
        if branch is None or branch.group(1) != comparisons[0][0] or loop_name not in branch.groups()[1:]:
            raise LoweringError("unsupported loop branch")
        exit_name = branch.group(2) if branch.group(3) == loop_name else branch.group(3)
        covered.add(branches[0])
        for line in loop:
            if line not in covered:
                raise LoweringError("unsupported loop instruction: " + line)

        exit_lines = blocks[exit_name]
        exit_phis = {}
        for line in exit_lines:
            if " = phi " in line:
                phi = parse_phi(line, loop_name)
                exit_phis[phi["name"]] = phi["next"].lstrip("%")
        stores = [line for line in exit_lines if 'asm sideeffect "st.volatile.global.v2.u64' in line]
        if len(stores) != 1:
            raise LoweringError("expected one volatile packed store")
        store = re.search(r"\(i64 %(\d+), i64 %(\d+), i64\* %(\d+)\)", stores[0])
        if store is None:
            raise LoweringError("unsupported packed-store operands")
        first, second, output = store.groups()
        if output != params["output"] or first not in exit_phis or second not in exit_phis:
            raise LoweringError("packed-store operands do not match output and exit phis")
        sum_next = {name: add[0] for name, add in sum_adds.items()}
        if exit_phis[first] != sum_next["0"] or exit_phis[second] != sum_next["1"]:
            raise LoweringError("packed-store component order changed")
        if not any(line == "ret void" for line in exit_lines):
            raise LoweringError("kernel exit has no return")

        return """module {{
  func.func @{name}(
      %input: memref<2048xi64, #hivm.address_space<gm>>,
      %output: memref<2xi64, #hivm.address_space<gm>>,
      %nPacks: i64)
      attributes {{hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init = arith.constant 0 : i64
    %n = arith.index_cast %nPacks : i64 to index
    %sums:2 = scf.for %iv = %c0 to %n step %c1
        iter_args(%sum0 = %init, %sum1 = %init) -> (i64, i64) {{
      %offset0 = arith.muli %iv, %c2 : index
      %offset1 = arith.addi %offset0, %c1 : index
      %first = memref.load %input[%offset0] {{disableDCache = 0 : i32}} : memref<2048xi64, #hivm.address_space<gm>>
      %second = memref.load %input[%offset1] {{disableDCache = 0 : i32}} : memref<2048xi64, #hivm.address_space<gm>>
      %next0 = arith.addi %sum0, %first : i64
      %next1 = arith.addi %sum1, %second : i64
      scf.yield %next0, %next1 : i64, i64
    }}
    memref.store %sums#0, %output[%c0] {{disableDCache = 0 : i32}} : memref<2xi64, #hivm.address_space<gm>>
    memref.store %sums#1, %output[%c1] {{disableDCache = 0 : i32}} : memref<2xi64, #hivm.address_space<gm>>
    return
  }}
}}
""".format(name=kernel_name)


def main():
    parser = argparse.ArgumentParser(
        description="Compile CUDA to NVVM/LLVM IR, lower the verified reduction pattern to HIVM, and run it on Ascend")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("npuir_output"))
    parser.add_argument("--clang", type=Path)
    parser.add_argument("--kernel", default="PackedReductionKernel")
    parser.add_argument("--target", default="Ascend910B3")
    parser.add_argument("--remote")
    parser.add_argument("--remote-dir", default="/tmp/npuir_ascend")
    args = parser.parse_args()

    clang = args.clang or shutil.which("clang++")
    if not clang or not Path(clang).is_file():
        print("clang++ with NVPTX support is required; use --clang", file=sys.stderr)
        sys.exit(2)
    root = Path(__file__).parent
    frontend_dir = args.output / "frontend"
    frontend_dir.mkdir(parents=True, exist_ok=True)
    llvm_path = frontend_dir / (args.input.stem + ".ll")
    command = [
        str(clang), "-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib",
        "--cuda-gpu-arch=sm_70", "-S", "-emit-llvm", "-O3", "-std=c++14",
        "-include", str((root / "templates" / "clang_cuda_compat.h").resolve()),
        str(args.input.resolve()), "-o", str(llvm_path.resolve()),
    ]
    frontend = subprocess.run(command, text=True, capture_output=True)
    if frontend.returncode:
        print(frontend.stderr, file=sys.stderr)
        sys.exit(frontend.returncode)
    llvm_ir = llvm_path.read_text()
    try:
        mlir = LLVMToHIVM().lower(llvm_ir, args.kernel)
    except LoweringError as error:
        report = {"status": "blocked", "findings": [{"reason": str(error)}]}
        (args.output / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), file=sys.stderr)
        sys.exit(1)

    for directory in ["ir", "host", "build"]:
        (args.output / directory).mkdir(exist_ok=True)
    (args.output / "ir" / "hivm_reduction.mlir").write_text(mlir)
    (args.output / "host" / "main.cpp").write_text((root / "examples" / "hivm_reduction_main.cpp").read_text())
    makefile = (root / "templates" / "HIVMMakefile.tmpl").read_text().replace("TARGET=Ascend910B3", "TARGET=" + args.target)
    (args.output / "Makefile").write_text(makefile)
    version = subprocess.run([str(clang), "--version"], text=True, capture_output=True).stdout.splitlines()[0]
    report = {
        "status": "ready",
        "frontend": version,
        "frontend_command": command,
        "lowering": "structured LLVM IR to HIVM",
        "backend": "bishengir-compile --enable-hivm-compile",
        "target": args.target,
        "input_sha256": sha(args.input.read_bytes()),
        "llvm_sha256": sha(llvm_ir.encode()),
        "hivm_sha256": sha(mlir.encode()),
        "cache_policy": "disableDCache=0 for volatile scalar GM accesses",
        "findings": [],
    }
    report_path = args.output / "migration_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if args.remote:
        deploy(args.output, args.remote, args.remote_dir, "hivm_reduction")
        report["status"] = "verified"
        report["remote_build_and_run"] = "passed"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        remote_report = "{}/migration_report.json".format(args.remote_dir.rstrip("/"))
        subprocess.run(["scp", str(report_path), "{}:{}".format(args.remote, shlex.quote(remote_report))], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
