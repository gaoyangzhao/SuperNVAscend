#!/usr/bin/env python3
import re
from pathlib import Path


def locate_diagnostics(diagnostic, llvm_source, kernel_names):
    locations = []
    kernels = re.findall(r"kernel ([A-Za-z_]\w*):", diagnostic)
    kernels = kernels or list(kernel_names)
    operations = re.findall(r"llvm\.([A-Za-z_][A-Za-z0-9_]*)", diagnostic)
    if not operations:
        return locations
    metadata = {}
    for line in llvm_source.splitlines():
        match = re.match(r"!(\d+)\s*=\s*(?:distinct\s+)?!([A-Za-z]+)\b(.*)", line)
        if match:
            metadata[int(match.group(1))] = (match.group(2), match.group(3))
    files = {}
    scopes = {}
    locations_by_id = {}
    for number, (kind, body) in metadata.items():
        if kind == "DIFile":
            filename = re.search(r'filename:\s*"([^"]*)"', body)
            directory = re.search(r'directory:\s*"([^"]*)"', body)
            if filename:
                files[number] = str(Path(directory.group(1)) / filename.group(1)) if directory else filename.group(1)
        elif kind in ("DISubprogram", "DILexicalBlock", "DILexicalBlockFile"):
            file_reference = re.search(r"file:\s*!(\d+)", body)
            if file_reference:
                scopes[number] = int(file_reference.group(1))
        elif kind == "DILocation":
            line = re.search(r"line:\s*(\d+)", body)
            column = re.search(r"column:\s*(\d+)", body)
            scope = re.search(r"scope:\s*!(\d+)", body)
            if line and scope:
                locations_by_id[number] = (int(line.group(1)),
                                           int(column.group(1)) if column else 0,
                                           int(scope.group(1)))

    for kernel in kernels:
        definition = re.search(r"^define\s+.*@" + re.escape(kernel) + r"\(",
                               llvm_source, re.MULTILINE)
        if not definition:
            continue
        end = llvm_source.find("\n}", definition.end())
        body = llvm_source[definition.end():end if end >= 0 else len(llvm_source)]
        for instruction in body.splitlines():
            debug = re.search(r"!dbg\s+!(\d+)", instruction)
            if not debug:
                continue
            for operation in dict.fromkeys(operations):
                if not re.search(r"\b" + re.escape(operation) + r"\b", instruction):
                    continue
                debug_id = int(debug.group(1))
                if debug_id not in locations_by_id:
                    continue
                line, column, scope = locations_by_id[debug_id]
                file_id = scopes.get(scope)
                source = files.get(file_id)
                if source is None:
                    continue
                location = {
                    "kernel": kernel,
                    "operation": "llvm." + operation,
                    "file": source,
                    "line": line,
                    "column": column,
                }
                if location not in locations:
                    locations.append(location)
    return locations
