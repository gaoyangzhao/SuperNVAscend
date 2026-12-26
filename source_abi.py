#!/usr/bin/env python3


def walk_ast(node):
    if isinstance(node, dict):
        yield node
        for child in node.get("inner", []):
            yield from walk_ast(child)


def function_parameters(function):
    parameters = []
    for node in function.get("inner", []):
        if node.get("kind") == "ParmVarDecl":
            parameters.append({
                "name": node.get("name") or "arg" + str(len(parameters)),
                "source_type": node.get("type", {}).get("qualType"),
            })
    return parameters


def global_functions(ast):
    functions = []
    for node in walk_ast(ast):
        if node.get("kind") != "FunctionDecl":
            continue
        if not any(child.get("kind") == "CUDAGlobalAttr" for child in node.get("inner", [])):
            continue
        mangled = node.get("mangledName")
        if not mangled:
            continue
        parameters = function_parameters(node)
        if any(parameter["source_type"] is None for parameter in parameters):
            continue
        functions.append({
            "name": node.get("name"),
            "mangled_name": mangled,
            "parameters": parameters,
        })
    unique = {}
    for function in functions:
        existing = unique.get(function["mangled_name"])
        if existing is not None and existing != function:
            raise ValueError("conflicting declarations for kernel " + function["mangled_name"])
        unique[function["mangled_name"]] = function
    return list(unique.values())


def resolve_kernels(requested, ast):
    functions = global_functions(ast)
    by_mangled = {function["mangled_name"]: function for function in functions}
    resolved = []
    for name in requested:
        if name in by_mangled:
            function = by_mangled[name]
        else:
            matches = [function for function in functions if function["name"] == name]
            if len(matches) != 1:
                raise ValueError("unknown or ambiguous CUDA kernel: " + name)
            function = matches[0]
        resolved.append(function["mangled_name"])
    return resolved


def enrich_manifest(manifest, ast):
    functions = {function["mangled_name"]: function for function in global_functions(ast)}
    for kernel in manifest.get("kernels", []):
        function = functions.get(kernel.get("name"))
        if function is None:
            raise ValueError("ABI kernel is missing from the Clang AST: " + str(kernel.get("name")))
        parameters = [parameter for parameter in kernel["parameters"]
                      if parameter["kind"] in ("memref", "scalar")]
        if len(parameters) != len(function["parameters"]):
            raise ValueError("source and lowered parameter counts differ for " + kernel["name"])
        for parameter, source in zip(parameters, function["parameters"]):
            parameter["name"] = source["name"]
            parameter["source_type"] = source["source_type"]
    manifest["source_metadata"] = "Clang AST"
    return manifest


def named_signature(ast, name):
    matches = []
    for node in walk_ast(ast):
        if node.get("kind") == "FunctionDecl" and node.get("name") == name:
            parameters = function_parameters(node)
            if all(parameter["source_type"] is not None for parameter in parameters):
                matches.append({
                    "name": name,
                    "parameters": parameters,
                    "return_type": node.get("type", {}).get("qualType", "").split("(")[0].strip(),
                })
    if not matches:
        raise ValueError("public API function not found in Clang AST: " + name)
    if any(signature != matches[0] for signature in matches[1:]):
        raise ValueError("conflicting declarations for public API function: " + name)
    return matches[0]
