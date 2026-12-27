import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from library_codegen import generate_library_backend
from migrate_library import copy_native_metadata, device_layout
from source_abi import enrich_manifest, named_signature, resolve_kernels

PARAMETERS = [
    ("A", "const float *"),
    ("B", "const float *"),
    ("C", "float *"),
    ("N", "int"),
]


def function(name, mangled, parameters, global_kernel=False):
    inner = [
        {"kind": "ParmVarDecl", "name": name, "type": {"qualType": source_type}}
        for name, source_type in parameters
    ]
    if global_kernel:
        inner.append({"kind": "CUDAGlobalAttr"})
    return {
        "kind": "FunctionDecl", "name": name, "mangledName": mangled,
        "type": {"qualType": "void (" + ", ".join(p[1] for p in parameters) + ")"},
        "inner": inner,
    }


class SourceAndLibraryABITests(unittest.TestCase):
    def test_short_kernel_name_and_source_types(self):
        ast = {"inner": [function("addKernel", "_Z9addKernelPKfS0_Pfi", PARAMETERS, True)]}
        self.assertEqual(resolve_kernels(["addKernel"], ast), ["_Z9addKernelPKfS0_Pfi"])
        manifest = {"kernels": [{
            "name": "_Z9addKernelPKfS0_Pfi",
            "parameters": [
                {"name": "arg0", "kind": "memref", "type": "f32"},
                {"name": "arg1", "kind": "memref", "type": "f32"},
                {"name": "arg2", "kind": "memref", "type": "f32"},
                {"name": "arg3", "kind": "scalar", "type": "i32"},
                {"name": "blockId", "kind": "block_id", "type": "i64"},
                {"name": "blockSize", "kind": "block_size", "type": "i64"},
            ],
        }]}
        enrich_manifest(manifest, ast)
        parameters = manifest["kernels"][0]["parameters"]
        self.assertEqual(parameters[0]["name"], "A")
        self.assertEqual(parameters[0]["source_type"], "const float *")
        self.assertEqual(parameters[3]["source_type"], "int")
        self.assertEqual(manifest["source_metadata"], "Clang AST")

    def test_unknown_kernel_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "unknown or ambiguous CUDA kernel"):
            resolve_kernels(["MissingKernel"], {"inner": []})

    def test_backend_preserves_public_signature(self):
        spec = json.loads((ROOT / "third_party" / "cuda-cmake" / "migration" /
                           "vector_add.json").read_text())
        public_ast = {"inner": [function("vectorAddCUDA", "unused", PARAMETERS)]}
        signature = named_signature(public_ast, "vectorAddCUDA")
        self.assertEqual(signature["return_type"], "void")
        source = generate_library_backend(spec, signature)
        self.assertIn("void vectorAddCUDA(const float * A, const float * B, float * C, int N)", source)
        self.assertIn("SuperLaunch_Z9addKernelPKfS0_Pfi", source)
        self.assertIn("aclrtMalloc", source)
        self.assertIn("aclrtSynchronizeStream", source)
        self.assertIn("ACL_MEMCPY_DEVICE_TO_HOST", source)
        self.assertIn("aclrtMemcpy(device_A, checked_bytes(count_A, sizeof(float)), A, checked_bytes", source)
        self.assertIn("must be non-negative", source)

    def test_backend_requires_complete_public_mapping(self):
        spec = json.loads((ROOT / "third_party" / "cuda-cmake" / "migration" /
                           "vector_add.json").read_text())
        signature = named_signature({"inner": [function("vectorAddCUDA", "unused", PARAMETERS)]},
                                    "vectorAddCUDA")
        spec["parameters"] = spec["parameters"][:-1]
        with self.assertRaisesRegex(ValueError, "exactly cover the public API"):
            generate_library_backend(spec, signature)
    def test_multifile_library_layout_and_legacy_compatibility(self):
        spec = json.loads((ROOT / "third_party" / "cuda-cmake" / "migration" /
                           "vector_add.json").read_text())
        sources, kernels = device_layout(spec)
        self.assertEqual(sources, ["cuda/kernel.cu", "migration/link_kernel.cu"])
        self.assertEqual(kernels, ["addKernel", "LibraryLinkKernel"])
        legacy = dict(spec, kernel_source=spec["kernel_sources"][0])
        for key in ("kernel_sources", "device_kernels", "host_validation"):
            legacy.pop(key)
        self.assertEqual(device_layout(legacy), (["cuda/kernel.cu"], ["addKernel"]))
        invalid = dict(spec, device_kernels=["LibraryLinkKernel"])
        with self.assertRaisesRegex(ValueError, "must include the public API kernel"):
            device_layout(invalid)

    def test_library_report_preserves_native_source_diagnostics(self):
        report = {"source_locations": []}
        native = {
            "source_files": [{"path": "kernel.cu", "sha256": "abc"}],
            "source_locations": [{"kernel": "BadKernel", "operation": "llvm.udiv",
                                  "file": "bad.cu", "line": 7, "column": 35}],
        }
        copy_native_metadata(report, native)
        self.assertEqual(report["source_files"], native["source_files"])
        self.assertEqual(report["source_locations"], native["source_locations"])


if __name__ == "__main__":
    unittest.main()
