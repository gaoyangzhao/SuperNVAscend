import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_codegen import generate_bindings
from nvvm_ascend import kernel_pipeline


class HostBindingTests(unittest.TestCase):
    def manifest(self, execution="straight_line"):
        parameters = [
            {"name": "input", "kind": "memref", "type": "i64", "access": "read_only"},
            {"name": "output", "kind": "memref", "type": "i64", "access": "write_only"},
            {"name": "scale", "kind": "scalar", "type": "i64"},
            {"name": "blockId", "kind": "block_id", "type": "i64"},
        ]
        if execution == "thread_block":
            parameters.append({"name": "blockSize", "kind": "block_size", "type": "i64"})
        return {"format_version": 1, "kernels": [
            {"name": "ExampleKernel", "execution": execution, "parameters": parameters},
        ]}

    def test_straight_line_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            header, source = generate_bindings(self.manifest(), directory)
            header = header.read_text()
            source = source.read_text()
            self.assertIn("const std::uint64_t* input", header)
            self.assertIn("std::uint64_t input_count", header)
            self.assertIn("std::uint64_t scale", header)
            self.assertNotIn("block_size", header)
            self.assertIn("descriptor(input, input_count)", source)
            self.assertIn("static_cast<std::uint64_t>(scale), block};", source)
            self.assertIn('rtKernelLaunch("ExampleKernel", 1', source)

    def test_thread_block_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            header, source = generate_bindings(self.manifest("thread_block"), directory)
            self.assertIn("std::uint64_t block_size", header.read_text())
            self.assertIn("static_cast<std::uint64_t>(scale), block, block_size};", source.read_text())

    def test_source_type_preserves_signed_scalar(self):
        manifest = self.manifest()
        manifest["kernels"][0]["parameters"][2]["type"] = "i32"
        manifest["kernels"][0]["parameters"][2]["source_type"] = "int"
        with tempfile.TemporaryDirectory() as directory:
            header, _ = generate_bindings(manifest, directory)
            self.assertIn("int scale", header.read_text())

    def test_rejects_unrepresentable_bool(self):
        manifest = self.manifest()
        manifest["kernels"][0]["parameters"][2]["type"] = "i1"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unsupported host scalar type"):
                generate_bindings(manifest, directory)

    def test_rejects_non_object_kernel(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "must be an object"):
                generate_bindings({"format_version": 1, "kernels": [None]}, directory)

    def test_pipeline_execution_and_manifest_options(self):
        self.assertEqual(
            kernel_pipeline(["Kernel"], thread_block=True, abi_output="build/kernel.json"),
            "builtin.module(super-nvvm-to-hivm{thread-block-kernels=Kernel abi-output=build/kernel.json})",
        )


if __name__ == "__main__":
    unittest.main()
