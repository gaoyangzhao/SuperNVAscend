import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npuir_ascend import LLVMToHIVM, LoweringError

CLANG = shutil.which("clang++")


def compile_with_clang():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "packed.ll"
        result = subprocess.run(
            [CLANG, "-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib",
             "--cuda-gpu-arch=sm_70", "-S", "-emit-llvm", "-O3", "-std=c++14",
             "-include", str(ROOT / "templates" / "clang_cuda_compat.h"),
             str(ROOT / "examples" / "nvcc_packed_reduction.cu"), "-o", str(output)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        return output.read_text()


@unittest.skipUnless(CLANG, "clang++ is not installed")
class LLVMToHIVMTests(unittest.TestCase):
    def test_rejects_unsupported_loop_instruction(self):
        source = compile_with_clang().replace(
            "  %25 = icmp eq i64 %24, %3",
            "  %26 = mul i64 %20, %20\n  %25 = icmp eq i64 %24, %3",
        )
        with self.assertRaises(LoweringError) as caught:
            LLVMToHIVM().lower(source)
        self.assertIn("unsupported loop instruction", str(caught.exception))

    def test_kernel_name_comes_from_input(self):
        source = compile_with_clang().replace("@PackedReductionKernel", "@OtherKernel")
        output = LLVMToHIVM().lower(source, "OtherKernel")
        self.assertIn("func.func @OtherKernel", output)


@unittest.skipUnless(CLANG, "clang++ is not installed")
class NPUIRPipelineTests(unittest.TestCase):
    def test_clang_llvm_and_hivm_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "generated"
            result = subprocess.run(
                [sys.executable, str(ROOT / "npuir_ascend.py"),
                 str(ROOT / "examples" / "nvcc_packed_reduction.cu"),
                 "--output", str(output)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "nvcc_packed_reduction.ll").read_text()
            self.assertIn('target triple = "nvptx64-nvidia-cuda"', llvm)
            self.assertIn("!nvvm.annotations", llvm)
            mlir = (output / "ir" / "hivm_reduction.mlir").read_text()
            self.assertIn("func.func @PackedReductionKernel", mlir)
            self.assertIn("scf.for", mlir)
            self.assertEqual(mlir.count("memref.load"), 2)
            self.assertEqual(mlir.count("memref.store"), 2)
            self.assertIn("disableDCache = 0 : i32", mlir)
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["lowering"], "structured LLVM IR to HIVM")
            self.assertEqual(report["backend"], "bishengir-compile --enable-hivm-compile")


if __name__ == "__main__":
    unittest.main()
