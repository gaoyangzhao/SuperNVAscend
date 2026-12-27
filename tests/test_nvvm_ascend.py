import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nvvm_ascend import kernel_pipeline

CLANG = shutil.which("clang++")
OPT = shutil.which("opt-14")
LLVM_LINK = shutil.which("llvm-link-14")


class NativePassCommandTests(unittest.TestCase):
    def test_remote_toolchain_configuration_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = os.environ.copy()
            environment.pop("NPUIR_BUILD", None)
            environment.pop("SUPER_NVASCEND_PLUGIN_BUILD", None)
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_nccl_scalar.cu"),
                "--output", str(Path(directory) / "out"),
                "--kernels", "NcclSumU64Kernel", "--remote", "example.invalid",
            ], cwd=ROOT, env=environment, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("NPUIR_BUILD", result.stderr)
            self.assertIn("SUPER_NVASCEND_PLUGIN_BUILD", result.stderr)

    def test_kernel_pipeline(self):
        self.assertEqual(
            kernel_pipeline(["FirstKernel", "SecondKernel"]),
            "builtin.module(super-nvvm-to-hivm{straight-line-kernels=FirstKernel,SecondKernel})",
        )

    @unittest.skipUnless(CLANG and OPT and LLVM_LINK, "Clang NVPTX, opt-14, and llvm-link-14 are required")
    def test_multifile_frontend_link(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "native"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_multifile_left.cu"),
                str(ROOT / "examples" / "nvcc_multifile_right.cu"),
                "--name", "hivm_multifile", "--output", str(output),
                "--kernels", "LeftKernel", "RightKernel", "--thread-block",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "hivm_multifile.ll").read_text()
            self.assertIn("@LeftKernel(", llvm)
            self.assertIn("@RightKernel(", llvm)
            self.assertIn("!dbg", llvm)
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(len(report["source_files"]), 2)
            self.assertEqual(len(report["frontend_commands"]), 2)
            self.assertIn("llvm-link", report["llvm_link_command"][0])

    @unittest.skipUnless(CLANG and OPT and LLVM_LINK, "Clang NVPTX, opt-14, and llvm-link-14 are required")
    def test_nccl_frontend_project(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "native"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_nccl_scalar.cu"),
                "--output", str(output),
                "--kernels", "NcclSumU64Kernel", "NcclSumF32Kernel",
                "--include", str(ROOT / "third_party" / "nccl"),
                "--host", str(ROOT / "examples" / "hivm_nccl_scalar_main.cpp"),
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "hivm_nccl_scalar.ll").read_text()
            self.assertIn('target triple = "nvptx64-nvidia-cuda"', llvm)
            self.assertIn("@NcclSumU64Kernel", llvm)
            self.assertIn("@NcclSumF32Kernel", llvm)
            makefile = (output / "Makefile").read_text()
            self.assertIn("KERNELS := NcclSumU64Kernel,NcclSumF32Kernel", makefile)
            self.assertIn("KERNEL_MODE := straight-line-kernels", makefile)
            self.assertIn("$(KERNEL_MODE)=$(KERNELS) $(ABI_OPTION)", makefile)
            self.assertTrue((output / "host" / "main.cpp").is_file())
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(report["status"], "frontend-ready")
            self.assertEqual(report["lowering"], "native C++ NVVM/LLVM IR to HIVM pass")
            self.assertTrue(report["host_validation_supplied"])


if __name__ == "__main__":
    unittest.main()
