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
        self.assertEqual(
            kernel_pipeline(["FirstKernel"], native_device_calls=True),
            "builtin.module(super-nvvm-to-hivm{straight-line-kernels=FirstKernel native-device-calls})",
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
    def test_native_grid_frontend(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "native-grid"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_control_flow.cu"),
                "--output", str(output), "--kernels", "ConditionalScaleKernel", "LoopSumKernel",
                "--thread-block", "--native-grid",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output / "migration_report.json").read_text())
            self.assertTrue(report["native_grid"])
            self.assertEqual(report["execution"], "native_thread_block")
            self.assertIn("native-grid", report["kernel_pipeline"])
            makefile = (output / "Makefile").read_text()
            self.assertIn("NATIVE_GRID := native-grid", makefile)

    def test_native_grid_rejects_three_d(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_three_d.cu"),
                "--output", str(Path(directory) / "out"), "--kernels", "ThreeDKernel",
                "--thread-block", "--native-grid", "--three-d",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("one-dimensional grids", result.stderr)

    @unittest.skipUnless(CLANG and OPT and LLVM_LINK, "Clang NVPTX, opt-14, and llvm-link-14 are required")
    def test_shared_sync_frontend(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "shared-sync"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_shared_sync.cu"),
                "--output", str(output), "--kernels", "SharedReverseKernel",
                "--thread-block", "--native-grid",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "hivm_shared_sync.ll").read_text()
            self.assertIn("call void @SuperCudaSyncThreads()", llvm)
            self.assertIn("ptr addrspace(3)", llvm)
            self.assertNotIn("llvm.nvvm.barrier0", llvm)

    @unittest.skipUnless(CLANG and OPT and LLVM_LINK, "Clang NVPTX, opt-14, and llvm-link-14 are required")
    def test_cross_tu_device_calls_and_noinline_diagnostic_input(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_device_math.cu"),
                str(ROOT / "examples" / "nvcc_device_kernels.cu"),
                "--name", "device_calls", "--output", str(output),
                "--kernels", "DeviceCallF32Kernel", "DeviceCallI32Kernel", "--thread-block",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "device_calls.ll").read_text()
            self.assertNotIn("call ", llvm)
            self.assertNotIn("define dso_local noundef float @_Z12DeviceAffine", llvm)
            self.assertIn("@DeviceCallF32Kernel(", llvm)
            self.assertIn("@DeviceCallI32Kernel(", llvm)
            report = json.loads((output / "migration_report.json").read_text())
            self.assertIn("inline", report["device_call_lowering"])

            native_output = Path(directory) / "native-calls"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_device_math.cu"),
                str(ROOT / "examples" / "nvcc_device_kernels.cu"),
                "--name", "device_calls", "--output", str(native_output),
                "--kernels", "DeviceCallF32Kernel", "DeviceCallI32Kernel",
                "--thread-block", "--native-device-calls",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            native_llvm = (native_output / "frontend" / "device_calls.ll").read_text()
            self.assertIn("call ", native_llvm)
            self.assertIn("DeviceAffine", native_llvm)
            native_report = json.loads((native_output / "migration_report.json").read_text())
            self.assertNotIn("-inline", native_report["opaque_pointer_command"])
            self.assertIn("func.call", native_report["device_call_lowering"])

            bad_output = Path(directory) / "bad-call"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_bad_device_call.cu"),
                "--name", "bad_device_call", "--output", str(bad_output),
                "--kernels", "BadDeviceCallKernel", "--thread-block",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            bad_llvm = (bad_output / "frontend" / "bad_device_call.ll").read_text()
            self.assertIn("call ", bad_llvm)
            self.assertIn("DeviceNoInline", bad_llvm)

    @unittest.skipUnless(CLANG and OPT and LLVM_LINK, "Clang NVPTX, opt-14, and llvm-link-14 are required")
    def test_nested_native_call_frontend(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested"
            result = subprocess.run([
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                str(ROOT / "examples" / "nvcc_nested_math.cu"),
                str(ROOT / "examples" / "nvcc_nested_kernels.cu"),
                "--name", "nested_calls", "--output", str(output),
                "--kernels", "NestedCallKernel", "--thread-block", "--native-device-calls",
            ], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "nested_calls.ll").read_text()
            self.assertIn("DeviceDouble", llvm)
            self.assertIn("DeviceNested", llvm)
            self.assertIn("call ", llvm)

    @unittest.skipUnless(CLANG and OPT and LLVM_LINK, "Clang NVPTX, opt-14, and llvm-link-14 are required")
    def test_cusp_multi_source_frontend(self):
        library = ROOT / "third_party" / "cusp"
        spec = json.loads((library / "migration" / "arithmetic.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "cusp"
            command = [
                sys.executable, str(ROOT / "nvvm_ascend.py"),
                *[str(library / source) for source in spec["kernel_sources"]],
                "--name", "cusp_arithmetic", "--output", str(output),
                "--kernels", *spec["device_kernels"], "--thread-block",
                "--include", str(ROOT / "compat" / "cuda"),
            ]
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            llvm = (output / "frontend" / "cusp_arithmetic.ll").read_text()
            for kernel in spec["device_kernels"]:
                self.assertIn("@" + kernel + "(", llvm)
            self.assertRegex(llvm, r"\bfdiv\b[^\n]*\bfloat\b")
            self.assertNotIn("call ", llvm)
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(len(report["source_files"]), len(spec["kernel_sources"]))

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
            self.assertIn("$(KERNEL_MODE)=$(KERNELS) $(NATIVE_CALLS) $(NATIVE_GRID) $(THREE_D) $(ABI_OPTION)", makefile)
            self.assertTrue((output / "host" / "main.cpp").is_file())
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(report["status"], "frontend-ready")
            self.assertEqual(report["lowering"], "native C++ NVVM/LLVM IR to HIVM pass")
            self.assertTrue(report["host_validation_supplied"])


if __name__ == "__main__":
    unittest.main()
