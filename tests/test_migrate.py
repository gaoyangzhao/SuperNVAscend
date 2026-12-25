import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ascend_migrate import Migrator


class MigratorTests(unittest.TestCase):
    def convert(self, source):
        migrator = Migrator()
        output = migrator.process(textwrap.dedent(source))
        return output, migrator.findings

    def test_scalar_load_store_and_nested_address(self):
        output, findings = self.convert(r'''
            __device__ uint64_t loadValue(const uint64_t* ptr) {
                uint64_t ans;
                asm volatile("ld.volatile.global.u64 %0, [%1];"
                    : "=l"(ans) : "l"(cvta_to_global(ptr)) : "memory");
                return ans;
            }
            __device__ void storeValue(uint64_t* ptr, uint64_t value) {
                asm volatile("st.volatile.global.u64 [%1], %0;"
                    ::"l"(value), "l"(ptr) : "memory");
            }
        ''')
        self.assertEqual(findings, [])
        self.assertIn("const __gm__ uint64_t* ptr", output)
        self.assertIn("__gm__ uint64_t* ptr, uint64_t value", output)
        self.assertIn("ans = loadVolatileGlobalU64(ptr);", output)
        self.assertIn("storeGlobalU64(ptr, value);", output)
        self.assertNotIn("asm volatile", output)

    def test_nccl_packed_vector_load_store(self):
        source = (ROOT / "examples" / "packed_reduction.cu").read_text()
        output, findings = self.convert(source)
        self.assertEqual(findings, [])
        self.assertIn("loadVolatileGlobalV2U64(ptr, &(v0), &(v1));", output)
        self.assertIn("load128(param.input + 2 * index, first, second);", output)
        self.assertIn("storeGlobalV2U64(ptr, v0, v1);", output)
        self.assertIn("store128(param.output, sum0, sum1);", output)
        self.assertIn("inline __aicore__ void load128(const __gm__ uint64_t* ptr", output)
        self.assertIn("extern \"C\" __global__ __aicore__ void PackedReductionKernel", output)
        self.assertNotIn("inline __aicore__ inline", output)
        self.assertNotIn("asm volatile", output)

    def test_vector_store_with_address_first_and_member_outputs(self):
        output, findings = self.convert(r'''
            __device__ void storePack(__gm__ uint64_t* output, __gm__ uint64_t* input) {
                uint64_t values[2] = {input[0], input[1]};
                asm volatile("st.global.v2.b64 [%0], {%1,%2};"
                    ::"l"(output), "l"(values[0]), "l"(values[1]) : "memory");
            }
        ''')
        self.assertEqual(findings, [])
        self.assertIn("storeGlobalV2U64(output, values[0], values[1]);", output)

    def test_unsupported_constructs_are_reported(self):
        cases = {
            "multimem": r'''
                __device__ void store(__gm__ uint64_t* ptr, uint64_t value) {
                    asm volatile("multimem.st.global.b64 [%0], %1;" ::"l"(ptr), "l"(value));
                }
            ''',
            "shuffle": "__device__ unsigned f(unsigned x) { return __shfl_down_sync(0xffffffff, x, 1); }",
            "fp8": "__device__ void f() { __nv_fp8_e4m3 value; }",
            "plain_asm": r'''
                __device__ void f(uint64_t* ptr) {
                    uint64_t ans;
                    asm("cvta.global.u64 %0, %1;" : "=l"(ans) : "l"(ptr));
                }
            ''',
        }
        for name, source in cases.items():
            with self.subTest(name=name):
                _, findings = self.convert(source)
                self.assertTrue(findings)

    def test_wrong_constraint_is_not_guessed(self):
        _, findings = self.convert(r'''
            __device__ uint64_t load(uint64_t* ptr) {
                uint64_t ans;
                asm volatile("ld.global.u64 %0, [%1];" : "=l"(ans) : "r"(ptr));
                return ans;
            }
        ''')
        self.assertTrue(any("requires constraint" in finding.reason for finding in findings))

    def test_runtime_device_synchronization_mapping(self):
        output, _ = self.convert("void f() { cudaDeviceSynchronize(); }")
        self.assertIn("aclrtSynchronizeDevice();", output)


class CommandTests(unittest.TestCase):
    def run_tool(self, *arguments):
        return subprocess.run(
            [sys.executable, str(ROOT / "ascend_migrate.py"), *map(str, arguments)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )

    def test_unsupported_input_blocks_project_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "unsupported.cu"
            source.write_text(r'''
                __device__ void f(__gm__ uint64_t* ptr, uint64_t value) {
                    asm volatile("multimem.st.global.b64 [%0], %1;" ::"l"(ptr), "l"(value));
                }
            ''')
            output = directory / "generated"
            result = self.run_tool("migrate", source, "--output", output)
            self.assertEqual(result.returncode, 1)
            self.assertFalse((output / "kernel").exists())
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(report["status"], "blocked")
            self.assertTrue(report["findings"])

    def test_generation_and_cpu_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "generated"
            result = self.run_tool(
                "migrate", ROOT / "examples" / "packed_reduction.cu", "--output", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output / "kernel" / "packed_reduction.asc").is_file())
            self.assertTrue((output / "kernel" / "ascend_migration_runtime.h").is_file())
            self.assertTrue((output / "host" / "main.cpp").is_file())
            report = json.loads((output / "migration_report.json").read_text())
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["findings"], [])
            makefile = (output / "Makefile").read_text()
            self.assertIn("kernel/packed_reduction.asc", makefile)
            self.assertNotIn("{{", makefile)

            subprocess.run(["make", "build/cpu_reference"], cwd=output, check=True, capture_output=True)
            reference = subprocess.run(
                [str(output / "build" / "cpu_reference")], check=True, text=True, capture_output=True)
            self.assertIn("PASS CPU reference: (500800,500576)", reference.stdout)

    def test_analyze_reports_selected_architecture(self):
        result = self.run_tool(
            "analyze", ROOT / "examples" / "packed_reduction.cu", "--soc", "Ascend950")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["arch"], "dav-c310-vec")


if __name__ == "__main__":
    unittest.main()
