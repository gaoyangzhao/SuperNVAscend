import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from library_codegen import api_specs, generate_library_backend
from migrate_library import device_layout
from migrate_multi_library import cmake_project


class MultiLibraryTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / "third_party" / "cusp"
        self.spec = json.loads((self.root / "migration" / "arithmetic.json").read_text())

    def test_cusp_multi_source_multi_api_layout(self):
        sources, kernels = device_layout(self.spec)
        self.assertEqual(len(sources), 7)
        self.assertEqual(len(kernels), 12)
        apis = api_specs(self.spec)
        self.assertEqual([api["name"] for api in apis], [
            "cuspAddFloat", "cuspMultiplyFloat", "cuspDivideFloat", "cuspMultiplyConstFloat",
        ])
        for source in sources:
            self.assertTrue((self.root / source).is_file())
        for relative in ("qa_source", "install_consumer", "host_validation", "public_header"):
            self.assertTrue((self.root / self.spec[relative]).is_file())

    def test_generates_all_public_backends_and_cmake(self):
        types = {"A": "const float *", "B": "const float *", "C": "float *", "k": "float", "N": "int"}
        apis = api_specs(self.spec)
        for api in apis:
            signature = {
                "return_type": "void",
                "parameters": [{"name": parameter["name"], "source_type": types[parameter["name"]]}
                               for parameter in api["parameters"]],
            }
            backend = generate_library_backend(api, signature)
            self.assertIn("void " + api["name"] + "(", backend)
            self.assertIn("SuperLaunch" + api["kernel"] + "(", backend)
            self.assertIn("must be non-negative", backend)
        cmake = cmake_project(self.spec, apis)
        for api in apis:
            self.assertIn("host/" + api["backend_source"], cmake)
        self.assertIn("add_library(cusp_arithmetic STATIC", cmake)
        self.assertIn("install(FILES include/cusp_arithmetic.h DESTINATION include)", cmake)
        self.assertIn("install(FILES build/cusp_arithmetic.o DESTINATION lib)", cmake)
        self.assertIn("host/cusp_runtime.cpp", cmake)
        self.assertIn("add_executable(cusp_arithmetic_original_qa", cmake)
        self.assertIn("validation/original_qa/qa_add.cpp", cmake)
        self.assertIn("install(DIRECTORY compat/cusp DESTINATION include)", cmake)

    def test_rejects_duplicate_public_api_names(self):
        invalid = copy.deepcopy(self.spec)
        invalid["apis"][1]["name"] = invalid["apis"][0]["name"]
        with self.assertRaisesRegex(ValueError, "public API names"):
            api_specs(invalid)

    def test_original_qa_sources_compile_unchanged_against_compat_headers(self):
        upstream = json.loads((self.root / "upstream.json").read_text())
        for qa in upstream["original_qa"]:
            result = subprocess.run([
                "g++", "-x", "c++", "-std=c++17", "-I" + str(self.root / "compat"),
                "-fsyntax-only", str(self.root / qa),
            ], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, qa + "\n" + result.stderr)
        result = subprocess.run([
            "g++", "-std=c++17", "-I" + str(self.root / "compat"),
            "-I" + str(self.root / "include"), "-fsyntax-only",
            str(self.root / "validation" / "install_consumer.cpp"),
        ], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_upstream_revision_qa_and_license_are_pinned(self):
        upstream = json.loads((self.root / "upstream.json").read_text())
        self.assertRegex(upstream["revision"], r"^[0-9a-f]{40}$")
        for qa in upstream["original_qa"]:
            self.assertTrue((self.root / qa).is_file())
        self.assertTrue((self.root / "LICENSE").is_file())
        self.assertTrue((self.root / "LGPL-3.0").is_file())
        self.assertIn("LGPL-3.0-or-later", (self.root / "migration" / "add_float.cu").read_text())


if __name__ == "__main__":
    unittest.main()
