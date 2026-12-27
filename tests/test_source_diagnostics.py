import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source_diagnostics import locate_diagnostics


class SourceDiagnosticTests(unittest.TestCase):
    def test_recovers_original_debug_location(self):
        llvm = """define dso_local void @BadDivideKernel(ptr %0, ptr %1, i64 %2) !dbg !1 {
  %4 = udiv i64 %3, %2, !dbg !2
}
!0 = !DIFile(filename: "kernel.cu", directory: "/workspace")
!1 = distinct !DISubprogram(name: "BadDivideKernel", file: !0, line: 4)
!2 = !DILocation(line: 8, column: 34, scope: !1)
"""
        diagnostic = """kernel BadDivideKernel: unsupported LLVM kernel instruction
  %6 = llvm.udiv %5, %arg2 : i64
"""
        self.assertEqual(locate_diagnostics(diagnostic, llvm, ["BadDivideKernel"]), [{
            "kernel": "BadDivideKernel",
            "operation": "llvm.udiv",
            "file": "/workspace/kernel.cu",
            "line": 8,
            "column": 34,
        }])

    def test_no_debug_metadata_means_no_invented_location(self):
        self.assertEqual(locate_diagnostics("kernel BadDivideKernel: llvm.udiv", "define void @BadDivideKernel() {\n}\n",
                                             ["BadDivideKernel"]), [])


if __name__ == "__main__":
    unittest.main()
