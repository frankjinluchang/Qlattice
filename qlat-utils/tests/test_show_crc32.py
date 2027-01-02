"""Focused C++ contract checks for ``read_crc32`` in the installed show.h.\n
``read_crc32`` feeds compressed-eigen metadata, field/selected-field headers,
and checksum files.  A qlat CRC32 token is exactly eight hexadecimal digits
(``%08X``) with optional surrounding whitespace; malformed, short, long, or
partially consumed tokens must raise ``std::invalid_argument`` instead of
returning an uninitialized/partial value.  The committed C++ program
``test_show_crc32.cpp`` is compiled against the installed headers and run.
"""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest

import qlat_utils as qu
from tests.helpers import PACKAGE_DIR

### -------------------------------------------------------------------

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
CPP_SOURCE = os.path.join(TESTS_DIR, "test_show_crc32.cpp")

def find_cxx():
    """Return the compiler command prefix, or None if none is available."""
    cxx = os.environ.get("CXX")
    if cxx:
        parts = shlex.split(cxx)
        if parts:
            resolved = shutil.which(parts[0])
            compiler = None
            if resolved is not None:
                compiler = [resolved] + parts[1:]
            elif os.path.isfile(parts[0]):
                compiler = parts
            if compiler is not None:
                if os.path.basename(compiler[0]) == "NVCC.py":
                    # NVCC.py treats .cpp as host code unless told to compile
                    # it as CUDA; qacc-func.h requires CUDA mode under nvcc.
                    compiler = compiler + ["--NVCC-compile"]
                return compiler
    for name in ("g++", "c++", "clang++"):
        path = shutil.which(name)
        if path is not None:
            return [path]
    return None

def find_include_dir():
    """Locate the installed qlat-utils headers."""
    package_dir = os.path.dirname(os.path.abspath(qu.__file__))
    include_dir = os.path.join(package_dir, "include")
    if not os.path.isfile(os.path.join(include_dir, "qlat-utils", "show.h")):
        include_dir = os.path.join(PACKAGE_DIR, "include")
    return include_dir

### -------------------------------------------------------------------

class TestShowCrc32CppContract(unittest.TestCase):
    """Compile and run the installed-header read_crc32 contract."""

    def test_read_crc32_cpp_contract(self):
        self.assertTrue(os.path.isfile(CPP_SOURCE), CPP_SOURCE)
        compiler = find_cxx()
        self.assertIsNotNone(
            compiler,
            "a C++ compiler (g++/c++/clang++ or CXX) is required for the"
            " read_crc32 test",
        )
        include_dir = find_include_dir()
        header = os.path.join(include_dir, "qlat-utils", "show.h")
        self.assertTrue(
            os.path.isfile(header),
            f"qlat-utils C++ headers are required at {header}",
        )
        with tempfile.TemporaryDirectory(prefix="qlat-utils-show-crc32-") as tmpdir:
            executable = os.path.join(tmpdir, "show-crc32")
            compile_command = compiler + [
                "-std=c++17",
                "-O0",
                "-fno-strict-aliasing",
                f"-I{include_dir}",
                CPP_SOURCE,
                "-o",
                executable,
            ]
            compiled = subprocess.run(
                compile_command,
                capture_output=True,
                text=True,
                timeout=240,
            )
            self.assertEqual(
                compiled.returncode,
                0,
                "read_crc32 C++ test compilation failed:\n"
                f"command: {compile_command}\n"
                f"stdout:\n{compiled.stdout}\n"
                f"stderr:\n{compiled.stderr}",
            )
            run_result = subprocess.run(
                [executable],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                run_result.returncode,
                0,
                "read_crc32 C++ contract checks failed:\n"
                f"stdout:\n{run_result.stdout}\n"
                f"stderr:\n{run_result.stderr}",
            )
            self.assertIn("read_crc32 C++ contract checks passed", run_result.stdout)

### -------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main()
