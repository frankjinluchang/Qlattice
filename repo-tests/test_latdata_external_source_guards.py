"""Repository-level LatData source guards that read files outside qlat-utils.\n
These checks inspect ``examples-cpp/lat-data/main.cpp`` and the sibling
packages' Cython extern declarations, so they moved out of the qlat-utils test
suite and run here with the full checkout available.  They never skip when a
required repository file is missing.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_helpers import REPO_ROOT

LAT_DATA_EXAMPLE = REPO_ROOT / "examples-cpp" / "lat-data" / "main.cpp"
SIBLING_PXD_PATHS = (
    REPO_ROOT / "qlat" / "qlat" / "everything.pxd",
    REPO_ROOT / "qlat-grid" / "qlat_grid" / "everything.pxd",
    REPO_ROOT / "qlat-cps" / "qlat_cps" / "everything.pxd",
)

class LatDataExternalSourceGuardsTest(unittest.TestCase):
    """LatData guards for files that live outside the qlat-utils tree."""

    def test_latdata_example_has_no_removed_symbols(self):
        self.assertTrue(
            LAT_DATA_EXAMPLE.is_file(),
            f"LatData example is missing: {LAT_DATA_EXAMPLE}",
        )
        text = LAT_DATA_EXAMPLE.read_text(encoding="utf-8")
        for removed in (
            "LatDataMpiStatus",
            "LatDataErrorKind",
            "LatDataInvalidArgument",
            "LatDataRuntimeError",
            "LatDataCollectiveError",
            "check_logical_metadata",
            "from_payload",
            "element_to_data_type",
        ):
            with self.subTest(lat_data_removed=removed):
                self.assertNotIn(removed, text)
        self.assertIn("check_consistency", text)

    def test_latdata_example_avoids_private_header_constants(self):
        self.assertTrue(
            LAT_DATA_EXAMPLE.is_file(),
            f"LatData example is missing: {LAT_DATA_EXAMPLE}",
        )
        text = LAT_DATA_EXAMPLE.read_text(encoding="utf-8")
        for name in (
            "lat_data_header",
            "lat_data_int_header",
            "lat_data_long_header",
            "lat_data_real_f_header",
        ):
            self.assertNotIn(name, text)

    def test_sibling_cython_externs_use_latdata_handler(self):
        for path in SIBLING_PXD_PATHS:
            self.assertTrue(
                path.is_file(),
                f"sibling Cython extern source is missing: {path}",
            )
            text = path.read_text(encoding="utf-8")
            with self.subTest(pxd=str(path.relative_to(REPO_ROOT))):
                bad_lines = [
                    line.strip()
                    for line in text.splitlines()
                    if "except +" in line and "except +qlat_latdata_handler" not in line
                ]
                self.assertEqual(bad_lines, [])

if __name__ == "__main__":
    unittest.main()
