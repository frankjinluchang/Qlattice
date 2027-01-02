"""PointsSelection legacy ``.txt`` reader validation.\n
The legacy text format is an ASCII count line followed by one five-integer line
per point.  A binary ``.lati`` file (which starts with a LatData shebang) used
to be accepted as a zero-point selection because the count line was parsed with
``read_long``, whose failed extraction leaves 0.  The reader now validates the
count and each point row strictly and raises ``ValueError``; valid legacy files
still load.  These tests are rank-aware: malformed inputs are read with
``is_sync_node=False`` so every rank validates locally, and the default
rank-0 read path propagates parse failures to every rank through the
collective error protocol.  The valid file is exercised with both the
collective and local forms.
"""

import os
import shutil
import unittest

import numpy as np

import qlat as q

from .helpers import (
    begin_mpi_once,
    collective_tmp_path,
    get_total_site,
    remove_tmp_dir,
)

### -------------------------------------------------------------------

def setUpModule():
    begin_mpi_once()

class PointsSelectionLegacyTxtTest(unittest.TestCase):
    """Legacy ASCII ``.txt`` serialization and validation."""

    def setUp(self):
        self.directory, _ = collective_tmp_path("psel-txt")
        self.addCleanup(remove_tmp_dir, self.directory)
        self.total_site = list(get_total_site())
        self.geo = q.Geometry(q.Coordinate(list(self.total_site)))
        self.points = [[0, 0, 0, 0], [1, 0, 1, 1]]
        self.psel = q.PointsSelection(
            q.Coordinate(list(self.total_site)),
            [list(p) for p in self.points],
        )

    def _write_bytes_on_rank0(self, name, data):
        path = os.path.join(self.directory, name)
        if q.get_id_node() == 0:
            with open(path, "wb") as fp:
                fp.write(data)
        q.get_comm().Barrier()
        return path

    def test_valid_txt_round_trip(self):
        path = os.path.join(self.directory, "psel.txt")
        self.assertIsNone(self.psel.save(path))
        q.get_comm().Barrier()
        for is_sync_node in (True, False):
            with self.subTest(is_sync_node=is_sync_node):
                loaded = q.PointsSelection()
                self.assertIsNone(
                    loaded.load(path, geo=self.geo, is_sync_node=is_sync_node)
                )
                self.assertEqual(loaded.total_site.to_list(), list(self.total_site))
                np.testing.assert_array_equal(
                    np.asarray(loaded.xg_arr, dtype=np.int64),
                    np.asarray(self.points, dtype=np.int64),
                )
        q.get_comm().Barrier()

    def test_binary_lati_renamed_to_txt_raises_value_error(self):
        lati_path = os.path.join(self.directory, "psel.lati")
        self.psel.save(lati_path)
        q.get_comm().Barrier()
        bad_path = os.path.join(self.directory, "binary-as-txt.txt")
        if q.get_id_node() == 0:
            shutil.copyfile(lati_path, bad_path)
        q.get_comm().Barrier()
        target = q.PointsSelection()
        with self.assertRaises(ValueError):
            target.load(bad_path, geo=self.geo, is_sync_node=False)
        # The default rank-0 read path broadcasts a parse failure so every
        # rank raises instead of leaving the other ranks waiting in bcast.
        with self.assertRaises(ValueError):
            q.PointsSelection().load(bad_path, geo=self.geo)

    def test_malformed_count_lines_and_rows_raise_value_error(self):
        cases = {
            "empty.txt": b"",
            "shebang-garbage.txt": b"#!/usr/bin/env lat-io-int-glimpse\n",
            "not-a-number.txt": b"not-a-number\n",
            "trailing-text.txt": b"2x\n    0 0 0 0 0\n    1 1 0 1 1\n",
            "negative-count.txt": b"-1\n",
            "count-too-large.txt": b"2\n    0 0 0 0 0\n",
            "short-row.txt": b"1\n    0 0 0 0\n",
            "non-integer-row.txt": b"1\n    0 x 0 0 0\n",
            "wrong-index.txt": b"1\n    1 0 0 0 0\n",
        }
        for name, content in cases.items():
            with self.subTest(case=name):
                path = self._write_bytes_on_rank0(name, content)
                target = q.PointsSelection()
                with self.assertRaises(ValueError):
                    target.load(path, geo=self.geo, is_sync_node=False)

    def test_valid_txt_with_surrounding_whitespace_and_trailing_lines(self):
        path = self._write_bytes_on_rank0(
            "whitespace.txt",
            b"  2  \n    0      0   0   0   0\n"
            b"    1      1   0   1   1\n"
            b"trailing line is ignored\n",
        )
        loaded = q.PointsSelection()
        self.assertIsNone(loaded.load(path, geo=self.geo, is_sync_node=False))
        self.assertEqual(loaded.n_points, 2)
        np.testing.assert_array_equal(
            np.asarray(loaded.xg_arr, dtype=np.int64),
            np.asarray(self.points, dtype=np.int64),
        )

if __name__ == "__main__":
    unittest.main()
