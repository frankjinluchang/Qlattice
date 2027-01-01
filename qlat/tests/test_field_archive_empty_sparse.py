"""Empty sparse SelectedField archive edge cases.\n
A sparse archive record whose per-node bitsets select no sites anywhere has a
bitset-only payload, so the record stores no block size (multiplicity).  Field
load must keep failing (a dense ``Field`` cannot be assembled without a
multiplicity), while ``SelectedField`` load must succeed with an empty
selection: it keeps a positive receiver multiplicity, or returns an
uninitialized empty selection when the receiver has none.  The broadcast of
that missing multiplicity was previously an MPI ``f_bcast_any`` assertion
(``ValueError: code == 0``), so these tests are meaningful at one and two
ranks and must run under both ``pytest`` and ``mpiexec -n 2 ... pytest -n 0``.
"""

import unittest

import numpy as np

import qlat as q

from .helpers import (
    begin_mpi_once,
    collective_tmp_path,
    get_size_node,
    get_total_site,
    remove_tmp_dir,
)

### -------------------------------------------------------------------

def setUpModule():
    begin_mpi_once()

class EmptySparseArchiveTest(unittest.TestCase):
    """Sparse archive records with an empty selected-site set."""

    def setUp(self):
        self.directory, self.archive = collective_tmp_path("empty-sparse")
        self.addCleanup(remove_tmp_dir, self.directory)
        self.total_site = list(get_total_site())
        self.size_node = q.Coordinate(list(get_size_node()))
        self.fsel = self._make_fsel([])
        self.sf = q.SelectedField(q.DataType.RealD, fsel=self.fsel, multiplicity=1)
        writer = q.open_fields(self.archive, "w", self.size_node)
        try:
            saved = self.sf.save(writer, field_name="empty")
            self.assertIsInstance(saved, int)
            self.assertGreater(saved, 0)
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()

    def _make_fsel(self, points):
        total_site = get_total_site()
        psel = q.PointsSelection(
            q.Coordinate(list(total_site)), [list(p) for p in points]
        )
        return q.FieldSelection(psel)

    def _open_reader(self):
        return q.open_fields(self.archive, "r", self.size_node)

    def test_saved_record_is_sparse(self):
        reader = self._open_reader()
        try:
            self.assertEqual(reader.list(), ["empty"])
            self.assertTrue(reader.is_sparse_field("empty"))
        finally:
            reader.close()

    def test_selected_field_load_keeps_positive_receiver_multiplicity(self):
        reader = self._open_reader()
        try:
            target = q.SelectedField(q.DataType.RealD, fsel=self.fsel, multiplicity=1)
            ret = target.load(reader, field_name="empty")
        finally:
            reader.close()
        self.assertIsInstance(ret, int)
        self.assertGreater(ret, 0)
        self.assertTrue(target.initialized)
        self.assertEqual(target.n_elems, 0)
        self.assertEqual(target.multiplicity, 1)
        self.assertTrue(target.fsel.initialized)
        self.assertEqual(target.fsel.n_elems, 0)
        self.assertEqual(np.asarray(target).shape, (0, 1))

    def test_selected_field_load_without_receiver_selection(self):
        reader = self._open_reader()
        try:
            target = q.SelectedField(q.DataType.RealD, fsel=None, multiplicity=0)
            self.assertFalse(target.initialized)
            ret = target.load(reader, field_name="empty")
        finally:
            reader.close()
        self.assertIsInstance(ret, int)
        self.assertGreater(ret, 0)
        self.assertFalse(target.initialized)
        self.assertEqual(target.multiplicity, 0)
        self.assertEqual(target.n_elems, 0)
        self.assertTrue(target.fsel.initialized)
        self.assertEqual(target.fsel.n_elems, 0)
        self.assertEqual(np.asarray(target).shape, (0, 0))

    def test_field_load_still_fails_without_multiplicity(self):
        reader = self._open_reader()
        try:
            target = q.Field(q.DataType.RealD)
            with self.assertRaises(ValueError) as ctx:
                target.load(reader, field_name="empty")
        finally:
            reader.close()
        message = str(ctx.exception)
        self.assertIn("no selected points", message)
        self.assertNotIn("code == 0", message)
        self.assertFalse(target.initialized)

    def test_loading_empty_record_into_nonempty_receiver_selection_fails(self):
        # The selected site lives on rank 0 only at two ranks; the rejection
        # must still be collective (the other rank must not silently succeed).
        fsel_nonempty = self._make_fsel([[0, 0, 0, 0]])
        reader = self._open_reader()
        try:
            target = q.SelectedField(
                q.DataType.RealD, fsel=fsel_nonempty, multiplicity=1
            )
            with self.assertRaises(ValueError) as ctx:
                target.load(reader, field_name="empty")
        finally:
            reader.close()
        self.assertIn("receiver selection", str(ctx.exception))

if __name__ == "__main__":
    unittest.main()
