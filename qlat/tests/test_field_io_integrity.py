"""Format-integrity tests for the qlat field archives and special formats.\n
The frozen-format module checks reading/writing old fixtures and the
``test_compressed_eigen`` module checks save/load.  This module adds the
lifecycle and failure-path coverage that the archive, ``LatData``, compressed
eigen and NERSC/CPS formats were missing:\n
* shuffled-archive append, duplicate records (last write wins), truncation,
  index deletion/rebuild, a stale subset index completed by scanning,
  truncated-record repair, ignored garbage tails and cross-partition reads at
  every rank count;
* crafted malformed archive records that reach the dense precision-size check
  and the selected-shard block-size disagreement check, including their
  collective propagation across ranks;
* a CRC-only ``LatData`` payload corruption rejected on all ranks (the
  existing qlat test covers garbage and truncation, not a wrong CRC);
* a successful compressed-eigen repartition from an alternative node layout to
  the current node layout, followed by public load/save and a same-grid no-op;
* NERSC gauge-field and CPS gauge-transformation failure paths: malformed
  headers (``ValueError``) and missing files (return 0, uninitialized target).\n
All tests are rank-aware and run at 1, 2, 4 and 8 ranks.  They avoid the known
empty-local-selected-shard loader defect by giving every rank one selected
point, and only use public APIs on files under the shared collective temporary
directory.
"""

import math
import struct
import unittest
import zlib
from pathlib import Path

import numpy as np

import qlat as q

from .helpers import (
    begin_mpi_once,
    collective_tmp_dir,
    get_size_node,
    get_total_site,
    remove_tmp_dir,
)
from .test_compressed_eigen import (
    _expected_files,
    _read_tree,
    _write_fixture,
)

### -------------------------------------------------------------------

#: Cross-partition archive grids.  Every default MPI node decomposition has
#: even extents (two sites per node direction), so these one-/two-node grids
#: divide ``get_total_site()`` at every rank count.
CROSS_PARTITION_GRIDS = (
    [1, 1, 1, 1],
    [1, 1, 1, 2],
    [1, 1, 2, 1],
    [1, 2, 1, 1],
)

### -------------------------------------------------------------------

def setUpModule():
    begin_mpi_once()

def _fill_exact(arr, seed=0):
    """Fill ``arr`` with small values exactly representable in its dtype."""
    kind = arr.dtype.kind
    n = arr.size
    idx = np.arange(n, dtype=np.int64) + int(seed)
    if kind == "c":
        flat = (0.25 * (idx % 7) - 0.5) + 1j * (0.125 * (idx % 5) - 0.25)
    elif kind == "f":
        flat = 0.25 * (idx % 7) - 0.5
    elif kind in "iu":
        flat = (idx % 11) - 5
    else:
        raise TypeError(f"unexpected fill dtype {arr.dtype}")
    arr[...] = flat.astype(arr.dtype).reshape(arr.shape)

def _make_geometry():
    return q.Geometry(q.Coordinate(list(get_total_site())))

def _per_node_points(total_site, size_node):
    """Return one selection point owned by every MPI node."""
    num_node = q.get_num_node()
    points = []
    for node_id in range(num_node):
        point = []
        for axis in range(4):
            extent = total_site[axis] // size_node[axis]
            node_coord = (node_id // int(np.prod(size_node[:axis]))) % size_node[axis]
            point.append(int(node_coord) * int(extent))
        points.append(point)
    return points

def _make_selection():
    total_site = list(get_total_site())
    size_node = list(get_size_node())
    psel = q.PointsSelection(
        q.Coordinate(total_site), _per_node_points(total_site, size_node)
    )
    return q.FieldSelection(psel)

def _make_dense(dtype_name="RealD", multiplicity=1, seed=0):
    geo = _make_geometry()
    dtype = getattr(q.DataType, dtype_name)
    field = q.Field(dtype, geo=geo, multiplicity=multiplicity)
    arr = np.asarray(field)
    _fill_exact(arr, seed=seed)
    return geo, field, arr.copy()

def _make_selected(fsel, seed=0):
    geo = _make_geometry()
    dtype = q.DataType.RealD
    sf = q.SelectedField(dtype, fsel=fsel, multiplicity=2)
    arr = np.asarray(sf)
    _fill_exact(arr, seed=seed)
    return geo, sf, arr.copy()

def _site_flat_index(coord, total_site):
    x, y, z, t = (int(v) for v in coord)
    lx, ly, lz, _ = (int(v) for v in total_site)
    return x + lx * (y + ly * (z + lz * t))

def _data_files(root):
    """Return the node part-files (``<node_dir>/<file_id>``) of an archive."""
    return sorted(
        path
        for path in Path(root).rglob("*")
        if path.is_file() and path.parent.name.isdigit() and path.name.isdigit()
    )

def _remove_index_files(root):
    for path in Path(root).glob("index.qar*"):
        if path.is_file():
            path.unlink()

def _write_on_rank0(path, data):
    if q.get_id_node() == 0:
        Path(path).write_bytes(data)
    q.get_comm().Barrier()

def _archive_node_volume(total_site, grid):
    """Sites in one archive node of a ``total_site``/``grid`` layout."""
    volume = 1
    for axis in range(4):
        extent = int(total_site[axis])
        n_nodes = int(grid[axis])
        if extent % n_nodes != 0:
            raise AssertionError(
                f"total_site[{axis}]={extent} is not divisible by grid[{axis}]={n_nodes}"
            )
        volume *= extent // n_nodes
    return volume

def _crafted_record_bytes(field_name, total_site, grid, payload, sparse=False):
    """Serialize one archive record with an arbitrary (crafted) payload.\n
    Layout: ``<i name_len><name+NUL><I crc32><i nd=4><4i total_site>
    <4i grid><q payload_len><payload>``.  A sparse record negates the first
    ``total_site`` component, exactly as the writer does for selected fields.
    """
    name = field_name.encode("utf-8") + b"\0"
    header_site = [int(v) for v in total_site]
    if sparse:
        header_site[0] = -header_site[0]
    payload = bytes(payload)
    return b"".join(
        (
            struct.pack("<i", len(name)),
            name,
            struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF),
            struct.pack("<i", 4),
            struct.pack("<4i", *header_site),
            struct.pack("<4i", *[int(v) for v in grid]),
            struct.pack("<q", len(payload)),
            payload,
        )
    )

def _write_crafted_archive(path, field_name, grid, total_site, payloads, sparse=False):
    """Create an archive skeleton, then replace its node records with crafts.\n
    The skeleton supplies ``geon-info.txt`` and the node directory layout while
    the normal writer is still valid; removing ``index.qar`` forces the reader
    to scan the crafted per-node records.  Payloads are matched to sorted node
    files, i.e. node ``0`` first.
    """
    grid = [int(v) for v in grid]
    total_site = [int(v) for v in total_site]
    writer = q.open_fields(str(path), "w", q.Coordinate(grid))
    writer.close()
    q.get_comm().Barrier()
    files = _data_files(path)
    if len(files) != len(payloads):
        raise AssertionError(
            f"expected {len(payloads)} archive node files, found {len(files)}"
        )
    if q.get_id_node() == 0:
        _remove_index_files(path)
        for node_file, payload in zip(files, payloads):
            node_file.write_bytes(
                _crafted_record_bytes(
                    field_name,
                    total_site,
                    grid,
                    payload,
                    sparse=sparse,
                )
            )
    q.get_comm().Barrier()

def _fill_dense_global(field, geo):
    """Fill a two-component RealD field from the global site coordinate."""
    arr = np.asarray(field)
    total_site = [int(v) for v in geo.total_site.to_list()]
    for row in range(arr.shape[0]):
        coord = geo.g_coordinate_from_index(row).to_list()
        g = _site_flat_index(coord, total_site)
        arr[row, 0] = 0.25 * (g % 17) - 2.0
        arr[row, 1] = 0.5 * (g % 13) - 3.0

def _fill_selected_global(sf, geo):
    """Fill a selected two-component field from the selected global sites."""
    arr = np.asarray(sf)
    total_site = [int(v) for v in geo.total_site.to_list()]
    for row, local_index in enumerate(sf.fsel.indices):
        coord = geo.g_coordinate_from_index(int(local_index)).to_list()
        g = _site_flat_index(coord, total_site)
        arr[row, 0] = 0.25 * (g % 17) - 2.0
        arr[row, 1] = 0.5 * (g % 13) - 3.0

### -------------------------------------------------------------------

class ArchiveLifecycleTest(unittest.TestCase):
    """Shuffled field-archive append, truncation, index and repair paths."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_append_duplicates_and_truncate(self):
        _make_geometry()
        grid = q.Coordinate(list(get_size_node()))
        dup_path = self.tmp / "duplicate_archive"
        _, fa, arr_a = _make_dense(seed=1)
        _, fb, _arr_b = _make_dense(seed=2)
        writer = q.open_fields(str(dup_path), "w", grid)
        try:
            ret_a = fa.save(writer, field_name="a")
            ret_b = fb.save(writer, field_name="b")
            self.assertGreater(ret_a, 0)
            self.assertGreater(ret_b, 0)
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(dup_path)), ["a", "b"])
        self.assertFalse(q.fields_has_duplicates(str(dup_path)))
        # Append a second record with the same name: the archive records both
        # names, reports the duplicate and reads resolve to the last write.
        _, fc, arr_c = _make_dense(seed=7)
        writer = q.open_fields(str(dup_path), "a")
        try:
            ret_c = writer.write("a", fc)
            self.assertIsInstance(ret_c, int)
            self.assertGreater(ret_c, 0)
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(dup_path)), ["a", "b", "a"])
        self.assertTrue(q.fields_has_duplicates(str(dup_path)))
        reader = q.open_fields(str(dup_path), "r")
        try:
            self.assertEqual(reader.list(), ["a", "b", "a"])
            self.assertTrue(reader.has_duplicates())
            self.assertTrue(reader.has("a"))
            self.assertFalse(reader.has("missing"))
            target = q.Field(q.DataType.RealD)
            ret = reader.read("a", target)
            self.assertIsInstance(ret, int)
            self.assertGreater(ret, 0)
            np.testing.assert_array_equal(np.asarray(target), arr_c)
            self.assertFalse(np.array_equal(np.asarray(target), arr_a))
        finally:
            reader.close()
        # Truncation keeps a valid prefix of the stored record list.
        trunc_path = self.tmp / "truncate_archive"
        _, f1, arr1 = _make_dense(seed=10)
        _, f2, arr2 = _make_dense(seed=11)
        _, f3, _ = _make_dense(seed=12)
        writer = q.open_fields(str(trunc_path), "w", grid)
        try:
            f1.save(writer, field_name="one")
            f2.save(writer, field_name="two")
            f3.save(writer, field_name="three")
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        ret = q.truncate_fields(str(trunc_path), ["one", "two"])
        self.assertIsNone(ret)
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(trunc_path)), ["one", "two"])
        self.assertFalse(q.fields_has_duplicates(str(trunc_path)))
        reader = q.open_fields(str(trunc_path), "r")
        try:
            self.assertTrue(reader.has("one"))
            self.assertTrue(reader.has("two"))
            self.assertFalse(reader.has("three"))
            target = q.Field(q.DataType.RealD)
            reader.read("one", target)
            np.testing.assert_array_equal(np.asarray(target), arr1)
            reader.read("two", target)
            np.testing.assert_array_equal(np.asarray(target), arr2)
        finally:
            reader.close()
        with self.assertRaisesRegex(RuntimeError, "truncate_fields: error 2"):
            q.truncate_fields(str(trunc_path), ["two"])
        with self.assertRaisesRegex(RuntimeError, "truncate_fields: error 1"):
            q.truncate_fields(str(trunc_path), ["one", "two", "three"])

    def test_truncated_record_repair_and_garbage_tail(self):
        _make_geometry()
        grid = q.Coordinate(list(get_size_node()))
        trunc_path = self.tmp / "truncated_archive"
        _, fa, arr_a = _make_dense(seed=20)
        _, fb, arr_b = _make_dense(seed=21)
        writer = q.open_fields(str(trunc_path), "w", grid)
        try:
            fa.save(writer, field_name="a")
            fb.save(writer, field_name="b")
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        data_files = _data_files(trunc_path)
        self.assertGreater(len(data_files), 0)
        for path in data_files:
            self.assertGreater(path.stat().st_size, 0)
        # Remove the index so the reader scans the part-files from offset 0,
        # then cut the last byte of every node's last record.
        if q.get_id_node() == 0:
            _remove_index_files(trunc_path)
            for path in data_files:
                size = path.stat().st_size
                with open(path, "r+b") as fp:
                    fp.truncate(size - 1)
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(trunc_path)), ["a", "b"])
        self.assertEqual(
            q.check_fields(str(trunc_path), is_check_all=True),
            ["a"],
        )
        repaired = q.properly_truncate_fields(
            str(trunc_path),
            is_check_all=False,
            is_only_check=False,
        )
        self.assertEqual(repaired, ["a"])
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(trunc_path)), ["a"])
        self.assertFalse(q.fields_has_duplicates(str(trunc_path)))
        reader = q.open_fields(str(trunc_path), "r")
        try:
            self.assertTrue(reader.has("a"))
            self.assertFalse(reader.has("b"))
            target = q.Field(q.DataType.RealD)
            ret = reader.read("a", target)
            self.assertIsInstance(ret, int)
            self.assertGreater(ret, 0)
            np.testing.assert_array_equal(np.asarray(target), arr_a)
        finally:
            reader.close()
        # A malformed tail (here a zero tag followed by junk) must be ignored
        # by the read-through scan and by the skip-based consistency checks.
        garbage_path = self.tmp / "garbage_tail_archive"
        writer = q.open_fields(str(garbage_path), "w", grid)
        try:
            fa.save(writer, field_name="a")
            fb.save(writer, field_name="b")
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        garbage_files = _data_files(garbage_path)
        self.assertGreater(len(garbage_files), 0)
        if q.get_id_node() == 0:
            _remove_index_files(garbage_path)
            for path in garbage_files:
                with open(path, "ab") as fp:
                    fp.write(b"\x00\x00\x00\x00garbage-tail")
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(garbage_path)), ["a", "b"])
        self.assertEqual(
            q.check_fields(str(garbage_path), is_check_all=True),
            ["a", "b"],
        )
        self.assertEqual(
            q.check_fields(str(garbage_path), is_check_all=False),
            ["a", "b"],
        )
        self.assertEqual(
            q.properly_truncate_fields(
                str(garbage_path),
                is_check_all=False,
                is_only_check=False,
            ),
            ["a", "b"],
        )
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(garbage_path)), ["a", "b"])
        self.assertFalse(q.fields_has_duplicates(str(garbage_path)))
        reader = q.open_fields(str(garbage_path), "r")
        try:
            target = q.Field(q.DataType.RealD)
            reader.read("a", target)
            np.testing.assert_array_equal(np.asarray(target), arr_a)
            reader.read("b", target)
            np.testing.assert_array_equal(np.asarray(target), arr_b)
        finally:
            reader.close()

    def test_append_to_missing_archive_requires_grid(self):
        grid = q.Coordinate(list(get_size_node()))
        missing = self.tmp / "missing_append_archive"
        with self.assertRaisesRegex(
            ValueError,
            "new_size_node.*required.*appending to a new archive",
        ):
            q.open_fields(str(missing), "a")
        q.get_comm().Barrier()
        self.assertFalse(missing.exists())
        with self.assertRaisesRegex(
            ValueError,
            "new_size_node.*required.*appending to a new archive",
        ):
            q.ShuffledFieldsWriter(str(missing), is_append=True)
        q.get_comm().Barrier()
        self.assertFalse(missing.exists())
        writer = q.open_fields(str(missing), "a", grid)
        try:
            _, field, expected = _make_dense(seed=70)
            ret = field.save(writer, field_name="a")
            self.assertIsInstance(ret, int)
            self.assertGreater(ret, 0)
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(missing)), ["a"])
        reader = q.open_fields(str(missing), "r")
        try:
            target = q.Field(q.DataType.RealD)
            ret = reader.read("a", target)
            self.assertGreater(ret, 0)
            np.testing.assert_array_equal(np.asarray(target), expected)
        finally:
            reader.close()

    def test_missing_index_readthrough_and_rebuild(self):
        _make_geometry()
        fsel = _make_selection()
        grid = q.Coordinate(list(get_size_node()))
        archive = self.tmp / "index_archive"
        _, fa, arr_a = _make_dense(seed=30)
        _, fb, arr_b = _make_dense(seed=31)
        _, sf, arr_s = _make_selected(fsel, seed=32)
        writer = q.open_fields(str(archive), "w", grid)
        try:
            fa.save(writer, field_name="a")
            fb.save(writer, field_name="b")
            sf.save(writer, field_name="s")
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        index_path = archive / "index.qar"
        self.assertTrue(index_path.is_file())
        if q.get_id_node() == 0:
            _remove_index_files(archive)
        q.get_comm().Barrier()
        self.assertFalse(index_path.exists())
        self.assertEqual(q.list_fields(str(archive)), ["a", "b", "s"])
        self.assertFalse(q.fields_has_duplicates(str(archive)))
        #
        def check_contents():
            reader = q.open_fields(str(archive), "r")
            try:
                self.assertEqual(reader.list(), ["a", "b", "s"])
                target = q.Field(q.DataType.RealD)
                ret = reader.read("a", target)
                self.assertGreater(ret, 0)
                np.testing.assert_array_equal(np.asarray(target), arr_a)
                ret = reader.read("b", target)
                self.assertGreater(ret, 0)
                np.testing.assert_array_equal(np.asarray(target), arr_b)
                sel_target = q.SelectedField(q.DataType.RealD, fsel=None)
                ret = reader.read("s", sel_target)
                self.assertGreater(ret, 0)
                np.testing.assert_array_equal(np.asarray(sel_target), arr_s)
                self.assertTrue(q.is_matching_fsel(sel_target.fsel, fsel))
            finally:
                reader.close()
        #
        check_contents()
        q.fields_build_index(str(archive))
        q.get_comm().Barrier()
        self.assertTrue(index_path.is_file())
        self.assertEqual(q.list_fields(str(archive)), ["a", "b", "s"])
        check_contents()

    def test_stale_subset_index_is_completed_by_scan(self):
        grid = q.Coordinate(list(get_size_node()))
        stale_source = self.tmp / "stale_index_source"
        archive = self.tmp / "stale_index_archive"
        _, fa, arr_a = _make_dense(seed=40)
        _, fb, arr_b = _make_dense(seed=41)
        writer = q.open_fields(str(stale_source), "w", grid)
        try:
            fa.save(writer, field_name="a")
            writer.flush()
        finally:
            writer.close()
        writer = q.open_fields(str(archive), "w", grid)
        try:
            fa.save(writer, field_name="a")
            fb.save(writer, field_name="b")
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        # Keep the older index (it knows about "a" only) and let the reader
        # discover the trailing "b" record by scanning from the index's
        # high-water mark.
        if q.get_id_node() == 0:
            for name in ("index.qar", "index.qar.idx"):
                source = stale_source / name
                if source.is_file():
                    (archive / name).write_bytes(source.read_bytes())
        q.get_comm().Barrier()
        self.assertEqual(q.list_fields(str(archive)), ["a", "b"])
        self.assertFalse(q.fields_has_duplicates(str(archive)))
        reader = q.open_fields(str(archive), "r")
        try:
            self.assertEqual(reader.list(), ["a", "b"])
            target = q.Field(q.DataType.RealD)
            ret = reader.read("a", target)
            self.assertGreater(ret, 0)
            np.testing.assert_array_equal(np.asarray(target), arr_a)
            ret = reader.read("b", target)
            self.assertGreater(ret, 0)
            np.testing.assert_array_equal(np.asarray(target), arr_b)
        finally:
            reader.close()

    def test_malformed_index_falls_back_to_scan_collectively(self):
        _make_geometry()
        fsel = _make_selection()
        grid = q.Coordinate(list(get_size_node()))
        archive = self.tmp / "malformed_index_archive"
        _, fa, arr_a = _make_dense(seed=60)
        _, fb, arr_b = _make_dense(seed=61)
        _, sf, arr_s = _make_selected(fsel, seed=62)
        writer = q.open_fields(str(archive), "w", grid)
        try:
            fa.save(writer, field_name="a")
            fb.save(writer, field_name="b")
            sf.save(writer, field_name="s")
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        #
        def check_contents():
            self.assertEqual(q.list_fields(str(archive)), ["a", "b", "s"])
            self.assertFalse(q.fields_has_duplicates(str(archive)))
            reader = q.open_fields(str(archive), "r")
            try:
                self.assertEqual(reader.list(), ["a", "b", "s"])
                target = q.Field(q.DataType.RealD)
                ret = reader.read("a", target)
                self.assertGreater(ret, 0)
                np.testing.assert_array_equal(np.asarray(target), arr_a)
                ret = reader.read("b", target)
                self.assertGreater(ret, 0)
                np.testing.assert_array_equal(np.asarray(target), arr_b)
                sel_target = q.SelectedField(q.DataType.RealD, fsel=None)
                ret = reader.read("s", sel_target)
                self.assertGreater(ret, 0)
                np.testing.assert_array_equal(np.asarray(sel_target), arr_s)
                self.assertTrue(q.is_matching_fsel(sel_target.fsel, fsel))
            finally:
                reader.close()
        #
        # A structurally valid QAR file whose entry payload is not a field
        # index reaches the rank-0 index parser before its broadcasts.
        if q.get_id_node() == 0:
            _remove_index_files(archive)
            qar = q.open_qar(str(archive / "index.qar"), "w")
            try:
                qar.write("0", "", b"not a field index payload\n")
            finally:
                qar.close()
        q.get_comm().Barrier()
        check_contents()
        # An unreadable index.qar must also fall back to the data-file scan.
        if q.get_id_node() == 0:
            _remove_index_files(archive)
            (archive / "index.qar").write_bytes(b"not a qar archive")
        q.get_comm().Barrier()
        check_contents()
        # The fallback reader can rebuild a good index from the valid records.
        q.fields_build_index(str(archive))
        q.get_comm().Barrier()
        self.assertTrue((archive / "index.qar").is_file())
        check_contents()

    def test_cross_partition_archives(self):
        total_site = list(get_total_site())
        for grid in CROSS_PARTITION_GRIDS:
            for axis in range(4):
                self.assertEqual(total_site[axis] % grid[axis], 0)
        geo = _make_geometry()
        fsel = _make_selection()
        dense_ref = q.Field(q.DataType.RealD, geo=geo, multiplicity=2)
        _fill_dense_global(dense_ref, geo)
        dense_expected = np.asarray(dense_ref).copy()
        sel_ref = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=2)
        _fill_selected_global(sel_ref, geo)
        sel_expected = np.asarray(sel_ref).copy()
        for grid in CROSS_PARTITION_GRIDS:
            tag = "_".join(str(x) for x in grid)
            with self.subTest(grid=grid):
                archive = self.tmp / f"cross_{tag}"
                writer = q.open_fields(str(archive), "w", q.Coordinate(list(grid)))
                try:
                    dense_ref.save(writer, field_name="dense")
                    sel_ref.save(writer, field_name="selected")
                    writer.flush()
                finally:
                    writer.close()
                q.get_comm().Barrier()
                reader = q.open_fields(str(archive), "r")
                try:
                    self.assertEqual(reader.new_size_node().to_list(), grid)
                    self.assertEqual(reader.list(), ["dense", "selected"])
                    self.assertFalse(reader.has_duplicates())
                    target = q.Field(q.DataType.RealD)
                    ret = reader.read("dense", target)
                    self.assertIsInstance(ret, int)
                    self.assertGreater(ret, 0)
                    self.assertEqual(int(target.multiplicity), 2)
                    self.assertEqual(list(target.total_site), total_site)
                    np.testing.assert_array_equal(np.asarray(target), dense_expected)
                    sel_target = q.SelectedField(q.DataType.RealD, fsel=None)
                    ret = reader.read("selected", sel_target)
                    self.assertIsInstance(ret, int)
                    self.assertGreater(ret, 0)
                    self.assertEqual(int(sel_target.multiplicity), 2)
                    self.assertEqual(list(sel_target.total_site), total_site)
                    self.assertEqual(int(sel_target.n_elems), int(fsel.n_elems))
                    self.assertTrue(q.is_matching_fsel(sel_target.fsel, fsel))
                    np.testing.assert_array_equal(np.asarray(sel_target), sel_expected)
                finally:
                    reader.close()

### -------------------------------------------------------------------

class CraftedArchiveBranchTest(unittest.TestCase):
    """Crafted malformed records for the archive defensive branches."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_dense_payload_not_divisible_by_precision_size(self):
        field_name = "dense_bad"
        grid = [1, 1, 1, 2]
        total_site = list(get_total_site())
        local_volume = _archive_node_volume(total_site, grid)
        # Node 0 has one byte per site, which is not divisible by
        # sizeof(RealD)=8; node 1 is a valid multiplicity-1 RealD payload.
        payloads = [bytes(local_volume), bytes(local_volume * 8)]
        archive = self.tmp / "dense_bad_archive"
        _write_crafted_archive(
            archive, field_name, grid, total_site, payloads, sparse=False
        )
        reader = q.open_fields(str(archive), "r")
        try:
            target = q.Field(q.DataType.RealD)
            with self.assertRaisesRegex(
                ValueError,
                r"archive payload 1 bytes is not divisible by "
                r"sizeof\(M\)=8 for dtype 'RealD'",
            ):
                target.load(reader, field_name=field_name)
        finally:
            reader.close()
        q.get_comm().Barrier()

    def test_selected_shard_payload_block_size_disagreement(self):
        field_name = "sel_bad"
        # Two archive nodes: at two ranks each rank owns one shard, so the
        # disagreement is visible only across ranks and must still surface as
        # the intended collective ValueError.
        grid = [1, 1, 1, 2]
        total_site = list(get_total_site())
        local_volume = _archive_node_volume(total_site, grid)
        nbytes = 1 + (local_volume - 1) // 8
        bitset = bytearray(nbytes)
        bitset[0] = 1
        selected_prefix = bytes(bitset)
        # One selected block per node: multiplicity 1 on node 0, 2 on node 1.
        payloads = [
            selected_prefix + bytes(8),
            selected_prefix + bytes(16),
        ]
        archive = self.tmp / "selected_shard_disagreement"
        _write_crafted_archive(
            archive, field_name, grid, total_site, payloads, sparse=True
        )
        reader = q.open_fields(str(archive), "r")
        try:
            target = q.SelectedField(q.DataType.RealD, fsel=None)
            with self.assertRaisesRegex(
                ValueError,
                r"selected archive shards disagree on block size "
                r"\(1 vs 2\) for field 'sel_bad'",
            ):
                target.load(reader, field_name=field_name)
        finally:
            reader.close()
        q.get_comm().Barrier()

### -------------------------------------------------------------------

class LatDataCrcOnlyTest(unittest.TestCase):
    """CRC-only corruption at the qlat public ``LatData`` boundary."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_crc_mismatch_rejected_by_str_and_file_loads(self):
        ld = q.mk_lat_data([["x", 2]], dtype=q.DataType.RealD)
        arr = np.asarray(ld)
        arr[...] = [1.0, -2.5]
        blob = bytearray(ld.save_str())
        marker = b"END_HEADER\n"
        payload_start = blob.index(marker) + len(marker)
        self.assertGreater(len(blob), payload_start)
        blob[payload_start] ^= 0xFF
        bad_blob = bytes(blob)
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            q.LatData().load_str(bad_blob)
        bad_path = self.tmp / "bad_crc.lat"
        _write_on_rank0(bad_path, bad_blob)
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            q.LatData().load(bad_path)
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            q.load_lat_data(bad_path)
        # A following valid load shows the collective error state is healthy.
        good_path = self.tmp / "good.lat"
        _write_on_rank0(good_path, ld.save_str())
        good = q.LatData()
        good.load(good_path)
        self.assertEqual(good.dtype, q.DataType.RealD)
        np.testing.assert_array_equal(np.asarray(good), np.asarray(ld))

### -------------------------------------------------------------------

class CompressedEigenRepartitionTest(unittest.TestCase):
    """Successful compressed-eigen repartition and same-grid no-op."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_repartition_to_current_grid_roundtrip(self):
        current_grid = [int(x) for x in get_size_node()]
        total_site = (4, 2, 2, 4)
        source_grid = [1, 1, 1, 1] if current_grid != [1, 1, 1, 1] else [1, 1, 1, 2]
        node_site = tuple(total_site[i] // source_grid[i] for i in range(4))
        target_node_site = tuple(total_site[i] // current_grid[i] for i in range(4))
        # The fixture's block lattice has to divide both the source node
        # geometry and the target node geometry, whose shapes differ by the
        # rank count.
        block_site = tuple(
            math.gcd(node_site[i], target_node_site[i]) for i in range(4)
        )
        self.assertNotEqual(source_grid, current_grid)
        for axis in range(4):
            self.assertEqual(total_site[axis] % current_grid[axis], 0)
        source = self.tmp / "eigen_source"
        dest = self.tmp / "eigen_dest"
        _write_fixture(
            str(source),
            size_node=source_grid,
            node_site=node_site,
            block_site=block_site,
            eigen_values=[1.0],
        )
        source_tree = _read_tree(str(source))
        ret = q.eigen_system_repartition(current_grid, str(source), str(dest))
        self.assertIs(ret, False)
        q.get_comm().Barrier()
        self.assertEqual(_read_tree(str(source)), source_tree)
        self.assertFalse(q.check_compressed_eigen_vectors(str(dest)))
        target_files = _expected_files(int(np.prod(current_grid)))
        self.assertEqual(set(_read_tree(str(dest))), target_files)
        obj = q.CompressedEigenSystemData()
        self.assertIs(obj.load(str(dest)), obj)
        q.get_comm().Barrier()
        roundtrip = self.tmp / "eigen_roundtrip"
        self.assertIsNone(obj.save(str(roundtrip)))
        q.get_comm().Barrier()
        self.assertEqual(_read_tree(str(roundtrip)), _read_tree(str(dest)))
        self.assertFalse(q.check_compressed_eigen_vectors(str(roundtrip)))
        # Same target grid as the archive and no explicit output path is the
        # documented no-op (returns True) and leaves the archive untouched.
        before = _read_tree(str(dest))
        ret2 = q.eigen_system_repartition(current_grid, str(dest), "")
        self.assertIs(ret2, True)
        q.get_comm().Barrier()
        self.assertEqual(_read_tree(str(dest)), before)

### -------------------------------------------------------------------

class GaugeFormatFailureTest(unittest.TestCase):
    """NERSC gauge-field and CPS gauge-transformation failure paths."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_nersc_and_cps_malformed_and_missing_files(self):
        geo = _make_geometry()
        nersc = self.tmp / "gauge_nersc.dat"
        gf = q.GaugeField(geo)
        gf.set_zero()
        n = gf.save_nersc(str(nersc))
        self.assertIsInstance(n, int)
        self.assertGreater(n, 0)
        q.get_comm().Barrier()
        raw = nersc.read_bytes()
        bad_datatype = raw.replace(
            b"DATATYPE = 4D_SU3_GAUGE",
            b"DATATYPE = BOGUS4D_SU3",
            1,
        )
        self.assertNotEqual(bad_datatype, raw)
        bad_datatype_path = self.tmp / "nersc_bad_datatype.dat"
        _write_on_rank0(bad_datatype_path, bad_datatype)
        with self.assertRaises(ValueError):
            q.GaugeField(geo).load_nersc(str(bad_datatype_path))
        bad_fp = raw.replace(
            b"FLOATING_POINT = IEEE64BIG",
            b"FLOATING_POINT = IEEE64BAD",
            1,
        )
        self.assertNotEqual(bad_fp, raw)
        bad_fp_path = self.tmp / "nersc_bad_fp.dat"
        _write_on_rank0(bad_fp_path, bad_fp)
        with self.assertRaises(ValueError):
            q.GaugeField(geo).load_nersc(str(bad_fp_path))
        missing_nersc = self.tmp / "nersc_missing.dat"
        self.assertFalse(missing_nersc.exists())
        missing_gf = q.GaugeField(geo)
        ret = missing_gf.load_nersc(str(missing_nersc))
        self.assertEqual(ret, 0)
        self.assertFalse(missing_gf.initialized)
        self.assertEqual(missing_gf.dtype, q.DataType.ColorMatrix)
        self.assertEqual(int(missing_gf.multiplicity), 0)
        cps = self.tmp / "gauge_transform_cps.dat"
        gt = q.GaugeTransform(geo)
        gt.set_zero()
        n = gt.save_cps(str(cps))
        self.assertIsInstance(n, int)
        self.assertGreater(n, 0)
        q.get_comm().Barrier()
        raw_cps = cps.read_bytes()
        bad_dps = raw_cps.replace(
            b"DATA_PER_SITE = 18",
            b"DATA_PER_SITE = 19",
            1,
        )
        self.assertNotEqual(bad_dps, raw_cps)
        bad_dps_path = self.tmp / "cps_bad_data_per_site.dat"
        _write_on_rank0(bad_dps_path, bad_dps)
        with self.assertRaisesRegex(ValueError, "info.data_per_site == 18"):
            q.GaugeTransform(geo).load_cps(str(bad_dps_path))
        bad_fp_cps = raw_cps.replace(
            b"FLOATING_POINT = IEEE64BIG",
            b"FLOATING_POINT = IEEE64BAD",
            1,
        )
        self.assertNotEqual(bad_fp_cps, raw_cps)
        bad_fp_cps_path = self.tmp / "cps_bad_fp.dat"
        _write_on_rank0(bad_fp_cps_path, bad_fp_cps)
        with self.assertRaises(ValueError):
            q.GaugeTransform(geo).load_cps(str(bad_fp_cps_path))
        missing_cps = self.tmp / "cps_missing.dat"
        self.assertFalse(missing_cps.exists())
        missing_gt = q.GaugeTransform(geo)
        ret = missing_gt.load_cps(str(missing_cps))
        self.assertEqual(ret, 0)
        self.assertFalse(missing_gt.initialized)

### -------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main()
