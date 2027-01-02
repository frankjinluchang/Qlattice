"""Field/SelectedField local and archive I/O across all field data types.\n
The existing frozen-format tests cover 11 of the 23 field data types for a
local ``Field`` and 5 for a local ``SelectedField``, and exercise only one
archive written by the old code.  This module adds a rank-aware type matrix:\n
* every canonical field ``DataType`` round-trips through the local ``Field``
  format with bit-exact values for native, big- and little-endian storage;
* every precision-capable type also round-trips through the ``"float"`` and
  ``"double"`` precision conversions, while the four integer/coordinate types
  reject precision conversion with ``ValueError``;
* every type round-trips through a local ``SelectedField`` (including
  endianness), with the selection recovered exactly; every precision-capable
  type additionally covers both precision conversions, and the unsupported
  types reject them;
* a single shuffled archive holds dense and selected records for all 23 types
  and every record is read back through ``ShuffledFieldsReader.read``;
* ``FieldSelection`` ``.field`` save/load is exercised on a fresh
  per-node selection and on the frozen old-code fixture (byte-identical
  rewrite, global selected coordinates, and multi-rank loading).\n
All tests run at every rank count without skips: compare local arrays, and use
``glb_sum`` only for the collective selection metadata that genuinely spans
ranks.  The local file-save operations are collective, so shared temporary
directories come from ``tests.helpers.collective_tmp_dir`` and every save is
followed by a barrier before any rank opens the file.
"""

import unittest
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

### -------------------------------------------------------------------

#: Canonical field data types (the 23 ``IsBasicFieldType`` tags).
ALL_DTYPE_NAMES = (
    "RealD",
    "RealF",
    "ComplexD",
    "ComplexF",
    "Long",
    "Int",
    "Char",
    "CoordinateD",
    "Coordinate",
    "ColorMatrix",
    "ColorMatrixF",
    "AdjointColorMatrix",
    "AdjointColorMatrixF",
    "WilsonMatrix",
    "WilsonMatrixF",
    "NonRelWilsonMatrix",
    "NonRelWilsonMatrixF",
    "IsospinMatrix",
    "IsospinMatrixF",
    "SpinMatrix",
    "SpinMatrixF",
    "WilsonVector",
    "WilsonVectorF",
)

#: Types whose element is integer/coordinate data, not precision-convertible.
PRECISION_UNSUPPORTED_NAMES = ("Long", "Int", "Char", "Coordinate")

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "field-io"

### -------------------------------------------------------------------

def setUpModule():
    begin_mpi_once()

def _fill_exact(arr, seed=0):
    """Fill ``arr`` with values exactly representable in its own dtype.\n
    The values are also exact in float32 (multiples of 1/4 and 1/8), so the
    precision-conversion tests can compare the converted result bit-for-bit
    without any rounding tolerance.
    """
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

def _expected_after_precision(arr, dtype, precision):
    """Expected value after a precision conversion that keeps exact bits."""
    if precision == "float" and dtype.storage_word_size == 8:
        if dtype.is_complex:
            return (
                arr.real.astype(np.float32) + 1j * arr.imag.astype(np.float32)
            ).astype(arr.dtype)
        return arr.astype(np.float32).astype(arr.dtype)
    # Same-word-size conversions and the float32 -> float64 -> float32 path
    # preserve the exact values chosen by ``_fill_exact``.
    return arr

def _per_node_points(total_site, size_node):
    """Return one selection point owned by every MPI node.\n
    qlat assigns flat node ids in ``x + sx*(y + sy*(z + sz*t))`` order, so a
    node's lowest global coordinate on each axis is ``node_coord * node_size``.
    One point per node keeps every rank's local selection non-empty at 1, 2, 4
    and 8 ranks (the pending empty-selected-shard loader issue is avoided).
    """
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

def _make_geometry():
    return q.Geometry(q.Coordinate(list(get_total_site())))

def _make_field_selection():
    total_site = list(get_total_site())
    size_node = list(get_size_node())
    psel = q.PointsSelection(
        q.Coordinate(total_site), _per_node_points(total_site, size_node)
    )
    return q.FieldSelection(psel)

def _site_flat_index(coord, total_site):
    x, y, z, t = (int(v) for v in coord)
    lx, ly, lz, _ = (int(v) for v in total_site)
    return x + lx * (y + ly * (z + lz * t))

### -------------------------------------------------------------------

class FieldDtypeLocalIoTest(unittest.TestCase):
    """Local Field/SelectedField format across all 23 field data types."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_dense_field_all_types_precision_and_endian(self):
        geo = _make_geometry()
        total_site = geo.total_site.to_list()
        saved = []
        for index, name in enumerate(ALL_DTYPE_NAMES):
            dtype = getattr(q.DataType, name)
            field = q.Field(dtype, geo=geo, multiplicity=1)
            arr = np.asarray(field)
            _fill_exact(arr, seed=index)
            combos = [(None, "native"), (None, "little"), (None, "big")]
            if dtype.supports_precision_io:
                combos += [("float", "auto"), ("double", "little")]
            for precision, endian in combos:
                out = self.tmp / f"dense_{name}_{precision}_{endian}.field"
                ret = field.save(out, precision=precision, endian=endian)
                self.assertIsInstance(ret, int)
                self.assertGreater(ret, 0)
                saved.append((name, dtype, precision, endian, arr.copy(), out))
        q.get_comm().Barrier()
        for name, dtype, precision, endian, expected, out in saved:
            with self.subTest(dtype=name, precision=precision, endian=endian):
                target = q.Field(dtype)
                ret = target.load(out, precision=precision, endian=endian)
                self.assertIsInstance(ret, int)
                self.assertGreater(ret, 0)
                self.assertEqual(target.dtype, dtype)
                self.assertEqual(list(target.total_site), list(total_site))
                self.assertEqual(int(target.multiplicity), 1)
                target_arr = np.asarray(target)
                expected_arr = _expected_after_precision(expected, dtype, precision)
                self.assertEqual(target_arr.tobytes(), expected_arr.tobytes())
                np.testing.assert_array_equal(target_arr, expected_arr)

    def test_dense_field_precision_rejected_for_nonprecision_types(self):
        geo = _make_geometry()
        for index, name in enumerate(PRECISION_UNSUPPORTED_NAMES):
            dtype = getattr(q.DataType, name)
            field = q.Field(dtype, geo=geo, multiplicity=1)
            _fill_exact(np.asarray(field), seed=index)
            native_path = self.tmp / f"{name}_native.field"
            field.save(native_path, precision=None, endian="native")
            q.get_comm().Barrier()
            for precision in ("float", "double"):
                with self.subTest(dtype=name, precision=precision):
                    with self.assertRaisesRegex(
                        ValueError,
                        "precision conversion is not supported",
                    ):
                        field.save(
                            self.tmp / f"{name}_{precision}.field",
                            precision=precision,
                            endian="auto",
                        )
                    with self.assertRaisesRegex(
                        ValueError,
                        "precision conversion is not supported",
                    ):
                        q.Field(dtype).load(
                            native_path,
                            precision=precision,
                            endian="auto",
                        )

    def test_selected_field_all_types_endian(self):
        geo = _make_geometry()
        fsel = _make_field_selection()
        total_site = geo.total_site.to_list()
        prepared = []
        for index, name in enumerate(ALL_DTYPE_NAMES):
            dtype = getattr(q.DataType, name)
            sf = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
            arr = np.asarray(sf)
            _fill_exact(arr, seed=100 + index)
            for endian in ("native", "big", "little"):
                path = self.tmp / f"selected_{name}_{endian}.sfield"
                ret = sf.save(path, precision=None, endian=endian)
                self.assertIsInstance(ret, int)
                self.assertGreater(ret, 0)
                prepared.append((name, dtype, endian, arr.copy(), path))
        q.get_comm().Barrier()
        for name, dtype, endian, expected, path in prepared:
            with self.subTest(dtype=name, endian=endian):
                target = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                ret = target.load(path, precision=None, endian=endian)
                self.assertIsInstance(ret, int)
                self.assertGreater(ret, 0)
                self.assertTrue(target.initialized)
                self.assertEqual(target.dtype, dtype)
                self.assertEqual(list(target.total_site), list(total_site))
                self.assertEqual(int(target.multiplicity), 1)
                self.assertEqual(int(target.n_elems), int(fsel.n_elems))
                target_arr = np.asarray(target)
                self.assertEqual(target_arr.tobytes(), expected.tobytes())
                np.testing.assert_array_equal(target_arr, expected)
                self.assertTrue(q.is_matching_fsel(target.fsel, fsel))

    def test_selected_field_precision_scalar_types(self):
        _make_geometry()
        fsel = _make_field_selection()
        cases = (
            ("RealD", "float", "auto"),
            ("RealD", "double", "native"),
            ("RealF", "float", "auto"),
            ("RealF", "double", "auto"),
        )
        for index, (name, precision, endian) in enumerate(cases):
            with self.subTest(dtype=name, precision=precision, endian=endian):
                dtype = getattr(q.DataType, name)
                sf = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                arr = np.asarray(sf)
                _fill_exact(arr, seed=17 + index)
                path = self.tmp / f"selected_{name}_{precision}.sfield"
                ret = sf.save(path, precision=precision, endian=endian)
                self.assertIsInstance(ret, int)
                self.assertGreater(ret, 0)
                q.get_comm().Barrier()
                target = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                load_ret = target.load(path, precision=precision, endian=endian)
                self.assertIsInstance(load_ret, int)
                self.assertGreater(load_ret, 0)
                self.assertEqual(target.dtype, dtype)
                self.assertEqual(int(target.multiplicity), 1)
                expected = _expected_after_precision(arr, dtype, precision)
                self.assertEqual(np.asarray(target).tobytes(), expected.tobytes())
                np.testing.assert_array_equal(np.asarray(target), expected)
                self.assertTrue(q.is_matching_fsel(target.fsel, fsel))

    def test_selected_field_precision_multi_component(self):
        _make_geometry()
        fsel = _make_field_selection()
        multi_names = [
            name
            for name in ALL_DTYPE_NAMES
            if name not in PRECISION_UNSUPPORTED_NAMES
            and name not in ("RealD", "RealF")
        ]
        self.assertGreater(len(multi_names), 0)
        prepared = []
        for index, name in enumerate(multi_names):
            dtype = getattr(q.DataType, name)
            for precision, endian in (("float", "auto"), ("double", "native")):
                sf = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                arr = np.asarray(sf)
                _fill_exact(arr, seed=300 + index)
                path = self.tmp / f"selected_{name}_{precision}_multi.sfield"
                ret = sf.save(path, precision=precision, endian=endian)
                self.assertIsInstance(ret, int)
                self.assertGreater(ret, 0)
                prepared.append((name, dtype, precision, endian, arr.copy(), path))
        q.get_comm().Barrier()
        for name, dtype, precision, endian, expected, path in prepared:
            with self.subTest(dtype=name, precision=precision, endian=endian):
                target = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                load_ret = target.load(path, precision=precision, endian=endian)
                self.assertIsInstance(load_ret, int)
                self.assertGreater(load_ret, 0)
                self.assertEqual(target.dtype, dtype)
                self.assertEqual(int(target.multiplicity), 1)
                expected = _expected_after_precision(expected, dtype, precision)
                self.assertEqual(np.asarray(target).tobytes(), expected.tobytes())
                np.testing.assert_array_equal(np.asarray(target), expected)
                self.assertTrue(q.is_matching_fsel(target.fsel, fsel))

    def test_local_precision_mismatch_rejected(self):
        geo = _make_geometry()
        fsel = _make_field_selection()
        cases = (
            ("RealD", "float", "double"),
            ("RealD", None, "float"),
            ("RealF", "double", "float"),
            ("RealF", None, "double"),
            ("ComplexD", "float", "double"),
            ("ColorMatrixF", "double", "float"),
        )
        for index, (name, save_precision, wrong_precision) in enumerate(cases):
            dtype = getattr(q.DataType, name)
            for kind in ("dense", "selected"):
                with self.subTest(
                    dtype=name,
                    save_precision=save_precision,
                    load_precision=wrong_precision,
                    kind=kind,
                ):
                    if kind == "dense":
                        obj = q.Field(dtype, geo=geo, multiplicity=1)
                    else:
                        obj = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                    _fill_exact(np.asarray(obj), seed=400 + index)
                    path = self.tmp / (
                        f"{kind}_{name}_{save_precision}_{wrong_precision}.bin"
                    )
                    obj.save(path, precision=save_precision, endian="native")
                    q.get_comm().Barrier()
                    if kind == "dense":
                        target = q.Field(dtype)
                    else:
                        target = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                    with self.assertRaisesRegex(
                        ValueError, "precision file size mismatch"
                    ):
                        target.load(path, precision=wrong_precision, endian="native")

    def test_local_native_load_rejects_precision_narrowed_layout(self):
        geo = _make_geometry()
        fsel = _make_field_selection()
        cases = (
            ("RealD", "float"),
            ("ComplexD", "float"),
            ("ColorMatrixF", "double"),
        )
        for index, (name, save_precision) in enumerate(cases):
            dtype = getattr(q.DataType, name)
            for kind in ("dense", "selected"):
                with self.subTest(dtype=name, save_precision=save_precision, kind=kind):
                    if kind == "dense":
                        obj = q.Field(dtype, geo=geo, multiplicity=1)
                    else:
                        obj = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                    _fill_exact(np.asarray(obj), seed=450 + index)
                    path = self.tmp / (
                        f"{kind}_{name}_{save_precision}_native_load.bin"
                    )
                    obj.save(path, precision=save_precision, endian="native")
                    q.get_comm().Barrier()
                    if kind == "dense":
                        target = q.Field(dtype)
                    else:
                        target = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
                    with self.assertRaisesRegex(
                        ValueError, "native file size mismatch"
                    ):
                        target.load(path, precision=None, endian="native")

    def test_selected_field_precision_rejected_for_nonprecision_types(self):
        _make_geometry()
        fsel = _make_field_selection()
        for index, name in enumerate(PRECISION_UNSUPPORTED_NAMES):
            dtype = getattr(q.DataType, name)
            sf = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
            _fill_exact(np.asarray(sf), seed=200 + index)
            native_path = self.tmp / f"{name}_sel_native.sfield"
            sf.save(native_path, precision=None, endian="native")
            q.get_comm().Barrier()
            for precision in ("float", "double"):
                with self.subTest(dtype=name, precision=precision):
                    with self.assertRaisesRegex(
                        ValueError,
                        "precision conversion is not supported",
                    ):
                        sf.save(
                            self.tmp / f"{name}_sel_{precision}.sfield",
                            precision=precision,
                            endian="auto",
                        )
                    with self.assertRaisesRegex(
                        ValueError,
                        "precision conversion is not supported",
                    ):
                        q.SelectedField(dtype, fsel=fsel, multiplicity=1).load(
                            native_path,
                            precision=precision,
                            endian="auto",
                        )

### -------------------------------------------------------------------

class FieldDtypeArchiveIoTest(unittest.TestCase):
    """Shuffled archive covering every field data type, dense and selected."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_archive_all_types_dense_and_selected(self):
        geo = _make_geometry()
        fsel = _make_field_selection()
        total_site = geo.total_site.to_list()
        grid = q.Coordinate(list(get_size_node()))
        archive = self.tmp / "all_types_archive"
        writer = q.open_fields(str(archive), "w", grid)
        expected = {}
        order = []
        for index, name in enumerate(ALL_DTYPE_NAMES):
            dtype = getattr(q.DataType, name)
            field = q.Field(dtype, geo=geo, multiplicity=1)
            arr = np.asarray(field)
            _fill_exact(arr, seed=index)
            fn_dense = "dense_" + name
            field.save(writer, field_name=fn_dense)
            expected[fn_dense] = (dtype, arr.copy(), False)
            order.append(fn_dense)
            selected = q.SelectedField(dtype, fsel=fsel, multiplicity=1)
            sarr = np.asarray(selected)
            _fill_exact(sarr, seed=100 + index)
            fn_selected = "selected_" + name
            selected.save(writer, field_name=fn_selected)
            expected[fn_selected] = (dtype, sarr.copy(), True)
            order.append(fn_selected)
        writer.flush()
        writer.close()
        q.get_comm().Barrier()
        reader = q.open_fields(str(archive), "r")
        try:
            self.assertEqual(reader.list(), order)
            self.assertFalse(reader.has_duplicates())
            self.assertTrue(reader.has("dense_RealD"))
            self.assertFalse(reader.has("missing"))
            for fn in order:
                dtype, exp_arr, is_selected = expected[fn]
                with self.subTest(field=fn):
                    self.assertEqual(bool(reader.is_sparse_field(fn)), is_selected)
                    if is_selected:
                        target = q.SelectedField(dtype, fsel=None, multiplicity=0)
                        ret = reader.read(fn, target)
                        self.assertIsInstance(ret, int)
                        self.assertGreater(ret, 0)
                        self.assertTrue(target.initialized)
                        self.assertEqual(target.dtype, dtype)
                        self.assertEqual(int(target.multiplicity), 1)
                        self.assertEqual(list(target.total_site), list(total_site))
                        self.assertEqual(int(target.n_elems), int(fsel.n_elems))
                        self.assertTrue(q.is_matching_fsel(target.fsel, fsel))
                    else:
                        target = q.Field(dtype)
                        ret = reader.read(fn, target)
                        self.assertIsInstance(ret, int)
                        self.assertGreater(ret, 0)
                        self.assertEqual(target.dtype, dtype)
                        self.assertEqual(int(target.multiplicity), 1)
                        self.assertEqual(list(target.total_site), list(total_site))
                    target_arr = np.asarray(target)
                    self.assertEqual(target_arr.tobytes(), exp_arr.tobytes())
                    np.testing.assert_array_equal(target_arr, exp_arr)
        finally:
            reader.close()

    def test_archive_precision_mismatch_detected(self):
        geo = _make_geometry()
        fsel = _make_field_selection()
        grid = q.Coordinate(list(get_size_node()))
        archive = self.tmp / "precision_mismatch_archive"
        dense = q.Field(q.DataType.RealD, geo=geo, multiplicity=1)
        _fill_exact(np.asarray(dense), seed=500)
        selected = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
        _fill_exact(np.asarray(selected), seed=501)
        writer = q.open_fields(str(archive), "w", grid)
        try:
            dense.save(
                writer,
                field_name="dense_float",
                precision="float",
                endian="native",
            )
            selected.save(
                writer,
                field_name="selected_float",
                precision="float",
                endian="native",
            )
            writer.flush()
        finally:
            writer.close()
        q.get_comm().Barrier()
        reader = q.open_fields(str(archive), "r")
        try:
            with self.subTest(kind="dense"):
                target = q.Field(q.DataType.RealD)
                with self.assertRaisesRegex(ValueError, "precision file size mismatch"):
                    target.load(
                        reader,
                        field_name="dense_float",
                        precision="double",
                        endian="native",
                    )
            with self.subTest(kind="selected"):
                target = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
                with self.assertRaisesRegex(ValueError, "precision file size mismatch"):
                    target.load(
                        reader,
                        field_name="selected_float",
                        precision="double",
                        endian="native",
                    )
        finally:
            reader.close()

### -------------------------------------------------------------------

class FieldSelectionFileIoTest(unittest.TestCase):
    """FieldSelection ``.field`` save/load, fresh and old-code fixture."""

    def setUp(self):
        self.tmp = Path(collective_tmp_dir())
        self.addCleanup(remove_tmp_dir, str(self.tmp))
        self.addCleanup(q.get_comm().Barrier)

    def test_fresh_selection_roundtrip_and_deterministic_rewrite(self):
        fsel = _make_field_selection()
        out = self.tmp / "fsel.field"
        ret = fsel.save(out)
        self.assertIsInstance(ret, int)
        self.assertGreater(ret, 0)
        q.get_comm().Barrier()
        target = q.FieldSelection()
        load_ret = target.load(out)
        self.assertIsInstance(load_ret, int)
        self.assertGreater(load_ret, 0)
        self.assertEqual(list(target.total_site), list(fsel.total_site))
        self.assertEqual(int(target.n_elems), int(fsel.n_elems))
        np.testing.assert_array_equal(
            np.asarray(target.indices), np.asarray(fsel.indices)
        )
        np.testing.assert_array_equal(np.asarray(target.ranks), np.asarray(fsel.ranks))
        self.assertTrue(q.is_matching_fsel(target, fsel))
        out2 = self.tmp / "fsel_again.field"
        target.save(out2)
        q.get_comm().Barrier()
        self.assertEqual(out.read_bytes(), out2.read_bytes())

    def test_old_fixture_read_write_identical_and_global_coordinates(self):
        fixture = FIXTURE_DIR / "selections" / "fsel.field"
        old = q.FieldSelection()
        ret = old.load(fixture)
        self.assertIsInstance(ret, int)
        self.assertGreater(ret, 0)
        self.assertEqual(list(old.total_site), [2, 2, 2, 4])
        self.assertEqual(list(old.geo.total_site.to_list()), [2, 2, 2, 4])
        # Every rank contributes its local selected points; the union must be
        # exactly the three points stored by the old single-rank writer.
        total_site = [2, 2, 2, 4]
        mask = np.zeros(int(np.prod(total_site)), dtype=np.int64)
        geo = old.geo
        for local_index in old.indices:
            coord = geo.g_coordinate_from_index(int(local_index)).to_list()
            mask[_site_flat_index(coord, total_site)] = 1
        if q.get_num_node() > 1:
            mask = np.asarray(q.glb_sum(mask))
        expected = np.zeros_like(mask)
        for coord in ([0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 1]):
            expected[_site_flat_index(coord, total_site)] = 1
        np.testing.assert_array_equal(mask, expected)
        rewrite = self.tmp / "old_fsel_rewrite.field"
        old.save(rewrite)
        q.get_comm().Barrier()
        self.assertEqual(rewrite.read_bytes(), fixture.read_bytes())
        rewrite2 = self.tmp / "old_fsel_rewrite2.field"
        old.save(rewrite2)
        q.get_comm().Barrier()
        self.assertEqual(rewrite.read_bytes(), rewrite2.read_bytes())

### -------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main()
