"""
Frozen qlat field I/O format oracle tests for :mod:`qlat_ref`.\n
The fixture bytes under ``tests/fixtures/field-io`` are a read-only copy of
the qlat field-io baseline.  The tests check the pure-Python reference codec
against those bytes and against the value recipe in the manifest: every
fixture read must produce the exact expected values, and every equivalent
write must reproduce the fixture bytes (or the complete archive/QAR tree).
No test imports qlat and no test regenerates a fixture.
"""

import hashlib
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import qlat_ref as q

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "field-io"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
TOTAL_SITE = MANIFEST["total_site"]
POINTS = [[0, 0, 0, 0], [1, 0, 1, 1], [1, 1, 2, 0]]

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())

def normalize_nersc_archive_date(data):
    return b"\n".join(
        b"ARCHIVE_DATE = <DATE>" if line.startswith(b"ARCHIVE_DATE = ") else line
        for line in data.split(b"\n")
    )

def split_header_and_payload(data):
    """Split a BEGIN_HEADER/END_HEADER file into header lines and payload."""
    end = data.index(b"END_HEADER\n") + len(b"END_HEADER\n")
    return data[:end].decode("ascii").splitlines(), data[end:]

def join_header_and_payload(lines, payload=b""):
    return ("\n".join(lines) + "\n").encode("ascii") + payload

def set_header_value(lines, key, value):
    prefix = key + " = "
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines[i] = f"{key} = {value}"
            return
    raise KeyError(key)

def remove_header_value(lines, key):
    prefix = key + " = "
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            del lines[i]
            return
    raise KeyError(key)

def make_unitary_site_array(n_sites, multiplicity=4):
    """Return deterministic SU(3) link matrices as (n_sites, mult, 3, 3)."""
    rng = np.random.default_rng(20270101)
    x = rng.normal(size=(n_sites, multiplicity, 3, 3)) + 1j * rng.normal(
        size=(n_sites, multiplicity, 3, 3)
    )
    qmat, rmat = np.linalg.qr(x)
    diag = np.diagonal(rmat, axis1=-2, axis2=-1)
    phase = diag / np.abs(diag)
    return (qmat * phase[..., None, :]).astype(np.complex128)

def expected_values(entry):
    meta = entry["values"]
    arr = np.empty(meta["shape"], dtype=np.dtype(meta["numpy_dtype"]))
    flat = arr.reshape(-1)
    idx = np.arange(flat.size, dtype=np.int64) + int(meta["offset"])
    if arr.dtype.kind == "c":
        vals = (0.25 * (idx % 17) - 1.0) + 1j * (0.125 * (idx % 13) - 0.5)
    elif arr.dtype.kind == "f":
        vals = 0.125 * (idx % 37) - 2.0
    elif arr.dtype.kind in "iu":
        vals = (idx * 7 - 11) % 97 - 48
    else:
        raise TypeError(arr.dtype)
    flat[...] = vals.astype(arr.dtype)
    return arr

def expected_loaded_values(entry):
    arr = expected_values(entry)
    if entry.get("new_load", {}).get("precision") == "float":
        if arr.dtype.kind == "c":
            arr = (
                arr.real.astype(np.float32) + 1j * arr.imag.astype(np.float32)
            ).astype(arr.dtype)
        else:
            arr = arr.astype(np.float32).astype(arr.dtype)
    return arr

def dtype_of(entry):
    return getattr(q.DataType, entry["dtype"])

def make_psel(entry):
    total_site = entry.get("geometry", {}).get("total_site", TOTAL_SITE)
    selection = entry.get("selection")
    points = selection.get("points") if isinstance(selection, dict) else None
    return q.PointsSelection(q.Coordinate(total_site), points or POINTS)

def make_fsel(entry):
    return q.FieldSelection(make_psel(entry))

def io_kwargs(meta):
    kw = {}
    if "precision" in meta:
        kw["precision"] = meta["precision"]
    if "endian" in meta:
        kw["endian"] = meta["endian"]
    if meta.get("new_size_node") is not None:
        kw["new_size_node"] = list(meta["new_size_node"])
    return kw

def make_field(entry, initialized=False):
    dtype = dtype_of(entry)
    if initialized:
        geo = q.Geometry(q.Coordinate(entry["geometry"]["total_site"]))
        return q.Field(dtype, geo=geo, multiplicity=entry["multiplicity"])
    return q.Field(dtype)

def make_selected_field(entry):
    return q.SelectedField(
        dtype_of(entry),
        fsel=make_fsel(entry),
        multiplicity=entry["multiplicity"],
    )

def fill_object(obj, entry):
    arr = np.asarray(obj)
    expected = expected_values(entry)
    if arr.shape != expected.shape:
        raise AssertionError(f"fill shape {arr.shape} != {expected.shape}")
    arr[...] = expected

def tree_hashes(path):
    root = Path(path)
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, sha256_file(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }

def fixture_tree_hashes(rel_root):
    root = FIXTURES / rel_root
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, sha256_file(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }

class FixtureIntegrityTest(unittest.TestCase):
    def test_manifest_file_hashes_and_sizes(self):
        count = 0
        for entry in MANIFEST["fixtures"]:
            for f in entry.get("files", []):
                p = FIXTURES / f["path"]
                self.assertTrue(p.is_file(), f["path"])
                self.assertEqual(p.stat().st_size, f["size"], f["path"])
                self.assertEqual(sha256_file(p), f["sha256"], f["path"])
                count += 1
        for archive in MANIFEST["archives"]:
            for f in archive["files"]:
                p = FIXTURES / f["path"]
                self.assertEqual(p.stat().st_size, f["size"], f["path"])
                self.assertEqual(sha256_file(p), f["sha256"], f["path"])
                count += 1
        for sel in MANIFEST["selection_files"]:
            p = FIXTURES / sel["path"]
            self.assertEqual(sha256_file(p), sel["sha256"], sel["path"])
            count += 1
        self.assertGreater(count, 100)

class DataTypeAndLatDataTest(unittest.TestCase):
    def test_data_type_catalog(self):
        names = [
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
        ]
        self.assertEqual(list(q.data_type._DATA_TYPE_CANONICAL_NAMES), names)
        for name in names:
            with self.subTest(dtype=name):
                dt = getattr(q.DataType, name)
                self.assertEqual(dt.to_str(), name)
                self.assertIs(q.DataType.from_str(name), dt)
                self.assertEqual(
                    dt.byte_size,
                    int(np.dtype(dt.to_numpy()).itemsize)
                    * (int(np.prod(dt.element_shape)) if dt.element_shape else 1),
                )
                if name in (
                    "ComplexD",
                    "ComplexF",
                    "RealD",
                    "RealF",
                    "Long",
                    "Int",
                    "Char",
                ):
                    self.assertIs(q.DataType.from_numpy(dt.to_numpy()), dt)
        self.assertIs(q.get_dtype("ComplexD"), q.DataType.ComplexD)
        self.assertIs(q.get_dtype(np.dtype("<c16")), q.DataType.ComplexD)

    def test_latdata_12_types_read_old_write_identical(self):
        entries = [
            e
            for e in MANIFEST["fixtures"]
            if e["category"] == "latdata_selected_points"
        ]
        self.assertEqual(len(entries), 12)
        for entry in entries:
            with self.subTest(fixture=entry["id"]):
                lat_path = FIXTURES / next(
                    f["path"] for f in entry["files"] if f["path"].endswith(".lat")
                )
                latstr_path = FIXTURES / next(
                    f["path"] for f in entry["files"] if f["path"].endswith(".latstr")
                )
                ld = q.load_lat_data(str(lat_path))
                sp = q.SelectedPoints(
                    dtype_of(entry),
                    psel=make_psel(entry),
                    multiplicity=entry["multiplicity"],
                )
                sp.from_lat_data(ld)
                np.testing.assert_array_equal(np.asarray(sp), expected_values(entry))
                ld2 = sp.to_lat_data()
                out = self.tmp / (entry["id"] + ".lat")
                ld2.save(str(out))
                self.assertEqual(sha256_file(out), sha256_file(lat_path))
                self.assertEqual(sha256_bytes(ld2.save_str()), sha256_file(latstr_path))

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-latdata-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

class FieldIoFormatTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-field-io-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    # --- Field local -----------------------------------------------------

    def test_field_local_read_old_and_write_identical(self):
        entries = [e for e in MANIFEST["fixtures"] if e["category"] == "field_local"]
        self.assertEqual(len(entries), 28)
        for entry in entries:
            with self.subTest(fixture=entry["id"]):
                f = make_field(entry)
                ret = f.load(
                    FIXTURES / entry["files"][0]["path"], **io_kwargs(entry["new_load"])
                )
                self.assertIsInstance(ret, int)
                self.assertEqual(f.dtype, dtype_of(entry))
                self.assertEqual(
                    f.total_site.to_tuple(), tuple(entry["geometry"]["total_site"])
                )
                self.assertEqual(f.multiplicity, entry["multiplicity"])
                np.testing.assert_array_equal(
                    np.asarray(f), expected_loaded_values(entry)
                )
                out = self.tmp / (entry["id"] + ".out")
                ret = f.save(out, **io_kwargs(entry["new_save"]))
                self.assertIsInstance(ret, int)
                self.assertEqual(sha256_file(out), entry["files"][0]["sha256"])
                self.assertEqual(out.stat().st_size, entry["files"][0]["size"])
                f2 = make_field(entry, initialized=True)
                f2.load(
                    FIXTURES / entry["files"][0]["path"], **io_kwargs(entry["new_load"])
                )
                np.testing.assert_array_equal(
                    np.asarray(f2), expected_loaded_values(entry)
                )

    def test_field_local_new_size_node_directory(self):
        entry = next(
            e for e in MANIFEST["fixtures"] if e["id"] == "field_RealD_direct_nsn"
        )
        rel_dir = "files/field_RealD_direct_nsn"
        for loader_path in (
            FIXTURES / rel_dir,
            FIXTURES / entry["files"][0]["path"],
        ):
            with self.subTest(path=str(loader_path)):
                f = make_field(entry)
                ret = f.load(loader_path, **io_kwargs(entry["new_load"]))
                self.assertIsInstance(ret, int)
                np.testing.assert_array_equal(np.asarray(f), expected_values(entry))
        out = self.tmp / "nsn_out"
        f.save(out, **io_kwargs(entry["new_save"]))
        self.assertEqual(tree_hashes(out), fixture_tree_hashes(rel_dir))

    # --- SelectedField local --------------------------------------------

    def test_selected_field_local_read_old_and_write_identical(self):
        entries = [
            e
            for e in MANIFEST["fixtures"]
            if e["category"] in ("selected_field_local", "selected_field_cpp_nsn")
        ]
        self.assertEqual(len(entries), 21)
        for entry in entries:
            with self.subTest(fixture=entry["id"]):
                sf = make_selected_field(entry)
                ret = sf.load(
                    FIXTURES / entry["files"][0]["path"],
                    **io_kwargs(entry["new_load"]),
                )
                self.assertIsInstance(ret, int)
                self.assertEqual(sf.dtype, dtype_of(entry))
                self.assertEqual(sf.multiplicity, entry["multiplicity"])
                np.testing.assert_array_equal(
                    np.asarray(sf), expected_loaded_values(entry)
                )
                out = self.tmp / (entry["id"] + ".sfield")
                sf.save(out, **io_kwargs(entry["new_save"]))
                self.assertEqual(sha256_file(out), entry["files"][0]["sha256"])

    # --- SelectedPoints own format --------------------------------------

    def test_selected_points_own_path_and_bytes(self):
        entries = [
            e for e in MANIFEST["fixtures"] if e["category"] == "selected_points_own"
        ]
        self.assertEqual(len(entries), 4)
        for entry in entries:
            with self.subTest(fixture=entry["id"]):
                sp = q.SelectedPoints(
                    dtype_of(entry),
                    psel=make_psel(entry),
                    multiplicity=entry["multiplicity"],
                )
                sp.load(FIXTURES / entry["files"][0]["path"])
                np.testing.assert_array_equal(np.asarray(sp), expected_values(entry))
                out = self.tmp / (entry["id"] + ".lat")
                sp.save(out)
                self.assertEqual(sha256_file(out), entry["files"][0]["sha256"])
                sp2 = q.SelectedPoints(
                    dtype_of(entry),
                    psel=make_psel(entry),
                    multiplicity=entry["multiplicity"],
                )
                sp2.from_bytes(sp.to_bytes())
                np.testing.assert_array_equal(np.asarray(sp2), expected_values(entry))
        bytes_entries = [
            e
            for e in MANIFEST["fixtures"]
            if e["category"] == "selected_points_own_bytes"
        ]
        self.assertEqual(len(bytes_entries), 4)
        for entry in bytes_entries:
            with self.subTest(fixture=entry["id"]):
                sp_entry = next(e for e in entries if e["dtype"] == entry["dtype"])
                sp = q.SelectedPoints(
                    dtype_of(sp_entry),
                    psel=make_psel(sp_entry),
                    multiplicity=sp_entry["multiplicity"],
                )
                old_bytes = (FIXTURES / entry["files"][0]["path"]).read_bytes()
                sp.load(FIXTURES / sp_entry["files"][0]["path"])
                self.assertEqual(
                    sha256_bytes(sp.to_bytes()), entry["files"][0]["sha256"]
                )
                sp2 = q.SelectedPoints(
                    dtype_of(sp_entry),
                    psel=make_psel(sp_entry),
                    multiplicity=sp_entry["multiplicity"],
                )
                sp2.from_bytes(old_bytes)
                np.testing.assert_array_equal(
                    np.asarray(sp2), expected_values(sp_entry)
                )

    # --- Selections ------------------------------------------------------

    def test_selection_files_roundtrip(self):
        psel_path = FIXTURES / "selections/psel.lati"
        fsel_path = FIXTURES / "selections/fsel.field"
        psel = q.load_points_selection(str(psel_path))
        self.assertEqual(psel.size(), 3)
        out = self.tmp / "psel.lati"
        q.save_points_selection(psel, str(out))
        self.assertEqual(sha256_file(out), sha256_file(psel_path))
        fsel = q.FieldSelection(psel)
        fsel2 = q.FieldSelection()
        fsel2.load(fsel_path)
        self.assertTrue(q.is_matching_fsel(fsel, fsel2))
        out2 = self.tmp / "fsel.field"
        fsel.save(str(out2))
        self.assertEqual(sha256_file(out2), sha256_file(fsel_path))

    # --- Shuffled archives ----------------------------------------------

    def _new_object(self, record):
        if "selection" in record:
            return q.SelectedField(
                getattr(q.DataType, record["dtype"]),
                fsel=make_fsel(record),
                multiplicity=record["multiplicity"],
            )
        return q.Field(
            getattr(q.DataType, record["dtype"]),
            geo=q.Geometry(q.Coordinate(TOTAL_SITE)),
            multiplicity=record["multiplicity"],
        )

    def _write_archive_from_manifest(self, archive, out):
        writer = q.open_fields(str(out), "w", q.Coordinate(archive["new_size_node"]))
        for record in archive["entries"]:
            fn = record["field_name"]
            if "n_bytes_skipped" in record:
                first = self._new_object(record)
                fill_object(first, record)
                first.save(writer, field_name=fn, precision=None, endian="auto")
                skipped = self._new_object(record)
                fill_object(skipped, record)
                ret = skipped.save(
                    writer,
                    field_name=fn,
                    precision="float",
                    endian="auto",
                    skip_if_exists=True,
                )
                self.assertEqual(ret, 0)
            else:
                obj = self._new_object(record)
                fill_object(obj, record)
                obj.save(writer, field_name=fn, **io_kwargs(record["new_save"]))
        writer.flush()
        writer.close()

    def test_archive_read_old_and_write_identical(self):
        self.assertEqual(len(MANIFEST["archives"]), 2)
        for archive in MANIFEST["archives"]:
            with self.subTest(archive=archive["id"]):
                src = FIXTURES / archive["path"]
                sfr = q.open_fields(
                    str(src), "r", q.Coordinate(archive["new_size_node"])
                )
                self.assertEqual(sfr.list(), archive["list"])
                for record in archive["entries"]:
                    fn = record["field_name"]
                    if "n_bytes_skipped" in record:
                        if "selection" in record:
                            sf = q.SelectedField(
                                getattr(q.DataType, record["dtype"]), fsel=None
                            )
                        else:
                            sf = q.Field(getattr(q.DataType, record["dtype"]))
                        sf.load(sfr, field_name=fn, **io_kwargs(record["new_load"]))
                        np.testing.assert_array_equal(
                            np.asarray(sf), expected_values(record)
                        )
                        continue
                    if "selection" in record:
                        sf = q.SelectedField(
                            getattr(q.DataType, record["dtype"]), fsel=None
                        )
                        sf.load(sfr, field_name=fn, **io_kwargs(record["new_load"]))
                        np.testing.assert_array_equal(
                            np.asarray(sf), expected_loaded_values(record)
                        )
                        self.assertIsNotNone(sf.fsel)
                        expected_fsel = make_fsel(record)
                        self.assertTrue(q.is_matching_fsel(sf.fsel, expected_fsel))
                        sf2 = q.SelectedField(
                            getattr(q.DataType, record["dtype"]),
                            fsel=expected_fsel,
                            multiplicity=record["multiplicity"],
                        )
                        sf2.load(sfr, field_name=fn, **io_kwargs(record["new_load"]))
                        np.testing.assert_array_equal(
                            np.asarray(sf2), expected_loaded_values(record)
                        )
                    else:
                        f = q.Field(getattr(q.DataType, record["dtype"]))
                        f.load(sfr, field_name=fn, **io_kwargs(record["new_load"]))
                        np.testing.assert_array_equal(
                            np.asarray(f), expected_loaded_values(record)
                        )
                sfr.close()
                if archive.get("read_as_char_expected"):
                    sfr = q.open_fields(
                        str(src), "r", q.Coordinate(archive["new_size_node"])
                    )
                    for fn, expected in archive["read_as_char_expected"].items():
                        obj = sfr.read_raw(fn)
                        self.assertEqual(type(obj).__name__, expected["class"])
                        arr = np.asarray(obj)
                        self.assertEqual(arr.dtype.str, expected["numpy_dtype"])
                        self.assertEqual(list(arr.shape), expected["shape"])
                        self.assertEqual(
                            sha256_bytes(arr.tobytes()), expected["data_sha256"]
                        )
                        self.assertEqual(
                            bool(sfr.is_sparse_field(fn)), expected["is_sparse"]
                        )
                    sfr.close()
                out = self.tmp / ("archive_" + archive["id"])
                self._write_archive_from_manifest(archive, out)
                self.assertEqual(tree_hashes(out), fixture_tree_hashes(archive["path"]))

class NativeSizeofScalingTest(unittest.TestCase):
    """
    Native-precision loads scale multiplicity for a differing stored
    ``sizeof(M)`` (``stored_mult * stored_sizeof / target_sizeof``), and reject
    a non-exact division.  The stored field below is ComplexD with multiplicity
    2 (32 payload bytes per site); loading it as RealD must produce
    multiplicity 4.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-sizeof-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.total_site = (2, 2, 2, 2)

    def _make_complex_field(self):
        geo = q.Geometry(q.Coordinate(list(self.total_site)))
        f = q.Field(q.DataType.ComplexD, geo=geo, multiplicity=2)
        n_sites = int(np.prod(self.total_site))
        base = np.arange(n_sites * 2, dtype=np.float64).reshape(n_sites, 2)
        np.asarray(f)[...] = (base - 7.0) + 1j * (0.5 * base + 1.0)
        return f

    def _expected_reald(self, values):
        """Reinterpret ``(n, m)`` complex values as ``(n, 2*m)`` doubles."""
        values = np.asarray(values)
        out = np.empty((values.shape[0], 2 * values.shape[1]), dtype=np.float64)
        for m in range(values.shape[1]):
            out[:, 2 * m] = values[:, m].real
            out[:, 2 * m + 1] = values[:, m].imag
        return out

    def test_local_field_scales_multiplicity(self):
        f = self._make_complex_field()
        expected = self._expected_reald(np.asarray(f))
        path = self.tmp / "local" / "complex-d-m2.field"
        path.parent.mkdir()
        f.save(path)
        receiver = q.Field(q.DataType.RealD)
        ret = receiver.load(path)
        self.assertEqual(ret, expected.size * 8)
        self.assertEqual(receiver.multiplicity, 4)
        self.assertEqual(receiver.total_site.to_tuple(), self.total_site)
        np.testing.assert_array_equal(np.asarray(receiver), expected)

    def test_local_field_scales_in_both_directions(self):
        geo = q.Geometry(q.Coordinate(list(self.total_site)))
        n_sites = int(np.prod(self.total_site))
        f = q.Field(q.DataType.RealD, geo=geo, multiplicity=4)
        values = np.arange(n_sites * 4, dtype=np.float64).reshape(n_sites, 4) - 9.0
        np.asarray(f)[...] = values
        path = self.tmp / "local" / "real-d-m4.field"
        path.parent.mkdir()
        f.save(path)
        receiver = q.Field(q.DataType.ComplexD)
        receiver.load(path)
        self.assertEqual(receiver.multiplicity, 2)
        expected = values[:, 0::2] + 1j * values[:, 1::2]
        np.testing.assert_array_equal(np.asarray(receiver), expected)

    def test_local_field_nonexact_size_mismatch_raises(self):
        f = self._make_complex_field()
        path = self.tmp / "local" / "complex-d-m2.field"
        path.parent.mkdir()
        f.save(path)
        #
        # ColorMatrixF is 72 bytes: 32 payload bytes/site cannot be divided
        # exactly into 72-byte receiver elements.
        receiver = q.Field(q.DataType.ColorMatrixF)
        with self.assertRaisesRegex(ValueError, "not divisible"):
            receiver.load(path)

    def test_distributed_field_scales_multiplicity(self):
        f = self._make_complex_field()
        expected = self._expected_reald(np.asarray(f))
        path = self.tmp / "dist"
        f.save(path, new_size_node=(1, 1, 1, 1))
        receiver = q.Field(q.DataType.RealD)
        receiver.load(path)
        self.assertEqual(receiver.multiplicity, 4)
        self.assertEqual(receiver.total_site.to_tuple(), self.total_site)
        np.testing.assert_array_equal(np.asarray(receiver), expected)

    def test_selected_field_local_scales_and_replaces_multiplicity(self):
        self._make_complex_field()
        psel = q.PointsSelection(
            q.Coordinate(list(self.total_site)),
            [[0, 0, 0, 0], [1, 0, 1, 1]],
        )
        fsel = q.FieldSelection(psel)
        sf = q.SelectedField(q.DataType.ComplexD, fsel=fsel, multiplicity=2)
        n_selected = sf.n_elems
        base = np.arange(n_selected * 2, dtype=np.float64).reshape(n_selected, 2)
        np.asarray(sf)[...] = (base - 5.0) + 1j * (0.25 * base + 2.0)
        expected = self._expected_reald(np.asarray(sf))
        path = self.tmp / "selected.sfield"
        sf.save(path)
        #
        # qlat replaces the receiver multiplicity; a nonzero receiver
        # multiplicity that matches neither the stored nor the scaled value
        # must not be rejected.
        receiver = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=3)
        ret = receiver.load(path)
        self.assertEqual(ret, expected.size * 8)
        self.assertEqual(receiver.multiplicity, 4)
        np.testing.assert_array_equal(np.asarray(receiver), expected)

    def test_selected_field_local_nonexact_size_mismatch_raises(self):
        psel = q.PointsSelection(q.Coordinate(list(self.total_site)), [[0, 0, 0, 0]])
        fsel = q.FieldSelection(psel)
        sf = q.SelectedField(q.DataType.ComplexD, fsel=fsel, multiplicity=2)
        path = self.tmp / "selected.sfield"
        sf.save(path)
        receiver = q.SelectedField(q.DataType.ColorMatrixF, fsel=fsel, multiplicity=1)
        with self.assertRaisesRegex(ValueError, "not divisible"):
            receiver.load(path)

class SelectionIoRulesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-selection-io-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _global_psel(self):
        return q.PointsSelection(q.Coordinate(TOTAL_SITE), POINTS)

    def test_points_selection_load_checks_geo(self):
        path = self.tmp / "psel.lati"
        self._global_psel().save(path)
        geo = q.Geometry(q.Coordinate(TOTAL_SITE))
        loaded = q.PointsSelection()
        loaded.load(path, geo=geo)
        self.assertEqual(loaded.size(), len(POINTS))
        for got, want in zip(loaded, POINTS):
            self.assertEqual(got.to_tuple(), tuple(want))
        self.assertEqual(q.load_points_selection(str(path)).size(), len(POINTS))
        with self.assertRaisesRegex(ValueError, "total_site does not match"):
            q.PointsSelection().load(path, geo=q.Geometry(q.Coordinate([4, 4, 4, 4])))
        with self.assertRaisesRegex(TypeError, "must be a Geometry"):
            q.PointsSelection().load(path, geo=q.Coordinate(TOTAL_SITE))

    def test_points_selection_lati_rejects_non_int_dtype(self):
        # A structurally valid idx/mu file whose base dtype is not Int.
        ld = q.LatData(dtype=q.DataType.RealD)
        arr = np.array(
            [[2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        ld.from_numpy(arr, dim_names=["idx", "mu"])
        ld._dims[0].indices = ["total_site"]
        blob = ld.save_str()
        path = self.tmp / "wrong-dtype.lati"
        path.write_bytes(blob)
        with self.assertRaisesRegex(RuntimeError, "expected dtype 'Int'"):
            q.PointsSelection().load(path)
        with self.assertRaisesRegex(RuntimeError, "expected dtype 'Int'"):
            q.load_points_selection(str(path))
        with self.assertRaisesRegex(ValueError, "expected Int LatData"):
            q.PointsSelection().from_bytes(blob)
        with self.assertRaisesRegex(ValueError, "expected Int LatData"):
            q.PointsSelection().load_str(blob)

    def test_points_selection_save_requires_global(self):
        geo = q.Geometry(q.Coordinate(TOTAL_SITE))
        full = q.PointsSelection(geo)
        self.assertEqual(full.points_dist_type, "f")
        path = self.tmp / "full.lati"
        with self.assertRaisesRegex(ValueError, "must be Global"):
            full.save(path)
        with self.assertRaisesRegex(ValueError, "must be Global"):
            q.save_points_selection(full, str(path))
        fsel_local = q.FieldSelection(self._global_psel())
        local = q.PointsSelection(fsel_local)
        self.assertEqual(local.points_dist_type, "l")
        with self.assertRaisesRegex(ValueError, "must be Global"):
            local.save(path)
        #
        # Serializing as bytes is not the file-write path and accepts any
        # distribution type, as in qlat.
        self.assertIsInstance(full.to_bytes(), bytes)

    def test_selected_points_distribution_and_writer_rules(self):
        self.assertEqual(q.SelectedPoints(q.DataType.RealD).points_dist_type, "g")
        geo = q.Geometry(q.Coordinate(TOTAL_SITE))
        full_psel = q.PointsSelection(geo)
        full_sp = q.SelectedPoints(q.DataType.RealD, psel=full_psel, multiplicity=1)
        np.asarray(full_sp)[...] = 1.0
        with self.assertRaisesRegex(ValueError, "points_dist_type must be Global"):
            full_sp.to_lat_data()
        with self.assertRaisesRegex(ValueError, "points_dist_type must be Global"):
            full_sp.to_bytes()
        with self.assertRaisesRegex(ValueError, "points_dist_type must be Global"):
            full_sp.save(self.tmp / "full.sp")
        uninitialized = q.SelectedPoints(q.DataType.RealD)
        with self.assertRaisesRegex(ValueError, "not initialized"):
            uninitialized.to_lat_data()
        with self.assertRaisesRegex(ValueError, "not initialized"):
            uninitialized.save(self.tmp / "uninitialized.lat")

    def test_selected_points_load_without_selection_is_global(self):
        psel = self._global_psel()
        sp = q.SelectedPoints(q.DataType.RealD, psel=psel, multiplicity=1)
        np.asarray(sp)[...] = np.arange(len(psel), dtype=np.float64).reshape(-1, 1)
        ld = sp.to_lat_data()
        fresh = q.SelectedPoints(q.DataType.RealD)
        fresh.from_lat_data(ld)
        self.assertEqual(fresh.points_dist_type, "g")
        self.assertEqual(fresh.n_points, len(psel))
        np.testing.assert_array_equal(np.asarray(fresh), np.asarray(sp))
        #
        # An empty pre-existing selection is not a preserved selection; the
        # load replaces its point count and starts Global, as in qlat.
        empty_psel = q.PointsSelection(q.Coordinate(TOTAL_SITE))
        target = q.SelectedPoints(q.DataType.RealD, psel=empty_psel, multiplicity=1)
        target.from_lat_data(ld)
        self.assertEqual(target.points_dist_type, "g")
        self.assertEqual(target.n_points, len(psel))
        self.assertEqual(target.psel.size(), 0)
        np.testing.assert_array_equal(np.asarray(target), np.asarray(sp))
        #
        # A non-empty selection with a different point count is still rejected.
        other_psel = q.PointsSelection(q.Coordinate(TOTAL_SITE), [[0, 0, 0, 0]])
        mismatch = q.SelectedPoints(q.DataType.RealD, psel=other_psel, multiplicity=1)
        with self.assertRaisesRegex(ValueError, "point count does not match"):
            mismatch.from_lat_data(ld)

    def test_points_selection_legacy_txt_roundtrip(self):
        psel = self._global_psel()
        path = self.tmp / "selection.txt"
        self.assertIsNone(psel.save(path))
        self.assertEqual(
            path.read_bytes(),
            b"3\n    0      0   0   0   0\n"
            b"    1      1   0   1   1\n"
            b"    2      1   1   2   0\n",
        )
        self.assertNotIn(b"#!/usr/bin/env lat-io-", path.read_bytes())
        # The module wrapper routes .txt through the same legacy writer.
        path2 = self.tmp / "selection-wrapper.txt"
        self.assertIsNone(q.save_points_selection(psel, str(path2)))
        self.assertEqual(path2.read_bytes(), path.read_bytes())
        geo = q.Geometry(q.Coordinate(TOTAL_SITE))
        loaded = q.PointsSelection()
        self.assertIsNone(loaded.load(path, geo=geo))
        self.assertEqual(loaded.total_site.to_tuple(), tuple(TOTAL_SITE))
        self.assertEqual(loaded.points_dist_type, "g")
        self.assertEqual(loaded.size(), len(POINTS))
        for got, want in zip(loaded, POINTS):
            self.assertEqual(got.to_tuple(), tuple(want))
        # No total_site is stored in the text file, so geo is mandatory.
        with self.assertRaisesRegex(ValueError, "geo is required"):
            q.PointsSelection().load(path)
        with self.assertRaisesRegex(ValueError, "geo is required"):
            q.load_points_selection(str(path))
        # .lati save/load also return None and the wrapper returns the object.
        lati = self.tmp / "selection.lati"
        self.assertIsNone(psel.save(lati))
        lati_loaded = q.PointsSelection()
        self.assertIsNone(lati_loaded.load(lati, geo=geo))
        self.assertEqual(lati_loaded, psel)
        wrapper_loaded = q.load_points_selection(str(lati))
        self.assertEqual(wrapper_loaded, psel)
        # Only the two documented suffixes are accepted.
        with self.assertRaisesRegex(ValueError, 'ends_with\\(path, "\\.lati"\\)'):
            psel.save(self.tmp / "selection.bin")
        with self.assertRaisesRegex(ValueError, 'ends_with\\(path, "\\.lati"\\)'):
            q.PointsSelection().load(self.tmp / "selection.bin", geo=geo)

    def test_points_selection_legacy_txt_rejects_malformed_input(self):
        geo = q.Geometry(q.Coordinate(TOTAL_SITE))
        cases = [
            ("empty", b"", "missing count line"),
            ("non-integer count", b"x\n", "malformed .txt count line"),
            ("negative count", b"-1\n", "negative point count"),
            ("too few rows", b"3\n0 0 0 0 0\n", "only 1 available"),
            ("short row", b"1\n0 0 0 0\n", "expected at least 5 fields"),
            ("row index mismatch", b"1\n1 1 0 1 1\n", "does not match 0"),
            ("non-integer coordinate", b"1\n0 x 0 1 1\n", "malformed .txt point row 0"),
            ("coordinate overflow", b"1\n0 2147483648 0 0 0\n", "out of range"),
            ("count overflow", b"9223372036854775808\n", "out of range"),
        ]
        for label, content, pattern in cases:
            with self.subTest(case=label):
                path = self.tmp / ("bad-" + label.replace(" ", "-") + ".txt")
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, pattern):
                    q.PointsSelection().load(path, geo=geo)
        # Rows after the declared count are ignored, as in the legacy reader.
        path = self.tmp / "trailing.txt"
        path.write_bytes(b"1\n0 1 2 3 4\n0 9 9 9 9\n")
        loaded = q.PointsSelection()
        self.assertIsNone(loaded.load(path, geo=geo))
        self.assertEqual(loaded.size(), 1)
        self.assertEqual(loaded[0].to_tuple(), (1, 2, 3, 4))

    def test_selected_points_save_load_return_none(self):
        psel = self._global_psel()
        sp = q.SelectedPoints(q.DataType.RealD, psel=psel, multiplicity=1)
        np.asarray(sp)[...] = np.arange(len(psel), dtype=np.float64).reshape(-1, 1)
        path = self.tmp / "selected.sp"
        self.assertIsNone(sp.save(path))
        self.assertTrue(path.read_bytes().startswith(b"#!/usr/bin/env lat-io-"))
        loaded = q.SelectedPoints(q.DataType.RealD)
        self.assertIsNone(loaded.load(path))
        np.testing.assert_array_equal(np.asarray(loaded), np.asarray(sp))
        self.assertEqual(loaded.n_points, sp.n_points)

class GaugeFormatTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-gauge-io-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _header_fixture(self, fixture_id):
        entry = next(e for e in MANIFEST["fixtures"] if e["id"] == fixture_id)
        fixture = FIXTURES / entry["files"][0]["path"]
        raw = fixture.read_bytes()
        lines, payload = split_header_and_payload(raw)
        geo = q.Geometry(q.Coordinate(entry["geometry"]["total_site"]))
        return entry, geo, fixture, raw, lines, payload

    def test_nersc_gauge_field(self):
        entry = next(e for e in MANIFEST["fixtures"] if e["id"] == "gauge_field_nersc")
        geo = q.Geometry(q.Coordinate(entry["geometry"]["total_site"]))
        fixture = FIXTURES / entry["files"][0]["path"]
        loaded_fixture = FIXTURES / entry["old_load_save_file"]["path"]
        gf_save = q.GaugeField(geo)
        fill_object(gf_save, entry)
        out = self.tmp / "gauge_field_nersc_save"
        gf_save.save_nersc(str(out))
        self.assertEqual(
            sha256_bytes(normalize_nersc_archive_date(out.read_bytes())),
            entry["files"][0]["canonical_sha256_ignoring_archive_date"],
        )
        self.assertEqual(
            normalize_nersc_archive_date(out.read_bytes()),
            normalize_nersc_archive_date(fixture.read_bytes()),
        )
        gf = q.GaugeField(geo)
        gf.load_nersc(str(fixture))
        arr = np.asarray(gf)
        self.assertEqual(arr.shape, (32, 4, 3, 3))
        # The pure-Python Gram-Schmidt unitarization differs from the old C++
        # FMA arithmetic in the last bits; all matrix values are close and the
        # first two stored rows match the old loaded fixture to ~1e-15.
        _header, off = q.field._read_gauge_field_header(str(loaded_fixture))
        raw_loaded = (loaded_fixture).read_bytes()[off:]
        old_rows = (
            np.frombuffer(raw_loaded, dtype=">c16")
            .astype(np.complex128)
            .reshape(32, 4, 6)
        )
        np.testing.assert_allclose(
            arr[..., 0, :], old_rows[..., :3], rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            arr[..., 1, :], old_rows[..., 3:], rtol=0, atol=1e-13
        )
        self.assertLessEqual(q.get_unitarity_error(gf), 1e-13)
        # Header observables match the old loaded file, and save/load roundtrip
        # preserves the field.
        old_header, _ = q.field._read_gauge_field_header(str(loaded_fixture))
        out2 = self.tmp / "gauge_field_nersc_loaded"
        gf.save_nersc(str(out2))
        saved_header, _ = q.field._read_gauge_field_header(str(out2))
        self.assertEqual(saved_header["LINK_TRACE"], old_header["LINK_TRACE"])
        self.assertEqual(saved_header["PLAQUETTE"], old_header["PLAQUETTE"])
        gf2 = q.GaugeField(geo)
        gf2.load_nersc(str(out2))
        np.testing.assert_allclose(np.asarray(gf2), arr, rtol=0, atol=1e-13)

    def test_nersc_save_load_returns_and_file_error_semantics(self):
        entry, geo, fixture, raw, lines, payload = self._header_fixture(
            "gauge_field_nersc"
        )
        gf = q.GaugeField(geo)
        fill_object(gf, entry)
        out = self.tmp / "ner-save.dat"
        ret = gf.save_nersc(str(out))
        self.assertEqual(ret, len(payload))
        self.assertEqual(len(split_header_and_payload(out.read_bytes())[1]), ret)
        baseline = q.GaugeField(geo)
        self.assertEqual(baseline.load_nersc(str(fixture)), len(payload))
        baseline_arr = np.asarray(baseline).copy()
        # Missing / header-only / clearly short files clear the target and
        # return 0, matching qlat's seek-to-end read of the payload.
        for label, data in [
            ("header-only", join_header_and_payload(lines, b"")),
            ("short", join_header_and_payload(lines, payload[:100])),
        ]:
            with self.subTest(case=label):
                path = self.tmp / ("ner-" + label + ".dat")
                path.write_bytes(data)
                target = q.GaugeField(geo)
                np.asarray(target)[...] = baseline_arr
                self.assertEqual(target.load_nersc(str(path)), 0)
                self.assertFalse(target.initialized)
        target = q.GaugeField(geo)
        np.asarray(target)[...] = baseline_arr
        self.assertEqual(target.load_nersc(str(self.tmp / "ner-missing.dat")), 0)
        self.assertFalse(target.initialized)
        # A near-complete payload truncation is rejected without mutation.
        path = self.tmp / "ner-trunc.dat"
        path.write_bytes(raw[:-16])
        target = q.GaugeField(geo)
        np.asarray(target)[...] = baseline_arr
        before = np.asarray(target).copy()
        with self.assertRaisesRegex(OSError, "data bytes, expected"):
            target.load_nersc(str(path))
        np.testing.assert_array_equal(np.asarray(target), before)
        # Trailing bytes after the declared payload are ignored.
        path = self.tmp / "ner-extra.dat"
        path.write_bytes(raw + b"\x00" * 16)
        target = q.GaugeField(geo)
        self.assertEqual(target.load_nersc(str(path)), len(payload))
        np.testing.assert_array_equal(np.asarray(target), baseline_arr)
        # Header validation, empty files and checksum mismatches raise before
        # mutating the target.
        cases = [
            ("empty", b"", OSError, "not a NERSC gauge field file"),
            (
                "directory",
                self.tmp,
                ValueError,
                "not a regular file",
            ),
        ]
        for label, mutate, pattern in [
            (
                "missing-datatype",
                lambda ls: remove_header_value(ls, "DATATYPE"),
                "unsupported NERSC DATATYPE",
            ),
            (
                "bad-datatype",
                lambda ls: set_header_value(ls, "DATATYPE", "4D_SU3_GAUGE_BOGUS"),
                "unsupported NERSC DATATYPE",
            ),
            (
                "missing-floating",
                lambda ls: remove_header_value(ls, "FLOATING_POINT"),
                "FLOATING_POINT must be",
            ),
            (
                "bad-floating",
                lambda ls: set_header_value(ls, "FLOATING_POINT", "IEEE32BIG"),
                "FLOATING_POINT must be",
            ),
            (
                "checksum-mismatch",
                lambda ls: set_header_value(ls, "CHECKSUM", "00000000"),
                "CHECKSUM mismatch",
            ),
            (
                "crc-mismatch",
                lambda ls: set_header_value(ls, "CRC32HASH", "00000000"),
                "CRC32HASH mismatch",
            ),
            (
                "malformed-checksum",
                lambda ls: set_header_value(ls, "CHECKSUM", "1234567"),
                "malformed NERSC CHECKSUM token",
            ),
        ]:
            header = list(lines)
            mutate(header)
            exc_type = (
                OSError
                if label in ("checksum-mismatch", "crc-mismatch")
                else ValueError
            )
            cases.append(
                (
                    label,
                    join_header_and_payload(header, payload),
                    exc_type,
                    pattern,
                )
            )
        for label, data, exc_type, pattern in cases:
            with self.subTest(case=label):
                if isinstance(data, bytes):
                    path = self.tmp / ("ner-" + label + ".dat")
                    path.write_bytes(data)
                else:
                    path = data
                target = q.GaugeField(geo)
                np.asarray(target)[...] = baseline_arr
                before = np.asarray(target).copy()
                with self.assertRaisesRegex(exc_type, pattern):
                    target.load_nersc(str(path))
                np.testing.assert_array_equal(np.asarray(target), before)

    def test_nersc_three_row_and_little_endian_layouts(self):
        _entry, geo, _fixture, _raw, lines, _payload = self._header_fixture(
            "gauge_field_nersc"
        )
        n_sites = geo.local_volume
        arr = make_unitary_site_array(n_sites)
        a6 = arr.reshape(n_sites, 4, 9)[..., :6].reshape(n_sites, 4, 6)
        checksum6 = q.field._get_simple_checksum(a6)
        big6 = a6.astype(np.dtype(">c16"), copy=True).tobytes()
        little6 = a6.astype(np.dtype("<c16"), copy=True).tobytes()
        # Big-endian two-row file.
        header = list(lines)
        set_header_value(header, "FLOATING_POINT", "IEEE64BIG")
        set_header_value(header, "CHECKSUM", f"{checksum6:08X}")
        set_header_value(header, "CRC32HASH", f"{q.field._get_crc32(big6):08x}")
        big_path = self.tmp / "ner-big2row.dat"
        big_path.write_bytes(join_header_and_payload(header, big6))
        # Little-endian two-row file with the same decoded data.
        header = list(lines)
        set_header_value(header, "FLOATING_POINT", "IEEE64LITTLE")
        set_header_value(header, "CHECKSUM", f"{checksum6:08X}")
        set_header_value(header, "CRC32HASH", f"{q.field._get_crc32(little6):08x}")
        little_path = self.tmp / "ner-little2row.dat"
        little_path.write_bytes(join_header_and_payload(header, little6))
        big = q.GaugeField(geo)
        little = q.GaugeField(geo)
        expected2 = n_sites * 4 * 6 * 16
        self.assertEqual(big.load_nersc(str(big_path)), expected2)
        self.assertEqual(little.load_nersc(str(little_path)), expected2)
        np.testing.assert_array_equal(np.asarray(big), np.asarray(little))
        # Three-row file stores all nine complex entries and is not unitarized.
        a9 = arr.reshape(n_sites, 4, 9)
        big9 = a9.astype(np.dtype(">c16"), copy=True).tobytes()
        header = list(lines)
        set_header_value(header, "DATATYPE", "4D_SU3_GAUGE_3x3")
        set_header_value(header, "FLOATING_POINT", "IEEE64BIG")
        set_header_value(header, "CHECKSUM", f"{q.field._get_simple_checksum(a9):08X}")
        set_header_value(header, "CRC32HASH", f"{q.field._get_crc32(big9):08x}")
        three_path = self.tmp / "ner-3row.dat"
        three_path.write_bytes(join_header_and_payload(header, big9))
        three = q.GaugeField(geo)
        self.assertEqual(three.load_nersc(str(three_path)), n_sites * 4 * 9 * 16)
        np.testing.assert_array_equal(np.asarray(three), arr)

    def test_cps_gauge_transform_and_generic(self):
        entry = next(
            e for e in MANIFEST["fixtures"] if e["category"] == "cps_gauge_transform"
        )
        gt = q.GaugeTransform(q.Geometry(q.Coordinate(entry["geometry"]["total_site"])))
        gt.load_cps(str(FIXTURES / entry["files"][0]["path"]))
        np.testing.assert_array_equal(np.asarray(gt), expected_values(entry))
        out = self.tmp / "gauge_transform_cps"
        gt.save_cps(str(out))
        self.assertEqual(sha256_file(out), entry["files"][0]["sha256"])
        generic_entry = next(
            e
            for e in MANIFEST["fixtures"]
            if e["category"] == "gauge_transform_generic"
        )
        gt2 = q.GaugeTransform(
            q.Geometry(q.Coordinate(generic_entry["geometry"]["total_site"]))
        )
        gt2.load(
            FIXTURES / generic_entry["files"][0]["path"],
            **io_kwargs(generic_entry["new_load"]),
        )
        np.testing.assert_array_equal(np.asarray(gt2), expected_values(generic_entry))
        out2 = self.tmp / "gauge_transform_double"
        gt2.save(out2, **io_kwargs(generic_entry["new_save"]))
        self.assertEqual(sha256_file(out2), generic_entry["files"][0]["sha256"])

    def test_cps_gauge_transform_return_values_and_error_semantics(self):
        _entry, geo, fixture, raw, lines, payload = self._header_fixture(
            "gauge_transform_cps"
        )
        expected = len(payload)
        baseline = q.GaugeTransform()
        self.assertEqual(baseline.load_cps(str(fixture)), expected)
        baseline_arr = np.asarray(baseline).copy()
        out = self.tmp / "cps-save.dat"
        self.assertEqual(baseline.save_cps(str(out)), expected)
        self.assertEqual(out.read_bytes(), fixture.read_bytes())
        # Missing / header-only / clearly short files clear the target and
        # return 0.
        for label, data in [
            ("header-only", join_header_and_payload(lines, b"")),
            ("short", join_header_and_payload(lines, payload[:100])),
        ]:
            with self.subTest(case=label):
                path = self.tmp / ("cps-" + label + ".dat")
                path.write_bytes(data)
                target = q.GaugeTransform(geo)
                np.asarray(target)[...] = baseline_arr
                self.assertEqual(target.load_cps(str(path)), 0)
                self.assertFalse(target.initialized)
        target = q.GaugeTransform(geo)
        np.asarray(target)[...] = baseline_arr
        self.assertEqual(target.load_cps(str(self.tmp / "cps-missing.dat")), 0)
        self.assertFalse(target.initialized)
        # A near-complete payload truncation raises without mutation.
        path = self.tmp / "cps-trunc.dat"
        path.write_bytes(raw[:-16])
        target = q.GaugeTransform(geo)
        np.asarray(target)[...] = baseline_arr
        before = np.asarray(target).copy()
        with self.assertRaisesRegex(ValueError, "payload has"):
            target.load_cps(str(path))
        np.testing.assert_array_equal(np.asarray(target), before)
        # Trailing bytes after the declared payload are ignored.
        path = self.tmp / "cps-extra.dat"
        path.write_bytes(raw + b"\x00" * 16)
        target = q.GaugeTransform(geo)
        self.assertEqual(target.load_cps(str(path)), expected)
        np.testing.assert_array_equal(np.asarray(target), baseline_arr)
        cases = [
            ("empty", b"", ValueError, "not a CPS gauge-transform header"),
            ("directory", self.tmp, ValueError, "not a regular file"),
        ]
        for label, mutate, pattern in [
            (
                "checksum-mismatch",
                lambda ls: set_header_value(ls, "CHECKSUM", "00000000"),
                "CHECKSUM mismatch",
            ),
            (
                "missing-checksum",
                lambda ls: remove_header_value(ls, "CHECKSUM"),
                "missing CHECKSUM",
            ),
            (
                "malformed-checksum",
                lambda ls: set_header_value(ls, "CHECKSUM", "1234567"),
                "malformed CPS gauge-transform CHECKSUM token",
            ),
            (
                "bad-data-per-site",
                lambda ls: set_header_value(ls, "DATA_PER_SITE", "17"),
                "DATA_PER_SITE must be 18",
            ),
            (
                "missing-data-per-site",
                lambda ls: remove_header_value(ls, "DATA_PER_SITE"),
                "DATA_PER_SITE must be 18",
            ),
            (
                "bad-floating",
                lambda ls: set_header_value(ls, "FLOATING_POINT", "IEEE32BIG"),
                "FLOATING_POINT must be",
            ),
            (
                "missing-floating",
                lambda ls: remove_header_value(ls, "FLOATING_POINT"),
                "FLOATING_POINT must be",
            ),
            (
                "junk-dimension",
                lambda ls: set_header_value(ls, "DIMENSION_1", "2junk"),
                "malformed DIMENSION_1",
            ),
            (
                "missing-dimension",
                lambda ls: remove_header_value(ls, "DIMENSION_2"),
                "missing DIMENSION_2",
            ),
        ]:
            header = list(lines)
            mutate(header)
            cases.append(
                (
                    label,
                    join_header_and_payload(header, payload),
                    ValueError,
                    pattern,
                )
            )
        for label, data, exc_type, pattern in cases:
            with self.subTest(case=label):
                if isinstance(data, bytes):
                    path = self.tmp / ("cps-" + label + ".dat")
                    path.write_bytes(data)
                else:
                    path = data
                target = q.GaugeTransform(geo)
                np.asarray(target)[...] = baseline_arr
                before = np.asarray(target).copy()
                with self.assertRaisesRegex(exc_type, pattern):
                    target.load_cps(str(path))
                np.testing.assert_array_equal(np.asarray(target), before)
        # Custom metadata is accepted on load but a save resets the header to
        # qlat's defaults rather than reusing the loaded metadata.
        header = list(lines)
        set_header_value(header, "HDR_VERSION", "2.5")
        set_header_value(header, "STORAGE_FORMAT", "9.9")
        set_header_value(header, "GF_TYPE", "CUSTOM_T")
        set_header_value(header, "GF_ACCURACY", "1e-10")
        custom = self.tmp / "cps-custom.dat"
        custom.write_bytes(join_header_and_payload(header, payload))
        target = q.GaugeTransform()
        self.assertEqual(target.load_cps(str(custom)), expected)
        np.testing.assert_array_equal(np.asarray(target), baseline_arr)
        out2 = self.tmp / "cps-custom-resave.dat"
        self.assertEqual(target.save_cps(str(out2)), expected)
        self.assertEqual(out2.read_bytes(), fixture.read_bytes())

class ArchiveRecordValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-archive-record-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_nonpositive_data_length_is_rejected(self):
        name = b"field"
        for data_len in (0, -1):
            with self.subTest(data_len=data_len):
                root = self.tmp / f"archive_{data_len}"
                (root / "00").mkdir(parents=True)
                (root / "geon-info.txt").write_text(
                    "geon.num_node = 1\n"
                    "geon.size_node[0] = 1\n"
                    "geon.size_node[1] = 1\n"
                    "geon.size_node[2] = 1\n"
                    "geon.size_node[3] = 1\n"
                )
                record = (
                    struct.pack("<i", len(name) + 1)
                    + name
                    + b"\x00"
                    + struct.pack("<I", 0)
                    + struct.pack("<i", 4)
                    + struct.pack("<4i", 2, 2, 2, 2)
                    + struct.pack("<4i", 1, 1, 1, 1)
                    + struct.pack("<q", data_len)
                )
                (root / "00" / "0000000000").write_bytes(record)
                with self.assertRaisesRegex(ValueError, "invalid archive data length"):
                    q.open_fields(str(root), "r")

    def test_new_writer_rejects_existing_path(self):
        grid = q.Coordinate([1, 1, 1, 1])
        existing_dir = self.tmp / "existing-dir"
        existing_dir.mkdir()
        with self.assertRaisesRegex(RuntimeError, "cannot open for write"):
            q.open_fields(str(existing_dir), "w", grid)
        existing_file = self.tmp / "existing-file"
        existing_file.write_bytes(b"not an archive")
        with self.assertRaisesRegex(RuntimeError, "cannot open for write"):
            q.open_fields(str(existing_file), "w", grid)

    def test_sparse_archive_record_loads_into_full_field(self):
        # qlat decompresses the bitset when a sparse archive record is loaded
        # into a full Field; unselected sites become zeros.
        total = [2, 2, 2, 2]
        grid = q.Coordinate([1, 1, 1, 1])
        root = self.tmp / "sparse_archive"
        psel = q.PointsSelection(q.Coordinate(total), [[0, 0, 0, 0], [1, 0, 1, 1]])
        fsel = q.FieldSelection(psel)
        sf = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
        np.asarray(sf)[...] = np.array([[11.0], [22.0]])
        writer = q.open_fields(str(root), "w", grid)
        try:
            sf.save(writer, field_name="sparse")
        finally:
            writer.close()
        reader = q.open_fields(str(root), "r")
        try:
            f = q.Field(q.DataType.RealD)
            ret = f.load(reader, field_name="sparse")
            expected = np.zeros((16, 1), dtype=np.float64)
            expected[fsel.indices[0], 0] = 11.0
            expected[fsel.indices[1], 0] = 22.0
            self.assertEqual(ret, 18)
            self.assertEqual(f.multiplicity, 1)
            np.testing.assert_array_equal(np.asarray(f), expected)
            # The same record still loads as a SelectedField.
            sf2 = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
            sf2.load(reader, field_name="sparse")
            np.testing.assert_array_equal(np.asarray(sf2), np.array([[11.0], [22.0]]))
        finally:
            reader.close()

    def test_empty_sparse_archive_record_has_no_field_multiplicity(self):
        total = [2, 2, 2, 2]
        grid = q.Coordinate([1, 1, 1, 1])
        root = self.tmp / "empty_sparse_archive"
        psel = q.PointsSelection(q.Coordinate(total))
        fsel = q.FieldSelection(psel)
        sf = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
        writer = q.open_fields(str(root), "w", grid)
        try:
            sf.save(writer, field_name="empty")
        finally:
            writer.close()
        reader = q.open_fields(str(root), "r")
        try:
            with self.assertRaisesRegex(ValueError, "no selected points"):
                q.Field(q.DataType.RealD).load(reader, field_name="empty")
        finally:
            reader.close()

    def _write_field_archive(self, root, total, entries):
        geo = q.Geometry(q.Coordinate(total))
        writer = q.open_fields(str(root), "w", q.Coordinate([1, 1, 1, 1]))
        try:
            for name, multiplicity, arr in entries:
                field = q.Field(q.DataType.RealD, geo=geo, multiplicity=multiplicity)
                np.asarray(field)[...] = arr
                field.save(writer, field_name=name)
        finally:
            writer.close()
        return root / "00" / "0000000000"

    def test_truncated_payload_tail_is_listed_and_repaired_by_append(self):
        root = self.tmp / "truncated-tail"
        total = [2, 2, 2, 2]
        f_arr = np.arange(32, dtype=np.float64).reshape(16, 2) - 4.0
        keep_arr = np.arange(32, dtype=np.float64).reshape(16, 2) + 100.0
        data_path = self._write_field_archive(
            root, total, [("f", 2, f_arr), ("keep", 2, keep_arr)]
        )
        # Cut into the last record's payload, leaving its header intact.
        data_path.write_bytes(data_path.read_bytes()[:-12])
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(list(reader.list()), ["f", "keep"])
            loaded = q.Field(q.DataType.RealD)
            self.assertEqual(loaded.load(reader, field_name="f"), 256)
            np.testing.assert_array_equal(np.asarray(loaded), f_arr)
            target = q.Field(q.DataType.RealD)
            with self.assertRaisesRegex(ValueError, "truncated archive data"):
                target.load(reader, field_name="keep")
            self.assertFalse(target.initialized)
        finally:
            reader.close()
        # Appending discards the incomplete tail and extends the complete
        # prefix, so the archive is repaired rather than left unreadable.
        after_arr = np.arange(16, dtype=np.float64).reshape(16, 1) + 1000.0
        after = q.Field(
            q.DataType.RealD,
            geo=q.Geometry(q.Coordinate(total)),
            multiplicity=1,
        )
        np.asarray(after)[...] = after_arr
        writer = q.open_fields(str(root), "a")
        try:
            self.assertEqual(after.save(writer, field_name="after"), 128)
        finally:
            writer.close()
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(list(reader.list()), ["f", "after"])
            loaded_f = q.Field(q.DataType.RealD)
            self.assertEqual(loaded_f.load(reader, field_name="f"), 256)
            np.testing.assert_array_equal(np.asarray(loaded_f), f_arr)
            loaded_after = q.Field(q.DataType.RealD)
            self.assertEqual(loaded_after.load(reader, field_name="after"), 128)
            np.testing.assert_array_equal(np.asarray(loaded_after), after_arr)
        finally:
            reader.close()

    def test_incomplete_header_tail_is_tolerated_and_repaired_by_append(self):
        root = self.tmp / "incomplete-header-tail"
        total = [2, 2, 2, 2]
        f_arr = np.arange(32, dtype=np.float64).reshape(16, 2) - 4.0
        data_path = self._write_field_archive(root, total, [("f", 2, f_arr)])
        # A partial record tag at EOF cannot be parsed but is a truncation, not
        # corruption; qlat stops its read-through there and the list survives.
        data_path.write_bytes(data_path.read_bytes() + b"\x01\x00")
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(list(reader.list()), ["f"])
            loaded = q.Field(q.DataType.RealD)
            self.assertEqual(loaded.load(reader, field_name="f"), 256)
            np.testing.assert_array_equal(np.asarray(loaded), f_arr)
        finally:
            reader.close()
        after_arr = np.arange(16, dtype=np.float64).reshape(16, 1) + 2000.0
        after = q.Field(
            q.DataType.RealD,
            geo=q.Geometry(q.Coordinate(total)),
            multiplicity=1,
        )
        np.asarray(after)[...] = after_arr
        writer = q.open_fields(str(root), "a")
        try:
            self.assertEqual(after.save(writer, field_name="after"), 128)
        finally:
            writer.close()
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(list(reader.list()), ["f", "after"])
            loaded_after = q.Field(q.DataType.RealD)
            self.assertEqual(loaded_after.load(reader, field_name="after"), 128)
            np.testing.assert_array_equal(np.asarray(loaded_after), after_arr)
        finally:
            reader.close()

    def test_garbage_record_tail_is_rejected_by_reader_and_repaired_by_append(self):
        root = self.tmp / "garbage-tail"
        total = [2, 2, 2, 2]
        f_arr = np.arange(32, dtype=np.float64).reshape(16, 2) - 4.0
        data_path = self._write_field_archive(root, total, [("f", 2, f_arr)])
        original = data_path.read_bytes()
        data_path.write_bytes(original + b"GARBAGE" * 4)
        with self.assertRaisesRegex(ValueError, "malformed archive tag"):
            q.open_fields(str(root), "r")
        # Appending treats the unparseable tail as corruption to drop: it
        # truncates the node back to the last complete record, refreshes the
        # index, and continues writing.
        after_arr = np.arange(16, dtype=np.float64).reshape(16, 1) + 3000.0
        after = q.Field(
            q.DataType.RealD,
            geo=q.Geometry(q.Coordinate(total)),
            multiplicity=1,
        )
        np.asarray(after)[...] = after_arr
        writer = q.open_fields(str(root), "a")
        try:
            self.assertEqual(list(writer.list()), ["f"])
            self.assertEqual(data_path.read_bytes(), original)
            self.assertEqual(after.save(writer, field_name="after"), 128)
        finally:
            writer.close()
        self.assertTrue(data_path.read_bytes().startswith(original))
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(list(reader.list()), ["f", "after"])
            loaded_f = q.Field(q.DataType.RealD)
            self.assertEqual(loaded_f.load(reader, field_name="f"), 256)
            np.testing.assert_array_equal(np.asarray(loaded_f), f_arr)
            loaded_after = q.Field(q.DataType.RealD)
            self.assertEqual(loaded_after.load(reader, field_name="after"), 128)
            np.testing.assert_array_equal(np.asarray(loaded_after), after_arr)
        finally:
            reader.close()

    def test_multi_node_field_with_a_truncated_tail_node_is_rejected(self):
        root = self.tmp / "multinode-truncated-tail"
        total = [2, 2, 2, 2]
        f_arr = np.arange(32, dtype=np.float64).reshape(16, 2) - 4.0
        geo = q.Geometry(q.Coordinate(total))
        writer = q.open_fields(str(root), "w", q.Coordinate([1, 1, 1, 2]))
        try:
            field = q.Field(q.DataType.RealD, geo=geo, multiplicity=2)
            np.asarray(field)[...] = f_arr
            self.assertEqual(field.save(writer, field_name="f"), 256)
        finally:
            writer.close()
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(list(reader.list()), ["f"])
        finally:
            reader.close()
        # Truncate one node's only record inside its header: the field is still
        # present on the other node, while qlat's per-node list check requires
        # every node to agree, so listing must fail rather than omit the field.
        data_files = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and p.parent.name.isdigit() and p.name.isdigit()
        )
        self.assertEqual(len(data_files), 2)
        data_files[-1].write_bytes(data_files[-1].read_bytes()[:2])
        with self.assertRaisesRegex(ValueError, "has no record on node"):
            q.open_fields(str(root), "r")

class CpsGridPropTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-cps-grid-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_cps_prop_double(self):
        entry = next(e for e in MANIFEST["fixtures"] if e["category"] == "cps_prop")
        geo = q.Geometry(q.Coordinate(entry["geometry"]["total_site"]))
        prop = q.Field(q.DataType.WilsonMatrix, geo=geo, multiplicity=1)
        fixture = FIXTURES / entry["files"][0]["path"]
        q.load_cps_prop_double(prop, str(fixture))
        np.testing.assert_array_equal(np.asarray(prop), expected_values(entry))
        out = self.tmp / "cps_prop_double.out"
        q.save_cps_prop_double(prop, str(out))
        self.assertEqual(out.read_bytes(), fixture.read_bytes())

    def test_grid_prop_float_and_double(self):
        entries = [e for e in MANIFEST["fixtures"] if e["category"] == "grid_prop"]
        self.assertEqual(len(entries), 2)
        for entry in entries:
            with self.subTest(fixture=entry["id"]):
                geometry = entry["geometry"]
                geo = q.Geometry(q.Coordinate(geometry["total_site"]))
                prop = q.Field(q.DataType.WilsonMatrix, geo=geo, multiplicity=1)
                fixture = FIXTURES / entry["files"][0]["path"]
                kind = entry["id"].rsplit("_", 1)[-1]
                load_fn = getattr(q, "load_grid_prop_" + kind)
                save_fn = getattr(q, "save_grid_prop_" + kind)
                load_fn(prop, str(fixture))
                np.testing.assert_array_equal(np.asarray(prop), expected_values(entry))
                out = self.tmp / ("grid_prop_" + kind + ".out")
                save_fn(prop, str(out))
                self.assertEqual(out.read_bytes(), fixture.read_bytes())

class OptionErrorAndCapabilityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-options-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_option_errors_and_skip_semantics(self):
        archive = MANIFEST["archives"][0]
        src = FIXTURES / archive["path"]
        entry = next(e for e in MANIFEST["fixtures"] if e["category"] == "field_local")
        f = make_field(entry, initialized=True)
        fill_object(f, entry)
        out = self.tmp / "err.field"
        with self.assertRaises((ValueError, TypeError)):
            f.save(out, skip_if_exists=True)
        sf = q.SelectedField(
            q.DataType.RealD, fsel=make_fsel(entry), multiplicity=entry["multiplicity"]
        )
        with self.assertRaises((ValueError, TypeError)):
            sf.save(out, skip_if_exists=True)
        writer = q.open_fields(
            str(self.tmp / "err_archive"), "w", q.Coordinate([1, 1, 1, 1])
        )
        try:
            with self.assertRaises((ValueError, TypeError)):
                f.save(writer, field_name="f", new_size_node=[1, 1, 1, 2])
            with self.assertRaises((ValueError, TypeError)):
                sf.save(writer, field_name="sf", new_size_node=[1, 1, 1, 2])
        finally:
            writer.close()
        sfr = q.open_fields(str(src), "r", q.Coordinate(archive["new_size_node"]))
        try:
            with self.assertRaises((ValueError, TypeError)):
                f.load(
                    sfr, field_name="field_real_d_direct", new_size_node=[1, 1, 1, 2]
                )
            with self.assertRaises((ValueError, TypeError)):
                sf.load(sfr, field_name="sf_reald_direct", new_size_node=[1, 1, 1, 2])
        finally:
            sfr.close()
        psel = make_psel(entry)
        sp = q.SelectedPoints(
            q.DataType.RealD, psel=psel, multiplicity=entry["multiplicity"]
        )
        with self.assertRaises((ValueError, TypeError)):
            sp.save(out, precision="float")
        with self.assertRaises((ValueError, TypeError)):
            sp.save(out, new_size_node=[1, 1, 1, 2])
        with self.assertRaises((ValueError, TypeError)):
            sp.save(out, skip_if_exists=True)
        writer = q.open_fields(
            str(self.tmp / "skip_archive"), "w", q.Coordinate([1, 1, 1, 1])
        )
        try:
            fill_object(f, entry)
            n = f.save(
                writer,
                field_name="f",
                precision=None,
                endian="auto",
                skip_if_exists=True,
            )
            self.assertGreater(n, 0)
            writer.flush()
            before = tree_hashes(self.tmp / "skip_archive")
            n2 = f.save(
                writer,
                field_name="f",
                precision=None,
                endian="auto",
                skip_if_exists=True,
            )
            self.assertEqual(n2, 0)
            writer.flush()
            self.assertEqual(tree_hashes(self.tmp / "skip_archive"), before)
        finally:
            writer.close()

    def test_coordinate_and_coordinate_d_generic_io(self):
        geo = q.Geometry(q.Coordinate(TOTAL_SITE))
        for dtype_name in ("Coordinate", "CoordinateD"):
            with self.subTest(dtype=dtype_name):
                f = q.Field(getattr(q.DataType, dtype_name), geo=geo, multiplicity=1)
                arr = np.asarray(f)
                vals = np.arange(arr.size, dtype=np.int64).astype(arr.dtype)
                arr[...] = vals.reshape(arr.shape)
                out = self.tmp / (dtype_name + ".field")
                f.save(out, precision=None, endian="native")
                raw = out.read_bytes()
                self.assertEqual(raw[:19], b"BEGIN_FIELD_HEADER\n")
                self.assertNotIn(b"dtype", raw[:1024].lower())
                f2 = q.Field(getattr(q.DataType, dtype_name))
                f2.load(out, precision=None, endian="native")
                self.assertEqual(f2.dtype, f.dtype)
                np.testing.assert_array_equal(np.asarray(f2), arr)
                fsel = q.FieldSelection(make_psel({}))
                sf = q.SelectedField(
                    getattr(q.DataType, dtype_name), fsel=fsel, multiplicity=1
                )
                sarr = np.asarray(sf)
                sarr[...] = (
                    np.arange(sarr.size, dtype=np.int64)
                    .astype(sarr.dtype)
                    .reshape(sarr.shape)
                )
                sout = self.tmp / (dtype_name + ".sfield")
                sf.save(sout, precision=None, endian="native")
                self.assertNotIn(b"dtype", sout.read_bytes()[:1024].lower())
                sf2 = q.SelectedField(
                    getattr(q.DataType, dtype_name), fsel=fsel, multiplicity=1
                )
                sf2.load(sout, precision=None, endian="native")
                np.testing.assert_array_equal(np.asarray(sf2), np.asarray(sf))

    def test_selected_points_capability_matrix(self):
        psel = make_psel({})
        all_dtypes = list(q.data_type._DATA_TYPE_CANONICAL_NAMES)
        latdata_dtype = {
            "ColorMatrix": "ComplexD",
            "WilsonMatrix": "ComplexD",
            "NonRelWilsonMatrix": "ComplexD",
            "IsospinMatrix": "ComplexD",
            "SpinMatrix": "ComplexD",
            "WilsonVector": "ComplexD",
            "ComplexD": "ComplexD",
            "ComplexF": "ComplexF",
            "RealD": "RealD",
            "RealF": "RealF",
            "Long": "Long",
            "Int": "Int",
            "Char": "Char",
            "Coordinate": "Int",
            "CoordinateD": "RealD",
            "AdjointColorMatrix": "RealD",
            "ColorMatrixF": "ComplexF",
            "WilsonMatrixF": "ComplexF",
            "NonRelWilsonMatrixF": "ComplexF",
            "IsospinMatrixF": "ComplexF",
            "SpinMatrixF": "ComplexF",
            "WilsonVectorF": "ComplexF",
            "AdjointColorMatrixF": "RealF",
        }
        components = {
            "ColorMatrix": 9,
            "WilsonMatrix": 144,
            "NonRelWilsonMatrix": 36,
            "IsospinMatrix": 4,
            "SpinMatrix": 16,
            "WilsonVector": 12,
            "AdjointColorMatrix": 64,
            "ColorMatrixF": 9,
            "WilsonMatrixF": 144,
            "NonRelWilsonMatrixF": 36,
            "IsospinMatrixF": 4,
            "SpinMatrixF": 16,
            "WilsonVectorF": 12,
            "AdjointColorMatrixF": 64,
            "Coordinate": 4,
            "CoordinateD": 4,
        }
        n_points = len(make_psel({}))
        for dtype_name in all_dtypes:
            with self.subTest(dtype=dtype_name):
                sp = q.SelectedPoints(
                    getattr(q.DataType, dtype_name), psel=psel, multiplicity=2
                )
                arr = np.asarray(sp)
                arr[...] = (
                    np.arange(arr.size, dtype=np.int64)
                    .astype(arr.dtype)
                    .reshape(arr.shape)
                )
                out = self.tmp / (dtype_name + ".sp")
                sp.save(out)
                sp2 = q.SelectedPoints(
                    getattr(q.DataType, dtype_name), psel=psel, multiplicity=2
                )
                sp2.load(out)
                np.testing.assert_array_equal(np.asarray(sp2), np.asarray(sp))
                content = sp.to_bytes()
                sp3 = q.SelectedPoints(
                    getattr(q.DataType, dtype_name), psel=psel, multiplicity=2
                )
                sp3.from_bytes(content)
                np.testing.assert_array_equal(np.asarray(sp3), np.asarray(sp))
                ld = sp.to_lat_data()
                if dtype_name == "Char":
                    # Frozen authoritative qlat-utils Char .latc format/header.
                    self.assertEqual(q.lat_data.LAT_DATA_EXTENSIONS["Char"], ".latc")
                    latc = self.tmp / "char_probe.latc"
                    ld.save(str(latc))
                    self.assertTrue(
                        latc.read_bytes().startswith(
                            b"#!/usr/bin/env lat-io-char-glimpse\n"
                        )
                    )
                self.assertEqual(
                    ld.dtype, getattr(q.DataType, latdata_dtype[dtype_name])
                )
                self.assertEqual(ld.dim_names(), ["idx", "m", "v"])
                self.assertEqual(
                    ld.dim_sizes(),
                    [n_points, 2, components.get(dtype_name, 1)],
                )
                sp4 = q.SelectedPoints(
                    getattr(q.DataType, dtype_name), psel=None, multiplicity=0
                )
                sp4.from_lat_data(ld)
                np.testing.assert_array_equal(np.asarray(sp4), np.asarray(sp))

    def test_appended_data_type_metadata(self):
        expected = {
            "AdjointColorMatrix": ("float64", 8, "d", (8, 8), 512, 8),
            "AdjointColorMatrixF": ("float32", 4, "f", (8, 8), 256, 4),
            "ColorMatrixF": ("complex64", 8, "Zf", (3, 3), 72, 4),
            "WilsonMatrixF": ("complex64", 8, "Zf", (12, 12), 1152, 4),
            "NonRelWilsonMatrixF": ("complex64", 8, "Zf", (6, 6), 288, 4),
            "IsospinMatrixF": ("complex64", 8, "Zf", (2, 2), 32, 4),
            "SpinMatrixF": ("complex64", 8, "Zf", (4, 4), 128, 4),
            "WilsonVectorF": ("complex64", 8, "Zf", (12,), 96, 4),
        }
        for name, (leaf, itemsize, fmt, shape, byte_size, word) in expected.items():
            with self.subTest(dtype=name):
                dt = getattr(q.DataType, name)
                self.assertIs(q.DataType.from_str(name), dt)
                self.assertEqual(dt.to_numpy(), np.dtype(leaf))
                self.assertEqual(dt.to_itemsize(), itemsize)
                self.assertEqual(dt.to_format(), fmt)
                self.assertEqual(dt.element_shape, shape)
                self.assertEqual(dt.byte_size, byte_size)
                self.assertEqual(dt.storage_word_size, word)
                self.assertFalse(dt.is_lat_data_scalar)
                self.assertIs(q.get_dtype(name), dt)
        for name in ("AdjointColorMatrix", "AdjointColorMatrixF"):
            self.assertFalse(getattr(q.DataType, name).is_complex)
        for name in (
            "ColorMatrixF",
            "WilsonMatrixF",
            "NonRelWilsonMatrixF",
            "IsospinMatrixF",
            "SpinMatrixF",
            "WilsonVectorF",
        ):
            self.assertTrue(getattr(q.DataType, name).is_complex)
        # Existing DataType members and their leaf mappings are unchanged.
        self.assertEqual(q.DataType.ComplexD.to_numpy(), np.dtype("complex128"))
        self.assertEqual(q.DataType.ComplexF.to_numpy(), np.dtype("complex64"))
        self.assertEqual(q.DataType.ColorMatrix.to_numpy(), np.dtype("complex128"))
        self.assertIs(q.DataType.from_numpy(np.dtype("complex64")), q.DataType.ComplexF)

    def test_new_data_types_field_and_selected_io(self):
        geo = q.Geometry(q.Coordinate((2, 2, 2, 2)))
        psel = make_psel({})
        fsel = q.FieldSelection(psel)
        new_names = (
            "AdjointColorMatrix",
            "ColorMatrixF",
            "WilsonMatrixF",
            "NonRelWilsonMatrixF",
            "IsospinMatrixF",
            "SpinMatrixF",
            "WilsonVectorF",
            "AdjointColorMatrixF",
        )
        for name in new_names:
            with self.subTest(dtype=name):
                dt = getattr(q.DataType, name)
                f = q.Field(dt, geo=geo, multiplicity=1)
                arr = np.asarray(f)
                arr[...] = (np.arange(arr.size) % 7).reshape(arr.shape)
                path = self.tmp / f"new_{name}.field"
                f.save(path, precision=None, endian="native")
                f2 = q.Field(dt)
                f2.load(path, precision=None, endian="native")
                np.testing.assert_array_equal(np.asarray(f2), arr)
                sf = q.SelectedField(dt, fsel=fsel, multiplicity=1)
                np.asarray(sf)[...] = arr[: psel.n_points]
                spath = self.tmp / f"new_{name}.sfield"
                sf.save(spath, precision=None, endian="native")
                sf2 = q.SelectedField(dt, fsel=fsel, multiplicity=1)
                sf2.load(spath, precision=None, endian="native")
                np.testing.assert_array_equal(np.asarray(sf2), np.asarray(sf))
                sp = q.SelectedPoints(dt, psel=psel, multiplicity=1)
                np.asarray(sp)[...] = arr[: psel.n_points]
                sp_path = self.tmp / f"new_{name}.sp"
                sp.save(sp_path)
                sp2 = q.SelectedPoints(dt, psel=psel, multiplicity=1)
                sp2.load(sp_path)
                np.testing.assert_array_equal(np.asarray(sp2), np.asarray(sp))
                ld = sp.to_lat_data()
                sp3 = q.SelectedPoints(dt, psel=None, multiplicity=0)
                sp3.from_lat_data(ld)
                np.testing.assert_array_equal(np.asarray(sp3), np.asarray(sp))
                f.set_rand(q.RngState("new-dtype-" + name), upper=1.0, lower=0.0)
                self.assertEqual(
                    np.asarray(f.qnorm_field()).shape, (geo.local_volume, 1)
                )
                self.assertGreater(f.qnorm(), 0.0)
                sig = f.get_data_sig(q.RngState("new-dtype-sig-" + name))
                if dt.is_complex:
                    self.assertIsInstance(sig, complex)
                else:
                    self.assertIsInstance(sig, float)

    def test_selection_random_and_hash_helpers(self):
        geo = q.Geometry(q.Coordinate((4, 4, 4, 4)))
        psel = q.PointsSelection()
        self.assertIsNone(psel.set_rand(geo.total_site, 3, q.RngState("psel-rand")))
        self.assertEqual(psel.size(), 3)
        self.assertEqual(psel.points_dist_type, "g")
        self.assertIsInstance(psel.hash_sha256(), str)
        self.assertEqual(len(psel.hash_sha256()), 64)
        self.assertEqual(psel.hash_sha256(), psel.copy().hash_sha256())
        fsel = q.FieldSelection()
        self.assertIsNone(fsel.set_rand(geo.total_site, 2, q.RngState("fsel-rand")))
        self.assertEqual(fsel.total_site.to_tuple(), (4, 4, 4, 4))
        self.assertEqual(fsel.n_elems, 4 * 2)
        for t in range(4):
            self.assertEqual(
                int(
                    np.sum(
                        np.asarray(
                            [
                                fsel.coordinate_from_idx(i)[3]
                                for i in range(fsel.n_elems)
                            ]
                        )
                        == t
                    )
                ),
                2,
            )
        psel2 = make_psel({})
        fsel2 = q.FieldSelection()
        self.assertIsNone(
            fsel2.set_rand_psel(geo.total_site, 1, q.RngState("fsel-rand-psel"), psel2)
        )
        self.assertTrue(fsel2.is_containing_psel(psel2))

    def test_field_api_helpers(self):
        geo = q.Geometry(q.Coordinate((2, 2, 2, 2)))
        f = q.Field(q.DataType.RealD, geo=geo, multiplicity=2)
        np.asarray(f)[...] = np.arange(32, dtype=np.float64).reshape(16, 2)
        self.assertEqual(f.n_sites, 16)
        self.assertEqual(f.sizeof_m, 8)
        self.assertTrue(np.all(np.asarray(f.zeros_like()) == 0.0))
        c = f.astype(q.DataType.ComplexD)
        self.assertEqual(c.dtype, q.DataType.ComplexD)
        np.testing.assert_array_equal(np.asarray(c), np.asarray(f) + 0j)
        r = c.reinterpret(q.DataType.RealD)
        self.assertEqual(r.dtype, q.DataType.RealD)
        self.assertEqual(r.multiplicity, 4)
        g = q.Field(q.DataType.RealD)
        g.assign(f)
        self.assertEqual(g.total_site.to_tuple(), (2, 2, 2, 2))
        self.assertEqual(g.multiplicity, 2)
        np.testing.assert_array_equal(np.asarray(g), np.asarray(f))
        sq = f.sqrt()
        self.assertEqual(sq.dtype, q.DataType.RealD)
        np.testing.assert_array_equal(np.asarray(sq), np.sqrt(np.asarray(f)))
        with self.assertRaises(ValueError):
            c.sqrt()

if __name__ == "__main__":
    unittest.main()
