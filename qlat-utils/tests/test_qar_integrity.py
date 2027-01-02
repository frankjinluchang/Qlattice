"""Multi-volume and format-integrity tests for the qlat-utils QAR I/O.\n
These tests use only the public ``qlat_utils`` API and the standard library.
Every test executes and asserts; every archive is created inside
``tempfile.TemporaryDirectory()`` and no source-tree file is modified.
QAR has no embedded checksum, so the CRC-32 checks below use the documented
``QFile.compute_crc32`` and ``compute_crc32(path)`` helpers.
"""

import tempfile
import unittest
import zlib
from contextlib import contextmanager
from pathlib import Path

import qlat_utils as qu

FORMAT_LINE = b"#!/usr/bin/env qar-glimpse\n\n"
INDEX_FORMAT_LINE = b"#!/usr/bin/env qar-idx-glimpse\n\n"

def _segment_bytes(fn, info, data):
    fn_bytes = fn.encode("utf-8")
    info_bytes = info.encode("utf-8")
    header = f"QAR-FILE {len(fn_bytes)} {len(info_bytes)} {len(data)}\n".encode()
    return header + fn_bytes + b"\n" + info_bytes + b"\n" + data + b"\n\n"

def _six_records():
    return [(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(6)]

def _companion(path, suffix):
    path = Path(path)
    return path.with_name(path.name + suffix)

def _archive_suffixes(path):
    base = Path(path)
    return sorted(
        p.name[len(base.name) :]
        for p in base.parent.iterdir()
        if p.name == base.name or p.name.startswith(base.name + ".")
    )

@contextmanager
def _volume_limit(max_size):
    old = qu.get_qar_multi_vol_max_size()
    qu.set_qar_multi_vol_max_size(old if max_size is None else max_size)
    try:
        yield
    finally:
        qu.set_qar_multi_vol_max_size(old)

def _write_archive(path, records, max_size=None, mode="w"):
    with _volume_limit(max_size):
        qar = qu.open_qar(str(path), mode)
        try:
            for fn, info, data in records:
                qar.write(fn, info, [data])
        finally:
            qar.close()

class QarIntegrityTestCase(unittest.TestCase):
    def setUp(self):
        saved_limit = qu.get_qar_multi_vol_max_size()
        self.addCleanup(qu.clear_all_caches)
        self.addCleanup(qu.set_qar_multi_vol_max_size, saved_limit)

class TestQarMultiVolume(QarIntegrityTestCase):
    def test_six_volume_write_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "six.qar"
            records = _six_records()
            _write_archive(path, records, max_size=180)
            self.assertEqual(
                _archive_suffixes(path),
                ["", ".idx", ".v1", ".v2", ".v3", ".v4", ".v5"],
            )
            for volume, record in enumerate(records):
                suffix = "" if volume == 0 else f".v{volume}"
                expected = FORMAT_LINE + _segment_bytes(*record)
                self.assertEqual(len(expected), 135)
                self.assertEqual(_companion(path, suffix).read_bytes(), expected)
            self.assertEqual(
                _companion(path, ".idx").read_bytes(),
                INDEX_FORMAT_LINE
                + b"".join(
                    f"QAR-FILE-IDX {i} 0 2\nf{i}\n28 44 47 53 135 2 5 80\n\n".encode()
                    for i in range(6)
                ),
            )
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertFalse(reader.null())
                self.assertEqual(reader.list(), [fn for fn, _info, _data in records])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 6)
                self.assertEqual(reader.index_size_saved(), 6)
                self.assertEqual(
                    reader.show_index(),
                    _companion(path, ".idx").read_bytes(),
                )
                for fn, info, data in records:
                    self.assertTrue(reader.has(fn))
                    self.assertTrue(reader.has_regular_file(fn))
                    self.assertEqual(reader.read_data_bytes(fn), data)
                    self.assertEqual(reader.read_data(fn), data.decode("ascii"))
                    self.assertEqual(reader.read_info(fn), info.encode("utf-8"))
            finally:
                reader.close()

    def test_rewrite_removes_contiguous_stale_volumes_and_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rewrite.qar"
            _write_archive(path, _six_records(), max_size=180)
            self.assertEqual(
                _archive_suffixes(path),
                ["", ".idx", ".v1", ".v2", ".v3", ".v4", ".v5"],
            )
            _write_archive(path, [("new", "", b"newdata")], max_size=10**12)
            self.assertEqual(_archive_suffixes(path), ["", ".idx"])
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), ["new"])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 1)
                self.assertEqual(reader.index_size_saved(), 1)
                self.assertEqual(reader.read_data_bytes("new"), b"newdata")
                self.assertEqual(reader.read_data("new"), "newdata")
                self.assertEqual(reader.read_info("new"), b"")
                self.assertNotIn(b"f0", reader.show_index())
            finally:
                reader.close()

    def test_rewrite_removes_stale_volumes_across_gaps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "gap_rewrite.qar"
            _write_archive(path, _six_records(), max_size=180)
            _companion(path, ".v1").unlink()
            _companion(path, ".v4").unlink()
            for suffix in (".v0", ".v01", ".v1.bak"):
                _companion(path, suffix).write_bytes(b"unrelated")
            _write_archive(path, [("new", "", b"newdata")], max_size=10**12)
            self.assertEqual(
                _archive_suffixes(path),
                sorted(["", ".idx", ".v0", ".v01", ".v1.bak"]),
            )
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), ["new"])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 1)
                self.assertEqual(reader.index_size_saved(), 1)
                self.assertEqual(reader.read_data_bytes("new"), b"newdata")
            finally:
                reader.close()

    def test_append_continues_rotation_and_regenerates_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "append.qar"
            first = [(f"a{i}", "", bytes([65 + i]) * 80) for i in range(2)]
            more = [(f"a{i}", "", bytes([65 + i]) * 80) for i in range(2, 4)]
            _write_archive(path, first, max_size=180)
            self.assertEqual(_archive_suffixes(path), ["", ".idx", ".v1"])
            _write_archive(path, more, max_size=180, mode="a")
            self.assertEqual(_archive_suffixes(path), ["", ".idx", ".v1", ".v2", ".v3"])
            records = first + more
            for volume, record in enumerate(records):
                suffix = "" if volume == 0 else f".v{volume}"
                expected = FORMAT_LINE + _segment_bytes(*record)
                self.assertEqual(len(expected), 130)
                self.assertEqual(_companion(path, suffix).read_bytes(), expected)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 4)
                self.assertEqual(reader.index_size_saved(), 4)
                for fn, _info, data in records:
                    self.assertEqual(reader.read_data_bytes(fn), data)
            finally:
                reader.close()

    def test_append_removes_stale_volumes_beyond_gap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "append_gap.qar"
            _write_archive(path, _six_records(), max_size=180)
            self.assertEqual(
                _archive_suffixes(path),
                ["", ".idx", ".v1", ".v2", ".v3", ".v4", ".v5"],
            )
            _companion(path, ".v2").unlink()
            new_data = b"n" * 80
            _write_archive(path, [("new", "", new_data)], max_size=180, mode="a")
            self.assertEqual(
                _archive_suffixes(path),
                ["", ".idx", ".v1", ".v2"],
            )
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), ["f0", "f1", "new"])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 3)
                self.assertEqual(reader.index_size_saved(), 3)
                self.assertEqual(reader.read_data_bytes("f0"), _six_records()[0][2])
                self.assertEqual(reader.read_data_bytes("f1"), _six_records()[1][2])
                self.assertEqual(reader.read_data_bytes("new"), new_data)
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("f3")
            finally:
                reader.close()

    def test_saved_index_present_absent_and_manual_read_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "index.qar"
            records = _six_records()
            _write_archive(path, records, max_size=180)
            saved = _companion(path, ".idx").read_bytes()
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 6)
                self.assertEqual(reader.index_size(), 6)
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
            finally:
                reader.close()
            _companion(path, ".idx").unlink()
            qu.clear_all_caches()
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 0)
                self.assertEqual(reader.index_size(), 6)
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
                self.assertEqual(reader.read_data_bytes("f5"), records[5][2])
                self.assertEqual(reader.read_index(saved), 0)
                self.assertEqual(reader.read_data_bytes("f0"), records[0][2])
            finally:
                reader.close()

    def test_save_index_and_qar_build_index_regenerate_saved_bytes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rebuild.qar"
            records = _six_records()
            _write_archive(path, records, max_size=180)
            idx = _companion(path, ".idx")
            saved = idx.read_bytes()
            idx.unlink()
            qu.clear_all_caches()
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 0)
                self.assertEqual(reader.read_data_bytes("f0"), records[0][2])
                reader.save_index()
                self.assertEqual(reader.index_size_saved(), 6)
            finally:
                reader.close()
            self.assertEqual(idx.read_bytes(), saved)
            idx.unlink()
            qu.clear_all_caches()
            qu.qar_build_index(str(path))
            self.assertEqual(idx.read_bytes(), saved)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 6)
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.read_data_bytes("f5"), records[5][2])
            finally:
                reader.close()

class TestQarRotationBoundaries(QarIntegrityTestCase):
    def test_rotation_uses_written_offset_and_incoming_payload_only(self):
        seg1 = ("first", "info", b"a" * 80)
        seg2 = ("second", "", b"b" * 80)
        first = FORMAT_LINE + _segment_bytes(*seg1)
        second = FORMAT_LINE + _segment_bytes(*seg2)
        cases = [
            (107, {"": first, ".v1": second}),
            (108, {"": first, ".v1": second}),
            (137, {"": first, ".v1": second}),
            (216, {"": first, ".v1": second}),
            (217, {"": first + _segment_bytes(*seg2)}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for limit, expected in cases:
                with self.subTest(limit=limit):
                    path = Path(tmpdir) / f"boundary_{limit}.qar"
                    _write_archive(path, [seg1, seg2], max_size=limit)
                    self.assertEqual(
                        _archive_suffixes(path), sorted([*expected, ".idx"])
                    )
                    for suffix, content in expected.items():
                        self.assertEqual(_companion(path, suffix).read_bytes(), content)

    def test_large_later_segment_is_not_split_across_volumes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "no_split.qar"
            records = [("first", "info", b"a" * 80), ("second", "", b"b" * 300)]
            _write_archive(path, records, max_size=180)
            self.assertEqual(_archive_suffixes(path), ["", ".idx", ".v1"])
            self.assertEqual(
                _companion(path, "").read_bytes(),
                FORMAT_LINE + _segment_bytes(*records[0]),
            )
            self.assertEqual(
                _companion(path, ".v1").read_bytes(),
                FORMAT_LINE + _segment_bytes(*records[1]),
            )
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), ["first", "second"])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.read_data_bytes("first"), records[0][2])
                self.assertEqual(reader.read_data_bytes("second"), records[1][2])
                self.assertEqual(reader.read_info("second"), b"")
            finally:
                reader.close()

    def test_oversized_first_segment_stays_on_base_and_round_trips(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "oversized.qar"
            record = ("big", "", b"x" * 500)
            _write_archive(path, [record], max_size=170)
            expected_index = (
                INDEX_FORMAT_LINE
                + b"QAR-FILE-IDX 0 0 3\nbig\n28 45 49 50 552 3 0 500\n\n"
            )
            self.assertEqual(_archive_suffixes(path), ["", ".idx"])
            self.assertEqual(
                _companion(path, "").read_bytes(),
                FORMAT_LINE + _segment_bytes(*record),
            )
            self.assertEqual(_companion(path, ".idx").read_bytes(), expected_index)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), ["big"])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 1)
                self.assertEqual(reader.index_size_saved(), 1)
                self.assertEqual(reader.show_index(), expected_index)
                self.assertEqual(reader.read_data_bytes("big"), record[2])
                self.assertEqual(reader.read_data("big"), "x" * 500)
                self.assertEqual(reader.read_info("big"), b"")
            finally:
                reader.close()

    def test_oversized_first_save_and_build_index_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "oversized_rebuild.qar"
            record = ("big", "", b"x" * 500)
            _write_archive(path, [record], max_size=170)
            idx = _companion(path, ".idx")
            expected_index = (
                INDEX_FORMAT_LINE
                + b"QAR-FILE-IDX 0 0 3\nbig\n28 45 49 50 552 3 0 500\n\n"
            )
            idx.unlink()
            qu.clear_all_caches()
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 0)
                reader.save_index()
                self.assertEqual(reader.index_size_saved(), 1)
            finally:
                reader.close()
            self.assertEqual(idx.read_bytes(), expected_index)
            idx.unlink()
            qu.clear_all_caches()
            qu.qar_build_index(str(path))
            self.assertEqual(idx.read_bytes(), expected_index)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 1)
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.read_data_bytes("big"), record[2])
            finally:
                reader.close()

    def test_legacy_header_only_base_with_volume_one_index_is_readable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "legacy.qar"
            big = ("big", "", b"x" * 500)
            small = ("small", "", b"y")
            legacy_index = (
                INDEX_FORMAT_LINE
                + b"QAR-FILE-IDX 1 0 3\nbig\n28 45 49 50 552 3 0 500\n\n"
                + b"QAR-FILE-IDX 2 0 5\nsmall\n28 43 49 50 53 5 0 1\n\n"
            )
            _companion(path, "").write_bytes(FORMAT_LINE)
            _companion(path, ".v1").write_bytes(FORMAT_LINE + _segment_bytes(*big))
            _companion(path, ".v2").write_bytes(FORMAT_LINE + _segment_bytes(*small))
            _companion(path, ".idx").write_bytes(legacy_index)
            self.assertEqual(_archive_suffixes(path), ["", ".idx", ".v1", ".v2"])
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), ["big", "small"])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 2)
                self.assertEqual(reader.index_size_saved(), 2)
                self.assertEqual(reader.show_index(), legacy_index)
                self.assertEqual(reader.read_data_bytes("big"), big[2])
                self.assertEqual(reader.read_data_bytes("small"), small[2])
            finally:
                reader.close()
            _companion(path, ".idx").unlink()
            qu.clear_all_caches()
            qu.qar_build_index(str(path))
            self.assertEqual(_companion(path, ".idx").read_bytes(), legacy_index)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.read_data_bytes("big"), big[2])
                self.assertEqual(reader.read_data_bytes("small"), small[2])
            finally:
                reader.close()
            _companion(path, ".idx").unlink()
            qu.clear_all_caches()
            reader = qu.open_qar(str(path), "r")
            try:
                reader.save_index()
            finally:
                reader.close()
            self.assertEqual(_companion(path, ".idx").read_bytes(), legacy_index)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.index_size_saved(), 2)
                self.assertTrue(reader.verify_index())
            finally:
                reader.close()

class TestQarIndexIntegrity(QarIntegrityTestCase):
    def test_malformed_or_truncated_index_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "index_damage.qar"
            records = [("alpha", "info-a", b"A" * 24), ("beta", "", b"B" * 24)]
            _write_archive(path, records, max_size=10**12)
            idx = _companion(path, ".idx")
            good = idx.read_bytes()
            bad_indexes = {
                "empty": b"",
                "half": good[: len(good) // 2],
                "missing final byte": good[:-1],
                "bad format line": good.replace(b"qar-idx-glimpse", b"qar-glimpse", 1),
                "trailing bytes": good + b"garbage",
            }
            for label, bad in bad_indexes.items():
                with self.subTest(kind=label):
                    idx.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        qu.open_qar(str(path), "r")
                    idx.unlink()
                    qu.clear_all_caches()
                    reader = qu.open_qar(str(path), "r")
                    try:
                        self.assertEqual(reader.list(), ["alpha", "beta"])
                        self.assertTrue(reader.verify_index())
                        self.assertEqual(reader.read_data_bytes("alpha"), records[0][2])
                        self.assertEqual(reader.read_data_bytes("beta"), records[1][2])
                    finally:
                        reader.close()

    def test_index_volume_gaps_and_negative_volumes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "index_volume_gap.qar"
            records = [(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(3)]
            _write_archive(path, records, max_size=180)
            idx = _companion(path, ".idx")
            good_entry = b"28 44 47 53 135 2 5 80\n\n"
            bad_indexes = {
                "volume gap": (
                    INDEX_FORMAT_LINE
                    + b"QAR-FILE-IDX 0 0 2\nf0\n"
                    + good_entry
                    + b"QAR-FILE-IDX 2 0 2\nf2\n"
                    + good_entry
                ),
                "negative volume": (
                    INDEX_FORMAT_LINE + b"QAR-FILE-IDX -1 0 2\nf0\n" + good_entry
                ),
            }
            for label, bad in bad_indexes.items():
                with self.subTest(kind=label):
                    idx.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        qu.open_qar(str(path), "r")
                    idx.unlink()
                    qu.clear_all_caches()
                    reader = qu.open_qar(str(path), "r")
                    try:
                        self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
                        self.assertTrue(reader.verify_index())
                    finally:
                        reader.close()

    def test_stale_subset_index_is_augmented_by_scan(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_path = Path(tmpdir) / "old_subset.qar"
            new_path = Path(tmpdir) / "new_subset.qar"
            records = [(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(4)]
            _write_archive(old_path, records[:2], max_size=180)
            old_index = _companion(old_path, ".idx").read_bytes()
            _write_archive(new_path, records, max_size=180)
            _companion(new_path, ".idx").write_bytes(old_index)
            reader = qu.open_qar(str(new_path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 4)
                self.assertEqual(reader.index_size_saved(), 2)
                for fn, _info, data in records:
                    self.assertEqual(reader.read_data_bytes(fn), data)
            finally:
                reader.close()
            _companion(new_path, ".idx").unlink()
            qu.clear_all_caches()
            reader = qu.open_qar(str(new_path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size_saved(), 0)
            finally:
                reader.close()

    def test_wrong_index_is_not_trusted_and_scan_fallback_succeeds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_path = Path(tmpdir) / "old_names.qar"
            new_path = Path(tmpdir) / "new_names.qar"
            old_records = [
                (f"old{i}", f"info{i}", bytes([97 + i]) * 80) for i in range(3)
            ]
            new_records = [
                (f"new{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(3)
            ]
            _write_archive(old_path, old_records, max_size=180)
            old_index = _companion(old_path, ".idx").read_bytes()
            _write_archive(new_path, new_records, max_size=180)
            _companion(new_path, ".idx").write_bytes(old_index)
            reader = qu.open_qar(str(new_path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in new_records])
                self.assertTrue(reader.verify_index())
                for fn, _info, data in new_records:
                    self.assertEqual(reader.read_data_bytes(fn), data)
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("old0")
            finally:
                reader.close()
            qu.clear_all_caches()
            qu.qar_build_index(str(new_path))
            repaired = _companion(new_path, ".idx").read_bytes()
            self.assertTrue(repaired.startswith(INDEX_FORMAT_LINE))
            self.assertNotIn(b"old0", repaired)
            self.assertIn(b"new0", repaired)
            reader = qu.open_qar(str(new_path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in new_records])
                self.assertTrue(reader.verify_index())
            finally:
                reader.close()

    def test_stale_index_with_different_payload_sizes_falls_back_to_scan(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_path = Path(tmpdir) / "old_sizes.qar"
            new_path = Path(tmpdir) / "new_sizes.qar"
            names = [f"f{i}" for i in range(3)]
            old_records = [(fn, f"info{i}", b"a" * 40) for i, fn in enumerate(names)]
            new_records = [(fn, f"info{i}", b"b" * 80) for i, fn in enumerate(names)]
            _write_archive(old_path, old_records, max_size=180)
            old_index = _companion(old_path, ".idx").read_bytes()
            _write_archive(new_path, new_records, max_size=180)
            _companion(new_path, ".idx").write_bytes(old_index)
            reader = qu.open_qar(str(new_path), "r")
            try:
                self.assertEqual(reader.list(), names)
                self.assertTrue(reader.verify_index())
                for fn, _info, data in new_records:
                    self.assertEqual(reader.read_data_bytes(fn), data)
            finally:
                reader.close()

    def test_append_with_stale_index_uses_scan_and_repairs_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_path = Path(tmpdir) / "old_append.qar"
            new_path = Path(tmpdir) / "new_append.qar"
            old_records = [
                (f"old{i}", f"info{i}", bytes([97 + i]) * 80) for i in range(3)
            ]
            new_records = [
                (f"new{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(4)
            ]
            _write_archive(old_path, old_records, max_size=180)
            old_index = _companion(old_path, ".idx").read_bytes()
            _write_archive(new_path, new_records[:3], max_size=180)
            _companion(new_path, ".idx").write_bytes(old_index)
            _write_archive(new_path, new_records[3:], max_size=180, mode="a")
            reader = qu.open_qar(str(new_path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in new_records])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), 4)
                self.assertEqual(reader.index_size_saved(), 4)
                for fn, _info, data in new_records:
                    self.assertEqual(reader.read_data_bytes(fn), data)
            finally:
                reader.close()
            repaired = _companion(new_path, ".idx").read_bytes()
            self.assertNotIn(b"old0", repaired)
            self.assertIn(b"new0", repaired)
            self.assertIn(b"new3", repaired)

class TestQarVolumeFailures(QarIntegrityTestCase):
    def test_missing_volumes_stop_discovery_at_first_gap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for missing in ("", ".v1", ".v5"):
                with self.subTest(missing=missing or "base"):
                    label = missing.lstrip(".") or "base"
                    path = Path(tmpdir) / f"missing_{label}.qar"
                    records = _six_records()
                    _write_archive(path, records, max_size=180)
                    _companion(path, missing).unlink()
                    reader = qu.open_qar(str(path), "r")
                    try:
                        if missing == "":
                            self.assertTrue(reader.null())
                            self.assertEqual(reader.list(), [])
                            with self.assertRaises(ValueError):
                                reader.read_data_bytes("f0")
                        elif missing == ".v1":
                            self.assertFalse(reader.null())
                            self.assertEqual(reader.list(), ["f0"])
                            self.assertEqual(
                                reader.read_data_bytes("f0"), records[0][2]
                            )
                            with self.assertRaises(ValueError):
                                reader.read_data_bytes("f1")
                            with self.assertRaises(ValueError):
                                reader.read_data_bytes("f5")
                        else:
                            self.assertFalse(reader.null())
                            self.assertEqual(reader.list(), [f"f{i}" for i in range(5)])
                            self.assertEqual(
                                reader.read_data_bytes("f4"), records[4][2]
                            )
                            with self.assertRaises(ValueError):
                                reader.read_data_bytes("f5")
                    finally:
                        reader.close()
                    qu.clear_all_caches()

    def test_truncated_volume_is_ignored_and_later_volumes_are_read(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "truncated_v1.qar"
            records = [(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(3)]
            _write_archive(path, records, max_size=180)
            v1 = _companion(path, ".v1")
            v1.write_bytes(v1.read_bytes()[:50])
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertFalse(reader.null())
                self.assertEqual(reader.list(), ["f0", "f2"])
                self.assertFalse(reader.verify_index())
                self.assertEqual(reader.read_data_bytes("f0"), records[0][2])
                self.assertEqual(reader.read_data_bytes("f2"), records[2][2])
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("f1")
            finally:
                reader.close()

    def test_wrong_volume_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(3)]
            for target in ("", ".v1", ".v2"):
                with self.subTest(target=target or "base"):
                    label = target.lstrip(".") or "base"
                    path = Path(tmpdir) / f"wrong_{label}.qar"
                    _write_archive(path, records, max_size=180)
                    broken = _companion(path, target)
                    data = broken.read_bytes()
                    broken.write_bytes(b"XX" + data[2:])
                    with self.assertRaises(ValueError):
                        qu.open_qar(str(path), "r")
                    qu.clear_all_caches()

    def test_truncated_file_format_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "short_format.qar"
            _write_archive(path, [("f0", "info0", b"A" * 80)], max_size=10**12)
            _companion(path, ".idx").unlink()
            qu.clear_all_caches()
            path.write_bytes(path.read_bytes()[:27])
            with self.assertRaises(ValueError):
                qu.open_qar(str(path), "r")

    def test_truncated_segment_header_does_not_register_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "short_segment.qar"
            _write_archive(path, [("f0", "info0", b"A" * 80)], max_size=10**12)
            _companion(path, ".idx").unlink()
            qu.clear_all_caches()
            path.write_bytes(path.read_bytes()[: len(FORMAT_LINE) + 10])
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertFalse(reader.null())
                self.assertEqual(reader.list(), [])
                self.assertFalse(reader.verify_index())
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("f0")
            finally:
                reader.close()

    def test_truncated_payload_is_not_registered(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "short_payload.qar"
            record = ("f0", "info0", b"A" * 80)
            _write_archive(path, [record], max_size=10**12)
            data = path.read_bytes()
            path.write_bytes(data[:-1])
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertFalse(reader.null())
                self.assertEqual(reader.list(), [])
                self.assertFalse(reader.verify_index())
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("f0")
            finally:
                reader.close()
            _companion(path, ".idx").unlink()
            qu.clear_all_caches()
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertFalse(reader.null())
                self.assertEqual(reader.list(), [])
                self.assertFalse(reader.verify_index())
                self.assertEqual(reader.index_size_saved(), 0)
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("f0")
            finally:
                reader.close()

    def test_truncated_base_volume_ignores_only_its_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "short_base.qar"
            records = [(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(3)]
            _write_archive(path, records, max_size=180)
            path.write_bytes(path.read_bytes()[:-10])
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertFalse(reader.null())
                self.assertEqual(reader.list(), ["f1", "f2"])
                self.assertFalse(reader.verify_index())
                self.assertEqual(reader.read_data_bytes("f1"), records[1][2])
                self.assertEqual(reader.read_data_bytes("f2"), records[2][2])
                with self.assertRaises(ValueError):
                    reader.read_data_bytes("f0")
            finally:
                reader.close()

    def test_trailing_garbage_keeps_records_but_fails_verify(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "garbage.qar"
            records = [("f0", "info0", b"A" * 80), ("f1", "info1", b"B" * 80)]
            _write_archive(path, records, max_size=10**12)
            with open(path, "ab") as fp:
                fp.write(b"garbage")
            for use_index in (True, False):
                with self.subTest(use_index=use_index):
                    if not use_index:
                        _companion(path, ".idx").unlink()
                        qu.clear_all_caches()
                    reader = qu.open_qar(str(path), "r")
                    try:
                        self.assertEqual(reader.list(), ["f0", "f1"])
                        self.assertFalse(reader.verify_index())
                        for fn, _info, data in records:
                            self.assertEqual(reader.read_data_bytes(fn), data)
                    finally:
                        reader.close()

    def test_extract_remove_cleans_stale_volumes_across_gaps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "extract_gap.qar"
            out = Path(tmpdir) / "extracted"
            records = _six_records()
            _write_archive(path, records, max_size=180)
            _companion(path, ".v1").unlink()
            qu.clear_all_caches()
            self.assertEqual(
                qu.qar_extract(str(path), str(out), is_remove_qar_after=True),
                0,
            )
            self.assertEqual(_archive_suffixes(path), [])
            self.assertEqual((out / "f0").read_bytes(), records[0][2])

class TestQarPayloadIntegrity(QarIntegrityTestCase):
    def test_zero_length_payloads_and_binary_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.qar"
            records = [
                ("empty", "", b""),
                ("empty-info", "info", b""),
                ("binary", "line1\nline2", b"\x00\n\n\r\n\xff\x00" * 3),
                ("one", "info", b"z"),
            ]
            _write_archive(path, records, max_size=10**12)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertEqual(reader.list(), [fn for fn, _i, _d in records])
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.index_size(), len(records))
                self.assertEqual(reader.index_size_saved(), len(records))
                for fn, info, data in records:
                    self.assertEqual(reader.read_data_bytes(fn), data)
                    self.assertEqual(reader.read_info(fn), info.encode("utf-8"))
                self.assertEqual(reader.read_data("empty"), "")
                self.assertEqual(reader.read_data("one"), "z")
            finally:
                reader.close()

    def test_crc_detects_payload_corruption_but_archive_has_no_embedded_checksum(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "crc.qar"
            payload = bytes(range(256)) * 4
            records = [("f0", "info", payload), ("f1", "", b"second")]
            _write_archive(path, records, max_size=10**12)
            expected_crc = zlib.crc32(payload)
            with open(path, "rb") as fp:
                original_raw = fp.read()
            expected_file_crc = zlib.crc32(original_raw)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertTrue(reader.verify_index())
                qfile = reader.read("f0")
                try:
                    self.assertEqual(qfile.compute_crc32(), expected_crc)
                finally:
                    qfile.close()
                self.assertEqual(qu.compute_crc32(str(path)), expected_file_crc)
                self.assertEqual(reader.read_data_bytes("f0"), payload)
            finally:
                reader.close()
            corrupted = bytearray(payload)
            corrupted[10] ^= 0xFF
            offset = original_raw.find(payload)
            self.assertGreaterEqual(offset, 0)
            damaged_raw = bytearray(original_raw)
            damaged_raw[offset + 10] ^= 0xFF
            path.write_bytes(damaged_raw)
            reader = qu.open_qar(str(path), "r")
            try:
                self.assertTrue(reader.verify_index())
                self.assertEqual(reader.list(), ["f0", "f1"])
                qfile = reader.read("f0")
                try:
                    self.assertEqual(
                        qfile.compute_crc32(), zlib.crc32(bytes(corrupted))
                    )
                finally:
                    qfile.close()
                self.assertEqual(qu.compute_crc32(str(path)), zlib.crc32(damaged_raw))
                self.assertNotEqual(qu.compute_crc32(str(path)), expected_file_crc)
                self.assertEqual(reader.read_data_bytes("f0"), bytes(corrupted))
                self.assertEqual(reader.read_data_bytes("f1"), b"second")
            finally:
                reader.close()

if __name__ == "__main__":
    unittest.main()
