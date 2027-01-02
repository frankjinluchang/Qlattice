"""Format tests for :mod:`qlat_ref.qar`, the public QAR archive/index IO.\n
The fixtures under ``tests/fixtures/qar`` are frozen byte oracles with their
provenance in that directory's ``README.md``: ``qar_basic`` is a byte-for-byte
copy of the old-code qlat-utils fixture, and ``qar_multi`` is derived from it
by moving the frozen segments into two volumes.  No test imports ``qlat`` and
no test regenerates a fixture; empty and larger payloads are built in memory.
"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from qlat_ref import qar

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qar"
BASIC_QAR = (FIXTURES / "qar_basic.qar").read_bytes()
BASIC_IDX = (FIXTURES / "qar_basic.qar.idx").read_bytes()
BASIC_SEGMENTS = [
    qar.QarSegment(b"fn-a", b"info-a", b"first-record-payload"),
    qar.QarSegment(b"fn-b", b"info-b", b"second"),
    qar.QarSegment(b"fn-skip", b"info-skip", b"skip-payload"),
]
MULTI_QAR = (FIXTURES / "qar_multi.qar").read_bytes()
MULTI_V1 = (FIXTURES / "qar_multi.qar.v1").read_bytes()
MULTI_IDX = (FIXTURES / "qar_multi.qar.idx").read_bytes()
MULTI_SEGMENTS = [
    qar.QarSegment(b"fn-a", b"info-a", b"first-record-payload"),
    qar.QarSegment(b"fn-b", b"info-b", b"second"),
    qar.QarSegment(b"fn-skip", b"info-skip", b"skip-payload"),
]

def write_volume_set(directory, base_name, volumes, index=None):
    """Write a base file plus contiguous ``.vN`` companions in *directory*."""
    base = Path(directory) / base_name
    for volume_index, data in enumerate(volumes):
        path = base if volume_index == 0 else Path(f"{base}.v{volume_index}")
        path.write_bytes(data)
    if index is not None:
        Path(f"{base}.idx").write_bytes(index)
    return base

def read_segments(path, **kwargs):
    """Materialize all segments through the streaming reader (small tests only)."""
    reader = qar.read_qar(path, **kwargs)
    try:
        return [reader.read_segment(info) for info in reader.iter_segments()]
    finally:
        reader.close()

def rewrite_index_entry_numbers(index, changes):
    """Rewrite selected canonical index entry numbers for crafted tests."""
    lines = index.split(b"\n")
    entry_number = 0
    for position, line in enumerate(lines):
        if not line.startswith(b"QAR-FILE-IDX "):
            continue
        if entry_number in changes:
            parts = line.split(b" ")
            parts[2] = str(changes[entry_number]).encode("ascii")
            lines[position] = b" ".join(parts)
        entry_number += 1
    return b"\n".join(lines)

class TestQarSegmentBytes(unittest.TestCase):
    """``QarSegment``, ``parse_qar_bytes`` and ``build_qar``."""

    def test_parse_basic_fixture(self):
        self.assertEqual(qar.parse_qar_bytes(BASIC_QAR), BASIC_SEGMENTS)
        self.assertEqual(qar.parse_qar_bytes(bytearray(BASIC_QAR)), BASIC_SEGMENTS)
        self.assertEqual(qar.parse_qar_bytes(memoryview(BASIC_QAR)), BASIC_SEGMENTS)
        self.assertEqual(
            qar.parse_qar_bytes(np.frombuffer(BASIC_QAR, dtype=np.uint8)),
            BASIC_SEGMENTS,
        )

    def test_build_basic_fixture_is_byte_identical(self):
        self.assertEqual(qar.build_qar(BASIC_SEGMENTS), BASIC_QAR)
        self.assertEqual(qar.build_qar(iter(BASIC_SEGMENTS)), BASIC_QAR)

    def test_segment_fields_accept_str_and_bytes_like(self):
        segment = qar.QarSegment("fn", "info", "payload")
        self.assertEqual(segment, qar.QarSegment(b"fn", b"info", b"payload"))
        self.assertEqual(segment.name, b"fn")
        self.assertEqual(segment.info, b"info")
        self.assertEqual(segment.payload, b"payload")
        self.assertEqual(
            qar.build_qar([segment]),
            qar.QAR_FORMAT_LINE + b"QAR-FILE 2 4 7\nfn\ninfo\npayload\n\n",
        )
        self.assertEqual(
            qar.QarSegment(b"fn", b"info", bytearray(b"payload")),
            segment,
        )
        self.assertEqual(
            qar.QarSegment(b"fn", b"info", memoryview(b"payload")),
            segment,
        )

    def test_empty_archive_and_empty_segment(self):
        self.assertEqual(qar.build_qar([]), qar.QAR_FORMAT_LINE)
        self.assertEqual(qar.parse_qar_bytes(qar.QAR_FORMAT_LINE), [])
        empty = qar.QarSegment(b"", b"", b"")
        data = qar.build_qar([empty])
        self.assertEqual(data, qar.QAR_FORMAT_LINE + b"QAR-FILE 0 0 0\n\n\n\n\n")
        self.assertEqual(qar.parse_qar_bytes(data), [empty])

    def test_round_trip_empty_tricky_and_large_payloads(self):
        large = bytes(range(256)) * 4096  # 1 MiB deterministic payload
        segments = [
            qar.QarSegment(b"empty", b"", b""),
            qar.QarSegment(b"large", b"meta", large),
            qar.QarSegment(
                b"name\nwith\nnewlines",
                b"info\nwith\nnewlines",
                b"\n\nQAR-FILE 1 2 3\n\n",
            ),
        ]
        data = qar.build_qar(segments)
        self.assertEqual(qar.parse_qar_bytes(data), segments)
        self.assertEqual(qar.build_qar(qar.parse_qar_bytes(data)), data)
        self.assertEqual(len(segments[1].payload), 1024 * 1024)

    def test_header_allows_one_or_more_spaces(self):
        data = qar.QAR_FORMAT_LINE + b"QAR-FILE  2   3    4\nab\nxyz\nwxyz\n\n"
        self.assertEqual(
            qar.parse_qar_bytes(data),
            [qar.QarSegment(b"ab", b"xyz", b"wxyz")],
        )
        self.assertEqual(
            qar.build_qar(qar.parse_qar_bytes(data)),
            qar.QAR_FORMAT_LINE + b"QAR-FILE 2 3 4\nab\nxyz\nwxyz\n\n",
        )

    def test_parse_rejects_malformed_archives(self):
        cases = [
            ("empty", b""),
            ("wrong format line", BASIC_QAR.replace(b"qar-glimpse", b"qar-other", 1)),
            (
                "format line missing second newline",
                b"#!/usr/bin/env qar-glimpse\n",
            ),
            ("truncated header", qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6"),
            (
                "wrong header keyword",
                qar.QAR_FORMAT_LINE + b"QAR-FILX 4 6 20\n",
            ),
            (
                "too few header fields",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6\n",
            ),
            (
                "too many header fields",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6 20 0\n",
            ),
            (
                "negative size",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6 -1\n",
            ),
            (
                "non-decimal size",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6 0x10\n",
            ),
            (
                "trailing space in header",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6 20 \n",
            ),
            (
                "truncated name",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 0 0\nabc",
            ),
            (
                "missing newline after name",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 4 0 0\nabcdX",
            ),
            (
                "truncated info",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 2 5 0\nab\nxy",
            ),
            (
                "missing newline after info",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 2 2 0\nab\nxyX",
            ),
            (
                "truncated data",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 2 0 4\nab\n\nabc",
            ),
            (
                "one terminator newline",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 2 0 1\nab\n\nx\n",
            ),
            (
                "wrong terminator",
                qar.QAR_FORMAT_LINE + b"QAR-FILE 2 0 1\nab\n\nx\nY",
            ),
            ("trailing garbage", BASIC_QAR + b"garbage"),
            ("trailing blank line", BASIC_QAR + b"\n"),
        ]
        for label, data in cases:
            with self.subTest(label=label):
                with self.assertRaises(qar.QarFormatError):
                    qar.parse_qar_bytes(data)

    def test_parse_and_build_reject_wrong_types(self):
        with self.assertRaises(TypeError):
            qar.parse_qar_bytes("not bytes")
        with self.assertRaises(TypeError):
            qar.parse_qar_bytes(123)
        with self.assertRaises(TypeError):
            qar.QarSegment(123)
        with self.assertRaises(TypeError):
            qar.QarSegment(name=b"fn", payload=123)
        with self.assertRaises(TypeError):
            qar.build_qar([None])
        with self.assertRaises(TypeError):
            qar.build_qar([qar.QarSegment(b"fn", b"info", b"payload"), "not-a-segment"])

class TestQarIndexBytes(unittest.TestCase):
    """``QarIndexEntry``, ``parse_qar_index`` and ``build_qar_index``."""

    def test_parse_basic_index(self):
        expected = [
            qar.QarIndexEntry(0, 0, b"fn-a", 28, 44, 49, 56, 78, 4, 6, 20),
            qar.QarIndexEntry(0, 1, b"fn-b", 78, 93, 98, 105, 113, 4, 6, 6),
            qar.QarIndexEntry(0, 2, b"fn-skip", 113, 129, 137, 147, 161, 7, 9, 12),
        ]
        self.assertEqual(qar.parse_qar_index(BASIC_IDX), expected)

    def test_build_basic_index_is_byte_identical(self):
        self.assertEqual(qar.build_qar_index(BASIC_QAR), BASIC_IDX)
        self.assertEqual(qar.build_qar_index([BASIC_QAR]), BASIC_IDX)
        self.assertEqual(qar.build_qar_index((BASIC_QAR,)), BASIC_IDX)
        self.assertEqual(qar.build_qar_index(bytearray(BASIC_QAR)), BASIC_IDX)
        self.assertEqual(qar.build_qar_index(memoryview(BASIC_QAR)), BASIC_IDX)
        self.assertEqual(
            qar.build_qar_index(np.frombuffer(BASIC_QAR, dtype=np.uint8)),
            BASIC_IDX,
        )
        self.assertEqual(
            qar.parse_qar_index(np.frombuffer(BASIC_IDX, dtype=np.uint8)),
            qar.parse_qar_index(BASIC_IDX),
        )

    def test_empty_index_and_empty_archive(self):
        self.assertEqual(
            qar.build_qar_index(qar.QAR_FORMAT_LINE),
            qar.QAR_INDEX_FORMAT_LINE,
        )
        self.assertEqual(
            qar.build_qar_index(qar.build_qar([])),
            qar.QAR_INDEX_FORMAT_LINE,
        )
        self.assertEqual(qar.parse_qar_index(qar.QAR_INDEX_FORMAT_LINE), [])
        with self.assertRaises(ValueError):
            qar.build_qar_index([])

    def test_build_multi_volume_index_is_byte_identical(self):
        entries = qar.parse_qar_index(MULTI_IDX)
        self.assertEqual(
            [(entry.volume, entry.entry, entry.name) for entry in entries],
            [(0, 0, b"fn-a"), (1, 0, b"fn-b"), (1, 1, b"fn-skip")],
        )
        self.assertEqual([entry.offset_end for entry in entries], [78, 63, 111])
        self.assertEqual(qar.build_qar_index([MULTI_QAR, MULTI_V1]), MULTI_IDX)
        self.assertEqual(qar.build_qar_index((MULTI_QAR, MULTI_V1)), MULTI_IDX)

    def test_parse_index_rejects_malformed_indexes(self):
        good_info = b"28 44 49 56 78 4 6 20"
        cases = [
            ("empty", b""),
            (
                "wrong format line",
                BASIC_IDX.replace(b"qar-idx-glimpse", b"qar-glimpse", 1),
            ),
            (
                "truncated entry header",
                qar.QAR_INDEX_FORMAT_LINE + b"QAR-FILE-IDX 0 0",
            ),
            (
                "too few entry header fields",
                BASIC_IDX.replace(b"QAR-FILE-IDX 0 0 4\n", b"QAR-FILE-IDX 0 0\n", 1),
            ),
            (
                "extra trailing space in entry header",
                BASIC_IDX.replace(b"QAR-FILE-IDX 0 0 4\n", b"QAR-FILE-IDX 0 0 4 \n", 1),
            ),
            (
                "truncated filename",
                BASIC_IDX.replace(b"QAR-FILE-IDX 0 0 4\n", b"QAR-FILE-IDX 0 0 50\n", 1),
            ),
            (
                "filename newline missing",
                BASIC_IDX.replace(b"fn-a\n28", b"fn-aX28", 1),
            ),
            (
                "header and segment filename length disagree",
                BASIC_IDX.replace(
                    b"28 44 49 56 78 4 6 20", b"28 44 49 56 78 5 6 20", 1
                ),
            ),
            (
                "truncated segment info",
                qar.QAR_INDEX_FORMAT_LINE + b"QAR-FILE-IDX 0 0 4\nfn-a\n",
            ),
            (
                "missing blank line after segment info",
                BASIC_IDX.replace(
                    b"28 44 49 56 78 4 6 20\n\n", b"28 44 49 56 78 4 6 20\nX", 1
                ),
            ),
            (
                "multiple spaces in segment info",
                BASIC_IDX.replace(good_info, b"28  44 49 56 78 4 6 20", 1),
            ),
            (
                "too few segment info values",
                BASIC_IDX.replace(good_info, b"28 44 49 56 78 4 6", 1),
            ),
            (
                "non-decimal segment info",
                BASIC_IDX.replace(good_info, b"28 44 49 56 78 4 6 -2", 1),
            ),
            (
                "inconsistent offset_info",
                BASIC_IDX.replace(good_info, b"28 44 50 56 78 4 6 20", 1),
            ),
            (
                "inconsistent offset_data",
                BASIC_IDX.replace(good_info, b"28 44 49 57 78 4 6 20", 1),
            ),
            (
                "inconsistent offset_end",
                BASIC_IDX.replace(good_info, b"28 44 49 56 79 4 6 20", 1),
            ),
            (
                "offset_name not after offset",
                BASIC_IDX.replace(good_info, b"28 28 49 56 78 4 6 20", 1),
            ),
            (
                "trailing garbage",
                BASIC_IDX + b"x",
            ),
        ]
        for label, data in cases:
            with self.subTest(label=label):
                with self.assertRaises(qar.QarFormatError):
                    qar.parse_qar_index(data)

    def test_parse_index_rejects_duplicate_entry_key(self):
        first_entry_start = len(qar.QAR_INDEX_FORMAT_LINE)
        first_entry_end = BASIC_IDX.index(b"\n\n", first_entry_start) + 2
        first_entry = BASIC_IDX[first_entry_start:first_entry_end]
        data = qar.QAR_INDEX_FORMAT_LINE + first_entry + first_entry
        with self.assertRaisesRegex(qar.QarFormatError, "duplicate entry"):
            qar.parse_qar_index(data)

    def test_build_index_rejects_bad_volumes_and_types(self):
        with self.assertRaises(qar.QarFormatError):
            qar.build_qar_index(b"not a qar archive")
        with self.assertRaises(qar.QarFormatError):
            qar.build_qar_index([BASIC_QAR, b"junk"])
        with self.assertRaises(TypeError):
            qar.build_qar_index("a string is not a volume")
        with self.assertRaises(TypeError):
            qar.build_qar_index([123])
        with self.assertRaises(TypeError):
            qar.build_qar_index(None)

    def test_index_serialization_validates_entries(self):
        entries = qar.parse_qar_index(BASIC_IDX)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.idx"
            bad = replace(entries[0], offset_end=entries[0].offset_end - 1)
            with self.assertRaises(qar.QarFormatError):
                qar.write_qar_index(path, [bad])
            self.assertFalse(path.exists())
            duplicate = [entries[0], entries[0]]
            with self.assertRaisesRegex(qar.QarFormatError, "duplicate"):
                qar.write_qar_index(path, duplicate)
            self.assertFalse(path.exists())
            bad_name_len = replace(entries[0], name_len=5)
            with self.assertRaises(qar.QarFormatError):
                qar.write_qar_index(path, [bad_name_len])
            self.assertFalse(path.exists())
            with self.assertRaises(TypeError):
                qar.write_qar_index(path, "not an index")
            with self.assertRaises(TypeError):
                qar.write_qar_index(path, [123])

class TestMultiVolumeReading(unittest.TestCase):
    """Multi-volume ``.qar`` / ``.qar.vN`` discovery and index semantics."""

    def test_parse_multi_volume_fixture(self):
        self.assertEqual(qar.parse_qar_bytes(MULTI_QAR), [BASIC_SEGMENTS[0]])
        self.assertEqual(
            qar.parse_qar_bytes(MULTI_V1),
            [BASIC_SEGMENTS[1], BASIC_SEGMENTS[2]],
        )

    def test_read_multi_volume_fixture(self):
        self.assertEqual(read_segments(FIXTURES / "qar_multi.qar"), MULTI_SEGMENTS)
        self.assertEqual(
            read_segments(Path(FIXTURES / "qar_multi.qar")), MULTI_SEGMENTS
        )

    def test_read_multi_volume_without_index_scans_volumes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = write_volume_set(tmpdir, "archive.qar", [MULTI_QAR, MULTI_V1])
            self.assertEqual(read_segments(base), MULTI_SEGMENTS)
            self.assertFalse(Path(f"{base}.idx").exists())

    def test_partial_index_still_returns_uncovered_records(self):
        entries = qar.parse_qar_index(MULTI_IDX)
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, subset in (
                ("covered volume 0 only", entries[:1]),
                ("covered volume 1 only", entries[1:]),
                ("covered one record", entries[1:2]),
            ):
                with self.subTest(label=label):
                    base = write_volume_set(
                        tmpdir,
                        f"{label.replace(' ', '_')}.qar",
                        [MULTI_QAR, MULTI_V1],
                    )
                    qar.write_qar_index(f"{base}.idx", subset)
                    self.assertEqual(read_segments(base), MULTI_SEGMENTS)

    def test_volume_gap_is_reported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "gap.qar"
            base.write_bytes(MULTI_QAR)
            Path(f"{base}.v2").write_bytes(MULTI_V1)
            with self.assertRaisesRegex(qar.QarFormatError, "missing companion volume"):
                qar.read_qar(base)

    def test_unrelated_volume_like_files_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = write_volume_set(tmpdir, "archive.qar", [MULTI_QAR, MULTI_V1])
            (Path(tmpdir) / "archive.qar.v0").write_bytes(b"ignored")
            (Path(tmpdir) / "archive.qar.v1.bak").write_bytes(b"ignored")
            (Path(tmpdir) / "archive.qar.vx").write_bytes(b"ignored")
            self.assertEqual(read_segments(base), MULTI_SEGMENTS)

    def test_index_entry_for_nonexistent_volume_is_reported(self):
        entries = qar.parse_qar_index(MULTI_IDX)
        bad = replace(entries[0], volume=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            base = write_volume_set(tmpdir, "archive.qar", [MULTI_QAR, MULTI_V1])
            qar.write_qar_index(f"{base}.idx", [bad])
            with self.assertRaisesRegex(
                qar.QarFormatError, "volume index 2 is out of range"
            ):
                qar.read_qar(base)

class TestReadWriteFiles(unittest.TestCase):
    """Path-level ``read_qar`` / ``write_qar`` and index file helpers."""

    def test_write_then_read_round_trip(self):
        segments = [
            qar.QarSegment(b"empty", b"", b""),
            qar.QarSegment(b"dir/fn", b"info", b"payload\nwith\nlines"),
            qar.QarSegment(b"", b"meta", b"x" * 4096),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            index = Path(f"{base}.idx")
            qar.write_qar(base, segments)
            self.assertTrue(base.is_file())
            self.assertTrue(index.is_file())
            archive_bytes = base.read_bytes()
            self.assertEqual(archive_bytes, qar.build_qar(segments))
            self.assertEqual(index.read_bytes(), qar.build_qar_index(archive_bytes))
            self.assertEqual(read_segments(base), segments)
            self.assertEqual(read_segments(str(base)), segments)
            self.assertEqual(
                qar.read_qar_index(index),
                qar.parse_qar_index(index.read_bytes()),
            )

    def test_write_accepts_generator_and_creates_parents(self):
        segments = [
            qar.QarSegment(b"a", b"i", b"data"),
            qar.QarSegment(b"b", b"", b""),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "nested" / "deeper" / "archive.qar"
            qar.write_qar(base, (segment for segment in segments))
            self.assertTrue(base.is_file())
            self.assertTrue(Path(f"{base}.idx").is_file())
            self.assertEqual(read_segments(base), segments)

    def test_write_without_index_removes_stale_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            qar.write_qar(base, BASIC_SEGMENTS)
            self.assertTrue(Path(f"{base}.idx").exists())
            replacement = [qar.QarSegment(b"new", b"", b"only")]
            qar.write_qar(base, replacement, with_index=False)
            self.assertFalse(Path(f"{base}.idx").exists())
            self.assertEqual(base.read_bytes(), qar.build_qar(replacement))
            self.assertEqual(read_segments(base), replacement)

    def test_write_replaces_stale_multi_volume_set(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            base.write_bytes(MULTI_QAR)
            Path(f"{base}.v1").write_bytes(MULTI_V1)
            Path(f"{base}.idx").write_bytes(MULTI_IDX)
            replacement = [qar.QarSegment(b"single", b"info", b"payload")]
            qar.write_qar(base, replacement)
            self.assertFalse(Path(f"{base}.v1").exists())
            self.assertTrue(Path(f"{base}.idx").exists())
            self.assertEqual(read_segments(base), replacement)

    def test_index_file_helpers_round_trip(self):
        entries = qar.parse_qar_index(BASIC_IDX)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "custom.name.idx"
            qar.write_qar_index(path, entries)
            self.assertEqual(path.read_bytes(), BASIC_IDX)
            self.assertEqual(qar.read_qar_index(path), entries)
            qar.write_qar_index(path, BASIC_IDX)
            self.assertEqual(path.read_bytes(), BASIC_IDX)
            self.assertEqual(qar.read_qar_index(path), entries)
            nested = Path(tmpdir) / "sub" / "dir" / "x.idx"
            qar.write_qar_index(nested, entries)
            self.assertTrue(nested.is_file())

    def test_index_file_helpers_validate_inputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.idx"
            with self.assertRaises(qar.QarFormatError):
                qar.write_qar_index(path, b"not an index")
            self.assertFalse(path.exists())
            with self.assertRaises(TypeError):
                qar.write_qar_index(path, "not an index")
            with self.assertRaises(FileNotFoundError):
                qar.read_qar_index(Path(tmpdir) / "missing.idx")

    def test_read_reports_malformed_or_stale_index_unless_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            qar.write_qar(base, BASIC_SEGMENTS)
            index = Path(f"{base}.idx")
            good_entries = qar.parse_qar_index(index.read_bytes())
            shifted = [
                replace(
                    entry,
                    offset=entry.offset + 1,
                    offset_name=entry.offset_name + 1,
                    offset_info=entry.offset_info + 1,
                    offset_data=entry.offset_data + 1,
                    offset_end=entry.offset_end + 1,
                )
                for entry in good_entries
            ]
            qar.write_qar_index(index, shifted)
            with self.assertRaisesRegex(
                qar.QarFormatError, "not the start of a QAR segment"
            ):
                qar.read_qar(base)
            self.assertEqual(read_segments(base, use_index=False), BASIC_SEGMENTS)
            renamed = [replace(good_entries[0], name=b"fn-z")] + good_entries[1:]
            qar.write_qar_index(index, renamed)
            with self.assertRaisesRegex(
                qar.QarFormatError, "does not match the archive"
            ):
                qar.read_qar(base)
            index.write_bytes(b"not an index")
            with self.assertRaises(qar.QarFormatError):
                qar.read_qar(base)
            self.assertEqual(read_segments(base, use_index=False), BASIC_SEGMENTS)

    def test_reader_validates_index_entry_numbers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            qar.write_qar(base, BASIC_SEGMENTS)
            index = Path(f"{base}.idx")
            good = index.read_bytes()
            bad_cases = (
                ("wrong entry number", {0: 5}, "entry: index=5 archive=0"),
                ("duplicate entry number", {1: 0}, "duplicate entry"),
                (
                    "out-of-order entry numbers",
                    {0: 1, 1: 0},
                    "entry: index=1 archive=0",
                ),
            )
            for label, changes, expected in bad_cases:
                with self.subTest(label=label):
                    index.write_bytes(rewrite_index_entry_numbers(good, changes))
                    with self.assertRaisesRegex(qar.QarFormatError, expected):
                        qar.read_qar(base)
                    self.assertEqual(
                        read_segments(base, use_index=False), BASIC_SEGMENTS
                    )
            index.write_bytes(good)
            self.assertEqual(read_segments(base), BASIC_SEGMENTS)
            entries = qar.parse_qar_index(good)
            for label, entry in (("middle", entries[1]), ("last", entries[2])):
                with self.subTest(label=f"valid single {label} entry"):
                    qar.write_qar_index(index, [entry])
                    self.assertEqual(read_segments(base), BASIC_SEGMENTS)

    def test_read_missing_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                qar.read_qar(Path(tmpdir) / "missing.qar")

if __name__ == "__main__":
    unittest.main()
