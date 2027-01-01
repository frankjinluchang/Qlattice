"""Streaming/multi-volume tests for the pure-Python QAR IO.\n
The frozen fixtures under ``tests/fixtures/qar`` include two archives produced
by the C++/Cython ``qlat_utils`` writer: a six-volume archive and an
oversized-first-segment archive with a header-only base volume.  No test here
imports ``qlat``/``qlat_utils`` and no test regenerates a fixture.
"""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qlat_ref import qar

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qar"
BASIC_QAR = (FIXTURES / "qar_basic.qar").read_bytes()
MULTI_QAR = (FIXTURES / "qar_multi.qar").read_bytes()
MULTI_V1 = (FIXTURES / "qar_multi.qar.v1").read_bytes()
UTILS_6VOL = FIXTURES / "qar_utils_6vol.qar"
UTILS_OVERSIZED = FIXTURES / "qar_utils_oversized_first.qar"

SIX_SEGMENTS = [
    qar.QarSegment(f"f{i}", f"info{i}", bytes([65 + i]) * 80) for i in range(6)
]

class _RecordingStream:
    """Wrap a binary stream and record every read/readline request."""

    def __init__(self, inner, log, path):
        self._inner = inner
        self._log = log
        self._path = path

    def read(self, size=-1):
        data = self._inner.read(size)
        self._log.append((self._path, "read", size, len(data)))
        return data

    def readline(self, size=-1):
        data = self._inner.readline(size)
        self._log.append((self._path, "readline", size, len(data)))
        return data

    def seek(self, *args, **kwargs):
        return self._inner.seek(*args, **kwargs)

    def tell(self):
        return self._inner.tell()

    def fileno(self):
        return self._inner.fileno()

    def flush(self):
        return self._inner.flush()

    def close(self):
        return self._inner.close()

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        self._inner.__exit__(*exc)
        return False

def record_reads(log):
    """Context manager patching ``qlat_ref.qar.open`` for read-mode streams."""
    real_open = open
    #
    def spy_open(file, mode="r", *args, **kwargs):
        stream = real_open(file, mode, *args, **kwargs)
        if mode == "rb":
            return _RecordingStream(stream, log, str(file))
        return stream
    #
    return mock.patch("qlat_ref.qar.open", side_effect=spy_open, create=True)

class _HashSink:
    """Write-only sink tracking bytes and a SHA256 digest without storing them."""

    def __init__(self):
        self.sha256 = hashlib.sha256()
        self.total = 0

    def write(self, data):
        self.sha256.update(data)
        self.total += len(data)
        return len(data)

class TestQarReaderFixtures(unittest.TestCase):
    """Frozen qlat_utils volume fixtures and reader metadata protocol."""

    def test_six_volume_qlat_utils_fixture(self):
        reader = qar.read_qar(UTILS_6VOL)
        self.addCleanup(reader.close)
        self.assertEqual(len(reader), 6)
        infos = list(reader.iter_segments())
        self.assertEqual(
            [info.name for info in infos], [b"f0", b"f1", b"f2", b"f3", b"f4", b"f5"]
        )
        self.assertEqual([info.volume for info in infos], [0, 1, 2, 3, 4, 5])
        self.assertEqual([info.entry for info in infos], [0, 0, 0, 0, 0, 0])
        for index, info in enumerate(infos):
            with self.subTest(index=index):
                self.assertEqual(reader.read_info(info), f"info{index}".encode())
                self.assertEqual(reader.read_payload(info), bytes([65 + index]) * 80)
                self.assertEqual(info.data_len, 80)

    def test_oversized_first_qlat_utils_fixture(self):
        reader = qar.read_qar(UTILS_OVERSIZED)
        self.addCleanup(reader.close)
        self.assertEqual(len(reader), 1)
        info = reader.info("big")
        self.assertEqual((info.volume, info.entry), (1, 0))
        self.assertEqual(reader.read_info(info), b"")
        self.assertEqual(reader.read_payload(info), b"x" * 500)
        # The index has only one volume-1 entry and no volume-0 entry.
        entries = qar.read_qar_index(str(UTILS_OVERSIZED) + ".idx")
        self.assertEqual(len(entries), 1)
        self.assertEqual((entries[0].volume, entries[0].entry), (1, 0))
        self.assertEqual(
            qar.read_qar(UTILS_OVERSIZED, use_index=False).info("big"), info
        )

    def test_reader_sequence_and_lookup_protocol(self):
        reader = qar.read_qar(FIXTURES / "qar_multi.qar")
        self.addCleanup(reader.close)
        infos = list(reader)
        self.assertEqual(len(infos), 3)
        self.assertTrue(all(isinstance(info, qar.QarSegmentInfo) for info in infos))
        self.assertEqual(reader[0].name, b"fn-a")
        self.assertEqual(reader[-1].name, b"fn-skip")
        self.assertEqual([info.name for info in reader[0:2]], [b"fn-a", b"fn-b"])
        self.assertIn(b"fn-b", reader)
        self.assertIn("fn-b", reader)
        self.assertTrue(reader.has("fn-a"))
        self.assertFalse(reader.has("missing"))
        self.assertEqual(reader.info("fn-a"), infos[0])
        self.assertEqual(reader.infos("fn-a"), [infos[0]])
        self.assertEqual(reader.read_payload("fn-b"), b"second")
        self.assertEqual(reader.read_payload(1), b"second")
        self.assertEqual(reader.read_info(infos[2]), b"info-skip")
        self.assertEqual(
            reader.read_segment(infos[1]), qar.QarSegment(b"fn-b", b"info-b", b"second")
        )
        self.assertEqual(list(reader.iter_segments()), infos)
        self.assertTrue(all(isinstance(info, qar.QarSegmentInfo) for info in reader))
        with self.assertRaises(KeyError):
            reader.info("missing")
        with self.assertRaises(ValueError):
            reader.read_payload(
                qar.QarSegmentInfo(0, 0, b"fn-a", 0, 0, 0, 0, 0, 1, 0, 0)
            )
        with self.assertRaises(TypeError):
            reader.read_payload(object())
        with self.assertRaises(IndexError):
            reader.read_payload(99)

    def test_reader_context_manager_and_closed_errors(self):
        with qar.read_qar(UTILS_6VOL) as reader:
            self.assertEqual(len(reader), 6)
        self.assertTrue(reader.closed)
        with self.assertRaises(ValueError):
            len(reader)
        with self.assertRaises(ValueError):
            reader.read_payload(0)

    def test_duplicate_segment_names_choose_first_and_expose_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "dups.qar"
            segments = [
                qar.QarSegment(b"dup", b"one", b"first-payload"),
                qar.QarSegment(b"dup", b"two", b"second-payload!"),
                qar.QarSegment(b"other", b"", b"third"),
            ]
            qar.write_qar(base, segments)
            with qar.read_qar(base) as reader:
                infos = reader.infos(b"dup")
                self.assertEqual(len(infos), 2)
                self.assertEqual([info.entry for info in infos], [0, 1])
                self.assertEqual(reader.info("dup"), infos[0])
                self.assertEqual(reader.read_payload("dup"), b"first-payload")
                self.assertEqual(reader.read_payload(infos[1]), b"second-payload!")
                self.assertEqual(reader.read_payload(infos[0]), b"first-payload")

class TestQarReaderStrictness(unittest.TestCase):
    """Strict header, volume and index validation on the streaming path."""

    def _write(self, tmpdir, name, data):
        path = Path(tmpdir) / name
        path.write_bytes(data)
        return path

    def test_truncated_and_trailing_volume_bytes(self):
        cases = [
            ("truncated payload", BASIC_QAR[:-10]),
            ("missing final newline", BASIC_QAR[:-1]),
            ("trailing garbage", BASIC_QAR + b"garbage"),
            ("truncated header", qar.QAR_FORMAT_LINE + b"QAR-FILE 4 6"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, data in cases:
                with self.subTest(label=label):
                    base = self._write(tmpdir, f"{label.replace(' ', '-')}.qar", data)
                    with self.assertRaises(qar.QarFormatError):
                        qar.read_qar(base)

    def test_volume_gap_and_missing_base_are_reported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "gap.qar"
            base.write_bytes(MULTI_QAR)
            Path(f"{base}.v2").write_bytes(MULTI_V1)
            with self.assertRaisesRegex(qar.QarFormatError, "missing companion volume"):
                qar.read_qar(base)
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "orphan.qar"
            Path(f"{base}.v1").write_bytes(MULTI_V1)
            with self.assertRaises(FileNotFoundError):
                qar.read_qar(base)

    def test_truncated_index_is_strict_unless_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            qar.write_qar(base, [qar.QarSegment(b"a", b"i", b"data")])
            index = Path(f"{base}.idx")
            good = index.read_bytes()
            for label, bad in (
                ("truncated entry header", good[: len(qar.QAR_INDEX_FORMAT_LINE) + 5]),
                ("truncated filename", good[:-3]),
                ("trailing garbage", good + b"junk"),
            ):
                with self.subTest(label=label):
                    index.write_bytes(bad)
                    with self.assertRaises(qar.QarFormatError):
                        qar.read_qar(base)
                    with qar.read_qar(base, use_index=False) as reader:
                        self.assertEqual(reader.read_payload(b"a"), b"data")

    def test_read_qar_index_is_streamed_and_strict(self):
        log = []
        with record_reads(log):
            entries = qar.read_qar_index(str(UTILS_6VOL) + ".idx")
        self.assertEqual(len(entries), 6)
        self.assertNoUnboundedReads(log)
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad.idx"
            bad.write_bytes(
                (UTILS_6VOL.with_name(UTILS_6VOL.name + ".idx")).read_bytes()[:-3]
            )
            with self.assertRaises(qar.QarFormatError):
                qar.read_qar_index(bad)

    def assertNoUnboundedReads(self, log):
        unbounded = [
            event
            for event in log
            if event[1] == "read" and (event[2] is None or event[2] < 0)
        ]
        self.assertEqual(unbounded, [], f"unbounded reads observed: {unbounded}")

class TestQarStreamingReads(unittest.TestCase):
    """Metadata-only open, payload views and streaming proof on a large payload."""

    PAYLOAD_SIZE = 8 * 1024 * 1024

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name) / "large.qar"
        cls.payload = bytes(range(256)) * (cls.PAYLOAD_SIZE // 256)
        qar.write_qar(cls.base, [qar.QarSegment(b"big", b"meta", cls.payload)])
        cls.sha256 = hashlib.sha256(cls.payload).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_metadata_scan_does_not_read_payload(self):
        log = []
        with record_reads(log):
            reader = qar.read_qar(self.base)
            # Opening already scanned headers and validated the index; force the
            # metadata accessors too without triggering any payload read.
            infos = list(reader.iter_segments())
        try:
            self.assertEqual(len(infos), 1)
        finally:
            reader.close()
        base_reads = [event for event in log if event[0] == self.base.name]
        self.assertNoUnboundedReads(log)
        self.assertLess(sum(event[3] for event in base_reads), 64 * 1024)
        index_reads = [event for event in log if event[0].endswith(".idx")]
        self.assertNoUnboundedReads(index_reads)

    def assertNoUnboundedReads(self, log):
        unbounded = [
            event
            for event in log
            if event[1] == "read" and (event[2] is None or event[2] < 0)
        ]
        self.assertEqual(unbounded, [], f"unbounded reads observed: {unbounded}")

    def test_metadata_scan_peak_memory_is_independent_of_payload(self):
        import tracemalloc
        #
        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            reader = qar.read_qar(self.base)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        try:
            self.assertEqual(len(reader), 1)
        finally:
            reader.close()
        self.assertLess(peak - before, len(self.payload) // 8)

    def test_read_payload_cap_and_explicit_read(self):
        with qar.read_qar(self.base) as reader:
            with self.assertRaises(ValueError):
                reader.read_payload("big", max_bytes=len(self.payload) - 1)
            self.assertEqual(reader.read_payload("big"), self.payload)
            self.assertEqual(
                hashlib.sha256(
                    reader.read_payload(0, max_bytes=len(self.payload))
                ).hexdigest(),
                self.sha256,
            )
            with self.assertRaises(ValueError):
                reader.read_payload("big", max_bytes=-1)

    def test_open_payload_is_bounded_and_seekable(self):
        with qar.read_qar(self.base) as reader:
            with reader.open_payload("big") as payload:
                self.assertTrue(payload.readable())
                self.assertTrue(payload.seekable())
                self.assertFalse(payload.writable())
                self.assertEqual(payload.tell(), 0)
                self.assertEqual(payload.read(5), self.payload[:5])
                self.assertEqual(payload.tell(), 5)
                self.assertEqual(payload.seek(0, io.SEEK_END), len(self.payload))
                self.assertEqual(payload.seek(-10, io.SEEK_END), len(self.payload) - 10)
                self.assertEqual(payload.read(1000), self.payload[-10:])
                with self.assertRaises(ValueError):
                    payload.seek(len(self.payload) + 1)
                with self.assertRaises(ValueError):
                    payload.seek(-1)
                with self.assertRaises(ValueError):
                    payload.seek(0, 99)

    def test_payload_readinto_rejects_readonly_buffer_without_consuming(self):
        with qar.read_qar(self.base) as reader:
            with reader.open_payload("big") as payload:
                cases = (
                    (0, b"readonly"),
                    (3, memoryview(b"readonly")),
                )
                for start, readonly in cases:
                    with self.subTest(start=start, readonly=type(readonly).__name__):
                        self.assertEqual(payload.seek(start), start)
                        with self.assertRaises(TypeError):
                            payload.readinto(readonly)
                        self.assertEqual(payload.tell(), start)
                        target = bytearray(4)
                        self.assertEqual(payload.readinto(target), 4)
                        self.assertEqual(bytes(target), self.payload[start : start + 4])
                        self.assertEqual(payload.tell(), start + 4)

    def test_payload_chunk_iterator_rejects_closed_reader_without_fd_leak(self):
        real_open = open
        opened = []
        #
        def tracking_open(file, mode="r", *args, **kwargs):
            stream = real_open(file, mode, *args, **kwargs)
            opened.append(stream)
            return stream
        #
        reader = qar.read_qar(self.base)
        self.addCleanup(reader.close)
        iterator = reader.iter_payload_chunks("big", chunk_size=1 << 20)
        self.addCleanup(iterator.close)
        with mock.patch("qlat_ref.qar.open", side_effect=tracking_open, create=True):
            self.assertEqual(next(iterator), self.payload[: 1 << 20])
            self.assertEqual(len(opened), 1)
            self.assertFalse(opened[0].closed)
            reader.close()
            self.assertTrue(opened[0].closed)
            with self.assertRaises(ValueError):
                next(iterator)
        self.assertTrue(opened[0].closed)
        del opened[:]
        reader = qar.read_qar(self.base)
        self.addCleanup(reader.close)
        iterator = reader.iter_payload_chunks("big", chunk_size=1 << 20)
        self.addCleanup(iterator.close)
        reader.close()
        with mock.patch("qlat_ref.qar.open", side_effect=tracking_open, create=True):
            with self.assertRaises(ValueError):
                next(iterator)
        self.assertTrue(all(stream.closed for stream in opened))

    def test_payload_chunks_and_copy_stream(self):
        with qar.read_qar(self.base) as reader:
            total = 0
            digest = hashlib.sha256()
            chunk_lengths = []
            for chunk in reader.iter_payload_chunks("big", chunk_size=1 << 20):
                chunk_lengths.append(len(chunk))
                total += len(chunk)
                digest.update(chunk)
            self.assertEqual(total, len(self.payload))
            self.assertEqual(digest.hexdigest(), self.sha256)
            self.assertEqual(chunk_lengths, [1 << 20] * 8)
            sink = _HashSink()
            self.assertEqual(
                reader.copy_payload_to("big", sink, chunk_size=1 << 19),
                len(self.payload),
            )
            self.assertEqual(sink.total, len(self.payload))
            self.assertEqual(sink.sha256.hexdigest(), self.sha256)
            with self.assertRaises(TypeError):
                reader.copy_payload_to("big", object())
            with self.assertRaises(ValueError):
                reader.iter_payload_chunks("big", chunk_size=0)

    def test_large_index_is_validated_incrementally(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "many.qar"
            qar.write_qar(base, [qar.QarSegment(f"f{i}", "", b"x") for i in range(500)])
            index_size = Path(f"{base}.idx").stat().st_size
            self.assertGreater(index_size, 4096)
            log = []
            with record_reads(log):
                reader = qar.read_qar(base)
            try:
                self.assertEqual(len(reader), 500)
            finally:
                reader.close()
            index_events = [event for event in log if event[0].endswith(".idx")]
            self.assertTrue(index_events)
            self.assertNoUnboundedReads(index_events)
            self.assertLessEqual(max(event[3] for event in index_events), 4096)
            requests = [
                event[2]
                for event in index_events
                if event[1] == "read" and event[2] is not None
            ]
            self.assertLessEqual(max(requests), 4096)

class TestQarMultiVolumeWrites(unittest.TestCase):
    """Exact multi-volume write bytes, rotation rules, and stale-set ownership."""

    def test_six_volumes_match_qlat_utils_fixture(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            qar.write_qar(base, SIX_SEGMENTS, max_volume_size=180)
            expected_names = ["archive.qar"] + [
                f"archive.qar.v{i}" for i in range(1, 6)
            ]
            actual = sorted(path.name for path in Path(tmpdir).iterdir())
            self.assertEqual(
                actual,
                sorted(expected_names + ["archive.qar.idx"]),
            )
            for volume_index in range(6):
                if volume_index == 0:
                    expected = (FIXTURES / "qar_utils_6vol.qar").read_bytes()
                    actual_volume = base.read_bytes()
                else:
                    expected = (
                        FIXTURES / f"qar_utils_6vol.qar.v{volume_index}"
                    ).read_bytes()
                    actual_volume = Path(f"{base}.v{volume_index}").read_bytes()
                self.assertEqual(actual_volume, expected)
            self.assertEqual(
                Path(f"{base}.idx").read_bytes(),
                (FIXTURES / "qar_utils_6vol.qar.idx").read_bytes(),
            )
            with qar.read_qar(base) as reader:
                self.assertEqual(
                    [reader.read_payload(info) for info in reader],
                    [segment.payload for segment in SIX_SEGMENTS],
                )

    def test_rotation_boundary_includes_current_volume_size(self):
        first = qar.QarSegment(b"first", b"info", b"a" * 80)
        second = qar.QarSegment(b"second", b"", b"b" * 80)
        first_size = len(qar.build_qar([first]))
        at_limit = first_size + len(second.payload)
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "fit.qar"
            qar.write_qar(base, [first, second], max_volume_size=at_limit)
            self.assertTrue(base.is_file())
            self.assertFalse(Path(f"{base}.v1").exists())
            self.assertEqual(base.read_bytes(), qar.build_qar([first, second]))
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "rotate.qar"
            qar.write_qar(base, [first, second], max_volume_size=at_limit - 1)
            self.assertEqual(base.read_bytes(), qar.build_qar([first]))
            self.assertEqual(Path(f"{base}.v1").read_bytes(), qar.build_qar([second]))
            self.assertEqual(
                Path(f"{base}.idx").read_bytes(),
                qar.build_qar_index(
                    [base.read_bytes(), Path(f"{base}.v1").read_bytes()]
                ),
            )
            with qar.read_qar(base) as reader:
                self.assertEqual(len(reader), 2)
                self.assertEqual([info.volume for info in reader], [0, 1])
                self.assertEqual(reader.read_payload(1), second.payload)

    def test_oversized_first_segment_stays_on_base(self):
        big = qar.QarSegment(b"big", b"", b"x" * 500)
        small = qar.QarSegment(b"small", b"", b"y")
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "one.qar"
            qar.write_qar(base, [big], max_volume_size=170)
            self.assertEqual(base.read_bytes(), qar.build_qar([big]))
            self.assertFalse(Path(f"{base}.v1").exists())
            entries = qar.parse_qar_index(Path(f"{base}.idx").read_bytes())
            self.assertEqual(
                [(entry.volume, entry.entry) for entry in entries], [(0, 0)]
            )
            with qar.read_qar(base) as reader:
                self.assertEqual(reader.info("big").volume, 0)
                self.assertEqual(reader.read_payload("big"), b"x" * 500)
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "two.qar"
            qar.write_qar(base, [big, small], max_volume_size=170)
            self.assertEqual(base.read_bytes(), qar.build_qar([big]))
            self.assertEqual(Path(f"{base}.v1").read_bytes(), qar.build_qar([small]))
            with qar.read_qar(base) as reader:
                self.assertEqual([info.volume for info in reader], [0, 1])
                self.assertEqual(reader.read_payload("small"), b"y")

    def test_empty_write_creates_header_only_set(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "empty.qar"
            base.write_bytes(BASIC_QAR)
            Path(f"{base}.v1").write_bytes(MULTI_V1)
            Path(f"{base}.idx").write_bytes(b"stale")
            qar.write_qar(base, [])
            self.assertEqual(base.read_bytes(), qar.QAR_FORMAT_LINE)
            self.assertFalse(Path(f"{base}.v1").exists())
            self.assertEqual(
                Path(f"{base}.idx").read_bytes(), qar.QAR_INDEX_FORMAT_LINE
            )
            with qar.read_qar(base) as reader:
                self.assertEqual(len(reader), 0)

    def test_stale_volumes_and_index_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "archive.qar"
            base.write_bytes(MULTI_QAR)
            for suffix in ("v1", "v2", "v4"):
                Path(f"{base}.{suffix}").write_bytes(MULTI_V1)
            Path(f"{base}.idx").write_bytes(b"stale")
            unrelated = [f"{base}.v0", f"{base}.v1.bak"]
            for path in unrelated:
                Path(path).write_bytes(b"unrelated")
            replacement = [qar.QarSegment(b"single", b"info", b"payload")]
            qar.write_qar(base, replacement)
            expected = [f"{base}.v1", f"{base}.v2", f"{base}.v4"]
            for path in expected:
                self.assertFalse(Path(path).exists())
            for path in unrelated:
                self.assertEqual(Path(path).read_bytes(), b"unrelated")
            self.assertEqual(
                Path(f"{base}.idx").read_bytes(), qar.build_qar_index(base.read_bytes())
            )
            qar.write_qar(base, replacement, with_index=False)
            self.assertFalse(Path(f"{base}.idx").exists())
            with qar.read_qar(base) as reader:
                self.assertEqual(reader.read_payload("single"), b"payload")

    def test_writer_segment_forms_and_index_flush(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "forms.qar"
            with qar.QarWriter(base) as writer:
                first = writer.write_segment(
                    qar.QarSegment(b"from-segment", b"i1", b"data1")
                )
                second = writer.write_segment("from-bytes", "i2", b"data2")
                third = writer.write_segment("from-empty")
                fourth = writer.write_segment_from_file(
                    "from-file", "i4", io.BytesIO(b"data4"), data_len=None
                )
                fifth = writer.write_segment_from_chunks(
                    "from-chunks",
                    "i5",
                    (chunk for chunk in [b"ch", b"unks"]),
                    data_len=6,
                )
                self.assertFalse(Path(f"{base}.idx").exists())
                writer.flush()
                self.assertTrue(Path(f"{base}.idx").exists())
                self.assertEqual(
                    [first.name, second.name, third.name, fourth.name, fifth.name],
                    [
                        b"from-segment",
                        b"from-bytes",
                        b"from-empty",
                        b"from-file",
                        b"from-chunks",
                    ],
                )
                self.assertEqual(fourth.data_len, 5)
                self.assertEqual(fifth.data_len, 6)
            with qar.read_qar(base) as reader:
                self.assertEqual(
                    [reader.read_payload(info) for info in reader],
                    [b"data1", b"data2", b"", b"data4", b"chunks"],
                )
                self.assertEqual(reader.read_info("from-chunks"), b"i5")

    def test_file_object_remaining_size_and_missing_data_len(self):
        class NonSeekable:
            def __init__(self, data):
                self._data = io.BytesIO(data)
            #
            def read(self, size=-1):
                return self._data.read(size)
        #
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "file.qar"
            with qar.QarWriter(base) as writer:
                positioned = io.BytesIO(b"ignoredDATA")
                positioned.seek(7)
                writer.write_segment_from_file("positioned", "", positioned)
                with self.assertRaises(ValueError):
                    writer.write_segment_from_file("unknown", "", NonSeekable(b"x"))
            with qar.read_qar(base) as reader:
                self.assertEqual(reader.read_payload("positioned"), b"DATA")

    def test_writer_length_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "badchunks.qar"
            writer = qar.QarWriter(base)
            with self.assertRaises(ValueError):
                writer.write_segment_from_chunks("short", "", [b"abc"], data_len=4)
            with self.assertRaises(ValueError):
                writer.write_segment_from_file(
                    "shortfile", "", io.BytesIO(b"abc"), data_len=4
                )
            # A failed write makes further writes unusable and close cleans the index.
            with self.assertRaises(ValueError):
                writer.write_segment("after-failure", "", b"x")
            writer.close()
            self.assertFalse(Path(f"{base}.idx").exists())

    def test_config_and_explicit_max_volume_size(self):
        old = qar.get_qar_multi_vol_max_size()
        self.addCleanup(qar.set_qar_multi_vol_max_size, old)
        qar.set_qar_multi_vol_max_size(None)
        self.assertEqual(qar.QAR_MULTI_VOL_MAX_SIZE_DEFAULT, 500_000_000_000)
        self.assertEqual(
            qar.get_qar_multi_vol_max_size(), qar.QAR_MULTI_VOL_MAX_SIZE_DEFAULT
        )
        self.assertEqual(qar.get_qar_multi_vol_max_size(), 500_000_000_000)
        qar.set_qar_multi_vol_max_size(1234)
        self.assertEqual(qar.get_qar_multi_vol_max_size(), 1234)
        with self.assertRaises(ValueError):
            qar.set_qar_multi_vol_max_size(0)
        with self.assertRaises(ValueError):
            qar.set_qar_multi_vol_max_size(-5)
        with self.assertRaises(TypeError):
            qar.set_qar_multi_vol_max_size(True)
        with self.assertRaises(TypeError):
            qar.set_qar_multi_vol_max_size(1.5)
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "override.qar"
            qar.set_qar_multi_vol_max_size(100)
            with qar.QarWriter(base, max_volume_size=10_000) as writer:
                writer.write_segment("a", "", b"x" * 80)
                writer.write_segment("b", "", b"y" * 80)
            self.assertFalse(Path(f"{base}.v1").exists())
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "global.qar"
            qar.set_qar_multi_vol_max_size(150)
            with qar.QarWriter(base) as writer:
                writer.write_segment("a", "", b"x" * 80)
                writer.write_segment("b", "", b"y" * 80)
            self.assertTrue(Path(f"{base}.v1").exists())
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "invalid.qar"
            with self.assertRaises(ValueError):
                qar.QarWriter(base, max_volume_size=0)
            self.assertFalse(base.exists())

if __name__ == "__main__":
    unittest.main()
