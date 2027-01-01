"""
Streaming field-archive tests for :mod:`qlat_ref`.\n
The tests cover the header-only reader scan, lazy per-record CRC verification,
direct per-node streaming writes, metadata-only index rebuilds, multi-volume
``index.qar`` handling, and append/tail repair without loading payloads.  The
frozen fixture under ``tests/fixtures/field-archive-streaming`` was generated
by ``qlat``/``qlat_utils`` and is read-only; no test imports those packages.
"""

import builtins
import contextlib
import gc
import hashlib
import shutil
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import qlat_ref as q
from qlat_ref import qar

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "field-archive-streaming"
FROZEN_ARCHIVE = FIXTURES / "multi_volume_archive"
FROZEN_FIELDS = [f"field_{i:02d}" for i in range(5)]

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

def make_field(total_site, values, multiplicity=1):
    geo = q.Geometry(q.Coordinate(list(total_site)))
    field = q.Field(q.DataType.RealD, geo=geo, multiplicity=multiplicity)
    np.asarray(field)[...] = np.asarray(values).reshape(np.asarray(field).shape)
    return field

def make_selected_field(total_site, points, values):
    psel = q.PointsSelection(
        q.Coordinate(list(total_site)), [list(point) for point in points]
    )
    fsel = q.FieldSelection(psel)
    field = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
    np.asarray(field)[...] = np.asarray(values).reshape(np.asarray(field).shape)
    return field, fsel

def make_empty_selected_field(total_site):
    psel = q.PointsSelection(q.Coordinate(list(total_site)))
    fsel = q.FieldSelection(psel)
    field = q.SelectedField(q.DataType.RealD, fsel=fsel, multiplicity=1)
    return field, fsel

def node_files(root):
    return sorted(
        path
        for path in Path(root).rglob("*")
        if path.is_file() and path.parent.name.isdigit() and path.name.isdigit()
    )

def index_file_bytes(root):
    return {
        path.name: path.read_bytes()
        for path in Path(root).iterdir()
        if path.name.startswith("index.qar")
    }

def index_names(root):
    with qar.read_qar(str(Path(root) / "index.qar"), use_index=False) as index_reader:
        names = []
        for segment in index_reader.iter_segments():
            text = index_reader.read_payload(segment).decode("utf-8")
            names.append(text.split("\n")[1])
        return names

def index_payloads(root):
    with qar.read_qar(str(Path(root) / "index.qar"), use_index=False) as index_reader:
        return [
            index_reader.read_payload(segment)
            for segment in index_reader.iter_segments()
        ]

class _RecordingStream:
    """Wrap a binary stream and log every read request and result size."""

    def __init__(self, inner, log, path, mode):
        self._inner = inner
        self._log = log
        self._path = path
        self._mode = mode

    def read(self, size=-1):
        data = self._inner.read(size)
        self._log.append((self._path, self._mode, "read", size, len(data)))
        return data

    def readinto(self, buffer):
        count = self._inner.readinto(buffer)
        self._log.append((self._path, self._mode, "readinto", len(buffer), count))
        return count

    def readline(self, size=-1):
        data = self._inner.readline(size)
        self._log.append((self._path, self._mode, "readline", size, len(data)))
        return data

    def write(self, data):
        return self._inner.write(data)

    def seek(self, *args, **kwargs):
        return self._inner.seek(*args, **kwargs)

    def tell(self):
        return self._inner.tell()

    def fileno(self):
        return self._inner.fileno()

    def flush(self):
        return self._inner.flush()

    def truncate(self, size=None):
        return self._inner.truncate(size)

    def close(self):
        return self._inner.close()

    def __iter__(self):
        return iter(self._inner)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        self._inner.__exit__(*exc)
        return False

@contextlib.contextmanager
def record_builtin_reads(log):
    """Patch ``builtins.open`` so archive operations log their requested reads."""
    real_open = builtins.open
    #
    def spy_open(file, mode="r", *args, **kwargs):
        stream = real_open(file, mode, *args, **kwargs)
        return _RecordingStream(stream, log, str(file), mode)
    #
    with mock.patch("builtins.open", side_effect=spy_open):
        yield

class _ArchiveStreamingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-archive-streaming-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def archive_root(self, name):
        return self.tmp / name

    def assertNoUnboundedReads(self, log):
        unbounded = [
            event
            for event in log
            if event[2] in ("read", "readinto") and (event[3] is None or event[3] < 0)
        ]
        self.assertEqual(unbounded, [], f"unbounded reads observed: {unbounded}")

    def node_read_events(self, log, node):
        return [
            event
            for event in log
            if event[0] == str(node) and event[2] in ("read", "readinto", "readline")
        ]

    def assertNoIdxRead(self, log):
        self.assertFalse(
            any(event[0].endswith("index.qar.idx") for event in log),
            "reader unexpectedly accessed index.qar.idx",
        )

class ShuffledArchiveStreamingTest(_ArchiveStreamingTest):
    def test_open_list_is_header_only_and_loads_only_target(self):
        total = [8, 8, 8, 8]
        grid = q.Coordinate([1, 1, 1, 1])
        root = self.archive_root("streaming")
        n_sites = int(np.prod(total))
        big_values = np.arange(n_sites * 128, dtype=np.float64).reshape(n_sites, 128)
        small_values = np.full((n_sites, 1), 7.0, dtype=np.float64)
        big = make_field(total, big_values, multiplicity=128)
        small = make_field(total, small_values)
        writer = q.open_fields(str(root), "w", grid)
        try:
            self.assertEqual(big.save(writer, field_name="large"), big_values.nbytes)
            self.assertEqual(
                small.save(writer, field_name="small"), small_values.nbytes
            )
        finally:
            writer.close()
        node = node_files(root)[0]
        payload_len = big_values.nbytes
        log = []
        with record_builtin_reads(log):
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), ["large", "small"])
                self.assertTrue(reader.has("small"))
                self.assertFalse(reader.has("missing"))
                self.assertFalse(reader.is_sparse_field("large"))
                self.assertFalse(reader.has_duplicates())
            finally:
                reader.close()
        self.assertNoUnboundedReads(log)
        self.assertNoIdxRead(log)
        reads = self.node_read_events(log, node)
        self.assertTrue(reads)
        self.assertEqual(sum(event[4] for event in reads), 116)
        self.assertLess(sum(event[4] for event in reads), 1024)
        self.assertLess(max(event[4] for event in reads), 256)
        reader = q.open_fields(str(root), "r")
        try:
            log = []
            with record_builtin_reads(log):
                target = q.Field(q.DataType.RealD)
                ret = target.load(reader, field_name="small")
            self.assertNoUnboundedReads(log)
            self.assertEqual(ret, small_values.nbytes)
            np.testing.assert_array_equal(np.asarray(target), small_values)
            reads = self.node_read_events(log, node)
            self.assertTrue(reads)
            self.assertLess(sum(event[4] for event in reads), 64 * 1024)
            #
            # entry() is an explicit compatibility helper for one named field;
            # it must not materialize the other (large) payload.
            log = []
            with record_builtin_reads(log):
                entries = reader.entry("small")
            self.assertNoUnboundedReads(log)
            self.assertEqual(len(entries), 1)
            self.assertEqual(len(entries[0]["data"]), small_values.nbytes)
            reads = self.node_read_events(log, node)
            self.assertTrue(reads)
            self.assertLess(sum(event[4] for event in reads), 64 * 1024)
        finally:
            reader.close()
        gc.collect()
        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), ["large", "small"])
                self.assertTrue(reader.has("small"))
                self.assertFalse(reader.has_duplicates())
                _, peak = tracemalloc.get_traced_memory()
            finally:
                reader.close()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        self.assertLess(peak - before, payload_len // 8)

    def test_crc_is_checked_only_when_target_loads(self):
        total = [2, 2, 2, 2]
        root = self.archive_root("crc")
        good_values = np.arange(16, dtype=np.float64).reshape(16, 1) + 1.0
        bad_values = np.arange(16, dtype=np.float64).reshape(16, 1) + 101.0
        writer = q.open_fields(str(root), "w", q.Coordinate([1, 1, 1, 1]))
        try:
            self.assertEqual(
                make_field(total, good_values).save(writer, field_name="good"), 128
            )
            self.assertEqual(
                make_field(total, bad_values).save(writer, field_name="bad"), 128
            )
        finally:
            writer.close()
        node = node_files(root)[0]
        corrupted = bytearray(node.read_bytes())
        corrupted[-1] ^= 0xFF
        node.write_bytes(corrupted)
        node_hash = sha256_bytes(node.read_bytes())
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["good", "bad"])
            self.assertFalse(reader.has_duplicates())
            good_target = q.Field(q.DataType.RealD)
            ret = good_target.load(reader, field_name="good")
            self.assertEqual(ret, 128)
            np.testing.assert_array_equal(np.asarray(good_target), good_values)
            bad_target = q.Field(q.DataType.RealD)
            with self.assertRaisesRegex(
                ValueError, "archive CRC mismatch for field 'bad'"
            ):
                bad_target.load(reader, field_name="bad")
            self.assertFalse(bad_target.initialized)
            with self.assertRaisesRegex(
                ValueError, "archive CRC mismatch for field 'bad'"
            ):
                reader.entry("bad")
        finally:
            reader.close()
        self.assertEqual(q.fields_build_index(str(root)), ["good", "bad"])
        self.assertEqual(sha256_bytes(node.read_bytes()), node_hash)
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["good", "bad"])
            good_target = q.Field(q.DataType.RealD)
            self.assertEqual(good_target.load(reader, field_name="good"), 128)
            np.testing.assert_array_equal(np.asarray(good_target), good_values)
            with self.assertRaisesRegex(
                ValueError, "archive CRC mismatch for field 'bad'"
            ):
                q.Field(q.DataType.RealD).load(reader, field_name="bad")
        finally:
            reader.close()

    def test_append_preserves_prefix_and_avoids_payload_reads(self):
        total = [8, 8, 8, 8]
        root = self.archive_root("append-large")
        n_sites = int(np.prod(total))
        big_values = np.arange(n_sites * 64, dtype=np.float64).reshape(n_sites, 64)
        small_values = np.full((n_sites, 1), 3.5, dtype=np.float64)
        after_values = np.full((n_sites, 1), -9.0, dtype=np.float64)
        writer = q.open_fields(str(root), "w", q.Coordinate([1, 1, 1, 1]))
        try:
            make_field(total, big_values, multiplicity=64).save(
                writer, field_name="large"
            )
            make_field(total, small_values).save(writer, field_name="small")
        finally:
            writer.close()
        node = node_files(root)[0]
        before = node.read_bytes()
        log = []
        with record_builtin_reads(log):
            writer = q.open_fields(str(root), "a")
            try:
                after = make_field(total, after_values)
                ret = after.save(writer, field_name="after")
            finally:
                writer.close()
        self.assertEqual(ret, after_values.nbytes)
        self.assertNoUnboundedReads(log)
        self.assertNoIdxRead(log)
        reads = self.node_read_events(log, node)
        self.assertTrue(reads)
        self.assertEqual(sum(event[4] for event in reads), 116)
        self.assertLess(max(event[4] for event in reads), 256)
        self.assertTrue(node.read_bytes().startswith(before))
        self.assertEqual(index_names(root), ["large", "small", "after"])
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["large", "small", "after"])
            for name, expected in (
                ("large", big_values),
                ("small", small_values),
                ("after", after_values),
            ):
                with self.subTest(field=name):
                    field = q.Field(q.DataType.RealD)
                    ret = field.load(reader, field_name=name)
                    self.assertEqual(ret, expected.nbytes)
                    np.testing.assert_array_equal(np.asarray(field), expected)
        finally:
            reader.close()

    def test_multi_node_tail_repair_drops_only_common_complete_prefix(self):
        total = [2, 2, 2, 2]
        grid = q.Coordinate([1, 1, 1, 2])
        root = self.archive_root("multi-tail")
        values = {}
        writer = q.open_fields(str(root), "w", grid)
        try:
            for name, offset in (("a", 10.0), ("b", 20.0), ("c", 30.0)):
                arr = np.arange(16, dtype=np.float64).reshape(16, 1) + offset
                values[name] = arr
                self.assertEqual(
                    make_field(total, arr).save(writer, field_name=name), 128
                )
        finally:
            writer.close()
        nodes = node_files(root)
        self.assertEqual(len(nodes), 2)
        reader = q.open_fields(str(root), "r")
        try:
            c_records = reader.entry("c")
            b_records = reader.entry("b")
        finally:
            reader.close()
        expected_stops = [record["offset_stop"] for record in b_records]
        node0_bytes = nodes[0].read_bytes()
        nodes[0].write_bytes(node0_bytes[: c_records[0]["offset_stop"] - 12])
        nodes[1].write_bytes(nodes[1].read_bytes() + b"\x01\x00")
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["a", "b", "c"])
        finally:
            reader.close()
        writer = q.open_fields(str(root), "a")
        try:
            self.assertEqual([path.stat().st_size for path in nodes], expected_stops)
            self.assertEqual(index_names(root), ["a", "b"])
            new_values = np.arange(16, dtype=np.float64).reshape(16, 1) + 99.0
            ret = make_field(total, new_values).save(writer, field_name="new")
            self.assertEqual(ret, 128)
        finally:
            writer.close()
        self.assertEqual(index_names(root), ["a", "b", "new"])
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["a", "b", "new"])
            self.assertFalse(reader.has("c"))
            for name, expected in (
                ("a", values["a"]),
                ("b", values["b"]),
                ("new", new_values),
            ):
                with self.subTest(field=name):
                    field = q.Field(q.DataType.RealD)
                    self.assertEqual(field.load(reader, field_name=name), 128)
                    np.testing.assert_array_equal(np.asarray(field), expected)
        finally:
            reader.close()

    def _make_abc_archive(self, name):
        total = [2, 2, 2, 2]
        grid = q.Coordinate([1, 1, 1, 2])
        root = self.archive_root(name)
        values = {}
        writer = q.open_fields(str(root), "w", grid)
        try:
            for field_name, offset in (("a", 10.0), ("b", 20.0), ("c", 30.0)):
                values[field_name] = (
                    np.arange(16, dtype=np.float64).reshape(16, 1) + offset
                )
                self.assertEqual(
                    make_field(total, values[field_name]).save(
                        writer, field_name=field_name
                    ),
                    128,
                )
        finally:
            writer.close()
        nodes = node_files(root)
        self.assertEqual(len(nodes), 2)
        reader = q.open_fields(str(root), "r")
        try:
            c_records = reader.entry("c")
            b_records = reader.entry("b")
        finally:
            reader.close()
        return root, nodes, values, c_records, b_records

    def _check_append_repair(
        self,
        root,
        nodes,
        values,
        original_node_bytes,
        expected_stops,
        retained,
        *,
        dropped=(),
        error_pattern,
    ):
        with self.assertRaisesRegex(ValueError, error_pattern):
            q.open_fields(str(root), "r")
        writer = q.open_fields(str(root), "a")
        try:
            self.assertEqual(list(writer.list()), list(retained))
            self.assertEqual(
                [node.stat().st_size for node in nodes], list(expected_stops)
            )
            self.assertEqual(index_names(root), list(retained))
            for id_node, node in enumerate(nodes):
                self.assertEqual(
                    node.read_bytes(),
                    original_node_bytes[id_node][: expected_stops[id_node]],
                )
            for name in dropped:
                self.assertFalse(writer.has(name))
            new_values = np.arange(16, dtype=np.float64).reshape(16, 1) + 128.0
            self.assertEqual(
                make_field([2, 2, 2, 2], new_values).save(writer, field_name="new"),
                128,
            )
        finally:
            writer.close()
        for id_node, node in enumerate(nodes):
            self.assertTrue(
                node.read_bytes().startswith(
                    original_node_bytes[id_node][: expected_stops[id_node]]
                )
            )
        self.assertEqual(index_names(root), list(retained) + ["new"])
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), list(retained) + ["new"])
            for name in list(retained) + ["new"]:
                with self.subTest(field=name):
                    expected = new_values if name == "new" else values[name]
                    field = q.Field(q.DataType.RealD)
                    self.assertEqual(field.load(reader, field_name=name), 128)
                    np.testing.assert_array_equal(np.asarray(field), expected)
            for name in dropped:
                self.assertFalse(reader.has(name))
        finally:
            reader.close()

    def test_append_repair_missing_record_on_either_node(self):
        for label, cut_node in (("node1", 1), ("node0", 0)):
            with self.subTest(missing_node=label):
                root, nodes, values, c_records, b_records = self._make_abc_archive(
                    f"missing-c-{label}"
                )
                originals = [node.read_bytes() for node in nodes]
                nodes[cut_node].write_bytes(
                    originals[cut_node][: c_records[cut_node]["offset_start"]]
                )
                b_stops = [record["offset_stop"] for record in b_records]
                self._check_append_repair(
                    root,
                    nodes,
                    values,
                    originals,
                    b_stops,
                    ["a", "b"],
                    dropped=("c",),
                    error_pattern="has no record on node",
                )

    def test_append_repair_partial_header_tail(self):
        root, nodes, values, c_records, b_records = self._make_abc_archive(
            "partial-c-header"
        )
        originals = [node.read_bytes() for node in nodes]
        nodes[1].write_bytes(originals[1][: c_records[1]["offset_start"] + 2])
        b_stops = [record["offset_stop"] for record in b_records]
        self._check_append_repair(
            root,
            nodes,
            values,
            originals,
            b_stops,
            ["a", "b"],
            dropped=("c",),
            error_pattern="has no record on node",
        )

    def test_append_repair_node_list_mismatch_drops_inconsistent_tail(self):
        root, nodes, values, c_records, b_records = self._make_abc_archive(
            "node-list-mismatch"
        )
        originals = [node.read_bytes() for node in nodes]
        # Rename node 1's "c" record to "d" without changing its length or
        # header CRC, so the two node record lists disagree at the last slot.
        mutated = bytearray(originals[1])
        mutated[c_records[1]["offset_start"] + 4] = ord("d")
        nodes[1].write_bytes(bytes(mutated))
        b_stops = [record["offset_stop"] for record in b_records]
        self._check_append_repair(
            root,
            nodes,
            values,
            originals,
            b_stops,
            ["a", "b"],
            dropped=("c", "d"),
            error_pattern="has no record on node",
        )

    def test_append_repair_garbage_tail_keeps_complete_prefix(self):
        root, nodes, values, c_records, _b_records = self._make_abc_archive(
            "garbage-tail"
        )
        originals = [node.read_bytes() for node in nodes]
        nodes[1].write_bytes(originals[1] + b"GARBAGE" * 4)
        c_stops = [record["offset_stop"] for record in c_records]
        self._check_append_repair(
            root,
            nodes,
            values,
            originals,
            c_stops,
            ["a", "b", "c"],
            dropped=("d",),
            error_pattern="malformed archive tag",
        )

    def test_fields_build_index_preserves_custom_index_order(self):
        total = [2, 2, 2, 2]
        grid = q.Coordinate([1, 1, 1, 2])
        root = self.archive_root("index-order")
        values = {}
        writer = q.open_fields(str(root), "w", grid)
        try:
            for field_name, offset in (("a", 10.0), ("b", 20.0)):
                values[field_name] = (
                    np.arange(16, dtype=np.float64).reshape(16, 1) + offset
                )
                make_field(total, values[field_name]).save(
                    writer, field_name=field_name
                )
        finally:
            writer.close()
        nodes = node_files(root)
        node_bytes = [node.read_bytes() for node in nodes]
        original_payloads = index_payloads(root)
        self.assertEqual(index_names(root), ["a", "b"])
        with qar.QarWriter(str(root / "index.qar")) as index_writer:
            for i, payload in enumerate(reversed(original_payloads)):
                index_writer.write_segment(str(i), b"", payload)
        self.assertEqual(index_names(root), ["b", "a"])
        reader = q.open_fields(str(root), "r")
        try:
            expected_order = reader.list()
        finally:
            reader.close()
        self.assertEqual(expected_order, ["b", "a"])
        returned = q.fields_build_index(str(root))
        self.assertEqual(returned, expected_order)
        self.assertEqual(index_names(root), ["b", "a"])
        self.assertEqual([node.read_bytes() for node in nodes], node_bytes)
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), returned)
            for name, expected in values.items():
                with self.subTest(field=name):
                    field = q.Field(q.DataType.RealD)
                    self.assertEqual(field.load(reader, field_name=name), 128)
                    np.testing.assert_array_equal(np.asarray(field), expected)
        finally:
            reader.close()
        # A shorter stale index must also round-trip reader order, appending
        # the physically scanned fields after the surviving indexed names.
        payloads = index_payloads(root)
        self.assertEqual(index_names(root), ["b", "a"])
        with qar.QarWriter(str(root / "index.qar")) as index_writer:
            index_writer.write_segment("0", b"", payloads[0])
        self.assertEqual(index_names(root), ["b"])
        reader = q.open_fields(str(root), "r")
        try:
            stale_order = reader.list()
        finally:
            reader.close()
        self.assertEqual(stale_order, ["b", "a"])
        self.assertEqual(q.fields_build_index(str(root)), stale_order)
        self.assertEqual(index_names(root), stale_order)
        self.assertEqual([node.read_bytes() for node in nodes], node_bytes)
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), stale_order)
        finally:
            reader.close()

    def test_fields_build_index_is_index_only_and_preserves_duplicates(self):
        total = [2, 2, 2, 2]
        root = self.archive_root("index-only")
        alpha_first = np.full((16, 1), 10.0, dtype=np.float64)
        beta_values = np.full((16, 1), 20.0, dtype=np.float64)
        alpha_second = np.full((16, 1), 30.0, dtype=np.float64)
        writer = q.open_fields(str(root), "w", q.Coordinate([1, 1, 1, 1]))
        try:
            make_field(total, alpha_first).save(writer, field_name="alpha")
            make_field(total, beta_values).save(writer, field_name="beta")
            make_field(total, alpha_second).save(writer, field_name="alpha")
        finally:
            writer.close()
        original_index = index_file_bytes(root)
        self.assertIn("index.qar", original_index)
        self.assertIn("index.qar.idx", original_index)
        node = node_files(root)[0]
        node_hash = sha256_bytes(node.read_bytes())
        self.assertEqual(index_names(root), ["alpha", "beta", "alpha"])
        (root / "index.qar").write_bytes(b"BROKEN INDEX")
        (root / "index.qar.idx").write_bytes(b"BROKEN IDX")
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["alpha", "beta"])
            self.assertTrue(reader.has_duplicates())
            target = q.Field(q.DataType.RealD)
            self.assertEqual(reader.read("alpha", target), 128)
            np.testing.assert_array_equal(np.asarray(target), alpha_first)
        finally:
            reader.close()
        self.assertEqual(q.fields_build_index(str(root)), ["alpha", "beta"])
        self.assertEqual(sha256_bytes(node.read_bytes()), node_hash)
        self.assertEqual(index_file_bytes(root), original_index)
        self.assertTrue(q.fields_has_duplicates(str(root)))
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["alpha", "beta"])
            self.assertTrue(reader.has_duplicates())
            field = q.Field(q.DataType.RealD)
            self.assertEqual(field.load(reader, field_name="alpha"), 128)
            np.testing.assert_array_equal(np.asarray(field), alpha_first)
        finally:
            reader.close()

    def test_multi_volume_index_roundtrip_corruption_and_append(self):
        old_limit = q.get_qar_multi_vol_max_size()
        try:
            q.set_qar_multi_vol_max_size(120)
            total = [2, 2, 2, 2]
            root = self.archive_root("multi-volume")
            names = [f"field_{i:02d}" for i in range(6)]
            values = {
                name: np.arange(16, dtype=np.float64).reshape(16, 1) + 100.0 * i
                for i, name in enumerate(names)
            }
            writer = q.open_fields(str(root), "w", q.Coordinate([1, 1, 1, 1]))
            try:
                for name in names:
                    make_field(total, values[name]).save(writer, field_name=name)
            finally:
                writer.close()
            self.assertTrue((root / "index.qar").is_file())
            self.assertTrue((root / "index.qar.v1").is_file())
            self.assertTrue((root / "index.qar.v2").is_file())
            original_index = index_file_bytes(root)
            node = node_files(root)[0]
            node_hash = sha256_bytes(node.read_bytes())
            self.assertEqual(index_names(root), names)
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), names)
                for name in names:
                    with self.subTest(field=name):
                        field = q.Field(q.DataType.RealD)
                        self.assertEqual(field.load(reader, field_name=name), 128)
                        np.testing.assert_array_equal(np.asarray(field), values[name])
            finally:
                reader.close()
            (root / "index.qar.idx").write_bytes(b"broken idx")
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), names)
                field = q.Field(q.DataType.RealD)
                self.assertEqual(field.load(reader, field_name="field_03"), 128)
                np.testing.assert_array_equal(np.asarray(field), values["field_03"])
            finally:
                reader.close()
            (root / "index.qar").write_bytes(b"broken base")
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), names)
                field = q.Field(q.DataType.RealD)
                self.assertEqual(field.load(reader, field_name="field_00"), 128)
                np.testing.assert_array_equal(np.asarray(field), values["field_00"])
            finally:
                reader.close()
            (root / "index.qar").unlink()
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), names)
                field = q.Field(q.DataType.RealD)
                self.assertEqual(field.load(reader, field_name="field_05"), 128)
                np.testing.assert_array_equal(np.asarray(field), values["field_05"])
            finally:
                reader.close()
            self.assertEqual(q.fields_build_index(str(root)), names)
            self.assertEqual(index_file_bytes(root), original_index)
            self.assertEqual(sha256_bytes(node.read_bytes()), node_hash)
            new_name = "field_06"
            new_values = np.full((16, 1), 700.0, dtype=np.float64)
            node_before_append = node.read_bytes()
            writer = q.open_fields(str(root), "a")
            try:
                make_field(total, new_values).save(writer, field_name=new_name)
            finally:
                writer.close()
            self.assertEqual(index_names(root), names + [new_name])
            self.assertTrue((root / "index.qar.v1").is_file())
            self.assertTrue(node.read_bytes().startswith(node_before_append))
            reader = q.open_fields(str(root), "r")
            try:
                self.assertEqual(reader.list(), names + [new_name])
                field = q.Field(q.DataType.RealD)
                self.assertEqual(field.load(reader, field_name=new_name), 128)
                np.testing.assert_array_equal(np.asarray(field), new_values)
                field = q.Field(q.DataType.RealD)
                self.assertEqual(field.load(reader, field_name="field_00"), 128)
                np.testing.assert_array_equal(np.asarray(field), values["field_00"])
            finally:
                reader.close()
        finally:
            q.set_qar_multi_vol_max_size(old_limit)

    def test_empty_archive_wrappers_and_append(self):
        root = self.archive_root("empty")
        writer = q.save_fields(str(root), q.Coordinate([1, 1, 1, 1]))
        try:
            self.assertTrue((root / "geon-info.txt").is_file())
            nodes = node_files(root)
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].stat().st_size, 0)
            self.assertIs(writer.flush(), writer)
        finally:
            writer.close()
        writer.close()
        self.assertEqual(q.list_fields(str(root)), [])
        self.assertFalse(q.fields_has_duplicates(str(root)))
        self.assertEqual(q.fields_build_index(str(root)), [])
        reader = q.load_fields(str(root))
        try:
            self.assertEqual(reader.list(), [])
            self.assertFalse(reader.has("missing"))
            self.assertFalse(reader.is_sparse_field("missing"))
            self.assertFalse(reader.has_duplicates())
            with self.assertRaisesRegex(
                ValueError, "archive has no field named 'missing'"
            ):
                q.Field(q.DataType.RealD).load(reader, field_name="missing")
        finally:
            reader.close()
        values = np.arange(16, dtype=np.float64).reshape(16, 1)
        writer = q.open_fields(str(root), "a")
        try:
            self.assertEqual(
                make_field([2, 2, 2, 2], values).save(writer, field_name="first"),
                128,
            )
        finally:
            writer.close()
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.list(), ["first"])
            field = q.Field(q.DataType.RealD)
            self.assertEqual(field.load(reader, field_name="first"), 128)
            np.testing.assert_array_equal(np.asarray(field), values)
        finally:
            reader.close()

    def test_append_semantics_and_node_file_validation(self):
        total = [2, 2, 2, 2]
        grid = q.Coordinate([1, 1, 1, 2])
        root = self.archive_root("append-new")
        values = np.arange(16, dtype=np.float64).reshape(16, 1) + 1.0
        writer = q.open_fields(str(root), "a", grid)
        try:
            self.assertEqual(
                make_field(total, values).save(writer, field_name="f"), 128
            )
        finally:
            writer.close()
        self.assertEqual(len(node_files(root)), 2)
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.new_size_node.to_list(), grid.to_list())
            self.assertEqual(reader.list(), ["f"])
            field = q.Field(q.DataType.RealD)
            self.assertEqual(field.load(reader, field_name="f"), 128)
            np.testing.assert_array_equal(np.asarray(field), values)
        finally:
            reader.close()
        values2 = np.arange(16, dtype=np.float64).reshape(16, 1) + 50.0
        writer = q.open_fields(str(root), "a", q.Coordinate([1, 1, 1, 1]))
        try:
            self.assertEqual(writer.new_size_node.to_list(), grid.to_list())
            self.assertEqual(
                make_field(total, values2).save(writer, field_name="f2"), 128
            )
        finally:
            writer.close()
        self.assertEqual(len(node_files(root)), 2)
        reader = q.open_fields(str(root), "r")
        try:
            self.assertEqual(reader.new_size_node.to_list(), grid.to_list())
            self.assertEqual(reader.list(), ["f", "f2"])
            for name, expected in (("f", values), ("f2", values2)):
                with self.subTest(field=name):
                    field = q.Field(q.DataType.RealD)
                    self.assertEqual(field.load(reader, field_name=name), 128)
                    np.testing.assert_array_equal(np.asarray(field), expected)
        finally:
            reader.close()
        broken = self.archive_root("append-missing-node")
        writer = q.open_fields(str(broken), "w", grid)
        try:
            self.assertEqual(
                make_field(total, values).save(writer, field_name="f"), 128
            )
        finally:
            writer.close()
        nodes = node_files(broken)
        self.assertEqual(len(nodes), 2)
        nodes[-1].unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing archive data file"):
            q.open_fields(str(broken), "a")

    def test_public_api_grid_sparse_entry_and_read_raw(self):
        total = [2, 2, 2, 2]
        grid = [2, 1, 1, 2]
        root = self.archive_root("grid-api")
        dense_values = np.arange(16, dtype=np.float64).reshape(16, 1) + 0.5
        sparse_values = np.array([[11.0], [22.0], [33.0]], dtype=np.float64)
        sparse_field, fsel = make_selected_field(
            total,
            [[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]],
            sparse_values,
        )
        empty_field, _empty_fsel = make_empty_selected_field(total)
        writer = q.open_fields(str(root), "w", q.Coordinate(grid))
        try:
            self.assertEqual(
                make_field(total, dense_values).save(writer, field_name="dense"),
                128,
            )
            self.assertEqual(sparse_field.save(writer, field_name="sparse"), 28)
            self.assertEqual(empty_field.save(writer, field_name="empty"), 4)
        finally:
            writer.close()
        self.assertEqual(q.list_fields(str(root)), ["dense", "sparse", "empty"])
        self.assertFalse(q.fields_has_duplicates(str(root)))
        reader = q.load_fields(str(root))
        try:
            self.assertEqual(reader.list(), ["dense", "sparse", "empty"])
            self.assertTrue(reader.has("sparse"))
            self.assertFalse(reader.has("missing"))
            self.assertFalse(reader.is_sparse_field("dense"))
            self.assertTrue(reader.is_sparse_field("sparse"))
            self.assertTrue(reader.is_sparse_field("empty"))
            self.assertFalse(reader.has_duplicates())
            self.assertEqual(reader.new_size_node.to_list(), grid)
            dense_entries = reader.entry("dense")
            self.assertEqual(len(dense_entries), 4)
            expected_keys = {
                "name",
                "crc",
                "total_site",
                "num_procs",
                "sparse",
                "data_len",
                "data",
                "offset_start",
                "offset_stop",
                "truncated",
                "raw",
            }
            for record in dense_entries:
                self.assertEqual(set(record), expected_keys)
                self.assertEqual(record["name"], "dense")
                self.assertFalse(record["sparse"])
                self.assertEqual(record["total_site"], tuple(total))
                self.assertEqual(record["num_procs"], tuple(grid))
                self.assertEqual(record["data_len"], len(record["data"]))
                self.assertEqual(
                    record["offset_stop"] - record["offset_start"],
                    len(record["raw"]),
                )
                self.assertFalse(record["truncated"])
            sparse_entries = reader.entry("sparse")
            self.assertEqual(sum(len(record["data"]) for record in sparse_entries), 28)
            full = q.Field(q.DataType.RealD)
            ret = full.load(reader, field_name="sparse")
            self.assertEqual(ret, 28)
            expected = np.zeros((16, 1), dtype=np.float64)
            for row, index in enumerate(fsel.indices):
                expected[int(index), 0] = sparse_values[row, 0]
            np.testing.assert_array_equal(np.asarray(full), expected)
            recovered = q.SelectedField(q.DataType.RealD, fsel=None)
            self.assertEqual(recovered.load(reader, field_name="sparse"), 28)
            np.testing.assert_array_equal(np.asarray(recovered), sparse_values)
            with self.assertRaisesRegex(ValueError, "no selected points"):
                q.Field(q.DataType.RealD).load(reader, field_name="empty")
            target = q.Field(q.DataType.RealD)
            self.assertEqual(reader.read("dense", target), 128)
            np.testing.assert_array_equal(np.asarray(target), dense_values)
            raw_dense = reader.read_raw("dense")
            self.assertIsInstance(raw_dense, q.Field)
            self.assertEqual(raw_dense.dtype, q.DataType.Char)
            self.assertEqual(
                np.asarray(raw_dense).tobytes(),
                dense_values.astype("<f8").tobytes(),
            )
            raw_sparse = reader.read_raw("sparse")
            self.assertIsInstance(raw_sparse, q.SelectedField)
            self.assertEqual(raw_sparse.dtype, q.DataType.Char)
            self.assertEqual(
                np.asarray(raw_sparse).tobytes(),
                sparse_values.astype("<f8").tobytes(),
            )
            self.assertIsNone(reader.read_raw("missing"))
        finally:
            reader.close()

class FrozenQlatArchiveTest(_ArchiveStreamingTest):
    def test_frozen_qlat_multi_volume_archive_is_readable(self):
        self.assertTrue((FROZEN_ARCHIVE / "index.qar").is_file())
        self.assertTrue((FROZEN_ARCHIVE / "index.qar.v1").is_file())
        self.assertTrue((FROZEN_ARCHIVE / "index.qar.v2").is_file())
        reader = q.open_fields(str(FROZEN_ARCHIVE), "r")
        try:
            self.assertEqual(reader.list(), FROZEN_FIELDS)
            self.assertFalse(reader.has_duplicates())
            for i, name in enumerate(FROZEN_FIELDS):
                with self.subTest(field=name):
                    self.assertFalse(reader.is_sparse_field(name))
                    field = q.Field(q.DataType.RealD)
                    ret = field.load(
                        reader,
                        field_name=name,
                        precision="double",
                        endian="auto",
                    )
                    self.assertEqual(ret, 128)
                    expected = (
                        np.arange(16, dtype=np.float64).reshape(16, 1) + 100.0 * i
                    )
                    np.testing.assert_array_equal(np.asarray(field), expected)
            with qar.read_qar(
                str(FROZEN_ARCHIVE / "index.qar"), use_index=False
            ) as index_reader:
                segments = list(index_reader.iter_segments())
                self.assertEqual(len(segments), 5)
                self.assertEqual(
                    [segment.name for segment in segments],
                    [str(i).encode("ascii") for i in range(5)],
                )
                payloads = [
                    index_reader.read_payload(segment).decode("utf-8")
                    for segment in segments
                ]
                self.assertEqual(
                    [payload.split("\n")[1] for payload in payloads],
                    FROZEN_FIELDS,
                )
        finally:
            reader.close()
        copy_root = self.archive_root("frozen-copy")
        shutil.copytree(FROZEN_ARCHIVE, copy_root)
        (copy_root / "index.qar.idx").write_bytes(b"garbage idx")
        reader = q.open_fields(str(copy_root), "r")
        try:
            self.assertEqual(reader.list(), FROZEN_FIELDS)
            field = q.Field(q.DataType.RealD)
            ret = field.load(
                reader,
                field_name="field_04",
                precision="double",
                endian="auto",
            )
            self.assertEqual(ret, 128)
            expected = np.arange(16, dtype=np.float64).reshape(16, 1) + 400.0
            np.testing.assert_array_equal(np.asarray(field), expected)
        finally:
            reader.close()
