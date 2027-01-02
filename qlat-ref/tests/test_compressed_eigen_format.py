"""
Frozen compressed-eigen archive format tests for :mod:`qlat_ref`.\n
The archives under ``tests/fixtures/compressed-eigen`` were hand-built from
``docs/qlat/formats/compressed-eigen.md`` and verified with the prebuilt qlat
oracle (see the fixture README).  The tests are qlat-free at runtime: they
import only :mod:`qlat_ref.compressed_eigen` and the standard library, never
``qlat``, and they never regenerate or modify a fixture.
"""

import os
import shutil
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import qlat_ref
from qlat_ref import compressed_eigen
from qlat_ref.base import Coordinate
from qlat_ref.compressed_eigen import (
    CompressedEigenSystemData,
    check_compressed_eigen_vectors,
    eigen_system_repartition,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "compressed-eigen"

def read_tree(root):
    """Return ``{relative posix path: bytes}`` for every file under ``root``."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(Path(root).rglob("*"))
        if path.is_file()
    }

def entry_names(root):
    """Return the sorted entry names directly under ``root``."""
    return sorted(path.name for path in Path(root).iterdir())

def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

def replace_metadata_line(root, key, value):
    """Replace the first canonical ``key = ...`` line in metadata.txt."""
    path = Path(root) / "metadata.txt"
    lines = path.read_text("ascii").splitlines(keepends=True)
    prefix = key + " = "
    replaced = 0
    out = []
    for line in lines:
        if line.startswith(prefix):
            out.append(f"{prefix}{value}\n")
            replaced += 1
        else:
            out.append(line)
    if replaced != 1:
        raise AssertionError("metadata key %r appeared %d times" % (key, replaced))
    path.write_bytes("".join(out).encode("ascii"))

def remove_metadata_line(root, key):
    """Remove the canonical ``key = ...`` line from metadata.txt."""
    path = Path(root) / "metadata.txt"
    lines = path.read_text("ascii").splitlines(keepends=True)
    prefix = key + " = "
    out = [line for line in lines if not line.startswith(prefix)]
    if len(out) != len(lines) - 1:
        raise AssertionError(f"metadata key {key!r} did not appear exactly once")
    path.write_bytes("".join(out).encode("ascii"))

class _CompressedEigenCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-compressed-eigen-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self._case_counter = 0

    def copy_fixture(self, name, dest=None):
        dest = self.tmp / (dest or ("archive-" + name))
        shutil.copytree(FIXTURES / name, dest)
        return dest

    def mutated_fixture(self, mutate, name="minimal"):
        self._case_counter += 1
        root = self.tmp / ("mutated-%d" % self._case_counter)
        shutil.copytree(FIXTURES / name, root)
        mutate(root)
        return root

    def assert_metadata_error(self, root):
        with self.assertRaises(ValueError) as ctx:
            CompressedEigenSystemData().load(root)
        self.assertTrue(
            str(ctx.exception).startswith("malformed compressed-eigen metadata:"),
            str(ctx.exception),
        )
        return ctx.exception

    def assert_eigen_error(self, root):
        with self.assertRaises(ValueError) as ctx:
            CompressedEigenSystemData().load(root)
        self.assertTrue(
            str(ctx.exception).startswith("malformed compressed-eigen eigen-values:"),
            str(ctx.exception),
        )
        return ctx.exception

class TestFixtureRoundTrip(_CompressedEigenCase):
    def test_minimal_metadata_attributes_and_readonly_access(self):
        obj = CompressedEigenSystemData()
        self.assertIs(obj.load(FIXTURES / "minimal"), obj)
        payload = (FIXTURES / "minimal" / "00" / "0000000000.compressed").read_bytes()
        self.assertEqual(len(payload), 776)
        self.assertEqual(obj.node_site, (2, 2, 2, 2))
        self.assertEqual(obj.block_site, (2, 2, 2, 2))
        self.assertEqual(obj.ls, 1)
        self.assertEqual(obj.node_block, (1, 1, 1, 1))
        self.assertEqual(obj.neig, 1)
        self.assertEqual(obj.nkeep, 1)
        self.assertEqual(obj.nkeep_single, 1)
        self.assertEqual(obj.nkeep_fp16, 0)
        self.assertEqual(obj.blocks, 1)
        self.assertEqual(obj.fp16_coef_exp_share_floats, 24)
        self.assertEqual(obj.total_site, (2, 2, 2, 2))
        self.assertEqual(obj.total_node, 1)
        expected_crc = zlib.crc32(payload) & 0xFFFFFFFF
        self.assertEqual(obj.crc32, (expected_crc,))
        self.assertEqual(obj.eigen_values, (1.0,))
        self.assertEqual(
            dict(obj.metadata),
            {
                "node_site": (2, 2, 2, 2),
                "block_site": (2, 2, 2, 2),
                "ls": 1,
                "node_block": (1, 1, 1, 1),
                "neig": 1,
                "nkeep": 1,
                "nkeep_single": 1,
                "nkeep_fp16": 0,
                "blocks": 1,
                "fp16_coef_exp_share_floats": 24,
                "total_site": (2, 2, 2, 2),
                "total_node": 1,
                "crc32": (expected_crc,),
            },
        )
        with self.assertRaises(TypeError):
            obj.metadata["neig"] = 2
        for name, value in (
            ("metadata", {}),
            ("eigen_values", (2.0,)),
            ("node_site", (4, 4, 4, 4)),
            ("neig", 2),
        ):
            with self.subTest(attribute=name):
                with self.assertRaises(AttributeError):
                    setattr(obj, name, value)

    def test_uninitialized_handle_accessors_and_save(self):
        obj = CompressedEigenSystemData()
        for name in (
            "metadata",
            "eigen_values",
            "node_site",
            "block_site",
            "ls",
            "node_block",
            "neig",
            "nkeep",
            "nkeep_single",
            "nkeep_fp16",
            "blocks",
            "fp16_coef_exp_share_floats",
            "total_site",
            "total_node",
            "crc32",
        ):
            with self.subTest(attribute=name):
                with self.assertRaisesRegex(ValueError, "not initialized"):
                    getattr(obj, name)
        target = self.tmp / "never-created"
        with self.assertRaisesRegex(ValueError, "not initialized"):
            obj.save(target)
        self.assertFalse(target.exists())
        # Path validity is checked before initialization, as in qlat's save.
        with self.assertRaises(TypeError):
            obj.save(17)
        with self.assertRaisesRegex(ValueError, "path"):
            obj.save("")
        with self.assertRaisesRegex(ValueError, "path"):
            obj.save("bad\x00path")

    def test_minimal_round_trip_byte_identical(self):
        source = FIXTURES / "minimal"
        obj = CompressedEigenSystemData()
        self.assertIs(obj.load(source), obj)
        first = self.tmp / "first"
        self.assertIsNone(obj.save(first))
        self.assertEqual(read_tree(first), read_tree(source))
        self.assertEqual(
            set(read_tree(first)),
            {
                "metadata.txt",
                "eigen-values.txt",
                "00/0000000000.compressed",
            },
        )
        second_obj = CompressedEigenSystemData().load(first)
        second = self.tmp / "second"
        second_obj.save(second)
        self.assertEqual(read_tree(second), read_tree(first))
        self.assertEqual(list(self.tmp.rglob("*.partial")), [])

    def test_multi_node_multi_block_round_trip(self):
        source = FIXTURES / "multi"
        obj = CompressedEigenSystemData().load(source)
        self.assertEqual(obj.node_site, (4, 2, 2, 2))
        self.assertEqual(obj.block_site, (2, 2, 2, 2))
        self.assertEqual(obj.node_block, (2, 1, 1, 1))
        self.assertEqual(obj.ls, 1)
        self.assertEqual(obj.neig, 2)
        self.assertEqual(obj.nkeep, 2)
        self.assertEqual(obj.nkeep_single, 1)
        self.assertEqual(obj.nkeep_fp16, 1)
        self.assertEqual(obj.blocks, 2)
        self.assertEqual(obj.fp16_coef_exp_share_floats, 2)
        self.assertEqual(obj.total_site, (4, 2, 2, 4))
        self.assertEqual(obj.total_node, 2)
        self.assertEqual(obj.eigen_values, (1.0, 2.5))
        self.assertEqual(len(obj.crc32), 2)
        node0 = (source / "00" / "0000000000.compressed").read_bytes()
        node1 = (source / "01" / "0000000001.compressed").read_bytes()
        self.assertEqual(len(node0), 2392)
        self.assertEqual(len(node1), 2392)
        self.assertEqual(
            obj.crc32,
            (
                zlib.crc32(node0) & 0xFFFFFFFF,
                zlib.crc32(node1) & 0xFFFFFFFF,
            ),
        )
        out = self.tmp / "out"
        obj.save(out)
        self.assertEqual(read_tree(out), read_tree(source))
        self.assertEqual(
            set(read_tree(out)),
            {
                "metadata.txt",
                "eigen-values.txt",
                "00/0000000000.compressed",
                "01/0000000001.compressed",
            },
        )

    def test_legacy_no_gs_loads_and_saves_canonical(self):
        legacy = FIXTURES / "legacy-no-gs"
        obj = CompressedEigenSystemData().load(legacy)
        self.assertEqual(obj.total_site, (2, 2, 2, 2))
        self.assertEqual(obj.total_node, 1)
        self.assertEqual(obj.eigen_values, (1.0,))
        out = self.tmp / "canonical"
        obj.save(out)
        # Saving writes the canonical metadata, including the optional gs lines.
        self.assertEqual(read_tree(out), read_tree(FIXTURES / "minimal"))
        self.assertNotIn(b"gs[0]", (legacy / "metadata.txt").read_bytes())
        self.assertIn(b"gs[0]", (out / "metadata.txt").read_bytes())

    def test_tolerant_valid_spellings_are_canonicalized_on_save(self):
        cases = {
            "crlf-and-unknown-lines": (
                lambda root: (
                    (root / "metadata.txt").write_bytes(
                        b"s[0] = 2\r\n"
                        b"# a comment without the key separator\r\n"
                        b"s[1] = 2\r\n"
                        b"s[2] = 2\r\n"
                        b"s[3] = 2\r\n"
                        b"s[4] = 1\r\n"
                        b"b[0] = 2\r\n"
                        b"b[1] = 2\r\n"
                        b"b[2] = 2\r\n"
                        b"b[3] = 2\r\n"
                        b"b[4] = 1\r\n"
                        b"nb[0] = 1\r\n"
                        b"nb[1] = 1\r\n"
                        b"nb[2] = 1\r\n"
                        b"nb[3] = 1\r\n"
                        b"nb[4] = 1\r\n"
                        b"unknown = ignored\r\n"
                        b"neig = 1\r\n"
                        b"nkeep = 1\r\n"
                        b"nkeep_single = 1\r\n"
                        b"blocks = 1\r\n"
                        b"FP16_COEF_EXP_SHARE_FLOATS = 24\r\n"
                        b"crc32[0] = "
                        + (
                            "%08x"
                            % (
                                zlib.crc32(
                                    (root / "00" / "0000000000.compressed").read_bytes()
                                )
                                & 0xFFFFFFFF
                            )
                        ).encode("ascii")
                        + b"\r\n"
                        b"gs[0] = 2\r\n"
                        b"gs[1] = 2\r\n"
                        b"gs[2] = 2\r\n"
                        b"gs[3] = 2\r\n"
                        b"gs[4] = 1\r\n"
                    ),
                    (root / "eigen-values.txt").write_bytes(b" 1\n\t+1.0\t\n"),
                )
            ),
            "missing-metadata-final-newline": (
                lambda root: (
                    (root / "metadata.txt").write_bytes(
                        (root / "metadata.txt").read_bytes()[:-1]
                    ),
                    (root / "eigen-values.txt").write_bytes(b"1\n1\n"),
                )
            ),
        }
        for label, mutate in cases.items():
            with self.subTest(case=label):
                source = self.mutated_fixture(mutate)
                obj = CompressedEigenSystemData().load(source)
                out = self.tmp / ("canonical-" + label)
                obj.save(out)
                self.assertEqual(read_tree(out), read_tree(FIXTURES / "minimal"))

    def test_duplicate_metadata_key_first_occurrence_wins(self):
        # qlat's key-based reader takes the first occurrence; a duplicate with
        # a different later value is ignored.
        good = self.mutated_fixture(
            lambda root: (root / "metadata.txt").write_bytes(
                (root / "metadata.txt").read_bytes() + b"s[0] = 9\n"
            )
        )
        obj = CompressedEigenSystemData().load(good)
        self.assertEqual(obj.node_site, (2, 2, 2, 2))
        out = self.tmp / "out"
        obj.save(out)
        self.assertEqual(read_tree(out), read_tree(FIXTURES / "minimal"))
        bad = self.mutated_fixture(
            lambda root: (root / "metadata.txt").write_bytes(
                b"s[0] = 9\n" + (root / "metadata.txt").read_bytes()
            )
        )
        self.assert_metadata_error(bad)

class TestPathsAndSave(_CompressedEigenCase):
    def test_accepts_str_bytes_and_pathlike_paths(self):
        class StrPathLike:
            def __init__(self, value):
                self._value = value
            #
            def __fspath__(self):
                return self._value
        #
        class BytesPathLike:
            def __init__(self, value):
                self._value = os.fsencode(value)
            #
            def __fspath__(self):
                return self._value
        #
        source = FIXTURES / "minimal"
        expected = read_tree(source)
        loaders = {
            "str": lambda: str(source),
            "bytes": lambda: os.fsencode(str(source)),
            "pathlib": lambda: source,
            "str-pathlike": lambda: StrPathLike(str(source)),
            "bytes-pathlike": lambda: BytesPathLike(str(source)),
        }
        for label, make_path in loaders.items():
            with self.subTest(load_path=label):
                obj = CompressedEigenSystemData()
                self.assertIs(obj.load(make_path()), obj)
                out = self.tmp / ("out-load-" + label)
                obj.save(out)
                self.assertEqual(read_tree(out), expected)
        out = self.tmp / "out-types"
        obj = CompressedEigenSystemData().load(source)
        savers = {
            "str": lambda path: str(path),
            "bytes": lambda path: os.fsencode(str(path)),
            "pathlib": lambda path: path,
            "str-pathlike": lambda path: StrPathLike(str(path)),
            "bytes-pathlike": lambda path: BytesPathLike(str(path)),
        }
        for label, make_path in savers.items():
            out = self.tmp / ("out-save-" + label)
            with self.subTest(save_path=label):
                self.assertIsNone(obj.save(make_path(out)))
                self.assertEqual(read_tree(out), expected)

    def test_rejects_invalid_paths(self):
        obj = CompressedEigenSystemData().load(FIXTURES / "minimal")
        #
        class BadPathLike:
            def __fspath__(self):
                return 17
        #
        bad_types = [None, 17, ["path"], object(), BadPathLike()]
        for value in bad_types:
            for operation in (obj.load, obj.save):
                with self.subTest(value=repr(value), operation=operation.__name__):
                    with self.assertRaises(TypeError):
                        operation(value)
        empty_or_nul = [
            ("empty-str", "", ValueError),
            ("empty-bytes", b"", ValueError),
            ("nul-str", "path\x00name", ValueError),
            ("nul-bytes", b"path\x00name", ValueError),
        ]
        for label, value, expected_error in empty_or_nul:
            for operation in (obj.load, obj.save):
                with self.subTest(case=label, operation=operation.__name__):
                    with self.assertRaises(expected_error):
                        operation(value)

    def test_save_only_creates_needed_node_directories(self):
        dest = self.tmp / "dest"
        dest.mkdir()
        (dest / "junk.txt").write_bytes(b"keep me")
        (dest / "99").mkdir()
        (dest / "99" / "stale.compressed").write_bytes(b"stale")
        obj = CompressedEigenSystemData().load(FIXTURES / "minimal")
        obj.save(dest)
        self.assertEqual((dest / "junk.txt").read_bytes(), b"keep me")
        self.assertEqual((dest / "99" / "stale.compressed").read_bytes(), b"stale")
        self.assertTrue((dest / "00" / "0000000000.compressed").is_file())
        self.assertFalse((dest / "01").exists())
        self.assertEqual(list(dest.rglob("*.partial")), [])
        saved = {
            k: v
            for k, v in read_tree(dest).items()
            if k not in ("junk.txt", "99/stale.compressed")
        }
        self.assertEqual(saved, read_tree(FIXTURES / "minimal"))
        dest_multi = self.tmp / "dest-multi"
        CompressedEigenSystemData().load(FIXTURES / "multi").save(dest_multi)
        self.assertEqual(
            sorted(p.name for p in dest_multi.iterdir() if p.is_dir()),
            ["00", "01"],
        )

    def test_save_replaces_stale_partial_files(self):
        dest = self.tmp / "dest"
        dest.mkdir()
        (dest / "metadata.txt.partial").write_bytes(b"old partial")
        (dest / "eigen-values.txt.partial").write_bytes(b"old partial")
        (dest / "00").mkdir()
        (dest / "00" / "0000000000.compressed.partial").write_bytes(b"old partial")
        obj = CompressedEigenSystemData().load(FIXTURES / "minimal")
        obj.save(dest)
        self.assertEqual(list(dest.rglob("*.partial")), [])
        self.assertEqual(read_tree(dest), read_tree(FIXTURES / "minimal"))

class TestMetadataValidation(_CompressedEigenCase):
    def test_metadata_malformed_values_and_missing_keys(self):
        cases = {}
        cases["garbage"] = lambda root: (root / "metadata.txt").write_bytes(
            b"not compressed-eigen metadata\n"
        )
        cases["truncated"] = lambda root: (root / "metadata.txt").write_bytes(
            b"".join((root / "metadata.txt").read_bytes().splitlines(True)[:4])
        )
        cases["bad-integer"] = lambda root: replace_metadata_line(
            root, "s[0]", "not-a-number"
        )
        cases["integer-with-junk"] = lambda root: replace_metadata_line(
            root, "s[0]", "2x"
        )
        cases["float-for-integer"] = lambda root: replace_metadata_line(
            root, "s[0]", "2.0"
        )
        cases["missing-required-key"] = lambda root: remove_metadata_line(
            root, "nkeep_single"
        )
        cases["missing-nsc-key"] = lambda root: remove_metadata_line(
            root, "FP16_COEF_EXP_SHARE_FLOATS"
        )
        cases["missing-separator-spaces"] = lambda root: (
            root / "metadata.txt"
        ).write_bytes(
            (root / "metadata.txt").read_bytes().replace(b"s[0] = 2\n", b"s[0]=2\n", 1)
        )
        cases["non-ascii"] = lambda root: (root / "metadata.txt").write_bytes(
            (root / "metadata.txt")
            .read_bytes()
            .replace(b"neig = 1\n", b"neig = 1\xe9\n", 1)
        )
        cases["node-site-zero"] = lambda root: replace_metadata_line(root, "s[1]", "0")
        cases["node-site-negative"] = lambda root: replace_metadata_line(
            root, "s[1]", "-2"
        )
        cases["block-site-zero"] = lambda root: replace_metadata_line(root, "b[1]", "0")
        cases["node-block-zero"] = lambda root: replace_metadata_line(
            root, "nb[1]", "0"
        )
        cases["node-site-mismatch"] = lambda root: replace_metadata_line(
            root, "nb[0]", "2"
        )
        cases["ls-zero"] = lambda root: replace_metadata_line(root, "s[4]", "0")
        cases["b4-mismatch"] = lambda root: replace_metadata_line(root, "b[4]", "2")
        cases["nb4-mismatch"] = lambda root: replace_metadata_line(root, "nb[4]", "2")
        cases["neig-negative"] = lambda root: replace_metadata_line(root, "neig", "-1")
        cases["nkeep-negative"] = lambda root: replace_metadata_line(
            root, "nkeep", "-1"
        )
        cases["nkeep-single-negative"] = lambda root: replace_metadata_line(
            root, "nkeep_single", "-1"
        )
        cases["nkeep-single-too-large"] = lambda root: replace_metadata_line(
            root, "nkeep_single", "2"
        )
        cases["blocks-wrong"] = lambda root: replace_metadata_line(root, "blocks", "2")
        cases["nsc-zero"] = lambda root: replace_metadata_line(
            root, "FP16_COEF_EXP_SHARE_FLOATS", "0"
        )
        cases["gs4-mismatch"] = lambda root: replace_metadata_line(root, "gs[4]", "2")
        cases["gs-partial"] = lambda root: (
            remove_metadata_line(root, "gs[3]"),
            remove_metadata_line(root, "gs[4]"),
        )
        cases["total-site-zero"] = lambda root: replace_metadata_line(
            root, "gs[0]", "0"
        )
        cases["total-site-negative"] = lambda root: replace_metadata_line(
            root, "gs[0]", "-2"
        )
        cases["total-site-not-divisible"] = lambda root: (
            replace_metadata_line(root, "gs[0]", "1"),
            replace_metadata_line(root, "gs[1]", "4"),
        )
        cases["total-volume-mismatch"] = lambda root: replace_metadata_line(
            root, "gs[0]", "4"
        )
        cases["crc-missing"] = lambda root: remove_metadata_line(root, "crc32[0]")
        cases["crc-extra"] = lambda root: (root / "metadata.txt").write_bytes(
            (root / "metadata.txt")
            .read_bytes()
            .replace(b"gs[0] = 2\n", b"crc32[1] = 00000000\ngs[0] = 2\n", 1)
        )
        cases["crc-non-hex"] = lambda root: replace_metadata_line(
            root, "crc32[0]", "ZZZZZZZZ"
        )
        cases["crc-too-short"] = lambda root: replace_metadata_line(
            root, "crc32[0]", "1234567"
        )
        cases["crc-too-long"] = lambda root: replace_metadata_line(
            root, "crc32[0]", "012345678"
        )
        for label, mutate in cases.items():
            with self.subTest(case=label):
                root = self.mutated_fixture(mutate)
                self.assert_metadata_error(root)

    def test_legacy_without_crc_or_gs_is_rejected(self):
        # The legacy fallback would derive total_site=(2,2,2,0), a degenerate
        # zero-node grid; this reader rejects non-positive total_site.
        root = self.mutated_fixture(
            lambda root: (
                remove_metadata_line(root, "crc32[0]"),
                remove_metadata_line(root, "gs[0]"),
                remove_metadata_line(root, "gs[1]"),
                remove_metadata_line(root, "gs[2]"),
                remove_metadata_line(root, "gs[3]"),
                remove_metadata_line(root, "gs[4]"),
            )
        )
        self.assert_metadata_error(root)

class TestEigenValuesValidation(_CompressedEigenCase):
    def test_malformed_or_truncated_eigen_values(self):
        cases = {
            "empty": b"",
            "missing-final-newline": b"1\n1.0",
            "count-only": b"1\n",
            "bad-count": b"one\n1.0\n",
            "negative-count": b"-1\n",
            "extra-count-token": b"1 2\n1.0\n",
            "count-two-one-value": b"2\n1.0\n",
            "count-one-two-values": b"1\n1.0\n2.0\n",
            "extra-blank-line": b"1\n1.0\n\n",
            "blank-between-values": b"1\n\n1.0\n",
            "bad-token": b"1\nnot-a-number\n",
            "nan-token": b"1\nnan\n",
            "inf-token": b"1\ninf\n",
            "hex-token": b"1\n0x1p0\n",
            "partial-exponent": b"1\n1.00000000000000000000E\n",
            "underscore-token": b"1\n1_0.0\n",
            "d-exponent-token": b"1\n1.0d0\n",
            "comma-token": b"1\n1,0\n",
            "extra-value-token": b"1\n1.0 2.0\n",
            "non-ascii": b"1\n1.0\xe9\n",
        }
        for label, data in cases.items():
            with self.subTest(case=label):
                root = self.mutated_fixture(
                    lambda root, data=data: (root / "eigen-values.txt").write_bytes(
                        data
                    )
                )
                self.assert_eigen_error(root)

    def test_eigen_value_count_must_match_neig(self):
        for label, data in (
            ("zero-vs-one", b"0\n"),
            ("two-vs-one", b"2\n1.0\n2.0\n"),
        ):
            with self.subTest(case=label):
                root = self.mutated_fixture(
                    lambda root, data=data: (root / "eigen-values.txt").write_bytes(
                        data
                    )
                )
                with self.assertRaises(ValueError) as ctx:
                    CompressedEigenSystemData().load(root)
                self.assertIn("eigen-values", str(ctx.exception))
                self.assertFalse(
                    str(ctx.exception).startswith(
                        "malformed compressed-eigen eigen-values:"
                    )
                )

    def test_tolerant_eigen_value_spellings_accepted(self):
        for label, data in (
            ("plain-integer", b"1\n1\n"),
            ("scientific", b"1\n1e0\n"),
            ("spaces-and-plus", b" 1\n +1.0 \n"),
        ):
            with self.subTest(case=label):
                root = self.mutated_fixture(
                    lambda root, data=data: (root / "eigen-values.txt").write_bytes(
                        data
                    )
                )
                out = self.tmp / ("out-" + label)
                CompressedEigenSystemData().load(root).save(out)
                self.assertEqual(read_tree(out), read_tree(FIXTURES / "minimal"))

class TestNodeFilesAndLoadOrdering(_CompressedEigenCase):
    def test_missing_metadata_or_eigen_values_is_file_not_found(self):
        cases = {
            "metadata-only-missing": (
                lambda root: (root / "metadata.txt").unlink(),
                "metadata.txt",
            ),
            "eigen-only-missing": (
                lambda root: (root / "eigen-values.txt").unlink(),
                "eigen-values.txt",
            ),
            "both-missing": (
                lambda root: (
                    (root / "metadata.txt").unlink(),
                    (root / "eigen-values.txt").unlink(),
                ),
                "metadata.txt",
            ),
            "bad-metadata-and-eigen-missing": (
                lambda root: (
                    (root / "metadata.txt").write_bytes(b"garbage\n"),
                    (root / "eigen-values.txt").unlink(),
                ),
                "eigen-values.txt",
            ),
        }
        for label, (mutate, expected_name) in cases.items():
            with self.subTest(case=label):
                root = self.mutated_fixture(mutate)
                with self.assertRaises(FileNotFoundError) as ctx:
                    CompressedEigenSystemData().load(root)
                self.assertIn(expected_name, str(ctx.exception))

    def test_missing_node_file_is_value_error(self):
        for name, missing_rel in (
            ("minimal", "00/0000000000.compressed"),
            ("multi", "01/0000000001.compressed"),
        ):
            with self.subTest(fixture=name):
                root = self.mutated_fixture(
                    lambda root, rel=missing_rel: (root / rel).unlink(), name=name
                )
                with self.assertRaises(ValueError) as ctx:
                    CompressedEigenSystemData().load(root)
                self.assertIn("missing", str(ctx.exception))
                self.assertIn("1", str(ctx.exception))

    def test_node_file_size_errors(self):
        def truncate(root):
            path = root / "00" / "0000000000.compressed"
            path.write_bytes(path.read_bytes()[:-1])
        #
        def extend(root):
            path = root / "00" / "0000000000.compressed"
            path.write_bytes(path.read_bytes() + b"X")
        #
        def empty(root):
            (root / "00" / "0000000000.compressed").write_bytes(b"")
        #
        for label, mutate in (
            ("short", truncate),
            ("overlong", extend),
            ("empty", empty),
        ):
            with self.subTest(case=label):
                root = self.mutated_fixture(mutate)
                with self.assertRaisesRegex(
                    ValueError, "failed to load one or more node blocks"
                ):
                    CompressedEigenSystemData().load(root)
        multi_root = self.mutated_fixture(
            lambda root: (root / "01" / "0000000001.compressed").write_bytes(
                b"too short"
            ),
            name="multi",
        )
        with self.assertRaisesRegex(
            ValueError, "failed to load one or more node blocks"
        ):
            CompressedEigenSystemData().load(multi_root)

    def test_node_crc_mismatch_reports_index_and_values(self):
        def flip(root):
            path = root / "00" / "0000000000.compressed"
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(bytes(data))
        #
        root = self.mutated_fixture(flip)
        with self.assertRaises(ValueError) as ctx:
            CompressedEigenSystemData().load(root)
        message = str(ctx.exception)
        self.assertIn("CRC mismatch", message)
        self.assertIn("index 0", message)
        self.assertIn("archive=", message)
        self.assertIn("read=", message)
        multi_root = self.mutated_fixture(
            lambda root: (root / "01" / "0000000001.compressed").write_bytes(
                b"X" + (root / "01" / "0000000001.compressed").read_bytes()[1:]
            ),
            name="multi",
        )
        with self.assertRaisesRegex(ValueError, "CRC mismatch at index 1"):
            CompressedEigenSystemData().load(multi_root)
        #
        def zero_crc(root):
            replace_metadata_line(root, "crc32[0]", "00000000")
        #
        root = self.mutated_fixture(zero_crc)
        with self.assertRaisesRegex(ValueError, "CRC mismatch at index 0"):
            CompressedEigenSystemData().load(root)

    def test_load_ignores_unrelated_files(self):
        root = self.copy_fixture("minimal")
        (root / "junk.txt").write_bytes(b"unrelated")
        (root / "00" / "note.txt").write_bytes(b"unrelated")
        (root / "77").mkdir()
        (root / "77" / "junk.compressed").write_bytes(b"unrelated")
        obj = CompressedEigenSystemData().load(root)
        out = self.tmp / "out"
        obj.save(out)
        self.assertEqual(read_tree(out), read_tree(FIXTURES / "minimal"))

    def test_failed_load_leaves_previous_handle_usable(self):
        obj = CompressedEigenSystemData().load(FIXTURES / "minimal")
        bad = self.mutated_fixture(
            lambda root: (root / "00" / "0000000000.compressed").write_bytes(
                b"X" + (root / "00" / "0000000000.compressed").read_bytes()[1:]
            )
        )
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            obj.load(bad)
        self.assertEqual(obj.node_site, (2, 2, 2, 2))
        self.assertEqual(obj.eigen_values, (1.0,))
        out = self.tmp / "still-good"
        obj.save(out)
        self.assertEqual(read_tree(out), read_tree(FIXTURES / "minimal"))
        fresh = CompressedEigenSystemData()
        with self.assertRaises(ValueError):
            fresh.load(bad)
        with self.assertRaisesRegex(ValueError, "not initialized"):
            fresh.save(self.tmp / "not-created")
        self.assertFalse((self.tmp / "not-created").exists())

class TestCheckCompressedEigenVectors(_CompressedEigenCase):
    def test_root_export_and_module_all(self):
        self.assertIs(
            qlat_ref.check_compressed_eigen_vectors, check_compressed_eigen_vectors
        )
        self.assertIn("check_compressed_eigen_vectors", compressed_eigen.__all__)
        self.assertIn("check_compressed_eigen_vectors", qlat_ref.__all__)

    def test_valid_archives_and_eigen_values_are_not_checked(self):
        for name in ("minimal", "multi", "legacy-no-gs"):
            with self.subTest(fixture=name):
                root = self.copy_fixture(name, "check-valid-" + name)
                before = read_tree(root)
                self.assertIs(check_compressed_eigen_vectors(root), False)
                self.assertEqual(read_tree(root), before)
        root = self.copy_fixture("minimal", "check-no-eigen-values")
        (root / "eigen-values.txt").unlink()
        before = read_tree(root)
        self.assertIs(check_compressed_eigen_vectors(root), False)
        self.assertEqual(read_tree(root), before)
        (root / "eigen-values.txt").write_bytes(b"not an eigen-values file\n")
        before = read_tree(root)
        self.assertIs(check_compressed_eigen_vectors(root), False)
        self.assertEqual(read_tree(root), before)

    @staticmethod
    def _flip_node_bytes(path):
        data = bytearray(path.read_bytes())
        data[0] ^= 0xFF
        path.write_bytes(bytes(data))

    def test_crc_mismatch_renames_metadata_and_returns_true(self):
        cases = (
            ("minimal-node0", "minimal", ("00/0000000000.compressed",)),
            ("multi-node1", "multi", ("01/0000000001.compressed",)),
            (
                "multi-all-nodes",
                "multi",
                ("00/0000000000.compressed", "01/0000000001.compressed"),
            ),
        )
        repeated_root = None
        for label, name, rels in cases:
            with self.subTest(case=label):
                root = self.mutated_fixture(
                    lambda root, rels=rels: [
                        self._flip_node_bytes(root / rel) for rel in rels
                    ],
                    name=name,
                )
                metadata_before = (root / "metadata.txt").read_bytes()
                node_before = {rel: (root / rel).read_bytes() for rel in rels}
                self.assertIs(check_compressed_eigen_vectors(root), True)
                self.assertFalse((root / "metadata.txt").exists())
                wrong_crc = root / "metadata.txt.wrong_crc"
                self.assertTrue(wrong_crc.is_file())
                self.assertEqual(wrong_crc.read_bytes(), metadata_before)
                for rel, data in node_before.items():
                    self.assertEqual((root / rel).read_bytes(), data)
                if label == "minimal-node0":
                    repeated_root = root
        with self.assertRaisesRegex(ValueError, "malformed compressed-eigen metadata"):
            check_compressed_eigen_vectors(repeated_root)

    def test_wrong_node_size_is_reported_as_a_crc_mismatch(self):
        def truncate(root):
            path = root / "00" / "0000000000.compressed"
            path.write_bytes(path.read_bytes()[:-1])
        #
        root = self.mutated_fixture(truncate)
        metadata_before = (root / "metadata.txt").read_bytes()
        self.assertIs(check_compressed_eigen_vectors(root), True)
        self.assertEqual(
            (root / "metadata.txt.wrong_crc").read_bytes(), metadata_before
        )
        self.assertFalse((root / "metadata.txt").exists())

    def test_missing_or_corrupt_metadata_and_missing_node_raise(self):
        cases = (
            (
                "missing-metadata",
                lambda root: (root / "metadata.txt").unlink(),
                "malformed compressed-eigen metadata",
            ),
            (
                "malformed-metadata",
                lambda root: (root / "metadata.txt").write_bytes(b"garbage\n"),
                "malformed compressed-eigen metadata",
            ),
            (
                "missing-node",
                lambda root: (root / "00" / "0000000000.compressed").unlink(),
                "failed to read node block",
            ),
        )
        for label, mutate, pattern in cases:
            with self.subTest(case=label):
                root = self.mutated_fixture(mutate)
                with self.assertRaisesRegex(ValueError, pattern):
                    check_compressed_eigen_vectors(root)

    def test_path_forms_geon_info_and_invalid_paths(self):
        root = self.copy_fixture("minimal", "check-path-forms")
        before = read_tree(root)
        for label, path in (
            ("str", str(root)),
            ("pathlike", root),
            ("bytes", os.fsencode(str(root))),
            ("trailing-slash", str(root) + "/"),
            ("geon-info", str(root) + "/geon-info.txt"),
        ):
            with self.subTest(path=label):
                self.assertIs(check_compressed_eigen_vectors(path), False)
        self.assertEqual(read_tree(root), before)
        for label, value, expected in (
            ("none", None, TypeError),
            ("int", 17, TypeError),
            ("list", ["x"], TypeError),
            ("empty-str", "", ValueError),
            ("empty-bytes", b"", ValueError),
            ("nul-str", "bad\x00path", ValueError),
            ("nul-bytes", b"bad\x00path", ValueError),
        ):
            with self.subTest(invalid=label), self.assertRaises(expected):
                check_compressed_eigen_vectors(value)

class TestFP16ReferencePath(_CompressedEigenCase):
    def test_fp16_group_decode_encode_and_inverse_map(self):
        samples = (0, 1, 32768, 65535)
        data = struct.pack("<5H", 32767, *samples)
        values = compressed_eigen._read_floats_fp16(data, 4, 4)
        self.assertEqual(
            values,
            [
                -1.0 + 1.0 / 65536,
                -1.0 + 3.0 / 65536,
                1.0 / 65536,
                1.0 - 1.0 / 65536,
            ],
        )
        self.assertEqual(compressed_eigen._encode_fp16_group(values, 32767), data)
        for exponent in (32766, 32768):
            with self.subTest(exponent=exponent):
                group = struct.pack("<5H", exponent, *samples)
                decoded = compressed_eigen._read_floats_fp16(group, 4, 4)
                self.assertEqual(
                    compressed_eigen._encode_fp16_group(decoded, exponent), group
                )
        with self.assertRaisesRegex(ValueError, "does not match expected"):
            compressed_eigen._read_floats_fp16(b"\x00", 1, 2)
        with self.assertRaisesRegex(ValueError, "not divisible"):
            compressed_eigen._read_floats_fp16(b"\x00\x00", 1, 2)
        with self.assertRaisesRegex(ValueError, "finite FP16"):
            compressed_eigen._encode_fp16_group([0.0], 65535)
        with self.assertRaisesRegex(ValueError, "representable"):
            compressed_eigen._encode_fp16_group([2.0], 32767)

    def _build_all_fp16_archive(self, root):
        """Build a valid two-node/two-block archive with only FP16 vectors."""
        basis_size_fp16 = compressed_eigen._fp16_size(2 * 8 * 1 * 12, 24)
        coef_size_fp16 = compressed_eigen._fp16_size(2 * 1, 2)
        self.assertEqual(basis_size_fp16, 400)
        self.assertEqual(coef_size_fp16, 6)
        basis_parts = {}
        coef_parts = {}
        payloads = []
        for node_index in range(2):
            node_bases = []
            node_coefs = []
            for block_index in range(2):
                groups = []
                for group_index in range(8):
                    samples = [
                        ((j + node_index + block_index + group_index) % 17 - 8) / 16.0
                        for j in range(24)
                    ]
                    groups.append(compressed_eigen._encode_fp16_group(samples, 32767))
                basis = b"".join(groups)
                value_sets = (
                    (-0.5, 0.5),
                    (0.25, -0.25),
                    (0.125, 0.75),
                    (-0.75, -0.125),
                )
                coef = compressed_eigen._encode_fp16_group(
                    value_sets[node_index * 2 + block_index], 32767
                )
                self.assertEqual(len(basis), basis_size_fp16)
                self.assertEqual(len(coef), coef_size_fp16)
                basis_parts[(node_index, block_index)] = basis
                coef_parts[(node_index, block_index)] = coef
                node_bases.append(basis)
                node_coefs.append(coef)
            payload = b"".join(node_bases) + b"".join(node_coefs)
            self.assertEqual(len(payload), 812)
            payloads.append(payload)
        lines = [
            "s[0] = 4\n",
            "s[1] = 2\n",
            "s[2] = 2\n",
            "s[3] = 2\n",
            "s[4] = 1\n",
            "b[0] = 2\n",
            "b[1] = 2\n",
            "b[2] = 2\n",
            "b[3] = 2\n",
            "b[4] = 1\n",
            "nb[0] = 2\n",
            "nb[1] = 1\n",
            "nb[2] = 1\n",
            "nb[3] = 1\n",
            "nb[4] = 1\n",
            "neig = 1\n",
            "nkeep = 1\n",
            "nkeep_single = 0\n",
            "blocks = 2\n",
            "FP16_COEF_EXP_SHARE_FLOATS = 2\n",
        ]
        for idx, payload in enumerate(payloads):
            lines.append("crc32[%d] = %08X\n" % (idx, zlib.crc32(payload) & 0xFFFFFFFF))
        for i, value in enumerate((4, 2, 2, 4)):
            lines.append("gs[%d] = %d\n" % (i, value))
        lines.append("gs[4] = 1\n")
        write_bytes(root / "metadata.txt", "".join(lines).encode("ascii"))
        write_bytes(root / "eigen-values.txt", b"1\n1.00000000000000000000E+00\n")
        for idx, payload in enumerate(payloads):
            write_bytes(root / ("%02d" % idx) / ("%010d.compressed" % idx), payload)
        return basis_parts, coef_parts

    def test_all_fp16_coefficient_archive_round_trip_and_repartition(self):
        root = self.tmp / "fp16-source"
        root.mkdir()
        basis_parts, coef_parts = self._build_all_fp16_archive(root)
        obj = CompressedEigenSystemData().load(root)
        self.assertEqual(obj.node_site, (4, 2, 2, 2))
        self.assertEqual(obj.node_block, (2, 1, 1, 1))
        self.assertEqual(obj.blocks, 2)
        self.assertEqual(obj.nkeep, 1)
        self.assertEqual(obj.nkeep_single, 0)
        self.assertEqual(obj.nkeep_fp16, 1)
        self.assertEqual(obj.fp16_coef_exp_share_floats, 2)
        self.assertEqual(obj.total_node, 2)
        out = self.tmp / "fp16-save"
        obj.save(out)
        self.assertEqual(read_tree(out), read_tree(root))
        target = self.tmp / "fp16-target"
        self.assertFalse(eigen_system_repartition((1, 1, 1, 1), root, target))
        target_obj = CompressedEigenSystemData().load(target)
        self.assertEqual(target_obj.node_site, (4, 2, 2, 4))
        self.assertEqual(target_obj.block_site, (2, 2, 2, 2))
        self.assertEqual(target_obj.node_block, (2, 1, 1, 2))
        self.assertEqual(target_obj.blocks, 4)
        self.assertEqual(target_obj.nkeep_single, 0)
        self.assertEqual(target_obj.nkeep_fp16, 1)
        self.assertEqual(target_obj.total_node, 1)
        payload = (target / "00" / "0000000000.compressed").read_bytes()
        blocks = [(0, 0), (0, 1), (1, 0), (1, 1)]
        expected = b"".join(basis_parts[key] for key in blocks) + b"".join(
            coef_parts[key] for key in blocks
        )
        self.assertEqual(payload, expected)
        self.assertEqual(len(payload), 1624)
        self.assertEqual(target_obj.crc32, (zlib.crc32(payload) & 0xFFFFFFFF,))
        target_out = self.tmp / "fp16-target-save"
        target_obj.save(target_out)
        self.assertEqual(read_tree(target_out), read_tree(target))

class TestManyNodesAndLegacyGrids(_CompressedEigenCase):
    def _build_flat_archive(self, root, *, size_node, total_site, include_gs=True):
        """Build a 1-block/node, 1-eigenvalue archive from the documented layout."""
        total_node = size_node[0] * size_node[1] * size_node[2] * size_node[3]
        payloads = [
            bytes(((idx + 1) * 37 + j * 11 + 5) & 0xFF for j in range(776))
            for idx in range(total_node)
        ]
        crcs = [zlib.crc32(payload) & 0xFFFFFFFF for payload in payloads]
        for idx, payload in enumerate(payloads):
            ndir = min(total_node, 32)
            dir_size = (total_node - 1) // ndir + 1
            path = root / ("%02d" % (idx // dir_size)) / ("%010d.compressed" % idx)
            write_bytes(path, payload)
        lines = [
            "s[0] = 2\n",
            "s[1] = 2\n",
            "s[2] = 2\n",
            "s[3] = 2\n",
            "s[4] = 1\n",
            "b[0] = 2\n",
            "b[1] = 2\n",
            "b[2] = 2\n",
            "b[3] = 2\n",
            "b[4] = 1\n",
            "nb[0] = 1\n",
            "nb[1] = 1\n",
            "nb[2] = 1\n",
            "nb[3] = 1\n",
            "nb[4] = 1\n",
            "neig = 1\n",
            "nkeep = 1\n",
            "nkeep_single = 1\n",
            "blocks = 1\n",
            "FP16_COEF_EXP_SHARE_FLOATS = 24\n",
        ]
        for idx, crc in enumerate(crcs):
            lines.append("crc32[%d] = %08X\n" % (idx, crc))
        if include_gs:
            for i in range(4):
                lines.append("gs[%d] = %d\n" % (i, total_site[i]))
            lines.append("gs[4] = 1\n")
        write_bytes(root / "metadata.txt", "".join(lines).encode("ascii"))
        write_bytes(root / "eigen-values.txt", b"1\n1.00000000000000000000E+00\n")
        return payloads

    def test_node_directory_cap_and_stride(self):
        for total_node, expected_dirs in (
            (32, ["%02d" % i for i in range(32)]),
            (40, ["%02d" % i for i in range(20)]),
        ):
            with self.subTest(total_node=total_node):
                root = self.tmp / ("flat-%d" % total_node)
                root.mkdir()
                size_node = (total_node, 1, 1, 1)
                total_site = (2 * total_node, 2, 2, 2)
                self._build_flat_archive(
                    root, size_node=size_node, total_site=total_site
                )
                obj = CompressedEigenSystemData().load(root)
                self.assertEqual(obj.node_site, (2, 2, 2, 2))
                self.assertEqual(obj.total_site, total_site)
                self.assertEqual(obj.total_node, total_node)
                self.assertEqual(len(obj.crc32), total_node)
                self.assertEqual(
                    obj.crc32[0],
                    zlib.crc32((root / "00" / "0000000000.compressed").read_bytes())
                    & 0xFFFFFFFF,
                )
                self.assertEqual(
                    sorted(p.name for p in root.iterdir() if p.is_dir()),
                    expected_dirs,
                )
                out = self.tmp / ("flat-out-%d" % total_node)
                obj.save(out)
                self.assertEqual(read_tree(out), read_tree(root))
                self.assertEqual(
                    sorted(p.name for p in out.iterdir() if p.is_dir()),
                    expected_dirs,
                )

    def test_legacy_candidate_total_site_guess(self):
        # No gs lines; ncrcs * volume(node_site) must match the documented
        # candidate list.  For (16,16,16,32) the node volume is 131072; using
        # nkeep=neig=0 keeps the single node file empty, so this tests candidate
        # reconstruction without a multi-megabyte fixture.
        root = self.tmp / "candidate"
        root.mkdir(parents=True)
        node_site = (16, 16, 16, 32)
        lines = []
        for i in range(4):
            lines.append("s[%d] = %d\n" % (i, node_site[i]))
        lines.append("s[4] = 1\n")
        for i in range(4):
            lines.append("b[%d] = %d\n" % (i, node_site[i]))
        lines.append("b[4] = 1\n")
        for i in range(4):
            lines.append("nb[%d] = 1\n" % i)
        lines.append("nb[4] = 1\n")
        lines.append("neig = 0\n")
        lines.append("nkeep = 0\n")
        lines.append("nkeep_single = 0\n")
        lines.append("blocks = 1\n")
        lines.append("FP16_COEF_EXP_SHARE_FLOATS = 24\n")
        lines.append("crc32[0] = 00000000\n")
        write_bytes(root / "metadata.txt", "".join(lines).encode("ascii"))
        write_bytes(root / "eigen-values.txt", b"0\n")
        write_bytes(root / "00" / "0000000000.compressed", b"")
        obj = CompressedEigenSystemData().load(root)
        self.assertEqual(obj.total_site, (16, 16, 16, 32))
        self.assertEqual(obj.total_node, 1)
        self.assertEqual(obj.eigen_values, ())
        self.assertEqual(obj.crc32, (0,))
        out = self.tmp / "candidate-out"
        obj.save(out)
        saved_meta = (out / "metadata.txt").read_bytes()
        for i in range(4):
            self.assertIn(b"gs[%d] = %d\n" % (i, node_site[i]), saved_meta)
        self.assertIn(b"gs[4] = 1\n", saved_meta)
        self.assertEqual((out / "eigen-values.txt").read_bytes(), b"0\n")
        self.assertEqual((out / "00" / "0000000000.compressed").read_bytes(), b"")

class TestRepartition(_CompressedEigenCase):
    def isolated_copy(self, fixture, case_name):
        parent = self.tmp / case_name
        parent.mkdir()
        source = parent / fixture
        shutil.copytree(FIXTURES / fixture, source)
        return parent, source

    def test_root_export_and_module_all(self):
        self.assertIs(qlat_ref.eigen_system_repartition, eigen_system_repartition)
        self.assertIn("eigen_system_repartition", compressed_eigen.__all__)
        self.assertIn("eigen_system_repartition", qlat_ref.__all__)

    def test_multi_to_one_matches_frozen_expected_and_metadata(self):
        parent, source = self.isolated_copy("multi", "to-one")
        source_tree = read_tree(source)
        dest = parent / "out"
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], source, dest))
        self.assertEqual(read_tree(dest), read_tree(FIXTURES / "multi-to-one"))
        self.assertEqual(read_tree(source), source_tree)
        self.assertEqual(entry_names(parent), ["multi", "out"])
        obj = CompressedEigenSystemData().load(dest)
        self.assertEqual(obj.node_site, (4, 2, 2, 4))
        self.assertEqual(obj.block_site, (2, 2, 2, 2))
        self.assertEqual(obj.ls, 1)
        self.assertEqual(obj.node_block, (2, 1, 1, 2))
        self.assertEqual(obj.neig, 2)
        self.assertEqual(obj.nkeep, 2)
        self.assertEqual(obj.nkeep_single, 1)
        self.assertEqual(obj.nkeep_fp16, 1)
        self.assertEqual(obj.blocks, 4)
        self.assertEqual(obj.fp16_coef_exp_share_floats, 2)
        self.assertEqual(obj.total_site, (4, 2, 2, 4))
        self.assertEqual(obj.total_node, 1)
        self.assertEqual(obj.eigen_values, (1.0, 2.5))
        payload = (dest / "00" / "0000000000.compressed").read_bytes()
        self.assertEqual(len(payload), 4784)
        self.assertEqual(obj.crc32, (zlib.crc32(payload) & 0xFFFFFFFF,))
        self.assertEqual(
            (dest / "eigen-values.txt").read_bytes(),
            (source / "eigen-values.txt").read_bytes(),
        )
        self.assertEqual(list(dest.rglob("*.partial")), [])

    def test_multi_to_four_nodes_matches_frozen_expected(self):
        parent, source = self.isolated_copy("multi", "to-four")
        dest = parent / "out"
        self.assertFalse(
            eigen_system_repartition((2, 1, 1, 2), os.fsencode(source), dest)
        )
        self.assertEqual(read_tree(dest), read_tree(FIXTURES / "multi-to-four"))
        self.assertEqual(
            entry_names(dest),
            [
                "00",
                "01",
                "02",
                "03",
                "eigen-values.txt",
                "metadata.txt",
            ],
        )
        self.assertEqual(entry_names(parent), ["multi", "out"])
        obj = CompressedEigenSystemData().load(dest)
        self.assertEqual(obj.node_site, (2, 2, 2, 2))
        self.assertEqual(obj.block_site, (2, 2, 2, 2))
        self.assertEqual(obj.node_block, (1, 1, 1, 1))
        self.assertEqual(obj.blocks, 1)
        self.assertEqual(obj.total_site, (4, 2, 2, 4))
        self.assertEqual(obj.total_node, 4)
        self.assertEqual(obj.eigen_values, (1.0, 2.5))
        crcs = []
        for index in range(4):
            payload = (
                dest / ("%02d" % index) / ("%010d.compressed" % index)
            ).read_bytes()
            self.assertEqual(len(payload), 1196)
            crcs.append(zlib.crc32(payload) & 0xFFFFFFFF)
        self.assertEqual(obj.crc32, tuple(crcs))

    def test_target_forms_and_round_trip(self):
        parent, source = self.isolated_copy("multi", "forms")
        forms = (
            ("coordinate", Coordinate([1, 1, 1, 1])),
            ("list", [1, 1, 1, 1]),
            ("tuple", (1, 1, 1, 1)),
        )
        for label, target in forms:
            with self.subTest(target=label):
                dest = parent / ("out-" + label)
                self.assertFalse(eigen_system_repartition(target, source, dest))
                self.assertEqual(read_tree(dest), read_tree(FIXTURES / "multi-to-one"))
        roundtrip = parent / "roundtrip"
        self.assertFalse(
            eigen_system_repartition([1, 1, 1, 2], parent / "out-coordinate", roundtrip)
        )
        self.assertEqual(read_tree(roundtrip), read_tree(FIXTURES / "multi"))
        self.assertEqual(
            entry_names(parent),
            ["multi", "out-coordinate", "out-list", "out-tuple", "roundtrip"],
        )

    def test_in_place_with_default_and_explicit_paths(self):
        parent, source = self.isolated_copy("multi", "in-place")
        before = read_tree(source)
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], source, ""))
        self.assertEqual(read_tree(source), read_tree(FIXTURES / "multi-to-one"))
        self.assertNotEqual(read_tree(source), before)
        self.assertEqual(entry_names(parent), ["multi"])
        self.assertEqual(list(parent.rglob("*.partial")), [])
        parent2, source2 = self.isolated_copy("multi", "in-place-explicit")
        self.assertFalse(
            eigen_system_repartition(
                (1, 1, 1, 1), str(source2) + "/", str(source2) + "/"
            )
        )
        self.assertEqual(read_tree(source2), read_tree(FIXTURES / "multi-to-one"))
        self.assertEqual(entry_names(parent2), ["multi"])

    def test_same_grid_noop_copy_and_legacy_canonicalization(self):
        parent, source = self.isolated_copy("multi", "noop")
        before = read_tree(source)
        before_entries = entry_names(parent)
        for label, path_new in (
            ("default", ""),
            ("source", source),
            ("source-slash", str(source) + "/"),
        ):
            with self.subTest(path_new=label):
                self.assertTrue(
                    eigen_system_repartition([1, 1, 1, 2], source, path_new)
                )
                self.assertEqual(read_tree(source), before)
                self.assertEqual(entry_names(parent), before_entries)
        copy_dest = parent / "copy"
        self.assertFalse(eigen_system_repartition([1, 1, 1, 2], source, copy_dest))
        self.assertEqual(read_tree(copy_dest), read_tree(FIXTURES / "multi"))
        self.assertEqual(read_tree(source), before)
        self.assertEqual(entry_names(parent), ["copy", "multi"])
        legacy_parent, legacy = self.isolated_copy("legacy-no-gs", "legacy")
        legacy_before = read_tree(legacy)
        self.assertTrue(eigen_system_repartition([1, 1, 1, 1], legacy, ""))
        self.assertEqual(read_tree(legacy), legacy_before)
        self.assertEqual(entry_names(legacy_parent), ["legacy-no-gs"])
        legacy_out = legacy_parent / "out"
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], legacy, legacy_out))
        self.assertEqual(read_tree(legacy_out), read_tree(FIXTURES / "minimal"))
        self.assertEqual(entry_names(legacy_parent), ["legacy-no-gs", "out"])

    def test_existing_destination_skip_and_tmp_source(self):
        parent, source = self.isolated_copy("multi", "existing")
        before_source = read_tree(source)
        dest = parent / "existing-out"
        dest.mkdir()
        (dest / "keep.txt").write_bytes(b"keep")
        entries_with_dir = entry_names(parent)
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], source, dest))
        self.assertEqual(read_tree(source), before_source)
        self.assertEqual(read_tree(dest), {"keep.txt": b"keep"})
        self.assertEqual(entry_names(parent), entries_with_dir)
        dest_file = parent / "existing-file"
        dest_file.write_bytes(b"leave me")
        entries_with_file = entry_names(parent)
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], source, dest_file))
        self.assertEqual(dest_file.read_bytes(), b"leave me")
        self.assertEqual(entry_names(parent), entries_with_file)
        tmp_parent = self.tmp / "tmp-noop"
        tmp_parent.mkdir()
        tmp_source = tmp_parent / "archive.tmp"
        shutil.copytree(FIXTURES / "multi", tmp_source)
        tmp_before = read_tree(tmp_source)
        tmp_out = tmp_parent / "out"
        self.assertTrue(eigen_system_repartition([1, 1, 1, 1], tmp_source, tmp_out))
        self.assertEqual(read_tree(tmp_source), tmp_before)
        self.assertEqual(entry_names(tmp_parent), ["archive.tmp"])
        self.assertFalse(tmp_out.exists())
        missing_tmp = tmp_parent / "missing.tmp"
        self.assertTrue(
            eigen_system_repartition(
                [1, 1, 1, 1], missing_tmp, tmp_parent / "missing-out"
            )
        )
        self.assertEqual(entry_names(tmp_parent), ["archive.tmp"])

    def test_rejects_invalid_target_grids_without_output(self):
        parent, source = self.isolated_copy("multi", "invalid-target")
        source_before = read_tree(source)
        baseline_entries = entry_names(parent)
        bad_targets = (
            ("none", None),
            ("empty-list", []),
            ("short", [1, 1, 1]),
            ("long", [1, 1, 1, 1, 1]),
            ("string", "1,1,1,1"),
            ("scalar", 7),
            ("bool", True),
            ("object", object()),
            ("zero", [1, 1, 1, 0]),
            ("negative", [1, 1, 1, -1]),
            ("bool-component", [1, 1, 1, True]),
            ("float-component", [1, 1, 1, 2.0]),
            ("string-component", [1, 1, 1, "2"]),
            ("none-component", [1, 1, 1, None]),
            ("coordinate-zero", Coordinate([0, 1, 1, 1])),
            ("coordinate-negative", Coordinate([-1, 1, 1, 1])),
            ("not-divisible", [3, 1, 1, 1]),
            ("not-divisible-time", [1, 1, 1, 3]),
            ("misaligned", [2, 2, 1, 1]),
            ("too-many-nodes", [1, 1, 1, 4]),
            ("too-many-nodes-x", [4, 1, 1, 1]),
        )
        for label, target in bad_targets:
            with self.subTest(case=label):
                dest = parent / ("out-" + label)
                with self.assertRaises(ValueError):
                    eigen_system_repartition(target, source, dest)
                self.assertFalse(dest.exists())
                self.assertEqual(read_tree(source), source_before)
                self.assertEqual(entry_names(parent), baseline_entries)
        for label, target in (
            ("not-divisible-time", [1, 1, 1, 3]),
            ("zero", [1, 1, 1, 0]),
        ):
            with self.subTest(case="in-place-" + label):
                with self.assertRaises(ValueError):
                    eigen_system_repartition(target, source, "")
                self.assertEqual(read_tree(source), source_before)
                self.assertEqual(entry_names(parent), baseline_entries)

    def test_source_errors_are_transactional(self):
        def bad_node_crc(root):
            path = root / "01" / "0000000001.compressed"
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(bytes(data))
        #
        def bad_metadata_crc(root):
            replace_metadata_line(root, "crc32[1]", "00000000")
        #
        def truncate_node(root):
            path = root / "01" / "0000000001.compressed"
            path.write_bytes(path.read_bytes()[:-1])
        #
        cases = (
            (
                "missing-metadata",
                lambda root: (root / "metadata.txt").unlink(),
                FileNotFoundError,
            ),
            (
                "missing-eigen",
                lambda root: (root / "eigen-values.txt").unlink(),
                FileNotFoundError,
            ),
            (
                "malformed-metadata",
                lambda root: (root / "metadata.txt").write_bytes(b"garbage\n"),
                ValueError,
            ),
            (
                "malformed-eigen",
                lambda root: (root / "eigen-values.txt").write_bytes(b"one\n"),
                ValueError,
            ),
            (
                "wrong-eigen-count",
                lambda root: (root / "eigen-values.txt").write_bytes(b"1\n1.0\n"),
                ValueError,
            ),
            (
                "missing-node",
                lambda root: (root / "01" / "0000000001.compressed").unlink(),
                ValueError,
            ),
            ("truncated-node", truncate_node, ValueError),
            ("bad-node-crc", bad_node_crc, ValueError),
            ("bad-metadata-crc", bad_metadata_crc, ValueError),
        )
        for label, mutate, error in cases:
            with self.subTest(case=label):
                mutated = self.mutated_fixture(mutate, name="multi")
                snapshot = read_tree(mutated)
                for mode in ("separate", "in-place"):
                    with self.subTest(case=label, mode=mode):
                        parent = self.tmp / ("error-" + label + "-" + mode)
                        parent.mkdir()
                        source = parent / "source"
                        shutil.copytree(mutated, source)
                        entries = entry_names(parent)
                        with self.assertRaises(error):
                            if mode == "separate":
                                eigen_system_repartition(
                                    [1, 1, 1, 1], source, parent / "out"
                                )
                            else:
                                eigen_system_repartition([1, 1, 1, 1], source, "")
                        self.assertEqual(read_tree(source), snapshot)
                        self.assertEqual(entry_names(parent), entries)
                        self.assertFalse((parent / "out").exists())

    def test_raw_eigen_values_are_preserved_after_validation(self):
        raw_eigen = b" 2\n\t+1.0\t\n2.5\n"
        source = self.mutated_fixture(
            lambda root: (root / "eigen-values.txt").write_bytes(raw_eigen),
            name="multi",
        )
        dest = self.tmp / "raw-eigen-out"
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], source, dest))
        self.assertEqual((dest / "eigen-values.txt").read_bytes(), raw_eigen)
        self.assertEqual(
            (dest / "metadata.txt").read_bytes(),
            (FIXTURES / "multi-to-one" / "metadata.txt").read_bytes(),
        )

    def test_empty_payload_archive_copies_without_decoding(self):
        root = self.tmp / "empty-src"
        shutil.copytree(FIXTURES / "minimal", root)
        replace_metadata_line(root, "neig", "0")
        replace_metadata_line(root, "nkeep", "0")
        replace_metadata_line(root, "nkeep_single", "0")
        replace_metadata_line(root, "crc32[0]", "00000000")
        (root / "eigen-values.txt").write_bytes(b"0\n")
        (root / "00" / "0000000000.compressed").write_bytes(b"")
        obj = CompressedEigenSystemData().load(root)
        self.assertEqual(obj.neig, 0)
        self.assertEqual(obj.blocks, 1)
        dest = self.tmp / "empty-out"
        self.assertFalse(eigen_system_repartition([1, 1, 1, 1], root, dest))
        self.assertEqual(read_tree(dest), read_tree(root))
        saved = CompressedEigenSystemData().load(dest)
        self.assertEqual(saved.neig, 0)
        self.assertEqual(saved.eigen_values, ())
        self.assertEqual(saved.crc32, (0,))
        self.assertEqual((dest / "00" / "0000000000.compressed").read_bytes(), b"")

    def test_path_types_and_invalid_paths(self):
        parent, source = self.isolated_copy("multi", "paths")
        baseline_entries = entry_names(parent)
        for label, bad_path in (
            ("none", None),
            ("int", 17),
            ("list", ["path"]),
            ("object", object()),
        ):
            with self.subTest(source=label), self.assertRaises(TypeError):
                eigen_system_repartition([1, 1, 1, 1], bad_path, parent / "out")
        for label, bad_path in (
            ("empty-str", ""),
            ("empty-bytes", b""),
            ("nul-str", "bad\x00path"),
            ("nul-bytes", b"bad\x00path"),
        ):
            with self.subTest(source=label), self.assertRaises(ValueError):
                eigen_system_repartition([1, 1, 1, 1], bad_path, parent / "out")
        for label, bad_path in (
            ("none", None),
            ("int", 17),
        ):
            with self.subTest(path_new=label), self.assertRaises(TypeError):
                eigen_system_repartition([1, 1, 1, 1], source, bad_path)
        for label, bad_path in (
            ("nul-str", "bad\x00path"),
            ("nul-bytes", b"bad\x00path"),
        ):
            with self.subTest(path_new=label):
                with self.assertRaises(ValueError):
                    eigen_system_repartition([1, 1, 1, 1], source, bad_path)
        self.assertEqual(entry_names(parent), baseline_entries)

    def test_write_and_swap_failures_clean_up(self):
        parent, source = self.isolated_copy("multi", "failure")
        tree_before = read_tree(source)
        entries_before = entry_names(parent)
        real_write = compressed_eigen._write_atomic
        #
        def fail_metadata(path, data):
            if os.path.basename(path) == "metadata.txt":
                raise OSError("injected metadata write failure")
            return real_write(path, data)
        #
        for mode in ("separate", "in-place"):
            with self.subTest(case="write-" + mode):
                target = parent / "failed-out"
                with (
                    mock.patch.object(
                        compressed_eigen,
                        "_write_atomic",
                        side_effect=fail_metadata,
                    ),
                    self.assertRaises(OSError),
                ):
                    if mode == "separate":
                        eigen_system_repartition([1, 1, 1, 1], source, target)
                    else:
                        eigen_system_repartition([1, 1, 1, 1], source, "")
                self.assertEqual(read_tree(source), tree_before)
                self.assertEqual(entry_names(parent), entries_before)
                self.assertFalse(target.exists())
        real_rename = os.rename
        calls = []
        #
        def fail_swap(src, dst):
            calls.append((src, dst))
            if len(calls) == 2:
                raise OSError("injected swap failure")
            return real_rename(src, dst)
        #
        with mock.patch.object(compressed_eigen.os, "rename", side_effect=fail_swap):
            with self.assertRaises(OSError):
                eigen_system_repartition([1, 1, 1, 1], source, "")
        self.assertEqual(len(calls), 3)
        self.assertEqual(read_tree(source), tree_before)
        self.assertEqual(entry_names(parent), entries_before)

if __name__ == "__main__":
    unittest.main()
