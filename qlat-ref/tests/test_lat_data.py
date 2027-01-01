"""
``.lat`` format compliance tests for :mod:`qlat_ref.lat_data`.\n
These tests are qlat-free and use only NumPy plus the standard library.  They
cover the documented limits, metadata restrictions, trailing-payload and
directory rules in ``docs/qlat-utils/formats/lat.md``.
"""

import shutil
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import qlat_ref as q
from qlat_ref import lat_data as ldmod

_KIND_HEADERS = {
    "RealD": b"#!/usr/bin/env lat-io-glimpse\n",
    "RealF": b"#!/usr/bin/env lat-io-real-f-glimpse\n",
    "Int": b"#!/usr/bin/env lat-io-int-glimpse\n",
    "Long": b"#!/usr/bin/env lat-io-long-glimpse\n",
    "Char": b"#!/usr/bin/env lat-io-char-glimpse\n",
}

def make_lat_content(dims, payload=b"", *, kind="RealD", data_size=None):
    """Build a minimal ``.lat`` byte string with the given wire dimensions."""
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    if data_size is None:
        data_size = len(payload)
    parts = [
        _KIND_HEADERS[kind],
        b"data_size\n",
        f"{data_size}\n".encode("ascii"),
        f"ndim: {len(dims)}\n".encode("ascii"),
    ]
    for name, size, labels in dims:
        line = f'"{name}"[{size}]:'
        for label in labels:
            line += f' "{label}"'
        parts.append((line + "\n").encode("utf-8"))
    parts.append(f"crc32: {crc:08X}\n".encode("ascii"))
    parts.append(b"END_HEADER\n")
    return b"".join(parts) + payload

class LatDataPayloadRulesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qlat-ref-latdata-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _trailing_bytes_fixture(self):
        ld = q.LatData(dtype=q.DataType.RealD)
        ld.from_numpy(np.array([1.0, -2.5, 3.25], dtype=np.float64), dim_names=["x"])
        return ld, ld.save_str()

    def test_load_ignores_bytes_after_declared_payload(self):
        ld, blob = self._trailing_bytes_fixture()
        trailing = b"\x00\x01JUNK-TRAILING-BYTES\n"
        loaded = q.LatData().load_str(blob + trailing)
        self.assertEqual(loaded.dtype, q.DataType.RealD)
        self.assertEqual(loaded.shape, (3,))
        self.assertEqual(loaded.dim_names(), ["x"])
        np.testing.assert_array_equal(np.asarray(loaded), np.asarray(ld))
        path = self.tmp / "trailing.lat"
        path.write_bytes(blob + trailing)
        loaded_file = q.load_lat_data(str(path))
        np.testing.assert_array_equal(np.asarray(loaded_file), np.asarray(ld))
        self.assertEqual(path.read_bytes(), blob + trailing)

    def test_load_rejects_truncated_declared_payload(self):
        _ld, blob = self._trailing_bytes_fixture()
        with self.assertRaisesRegex(ValueError, "truncated payload"):
            q.LatData().load_str(blob[:-1])
        path = self.tmp / "truncated.lat"
        path.write_bytes(blob[:-1])
        with self.assertRaisesRegex(ValueError, "truncated payload"):
            q.load_lat_data(str(path))

    def test_load_rejects_declared_payload_crc_mismatch(self):
        ld, _blob = self._trailing_bytes_fixture()
        blob = bytearray(ld.save_str())
        payload_start = blob.index(b"END_HEADER\n") + len(b"END_HEADER\n")
        blob[payload_start] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "crc32 mismatch"):
            q.LatData().load_str(bytes(blob))

    def test_save_methods_return_none_and_load_returns_self(self):
        ld, blob = self._trailing_bytes_fixture()
        out = self.tmp / "save.lat"
        self.assertIsNone(ld.save(out))
        self.assertEqual(out.read_bytes(), blob)
        out_node = self.tmp / "save-node.lat"
        self.assertIsNone(ld.save_node(out_node))
        self.assertEqual(out_node.read_bytes(), blob)
        out_wrapper = self.tmp / "save-wrapper.lat"
        self.assertIsNone(q.save_lat_data(str(out_wrapper), ld))
        self.assertEqual(out_wrapper.read_bytes(), blob)
        loaded = q.LatData()
        self.assertIs(loaded.load(out), loaded)
        np.testing.assert_array_equal(np.asarray(loaded), np.asarray(ld))
        loaded_node = q.LatData()
        self.assertIs(loaded_node.load_node(out_node), loaded_node)
        np.testing.assert_array_equal(np.asarray(loaded_node), np.asarray(ld))
        loaded_str = q.LatData()
        self.assertIs(loaded_str.load_str(blob), loaded_str)
        np.testing.assert_array_equal(np.asarray(loaded_str), np.asarray(ld))

    def test_directory_paths_raise_value_error(self):
        with self.assertRaisesRegex(ValueError, "is a directory"):
            q.LatData().load(str(self.tmp))
        with self.assertRaisesRegex(ValueError, "is a directory"):
            q.LatData().load_node(str(self.tmp))
        with self.assertRaisesRegex(ValueError, "is a directory"):
            q.load_lat_data(str(self.tmp))

class LatDataMetadataRulesTest(unittest.TestCase):
    def _real_ld(self, dim_names, values=None, labels=None, dtype=None):
        dtype = dtype or q.DataType.RealD
        if values is None:
            values = np.zeros(
                tuple(1 for _ in dim_names),
                dtype=np.complex128 if dtype.is_complex else np.float64,
            )
        ld = q.LatData(dtype=dtype)
        ld.from_numpy(values, dim_names=dim_names)
        if labels is not None:
            for dim, plabels in zip(ld._dims, labels):
                dim.indices = list(plabels)
        return ld

    def test_save_rejects_unrepresentable_metadata(self):
        bad_pieces = ['a"b', "a\nb", "a\x00b"]
        for bad in bad_pieces:
            with self.subTest(bad=repr(bad)):
                with self.assertRaisesRegex(ValueError, "not representable"):
                    self._real_ld([bad]).save_str()
                with self.assertRaisesRegex(ValueError, "not representable"):
                    self._real_ld(["x"], labels=[[bad]]).save_str()
        ld = self._real_ld(["x"])
        # The in-memory object is unchanged by the failed serialization.
        self.assertEqual(ld.dim_names(), ["x"])
        self.assertEqual(ld.shape, (1,))

    def test_save_rejects_noncomplex_last_re_im_dim(self):
        with self.assertRaisesRegex(ValueError, "non-complex"):
            self._real_ld(["x", "re-im"], values=np.zeros((1, 1))).save_str()

    def test_complex_last_public_re_im_dim_roundtrips(self):
        ld = q.LatData(dtype=q.DataType.ComplexD)
        value = np.array([[1.5 + 2.0j]], dtype=np.complex128)
        ld.from_numpy(value, dim_names=["x", "re-im"])
        blob = ld.save_str()
        loaded = q.LatData().load_str(blob)
        self.assertEqual(loaded.dtype, q.DataType.ComplexD)
        self.assertEqual(loaded.dim_names(), ["x", "re-im"])
        np.testing.assert_array_equal(np.asarray(loaded), value)

    def test_parse_rejects_ambiguous_and_noncomplex_re_im(self):
        # A trailing re-im dim that is not exactly size 2 with labels
        # ["re", "im"] is ambiguous for every element kind.
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            q.LatData().load_str(make_lat_content([("re-im", 2, ["re"])]))
        # An integer header may not carry the complex trailing dim.
        with self.assertRaisesRegex(ValueError, "complex Int/Long/Char"):
            q.LatData().load_str(
                make_lat_content([("re-im", 2, ["re", "im"])], kind="Int")
            )

    def test_name_and_label_1024_byte_boundary(self):
        name = "n" * 1024
        label = "l" * 1024
        ld = self._real_ld([name], labels=[[label]])
        blob = ld.save_str()
        loaded = q.LatData().load_str(blob)
        self.assertEqual(loaded.dim_names(), [name])
        self.assertEqual(loaded.info()[0][2], [label])
        np.testing.assert_array_equal(np.asarray(loaded), np.asarray(ld))
        too_long_name = "n" * 1025
        with self.assertRaisesRegex(ValueError, "dimension name exceeds"):
            self._real_ld([too_long_name]).save_str()
        with self.assertRaisesRegex(ValueError, "dimension name exceeds"):
            q.LatData().load_str(make_lat_content([(too_long_name, 1, [])], b"\0" * 8))
        too_long_label = "l" * 1025
        with self.assertRaisesRegex(ValueError, "label exceeds"):
            self._real_ld(["x"], labels=[[too_long_label]]).save_str()
        with self.assertRaisesRegex(ValueError, "label exceeds"):
            q.LatData().load_str(
                make_lat_content([("x", 1, [too_long_label])], b"\0" * 8)
            )

    def test_parse_rejects_too_many_labels_for_dim(self):
        with self.assertRaisesRegex(ValueError, "labels count exceeds dimension"):
            q.LatData().load_str(make_lat_content([("x", 1, ["a", "b"])], b"\0" * 8))
        with self.assertRaisesRegex(ValueError, "labels count exceeds dimension"):
            self._real_ld(["x"], labels=[["a", "b"]]).save_str()

    def test_parse_rejects_dimension_size_over_limit(self):
        with self.assertRaisesRegex(ValueError, "exceeds 2\\^31-1"):
            q.LatData().load_str(make_lat_content([("x", 2**31, [])]))

    def test_documented_limit_constants(self):
        self.assertEqual(ldmod._LAT_MAX_NDIM, 32)
        self.assertEqual(ldmod._LAT_MAX_DIM_NAME_BYTES, 1024)
        self.assertEqual(ldmod._LAT_MAX_LABEL_BYTES, 1024)
        self.assertEqual(ldmod._LAT_MAX_LABELS_PER_DIM, 1000000)
        self.assertEqual(ldmod._LAT_MAX_TOTAL_LABELS, 4000000)
        self.assertEqual(ldmod._LAT_MAX_DIM_SIZE, 2147483647)
        self.assertEqual(ldmod._LAT_MAX_HEADER_BYTES, 64 * 1024 * 1024)

    def test_labels_per_dimension_uses_documented_threshold(self):
        ld = self._real_ld(["x"], values=np.zeros(3), labels=[["a", "b", "c"]])
        with mock.patch.object(ldmod, "_LAT_MAX_LABELS_PER_DIM", 2):
            with self.assertRaisesRegex(ValueError, "labels count exceeds 1000000"):
                ld.save_str()
        content = make_lat_content([("x", 3, ["a", "b", "c"])], b"\0" * 24)
        with mock.patch.object(ldmod, "_LAT_MAX_LABELS_PER_DIM", 2):
            with self.assertRaisesRegex(ValueError, "labels count exceeds 1000000"):
                q.LatData().load_str(content)

    def test_total_labels_uses_documented_threshold(self):
        ld = self._real_ld(
            ["x", "y"],
            values=np.zeros((2, 2)),
            labels=[["a", "b"], ["c", "d"]],
        )
        with mock.patch.object(ldmod, "_LAT_MAX_TOTAL_LABELS", 3):
            with self.assertRaisesRegex(ValueError, "total labels"):
                ld.save_str()
        content = make_lat_content(
            [("x", 2, ["a", "b"]), ("y", 2, ["c", "d"])], b"\0" * 32
        )
        with mock.patch.object(ldmod, "_LAT_MAX_TOTAL_LABELS", 3):
            with self.assertRaisesRegex(ValueError, "total labels"):
                q.LatData().load_str(content)
        # The hidden complex re-im dimension contributes its two labels.
        complex_ld = q.LatData(dtype=q.DataType.ComplexD)
        complex_ld.from_numpy(
            np.array([1.0 + 0j], dtype=np.complex128), dim_names=["x"]
        )
        complex_ld._dims[0].indices = ["a"]
        with mock.patch.object(ldmod, "_LAT_MAX_TOTAL_LABELS", 2):
            with self.assertRaisesRegex(ValueError, "total labels"):
                complex_ld.save_str()

    def test_dimension_size_limit_on_save(self):
        ld = self._real_ld(["x"], values=np.zeros(6))
        with mock.patch.object(ldmod, "_LAT_MAX_DIM_SIZE", 5):
            with self.assertRaisesRegex(ValueError, "exceeds 2\\^31-1"):
                ld.save_str()

    def test_shape_product_overflow_is_rejected(self):
        # (2^31-1)^3 overflows a signed 64-bit Long before any payload check.
        dims = [("x", 2**31 - 1, []), ("y", 2**31 - 1, []), ("z", 2**31 - 1, [])]
        with self.assertRaisesRegex(ValueError, "shape product overflows"):
            q.LatData().load_str(make_lat_content(dims))
        # A later zero dimension does not excuse an overflowing intermediate
        # product.
        dims_with_zero = dims + [("empty", 0, [])]
        with self.assertRaisesRegex(ValueError, "shape product overflows"):
            q.LatData().load_str(make_lat_content(dims_with_zero))

    def test_payload_size_limit_uses_signed_long(self):
        # With a synthetic signed-Long bound, 20 RealD elements (160 bytes)
        # exceed the bound while the element count itself does not.
        ld = self._real_ld(["x"], values=np.zeros(20))
        with mock.patch.object(ldmod, "_MAX_LONG", 100):
            with self.assertRaisesRegex(ValueError, "payload length"):
                ld.save_str()
        content = make_lat_content([("x", 20, [])], b"\0" * 160)
        with mock.patch.object(ldmod, "_MAX_LONG", 100):
            with self.assertRaisesRegex(ValueError, "payload length"):
                q.LatData().load_str(content)

    def test_header_size_limit_on_save_and_parse(self):
        ld = self._real_ld(["x"], labels=[["label"]])
        blob = ld.save_str()
        with mock.patch.object(ldmod, "_LAT_MAX_HEADER_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "header exceeds"):
                ld.save_str()
            with self.assertRaisesRegex(ValueError, "header exceeds"):
                q.LatData().load_str(blob)

if __name__ == "__main__":
    unittest.main()
