"""
Save/load API for :class:`qlat.CompressedEigenSystemData`.\n
The suite is rank-aware: every test runs at one and at two ranks (``mpiexec -n
2 ... python3 -m pytest -n 0 tests/test_compressed_eigen.py``).  Archives are
generated for the current node decomposition so no binary fixture is needed.
"""

import inspect
import os
import unittest
import zlib
from pathlib import Path

import qlat as q

from .helpers import (
    begin_mpi_once,
    collective_tmp_dir,
    get_size_node,
    remove_tmp_dir,
)

### -------------------------------------------------------------------

# Minimal valid fixture parameters; no FP16 coefficients.
FIXTURE_NODE_SITE = (2, 2, 2, 2)
FIXTURE_BLOCK_SITE = (2, 2, 2, 2)
FIXTURE_LS = 1
FIXTURE_NEIG = 1
FIXTURE_NKEEP = 1
FIXTURE_NKEEP_SINGLE = 1
FIXTURE_FP16_COEF_EXP_SHARE_FLOATS = 24

def _volume(coordinate):
    return coordinate[0] * coordinate[1] * coordinate[2] * coordinate[3]

def _fixture_layout(node_site=None, block_site=None):
    if node_site is None:
        node_site = FIXTURE_NODE_SITE
    if block_site is None:
        block_site = FIXTURE_BLOCK_SITE
    node_site = tuple(int(x) for x in node_site)
    block_site = tuple(int(x) for x in block_site)
    assert all(node_site[i] % block_site[i] == 0 for i in range(4))
    node_block = tuple(node_site[i] // block_site[i] for i in range(4))
    blocks = _volume(node_block)
    basis_c_size = (_volume(block_site) // 2) * FIXTURE_LS * 12
    basis_size_single = basis_c_size * 8
    bases_size_single = FIXTURE_NKEEP_SINGLE * basis_size_single
    coef_size = FIXTURE_NKEEP_SINGLE * 8
    end_offset = bases_size_single + FIXTURE_NEIG * coef_size
    return {
        "node_site": node_site,
        "block_site": block_site,
        "node_block": node_block,
        "blocks": blocks,
        "end_offset": end_offset,
        "node_file_size": blocks * end_offset,
    }

def _node_relpath(idx, num_node):
    # Mirrors compute_dist_file_dir_id from field-archive.h (32 directories).
    ndir = min(num_node, 32)
    dir_size = (num_node - 1) // ndir + 1
    return f"{idx // dir_size:02d}/{idx:010d}.compressed"

def _node_payload(idx, node_file_size=None):
    if node_file_size is None:
        node_file_size = _fixture_layout()["node_file_size"]
    return bytes(((idx + 1) * 37 + i * 11) & 0xFF for i in range(node_file_size))

def _metadata_text(size_node, node_crcs, node_site=None, block_site=None):
    layout = _fixture_layout(node_site, block_site)
    node_site = layout["node_site"]
    block_site = layout["block_site"]
    total_site = tuple(node_site[i] * size_node[i] for i in range(4))
    lines = []
    for i in range(4):
        lines.append(f"s[{i}] = {node_site[i]}\n")
    lines.append(f"s[4] = {FIXTURE_LS}\n")
    for i in range(4):
        lines.append(f"b[{i}] = {block_site[i]}\n")
    lines.append(f"b[4] = {FIXTURE_LS}\n")
    for i in range(4):
        lines.append(f"nb[{i}] = {layout['node_block'][i]}\n")
    lines.append("nb[4] = 1\n")
    lines.append(f"neig = {FIXTURE_NEIG}\n")
    lines.append(f"nkeep = {FIXTURE_NKEEP}\n")
    lines.append(f"nkeep_single = {FIXTURE_NKEEP_SINGLE}\n")
    lines.append(f"blocks = {layout['blocks']}\n")
    lines.append(f"FP16_COEF_EXP_SHARE_FLOATS = {FIXTURE_FP16_COEF_EXP_SHARE_FLOATS}\n")
    for idx, crc in enumerate(node_crcs):
        lines.append(f"crc32[{idx}] = {crc:08X}\n")
    for i in range(4):
        lines.append(f"gs[{i}] = {total_site[i]}\n")
    lines.append(f"gs[4] = {FIXTURE_LS}\n")
    return "".join(lines)

def _eigen_values_text(eigen_values):
    return "".join(
        [f"{len(eigen_values)}\n"] + [f"{value:.20E}\n" for value in eigen_values]
    )

def _write_fixture(
    root,
    size_node=None,
    *,
    crc_invert=False,
    crc_invert_node=None,
    eigen_values=None,
    node_site=None,
    block_site=None,
):
    layout = _fixture_layout(node_site, block_site)
    if size_node is None:
        size_node = get_size_node()
    size_node = tuple(int(x) for x in size_node)
    if eigen_values is None:
        eigen_values = [1.0]
    num_node = _volume(size_node)
    payloads = [_node_payload(idx, layout["node_file_size"]) for idx in range(num_node)]
    crcs = []
    for idx, payload in enumerate(payloads):
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        if crc_invert or (crc_invert_node is not None and idx == crc_invert_node):
            crc ^= 1
        crcs.append(crc)
    if q.get_id_node() == 0:
        os.makedirs(root, exist_ok=True)
        for idx, payload in enumerate(payloads):
            filename = os.path.join(root, _node_relpath(idx, num_node))
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename, "wb") as fp:
                fp.write(payload)
        metadata = _metadata_text(
            size_node,
            crcs,
            node_site=layout["node_site"],
            block_site=layout["block_site"],
        ).encode("ascii")
        with open(os.path.join(root, "metadata.txt"), "wb") as fp:
            fp.write(metadata)
        values = _eigen_values_text(eigen_values).encode("ascii")
        with open(os.path.join(root, "eigen-values.txt"), "wb") as fp:
            fp.write(values)
    q.get_comm().Barrier()

def _expected_files(num_node):
    files = {"metadata.txt", "eigen-values.txt"}
    for idx in range(num_node):
        files.add(_node_relpath(idx, num_node))
    return files

def _read_tree(root):
    files = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            filename_full = os.path.join(dirpath, filename)
            rel = os.path.relpath(filename_full, root).replace(os.sep, "/")
            with open(filename_full, "rb") as fp:
                files[rel] = fp.read()
    return files

def _remove_on_rank0(path):
    if q.get_id_node() == 0:
        os.remove(path)
    q.get_comm().Barrier()

def _write_eigen_values_on_rank0(root, text):
    if q.get_id_node() == 0:
        with open(os.path.join(root, "eigen-values.txt"), "w", encoding="ascii") as fp:
            fp.write(text)
    q.get_comm().Barrier()

def _write_metadata_on_rank0(root, text):
    if q.get_id_node() == 0:
        with open(os.path.join(root, "metadata.txt"), "w", encoding="ascii") as fp:
            fp.write(text)
    q.get_comm().Barrier()

### -------------------------------------------------------------------

def setUpModule():
    begin_mpi_once()

### -------------------------------------------------------------------

class TestCompressedEigenSystemData(unittest.TestCase):
    """Public save/load contract of CompressedEigenSystemData."""

    def _new_temp_dir(self):
        directory = collective_tmp_dir()
        self.addCleanup(remove_tmp_dir, directory)
        self.addCleanup(q.get_comm().Barrier)
        return directory

    def test_export_and_signatures(self):
        cls = q.CompressedEigenSystemData
        self.assertTrue(inspect.isclass(cls))
        self.assertEqual(cls.__module__, "qlat.fields_io")
        self.assertEqual(list(inspect.signature(cls).parameters), [])
        self.assertEqual(list(inspect.signature(cls.load).parameters), ["self", "path"])
        self.assertEqual(list(inspect.signature(cls.save).parameters), ["self", "path"])
        obj = cls()
        self.assertTrue(callable(obj.load))
        self.assertTrue(callable(obj.save))
        with self.assertRaises(TypeError):
            cls(1)
        for name in (
            "compress",
            "decompress",
            "eigen_system_repartition",
            "check_compressed_eigen_vectors",
            "metadata",
            "eigen_values",
            "data",
            "raw_payload",
            "to_bytes",
        ):
            self.assertFalse(hasattr(obj, name), name)

    def test_round_trip_preserves_archive(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        output_dir = os.path.join(directory, "output")
        _write_fixture(input_dir)
        input_tree = _read_tree(input_dir)
        num_node = q.get_num_node()
        self.assertEqual(set(input_tree), _expected_files(num_node))
        obj = q.CompressedEigenSystemData()
        self.assertIs(obj.load(input_dir), obj)
        self.assertIsNone(obj.save(output_dir))
        output_tree = _read_tree(output_dir)
        self.assertEqual(set(output_tree), _expected_files(num_node))
        self.assertEqual(output_tree, input_tree)
        self.assertFalse(q.check_compressed_eigen_vectors(output_dir))

    def test_multi_block_per_node_round_trip(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        output_dir = os.path.join(directory, "output")
        layout = _fixture_layout(node_site=(4, 4, 4, 2), block_site=(2, 2, 2, 2))
        self.assertEqual(layout["blocks"], 8)
        _write_fixture(
            input_dir,
            node_site=(4, 4, 4, 2),
            block_site=(2, 2, 2, 2),
        )
        input_tree = _read_tree(input_dir)
        num_node = q.get_num_node()
        self.assertEqual(set(input_tree), _expected_files(num_node))
        obj = q.CompressedEigenSystemData()
        self.assertIs(obj.load(input_dir), obj)
        self.assertIsNone(obj.save(output_dir))
        output_tree = _read_tree(output_dir)
        self.assertEqual(set(output_tree), _expected_files(num_node))
        self.assertEqual(output_tree, input_tree)
        self.assertFalse(q.check_compressed_eigen_vectors(output_dir))

    def test_load_back_second_save_is_byte_stable(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        first_dir = os.path.join(directory, "first")
        second_dir = os.path.join(directory, "second")
        _write_fixture(input_dir)
        first = q.CompressedEigenSystemData()
        first.load(input_dir)
        first.save(first_dir)
        second = q.CompressedEigenSystemData()
        self.assertIs(second.load(first_dir), second)
        self.assertIsNone(second.save(second_dir))
        self.assertEqual(_read_tree(first_dir), _read_tree(second_dir))

    def test_accepts_str_bytes_pathlike_paths(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        input_tree = _read_tree(input_dir)
        for label in ("str", "bytes", "pathlike"):
            output_dir = os.path.join(directory, f"output-{label}")
            if label == "str":
                in_path = input_dir
                out_path = output_dir
            elif label == "bytes":
                in_path = os.fsencode(input_dir)
                out_path = os.fsencode(output_dir)
            else:
                in_path = Path(input_dir)
                out_path = Path(output_dir)
            with self.subTest(path_type=label):
                obj = q.CompressedEigenSystemData()
                self.assertIs(obj.load(in_path), obj)
                self.assertIsNone(obj.save(out_path))
                self.assertEqual(_read_tree(output_dir), input_tree)

    def test_rejects_invalid_paths(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        obj = q.CompressedEigenSystemData()
        obj.load(input_dir)
        cases = (
            ("none", None, TypeError),
            ("int", 17, TypeError),
            ("list", ["path"], TypeError),
            ("empty-str", "", ValueError),
            ("empty-bytes", b"", ValueError),
            ("nul-str", "path\x00name", ValueError),
            ("nul-bytes", b"path\x00name", ValueError),
        )
        for label, value, expected in cases:
            with self.subTest(path=label):
                with self.assertRaises(expected):
                    obj.load(value)
                with self.assertRaises(expected):
                    obj.save(value)

    def test_missing_metadata_raises_file_not_found(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        _remove_on_rank0(os.path.join(input_dir, "metadata.txt"))
        with self.assertRaises(FileNotFoundError):
            q.CompressedEigenSystemData().load(input_dir)

    def test_missing_eigen_values_raises_file_not_found(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        _remove_on_rank0(os.path.join(input_dir, "eigen-values.txt"))
        with self.assertRaises(FileNotFoundError):
            q.CompressedEigenSystemData().load(input_dir)

    def test_malformed_metadata_raises_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        metadata_path = os.path.join(input_dir, "metadata.txt")
        cases = ("garbage", "truncated", "invalid-number")
        for case in cases:
            if q.get_id_node() == 0:
                with open(metadata_path, "r", encoding="ascii") as fp:
                    valid = fp.read()
                if case == "garbage":
                    metadata = "not compressed-eigen metadata\n"
                elif case == "truncated":
                    metadata = "".join(valid.splitlines(True)[:4])
                else:
                    metadata = valid.replace("s[0] = 2\n", "s[0] = not-a-number\n", 1)
                with open(metadata_path, "w", encoding="ascii") as fp:
                    fp.write(metadata)
            q.get_comm().Barrier()
            with self.subTest(metadata=case), self.assertRaises(ValueError):
                q.CompressedEigenSystemData().load(input_dir)
            q.get_comm().Barrier()

    def test_malformed_metadata_crc_tokens_raise_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        metadata_path = os.path.join(input_dir, "metadata.txt")
        with open(metadata_path, "r", encoding="ascii") as fp:
            valid = fp.read()
        bad_tokens = {
            "non-hex": "ZZZZZZZZ",
            "too-short": "1234567",
            "too-long": "012345678",
            "trailing-garbage": "00000000 x",
            "prefixed": "0x00000000",
            "empty": "",
        }
        for label, token in bad_tokens.items():
            if q.get_id_node() == 0:
                lines = valid.splitlines(True)
                replaced = False
                for idx, line in enumerate(lines):
                    if line.startswith("crc32[0] = "):
                        lines[idx] = f"crc32[0] = {token}\n"
                        replaced = True
                        break
                self.assertTrue(replaced)
                with open(metadata_path, "w", encoding="ascii") as fp:
                    fp.write("".join(lines))
            q.get_comm().Barrier()
            with (
                self.subTest(token=label),
                self.assertRaisesRegex(
                    ValueError, "malformed compressed-eigen metadata"
                ),
            ):
                q.CompressedEigenSystemData().load(input_dir)
            q.get_comm().Barrier()

    def test_missing_metadata_coordinate_entries_raise_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        with open(os.path.join(input_dir, "metadata.txt"), "r", encoding="ascii") as fp:
            valid = fp.read()
        keys = [f"{name}[{i}]" for name in ("s", "b", "nb") for i in range(4)]
        for key in keys:
            prefix = f"{key} = "
            lines = [
                line for line in valid.splitlines(True) if not line.startswith(prefix)
            ]
            _write_metadata_on_rank0(input_dir, "".join(lines))
            with (
                self.subTest(key=key),
                self.assertRaises(ValueError) as ctx,
            ):
                q.CompressedEigenSystemData().load(input_dir)
            self.assertIn(
                f"missing required metadata key '{key}'",
                str(ctx.exception),
            )
            q.get_comm().Barrier()

    def test_missing_metadata_scalar_and_local_keys_raise_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        with open(os.path.join(input_dir, "metadata.txt"), "r", encoding="ascii") as fp:
            valid = fp.read()
        keys = (
            "s[4]",
            "b[4]",
            "nb[4]",
            "neig",
            "nkeep",
            "nkeep_single",
            "blocks",
            "FP16_COEF_EXP_SHARE_FLOATS",
        )
        for key in keys:
            prefix = f"{key} = "
            lines = [
                line for line in valid.splitlines(True) if not line.startswith(prefix)
            ]
            _write_metadata_on_rank0(input_dir, "".join(lines))
            with (
                self.subTest(key=key),
                self.assertRaises(ValueError) as ctx,
            ):
                q.CompressedEigenSystemData().load(input_dir)
            self.assertIn(
                f"missing required metadata key '{key}'",
                str(ctx.exception),
            )
            q.get_comm().Barrier()

    def test_malformed_metadata_scalar_values_raise_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        with open(os.path.join(input_dir, "metadata.txt"), "r", encoding="ascii") as fp:
            valid = fp.read()
        keys = (
            "s[4]",
            "b[4]",
            "nb[4]",
            "neig",
            "nkeep",
            "nkeep_single",
            "blocks",
            "FP16_COEF_EXP_SHARE_FLOATS",
            "gs[4]",
        )
        for key in keys:
            prefix = f"{key} = "
            for label, value in (("blank", ""), ("non-numeric", "not-a-number")):
                lines = [
                    f"{prefix}{value}\n" if line.startswith(prefix) else line
                    for line in valid.splitlines(True)
                ]
                _write_metadata_on_rank0(input_dir, "".join(lines))
                with (
                    self.subTest(key=key, value=label),
                    self.assertRaises(ValueError) as ctx,
                ):
                    q.CompressedEigenSystemData().load(input_dir)
                self.assertIn(
                    "malformed compressed-eigen metadata",
                    str(ctx.exception),
                )
                self.assertIn("invalid integer value", str(ctx.exception))
                q.get_comm().Barrier()

    def test_layout_mismatch_raises_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        current = get_size_node()
        alt = (1, 1, 1, 2) if _volume(current) == 1 else (1, 1, 1, 1)
        self.assertNotEqual(alt, current)
        _write_fixture(input_dir, size_node=alt)
        with self.assertRaisesRegex(ValueError, "eigen_system_repartition"):
            q.CompressedEigenSystemData().load(input_dir)

    def test_wrong_eigen_value_count_raises_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir, eigen_values=[1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "eigen-values"):
            q.CompressedEigenSystemData().load(input_dir)

    def test_malformed_eigen_values_raises_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        cases = {
            "bad-token": "1\nnot-a-number\n",
            "extra-token": "1\n1.0 2.0\n",
            "bad-count": "one\n1.0\n",
            "negative-count": "-1\n",
            "extra-line": "1\n1.0\n2.0\n",
        }
        for case, text in cases.items():
            _write_eigen_values_on_rank0(input_dir, text)
            with (
                self.subTest(case=case),
                self.assertRaisesRegex(ValueError, "eigen-values"),
            ):
                q.CompressedEigenSystemData().load(input_dir)
            q.get_comm().Barrier()

    def test_truncated_eigen_values_raises_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        valid = _eigen_values_text([1.0])
        cases = {
            "count-only": "1\n",
            "partial-token": "1\n1.00000000000000000000E\n",
            "missing-terminator": valid[:-1],
            "empty": "",
        }
        for case, text in cases.items():
            _write_eigen_values_on_rank0(input_dir, text)
            with (
                self.subTest(case=case),
                self.assertRaisesRegex(ValueError, "eigen-values"),
            ):
                q.CompressedEigenSystemData().load(input_dir)
            q.get_comm().Barrier()

    def test_crc_mismatch_raises_value_error(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir, crc_invert=True)
        with self.assertRaises(ValueError):
            q.CompressedEigenSystemData().load(input_dir)

    def test_single_node_crc_mismatch_raises_value_error_on_all_ranks(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        bad_idx = q.get_num_node() - 1
        _write_fixture(input_dir, crc_invert_node=bad_idx)
        with self.assertRaisesRegex(ValueError, "CRC"):
            q.CompressedEigenSystemData().load(input_dir)

    def test_missing_node_file_raises_value_error_on_all_ranks(self):
        directory = self._new_temp_dir()
        input_dir = os.path.join(directory, "input")
        _write_fixture(input_dir)
        bad_idx = q.get_num_node() - 1
        _remove_on_rank0(
            os.path.join(input_dir, _node_relpath(bad_idx, q.get_num_node()))
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            q.CompressedEigenSystemData().load(input_dir)

    def test_uninitialized_save_raises_value_error(self):
        directory = self._new_temp_dir()
        output_dir = os.path.join(directory, "output")
        with self.assertRaisesRegex(ValueError, "not initialized"):
            q.CompressedEigenSystemData().save(output_dir)
        self.assertFalse(os.path.exists(output_dir))
