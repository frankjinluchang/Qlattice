"""
Module ``qlat_ref.compressed_eigen``
====================================
Pure-Python reference implementation of the compressed-eigen archive format
specified in ``docs/qlat/formats/compressed-eigen.md``.\n
The archive is a directory containing ``metadata.txt``, ``eigen-values.txt``
and one raw binary node file per node, ``<root>/%02d/%010d.compressed``.  This
module reads the ASCII metadata and eigenvalue list strictly, preflights and
reads every node file (checking its documented size), verifies every zlib
CRC-32, and preserves the opaque compressed node bytes byte-for-byte.  The
basis/coefficient payload is never decoded, re-encoded or recompressed; it is
kept as opaque ``bytes`` and its checksums are computed by ``zlib.crc32``, not
by per-byte Python loops.\n
Public API::\n
    obj = CompressedEigenSystemData()       # uninitialized handle
    obj.load(path) -> obj                    # returns ``self``
    obj.save(path) -> None
    obj.metadata                             # read-only mapping
    obj.eigen_values                         # read-only tuple of floats
    obj.node_site, obj.block_site, obj.ls, obj.node_block, ...\n
``path`` may be ``str``, ``bytes`` or ``os.PathLike``; any other type raises
``TypeError``, and an empty path or a path containing a NUL byte raises
``ValueError``.  Read-only metadata attributes are ``node_site``,
``block_site``, ``ls``, ``node_block``, ``neig``, ``nkeep``, ``nkeep_single``,
``nkeep_fp16``, ``blocks``, ``fp16_coef_exp_share_floats``, ``total_site``,
``total_node`` and ``crc32``.  Accessing them or ``eigen_values`` on an
uninitialized handle raises ``ValueError``.\n
``save`` rebuilds ``metadata.txt`` in the canonical key order with fresh
uppercase node CRCs and every ``gs`` line, and rebuilds ``eigen-values.txt``
from the parsed float values (``%.20E``).  A canonical archive written by qlat
is therefore byte-identical after load followed by save; loading a legacy
archive and saving canonicalizes metadata/eigen-values while preserving the
node bytes.  Every output file is written through a sibling ``.partial`` file
and an atomic rename.  The destination directory is created only after the
save-validity checks, and unrelated/stale files already in it are not removed.\n
Deviations from qlat (which has MPI and an opaque handle):\n
* There is no MPI in qlat-ref.  ``load`` and ``save`` are serial and accept
  any archive node grid by default (the grid is taken from ``metadata.txt``
  and the archive's own node files); qlat instead requires the archive node
  grid and the handle node grid to equal the current MPI node grid and checks
  the current node id.  No node-grid or node-id error is raised here.
* qlat's class exposes no metadata, eigenvalue or raw-payload accessors.  This
  reference exposes read-only parsed metadata attributes and ``eigen_values``
  for inspection and tests, but still keeps the node payload private and
  opaque.
* A failed ``load`` leaves the handle and its stored values unchanged, exactly
  as in qlat.  There is no collective all-rank reduction, so the per-rank
  failures qlat raises as collective ``ValueError``s are simply serial
  ``ValueError``s here.
* ``eigen_system_repartition``, ``check_compressed_eigen_vectors`` and FP16
  coefficient encoding are not implemented.  The format's FP16 size formulas
  are still used when computing node-file sizes.\n
Documentation: ``docs/qlat/formats/compressed-eigen.md`` (format) and
``docs/qlat/qlat_fields_io.md`` (the qlat class API this mirrors).
"""

from __future__ import annotations

import math
import os
import re
import types
import zlib
from dataclasses import dataclass

__all__ = ["CompressedEigenSystemData"]

_METADATA_PREFIX = "malformed compressed-eigen metadata: "
_EIGEN_PREFIX = "malformed compressed-eigen eigen-values: "

_INT_TOKEN = re.compile(r"^[+-]?[0-9]+$")
_CRC_TOKEN = re.compile(r"^[0-9A-Fa-f]{8}$")
# A complete decimal floating-point token.  ``float()`` in Python also accepts
# "nan"/"inf"/underscores, which qlat's RealD parser rejects, so the syntax is
# checked explicitly as well as the finiteness of the parsed value.
_REAL_TOKEN = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?$")

_LEGACY_TOTAL_SITE_CANDIDATES = (
    (64, 64, 64, 128),
    (48, 48, 48, 96),
    (48, 48, 48, 64),
    (24, 24, 24, 64),
    (32, 32, 32, 64),
    (16, 16, 16, 32),
)

def _volume(site):
    return int(site[0]) * int(site[1]) * int(site[2]) * int(site[3])

def _fp16_size(float_count, share_floats):
    """Byte size of ``float_count`` FP16 samples, ``share_floats`` per exponent."""
    return (float_count + float_count // share_floats) * 2

def _node_relpath(id_node, total_node):
    """Return ``%02d/%010d.compressed`` for a node index (32-directory cap)."""
    ndir = min(total_node, 32)
    dir_size = (total_node - 1) // ndir + 1
    return "%02d/%010d.compressed" % (id_node // dir_size, id_node)

@dataclass(frozen=True)
class _Metadata:
    node_site: tuple[int, int, int, int]
    block_site: tuple[int, int, int, int]
    ls: int
    node_block: tuple[int, int, int, int]
    neig: int
    nkeep: int
    nkeep_single: int
    blocks: int
    fp16_coef_exp_share_floats: int
    total_site: tuple[int, int, int, int]
    total_node: int
    crc32: tuple[int, ...]

    @property
    def nkeep_fp16(self):
        return self.nkeep - self.nkeep_single

    @property
    def total_block(self):
        return tuple(self.total_site[i] // self.block_site[i] for i in range(4))

    @property
    def end_offset(self):
        block_vol_eo = _volume(self.block_site) // 2
        basis_c_size = block_vol_eo * self.ls * 12
        basis_size_single = basis_c_size * 8
        basis_size_fp16 = _fp16_size(2 * basis_c_size, 24)
        coef_size_single = self.nkeep_single * 8
        coef_size_fp16 = _fp16_size(
            2 * self.nkeep_fp16, self.fp16_coef_exp_share_floats
        )
        bases_size_single = self.nkeep_single * basis_size_single
        bases_size_fp16 = self.nkeep_fp16 * basis_size_fp16
        return (
            bases_size_single
            + bases_size_fp16
            + self.neig * (coef_size_single + coef_size_fp16)
        )

    @property
    def node_file_size(self):
        return self.blocks * self.end_offset

def _parse_int_token(token, what):
    token = token.strip()
    if not _INT_TOKEN.match(token):
        raise ValueError(_METADATA_PREFIX + f"{what} {token!r} is not an integer")
    return int(token, 10)

def _metadata_int(entries, key, what=None):
    if key not in entries:
        raise ValueError(_METADATA_PREFIX + f"missing required metadata key {key!r}")
    return _parse_int_token(entries[key], what or (f"metadata key {key!r}"))

def _parse_metadata(data):
    """Parse and validate ``metadata.txt`` bytes, returning :class:`_Metadata`."""
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(_METADATA_PREFIX + f"file is not ASCII: {exc}") from None
    #
    # The file is key-based: unknown lines (including blank lines and
    # comment-like lines without the exact "key = value" shape) are ignored.
    # A known key is recognized only as the exact canonical prefix ``key = ``;
    # the first occurrence of a key wins, matching qlat's rank-0 reader.
    entries = {}
    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r")
        if " = " not in line:
            continue
        key, value = line.split(" = ", 1)
        if key not in entries:
            entries[key] = value
    for key in ("s[0]", "s[1]", "s[2]", "s[3]", "s[4]"):
        _metadata_int(entries, key)
    for key in ("b[0]", "b[1]", "b[2]", "b[3]", "b[4]"):
        _metadata_int(entries, key)
    for key in ("nb[0]", "nb[1]", "nb[2]", "nb[3]", "nb[4]"):
        _metadata_int(entries, key)
    node_site = tuple(_metadata_int(entries, "s[%d]" % i) for i in range(4))
    ls = _metadata_int(entries, "s[4]")
    block_site = tuple(_metadata_int(entries, "b[%d]" % i) for i in range(4))
    block_site_ls = _metadata_int(entries, "b[4]")
    node_block = tuple(_metadata_int(entries, "nb[%d]" % i) for i in range(4))
    nb_ls = _metadata_int(entries, "nb[4]")
    neig = _metadata_int(entries, "neig")
    nkeep = _metadata_int(entries, "nkeep")
    nkeep_single = _metadata_int(entries, "nkeep_single")
    blocks = _metadata_int(entries, "blocks")
    nsc = _metadata_int(entries, "FP16_COEF_EXP_SHARE_FLOATS")
    for i in range(4):
        if node_site[i] <= 0:
            raise ValueError(_METADATA_PREFIX + "s[%d] (node_site) must be > 0" % i)
        if block_site[i] <= 0:
            raise ValueError(_METADATA_PREFIX + "b[%d] (block_site) must be > 0" % i)
        if node_block[i] <= 0:
            raise ValueError(_METADATA_PREFIX + "nb[%d] (node_block) must be > 0" % i)
        if node_site[i] != node_block[i] * block_site[i]:
            raise ValueError(
                _METADATA_PREFIX
                + "s[%d] (node_site) must equal nb[%d] * b[%d] (block_site)" % (i, i, i)
            )
    if ls <= 0:
        raise ValueError(_METADATA_PREFIX + "s[4] (ls) must be > 0")
    if block_site_ls != ls:
        raise ValueError(_METADATA_PREFIX + "b[4] must equal ls (s[4])")
    if nb_ls != 1:
        raise ValueError(_METADATA_PREFIX + "nb[4] must be 1")
    if neig < 0:
        raise ValueError(_METADATA_PREFIX + "neig must be >= 0")
    if nkeep < 0:
        raise ValueError(_METADATA_PREFIX + "nkeep must be >= 0")
    if nkeep_single < 0:
        raise ValueError(_METADATA_PREFIX + "nkeep_single must be >= 0")
    if nkeep_single > nkeep:
        raise ValueError(_METADATA_PREFIX + "nkeep_single must be <= nkeep")
    if blocks != _volume(node_block):
        raise ValueError(
            _METADATA_PREFIX
            + "blocks must equal volume(node_block) = volume(node_site / block_site)"
        )
    if nsc <= 0:
        raise ValueError(_METADATA_PREFIX + "FP16_COEF_EXP_SHARE_FLOATS must be > 0")
    #
    # CRC entries are read consecutively; a gap ends the list.
    crc_values = []
    while True:
        key = "crc32[%d]" % len(crc_values)
        if key not in entries:
            break
        token = entries[key].strip()
        if not _CRC_TOKEN.match(token):
            raise ValueError(
                _METADATA_PREFIX
                + "crc32[%d] must be exactly eight hexadecimal digits, got %r"
                % (len(crc_values), token)
            )
        crc_values.append(int(token, 16))
    ncrcs = len(crc_values)
    if "gs[4]" in entries:
        gs_ls = _parse_int_token(entries["gs[4]"], "metadata key 'gs[4]'")
        if gs_ls != ls:
            raise ValueError(_METADATA_PREFIX + "gs[4] must equal ls (s[4])")
    gs_sites = [entries.get("gs[%d]" % i) for i in range(4)]
    if all(value is not None for value in gs_sites):
        total_site = tuple(
            _parse_int_token(gs_sites[i], "metadata key 'gs[%d]'" % i) for i in range(4)
        )
    elif any(value is not None for value in gs_sites):
        raise ValueError(
            _METADATA_PREFIX + "gs[0..3] must either all be present or all be absent"
        )
    else:
        # Legacy archives without gs: reconstruct total_site from ncrcs.
        global_volume = ncrcs * _volume(node_site)
        total_site = None
        for candidate in _LEGACY_TOTAL_SITE_CANDIDATES:
            if _volume(candidate) == global_volume:
                total_site = candidate
                break
        if total_site is None:
            fallback = list(node_site)
            fallback[3] *= ncrcs
            total_site = tuple(fallback)
            if _volume(total_site) != global_volume:
                raise ValueError(
                    _METADATA_PREFIX
                    + "cannot reconstruct total_site from ncrcs and node_site"
                )
    for i in range(4):
        if total_site[i] <= 0:
            raise ValueError(_METADATA_PREFIX + "gs[%d] (total_site) must be > 0" % i)
        if total_site[i] % node_site[i] != 0:
            raise ValueError(
                _METADATA_PREFIX
                + "gs[%d] (total_site) must be divisible by s[%d] (node_site)" % (i, i)
            )
    total_node = _volume(tuple(total_site[i] // node_site[i] for i in range(4)))
    if total_node <= 0:
        raise ValueError(_METADATA_PREFIX + "total node count must be > 0")
    if _volume(total_site) != ncrcs * _volume(node_site):
        raise ValueError(
            _METADATA_PREFIX
            + "volume(total_site) must equal (number of crc32 entries) * volume(node_site)"
        )
    if ncrcs > total_node:
        raise ValueError(
            _METADATA_PREFIX + "metadata has more crc32 entries than archive nodes"
        )
    if len(crc_values) < total_node:
        crc_values.extend([0] * (total_node - len(crc_values)))
    return _Metadata(
        node_site=tuple(node_site),
        block_site=tuple(block_site),
        ls=ls,
        node_block=tuple(node_block),
        neig=neig,
        nkeep=nkeep,
        nkeep_single=nkeep_single,
        blocks=blocks,
        fp16_coef_exp_share_floats=nsc,
        total_site=tuple(total_site),
        total_node=total_node,
        crc32=tuple(crc_values),
    )

def _parse_real_token(token, line_index):
    token = token.strip()
    if not _REAL_TOKEN.match(token):
        raise ValueError(
            _EIGEN_PREFIX
            + "eigen-values token %r at index %d is not a valid number"
            % (token, line_index)
        )
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(
            _EIGEN_PREFIX
            + "eigen-values token %r at index %d is not a finite RealD value"
            % (token, line_index)
        )
    return value

def _parse_eigen_values(data):
    """Strictly parse ``eigen-values.txt`` bytes, returning a list of floats."""
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(_EIGEN_PREFIX + f"file is not ASCII: {exc}") from None
    if text == "":
        raise ValueError(_EIGEN_PREFIX + "file is empty")
    if not text.endswith("\n"):
        raise ValueError(_EIGEN_PREFIX + "last line is missing a newline terminator")
    lines = text[:-1].split("\n")
    # Accept CRLF line endings (the terminal LF has already been consumed).
    lines = [line.rstrip("\r") for line in lines]
    count_tokens = lines[0].split()
    if len(count_tokens) != 1:
        raise ValueError(_EIGEN_PREFIX + "count line must contain exactly one token")
    count_token = count_tokens[0]
    if not _INT_TOKEN.match(count_token):
        raise ValueError(
            _EIGEN_PREFIX + f"count token {count_token!r} is not an integer"
        )
    count = int(count_token, 10)
    if count < 0:
        raise ValueError(_EIGEN_PREFIX + "count must be non-negative")
    value_lines = lines[1:]
    if len(value_lines) != count:
        raise ValueError(
            _EIGEN_PREFIX
            + "file contains %d value line(s) but its count is %d"
            % (len(value_lines), count)
        )
    values = []
    for index, line in enumerate(value_lines):
        tokens = line.split()
        if len(tokens) != 1:
            raise ValueError(
                _EIGEN_PREFIX
                + "eigen-values line %d must contain exactly one token" % (index + 1,)
            )
        values.append(_parse_real_token(tokens[0], index))
    return values

def _format_metadata(meta, node_crcs):
    lines = []
    for i in range(4):
        lines.append("s[%d] = %d\n" % (i, meta.node_site[i]))
    lines.append("s[4] = %d\n" % meta.ls)
    for i in range(4):
        lines.append("b[%d] = %d\n" % (i, meta.block_site[i]))
    lines.append("b[4] = %d\n" % meta.ls)
    for i in range(4):
        lines.append("nb[%d] = %d\n" % (i, meta.node_block[i]))
    lines.append("nb[4] = 1\n")
    lines.append("neig = %d\n" % meta.neig)
    lines.append("nkeep = %d\n" % meta.nkeep)
    lines.append("nkeep_single = %d\n" % meta.nkeep_single)
    lines.append("blocks = %d\n" % meta.blocks)
    lines.append("FP16_COEF_EXP_SHARE_FLOATS = %d\n" % meta.fp16_coef_exp_share_floats)
    for i, crc in enumerate(node_crcs):
        lines.append("crc32[%d] = %08X\n" % (i, crc))
    for i in range(4):
        lines.append("gs[%d] = %d\n" % (i, meta.total_site[i]))
    lines.append("gs[4] = %d\n" % meta.ls)
    return "".join(lines)

def _format_eigen_values(values):
    return "%d\n" % len(values) + "".join(f"{value:.20E}\n" for value in values)

def _write_atomic(path, data):
    tmp_path = path + ".partial"
    with open(tmp_path, "wb") as fp:
        fp.write(data)
    os.replace(tmp_path, path)

def _validate_path(path):
    if isinstance(path, (str, bytes)):
        raw = path
    elif isinstance(path, os.PathLike):
        try:
            raw = os.fspath(path)
        except TypeError:
            raise TypeError(
                "CompressedEigenSystemData: path must be str, bytes or os.PathLike"
            ) from None
        if not isinstance(raw, (str, bytes)):
            raise TypeError(
                "CompressedEigenSystemData: path must be str, bytes or os.PathLike"
            )
    else:
        raise TypeError(
            "CompressedEigenSystemData: path must be str, bytes or os.PathLike"
        )
    if isinstance(raw, bytes):
        if raw == b"":
            raise ValueError("CompressedEigenSystemData: path must not be empty")
        if b"\x00" in raw:
            raise ValueError(
                "CompressedEigenSystemData: path must not contain a NUL byte"
            )
        return os.fsdecode(raw)
    if raw == "":
        raise ValueError("CompressedEigenSystemData: path must not be empty")
    if "\x00" in raw:
        raise ValueError("CompressedEigenSystemData: path must not contain a NUL byte")
    return raw

class CompressedEigenSystemData:
    """Compressed-eigen archive handle; see the module docstring."""

    def __init__(self):
        self._metadata = None
        self._eigen_values = ()
        self._node_payloads = ()

    def _require_loaded(self):
        if self._metadata is None:
            raise ValueError(
                "CompressedEigenSystemData: handle is not initialized; load an archive first"
            )
        return self._metadata

    @property
    def metadata(self):
        """Read-only mapping of the parsed archive metadata fields."""
        meta = self._require_loaded()
        return types.MappingProxyType(
            {
                "node_site": meta.node_site,
                "block_site": meta.block_site,
                "ls": meta.ls,
                "node_block": meta.node_block,
                "neig": meta.neig,
                "nkeep": meta.nkeep,
                "nkeep_single": meta.nkeep_single,
                "nkeep_fp16": meta.nkeep_fp16,
                "blocks": meta.blocks,
                "fp16_coef_exp_share_floats": meta.fp16_coef_exp_share_floats,
                "total_site": meta.total_site,
                "total_node": meta.total_node,
                "crc32": meta.crc32,
            }
        )

    @property
    def eigen_values(self):
        """Read-only tuple of the loaded eigenvalue values."""
        self._require_loaded()
        return self._eigen_values

    @property
    def node_site(self):
        return self._require_loaded().node_site

    @property
    def block_site(self):
        return self._require_loaded().block_site

    @property
    def ls(self):
        return self._require_loaded().ls

    @property
    def node_block(self):
        return self._require_loaded().node_block

    @property
    def neig(self):
        return self._require_loaded().neig

    @property
    def nkeep(self):
        return self._require_loaded().nkeep

    @property
    def nkeep_single(self):
        return self._require_loaded().nkeep_single

    @property
    def nkeep_fp16(self):
        return self._require_loaded().nkeep_fp16

    @property
    def blocks(self):
        return self._require_loaded().blocks

    @property
    def fp16_coef_exp_share_floats(self):
        return self._require_loaded().fp16_coef_exp_share_floats

    @property
    def total_site(self):
        return self._require_loaded().total_site

    @property
    def total_node(self):
        return self._require_loaded().total_node

    @property
    def crc32(self):
        return self._require_loaded().crc32

    def load(self, path):
        """Load the compressed-eigen archive at ``path`` and return ``self``.\n
        The archive may use any node grid (qlat-ref is serial; see the module
        docstring).  All validation is performed before the handle state is
        replaced, so a failed load leaves a previously loaded handle usable.
        """
        root = _validate_path(path)
        metadata_path = os.path.join(root, "metadata.txt")
        eigen_path = os.path.join(root, "eigen-values.txt")
        # Check both top-level files before parsing metadata, matching qlat's
        # observed failure order: missing metadata.txt, then missing
        # eigen-values.txt, then malformed metadata.
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(
                f"CompressedEigenSystemData.load: {metadata_path!r} does not exist"
            )
        if not os.path.isfile(eigen_path):
            raise FileNotFoundError(
                f"CompressedEigenSystemData.load: {eigen_path!r} does not exist"
            )
        with open(metadata_path, "rb") as fp:
            metadata = _parse_metadata(fp.read())
        with open(eigen_path, "rb") as fp:
            eigen_values = _parse_eigen_values(fp.read())
        if len(eigen_values) != metadata.neig:
            raise ValueError(
                "CompressedEigenSystemData.load: found %d eigen-values but metadata neig is %d"
                % (len(eigen_values), metadata.neig)
            )
        relpaths = [
            _node_relpath(i, metadata.total_node) for i in range(metadata.total_node)
        ]
        missing = [
            rel for rel in relpaths if not os.path.isfile(os.path.join(root, rel))
        ]
        if missing:
            raise ValueError(
                "CompressedEigenSystemData.load: found %d missing node block file(s) under %r"
                % (len(missing), root)
            )
        expected_size = metadata.node_file_size
        payloads = []
        for rel in relpaths:
            node_path = os.path.join(root, rel)
            try:
                with open(node_path, "rb") as fp:
                    payload = fp.read()
            except OSError:
                raise ValueError(
                    f"CompressedEigenSystemData.load: failed to load one or more node blocks under {root!r}"
                ) from None
            if len(payload) != expected_size:
                raise ValueError(
                    f"CompressedEigenSystemData.load: failed to load one or more node blocks under {root!r}"
                )
            payloads.append(payload)
        for index, (payload, stored_crc) in enumerate(zip(payloads, metadata.crc32)):
            read_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if read_crc != stored_crc:
                raise ValueError(
                    "CompressedEigenSystemData.load: node block CRC mismatch at index %d "
                    "(archive=%08X, read=%08X)" % (index, stored_crc, read_crc)
                )
        self._metadata = metadata
        self._eigen_values = tuple(eigen_values)
        self._node_payloads = tuple(payloads)
        return self

    def save(self, path):
        """Save the loaded archive canonically at ``path``."""
        root = _validate_path(path)
        metadata = self._require_loaded()
        if len(self._eigen_values) != metadata.neig:
            raise ValueError(
                "CompressedEigenSystemData.save: eigenvalue count %d does not match metadata neig %d"
                % (len(self._eigen_values), metadata.neig)
            )
        node_crcs = [
            zlib.crc32(payload) & 0xFFFFFFFF for payload in self._node_payloads
        ]
        metadata_text = _format_metadata(metadata, node_crcs)
        eigen_text = _format_eigen_values(self._eigen_values)
        metadata_bytes = metadata_text.encode("ascii")
        eigen_bytes = eigen_text.encode("ascii")
        #
        # qlat-ref is serial and has no node grid to agree with; write every
        # node file in the archive.
        os.makedirs(root, exist_ok=True)
        for index, payload in enumerate(self._node_payloads):
            rel = _node_relpath(index, metadata.total_node)
            node_path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(node_path), exist_ok=True)
            _write_atomic(node_path, payload)
        _write_atomic(os.path.join(root, "metadata.txt"), metadata_bytes)
        _write_atomic(os.path.join(root, "eigen-values.txt"), eigen_bytes)
