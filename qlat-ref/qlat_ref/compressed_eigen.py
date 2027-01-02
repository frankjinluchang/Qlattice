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
    check_compressed_eigen_vectors(path) -> bool\n
    eigen_system_repartition(new_size_node, path, path_new="") -> bool\n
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
* ``check_compressed_eigen_vectors`` is implemented as a serial node-CRC
  check.  A mismatch renames ``metadata.txt`` to ``metadata.txt.wrong_crc``
  and returns ``True``; the check does not read ``eigen-values.txt`` or
  validate node-file sizes, matching qlat.  Unlike qlat, it has no collective
  error reduction and the rename is serial.
* ``eigen_system_repartition`` is implemented as a serial raw-block
  rearrangement.  The public handle still keeps node payloads opaque and never
  encodes coefficients; qlat's save path likewise copies the loaded compressed
  bytes.  The internal helpers ``_read_floats_fp16``/``_encode_fp16_group``
  implement the documented FP16 group decoder and inverse map with an explicit
  exponent for reference tests.  No automatic exponent selection or on-save
  FP16 re-encoding is provided, because qlat has no encoder to mirror.\n
* The repartition helper validates the full source archive and target grid
  before writing, stages output in a unique sibling directory, and leaves no
  partial destination or fixed-name temporary directory.  qlat's wrapper
  instead writes directly, can leave partial output, has an MPI
  rank/node-count failure, and crashes on some invalid target grids; those
  are not mirrored.  For valid calls, the success, no-op, ``.tmp`` and
  existing-destination return values match qlat.\n
Documentation: ``docs/qlat/formats/compressed-eigen.md`` (format) and
``docs/qlat/qlat_fields_io.md`` (the qlat class API this mirrors).
"""

from __future__ import annotations

import math
import numbers
import os
import re
import shutil
import struct
import tempfile
import types
import zlib
from dataclasses import dataclass

from .base import Coordinate

__all__ = [
    "CompressedEigenSystemData",
    "check_compressed_eigen_vectors",
    "eigen_system_repartition",
]

_METADATA_PREFIX = "malformed compressed-eigen metadata: "
_EIGEN_PREFIX = "malformed compressed-eigen eigen-values: "
_REPARTITION_PREFIX = "eigen_system_repartition: "
_CHECK_PREFIX = "check_compressed_eigen_vectors: "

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

_FP16_BASE = 1.4142135623730950488
_FP16_EXP_BIAS = 32767
_FP16_SAMPLE_MAX = 0xFFFF
_F32 = struct.Struct("<f")

def _volume(site):
    return int(site[0]) * int(site[1]) * int(site[2]) * int(site[3])

def _fp16_size(float_count, share_floats):
    """Byte size of ``float_count`` FP16 samples, ``share_floats`` per exponent."""
    return (float_count + float_count // share_floats) * 2

def _f32(value):
    """Round ``value`` to binary32, mirroring qlat's ``RealF`` arithmetic."""
    try:
        return _F32.unpack(_F32.pack(value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)

def _unmap_fp16_exp(exp):
    """Decode an FP16 exponent word exactly as qlat's ``unmap_fp16_exp``."""
    de = _f32(int(exp) - _FP16_EXP_BIAS)
    try:
        value = math.pow(_FP16_BASE, de)
    except OverflowError:
        value = math.inf
    return _f32(value)

def _fp_unmap(val, min_value, max_value, n):
    """Map one unsigned sample word to a binary32 value (qlat ``fp_unmap``)."""
    min_f = _f32(min_value)
    max_f = _f32(max_value)
    sample = _f32(_f32(val + 0.5) * _f32(max_f - min_f))
    return _f32(min_f + _f32(sample / _f32(n + 1)))

def _fp_map(value, min_value, max_value, n):
    """Map a binary32 value to its sample word (qlat ``fp_map``)."""
    value_f = _f32(value)
    min_f = _f32(min_value)
    max_f = _f32(max_value)
    ratio = _f32(_f32(value_f - min_f) / _f32(max_f - min_f))
    mapped = int(_f32(_f32(n + 1) * ratio))
    if mapped == n + 1:
        mapped = n
    return mapped

def _read_floats_fp16(data, float_count, share_floats):
    """Decode ``float_count`` FP16 samples from ``data`` into a list of floats.\n
    The group layout is qlat's: one little-endian exponent word followed by
    ``share_floats`` little-endian sample words.  ``float_count`` samples occupy
    ``_fp16_size(float_count, share_floats)`` bytes.  Matching qlat's decode
    path, the size is checked before the sample/group divisibility assertion.
    """
    if not isinstance(float_count, int) or isinstance(float_count, bool):
        raise ValueError("float_count must be an integer")
    if not isinstance(share_floats, int) or isinstance(share_floats, bool):
        raise ValueError("share_floats must be an integer")
    if float_count < 0:
        raise ValueError("float_count must be non-negative")
    if share_floats <= 0:
        raise ValueError("share_floats must be positive")
    payload = bytes(data)
    expected = _fp16_size(float_count, share_floats)
    if len(payload) != expected:
        raise ValueError(
            "FP16 data size %d does not match expected %d bytes"
            % (len(payload), expected)
        )
    if float_count % share_floats != 0:
        raise ValueError(
            "FP16 sample count %d is not divisible by share count %d"
            % (float_count, share_floats)
        )
    values = []
    group_bytes = 2 * (share_floats + 1)
    for group_index in range(float_count // share_floats):
        start = group_index * group_bytes
        words = struct.unpack_from("<%dH" % (share_floats + 1), payload, start)
        max_value = _unmap_fp16_exp(words[0])
        min_value = _f32(-max_value)
        for sample in words[1:]:
            values.append(_fp_unmap(sample, min_value, max_value, _FP16_SAMPLE_MAX))
    return values

def _encode_fp16_group(samples, exponent):
    """Encode one FP16 group with an explicit exponent word.\n
    This mirrors the documented inverse ``fp_map`` for a caller-selected
    exponent; it does not choose an exponent, because qlat has no encoder and
    the format does not specify a canonical exponent-selection rule.  Samples
    outside the exponent's representable range raise ``ValueError``.
    """
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise ValueError("exponent must be an integer")
    if not 0 <= exponent <= _FP16_SAMPLE_MAX:
        raise ValueError("exponent must fit in an unsigned 16-bit word")
    samples = list(samples)
    if not samples:
        raise ValueError("an FP16 group must contain at least one sample")
    max_value = _unmap_fp16_exp(exponent)
    if not math.isfinite(max_value) or max_value <= 0.0:
        raise ValueError("exponent does not produce a finite FP16 value range")
    min_value = _f32(-max_value)
    words = [exponent]
    for index, sample in enumerate(samples):
        mapped = _fp_map(sample, min_value, max_value, _FP16_SAMPLE_MAX)
        if mapped < 0 or mapped > _FP16_SAMPLE_MAX:
            raise ValueError(
                "sample %r at index %d is outside the representable FP16 "
                "group range" % (sample, index)
            )
        words.append(mapped)
    return struct.pack("<%dH" % len(words), *words)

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
        return _block_layout(self).end_offset

    @property
    def node_file_size(self):
        return self.blocks * self.end_offset

@dataclass(frozen=True)
class _BlockLayout:
    basis_size_single: int
    basis_size_fp16: int
    coef_size: int
    bases_size_single: int
    bases_size_fp16: int
    end_offset: int

def _block_layout(meta):
    """Return the per-block compressed chunk sizes for ``meta``."""
    block_vol_eo = _volume(meta.block_site) // 2
    basis_c_size = block_vol_eo * meta.ls * 12
    basis_size_single = basis_c_size * 8
    basis_size_fp16 = _fp16_size(2 * basis_c_size, 24)
    coef_size_single = meta.nkeep_single * 8
    coef_size_fp16 = _fp16_size(2 * meta.nkeep_fp16, meta.fp16_coef_exp_share_floats)
    coef_size = coef_size_single + coef_size_fp16
    bases_size_single = meta.nkeep_single * basis_size_single
    bases_size_fp16 = meta.nkeep_fp16 * basis_size_fp16
    end_offset = bases_size_single + bases_size_fp16 + meta.neig * coef_size
    return _BlockLayout(
        basis_size_single=basis_size_single,
        basis_size_fp16=basis_size_fp16,
        coef_size=coef_size,
        bases_size_single=bases_size_single,
        bases_size_fp16=bases_size_fp16,
        end_offset=end_offset,
    )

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

def _validate_path(path, context="CompressedEigenSystemData"):
    if isinstance(path, (str, bytes)):
        raw = path
    elif isinstance(path, os.PathLike):
        try:
            raw = os.fspath(path)
        except TypeError:
            raise TypeError(
                f"{context}: path must be str, bytes or os.PathLike"
            ) from None
        if not isinstance(raw, (str, bytes)):
            raise TypeError(f"{context}: path must be str, bytes or os.PathLike")
    else:
        raise TypeError(f"{context}: path must be str, bytes or os.PathLike")
    if isinstance(raw, bytes):
        if raw == b"":
            raise ValueError(f"{context}: path must not be empty")
        if b"\x00" in raw:
            raise ValueError(f"{context}: path must not contain a NUL byte")
        return os.fsdecode(raw)
    if raw == "":
        raise ValueError(f"{context}: path must not be empty")
    if "\x00" in raw:
        raise ValueError(f"{context}: path must not contain a NUL byte")
    return raw

def _strip_geon_info(path):
    """Strip a trailing ``/geon-info.txt`` path component, as qlat does."""
    suffix = "/geon-info.txt"
    if path.endswith(suffix):
        return path[: -len(suffix)]
    return path

def check_compressed_eigen_vectors(path):
    """Return ``True`` if a compressed-eigen node file fails its CRC check.\n
    The check reads ``metadata.txt`` and every node file only; it does not
    validate node-file sizes or read ``eigen-values.txt``.  On the first CRC
    mismatch it renames ``metadata.txt`` to ``metadata.txt.wrong_crc`` and
    returns ``True``; a valid archive leaves the directory untouched and
    returns ``False``.  A trailing ``/geon-info.txt`` component is stripped
    from ``path`` before the archive is inspected.\n
    ``path`` may be ``str``, ``bytes`` or ``os.PathLike``; any other type
    raises ``TypeError``, and an empty path or one containing a NUL byte
    raises ``ValueError``.  Missing or unreadable ``metadata.txt`` raises
    ``ValueError`` with qlat's ``malformed compressed-eigen metadata``
    prefix; malformed metadata raises the same parse errors as ``load``, and
    a missing or unreadable node file raises ``ValueError``.  This serial
    reference has no MPI reduction, so a failure is raised locally rather than
    collectively; a mismatch in one node still returns ``True`` after all
    nodes are checked.
    """
    root = _strip_geon_info(_validate_path(path, "check_compressed_eigen_vectors"))
    metadata_path = os.path.join(root, "metadata.txt")
    try:
        with open(metadata_path, "rb") as fp:
            metadata_data = fp.read()
    except OSError as exc:
        raise ValueError(
            _METADATA_PREFIX + f"cannot read {metadata_path!r}: {exc.strerror or exc}"
        ) from None
    metadata = _parse_metadata(metadata_data)
    failed = False
    for index in range(metadata.total_node):
        rel = _node_relpath(index, metadata.total_node)
        node_path = os.path.join(root, rel)
        try:
            with open(node_path, "rb") as fp:
                payload = fp.read()
        except OSError as exc:
            raise ValueError(
                _CHECK_PREFIX
                + f"failed to read node block {rel!r} under {root!r}: {exc.strerror or exc}"
            ) from None
        read_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if read_crc != metadata.crc32[index]:
            failed = True
            try:
                os.replace(metadata_path, metadata_path + ".wrong_crc")
            except OSError:
                # qlat's qrename warns and continues when the source was
                # already renamed by an earlier mismatching node.
                pass
    return failed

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

def _trim_trailing_slashes(path):
    trimmed = path.rstrip("/")
    return trimmed or "/"

def _validate_repartition_target(new_size_node):
    """Validate and return a four-positive-int target node grid."""
    if new_size_node is None:
        raise ValueError(
            _REPARTITION_PREFIX
            + "new_size_node must be a Coordinate or a four-element int sequence, got None"
        )
    if isinstance(new_size_node, Coordinate):
        components = new_size_node.to_tuple()
    elif isinstance(new_size_node, (list, tuple)):
        if len(new_size_node) != 4:
            raise ValueError(
                _REPARTITION_PREFIX
                + "new_size_node must have four components, got %d" % len(new_size_node)
            )
        components = tuple(new_size_node)
    else:
        raise ValueError(
            _REPARTITION_PREFIX
            + f"new_size_node must be a Coordinate or a four-element int sequence, got {type(new_size_node).__name__}"
        )
    values = []
    for index, value in enumerate(components):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(
                _REPARTITION_PREFIX
                + "new_size_node[%d] must be an integer, got %r" % (index, value)
            )
        if value <= 0:
            raise ValueError(
                _REPARTITION_PREFIX
                + "new_size_node[%d] must be positive, got %d" % (index, int(value))
            )
        values.append(int(value))
    return tuple(values)

def _coordinate_from_index(index, size):
    """Return the x-fastest coordinate of ``index`` in the box ``size``."""
    coord = []
    for extent in size:
        coord.append(index % extent)
        index //= extent
    return tuple(coord)

def _repartition_geometry(meta, new_size_node):
    """Return the new node site/block geometry for a target node grid."""
    new_node_site = []
    new_node_block = []
    for axis in range(4):
        total = meta.total_site[axis]
        target = new_size_node[axis]
        if total % target != 0:
            raise ValueError(
                _REPARTITION_PREFIX
                + "total_site[%d] = %d is not divisible by new_size_node[%d] = %d"
                % (axis, total, axis, target)
            )
        node_site = total // target
        if node_site <= 0:
            raise ValueError(
                _REPARTITION_PREFIX
                + "derived node_site[%d] must be positive, got %d" % (axis, node_site)
            )
        block = meta.block_site[axis]
        if node_site % block != 0:
            raise ValueError(
                _REPARTITION_PREFIX
                + "derived node_site[%d] = %d must be divisible by block_site[%d] = %d"
                % (axis, node_site, axis, block)
            )
        new_node_site.append(node_site)
        new_node_block.append(node_site // block)
    new_node_block_tuple = tuple(new_node_block)
    return tuple(new_node_site), new_node_block_tuple, _volume(new_node_block_tuple)

def _extract_block_chunks(payload, meta, block_index):
    """Extract one block's ``(single bases, FP16 bases, coefficients)`` bytes."""
    layout = _block_layout(meta)
    node_blocks = meta.blocks
    bases_offset_fp16 = node_blocks * layout.bases_size_single
    coefs_offset = node_blocks * (layout.bases_size_single + layout.bases_size_fp16)
    single_start = block_index * layout.bases_size_single
    single_bases = payload[single_start : single_start + layout.bases_size_single]
    fp16_start = bases_offset_fp16 + block_index * layout.bases_size_fp16
    fp16_bases = payload[fp16_start : fp16_start + layout.bases_size_fp16]
    coefs = []
    for eig_index in range(meta.neig):
        start = (
            coefs_offset
            + eig_index * node_blocks * layout.coef_size
            + block_index * layout.coef_size
        )
        coefs.append(payload[start : start + layout.coef_size])
    return single_bases, fp16_bases, tuple(coefs)

def _assemble_node_payload(chunks, neig):
    """Assemble one new-node payload from block chunks in x-fastest order."""
    single_bases = b"".join(chunk[0] for chunk in chunks)
    fp16_bases = b"".join(chunk[1] for chunk in chunks)
    coefs = b"".join(
        chunk[2][eig_index] for eig_index in range(neig) for chunk in chunks
    )
    return single_bases + fp16_bases + coefs

def _repartition_node_payloads(
    meta, payloads, new_size_node, new_node_block, new_blocks
):
    """Return the new node payloads and CRCs from the source archive."""
    source_grid = tuple(
        meta.total_site[axis] // meta.node_site[axis] for axis in range(4)
    )
    global_chunks = {}
    for node_index in range(meta.total_node):
        node_coord = _coordinate_from_index(node_index, source_grid)
        for local_index in range(meta.blocks):
            local_coord = _coordinate_from_index(local_index, meta.node_block)
            global_coord = tuple(
                node_coord[axis] * meta.node_block[axis] + local_coord[axis]
                for axis in range(4)
            )
            global_chunks[global_coord] = _extract_block_chunks(
                payloads[node_index], meta, local_index
            )
    expected_blocks = _volume(meta.total_block)
    if len(global_chunks) != expected_blocks:
        raise ValueError(
            _REPARTITION_PREFIX
            + "source archive block count does not match its metadata"
        )
    layout = _block_layout(meta)
    expected_size = new_blocks * layout.end_offset
    new_payloads = []
    new_crcs = []
    for node_index in range(_volume(new_size_node)):
        node_coord = _coordinate_from_index(node_index, new_size_node)
        chunks = []
        for local_index in range(new_blocks):
            local_coord = _coordinate_from_index(local_index, new_node_block)
            global_coord = tuple(
                node_coord[axis] * new_node_block[axis] + local_coord[axis]
                for axis in range(4)
            )
            if global_coord not in global_chunks:
                raise ValueError(
                    _REPARTITION_PREFIX
                    + "target block coordinate is missing from the source archive"
                )
            chunks.append(global_chunks[global_coord])
        payload = _assemble_node_payload(chunks, meta.neig)
        if len(payload) != expected_size:
            raise ValueError(
                _REPARTITION_PREFIX
                + "reassembled node payload size %d != expected %d"
                % (len(payload), expected_size)
            )
        new_payloads.append(payload)
        new_crcs.append(zlib.crc32(payload) & 0xFFFFFFFF)
    return tuple(new_payloads), tuple(new_crcs)

def _write_repartition_tree(root, metadata, payloads, eigen_bytes):
    """Write a complete canonical archive into an already-created directory."""
    for index, payload in enumerate(payloads):
        rel = _node_relpath(index, metadata.total_node)
        node_path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(node_path), exist_ok=True)
        _write_atomic(node_path, payload)
    metadata_bytes = _format_metadata(metadata, metadata.crc32).encode("ascii")
    _write_atomic(os.path.join(root, "metadata.txt"), metadata_bytes)
    _write_atomic(os.path.join(root, "eigen-values.txt"), eigen_bytes)

def _make_repartition_staging(parent, basename):
    prefix = "." + (basename or "archive") + ".repartition-"
    return tempfile.mkdtemp(prefix=prefix, suffix=".tmp", dir=parent)

def _write_repartition_separate(target, metadata, payloads, eigen_bytes):
    """Stage a separate target and rename it into place only when complete."""
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    staging = _make_repartition_staging(parent, os.path.basename(target))
    try:
        _write_repartition_tree(staging, metadata, payloads, eigen_bytes)
        os.rename(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

def _write_repartition_in_place(source, metadata, payloads, eigen_bytes):
    """Replace ``source`` atomically using unique sibling staging."""
    parent = os.path.dirname(source) or "."
    staging = _make_repartition_staging(parent, os.path.basename(source))
    backup = staging + ".old"
    try:
        _write_repartition_tree(staging, metadata, payloads, eigen_bytes)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    try:
        os.rename(source, backup)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    try:
        os.rename(staging, source)
    except BaseException:
        try:
            os.rename(backup, source)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(backup)

def eigen_system_repartition(new_size_node, path, path_new="") -> bool:
    """Repartition a compressed-eigen archive to a new node layout.\n
    ``path`` is the source archive directory and ``path_new`` is the target
    directory.  An empty ``path_new`` (the default) or one equal to ``path``
    rewrites the archive in place.  ``new_size_node`` is the target node grid
    (the number of nodes in each dimension), given as a
    :class:`qlat_ref.base.Coordinate`, a four-element list, or a four-element
    tuple of positive integers; ``None``, bools, non-integers and non-positive
    values raise ``ValueError``.\n
    The source archive is fully validated (metadata, eigen-values, node files,
    sizes and CRCs) and the target grid is checked against the archive geometry
    before anything is written.  The compressed payload is rearranged at the
    raw block level; no basis/coefficient chunk is decoded or re-encoded.  The
    output metadata is canonical and resolves ``gs``; ``eigen-values.txt`` is
    copied byte-for-byte from the validated source.\n
    Return values mirror qlat for valid calls: ``False`` after writing a new
    archive (separate or in place); ``True`` for a same-grid in-place no-op or
    a source path ending in ``.tmp``; and ``False`` without writing when a
    separate destination already exists.  Unlike qlat, errors never leave a
    partial destination or a fixed-name temporary directory, and the source is
    preserved on any failure.  For in-place writes a unique sibling staging
    directory is built completely before the swap; a separate target is staged
    similarly and renamed only after it is complete.\n
    qlat's helper is MPI-collective and its target node count must be at least
    the MPI rank count; this serial reference has no such constraint and no
    rank or node-id check.
    """
    target_size_node = _validate_repartition_target(new_size_node)
    source = _trim_trailing_slashes(_validate_path(path, "eigen_system_repartition"))
    if (isinstance(path_new, str) and path_new == "") or (
        isinstance(path_new, bytes) and path_new == b""
    ):
        target_path = ""
    else:
        target_path = _trim_trailing_slashes(
            _validate_path(path_new, "eigen_system_repartition")
        )
    if source.endswith(".tmp"):
        return True
    loaded = CompressedEigenSystemData().load(source)
    metadata = loaded._metadata
    source_grid = tuple(
        metadata.total_site[axis] // metadata.node_site[axis] for axis in range(4)
    )
    new_node_site, new_node_block, new_blocks = _repartition_geometry(
        metadata, target_size_node
    )
    in_place = target_path == "" or target_path == source
    if source_grid == target_size_node and in_place:
        return True
    if not in_place and os.path.lexists(target_path):
        return False
    eigen_path = os.path.join(source, "eigen-values.txt")
    with open(eigen_path, "rb") as fp:
        eigen_bytes = fp.read()
    new_payloads, new_crcs = _repartition_node_payloads(
        metadata,
        loaded._node_payloads,
        target_size_node,
        new_node_block,
        new_blocks,
    )
    new_metadata = _Metadata(
        node_site=new_node_site,
        block_site=metadata.block_site,
        ls=metadata.ls,
        node_block=new_node_block,
        neig=metadata.neig,
        nkeep=metadata.nkeep,
        nkeep_single=metadata.nkeep_single,
        blocks=new_blocks,
        fp16_coef_exp_share_floats=metadata.fp16_coef_exp_share_floats,
        total_site=metadata.total_site,
        total_node=_volume(target_size_node),
        crc32=new_crcs,
    )
    if in_place:
        _write_repartition_in_place(source, new_metadata, new_payloads, eigen_bytes)
    else:
        _write_repartition_separate(
            target_path, new_metadata, new_payloads, eigen_bytes
        )
    return False
