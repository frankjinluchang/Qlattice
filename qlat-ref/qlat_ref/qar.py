"""Public QAR archive and index IO for :mod:`qlat_ref`.\n
This module implements the QAR container format documented in
``docs/qlat-utils/formats/qar.md`` using only the Python standard library.
It does not import ``qlat``/``qlat_utils`` and it is independent of the private
QAR helpers in :mod:`qlat_ref.field_io`.\n
Format summary
--------------
A single QAR volume starts with the exact QAR format line (including the two
newlines)::\n
    #!/usr/bin/env qar-glimpse\\n\\n
and is followed by zero or more segments.  Each segment is::\n
    QAR-FILE <name-len> <info-len> <data-len>\\n
    <name-bytes>\\n
    <info-bytes>\\n
    <data-bytes>\\n\\n
The three sizes are ASCII decimal byte counts separated by one or more spaces.
Because the sizes are explicit, names, info strings and payloads may contain
arbitrary bytes (including newlines); this module slices by the recorded
lengths rather than scanning for delimiters.\n
A companion ``.qar.idx`` index starts with
``#!/usr/bin/env qar-idx-glimpse\\n\\n`` and stores one entry per segment::\n
    QAR-FILE-IDX <volume> <entry> <name-len>\\n
    <name-bytes>\\n
    <offset> <offset-name> <offset-info> <offset-data> <offset-end> <name-len> <info-len> <data-len>\\n\\n
All offsets are absolute byte offsets within the volume named by ``volume``
(volume 0 is the base ``.qar`` file; volume ``n >= 1`` is its ``.vN``
companion).\n
Public API
----------
* :class:`QarSegment` -- ``name``/``info``/``payload`` of one segment.
* :class:`QarIndexEntry` -- one parsed ``.qar.idx`` entry.
* :func:`parse_qar_bytes` / :func:`build_qar` -- one volume's bytes.
* :func:`parse_qar_index` / :func:`build_qar_index` -- index bytes; the builder
  accepts one volume or a sequence of volumes in volume order.
* :func:`read_qar` -- read a base archive plus its ``.vN`` companions.  A
  companion index, when present, is parsed and checked against the scanned
  segments; records not covered by the index are still returned.
* :func:`write_qar` -- write one single-volume archive and, optionally, its
  companion index.
* :func:`read_qar_index` / :func:`write_qar_index` -- file helpers for the
  companion index.\n
Names and info strings are represented as :class:`bytes`; constructors and
builders also accept ``str`` values, which are encoded as UTF-8.  Payloads
accept bytes-like objects (and ``str``, encoded as UTF-8).\n
Supported subset and deliberate limitations
--------------------------------------------
* Only the flat QAR container is implemented.  ``qfopen`` parent-archive
  resolution, nested QAR lookup and reading files out of a parent directory's
  ``<dir>.qar`` archive are not implemented.
* Writing is single-volume: automatic splitting controlled by
  ``q_qar_multi_vol_max_size`` is not implemented.  Multi-volume archives can
  still be read, and :func:`build_qar_index` can index several volumes.
* Volumes are discovered by name as ``<path>``, ``<path>.v1``, ``<path>.v2``,
  ... and must be contiguous.  A gap is reported instead of silently ignoring
  the higher volumes.
* Parsing is strict about the format line, header separators, the ``\\n``
  separators and segment terminators.  The format page's "records not covered
  by the index" rule is honoured, but a malformed or stale index is reported
  as a :class:`QarFormatError` rather than ignored; pass ``use_index=False``
  to :func:`read_qar` to scan without loading it.
* ``str`` is not accepted where a function name says ``bytes``/``volumes``:
  archive and index generators are byte-level.  :class:`QarSegment` fields and
  the path arguments are the convenient text entry points.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "QAR_FORMAT_LINE",
    "QAR_INDEX_FORMAT_LINE",
    "QarFormatError",
    "QarIndexEntry",
    "QarSegment",
    "build_qar",
    "build_qar_index",
    "parse_qar_bytes",
    "parse_qar_index",
    "read_qar",
    "read_qar_index",
    "write_qar",
    "write_qar_index",
]

#: Exact first bytes of every QAR volume (see ``qar.md`` FILE-FORMAT-LINE).
QAR_FORMAT_LINE = b"#!/usr/bin/env qar-glimpse\n\n"

#: Exact first bytes of every ``.qar.idx`` companion index.
QAR_INDEX_FORMAT_LINE = b"#!/usr/bin/env qar-idx-glimpse\n\n"

_QAR_HEADER_RE = re.compile(rb"QAR-FILE +([0-9]+) +([0-9]+) +([0-9]+)")
_QAR_INDEX_HEADER_RE = re.compile(rb"QAR-FILE-IDX +([0-9]+) +([0-9]+) +([0-9]+)")
_VOLUME_SUFFIX_RE = re.compile(r"\.v([1-9][0-9]*)")

_INDEX_INT_FIELDS = (
    "volume",
    "entry",
    "offset",
    "offset_name",
    "offset_info",
    "offset_data",
    "offset_end",
    "name_len",
    "info_len",
    "data_len",
)

class QarFormatError(ValueError):
    """Raised when QAR archive or index bytes violate the documented format."""

def _preview(value: object, limit: int = 100) -> str:
    """Return a short repr for an error message without dumping huge blobs."""
    text = repr(value)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."

def _as_bytes(value: object, what: str) -> bytes:
    """Coerce a segment field to bytes (str is UTF-8; ints are rejected)."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    try:
        return memoryview(value).tobytes()  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(
            f"{what} must be bytes-like or str, not {type(value).__name__}"
        ) from None

def _as_archive_bytes(value: object, what: str) -> bytes:
    """Coerce archive/index bytes; unlike segment fields, reject str."""
    if isinstance(value, str):
        raise TypeError(f"{what} must be bytes-like, not str")
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    try:
        return memoryview(value).tobytes()  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(
            f"{what} must be bytes-like, not {type(value).__name__}"
        ) from None

def _as_path(path: object) -> str:
    """Return a filesystem path as str (accepting os.PathLike and bytes)."""
    try:
        return os.fsdecode(os.fspath(path))  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(
            f"path must be a str or os.PathLike, not {type(path).__name__}"
        ) from None

def _buffer_bytes(value: object) -> bytes | None:
    """Return a buffer object's bytes, or None if it is not bytes-like."""
    if isinstance(value, bytes):
        return value
    try:
        return memoryview(value).tobytes()
    except TypeError:
        return None

def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

def _write_file(path: str, data: bytes) -> None:
    _ensure_parent_dir(path)
    with open(path, "wb") as stream:
        stream.write(data)

def _unlink_if_present(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass

def _find_extra_volume_paths(path: str) -> dict:
    """Return {n: path.vN} for existing companion volumes of *path*."""
    directory = os.path.dirname(path) or "."
    name = os.path.basename(path)
    prefix = name + ".v"
    found = {}
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.startswith(prefix):
                    continue
                suffix = entry.name[len(name) :]
                match = _VOLUME_SUFFIX_RE.fullmatch(suffix)
                if match is None or not entry.is_file():
                    continue
                found[int(match.group(1))] = os.path.join(directory, entry.name)
    except FileNotFoundError:
        return {}
    return found

def _discover_volume_paths(path: str) -> list[str]:
    """Return the base path and contiguous ``.vN`` companions in order."""
    extra = _find_extra_volume_paths(path)
    if not extra:
        return [path]
    missing = sorted(set(range(1, max(extra) + 1)) - set(extra))
    if missing:
        names = ", ".join(f"{path}.v{n}" for n in missing)
        raise QarFormatError(
            f"QAR volume set for {path!r} is missing companion volume(s): {names}"
        )
    return [path] + [extra[n] for n in range(1, max(extra) + 1)]

@dataclass(frozen=True)
class QarSegment:
    """One QAR segment.\n
    ``name``, ``info`` and ``payload`` are stored as bytes.  The constructor
    accepts bytes-like values or ``str`` (UTF-8) and normalises them to bytes;
    :func:`parse_qar_bytes` always returns bytes.
    """

    name: bytes
    info: bytes = b""
    payload: bytes = b""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _as_bytes(self.name, "QarSegment.name"))
        object.__setattr__(self, "info", _as_bytes(self.info, "QarSegment.info"))
        object.__setattr__(
            self, "payload", _as_bytes(self.payload, "QarSegment.payload")
        )

@dataclass(frozen=True)
class QarIndexEntry:
    """One entry of a ``.qar.idx`` index.\n
    The field names follow the table in ``qar.md`` with ``fn`` spelled out as
    ``name``: ``offset`` is the FILE-HEADER start, ``offset_name`` /
    ``offset_info`` / ``offset_data`` are the FILE-NAME / FILE-INFO /
    FILE-DATA starts, ``offset_end`` is past the two terminating newlines, and
    ``name_len`` / ``info_len`` / ``data_len`` are the three byte counts in
    the segment header.  Offsets are absolute within ``volume`` (0 is the base
    ``.qar``; ``n >= 1`` is ``.vN``).
    """

    volume: int
    entry: int
    name: bytes
    offset: int
    offset_name: int
    offset_info: int
    offset_data: int
    offset_end: int
    name_len: int
    info_len: int
    data_len: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _as_bytes(self.name, "QarIndexEntry.name"))

@dataclass(frozen=True)
class _ScannedRecord:
    """A parsed segment plus its byte positions in one volume."""

    segment: QarSegment
    offset: int
    offset_name: int
    offset_info: int
    offset_data: int
    offset_end: int

    def index_entry(self, volume: int, entry: int) -> QarIndexEntry:
        segment = self.segment
        return QarIndexEntry(
            volume=volume,
            entry=entry,
            name=segment.name,
            offset=self.offset,
            offset_name=self.offset_name,
            offset_info=self.offset_info,
            offset_data=self.offset_data,
            offset_end=self.offset_end,
            name_len=len(segment.name),
            info_len=len(segment.info),
            data_len=len(segment.payload),
        )

def _scan_qar(data: bytes, *, source: str = "QAR archive") -> list[_ScannedRecord]:
    """Parse one QAR volume by slicing on the recorded byte lengths."""
    if not data.startswith(QAR_FORMAT_LINE):
        raise QarFormatError(
            f"{source}: not a QAR archive, missing the QAR format line at byte 0"
        )
    size = len(data)
    pos = len(QAR_FORMAT_LINE)
    records: list[_ScannedRecord] = []
    while pos < size:
        header_start = pos
        newline = data.find(b"\n", pos)
        if newline < 0:
            raise QarFormatError(
                f"{source}: truncated QAR FILE-HEADER at byte {header_start}"
            )
        header = data[pos:newline]
        match = _QAR_HEADER_RE.fullmatch(header)
        if match is None:
            raise QarFormatError(
                f"{source}: malformed QAR FILE-HEADER at byte {header_start}: "
                f"{_preview(header)}"
            )
        name_len = int(match.group(1))
        info_len = int(match.group(2))
        data_len = int(match.group(3))
        name_start = newline + 1
        name_end = name_start + name_len
        if name_end > size:
            raise QarFormatError(
                f"{source}: truncated FILE-NAME at byte {name_start}: need "
                f"{name_len} bytes, have {size - name_start}"
            )
        if data[name_end : name_end + 1] != b"\n":
            raise QarFormatError(
                f"{source}: missing newline after FILE-NAME at byte {name_end}"
            )
        info_start = name_end + 1
        info_end = info_start + info_len
        if info_end > size:
            raise QarFormatError(
                f"{source}: truncated FILE-INFO at byte {info_start}: need "
                f"{info_len} bytes, have {size - info_start}"
            )
        if data[info_end : info_end + 1] != b"\n":
            raise QarFormatError(
                f"{source}: missing newline after FILE-INFO at byte {info_end}"
            )
        data_start = info_end + 1
        data_end = data_start + data_len
        if data_end > size:
            raise QarFormatError(
                f"{source}: truncated FILE-DATA at byte {data_start}: need "
                f"{data_len} bytes, have {size - data_start}"
            )
        if data[data_end : data_end + 2] != b"\n\n":
            raise QarFormatError(
                f"{source}: missing two-newline segment terminator at byte "
                f"{data_end}: {_preview(data[data_end : data_end + 2])}"
            )
        name = data[name_start:name_end]
        info = data[info_start:info_end]
        payload = data[data_start:data_end]
        records.append(
            _ScannedRecord(
                segment=QarSegment(name, info, payload),
                offset=header_start,
                offset_name=name_start,
                offset_info=info_start,
                offset_data=data_start,
                offset_end=data_end + 2,
            )
        )
        pos = data_end + 2
    return records

def parse_qar_bytes(data: bytes) -> list[QarSegment]:
    """Parse one QAR volume's bytes into its segments in file order.\n
    The format line, every header, separator and the final two-newline
    terminator must match the documented layout.  Trailing bytes after the
    last segment are therefore reported as a malformed/truncated next segment
    rather than silently ignored.  An archive containing only the format line
    is valid and yields ``[]``.
    """
    raw = _as_archive_bytes(data, "parse_qar_bytes data")
    return [record.segment for record in _scan_qar(raw)]

def build_qar(segments: Iterable[QarSegment]) -> bytes:
    """Build one QAR volume from ``QarSegment`` items.\n
    Header fields are written in canonical single-space form with ASCII
    decimal sizes.  The result starts with :data:`QAR_FORMAT_LINE` and ends
    with the two newlines after the final payload, exactly like the committed
    ``qar_basic.qar`` fixture.  An empty iterable produces a format-line-only
    archive.
    """
    parts = [QAR_FORMAT_LINE]
    for position, segment in enumerate(segments):
        if not isinstance(segment, QarSegment):
            raise TypeError(
                f"build_qar: segment {position} must be a QarSegment, not "
                f"{type(segment).__name__}"
            )
        name = segment.name
        info = segment.info
        payload = segment.payload
        header = f"QAR-FILE {len(name)} {len(info)} {len(payload)}".encode("ascii")
        parts.extend((header, b"\n", name, b"\n", info, b"\n", payload, b"\n\n"))
    return b"".join(parts)

def _validate_index_entry(entry: QarIndexEntry) -> None:
    """Check the structural invariants of one index entry."""
    if not isinstance(entry, QarIndexEntry):
        raise TypeError(
            f"QAR index entry must be a QarIndexEntry, not {type(entry).__name__}"
        )
    for field in _INDEX_INT_FIELDS:
        value = getattr(entry, field)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(
                f"QAR index entry ({entry.volume}, {entry.entry}): {field} must "
                f"be an int, not {type(value).__name__}"
            )
        if value < 0:
            raise QarFormatError(
                f"QAR index entry ({entry.volume}, {entry.entry}): {field} "
                f"is negative ({value})"
            )
    if entry.name_len != len(entry.name):
        raise QarFormatError(
            f"QAR index entry ({entry.volume}, {entry.entry}): name_len "
            f"{entry.name_len} does not match the {len(entry.name)}-byte name"
        )
    if entry.offset_name <= entry.offset:
        raise QarFormatError(
            f"QAR index entry ({entry.volume}, {entry.entry}): offset_name "
            f"{entry.offset_name} must be after offset {entry.offset}"
        )
    if entry.offset_info != entry.offset_name + entry.name_len + 1:
        raise QarFormatError(
            f"QAR index entry ({entry.volume}, {entry.entry}): offset_info "
            f"{entry.offset_info} != offset_name + name_len + 1 "
            f"({entry.offset_name + entry.name_len + 1})"
        )
    if entry.offset_data != entry.offset_info + entry.info_len + 1:
        raise QarFormatError(
            f"QAR index entry ({entry.volume}, {entry.entry}): offset_data "
            f"{entry.offset_data} != offset_info + info_len + 1 "
            f"({entry.offset_info + entry.info_len + 1})"
        )
    if entry.offset_end != entry.offset_data + entry.data_len + 2:
        raise QarFormatError(
            f"QAR index entry ({entry.volume}, {entry.entry}): offset_end "
            f"{entry.offset_end} != offset_data + data_len + 2 "
            f"({entry.offset_data + entry.data_len + 2})"
        )

def _serialize_qar_index(entries: Iterable[QarIndexEntry]) -> bytes:
    parts = [QAR_INDEX_FORMAT_LINE]
    seen = set()
    for position, entry in enumerate(entries):
        _validate_index_entry(entry)
        key = (entry.volume, entry.entry)
        if key in seen:
            raise QarFormatError(
                f"duplicate QAR index entry for volume {entry.volume}, entry "
                f"{entry.entry} (item {position})"
            )
        seen.add(key)
        header = (f"QAR-FILE-IDX {entry.volume} {entry.entry} {entry.name_len}").encode(
            "ascii"
        )
        info = (
            f"{entry.offset} {entry.offset_name} {entry.offset_info} "
            f"{entry.offset_data} {entry.offset_end} {entry.name_len} "
            f"{entry.info_len} {entry.data_len}"
        ).encode("ascii")
        parts.extend((header, b"\n", entry.name, b"\n", info, b"\n\n"))
    return b"".join(parts)

def parse_qar_index(data: bytes) -> list[QarIndexEntry]:
    """Parse a ``.qar.idx`` companion index.\n
    Entry headers accept one or more spaces between their fields (as the
    format says), while the eight ENTRY-SEGMENT-INFO values are separated by
    single spaces.  The header's filename length must equal the segment-info
    ``fn_len``; offset/length arithmetic is checked.  Entry ordering is not
    constrained, but duplicate ``(volume, entry)`` pairs are rejected.
    """
    raw = _as_archive_bytes(data, "parse_qar_index data")
    if not raw.startswith(QAR_INDEX_FORMAT_LINE):
        raise QarFormatError(
            "QAR index: missing the QAR-FILE-IDX format line at byte 0"
        )
    size = len(raw)
    pos = len(QAR_INDEX_FORMAT_LINE)
    entries: list[QarIndexEntry] = []
    seen = set()
    while pos < size:
        entry_start = pos
        newline = raw.find(b"\n", pos)
        if newline < 0:
            raise QarFormatError(
                f"QAR index: truncated ENTRY-HEADER at byte {entry_start}"
            )
        header = raw[pos:newline]
        match = _QAR_INDEX_HEADER_RE.fullmatch(header)
        if match is None:
            raise QarFormatError(
                f"QAR index: malformed ENTRY-HEADER at byte {entry_start}: "
                f"{_preview(header)}"
            )
        volume = int(match.group(1))
        entry_index = int(match.group(2))
        name_len = int(match.group(3))
        name_start = newline + 1
        name_end = name_start + name_len
        if name_end > size:
            raise QarFormatError(
                f"QAR index: truncated ENTRY-FILENAME at byte {name_start}: "
                f"need {name_len} bytes, have {size - name_start}"
            )
        if raw[name_end : name_end + 1] != b"\n":
            raise QarFormatError(
                f"QAR index: missing newline after ENTRY-FILENAME at byte {name_end}"
            )
        name = raw[name_start:name_end]
        info_start = name_end + 1
        info_newline = raw.find(b"\n", info_start)
        if info_newline < 0:
            raise QarFormatError(
                f"QAR index: truncated ENTRY-SEGMENT-INFO at byte {info_start}"
            )
        info_line = raw[info_start:info_newline]
        if raw[info_newline + 1 : info_newline + 2] != b"\n":
            raise QarFormatError(
                f"QAR index: missing blank line after ENTRY-SEGMENT-INFO at "
                f"byte {info_newline + 1}"
            )
        tokens = info_line.split(b" ")
        if len(tokens) != 8 or any(
            not token or not token.isdigit() for token in tokens
        ):
            raise QarFormatError(
                f"QAR index: malformed ENTRY-SEGMENT-INFO at byte {info_start}: "
                f"{_preview(info_line)}"
            )
        (
            offset,
            offset_name,
            offset_info,
            offset_data,
            offset_end,
            fn_len,
            info_len,
            data_len,
        ) = (int(token) for token in tokens)
        if fn_len != name_len:
            raise QarFormatError(
                f"QAR index entry ({volume}, {entry_index}) at byte "
                f"{entry_start}: ENTRY-HEADER filename length {name_len} does "
                f"not match segment fn_len {fn_len}"
            )
        entry = QarIndexEntry(
            volume=volume,
            entry=entry_index,
            name=name,
            offset=offset,
            offset_name=offset_name,
            offset_info=offset_info,
            offset_data=offset_data,
            offset_end=offset_end,
            name_len=name_len,
            info_len=info_len,
            data_len=data_len,
        )
        _validate_index_entry(entry)
        key = (volume, entry_index)
        if key in seen:
            raise QarFormatError(
                f"QAR index: duplicate entry for volume {volume}, entry "
                f"{entry_index} at byte {entry_start}"
            )
        seen.add(key)
        entries.append(entry)
        pos = info_newline + 2
    return entries

def _coerce_volumes(
    volumes: object,
) -> tuple[list[object], bool]:
    """Normalise build_qar_index's volumes argument to (list, is_sequence)."""
    if isinstance(volumes, str):
        raise TypeError(
            "build_qar_index: volumes must be bytes-like or a sequence of "
            "bytes-like volumes, not str"
        )
    single = _buffer_bytes(volumes)
    if single is not None:
        return [single], False
    try:
        volume_list = list(volumes)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(
            "build_qar_index: volumes must be bytes-like or a sequence of "
            f"bytes-like volumes, not {type(volumes).__name__}"
        ) from None
    if not volume_list:
        raise ValueError("build_qar_index: at least one volume is required")
    return volume_list, True

def build_qar_index(volumes: object) -> bytes:
    """Build a ``.qar.idx`` index from one volume or a sequence of volumes.\n
    A bytes-like argument is one volume (index 0).  A sequence is in volume
    order: item 0 is the base ``.qar``, item ``n`` is the ``.vN`` companion.
    Each volume is scanned sequentially and every segment gets its per-volume
    offsets and its 0-based entry index.  An empty iterable is an API error;
    pass ``build_qar([])`` (a format-line-only archive) for an empty volume.
    """
    raw_volumes, is_sequence = _coerce_volumes(volumes)
    entries: list[QarIndexEntry] = []
    for volume_index, volume in enumerate(raw_volumes):
        raw = _as_archive_bytes(volume, f"build_qar_index volume {volume_index}")
        source = f"QAR archive volume {volume_index}" if is_sequence else "QAR archive"
        for entry_index, record in enumerate(_scan_qar(raw, source=source)):
            entries.append(record.index_entry(volume_index, entry_index))
    return _serialize_qar_index(entries)

def _describe_index_mismatch(entry: QarIndexEntry, record: _ScannedRecord) -> str:
    segment = record.segment
    fields = (
        ("offset", entry.offset, record.offset),
        ("offset_name", entry.offset_name, record.offset_name),
        ("offset_info", entry.offset_info, record.offset_info),
        ("offset_data", entry.offset_data, record.offset_data),
        ("offset_end", entry.offset_end, record.offset_end),
        ("name", entry.name, segment.name),
        ("name_len", entry.name_len, len(segment.name)),
        ("info_len", entry.info_len, len(segment.info)),
        ("data_len", entry.data_len, len(segment.payload)),
    )
    differences = [
        f"{field}: index={_preview(index_value)} archive={_preview(archive_value)}"
        for field, index_value, archive_value in fields
        if index_value != archive_value
    ]
    return "; ".join(differences)

def _verify_index_against_archive(
    entries: Sequence[QarIndexEntry],
    scanned_by_volume: Sequence[Sequence[_ScannedRecord]],
    path: str,
) -> None:
    """Check every index entry against the scanned records of its volume."""
    by_offset = []
    for records in scanned_by_volume:
        by_offset.append({record.offset: record for record in records})
    seen_segments = set()
    for entry in entries:
        where = f"{path}.idx entry (volume {entry.volume}, entry {entry.entry})"
        if entry.volume >= len(scanned_by_volume):
            raise QarFormatError(
                f"{where}: volume index {entry.volume} is out of range; the "
                f"archive has {len(scanned_by_volume)} volume(s)"
            )
        record = by_offset[entry.volume].get(entry.offset)
        if record is None:
            raise QarFormatError(
                f"{where}: offset {entry.offset} is not the start of a QAR "
                f"segment in volume {entry.volume}"
            )
        key = (entry.volume, entry.offset)
        if key in seen_segments:
            raise QarFormatError(
                f"{where}: another index entry already refers to the segment "
                f"at byte {entry.offset} in volume {entry.volume}"
            )
        seen_segments.add(key)
        differences = _describe_index_mismatch(entry, record)
        if differences:
            raise QarFormatError(
                f"{where}: index entry does not match the archive segment: "
                f"{differences}"
            )

def read_qar(path: object, *, use_index: bool = True) -> list[QarSegment]:
    """Read a QAR archive plus its ``.vN`` companion volumes.\n
    Segments are returned in archive order: volume 0 in file order, then
    volume 1, and so on.  Companion volumes are discovered contiguously and a
    missing one is an error.  When ``use_index`` is true and
    ``<path>.idx`` exists, it is parsed and each entry is checked against the
    scanned volume offsets, names and lengths; records that the index does
    not mention are still returned.  Pass ``use_index=False`` to ignore a
    malformed or stale companion index.
    """
    base = _as_path(path)
    volume_paths = _discover_volume_paths(base)
    scanned_by_volume: list[list[_ScannedRecord]] = []
    for volume_index, volume_path in enumerate(volume_paths):
        with open(volume_path, "rb") as stream:
            raw = stream.read()
        scanned_by_volume.append(
            _scan_qar(raw, source=f"QAR archive volume {volume_index}")
        )
    if use_index:
        index_path = base + ".idx"
        try:
            with open(index_path, "rb") as stream:
                index_raw = stream.read()
        except FileNotFoundError:
            index_raw = None
        if index_raw is not None:
            entries = parse_qar_index(index_raw)
            _verify_index_against_archive(entries, scanned_by_volume, base)
    segments: list[QarSegment] = []
    for records in scanned_by_volume:
        segments.extend(record.segment for record in records)
    return segments

def write_qar(
    path: object,
    segments: Iterable[QarSegment],
    *,
    with_index: bool = True,
) -> None:
    """Write a single-volume QAR archive and optionally its companion index.\n
    ``segments`` is materialised once, so a generator is accepted.  Parent
    directories are created.  This writer owns the single-volume set at
    *path*: any stale ``.vN`` companions from an earlier multi-volume archive
    are removed, and when ``with_index`` is false an existing ``<path>.idx`` is
    removed as well so a later :func:`read_qar` does not validate a stale
    index.  Automatic splitting into multiple volumes is not implemented.
    """
    base = _as_path(path)
    segment_list = list(segments)
    archive = build_qar(segment_list)
    index = build_qar_index(archive) if with_index else None
    stale_volumes = _find_extra_volume_paths(base)
    _write_file(base, archive)
    if index is not None:
        _write_file(base + ".idx", index)
    else:
        _unlink_if_present(base + ".idx")
    for volume_path in stale_volumes.values():
        _unlink_if_present(volume_path)

def read_qar_index(path: object) -> list[QarIndexEntry]:
    """Read and parse a ``.qar.idx`` file at *path* (the index file itself)."""
    index_path = _as_path(path)
    with open(index_path, "rb") as stream:
        raw = stream.read()
    return parse_qar_index(raw)

def write_qar_index(path: object, index: object) -> None:
    """Write a ``.qar.idx`` file from bytes or from index entries.\n
    *index* may be bytes-like (for example the result of
    :func:`build_qar_index`, which is parsed to validate it before writing) or
    an iterable of :class:`QarIndexEntry` (serialized and validated here).
    Parent directories are created.
    """
    index_path = _as_path(path)
    if isinstance(index, str):
        raise TypeError(
            "write_qar_index: index must be bytes-like or an iterable of "
            "QarIndexEntry, not str"
        )
    raw = _buffer_bytes(index)
    if raw is not None:
        parse_qar_index(raw)  # validate before writing
    else:
        try:
            entries = list(index)  # type: ignore[arg-type]
        except TypeError:
            raise TypeError(
                "write_qar_index: index must be bytes-like or an iterable of "
                f"QarIndexEntry, not {type(index).__name__}"
            ) from None
        raw = _serialize_qar_index(entries)
    _write_file(index_path, raw)
