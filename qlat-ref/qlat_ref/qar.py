"""Public QAR archive and index IO for :mod:`qlat_ref`.\n
This module implements the QAR container format documented in
``docs/qlat-utils/formats/qar.md`` using only the Python standard library.
It does not import ``qlat``/``qlat_utils``; the higher-level
:mod:`qlat_ref.field_io` layer imports this module.\n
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
* :class:`QarSegmentInfo` -- metadata for one segment scanned from headers.
* :class:`QarIndexEntry` -- one parsed ``.qar.idx`` entry.
* :class:`QarPayloadFile` -- bounded file-like view of one payload.
* :class:`QarReader` / :func:`read_qar` -- open a base archive plus its ``.vN``
  companions.  The reader scans segment headers (names and lengths) without
  reading payloads, validates an optional companion index incrementally, and
  reads payloads only when asked.  Iteration yields :class:`QarSegmentInfo`
  entries, not payloads.
* :class:`QarWriter` / :func:`write_qar` -- write an archive segment by
  segment, rotating to contiguous ``.vN`` volumes at the configured size.
* :data:`QAR_MULTI_VOL_MAX_SIZE_DEFAULT` and
  :func:`get_qar_multi_vol_max_size` /
  :func:`set_qar_multi_vol_max_size` -- the process-wide rotation limit used
  when no explicit ``max_volume_size`` is given (default 500 GB).
* :func:`parse_qar_bytes` / :func:`build_qar` -- one volume's bytes.
* :func:`parse_qar_index` / :func:`build_qar_index` -- index bytes; the builder
  accepts one volume or a sequence of volumes in volume order.
* :func:`read_qar_index` / :func:`write_qar_index` -- file helpers for the
  companion index.
Names and info strings are represented as :class:`bytes`; constructors and
builders also accept ``str`` values, which are encoded as UTF-8.  Payloads
accept bytes-like objects (and ``str``, encoded as UTF-8).\n
Supported subset and deliberate limitations
--------------------------------------------
* Only the flat QAR container is implemented.  ``qfopen`` parent-archive
  resolution, nested QAR lookup and reading files out of a parent directory's
  ``<dir>.qar`` archive are not implemented.
* Writing rotates to a new volume before a segment when the current volume's
  size plus the new payload length would exceed the configured maximum.  The
  check follows ``qlat_utils``: header overhead already in the volume counts,
  a segment is never split, and a single oversized segment can make its volume
  larger than the limit.  Both ``qlat_utils`` and ``qlat_ref`` now keep an
  oversized first segment on the non-empty base file, so their generated
  indexes begin at volume 0; the historical ``qlat_utils`` shape with a
  header-only base, the segment in ``.v1`` and an index beginning at volume 1
  remains readable.
* Volumes are discovered by name as ``<path>``, ``<path>.v1``, ``<path>.v2``,
  ... and must be contiguous.  A gap is reported instead of silently ignoring
  the higher volumes.
* Parsing is strict about the format line, header separators, the ``\\n``
  separators and segment terminators.  The format page's "records not covered
  by the index" rule is honoured, but when ``use_index`` is true a malformed or
  stale index is reported as a :class:`QarFormatError` rather than ignored;
  pass ``use_index=False`` to scan without reading it.
* Byte-level helpers (``parse_qar_bytes``, ``build_qar``, ``parse_qar_index``,
  ``build_qar_index``, ``read_qar_index``) necessarily materialize the bytes or
  metadata they return.  They are low-level interoperability/test APIs; the
  production archive path uses :class:`QarReader`/:class:`QarWriter`.
* ``str`` is not accepted where a function name says ``bytes``/``volumes``:
  archive and index generators are byte-level.  :class:`QarSegment` fields and
  the path arguments are the convenient text entry points.
"""

from __future__ import annotations

import io
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

__all__ = [
    "QAR_FORMAT_LINE",
    "QAR_INDEX_FORMAT_LINE",
    "QAR_MULTI_VOL_MAX_SIZE_DEFAULT",
    "QarFormatError",
    "QarIndexEntry",
    "QarPayloadFile",
    "QarReader",
    "QarSegment",
    "QarSegmentInfo",
    "QarWriter",
    "build_qar",
    "build_qar_index",
    "get_qar_multi_vol_max_size",
    "parse_qar_bytes",
    "parse_qar_index",
    "read_qar",
    "read_qar_index",
    "set_qar_multi_vol_max_size",
    "write_qar",
    "write_qar_index",
]

#: Exact first bytes of every QAR volume (see ``qar.md`` FILE-FORMAT-LINE).
QAR_FORMAT_LINE = b"#!/usr/bin/env qar-glimpse\n\n"

#: Exact first bytes of every ``.qar.idx`` companion index.
QAR_INDEX_FORMAT_LINE = b"#!/usr/bin/env qar-idx-glimpse\n\n"

#: Default automatic volume rotation threshold (500 GB, as in ``qlat_utils``).
QAR_MULTI_VOL_MAX_SIZE_DEFAULT = 500_000_000_000

#: Process-wide rotation threshold; :class:`QarWriter` snapshots it on opening.
_QAR_MULTI_VOL_MAX_SIZE = QAR_MULTI_VOL_MAX_SIZE_DEFAULT

#: Chunk size for streaming payload copies and reads.
_COPY_CHUNK_SIZE = 1 << 20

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

def _validate_positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be a positive int, not {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{what} must be positive, got {value}")
    return value

def _validate_nonnegative_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{what} must be a non-negative int, not {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"{what} must be non-negative, got {value}")
    return value

def get_qar_multi_vol_max_size() -> int:
    """Return the process-wide QAR volume rotation threshold in bytes.\n
    The initial value is 500,000,000,000 bytes.  :class:`QarWriter` snapshots
    this value when it is constructed without an explicit
    ``max_volume_size``.
    """
    return _QAR_MULTI_VOL_MAX_SIZE

def set_qar_multi_vol_max_size(size: int | None = None) -> None:
    """Set the process-wide QAR volume rotation threshold.\n
    ``size`` must be a positive integer.  ``None`` restores the 500 GB
    default.  The value is process-wide, matching the serial reference model;
    tests that change it must restore it.
    """
    global _QAR_MULTI_VOL_MAX_SIZE
    if size is None:
        _QAR_MULTI_VOL_MAX_SIZE = QAR_MULTI_VOL_MAX_SIZE_DEFAULT
        return
    _QAR_MULTI_VOL_MAX_SIZE = _validate_positive_int(
        size, "set_qar_multi_vol_max_size size"
    )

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

def _stream_size(stream: object) -> int:
    """Return the size of an open binary stream without reading its body."""
    try:
        return os.fstat(stream.fileno()).st_size  # type: ignore[attr-defined]
    except (AttributeError, OSError, io.UnsupportedOperation):
        position = stream.tell()  # type: ignore[attr-defined]
        stream.seek(0, io.SEEK_END)  # type: ignore[attr-defined]
        size = stream.tell()  # type: ignore[attr-defined]
        stream.seek(position)  # type: ignore[attr-defined]
        return size

def _read_exact(stream: object, size: int) -> bytes:
    """Read at most *size* bytes, looping over short reads."""
    if size <= 0:
        return b""
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)  # type: ignore[attr-defined]
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    return b"".join(chunks)

def _as_payload_view(value: object, what: str) -> bytes | memoryview:
    """Return a bytes-like view of a payload without copying when possible."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    try:
        view = memoryview(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(
            f"{what} must be bytes-like or str, not {type(value).__name__}"
        ) from None
    try:
        return view.cast("B")
    except TypeError:
        return view.tobytes()

def _read_file_range(path: str, offset: int, length: int, what: str) -> bytes:
    """Read exactly one range from a file, reporting a short file as corrupt."""
    if length <= 0:
        return b""
    with open(path, "rb") as stream:
        stream.seek(offset)
        data = _read_exact(stream, length)
    if len(data) != length:
        raise QarFormatError(
            f"{path}: truncated {what} at byte {offset}: need {length} bytes, "
            f"have {len(data)}"
        )
    return data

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
class QarSegmentInfo:
    """Metadata for one QAR segment, without its info or payload bytes.\n
    Field names match :class:`QarIndexEntry`: offsets are absolute within
    ``volume`` and the three lengths are the segment-header byte counts.
    :meth:`to_index_entry` converts the record to the companion-index form.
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
        object.__setattr__(self, "name", _as_bytes(self.name, "QarSegmentInfo.name"))

    def to_index_entry(self) -> QarIndexEntry:
        return QarIndexEntry(
            volume=self.volume,
            entry=self.entry,
            name=self.name,
            offset=self.offset,
            offset_name=self.offset_name,
            offset_info=self.offset_info,
            offset_data=self.offset_data,
            offset_end=self.offset_end,
            name_len=self.name_len,
            info_len=self.info_len,
            data_len=self.data_len,
        )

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

def _scan_qar_stream(
    stream: object,
    *,
    volume: int,
    source: str,
    file_size: int,
) -> list[QarSegmentInfo]:
    """Scan one volume's segment headers while seeking over info and payloads."""
    stream.seek(0)  # type: ignore[attr-defined]
    if _read_exact(stream, len(QAR_FORMAT_LINE)) != QAR_FORMAT_LINE:
        raise QarFormatError(
            f"{source}: not a QAR archive, missing the QAR format line at byte 0"
        )
    pos = len(QAR_FORMAT_LINE)
    infos: list[QarSegmentInfo] = []
    while pos < file_size:
        header_start = pos
        header_line = stream.readline()  # type: ignore[attr-defined]
        if not header_line.endswith(b"\n"):
            raise QarFormatError(
                f"{source}: truncated QAR FILE-HEADER at byte {header_start}"
            )
        header = header_line[:-1]
        match = _QAR_HEADER_RE.fullmatch(header)
        if match is None:
            raise QarFormatError(
                f"{source}: malformed QAR FILE-HEADER at byte {header_start}: "
                f"{_preview(header)}"
            )
        name_len = int(match.group(1))
        info_len = int(match.group(2))
        data_len = int(match.group(3))
        name_start = header_start + len(header_line)
        name_end = name_start + name_len
        if name_end > file_size:
            raise QarFormatError(
                f"{source}: truncated FILE-NAME at byte {name_start}: need "
                f"{name_len} bytes, have {file_size - name_start}"
            )
        name = _read_exact(stream, name_len)
        if len(name) != name_len:
            raise QarFormatError(
                f"{source}: truncated FILE-NAME at byte {name_start}: need "
                f"{name_len} bytes, have {len(name)}"
            )
        if stream.read(1) != b"\n":  # type: ignore[attr-defined]
            raise QarFormatError(
                f"{source}: missing newline after FILE-NAME at byte {name_end}"
            )
        info_start = name_end + 1
        info_end = info_start + info_len
        if info_end > file_size:
            raise QarFormatError(
                f"{source}: truncated FILE-INFO at byte {info_start}: need "
                f"{info_len} bytes, have {file_size - info_start}"
            )
        stream.seek(info_end)  # type: ignore[attr-defined]
        if stream.read(1) != b"\n":  # type: ignore[attr-defined]
            raise QarFormatError(
                f"{source}: missing newline after FILE-INFO at byte {info_end}"
            )
        data_start = info_end + 1
        data_end = data_start + data_len
        if data_end > file_size:
            raise QarFormatError(
                f"{source}: truncated FILE-DATA at byte {data_start}: need "
                f"{data_len} bytes, have {file_size - data_start}"
            )
        stream.seek(data_end)  # type: ignore[attr-defined]
        terminator = stream.read(2)  # type: ignore[attr-defined]
        if terminator != b"\n\n":
            raise QarFormatError(
                f"{source}: missing two-newline segment terminator at byte "
                f"{data_end}: {_preview(terminator)}"
            )
        infos.append(
            QarSegmentInfo(
                volume=volume,
                entry=len(infos),
                name=name,
                offset=header_start,
                offset_name=name_start,
                offset_info=info_start,
                offset_data=data_start,
                offset_end=data_end + 2,
                name_len=name_len,
                info_len=info_len,
                data_len=data_len,
            )
        )
        pos = data_end + 2
    return infos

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

def _format_qar_index_entry(entry: QarIndexEntry) -> bytes:
    """Serialize one already-validated index entry."""
    header = (f"QAR-FILE-IDX {entry.volume} {entry.entry} {entry.name_len}").encode(
        "ascii"
    )
    info = (
        f"{entry.offset} {entry.offset_name} {entry.offset_info} "
        f"{entry.offset_data} {entry.offset_end} {entry.name_len} "
        f"{entry.info_len} {entry.data_len}"
    ).encode("ascii")
    return b"".join((header, b"\n", entry.name, b"\n", info, b"\n\n"))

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
        parts.append(_format_qar_index_entry(entry))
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

def _iter_qar_index_stream(
    stream: object,
    *,
    file_size: int,
) -> Iterator[QarIndexEntry]:
    """Yield ``.qar.idx`` entries from an open binary stream incrementally."""
    stream.seek(0)  # type: ignore[attr-defined]
    if _read_exact(stream, len(QAR_INDEX_FORMAT_LINE)) != QAR_INDEX_FORMAT_LINE:
        raise QarFormatError(
            "QAR index: missing the QAR-FILE-IDX format line at byte 0"
        )
    pos = len(QAR_INDEX_FORMAT_LINE)
    seen = set()
    while pos < file_size:
        entry_start = pos
        header_line = stream.readline()  # type: ignore[attr-defined]
        if not header_line.endswith(b"\n"):
            raise QarFormatError(
                f"QAR index: truncated ENTRY-HEADER at byte {entry_start}"
            )
        header = header_line[:-1]
        match = _QAR_INDEX_HEADER_RE.fullmatch(header)
        if match is None:
            raise QarFormatError(
                f"QAR index: malformed ENTRY-HEADER at byte {entry_start}: "
                f"{_preview(header)}"
            )
        volume = int(match.group(1))
        entry_index = int(match.group(2))
        name_len = int(match.group(3))
        name_start = entry_start + len(header_line)
        name_end = name_start + name_len
        if name_end > file_size:
            raise QarFormatError(
                f"QAR index: truncated ENTRY-FILENAME at byte {name_start}: "
                f"need {name_len} bytes, have {file_size - name_start}"
            )
        name = _read_exact(stream, name_len)
        if len(name) != name_len:
            raise QarFormatError(
                f"QAR index: truncated ENTRY-FILENAME at byte {name_start}: "
                f"need {name_len} bytes, have {len(name)}"
            )
        if stream.read(1) != b"\n":  # type: ignore[attr-defined]
            raise QarFormatError(
                f"QAR index: missing newline after ENTRY-FILENAME at byte {name_end}"
            )
        info_start = name_end + 1
        info_line = stream.readline()  # type: ignore[attr-defined]
        if not info_line.endswith(b"\n"):
            raise QarFormatError(
                f"QAR index: truncated ENTRY-SEGMENT-INFO at byte {info_start}"
            )
        info_content = info_line[:-1]
        info_newline = info_start + len(info_content)
        if stream.read(1) != b"\n":  # type: ignore[attr-defined]
            raise QarFormatError(
                f"QAR index: missing blank line after ENTRY-SEGMENT-INFO at "
                f"byte {info_newline + 1}"
            )
        tokens = info_content.split(b" ")
        if len(tokens) != 8 or any(
            not token or not token.isdigit() for token in tokens
        ):
            raise QarFormatError(
                f"QAR index: malformed ENTRY-SEGMENT-INFO at byte {info_start}: "
                f"{_preview(info_content)}"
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
        yield entry
        pos = info_newline + 2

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

def _describe_index_mismatch(entry: QarIndexEntry, info: QarSegmentInfo) -> str:
    fields = (
        ("entry", entry.entry, info.entry),
        ("offset", entry.offset, info.offset),
        ("offset_name", entry.offset_name, info.offset_name),
        ("offset_info", entry.offset_info, info.offset_info),
        ("offset_data", entry.offset_data, info.offset_data),
        ("offset_end", entry.offset_end, info.offset_end),
        ("name", entry.name, info.name),
        ("name_len", entry.name_len, info.name_len),
        ("info_len", entry.info_len, info.info_len),
        ("data_len", entry.data_len, info.data_len),
    )
    differences = [
        f"{field}: index={_preview(index_value)} archive={_preview(archive_value)}"
        for field, index_value, archive_value in fields
        if index_value != archive_value
    ]
    return "; ".join(differences)

def _verify_index_entries(
    entries: Iterable[QarIndexEntry],
    scanned_by_volume: Sequence[Sequence[QarSegmentInfo]],
    path: str,
) -> None:
    """Check every streamed index entry against the scanned volume metadata."""
    by_offset = []
    for infos in scanned_by_volume:
        by_offset.append({info.offset: info for info in infos})
    seen_segments = set()
    for entry in entries:
        where = f"{path}.idx entry (volume {entry.volume}, entry {entry.entry})"
        if entry.volume >= len(scanned_by_volume):
            raise QarFormatError(
                f"{where}: volume index {entry.volume} is out of range; the "
                f"archive has {len(scanned_by_volume)} volume(s)"
            )
        info = by_offset[entry.volume].get(entry.offset)
        if info is None:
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
        differences = _describe_index_mismatch(entry, info)
        if differences:
            raise QarFormatError(
                f"{where}: index entry does not match the archive segment: "
                f"{differences}"
            )

def _remaining_file_size(fileobj: object) -> int:
    """Return the remaining byte count of a seekable binary file object."""
    try:
        return os.fstat(fileobj.fileno()).st_size - fileobj.tell()  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        pass
    try:
        position = fileobj.tell()  # type: ignore[attr-defined]
        fileobj.seek(0, io.SEEK_END)  # type: ignore[attr-defined]
        end = fileobj.tell()  # type: ignore[attr-defined]
        fileobj.seek(position)  # type: ignore[attr-defined]
        return end - position
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        raise ValueError(
            "QarWriter.write_segment_from_file: data_len is required for a "
            "file object without a known remaining size"
        ) from None

class QarPayloadFile(io.RawIOBase):
    """Bounded binary file-like view of one QAR segment payload.\n
    Reads, seeks and tells are restricted to ``[0, data_len)``.  The view owns
    its own file handle, so independent views do not share a cursor.
    """

    def __init__(self, path: str, offset: int, length: int) -> None:
        super().__init__()
        self._stream = open(path, "rb")
        try:
            self._stream.seek(offset)
        except Exception:
            self._stream.close()
            raise
        self._offset = offset
        self._length = length
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._pos

    def readinto(self, buffer: object) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        target = memoryview(buffer).cast("B")  # type: ignore[arg-type]
        if target.readonly:
            raise TypeError("QarPayloadFile.readinto: buffer is read-only")
        remaining = self._length - self._pos
        if remaining <= 0 or len(target) == 0:
            return 0
        size = min(len(target), remaining)
        data = self._stream.read(size)
        if not data:
            return 0
        try:
            target[: len(data)] = data
        except Exception:
            self._stream.seek(self._offset + self._pos)
            raise
        self._pos += len(data)
        return len(data)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._pos + offset
        elif whence == io.SEEK_END:
            position = self._length + offset
        else:
            raise ValueError(f"invalid whence ({whence}, should be 0, 1 or 2)")
        if position < 0:
            raise ValueError(f"negative seek position {position}")
        if position > self._length:
            raise ValueError(
                f"seek position {position} is past the payload length {self._length}"
            )
        self._stream.seek(self._offset + position)
        self._pos = position
        return position

    def close(self) -> None:
        if not self.closed:
            try:
                self._stream.close()
            finally:
                super().close()

class QarReader:
    """Streaming reader for one QAR archive and contiguous ``.vN`` volumes.\n
    Opening scans segment headers only (names and offsets; info and payloads
    are skipped), validates a companion ``.idx`` incrementally when
    ``use_index`` is true, and never materializes a volume body.  Sequence
    operations return :class:`QarSegmentInfo` metadata in archive order, and
    payload/info bytes are read only through the explicit methods.\n
    The optional companion index is checked against the scanned metadata when
    present; records not covered by it remain listed.  Duplicate names are
    allowed by the archive format: :meth:`info`/:meth:`read_payload` choose the
    first archive-order match and :meth:`infos` exposes every match.
    """

    def __init__(self, path: object, *, use_index: bool = True) -> None:
        self._path = _as_path(path)
        self._use_index = bool(use_index)
        self._volume_paths = _discover_volume_paths(self._path)
        scanned_by_volume: list[list[QarSegmentInfo]] = []
        for volume_index, volume_path in enumerate(self._volume_paths):
            with open(volume_path, "rb") as stream:
                file_size = _stream_size(stream)
                infos = _scan_qar_stream(
                    stream,
                    volume=volume_index,
                    source=f"QAR archive volume {volume_index}",
                    file_size=file_size,
                )
            scanned_by_volume.append(infos)
        if self._use_index:
            index_path = self._path + ".idx"
            try:
                with open(index_path, "rb") as stream:
                    index_size = _stream_size(stream)
                    entries = _iter_qar_index_stream(stream, file_size=index_size)
                    _verify_index_entries(entries, scanned_by_volume, self._path)
            except FileNotFoundError:
                pass
        self._infos_by_volume = scanned_by_volume
        self._infos = [info for infos in scanned_by_volume for info in infos]
        self._by_name: dict[bytes, list[QarSegmentInfo]] = {}
        for info in self._infos:
            self._by_name.setdefault(info.name, []).append(info)
        self._info_set = set(self._infos)
        self._active_payloads: set[QarPayloadFile] = set()
        self._closed = False

    @property
    def path(self) -> str:
        return self._path

    @property
    def volume_paths(self) -> tuple[str, ...]:
        return tuple(self._volume_paths)

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("QarReader: I/O operation on closed archive")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        active = tuple(self._active_payloads)
        self._active_payloads.clear()
        for payload in active:
            payload.close()

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._infos)

    def __iter__(self) -> Iterator[QarSegmentInfo]:
        self._ensure_open()
        return iter(self._infos)

    def __getitem__(self, item: int | slice) -> QarSegmentInfo | list[QarSegmentInfo]:
        self._ensure_open()
        return self._infos[item]

    def __contains__(self, item: object) -> bool:
        self._ensure_open()
        if isinstance(item, QarSegmentInfo):
            return item in self._info_set
        if isinstance(item, (str, bytes, bytearray, memoryview)):
            key = _as_bytes(item, "QarReader segment name")
            return key in self._by_name
        return False

    def iter_segments(self) -> Iterator[QarSegmentInfo]:
        """Iterate metadata entries in archive order without reading payloads."""
        self._ensure_open()
        return iter(self._infos)

    def has(self, fn: object) -> bool:
        self._ensure_open()
        return _as_bytes(fn, "QarReader segment name") in self._by_name

    def info(self, fn: object) -> QarSegmentInfo:
        """Return the first archive-order metadata match for segment *fn*."""
        self._ensure_open()
        key = _as_bytes(fn, "QarReader segment name")
        infos = self._by_name.get(key)
        if not infos:
            raise KeyError(f"QAR archive {self._path!r} has no segment named {key!r}")
        return infos[0]

    def infos(self, fn: object) -> list[QarSegmentInfo]:
        """Return all archive-order metadata matches for duplicate-name *fn*."""
        self._ensure_open()
        key = _as_bytes(fn, "QarReader segment name")
        return list(self._by_name.get(key, ()))

    def _resolve_segment(self, segment: object) -> QarSegmentInfo:
        if isinstance(segment, QarSegmentInfo):
            if segment not in self._info_set:
                raise ValueError(
                    "QarReader: QarSegmentInfo does not belong to this archive"
                )
            return segment
        if isinstance(segment, (str, bytes, bytearray, memoryview)):
            return self.info(segment)
        if isinstance(segment, bool) or not isinstance(segment, int):
            raise TypeError(
                "segment must be a QarSegmentInfo, name, or archive-order index, "
                f"not {type(segment).__name__}"
            )
        try:
            return self._infos[segment]
        except IndexError:
            raise IndexError(
                f"QarReader: segment index {segment} out of range for "
                f"{len(self._infos)} segment(s)"
            ) from None

    def _read_info_for(self, info: QarSegmentInfo) -> bytes:
        return _read_file_range(
            self._volume_paths[info.volume],
            info.offset_info,
            info.info_len,
            "FILE-INFO",
        )

    def _read_payload_for(self, info: QarSegmentInfo) -> bytes:
        return _read_file_range(
            self._volume_paths[info.volume],
            info.offset_data,
            info.data_len,
            "FILE-DATA",
        )

    def read_info(self, segment: object) -> bytes:
        """Read only the FILE-INFO bytes of the selected segment."""
        self._ensure_open()
        return self._read_info_for(self._resolve_segment(segment))

    def read_payload(self, segment: object, *, max_bytes: int | None = None) -> bytes:
        """Read and return one complete payload, explicitly, into memory.\n
        ``max_bytes`` is an optional guard: if the segment payload is larger,
        a :class:`ValueError` is raised instead of reading it.  Use
        :meth:`open_payload` or :meth:`iter_payload_chunks` for large payloads.
        """
        self._ensure_open()
        info = self._resolve_segment(segment)
        if max_bytes is not None:
            max_bytes = _validate_nonnegative_int(
                max_bytes, "QarReader.read_payload max_bytes"
            )
            if info.data_len > max_bytes:
                raise ValueError(
                    f"QarReader.read_payload: segment {info.name!r} payload is "
                    f"{info.data_len} bytes, larger than max_bytes={max_bytes}"
                )
        return self._read_payload_for(info)

    def open_payload(self, segment: object) -> QarPayloadFile:
        """Open a bounded file-like view of one segment payload."""
        self._ensure_open()
        info = self._resolve_segment(segment)
        return QarPayloadFile(
            self._volume_paths[info.volume], info.offset_data, info.data_len
        )

    def iter_payload_chunks(
        self, segment: object, *, chunk_size: int = _COPY_CHUNK_SIZE
    ) -> Iterator[bytes]:
        """Iterate one payload in chunks without holding the whole payload."""
        self._ensure_open()
        info = self._resolve_segment(segment)
        chunk_size = _validate_positive_int(
            chunk_size, "QarReader.iter_payload_chunks chunk_size"
        )
        return self._iter_payload_chunks(info, chunk_size)

    def _iter_payload_chunks(
        self, info: QarSegmentInfo, chunk_size: int
    ) -> Iterator[bytes]:
        self._ensure_open()
        payload = QarPayloadFile(
            self._volume_paths[info.volume], info.offset_data, info.data_len
        )
        self._active_payloads.add(payload)
        try:
            with payload:
                while True:
                    self._ensure_open()
                    chunk = payload.read(chunk_size)
                    if not chunk:
                        break
                    self._ensure_open()
                    yield chunk
        finally:
            self._active_payloads.discard(payload)

    def copy_payload_to(
        self, segment: object, dst: object, *, chunk_size: int = _COPY_CHUNK_SIZE
    ) -> int:
        """Copy one payload into a writable binary file-like object."""
        self._ensure_open()
        info = self._resolve_segment(segment)
        chunk_size = _validate_positive_int(
            chunk_size, "QarReader.copy_payload_to chunk_size"
        )
        if not hasattr(dst, "write"):
            raise TypeError(
                "QarReader.copy_payload_to: dst must be a writable binary "
                f"file-like object, not {type(dst).__name__}"
            )
        total = 0
        for chunk in self._iter_payload_chunks(info, chunk_size):
            dst.write(chunk)  # type: ignore[attr-defined]
            total += len(chunk)
        return total

    def read_segment(self, segment: object) -> QarSegment:
        """Materialize exactly one segment's info and payload as a QarSegment."""
        self._ensure_open()
        info = self._resolve_segment(segment)
        return QarSegment(
            info.name,
            self._read_info_for(info),
            self._read_payload_for(info),
        )

class QarWriter:
    """Streaming multi-volume writer for a QAR archive.\n
    Segments are written in order; only per-segment metadata is retained for
    the companion index.  The writer owns the archive set at ``path``: opening
    removes stale ``.vN`` companions and ``.idx``, and the base file is created
    immediately.  Automatic rotation uses the current volume size (including
    its headers) plus the next payload length against ``max_volume_size``;
    the first segment is always written to the non-empty base, even when it is
    larger than the limit.  A segment is never split across volumes.\n
    Use as a context manager or call :meth:`close`.  A failed write leaves the
    writer unusable; :meth:`close` then closes the stream and removes any
    companion index, leaving the partially written archive for inspection or
    deletion.
    """

    def __init__(
        self,
        path: object,
        *,
        max_volume_size: int | None = None,
        with_index: bool = True,
    ) -> None:
        self._base_path = _as_path(path)
        if max_volume_size is None:
            self._max_volume_size = get_qar_multi_vol_max_size()
        else:
            self._max_volume_size = _validate_positive_int(
                max_volume_size, "QarWriter max_volume_size"
            )
        self._with_index = bool(with_index)
        self._volume_index = 0
        self._volume_paths = [self._base_path]
        self._current_size = len(QAR_FORMAT_LINE)
        self._current_entry = 0
        self._current_segment_count = 0
        self._entries: list[QarSegmentInfo] = []
        self._failed = False
        self._closed = False
        _ensure_parent_dir(self._base_path)
        for stale_volume in _find_extra_volume_paths(self._base_path).values():
            _unlink_if_present(stale_volume)
        _unlink_if_present(self._base_path + ".idx")
        self._current_stream = open(self._base_path, "wb")
        try:
            self._current_stream.write(QAR_FORMAT_LINE)
        except Exception:
            self._current_stream.close()
            raise

    @property
    def path(self) -> str:
        return self._base_path

    @property
    def volume_paths(self) -> tuple[str, ...]:
        return tuple(self._volume_paths)

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("QarWriter: I/O operation on closed archive")

    def _ensure_writable(self) -> None:
        self._ensure_open()
        if self._failed:
            raise ValueError("QarWriter: archive is unusable after a failed write")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _open_new_volume(self) -> None:
        self._current_stream.close()
        self._volume_index += 1
        path = f"{self._base_path}.v{self._volume_index}"
        self._volume_paths.append(path)
        self._current_stream = open(path, "wb")
        try:
            self._current_stream.write(QAR_FORMAT_LINE)
        except Exception:
            self._current_stream.close()
            raise
        self._current_size = len(QAR_FORMAT_LINE)
        self._current_entry = 0
        self._current_segment_count = 0

    def _begin_segment(self, name: bytes, info: bytes, data_len: int) -> QarSegmentInfo:
        if (
            self._current_segment_count > 0
            and self._current_size + data_len > self._max_volume_size
        ):
            self._open_new_volume()
        header = f"QAR-FILE {len(name)} {len(info)} {data_len}\n".encode("ascii")
        offset = self._current_size
        offset_name = offset + len(header)
        offset_info = offset_name + len(name) + 1
        offset_data = offset_info + len(info) + 1
        offset_end = offset_data + data_len + 2
        stream = self._current_stream
        stream.write(header)
        stream.write(name)
        stream.write(b"\n")
        stream.write(info)
        stream.write(b"\n")
        return QarSegmentInfo(
            volume=self._volume_index,
            entry=self._current_entry,
            name=name,
            offset=offset,
            offset_name=offset_name,
            offset_info=offset_info,
            offset_data=offset_data,
            offset_end=offset_end,
            name_len=len(name),
            info_len=len(info),
            data_len=data_len,
        )

    def _end_segment(self, info: QarSegmentInfo) -> QarSegmentInfo:
        self._current_stream.write(b"\n\n")
        self._current_size = info.offset_end
        self._entries.append(info)
        self._current_entry += 1
        self._current_segment_count += 1
        return info

    def write_segment(
        self,
        name: object,
        info: object = None,
        payload: object = None,
    ) -> QarSegmentInfo:
        """Write one segment from a QarSegment or name/info/payload values.\n
        ``payload`` may be bytes-like or str.  It is written immediately; no
        whole-archive buffer is retained.  Returns the segment metadata.
        """
        self._ensure_writable()
        if isinstance(name, QarSegment):
            if info is not None or payload is not None:
                raise TypeError(
                    "QarWriter.write_segment: pass either one QarSegment or "
                    "name, info, payload"
                )
            name, info, payload = name.name, name.info, name.payload
        else:
            if info is None:
                info = b""
            if payload is None:
                payload = b""
        name_bytes = _as_bytes(name, "QarWriter segment name")
        info_bytes = _as_bytes(info, "QarWriter segment info")
        view = _as_payload_view(payload, "QarWriter segment payload")
        data_len = len(view)
        try:
            segment_info = self._begin_segment(name_bytes, info_bytes, data_len)
            self._current_stream.write(view)
            return self._end_segment(segment_info)
        except Exception:
            self._failed = True
            raise

    def write_segment_from_file(
        self,
        name: object,
        info: object,
        fileobj: object,
        *,
        data_len: int | None = None,
    ) -> QarSegmentInfo:
        """Stream one segment payload from a binary file-like object.\n
        ``data_len`` defaults to the seekable object's remaining bytes.  It
        must be given for a non-seekable object; the payload is then copied in
        bounded chunks and the stream must supply exactly that many bytes.
        """
        self._ensure_writable()
        if not hasattr(fileobj, "read"):
            raise TypeError(
                "QarWriter.write_segment_from_file: fileobj must have a read() "
                f"method, not {type(fileobj).__name__}"
            )
        if data_len is None:
            data_len = _remaining_file_size(fileobj)
        data_len = _validate_nonnegative_int(data_len, "QarWriter data_len")
        name_bytes = _as_bytes(name, "QarWriter segment name")
        info_bytes = _as_bytes(info, "QarWriter segment info")
        try:
            segment_info = self._begin_segment(name_bytes, info_bytes, data_len)
            remaining = data_len
            while remaining > 0:
                chunk = fileobj.read(min(_COPY_CHUNK_SIZE, remaining))  # type: ignore[attr-defined]
                if not chunk:
                    break
                view = _as_payload_view(chunk, "QarWriter file chunk")
                if len(view) > remaining:
                    raise ValueError(
                        "QarWriter.write_segment_from_file: file object returned "
                        f"more than the requested {min(_COPY_CHUNK_SIZE, remaining)} "
                        "bytes"
                    )
                self._current_stream.write(view)
                remaining -= len(view)
            if remaining:
                raise ValueError(
                    "QarWriter.write_segment_from_file: file object ended "
                    f"{remaining} bytes short of data_len={data_len}"
                )
            return self._end_segment(segment_info)
        except Exception:
            self._failed = True
            raise

    def write_segment_from_chunks(
        self,
        name: object,
        info: object,
        chunks: Iterable[object],
        *,
        data_len: int,
    ) -> QarSegmentInfo:
        """Stream one segment payload from an iterable of bytes-like chunks.\n
        ``data_len`` is mandatory because the QAR header records the length
        before the data.  The chunks must yield exactly ``data_len`` bytes.
        """
        self._ensure_writable()
        data_len = _validate_nonnegative_int(data_len, "QarWriter data_len")
        try:
            chunk_iter = iter(chunks)
        except TypeError:
            raise TypeError(
                "QarWriter.write_segment_from_chunks: chunks must be an iterable "
                f"of bytes-like values, not {type(chunks).__name__}"
            ) from None
        name_bytes = _as_bytes(name, "QarWriter segment name")
        info_bytes = _as_bytes(info, "QarWriter segment info")
        try:
            segment_info = self._begin_segment(name_bytes, info_bytes, data_len)
            remaining = data_len
            for chunk in chunk_iter:
                view = _as_payload_view(chunk, "QarWriter chunk")
                if len(view) > remaining:
                    raise ValueError(
                        "QarWriter.write_segment_from_chunks: chunks exceed "
                        f"data_len={data_len}"
                    )
                self._current_stream.write(view)
                remaining -= len(view)
            if remaining:
                raise ValueError(
                    "QarWriter.write_segment_from_chunks: chunks end "
                    f"{remaining} bytes short of data_len={data_len}"
                )
            return self._end_segment(segment_info)
        except Exception:
            self._failed = True
            raise

    def _write_index(self) -> None:
        with open(self._base_path + ".idx", "wb") as stream:
            stream.write(QAR_INDEX_FORMAT_LINE)
            for info in self._entries:
                entry = info.to_index_entry()
                _validate_index_entry(entry)
                stream.write(_format_qar_index_entry(entry))

    def flush(self) -> QarWriter:
        """Flush the current volume and write/rewrite the companion index."""
        self._ensure_open()
        if self._failed:
            raise ValueError("QarWriter: cannot flush after a failed write")
        self._current_stream.flush()
        if self._with_index:
            self._write_index()
        else:
            _unlink_if_present(self._base_path + ".idx")
        return self

    def close(self) -> None:
        """Flush and close the archive, or clean up after a failed write."""
        if self._closed:
            return
        try:
            if not self._failed:
                self.flush()
            else:
                _unlink_if_present(self._base_path + ".idx")
        finally:
            stream = self._current_stream
            self._current_stream = None  # type: ignore[assignment]
            if stream is not None:
                stream.close()
            self._closed = True

def read_qar(path: object, *, use_index: bool = True) -> QarReader:
    """Open a streaming QAR reader for *path* and its ``.vN`` companions.\n
    The returned :class:`QarReader` scans segment headers without reading
    payloads.  Its sequence operations yield metadata; read or stream a
    payload through the reader's explicit methods.  When ``use_index`` is true
    and ``<path>.idx`` exists, entries are streamed and checked against the
    scanned metadata; records not covered by the index remain listed.  Pass
    ``use_index=False`` to ignore a malformed or stale companion index.
    """
    return QarReader(path, use_index=use_index)

def write_qar(
    path: object,
    segments: Iterable[QarSegment],
    *,
    with_index: bool = True,
    max_volume_size: int | None = None,
) -> None:
    """Write a multi-volume QAR archive from QarSegment items, streaming.\n
    ``segments`` is iterated once (a generator is accepted); each segment is
    written immediately through :class:`QarWriter`.  ``max_volume_size``
    defaults to :func:`get_qar_multi_vol_max_size`.  Any stale ``.vN``
    companions and existing ``<path>.idx`` are removed when the writer opens.
    When ``with_index`` is false no companion index is left behind.
    """
    base = _as_path(path)
    try:
        segment_iter = iter(segments)
    except TypeError:
        raise TypeError(
            "write_qar: segments must be an iterable of QarSegment, not "
            f"{type(segments).__name__}"
        ) from None
    with QarWriter(
        base, max_volume_size=max_volume_size, with_index=with_index
    ) as writer:
        for position, segment in enumerate(segment_iter):
            if not isinstance(segment, QarSegment):
                raise TypeError(
                    f"write_qar: segment {position} must be a QarSegment, not "
                    f"{type(segment).__name__}"
                )
            writer.write_segment(segment)

def read_qar_index(path: object) -> list[QarIndexEntry]:
    """Read and parse a ``.qar.idx`` file at *path* (the index file itself)."""
    index_path = _as_path(path)
    with open(index_path, "rb") as stream:
        index_size = _stream_size(stream)
        return list(_iter_qar_index_stream(stream, file_size=index_size))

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
