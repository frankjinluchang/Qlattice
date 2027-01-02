# QAR archive format

This is the specification of the QAR archive format. For all `qlat_utils`
formats see [qlat_utils formats](../formats.md); for the Python API and CLI
tools see [qlat_qar.md](../qlat_qar.md) and [qlat_cli.md](../qlat_cli.md).

## Introduction

A simple file format which allows combining many files together into a single
archive.

## Utilities

```
Usage: qar list path.qar
Usage: qar build-idx path.qar
Usage: qar create path.qar path
Usage: qar extract path.qar path
Usage: qar cp path_src path_dst
Usage: qar cat path1 path2 ...
Usage: qar l path1.qar path2.qar ...
Usage: qar lr path1.qar path2.qar ...
Usage: qar b path1.qar path2.qar ...
Usage: qar br path1.qar path2.qar ...
Usage: qar c path1 path2 ...
Usage: qar x path1.qar path2.qar ...
Usage: qar cr path1 path2 ...
       Remove folders after qar files created
Usage: qar xr path1.qar path2.qar ...
       Remove qar files after folder extracted
```

```
Usage: qar-glimpse path1.qar path2.qar ... path1 path2 ...
```

The same actions are available through `python3 -m qlat_utils qar ...` and
`python3 -m qlat_utils qar-glimpse ...`; see [qlat_cli.md](../qlat_cli.md).
For `qar-glimpse`, arguments ending in `.qar` are listed recursively, while
other paths are printed as their stored file contents.

## Multiple volumes

Can store the single folder in multiple `qar` archives. For example:

```
folder.qar
folder.qar.v1
folder.qar.v2
folder.qar.v3
```

Each file is a valid `qar` file on its own, but only contains a portion of the content of the original folder.

Volume 0 is the base `folder.qar`; volume `n` (n >= 1) is `folder.qar.vN`. A single file is never split across volumes.

On read, volumes are discovered by trying volume 0, then `.v1`, `.v2`, ... and
stopping at the first missing companion; a gap therefore hides later volumes
(see [Reader tolerance and qlat-ref strictness](#reader-tolerance-and-qlat-ref-strictness)).

The `qlat_utils` writer takes its default rotation threshold from the environment
variable `q_qar_multi_vol_max_size` (500,000,000,000 bytes when unset).  Its
`set_qar_multi_vol_max_size` setter accepts zero or a negative value, which
disables rotation; resetting it to `None` restores the environment-aware
default.  Before writing each segment the writer compares the current volume's
end offset (already-written headers included) plus the segment payload length
with the threshold.  If the sum exceeds it, the writer starts the next `.vN`
volume; the incoming segment's own header is not part of that comparison.  A
segment is never split, so one oversized segment can make its volume larger
than the threshold.

Both the `qlat_utils` and the pure-NumPy `qlat_ref` writer keep an oversized
first segment on the non-empty base file, so a generated index begins at volume
0.  The historical `qlat_utils` shape with a header-only base and the oversized
first segment in `.v1` (and an index beginning at volume 1) remains readable by
both readers; existing archives are not rewritten automatically.  The reference
threshold is positive-integer-only, ignores
`q_qar_multi_vol_max_size`, and `set_qar_multi_vol_max_size(None)` restores a
fixed 500 GB default; see the
[qlat_ref overview](../../qlat-ref/qlat_ref_overview.md#multi-volume-rotation-and-configuration).

Writing an archive owns its volume set: opening a `qlat_utils` archive for a
truncating write replaces the base and removes stale canonical `.v<digits>`
companions across gaps, while an append removes `.vN` companions at or beyond
its current volume count.  `qar_extract(is_remove_qar_after=True)` also removes
companions across gaps when the parent is a filesystem directory.  Cleanup
preserves `.v0`, `.v01`, `.v1.bak`, unrelated names and directories; read
discovery still stops at the first gap, and `properly_truncate_qar_file`
remains limited to the contiguous prefix.

## Note

1. Only store file names and content of files (allow record some info about the file in FILE-INFO).
2. '/' is allowed in `FILE-NAME`, and represent directory structure after extraction.
3. Does not store directories in QAR format. During extraction, directories will only be created to allow the files to be extracted to the specified path.
4. Empty directories will not be recorded and recovered after extraction.
5. The format is unversioned: there is no version field, no compression and no embedded checksum. The `FILE-FORMAT-LINE` is checked when reading.
6. A `.qar.idx` companion index is optional; a `.qar` archive can be read by scanning it sequentially without an index.
7. On read, `qfopen` can resolve a path that is not a plain file from a `<dir>.qar` archive (parent directories are searched, and nested QAR archives are supported). Writes always go to ordinary files. See `qfopen` and `get_qar_read_cache_key` in `qlat-utils/qlat_utils/lib/qar.cpp`.

## QAR file format (`.qar`)

Source code located in `qlat-utils/qlat_utils/include/qlat-utils/qar.h`
Example file is located in `docs/contents/qar-sample.qar`.

```

FILE-FORMAT-LINE

FILE-HEADER
[newline character]
FILE-NAME
[newline character]
FILE-INFO
[newline character]
FILE-DATA
[newline character]
[newline character]

FILE-HEADER
[newline character]
FILE-NAME
[newline character]
FILE-INFO
[newline character]
FILE-DATA
[newline character]
[newline character]

...

```

### FILE-FORMAT-LINE

```
"#!/usr/bin/env qar-glimpse\n\n"
```

NOTE: There are two newline characters in the end of the `FILE-FORMAT-LINE`.
Quote symbols are not part of the `FILE-FORMAT-LINE`.

### FILE-HEADER

```
"QAR-FILE"
[one or more space characters]
[FILE-NAME size in bytes stored in ASCII]
[one or more space characters]
[FILE-INFO size in bytes stored in ASCII]
[one or more space characters]
[FILE-DATA size in bytes stored in ASCII]
```

Quote symbols are not part of the `FILE-HEADER`.

### FILE-INFO

Can store some metadata information about the file. The default is simply empty.

### Segment size

```
[FILE-HEADER size] + 1 + [FILE-NAME size] + 1 + [FILE-INFO size] + 1 + [FILE-DATA size] + 2
```

### Example

```
#!/usr/bin/env qar-glimpse

QAR-FILE 13 0 20
filename1.txt

Contents for file1.


QAR-FILE 13 0 20
filename2.txt

Contents for file2.


QAR-FILE 13 0 20
filename3.txt

Contents for file3.


QAR-FILE 18 0 21
folder1/file-a.txt

Contents for file-a.


QAR-FILE 18 0 21
folder2/file-b.txt

Contents for file-b.


QAR-FILE 18 0 21
folder2/file-c.txt

Contents for file-c.


```

## QAR Index file format (.qar.idx)

A `.qar.idx` file is a companion index to a `.qar` archive (or multi-volume set). It is generated by `qar build-idx` and by index-growing writes. A present index accelerates reads, but each entry is validated against the actual segment metadata (offset, end offset, header, and filename); on a mismatch the reader warns, rejects that entry, and falls back to scanning from the last valid offset. Records not covered by a valid index are still found by scanning. The `.qar.idx` format stores no checksum.

Source code: `show_qar_index` and `parse_qar_index` in `qlat-utils/qlat_utils/lib/qar.cpp`.

```

IDX-FORMAT-LINE

ENTRY-HEADER
[newline character]
ENTRY-FILENAME
[newline character]
ENTRY-SEGMENT-INFO
[newline character]
[newline character]

ENTRY-HEADER
[newline character]
ENTRY-FILENAME
[newline character]
ENTRY-SEGMENT-INFO
[newline character]
[newline character]

...

```

### IDX-FORMAT-LINE

```
"#!/usr/bin/env qar-idx-glimpse\n\n"
```

NOTE: There are two newline characters in the end of the `IDX-FORMAT-LINE`.

### ENTRY-HEADER

```
"QAR-FILE-IDX"
[one or more space characters]
[volume index, stored in ASCII]
[one or more space characters]
[entry index within volume (0-based), stored in ASCII]
[one or more space characters]
[filename length in bytes, stored in ASCII]
```

### ENTRY-FILENAME

The full path of the file as stored in the archive (may contain `/` for directory structure).

### ENTRY-SEGMENT-INFO

```
[offset] [offset_fn] [offset_info] [offset_data] [offset_end] [fn_len] [info_len] [data_len]
```

Each value is a `Long` integer stored in ASCII, separated by single space characters.
All offsets are absolute byte offsets within the volume file identified by the
entry's volume index (volume 0 is the base `.qar`; volume `n` is its `.vN`
companion), not offsets into the base archive or a concatenation of volumes:

| Field        | Description                                                 |
|--------------|-------------------------------------------------------------|
| `offset`     | Absolute byte offset of the segment's FILE-HEADER start within the volume |
| `offset_fn`  | Absolute byte offset of the segment's FILE-NAME within the volume |
| `offset_info`| Absolute byte offset of the segment's FILE-INFO within the volume |
| `offset_data`| Absolute byte offset of the segment's FILE-DATA within the volume |
| `offset_end` | Absolute byte offset past the end of the segment (after `\n\n`) within the volume |
| `fn_len`     | Length of FILE-NAME in bytes                                |
| `info_len`   | Length of FILE-INFO in bytes                                |
| `data_len`   | Length of FILE-DATA in bytes                                |

### Index entry size

```
len(ENTRY-HEADER) + 1 + len(ENTRY-FILENAME) + 1 + len(ENTRY-SEGMENT-INFO) + 1 + 1
```

### Example

```
#!/usr/bin/env qar-idx-glimpse

QAR-FILE-IDX 0 0 13
filename1.txt
28 45 59 60 82 13 0 20

QAR-FILE-IDX 0 1 13
filename2.txt
82 99 113 114 136 13 0 20

QAR-FILE-IDX 0 2 13
filename3.txt
136 153 167 168 190 13 0 20

QAR-FILE-IDX 0 3 18
folder1/file-a.txt
190 207 226 227 250 18 0 21

QAR-FILE-IDX 0 4 18
folder2/file-b.txt
250 267 286 287 310 18 0 21

QAR-FILE-IDX 0 5 18
folder2/file-c.txt
310 327 346 347 370 18 0 21

```

This example corresponds to the `.qar` sample above. All entries belong to volume index `0`. The segment info values reference byte offsets into `qar-sample.qar`.

## Reader tolerance and qlat-ref strictness

The format has no end-of-archive marker or stored total size, and the
`qlat_utils` reader (used by `qar list`, `qar cat`, `qar extract`, ...) is
tolerant of some damage that a strict parser rejects:

- **Trailing garbage.** The sequential scan stops with a warning at the first
  position where a valid `QAR-FILE` header cannot be read, so bytes appended
  after the last valid segment are skipped and the earlier files stay listable
  and readable. `properly_truncate_qar_file(path)` scans each existing volume,
  finds the end of the last valid segment, truncates the volume to that offset
  (removing the trailing bytes) and returns the surviving file names; with
  `is_only_check=True` it reports without truncating.
- **Volume gap.** Discovery stops at the first missing `.vN` as described under
  [Multiple volumes](#multiple-volumes), so listing silently returns only the
  records from the contiguous prefix and any `.vN` beyond the gap is not seen.
- **Stale index.** A well-formed `.qar.idx` whose entries do not match the
  actual segments is not trusted.  For each entry the reader checks that the
  offset equals the current running offset, `offset_end` is within the volume
  file, the segment header read at that offset matches the indexed segment
  metadata, and the stored filename matches the indexed filename.  A mismatch
  warns, rejects that entry, stops installing later entries for that volume,
  and falls back to scanning from the last valid offset; `list` and `read_data`
  therefore still succeed.  The same validation applies to read mode, append
  mode and an explicit `read_qar_index` call, and leaves the volume's
  read-through state unchanged.  A stale `.idx` whose entry count happens to
  match the current index may remain until `qar_build_index` or an
  index-growing write, but readers never trust its old names or offsets.
  Structurally malformed indexes still fail differently: `parse_qar_index`
  accepts a first indexed volume greater than 0 (for the legacy shape),
  requires non-negative volumes, consecutive volume groups and entry indexes
  starting at 0 for each group, and rejects negative volumes or group gaps;
  `QarFile::init` reports the parse error and asserts instead of ignoring a bad
  index.

The pure-NumPy [`qlat_ref`](../../qlat-ref/qlat_ref_overview.md) reader
(`qlat_ref.qar.read_qar`) is deliberately stricter on these points: it raises
`QarFormatError` for a malformed `QAR-FILE` header (including trailing garbage),
for a missing companion volume in a volume set, and for a companion index that
does not match the scanned records. `read_qar(..., use_index=False)` skips the
index check (so a stale `.qar.idx` does not block reading) but not the
archive-body checks.  The reader scans segment headers without reading info or
payload bytes and reads payloads only through explicit methods; the optional
companion index is validated incrementally.  Each index entry must match the
scanned segment metadata, including its entry number; wrong, duplicate or
out-of-order entry numbers are rejected.  Index order and coverage are not
constrained: an index may start at a later volume, and segments not covered by
it remain listed.  The reader's streaming API and the writer's multi-volume
behavior are summarized under [Multiple volumes](#multiple-volumes) and in the
[qlat_ref overview](../../qlat-ref/qlat_ref_overview.md#streaming-qar-and-field-archive-io).
These strict-reader choices are documented in the `qlat_ref.qar` module docstring
and belong with the other known deviations in the qlat-ref documentation
([qlat_ref overview](../../qlat-ref/qlat_ref_overview.md), "Known Deviations
from qlat"); this page records the qlat_utils tolerance and only the contrast
needed to read its own format.
