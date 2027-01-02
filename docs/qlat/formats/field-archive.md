# Shuffled field archive format

The shuffled field archive is a directory of per-node record files plus a
small metadata file and (normally) a QAR index. It stores multiple named
`Field` or `SelectedField` entries, including a selection bitset for sparse
`SelectedField` records. The Python API is
[`ShuffledFieldsWriter` / `ShuffledFieldsReader`](../qlat_fields_io.md).

## API

| Entry point | Behavior |
|---|---|
| `ShuffledFieldsWriter(path, new_size_node, is_append=False)` / `open_fields(path, "w", new_size_node)` | Creates an archive over the given I/O node grid |
| `writer.write(fn, obj)` or `obj.save(writer, field_name=fn)` | Adds one named `Field` or `SelectedField` record |
| `ShuffledFieldsReader(path, new_size_node=None)` / `open_fields(path, "r", new_size_node=None)` | Reads the archive; the grid comes from `geon-info.txt`, or from `new_size_node` when it is absent |
| `reader.read(fn, obj)` or `obj.load(reader, field_name=fn)` | Reads a record into a target with the desired `DataType` |
| `reader.read_raw(fn)` | Reads a record as a raw `Char` `Field` or `SelectedField` |
| `reader.list()`, `reader.has(fn)`, `reader.is_sparse_field(fn)`, `reader.has_duplicates()` | Inspect the archive |
| `fields_build_index(path, new_size_node=None)` | Rebuilds `index.qar` from record scans |

`field_name` is required for an archive target and rejected for a path target
in the Python `Field`/`SelectedField` API. `skip_if_exists=True` is accepted
only for archive writes. Archive writes and reads are collective: all
participating ranks participate in the shuffle between the current field
distribution and the archive I/O grid.

## Directory layout

```text
<path>/
├── geon-info.txt
├── index.qar
├── 00/
│   └── 0000000000        # record file for I/O node 0
├── 01/
│   └── 0000000001        # record file for I/O node 1
└── ...                   # through the archive I/O grid size
```

- `fields_writer_dirs_geon_info` creates `<path>` and its numbered
  subdirectories (`00` through `min(num_node, 32) - 1`) and writes
  `geon-info.txt` (`qlat/qlat/lib/fields-io.cpp:168-182`). Per-node record
  files use the same `dist_file_name(path, id_node, num_node)` layout as the
  distributed field directory (`qlat/qlat/include/qlat/field-archive.h:89-94`).
- A node's record file is an append-only sequence of variable-length records,
  one per named field written through that node. There is no separate record
  directory inside each file; the record header defines the boundaries.
- There is no `checkpoint` or `checksums.txt`. Integrity is carried per record
  by its CRC, and the directory is not committed by a single atomic rename.
  `index.qar` is the index of record extents; it can be missing and can be
  rebuilt.

### `geon-info.txt`

Written by `fields_writer_dirs_geon_info` as four-component grid text:

```text
geon.num_node = <int>
geon.size_node[0] = <int>
geon.size_node[1] = <int>
geon.size_node[2] = <int>
geon.size_node[3] = <int>
```

`num_node` must equal `volume(size_node)`
(`qlat/qlat/lib/fields-io.cpp:186-203`). When the reader opens an archive that
has `geon-info.txt`, it uses that stored grid; a supplied `new_size_node` is
not used to override it. Only when `geon-info.txt` is absent does the reader
fall back to a non-empty `new_size_node` argument, so an archive without
`geon-info.txt` requires the caller to supply the grid
(`qlat/qlat/lib/fields-io.cpp:894-910`).

In the qlat C++ writer, creating a fresh writer on an existing archive path is
rejected. Appending (`is_append=True`) reuses the grid recorded in
`geon-info.txt` (warning if the argument differs), repairs an incomplete tail
record by truncating each record file back to the end of the last complete
record (warning when it truncates), and extends the existing `index.qar`
(`qlat/qlat/lib/fields-io.cpp:770-885`).  That writer does not repair arbitrary
garbage appended after the last valid record: the append's record scan fails
with `ValueError` (`offset_start + pos == offset_end`, from the QFile
exact-extent check) rather than truncating the junk away.  The pure-NumPy
`qlat_ref` append path differs: it drops the garbage and keeps the common
complete-record prefix; see
[Streaming IO in `qlat_ref`](#streaming-io-in-qlat-ref).

## Record layout

Each record is a little-endian header followed immediately by a payload:

| Field | Size | Encoding | Meaning |
|---|---|---|---|
| `tag_len` | 4 bytes | signed 32-bit LE | Length of the field name including its terminating NUL |
| `field_name` | `tag_len` bytes | bytes | Field name, terminated by one NUL byte |
| `crc32` | 4 bytes | unsigned 32-bit LE | zlib CRC-32 of the `data_len` payload bytes |
| `nd` | 4 bytes | signed 32-bit LE | Dimension count; must be 4 |
| `gd[0..3]` | 16 bytes | signed 32-bit LE each | `total_site[0..3]`; `gd[0]` is negated for a sparse record |
| `num_procs[0..3]` | 16 bytes | signed 32-bit LE each | I/O grid `size_node[0..3]`; must equal the reader's archive grid |
| `data_len` | 8 bytes | signed 64-bit LE | Payload length in bytes; must be positive |
| `data` | `data_len` bytes | raw bytes | Payload described below |

The layout is written and read by `write` and `read_tag`
(`qlat/qlat/lib/fields-io.cpp:323-414, 417-545`). All metadata integers are
little-endian; there is no padding or alignment between fields. A record is
not valid if `tag_len <= 0`, `nd != 4`, the grid does not match, or
`data_len <= 0`. A `crc32` mismatch or a truncated payload rejects that record
when it is loaded (`read_data`, `qlat/qlat/lib/fields-io.cpp:550-584`); it
does not invalidate records already registered before it.

In qlat's C++ reader, a truncated tail and a garbage tail behave differently.
If the last record file is truncated inside its final record's payload, the
archive still opens and `reader.list()` includes the records before it; the
truncated record's name is still registered from its intact header (with a
`file_size not large enough` warning), but loading it raises `ValueError` from
the exact-extent read check (`offset_start + pos == offset_end`). If a record
header itself is cut off, the scan simply stops at the preceding complete
record. Arbitrary bytes appended after the last valid record are not ignored:
in qlat's C++ reader, both opening the archive and appending to it fail with
the same `ValueError` while scanning the tail.  The pure-NumPy `qlat_ref`
reader also rejects a garbage tail on strict open/list, but its append path
repairs it by truncating every node stream to the common complete-record
prefix (see [Streaming IO in `qlat_ref`](#streaming-io-in-qlat-ref)).

### Dense `Field` payload

For a dense record (`gd[0] > 0`), `data` is the field's raw site bytes for the
record's I/O node. Its length is
`local_volume * multiplicity * sizeof(M)`, where the local volume is
`volume(total_site / num_procs)`. The record stores neither `multiplicity` nor
`sizeof(M)`; the loader derives the multiplicity from `data_len`, the target
site volume, and the target element byte size
(`qlat/qlat/lib/field-raw-io.cpp:2032-2100`).

### Sparse `SelectedField` payload

For a sparse record (`gd[0] < 0`), `data` begins with a bitset and continues
with only the selected-site bytes:

```text
offset 0:                         bitset of ceil(local_volume / 8) bytes
offset ceil(local_volume/8):      selected-site payload (may be empty)
```

- Bit `i` is bit `i % 8` of byte `i / 8`; bit set means site `i` is selected.
- The bitset length is `1 + (local_volume - 1) / 8` (for positive
  `local_volume`), matching `BitSet` in `qlat/qlat/include/qlat/field-archive.h`.
- The selected payload contains, in increasing local site index, the
  `multiplicity * sizeof(M)` bytes of each site whose bit is set. The block
  size is recovered as `(data_len - bitset_bytes) / popcount(bitset)`.
- `data_len` and `crc32` cover the **entire** bitset-plus-selected-payload
  block; the bitset is not excluded from the record CRC.

`raw_selected_field_archive_save` writes this payload and sets the negative
flag (`qlat/qlat/lib/field-raw-io.cpp:2180-2238`). On read:

- Loading into a `SelectedField` can recover the `FieldSelection` from the
  bitset when the destination has no initialized selection. If the
  destination already has one, the record must contain that receiver's
  selected sites; otherwise the load fails with
  `field_load: selected field does not contain receiver selection`. Recovery
  from the bitset restores the selected-site set (with `indices` in site
  order), but assigns rank `0` to every selected site; the original rank
  labels are not stored in the record.
- Loading a sparse record into a `Field` decompresses the bitset to zeros at
  unselected sites. If the bitset selects no sites, the multiplicity cannot be
  determined and loading as `Field` fails with `ValueError`
  `field_load: selected field record has no selected points; cannot determine
  multiplicity` (`qlat/qlat/lib/field-raw-io.cpp:2078-2090`). This failure is
  intentional; the old `code == 0` MPI broadcast assertion is gone.
- In that empty-sparse case, loading into a `SelectedField` succeeds with an
  empty selection. A receiver initialized with a positive multiplicity keeps
  that multiplicity and its empty selection, with shape `(0, multiplicity)`; a
  receiver with no selection or multiplicity becomes an uninitialized empty
  `SelectedField` with the recovered empty selection attached, multiplicity 0,
  and shape `(0, 0)`. A receiver selection containing any site is rejected
  collectively with `field_load: selected field does not contain receiver
  selection`. The pure-NumPy `qlat_ref` reader agrees on the empty-selection
  shapes and multiplicity rules and on the nonempty-receiver rejection, but it
  differs on geometry: an empty receiver selection built on a different
  `total_site` is accepted by qlat (the empty branch checks only the
  selected-site count, `qlat/qlat/lib/field-raw-io.cpp:2522-2526`) and rejected
  by `qlat_ref` with `SelectedField.load: receiver selection total_site
  mismatch`. Matching-geometry and nonempty-receiver cases agree; no data are
  loaded in the divergent case. See the
  [qlat_ref overview](../../qlat-ref/qlat_ref_overview.md#known-deviations-from-qlat).

Archive `SelectedField` records are therefore self-contained with respect to
selection, unlike the [local SelectedField file](selected-field.md).

## Endianness, precision, and dtype

- The record header metadata is always little-endian. The record payload is
  little-endian when `endian="auto"`; explicit `endian="little"`, `"big"`, and
  `"native"` select the payload order (`raw_archive_prepare_field_save` and
  the archive loaders in `qlat/qlat/lib/field-raw-io.cpp:1842-1935,
  2102-2179`). There is no separate marker for the payload byte order in the
  record.
- `precision="float"`/`"double"` uses the same 19-dtype capability set as the
  Field formats: all canonical dtypes except `Long`, `Int`, `Char`, and
  `Coordinate`. The caller must request the same precision when reading.
  A width-changing conversion changes the stored word representation; the
  record contains no dtype or precision tag. Archive dense and selected loads
  raise `ValueError` for detectable precision, payload-size, and shard or
  selected-block multiplicity mismatches on every rank; a mismatch whose
  payload size is divisible by the read dtype can still be silently
  reinterpreted. See
  [Known limitations](../formats.md#known-limitations).
- The record stores no dtype tag. `reader.read(fn, obj)` interprets the bytes
  as `obj.dtype`; `reader.read_raw(fn)` reads a `Char` `Field` or
  `SelectedField` view.

## `index.qar`

`index.qar` is a QAR archive. Its container syntax, optional `.idx` companion,
and read resolution are specified in
[QAR archive format](../../qlat-utils/formats/qar.md). The field format uses
one QAR member per field:

- Member name: the field's zero-based ordinal as decimal text (`0`, `1`, ...).
- Member content: the index descriptor generated by `show_field_index`
  (`qlat/qlat/lib/fields-io.cpp:1408-1443`):

```text
<field_name_byte_length>\n   # field_name.size(), excluding NUL
<field_name>\n
dense\n                 # or "sparse\n"
<offset_start_0> <offset_start_1> ... <offset_start_N-1>\n
<offset_stop_0> <offset_stop_1> ... <offset_stop_N-1>\n
```

Offsets are absolute byte positions in each per-node record file, listed in
node-id order (the archive has `N = volume(size_node)` files). The
`dense`/`sparse` line mirrors the sign of `gd[0]` in the record. The QAR
members are written through `write_from_data(qar_index, show(idx), "", ...)`
as fields are saved (`qlat/qlat/lib/fields-io.cpp:1629-1648`).

When `index.qar` is present, the reader loads these descriptors and uses their
offsets. When it is absent or malformed, the reader warns and falls back
collectively to scanning each node's record headers to populate the field map;
`fields_build_index` can later rebuild the index
(`qlat/qlat/lib/fields-io.cpp:894-940, 1589-1675`).

## Streaming IO in `qlat_ref`

The pure-NumPy reference reads and writes the same on-disk format in one
process, serially.  Its reader and writer use the streaming QAR layer for
`index.qar`; the per-node record files remain plain, append-only
qlat-compatible streams and are never split.

**Writer.**  `open_fields(path, "w", new_size_node)` creates the directory,
`geon-info.txt` and the empty per-node record files immediately.  `Field` and
`SelectedField` saves append each record directly to the per-node streams; only
the record offsets and lengths are retained for the index.  `flush()` and
`close()` rebuild `index.qar` and its optional `.idx` through `QarWriter`, with
one QAR member per stored field record in archive order.  Because `index.qar`
is a real QAR file written by `QarWriter`, it can itself rotate across
`index.qar.vN` volumes under the QAR threshold (see
[QAR multiple volumes](../../qlat-utils/formats/qar.md#multiple-volumes)).
Reopening for append header-scans the node files, truncates every node stream to
the common complete-record prefix (a record must be complete and agree in name,
sparsity, lattice size and node grid across all nodes), and then appends new
records without loading existing payloads.  `fields_build_index` writes only
the index: node streams stay byte-for-byte unchanged, duplicate-name records are
preserved, and a corrupt payload does not prevent the rebuild because metadata
comes from header scans.

**Reader.**  Opening an archive scans node record headers only, seeking over
payloads, so `list`, `has`, `is_sparse_field` and `has_duplicates` do not read
payload bytes.  The reader opens `index.qar` with `QarReader(..., use_index=False)`
and uses its member order when that index is readable; an absent or broken index
falls back to the first-seen header-scan order, and records appended after the
index was written are appended to the list.  Only the requested field's per-node
records are read when it is loaded; other fields' payloads are untouched.
Record headers are revalidated and the CRC is checked at that load, not when the
archive is opened: a CRC mismatch therefore fails the affected load while
opening, listing and unrelated fields still work.  `entry()` is the explicit
compatibility helper that materializes the raw records for one field.

See the [qlat_ref overview](../../qlat-ref/qlat_ref_overview.md#field-archive-streaming)
for the serial API surface and the multi-volume rotation/configuration
differences.

## Related pages and sources

- [qlat formats](../formats.md); [local Field format](field-local.md);
  [distributed Field directory](field-distributed.md);
  [local SelectedField format](selected-field.md).
- [QAR archive format](../../qlat-utils/formats/qar.md) for `index.qar`'s
  container and [qlat_utils formats](../../qlat-utils/formats.md).
- Source: `qlat/qlat/lib/fields-io.cpp` (record/index format and reader/writer
  behavior), `qlat/qlat/include/qlat/field-archive.h` (`BitSet`, shard names),
  `qlat/qlat/lib/field-raw-io.cpp` (Field/SelectedField record payloads), and
  `qlat/qlat/fields_io.py` (public Python document API).
