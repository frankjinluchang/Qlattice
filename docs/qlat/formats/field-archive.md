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

Creating a fresh writer on an existing archive path is rejected. Appending
(`is_append=True`) reuses the grid recorded in `geon-info.txt` (warning if the
argument differs), truncates/repairs incomplete record tails, and extends the
existing `index.qar` (`qlat/qlat/lib/fields-io.cpp:770-885`).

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
`data_len <= 0`. A `crc32` or truncation mismatch rejects the record
(`read_data`, `qlat/qlat/lib/fields-io.cpp:550-584`).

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
  determined and loading as `Field` fails
  (`qlat/qlat/lib/field-raw-io.cpp:2032-2100`).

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
  record contains no dtype or precision tag.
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
offsets. When it is absent, the reader scans each node's record headers to
populate the field map; `fields_build_index` can later rebuild the index
(`qlat/qlat/lib/fields-io.cpp:894-940, 1589-1675`).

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
