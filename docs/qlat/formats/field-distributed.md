# Distributed Field directory format

The distributed `Field` format is a directory holding numeric metadata, a
checksum file, a completion marker, and one raw shard file per I/O node.
`Field.save(path, new_size_node=grid)` writes it; `Field.load(path, ...)`
recognizes it and reads it. It is written by `raw_field_dist_write`
(`qlat/qlat/lib/field-raw-io.cpp:809-928`) and read by `raw_field_dist_read`
(`qlat/qlat/lib/field-raw-io.cpp:958-1085`).

## API and collective behavior

| Entry point | Behavior |
|---|---|
| `Field.save(path, new_size_node=grid, precision=None, endian="auto")` | Writes the directory for the given I/O grid and returns its payload byte count |
| `Field.load(path, new_size_node=grid, precision=None, endian="auto")` | Reads the directory and returns its payload byte count; `new_size_node` is optional |
| C++ `field_save` / `field_load` path overloads with a non-empty `new_size_node` | The library calls used by the Python methods |

`new_size_node` is the four-component I/O node grid. The field geometry must be
divisible by it, and the directory's shard count is `volume(new_size_node)`.
The writer shuffles the source field over the current MPI ranks into that I/O
grid; the reader shuffles the shards back into the current field distribution.
Both operations are collective over the participating ranks. Saving also
requires the source geometry to be halo-free (`is_only_local`); the writer
asserts this before shuffling.

## Directory layout

```text
<path>/
├── geo-info.txt
├── checksums.txt
├── checkpoint
├── 00/
│   └── 0000000000
├── 01/
│   └── 0000000001
└── ...                    (node files through the I/O grid size)
```

- Directories are numbered with `%02d` from `0` to
  `min(num_node, 32) - 1`. Shard files are named `%010d` using the zero-based
  I/O node id:
  `compute_dist_file_dir_id` and `dist_file_name` in
  `qlat/qlat/include/qlat/field-archive.h:72-94`. For a grid of more than 32
  nodes, neighboring nodes share a numbered directory.
- Each node shard is a raw byte sequence with **no per-shard header** and no
  dtype tag. Its expected size is
  `local_volume * multiplicity * sizeof(M)` for that node's sub-volume.
- The directory is first assembled at `<path>.partial`; after the metadata,
  shards, checksums, and `checkpoint` exist, it is renamed to `<path>`
  (`qlat/qlat/lib/field-raw-io.cpp:927`). A directory without `checkpoint` is
  treated as incomplete by the reader.

## `geo-info.txt`

`geo-info.txt` is written by node 0 as ASCII `key = value` lines
(`qlat/qlat/lib/field-raw-io.cpp:838-880`). The complete writer key set is:

| Key | Value |
|---|---|
| `node_file_size` | `multiplicity * sizeof(M) * local_volume` for one shard |
| `multiplicity` | On-disk multiplicity per site |
| `sizeof(M)` | On-disk element size in bytes |
| `geo.geon.num_node` | Number of I/O nodes (`volume(size_node)`) |
| `geo.geon.size_node[0..3]` | The I/O grid recorded by this directory |
| `geo.local_volume()` | Number of sites per shard |
| `geo.node_site[0..3]` | Lattice extent of one shard |
| `PI` | Diagnostic ASCII value of π (20 decimal places) |
| `PI_double` | Diagnostic 8 bytes of host `double` PI, space-separated hex |
| `PI_float` | Diagnostic 4 bytes of host `float` PI, space-separated hex |

The `PI`, `PI_double`, and `PI_float` values are diagnostics: their byte order
depends on the writing host and the loader does not use them. The loader reads
only `multiplicity`, `sizeof(M)`, `geo.geon.size_node[0..3]`, and
`geo.node_site[0..3]` (`qlat/qlat/lib/field-raw-io.cpp:971-983`). It also
accepts the legacy key spellings `geo.multiplicity`, `geo.sizeNode[0..3]`, and
`geo.nodeSite[0..3]`. `node_file_size`, `geo.geon.num_node`, and
`geo.local_volume()` are informational to the current loader.

The recorded geometry is the product of `size_node` and `node_site`. The
expected shard count is `volume(size_node)`. A shard file is opened at the path
given by `dist_file_name(path, id_node, volume(size_node))`.

## `checksums.txt`

`checksums.txt` is ASCII text with one blank line after the first value
(`qlat/qlat/lib/field-raw-io.cpp:904-923`):

```text
<8 uppercase hex digits>
<blank line>
<8 uppercase hex digits>
<8 uppercase hex digits>
...
```

(The explanatory labels in the paragraph below are not part of the file; each
line contains only eight hexadecimal digits.)

- Each per-node value is the zlib CRC-32 of that node's raw shard bytes.
- The first value is not the CRC of the concatenated payload. It is the
  zlib CRC-32 of the array of per-node CRCs, each represented as a 4-byte
  big-endian word.
- A missing `checksums.txt` produces a warning. On read, a mismatch prints a
  warning and sets the `is_checksum_mismatch()` flag. If that flag was already
  enabled before the read, the read asserts instead of silently accepting the
  mismatch (`qlat/qlat/lib/field-raw-io.cpp:1042-1075`).

## Payload, dtype, and endianness

- `Field.load` uses the target field's `DataType`; there is no dtype tag in
  the directory. On-disk `sizeof(M)` and `multiplicity` are converted to the
  target element size: `read_mult = disk_mult * disk_sizeof_M /
  target_sizeof_M`. The division must be exact, otherwise the load fails
  (`qlat/qlat/lib/field-raw-io.cpp:992-1001`). The per-shard expected byte
  count is then `read_mult * target_sizeof_M * local_volume`.
- `endian="auto"` stores the shards big-endian. Explicit `"little"`, `"big"`,
  and `"native"` select that byte order. The swap width follows the element's
  storage word size, as in the [local Field format](field-local.md).
- `precision="float"`/`"double"` follows the same 19-type support and
  validation as the local Field format; the caller must pass the same
  precision when reading. Detectable precision mismatches raise `ValueError`
  (`"precision file size mismatch"`), and native loads reject narrowed stored
  layouts (`"native file size mismatch"`); see
  [Known limitations](../formats.md#known-limitations).

## Detection and read errors

`Field.load` first looks for a distributed directory
(`raw_dist_root_for_path`, `qlat/qlat/lib/field-raw-io.cpp:930-956`):

- It checks `path/geo-info.txt` using the QAR-aware existence test. If found,
  that path is the directory.
- Otherwise, if `path` names a regular file, it checks up to four parent
  directories for `geo-info.txt`, allowing a file inside the directory to be
  named as the load path. If `path` is a directory without `geo-info.txt`, it
  is not a distributed layout.
- If a directory is found and `new_size_node` was supplied, the stored
  `size_node` must equal it; otherwise the load raises `ValueError` ("... does
  not match the distributed directory geo-info.txt"). Passing `new_size_node`
  for a path that is not a distributed/QAR field directory is also a
  `ValueError` (`qlat/qlat/lib/field-raw-io.cpp:1170-1194`).
- The read returns `0` when `checkpoint` is absent. A missing shard file is an
  error; a short shard read fails the expected-size assertion. A non-exact
  `multiplicity * sizeof(M)` conversion is the geometry/multiplicity error.
- Reads use QAR-aware `qfopen` lookups, so the same directory layout can be
  resolved through a `qfopen` QAR prefix as well as the plain filesystem; the
  container itself is specified in
  [QAR archive format](../../qlat-utils/formats/qar.md).

The directory has no dtype, precision, or endian metadata beyond the word
layout implied by `sizeof(M)`; those settings are supplied by the caller. The
resulting ambiguities are listed under
[Known limitations](../formats.md#known-limitations).

## Related pages and sources

- [qlat formats](../formats.md) and the
  [local Field format](field-local.md).
- [Shuffled field archive format](field-archive.md) — a directory with named
  records and a QAR index instead of one field per directory.
- [Local SelectedField file format](selected-field.md) — no distributed
  directory variant exists for `SelectedField`.
- Source: `qlat/qlat/lib/field-raw-io.cpp` (`raw_field_dist_write`,
  `raw_field_dist_read`, `raw_dist_root_for_path`),
  `qlat/qlat/include/qlat/field-archive.h` (`dist_file_name`,
  `DATA_READ_WRITE_NUMBER_OF_DIRECTORIES`).
