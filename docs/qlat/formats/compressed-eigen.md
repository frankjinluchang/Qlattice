# Compressed eigenvector archive format

This page specifies the compressed-eigenvector archive format used by
`qlat.CompressedEigenSystemData` (Python) and by the C++
`load_compressed_eigen_system_data`/`save_compressed_eigen_system_data` pair.
For the format summary see [qlat formats](../formats.md); for the class API see
[qlat_fields_io.md](../qlat_fields_io.md#compressedeigensystemdata-class) and
[python-api-functions.md](../../python-api-functions.md#cls-qlat-compressedeigensystemdata).

The format stores the result of a compressed eigensystem calculation for a
lattice Dirac operator: an eigenvalue list, basis vectors and per-eigenvector
coefficients, distributed over a node grid. It is a directory format with
ASCII metadata and raw binary node files. It is not a `Field` file format, and
no `conf_format` value selects it.

## Purpose and API

`CompressedEigenSystemData` is an opaque handle around the C++
`qlat::CompressedEigenSystemData` container. The container stores the raw
compressed block payload (as a `FieldT<Char>` byte field); the basis and
coefficient arrays are not exposed, decoded or interpreted by the Python
class. A handle must be loaded before it can be saved.

| API | Operation | Collective | Returns |
|---|---|---|---|
| Python `CompressedEigenSystemData()` | Construct an uninitialized handle | no | new handle |
| Python `obj.load(path)` | Load an archive into `obj` | yes | `obj` (`self`) |
| Python `obj.save(path)` | Save the loaded archive represented by `obj` | yes | `None` |
| C++ `load_compressed_eigen_system_data(cesd, eigen_values, path)` | Load an archive | yes | `void` |
| C++ `save_compressed_eigen_system_data(cesd, eigen_values, path)` | Save an archive | yes | `void` |

```python
import qlat as q

obj = q.CompressedEigenSystemData()
obj.load(input_dir)      # collective; returns obj
obj.save(output_dir)     # collective; returns None
```

`path` may be a `str`, `bytes`, or `os.PathLike` object. Any other type raises
`TypeError`; an empty path or a path containing a NUL byte raises `ValueError`.
The constructor takes no arguments; a fresh handle is uninitialized and
`save` raises `ValueError` until an archive has been loaded.

`load` and `save` are collective: every MPI rank must call them. The archive
node grid must equal the current node grid. The archive's node grid is
`total_node = total_site / node_site`; the current grid is `get_size_node()`
(Python `q.get_size_node()`). On a mismatch, `load` raises `ValueError` with a
message that points to the separate module-level helper
`q.eigen_system_repartition`; `save` requires both the handle's stored node
grid and the archive node grid to match the current grid (and the handle's
node id to match the current node id). The class itself has no repartition,
compression, decompression, metadata, eigenvalue or raw-payload methods or
properties. The separate module-level functions
`q.check_compressed_eigen_vectors(path)` and
`q.eigen_system_repartition(new_size_node, path, path_new="")` operate on
archive paths and are not methods of `CompressedEigenSystemData`.

The loaded node payload bytes are preserved: `load` reads them and `save`
writes the same bytes back without re-encoding, compressing, decompressing or
changing precision. For a canonical archive written by qlat, load followed by
save is byte-for-byte stable. `save` does rebuild `metadata.txt` (including
fresh node CRCs) and `eigen-values.txt` from the parsed values, so a legacy
archive can be canonicalized by loading and saving it. For example, missing
legacy `gs` lines are written by `save`.

## Archive directory

An archive is a directory with one metadata file, one eigenvalue file and one
node file per node:

```text
<root>/
  metadata.txt
  eigen-values.txt
  <dd>/<nnnnnnnnnn>.compressed
```

Node files use `<root>/%02d/%010d.compressed` where the directory and the
ten-digit node index are derived from the node index `id_node` and the number
of nodes `total_node`:

```text
ndir     = min(total_node, 32)          # DATA_READ_WRITE_NUMBER_OF_DIRECTORIES = 32
dir_size = (total_node - 1) // ndir + 1
dir      = id_node // dir_size
node file = <root>/%02d/%010d.compressed  % (dir, id_node)
```

`id_node` is the linear index of the node coordinate in `total_node`. At most
32 node directories are used even when the archive has more than 32 nodes.
Only the node directories needed by the archive are created. The loader reads
only the files described below and ignores unrelated files in the directory.

## `metadata.txt`

`metadata.txt` is ASCII text with one `key = value` item per line. There is no
magic line or version line. The writer emits the keys in the following exact
order, where `total_node = volume(total_site / node_site)`:

```text
s[0] = <node_site[0]>
s[1] = <node_site[1]>
s[2] = <node_site[2]>
s[3] = <node_site[3]>
s[4] = <ls>
b[0] = <block_site[0]>
b[1] = <block_site[1]>
b[2] = <block_site[2]>
b[3] = <block_site[3]>
b[4] = <ls>
nb[0] = <node_block[0]>
nb[1] = <node_block[1]>
nb[2] = <node_block[2]>
nb[3] = <node_block[3]>
nb[4] = 1
neig = <neig>
nkeep = <nkeep>
nkeep_single = <nkeep_single>
blocks = <volume(node_block)>
FP16_COEF_EXP_SHARE_FLOATS = <nsc>
crc32[0] = <8 uppercase hex digits>
...
crc32[total_node - 1] = <8 uppercase hex digits>
gs[0] = <total_site[0]>
gs[1] = <total_site[1]>
gs[2] = <total_site[2]>
gs[3] = <total_site[3]>
gs[4] = <ls>
```

| Key | Meaning |
|---|---|
| `s[0..3]` | `node_site`: lattice sites per node in each of the four directions |
| `s[4]` | `ls`: extent of the fifth (flavor) dimension |
| `b[0..3]` | `block_site`: lattice sites per eigenvector block in each direction |
| `b[4]` | must equal `ls` |
| `nb[0..3]` | `node_block = node_site / block_site`: blocks per node in each direction |
| `nb[4]` | must be `1` |
| `neig` | number of eigenvalues and coefficient records per block |
| `nkeep` | number of basis vectors per block |
| `nkeep_single` | number of basis vectors and coefficients stored as single precision; `nkeep_fp16 = nkeep - nkeep_single` are FP16 |
| `blocks` | number of blocks per node, `volume(node_block)` (equivalently `volume(node_site / block_site)`) |
| `FP16_COEF_EXP_SHARE_FLOATS` | number of FP16 float samples sharing one exponent in coefficient records; must be positive |
| `crc32[i]` | CRC-32 of node file `i`, eight hex digits (writer uses uppercase) |
| `gs[0..3]` | `total_site`: global lattice size in each direction |
| `gs[4]` | must equal `ls` when present |

The metadata reader runs on rank 0 and broadcasts the parsed values. It
requires all of `s`, `b`, `nb`, `neig`, `nkeep`, `nkeep_single`, `blocks` and
`FP16_COEF_EXP_SHARE_FLOATS`, and enforces:

- `node_site[i] > 0`, `block_site[i] > 0`, `nb[i] > 0`, and
  `node_site[i] = nb[i] * block_site[i]` for `i = 0..3`;
- `ls > 0`, `b[4] = ls`, and `nb[4] = 1`;
- `neig >= 0`, `nkeep >= 0`, `nkeep_single >= 0`, and
  `nkeep_single <= nkeep`;
- `blocks = volume(node_site / block_site)`;
- `FP16_COEF_EXP_SHARE_FLOATS > 0`;
- after deriving the total grid, `total_site` is divisible by `node_site` (and
  therefore `total_node = total_site / node_site` is integral), and
  `volume(total_site) = ncrcs * volume(node_site)`, where `ncrcs` is the number
  of `crc32` entries read.

Parsing errors and failed checks in the rank-0 metadata reader are rethrown as
`ValueError` with the prefix
`malformed compressed-eigen metadata:`. Subsequent consistency assertions on
the derived grid also raise `ValueError`.

The CRC entries are read consecutively (`crc32[0]`, `crc32[1]`, ...) until the
first missing index. Missing entries are filled with zero up to
`volume(total_site / node_site)`. The writer always emits one entry for every
node, in ascending node-index order. Each value is parsed as hexadecimal, so
upper- and lower-case hex digits are accepted on input; the canonical writer
output is uppercase.

### Legacy `gs` handling

`gs[0..3]` are not required by the reader. If `total_site` is absent, the
reader sets `global_volume = ncrcs * volume(node_site)` and guesses
`total_site` by checking the following candidate volumes, in this order:

1. `(64, 64, 64, 128)`
2. `(48, 48, 48, 96)`
3. `(48, 48, 48, 64)`
4. `(24, 24, 24, 64)`
5. `(32, 32, 32, 64)`
6. `(16, 16, 16, 32)`

If none matches, it falls back to `total_site = node_site` with
`total_site[3]` multiplied by `ncrcs`, then requires
`volume(total_site) = global_volume`. `gs[4]`, if present, must equal `ls`.
Archives written by the current writer always include all five `gs` lines.

## `eigen-values.txt`

`eigen-values.txt` is ASCII text. The first line is the count of eigenvalues,
written as `%ld`; each following line contains one `RealD` value written with
`%.20lE` (20 digits after the decimal point, uppercase `E`):

```text
1
1.00000000000000000000E+00
```

The writer writes to `eigen-values.txt.partial` and renames it to
`eigen-values.txt`. Rank 0 reads the whole file and broadcasts either the
parsed count and value vector or the error text. The display log prints
`sqrt(value)` for each loaded value, while the archive stores and returns the
values as written.

The loader validates `eigen-values.txt` strictly:

- the file must not be empty;
- every line must end in a newline terminator, including the last line;
- the first line must contain exactly one token, a non-negative integer
  count; a zero count has no value lines;
- each following line must contain exactly one token that parses completely
  as a `RealD` value;
- the number of value lines present must equal the declared count;
- `load` additionally requires that declared count to equal the metadata
  `neig`.

A malformed, non-numeric or negative count line, a malformed or partial value
token, a missing final newline, an extra token, an extra or missing value
line, or a mismatch between the declared count and the number of value lines
raises `ValueError`. Rank-0 parse errors are broadcast, so every rank raises
`ValueError` rather than waiting at a collective. These file-level parse
errors carry the prefix `malformed compressed-eigen eigen-values:`. The
separate count-versus-`neig` check also raises `ValueError` on every rank and
its message mentions `eigen-values`.

## Geometry, blocks, and sizes

Let:

- `node_site = s[0..3]`, `block_site = b[0..3]`, `ls = s[4]`;
- `node_block = nb[0..3] = node_site / block_site`;
- `total_node = total_site / node_site` (the archive node grid);
- `total_block = total_site / block_site`;
- `blocks = volume(node_block)`, the number of blocks stored in each node;
- `neig`, `nkeep`, `nkeep_single` as in the metadata;
- `nkeep_fp16 = nkeep - nkeep_single`.

The per-block record has one block-level geometry with `node_block` cells.
`block_vol_eo = volume(block_site) / 2` is the number of even-odd sites per
block. The following sizes are all in bytes; `fp_16_size(f, nsc)` is the byte
size of `f` FP16-encoded 32-bit float samples with `nsc` samples per exponent
group:

```text
fp_16_size(f, nsc) = (f + f // nsc) * 2

block_vol_eo        = volume(block_site) / 2
basis_c_size        = block_vol_eo * ls * 12
basis_size_single   = basis_c_size * 8
basis_size_fp16     = fp_16_size(2 * basis_c_size, 24)
coef_size_single    = nkeep_single * 8
coef_size_fp16      = fp_16_size(2 * nkeep_fp16, FP16_COEF_EXP_SHARE_FLOATS)
coef_size           = coef_size_single + coef_size_fp16
bases_size_single   = nkeep_single * basis_size_single
bases_size_fp16     = nkeep_fp16 * basis_size_fp16
bases_offset_single = 0
bases_offset_fp16   = bases_size_single
coefs_offset        = bases_size_single + bases_size_fp16
end_offset          = coefs_offset + neig * coef_size
```

Here `12` is `HalfVector::c_size`, the number of `ComplexF` components in one
half-vector record; `bases_offset_single`, `bases_offset_fp16`,
`coefs_offset` and `end_offset` are offsets or extents within one block's raw
record, not within the node file. The C++ container is a `FieldT<Char>` on the
block geometry with node grid `total_node`, local sites `node_block` (one site
per block) and multiplicity `end_offset`. The coefficient decoder requires
`2 * nkeep_fp16` to be divisible by `FP16_COEF_EXP_SHARE_FLOATS`; the basis
group size 24 is fixed. `nkeep_single` may be zero or equal to `nkeep`, in
which case the corresponding FP16 or single-precision region is empty.

For the minimal fixture used by the tests (`node_site = block_site =
(2, 2, 2, 2)`, `ls = 1`, `neig = nkeep = nkeep_single = 1`, `blocks = 1`,
`FP16_COEF_EXP_SHARE_FLOATS = 24`): `block_vol_eo = 8`,
`basis_c_size = 96`, `basis_size_single = 768`, `coef_size = 8` and
`end_offset = 776` bytes, so the one node file is 776 bytes long.

The payload geometry stored in the handle has node grid `total_node` and local
site extent `node_site`; its block geometry is `node_block` blocks per node.
The internal C++ helper `get_geo_from_cesi` can also construct a geometry for
another node grid (used by the repartition helpers), but the public
`CompressedEigenSystemData` API above only loads and saves for the current
node grid.

## Node file layout

Each node file has no header. It contains the block payload of exactly that
node, laid out section-major over its `blocks` blocks. A block at global block
coordinate `g_block = x_global / block_site` is stored in node
`g_block / node_block` at local block coordinate `g_block % node_block`. Let
`B = blocks` and let `b` be the zero-based linear index of the local block
coordinate in `node_block` (with `x` fastest). The file is the concatenation
of these regions:

| Region | Block | Start offset | Length |
|---|---|---|---|
| single-precision bases | all | `0` | `B * bases_size_single` |
| single-precision bases | `b` | `b * bases_size_single` | `bases_size_single` |
| FP16 bases | all | `B * bases_size_single` | `B * bases_size_fp16` |
| FP16 bases | `b` | `B * bases_size_single + b * bases_size_fp16` | `bases_size_fp16` |
| coefficients, eigenvector `i` | all | `B * (bases_size_single + bases_size_fp16) + i * B * coef_size` | `B * coef_size` |
| coefficients, eigenvector `i` | `b` | previous offset `+ b * coef_size` | `coef_size` |

`i` runs from `0` to `neig - 1`. The total file size is
`B * (bases_size_single + bases_size_fp16 + neig * coef_size) = B * end_offset`.
There is no padding or alignment between regions. A node file with any other
size is rejected during loading with `ValueError` on every rank.

Inside one block's raw record, the order is the single-precision bases, the
FP16 bases, and then the `neig` coefficient records. The node file transposes
that record layout: bases are grouped by precision across all `B` blocks, and
each eigenvector's coefficients are grouped across all `B` blocks. The
coefficient record for eigenvector `i` consists of `nkeep_single` `ComplexF`
values followed by `nkeep_fp16` FP16-encoded values (for that eigenvector).

A basis vector contains `basis_c_size = block_vol_eo * ls * 12` `ComplexF`
values. Its half-vector records are stored in `(ls_index, block_vol_eo_site,
12)` order; the eigenvector decoder reorders them to `(block_vol_eo_site,
ls_index, 12)`. Both single-precision and FP16 basis regions use this ordering.

Node files are written through a `.partial` file and an atomic rename per node
file. The corresponding rank writes its own node file; no rank writes another
node's file.

## Encoding and checksums

### Byte order and value encoding

All binary words in node files are little-endian. Metadata and eigenvalue
files are ASCII. There is no per-section dtype tag and no magic number; the
metadata defines every size and count.

- Single-precision bases and coefficients are IEEE-754 binary32 `ComplexF`
  values, four bytes for the real part followed by four bytes for the
  imaginary part. These are the values used by the single-precision regions.
- FP16 regions are strings of little-endian unsigned 16-bit words. Each group
  of `nsc` float samples is represented by one unsigned 16-bit exponent word
  followed by `nsc` unsigned 16-bit sample words. Thus a group occupies
  `2 * (nsc + 1)` bytes and an FP16 region of `f` float samples occupies
  `fp_16_size(f, nsc)` bytes.

The basis FP16 regions always use `nsc = 24` (24 float samples = 12 `ComplexF`
values = one half-vector). Coefficient FP16 regions use
`nsc = FP16_COEF_EXP_SHARE_FLOATS` from the metadata. The float samples of an
FP16 region are the real and imaginary parts of its `ComplexF` values in order
(two float samples per value).

For a group with exponent word `e` and sample words `s_j` (`j = 0..nsc-1`),
the decoder uses:

```text
max = sqrt(2)^(e - 32767)
min = -max
value_j = min + (s_j + 0.5) * (max - min) / 65536
        = -max + (s_j + 0.5) * (2 * max) / 65536
```

The exponent bias is the integer `USHRT_MAX / 2 = 32767`, and `sqrt(2)` is the
base of the exponent mapping. The corresponding inverse map in
`compressed-eigen-io.h` is
`fp_map(in, min, max, N) = int((N + 1) * (in - min) / (max - min))`, clamped
to `N` when it evaluates to `N + 1`; the normal sample range uses `N =
USHRT_MAX`. The current qlat save path does not run an encoder: it writes the
loaded compressed payload bytes back unchanged.

### CRC-32 per node

The only checksums stored in the archive are the `crc32[i]` entries in
`metadata.txt`: one standard zlib CRC-32 (IEEE 802.3, initial value 0, as
computed by `zlib.crc32`) for each complete node file, over the on-disk bytes.
A CRC is not stored per block, and `metadata.txt` and `eigen-values.txt` are
not checksummed.

During save, each rank computes the CRC of its node file from its blocks:
the single-precision bases, FP16 bases and each coefficient section of a block
are processed as chunks, each chunk is positioned in the file with
`crc32_combine(crc(chunk), 0, tail_length)`, and the contributions are
XOR-combined. The per-node result is collected across ranks and written as
`crc32[id_node]`.

Loading is collective. Before reading node payloads, the ranks check that
every expected node file exists: each rank checks its share of node indices,
the missing-file count is reduced across ranks, and a nonzero count raises
`ValueError` on every rank with a message reporting the number of missing node
block files. Each rank then reads its local node blocks and accumulates the
per-node CRC contributions from the block payloads. Any read or size failure
on any rank is caught and reduced, so every rank raises `ValueError`; this
covers unreadable, short and over-long node files. The per-node CRC vectors
are then reduced across ranks, and every rank compares all entries with
`metadata.txt`; a mismatch at any index raises `ValueError` on every rank
with the index and the stored and read CRC values. Node-file failures are
`ValueError`, not `FileNotFoundError`; only missing `metadata.txt` or
`eigen-values.txt` are `FileNotFoundError`.

The separate module-level helper `q.check_compressed_eigen_vectors(path)`
checks all node CRCs from the metadata and returns `True` if a mismatch is
found; on mismatch it renames `metadata.txt` to `metadata.txt.wrong_crc`.
`q.eigen_system_repartition` is the separate helper for rewriting an archive
on another node grid.

## Validation, errors, and compatibility

For the Python class, the externally visible failure cases are:

| Operation and condition | Result |
|---|---|
| `path` is not `str`, `bytes`, or `os.PathLike` | `TypeError` |
| `path` is empty or contains a NUL byte | `ValueError` |
| `load`: `metadata.txt` is missing | `FileNotFoundError` |
| `load`: `eigen-values.txt` is missing | `FileNotFoundError` |
| `load`: malformed or inconsistent metadata | `ValueError` (parse errors carry the `malformed compressed-eigen metadata` prefix) |
| `load`: archive `total_node` differs from current node grid | `ValueError` mentioning `eigen_system_repartition` |
| `load`: `eigen-values.txt` is malformed, truncated, has extra tokens or lines, or is missing a final newline | `ValueError` (file-level parse errors carry the `malformed compressed-eigen eigen-values` prefix) |
| `load`: declared eigenvalue count differs from metadata `neig` | `ValueError` (message mentions `eigen-values`) |
| `load`: an expected node file is missing | `ValueError` with a message reporting missing node block file(s) |
| `load`: node-file read or size failure (unreadable, short or over-long) | `ValueError` (`failed to load one or more node blocks`) |
| `load`: node-file CRC mismatch | `ValueError` (`node block CRC mismatch at index ...`) |
| `save`: handle is not initialized | `ValueError` (`not initialized`); target directory is not created |
| `save`: handle/archive node grid differs from current node grid | `ValueError` |
| `save`: handle node id differs from current node id | `ValueError` |
| `save`: eigenvalue count differs from `neig` (C++/handle-level) | `ValueError` |

All `load` validation of the archive contents is collective: missing
`metadata.txt` or `eigen-values.txt` raises `FileNotFoundError` on every rank,
while malformed metadata, a node-grid mismatch, invalid `eigen-values.txt` or
a count mismatch, missing node files, node read/size failures, and CRC
mismatches raise `ValueError` on every rank. `load` checks in this order:
metadata file existence, eigenvalue file existence, metadata parsing and
validation, node-grid equality, strict eigenvalue parsing, eigenvalue-count
equality, node-file existence preflight, node-file reads, CRC vector reduction
and comparison, then commit of the new handle state and eigenvalues. A failed
load leaves the handle and any C++ `eigen_values` output unchanged (a
previously loaded handle remains usable). `save` checks path validity,
initialization, grid agreement, node id agreement and the eigenvalue count
before creating the destination directory and writing files. The current
Python API has no public way to set or inspect the internal eigenvalue vector,
so the count mismatch is reachable only through the C++ interface or an
inconsistent internal handle.

`save` is collective and is atomic only per file: each node file is written to
a `.partial` name and renamed, and rank 0 writes `metadata.txt` and
`eigen-values.txt` through `.partial` files and renames. The directory is not
swapped atomically, stale files in an existing destination are not removed,
and an interrupted save can leave a mixture of old, new and `.partial` files.
Use a fresh destination when a clean complete archive is required.

Compatibility notes:

- `metadata.txt` has no version field. Unknown extra lines are ignored by the
  key-based reader.
- Legacy archives without `gs[0..3]` are accepted when the guessed
  `total_site` (see above) matches the node count and node size. Saving such
  an archive writes the canonical metadata with `gs` lines.
- `gs[4]` is optional and, when present, must equal `ls`.
- The node layout is encoded entirely by `s[]`, `b[]`, `nb[]` and the CRC
  count; the node file count is `volume(total_site / node_site)`. The public
  class cannot load an archive on a different node grid and cannot save a
  handle under a different node grid.
- The class does not decode the basis/coefficient payload for the caller, does
  not expose metadata, eigenvalue, basis or coefficient accessors, and cannot
  convert between single precision and FP16; it copies the compressed block
  bytes. The FP16 decoding formulas above describe the format and the
  eigenvector-loading implementation, not a conversion performed by
  `CompressedEigenSystemData.save`.
- `blocks` and the per-node block count must match the product of `nb[0..3]`;
  an archive whose node files have a different block count or size is
  rejected. A `metadata.txt` mismatch discovered by `load` raises
  `ValueError`; `load` does not repair or rewrite the input archive.

## Related pages and source references

- [qlat formats](../formats.md) — format summary and links to the field and
  gauge format pages.
- [qlat.fields_io API](../qlat_fields_io.md#compressedeigensystemdata-class) —
  `CompressedEigenSystemData` API and module helpers.
- [Python API inventory](../../python-api-functions.md#cls-qlat-compressedeigensystemdata)
  — class block, constructor, methods and class index.
- `qlat/qlat/include/qlat/compressed-eigen-io.h` — format constants,
  `fp_map`/`fp_unmap`/`unmap_fp16_exp`/`fp_16_size`, and the
  `CompressedEigenSystemData` class.
- `qlat/qlat/lib/commpressed-eigen-io.cpp` — metadata/eigenvalue
  reading/writing, block and node file layout, FP16 decoding and CRC logic.
- `qlat/qlat/include/qlat/field-archive.h` — node-directory naming
  (`DATA_READ_WRITE_NUMBER_OF_DIRECTORIES = 32` and
  `compute_dist_file_dir_id`).
- `qlat/qlat/fields_io.py`, `qlat/qlat/fields_io_core.pyx`,
  `qlat/qlat/fields_io_core.pxd` — Python handle, path validation and Cython
  bindings.
- `qlat/tests/test_compressed_eigen.py` — public API, archive round-trip and
  error tests at one and two ranks.
