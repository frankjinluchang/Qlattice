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
The pure-NumPy `qlat_ref.compressed_eigen` module provides a serial
`eigen_system_repartition` with the same call signature (also re-exported as
`qlat_ref.eigen_system_repartition`) and a serial
`check_compressed_eigen_vectors` node-CRC checker (also exported at the
`qlat_ref` top level).  Its internal FP16 reference helpers implement the
documented group decoder and inverse map with an explicit exponent for tests;
there is no public automatic on-save FP16 exponent selection or re-encoding,
because qlat has no encoder and the format defines no canonical rule. See
[Repartitioning](#repartitioning).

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
| `crc32[i]` | CRC-32 of node file `i`, exactly eight hex digits (upper- or lower-case accepted on input; writer uses uppercase) |
| `gs[0..3]` | `total_site`: global lattice size in each direction |
| `gs[4]` | optional; when present it must parse as an integer equal to `ls` (a blank or non-numeric value is rejected) |

The metadata reader runs on rank 0 and broadcasts either the parsed values or
the rank-0 error text. It requires every one of `s[0..4]`, `b[0..4]`,
`nb[0..4]`, `neig`, `nkeep`, `nkeep_single`, `blocks` and
`FP16_COEF_EXP_SHARE_FLOATS`, looking each up by the exact line prefix
`key = ` (matching starts at the beginning of the line). Keys may appear in any
order, the first occurrence of a duplicated key wins, and unknown lines are
ignored. The intended value grammar is a plain decimal integer, which is what
the writer emits. A missing required line raises `ValueError` whose message
contains `missing required metadata key '<key>'` (wrapped with the
`malformed compressed-eigen metadata:` prefix); a present blank or non-numeric
required value raises one containing
`invalid integer value for required metadata key '<key>': '<value>'`. The
rank-0 exception is broadcast, so every rank raises the same `ValueError`.

For successfully parsed values, the reader enforces:

- `node_site[i] > 0`, `block_site[i] > 0`, `nb[i] > 0`, and
  `node_site[i] = nb[i] * block_site[i]` for `i = 0..3`;
- `ls > 0`, `b[4] = ls`, and `nb[4] = 1`;
- `neig >= 0`, `nkeep >= 0`, `nkeep_single >= 0`, and
  `nkeep_single <= nkeep`;
- `blocks = volume(node_site / block_site)`;
- `FP16_COEF_EXP_SHARE_FLOATS > 0`;
- after the total grid has been derived, the rank-0 reader requires
  `volume(total_site) = ncrcs * volume(node_site)`, where `ncrcs` is the number
  of CRC entries it read; the later `populate_eigen_system_info` consistency
  code then requires `total_site = total_node * node_site` with
  `total_node = total_site / node_site` (so `total_site` is divisible by
  `node_site`), `total_site = total_block * block_site`, and
  `crcs.size() = volume(total_node)`.

Integer values are extracted with `std::istringstream >>` (the shared `reads`
helper is used for the optional `gs[0..3]` lines), which consumes a numeric
prefix and does not require the whole value to be consumed: for example,
`s[0] = 2junk` and `s[0] = 2.0` both read as `2`. The dense-info struct is
zero-initialized before parsing, but every required key is fetched explicitly,
so no accepted metadata path depends on those initial values. The intended
grammar is still plain decimal integers; qlat does not enforce the complete
token. The optional `gs[4]` line similarly accepts a numeric prefix when
present, but rejects a blank or non-numeric value (below).

Parsing errors and failed checks in the rank-0 metadata reader, including
missing required keys and invalid integer values, are broadcast and rethrown
as `ValueError` with the prefix `malformed compressed-eigen metadata:`; the
outer message includes the rank-0 text (for example
`malformed compressed-eigen metadata: ValueError: missing required metadata
key 's[0]'`). Subsequent consistency assertions on the derived grid also raise
`ValueError`; they are not wrapped with that metadata prefix.

The `crc32` entries are read consecutively from `crc32[0]`; the scan stops at
the first index whose key is absent or whose value is the empty string. A gap
ends the list, so any later `crc32` keys are ignored. An explicitly blank value
(zero characters after the prefix) is therefore treated as the end of the list
rather than as a token; with a nonzero `gs` grid this makes the count too small
and fails the volume check, while with absent or all-zero `gs` it enters the
count-based grid guess below. A whitespace-only value is not empty and is
passed to the parser. Every value that reaches the shared `read_crc32` helper
must be exactly eight hexadecimal digits (upper- or lower-case, with optional
surrounding whitespace; no `0x` prefix and no trailing text). Any other
non-empty value raises `std::invalid_argument`, which the metadata reader wraps
as `ValueError: malformed compressed-eigen metadata: ...`. Legacy unpadded CRC
tokens (for example a seven-digit `%X` value) are therefore rejected. The
writer emits one entry for every node, in ascending node-index order, as
uppercase `%08X`.

For any archive accepted by `load`, the requirement is exactly one `crc32`
entry per archive node. The rank-0 check
`volume(total_site) = ncrcs * volume(node_site)` fixes `ncrcs` once
`total_site` is known, and the later consistency assertions require
`total_site` to be divisible by `node_site` and
`crcs.size() = volume(total_node)`. The reader's
`crcs.resize(volume(total_site / node_site))` can therefore change the size
only for a `total_site` that fails the later divisibility assertion; it never
fills missing entries of an accepted archive. When `gs[0..3]` are absent or
all zero, `total_site` is instead derived from `ncrcs` below, so the entries
are again one per node of the derived grid. qlat-ref reaches its own zero-fill
only after enforcing the same volume equality and rejecting
`ncrcs > total_node`; that fill is likewise a no-op.

### Legacy `gs` handling

`gs[0..3]` are not required by the reader. It starts `total_site` at zero and
reads each `gs[i]` that is present with the numeric-prefix `reads` extraction;
a present value with no numeric prefix leaves that component at zero. If the
resulting `total_site` is still all zero (because `gs[0..3]` are absent, or
because the present lines set every component to zero), the reader sets
`global_volume = ncrcs * volume(node_site)` and guesses `total_site` by matching
`global_volume` against the following candidate volumes, in this order:

1. `(64, 64, 64, 128)`
2. `(48, 48, 48, 96)`
3. `(48, 48, 48, 64)`
4. `(24, 24, 24, 64)`
5. `(32, 32, 32, 64)`
6. `(16, 16, 16, 32)`

The match is by volume only, not component-wise divisibility. If none matches,
the reader falls back to `total_site = node_site` with `total_site[3]`
multiplied by `ncrcs`, then requires `volume(total_site) = global_volume`. After
the broadcast, the consistency assertions require `total_site` to be divisible
by `node_site` and `crcs.size() = volume(total_site / node_site)`.

qlat does not require `gs[0..3]` to be either all present or all absent: a
partial set is used as parsed, with the missing components left at zero.
Because an all-zero coordinate takes the guess path, an explicitly all-zero
`gs` behaves like a missing `gs`. qlat does not itself require `total_site`
components to be positive, and a partial or non-positive set normally fails
the volume, divisibility, or node-grid checks rather than being rejected by an
all-or-none rule.

`gs[4]` is optional. When present it must parse as an integer equal to `ls`; a
present blank or non-numeric value is rejected with
`invalid integer value for metadata key 'gs[4]': '<value>'`. The current writer
always writes all five `gs` lines. qlat-ref is stricter in validation: it
accepts only complete integer tokens, requires `gs[0..3]` to be all present or
all absent, rejects all-zero or partial `gs`, requires positive `total_site`
components divisible by `node_site`, and requires a positive total-node count.
Both readers require the fixed metadata keys explicitly and use the same
candidate list and fallback. These reference strictness differences are
collected in the
[qlat_ref overview](../../qlat-ref/qlat_ref_overview.md) under "Known
Deviations from qlat".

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
`block_vol_eo = volume(block_site) / 2` uses integer division and is the number
of even-odd sites per block; the loader does not require `volume(block_site)`
to be even, nor `block_vol_eo` to be positive. The following sizes are all in
bytes; `fp_16_size(f, nsc)` is the byte size of `f` FP16-encoded 32-bit float
samples with `nsc` samples per exponent group:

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
per block) and multiplicity `end_offset`. `nkeep_single` may be zero or equal
to `nkeep`, in which case the corresponding FP16 or single-precision region is
empty. `fp_16_size` uses integer division, so it defines a byte size for any
sample/group-size pair. The metadata loader checks only
`FP16_COEF_EXP_SHARE_FLOATS > 0`; it does not validate that `2 * nkeep_fp16` is
divisible by `FP16_COEF_EXP_SHARE_FLOATS` or any other FP16 group-size
relationship. The coefficient decoder's `read_floats_fp16` asserts
`n % nsc == 0` with `n = 2 * nkeep_fp16` and
`nsc = FP16_COEF_EXP_SHARE_FLOATS`, but that assertion runs when eigenvectors
are decoded, not during `load` of the opaque archive. Both qlat and qlat-ref
accept an archive whose node-file size matches the computed `fp_16_size`
formula even when decoding those eigenvectors would later fail the divisibility
assertion. The basis group size 24 is fixed.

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
on another node grid; see [Repartitioning](#repartitioning) for the API,
target-grid rules, return values and the qlat/qlat_ref differences.

## Repartitioning

`q.eigen_system_repartition(new_size_node, path, path_new="")` (C++
`eigen_system_repartition`) and the pure-NumPy
`qlat_ref.eigen_system_repartition(...)` rewrite an archive on another node
grid. Both are module-level helpers, not methods of
`CompressedEigenSystemData`. `qlat_ref` exports the function from both
`qlat_ref` and `qlat_ref.compressed_eigen`, and its implementation is serial,
strict and transactional.

`new_size_node` is the target node grid: the number of nodes in each of the
four directions (the new `total_site / node_site`). `qlat_ref` accepts a
`Coordinate` or a four-element list or tuple of positive integers; other
shapes, `bool`, non-integer and non-positive components raise `ValueError`.
`qlat_ref` does not treat an empty grid as a keep-current sentinel. `path` is
the source archive directory and `path_new` the destination; both follow the
same `str`/`bytes`/`os.PathLike` rules as `CompressedEigenSystemData` (a wrong
type raises `TypeError`, and an empty source path or embedded NUL raises
`ValueError`). An empty `path_new` (the default) or a `path_new` equal to
`path` after trailing-slash removal rewrites `path` in place; any other
`path_new` writes a separate archive.

For each axis `i`, the target grid must divide the archive `total_site` and
leave a node extent divisible by `block_site`:

```text
total_site[i] % new_size_node[i] == 0
(total_site[i] // new_size_node[i]) % block_site[i] == 0
```

The new layout is:

```text
new_node_site[i]  = total_site[i] // new_size_node[i]
new_node_block[i] = new_node_site[i] // block_site[i]
new_total_node    = volume(new_size_node)
new_blocks        = volume(new_node_block)
```

`block_site`, `ls`, `neig`, `nkeep`, `nkeep_single`,
`FP16_COEF_EXP_SHARE_FLOATS` and `total_site` are unchanged; `node_site`,
`node_block`, `blocks`, the node file count and the `crc32` list are updated.
The target grid may have fewer or more nodes than the source. For example, for
the `multi` fixture with `total_site = (4, 2, 2, 4)`,
`block_site = (2, 2, 2, 2)` and source node grid `(1, 1, 1, 2)`, target
`(1, 1, 1, 1)` gives `node_site = (4, 2, 2, 4)` and `blocks = 4`, while target
`(2, 1, 1, 2)` gives `node_site = (2, 2, 2, 2)`, `blocks = 1` and four nodes.

Repartitioning is a raw block rearrangement: no basis or coefficient value is
decoded, converted or re-encoded. For each global block coordinate, the source
node file supplies the single-precision basis chunk, the FP16 basis chunk and
one coefficient chunk per eigenvector. For each target node, the chunks of its
assigned global blocks are reassembled in x-fastest local-block order in the
documented [Node file layout](#node-file-layout): all single-precision bases
for the node, all FP16 bases, then each eigenvector's coefficients in
local-block order. Each new node file gets a fresh CRC-32. `metadata.txt` is
written canonically with the updated `s[0..3]`, `nb[0..3]` and `blocks`, the
new node count and uppercase `crc32[0..new_total_node-1]` entries, and all
`gs[0..4]` lines. `eigen-values.txt` is copied byte-for-byte from the validated
source without reformatting. A change of grid or a separate output therefore
writes canonical metadata (including resolving missing legacy `gs` lines); a
same-grid in-place call is a true no-op that leaves the archive untouched. The
output tree contains only `metadata.txt`, `eigen-values.txt` and the new node
files; unrelated source files are not copied, and a grid-changing in-place
rewrite replaces the whole source directory.

For valid calls, both APIs return a Python `bool` with the same meaning:

| Condition | Result |
|---|---|
| Successful separate or in-place rewrite | `False` |
| Same-grid in-place call (valid source; no files changed) | `True` |
| Source path (after trailing-slash removal) ends in `.tmp` | `True`, without reading or writing the archive |
| Separate `path_new` already exists | `False`, without writing; the existing path is untouched |

A separate `path_new` with the same grid as the source writes a new canonical
copy and returns `False`.

`qlat_ref` validates the source archive completely (metadata, eigen-values,
node files, sizes and CRCs) and validates the target geometry before writing.
A missing `metadata.txt` or `eigen-values.txt` raises `FileNotFoundError`;
malformed metadata or eigen-values, a node read/size/CRC failure, or an
invalid target grid raises `ValueError`. These errors create no destination
and leave the source unchanged. Output for a separate destination is staged in
a unique sibling temporary directory and renamed into place only when
complete; an in-place rewrite uses a unique sibling staging directory and a
backup, and restores the source if the swap fails. No fixed-name temporary
directory is left behind.

Except for the `.tmp` shortcut, `qlat_ref` loads and validates the source
before its same-grid no-op and existing-destination checks, so an invalid source
archive raises rather than returning `True` or `False`; qlat performs both
checks without validating every node file/CRC or the eigen-values.

The error paths differ from qlat's helper. qlat is collective and uses
fixed-name `-repartition-new.tmp` and `-repartition-old.tmp` directories. It
creates a destination directory before finishing validation and can leave
partial output on errors; a missing `metadata.txt` only warns and returns
`True`, and malformed `eigen-values.txt` is copied without validation. Its
source CRC assertion runs after the new node files have been written, so a CRC
failure can leave those files in the destination. qlat also fails collectively
when the target node count is smaller than the MPI rank count, and invalid
target grids can hit a C++ `Qassert` (raised as `ValueError` through Python)
or `SIGFPE` (for example a zero component). `qlat_ref` has no MPI or
rank/node-count constraint and raises `ValueError` for those target grids
before writing. (The same target-grid constraints apply to valid qlat calls.)
`qlat_ref` implements the serial `check_compressed_eigen_vectors` node-CRC
checker and internal FP16 reference helpers with an explicit exponent; the
qlat_ref format tests exercise the helper decoder/inverse map and an all-FP16
archive/repartition case; it does
not provide public automatic on-save FP16 exponent selection or re-encoding,
because qlat has no encoder and the format defines no canonical rule.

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

- `metadata.txt` has no version field. The key lookup requires the exact
  `key = ` prefix at the start of a line; unknown extra lines are ignored and,
  for a duplicated key, the first occurrence is used.
- Legacy archives without `gs[0..3]`, or with an all-zero `gs[0..3]`, are
  accepted when the guessed `total_site` (see [Legacy `gs` handling]
  (#legacy-gs-handling)) matches the node count and node size. Saving such an
  archive writes canonical metadata with all `gs` lines.
- `gs[4]` is optional; when present it must parse as an integer equal to `ls`,
  and a present blank or non-numeric value is rejected. The writer always
  emits it.
- The node layout is encoded entirely by `s[]`, `b[]`, `nb[]` and the CRC
  count; the node file count is `volume(total_site / node_site)`. The public
  class cannot load an archive on a different node grid and cannot save a
  handle under a different node grid.
- The class does not decode the basis/coefficient payload for the caller, does
  not expose metadata, eigenvalue, basis or coefficient accessors, and cannot
  convert between single precision and FP16; it copies the compressed block
  bytes. The FP16 decoding formulas above describe the format and the
  eigenvector-loading implementation, not a conversion performed by
  `CompressedEigenSystemData.save`.  The pure-NumPy module's internal FP16
  helpers (`_read_floats_fp16`/`_encode_fp16_group`) implement the documented
  group decoder and inverse map with an explicit exponent for reference tests;
  no public automatic on-save FP16 exponent selection or encoding is provided.
- `blocks` and the per-node block count must match the product of `nb[0..3]`;
  an archive whose node files have a different block count or size is
  rejected. A `metadata.txt` mismatch discovered by `load` raises
  `ValueError`; `load` does not repair or rewrite the input archive.

The pure-NumPy `qlat_ref.compressed_eigen` loader reads the same canonical
layout and uses the same six candidate grids and fallback. It requires the same
fixed metadata keys explicitly, but its metadata parser is deliberately
stricter than qlat's: it accepts only complete integer tokens, requires
`gs[0..3]` to be all present or all absent, and requires a positive `total_site`
divisible by `node_site` and a positive total-node count (so it rejects
all-zero `gs`). For present CRC tokens it applies the same eight-hex-digit
rule. It shares qlat's lack of FP16 divisibility/group-size validation while
loading. These are known deviations of the reference implementation; see the
[qlat_ref overview](../../qlat-ref/qlat_ref_overview.md) "Known Deviations from
qlat" and the `qlat_ref.compressed_eigen` docstring.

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
  reading/writing, block and node file layout, FP16 decoding, CRC logic and the
  repartition helpers (`eigen_system_repartition`,
  `resize_compressed_eigen_vectors`).
- `qlat-utils/qlat_utils/include/qlat-utils/show.h` — shared `reads` and
  strict `read_crc32` parsing helpers used by the metadata reader.
- `qlat/qlat/include/qlat/field-archive.h` — node-directory naming
  (`DATA_READ_WRITE_NUMBER_OF_DIRECTORIES = 32` and
  `compute_dist_file_dir_id`).
- `qlat/qlat/fields_io.py`, `qlat/qlat/fields_io_core.pyx`,
  `qlat/qlat/fields_io_core.pxd` — Python handle, path validation and Cython
  bindings.
- `qlat-ref/qlat_ref/compressed_eigen.py` — pure-Python reference loader,
  writer and serial `eigen_system_repartition`; its module docstring lists
  known deviations from qlat.
- `qlat/tests/test_compressed_eigen.py` — public API, archive round-trip and
  error tests at one and two ranks.
- `qlat-ref/tests/test_compressed_eigen_format.py` — reference format tests,
  including the frozen repartition expectations.
