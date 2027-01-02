# qlat formats

This page summarizes the on-disk formats written and read by `qlat`. Field and
selection files are specified here; dedicated pages below cover the
gauge-field, gauge-transform and compressed-eigenvector formats. The
`qlat_utils` formats — QAR archives and the `LatData` `.lat` family — have
their own [qlat_utils formats](../qlat-utils/formats.md) summary and are only
cross-referenced here.

Each format with a Python API has a dedicated specification page:

```{toctree}
:maxdepth: 1

formats/field-local
formats/field-distributed
formats/field-archive
formats/selected-field
formats/field-selection
formats/selected-points
formats/points-selection
formats/gauge-nersc
formats/gauge-cps-transform
formats/compressed-eigen
```

The module APIs are documented separately in
[`qlat.fields_io`](qlat_fields_io.md),
[field types and handles](qlat_field_types.md),
[`qlat.field_selection`](qlat_field_selection.md),
[`qlat.selected_points_types`](qlat_selected_points_types.md), and
[`qlat.qcd`](qlat_qcd.md).

## Quick reference

### Field and selection formats

| Format / object | Write | Read | Mode | `endian="auto"` | Node grid / collective behavior |
|---|---|---|---|---|---|
| [Local `Field` file](formats/field-local.md) | `Field.save(path, ...)` | `Field.load(path, ...)` | r/w | big-endian | No grid stored; serial shards; collective over the current ranks |
| [Distributed `Field` directory](formats/field-distributed.md) | `Field.save(path, new_size_node=grid, ...)` | `Field.load(path, [new_size_node=grid], ...)` | r/w | big-endian | Stores the I/O grid in `geo-info.txt`; collective |
| [Shuffled field archive](formats/field-archive.md) | `ShuffledFieldsWriter.write(fn, obj)` or `obj.save(writer, field_name=fn)` | `ShuffledFieldsReader.read(fn, obj)` or `obj.load(reader, field_name=fn)` | r/w | little-endian | Grid fixed by the writer's `new_size_node` and `geon-info.txt`; collective |
| [Local `SelectedField` file](formats/selected-field.md) | `SelectedField.save(path, ...)` | `SelectedField.load(path, ...)` | r/w | big-endian | No grid stored; serial shards only; both sides need a matching initialized `FieldSelection` |
| [`FieldSelection` metadata file](formats/field-selection.md) | `FieldSelection.save(path)` | `FieldSelection.load(path)` | r/w | big-endian (fixed) | No grid stored; collective; implemented as a local `Field` file |
| [`SelectedPoints` `.lat`/`.latc` file](formats/selected-points.md) | `SelectedPoints.save(path)`, `to_bytes`, `to_lat_data` | `SelectedPoints.load(path)`, `from_bytes`, `from_lat_data` | r/w | `LatData` `.lat` codec | No grid stored; rank-0 file I/O by default, with synchronization/broadcast |
| [`PointsSelection` `.lati` file](formats/points-selection.md) | `PointsSelection.save(path)`, `to_bytes`, `save_str` | `PointsSelection.load(path, geo=None)`, `from_bytes`, `load_str` | r/w | `LatData` `.lat` codec | No grid stored; Global selections only; rank-0 file I/O by default, with synchronization/broadcast |

### Gauge and eigensystem formats

| Format / object | Write | Read | Mode | Byte order | Node grid / collective behavior |
|---|---|---|---|---|---|
| [NERSC gauge-field format](formats/gauge-nersc.md) | `GaugeField.save`/`save_nersc`; C++ `save_gauge_field` | `GaugeField.load`/`load_nersc`; C++ `load_gauge_field` | r/w | writer emits `IEEE64BIG`; reader accepts `IEEE64BIG` or `IEEE64LITTLE` | Geometry recorded in header; collective |
| [CPS gauge-transform format](formats/gauge-cps-transform.md) | `GaugeTransform.save_cps`; C++ `save_gauge_transform_cps` | `GaugeTransform.load_cps`; C++ `load_gauge_transform_cps` | r/w | writer emits `IEEE64BIG`; reader accepts `IEEE64BIG` or `IEEE64LITTLE` | Geometry recorded in header; collective |
| Generic `GaugeTransform.save`/`load` | delegates to `Field.save`/`load` | delegates to `Field.save`/`load` | r/w | per Field target | No separate format; see the Field pages |

`GaugeField.save`/`load` and their `save_nersc`/`load_nersc` aliases return
the payload byte count, excluding the NERSC header. The C++
`load_configuration(GaugeField&, const ConfigurationInfo&)` sequence in
`qlat/qlat/include/qlat/qlat-analysis.h` maps `conf_format="cps"` to the NERSC
header loader (`load_gauge_field`, which accepts both
`4D_SU3_GAUGE` and `4D_SU3_GAUGE_3x3`). Its `"artificial"` and `"free"` cases
generate or initialize fields and do not read a file format.

[`CompressedEigenSystemData`](qlat_fields_io.md#compressedeigensystemdata-class)
reads and writes compressed-eigenvector archives: directory archives with
ASCII `metadata.txt` and `eigen-values.txt` files plus raw binary per-node
files carrying the compressed basis vectors and per-eigenvector coefficients
over a node grid. `load(path)` and `save(path)` are collective and operate on
the current node grid; use the separate `eigen_system_repartition` helper to
rewrite an archive for a different node grid. The format is specified in
[Compressed eigenvector archive format](formats/compressed-eigen.md).

## Choosing a format

- **Single local field file vs distributed field directory.** For `Field`,
  `save(path)` with `new_size_node=None` writes the local file format.
  Passing a four-component `new_size_node` writes the directory format and
  records that I/O node grid. `Field.load(path)` recognizes a directory by
  `geo-info.txt`; a supplied `new_size_node` must match the stored grid.
- **`SelectedField` has no distributed directory format.** A local
  `SelectedField` file is always a single file. Passing `new_size_node` to that
  local writer only selects the one-dimensional serial sharding inside the
  file (the grid must be `[1, 1, 1, N]`). It does not create a directory.
- **Named multiple fields vs a single field.** Use the shuffled archive when
  one directory must hold several named `Field`/`SelectedField` objects, when
  you need `skip_if_exists`, or when a `SelectedField` record must carry its
  own selection. A path target rejects `field_name`; an archive target
  requires it.
- **Selection metadata vs field data.** `FieldSelection.save` stores only the
  per-site selection rank array. A local `SelectedField` file stores only the
  selected data and needs the selection supplied separately. A sparse archive
  record stores a selection bitset followed by the selected data.
- **Sparse point data and point lists.** `SelectedPoints` stores values on a
  chosen set of points; its `.lat` file does not store point coordinates.
  `PointsSelection` stores the list of global point coordinates and lattice
  size in a `.lati` file. Both use the `LatData` container and the `qlat_utils`
  `.lat` codec.
- **Gauge fields and transformations.** `GaugeField` uses the NERSC format for
  its public Python save/load methods. `GaugeTransform` has its own CPS writer
  and otherwise delegates to the Field formats.

## Shared conventions

### Text headers and payloads

The local `Field`, local `SelectedField`, and `FieldSelection` formats start
with an ASCII header framed by a `BEGIN_*` line at byte 0 and `END_HEADER\n`.
Metadata lines are `key = value`; geometry is `total_site[0..3]`; CRCs are
eight uppercase hexadecimal digits. The payload starts immediately after the
`END_HEADER` newline, with no padding or alignment. Distributed and archive
layouts instead store metadata in separate text files or in binary record
headers.

### Geometry, multiplicity, and `sizeof(M)`

- `total_site[0..3]` is the global lattice extent. The byte order of a site is
  the geometry's row-major site order: `x` varies fastest, then `y`, `z`, `t`
  (`index_from_coordinate` in
  `qlat-utils/qlat_utils/include/qlat-utils/coordinate.h:182-189`).
- A site's payload is `multiplicity` copies of one `M` element, so its byte
  size is `multiplicity * sizeof(M)`. `sizeof(M)` is the C++ size of the
  canonical field element type; it is not stored as a Python dtype name.
- Local `Field`, local `SelectedField`, and `FieldSelection` headers record
  both `multiplicity` and `sizeof(M)`. The `Field` loaders can reconcile a
  different header `sizeof(M)` with the target field's element size by scaling
  the multiplicity, provided the total bytes agree. The archive stores neither
  value; its readers derive the multiplicity from the record payload size and
  the target element type (or from the selected block size for sparse records).
- **No field format stores a dtype tag.** The caller supplies the target
  field's `DataType`; the bytes are reinterpreted as that type. Use
  `SelectedField`/`is_sparse_field` for sparse archive entries and `Field` for
  dense entries.

### Sharding, node grids, and collectivity

The local single-file formats serialize a field over a one-dimensional serial
node grid (usually a split of `t`) and concatenate the shards in node order;
the file header does not record that intermediate grid. The distributed field
directory and shuffled archive store one file per I/O node under numbered
subdirectories and record the grid separately. Their writers and readers
shuffle between the current MPI distribution and that stored I/O grid, so the
operations are collective across the participating ranks. `SelectedPoints`
and `PointsSelection` use node-0 file I/O and broadcast the result by default
(`is_sync_node=True`).

### Endianness and precision

- The local `Field` and `SelectedField` formats store big-endian payloads when
  `endian="auto"`. The shuffled archive stores **little-endian** payloads and
  metadata under `endian="auto"`. Explicit `endian="native"`, `"little"`, and
  `"big"` select host, little, or big byte order.
- Endian conversion applies to the element's storage words: one byte for
  `Char`, four bytes for `Int`, `Coordinate`, and the single-precision
  scalar/matrix/vector types, and eight bytes otherwise
  (`storage_word_size_elem_type` in `qlat/qlat/lib/field-meta.cpp:32-53`).
  Text headers and archive record metadata are not swapped by the `endian`
  argument; archive metadata is always little-endian.
- `precision=None` (C++ `FieldPrecision::Native`) stores the native element
  words. `precision="float"` and `precision="double"` convert the floating
  storage words. They are supported for the 19 canonical dtypes whose
  `supports_precision_io` is true; `Long`, `Int`, `Char`, and `Coordinate` are
  rejected. A conversion that changes the word width requires the field's
  geometry to be local (the usual case).
- The `SelectedPoints` and `PointsSelection` files follow the `LatData` `.lat`
  codec's rules, not these field-endian rules. See
  [LatData `.lat` format](../qlat-utils/formats/lat.md).

### Integrity

All field-level CRCs below are zlib CRC-32 values written as eight uppercase
hexadecimal digits, computed on the stored bytes (after any endian/precision
conversion):

- **Local `Field`**: `field_crc32` covers the payload.
- **Local `SelectedField`**: `selected_field_crc32` covers the selected
  payload; a mismatch is an error.
- **Distributed `Field`**: `checksums.txt` stores a CRC per shard plus a
  checksum of the big-endian array of per-shard CRCs. Mismatches produce
  warnings.
- **Shuffled archive**: each record carries a CRC of its entire payload
  (including the sparse bitset). A bad CRC or truncated record is rejected.
- **`FieldSelection`**: the enclosing local `Field` file's `field_crc32`
  checks the rank-array payload.
- **`SelectedPoints` / `PointsSelection`**: CRC-32, payload-length, and
  container validation belong to `LatData`; see
  [LatData `.lat` format](../qlat-utils/formats/lat.md).

### Known limitations

These checks are best-effort within the frozen formats; no dtype/precision tag
or other format extension has been added.

- **No dtype or precision tag.** The caller supplies the target dtype, and the
  files do not record whether a precision conversion was used. Explicit
  precision mismatches that are detectable from the stored size raise
  `ValueError` (`"precision file size mismatch"`), and native loads reject
  stored layouts narrower than the target element size (`"native file size
  mismatch"`). Some layouts are intrinsically ambiguous: target `ComplexF`
  has element size 8, which collides with the 8-byte double-word storage size,
  so native `ComplexF` and precision-double layouts are indistinguishable, and
  a `ComplexF` precision-float load can alias a header size of 8.
- **Native precision narrowing.** Loading a precision-converted file with
  `precision=None` remains ambiguous when a larger stored `sizeof(M)` is also
  a valid legacy packed-multiplicity header. Only under-sized native layouts
  are reliably rejected; legacy larger-header multiplicity rescaling is
  preserved.
- **Archive payload metadata.** Archive records carry no dtype or size
  metadata. Payload sizes not divisible by the read element size, or
  inconsistent shard/selected-block multiplicity, raise `ValueError`; a
  mismatch whose payload size happens to be divisible by the read dtype can
  still be silently reinterpreted.
- **Collective and index-fallback behavior.** Archive precision, size/
  multiplicity, and receiver-selection mismatches raise `ValueError` on all
  ranks, including ranks with no local shards or an empty local selection. A
  malformed `index.qar` is not trusted: the reader falls back collectively to
  header scanning.
- **Runtime C++ IO contract probe.** A dedicated runtime C++ contract probe
  for these field IO paths remains a test gap; the current checks are
  Python/unittest and archive-fixture tests.

(verification-coverage)=
### Verification coverage

- **Dtype and precision matrix.** `test_field_io_types.py` (12 tests) covers
  all 23 canonical field dtypes through local dense/selected files and
  archives, with endian and precision coverage for the 19 precision-capable
  types, multi-component precision, and rejection for the four non-precision
  types. It checks fresh and old-fixture `FieldSelection` files, dense and
  selected archive records for all types, archive and local/archive precision
  mismatches, and native narrowed-layout rejection.
  `test_field_io_integrity.py` (12 tests) covers archive append, duplicate
  names, truncation repair and garbage tails, missing/stale/malformed
  `index.qar` fallback, cross-partition archives, `LatData` CRC rejection,
  compressed-eigen repartition, and NERSC/CPS failure paths.  Its two
  crafted-archive tests cover a dense `RealD` archive whose payload is not
  divisible by `sizeof(M)=8` (1 byte per site, expected `ValueError`) and a
  sparse selected archive whose node block sizes are 1 and 2 (intended
  `ValueError` on every rank).  The selected case also covers the
  cross-rank selected-shard multiplicity fix in `field-raw-io.cpp`: all ranks'
  nonzero block sizes are compared through `f_glb_min`/`f_glb_max` (with a
  sentinel for ranks holding only empty shards) before multiplicity is
  broadcast, so a disagreement fails collectively instead of surfacing a later
  broadcast error.  The crafted selected test still gives every rank a selected
  point to avoid the separate empty-local-selected-shard loader defect; that
  defect is not claimed fixed here.
- **Format fixtures and selection regression.** `test_field_io_format.py` has
  17 tests, including the new
  `test_archive_selected_field_empty_local_selection` regression and the old
  fixture read/write-identical checks. Its former erased-I/O skip guards are
  hard assertions; no test in the suite uses skip or xfail mechanisms.
- **Multi-rank gating.** The qlat single-rank Nix install check reports 329 tests / 1541 subtests in 21 modules with 0 skipped. The qlat Nix `postCheck`
  now runs the full suite at 2, 4, and 8 ranks, reporting 329 tests / 1543
  subtests per rank and 0 skipped in 47.10 s, 52.51–52.53 s, and 58.27–58.29 s
  per rank.  Direct full-suite runs peaked at 48.74/90.64/163.82 MiB of
  `TMPDIR`; replacing the previous targeted IO subset adds about 2.6 min.
- **QAR container coverage.** `qlat-utils/tests/test_qar_integrity.py` (29
  tests / 20 subtests) checks multi-volume round trips, rotation boundaries and
  oversized-first behavior, legacy header-only-base indexes, index validation
  and stale-index scan fallback, append/rewrite cleanup, volume gaps and
  truncation failures, trailing garbage, and payload CRC detection. The
  qlat-utils suite also has the `test_packaging.py` AST no-skip guard.

## Cross-package formats

- **QAR** (`qlat_utils`): QAR archives hold arbitrary named byte content and
  may have a `.qar.idx` index. The shuffled field archive's `index.qar` is a
  QAR archive; only the field-index entry content is specified in
  [field-archive](formats/field-archive.md). QAR container syntax, multiple
  volumes, and `qfopen` path resolution are in
  [QAR archive format](../qlat-utils/formats/qar.md) and the
  [qlat_utils summary](../qlat-utils/formats.md). qlat's readers use
  QAR-aware `qfopen` lookups; qlat field writers write ordinary files and
  directories.
- **LatData `.lat` / `.latc`** (`qlat_utils`): `SelectedPoints` and
  `PointsSelection` are `LatData` objects serialized with the `.lat` codec, and
  their logical schemas are specified in
  [selected-points](formats/selected-points.md) and
  [points-selection](formats/points-selection.md). The physical header,
  payload encoding, dtype header lines, limits, and CRC are in
  [LatData `.lat` format](../qlat-utils/formats/lat.md). Field files do not
  use `LatData`, and `.lat` suffixes are conventional rather than a field
  format.

## Legacy and auxiliary I/O

The legacy `gwu`/`qlat` vector-file helpers in
[`qlat.vector_utils`](qlat_vector_utils.md) and the diagnostic HMC output
helpers in [`qlat.hmc_stats`](qlat_hmc_stats.md) are API-level utility I/O,
not part of the versioned format set summarized above. See those module pages
for their entry points.

## Sources

- Field and selection I/O:
  `qlat/qlat/lib/field-raw-io.cpp`, `qlat/qlat/lib/fields-io.cpp`,
  `qlat/qlat/lib/selected-field.cpp`, `qlat/qlat/lib/selected-points.cpp`.
- Field metadata and dtype capabilities:
  `qlat/qlat/lib/field-meta.cpp` and `qlat/qlat/include/qlat/field-meta.h`.
- Python entry points: `qlat/qlat/field.py`, `qlat/qlat/fields_io.py`,
  `qlat/qlat/field_selection.py`, `qlat/qlat/qcd.py`.
- Gauge and configuration I/O: `qlat/qlat/lib/qcd.cpp`,
  `qlat/qlat/include/qlat/qcd.h`,
  `qlat/qlat/include/qlat/qlat-analysis.h`.
