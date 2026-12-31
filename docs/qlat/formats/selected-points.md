# SelectedPoints LatData format

`SelectedPoints` serializes through the `LatData` `.lat` codec rather than
through a qlat field format. Its file has the ordinary LatData container and a
dedicated three-dimensional schema. It stores selected-point values only: no
coordinates, `PointsSelection`, geometry metadata, or label table is stored.

The physical `.lat` header, element-kind lines, limits, CRC, endianness, and
complex trailing `re-im` dimension are specified in the
[LatData `.lat` format](../../qlat-utils/formats/lat.md). This page specifies
the schema and I/O behavior layered on top of that container.

## API and collective behavior

| Entry point | Behavior |
|---|---|
| `SelectedPoints.save(path, is_sync_node=True)` | Writes a `.lat` stream. With the default `is_sync_node=True`, rank 0 writes `<path>.partial`, renames it to `path`, and the call synchronizes; with `False`, each caller writes directly. Returns `None`. |
| `SelectedPoints.load(path, is_sync_node=True)` | Reads the stream. With the default, rank 0 reads and the shape and payload are broadcast; with `False`, each caller reads directly. Returns `None`. |
| `SelectedPoints.to_bytes(is_sync_node=True)` | Returns the LatData byte stream from rank 0; with the default, other ranks get `b""`. With `False`, each caller serializes its own object. |
| `SelectedPoints.from_bytes(content, is_sync_node=True)` | With the default, rank 0 parses `content` and broadcasts the result (other ranks ignore their `content`); with `False`, each caller parses its own `content`. |
| `SelectedPoints.to_lat_data()` / `from_lat_data(ld)` | In-memory conversion; no file or collective I/O. |
| C++ `save_selected_points` / `load_selected_points` / `save_selected_points_str` / `load_selected_points_str` | The corresponding library entry points (`qlat/qlat/lib/field-io-ops.cpp:198-243`). |

`save` and `load` are in `qlat/qlat/field.py:1134-1161`; the byte helpers are
at `qlat/qlat/field.py:1161-1211`, and their Cython cores are at
`qlat/qlat/field_core.pyx:1528-1585`.

`SelectedPoints` is not supported by the generic `Field` format paths:
`field_save`/`field_load` with precision or endian arguments, and the shuffled
fields archive overloads, reject it and direct callers to the SelectedPoints
functions (`qlat/qlat/lib/field-io-ops.cpp:174-196`). There is no
precision/endian or conversion option for SelectedPoints: the target element
type selects the schema below and must match the stored base dtype.

## Logical LatData schema

The writer validates that the object is initialized, that its
`points_dist_type` is `Global`, and that its element type has a LatData
mapping. It then creates exactly these logical dimensions, in order
(`qlat/qlat/lib/field-raw-io.cpp:2547-2590`):

| Dimension | Size | Labels |
|---|---|---|
| `idx` | `n_points` | none |
| `m` | `multiplicity` (`m_factor == 1`) | none |
| `v` | `sizeof(M) / itemsize(base)` | none |

The element type of the LatData object is the base dtype in the mapping table
below; the writer does not use `DataType.None` or a field-only dtype in the
file. There are no `x`/`t` coordinate dimensions or point-index labels. The
`idx` dimension is the selected-point index, `m` is the in-element
multiplicity, and `v` is the number of base scalars per element.

The physical header may contain one extra LatData trailing dimension: when the
mapped base dtype is complex, `ComplexD` or `ComplexF`, the physical header
also carries the trailing `re-im` dimension of size 2 with labels
`["re", "im"]`, as required by the LatData format. That trailing dimension is
not part of the logical `idx`/`m`/`v` schema returned by the field API.

### Field dtype to LatData base dtype

All 23 canonical `qlat` field element types have a mapping
(`qlat/qlat/include/qlat/field-meta.h:51-74`; implementation in
`qlat/qlat/lib/field-meta.cpp`):

| `SelectedPoints` element type | LatData base dtype | `v` (base elements per `M`) |
|---|---|---|
| `RealD` | `RealD` | 1 |
| `RealF` | `RealF` | 1 |
| `ComplexD` | `ComplexD` | 1 |
| `ComplexF` | `ComplexF` | 1 |
| `Long` | `Long` | 1 |
| `Int` | `Int` | 1 |
| `Char` | `Char` | 1 |
| `CoordinateD` | `RealD` | 4 |
| `Coordinate` | `Int` | 4 |
| `ColorMatrix` | `ComplexD` | 9 |
| `ColorMatrixF` | `ComplexF` | 9 |
| `AdjointColorMatrix` | `RealD` | 64 |
| `AdjointColorMatrixF` | `RealF` | 64 |
| `WilsonMatrix` | `ComplexD` | 144 |
| `WilsonMatrixF` | `ComplexF` | 144 |
| `NonRelWilsonMatrix` | `ComplexD` | 36 |
| `NonRelWilsonMatrixF` | `ComplexF` | 36 |
| `IsospinMatrix` | `ComplexD` | 4 |
| `IsospinMatrixF` | `ComplexF` | 4 |
| `SpinMatrix` | `ComplexD` | 16 |
| `SpinMatrixF` | `ComplexF` | 16 |
| `WilsonVector` | `ComplexD` | 12 |
| `WilsonVectorF` | `ComplexF` | 12 |

The base scalar element sizes are `RealD` 8 bytes, `RealF` 4, `ComplexD` 16,
`ComplexF` 8, `Long` 8, `Int` 4, and `Char` 1. Thus `v` is the element byte size
divided by the base scalar item size. For example, `CoordinateD` is four
`RealD` values (`v = 4`), `ColorMatrix` is nine complex doubles (`v = 9`), and
`AdjointColorMatrix` is 64 real doubles (`v = 64`).

## Payload layout

The payload is exactly the raw SelectedPoints value data in C order over the
logical `(idx, m, v)` dimensions, with no padding:

```text
for each selected point idx in selection order:
  for each multiplicity slot m:
    the v base elements of one M value
```

This means point 0's entire `multiplicity` block comes before point 1, and
within a value the base scalar (or real/imaginary pair) order is that of
LatData. The payload size is
`n_points * multiplicity * sizeof(M)` bytes, or equivalently the product of
the three LatData dimension sizes times the base item size. The LatData CRC
covers this payload as stored in the `.lat` stream.

The writer uses the plain LatData serialization: the first header line is the
element-kind line for the base dtype (`lat-io-glimpse` for `RealD`,
`lat-io-real-f-glimpse` for `RealF`, `lat-io-int-glimpse` for `Int`,
`lat-io-long-glimpse` for `Long`, `lat-io-char-glimpse` for `Char`), with the
complex trailing `re-im` dimension when required. Data is stored little-endian
as specified by the LatData format.

## Reading and validation

`raw_selected_points_from_lat_data` uses the target's element type to select
the expected base dtype and reads the schema as follows
(`qlat/qlat/lib/field-raw-io.cpp:2591-2643`):

- The base LatData dtype must equal the target's mapped dtype (for example
  `ColorMatrix` requires `ComplexD`, not `ColorMatrix`).
- The LatData must have exactly three logical dimensions named `idx`, `m`,
  and `v`, in that order.
- Its `v` size must equal `sizeof(M) / itemsize(base)`; the payload element
  count must match the reconstructed shape.
- The target's point count, multiplicity, and value storage are then replaced
  with the loaded shape and values, with `points_dist_type` set to `Global`.

Dimension labels are not validated or produced by this writer. The file
contains no geometry beyond the values: the caller's `PointsSelection` (if
any) supplies coordinates and total_site, and is not reconstructed from the
file. To write a set of selected points and their coordinates, use the
[PointsSelection format](points-selection.md) instead.

The schema rejects an uninitialized `SelectedPoints`, a non-`Global`
distribution when saving, a mismatched base dtype, wrong dimension count or
names, and a wrong `v` or payload size. The low-level C++ schema checks throw
tagged `ValueError`/`RuntimeError` exceptions; malformed LatData headers,
counts, or CRC failures are rejected by the LatData reader as described in
the [LatData format](../../qlat-utils/formats/lat.md).

### Selection preservation in Python

Although the file does not contain a selection, the Python wrappers
`load`, `from_bytes`, and `from_lat_data` take care not to discard an existing
selection on the target object:

- If the target has a non-empty `PointsSelection`, it is captured before the
  load and restored afterward when the loaded point count matches the
  selection's point count. The selection's `points_dist_type` is also
  restored.
- If the loaded point count differs, `load`/`from_bytes`/`from_lat_data` raise
  `ValueError` after the load (`_restore_load_psel` in
  `qlat/qlat/field.py:1144-1159`).
- If there is no pre-existing selection, the loaded object has no selection;
  the caller must attach the intended `PointsSelection`.

The C++ `load_selected_points` itself does not carry a selection; the
preservation above is Python wrapper behavior. When the default
`is_sync_node=True` is used, rank 0 performs the file read and the point data
and shape are broadcast; the selection restoration happens on every rank
afterward.

Path names and extensions are not interpreted by this writer. Use `.lat` for
the mapped base dtypes and `.latc` for `Char`, following the qlat-utils `.lat`
suffix convention; the first header line in the file is authoritative for the
storage kind.

## Related pages and sources

- [qlat formats](../formats.md), [LatData `.lat` format](../../qlat-utils/formats/lat.md),
  and [PointsSelection format](points-selection.md).
- [`qlat.fields_io`](../qlat_fields_io.md) for the archive APIs, which do not
  accept SelectedPoints records, and
  [`qlat.field_types`](../qlat_field_types.md) for the field object surface.
- Source: `qlat/qlat/lib/field-raw-io.cpp` (`raw_selected_points_to_lat_data`,
  `raw_selected_points_from_lat_data`, file and byte save/load),
  `qlat/qlat/lib/field-io-ops.cpp` (public dispatch and rejection by generic
  field I/O), `qlat/qlat/field.py`, `qlat/qlat/field_core.pyx`, and
  `qlat/qlat/include/qlat/field-meta.h`.
