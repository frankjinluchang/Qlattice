# PointsSelection `.lati` and legacy `.txt` formats

`PointsSelection` is serialized through the `LatData` `.lat` codec, using its
own logical schema and the conventional `.lati` suffix. The legacy text
format with suffix `.txt` is still recognized and written with an old-format
warning. Neither format is a qlat field format: there is no field header, no
element dtype tag beyond the LatData element kind, and no selected-point
value payload.

The physical `.lat` container — its element-kind header, dimensions, payload
encoding, CRC, and limits — is specified in the
[LatData `.lat` format](../../qlat-utils/formats/lat.md). This page specifies
the PointsSelection schema and the legacy text syntax.

## API and file selection

| Entry point | Behavior |
|---|---|
| `PointsSelection.save(path, is_sync_node=True)` | Writes `.lati` if `path` ends with `.lati`, or legacy `.txt` if it ends with `.txt` (with a warning). Only `Global` selections can be saved. With the default, rank 0 writes and the call synchronizes; with `False`, each caller writes directly. Returns `None`. |
| `PointsSelection.load(path, geo=None, *, is_sync_node=True)` | Reads `.lati` or `.txt`. With the default, rank 0 reads and the result is broadcast; with `False`, each caller reads directly. `geo` rules are below. Returns `None`. |
| `PointsSelection.to_lat_data()` / `from_lat_data(ld)` | Converts to or from the logical `LatData` object with dtype `Int`. |
| `PointsSelection.save_str()` / `load_str(content)` | `save_str` returns the `.lati` stream on rank 0 and `b""` on other ranks; `load_str` parses `content` on rank 0 and broadcasts the selection to all ranks. |
| `PointsSelection.to_bytes()` / `from_bytes(content)` | Non-collective byte conversion: each caller serializes its selection with `to_lat_data().save_str()`, or parses `content` with `LatData.load_str` and `from_lat_data`. |
| C++ `save_points_selection` / `load_points_selection` and the `*_info` variants | File I/O; the `*_info` functions perform the rank-0 write or read plus synchronization/broadcast (`qlat/qlat/lib/selected-points.cpp:186-300`). |

The Python wrappers are in `qlat/qlat/field_selection.py:205-320`; the Cython
file save/load cores are at
`qlat/qlat/field_selection_core.pyx:276-295`.

The suffix selects the reader and writer:

- **`.lati`** is the current text-header + binary-payload LatData format.
- **`.txt`** is the legacy ASCII format. Both writing and reading it emit an
  old-format warning.
- The C++ save/load functions only accept these two spellings: a `.txt` path
  takes the legacy branch, and any other path must end in `.lati`. The Python
  wrapper adds no suffix validation of its own, but the C++ `qassert` on the
  suffix surfaces as `ValueError` for a wrong suffix (with a message
  containing `ends_with(path, ".lati")`).

Serialization always treats the selection as `Global`:
`save_points_selection` asserts `points_dist_type == Global`, and neither
format stores a distribution type, node grid, or memory type. A loaded
selection is reconstructed as `Global`. The selection's points are global
coordinates in selection order.

## `.lati` logical schema

The `.lati` file is a LatData `Int` file: its first header line is the
integer element-kind line (`lat-io-int-glimpse`), and its payload is the
LatData `Int` payload. The logical metadata has exactly two dimensions, in
this order (`lat_data_from_points_selection` in
`qlat/qlat/lib/selected-points.cpp:96-122`):

| Dimension | Size | Labels |
|---|---|---|
| `idx` | `n_points + 1` | exactly one label: row 0 is `"total_site"`; no per-point labels |
| `mu` | 4 | none |

The writer creates the `idx` dimension at size `n_points + 1`, sets its
`indices` list to the single entry `"total_site"`, and creates `mu` at size 4
with no labels. There is one data row per selected point after the
`total_site` row:

```text
row 0:            total_site[0] total_site[1] total_site[2] total_site[3]
row 1..n_points:  x y z t for point 0, point 1, ..., point n_points-1
```

Every row has four `DataType.Int` values. Coordinates are global spacetime
coordinates in the order used by the selection; the reader copies the rows in
file order and does not sort or deduplicate them. The `total_site` values are
not a separate header field: they are the first payload row, and the first
`idx` label is what marks that row.

The payload is the LatData `Int` payload in C order over logical
`(idx, mu)`, stored little-endian with no padding as described in the
[LatData format](../../qlat-utils/formats/lat.md). Its size is
`(n_points + 1) * 4 * 4` bytes, excluding the ASCII header. An empty
selection is representable: `idx` has size 1 and the only payload row is
`total_site`.

The `.lati` loader requires the file's element dtype to be `DataType.Int`. It
reads the schema back with `points_selection_from_lat_data`
(`qlat/qlat/lib/selected-points.cpp:124-151`):

- there must be exactly two dimensions, named `idx` and `mu`;
- `idx` must have size at least 1 and its first label must be `"total_site"`;
- `mu` must have size 4;
- row 0 supplies `total_site` and the remaining `idx.size - 1` rows supply
  the points in order.

The `geo` argument of `PointsSelection.load` supplies or checks the geometry:

| Loaded suffix | `geo=None` | `geo` supplied |
|---|---|---|
| `.lati` | Allowed; `total_site` comes from the file's first row. | Must be a `Geometry` and its `total_site` must equal the file's `total_site`; otherwise `TypeError` or `ValueError`. |
| `.txt` | Rejected with `ValueError`; legacy files have no `total_site`. | Required. Must be a `Geometry`; the file's `total_site` must be unset, then the geometry supplies it. |

These checks are in `PointsSelection.load`
(`qlat/qlat/field_selection.py:285-320`). The `.lati` file always carries its
own `total_site`, so a supplied `geo` is only a consistency check. In
contrast, the legacy `.txt` reader returns an object with unset
`total_site`, and Python fills it from the required `geo`. C++ callers that
use `load_points_selection` on `.txt` receive the unset-`total_site` object
and must set it themselves.

## Legacy `.txt` format

The legacy format is ASCII text with one count line followed by one line per
selected point (`save_points_selection_txt` and
`load_points_selection_txt` in
`qlat/qlat/lib/selected-points.cpp:169-247`):

```text
<n_points>
<index> <x> <y> <z> <t>
...
```

`<n_points>` is a base-10 integer count. Each point row has five base-10
integers: the zero-based point index and its global coordinates `x y z t`.
The writer emits the index with `%5ld` and each coordinate with `%3d`
(`"%5ld    %3d %3d %3d %3d\n"`); the reader splits lines on whitespace and
checks that the first field equals the row's zero-based index. It reads
exactly the declared number of point rows; any trailing lines are ignored.

The count and every required field of a point row must be a complete base-10
integer token (surrounding whitespace is allowed). An empty file, a binary
`.lati` stream renamed to `.txt`, a non-integer or negative count, a count
larger than the available rows, a short or non-integer point row, and a row
index mismatch all raise `ValueError`. Valid ASCII input with surrounding
whitespace and trailing lines after the declared rows still loads. The
`qlat_ref` reference reader applies strict count/row validation as well, but it
is silent: qlat's `.txt` writer and reader emit old-format `qwarn` messages
(noted below), while `qlat_ref` emits none. `qlat_ref` also range-checks each
row coordinate as a signed 32-bit integer, while qlat parses coordinates into
a 64-bit `Long` and narrows them to the `Coordinate` element type without an
explicit range check. `qlat_ref` accepts a leading `+` on the count, index and
coordinate tokens, while qlat's `std::from_chars` parser rejects it.
The format stores neither `total_site` nor a distribution type, and its
reader does not derive `total_site`; it constructs a `Global` selection with
an unset `total_site`. A `geo` must therefore be supplied to the Python
loader to make the selection usable.

Writing `.txt` is still allowed but emits an old-format warning, as does
reading it. The writer also requires `points_dist_type == Global`. The
warning is qlat-only; `qlat_ref` does not emit it.

## Bytes, schema errors, and validation

The in-memory `LatData` form of a selection has dtype `Int` and logical
dimension names exactly `["idx", "mu"]`:

- `idx.size >= 1`, `mu.size == 4`;
- the first `idx` label is `"total_site"`; and
- the first row is `total_site`, followed by the selected-point coordinates.

`PointsSelection.from_lat_data` validates these conditions before replacing
the selection (`qlat/qlat/field_selection.py:210-250`): a non-`LatData`
argument raises `TypeError`; wrong dtype, dimension names, sizes, or labels
raise `ValueError`. The C++ reader uses the same schema
(`points_selection_from_lat_data` in
`qlat/qlat/lib/selected-points.cpp:124-151`), and the `.lati` loader rejects a
non-`Int` base dtype. Malformed `.lati` input is therefore rejected rather
than interpreted as coordinates. The low-level `.lati` loader does not run
the Python `from_lat_data` checks first: a wrong base dtype is reported as
`RuntimeError`, while a failed C++ `qassert` schema check surfaces as
`ValueError`. The Python `from_lat_data` path validates the schema first and
raises `ValueError` (or `TypeError` for a non-`LatData` argument).

The bytes helpers use the same schema. `to_bytes` returns a LatData stream
from the calling rank; unlike `save_str`, it does not restrict output to rank
0. `from_bytes` parses the given bytes locally and does not broadcast. The
collective `save_str`/`load_str` pair is the rank-0-based variant: only rank
0's `save_str` is populated, and `load_str` broadcasts the rank-0 result.

The selection is a selection of **points**, not a site selection: it stores
coordinates and `total_site`, with no per-site rank array. For the distinct
site-selection metadata format, see
[FieldSelection metadata file format](field-selection.md). For selected field
values, see [local SelectedField file format](selected-field.md) and
[SelectedPoints LatData format](selected-points.md).

## Related pages and sources

- [qlat formats](../formats.md), [LatData `.lat` format](../../qlat-utils/formats/lat.md),
  and [SelectedPoints LatData format](selected-points.md).
- [`qlat.field_selection`](../qlat_field_selection.md),
  [`qlat.field_types`](../qlat_field_types.md), and
  [`qlat.selected_points_types`](../qlat_selected_points_types.md).
- Source: `qlat/qlat/lib/selected-points.cpp` (LatData conversion, writers,
  readers, and legacy text syntax), `qlat/qlat/field_selection.py` (public
  Python API and `geo` validation), `qlat/qlat/field_selection_core.pyx`
  (file save/load cores), and `qlat-utils/qlat_utils/lib/lat-data.cpp`
  (physical LatData container).
