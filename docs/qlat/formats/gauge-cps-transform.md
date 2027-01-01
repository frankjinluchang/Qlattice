# CPS gauge-transformation format

This page specifies the CPS gauge-transformation format read and written by
`GaugeTransform.save_cps`/`load_cps` and the C++ `save_gauge_transform_cps`/
`load_gauge_transform_cps` pair. For the format summary see
[qlat formats](../formats.md); for the class API see
[qlat_qcd.md](../qlat_qcd.md#gaugetransform-class).

This is a **gauge-transformation** format: each file stores one $3 \times 3$
matrix per lattice site (a `GaugeTransform`, multiplicity 1). It is not the
gauge-field configuration format used by `GaugeField.save`/`load`, and it is
not selected by any `conf_format` value. The NERSC configuration selector
`conf_format = "cps"` refers to the NERSC gauge-field reader
([gauge-nersc.md](gauge-nersc.md)), not to this format.

## Purpose and API

`GaugeTransform` is a `Field` of `DataType.ColorMatrix` with multiplicity 1
(one transformation matrix $V(x)$ per site). The CPS gauge-transformation
format is a NERSC-style ASCII header followed by one raw $3 \times 3$ complex
double matrix per site, with a header checksum.

```python
gt = q.qcd.GaugeTransform(geo)
# ... fill gt ...
n_written = gt.save_cps(path)   # payload byte count
gt2 = q.qcd.GaugeTransform()
n_read = gt2.load_cps(path)     # payload byte count; geometry replaced from header
```

| API | Operation | Status |
|---|---|---|
| Python `GaugeTransform.save_cps(path)` | write CPS gauge transformation | read/write |
| Python `GaugeTransform.load_cps(path)` | read CPS gauge transformation | read/write |
| Python `save_gauge_transform_cps(gt, path)` | module wrapper for `gt.save_cps(path)` | read/write |
| Python `load_gauge_transform_cps(gt, path)` | module wrapper for `gt.load_cps(path)` | read/write |
| C++ `save_gauge_transform_cps(const Field& gt, const std::string& path, const GaugeTransformInfo& info_ = GaugeTransformInfo())` | write CPS gauge transformation | read/write |
| C++ `load_gauge_transform_cps(Field& gt, const std::string& path)` | read CPS gauge transformation | read/write |

`save_cps` requires an initialized `ColorMatrix` field of multiplicity 1 (the
C++ implementation asserts this). Both `save_cps` and `load_cps` return the
number of **payload** bytes processed, excluding the ASCII header. `load_cps`
replaces the destination field, including its geometry, from the header; the
target need not be preinitialized. When no payload bytes are read (a missing
path, a header-only or short-payload file, or a short read), `load_cps`
returns `0` and assigns an empty `Field` to the target. A load that fails by
raising (an existing path with an unrecognized header such as an empty file or
a directory, a malformed or missing `CHECKSUM`, an invalid `DATA_PER_SITE`, or
an invalid `FLOATING_POINT`) leaves the target unchanged.

## Read/write status and selection

The CPS gauge-transformation format is read and written by the Python and C++
APIs above. It is not part of configuration selection: there is no
`conf_format` value for it. `GaugeField.save`/`load` use the NERSC
gauge-field format, and `GaugeField` has no `save_cps`/`load_cps` methods.

Do not confuse the two serialization families on `GaugeTransform`:

| Method | Format |
|---|---|
| `GaugeTransform.save` / `load` | qlat's generic local/archive `Field` format (`BEGIN_FIELD_HEADER`, or a shuffled archive with a `ShuffledFieldsWriter`/`Reader`); accepts `precision`, `endian`, `new_size_node`, and `skip_if_exists` |
| `GaugeTransform.save_cps` / `load_cps` | the CPS gauge-transformation format specified on this page; fixed layout and header, no options |
| C++ `save_gauge_transform_cps` / `load_gauge_transform_cps` | the same CPS gauge-transformation format |

The generic `save`/`load` methods delegate to `Field.save`/`Field.load`; see
[Field I/O](../qlat_field_types.md#io) and
[Shuffled Binary Field I/O](../qlat_fields_io.md). They are a different file
format from CPS and do not write `BEGIN_HEADER`/`END_HEADER` CPS files. There
are no `save_double`/`load_double` methods on `GaugeTransform` in the current
API.

The format is used by gauge-fixing workflows and CPS interoperability scripts,
for example `qlat/qlat/scripts/gauge_fix_coulomb.py` and
`examples-py/cqlat-qcd.py`.

## Header grammar

The writer emits these ASCII lines, with `\n` line endings, followed
immediately by the binary payload:

```text
BEGIN_HEADER
HDR_VERSION = 1.0
STORAGE_FORMAT = 1.0
DIMENSION_1 = <Nx>
DIMENSION_2 = <Ny>
DIMENSION_3 = <Nz>
DIMENSION_4 = <Nt>
CHECKSUM = <8 uppercase hex digits>
FLOATING_POINT = IEEE64BIG
DATA_PER_SITE = 18
GF_TYPE = COULOMB_T
GF_ACCURACY = 1e-14
END_HEADER
```

| Key | Writer | Reader |
|---|---|---|
| `BEGIN_HEADER` | fixed first line, `BEGIN_HEADER\n` | required; the header scan starts only when this exact prefix is present |
| `HDR_VERSION` | `GaugeTransformInfo::hdr_version`, default `1.0` | parsed into `GaugeTransformInfo`; not validated |
| `STORAGE_FORMAT` | `GaugeTransformInfo::storage_format`, default `1.0` | parsed; not validated |
| `DIMENSION_1` … `DIMENSION_4` | lattice extents from the field geometry | parsed; defines the loaded geometry |
| `CHECKSUM` | 32-bit word sum, 8 uppercase hex digits (`show_crc32`, i.e. `%08X`) | required; parsed by the strict `read_crc32` (exactly 8 hex digits either case, surrounding whitespace allowed); missing or malformed token raises `ValueError`; mismatch only warns |
| `FLOATING_POINT` | `GaugeTransformInfo::floating_point`, default `IEEE64BIG` | parsed; must be present and `IEEE64BIG` or `IEEE64LITTLE` (a missing key is the empty string and is rejected) |
| `DATA_PER_SITE` | `GaugeTransformInfo::data_per_site`, default `18` | must be present and equal `18` (a missing key reads as 0 and is rejected); a $3 \times 3$ complex matrix has 9 complex values = 18 real components per site |
| `GF_TYPE` | `GaugeTransformInfo::gf_type`, default `COULOMB_T` | parsed; informational only |
| `GF_ACCURACY` | `GaugeTransformInfo::gf_accuracy`, default `1e-14` | parsed; informational only; the reader also accepts the misspelled key `GF_ACCRUACY` as a fallback |
| `END_HEADER` | fixed terminator, `END_HEADER\n` | ends the header scan |

The header has no fixed byte length; the payload starts immediately after
`END_HEADER\n` in files written by qlat. As with NERSC, the reader locates the
payload by seeking from the end of the file by the payload size computed from
the header dimensions, so the header may vary in length. Unknown header lines
are ignored. The Python API exposes no metadata options, so Python writes the
defaults shown above. C++ callers can pass a `GaugeTransformInfo` to
`save_gauge_transform_cps`; the writer still overwrites `total_site` from the
field geometry and `simple_checksum` from the payload.

The reader expects the header keys shown above. `HDR_VERSION`,
`STORAGE_FORMAT`, `GF_TYPE` and `GF_ACCURACY` are metadata only and are never
used to validate the payload. `DATA_PER_SITE` and `FLOATING_POINT` do affect
loading and are checked. For a recognized header all parsed keys are assigned
directly from the header rather than merged with the `GaugeTransformInfo`
defaults; in particular a missing `CHECKSUM`, `DATA_PER_SITE` or
`FLOATING_POINT` line is rejected instead of falling back to the default.

## Payload

| Property | Value |
|---|---|
| Contents per site | one $3 \times 3$ complex matrix $V(x)$ (multiplicity 1) |
| Directions | none; a gauge transformation is one matrix per site |
| Matrix layout | row-major $3 \times 3$, 9 complex values |
| `ComplexD` values per site | 9 |
| Word size and type | IEEE-754 binary64 real part then binary64 imaginary part (16 bytes per complex value) |
| Endianness | reader uses `FLOATING_POINT`: `IEEE64BIG` or `IEEE64LITTLE`; Python writer produces `IEEE64BIG` |
| Payload bytes per site | $9 \times 16 = 144$ |
| Total payload bytes | $V \times 144$, where $V$ is the total lattice volume |
| Site order | canonical global site order, $x$ fastest then $y, z, t$ |

`CHECKSUM` is the unsigned sum modulo $2^{32}$ of the payload's 32-bit
words in native byte order after the endian conversion; the writer computes the
same sum on the native payload before swapping it to big-endian. It is a
32-bit wrap-around sum, not a CRC-32, and there is no `CRC32HASH` field in this
format.

The writer always byte-swaps the payload to big-endian and takes the header's
`FLOATING_POINT` string from `GaugeTransformInfo` (default `IEEE64BIG`). The
Python `save_cps` API always uses the default header. C++ callers should keep
the default `FLOATING_POINT` when writing; changing only the info field does
not change the payload byte order. The reader, unlike the writer, supports
both big- and little-endian files based on the header value.

## Geometry and node grid

On save, the header dimensions are taken from the transformation field's
geometry. On load, the geometry is constructed from `DIMENSION_1` …
`DIMENSION_4` and the target field is reinitialized with multiplicity 1, so a
fresh `GaugeTransform()` is a valid target. Because the geometry uses the
current MPI node grid, `total_site` must be divisible by the process grid
(`size_node`); see [qlat_geometry.md](../qlat_geometry.md). No particular
number of MPI ranks is required to read a file written with a different rank
count, provided the geometry is valid on both sides.

The serial I/O layer picks a time-only default I/O node grid from `total_site`
and the current node count. That grid controls which rank reads or writes which
contiguous time slab; it does not reorder the canonical global payload. The
loader computes the read length as `local_bytes * get_num_node()`, where
`local_bytes` is the local $V_{\text{local}} \times 144$, equivalently
`total_volume * 144`, and reads that many bytes from the end of the file.

## Validation and error behavior

- `save_gauge_transform_cps` asserts that the input is initialized,
  `DataType.ColorMatrix`, and multiplicity 1.
- `load_gauge_transform_cps` asserts `DATA_PER_SITE == 18`. A missing key
  reads as 0; neither a missing nor a different value is a recoverable
  warning.
- `CHECKSUM` is required and is parsed by the shared strict CRC token reader:
  exactly eight hexadecimal digits in either case, with optional surrounding
  whitespace. A missing, empty, short, long, non-hex or trailing-text token
  raises `ValueError` while the header is read, before the payload is loaded.
  A well-formed mismatch emits a rank-0 warning and loading continues; the
  field is not rejected. There is no CRC-32 validation.
- `FLOATING_POINT` must be `IEEE64BIG` or `IEEE64LITTLE`; any other value
  triggers an assertion (`ValueError`) after the payload read. The reader
  assigns the key unconditionally after recognizing `BEGIN_HEADER`, so a
  missing key becomes the empty string and is rejected the same way.
- When no payload bytes are read (a missing path, a header-only or
  short-payload file, or a short read), the loader logs “failed to read any
  content.”, returns `0`, and assigns an empty `Field` to the target.
- An existing path without a recognized CPS header (a zero-length or otherwise
  headerless file, or a directory) keeps the `GaugeTransformInfo` defaults,
  whose `total_site` is zero; geometry setup fails with `ValueError`
  (`new_size_node[3] > 0`) and the target is unchanged.
- The loader obtains the final payload-sized byte range by seeking to
  `file_size - payload_bytes`. If the file is at least payload-size bytes long,
  the read is complete even when the intended payload lies elsewhere:
  truncating the payload by fewer bytes than the header length, or appending
  extra trailing bytes, shifts the bytes that are loaded and normally produces
  a `CHECKSUM` warning. Only a file shorter than the payload range, or a short
  read, returns `0` as described above.
- `HDR_VERSION`, `STORAGE_FORMAT`, `GF_TYPE` and `GF_ACCURACY` are parsed but
  not validated; the loader does not compare them against the payload.
- The independent pure-NumPy reference implementation in
  `qlat-ref/qlat_ref/field_io.py` reads and writes the same CPS
  gauge-transformation bytes but raises on a `CHECKSUM` mismatch rather than
  warning.

## Compatibility notes

- This format is for `GaugeTransform` (multiplicity 1), not for `GaugeField`
  (multiplicity 4). `GaugeField` has no CPS transformation writer.
- `GaugeTransform.save`/`load` use the generic `Field` format, not this
  format. There are no `save_double`/`load_double` methods; use
  `GaugeTransform.save`/`load` for the generic format and
  `GaugeTransform.save_cps`/`load_cps` for CPS.
- The payload stores all 9 complex entries per matrix; unlike the 2-row NERSC
  gauge-field format, no link rows are dropped or reconstructed.
- The header has no CRC-32; only the 32-bit word-sum `CHECKSUM` is present.
- The format is not selected through `conf_format`; `conf_format = "cps"`
  selects the NERSC gauge-field reader. The CPS propagator format
  (`save_cps_prop_double`/`load_cps_prop_double` in `qlat-cps`) is a separate
  format and is not described here.
- The Python API has no way to set `HDR_VERSION`, `STORAGE_FORMAT`,
  `FLOATING_POINT`, `GF_TYPE` or `GF_ACCURACY`; C++ `GaugeTransformInfo` can
  set those header strings, but the writer's byte order remains big-endian as
  described above.
- The writer emits `CHECKSUM` as eight uppercase hex digits (`%08X`); the
  shared strict parser requires exactly eight hex digits, so legacy unpadded
  `%X` values are rejected.

## Related pages and source references

Related pages:

- [qlat formats](../formats.md) — summary of all documented formats.
- [qlat.qcd — GaugeTransform I/O](../qlat_qcd.md#io-1) — Python API.
- [NERSC gauge-field format](gauge-nersc.md) — the `GaugeField` configuration
  format selected by `conf_format = "cps"`.
- [Field I/O](../qlat_field_types.md#io) and
  [Shuffled Binary Field I/O](../qlat_fields_io.md) — generic `GaugeTransform.save`/
  `load` format.
- [File format overview](../../contents/file-format.md).

Source references:

- `qlat/qlat/include/qlat/qcd.h`: `GaugeTransformInfo`,
  `make_gauge_transform_header`, `read_gauge_transform_header`, and the
  `save_gauge_transform_cps`/`load_gauge_transform_cps` declarations.
- `qlat/qlat/lib/qcd.cpp`: `save_gauge_transform_cps`,
  `load_gauge_transform_cps`.
- `qlat/qlat/qcd.py`: `GaugeTransform.save`, `load`, `save_cps`, `load_cps`,
  and the module functions `save_gauge_transform_cps`/
  `load_gauge_transform_cps`; `qlat/qlat/field_core.pyx`: the
  `_save_gauge_transform_cps_core`/`_load_gauge_transform_cps_core` bindings.
- `qlat/qlat/lib/field-raw-io.cpp`: `raw_field_simple_checksum`,
  `raw_field_swap_endian`, `raw_field_serial_read`,
  `raw_field_serial_write`.
- `qlat/tests/test_field_io_format.py`
  (`test_cps_gauge_transform_and_generic_read_old_write_identical`) and the
  frozen fixture `qlat/tests/fixtures/field-io/files/gauge_transform_cps`.
- `examples-py/cqlat-qcd.py` and `qlat/qlat/scripts/gauge_fix_coulomb.py`.
- `qlat-ref/qlat_ref/field_io.py`: `save_cps_gauge_transform`,
  `load_cps_gauge_transform`.
