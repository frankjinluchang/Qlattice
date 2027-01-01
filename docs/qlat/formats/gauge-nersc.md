# NERSC gauge-field format

This page specifies the NERSC gauge-field format read and written by
`qlat.GaugeField` (`save`/`load`, with the `save_nersc`/`load_nersc` aliases)
and the C++ `save_gauge_field`/`load_gauge_field` pair. For the format
summary see [qlat formats](../formats.md); for the Python API see
[qlat_qcd.md](../qlat_qcd.md#gaugefield-class).

The format is an ASCII header followed by a raw binary payload. It is the
format behind the configuration selector `conf_format = "cps"`; that selector
name does **not** mean the CPS gauge-transformation format
([gauge-cps-transform.md](gauge-cps-transform.md)).

## Purpose and API

`GaugeField` is a `Field` of `DataType.ColorMatrix` with multiplicity 4 (four
space-time link matrices per site). The NERSC format stores these links as
complex doubles and records lattice dimensions, average link trace, average
plaquette, a checksum and a CRC-32 in the header.

qlat supports two NERSC datatypes:

| `DATATYPE` | Link rows stored | Load behavior |
|---|---|---|
| `4D_SU3_GAUGE` | first 2 rows (6 complex doubles per direction) | third row rebuilt by Gram-Schmidt `unitarize` |
| `4D_SU3_GAUGE_3x3` | all 3 rows (9 complex doubles per direction) | copied as stored; no unitarization |

The writer always writes `4D_SU3_GAUGE` (2 rows), regardless of the
`GaugeFieldInfo` value. Reading a 3-row file is supported, but qlat never
writes one.

| API | Operation | Status |
|---|---|---|
| Python `GaugeField.save(path)` / `save_nersc(path)` | write NERSC `4D_SU3_GAUGE` | read/write |
| Python `GaugeField.load(path)` / `load_nersc(path)` | read 2-row or 3-row NERSC | read/write |
| C++ `save_gauge_field(const Field& gf, const std::string& path, const GaugeFieldInfo& gfi_ = GaugeFieldInfo())` | write NERSC `4D_SU3_GAUGE` | read/write |
| C++ `load_gauge_field(Field& gf, const std::string& path)` | read 2-row or 3-row NERSC | read/write |

Both save and load return the number of **payload** bytes processed (the ASCII
header is not counted). `load_gauge_field` resets `gf` to an empty
`ColorMatrix` field before doing any I/O, so every failed load below leaves the
target empty. A missing path, a file smaller than the payload range, and a
short payload read return `0`; an existing path without a recognized header
and an invalid `DATATYPE`/`FLOATING_POINT` raise `ValueError` (see
[Validation and error behavior](#validation-and-error-behavior)).

## Read/write status and selection

| Selection path | Meaning | Status |
|---|---|---|
| `conf_format = "cps"` in C++ `ConfigurationInfo` | `load_configuration(gf, ci)` calls `load_gauge_field(hgf, ci.path)` | read-only configuration selection |
| `qlat-setup.h` job-tag loader | `load_configuration(gf, job_tag, traj)` calls `load_gauge_field` for known job tags | read-only configuration selection |

The configuration selection is C++ only and lives in
`qlat/qlat/include/qlat/qlat-analysis.h`; the job-tag loader is in
`qlat/qlat/include/qlat/qlat-setup.h`. There is no `conf_format` keyword
argument in the Python `GaugeField` API.

The `"cps"` selection is the NERSC reader, not `GaugeTransform.save_cps`
(which has no `GaugeField` counterpart). There is no `GaugeField.save_cps`;
the CPS gauge-transformation format is written only by
`GaugeTransform.save_cps` ([gauge-cps-transform.md](gauge-cps-transform.md)).

## Header grammar

The writer emits these ASCII lines, with `\n` line endings, followed
immediately by the binary payload:

```text
BEGIN_HEADER
HDR_VERSION = 1.0
DATATYPE = 4D_SU3_GAUGE
DIMENSION_1 = <Nx>
DIMENSION_2 = <Ny>
DIMENSION_3 = <Nz>
DIMENSION_4 = <Nt>
LINK_TRACE = <%.12f>
PLAQUETTE = <%.12f>
CHECKSUM = <8 lowercase hex digits>
CRC32HASH = <8 lowercase hex digits>
CREATOR = Qlat
ARCHIVE_DATE = <ctime string>
ENSEMBLE_ID = 42
ENSEMBLE_LABEL = default-ensemble
BETA = <%.12f>
SEQUENCE_NUMBER = <decimal integer>
FLOATING_POINT = IEEE64BIG
END_HEADER
```

| Key | Writer | Reader |
|---|---|---|
| `BEGIN_HEADER` | fixed first line, `BEGIN_HEADER\n` | required for a NERSC header to be recognized |
| `HDR_VERSION` | always `1.0` | ignored |
| `DATATYPE` | always `4D_SU3_GAUGE` | parsed; required; must be `4D_SU3_GAUGE` or `4D_SU3_GAUGE_3x3` (absence or other values reject the load) |
| `DIMENSION_1` … `DIMENSION_4` | lattice extents $N_x,N_y,N_z,N_t$ | parsed; defines the loaded geometry |
| `LINK_TRACE` | recomputed from the field (`gf_avg_link_trace`), `%.12f` | parsed, informational only |
| `PLAQUETTE` | recomputed from the field (`gf_avg_plaq`), `%.12f` | parsed, informational only |
| `CHECKSUM` | 32-bit word sum, 8 lowercase hex digits | optional key; when present, exactly 8 hex digits either case (surrounding whitespace allowed); a present empty or malformed token raises `ValueError`; mismatch only warns |
| `CRC32HASH` | CRC-32 of the payload, 8 lowercase hex digits | optional key; when present, exactly 8 hex digits either case (surrounding whitespace allowed); a present empty or malformed token raises `ValueError`; mismatch only warns |
| `CREATOR` | default `Qlat` | ignored |
| `ARCHIVE_DATE` | wall-clock `ctime` string | ignored |
| `ENSEMBLE_ID` | default `42` | ignored |
| `ENSEMBLE_LABEL` | default `default-ensemble` | ignored |
| `BETA` | default `0.000000000000` | ignored |
| `SEQUENCE_NUMBER` | default `0` | ignored |
| `FLOATING_POINT` | always `IEEE64BIG` | parsed; required; must be `IEEE64BIG` or `IEEE64LITTLE` (absence or other values reject the load) |
| `END_HEADER` | fixed terminator, `END_HEADER\n` | terminates the header scan |

The header has no fixed byte length; the payload starts immediately after
`END_HEADER\n` in files written by qlat. The loader finds the payload by
seeking from the end of the file by the payload size computed from the parsed
dimensions, so the header can be of any length. Unknown header lines are
ignored. For a recognized header, the reader does not fall back to the
`GaugeFieldInfo` defaults for `DATATYPE` or `FLOATING_POINT`: it assigns both
keys unconditionally from the header, so an absent key yields an empty value
and the loader rejects the file; unsupported values are rejected as well.
`CHECKSUM` and `CRC32HASH` are the explicitly optional header keys: when
absent, their read values remain at the zero defaults, and a checksum or CRC
mismatch only warns. When present, each is read by the shared strict CRC
token parser (`read_crc32`): exactly eight hexadecimal digits in either case,
with optional surrounding whitespace. An empty, short, long, non-hex or
trailing-text value raises `ValueError`; the absence of the key is allowed
only because the reader guards its lookup. `LINK_TRACE`, `PLAQUETTE` and the
metadata keys are not validated against the payload.

`CREATOR`, `ARCHIVE_DATE`, `ENSEMBLE_ID`, `ENSEMBLE_LABEL`, `BETA` and
`SEQUENCE_NUMBER` come from `GaugeFieldInfo`, whose defaults are shown above.
The Python API has no metadata parameters, so Python writes the defaults (with
`ARCHIVE_DATE` set to the current time); C++ callers may pass a
`GaugeFieldInfo`. `DATATYPE` and `FLOATING_POINT` are hardcoded by the header
generator and are not taken from `GaugeFieldInfo`.

## Payload

The payload is a raw, unshuffled sequence of complex doubles in canonical
global site order. Site order is `index_from_coordinate`: $x$ varies
fastest, then $y$, $z$, and $t$. Each site block contains the four
directions $\mu=0,1,2,3$ in order.

| Property | `4D_SU3_GAUGE` (2-row) | `4D_SU3_GAUGE_3x3` (3-row) |
|---|---|---|
| Stored rows per link | rows 0 and 1 | rows 0, 1 and 2 |
| `ComplexD` values per direction | 6 | 9 |
| `ComplexD` values per site | 24 | 36 |
| Payload bytes per site | $24 \times 16 = 384$ | $36 \times 16 = 576$ |
| Total payload bytes | $V \times 384$ | $V \times 576$ |

Here $V$ is the total number of lattice sites ($N_x N_y N_z N_t$).

Each complex value is an IEEE-754 binary64 real part followed by an
IEEE-754 binary64 imaginary part (8 bytes each). Within a direction the
matrix is row-major $3 \times 3$; the 2-row payload stores
$(U_{00}, U_{01}, U_{02}, U_{10}, U_{11}, U_{12})$ and the 3-row payload
stores all nine entries in row-major order. The byte order is selected by
`FLOATING_POINT` on read: qlat writes big-endian (`IEEE64BIG`) and also
accepts little-endian (`IEEE64LITTLE`) files.

On load, the 2-row layout copies the two stored rows into a zeroed
`ColorMatrix` and rebuilds the third row with the library `unitarize` routine;
the 3-row layout copies all three rows without unitarizing. Saving is
therefore lossy for a non-unitary link (the third row is not stored), and a
load-then-save of a 2-row file is not byte-identical to the input when
unitarization changes the entries. `save` always emits the 2-row layout, so a
3-row input is never reproduced byte-for-byte.

## Geometry and node grid

On load, the geometry is built from the header's `DIMENSION_1` …
`DIMENSION_4`; the receiving `GaugeField` does not need to be preinitialized.
On save, the header dimensions come from the field's geometry. Because the
geometry is constructed with the current MPI node grid, `total_site` must be
divisible by the process grid (`size_node`); see
[qlat_geometry.md](../qlat_geometry.md) for the geometry rules. No particular
number of MPI ranks is required to read a file written with a different rank
count, provided the geometry is valid on both sides.

The serial I/O layer used for the payload picks a time-only default I/O node
grid from `total_site` and the current node count. That grid controls which
rank reads or writes which contiguous time slab; it does not reorder the
canonical global payload described above. The serial read and write both
return the number of payload bytes.

## Validation and error behavior

- `save_gauge_field` asserts that the input is initialized,
  `DataType.ColorMatrix`, and multiplicity 4.
- `load_gauge_field` clears the destination to an empty `ColorMatrix` field
  before reading anything, so every failure below leaves the target empty.
- A missing path returns `0` from `load_gauge_field` (and from Python `load`):
  no header is read, and the payload read short-circuits on the nonexistent
  file before the zero geometry would be built.
- An existing path without a recognized NERSC header (a zero-length or
  otherwise headerless file, or a directory) keeps the `GaugeFieldInfo`
  defaults, whose `total_site` is zero; geometry setup then fails with
  `ValueError` (`new_size_node[3] > 0`).
- For a recognized header, the loader reads the final payload-sized byte range
  from the end of the file. If the file has fewer bytes than that range (for
  example a header-only or short-payload file), the read is short, the loader
  returns `0`, and the target remains empty.
- A missing or unsupported `DATATYPE` (empty or anything other than
  `4D_SU3_GAUGE` or `4D_SU3_GAUGE_3x3`) logs the value and triggers an
  assertion (`qassert(false)`, surfaced as `ValueError` in Python).
- A missing or unsupported `FLOATING_POINT` (empty or anything other than
  `IEEE64BIG` or `IEEE64LITTLE`) triggers an assertion (`qassert(false)`,
  surfaced as `ValueError` in Python).
- `CHECKSUM` is the unsigned sum modulo $2^{32}$ of the payload's 32-bit
  words after conversion to native byte order (equivalently, the writer's
  32-bit word sum before it swaps the payload to big-endian). A mismatch
  emits a rank-0 warning and loading continues. The key is optional, but a
  present token must be exactly eight hexadecimal digits (either case,
  optional surrounding whitespace); a present key with an empty or malformed
  token raises `ValueError` (`read_crc32`).
- `CRC32HASH` is the zlib/ISO-HDLC CRC-32 of the stored payload byte stream.
  A mismatch emits a rank-0 warning and loading continues. A file without the
  `CRC32HASH` line defaults the read value to zero, so a non-zero computed CRC
  warns with the “possibly missing CRC32HASH field” message. As with
  `CHECKSUM`, a present key with an empty or malformed token raises
  `ValueError`.
- The loader obtains the final payload-sized byte range by seeking to
  `file_size - payload_bytes`, not by seeking just past `END_HEADER\n`. If the
  file is at least payload-size bytes long, the read is complete even when the
  intended payload lies elsewhere: truncating the payload by fewer bytes than
  the header length, or appending extra trailing bytes, shifts the bytes that
  are loaded and normally produces `CHECKSUM` and `CRC32HASH` warnings. Only a
  file shorter than the payload range, or a short read, returns `0` as
  described above.
- `LINK_TRACE` and `PLAQUETTE` are informational; they are not used to verify
  the links.

The independent pure-NumPy reference implementation in
`qlat-ref/qlat_ref/field.py` writes and reads the same NERSC bytes, but treats
a `CHECKSUM`/`CRC32HASH` mismatch as an error rather than a warning.

## Compatibility notes

- This is the format used by the `conf_format = "cps"` configuration path.
  It is not the CPS gauge-transformation format used by
  `GaugeTransform.save_cps`/`load_cps`; see
  [gauge-cps-transform.md](gauge-cps-transform.md).
- Only the 2-row `4D_SU3_GAUGE` layout is ever written by qlat. The 3-row
  layout is read-only compatibility input.
- The 2-row layout loses the third row; loading it runs `unitarize`, which
  changes non-unitary input. The fixture suite records the old
  `load()->save()` output separately from the raw 2-row fixture for exactly
  this reason.
- `ARCHIVE_DATE` is a wall-clock timestamp, so two saves of the same field at
  different times differ in that header line.
- `CHECKSUM` and `CRC32HASH` are written as eight-digit tokens (`%08x` for
  NERSC); the shared strict parser requires exactly eight hex digits, so
  legacy unpadded `%X` values are rejected.
- Grid's NERSC writer formats `CHECKSUM` in a 10-character field
  (`std::hex << std::setw(10)` in `Grid/parallelIO/MetaData.h`). In the
  installed Grid this right-aligns shorter values with spaces: a full
  eight-digit value with two padding spaces is accepted after whitespace
  trimming, while a value with fewer than eight hex digits, or a 10-character
  zero-padded token, is rejected. The old `sscanf("%X")` parser accepted those
  shorter/zero-padded forms, so Grid files that previously loaded may now fail.
- The Python `GaugeField.save`/`load` API has no precision or endian options;
  the file always uses 64-bit components and the writer always uses
  `IEEE64BIG`. The format supports IEEE binary64 only (no 32-bit NERSC
  payload variant).
- The `CREATOR`, `ENSEMBLE_ID`, `ENSEMBLE_LABEL`, `BETA`, `SEQUENCE_NUMBER`
  and `ARCHIVE_DATE` fields are metadata; qlat never consumes them.

## Related pages and source references

Related pages:

- [qlat formats](../formats.md) — summary of all documented formats.
- [qlat.qcd — GaugeField I/O](../qlat_qcd.md#io) — Python API.
- [CPS gauge-transformation format](gauge-cps-transform.md) — `GaugeTransform`
  CPS format.
- [Field I/O](../qlat_field_types.md#io) and
  [Shuffled Binary Field I/O](../qlat_fields_io.md) — the generic field format
  used by `GaugeTransform.save`/`load`.
- [File format overview](../../contents/file-format.md).

Source references:

- `qlat/qlat/include/qlat/qcd.h`: `GaugeFieldInfo`,
  `make_gauge_field_header`, `read_gauge_field_header`, and the
  `save_gauge_field`/`load_gauge_field` declarations.
- `qlat/qlat/lib/qcd.cpp`: `save_gauge_field`, `load_gauge_field`.
- `qlat/qlat/qcd.py`: `GaugeField.save`, `load`, `save_nersc`, `load_nersc`;
  `qlat/qlat/field_core.pyx`: the `_save_gauge_field_core`/
  `_load_gauge_field_core` bindings.
- `qlat/qlat/include/qlat/qlat-analysis.h`: `ConfigurationInfo::conf_format`
  and `load_configuration`; `qlat/qlat/include/qlat/qlat-setup.h`: the
  job-tag `load_configuration`.
- `qlat/qlat/lib/field-raw-io.cpp`: `raw_field_simple_checksum`,
  `raw_field_crc32`, `raw_field_swap_endian`, `raw_field_serial_read`,
  `raw_field_serial_write`.
- `qlat/tests/test_field_io_format.py`
  (`test_nersc_gauge_field_read_old_write_identical`) and the frozen fixtures
  under `qlat/tests/fixtures/field-io/`.
- `qlat-ref/qlat_ref/field.py`: pure-Python reference implementation.
