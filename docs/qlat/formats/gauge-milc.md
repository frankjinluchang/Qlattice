# MILC gauge-field format (`milc`)

This page specifies the read-only MILC gauge-field loader
`load_gauge_field_milc`. For the format summary see
[qlat formats](../formats.md); for the configuration API that selects it see
[qlat_qcd.md](../qlat_qcd.md#gaugefield-class).

This is a C++-only read path. qlat has no Python reader or writer for this
format and no `save` routine that writes MILC configurations. It is a
gauge-field configuration format, not the CPS gauge-transformation format
([gauge-cps-transform.md](gauge-cps-transform.md)).

## Purpose and API

`load_gauge_field_milc(Field& gf, const std::string& path, const bool par_read = false)`
fills an **already initialized** `ColorMatrix` field of multiplicity 4 from a
MILC configuration file. It is declared in
`qlat/qlat/include/qlat/qcd.h` and defined in `qlat/qlat/lib/qcd.cpp`.

| API | Operation | Status |
|---|---|---|
| C++ `load_gauge_field_milc(Field& gf, const std::string& path, bool par_read = false)` | skip the 0x730-byte prefix, read big-endian float32 links, convert to double, unitarize | read-only |
| Python | — | no binding, no reader, no writer |
| `conf_format = "milc"` | C++ `load_configuration(gf, ci)` selects this loader | read-only configuration selection |

The function returns the number of payload bytes read (the field-data bytes,
not counting the skipped 0x730-byte prefix), or `0` when the file is missing or
the payload cannot be read in full. On a `0` return, `gf` is left unchanged.
On success, `gf` is replaced by the loaded field with the preinitialized
geometry and the input memory type preserved.

The `par_read` argument is accepted for source compatibility and is ignored in
the current implementation (`(void)par_read`); there is no parallel-read mode.

## Read/write status and selection

There is no writer and no Python wrapper. Selection is by the C++ configuration
structure in `qlat/qlat/include/qlat/qlat-analysis.h`:

```cpp
ConfigurationInfo ci;
ci.conf_format = "milc";
load_configuration(gf, ci);   // builds geometry from ci.csi().total_site, then calls
                              // load_gauge_field_milc
```

`load_configuration(GaugeField& gf, const ConfigurationInfo& ci)` constructs
the geometry from `ci.csi().total_site`, initializes `gf`, and calls
`load_gauge_field_milc` when `ci.conf_format == "milc"`. There is no
`conf_format` keyword argument or other Python selector. The MILC configuration
constructor in `qlat-analysis.h` (`make_configurations_info_milc`) uses a
`24x24x24x64` lattice (`ci.conf_format = "milc"`).

Other `conf_format` values select the NERSC reader ([gauge-nersc.md](gauge-nersc.md))
or the CPS 3x3 reader ([gauge-cps3x3.md](gauge-cps3x3.md)). None of these
selectors means the CPS gauge-transformation format.

## Header grammar

The loader parses **no header**. It does not read a magic string, version,
`DATATYPE`, lattice dimensions, `FLOATING_POINT`, checksum or CRC. It skips
exactly `0x730` bytes (1840 bytes) from the start of the file and then reads
the payload.

| Region | Loader treatment |
|---|---|
| First `0x730` bytes | skipped unchanged; standard MILC configuration header assumed |
| Bytes from `0x730` onward | payload described under [Payload](#payload) |
| Trailer | none required |

The payload is located at absolute file offset `0x730` and read sequentially.
There is no header parser, so a wrong header size, wrong lattice size, or a
non-MILC file with at least `0x730 + payload` bytes is not diagnosed. The
loader also has no endianness flag; it always treats the payload as big-endian.

## Payload

| Property | Value |
|---|---|
| Geometry | taken from the preinitialized `gf`, not from the file |
| Directions per site | 4, in order $\mu = 0,1,2,3$ |
| Matrix per direction | full $3 \times 3$ link, row-major, 9 complex values |
| `ComplexF` values per site | $4 \times 9 = 36$ |
| Word size and type | IEEE-754 binary32 real part then binary32 imaginary part (8 bytes per complex value) |
| Endianness | big-endian; the loader always swaps 4-byte words from big-endian |
| Payload bytes per site | $36 \times 8 = 288$ |
| Total payload bytes | $V \times 288$, where $V$ is the total lattice volume |
| Site order | canonical global site order, $x$ fastest then $y, z, t$ |

The payload is read into a temporary `Field` of 4x9 `ComplexF` values. The
loader then converts each component to `RealD`, builds a `ColorMatrix` in
row-major order, and calls the per-matrix `unitarize` routine before storing
the double-precision result. Thus the loaded links are double-precision
Gram-Schmidt projections of the 32-bit input; the file provides no check that
its links were already unitary, and the original float32 values are not
preserved.

The payload length is computed from the preinitialized geometry and the current
MPI node count:

```text
local_bytes  = local_volume * 4 * 9 * 8
global_bytes = local_bytes * get_num_node()
             = total_volume * 288
```

The bytes read are the `global_bytes` bytes starting at file offset `0x730`.
There is no binary payload-length field.

## Geometry and node grid

The destination `gf` must already be initialized before the call. The C++
implementation asserts:

- `gf.is_initialized()`;
- `gf.elem_type == DataType::ColorMatrix`;
- `gf.get_multiplicity() == 4`.

The loader does **not** compare the geometry dimensions with the file. The
caller is responsible for passing a geometry whose lattice size matches the
file. A mismatched geometry can silently read the wrong bytes, or return `0`
if the file is too short. In the configuration path, `load_configuration`
builds the geometry from `ci.csi().total_site`, so the configured lattice must
match the file's lattice.

The loaded field keeps the input geometry, and the input memory type is
preserved. The runtime geometry must be valid for the current MPI decomposition
(`total_site` divisible by `size_node`); see
[qlat_geometry.md](../qlat_geometry.md). The payload uses qlat's canonical
global serial order and the default time-only serial I/O grid, so the byte
order is independent of how many MPI ranks read the file. The number of ranks
must still match the geometry's divisibility requirement.

## Validation and error behavior

- The three preconditions on `gf` above are assertions (`qassert`).
- A missing file, a payload shorter than `global_bytes` starting at `0x730`,
  or any short read makes `load_gauge_field_milc` return `0` without modifying
  `gf`.
- There is **no** checksum, CRC-32, header, dimension, or endianness
  validation. Any bit pattern at and after `0x730` is accepted as float32 data.
- The loader has no precision or endianness option: the payload is always
  interpreted as big-endian IEEE binary32 and converted to double.
- Every loaded link is unitarized; there is no option to keep the raw float32
  values or skip the projection.
- The `0x730`-byte prefix is skipped unconditionally; a non-MILC file or an
  appended trailer is not detected by a file-size check.

## Compatibility notes

- Read-only compatibility format; no qlat writer and no Python API.
- Only big-endian float32 data is supported. qlat's NERSC writer emits
  big-endian float64 with an ASCII header and a different payload layout, so
  `save_gauge_field` never produces MILC files and `load_gauge_field` cannot
  read MILC files.
- The `conf_format = "milc"` tag is a configuration selector; it is not a
  property of the file itself, because the loader does not parse the header.
- `par_read` is reserved and currently ignored; there is no parallel read mode.
- There is no dedicated Python test or example for this loader in the current
  tree; the selection code and API are the source references below.

## Related pages and source references

Related pages:

- [qlat formats](../formats.md) — summary of all documented formats.
- [NERSC gauge-field format](gauge-nersc.md) — float64 NERSC reader/writer.
- [CPS 3x3 gauge-field format](gauge-cps3x3.md) — double-precision 3x3 reader.
- [CPS gauge-transformation format](gauge-cps-transform.md) — `GaugeTransform`
  files.
- [qlat.qcd](../qlat_qcd.md#gaugefield-class) — `GaugeField` API.
- [qlat_geometry.md](../qlat_geometry.md) — geometry and node-grid rules.

Source references:

- `qlat/qlat/include/qlat/qcd.h`: `load_gauge_field_milc` declaration.
- `qlat/qlat/lib/qcd.cpp`: `load_gauge_field_milc` implementation.
- `qlat/qlat/include/qlat/qlat-analysis.h`: `ConfigurationInfo::conf_format`,
  `load_configuration(GaugeField&, const ConfigurationInfo&)`, and
  `make_configurations_info_milc`.
- `qlat/qlat/lib/field-raw-io.cpp`: `raw_field_serial_read`,
  `raw_field_swap_endian`.
