# CPS 3x3 gauge-field format (`cps3x3`)

This page specifies the read-only CPS 3x3 gauge-field loader
`load_gauge_field_cps3x3`. For the format summary see
[qlat formats](../formats.md); for the configuration API that selects it see
[qlat_qcd.md](../qlat_qcd.md#gaugefield-class).

This is a C++-only read path. qlat has no Python reader or writer for this
format, and no `save` routine writes it. It is a *gauge-field configuration*
format, not the CPS gauge-transformation format documented in
[gauge-cps-transform.md](gauge-cps-transform.md).

## Purpose and API

`load_gauge_field_cps3x3(Field& gf, const std::string& path)` fills an
**already initialized** `ColorMatrix` field of multiplicity 4 with links read
from the end of `path`. It is declared in
`qlat/qlat/include/qlat/qcd.h` and defined in `qlat/qlat/lib/qcd.cpp`.

| API | Operation | Status |
|---|---|---|
| C++ `load_gauge_field_cps3x3(Field& gf, const std::string& path)` | read the final 3x3 payload bytes into `gf` | read-only |
| Python | — | no binding, no reader, no writer |
| `conf_format = "cps3x3"` | C++ `load_configuration(gf, ci)` selects this loader | read-only configuration selection |

The function returns the number of payload bytes read (the bytes consumed
from the end of the file), or `0` when the file is missing or the payload
cannot be read in full. On a `0` return, `gf` is left unchanged. On success,
`gf` is replaced by the loaded field with geometry equal to the geometry that
was passed in.

## Read/write status and selection

There is no writer and no Python wrapper. Selection is by the C++ configuration
structure in `qlat/qlat/include/qlat/qlat-analysis.h`:

```cpp
ConfigurationInfo ci;
ci.conf_format = "cps3x3";
load_configuration(gf, ci);   // builds geometry from ci.csi().total_site, then calls
                              // load_gauge_field_cps3x3
```

`load_configuration(GaugeField& gf, const ConfigurationInfo& ci)` constructs
the geometry from `ci.csi().total_site`, initializes `gf`, and calls
`load_gauge_field_cps3x3` when `ci.conf_format == "cps3x3"`. There is no
`conf_format` keyword argument or other Python configuration selector. The
configuration constructors in `qlat-analysis.h` that use this tag are the
`32c64` DWF configuration lists.

Other `conf_format` values are separate readers: `"cps"` selects the NERSC
reader ([gauge-nersc.md](gauge-nersc.md)), and `"milc"` selects the MILC
reader ([gauge-milc.md](gauge-milc.md)). None of these selectors means the
CPS gauge-transformation format.

## Header grammar

The loader parses **no header**. It does not read a magic string, version,
`DATATYPE`, lattice dimensions, `FLOATING_POINT`, checksum or CRC. The only
positional information used is the end of the file.

| Region | Loader treatment |
|---|---|
| Any leading bytes before the last payload-sized byte range | ignored; may be an ASCII header or any other bytes |
| Final payload bytes | read as the link data described under [Payload](#payload) |
| Trailer | none required |

Because the payload is located by seeking from `SEEK_END`, the size and
contents of any preceding header are irrelevant to this loader. The file must
contain at least the payload-sized byte range; the loader is not a general
header parser and cannot report a missing or inconsistent `DATATYPE` or
dimension line.

## Payload

The payload is read as a raw `Field` of 4x9 `ComplexD` values on the
preinitialized geometry. It contains:

| Property | Value |
|---|---|
| Lattice geometry | taken from the preinitialized `gf`, not from the file |
| Directions per site | 4, in order $\mu = 0,1,2,3$ |
| Matrix per direction | full $3 \times 3$ SU(3) link, row-major, 9 complex values |
| `ComplexD` values per site | $4 \times 9 = 36$ |
| Word size and type | IEEE-754 binary64 real part then binary64 imaginary part (16 bytes per complex value) |
| Endianness | always big-endian; the loader always swaps 8-byte words from big-endian |
| Payload bytes per site | $36 \times 16 = 576$ |
| Total payload bytes | $V \times 576$, where $V$ is the total lattice volume |
| Site order | canonical global site order, $x$ fastest then $y, z, t$ |

The payload is the minimum required for a 3x3 link field: it matches the data
segment of a NERSC `4D_SU3_GAUGE_3x3` file (see
[gauge-nersc.md](gauge-nersc.md)). The loader does not call `unitarize`; the 9
complex values per direction are copied into the `ColorMatrix` exactly as read
(after the endian swap). The NERSC 3-row path also does not unitarize. This
loader always assumes big-endian data and does not honor a `FLOATING_POINT`
header value.

The payload length is computed from the preinitialized geometry and the current
MPI node count:

```text
local_bytes  = local_volume * 4 * 9 * 16
global_bytes = local_bytes * get_num_node()
             = total_volume * 576
```

The bytes read are the **final** `global_bytes` bytes of the file. There is no
separate binary payload-length field.

## Geometry and node grid

The destination `gf` must already be initialized before the call. The C++
implementation asserts:

- `gf.is_initialized()`;
- `gf.elem_type == DataType::ColorMatrix`;
- `gf.get_multiplicity() == 4`.

The loader does **not** compare the geometry dimensions with the file. The
caller is responsible for passing a geometry whose lattice size matches the
file. A mismatched geometry can silently read the wrong trailing bytes, or
return `0` if the file is too short for the computed payload size. In the
configuration path, `load_configuration` builds the geometry from
`ci.csi().total_site`, so the configured lattice must match the file's lattice.

The loaded field keeps the input geometry, and the input's memory type is
preserved by the implementation. The runtime geometry must be valid for the
current MPI decomposition (`total_site` divisible by `size_node`); see
[qlat_geometry.md](../qlat_geometry.md). The payload uses qlat's canonical
global serial order and the default time-only serial I/O grid, so the byte
order is independent of how many MPI ranks read the file. The number of ranks
must still match the field geometry's divisibility requirement.

## Validation and error behavior

- The three preconditions on `gf` above are assertions (`qassert`).
- A missing file, a payload shorter than `global_bytes`, or any short read
  makes `load_gauge_field_cps3x3` return `0` without modifying `gf`.
- There is **no** checksum, CRC-32, header, dimension, or endianness
  validation. Any bit pattern in the final payload bytes is accepted as double
  values.
- There is no unitarization or other projection; non-unitary links are kept as
  stored.
- The loader consumes exactly the final `global_bytes` bytes. Leading bytes
  before the payload are ignored, and there is no file-size equality check:
  bytes appended after the intended payload are not rejected and shift the
  consumed range.

## Compatibility notes

- Read-only compatibility format; no qlat writer and no Python API.
- Its payload layout is the same as the 3x3 data segment of NERSC
  `4D_SU3_GAUGE_3x3`. The NERSC reader (`load_gauge_field`) parses a header and
  accepts `DATATYPE = 4D_SU3_GAUGE_3x3`; this loader ignores the header but
  requires a preinitialized geometry. A big-endian NERSC 3x3 file with a
  correct header can therefore be read by either path, with different geometry
  and validation behavior.
- The `conf_format = "cps3x3"` tag is a configuration-file selector, not the
  CPS gauge-transformation format.
- There is no dedicated Python test or example for this loader in the current
  tree; the selection code and API are the source references below.

## Related pages and source references

Related pages:

- [qlat formats](../formats.md) — summary of all documented formats.
- [NERSC gauge-field format](gauge-nersc.md) — header-bearing 2-row/3-row
  reader.
- [MILC gauge-field format](gauge-milc.md) — float32 MILC reader.
- [CPS gauge-transformation format](gauge-cps-transform.md) — `GaugeTransform`
  files.
- [qlat.qcd](../qlat_qcd.md#gaugefield-class) — `GaugeField` API.
- [qlat_geometry.md](../qlat_geometry.md) — geometry and node-grid rules.

Source references:

- `qlat/qlat/include/qlat/qcd.h`: `load_gauge_field_cps3x3` declaration.
- `qlat/qlat/lib/qcd.cpp`: `load_gauge_field_cps3x3` implementation.
- `qlat/qlat/include/qlat/qlat-analysis.h`: `ConfigurationInfo::conf_format`,
  `load_configuration(GaugeField&, const ConfigurationInfo&)`, and the
  `conf_format = "cps3x3"` configuration lists.
- `qlat/qlat/lib/field-raw-io.cpp`: `raw_field_serial_read`,
  `raw_field_swap_endian`.
