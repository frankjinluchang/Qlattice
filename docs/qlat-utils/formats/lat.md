# LatData `.lat` format

This page specifies the unversioned `.lat` file format used by
`qlat_utils.LatData`. For the format summary see
[qlat_utils formats](../formats.md); for the Python API, collective behavior
and pickle details see [qlat_lat_data.md](../qlat_lat_data.md).

The format is a single text header followed by a binary payload:

```text
FILE-HEADER
BINARY-DATA
```

It has no magic string, no version, no dtype field, no separate binary
payload-length field (the ASCII `data_size` line gives the payload length), and
no trailer CRC. The file extension is conventional only; the first header line
determines the storage kind.

## Element kinds and suffix conventions

The first header line is one of five element-kind headers and is authoritative
for the scalar storage kind:

| Element-kind header line | Conventional suffix | File element kind | `DataType` without trailing `re-im` | `DataType` with trailing `re-im` |
|---|---|---|---|---|
| `#!/usr/bin/env lat-io-glimpse` | `.lat` | `RealD` | `DataType.RealD` | `DataType.ComplexD` |
| `#!/usr/bin/env lat-io-real-f-glimpse` | `.latf` | `RealF` | `DataType.RealF` | `DataType.ComplexF` |
| `#!/usr/bin/env lat-io-int-glimpse` | `.lati` | `Int` | `DataType.Int` | **invalid** (no complex integer) |
| `#!/usr/bin/env lat-io-long-glimpse` | `.latl` | `Long` | `DataType.Long` | **invalid** (no complex integer) |
| `#!/usr/bin/env lat-io-char-glimpse` | `.latc` | `Char` | `DataType.Char` | **invalid** (no complex `Char`) |

The suffixes are the recommendations noted beside the C++ `.lat` header
constants; they are not enforced. The Python `LAT_DATA_EXTENSIONS` mapping uses
`.lat` for all base storage dtypes except `Char`, which maps to `.latc`. The
element kind is determined by the header line inside the file, not by the
suffix.

There are seven LatData storage dtypes in total: `RealD`, `ComplexD`, `RealF`,
`ComplexF`, `Long`, `Int` and `Char`.

Complexness is encoded only by a **trailing** metadata dimension named
`re-im`, size 2, labels exactly `["re", "im"]`; its presence selects the
complex dtype of that element family. A trailing dim named `re-im` with other
size or labels, or a complex `Long`/`Int`/`Char` file, is rejected with
`ValueError`. A non-trailing public `re-im` dim in an old file is read as an
ordinary dimension.

## Header

The header is an ASCII/UTF-8 text block terminated by `END_HEADER`. Its lines
are, in order:

```text
<element-kind header line>
data_size
<decimal payload byte count>
ndim: <N>
<dimension line 1>
...
<dimension line N>
crc32: <8 uppercase hex digits>
END_HEADER
```

- `data_size` is followed by the payload length in bytes as a decimal integer.
- `ndim: <N>` is followed by exactly `N` dimension lines. The metadata format is
  the same as `show(info)` in the C++ implementation.
- A dimension line is `"<name>"[<size>]:` optionally followed by labels, each
  written as a space-separated quoted string (`"<label0>" "<label1>" ...`).
  Labels are optional.
- `N` includes the trailing `re-im` dimension for complex dtypes.
- `crc32` is eight uppercase hexadecimal digits giving the CRC-32/ISO-HDLC
  (zlib) of the payload bytes exactly as stored. An empty payload has CRC
  `00000000`.

Example (complex double data with two public dimensions plus the trailing
hidden `re-im` dimension):

```text
#!/usr/bin/env lat-io-glimpse
data_size
128
ndim: 3
"tsep"[4]: "0" "1" "2" "3"
"op"[2]: "0" "1"
"re-im"[2]: "re" "im"
crc32: 77A655DB
END_HEADER
```

## Payload

The payload is exactly `data_size` bytes in little-endian, contiguous row-major
(C-order) element order with no padding. The element-kind header selects the
storage:

- `RealD` and `ComplexD` use IEEE-754 `float64` components; `RealF` and
  `ComplexF` use IEEE-754 `float32` components.
- `ComplexD` and `ComplexF` are interleaved real/imaginary pairs; the trailing
  `re-im` metadata dimension records the complex kind.
- `Long`, `Int` and `Char` are little-endian two's-complement integers of 8, 4
  and 1 bytes respectively.

The base scalar sizes are `RealD` 8 bytes, `RealF` 4 bytes, `Long` 8 bytes,
`Int` 4 bytes and `Char` 1 byte. Each complex element occupies two base scalar
slots (16 bytes for `ComplexD`, 8 bytes for `ComplexF`).

Shape cases (all are writable and readable as `.lat`):

- **scalar** `()`: real/integer metadata has `ndim: 0` and
  `data_size = sizeof(T)`; a complex scalar has `ndim: 1` with the trailing
  `re-im` dim and `data_size = 2 * sizeof(T)`;
- **empty** shape (a zero-size dim, e.g. `(0,)` or `(2, 0)`): `data_size = 0`,
  CRC `00000000`, and metadata still carries names, labels and sizes;
- **regular** shape: `data_size = product(shape) * element bytes`.

A reader consumes exactly `data_size` payload bytes and ignores any bytes after
the declared payload. Truncation and `data_size`/CRC mismatches are errors.

## Limits and metadata restrictions

The `.lat` parser and writer share the following safe limits; exceeding any of
them raises `ValueError`:

| Limit | Value |
|---|---|
| maximum dimensions | 32 |
| dimension-name length | 1024 UTF-8 bytes |
| label length | 1024 UTF-8 bytes |
| labels per dimension | 1,000,000 |
| total labels | 4,000,000 |
| dimension size | 2,147,483,647 (`2^31 - 1`) |
| `.lat` header size (through `END_HEADER\n`) | 64 MiB |

Element-count and payload products are checked for overflow; overflowing
intermediate products are rejected even when a zero dimension makes the final
count zero. Old `.lat` files outside these limits are rejected as a documented
compatibility limit.

The format has **no** name escaping: it stores logical names and labels
literally and appends the trailing `re-im` dimension for complex data. Saving
raises `ValueError` for metadata the format cannot represent:

- any dimension name or label containing `"`, `\n`, or NUL;
- a non-complex object whose **last** public dimension is named `re-im`
  (previous-release readers would treat it as the file's complex dimension).
  A complex object may have a last public `re-im` because the codec appends its
  trailing `re-im` dimension after it.

These are serialization limits only; arbitrary metadata remains valid in
memory.

## Validation and errors

Malformed, zero-byte or headerless files, unknown element-kind headers,
truncation, bad `data_size`/`ndim`/dimension-line/`crc32`/`END_HEADER` fields,
non-UTF-8 metadata, violated limits, `data_size` mismatches, a complex
`Long`/`Int`/`Char` header, and CRC mismatches all raise `ValueError`. A missing
or unreadable file raises `FileNotFoundError`/`OSError`; a path that is a
directory raises `ValueError`. Errors from the node-0 reader in a collective
`load`/`load_lat_data` are propagated to every rank by the MPI status protocol
(see [MPI Operations](../qlat_lat_data.md#mpi-operations)); no rank hangs and
no rank returns a partially loaded object.

## Compatibility

The `.lat` format is unchanged and unversioned. Old `.lat` files remain
readable when their metadata and sizes are within the limits above. For element
kinds supported by the previous release, new files remain readable by those
previous-release type-specific readers when their metadata is old-representable.
There is no versioned `.lat` variant or fallback format; the current reader
handles all five element-kind headers.

## Reader/writer API and related representations

The `LatData` save/load methods, dtype detection and conversion, and collective
semantics are documented in
[qlat_lat_data.md](../qlat_lat_data.md), especially the
[LatData `.lat` File I/O](../qlat_lat_data.md#latdata-lat-file-io) section. The
`.lat` format is the sole on-disk file format for `LatData`; there is no
versioned `.lat` variant or fallback format.

Python pickle state v1, the MPI wire protocol, `DataView` and the in-memory
representation are **not** part of this file format. See
[Pickle](../qlat_lat_data.md#pickle),
[MPI Operations](../qlat_lat_data.md#mpi-operations), and the
[qlat_utils format summary](../formats.md) for those API representations.
