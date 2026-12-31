# qlat_utils formats

This page summarizes the file formats supported by `qlat_utils`. Each format
has a dedicated specification page:

```{toctree}
:maxdepth: 1

formats/qar
formats/lat
```

| Format | On-disk artifacts | Read/write entry points | Specification |
|---|---|---|---|
| QAR archive | `.qar`; optional `.qar.idx`; multi-volume archives use `.qar.v1`, `.qar.v2`, ... | `QFile`, `QarFile`, and the QAR CLI (`qar`, `qar-glimpse`) | [QAR archive format](formats/qar.md) |
| LatData | `.lat` family (`.lat`, with `.latc` for `Char`); five element-kind header lines and seven storage dtypes | `LatData.save`/`load`, `load_lat_data`, and the lat-data CLI | [LatData `.lat` format](formats/lat.md) |

QAR archives are uncompressed, unversioned archives without an embedded
checksum; an index is optional. The LatData `.lat` format is unversioned, uses
one of five element-kind header lines, and stores a CRC-32 of its little-endian
payload.

## API serialization helpers, not file formats

The following are API-level serialization mechanisms. They do not have
independent format specification pages here:

- **LatData pickle state v1** is Python pickle serialization of the state
  tuple `("v1", dtype_member_name, dims, data)`, not a standalone file format.
  Old pickle states are not supported. See
  [Pickle](qlat_lat_data.md#pickle).
- **JSON, pickle and raw-byte helpers** (`save_json_obj`/`load_json_obj`,
  `save_pickle_obj`/`load_pickle_obj`, `save_bytes`/`load_bytes`) write
  standard Python/JSON data to caller-chosen paths. The `pickle_cache` and
  `cache_call` decorators use their own on-disk cache layouts as implementation
  details. See [qlat_utils_io.md](qlat_utils_io.md).
- **RNG state bytes** (`RngState.get_state`/`set_state`) are a versioned
  104-byte API state blob, not a file format. See
  [qlat_rng_state.md](qlat_rng_state.md).
- **MPI wire data and `DataView`** describe runtime representations and
  collectives, not disk files. See
  [MPI Operations](qlat_lat_data.md#mpi-operations).

## Related qlat formats

qlat's field and field-selection formats (local and distributed fields,
selected fields, selections, shuffled archives and compressed-eigen storage)
are separate from qlat_utils' QAR and LatData `.lat` formats. They are
summarized in [qlat formats](../qlat/formats.md). qlat's `SelectedPoints` and
`PointsSelection` serialize through LatData and the `.lat`/`.latc` format, and
the shuffled field archive uses a QAR index (`index.qar`).
