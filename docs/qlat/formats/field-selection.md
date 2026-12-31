# FieldSelection metadata file format

`FieldSelection` is not a separate file format: its `save`/`load` methods
store a rank array by wrapping it in a **local `Field` file** whose payload is
`DataType.Long`. The file is therefore also a valid local `Field` file; it has
no selection-specific magic, header key, or extension.

## API

| Entry point | Behavior |
|---|---|
| `FieldSelection.save(path)` | Writes the selection metadata as a local `Field` file and returns the payload byte count |
| `FieldSelection.load(path)` | Reads the local `Field` file and reconstructs the selection; returns the payload byte count |
| C++ `write_field_selection(fsel, path)` / `read_field_selection(fsel, path)` | The library calls behind the Python methods (`qlat/qlat/lib/selected-field.cpp:784-805`) |

The save and load operations go through the collective local-`Field` path, so
all participating MPI ranks must call them. There are no precision or endian
arguments; the representation is always native `Long` values stored
big-endian.

## How the file is constructed

`FieldRank` is defined as `FieldM<int64_t, 1>`
(`qlat/qlat/include/qlat/core.h:1903`). `write_field_selection` executes:

```text
hf = Field::from_typed(fsel.f_rank)          # one int64_t rank per site
field_save(hf, path, Native, Big, Coordinate())
```

(`qlat/qlat/lib/selected-field.cpp:784-791`). The resulting file is exactly a
[local Field file](field-local.md) with these header values:

```text
BEGIN_FIELD_HEADER
field_version = 1.0
total_site[0] = <lattice extent x>
total_site[1] = <lattice extent y>
total_site[2] = <lattice extent z>
total_site[3] = <lattice extent t>
multiplicity = 1
sizeof(M) = 8
field_crc32 = <8 uppercase hex digits>
END_HEADER
```

The header grammar, big-endian payload, site order, CRC rules, and
`sizeof(M)` reconciliation are those of the
[local Field file format](field-local.md), with `M = int64_t`.

## Payload

After `END_HEADER\n` there is one 8-byte `int64_t` per site in the usual
row-major site order (`x` fastest, then `y`, `z`, `t`). Each value is:

- a non-negative selection rank for a selected site; or
- a negative value for an unselected site (the canonical value is `-1`).

The rank order is the selection order. `set_field_selection` /
`update_field_selection` derive the `FieldSelection`'s `n_elems`, selected
site indices, and per-site index map from these values
(`qlat/qlat/lib/selected-field.cpp:393-490`). No separate selected-site count,
coordinate list, or block table is stored.

`field_crc32` covers the big-endian rank payload. On load,
`read_field_selection` creates a `Field(DataType::Long)`, calls
`field_load(hf, path, FieldPrecision::Native, FieldEndian::Big, Coordinate())`,
then calls `field_rank.init(hf.as_typed<Long>())` and
`set_field_selection(fsel, f_rank)`
(`qlat/qlat/lib/selected-field.cpp:792-805`). If the local Field load returns
no bytes, the selection is left unset.

## Ambiguity and compatibility

- The header does not identify the file as a selection: **any** local `Field`
  file with `DataType.Long`, `multiplicity = 1`, and `sizeof(M) = 8` has the
  same on-disk shape. Only the caller's decision to load it with
  `FieldSelection.load` gives it selection semantics.
- A Long `Field` that contains arbitrary values will be interpreted as ranks
  when loaded as a selection; it is not validated as a selection encoding.
- `FieldSelection` metadata is not the same as the per-site rank/selection
  encoding in a sparse archive record. The archive stores a compact bitset in
  each [sparse record](field-archive.md); the local selection file stores one
  full `int64_t` per site.

## Related pages and sources

- [qlat formats](../formats.md); [local Field file format](field-local.md);
  [local SelectedField file format](selected-field.md).
- [`qlat.field_selection`](../qlat_field_selection.md) for selection
  construction and the Python API.
- Source: `qlat/qlat/lib/selected-field.cpp` (`write_field_selection`,
  `read_field_selection`, `set_field_selection`, `update_field_selection`) and
  `qlat/qlat/include/qlat/core.h` (`FieldRank`).
