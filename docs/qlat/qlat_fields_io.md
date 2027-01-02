# `qlat.fields_io` — Shuffled Binary Field I/O

Source: `qlat/qlat/fields_io.py`

> **Note:** Update this document when updating the source file.

## Outline

1. [Overview](#overview)
2. [`ShuffledFieldsWriter` Class](#shuffledfieldswriter-class)
3. [`ShuffledFieldsReader` Class](#shuffledfieldsreader-class)
4. [`CompressedEigenSystemData` Class](#compressedeigensystemdata-class)
5. [Module-Level Functions](#module-level-functions)
6. [Element Types and Serialization](#element-types-and-serialization)
7. [Examples](#examples)

---

## Overview

`qlat.fields_io` provides the public pure-Python archive writer/reader for
fields stored in a shuffled layout over an I/O node grid. It is implemented
over the private `fields_io_core` handles and works with all public generic
fields (`Field`, `SelectedField`) and their domain aliases.

Field I/O is template-free: the generic `Field.save`/`Field.load` and
`SelectedField.save`/`SelectedField.load` methods use the type-erased field
I/O layer, so no per-type `.pyx.in`/`.pxd.in` templates or generated loaders
are involved. `Field` and `SelectedField` use their own raw field formats and
do not serialize through `LatData`; only `SelectedPoints` and
`PointsSelection` convert through `LatData` and the `.lat` family
([`lat.md`](../qlat-utils/formats/lat.md)). Field formats store no dtype tag:
the loaded object supplies the expected `DataType`. See the
[qlat formats](formats.md) summary and its detail pages for
[field-local](formats/field-local.md),
[field-distributed](formats/field-distributed.md),
[field-archive](formats/field-archive.md), and
[selected-field](formats/selected-field.md) layouts.

```python
writer = q.open_fields(path, "w", q.Coordinate([1, 1, 1, 1]))
writer.write("field", f)
writer.close()

reader = q.open_fields(path, "r")
g = q.Field(q.DataType.RealD)
reader.read("field", g)
reader.close()
```

Close writers/readers explicitly with `close()`; the returned handles do not
implement the context-manager protocol. A reader/writer can also be passed
directly to `f.save(...)`/`f.load(...)` with a `field_name`.

The module also exports `CompressedEigenSystemData`, an opaque handle for
compressed-eigen archives; it is unrelated to the shuffled-field formats. See
[compressed-eigen.md](formats/compressed-eigen.md) for the archive
specification.

---

## `ShuffledFieldsWriter` Class

```python
ShuffledFieldsWriter(path, new_size_node=None, is_append=False)
```

| Parameter | Type | Meaning |
|---|---|---|
| `path` | `str` | Archive directory path |
| `new_size_node` | `Coordinate`, 4-element sequence, or `None` | I/O node grid; `None` uses the default `Coordinate()` |
| `is_append` | `bool` | Append to an existing archive rather than create a new one |

### Methods and Properties

| Member | Meaning |
|---|---|
| `close()` | Close the writer and release resources |
| `path()` | Archive path |
| `new_size_node()` | I/O node grid as `Coordinate` |
| `num_node` | Total number of I/O nodes (property) |
| `list()` | Stored field names |
| `has(fn)` / `fn in writer` | Whether an entry exists |
| `flush()` | Flush buffered data |
| `write(fn, obj)` | Write a `Field`/`SelectedField`; delegates to `obj.save(self, field_name=fn)` |

---

## `ShuffledFieldsReader` Class

```python
ShuffledFieldsReader(path, new_size_node=None)
```

### Methods and Properties

| Member | Meaning |
|---|---|
| `close()` | Close the reader |
| `path()` | Archive path |
| `new_size_node()` | I/O node grid as `Coordinate` |
| `list()` | Stored field names |
| `has(fn)` / `fn in reader` | Whether an entry exists |
| `has_duplicates()` | Whether the archive contains duplicate names |
| `is_sparse_field(fn)` | Whether the entry was stored as a selected/sparse field |
| `read(fn, obj)` | Load an entry into an existing field via `obj.load(self, field_name=fn)` |
| `read_raw(fn)` | Read an entry as a raw `DataType.Char` `Field` or `SelectedField` |

`read_raw` returns `None` for a missing entry. Use `reader.read(fn, f)` when
the target's dtype and layout are already known.

---

## `CompressedEigenSystemData` Class

```python
CompressedEigenSystemData()
```

Opaque handle for loading and saving a compressed-eigen archive. The
constructor takes no arguments; a new handle is uninitialized and cannot be
saved until an archive has been loaded. The archive format, including the
metadata, eigenvalue list, node-file layout, FP16 encoding and CRC rules, is
specified in [compressed-eigen.md](formats/compressed-eigen.md).

| Member | Returns | Meaning |
|---|---|---|
| `load(path)` | `self` | Load the archive at `path` into the handle and return the same handle |
| `save(path)` | `None` | Save the loaded archive at `path` |

Both methods are collective: every MPI rank must call them. The archive node
grid must equal the current node grid; `load` raises `ValueError` when they
differ, and `save` requires both the loaded handle's node grid and the archive
node grid to match the current node grid. The class cannot change the node
grid, decode or re-encode the basis/coefficient payload, or expose metadata or
eigenvalues. Use the separate module-level helpers `eigen_system_repartition`
and `check_compressed_eigen_vectors` for node-layout changes and checks; they
are not methods of this class.

`path` accepts `str`, `bytes`, or `os.PathLike`. Any other type raises
`TypeError`; an empty path or a path containing a NUL byte raises `ValueError`.
Error behavior for the archive contents:

- `load` raises `FileNotFoundError` when `metadata.txt` or
  `eigen-values.txt` is missing.
- `load` raises `ValueError` for malformed metadata, a node-grid mismatch,
  malformed, truncated, or otherwise invalid `eigen-values.txt` (including
  extra tokens or lines and a missing final newline), a mismatch between the
  declared eigenvalue count and metadata `neig`, or a node file/block that is
  missing, unreadable, has the wrong size, or fails its CRC check.
- `save` raises `ValueError` for an uninitialized handle (before creating the
  destination directory); a handle or archive node grid that does not match
  the current node grid, a changed node id, or an eigenvalue count mismatch
  also raise `ValueError`.

Load-side validation of the archive contents is collective: a missing
`metadata.txt` or `eigen-values.txt` raises `FileNotFoundError` on every
rank, and all other load failures above raise `ValueError` on every rank.
Node-file existence preflight and all-rank reduction of node read, size and
CRC failures mean a failure on one rank is raised on all ranks. A failed
`load` leaves the handle unchanged; the new state is committed only after all
node files and CRCs validate. `save` is collective and atomic only per file
(`.partial` plus rename); it does not atomically swap the directory or remove
unrelated files already in the destination. The public class has no
`compress`, `decompress`, `eigen_system_repartition`,
`check_compressed_eigen_vectors`, metadata, eigenvalue or raw-payload
methods/attributes.

---

## Module-Level Functions

| Function | Meaning |
|---|---|
| `open_fields(path, mode="r", new_size_node=None)` | Open a writer for `"w"`/`"a"` or reader for `"r"`; `"w"` requires `new_size_node` |
| `list_fields(path, new_size_node=None)` | List stored field names |
| `fields_has_duplicates(path, new_size_node=None)` | Check for duplicate entries |
| `fields_build_index(path, new_size_node=None)` | Build the archive index |
| `load_fields(path, new_size_node=None)` | Open the archive for reading |
| `save_fields(path, new_size_node=None)` | Open the archive for writing; `new_size_node` is required (`open_fields(path, "w", ...)` raises `ValueError` when it is `None`) |
| `check_fields(path, is_check_all=True, new_size_node=None)` | Check consistency and return valid stored field names |
| `check_compressed_eigen_vectors(path)` | Return `True` if a compressed-eigen node file fails its CRC check; on a mismatch `metadata.txt` is renamed to `metadata.txt.wrong_crc` |
| `eigen_system_repartition(new_size_node, path, path_new="")` | Repartition a compressed-eigen archive to a new node layout |

`ShuffledBitSet` is the public bit-set helper used internally for selected
field layouts; it is exported from `qlat` for compatibility.

---

## Element Types and Serialization

Fields store any of the 23 canonical `DataType` values. Field formats store no
dtype tag; the target field's `DataType` determines how the raw bytes are
interpreted. For a new target, construct it with the expected `DataType` and
call `load(path, ...)` or `read(fn, obj)`. Use `SelectedField` for sparse
entries (`reader.is_sparse_field(fn)`) and `Field` for dense entries;
`read_raw` provides a raw `Char` view of either form.

The on-disk layouts are specified on the qlat format pages: the
[qlat formats](formats.md) summary covers shared conventions, and the detail
pages cover [field-local](formats/field-local.md),
[field-distributed](formats/field-distributed.md),
[field-archive](formats/field-archive.md), and
[selected-field](formats/selected-field.md). `SelectedPoints` and
`PointsSelection` use the separate `LatData` `.lat` family
([`lat.md`](../qlat-utils/formats/lat.md)), not these field formats.

`precision` and `endian` are validated in Python and handled by this field I/O
layer, not by `LatData`. `precision="float"`/`"double"` is supported for the
19 field dtypes whose `supports_precision_io` is true; `Long`, `Int`, `Char`,
and `Coordinate` raise `ValueError` for precision conversion. Detectable
precision mismatches raise `ValueError`, and native loads reject narrowed
layouts; some layouts remain intrinsically ambiguous. See
[Known limitations](formats.md#known-limitations).

---

## Examples

```python
import qlat as q

q.begin_with_mpi([[1, 1, 1, 1]])
geo = q.Geometry(q.Coordinate([4, 4, 4, 8]))
path = "tmp/fields-archive"

f = q.Field(q.DataType.RealD, geo, 1)
f.set_zero()

writer = q.ShuffledFieldsWriter(path, q.Coordinate([1, 1, 1, 1]))
writer.write("f", f)
writer.close()

reader = q.ShuffledFieldsReader(path)
print(reader.list())
g = q.Field(q.DataType.RealD, geo, 1)
reader.read("f", g)
reader.close()

q.end_with_mpi()
```
