# Frozen qlat-generated field archive with a multi-volume index

`multi_volume_archive/` is a read-only byte oracle for
`qlat-ref/tests/test_field_archive_streaming.py`.  It was written by the
C++/Cython `qlat` field-archive writer in the local `result-py-local`
environment (checkout HEAD `bde0d0f7b57f170ce14ceba2fc211a8db9b30e3a`,
`qlat` version `v1.24-current`) and copied out byte-for-byte.  No test imports
`qlat`/`qlat_utils` and no test regenerates this fixture.

## Generation recipe

The generator ran in one process before the archive was frozen:

```python
import numpy as np
import qlat as ql
import qlat_utils as qu

qu.clear_all_caches()
qu.set_qar_multi_vol_max_size(120)
ql.begin_with_mpi()
geo = ql.Geometry(ql.Coordinate([2, 2, 2, 2]))
w = ql.open_fields("multi_volume_archive", "w", ql.Coordinate([1, 1, 1, 1]))
for i in range(5):
    f = ql.Field(ql.DataType.RealD, geo=geo, multiplicity=1)
    arr = np.arange(16, dtype=np.float64).reshape(16, 1) + 100.0 * i
    np.asarray(f)[...] = arr
    f.save(w, field_name=f"field_{i:02d}", precision="double", endian="auto")
w.close()
qu.clear_all_caches()
```

The QAR rotation threshold is 120 bytes, deliberately small enough that the
five field descriptors in `index.qar` split into three volumes
(`index.qar`, `index.qar.v1`, `index.qar.v2`).  The node file remains one plain
qlat-compatible append-only record stream.  `qlat_utils.list_qar` on the
generated `index.qar` returned `['0', '1', '2', '3', '4']`.

For `i = 0..4`, field `field_{i:02d}` has geometry `[2, 2, 2, 2]`, RealD
multiplicity 1, and values
`numpy.arange(16, dtype=float64).reshape(16, 1) + 100.0 * i`.

## Files and SHA256

- `00/0000000000` (945 bytes) `27f283bc6a6c74e4100f8b7fcba2cca97535f1740c8e0a9b78240b7a18473f8b`
- `geon-info.txt` (106 bytes) `fdfd0a6a76c0c43213be4f44f372d78b70f73e2c257c7559de5081069a5912c3`
- `index.qar` (118 bytes) `ad5f3440f42349bfffd4bd462a7c4a84b8187787f1fcd023d4d8ded7fb0ed8f7`
- `index.qar.idx` (254 bytes) `417fe92202f6c55423c48b7833da3e7f596a221c685391e4f7b20812bbb3e553`
- `index.qar.v1` (120 bytes) `e91e5080f1f3a61e6b12e53496f318e7a60b40581cf5e3d157fac9b0a440314d`
- `index.qar.v2` (74 bytes) `2a0912e4e0d7379fae5d145d9009ac4428f9bc8fe7ee9aae921dbb1789043430`
