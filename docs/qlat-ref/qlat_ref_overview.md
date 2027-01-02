# `qlat_ref` — Pure-NumPy Reference Package

Source: `qlat-ref/qlat_ref/`

> **Note:** Update this document when updating the source tree.

## Outline

1. [Purpose](#purpose)
2. [Single-node and no-MPI policy](#single-node-and-no-mpi-policy)
3. [Module Layout](#module-layout)
4. [Streaming QAR and field-archive IO](#streaming-qar-and-field-archive-io)
5. [The Array Bridge](#the-array-bridge)
6. [qlat Compatibility Contract](#qlat-compatibility-contract)
7. [Known Deviations from qlat](#known-deviations-from-qlat)
8. [Self-Checks](#self-checks)

---

## Purpose

`qlat_ref` is a pure-NumPy reference implementation of the parts of `qlat`
that need an independent cross-check: the lattice geometry and coordinates,
the colour-matrix algebra, the gauge field types, gauge fixing, the gauge
action, gauge smearing, Wilson flow and the RNG.  It is **not** a performance
target and it is **not**
distributed over MPI: every quantity is computed on the whole lattice in one
process, with NumPy array operations.

The package depends only on `numpy`.  Its runtime modules and committed test
modules never import `qlat` or `qlat_utils`, so it can be installed and imported
without the C++/Cython build, and its own test suite is strictly qlat-free.  The
cross-checks against a live `qlat` are the other package's job: they live in
`qlat/tests/` and depend on `qlat_ref` as a check-time dependency.  (The
developer-only fixture generators `tests/data/make-*.py` may import `qlat`: they
regenerate the committed C++ reference vectors and are not part of the suite,
runtime dependencies or test dependencies.)

## Single-node and no-MPI policy

`qlat_ref` runs in one process.  Its runtime modules and committed test modules
import neither `mpi4py` nor `qlat`/`qlat_utils`; the runtime needs only `numpy`.
No runtime or test code initializes an MPI communicator, requires a rank count,
or performs collective communication.  The developer-only fixture generators
`tests/data/make-*.py` may import `qlat` (see [Purpose](#purpose)); they are not
runtime or test dependencies.  pytest's xdist workers are independent
test-runner processes, not MPI ranks.

`Geometry` enforces the policy at construction: the three-argument forms require
`size_node == [1, 1, 1, 1]` and a zero node id/coordinate and raise `ValueError`
for multi-node metadata (see [Geometry](qlat_types.md#geometry)).

The MPI-shaped APIs that remain are serial identity, copy, local-reduction or
no-op operations:

| Surface | Single-process behavior |
|---|---|
| `Field.glb_sum`, `Field.glb_max`, `Field.glb_min`, `Field.glb_sum_tslice`; `SelectedField.glb_sum_tslice` | Local NumPy reduction; returns a `SelectedPoints` container as in qlat. |
| `FieldColorMatrix.glb_sum`, `FieldRealD.glb_sum` | Plain NumPy sum over sites: `FieldColorMatrix` returns `(multiplicity, NC, NC)`, `FieldRealD` returns `(multiplicity,)`. |
| `LatData.bcast`, `LatData.glb_sum_in_place`, `LatData.glb_sum` | `bcast` returns `self` (`root` is accepted, ignored and not validated); `glb_sum_in_place` returns `self`; `glb_sum` returns a separate copy. |
| `PointsSelection.bcast`, `PointsSelection.bcast_via_ld` | Both return `self` and ignore `root`. |
| `PointsSelection.hash_sha256` | Local SHA-256; for local/full selections it hashes the one-element allgather-shaped value, with no exchange. |
| `Field.refresh_expanded`, `Field.refresh_expanded_1`; `CommPlan`, `CommMarks` | Local periodic halo fill; plan marks do not trigger any exchange. |
| `gm_hamilton_node`, `gf_hamilton_node` | Full-lattice Hamiltonian terms as Python floats; the HMC drivers call neither `glb_sum_double` nor broadcast the accept flag, and `metropolis_accept` returns `(flag, accept_prob)` directly. |

Field archive IO uses node grids only as a serial file layout:
`Field.save`/`load` with `new_size_node` or a `ShuffledFieldsReader`/
`ShuffledFieldsWriter`, plus `open_fields`/`save_fields`/`load_fields`, split
or reassemble whole-lattice data across virtual-node records in this one
process, with no MPI rank or node-count restriction beyond the ordinary
grid-validity checks.  Compressed-eigen `load`/`save` likewise read and write
all metadata node files serially with no rank/node-id constraint, and
`eigen_system_repartition` remaps any valid target node grid in one process.
The "distributed" wording in source docstrings means these virtual directories,
not MPI distribution.  The `shuffle_field` family is intentionally restricted:
only `(1, 1, 1, 1)` is implemented; any other virtual node grid raises
`NotImplementedError`.  `FieldSelection.ranks` and
`PointsSelection.points_dist_type` are stored serial metadata; they do not
assign MPI ranks or trigger communication.

Exactly six public methods accept qlat's `is_sync_node` keyword:
`PointsSelection.save`, `PointsSelection.load`, `SelectedPoints.to_bytes`,
`SelectedPoints.from_bytes`, `SelectedPoints.save` and `SelectedPoints.load`.
They accept and ignore the flag, always perform local file/string IO, and never
synchronize nodes or broadcast.  `PointsSelection.save_str`/`load_str` and
`LatData.save`/`LatData.load` are likewise local-only, unlike qlat's rank-0 or
collective paths for those operations; `LatData.save_node`/`load_node` and
`save_str`/`load_str` are local-only in both packages.

The MPI lifecycle, rank, collective and synchronization surface of `qlat` and
`qlat_utils` is deliberately absent rather than stubbed:

| Deliberately absent | Names and notes |
|---|---|
| MPI lifecycle and communicators | `begin_with_mpi`, `end_with_mpi`, root `begin`/`end`/`is_initialized`, and communicator getters such as `get_mpi_comm`, `get_comm`, `get_collective_comm` |
| Rank and node topology | `get_id_node`, `get_num_node`, `get_coor_node`, `get_size_node` |
| Root collectives and barrier | root `glb_sum*` (e.g. `glb_sum`, `glb_sum_long`, `glb_sum_double`, `glb_sum_np`, `glb_sum_lat_data`) and `bcast_*` (e.g. `bcast_long`, `bcast_double`, `bcast_py`, `bcast_lat_data`), plus `sync_node` |
| Selected points | `SelectedPoints.bcast` is absent (qlat has it); `Field`/`SelectedField` have no `bcast` in either package, and the `PointsSelection` bcast methods are listed above |
| QAR/QFile layer | `QFile`, `QarFile`, qlat-utils' node-0 `*_info` wrappers (e.g. `qar_create_info`, `qar_extract_info`) and `*_sync_node` wrappers (e.g. `does_file_exist_qar_sync_node`); the serial `qlat_ref.qar` streaming reader/writer and byte parser/builder are present (see [Streaming QAR and field-archive IO](#streaming-qar-and-field-archive-io)) |
| Filesystem sync wrappers | qlat-utils helpers such as `does_file_exist_sync_node`, `qmkdir_sync_node`, `qremove_all_sync_node` |
| Archive check/repair and writer registry | `properly_truncate_fields`, `truncate_fields`, `check_fields`, `show_all_shuffled_fields_writer`, `ShuffledBitSet` |

These omissions are intentional: the package's contract is single-process
semantics, not full MPI parity.  Unimplemented `qlat` methods are absent rather
than stubbed (item 5 under
[Known Deviations from qlat](#known-deviations-from-qlat)).

## Module Layout

The implementation is split by topic.  The dependency order is acyclic:

```
base.py          Coordinate, Geometry, NC          (no internal deps)
mat.py           ColorMatrix, matrix helpers       (base)
rng.py           RngState                          (no internal deps)
compressed_eigen.py  compressed-eigen archives    (base)
data_type.py     DataType, get_dtype               (no internal deps)
qar.py           QAR archive/index IO              (no internal deps)
lat_data.py      LatData/LatDim `.lat` codec       (data_type)
field_io.py      Field/SelectedField/selection IO  (base, data_type, lat_data, qar)
field.py         FieldColorMatrix, GaugeField,     (base, data_type, field_io, mat)
                 GaugeTransform, GaugeMomentum,
                 FieldRealD
field_utils.py   FFT and field-shuffle helpers     (base, data_type, field_io)
observables.py   functionals, divergences          (base, field, mat)
gauge_fixing.py  fix_gauge, fix_landau/coulomb     (base, field, mat, observables)
gauge_action.py  GaugeAction, action value         (mat)
hmc.py           HMC building blocks               (base, field, gauge_action, mat)
hmc_utils.py     the trajectory drivers            (field, hmc)
smear.py         SU(3) projection, APE, HYP        (base, field, mat, observables)
wilson_flow.py   flow step, stout, energy density  (base, field, hmc, mat, observables)
wilson_flow_utils.py  the in-place flow driver     (field, hmc, hmc_utils, observables, wilson_flow)
cgfhmc.py        Canonical Gauge-Fixed HMC         (base, field, gauge_fixing, hmc, hmc_utils)
gauge.py         the historical gauge-only facade   (base, mat, field, rng, observables, gauge_fixing, gauge_action)
__init__.py      the public names of every topic module
tests.py         historical shim: `python3 -m qlat_ref.tests`
```

| Module | Contents |
|---|---|
| `qlat_ref.base` | `Coordinate`, `Geometry`, `NC`, `get_dirs`, `get_total_site` |
| `qlat_ref.mat` | `ColorMatrix`, `get_matrix_adjoint`, `get_traceless_antihermitian_part`, `get_su3_exp`, `get_unitarized`, `get_unitarity_error`, `check_unitarity`, `get_random_su3_field` |
| `qlat_ref.data_type` | `DataType`, `get_dtype` |
| `qlat_ref.lat_data` | `LatData`, `LatDim`, `lat_dim_number`, `load_lat_data`, `save_lat_data` |
| `qlat_ref.qar` | `QAR_FORMAT_LINE`, `QAR_INDEX_FORMAT_LINE`, `QAR_MULTI_VOL_MAX_SIZE_DEFAULT`, `QarFormatError`, `QarSegment`, `QarSegmentInfo`, `QarIndexEntry`, `QarPayloadFile`, `QarReader`, `QarWriter`, `parse_qar_bytes`, `build_qar`, `parse_qar_index`, `build_qar_index`, `read_qar`, `write_qar`, `read_qar_index`, `write_qar_index`, `get_qar_multi_vol_max_size`, `set_qar_multi_vol_max_size` |
| `qlat_ref.compressed_eigen` | `CompressedEigenSystemData`, `check_compressed_eigen_vectors`, `eigen_system_repartition` |
| `qlat_ref.field` | `FieldColorMatrix`, `FieldRealD`, `GaugeField`, `GaugeTransform`, `GaugeMomentum`, `get_array_from_field`, `get_field_from_array`, `apply_gauge_transform`, `apply_gauge_transform_to_momentum`, `get_staple_sum`, `get_local_gauge_gradient`, `get_unit_gauge_field`, `get_random_gauge_field`, `get_random_gauge_transform`, `gm_apply_gauge_transformation` |
| `qlat_ref.field_io` | `Field`, `SelectedField`, `SelectedPoints`, `FieldSelection`, `PointsSelection`, `ShuffledFieldsReader`, `ShuffledFieldsWriter`, `open_fields`, `save_fields`, `load_fields`, `fields_build_index`, `fields_has_duplicates`, `list_fields`, `get_psel_single`, `get_psel_tslice`, `is_matching_fsel`, `lat_data_from_points_selection`, `points_selection_from_lat_data`, `load_points_selection`, `save_points_selection`, and the CPS/Grid propagator helpers |
| `qlat_ref.field_utils` | `CommMarks`, `CommPlan`, `FastFourierTransform`, `field_char_shift`, `field_shift`, `shuffle_field`, `shuffle_field_back`, `shuffle_field_char`, `shuffle_field_char_back`, `mk_fft`, `mk_left_expanded_field`, `mk_phase_field`, `make_field_expand_comm_plan`, `set_marks_field_all` |
| `qlat_ref.observables` | `get_link_array`, `get_site_array`, `get_gauge_functional`, `get_gauge_divergence`, `get_coulomb_functional_list`, `get_coulomb_divergence_list`, `get_divergence_from_gradient`, `get_unitarity_error_typed` |
| `qlat_ref.gauge_fixing` | `fix_gauge`, `fix_landau_gauge`, `fix_coulomb_gauge`, `_fix_gauge` |
| `qlat_ref.gauge_action` | `GaugeAction`, `get_gauge_action` |
| `qlat_ref.rng` | `RngState` |
| `qlat_ref.hmc` | `set_rand_gauge_momentum`, `gm_hamilton_node`, `gf_hamilton_node`, `set_gm_force`, `set_gm_force_dual`, `gf_evolve`, `gf_evolve_dual`, `gm_apply_gauge_transformation` |
| `qlat_ref.hmc_utils` | `metropolis_accept`, `gm_evolve_fg_pure_gauge`, `run_hmc_evolve_pure_gauge`, `run_hmc_pure_gauge` |
| `qlat_ref.smear` | `gf_su_projection`, `gf_ape_smear`, `gf_ape_smear_spatial`, `gf_hyp_smear` |
| `qlat_ref.wilson_flow` | `gf_stout_smear`, `gf_wilson_flow_step`, `gf_energy_density`, `gf_energy_density_field` |
| `qlat_ref.wilson_flow_utils` | `gf_wilson_flow` |
| `qlat_ref.cgfhmc` | `k_vectors`, `k_squared`, `resolve_k_cut`, `regularize_c_field`, `generate_c_field`, `c_field_from_file`, `partial_refresh_momentum_mode`, `run_hmc_cgfhmc_pure_gauge` |
| `qlat_ref.gauge` | the historical gauge-only facade: the field types, observable, gauge-fixing and gauge-action names, the RNG, the array helpers and the compatibility wrappers whose `dirs` arguments have defaults (it does not re-export the HMC, smearing or Wilson-flow functions; use the top level or the topic module for those) |

`import qlat_ref` re-exports the names of every topic module, and also binds the
modules themselves, so `qr.GaugeField(...)` and `qr.hmc.set_gm_force(...)` both
work.  `qlat_ref.gauge` remains the gauge-only facade and keeps the historical
one-argument accessor calls, so both
`import qlat_ref as qr; qr.GaugeField(...)` and
`from qlat_ref import gauge as g; g.GaugeField(...)` work.

## Streaming QAR and field-archive IO

The on-disk QAR and shuffled-field-archive formats are unchanged and remain
qlat-compatible.  `qlat_ref` processes them serially in one process, using the
same QAR layer for standalone QAR files and for a field archive's
`index.qar`.  Every volume is contiguous on disk (`<path>`, `<path>.v1`, ...);
node grids in a field archive are virtual file layouts, not MPI ranks.

### QAR reader and writer

`qlat_ref.qar` (re-exported at the top level) provides a streaming core:

| API | Behavior |
|---|---|
| `QAR_MULTI_VOL_MAX_SIZE_DEFAULT` | 500,000,000,000-byte default rotation threshold. |
| `get_qar_multi_vol_max_size()`, `set_qar_multi_vol_max_size(size=None)` | Read/set the process-wide threshold; `None` restores the default.  See [rotation and configuration](#multi-volume-rotation-and-configuration). |
| `QarSegmentInfo` | Frozen segment metadata: volume, archive-order entry index, name, absolute per-volume offsets, and name/info/data lengths; `to_index_entry()` converts it to a `QarIndexEntry`. |
| `QarReader(path, *, use_index=True)`, `read_qar(path, use_index=True)` | Streaming reader; `read_qar` returns a `QarReader`. |
| `QarPayloadFile(path, offset, length)` | Bounded, seekable raw binary view of one payload, with seeks restricted to `[0, data_len)`; it owns its file handle. |
| `QarWriter(path, *, max_volume_size=None, with_index=True)`, `write_qar(path, segments, *, with_index=True, max_volume_size=None)` | Streaming multi-volume writer; `write_qar` wraps an iterable of `QarSegment`. |
| `QarSegment`, `QarFormatError`, `QarIndexEntry`, `parse_qar_bytes`, `build_qar`, `parse_qar_index`, `build_qar_index`, `read_qar_index`, `write_qar_index` | Existing byte-level and parsed segment/index helpers, retained. |

`QarReader` and `QarWriter` are context managers.  Opening a reader scans only
segment headers (names, lengths and offsets); it seeks over info and payloads
and validates a companion `.idx` incrementally when `use_index` is true.  The
reader is sequence-like (`len`, indexing, iteration and `iter_segments` yield
`QarSegmentInfo` metadata in archive order), with `has`, `info` and `infos`
lookup.  Duplicate names are allowed: `info` and the read methods select the
first archive-order match, while `infos` returns all matches.  Segment selectors
accept a `QarSegmentInfo` from the same archive, a name, or an archive-order
integer.  Info and payload bytes are read only through explicit methods:
`read_info`, `read_payload` (with an optional `max_bytes` guard), `open_payload`
(a `QarPayloadFile`), `iter_payload_chunks` (1 MiB chunks by default),
`copy_payload_to`, and `read_segment`.  `read_qar` returns this reader; reading a
whole archive into segment lists is no longer implicit.

`QarWriter` writes each segment immediately with `write_segment` (`QarSegment`
or name/info/payload), `write_segment_from_file` (a binary file object;
`data_len` defaults to the remaining seekable size) or
`write_segment_from_chunks` (a chunk iterable with mandatory `data_len`).  Only
per-segment metadata is retained for the index.  `flush()` writes the companion
`.idx` when `with_index` is true; `close()` flushes and closes.  The writer owns
the archive set at `path`: opening removes existing `.vN` companions and the
`.idx`, and recreates the base immediately with the format line.  `write_qar`
iterates its segment iterable once, so generators are accepted.  A failed write
makes the writer unusable; `close()` then removes any companion index and
leaves the partially written archive for inspection or deletion.

### Multi-volume rotation and configuration

Before each segment, `QarWriter` compares the current volume's size (the format
line, headers and payloads already written) plus the next payload length with
the threshold.  If the current volume already holds a segment and the sum
exceeds the threshold, it opens the next contiguous `.vN` volume before writing.
Headers of the incoming segment are not part of the comparison; a segment is
never split, so one oversized segment may take its volume above the limit.  The
first segment stays on the non-empty base file, even when it is oversized, in
both `qlat_ref` and `qlat_utils`; their generated indexes begin at volume 0.
The readers still accept the historical `qlat_utils` header-only-base plus
`.v1` shape (and an index beginning at volume 1).  With `with_index=False` no
`.idx` is left behind.

The rotation threshold is process-wide and is snapshotted by a writer when
`max_volume_size` is omitted.  `set_qar_multi_vol_max_size` accepts positive
integers only: it rejects booleans and non-integers with `TypeError` and zero or
negative values with `ValueError`.  `set_qar_multi_vol_max_size(None)` restores
the fixed 500 GB default.  `qlat_ref` never reads the
`q_qar_multi_vol_max_size` environment variable.  This is deliberate:
`qlat_utils` reads that variable for its default and accepts zero or negative
thresholds as "no splitting", so its `None` reset is environment-aware.

The reader requires the volume set to be contiguous: a missing companion is a
`QarFormatError`, as are malformed headers, trailing bytes and a malformed or
stale `.idx`.  With `use_index=True` and `<path>.idx` present, every index entry
is checked against the scanned metadata (entry number, offset, name and
lengths); wrong, duplicate or out-of-order entry numbers are rejected, as are
duplicate entries and duplicate references to one segment.  Index order and
coverage are not required: an index may start at a later volume, and segments
not covered by it remain listed.  `use_index=False` ignores only the companion
index, not the archive-body checks.  `write_qar` and `QarWriter` auto-split by
`max_volume_size` (defaulting to the process-wide threshold), and the generated
index has one entry per segment with per-volume offsets.

### Field-archive streaming

`ShuffledFieldsWriter` and `ShuffledFieldsReader` use the same directory and
record format (see [field archive](../qlat/formats/field-archive.md)).  A fresh
writer creates `geon-info.txt`, the numbered node directories and empty node
files immediately; records are appended directly to the per-node streams as
they are saved, with only offsets and sizes retained for the index.  The node
files remain plain, append-only qlat-compatible streams and are never split.
`flush()` and `close()` rebuild `index.qar` (and its `.idx`) through `QarWriter`,
so the field index can itself span QAR volumes.

Opening a reader scans node record headers only, seeking over payloads; it reads
`index.qar` through `QarReader(..., use_index=False)`, using the index for
archive order when available and falling back to scan order when the index is
absent or unreadable.  `has_duplicates()` is metadata-only.  Loading a field
reads and CRC-checks only that field's per-node records; other fields' payloads
are never read.  CRC failure therefore appears when the affected field is
loaded, not when the archive is opened, and it leaves the other fields usable.
`entry()` is the explicit per-field compatibility helper that materializes the
raw record dictionaries for one named field.

Appending scans the node headers, truncates every node stream to their common
complete-record prefix (the record must be complete and agree in name, sparsity,
lattice size and node grid across all nodes), drops the tail from all node files,
and writes the new records; it does not read existing payloads.  A
`fields_build_index` call is index-only: it rebuilds `index.qar`/`index.qar.idx`
from header scans and leaves the node streams byte-for-byte unchanged, even when
a payload CRC is bad, and preserves duplicate-name records.  See
[Field-archive streaming](../qlat/formats/field-archive.md#streaming-io-in-qlat-ref).

## The Array Bridge

The colour-matrix field types store their data in one C-contiguous NumPy
array

```
(local_volume, multiplicity, NC, NC)        dtype = complex128
```

with the **flat local site index** on axis 0.  `np.asarray(field)` returns a
**zero-copy view** of that buffer, so

```python
np.asarray(gf)[site, mu] = something      # writes through to the field
```

and a plain array can be handed to any function that accepts a field.  This is
the documented bridge between the types and plain NumPy, and it is what makes
the gauge-fixing reference usable on both.

`FieldRealD` (the real-double field returned by `gf_energy_density_field`)
uses the same site-major convention with a two-axis buffer
`(local_volume, multiplicity)` and `dtype = float64` (default multiplicity
1); `np.asarray(field)` is again a zero-copy view.

The lattice axes are **not** part of the buffer.  To move between the buffer
and the `(Nt, Nx, Ny, Nz, ...)` convention used by the examples,

```python
from qlat_ref.field import get_array_from_field, get_field_from_array

U = get_array_from_field(gf)      # (4, Nt, Nx, Ny, Nz, NC, NC)
gf = get_field_from_array(U, geo)
```

The conversion is `np.moveaxis(arr, 0, -3).reshape(local_volume, 4, NC, NC,
order='F')` and back, i.e. the first coordinate varies fastest and the lattice
directions come *after* the site in the buffer.

## qlat Compatibility Contract

For every shared name the rule is: **same name, same positional arguments,
same defaults, same return convention** as `qlat`.  Two modules of `qlat`'s own
test suite (`qlat/tests/`) assert it mechanically against a live `qlat`, and
they depend on `qlat_ref` as a *check-time* dependency — the run-time direction
is unchanged (`qlat_ref` needs `numpy` only, `qlat` never imports `qlat_ref`):

- `qlat/tests/test_ref_interface_parity.py` is the cheap half: it compares
  names and `inspect.signature` for the functions, checks the type members
  through an explicit table, and enforces the subset rule (every public name is
  either shared with `qlat` or a registered extra with a justification).
- `qlat/tests/test_ref_parity.py` is the numerical half: it compares the
  results of every deterministic operation.

Living on the `qlat` side is what keeps `qlat_ref` qlat-free: the parity
modules treat `qlat_ref` as an unconditional test-time dependency (a missing
package is a collection error, not a skip), instead of `qlat-ref`'s own suite
importing `qlat`.  The current shared-function registry includes
`check_compressed_eigen_vectors` alongside the existing compressed-eigen
entries.

| Name | Signature (identical to `qlat`) |
|---|---|
| `fix_gauge` | `(gf, dirs, max_iter=10000, eps=1e-10, alpha=0.1, verbose=False, check_every=10)` |
| `fix_landau_gauge` | `(gf, max_iter=10000, eps=1e-10, alpha=0.1, verbose=False, check_every=10)` |
| `fix_coulomb_gauge` | `(gf, max_iter=10000, eps=1e-10, alpha=0.1, verbose=False, check_every=10)` |
| `get_gauge_functional` | `(gf, dirs)` |
| `get_gauge_divergence` | `(gf, dirs)` |
| `get_unitarity_error` | `(gf)` (array bridge; strict form: `observables.get_unitarity_error_typed(gf)`) |
| `GaugeAction` | `(beta, c1=0.0)`, with **methods** `beta()` and `c1()` |
| `GaugeField` | `(geo=None, multiplicity=4)`, `set_rand(rng, sigma=0.5, n_step=1)` |
| `GaugeTransform` | `(geo=None, multiplicity=1)`, `set_rand(rng, sigma=0.5, n_step=1)` |
| `GaugeMomentum` | `(geo=None)`, `set_rand(rng, sigma=1.0)` |
| `set_rand_gauge_momentum` | `(gm, sigma, rng)` |
| `gm_hamilton_node` | `(gm)` |
| `gf_hamilton_node` | `(gf, ga)` |
| `set_gm_force` | `(gm_force, gf, ga)` |
| `set_gm_force_dual` | `(gm_force_dual, gf, gm_force)` |
| `gf_evolve` | `(gf, gm, step_size)` |
| `gf_evolve_dual` | `(gf, gm_dual, step_size)` |
| `gm_apply_gauge_transformation` | `(gm, gt, is_dagger=False)` |
| `metropolis_accept` | `(delta_h, traj, rs)` |
| `gm_evolve_fg_pure_gauge` | `(gm, gf_init, ga, fg_dt, dt)` |
| `run_hmc_evolve_pure_gauge` | `(gm, gf, ga, n_step, md_time=1.0)` |
| `run_hmc_pure_gauge` | `(gf, ga, traj, rs, *, is_reverse_test=False, n_step=6, md_time=1.0, is_always_accept=False)` |
| `gf_su_projection` | `(gf, tolerance=1.0e-8)` |
| `gf_ape_smear` | `(gf, alpha, num_step=1)` |
| `gf_ape_smear_spatial` | `(gf, alpha, num_step=1)` |
| `gf_hyp_smear` | `(gf, alpha1, alpha2, alpha3, num_step=1)` |
| `gf_stout_smear` | `(gf, step_size, num_step=1)` |
| `gf_wilson_flow_step` | `(gf, epsilon, *, c1=0.0, wilson_flow_integrator_type=None)` |
| `gf_energy_density` | `(gf)` |
| `gf_energy_density_field` | `(gf)` |
| `gf_wilson_flow` | `(gf, flow_time, steps, *, c1=0.0, existing_flow_time=0.0, wilson_flow_integrator_type=None)` |

The `*` algebra follows qlat exactly:

- `gt * gf` transforms a gauge field with `U_mu(x) -> gt(x) U_mu(x) gt(x+mu)^dag`;
- `gt * gt` composes as `t = t1 * t0` (the right operand acts first);
- `gt * gm` acts on a momentum at the **same** site, with no `x + mu` shift;
- `gt.inv()` is the site-wise adjoint.

Deterministic operations reproduce the C++ results to machine precision:
`set_rand` for all three field types, `unitarize`, `plaq`, `link_trace`, the
`gt *` products, the gauge-action value, the gauge-fixing fields, and the
NERSC `.lat` files in both directions, as well as the smearing functions,
stout smearing, the Wilson-flow step and driver, and the energy density.

## Known Deviations from qlat

Everything below is deliberate and is checked rather than skipped: the shared
Python API behavioural deviations are registered in `DEVIATIONS` in
`qlat/tests/test_ref_interface_parity.py` (and, where they affect values, in
`qlat/tests/test_ref_parity.py`), while items 3 and 9 record an agreement and
a return-type difference that are not entries in that dictionary.  Item 2 and
items 10–14 describe file-format policies: they are also not entries in
`DEVIATIONS`, which covers the shared Python API, but are pinned by
qlat-ref's format and streaming tests
(`qlat-ref/tests/test_field_io_format.py`, `test_field_archive_streaming.py`,
`test_lat_data.py`, `test_qar_format.py`, `test_qar_streaming.py` and
`test_compressed_eigen_format.py`) and, on the `qlat` side, by the format
pages linked below.  There is **no** Coulomb direction-set deviation: both
packages fix the spatial directions `(0, 1, 2)`.

1. **`info` carries one extra key.**  The fixing dictionary contains every key
   `qlat` provides plus `dirs`, the tuple of link directions that was actually
   used.  This is a superset, never a substitution.
2. **Corrupt files raise instead of warning.**  On a header checksum mismatch
   (`CHECKSUM`, or NERSC `CRC32HASH`) `qlat` prints a warning and continues;
   `qlat_ref` raises (`OSError` for NERSC, `ValueError` for CPS), because
   silently accepting corrupt data defeats the purpose of a reference.  Item
   10 gives the required-key and error/target-state details.
3. **A default `Geometry()` is empty but safe, in both packages.**  It used to
   be a deviation: `q.Geometry().spatial_volume` raised `SIGFPE` (an integer
   divide-by-zero that killed the interpreter) while `qlat_ref` returned `0`.
   qlat now guards its zero-extent divisions (qlat-issue-9, FIXED), so both
   packages give the same empty-but-safe values: `num_node == 0`,
   `is_only_local == False`, `size_node == [0, 0, 0, 0]`, and
   `total_volume`/`spatial_volume`/`local_volume`/`local_volume_expanded` all
   `0`.  `coordinate_from_index`/`g_coordinate_from_index` return the zero
   coordinate and `xg_arr()` has shape `(0, 4)` instead of raising.  This is no
   longer a deviation;
   `qlat/tests/test_ref_parity.py::TestEmptyGeometryParity` pins the agreement
   against a live qlat.
4. **No MPI.**  `qlat_ref` is single-process: `_node` quantities are global,
   `glb_sum` is an identity in the sense that the local sum is the global sum.
   The three-argument `Geometry` forms reject multi-node metadata with
   `ValueError` (see [Geometry](qlat_types.md#geometry)).  There is no MPI
   communication or root/lifecycle broadcast helper; some identity `bcast`
   methods exist, while `SelectedPoints.bcast` is absent (see
   [Single-node and no-MPI policy](#single-node-and-no-mpi-policy)).  The types
   are thin NumPy wrappers, so there is no Cython object identity either.
5. **Unimplemented `qlat` methods are absent, not stubbed.**  The reference
   implements a subset and does not pretend otherwise.
6. **Logging is silent by default.**  `qlat` prints one progress line per HMC
   trajectory and one line per Wilson-flow sub-step through `displayln_info`;
   the reference sets the private `qlat_ref.hmc_utils._VERBOSE` switch
   instead.  It is a logging switch only: no value, no RNG draw and no field
   update depends on it.
7. **Plain-array input extension for smearing and Wilson flow.**  The nine
   smearing/Wilson-flow functions also accept a plain
   `(4, L0, L1, L2, L3, NC, NC)` link array in addition to a `GaugeField`
   (qlat's bindings require the field type); the values agree to machine
   precision.  This is the same array bridge the observables and gauge fixing
   use.
8. **Projection non-convergence raises `RuntimeError`.**  `gf_su_projection`
   and `GaugeField.su_projection` raise `RuntimeError` when a link does not
   converge within the 10000-sweep cap; qlat's C++ implementation fires a
   `qassert`.  The tolerance is the trace-gain threshold in both packages.
9. **`FieldRealD.glb_sum` returns a NumPy array.**  It returns the
   `(multiplicity,)` sum over sites, whereas qlat returns a one-point
   generic `qlat.SelectedPoints` with `DataType.RealD` (qlat has no generated
   `SelectedPointsRealD` class);
   `qlat_ref` has no selected-points types.  Reference field
   `copy(is_copying_data=False)` now allocates an independent fresh zeroed
   array like qlat.
10. **The NERSC and CPS readers are strict and validate before mutating the
    receiver.**  The reference requires the same keys for a successful load
    but reports missing/invalid ones explicitly: NERSC needs `DATATYPE`
    (`4D_SU3_GAUGE` or `4D_SU3_GAUGE_3x3`) and `FLOATING_POINT` (`IEEE64BIG`
    or `IEEE64LITTLE`); CPS needs `DIMENSION_i`, `CHECKSUM`, `FLOATING_POINT`,
    and `DATA_PER_SITE == 18`.  It parses dimensions as complete integer
    tokens (CPS checks a decimal-integer pattern, NERSC uses Python `int`),
    whereas qlat uses `reads` numeric-prefix parsing and accepts `2junk` or
    `2.0` as 2.  A missing path and a file whose total size is below the
    declared payload byte count (the usual header-only case) return 0 and
    clear the target in both.  If the total size is large enough but the
    payload read from the header is short, `qlat_ref` raises (`OSError` for
    NERSC, `ValueError` for CPS) and leaves the target unchanged; qlat seeks
    to `file_size - payload_bytes`, so it can load shifted bytes from EOF (a
    checksum/CRC warning can expose the damage, but not always).  `qlat_ref`
    ignores bytes after the declared payload;
    qlat's EOF-relative read shifts the loaded data, generally with a warning.
    A checksum mismatch is an `OSError` for NERSC and a `ValueError` for CPS
    in `qlat_ref`, while qlat emits `qwarn` and continues; NERSC
    `CHECKSUM`/`CRC32HASH` are optional, CPS `CHECKSUM` is required.  qlat's
    NERSC loader clears its receiver before reading, so failed NERSC loads
    leave it empty; its CPS loader validates the header before assigning and
    preserves the receiver on error paths, like `qlat_ref` for both formats.
    `qlat_ref` validates first and clears only on the return-0 paths.  An
    empty/headerless NERSC file is an `OSError` in `qlat_ref` but a
    `ValueError` in qlat (from its assertions/geometry checks); a directory or
    a headerless CPS file is a `ValueError` in both.  qlat's checksum warnings
    have no counterpart because `qlat_ref` raises.  Present CRC tokens require
    exactly eight hex digits in both (case-insensitive, surrounding whitespace
    allowed, no `0x` or trailing text, legacy unpadded values rejected):
    `qlat`'s strict `read_crc32` now matches `qlat_ref`, so this is a shared
    rule.  See the [NERSC](../qlat/formats/gauge-nersc.md) and
    [CPS](../qlat/formats/gauge-cps-transform.md) format pages.
11. **Field archives apply strict tail checks on open/read; append handling
    differs.**  A truncated payload tail remains listed; loading the affected
    record raises `ValueError` (`truncated archive data` in `qlat_ref`) and a
    fresh qlat_ref target stays uninitialized.  Appending repairs the archive
    by discarding the incomplete tail.  A record header or partial tag cut off
    at EOF is tolerated by listing and removed by append.  qlat rejects a
    garbage tail on both open and append with `ValueError` (its failed
    `offset_start + pos == offset_end` agreement), while `qlat_ref`'s strict
    reader rejects it on open/list (`ValueError`, malformed archive tag).
    Opening `qlat_ref` for append instead tolerantly treats the junk as tail,
    truncates every node stream to the common complete-record prefix, and
    retains the complete records while dropping the garbage.  If a node's only
    record is truncated in its header, `qlat_ref`'s listing raises `ValueError`
    ("has no record on node") and qlat's per-node listing agreement rejects the
    same archive.  Only qlat exposes `truncate_fields` and
    `properly_truncate_fields`.  An **empty-sparse selection record** (no
    selected sites anywhere) is a shared edge case: both reject `Field.load`
    because no stored block size gives a multiplicity (qlat:
    `field_load: selected field record has no selected points; cannot
    determine multiplicity`; `qlat_ref`: `Field.load: archive sparse field
    record has no selected points; cannot determine multiplicity`).  Both
    `SelectedField.load` calls succeed with an empty selection: an initialized
    receiver with positive multiplicity keeps it (shape `(0, m)`); a receiver
    with no selection/multiplicity becomes an uninitialized empty
    `SelectedField` with the recovered empty selection, multiplicity 0, shape
    `(0, 0)`.  A receiver selection containing any selected site is rejected in
    both (collectively in qlat's MPI loader; `qlat_ref` is serial); qlat
    reports `field_load: selected field does not contain receiver selection`,
    qlat_ref reports `SelectedField.load:
    receiver selection does not match the archive sparse record`.  An empty
    receiver selection built on a different `total_site` is accepted by qlat
    (its empty branch checks only the selected-site count) but rejected by
    `qlat_ref` with `SelectedField.load: receiver selection total_site
    mismatch`; matching-geometry and nonempty-receiver cases agree, and no data
    are loaded.  The reference reader scans record headers at open and verifies
    a record's CRC only when that field is loaded; appending trims to the common
    complete prefix without payload reads, and `fields_build_index` is index-only
    (node streams stay unchanged, duplicate names are preserved).  See the
    [field archive](../qlat/formats/field-archive.md#streaming-io-in-qlat-ref) and
    [selected-field](../qlat/formats/selected-field.md) format pages.
12. **QAR IO is strict and streaming in `qlat_ref`; `qlat_utils` is tolerant
    and environment-configured.**  `qlat_utils` warns and skips trailing
    garbage (and provides `properly_truncate_qar_file`), stops volume discovery
    at the first gap, validates each companion-index entry against the actual
    segment metadata and filename and falls back to scanning from the last
    valid offset on a mismatch, takes its default rotation threshold from
    `q_qar_multi_vol_max_size`, accepts zero or negative thresholds as no
    splitting, and no longer emits a header-only base plus `.v1` for an
    oversized first segment (both writers keep that segment on the non-empty
    base, while legacy archives of that shape remain readable).  Volume cleanup
    on writes and `qar_extract(is_remove_qar_after=True)` removes canonical
    stale `.vN` companions across gaps.  `qlat_ref`
    raises `QarFormatError` for trailing garbage, a malformed header or index
    (when `use_index` is true), and a missing companion volume; it requires
    contiguous volumes and validates every present companion-index entry
    against the scanned metadata, including its entry number; wrong, duplicate
    or out-of-order entry numbers are rejected.  Index order and coverage are
    not constrained: uncovered records remain listed and an index starting at
    volume 1 is accepted, while duplicate entries and duplicate segment
    references are rejected.  `read_qar(..., use_index=False)` skips only the index check, not
    the archive-body checks.  `read_qar` returns a streaming `QarReader` whose
    open scans headers only and whose payload methods read explicitly;
    `write_qar` and `QarWriter` stream segments and auto-split by
    `max_volume_size` (defaulting to the process-wide threshold), removing stale
    `.vN` volume sets and `.idx` on open.  An oversized first segment stays on
    the non-empty base, and the reader accepts both that shape and the
    historical `qlat_utils` header-only-base shape.  The reference threshold accepts
    positive integers only, does not read `q_qar_multi_vol_max_size`, and
    `set_qar_multi_vol_max_size(None)` restores its fixed 500 GB default;
    `qlat_utils`'s reset uses its environment-aware default.  `qlat_ref` still
    has no `qfopen` parent/nested archive resolution.  See
    [Multi-volume rotation and configuration](#multi-volume-rotation-and-configuration)
    and the
    [QAR format page](../qlat-utils/formats/qar.md#reader-tolerance-and-qlat-ref-strictness).
13. **Compressed-eigen IO is stricter in `qlat_ref`.**  Both readers now
    require `s[0..4]`, `b[0..4]`, `nb[0..4]`, `neig`, `nkeep`,
    `nkeep_single`, `blocks` and `FP16_COEF_EXP_SHARE_FLOATS`, and report a
    missing required key explicitly (`qlat` prefixes the message with
    `malformed compressed-eigen metadata:`); a present blank/non-numeric
    required value is an invalid-integer error.  qlat still accepts a complete
    integer prefix (`2junk` and `2.0` read as 2); `qlat_ref` requires the whole
    token.  `qlat_ref` additionally requires `gs[0..3]` all present or all
    absent, and rejects all-zero/partial `gs`, non-positive or non-divisible
    `total_site`, and a zero total-node count; qlat treats an all-zero `gs`
    like a missing legacy grid and guesses it, while partial or non-positive
    grids are left to later volume/grid assertions.  Both use the same six
    candidate grids and the `node_site` fallback.  Present CRC tokens require
    exactly eight hex digits in both.  qlat's list ends when the key is absent,
    or at EOF with an empty value (zero characters after `crc32[i] = `, with no
    newline); an inline blank line or whitespace-only value reaches
    `read_crc32` and raises, and `qlat_ref` reports any blank or whitespace-only
    token as malformed.  The CRC zero-fill paths are unreachable for an
    accepted archive in both.  Neither loader validates the FP16 coefficient
    divisibility/group-size relation; that assertion runs only when decoding
    eigenvectors.  `qlat_ref` implements `eigen_system_repartition` as a serial
    raw-block rearrangement (no basis/coefficient decode or re-encode); for
    valid calls its bool return values match qlat (`False` after writing or
    when a separate destination exists, `True` for a same-grid in-place no-op
    or a `.tmp` source path).  The reference is stricter and transactional: it
    validates the full source archive (metadata, eigen-values, node files,
    sizes and CRCs) and the target geometry before writing, raises
    `FileNotFoundError`/`ValueError` cleanly, stages output in unique sibling
    temporary directories, and leaves the source intact on failure.  qlat
    instead returns `True` for a directory without `metadata.txt`, copies
    malformed eigen-values without validating them, uses fixed-name
    `-repartition-new.tmp`/`-repartition-old.tmp` directories, and can leave
    partial output; its helper fails collectively when the target node count is
    smaller than the MPI rank count, and invalid target grids can hit a C++
    assertion (surfaced as `ValueError`) or `SIGFPE`.  The reference is also
    serial and has no MPI rank/node-count constraint; it accepts any archive
    node grid, exposes read-only metadata and eigenvalue accessors that qlat's
    handle does not, implements a serial `check_compressed_eigen_vectors`
    node-CRC checker, and provides internal FP16 group decoder/inverse-map
    helpers with an explicit exponent; the qlat_ref format tests exercise the
    helpers and all-FP16 archive/repartition cases.  There is no public
    automatic on-save FP16 exponent selection or re-encoding, because qlat has
    no encoder and the format defines no canonical rule; its module docstring
    lists these API differences.  See the
    [compressed-eigen format page](../qlat/formats/compressed-eigen.md) for the
    repartition API, target-grid constraints, layout algorithm and return
    values.
14. **Legacy `PointsSelection` `.txt` is strict in both; qlat logs, qlat_ref
    is silent.**  `qlat_ref` validates the count and the first `n` rows with
    complete base-10 integer tokens, rejects malformed, short or non-integer
    rows, wrong row indices and out-of-range values with `ValueError`, ignores
    rows after the declared count, and accepts surrounding whitespace and
    trailing lines.  qlat's C++ reader now enforces strict count/row
    validation, including rejecting a binary `.lati` renamed to `.txt`, but
    it parses coordinates into a 64-bit `Long` and narrows them to the
    coordinate type without `qlat_ref`'s signed 32-bit range check.  qlat's
    `std::from_chars` token parser also rejects a leading `+` on the count,
    index and coordinate tokens, while `qlat_ref`'s signed-integer pattern
    accepts it.  qlat also emits `qwarn` messages on `.txt` save and load
    ("old format. Need to set total_site manually..."); `qlat_ref` is silent.
    See the [points-selection](../qlat/formats/points-selection.md) and
    [selected-field](../qlat/formats/selected-field.md) format pages.

The reasoning, the reproductions and the upstream status of every underlying
`qlat` defect are recorded in `tmp/qlat-ref-reorg/qlat-issues.md`.

## Self-Checks

The suite is **609 qlat-free tests in 22 test modules**, all run by default
(**0 skipped, 0 xfailed; 811 subtests**), and needs only `numpy`.  The 18
former slow multi-trajectory tests now run with reduced trajectory counts, and
`TestPackaging` resolves `meson.build` relative to the source tree and fails
hard if it is missing (no skip fallback).  It runs under **pytest +
pytest-xdist**, whose settings live in `qlat-ref/pyproject.toml`
(`[tool.pytest.ini_options]`), so the command needs no flags:

```bash
cd qlat-ref
python3 -m pytest                 # -n auto --maxprocesses=8 --dist loadfile
python3 -m pytest -n 0            # one interpreter (debugging)
```

pytest and pytest-xdist ship in the Nix environments (`qlat-py-pkgs`, hence the
default `qlat-env` and `result-py-local`/`qlat-jhub-env`) and remain a **test
extra** for pip installs (`pip install -e '.[test]'`), never a runtime
dependency: a plain `pip install .` still requires `numpy` only.  `--dist
loadfile` puts each test *file* on one worker — the file-per-worker setting the
other packages use — so a module's tests share one interpreter and the failures
stay grouped by file.  `qlat-ref` has no MPI and no process-global state of its
own.

Without the test extra the identical suite runs on the standard library alone:

```bash
cd qlat-ref
python3 -m unittest discover -s tests -t . -v     # serial
```

The 18 former slow multi-trajectory tests (5 in `tests/test_hmc_slow.py`, 13 in
`tests/test_cgfhmc_slow.py`) run by default with reduced trajectory counts;
there is no opt-in gate.  Run either module explicitly with:

```bash
cd qlat-ref
python3 -m pytest tests/test_hmc_slow.py -v
python3 -m pytest tests/test_cgfhmc_slow.py -v
```

`python -O` is supported as well: no test depends on a bare `assert`, and
`tests/test_rng.py::TestValidationSurvivesOptimization` re-runs the RNG
validation under `-O` to prove the checks survive.

In the current environment the default xdist run reports **609 passed, 811
subtests** in 42.24 s; serial mode (`python3 -m pytest -n 0` or `unittest
discover`) remains supported, with its timing not repeated in this pass.  The
Nix install check reports **609 passed, 811 subtests** in 40.53 s, the same
counts as the direct run.

Cross-checking against a live `qlat` now happens in `qlat`'s own suite —
`qlat/tests/test_ref_parity.py` and `qlat/tests/test_ref_interface_parity.py`,
which depend on `qlat_ref` at check time — so `qlat-ref` itself needs no `qlat`.

## Where to Read What

| Page | Contents |
|---|---|
| [`qlat_types.md`](qlat_types.md) | `Coordinate`, `Geometry`, `ColorMatrix`, the field types and the array bridge |
| [`qlat_gauge.md`](qlat_gauge.md) | Landau and Coulomb gauge fixing |
| [`qlat_observables.md`](qlat_observables.md) | functionals, divergences, Coulomb slices and unitarity |
| [`qlat_smear.md`](qlat_smear.md) | SU(3) projection, APE, spatial APE and HYP smearing |
| [`qlat_wilson_flow.md`](qlat_wilson_flow.md) | Wilson flow step, stout smearing, energy density, `FieldRealD` and the in-place driver |
| [`qlat_rng.md`](qlat_rng.md) | `RngState` and the reference vectors |
| [`qlat_hmc.md`](qlat_hmc.md) | the pure-gauge HMC: Hamiltonian, force, integrator and drivers |
| [`qlat_cgfhmc.md`](qlat_cgfhmc.md) | Canonical Gauge-Fixed HMC: gauge fixing per MD step and the mode-dependent partial momentum refresh |
