# Qlattice

`qlat` is the main library of the Qlattice project: a lattice QCD simulation
package written in C++17 and Cython, driven from Python and parallelised with
MPI.

```python
import qlat as q

q.begin_with_mpi()
rs = q.RngState("seed")
geo = q.Geometry(q.Coordinate([4, 4, 4, 8]))
gf = q.GaugeField(geo)
gf.set_rand(rs.split("gf"), sigma=0.3, n_step=2)
ga = q.GaugeAction(2.13, -0.331)
for traj in range(10):
  q.run_hmc_pure_gauge(gf, ga, traj, rs.split("hmc"))
q.end_with_mpi()
```

It builds on [`qlat-utils`](../qlat-utils) (coordinates, RNG, timers, the QAR
file format, caches, `LatData`, jackknife and fit utilities) and re-exports all
of it, so `import qlat as q` is the usual single entry point.  The module
groups are:

- **geometry and fields** — `Coordinate`, `Geometry`, `SelectedField` /
  `SelectedPoints`, the gauge / fermion / matrix field types, field selection,
  smearing and truncation (`docs/qlat/qlat_geometry.md`,
  `docs/qlat/qlat_field_base.md`, `docs/qlat/qlat_field_types.md`);
- **HMC** — `GaugeAction`, `run_hmc_pure_gauge`, the force-gradient and
  stout-smeared variants, `cgfhmc` and `fthmc` (`docs/qlat/qlat_hmc.md`,
  `docs/qlat/qlat_cgfhmc.md`, `docs/qlat/qlat_fthmc.md`);
- **propagators and contractions** — inverters, `propagator`, the field
  contractions, and the code generator in
  [`auto_contractor/`](auto_contractor) (`docs/qlat/qlat_inverter.md`,
  `docs/qlat/qlat_propagator.md`, `docs/qlat/qlat_contract_field.md`);
- **gauge fixing, topology and Wilson flow** — `fix_gauge`, the topology
  measurement and the flow / scale setting (`docs/qlat/qlat_gauge_fixing.md`,
  `docs/qlat/qlat_topology.md`, `docs/qlat/qlat_wilson_flow.md`);
- **lattice I/O** — the field read/write layers over the QAR format
  (`docs/qlat/qlat_fields_io.md`, `docs/qlat/qlat_utils_io.md`);
- **MPI and job scripts** — `begin_with_mpi`, the collective helpers and the
  `qlat_scripts/` job/analysis scripts (`docs/qlat/qlat_mpi.md`,
  `docs/qlat/qlat_cli.md`).

The full API documentation is in [`docs/qlat/`](../docs/qlat); the prose guides
(installation, environment variables, command line arguments, analysis
workflow) are in [`docs/contents/`](../docs/contents).

## Installation

`qlat` is built with [meson-python](https://github.com/mesonbuild/meson-python),
either through nix or with plain `pip`.  It needs MPI, FFTW (double and single
precision), GSL and Cuba, plus a C++17 compiler and Cython.

**nix** (the reproducible path used by CI).  The package is the `qlat`
attribute of the package set; `install-py-local-kernel-with-nix.py` builds it
together with the rest of the environment and writes `./result-py-local`:

```bash
./nixpkgs/install-py-local-kernel-with-nix.py
source result-py-local/bin/setenv-qlat.sh
```

**`./scripts` flow** (a plain, non-nix install into `$prefix`):

```bash
./scripts/qlat.sh
source "$prefix"/setenv.sh
```

**pip**, from a checkout or from a release:

```bash
pip install ./qlat          # this checkout (compiles, ~20 min)
pip install qlat            # the released package from PyPI
```

`qlat` is published on PyPI as the `qlat` distribution; the system packages
needed for a pip install are listed in
[`docs/contents/install.md`](../docs/contents/install.md).

## Tests

The tests are a standard-library `unittest` suite in
[`tests/`](tests) — part of the source tree and of the sdist, but deliberately
not installed with the package (meson does not install `tests/`, exactly as for
[`qlat-ref`](../qlat-ref); an installed `qlat` carries no test code).  They run
against the **installed** package.

There are **21 test modules, 329 tests / 1541 subtests** in the default
single-rank Nix install check (0 skipped, 0 xfailed).  The new
`test_field_io_types.py` (12 tests) covers all 23 canonical field data types
through local dense/selected files and archives, endianness, precision
conversion and mismatch rejection for the 19 precision-capable types, and
`FieldSelection`; the new
`test_field_io_integrity.py` (12 tests) covers archive append/duplicate/
truncate/repair, index deletion and fallback, cross-partition archives,
LatData CRC rejection, compressed-eigen repartition, and NERSC/CPS failure
paths.  Its two crafted-archive tests cover a dense `RealD` payload not
divisible by `sizeof(M)=8` and a sparse selected archive whose node block sizes
are 1 and 2; the selected case also covers the cross-rank selected-shard
multiplicity fix (all ranks' nonzero block sizes are compared before
broadcasting multiplicity, so the intended collective `ValueError` is raised on
every rank).  The crafted selected test still gives every rank a selected
point, so the separate empty-local-selected-shard loader defect is not claimed
fixed.  `test_field_io_format.py` now has 17 tests, including
`test_archive_selected_field_empty_local_selection`; its former erased-I/O
skip guards are hard assertions.  No test in the suite uses a skip or xfail
mechanism: multi-node tests branch on `q.get_num_node()` instead of skipping,
and every test is expected to execute at each rank.

The Nix `postCheck` now runs the **full suite** at 2, 4, and 8 ranks.  It
reports **329 tests / 1543 subtests per rank**, 0 skipped; each rank times
**47.10 s** at 2 ranks, **52.51–52.53 s** at 4 ranks, and **58.27–58.29 s** at 8
ranks.  Direct full-suite runs peaked at 48.74/90.64/163.82 MiB of `TMPDIR`;
replacing the previous targeted IO subset adds about 2.6 min.

| File | Tests | Contents |
|---|---|---|
| [`tests/test_alias_removal.py`](tests/test_alias_removal.py) | 1 | legacy alias-removal guard |
| [`tests/test_compressed_eigen.py`](tests/test_compressed_eigen.py) | 21 | compressed-eigen save/load, validation and checksum cases |
| [`tests/test_constvector_contract.py`](tests/test_constvector_contract.py) | 5 | read-only `get_data_const`/`ConstVector` C++ contract and static guards |
| [`tests/test_fft_cpp_contract.py`](tests/test_fft_cpp_contract.py) | 2 | C++ FFT contract |
| [`tests/test_fft_selected_shuffle.py`](tests/test_fft_selected_shuffle.py) | 18 | FFT selected-shuffle coverage |
| [`tests/test_field_archive_empty_sparse.py`](tests/test_field_archive_empty_sparse.py) | 5 | empty selected-site archive records, receiver selection and multiplicity rules |
| [`tests/test_field_io_format.py`](tests/test_field_io_format.py) | 17 | frozen format fixtures, erased dense/selected local and archive IO, NERSC/CPS fixtures, and `test_archive_selected_field_empty_local_selection` |
| [`tests/test_field_io_integrity.py`](tests/test_field_io_integrity.py) | 12 | archive lifecycle/index/cross-partition paths, crafted dense-payload and selected-shard block-size disagreement branches, cross-rank selected-shard multiplicity agreement, LatData CRC rejection, compressed-eigen repartition, NERSC/CPS failure paths |
| [`tests/test_field_io_types.py`](tests/test_field_io_types.py) | 12 | 23 field dtypes across endian; precision for the 19 capable types; mismatch rejection, archive all-types, `FieldSelection` |
| [`tests/test_field_public_api.py`](tests/test_field_public_api.py) | 4 | public Field API checks |
| [`tests/test_field_reduce.py`](tests/test_field_reduce.py) | 10 | `glb_sum`/`glb_max`/`glb_min`/`glb_sum_tslice` edge cases and device/host agreement |
| [`tests/test_geometry_cow.py`](tests/test_geometry_cow.py) | 11 | Geometry copy-on-write, C++ contract and static guards |
| [`tests/test_lat_data.py`](tests/test_lat_data.py) | 68 | LatData typed API, collectives, adapters and Cython/C++ guards |
| [`tests/test_memory_policy.py`](tests/test_memory_policy.py) | 6 | memory-policy default, environment override and C++ contract |
| [`tests/test_mem_type_api.py`](tests/test_mem_type_api.py) | 18 | memory API surface, view-count handling and static guards |
| [`tests/test_memtype_both_contract.py`](tests/test_memtype_both_contract.py) | 6 | `MemType::Both` rejection and API/static-state guards |
| [`tests/test_mpi.py`](tests/test_mpi.py) | 32 | MPI helpers, geometry and `mpi_auto_error`; rank-aware without skips |
| [`tests/test_path_guard.py`](tests/test_path_guard.py) | 15 | the `_path_guard.py` import guard |
| [`tests/test_points_selection_txt.py`](tests/test_points_selection_txt.py) | 4 | `PointsSelection` `.lati` and legacy `.txt` formats |
| [`tests/test_ref_interface_parity.py`](tests/test_ref_interface_parity.py) | 16 | names, signatures and type members against `qlat_ref` (143 subtests; includes the registered shared name `check_compressed_eigen_vectors`) |
| [`tests/test_ref_parity.py`](tests/test_ref_parity.py) | 46 | numerical parity against `qlat_ref`; owns the MPI setup |
| [`tests/__init__.py`](tests/__init__.py), [`tests/helpers.py`](tests/helpers.py), [`tests/_path_guard.py`](tests/_path_guard.py), [`tests/conftest.py`](tests/conftest.py), [`tests/fixtures/`](tests/fixtures) | — | package marker, rank-aware shared helpers, installed-package import guard, pytest guard hook, and read-only format fixtures (not test modules) |

**pytest (the canonical runner).**  The runner settings live in
`[tool.pytest.ini_options]` of [`pyproject.toml`](pyproject.toml), so the plain
command needs no flags:

```bash
cd qlat
python3 -m pytest                     # -n auto --maxprocesses=4 --dist loadfile
python3 -m pytest -n 0                # sequential, in one interpreter
python3 -m pytest tests/test_mpi.py -v
```

pytest and pytest-xdist ship in the Nix environments (`qlat-py-pkgs`, hence the
default `qlat-env` and `result-py-local`/`qlat-jhub-env`) and remain a **test
extra** for pip installs, never a runtime dependency:

```bash
pip install -e '.[test]'              # pytest, pytest-xdist, qlat-ref
```

A runtime install (`pip install .`) still pulls in only
`qlat-utils`/`sympy`/`mpi4py`.  The extra also installs
[`qlat-ref`](../qlat-ref), the pure-NumPy reference implementation the parity
tests cross-check `qlat` against (`import qlat_ref as qr`); the parity modules
import it unconditionally, so a missing `qlat_ref` is a collection error rather
than a skip.  It is a test-time dependency only.

Why the defaults are what they are:

- `--dist loadfile` sends every test **file** to exactly one worker.  This is a
  correctness requirement, not a tuning choice: the MPI-owning module
  (`tests/test_ref_parity.py`) calls `q.begin_with_mpi([[1, 1, 1, 1]])` once per
  module in `setUpModule` (guarded by `q.is_initialized()`, and deliberately
  with no `q.end_with_mpi()` in `tearDownModule` — a begin → end → begin cycle
  aborts), and the qlat geometry it initialises is a process-global singleton.
  All of a file's tests must therefore share one interpreter; do not switch to
  `--dist load` or `loadscope` without re-checking that hook.
- `--maxprocesses=4` caps the worker count.  The suite is a handful of files,
  so more workers only add interpreter startup.
- The default run is **single rank, in process**: `q.begin_with_mpi([[1, 1, 1,
  1]])` matches mpi4py's singleton `MPI.COMM_WORLD` of size 1, so no `mpiexec`
  is needed.

**Multi-node.**  xdist parallelises files *within one MPI rank*; it never
parallelises the ranks.  A multi-node run spawns one pytest per rank, so the
default `-n auto` has to be switched off.  With the `test` extra installed,
`-n 0` is exactly that (xdist's own "no workers" value):

```bash
cd qlat
mpiexec -n 2 --oversubscribe --bind-to none python3 -m pytest -n 0 tests/test_mpi.py -v
```

The Nix `postCheck` uses the same pattern, adding `--bind-to none
--oversubscribe -p no:cacheprovider -v` and runs the full suite.
A plain pip install without the test extra has no xdist, so `-n` is an
unrecognised argument; use the equivalent override instead:

```bash
mpiexec -n 2 --oversubscribe --bind-to none \
    python3 -m pytest tests/test_mpi.py \
    -o addopts= -o required_plugins= -p no:cacheprovider -v
```

`tests/test_mpi.py` is written to pass at any `num_node >= 1`; its methods
branch on `q.get_num_node()` instead of skipping, so all 32 tests run at one
rank as well as at more.  The suite as a whole is rank-aware:
`tests/helpers.get_total_site()` is derived from the node decomposition
because `q.Geometry` aborts when an extent is not divisible by the node
decomposition.  The Nix multi-rank gate now exercises the full suite at 2, 4,
and 8 ranks (329 tests / 1543 subtests per rank, 0 skipped).

**unittest (no extra dependencies).**  Still fully supported, and the fallback
when pytest is not installed:

```bash
cd qlat
python3 -m unittest discover -s tests -t . -v
```

From the repository root (the trailing `-t qlat` makes `tests/` importable):

```bash
python3 -m unittest discover -s qlat/tests -t qlat -v
```

**nix.**  The derivation runs the same suite as an install check with
`pytestCheckHook` + pytest + pytest-xdist, so a failing test fails the nix
build; `postCheck` then runs the full suite at 2, 4, and 8 ranks.  The
default single-rank install check reports **329 passed, 1541 subtests** in
**20.49 s**.  `./scripts/qlat-tests.sh` runs the suite in the `./scripts` flow.
The `-pypi` variants skip the check: the released sdists carry no `tests/`, and
pytest would otherwise exit with code 5 ("no tests collected").

Because the suite runs against the installed package, a stale build shows up as
a failure rather than a false pass — rebuild `./result-py-local` before drawing
conclusions from a local run.
