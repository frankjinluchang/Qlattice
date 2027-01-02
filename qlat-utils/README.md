# `qlat-utils`

Core utilities for `qlat`: the parallel-safe RNG (`RngState`), timers and
profiling, integer and floating coordinates, the QAR chunked file format (plus a
`QFile` layer with zlib CRC-32 helpers, caches and `qtouch`/`qcat`/`qappend` helpers),
the `LatData` labelled multi-dimensional array, and the data-analysis toolbox
(jackknife estimators, correlated fits, a gnuplot wrapper, JSON round-trips).

The compiled parts are C++17 with Cython bindings (`timer`, `types`, `cutils`,
`rng_state`, `coordinate`, `qar`, `mat`, and the Cython `lat_data`); the rest
is pure Python.

```python
import numpy as np
import qlat_utils as qu

rng = qu.RngState("example")
sub = rng.split("traj-0")                       # deterministic RNG tree
print(type(sub).__name__)                       # RngState

ld = qu.mk_lat_data([["t", 8], ["mom", 3]])     # labelled multi-dim array
print(ld.dim_names())                           # ['t', 'mom']
print(np.asarray(ld).shape)                     # (8, 3) -- zero-copy view
```

`import qlat as q` re-exports everything from `qlat_utils`, so both entry points
expose the same names.

## Installation

```bash
# nix (the derivation is pkgs-std-ucxless.qlat_utils; it is part of the
# qlat-jhub-env / qlat-tests package sets)
./nixpkgs/install-py-local-kernel-with-nix.py
source result-py-local/bin/setenv-qlat.sh

# ./scripts flow (build.default*.sh and qlat-all.sh call it)
./scripts/qlat-utils.sh

# or directly with pip; the released package is on PyPI as "qlat-utils"
pip install qlat-utils

# ... or install this checkout instead of the released package
pip install ./qlat-utils
```

A checkout is **not** importable in place: the compiled
`qlat_utils/lib/libqlat-utils.so` only exists in a built/installed tree, so
`import qlat_utils` from `qlat-utils/` asserts in `qlat_utils/c.py`.  Build or
install it first (above).

## Tests

The tests are a standard-library `unittest` suite in `tests/` (**27 modules,
740 tests**).  They are part of the source tree and of the sdist but are **not**
installed with the package, so the suite always runs against the *installed*
`qlat_utils`.  Two runners run the same tests; only the speed differs.

All 740 tests run by default: there are no expected failures, no skipped tests
and no opt-in slow-test gate.  The formerly slow cases — the multi-chunk
`LatData` encoding round trip and the randomized-jackknife convergence stress
test (now 4096 resamples, deterministic) — are part of the default suite.
`test_qar_integrity.py` (29 tests / 20 subtests) covers multi-volume QAR
rotation, index validation and scan fallback, gap-proof cleanup, the legacy
oversized-first shape, and CRC payload checks.  `test_packaging.py` (17 tests)
includes the AST guard `test_no_skip_mechanisms_are_used`, which rejects
skip/xfail mechanisms across the whole suite, so every test executes and
asserts.

**pytest (the canonical runner; serial by default, xdist opt-in).**  The runner
settings live in `[tool.pytest.ini_options]` of `pyproject.toml`, so the plain
command runs serially in one process and needs no flags:

```bash
cd qlat-utils
python3 -m pytest                      # serial by default (-n 0)
python3 -m pytest -n auto              # opt in: up to 4 workers, loadfile
python3 -m pytest -n 0                 # explicit serial, one interpreter
python3 -m pytest -n 8                 # explicit worker count
```

pytest and pytest-xdist ship in the Nix environments (`qlat-py-pkgs`, hence the
default `qlat-env` and `result-py-local`/`qlat-jhub-env`) and remain a **test
extra** for pip installs, never a runtime dependency:

```bash
pip install -e '.[test]'               # or: pip install pytest pytest-xdist
```

A runtime install (`pip install .`) still pulls in `numpy`, `psutil` and
`cython` only.

- `--dist loadfile` sends every test **file** to exactly one worker.  This is a
  correctness rule: the suite drives the process-global cache tree
  (`qu.cache`, `clear_all_caches`) and runs the `tests/_path_guard.py` import
  guard once per interpreter, so a file's tests must share one interpreter.  Do
  not switch to `--dist load` or `loadscope` without re-checking those hooks.
- `--maxprocesses=4` caps the worker count when xdist is used; serial is the
  default.
- Without pytest-xdist the default invocation still stops with `Missing required
  plugins: pytest-xdist` (the `-n`/`--dist` options come from xdist).  The Nix
  environments include it; for a pip install without the test extra, pass
  `-o addopts= -o required_plugins= -p no:cacheprovider` to run anyway.

**unittest (no extra dependencies).**  Still fully supported — the fallback when
pytest is not installed:

```bash
cd qlat-utils
python3 -m unittest discover -s tests -t . -v
```

From the repository root (the trailing `-t qlat-utils` makes `tests/`
importable):

```bash
python3 -m unittest discover -s qlat-utils/tests -t qlat-utils -v
```

`qlat-ref` is a **test-time** dependency only: the reference-parity checks
compare against its pure-NumPy implementations.  It is not required at runtime
and must not be added to `dependencies`.  The suite never imports `qlat` — that
would be a build cycle (`qlat` depends on `qlat_utils`).

**Measured counts** on this checkout:

| Invocation | Result |
|---|---|
| Nix install check | **740 passed + 3378 subtests (0 skipped, 0 xfailed)** in **11.44 s** |
| Direct checkout `pytest` | **740 passed + 3378 subtests (0 skipped, 0 xfailed)** in **11.92 s**, the same counts as the Nix check |
| `pytest -n auto` (4 workers, loadfile) | same suite and counts; opt-in parallel execution |
| `unittest discover` | same suite on the standard library |

All 740 tests execute; no skip or xfail mechanism is permitted by the AST
guard.

| File | Tests | Contents |
|---|---|---|
| `tests/__init__.py` | — | package marker, applies the import guard before any test imports `qlat_utils` |
| `tests/helpers.py` | — | shared deterministic helpers (`QlatUtilsTestCase`, array/field factories, the `DEBUG_ASSERTS` gate) |
| `tests/conftest.py` | — | re-applies the import guard for pytest, which re-inserts the package root itself |
| `tests/_path_guard.py` | — | strips unbuilt source trees from `sys.path` and binds the installed package; entries are compared in canonical (realpath) form, the sweep is idempotent per interpreter, and the module purge is symlink-aware |
| `tests/data/` | — | read-only test fixtures (not a test module) |
| `tests/test_cache.py` | 38 | `LRUCache`, the `cache_call` decorator and the `cache` tree |
| `tests/test_cli.py` | 1 | CLI regression |
| `tests/test_coordinate.py` | 62 | `Coordinate`, `CoordinateD` and the free integer-coordinate helpers |
| `tests/test_data.py` | 65 | the pure-Python analysis helpers |
| `tests/test_data_view_cpp.py` | 1 | `DataView` C++ public-field/constructor and tagged-error taxonomy harness |
| `tests/test_get_data_const.py` | 3 | read-only `get_data_const`/`ConstVector` C++ contract and static guards |
| `tests/test_import.py` | 24 | import smoke tests: the public surface resolves and comes from an installable tree |
| `tests/test_io_format_freeze.py` | 3 | frozen on-disk format compatibility checks |
| `tests/test_jackknife.py` | 55 | the jackknife API (including the 4096-resample deterministic stress test) |
| `tests/test_json.py` | 38 | the tagged-object JSON codec |
| `tests/test_lat_data.py` | 74 | `LatData` and its typed variants (`view_count` guards, multi-chunk encoding, operator/display block) |
| `tests/test_lat_data_compat.py` | 26 | LatData compatibility checks, including the source-scan `test_cpp_concrete_latdata_structs_are_fully_removed` (958 subtests) |
| `tests/test_lat_data_preflight.py` | 4 | LatData Cython preflight tests; the two static-guard methods contribute 29 and 16 subtests, and the three source-tree-only external-source checks now live in `repo-tests/test_latdata_external_source_guards.py` (3 tests / 11 subtests), so direct and Nix counts match |
| `tests/test_lat_data_serialization.py` | 39 | LatData serialization round trips |
| `tests/test_mat.py` | 57 | the matrix types and kernels of the compiled `mat` extension |
| `tests/test_memtype_both.py` | 8 | `MemType::Both` C++ public-API contract (`test_memtype_both.cpp`) |
| `tests/test_memtype_parser.py` | 4 | `MemType` parser helpers and enum surface |
| `tests/test_mpi_auto_error.py` | 3 | `mpi_auto_error` Python tests |
| `tests/test_mpi_auto_error_cpp.py` | 1 | `mpi_auto_error` C++ contract |
| `tests/test_packaging.py` | 17 | installed-module/meson lists, test-directory exclusion, and the no-skip AST guard |
| `tests/test_precision_alias_removal.py` | 4 | removed precision-alias guards |
| `tests/test_qar.py` | 45 | the QAR chunked file format and the file/directory helpers |
| `tests/test_qar_integrity.py` | 29 | multi-volume QAR, rotation boundaries, index validation/scan fallback, gap-proof cleanup, volume failures, payload CRC checks |
| `tests/test_rng.py` | 64 | `RngState` against the C++ vectors, the split tree, data signatures |
| `tests/test_show_crc32.py` | 1 | CRC-32 display helper regression |
| `tests/test_utils.py` | 73 | general utilities, `utils_io` and the pure parts of `timer` |
| `tests/test_vector_cpp.py` | 1 | `Vector` as-const C++ contract |

The 27 enumerable modules hold 740 tests; the support files above hold none of
their own.  C++ harnesses live beside their Python modules (for example
`test_memtype_both.cpp` and `test_data_view_error_taxonomy.cpp`).

The nix derivation runs the same suite as an install check with
`pytestCheckHook` + pytest + pytest-xdist (so a pytest-only collection failure
cannot hide behind a green unittest run), and a failing test fails the nix
build.  The check is enabled only for working-tree sources
(`doCheck = builtins.isPath qlat-src.qlat-utils`): the
`-pypi` variants build from released sdists that carry no `tests/`, where
pytest would exit 5 ("no tests ran") and fail the build.
`./scripts/qlat-utils-tests.sh` runs the suite in the `./scripts` flow.  The Nix
install check and the direct checkout both report **740 passed, 3378 subtests**
(0 skipped, 0 xfailed).  The three external-source guards now live in
`repo-tests/test_latdata_external_source_guards.py` (3 tests / 11 subtests),
which `nixpkgs/qlat-repo-tests.nix` auto-discovers; the repo-tests suite reports
**10 passed, 13 subtests** in 7.95 s.

## Documentation

Per-module pages live in [`docs/qlat-utils/`](../docs/qlat-utils/); the module
docstrings name their page.
