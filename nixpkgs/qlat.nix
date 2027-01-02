{ stdenv
, lib
, config
, buildPythonPackage
, meson-python
, mpi4py
, sympy
, scipy
, qlat_utils
, qlat_ref
, pytestCheckHook
, pytest
, pytest-xdist
, mpiCheckPhaseHook
, mpi
, git
, which
, fftw
, fftwFloat
, gsl
, cuba-quad
, qlat-src
, qlat-name ? ""
, cudaSupport ? config.cudaSupport
, cudaPackages ? {}
, nvcc-arch ? "sm_86"
, version ? "current"
}:

let

  pname = "qlat";

  # The suite lives only in the working tree: the released sdists that the
  # -pypi variants fetch carry no tests/ directory, so pytest would exit 5
  # ("no tests collected") and fail the build.  builtins.isPath distinguishes
  # the two sources: a path literal for the tree variants, a fetched store path
  # (a string) for -pypi.
  has-test-suite = builtins.isPath qlat-src.qlat;

in buildPythonPackage.override { stdenv = stdenv; } {

  pname = pname;
  version = version;
  # The variant suffix must not live in pname: pythonMetadataCheckPhase
  # resolves the installed dist-info by pname, and only the project name
  # matches it.
  name = "qlat${qlat-name}-${version}";

  pyproject = true;

  src = qlat-src.qlat;

  enableParallelBuilding = true;

  build-system = [
    qlat_utils
    meson-python
  ];

  nativeBuildInputs = [
    git
    mpi
    which
  ]
  ++ lib.optionals cudaSupport [ cudaPackages.cuda_nvcc ]
  ;

  propagatedBuildInputs = [
    mpi
    fftw
    fftwFloat
    gsl
    cuba-quad
    qlat_utils
  ];

  dependencies = [
    qlat_utils
    mpi4py
    sympy
    scipy
  ];

  # requiredSystemFeatures = [ "require-cuda" ];

  postPatch = ''
      sed -i "s/'-j4'/'-j$NIX_BUILD_CORES'/" pyproject.toml
  '';

  # The tests are a standard-library ``unittest`` suite in ``qlat/tests/``.
  # They are part of the source tree (and of the sdist) but meson deliberately
  # does not install them -- exactly like ``qlat-ref/tests/`` -- so they are run
  # here as an install check against the installed package, never from the
  # wheel.  pytest + pytest-xdist is the same runner a developer uses
  # (``cd qlat && python3 -m pytest``), so a pytest-only collection failure
  # cannot hide behind a green unittest run; ``python3 -m unittest discover``
  # remains the no-extra fallback.
  #
  # qlat_ref is the pure-NumPy reference implementation the parity tests import;
  # it is a check-time input only.  qlat_utils is already a runtime dependency,
  # so it needs no second listing here.
  nativeCheckInputs = [
    pytestCheckHook
    pytest
    pytest-xdist
    mpiCheckPhaseHook
    qlat_ref
  ];

  # The default suite runs single-rank in-process: the MPI-owning test module
  # (tests/test_ref_parity.py) calls ``q.begin_with_mpi([[1, 1, 1, 1]])`` in
  # ``setUpModule``, which matches mpi4py's singleton ``MPI.COMM_WORLD`` of
  # size 1, so the default pytest invocation needs no ``mpiexec`` (and no
  # ``--allow-run-as-root``; the Nix build user is not root).  The suite is
  # rank-aware (tests/helpers.get_total_site() is (2, 2, 2, 2) at one rank and
  # size_node * NODE_SITE at more), and tests branch on q.get_num_node() rather
  # than skipping, so the same assertions run at every rank count and the
  # default check needs no total_site pinning.
  #
  # Multi-rank coverage is gated by the extra ``mpiexec`` runs in ``postCheck``
  # below, which run the full qlat suite at 2, 4, and 8 ranks.
  # --oversubscribe lets the 2/4/8-rank jobs run on a smaller builder,
  # --bind-to none avoids slot-binding failures, and ``-n 0`` is mandatory
  # because pytest-xdist would otherwise fork workers *inside* each MPI rank.
  # The suite's small rank-aware lattice and fixtures keep every rank count
  # fast and bounded in temporary disk; the tests never skip.
  #
  # The paths and parallel defaults live in [tool.pytest.ini_options] of
  # pyproject.toml (testpaths = [ "tests" ], addopts = "-n auto
  # --maxprocesses=4 --dist loadfile"), so the check is the documented command.
  #
  # pytest-xdist ships its own nix setup hook that appends
  # ``--numprocesses=$NIX_BUILD_CORES`` during preInstallCheck.  In the sandbox
  # that is the *host* core count, and it lands after the pyproject defaults so
  # it would silently override the ``--maxprocesses`` cap (the suite is a
  # handful of files, so extra workers only add interpreter startup).
  # dontUsePytestXdist disables that hook and lets the pyproject settings
  # govern.
  dontUsePytestXdist = true;

  # -p no:cacheprovider: never write .pytest_cache into the build directory.
  # -v:                    a failure names the test in the nix log.
  pytestFlags = [
    "-p" "no:cacheprovider"
    "-v"
  ];

  # ``pytestCheckHook`` runs the default single-rank pytest invocation and then
  # calls ``runHook postCheck``.  A failing rank makes ``mpiexec`` exit nonzero,
  # which aborts the check phase.
  postCheck = ''
    run_mpi_pytest() {
      local n_ranks="''$1"
      echo "=== qlat full-suite multi-rank pytest: ''$n_ranks ranks ==="
      mpiexec -n "''$n_ranks" --oversubscribe --bind-to none \
        python3 -m pytest -n 0 -p no:cacheprovider -v || return 1
    }
    run_mpi_pytest 2 || exit 1
    run_mpi_pytest 4 || exit 1
    run_mpi_pytest 8 || exit 1
  '';

  # Importing the installed package is part of the contract; it catches a
  # broken install without running any test.
  pythonImportsCheck = [ "qlat" ];

  # Only run the check when the suite is actually present (see has-test-suite):
  # the -pypi sdists carry no tests/, so pytest would exit 5 ("no tests ran")
  # and fail the build.
  #
  # NOTE: the switch has to be spelled `doCheck`, not `doInstallCheck`.  nixpkgs'
  # mk-python-derivation.nix lists BOTH names in `excludeDrvArgNames` and then
  # re-derives the phase flag as `doInstallCheck = attrs.doCheck or true`, so a
  # `doInstallCheck` given here is silently discarded -- gating it directly
  # would be a no-op (verified: `doInstallCheck = builtins.isPath ...` still
  # evaluated to true for the -pypi variant).  `doCheck` is the attribute that
  # mk-python-derivation actually reads, and `doInstallCheck` is what stdenv's
  # runPhase checks before running installCheckPhase.
  # Verified: tree variant (`qlat-src` a path) -> doInstallCheck = true;
  #           -pypi variant (`qlat-src` a fetched string) -> false.
  doCheck = has-test-suite;

  preConfigure = let
    gpu_extra = ''
      pwd
      mkdir -pv "$out/bin"
      #
      echo "#!/usr/bin/env bash" >$out/bin/cuda-mpi-qlat.sh
      echo "# Source nixGL and NVCC + MPI env var" >>$out/bin/cuda-mpi-qlat.sh
      echo >>$out/bin/cuda-mpi-qlat.sh
      #
      cat >>"$out/bin/cuda-mpi-qlat.sh" <<EOF
        #
        source ${qlat_utils}/bin/cuda-qlat.sh :
        #
        export QLAT_MPICXX="${qlat_utils}/bin/NVCC.py -ccbin ${mpi.dev}/bin/mpic++ \$NVCC_OPTIONS"
        export CXX="\$QLAT_MPICXX"
        #
        export MPICXX="\$QLAT_MPICXX"
        export OMPI_CXX=c++
        #
      EOF
      #
      echo >>$out/bin/cuda-mpi-qlat.sh
      echo '"$@"' >>$out/bin/cuda-mpi-qlat.sh
      #
      source $out/bin/cuda-mpi-qlat.sh echo
      #
      echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
      #
      echo "CXX=$CXX"
      echo "CXXFLAGS=$CXXFLAGS"
      echo "LDFLAGS=$LDFLAGS"
      #
      echo "MPICXX=$MPICXX"
      echo "OMPI_CXX=$OMPI_CXX"
      #
      echo
    '';
    cpu_extra = ''
      mkdir -pv "$out/bin"
      echo "#!/usr/bin/env bash" >$out/bin/cuda-mpi-qlat.sh
      cat >>"$out/bin/cuda-mpi-qlat.sh" <<EOF
        source ${qlat_utils}/bin/cuda-qlat.sh :
      EOF
      echo '"$@"' >>$out/bin/cuda-mpi-qlat.sh
    '';
    extra = if cudaSupport then gpu_extra else cpu_extra;
  in ''
  '' + extra + ''
    echo
    export
    echo
  '';

  preFixup = ''
    # echo
    # echo ldd $out
    # ldd $out/lib/python3*/site-packages/cqlat.cpython-*.so
    # echo
    # echo readelf -d $out
    # readelf -d $out/lib/python3*/site-packages/cqlat.cpython-*.so
    # echo
  '';

  postFixup = ''
    # echo
    # echo ldd $out
    # ldd $out/lib/python3*/site-packages/cqlat.cpython-*.so
    # echo
    # echo readelf -d $out
    # readelf -d $out/lib/python3*/site-packages/cqlat.cpython-*.so
    # echo
    # patchShebangs --build "$out"/bin/bind-gpu-qlat.sh
    #
    mkdir -pv "$out"/share/version
    echo ${version} >"$out"/share/version/${pname}${qlat-name}
  '';

}
