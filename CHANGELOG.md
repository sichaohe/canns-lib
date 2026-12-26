# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-26

**Upgrade CANNs together with this release.** A CANNs version that imports
`canns_lib._ripser_core` (for `fuzzy_union`) fails on 1.0. The CANNs change
that removes that import still works against canns-lib 0.12, so upgrade both
together.

### Changed
- **Persistent homology is ASAph's.** `canns_lib.ripser.ripser` is now
  `asaph.ripser` — the same function object — and `asaph>=1.0,<2` is a hard
  dependency. The Rust Ripser engine (about 9,900 lines under `src/ripser/`),
  its build script, the hugepage allocator shim and the CUDA kernels under
  `kernel/` are gone from this crate; so are the feature flags that tuned the
  engine (`parallel`, `hugepage`, `gpu`, `binary-heap`,
  `legacy-auto-sparse`, `mimalloc` and the statistics probes). The only
  feature left is `extension-module`.
- **The auto-sparse kill switch is `ASAPH_NO_AUTO_SPARSE`** (was
  `CANNS_RIPSER_NO_AUTO_SPARSE`), and `progress_bar` is drawn by asaph's own
  progress bar rather than by the `ProgressCallback` class that used to live
  here. `CANNS_RIPSER_STATS`, `CANNS_RIPSER_USE_LOCKFREE` and
  `CANNS_RIPSER_APPARENT` no longer exist.
- **Python 3.11 to 3.14.** `requires-python` is `>=3.11,<3.15`: asaph's wheels
  start at 3.11, and its macOS wheels at deployment target 11.0, which is what
  the release workflow now builds for.

### Removed
- **`canns_lib._ripser_core` is gone.** `import canns_lib._ripser_core` raises
  `ImportError`. The module held the `fuzzy_union` kernel and the refusal stub
  for the removed native shuffle.
- **`canns_lib.ripser.fuzzy_union` is gone** with it. CANNs is gaining its own
  implementation of that kernel; `docs/shuffle.md` records the semantics it has
  to preserve.
- **The ripser benchmark tree (`benchmarks/ripser/`, 48 files) is gone**, and
  with it the head-to-head harness against ripser++, the standard suite, the
  scale scan and the grid-cell corpus characterisation. Benchmarking
  persistent homology is ASAph's job now. The fixes listed under Fixed below
  were made to that tree before it was removed.
- **The ripser behaviour tests are gone** (accuracy, basic, basic homology,
  cocycles, complex topology, error handling, H2 homology, implementation
  quality, ripser comparison, native threading, ASA kernels). They tested an
  engine this repository no longer contains; ASAph tests its own. What remains
  in `tests/` is the spatial suite, the shuffle pipeline, and
  `test_ripser_is_asaph.py`, which pins `ripser is asaph.ripser`.
- **`docs/plan_ripser_cpu_gpu_v2.md` and `example/try.py`** (a comparison
  against ripser.py) are gone.

### Behaviour differences for callers
- `coeff` is capped at 251: asaph refuses a larger modulus with `ValueError`,
  where 0.12.0 accepted 257 and 997.
- A negative distance in a distance matrix is refused with a `ValueError`
  naming the pair; 0.12.0 accepted it.
- Two warnings 0.12.0 did not emit: a square `X` passed without
  `distance_matrix=True` is taken as a point set, and a sparse distance matrix
  that lists pairs only below the diagonal says so.
- Barcodes are not guaranteed to be bit-identical to 0.12.0. asaph compares
  distances as float32, but it does not convert a point cloud to float32 before
  computing distances the way 0.12.0 did, so a bar that sits exactly on a
  threshold can differ.

### Fixed
- **Three more benchmark runners could not run at all.** The commit that made
  the runners sample the host's load while the child runs added
  `import bench_core` to the CHILD script of three runners, and the parents
  never got it, so `bench_core.with_foreign` raised a NameError and the
  runner died before it measured anything. One of them is the filtration
  sweep, which is why its table had not been regenerated since that commit:
  a broken runner looks exactly like a table that stopped appearing.
- **The static check now looks at the runners themselves, not only at the
  child scripts inside them.** `tools/smoke_children.py` is now
  `tools/smoke_runners.py`, and it checks both programs. It is what found the
  three runners above, and it would have found the five that 0.12.0 fixed.
  It needs no numpy, no site directory and no device, so it runs in a second,
  before a measurement rather than after it.

## [0.12.0] - 2026-10-28

### Performance
- **The cofacet enumerator stops reading distances for a cofacet the threshold
  already rejects, and only where that pays.** The enumerator used to read all
  `dim + 1` distances of a candidate cofacet before the caller could reject it
  on the threshold. At `o3_4096` (threshold 1.4) 98.7% of the distance reads
  were spent on cofacets that were thrown away, and each of those reads is a
  scattered miss into a 33.5 MB matrix. But the saving is proportional to how
  expensive the skipped reads are, and on a small cache-resident matrix they
  are the cheapest reads there are, so the switch is now gated on the
  rejection rate. The algorithm layer knows that rate exactly: the filtration
  holds the edges the threshold keeps, and every other pair is one it
  rejects. Measured on one matrix by moving the threshold: at the threshold
  the switch loses 16%, at a quarter of it it wins 10%, at a tenth it wins
  2.4x. The comparison is also one instead of two, and it is made on the
  distance just read rather than on the running maximum, which is the same
  test and one link shorter on the critical path.
- **A GPU build no longer creates a CUDA context to answer a question about
  the GPU.** The statistics line wanted to know why the GPU path was
  unavailable, and asking created the context, so every call of a GPU build
  paid about 0.245 s for a device it might never use. The error is now
  recorded when the device is initialised. The first call on a small
  instance went from 0.248 s to 0.006 s.
- **The GPU apparent pre-pass is only taken when it repays the device.** The
  context costs about 0.245 s per process and the pre-pass saves about 60 ns
  per column, so the device pays for itself above about four million
  columns. The grid-cell corpus runs at dimension 1 with 500K columns, where
  the pre-pass saves 40 ms and the device costs 245 ms, which is why the
  corpus was 25% slower on the GPU build than on the CPU build. The count
  is cumulative over the process's calls, because the context is paid once.
- **The distance-matrix path no longer takes the sparse route on a dense
  matrix.** A pipeline that caps its missing pairs at `2*max_finite + 1` made
  every threshold look like it was below the maximum, so an ordinary dense
  matrix was walked down the slow sparse path. The capped arm of the
  1200x1200 ASA matrix went from 49.4 s to 12.0 s.
- **The reduction's column store keeps one bound per non-empty column** rather
  than one per enumerated column, which was 1.15 GB of bounds at dimension 2
  on the ASA matrix with all but 2.4 MB carrying no information, and **the
  coboundary heap is a hand-rolled sift-down with an early exit**, because
  `BinaryHeap::pop` always walks the hole to the bottom of the tree and one
  column's heap grows to 9-11 million entries.

Each of those switches, measured by turning exactly one of them off, in one
interleaved batch: the auto-sparse fix 17.73 s to 10.81 s (1.64x), the
hand-rolled heap 11.73 s to 10.81 s (1.09x).

### Changed
- **The benchmark harness is a tree, and it has a written rule.** A file in
  `benchmarks/ripser/` has to be a runner, a library, a driver, a tool or a
  patch; a probe whose question has been answered is none of those, and it
  moves to the process record. The tree is `harness/` (the runners, with the
  libraries they import beside them), `drivers/`, `tools/`, `patches/` and
  `archive/`.
- **The quiet-window gate has one implementation, in the shared core.** The
  benchmark host is shared, a neighbour's job moves the numbers by up to 40%,
  and it can flip a comparison's sign, so a table measured on a busy host is
  not a table. The gate is the number of cores used by processes that are NOT
  ours, read from `/proc` while the row was being measured, and it excludes
  our own work by construction. It was three copies of the same inline python
  in the drivers, and they had already drifted.
- **The gate tells a crashed row from a timed-out row.** A run that hit the
  time limit is a legal result and says so; a row whose child died is not a
  measurement, because it looks like a fast run. Counting both as
  "contaminated" sends the reader to the wrong place.
- **The runners that produce tables sample the host's load while the child
  runs,** so the table carries the column that proves it was measured in a
  quiet window, without any of its numbers changing meaning.
- **One measurement at a time.** The gate cannot see two of OUR OWN
  measurements colliding, and that collision moves the numbers as much as a
  neighbour's job does. Every measured run now takes an exclusive lock on the
  box, and a second measurement waits for the first.
- **The corpus table's arm list has one definition,** in
  `harness/corpus_arms.py`, which also says what the arms are for: the
  threshold is a table-level constant, every arm computes the same
  filtration, and the arm with ripser++ at the cap threshold is deliberately
  not in it, because it admits every pair in the file as a real edge and so
  computes a different filtration.
- **The sync to the benchmark host now deletes what no longer exists here.**
  The host's tree is not a git checkout, so a removed file stayed there and
  kept running, and the AppleDouble files that a macOS checkout leaves next
  to the real ones were copied over as if they were python. The set of files
  to remove is computed as "what is on the host and not here".

### Fixed
- **Five benchmark runners could not run at all.** The commit that made the
  runners which spawn their own children take the measurement lock added two
  lines to five embedded CHILD scripts, where the children use `os` without
  importing it and do not need `bench_core` at all, so every child died with a
  NameError, and the parents died on `bench_core.measurement_lock` for the
  same reason. The scale scan produced a table of fifteen rows in which our
  nine were CRASH, and the gate reported the batch as contaminated, which
  points at the host instead of at the bug.
- **The corpus chain no longer dies with the table it just produced.** Under
  `set -e` a check that returned non-zero took the whole chain down with it,
  and the two tables after it were never produced. A step that fails is now
  recorded in the log and the chain goes on to the next one.
- **The ripser distance-matrix path no longer takes the sparse route on a
  dense matrix.** See the performance entry above.

### Added
- **`benchmarks/ripser/tools/smoke_children.py`** -- a static check of the
  embedded child scripts: it reports the names a child uses but never binds,
  before any measurement rather than after it. It exists because five
  runners were broken in exactly that way and the only symptom was a table
  full of crashes.
- **`gpu` cargo feature** -- an opt-in GPU apparent-pair pre-pass, off by
  default and **not in the release build**: `[tool.maturin]` enables only
  `parallel`, `hugepage` and `extension-module`, so the published wheels
  contain no CUDA code at all and the pre-pass runs on the CPU. The GPU
  pre-pass is a build, not a download:
  `maturin develop --release --features parallel,hugepage,extension-module,gpu`
  (keep `extension-module`, it is what makes PyO3 produce a cdylib for
  Python). A run with no usable device falls back to the CPU pre-pass, and
  the barcode does not change. Measured on an A100-SXM4-80GB with the same
  2.9e8 columns as the ASA matrix: the CPU pre-pass takes 12.0-15.5 s
  against 0.093 s for the GPU kernel plus 0.095 s for the pinned readback.
  Note that building this feature currently needs a CUDA toolkit: our own
  `build.rs` compiles the kernel with `nvcc` only when one is present, but
  the `cudarc` dependency's build script runs `nvcc --version` to detect the
  CUDA version and fails without it.
- **A reproducible head-to-head harness against ripser++** in
  `benchmarks/ripser/`: the runner, the load characterisation over the 97
  grid-cell matrices, the standard suite on ripser++'s own datasets, the
  scale scan and the unified ablation. Every row records the number of cores
  used by processes that are not ours, so a table that cannot be shown to
  have been measured on a quiet host is not a table. The tables are not
  committed: the grid-cell corpus behind two of them has an unsettled
  licence, so only the scripts are published until it is.

## [0.11.0] - 2026-09-23

### Breaking
- The private `canns_lib._ripser_core.shuffle_null_model` neuron-distance algorithm has been removed. The retained private name raises a migration `ValueError`. The public `canns_lib.ripser.shuffle_null_model` now exposes explicit metric and persistence parameters for a feature-space null: shift feature columns, compute distances between rows, then run Ripser. It does not accept `pipeline` or `pipeline_kwargs` and does not perform full ASA preprocessing. Precomputed distance matrices are rejected because independent column shifts do not preserve their symmetry. See [the migration guide](docs/shuffle.md#migration-from-the-private-native-shuffle).
- Full ASA shuffle remains in CANNs with typed `TDAConfig` and the same complete analysis for real and shuffled data. Downstream CANNs must include the coordinated update in [companion PR #103](https://github.com/Routhleck/canns/pull/103). As of 2026-09-20, no released CANNs version includes it; there is no released minimum version to pin yet. Do not upgrade only canns-lib for an existing CANNs deployment that uses the private native shuffle.

### Added
- Public `generate_offsets(shape, num_shuffles, *, seed=None, shifts=None)` for reproducible, independently shifted feature columns. Returns a read-only int64 offset matrix; supports exact replay without changing global NumPy random state.

## [0.10.2] - 2026-09-17

### Fixed
- **Segfault on macOS Darwin 26 (kernel 25.5+)** caused by the default `mimalloc 0.1.43` global allocator crashing inside `mi_bbitmap_try_find_and_clear_generic` during the first pyo3 thread allocation. lldb backtrace: `EXC_BAD_ACCESS (code=2, address=0x16edfffd0)` on any `ripser()` call - even a 3-point smoke test exits with signal 11. CI runners (ubuntu/windows/macos-13/14) never hit this because they run on older Darwin kernels; macOS users on 26.x see silent breakage. The default build now uses the system allocator, which works on every platform; opt back into mimalloc via `maturin develop --features mimalloc` (or `cargo build --features mimalloc`) if you want the (small) allocation-throughput boost on Linux/Windows.
- **`cargo build --lib` and `cargo test --lib` fail with `no method named 'into_pyarray' found for ndarray 0.16`** when the top-level dep is pinned to a version different from numpy 0.28's transitive ndarray. Fresh `cargo build` (without a pre-existing `Cargo.lock`) resolves TWO ndarray versions - 0.16.x from our crate and 0.17.x from numpy 0.28. The two `ArrayBase` types are distinct, so numpy's `impl<A, D> IntoPyArray for ArrayBase<OwnedRepr<A>, D>` is invisible to our `array.into_pyarray(py)` call. The fix is to pin top-level `ndarray` to the same major version as numpy 0.28's transitive requirement (currently `"0.17"`). `pip install -e .` via maturin masks the bug because maturin keeps an internal Cargo.lock that resolves consistently.

### Added
- **`mimalloc` cargo feature** - opt-in, off by default. `maturin develop --features mimalloc` (or `cargo build --features mimalloc`) enables the mimalloc global allocator. See the Cargo.toml note on the `mimalloc` dep for platform guidance.

## [0.10.1] - 2026-08-08

### Fixed
- **`cibuildwheel` upgraded from 2.21.0 to 4.2.0** so the release workflow actually builds `cp314-*` wheels. v2.21 (Nov 2024) was published four months *before* Python 3.14 GA, so its `build` glob parser didn't recognize `cp314-*` as a valid identifier and silently skipped all of them - that's why the v0.10.0 PyPI release had 22 files but zero cp314 wheels despite `CIBW_BUILD: cp311-* cp312-* cp313-* cp314-*` in `.github/workflows/release.yml`. cibuildwheel 4.0.0 (Jun 2026) is the first release where cp314 is built by default.
- No release.yml or `CIBW_ENVIRONMENT_MACOS` rewrite needed: v4.2.0 still accepts `CIBW_ENVIRONMENT_MACOS` (it's in the [options docs](https://cibuildwheel.pypa.io/en/stable/options/#environment) as `_MACOS | _WINDOWS | _LINUX | _ANDROID | _IOS | _PYODIDE`). The only behavior change is `delvewheel` becoming the default Windows repair command in 4.0+ - that just bundles any pyo3 extension `.pyd` DLLs in the wheel, which is the right thing for canns-lib anyway.
- `Cargo.lock` is .gitignored (project is a library), so the wheel-build matrix is determined by the `Cargo.toml` `pyo3 = "0.28.2"` / `numpy = "0.28.0"` / `ndarray = "0.17"` triple plus the transitive constraint union - cibuildwheel 4.2.0 on fresh CI resolves the same `pyo3 0.28.3 / numpy 0.28.0 / ndarray 0.17.2` graph that v0.10.0 was built with, so no source changes are needed.

## [0.10.0] - 2026-08-08

### Added
- **Python 3.14 support.** Wheels for `cp314-*` are now published on PyPI; CI matrix adds a `3.14` job on Ubuntu, macOS, and Windows. `pyproject.toml` classifiers gain `Programming Language :: Python :: 3.14`. Uses `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` (already enabled) so the single abi3 wheel covers 3.11–3.14.

### Changed
- **PyO3 upgraded from 0.24.2 to 0.28.x** (resolved to 0.28.3 at lock time). PyO3 0.25–0.27 added Python 3.14 support; 0.27 was the first release tested against 3.14.0 final; 0.28 fixes an abi3 subclassing soundness bug. `pyo3-build-config` upgraded 0.20 to 0.28 in lockstep.
- **`rust-numpy` upgraded from 0.24.0 to 0.28.0** (resolved to 0.28.0 at lock time; 0.29 would require PyO3 0.29). Rust MSRV raised to 1.83 (matches PyO3 0.28 and `rust-numpy` 0.28). Local dev environment should be fine - current stable toolchains are 1.85+.
- **`ndarray` bumped from 0.16 to 0.17** (resolved to 0.17.2). numpy 0.28 keeps its `ndarray = ">= 0.15, <= 0.17"` upper bound, and 0.17.x is the only common ground between canns-lib and the rest of the (transitively-pinned) numpy 0.28 / pyo3 0.28 dep graph. Without this bump, fresh `cargo` resolves (i.e. CI, which doesn't read the local `Cargo.lock` because the project is a library) split ndarray into 0.16.1 (canns-lib) and 0.17.2 (numpy 0.28), which broke the `IntoPyArray` trait resolution on `ndarray::ArrayBase`. Zero code changes - only `src/spatial/{agent,environment}.rs` use `ndarray::Array2`, which is unchanged in 0.17.

### Breaking (Rust API)
- `pyo3::Python::with_gil(|py| { ... })` is renamed to `pyo3::Python::attach(|py| { ... })` in 5 call sites under `src/ripser/core/{algorithm,reduction}.rs` (PyO3 0.26 rename, kept working with deprecation until 0.28). Behavior is identical - `attach` is the GIL-aware counterpart of the same closure.
- `pyo3::PyObject` is replaced with `pyo3::Py<pyo3::PyAny>` in 13 call sites across `src/ripser/core/{algorithm,reduction}.rs` and `src/ripser/mod.rs` (PyO3 0.26 deprecated the type alias, 0.28 removed it). All occurrences are in `progress_callback` parameters and `results_to_python_dict` return type; the Python-level callback signature is unchanged, so Python callers see no difference.

No Python-level API or wheel ABI changes. `requires-python` stays at `>=3.11,<4.0`. Existing 0.9.x users on 3.11–3.13 can upgrade without code changes.

## [0.9.1] - 2026-08-08

### Documentation
- `README.md` Performance section rewritten with v0.9.0 cross-platform measurements (24 dense tests, n <= 300, maxdim ∈ {1, 2}, macOS arm64 + Linux x86_64 / 16-core A100); previously published numbers (2025-08) were stale.
- `README.md` adds a new section for the v0.9.0 `shuffle_null_model` FFI: 1733x–5081x median speedup vs the legacy `multiprocessing.Pool` path on a 24-cell T x N x n_shuffles grid (maxdim = 1), aggregate **484x**. Notes the semantic difference (raw spike-train Euclidean vs the full PCA + UMAP-denoise + nbs pipeline) and the auto-fallback when canns-lib lacks the FFI.
- `README.md` Citation section recommends the arXiv preprint ([arXiv:2606.27783](https://arxiv.org/abs/2606.27783)) as the primary citation, with the Zenodo archive as an optional version-specific citation. Adds an arXiv badge. (Replaces a stale dangling `benchmarks/ripiser/analysis/...` reference that no longer matches any current code path.)

### Changed
- `benchmarks/ripser/comprehensive_benchmark.py` no longer requires the legacy `canns_ripser` wheel to be installed. Adds a try/except shim that aliases `canns_lib.ripser` to `canns_ripser` when the legacy import fails, so `--fast` runs cleanly on a fresh `pip install canns-lib`. (The harness itself still compares `canns_lib.ripser.ripser` against `ripser.py`; this only changes what name the import binder resolves.)

### Infrastructure
- `.github/workflows/release.yml`: added a `concurrency: group: release-${{ github.ref }}, cancel-in-progress: false` block to prevent duplicate runs when a release tag is force-pushed shortly after the first run completes. The publish step now sets `skip-existing: true` on `pypa/gh-action-pypi-publish` so a re-run of the same tag logs "Skipping..." and exits 0 instead of failing with `400 File already exists` from PyPI.

## [0.9.0] - 2026-07-03

### Added
- New PyO3 function `canns_lib._ripser_core.shuffle_null_model(sspikes, t, n, num_shuffles, maxdim, thresh, coeff, seed)` for fast parallel shuffle null-model persistent homology. Replaces the per-shuffle `multiprocessing.Pool` + `ripser` loop used by downstream consumers (e.g., `canns` TDA shuffle analysis) with a single rayon-parallel Rust call. Supports `maxdim ∈ {0, 1, 2}`; falls through to `multiparty` callers on shape mismatch / FFI error.
- Reproducible baseline harness `benchmarks/ripser/phase_baseline.py` comparing canns-lib vs ripser.py across dense and sparse inputs, validating both **bar counts and per-dimension birth/death values** (not just counts) to catch "right bar count, wrong pairings" correctness regressions.
- Zero-apparent-pair optimisation path in `MatrixReducer` and `ColumnAssembler` (`is_in_zero_apparent_pair` + `get_zero_apparent_cofacet`/`facet`), enabling ripser-style clearing. Opt-in via env `CANNS_RIPSER_APPARENT=1`.
- Optional lock-free parallel reduction path (mod-2, no cocycles). Two correctness bugs in the prior version (filtration-rank ordering + emergent-pair shortcut) have been fixed; the path remains opt-in via `CANNS_RIPSER_USE_LOCKFREE=1` because it is currently 30x slower than the sequential reducer on this codebase (the Rips implicit-coboundary architecture doesn't materialise the full matrix the lock-free reducer would need). Left in-tree with the correctness fix for future investigation.

### Changed
- `EntryT` (and the derived `DiameterEntryT`) now pack `(index, coefficient)` into a single 64-bit word, halving the working-column memory footprint (24 to 16 bytes). This is the only micro-optimisation with measurable end-to-end impact on H1 reduction.
- `CofacetEnumerator` exposed as an associated type (GAT) on `HasCofacets`; `MatrixReducer` now uses the concrete `cofacet_enumerator` method instead of the boxed `make_enumerator`, eliminating the per-column heap allocation + vtable dispatch on the hot reduction path. Boxed `make_enumerator` remains as a default for dynamic-dispatch callers.
- `SimplexCoboundaryEnumerator` stores simplex vertices in an inline stack array (`[IndexT; 16]`) instead of a `Vec`, removing a second per-call allocation.
- `DiameterEntryT::cmp` now compares diameters by `to_bits()` instead of `f32::total_cmp`, removing NaN-aware branching from the heap comparator called on every sift.
- `Algorithm::compute_barcodes` enumerates + sorts edges once (during H0) and reuses them for the descending-order simplex list, eliminating one O(E) enumeration and one O(E log E) sort per call.
- `Phase 0/1` Python wrapper for dense distance-matrix inputs uses `np.triu_indices` instead of an O(n²) `np.meshgrid` + boolean mask per call. Now both copies of the distance matrix on the Rust side (entry) are coalesced in `MatrixReducer::new`, and the second matrix copy in `CompressedDistanceMatrix::convert_layout` is skipped when layout is already correct.
- PyO3 output no longer duplicates cocycles (`cocycles_by_dim` vs `flat_cocycles_by_dim` both returned previously) - only the flat form (the one downstream actually consumes) is returned.

### Fixed
- Lock-free parallel reducer (when enabled): ranks relabel so that "largest index = correct filtration-order pivot"; emergent-pair shortcut disabled to avoid producing right bar counts with wrong birth/death pairings (verified against ripser.py on dense and sparse inputs).

### Performance
Ripser vs ripser.py, cross-validated on **macOS arm64** (single benchmark) and **Linux x86_64 / 16-core A100 server** (LAN benchmark, `RAYON_NUM_THREADS=16`):

| | before | macOS 0.9.0 | Linux 0.9.0 |
|---|---|---|---|
| maxdim=1 median speedup | 0.53x | **0.63x** | **0.97x** |
| maxdim=2 median speedup | 0.98x | **1.10x** | **1.58x** (peak 1.74x) |
| Overall median | 0.79x | 0.79x | **1.30x** |

All 96 PyO3 Python tests + Rust unit tests pass; **counts and per-dim birth/death values match ripser.py exactly on both dense and sparse inputs** (see `benchmarks/ripser/phase_baseline.py`, which validates values not just counts to catch "right bar count, wrong pairings" correctness regressions).

The shuffle null-model FFI is typically 100-3000x faster than the equivalent `multiprocessing.Pool` path (T=100, N=40, 50 shuffles: 12 ms vs 31 s).

## [0.8.0] - 2026-06-05

### Added
- `Agent.pos` and `Agent.velocity` property setters - `agent.pos = [...]` and `agent.velocity = [...]` now go through PyO3 setters that preserve boundary projection, history sync, and head-direction normalization (PR #3)
- Top-level re-exports: `from canns_lib import Agent, Environment` no longer requires the `spatial` submodule (PR #3)
- `docs/SPATIAL_NAV_MODULE_DESIGN.md` design document, no longer gitignored (PR #3)
- Tests for property setters, rotational baseline consistency, deprecation warnings, and top-level re-exports (PR #3)

### Changed
- `Agent.set_position` and `Agent.set_velocity` are now deprecated; use the `pos` / `velocity` property setters instead. The Python wrapper emits a `DeprecationWarning`; the Rust pymethod is kept for source compatibility (PR #3)
- `Agent.set_forced_next_position` is now deprecated; use `agent.update(forced_next_position=...)` instead (PR #3)
- `python/canns_lib/spatial/__init__.py` now exposes `pos` / `position` (read-only) / `velocity` as Python-level `@property` so property assignment goes through a real setter instead of being silently shadowed by `__getattr__` (PR #3)
- `python/canns_lib/__init__.py` reads `__version__` from `importlib.metadata`; the `python/canns_lib/_version.py` shadow has been removed (PR #3)
- `Cargo.toml`: removed 8 unused dependencies (`sprs`, `indexmap`, `typed-arena`, `num-traits`, `thiserror`, dev-`approx`, dev-`criterion`, dev-`rand`); moved the `extension-module` PyO3 feature to an optional Cargo feature so `cargo test` works without flags (PR #3)
- `pyproject.toml` `[tool.maturin] features` now includes `extension-module` so `maturin develop` still builds a cdylib (PR #3)
- `example/try.py` now imports from `canns_lib.ripser` and tolerates a missing reference `ripser` install (PR #3)
- `docs/SPATIAL_NAV_MODULE_DESIGN.md` updated to match the actual source layout (`agent.rs` / `environment.rs` / `geometry.rs` / `state.rs` / `utils.rs`) (PR #3)
- `apply_set_velocity` uses `Vec::clone_from` to avoid two redundant heap allocations on each call (PR #3)
- `CLAUDE.md` documents the new `cargo test` behavior and the `extension-module` feature flag (PR #3)

### Fixed
- `set_velocity` did not update `prev_measured_velocity`, so the next `update()` computed `measured_rotational_velocity` against a stale baseline and recorded one bogus angular sample. The setter now moves the baseline in lock-step with the new velocity (PR #3)
- `cargo test --release` linker error with the `extension-module` feature enabled (PyO3 FAQ Option 1) (PR #3)
- `ZeroDivisionError` in `tests/test_complex_topology.py` sparse-vs-dense performance test (PR #2)

### Removed
- `src/ripser/ripser_old.rs` - 2,717 lines of dead, fully commented-out code (PR #3)
- `python/canns_lib/_version.py` - superseded by `importlib.metadata` (PR #3)
- `_ripser_core` and `_spatial_core` from `__all__`; they remain importable but are no longer part of the public API surface (PR #3)

## [0.7.0] - 2026-01-19

### Added
- Flexible plotting style system with three predefined styles: `simulation`, `scientific`, and `publication`
- `env.plot_environment()` method for visualizing spatial environments
- Full RatInABox API parity for agent parameter access (e.g., `agent.dt`, `agent.speed_mean`, `agent.speed_std`, `agent.rotational_velocity_std`)
- Property getters for direct access to agent configuration
- New `python/canns_lib/spatial/plotting_styles.py` module for plotting style definitions
- Example script `example/ratinabox_comparison.py` demonstrating RatInABox API compatibility (271 lines)
- Example script `example/style_comparison.py` showing all three plotting styles (110 lines)
- Test suite `tests/test_spatial_api_parity.py` for RatInABox API compatibility (77 lines)
- Comprehensive `CONTRIBUTING.md` with development setup, code style guidelines, testing procedures, and PR process (433 lines)

### Changed
- Enhanced `python/canns_lib/spatial/__init__.py` with plotting and API parity features (205 new lines)
- Updated `src/spatial/agent.rs` with property getter support (56 new lines)
- All plotting functions now support style parameter for consistent visualization

### Fixed
- Updated maintenance badge year in README.md to 2026

## [0.6.5] - 2025-XX-XX

Initial tracked release.

---

[0.8.0]: https://github.com/Routhleck/canns-lib/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Routhleck/canns-lib/compare/v0.6.5...v0.7.0
[0.6.5]: https://github.com/Routhleck/canns-lib/releases/tag/v0.6.5
