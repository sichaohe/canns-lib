# CLAUDE.md

Guidance for Claude Code when hacking on **canns-lib**.

## Project Overview

canns-lib is a single Rust crate that exports one PyO3 submodule into the Python package `canns_lib`:

- **Spatial** (`src/spatial/`) – RatInABox-inspired spatial navigation backend (`canns_lib._spatial_core`).
- **Python layer** (`python/canns_lib/`) – `spatial` forwards to the Rust extension; `ripser` re-exports `asaph.ripser` and adds the feature-shuffle null model.

Persistent homology is **not** implemented here. Since 1.0 the engine is [ASAph](https://pypi.org/project/asaph/), a hard dependency (`asaph>=1.0,<2`); `canns_lib.ripser.ripser is asaph.ripser`. The Rust Ripser engine, its CUDA kernels, the feature flags that tuned it, the benchmark tree that measured it and the `canns_lib._ripser_core` module are gone from this repository. Questions about barcodes, cocycles, engine performance or the ripser benchmarks belong to ASAph.

`src/lib.rs` registers the PyO3 package and wires the spatial submodule into a single artifact. All Rust code lives under `src/`; there is no multi-crate workspace.

## Development Commands

### Build & Install
```bash
pip install maturin
source .venv/bin/activate  # if using the repo's venv
PYO3_PYTHON="$VIRTUAL_ENV/bin/python" maturin develop        # debug build
PYO3_PYTHON="$VIRTUAL_ENV/bin/python" maturin develop --release
```

### Rust Checks & Tests
```bash
cargo check                              # fast compile check
cargo fmt                                # rustfmt the tree
cargo clippy --all-targets -- -D warnings
# `extension-module` is intentionally NOT in the default feature set, so
# `cargo test` links against libpython and "just works" (PyO3 FAQ Option 1).
cargo test --release                     # runs the spatial Rust tests
# To run tests with the extension-module feature enabled (e.g. for parity
# checks with maturin builds), use:
cargo test --release --features extension-module
```

### Python Tests & Benchmarks
```bash
python -m pytest tests -v
python benchmarks/spatial/step_scaling_benchmark.py
```

### Packaging
```bash
PYO3_PYTHON="$VIRTUAL_ENV/bin/python" maturin build --release --strip --out dist
```

## Repository Layout
```
canns-lib/
|-- Cargo.toml             # Single crate manifest
|-- src/
|   |-- lib.rs             # Registers PyO3 package and the spatial submodule
|   `-- spatial/           # Spatial navigation implementation
|-- python/canns_lib/
|   |-- __init__.py        # Re-export ripser, spatial, __version__
|   |-- ripser/            # asaph re-export + shuffle null model
|   `-- spatial/           # Python shim for spatial backend
|-- benchmarks/spatial/    # Spatial benchmark script and plots
|-- docs/                  # Design docs (spatial module plan, shuffle guide)
`-- tests/                 # Python regression tests
```

## What the work is now (2026-12-26)

The engine work moved to ASAph with the engine. What is left here is the
spatial backend and the shuffle wrapper around ASAph, so a change is judged by
what it does to spatial parity with RatInABox and to the shuffle contracts in
`docs/shuffle.md`.

The grid-cell corpus, the standard suite, the scale scan and the head-to-head
against ripser++ are ASAph's benchmarks now; the harness that produced their
tables left this repository in 1.0.

## Implementation Notes

### Python Layer
- `python/canns_lib/__init__.py` exposes `ripser`, `spatial`, and `__version__` (read from the installed distribution metadata).
- `python/canns_lib/ripser/__init__.py` re-exports `asaph.ripser` and the shuffle API.
- `python/canns_lib/spatial/__init__.py` forwards to the Rust extension and warns if it is missing.

### Rust Layer
- `src/lib.rs` defines the `canns_lib` PyModule and registers `_spatial_core`.
- `src/spatial/mod.rs` implements `Environment`/`Agent` with geometry helpers, OU dynamics, history export, and unit tests.

## Feature Flags
- `extension-module` (Cargo feature, off by default) makes PyO3 build a cdylib suitable for `import` from Python. Maturin enables it automatically via `[tool.maturin] features` in `pyproject.toml`. Enabling it during a plain `cargo test` run will break the link on macOS/Linux because the resulting binary does not pull in `libpython`.
- It is the only feature left. The engine and the flags that tuned it (`parallel`, `hugepage`, `gpu`, `binary-heap`, `legacy-auto-sparse`, `mimalloc` and the statistics probes) are gone.

## Testing Strategy
- Keep Python tests in `tests/` aligned with RatInABox expectations and the shuffle contracts; seed randomness for determinism.
- Add Rust unit/property tests in `src/spatial/` for geometric and stochastic behaviour.
- Persistence behaviour is ASAph's to test. The only check of it here is `tests/test_ripser_is_asaph.py`, which pins `canns_lib.ripser.ripser is asaph.ripser`.

## Contribution Tips
- Maintain RatInABox API parity in the spatial module (method signatures, parameter names, history format).
- Document new env vars or build requirements in `README.md` / `docs/`.
- Provide updated benchmarks or screenshots for performance/UI changes.

## Repository Hygiene

- **Every change carries its own cleanup.** A commit that leaves a dead script,
  a superseded copy or a stale table behind is not finished. Delete it in the
  same commit, or say in the commit message why it stays.
- **Work on a branch.** `master` carries released work; a change goes on a
  branch and lands through a PR.
- **A measurement script's semantics do not change.** The same input must
  produce the same table. If a refactor is meant to preserve the output, say
  how that was checked; if it is meant to change the output, say what changed
  and re-measure every table that depended on it.
- **Persistence belongs to ASAph.** A second implementation of the engine, or
  a second ripser benchmark tree, is what 1.0 removed; do not add one back.
