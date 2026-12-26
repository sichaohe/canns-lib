# Repository Guidelines

## Current Direction (2026-12-26)
The persistent-homology engine moved to [ASAph](https://pypi.org/project/asaph/)
in 1.0: `canns_lib.ripser.ripser is asaph.ripser`, and `canns_lib._ripser_core`,
the Rust engine, its CUDA kernels and the ripser benchmark tree are gone from
this repository. What is left here is the spatial backend and the shuffle
wrapper around ASAph. See `CLAUDE.md` for the full note.

## Project Structure & Module Organization
The project builds from a single `Cargo.toml`. All Rust sources live under `src/`:
- `src/lib.rs` registers the unified `canns_lib` PyModule and exposes the spatial submodule.
- `src/spatial/` contains the RatInABox-inspired spatial navigation backend exported as `canns_lib._spatial_core`.
Python bindings live in `python/canns_lib/` (top-level package plus `ripser/` and `spatial/` shims). Docs are in `docs/`, the spatial benchmark in `benchmarks/spatial/`, and Python tests in `tests/`. Do not commit build artefacts (`target/`, `dist/`).

## Build, Test, and Development Commands
- `PYO3_PYTHON=$(which python) maturin develop --release` - build the crate and install editable Python bindings; ensure the env points at your active interpreter.
- `cargo check` - fast validation of the Rust tree.
- `cargo test --release` - run the Rust unit tests of the spatial module.
- `python -m pytest tests -v` - execute the Python surface tests; keep spatial fixtures and shuffle contracts covered.
- `python benchmarks/spatial/step_scaling_benchmark.py` - reproduce the spatial speedup claims prior to publishing performance numbers.

## Coding Style & Naming Conventions
Adopt Rust 2021 idioms with `cargo fmt` / `cargo clippy --all-targets -D warnings` before PRs. Maintain `snake_case` for functions, `PascalCase` for types, and all-caps constants. Keep spatial naming aligned with RatInABox (e.g., `sample_positions`, `update`) and expose Python type hints mirroring the Rust API.

## Testing Guidelines
Python regression tests live in `tests/`; mirror RatInABox fixtures when validating spatial behaviour and include trajectory golden files seeded for determinism. Run `pytest` alongside `cargo test` before PR submission. Persistence behaviour is ASAph's to test; the only check of it here is `tests/test_ripser_is_asaph.py`. Add property-based tests in Rust (`proptest`) for geometry or stochastic logic when practical.

## Commit & Pull Request Guidelines
Use concise, imperative commit messages (`Add spatial Environment sampler`). Split logic, tests, and docs when feasible. PRs should explain motivation, highlight API changes, link issues, and attach performance or rendering evidence when altering behaviour. Mention any required environment flags (e.g., `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`) so CI mirrors local builds.

## Security & Configuration Tips
Document any new environment variables in `README.md` and keep secrets out of the repo-use local `.env` files ignored by git. Validate against Python 3.11+ (per `pyproject.toml`) and ensure `RUSTFLAGS` tweaks are echoed in PR descriptions so CI mirrors local builds.
