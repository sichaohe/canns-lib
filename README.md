# canns-lib

[![CI](https://github.com/Routhleck/canns-lib/workflows/CI/badge.svg)](https://github.com/Routhleck/canns-lib/actions)
[![PyPI version](https://badge.fury.io/py/canns-lib.svg)](https://badge.fury.io/py/canns-lib)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[<img src="https://badges.ws/badge/status-beta-yellow" />](https://github.com/routhleck/canns-lib)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/canns-lib)
[<img src="https://badges.ws/maintenance/yes/2026" />](https://github.com/routhleck/canns-lib)

<picture><img src="https://badges.ws/github/release/routhleck/canns-lib" /></picture>
<picture><img src="https://badges.ws/github/license/routhleck/canns-lib" /></picture>
[![DOI](https://zenodo.org/badge/1039893333.svg)](https://doi.org/10.5281/zenodo.17465788)
[![arXiv](https://img.shields.io/badge/arXiv-2606.27783-b31b1b.svg)](https://arxiv.org/abs/2606.27783)

<picture><img src="https://badges.ws/github/stars/routhleck/canns-lib?logo=github" /></picture>
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/canns-lib?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/canns-lib)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Routhleck/canns-lib)
[<img src="https://badges.ws/badge/Buy_Me_a_Coffee-ff813f?icon=buymeacoffee" />](https://buymeacoffee.com/forrestcai6)

High-performance computational acceleration library for [CANNs](https://github.com/Routhleck/canns) (Continuous Attractor Neural Networks): a Rust spatial-navigation backend with Python bindings, and persistent homology through [ASAph](https://pypi.org/project/asaph/).

## Overview

canns-lib provides computational backends for the CANNS Python package. Since 1.0 it ships one Rust backend, spatial navigation, and re-exports ASAph's persistent-homology engine under the module name `canns_lib.ripser` this package has always exposed. The Rust Ripser engine, its CUDA kernels and the benchmark harness that measured it left this repository in 1.0; they belong to ASAph now.

## Modules

### 🔬 Persistent homology (ASAph)

`canns_lib.ripser.ripser` **is** `asaph.ripser` — the same function object,
with the arguments of the function of that name in ripser.py and a result
dictionary of the same form. `asaph>=1.0,<2` is a hard dependency and is
installed with this package; the engine, its options and its performance work
are documented by [ASAph](https://pypi.org/project/asaph/).

```python
import numpy as np
from canns_lib.ripser import ripser

data = np.random.rand(100, 3)
result = ripser(data, maxdim=2)
print([len(diagram) for diagram in result["dgms"]])
```

#### What changed for callers in 1.0

- **`canns_lib._ripser_core` is gone.** `import canns_lib._ripser_core` now
  raises `ImportError`. Its `fuzzy_union` kernel and the refusal stub for the
  removed native shuffle went with it.
- **`fuzzy_union` is no longer part of this package.** CANNs is gaining its own
  implementation of that kernel; see
  [the shuffle and kernel guide](docs/shuffle.md).
- **`coeff` is capped at 251.** asaph refuses a larger modulus with
  `ValueError: Modulus must be a prime between 2 and 251`; 0.12.0 accepted 257
  and 997.
- **A negative distance in a distance matrix is refused** with a `ValueError`
  naming the pair. 0.12.0 accepted it.
- **Two warnings 0.12.0 did not emit**: a square `X` passed without
  `distance_matrix=True` is taken as a point set, and a sparse distance matrix
  that lists pairs only below the diagonal says so.
- **`CANNS_RIPSER_NO_AUTO_SPARSE` is `ASAPH_NO_AUTO_SPARSE`.** The engine's own
  switches (`CANNS_RIPSER_STATS`, `CANNS_RIPSER_USE_LOCKFREE`,
  `CANNS_RIPSER_APPARENT`) no longer exist, because the code they switched on
  is no longer here.
- **Barcodes are not guaranteed to be bit-identical to 0.12.0.** asaph compares
  distances as float32, as its documentation states, but it does not convert a
  point cloud to float32 before computing distances the way 0.12.0 did, so a
  bar that sits exactly on a threshold can differ.

#### Shuffle null models with explicit parameters

`canns_lib.ripser.shuffle_null_model` independently circular-shifts each
feature column, computes distances between rows, and runs Ripser. Its metric
and persistence options are explicit:

```python
from canns_lib.ripser import ripser, shuffle_null_model

# X has shape (timepoints, features).
real = ripser(X, metric="cosine", maxdim=2, coeff=47)
null = shuffle_null_model(
    X,
    num_shuffles=100,
    metric="cosine",
    maxdim=2,
    coeff=47,
    seed=17,
)
```

This generic feature-space null does **not** perform the complete ASA
analysis. The companion [CANNs PR #103](https://github.com/Routhleck/canns/pull/103)
keeps activity selection, standardization, PCA, density selection and graph
construction in CANNs, configured through `TDAConfig` and rerun each round.
Do not substitute a shuffle of an already processed point cloud for that
full workflow. Independent column shifts also do not define a valid null
for a precomputed distance matrix, so `distance_matrix=True` is rejected.

Explicit `shifts` support exact replay; `generate_offsets` exposes the same
offset generation for application workflows. `max_workers=1` is the default,
with bounded thread concurrency available. Failed rounds raise with replay
information instead of contributing zero or disappearing from the null.

The default result is a per-dimension list of maximum **finite** lifetimes.
`return_details=True` also returns shifts, essential-class counts and complete
diagrams. Finite maxima alone do not test essential classes.

The private `_ripser_core.shuffle_null_model` computed a different
neuron-distance null and is gone with its module. Its timing ratios against
the full ASA workflow were not measurements of the same analysis and are no
longer presented as acceleration results. Downstream ASA callers must use the
coordinated CANNs update.

See [the shuffle API and migration guide](docs/shuffle.md) for contracts,
memory costs and examples. The generic shuffle API alone does not establish
agreement with the ASA workflow or any paper.

### 🧭 Spatial Navigation (RatInABox parity)

Accelerated reimplementation of RatInABox environments and agents with PyO3/
Rust. Supports solid and periodic boundaries, arbitrary polygons, holes, and
thigmotaxis wall-following.

#### Performance Snapshot

The spatial backend delivers ~700x runtime speedups vs. the pure-Python
reference when integrating long trajectories.  Benchmarked with
`benchmarks/spatial/step_scaling_benchmark.py` (`dt=0.02`, repeats=1).

| Steps | RatInABox Runtime | canns-lib Runtime | Speedup |
|------:|------------------:|------------------:|--------:|
| 10²   | 0.020 s | <0.001 s | 477x |
| 10³   | 0.190 s | <0.001 s | 713x |
| 10⁴   | 1.928 s | 0.003 s | 732x |
| 10⁵   | 19.481 s | 0.027 s | 718x |
| 10⁶   | 192.775 s | 0.266 s | 726x |

![Spatial Runtime Scaling](benchmarks/spatial/step_scaling_runtime.png)

![Spatial Speedup Scaling](benchmarks/spatial/step_scaling_speedup.png)

Plots and CSV summaries are emitted to `benchmarks/spatial/outputs/`.

#### Highlights

- **Full parity** with RatInABox API (Environment, Agent, trajectory import/export)
- **Polygon & hole support** with adaptive projection and wall vectors
- **Parity comparison tools** in `example/trajectory_comparison.py`
- **Visualization utilities**: drop-in replacements for RatInABox's plotting
  helpers (trajectory, heatmaps, histograms)
- **Benchmark scripts** for long-step drift and speedup under
  `benchmarks/spatial/`

#### Visualization Helpers

```python
from canns_lib import spatial

env = spatial.Environment(dimensionality="2D", boundary_conditions="solid")
agent = spatial.Agent(env, rng_seed=2025)

for _ in range(2_000):
    agent.update(dt=0.02)

# Trajectory with RatInABox-style colour fading and agent marker
agent.plot_trajectory(color="changing", colorbar=True)

# Other helpers mirror RatInABox naming
agent.plot_position_heatmap()
agent.plot_histogram_of_speeds()
agent.plot_histogram_of_rotational_velocities()
```

See `example/spatial_plotting_demo.py` for a full script that produces the
trajectory, heatmap, and histogram figures showcased above.

#### Drift Velocity Control

Guide agent movement toward target directions while maintaining natural stochastic motion (matches RatInABox API):

```python
# Basic drift usage
agent.update(
    dt=0.02,
    drift_velocity=[0.05, 0.02],  # Target velocity vector
    drift_to_random_strength_ratio=5.0  # Drift strength relative to random motion
)
```

**Parameters**:
- `drift_velocity`: Target velocity vector (must match environment dimensionality)
- `drift_to_random_strength_ratio`: Controls balance between drift and randomness
  - `0.0` = pure random motion (no drift)
  - `1.0` = equal weighting (default)
  - `> 1.0` = stronger drift toward target

**Use cases**: Goal-directed navigation, reinforcement learning, biased exploration.

See `example/drift_velocity_demo.py` for detailed examples with visualizations.

### 🚀 Coming Soon

- **Dynamics**: High-performance dynamics computation for neural networks
- And more...

## Installation

### From PyPI (Recommended)
```bash
pip install canns-lib
```

### From Source
```bash
git clone https://github.com/Routhleck/canns-lib.git
cd canns-lib
pip install maturin
maturin develop --release
```

## Quick Start

### Using the Ripser Module

```python
import numpy as np
from canns_lib.ripser import ripser

# Generate sample data
data = np.random.rand(100, 3)

# Compute persistence diagrams
result = ripser(data, maxdim=2)
diagrams = result['dgms']

print(f"H0: {len(diagrams[0])} features")
print(f"H1: {len(diagrams[1])} features")
print(f"H2: {len(diagrams[2])} features")
```

### Advanced Options

```python
# High-performance computation with progress tracking
result = ripser(
    data,
    maxdim=2,
    thresh=1.0,                    # Distance threshold
    coeff=2,                       # Coefficient field Z/2Z
    do_cocycles=True,              # Compute representative cycles
    verbose=True,                  # Detailed output
    progress_bar=True,             # Show progress
    progress_update_interval=1.0   # Update every second
)

# Access results
diagrams = result['dgms']          # Persistence diagrams
cocycles = result['cocycles']      # Representative cocycles
num_edges = result['num_edges']    # Number of edges in complex
```

### Sparse Matrix Support

```python
from scipy import sparse

# Create sparse distance matrix
row = [0, 1, 2]
col = [1, 2, 0]
data = [1.0, 1.5, 2.0]
sparse_dm = sparse.coo_matrix((data, (row, col)), shape=(3, 3))

# Compute with sparse matrix (automatically detected)
result = ripser(sparse_dm, distance_matrix=True, maxdim=1)
```
## Compatibility

`canns_lib.ripser.ripser` is `asaph.ripser`: the call signature of the
function of that name in ripser.py, and a result dictionary of the same form.
The differences from canns-lib 0.12.0 are listed under
[What changed for callers in 1.0](#what-changed-for-callers-in-10).

```python
import asaph
from canns_lib.ripser import ripser

assert ripser is asaph.ripser
```

## Development

### Building from Source

```bash
# Prerequisites
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
pip install maturin

# Build and install
git clone https://github.com/Routhleck/canns-lib.git
cd canns-lib
maturin develop --release

# Run tests
python -m pytest tests/ -v
```

### Running Benchmarks

```bash
python benchmarks/spatial/step_scaling_benchmark.py
```

The ripser benchmark tree (`benchmarks/ripser/`) left with the engine in 1.0:
the head-to-head harness against `ripser++`, the standard suite, the scale
scan and the grid-cell corpus characterisation are not in this repository any
more. Benchmarking persistent homology is ASAph's job.

## Technical Details

### What is built here

- **`src/spatial/`** — the Rust backend: `Environment`/`Agent` with geometry
  helpers, OU dynamics, wall vectors and history export.
- **`src/lib.rs`** — registers the `canns_lib` PyModule and its
  `_spatial_core` submodule.
- **`python/canns_lib/`** — the Python layer: `spatial` forwards to the Rust
  extension, `ripser` re-exports `asaph.ripser` and adds
  `shuffle_null_model`.
- **ASAph** — computes the persistence. Nothing in this repository reduces a
  filtration any more.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

## Citation

If you use canns-lib in your research, please cite the toolkit paper (which describes both `canns` and `canns-lib`):

```bibtex
@misc{he2026canns,
  title        = {CANNs: A Toolkit for Research on Continuous Attractor Neural Networks},
  author       = {He, Sichao and
                  Tuerhong, Aiersi and
                  She, Shangjun and
                  Chu, Tianhao and
                  Wu, Yuling and
                  Zuo, Junfeng and
                  Wu, Si},
  year         = 2026,
  eprint       = {2606.27783},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.NC},
  doi          = {10.48550/arXiv.2606.27783},
  url          = {https://arxiv.org/abs/2606.27783}
}
```

**Plain text:**
> He, S., Tuerhong, A., She, S., Chu, T., Wu, Y., Zuo, J., & Wu, S. (2026). CANNs: A Toolkit for Research on Continuous Attractor Neural Networks. arXiv:2606.27783. https://arxiv.org/abs/2606.27783

If you want to cite this Rust backend specifically, you can additionally reference the Zenodo archive:

```bibtex
@software{canns_lib,
  title={canns-lib: High-Performance Computational Acceleration Library for CANNS},
  author={He, Sichao},
  url={https://github.com/Routhleck/canns-lib},
  year={2025}
}
```

## Acknowledgments

- **Ulrich Bauer**: Original Ripser algorithm and C++ implementation
- **Christopher Tralie & Nathaniel Saul**: ripser.py Python implementation
- **ASAph**: the persistent-homology engine this package uses since 1.0
- **Rust community**: Amazing ecosystem of high-performance libraries

## Related Projects

- [ASAph](https://pypi.org/project/asaph/): persistent homology behind `canns_lib.ripser`
- [Ripser](https://github.com/Ripser/ripser): Original C++ implementation
- [ripser.py](https://github.com/scikit-tda/ripser.py): Python bindings for Ripser
- [CANNS](https://github.com/Routhleck/canns): Continuous Attractor Neural Networks
- [scikit-tda](https://github.com/scikit-tda): Topological Data Analysis in Python
