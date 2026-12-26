# Copyright 2025 Sichao He
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
canns-lib: High-performance computational acceleration library for CANNS

This library provides optimized Rust implementations for various computational tasks
needed by the CANNS (Continuous Attractor Neural Networks) package, including:

- spatial: RatInABox-compatible spatial navigation (Environment / Agent)

Persistent homology is not computed here: `canns_lib.ripser` re-exports
`asaph.ripser` (<https://pypi.org/project/asaph/>) and adds the feature-shuffle
null model on top of it.

All modules are designed for high performance while maintaining easy-to-use Python APIs.
"""

# Import the Rust extension module - this makes _spatial_core available
from .canns_lib import _spatial_core  # noqa: F401

# Import Python wrapper modules
from . import ripser, spatial
from .spatial import Agent, Environment

try:
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version("canns-lib")
except Exception:  # pragma: no cover - source tree without installed metadata
    __version__ = "0.0.0+unknown"

__all__ = [
    "ripser",
    "spatial",
    "Agent",
    "Environment",
    "__version__",
]
