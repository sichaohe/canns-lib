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

"""canns-lib ripser module: persistent homology of Vietoris-Rips filtrations.

`ripser` is `asaph.ripser`, re-exported under the name this package has always
had: the arguments of the function of that name in ripser.py, and a dictionary
of the same form. The engine is [ASAph](https://pypi.org/project/asaph/) since
1.0. What this module adds is the feature-shuffle null model.

Two switches moved with the engine: the auto-sparse kill switch
`CANNS_RIPSER_NO_AUTO_SPARSE` is `ASAPH_NO_AUTO_SPARSE` now, and
`progress_bar` is drawn by asaph's own progress bar rather than by the
`ProgressCallback` class that used to live here.

`fuzzy_union` left with the Rust engine in 1.0 and is no longer part of this
package.
"""

from asaph import ripser

from .shuffle import (
    InconsistentDimensionsError,
    ShuffleError,
    generate_offsets,
    shuffle_null_model,
)

__all__ = [
    "ripser",
    "InconsistentDimensionsError",
    "ShuffleError",
    "generate_offsets",
    "shuffle_null_model",
]
