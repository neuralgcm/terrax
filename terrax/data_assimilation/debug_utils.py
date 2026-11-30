# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Helpers for interactive debugging of assimilation runs.

E.g. the value ranges of controls, gradients or noise tapes.  These block on
the device and are meant for notebooks and tests, not for code that runs under
`jax.jit`.
"""

from __future__ import annotations

import dataclasses
from typing import Mapping

import jax
import jax.numpy as jnp
from terrax.core import pytree_utils
from terrax.core import typing


@dataclasses.dataclass(frozen=True)
class LeafStats:
  """Summary statistics of an array, computed over its finite entries."""

  shape: tuple[int, ...]
  min: float
  max: float
  rms: float
  nonfinite_count: int

  def __str__(self) -> str:
    count = self.nonfinite_count
    nonfinite = f'  nonfinite={count}' if count else ''
    return (
        f'shape={self.shape}  min={self.min:+.3e}  max={self.max:+.3e}'
        f'  rms={self.rms:.3e}{nonfinite}'
    )


def tree_stats(tree: typing.Pytree) -> dict[str, LeafStats]:
  """Returns statistics of the floating point leaves of `tree`.

  Args:
    tree: Pytree of `cx.Field` or array leaves.

  Returns:
    `LeafStats` keyed by the dotted path of each leaf, e.g. `'state.x'`.
    Leaves that are not floating point (e.g. PRNG keys) are omitted.
  """
  stats = {}
  for path, x in jax.tree.leaves_with_path(pytree_utils.strip_fields(tree)):
    dtype = getattr(x, 'dtype', None)
    if dtype is None or not jnp.issubdtype(dtype, jnp.floating):
      continue
    finite = jnp.isfinite(x)
    name = jax.tree_util.keystr(path, simple=True, separator='.') or 'value'
    stats[name] = LeafStats(
        shape=tuple(x.shape),
        min=float(jnp.min(jnp.where(finite, x, jnp.inf))),
        max=float(jnp.max(jnp.where(finite, x, -jnp.inf))),
        rms=float(jnp.sqrt(jnp.mean(jnp.where(finite, x, 0.0) ** 2))),
        nonfinite_count=int(jnp.sum(~finite)),
    )
  return stats


def format_stats(stats: Mapping[str, LeafStats]) -> str:
  """Returns the output of `tree_stats` as a printable table."""
  if not stats:
    return '(no floating point leaves)'
  width = max(len(name) for name in stats)
  return '\n'.join(f'{k:{width}s}  {v}' for k, v in stats.items())
