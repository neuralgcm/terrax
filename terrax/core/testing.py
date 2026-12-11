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
"""Helpers for testing models and their components."""

from typing import Any, Callable, TypeVar

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import typing

T = TypeVar('T')

_Path = tuple[Any, ...]
_Snapshot = tuple[Any, list[np.ndarray]]  # Tree structure and leaf copies.


def _copy_leaf(leaf: Any) -> np.ndarray:
  """Returns a copy of `leaf` on the host that later updates cannot alter."""
  # Leaves are compared as the JAX arrays that computations see: `nnx`
  # transforms write back NumPy and Python values in this form.
  leaf = jnp.asarray(leaf)
  if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
    leaf = jax.random.key_data(leaf)  # Typed keys do not convert to numpy.
  return np.array(leaf)


def _snapshot_state(
    module: nnx.Module, state_filter: nnx.filterlib.Filter
) -> dict[_Path, _Snapshot]:
  """Returns copies of the values of `module` variables in `state_filter`."""
  # `nnx.pure` replaces variables by their values and keeps other array leaves.
  values = nnx.pure(nnx.state(module, state_filter))
  snapshots = {}
  for path, value in nnx.to_flat_state(values):
    leaves, structure = jax.tree.flatten(value)
    snapshots[path] = (structure, [_copy_leaf(leaf) for leaf in leaves])
  return snapshots


def _is_identical(before: _Snapshot, after: _Snapshot) -> bool:
  """Returns whether two snapshots have equal structure, dtypes and bits."""
  before_structure, before_leaves = before
  after_structure, after_leaves = after
  if before_structure != after_structure:
    return False
  return all(
      x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
      for x, y in zip(before_leaves, after_leaves, strict=True)
  )


def assert_only_simulation_state_changes(
    module: nnx.Module,
    fn: Callable[[], T],
    *,
    allowed_to_change: nnx.filterlib.Filter = typing.SimulationVariable,
) -> T:
  """Asserts that calling `fn` changes only the simulation state of `module`.

  Rollouts carry `typing.SimulationVariable`s between steps and close over all
  other state of a model, so a value written to any other variable while a model
  is run is silently discarded by them (see `typing.SimulationVariable`). This
  check runs `fn` eagerly, where such writes do take effect, and reports them.

  Values are compared bit for bit after conversion to JAX arrays, including
  their dtypes and the structure of pytree values. A NumPy or Python value that
  an `nnx` transform writes back as a JAX array is hence unchanged, and
  differences beyond the precision of JAX arrays (float32 unless x64 is
  enabled) are not detected. `fn` should call compiled code through `nnx`
  transforms such as `nnx.jit`, which propagate variable updates to `module`.

  The check passes trivially for a module that has no variables other than
  those in `allowed_to_change`.

  Args:
    module: Module whose state is checked, typically a model.
    fn: Callable that exercises `module`, e.g. by calling `assimilate`,
      `advance` and `observe`.
    allowed_to_change: Filter selecting the variables of `module` that `fn` may
      change. Pass `(typing.SimulationVariable, typing.DynamicInput)` if `fn`
      calls `update_dynamic_inputs`.

  Returns:
    The value returned by `fn`.

  Raises:
    AssertionError: If a variable of `module` that is not selected by
      `allowed_to_change` was changed, added or removed by `fn`.
  """
  checked = nnx.Not(allowed_to_change)
  before = _snapshot_state(module, checked)
  result = fn()
  after = _snapshot_state(module, checked)

  problems = []
  for path in sorted(before.keys() | after.keys(), key=str):
    name = '.'.join(str(part) for part in path)
    if path not in after:
      problems.append(f'{name} (removed, or now allowed to change)')
    elif path not in before:
      problems.append(f'{name} (added, or previously allowed to change)')
    elif not _is_identical(before[path], after[path]):
      problems.append(f'{name} (value changed)')
  if problems:
    raise AssertionError(
        f'Variables not selected by {allowed_to_change=} changed:\n  '
        + '\n  '.join(problems)
    )
  return result
