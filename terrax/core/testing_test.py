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
"""Tests for testing helpers."""

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import testing
from terrax.core import transforms
from terrax.core import typing


class Counter(nnx.Module):
  """Module that counts steps in simulation state and, optionally, outside it.

  Attributes:
    steps: Number of `advance` calls, held in the simulation state.
    untagged_steps: Number of `advance` calls made with `count_untagged`, held
      in a variable that is not a part of the simulation state.
    forcing: Dynamic input.
    weights: Parameters, with a NaN entry that must compare as unchanged.
    key: Random key held outside of the simulation state.
    scale: NumPy constant, which `nnx.jit` writes back as an equal JAX array.
  """

  def __init__(self, count_untagged: bool = False):
    self.count_untagged = count_untagged
    self.steps = typing.Prognostic({'steps': cx.field(jnp.zeros(()))})
    self.untagged_steps = nnx.Variable({'steps': cx.field(jnp.zeros(()))})
    self.forcing = typing.DynamicInput(cx.field(jnp.zeros(())))
    self.weights = nnx.Param(jnp.array([1.0, jnp.nan]))
    self.key = nnx.Variable(jax.random.key(0))
    self.scale = nnx.Variable(np.array(0.1))

  def advance(self) -> None:
    self.steps.set_value({'steps': self.steps.get_value()['steps'] + 1})
    if self.count_untagged:
      untagged = self.untagged_steps.get_value()['steps']
      self.untagged_steps.set_value({'steps': untagged + 1})

  def update_dynamic_inputs(self, forcing: cx.Field) -> None:
    self.forcing.set_value(forcing)


def _scan_state_axes() -> nnx.StateAxes:
  """Returns scan axes that carry simulation state, as rollouts do."""
  return nnx.StateAxes({typing.SimulationVariable: nnx.Carry, ...: None})


def _advance_in_scan(module: Counter, steps: int) -> None:
  """Advances `module` in a scan that carries only its simulation state."""

  def body(carry, module, _):
    module.advance()
    return carry, None

  scan = nnx.scan(
      body,
      length=steps,
      in_axes=(nnx.Carry, _scan_state_axes(), 0),
      out_axes=(nnx.Carry, 0),
  )
  scan(jnp.zeros(()), module, jnp.zeros(steps))


class AssertOnlySimulationStateChangesTest(parameterized.TestCase):

  def test_passes_and_returns_result_when_simulation_state_changes(self):
    module = Counter()

    def advance_twice():
      module.advance()
      nnx.jit(lambda m: m.advance())(module)
      return 'result'

    result = testing.assert_only_simulation_state_changes(module, advance_twice)
    self.assertEqual(result, 'result')
    self.assertIsInstance(module.scale.get_value(), jax.Array)  # Rewritten.
    self.assertEqual(module.steps.get_value()['steps'].data, 2)

  @parameterized.named_parameters(
      dict(testcase_name='eager', advance=lambda m: m.advance()),
      dict(testcase_name='jit', advance=nnx.jit(lambda m: m.advance())),
  )
  def test_raises_naming_untagged_variable_changed_by_advance(self, advance):
    module = Counter(count_untagged=True)
    with self.assertRaisesRegex(AssertionError, 'untagged_steps') as raised:
      testing.assert_only_simulation_state_changes(
          module, lambda: advance(module)
      )
    message = str(raised.exception)
    for unchanged in ['weights', 'key', 'forcing', 'scale']:
      self.assertNotIn(unchanged, message)

  def test_scan_carrying_simulation_state_drops_the_reported_change(self):
    """The change that the helper reports is the one that rollouts lose."""
    module = Counter(count_untagged=True)
    _advance_in_scan(module, steps=3)
    self.assertEqual(module.steps.get_value()['steps'].data, 3)
    self.assertEqual(module.untagged_steps.get_value()['steps'].data, 0)

  def test_dynamic_inputs_must_be_explicitly_allowed(self):
    module = Counter()
    update = lambda: module.update_dynamic_inputs(cx.field(jnp.ones(())))
    with self.assertRaisesRegex(AssertionError, 'forcing'):
      testing.assert_only_simulation_state_changes(module, update)
    testing.assert_only_simulation_state_changes(
        module,
        update,
        allowed_to_change=(typing.SimulationVariable, typing.DynamicInput),
    )

  def test_raises_on_changed_dtype_or_structure(self):
    with self.subTest('dtype'):
      module = Counter()
      as_int = lambda: module.weights.set_value(jnp.array([1, 0]))
      with self.assertRaisesRegex(AssertionError, 'weights'):
        testing.assert_only_simulation_state_changes(module, as_int)
    with self.subTest('structure'):
      module = Counter()
      renamed = {'count': module.untagged_steps.get_value()['steps']}
      rename = lambda: module.untagged_steps.set_value(renamed)
      with self.assertRaisesRegex(AssertionError, 'untagged_steps'):
        testing.assert_only_simulation_state_changes(module, rename)

  def test_stream_norm_statistics_change_only_when_updating_stats(self):
    """`StreamNorm(update_stats=True)` is the documented calibration mode."""
    x = cx.SizedAxis('x', 3)
    inputs = {'u': cx.field(jnp.arange(6.0).reshape((2, 3)), 'batch', x)}
    norm = transforms.StreamNorm({'u': x})
    testing.assert_only_simulation_state_changes(norm, lambda: norm(inputs))
    norm.update_stats = True
    with self.assertRaisesRegex(AssertionError, 'stream_norm.means'):
      testing.assert_only_simulation_state_changes(norm, lambda: norm(inputs))


if __name__ == '__main__':
  absltest.main()
