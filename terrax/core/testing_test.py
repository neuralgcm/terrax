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
    offset: Array that is a part of the module state without a variable.
    key: Random key held outside of the simulation state.
    scale: NumPy constant, which `nnx.jit` writes back as an equal JAX array.
  """

  def __init__(self, count_untagged: bool = False):
    self.count_untagged = count_untagged
    self.steps = typing.Prognostic({'steps': cx.field(jnp.zeros(()))})
    self.untagged_steps = nnx.Variable({'steps': cx.field(jnp.zeros(()))})
    self.forcing = typing.DynamicInput(cx.field(jnp.zeros(())))
    self.weights = nnx.Param(jnp.array([1.0, jnp.nan]))
    self.offset = nnx.data(jnp.ones(()))  # State that is not a variable.
    self.key = nnx.Variable(jax.random.key(0))
    self.scale = nnx.Variable(np.array(0.1))

  def advance(self) -> None:
    self.steps.set_value({'steps': self.steps.get_value()['steps'] + 1})
    if self.count_untagged:
      untagged = self.untagged_steps.get_value()['steps']
      self.untagged_steps.set_value({'steps': untagged + 1})

  def update_dynamic_inputs(self, forcing: cx.Field) -> None:
    self.forcing.set_value(forcing)


class AssertOnlySimulationStateChangesTest(parameterized.TestCase):

  def test_passes_and_returns_result_when_simulation_state_changes(self):
    module = Counter()

    def advance_twice():
      module.advance()
      nnx.jit(lambda m: m.advance())(module)
      return 'result'

    result = testing.assert_only_simulation_state_changes(module, advance_twice)
    self.assertEqual(result, 'result')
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
    for unchanged in ['weights', 'offset', 'key', 'forcing', 'scale']:
      self.assertNotIn(unchanged, message)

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

  def test_raises_on_changed_array_that_is_not_a_variable(self):
    module = Counter()

    def change_offset():
      module.offset = nnx.data(jnp.zeros(()))

    with self.assertRaisesRegex(AssertionError, 'offset'):
      testing.assert_only_simulation_state_changes(module, change_offset)

  def test_raises_on_changed_dtype_or_structure(self):
    with self.subTest('dtype'):
      module = Counter()
      # Zeros of both dtypes have the same bytes, so only the dtype differs.
      module.weights.set_value(jnp.zeros(2, jnp.float32))
      as_int = lambda: module.weights.set_value(jnp.zeros(2, jnp.int32))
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
