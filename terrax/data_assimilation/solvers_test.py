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
from absl.testing import absltest
import coordax as cx
import jax.numpy as jnp
import numpy as np
import optax
from terrax.data_assimilation import solvers


I = cx.LabeledAxis('i', np.arange(3))


def _quadratic():
  """J(v) = ½‖v_a - c_a‖² + ½‖v_b - c_b‖², with the targets in `fixed`."""

  def fn(controls, fixed):
    terms = {}
    for group, values in controls.items():
      diff = values['v'] - fixed[group]
      terms[group] = 0.5 * jnp.sum(diff.data**2)
    return sum(terms.values()), terms

  fixed = {
      'a': cx.field(jnp.array([1.0, 2.0, 3.0]), I),
      'b': cx.field(jnp.array([-1.0, 0.0, 1.0]), I),
  }
  initial = {
      'a': {'v': cx.field(jnp.zeros(3), I)},
      'b': {'v': cx.field(jnp.zeros(3), I)},
  }
  return solvers.Objective(fn, fixed), initial, fixed


class ObjectiveTest(absltest.TestCase):

  def test_value_and_grad(self):
    objective, initial, fixed = _quadratic()
    total, terms = objective(initial)
    np.testing.assert_allclose(total, 0.5 * (14.0 + 2.0))
    self.assertCountEqual(terms, ['a', 'b'])
    total, _, grads = objective.value_and_grad(initial)
    np.testing.assert_allclose(total, 8.0)
    np.testing.assert_allclose(grads['a']['v'].data, -fixed['a'].data)

  def test_with_fixed_shares_compiled_function(self):
    objective, initial, fixed = _quadratic()
    shifted = objective.with_fixed(
        {k: v + 1.0 for k, v in fixed.items()}
    )
    self.assertIs(shifted.fn, objective.fn)
    self.assertGreater(float(shifted(initial)[0]), float(objective(initial)[0]))


class GradientDescentTest(absltest.TestCase):

  def test_converges_on_a_quadratic(self):
    objective, initial, fixed = _quadratic()
    solver = solvers.GradientDescent(
        optax.sgd(0.5), n_steps=50, record_history=True
    )
    result = solver.minimize(objective, initial)
    self.assertIsNone(result.nonfinite_step)
    self.assertLen(result.costs, 50)
    self.assertLess(result.costs[-1], 1e-6)
    np.testing.assert_allclose(
        result.controls['a']['v'].data, fixed['a'].data, atol=1e-3
    )
    self.assertCountEqual(result.terms, ['a', 'b'])
    self.assertCountEqual(result.gradient_norms, ['a.v', 'b.v'])
    self.assertLen(result.gradient_norms['a.v'], 50)
    np.testing.assert_allclose(
        result.gradient_norms['a.v'][0], np.linalg.norm(fixed['a'].data)
    )

  def test_records_only_costs_by_default(self):
    objective, initial, _ = _quadratic()
    result = solvers.GradientDescent(optax.sgd(0.5), n_steps=3).minimize(
        objective, initial
    )
    self.assertLen(result.costs, 3)
    self.assertEmpty(result.terms)
    self.assertEmpty(result.gradient_norms)
    self.assertEmpty(result.snapshots)

  def test_invokes_callback_at_every_step(self):
    objective, initial, _ = _quadratic()
    logged = []
    solver = solvers.GradientDescent(optax.sgd(0.1), n_steps=3)
    result = solver.minimize(
        objective,
        initial,
        callback=lambda step, total, terms: logged.append((step, total, terms)),
    )
    self.assertEqual([step for step, _, _ in logged], [0, 1, 2])
    for (_, total, terms), cost in zip(logged, result.costs):
      np.testing.assert_allclose(total, cost)
      self.assertCountEqual(terms, ['a', 'b'])

  def test_keeps_snapshots_of_one_continuous_run(self):
    objective, initial, _ = _quadratic()
    solver = solvers.GradientDescent(
        optax.adam(0.1), n_steps=6, snapshot_every=2
    )
    result = solver.minimize(objective, initial)
    self.assertEqual(list(result.snapshots), [2, 4, 6])
    np.testing.assert_array_equal(
        result.snapshots[6]['a']['v'].data, result.controls['a']['v'].data
    )
    # A snapshot is the state of the same run, not of a restarted shorter one.
    shorter = solvers.GradientDescent(optax.adam(0.1), n_steps=4)
    np.testing.assert_allclose(
        result.snapshots[4]['a']['v'].data,
        shorter.minimize(objective, initial).controls['a']['v'].data,
    )
    self.assertEmpty(
        solvers.GradientDescent(optax.adam(0.1), n_steps=4)
        .minimize(objective, initial)
        .snapshots
    )

  def test_stops_on_nonfinite(self):
    def fn(controls, fixed):
      del fixed
      value = jnp.sum(controls['a']['v'].data) * jnp.nan
      return value, {'nan': value}

    initial = {'a': {'v': cx.field(jnp.zeros(3), I)}}
    objective = solvers.Objective(fn, fixed=None)
    solver = solvers.GradientDescent(optax.sgd(0.1), n_steps=10)
    result = solver.minimize(objective, initial)
    self.assertEqual(result.nonfinite_step, 0)
    self.assertLen(result.costs, 1)
    # The controls of the last finite step are kept.
    np.testing.assert_array_equal(result.controls['a']['v'].data, 0.0)

  def test_projects_updates_onto_interval(self):
    """A projected step never leaves the interval, even at its boundary."""
    objective, initial, fixed = _quadratic()  # Minimizers at ±1, 2, 3.
    optimizer = optax.chain(
        optax.sgd(0.5), solvers.project_onto_interval(-0.5, 1.5)
    )
    solver = solvers.GradientDescent(optimizer, n_steps=50)
    result = solver.minimize(objective, initial)
    np.testing.assert_allclose(
        result.controls['a']['v'].data, jnp.clip(fixed['a'].data, -0.5, 1.5)
    )
    np.testing.assert_allclose(
        result.controls['b']['v'].data, jnp.clip(fixed['b'].data, -0.5, 1.5)
    )

  def test_projection_requires_params(self):
    transform = solvers.project_onto_interval(-1.0, 1.0)
    with self.assertRaisesRegex(ValueError, 'requires params'):
      transform.update({'v': jnp.ones(2)}, transform.init({'v': jnp.ones(2)}))
    with self.assertRaisesRegex(ValueError, 'lower < upper'):
      solvers.project_onto_interval(1.0, -1.0)


class LBFGSTest(absltest.TestCase):

  def test_converges_on_a_quadratic(self):
    objective, initial, fixed = _quadratic()
    solver = solvers.LBFGS(n_steps=20, tolerance=1e-6, record_history=True)
    result = solver.minimize(objective, initial)
    self.assertIsNone(result.nonfinite_step)
    self.assertLess(len(result.costs), 20)  # Stopped by the tolerance.
    np.testing.assert_allclose(
        result.controls['a']['v'].data, fixed['a'].data, atol=1e-4
    )
    np.testing.assert_allclose(
        result.controls['b']['v'].data, fixed['b'].data, atol=1e-4
    )
    self.assertCountEqual(result.terms, ['a', 'b'])


if __name__ == '__main__':
  absltest.main()
