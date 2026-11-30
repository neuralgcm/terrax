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
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import observation_operators
from terrax.core import random_processes
from terrax.core import typing as core_typing
from terrax.data_assimilation import tape_utils
from terrax.data_assimilation import windows
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.toy_model_examples import lorenz96


# Lorenz96 maps one nondimensional time unit to 120 hours, so dt=0.05 gives a
# model timestep of exactly 6 hours.
DT = 0.05
STEP = np.timedelta64(6, 'h')
K = cx.LabeledAxis('k', np.arange(4))


def _make_model(k=K, tape_length=None, operators=None):
  random_proc = random_processes.NormalUncorrelated.construct(
      mean=0.0, std=1.0, coord=k, rngs=nnx.Rngs(0)
  )
  param = lorenz96.StochasticLinearParameterization(random_process=random_proc)
  model = lorenz96.Lorenz96(
      k_axis=k,
      parameterizations=(param,),
      forcing=8.0,
      dt=DT,
      operators=dict(operators or {}),
  )
  model.x.set_value(cx.field(jnp.linspace(-1.0, 1.0, k.shape[0]), k))
  model.initialize_random_processes(jax.random.key(0))
  if tape_length is not None:
    tape_utils.install_tapes(model, length=tape_length, rng=jax.random.key(1))
  return model


class _AddShift:
  """Observes ``x`` shifted by a field supplied in the query."""

  def __call__(self, inputs):
    return {'x': inputs['x'] + inputs['shift']}


def _shift_operator():
  return observation_operators.TransformObservationOperator(
      _AddShift(), requested_fields_from_query=('shift',)
  )


def _targets(deltas_hours, k=K, dataset='slow', name='x'):
  td = coordinates.TimeDelta(np.array(deltas_hours) * np.timedelta64(1, 'h'))
  data = jnp.zeros(td.shape + k.shape)
  return {dataset: {name: cx.field(data, td, k)}}


def _python_rollout(model, steps, observe_every, k=K):
  expected = []
  for _ in range(steps // observe_every):
    for _ in range(observe_every):
      model.advance()
    expected.append(model.observe({'slow': {'x': k}})['slow']['x'].data)
  return np.stack(expected)


class PlanTest(absltest.TestCase):

  def test_single_frequency(self):
    window = windows.Window({'slow': {'x': K}})
    plan = window.plan(_targets([6, 12, 18]))
    self.assertEqual(plan.timedeltas, (STEP,))
    self.assertEqual(plan.duration, 3 * STEP)
    self.assertEqual(plan.queries_per_timedelta, ({'slow': {'x': K}},))
    self.assertEqual(plan.initial_queries, {})

  def test_two_frequencies_share_the_final_lead_time(self):
    targets = _targets([6, 12, 18, 24]) | _targets(
        [12, 24], dataset='other', name='x'
    )
    window = windows.Window({'slow': {'x': K}, 'other': {'x': K}})
    plan = window.plan(targets)
    self.assertEqual(plan.timedeltas, (STEP, 2 * STEP))
    self.assertEqual(plan.duration, 4 * STEP)
    self.assertEqual(
        plan.queries_per_timedelta,
        ({'slow': {'x': K}}, {'other': {'x': K}}),
    )

  def test_raises_on_different_final_lead_times(self):
    targets = _targets([6, 12]) | _targets([6, 12, 18], dataset='other')
    window = windows.Window({'slow': {'x': K}, 'other': {'x': K}})
    with self.assertRaisesRegex(ValueError, 'final lead time'):
      window.plan(targets)

  def test_raises_on_lead_times_offset_from_their_spacing(self):
    window = windows.Window({'slow': {'x': K}})
    with self.assertRaisesRegex(ValueError, 'multiples of their spacing'):
      window.plan(_targets([3, 9, 15]))

  def test_splits_off_initial_queries(self):
    window = windows.Window({'slow': {'x': K}})
    plan = window.plan(_targets([0, 6, 12]))
    self.assertEqual(plan.initial_queries, {'slow': {'x': K}})
    self.assertEqual(plan.timedeltas, (STEP,))
    self.assertEqual(plan.duration, 2 * STEP)

  def test_only_initial_queries(self):
    window = windows.Window({'slow': {'x': K}})
    plan = window.plan(_targets([0]))
    self.assertEqual(plan.initial_queries, {'slow': {'x': K}})
    self.assertEqual(plan.queries_per_timedelta, ())
    self.assertEqual(plan.duration, np.timedelta64(0, 's'))

  def test_raises_on_missing_target(self):
    window = windows.Window({'slow': {'x': K, 'time': cx.Scalar()}})
    with self.assertRaisesRegex(ValueError, 'not in the targets'):
      window.plan(_targets([6, 12]))

  def test_raises_on_target_without_timedelta(self):
    window = windows.Window({'slow': {'x': K}})
    targets = {'slow': {'x': cx.field(jnp.zeros(4), K)}}
    with self.assertRaisesRegex(ValueError, 'no timedelta axis'):
      window.plan(targets)

  def test_raises_on_inconsistent_coordinate(self):
    other_k = cx.LabeledAxis('k', np.arange(5))
    window = windows.Window({'slow': {'x': other_k}})
    with self.assertRaisesRegex(ValueError, 'does not contain the query'):
      window.plan(_targets([6, 12]))

  def test_coord_spec_with_any_timedelta(self):
    spec = data_specs.CoordSpec.with_any_timedelta(K)
    window = windows.Window({'slow': {'x': spec}})
    plan = window.plan(_targets([6, 12]))
    self.assertEqual(plan.queries_per_timedelta, ({'slow': {'x': K}},))

  def test_static_fields_and_auxiliary_requests_join_their_dataset(self):
    locations = cx.field(jnp.arange(4.0), K)
    window = windows.Window({
        'slow': {
            'x': K,
            'locations': locations,
            'aux': core_typing.Auxiliary(cx.Scalar()),
        }
    })
    plan = window.plan(_targets([6, 12]))
    (queries,) = plan.queries_per_timedelta
    self.assertCountEqual(queries['slow'], ['x', 'locations', 'aux'])
    self.assertIs(queries['slow']['locations'], locations)
    self.assertIsInstance(queries['slow']['aux'], core_typing.Auxiliary)

  def test_field_in_query_spec_is_taken_from_targets(self):
    locations = cx.field(jnp.arange(4.0), K)
    window = windows.Window({
        'slow': {'x': K, 'locations': data_specs.FieldInQuerySpec(K)}
    })
    targets = _targets([6, 12])
    targets['slow']['locations'] = locations
    (queries,) = window.plan(targets).queries_per_timedelta
    self.assertIs(queries['slow']['locations'], locations)

  def test_time_varying_field_in_query_is_sliced_at_its_lead_times(self):
    window = windows.Window({
        'slow': {
            'x': K,
            'offsets': core_typing.Auxiliary(data_specs.FieldInQuerySpec(K)),
        }
    })
    targets = _targets([0, 6, 12])
    td = coordinates.TimeDelta(np.array([0, 6, 12]) * np.timedelta64(1, 'h'))
    offsets = cx.field(jnp.arange(12.0).reshape(3, 4), td, K)
    targets['slow']['offsets'] = offsets
    plan = window.plan(targets)
    # The t=0 slice joins the initial queries as a static field...
    initial = plan.initial_queries['slow']['offsets']
    self.assertIsInstance(initial, core_typing.Auxiliary)
    self.assertEqual(initial.spec.dims, ('k',))
    np.testing.assert_array_equal(initial.spec.data, offsets.data[0])
    # ...and the rest is scanned over, with the lead times of the rollout.
    (queries,) = plan.queries_per_timedelta
    scanned = queries['slow']['offsets']
    self.assertIsInstance(scanned, core_typing.Auxiliary)
    self.assertEqual(scanned.spec.dims, ('timedelta', 'k'))
    td = cx.coords.extract(scanned.spec.coordinate, coordinates.TimeDelta)
    np.testing.assert_array_equal(
        td.deltas, np.array([6, 12]) * np.timedelta64(3600, 's')
    )
    np.testing.assert_array_equal(scanned.spec.data, offsets.data[1:])

  def test_time_varying_field_must_share_lead_times_of_its_dataset(self):
    window = windows.Window({
        'slow': {'x': K, 'offsets': data_specs.FieldInQuerySpec(K)}
    })
    targets = _targets([6, 12])
    targets['slow']['offsets'] = _targets([6, 12, 18])['slow']['x']
    with self.assertRaisesRegex(ValueError, 'not the lead times'):
      window.plan(targets)

  def test_steps_counts_model_steps(self):
    model = _make_model()
    window = windows.Window({'slow': {'x': K}})
    self.assertEqual(window.steps(model, _targets([12, 24])), 4)
    self.assertEqual(window.steps(model, _targets([0])), 0)


class PredictTest(absltest.TestCase):

  def test_matches_a_python_loop(self):
    model = _make_model(tape_length=4)
    expected = _python_rollout(model, steps=4, observe_every=2)

    model = _make_model(tape_length=4)  # same tape: same rng.
    window = windows.Window({'slow': {'x': K}})
    actual = window.predict(model, _targets([12, 24]))['slow']['x']
    self.assertEqual(actual.dims, ('timedelta', 'k'))
    np.testing.assert_allclose(actual.data, expected, atol=1e-5)

  def test_prepends_initial_observation(self):
    model = _make_model(tape_length=2)
    x0 = np.asarray(model.x.get_value().data)
    expected = _python_rollout(model, steps=2, observe_every=1)

    model = _make_model(tape_length=2)
    window = windows.Window({'slow': {'x': K}})
    actual = window.predict(model, _targets([0, 6, 12]))['slow']['x']
    self.assertEqual(actual.dims, ('timedelta', 'k'))
    np.testing.assert_array_equal(
        cx.coords.extract(actual.coordinate, coordinates.TimeDelta).deltas,
        np.array([0, 6, 12]) * np.timedelta64(3600, 's'),
    )
    np.testing.assert_allclose(actual.data[0], x0)
    np.testing.assert_allclose(actual.data[1:], expected, atol=1e-5)

  def test_initial_only_does_not_advance(self):
    model = _make_model()
    x0 = np.asarray(model.x.get_value().data)
    window = windows.Window({'slow': {'x': K}})
    actual = window.predict(model, _targets([0]))['slow']['x']
    self.assertEqual(actual.shape, (1, 4))
    np.testing.assert_allclose(actual.data[0], x0)
    np.testing.assert_allclose(model.x.get_value().data, x0)

  def test_time_varying_field_feeds_observe_at_every_lead_time(self):
    operators = {'shifted': _shift_operator()}
    model = _make_model(tape_length=4, operators=operators)
    x0 = np.asarray(model.x.get_value().data)
    expected = _python_rollout(model, steps=4, observe_every=2)

    model = _make_model(tape_length=4, operators=operators)
    window = windows.Window({
        'shifted': {
            'x': K,
            'shift': core_typing.Auxiliary(data_specs.FieldInQuerySpec(K)),
        }
    })
    targets = _targets([0, 12, 24], dataset='shifted')
    td = coordinates.TimeDelta(np.array([0, 12, 24]) * np.timedelta64(1, 'h'))
    shifts = np.array([100.0, 200.0, 300.0])
    targets['shifted']['shift'] = cx.field(
        jnp.asarray(shifts)[:, None] * jnp.ones((3, 4)), td, K
    )
    actual = window.predict(model, targets)['shifted']
    self.assertEqual(list(actual), ['x'])  # The auxiliary shift is not echoed.
    self.assertEqual(actual['x'].dims, ('timedelta', 'k'))
    np.testing.assert_allclose(actual['x'].data[0], x0 + shifts[0])
    np.testing.assert_allclose(
        actual['x'].data[1:], expected + shifts[1:, None], atol=1e-4
    )

  def test_non_auxiliary_fields_are_echoed_with_lead_times(self):
    locations = cx.field(jnp.arange(4.0), K)
    model = _make_model(tape_length=2)
    window = windows.Window(
        {'slow': {'x': K, 'locations': data_specs.FieldInQuerySpec(K)}}
    )
    targets = _targets([0, 6, 12])
    targets['slow']['locations'] = locations
    actual = window.predict(model, targets)['slow']['locations']
    self.assertEqual(actual.dims, ('timedelta', 'k'))
    np.testing.assert_array_equal(
        actual.data, np.broadcast_to(np.arange(4.0), (3, 4))
    )

  def test_vectorized_model(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    model.initialize_random_processes(
        cx.field(jax.random.split(jax.random.key(0), ensemble.size), ensemble)
    )
    window = windows.Window({'slow': {'x': K}})
    actual = window.predict(model, _targets([0, 6, 12]))['slow']['x']
    self.assertEqual(actual.dims, ('ensemble', 'timedelta', 'k'))
    self.assertEqual(actual.shape, (3, 3, 4))
    # Members share the initial state but diverge under their own noise.
    np.testing.assert_allclose(actual.data[0, 0], actual.data[1, 0])
    self.assertFalse(np.allclose(actual.data[0, -1], actual.data[1, -1]))

  def test_is_differentiable_through_state_and_tape(self):
    model = _make_model(tape_length=4)
    window = windows.Window({'slow': {'x': K}})
    targets = _targets([6, 12, 18, 24])

    def loss(model):
      prediction = window.predict(model, targets)['slow']['x']
      return jnp.sum(prediction.data ** 2)

    grads = nnx.grad(
        loss,
        argnums=nnx.DiffState(
            0, nnx.Any(nnx.PathContains('x'), random_processes.RandomnessTape)
        ),
    )(model)
    leaves = jax.tree.leaves(nnx.to_pure_dict(grads))
    self.assertNotEmpty(leaves)
    for leaf in leaves:
      self.assertTrue(np.isfinite(leaf).all())


class AggregatingWindowTest(parameterized.TestCase):

  def _evaluator(self):
    return evaluators.NestedEvaluators({
        'slow': evaluators.Evaluator(
            {'mse': deterministic_losses.MSE()},
            aggregators=aggregation.Aggregator(
                ('timedelta', 'k'), weight_by=[]
            ),
        ),
        'shifted': evaluators.Evaluator(
            {'mse': deterministic_losses.MSE()},
            aggregators=aggregation.Aggregator(
                ('timedelta', 'k'), weight_by=[]
            ),
        ),
    })

  def _targets(self, include_t0: bool):
    # Two datasets at two frequencies, one with a time-varying shift.
    slow_hours = [0, 6, 12, 18, 24] if include_t0 else [6, 12, 18, 24]
    targets = _targets(slow_hours) | _targets(
        [12, 24], dataset='shifted', name='x'
    )
    targets['slow']['x'] = targets['slow']['x'] + 0.5
    td = coordinates.TimeDelta(np.array([12, 24]) * np.timedelta64(1, 'h'))
    targets['shifted']['shift'] = cx.field(
        jnp.array([[1.0], [2.0]]) * jnp.ones((2, 4)), td, K
    )
    return targets

  @parameterized.named_parameters(
      ('with_t0', True, False), ('without_t0', False, False),
      ('remat', True, True),
  )
  def test_matches_the_materializing_window(self, include_t0, remat_steps):
    queries_spec = {
        'slow': {'x': K},
        'shifted': {
            'x': K,
            'shift': core_typing.Auxiliary(data_specs.FieldInQuerySpec(K)),
        },
    }
    evaluator = self._evaluator()
    targets = self._targets(include_t0)
    operators = {'shifted': _shift_operator()}

    window = windows.Window(queries_spec, remat_steps=remat_steps)
    predictions = window.predict(
        _make_model(tape_length=4, operators=operators), targets
    )
    # The cost scores the targets of the predicted variables only (the
    # supporting `shift` field is an input, see `costs.ObservationMisfit`).
    scored = {
        key: {k: v for k, v in targets[key].items() if k in predictions[key]}
        for key in predictions
    }
    expected = evaluator.evaluate_total(predictions, scored)

    aggregating = windows.AggregatingWindow(
        queries_spec, evaluator=evaluator, remat_steps=remat_steps
    )
    states = aggregating.aggregate(
        _make_model(tape_length=4, operators=operators), targets
    )
    self.assertCountEqual(states, ['slow', 'shifted'])
    actual = evaluator.evaluate_total({}, {}, states)
    np.testing.assert_allclose(actual.data, expected.data, rtol=1e-5)

  def test_vectorized_model_with_crps(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    evaluator = evaluators.NestedEvaluators({
        'slow': evaluators.Evaluator(
            {'crps': probabilistic_losses.CRPS()},
            aggregators=aggregation.Aggregator(
                ('ensemble', 'timedelta', 'k'), weight_by=[]
            ),
        )
    })
    targets = _targets([0, 6, 12, 18])

    def make_model():
      model = _make_model().to_vectorized(
          {core_typing.SimulationVariable: ensemble}
      )
      model.initialize_random_processes(
          cx.field(jax.random.split(jax.random.key(0), ensemble.size), ensemble)
      )
      tape_utils.install_tapes(
          model, length=4, rng=jax.random.key(1), vectorize_coord=ensemble
      )
      return model

    window = windows.Window({'slow': {'x': K}})
    expected = evaluator.evaluate_total(
        window.predict(make_model(), targets), targets
    )
    aggregating = windows.AggregatingWindow({'slow': {'x': K}}, evaluator)
    states = aggregating.aggregate(make_model(), targets)
    actual = evaluator.evaluate_total({}, {}, states)
    np.testing.assert_allclose(actual.data, expected.data, rtol=1e-5)

  def test_is_differentiable(self):
    evaluator = self._evaluator()
    targets = _targets([6, 12, 18, 24])
    aggregating = windows.AggregatingWindow({'slow': {'x': K}}, evaluator)

    def loss(model):
      states = aggregating.aggregate(model, targets)
      return evaluator.evaluate_total({}, {}, states).data

    grads = nnx.grad(
        loss,
        argnums=nnx.DiffState(
            0, nnx.Any(nnx.PathContains('x'), random_processes.RandomnessTape)
        ),
    )(_make_model(tape_length=4))
    leaves = jax.tree.leaves(nnx.to_pure_dict(grads))
    self.assertNotEmpty(leaves)
    self.assertTrue(all(np.isfinite(leaf).all() for leaf in leaves))
    self.assertTrue(any(np.any(leaf != 0) for leaf in leaves))


if __name__ == '__main__':
  absltest.main()
