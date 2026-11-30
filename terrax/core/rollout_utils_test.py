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
from terrax.core import api
from terrax.core import coordinates
from terrax.core import observation_operators
from terrax.core import random_processes
from terrax.core import rollout_utils
from terrax.core import typing
from terrax.toy_model_examples import lorenz96


# Lorenz96 maps one nondimensional time unit to 120 hours, so dt=0.05 gives a
# model timestep of exactly 6 hours.
DT = 0.05
STEP = np.timedelta64(6, 'h')


def _make_model(k_size=4, operators=None):
  k = cx.LabeledAxis('k', np.arange(k_size))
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
  model.x.set_value(cx.field(jnp.linspace(-1.0, 1.0, k_size), k))
  model.initialize_random_processes(jax.random.key(0))
  return model, k


def _install_tape(model, steps):
  """Replaces the noise sampler of `model` with a tape of `steps` draws."""
  process = model.parameterizations[0].random_process
  sampler = process.samplers['normal']
  tape_axis = cx.DummyAxis('tape_idx', steps)
  tape_coord = cx.coords.compose(tape_axis, sampler.sample_coord)
  draws = jax.random.normal(jax.random.key(1), tape_coord.shape)
  process.samplers['normal'] = random_processes.TapeSampler(
      sampler, cx.field(draws, tape_coord), tape_axis
  )


def _lead_times(n, every):
  return coordinates.TimeDelta(np.arange(1, n + 1) * every)


class _AddShift:
  """Observes `x` shifted by a field supplied in the query."""

  def __call__(self, inputs):
    return {'x': inputs['x'] + inputs['shift']}


def _shift_operator():
  return observation_operators.TransformObservationOperator(
      _AddShift(), requested_fields_from_query=('shift',)
  )


class ScanStateAxesTest(absltest.TestCase):
  # pylint: disable=protected-access

  def test_carries_tape_while_recording(self):
    model, _ = _make_model()
    process = model.parameterizations[0].random_process
    process.samplers['normal'] = (
        random_processes.RecordingSampler.with_fixed_tape_length(
            process.samplers['normal'], max_steps=4
        )
    )
    axes = rollout_utils._scan_state_axes(model)
    # A recording tape is written by the scan body, so it must be carried
    # along with the rest of the simulation state.
    self.assertNotIn(random_processes.RandomnessTape, axes.filters)
    self.assertIs(axes[typing.SimulationVariable], nnx.Carry)

  def test_closes_over_tape_during_replay(self):
    model, _ = _make_model()
    _install_tape(model, steps=4)
    axes = rollout_utils._scan_state_axes(model)
    self.assertIsNone(axes[random_processes.RandomnessTape])
    self.assertIs(axes[typing.SimulationVariable], nnx.Carry)


class UnrollTest(parameterized.TestCase):

  @parameterized.named_parameters(('no_remat', False), ('remat', True))
  def test_matches_a_python_loop(self, remat_steps):
    """The scanned rollout reproduces an explicit advance/observe loop."""
    duration, every = np.timedelta64(1, 'D'), np.timedelta64(12, 'h')
    model, k = _make_model()
    _install_tape(model, api.calculate_sub_steps(model.timestep, duration))
    reference = nnx.clone(model)
    expected = []
    for _ in range(duration // every):
      for _ in range(every // STEP):
        reference.advance()
      expected.append(reference.observe({'slow': {'x': k}})['slow']['x'].data)

    # Observing every 12 h adds a scan that advances the model every 6 h.
    actual = rollout_utils.unroll(
        model,
        {'slow': {'x': k}},
        every,
        duration // every,
        remat_steps=remat_steps,
    )['slow']['x']

    self.assertEqual(actual.dims, ('timedelta', 'k'))
    self.assertEqual(
        cx.coords.extract(actual.coordinate, coordinates.TimeDelta),
        _lead_times(2, every),
    )
    np.testing.assert_allclose(actual.data, np.stack(expected), atol=1e-5)
    # The model is left at the end of the rollout.
    np.testing.assert_allclose(
        model.x.get_value().data, reference.x.get_value().data, atol=1e-5
    )

  def test_observes_at_two_frequencies(self):
    model, k = _make_model()
    _install_tape(model, steps=4)
    observations = rollout_utils.unroll(
        model,
        ({'slow': {'x': k}}, {'slow': {'time': cx.Scalar()}}),
        (STEP, 2 * STEP),
        2,
    )
    self.assertEqual(observations['slow']['x'].shape, (4, k.shape[0]))
    self.assertEqual(observations['slow']['time'].shape, (2,))

  def test_raises_on_outputs_of_two_scans(self):
    model, k = _make_model()
    with self.assertRaisesRegex(ValueError, 'Duplicate key'):
      rollout_utils.unroll(
          model, ({'slow': {'x': k}}, {'slow': {'x': k}}), (STEP, 2 * STEP), 2
      )

  def test_raises_on_non_nesting_timedeltas(self):
    model, k = _make_model()
    with self.assertRaisesRegex(ValueError, 'not congruent'):
      rollout_utils.unroll(
          model, ({}, {'slow': {'x': k}}), (2 * STEP, 3 * STEP), 2
      )

  def test_raises_on_decreasing_timedeltas(self):
    model, k = _make_model()
    with self.assertRaisesRegex(ValueError, 'strictly increasing'):
      rollout_utils.unroll(model, ({'slow': {'x': k}}, {}), (STEP, STEP), 1)

  def test_raises_on_mixed_nesting(self):
    model, k = _make_model()
    with self.assertRaisesRegex(ValueError, 'both tuples'):
      rollout_utils.unroll(model, {'slow': {'x': k}}, (STEP,), 4)

  def test_advances_without_observations(self):
    """Empty queries only advance the model, e.g. to the window start."""
    duration = np.timedelta64(1, 'D')
    model, _ = _make_model()
    _install_tape(model, steps=4)
    reference = nnx.clone(model)
    for _ in range(api.calculate_sub_steps(model.timestep, duration)):
      reference.advance()
    observations = rollout_utils.unroll(model, {}, duration, 1)
    self.assertEmpty(jax.tree.leaves(observations))
    np.testing.assert_allclose(
        model.x.get_value().data, reference.x.get_value().data, atol=1e-5
    )

  @parameterized.named_parameters(('no_remat', False), ('remat', True))
  def test_scans_time_varying_fields_in_each_scan(self, remat_steps):
    """Fields with a timedelta axis are sliced per step of their scan."""
    operators = {'shifted': _shift_operator(), 'other': _shift_operator()}
    model, k = _make_model(operators=operators)
    _install_tape(model, steps=4)
    reference = nnx.clone(model)
    ones = jnp.ones(k.shape)
    fine_shifts = np.array([1.0, 2.0, 3.0, 4.0])  # One per 6 h step.
    coarse_shifts = np.array([10.0, 20.0])  # One per 12 h step.
    expected_fine, expected_coarse = [], []
    for i in range(4):
      reference.advance()
      shift = typing.Auxiliary(cx.field(fine_shifts[i] * ones, k))
      query = {'shifted': {'x': k, 'shift': shift}}
      expected_fine.append(reference.observe(query)['shifted']['x'].data)
      if i % 2 == 1:
        shift = typing.Auxiliary(cx.field(coarse_shifts[i // 2] * ones, k))
        query = {'other': {'x': k, 'shift': shift}}
        expected_coarse.append(reference.observe(query)['other']['x'].data)

    fine_field = cx.field(
        fine_shifts[:, None] * jnp.ones((4, 4)), _lead_times(4, STEP), k
    )
    coarse_field = cx.field(
        coarse_shifts[:, None] * jnp.ones((2, 4)), _lead_times(2, 2 * STEP), k
    )
    observations = rollout_utils.unroll(
        model,
        (
            {'shifted': {'x': k, 'shift': typing.Auxiliary(fine_field)}},
            {'other': {'x': k, 'shift': typing.Auxiliary(coarse_field)}},
        ),
        (STEP, 2 * STEP),
        2,
        remat_steps=remat_steps,
    )
    self.assertEqual(list(observations['shifted']), ['x'])
    np.testing.assert_allclose(
        observations['shifted']['x'].data, np.stack(expected_fine), atol=1e-5
    )
    np.testing.assert_allclose(
        observations['other']['x'].data, np.stack(expected_coarse), atol=1e-5
    )

  def test_raises_on_time_varying_field_with_wrong_lead_times(self):
    model, k = _make_model(operators={'shifted': _shift_operator()})
    wrong_td = coordinates.TimeDelta(np.arange(0, 4) * STEP)
    shift = typing.Auxiliary(cx.field(jnp.zeros((4, 4)), wrong_td, k))
    with self.assertRaisesRegex(ValueError, 'lead times of its scan'):
      rollout_utils.unroll(
          model, {'shifted': {'x': k, 'shift': shift}}, STEP, 4
      )

  def test_echoes_non_auxiliary_fields(self):
    model, k = _make_model(operators={'shifted': _shift_operator()})
    _install_tape(model, steps=2)
    shift = cx.field(jnp.ones(k.shape), k)
    observations = rollout_utils.unroll(
        model, {'shifted': {'x': k, 'shift': shift}}, STEP, 2
    )
    self.assertCountEqual(observations['shifted'], ['x', 'shift'])
    self.assertEqual(observations['shifted']['shift'].dims, ('timedelta', 'k'))
    np.testing.assert_array_equal(
        observations['shifted']['shift'].data, np.ones((2, 4))
    )

  def test_is_differentiable_through_the_tape(self):
    """Gradients reach the noise tape even though it is closed over."""
    model, k = _make_model()
    _install_tape(model, steps=4)

    def loss(model):
      observations = rollout_utils.unroll(model, {'slow': {'x': k}}, STEP, 4)
      return jnp.sum(observations['slow']['x'].data ** 2)

    grads = nnx.grad(
        loss, argnums=nnx.DiffState(0, random_processes.RandomnessTape)
    )(model)
    leaves = jax.tree.leaves(nnx.to_pure_dict(grads))
    self.assertNotEmpty(leaves)
    for leaf in leaves:
      self.assertTrue(np.isfinite(leaf).all())
    self.assertTrue(any(np.any(leaf != 0) for leaf in leaves))


class VectorizedUnrollTest(absltest.TestCase):

  def _make_ensemble(self, size):
    ensemble = cx.SizedAxis('ensemble', size)
    model, k = _make_model()
    model = model.to_vectorized({typing.SimulationVariable: ensemble})
    model.initialize_random_processes(
        cx.field(jax.random.split(jax.random.key(0), size), ensemble)
    )
    return model, k, ensemble

  def test_adds_the_ensemble_dimension(self):
    model, k, ensemble = self._make_ensemble(3)
    self.assertEqual(model.vector_axis_for(typing.Prognostic), ensemble)
    observations = rollout_utils.unroll(model, {'slow': {'x': k}}, STEP, 4)
    self.assertEqual(
        observations['slow']['x'].dims, ('ensemble', 'timedelta', 'k')
    )

  def test_members_differ(self):
    """Each ensemble member gets its own noise, so trajectories diverge."""
    model, k, _ = self._make_ensemble(2)
    observations = rollout_utils.unroll(model, {'slow': {'x': k}}, STEP, 4)
    members = observations['slow']['x'].data
    self.assertFalse(np.allclose(members[0], members[1]))


class UnrollAndAggregateTest(parameterized.TestCase):

  @parameterized.named_parameters(('no_remat', False), ('remat', True))
  def test_sums_aggregates_of_unrolled_observations(self, remat_steps):
    model, k = _make_model(operators={'shifted': _shift_operator()})
    _install_tape(model, steps=4)
    shift = typing.Auxiliary(cx.field(jnp.ones(k.shape), k))
    queries = ({'slow': {'x': k}}, {'shifted': {'x': k, 'shift': shift}})
    timedelta = (STEP, 2 * STEP)
    fine = cx.field(jnp.ones((4, 4)), _lead_times(4, STEP), k)
    coarse = cx.field(-jnp.ones((2, 4)), _lead_times(2, 2 * STEP), k)
    targets = ({'slow': {'x': fine}}, {'shifted': {'x': coarse}})

    def aggregate(observations, targets):
      [key] = targets
      error = observations[key]['x'].data - targets[key]['x'].data
      return {'sse': jnp.sum(error**2), 'count': jnp.ones(())}

    predictions = rollout_utils.unroll(nnx.clone(model), queries, timedelta, 2)
    sums = rollout_utils.unroll_and_aggregate(
        model,
        queries,
        timedelta,
        2,
        targets=targets,
        aggregate=aggregate,
        remat_steps=remat_steps,
    )
    self.assertLen(sums, 2)
    for summed, scan_targets, count in zip(sums, targets, (4, 2)):
      [key] = scan_targets
      error = predictions[key]['x'].data - scan_targets[key]['x'].data
      np.testing.assert_allclose(summed['sse'], jnp.sum(error**2), rtol=1e-5)
      np.testing.assert_allclose(summed['count'], count)

  def test_has_no_aggregates_for_the_added_scan_of_model_steps(self):
    model, k = _make_model()
    _install_tape(model, steps=4)
    queries = {'slow': {'x': k}}
    targets = {
        'slow': {'x': cx.field(jnp.zeros((2, 4)), _lead_times(2, 2 * STEP), k)}
    }
    aggregate = lambda obs, _: jnp.sum(obs['slow']['x'].data ** 2)
    predictions = rollout_utils.unroll(nnx.clone(model), queries, 2 * STEP, 2)
    sums = rollout_utils.unroll_and_aggregate(
        model, queries, 2 * STEP, 2, targets=targets, aggregate=aggregate
    )
    self.assertLen(sums, 2)
    self.assertEqual(sums[0], {})
    np.testing.assert_allclose(
        sums[1], jnp.sum(predictions['slow']['x'].data ** 2), rtol=1e-5
    )

  def test_raises_on_targets_for_other_scans(self):
    model, k = _make_model()
    with self.assertRaisesRegex(ValueError, 'targets for 1 queries'):
      rollout_utils.unroll_and_aggregate(
          model,
          {'slow': {'x': k}},
          STEP,
          4,
          targets=({}, {}),
          aggregate=lambda obs, targets: 0.0,
      )


if __name__ == '__main__':
  absltest.main()
