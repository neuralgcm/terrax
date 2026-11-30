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
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import coordinates
from terrax.core import random_processes
from terrax.core import typing as core_typing
from terrax.data_assimilation import controls
from terrax.data_assimilation import costs
from terrax.data_assimilation import tape_utils
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.toy_model_examples import lorenz96


K = cx.LabeledAxis('k', np.arange(4))
TD = coordinates.TimeDelta(np.arange(1, 4) * np.timedelta64(6, 'h'))


def _make_model(tape_length=None):
  random_proc = random_processes.NormalUncorrelated.construct(
      mean=0.0, std=1.0, coord=K, rngs=nnx.Rngs(0)
  )
  param = lorenz96.StochasticLinearParameterization(random_process=random_proc)
  model = lorenz96.Lorenz96(
      k_axis=K, parameterizations=(param,), forcing=8.0, dt=0.05
  )
  model.initialize_random_processes(jax.random.key(0))
  if tape_length is not None:
    tape_utils.install_tapes(model, length=tape_length, rng=jax.random.key(1))
  return model


def _evaluation(
    model=None, predictions=None, targets=None, state=None, groups=None
):
  model = model if model is not None else _make_model()
  if groups is None:
    transform = controls.Identity(target=core_typing.Prognostic)
    groups = {
        'state': controls.ControlGroup(
            transform, controls.state_values(model, core_typing.Prognostic)
        )
    }
  if state is None:
    state = {name: g.values() for name, g in groups.items()}
  return costs.WindowEvaluation(
      groups=groups,
      state=state,
      predictions=predictions or {},
      targets=targets or {},
      model=model,
  )


def _mse_evaluator(dims=('timedelta', 'k')):
  return evaluators.NestedEvaluators({
      'slow': evaluators.Evaluator(
          {'mse': deterministic_losses.MSE()},
          aggregators=aggregation.Aggregator(dims, weight_by=[]),
      )
  })


class ObservationMisfitTest(absltest.TestCase):

  def test_sum_reduction_is_sum_of_squared_errors(self):
    predictions = {'slow': {'x': cx.field(jnp.ones((3, 4)), TD, K)}}
    targets = {'slow': {'x': cx.field(jnp.zeros((3, 4)), TD, K)}}
    ev = _evaluation(predictions=predictions, targets=targets)
    total = costs.ObservationMisfit(_mse_evaluator())(ev)
    self.assertEqual(total.shape, ())
    np.testing.assert_allclose(total.data, 12.0)

  def test_mean_reduction_keeps_evaluator_output(self):
    predictions = {'slow': {'x': cx.field(jnp.ones((3, 4)), TD, K)}}
    targets = {'slow': {'x': cx.field(jnp.zeros((3, 4)), TD, K)}}
    ev = _evaluation(predictions=predictions, targets=targets)
    misfit = costs.ObservationMisfit(_mse_evaluator(), reduction='mean')
    np.testing.assert_allclose(misfit(ev).data, 1.0)

  def test_ignores_targets_that_are_not_predicted(self):
    predictions = {'slow': {'x': cx.field(jnp.ones((3, 4)), TD, K)}}
    targets = {
        'slow': {
            'x': cx.field(jnp.zeros((3, 4)), TD, K),
            'time': cx.field(jnp.zeros(3), TD),
        },
        'fast': {'y': cx.field(jnp.zeros(3), TD)},
    }
    ev = _evaluation(predictions=predictions, targets=targets)
    np.testing.assert_allclose(
        costs.ObservationMisfit(_mse_evaluator())(ev).data, 12.0
    )

  def test_scores_only_data_keys(self):
    predictions = {
        'slow': {'x': cx.field(jnp.ones((3, 4)), TD, K)},
        'fast': {'x': cx.field(jnp.ones((3, 4)), TD, K)},
    }
    targets = jax.tree.map(lambda f: f * 0.0, predictions)
    ev = _evaluation(predictions=predictions, targets=targets)
    misfit = costs.ObservationMisfit(_mse_evaluator(), data_keys=['slow'])
    np.testing.assert_allclose(misfit(ev).data, 12.0)
    with self.assertRaisesRegex(KeyError, 'missing'):
      costs.ObservationMisfit(_mse_evaluator(), data_keys=['missing'])(ev)

  def test_raises_when_not_reduced_to_a_scalar(self):
    predictions = {'slow': {'x': cx.field(jnp.ones((3, 4)), TD, K)}}
    targets = {'slow': {'x': cx.field(jnp.zeros((3, 4)), TD, K)}}
    ev = _evaluation(predictions=predictions, targets=targets)
    with self.assertRaisesRegex(ValueError, 'must reduce to a scalar'):
      costs.ObservationMisfit(_mse_evaluator(dims=('k',)))(ev)

  def test_crps_over_an_ensemble(self):
    ensemble = cx.SizedAxis('ensemble', 8)
    data = jax.random.normal(jax.random.key(0), (8, 3, 4))
    predictions = {'slow': {'x': cx.field(data, ensemble, TD, K)}}
    targets = {'slow': {'x': cx.field(jnp.zeros((3, 4)), TD, K)}}
    evaluator = evaluators.NestedEvaluators({
        'slow': evaluators.Evaluator(
            {'crps': probabilistic_losses.CRPS()},
            aggregators=aggregation.Aggregator(
                ('ensemble', 'timedelta', 'k'), weight_by=[]
            ),
        )
    })
    ev = _evaluation(predictions=predictions, targets=targets)
    total = costs.ObservationMisfit(evaluator)(ev)
    mean = costs.ObservationMisfit(evaluator, reduction='mean')(ev)
    self.assertEqual(total.shape, ())
    np.testing.assert_allclose(total.data, 12 * mean.data, rtol=1e-5)

  def test_rejects_unknown_reduction(self):
    with self.assertRaisesRegex(ValueError, 'reduction'):
      costs.ObservationMisfit(_mse_evaluator(), reduction='max')


class ControlPriorTest(absltest.TestCase):

  def test_is_half_sum_of_squares_of_the_controls(self):
    model = _make_model()
    model.x.set_value(cx.field(jnp.array([1.0, 2.0, 3.0, 4.0]), K))
    ev = _evaluation(model=model)
    np.testing.assert_allclose(costs.ControlPrior()(ev).data, 15.0)
    np.testing.assert_allclose(
        costs.ControlPrior(groups=['state'])(ev).data, 15.0
    )

  def test_sums_over_ensemble_members(self):
    ensemble = cx.SizedAxis('ensemble', 2)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    model.vectorized_model.x.set_value(
        cx.field(jnp.ones((2, 4)), ensemble, K)
    )
    ev = _evaluation(model=model)
    np.testing.assert_allclose(costs.ControlPrior()(ev).data, 4.0)

  def test_raises_on_unknown_group(self):
    with self.assertRaisesRegex(KeyError, 'do not exist'):
      costs.ControlPrior(groups=['noise'])(_evaluation())


class NoisePriorTest(absltest.TestCase):

  def test_matches_negative_tape_log_prob(self):
    model = _make_model(tape_length=4)
    for _ in range(3):
      model.advance()
    ev = _evaluation(model=model)
    expected = -float(tape_utils.tape_log_prob(model).data)
    np.testing.assert_allclose(costs.NoisePrior()(ev).data, expected)
    self.assertGreater(expected, 0.0)

  def test_sums_over_ensemble_members(self):
    ensemble = cx.SizedAxis('ensemble', 2)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    tape_utils.install_tapes(
        model, length=4, rng=jax.random.key(1), vectorize_coord=ensemble
    )
    model.advance()
    per_member = tape_utils.tape_log_prob(model)
    self.assertEqual(per_member.dims, ('ensemble',))
    total = costs.NoisePrior()(_evaluation(model=model))
    self.assertEqual(total.shape, ())
    np.testing.assert_allclose(total.data, -np.sum(per_member.data), rtol=1e-6)

  def test_raises_without_tapes(self):
    with self.assertRaisesRegex(ValueError, 'no noise tapes'):
      costs.NoisePrior()(_evaluation())


class BackgroundMisfitTest(absltest.TestCase):

  def test_scores_background_ensemble_against_state(self):
    model = _make_model()
    model.x.set_value(cx.field(jnp.zeros(4), K))
    bg_ens = cx.SizedAxis('bg_ens', 16)
    background = {
        'x': cx.field(jax.random.normal(jax.random.key(0), (16, 4)), bg_ens, K)
    }
    evaluator = evaluators.Evaluator(
        {'crps': probabilistic_losses.CRPS(ensemble_dim='bg_ens')},
        aggregators=aggregation.Aggregator(('k',), weight_by=[]),
    )
    term = costs.BackgroundMisfit(evaluator, background, group='state')
    total = term(_evaluation(model=model))
    self.assertEqual(total.shape, ())
    mean = costs.BackgroundMisfit(
        evaluator, background, group='state', reduction='mean'
    )(_evaluation(model=model))
    np.testing.assert_allclose(total.data, 4 * mean.data, rtol=1e-5)

  def test_raises_on_unknown_group(self):
    evaluator = evaluators.Evaluator(
        {'mse': deterministic_losses.MSE()},
        aggregators=aggregation.Aggregator(('k',), weight_by=[]),
    )
    term = costs.BackgroundMisfit(
        evaluator, {'x': cx.field(jnp.zeros(4), K)}, group='noise'
    )
    with self.assertRaisesRegex(KeyError, 'does not exist'):
      term(_evaluation())


class CostTest(absltest.TestCase):

  def test_weighted_contributions_sum_to_total(self):
    model = _make_model()
    model.x.set_value(cx.field(jnp.ones(4), K))
    cost = costs.Cost(
        terms={
            'prior': costs.ControlPrior(),
            'constant': lambda ev: cx.field(3.0),
        },
        weights={'constant': 2.0},
    )
    total, contributions = cost(_evaluation(model=model))
    np.testing.assert_allclose(contributions['prior'].data, 2.0)
    np.testing.assert_allclose(contributions['constant'].data, 6.0)
    np.testing.assert_allclose(total.data, 8.0)

  def test_rejects_non_scalar_terms(self):
    cost = costs.Cost(terms={'bad': lambda ev: cx.field(jnp.ones(2), 'i')})
    with self.assertRaisesRegex(ValueError, 'must reduce to a scalar'):
      cost(_evaluation())

  def test_rejects_unknown_weights(self):
    with self.assertRaisesRegex(ValueError, 'do not correspond'):
      costs.Cost(terms={'prior': costs.ControlPrior()}, weights={'x': 1.0})

  def test_rejects_empty_terms(self):
    with self.assertRaisesRegex(ValueError, 'at least one term'):
      costs.Cost(terms={})


if __name__ == '__main__':
  absltest.main()
