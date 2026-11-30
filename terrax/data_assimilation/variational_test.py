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
import optax
from terrax.core import coordinates
from terrax.core import random_processes
from terrax.core import typing as core_typing
from terrax.data_assimilation import controls
from terrax.data_assimilation import costs
from terrax.data_assimilation import solvers
from terrax.data_assimilation import tape_utils
from terrax.data_assimilation import variational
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
K = cx.LabeledAxis('k', np.arange(6))
X_TRUE = np.array([1.0, 2.5, 0.5, -1.0, 3.0, 1.5], dtype=np.float32)
X_BACKGROUND = X_TRUE + np.array(
    [0.5, -0.4, 0.3, 0.6, -0.5, 0.2], dtype=np.float32
)


def _deterministic_model(x):
  model = lorenz96.Lorenz96(k_axis=K, forcing=8.0, dt=DT)
  model.x.set_value(cx.field(jnp.asarray(x), K))
  return model


def _stochastic_model(x, seed=0):
  random_proc = random_processes.NormalUncorrelated.construct(
      mean=0.0, std=1.0, coord=K, rngs=nnx.Rngs(seed)
  )
  param = lorenz96.StochasticLinearParameterization(random_process=random_proc)
  model = lorenz96.Lorenz96(
      k_axis=K, parameterizations=(param,), forcing=8.0, dt=DT
  )
  model.x.set_value(cx.field(jnp.asarray(x), K))
  return model


def _mse_evaluator():
  return evaluators.NestedEvaluators({
      'slow': evaluators.Evaluator(
          {'mse': deterministic_losses.MSE()},
          aggregators=aggregation.Aggregator(('timedelta', 'k'), weight_by=[]),
      )
  })


def _truth(model, steps):
  window = windows.Window({'slow': {'x': K}})
  template = {
      'slow': {
          'x': cx.field(
              jnp.zeros((steps, K.shape[0])),
              coordinates.TimeDelta(np.arange(1, steps + 1) * STEP),
              K,
          )
      }
  }
  return window.predict(model, template)


class StrongConstraintTest(absltest.TestCase):
  """Deterministic 4D-Var: only the initial state is a control."""

  def _system(self, with_background_prior=False):
    targets = _truth(_deterministic_model(X_TRUE), steps=4)
    model = _deterministic_model(X_BACKGROUND)
    terms = {'observations': costs.ObservationMisfit(_mse_evaluator())}
    if with_background_prior:
      terms['background'] = costs.ControlPrior(groups=['state'])
    system = variational.VariationalAssimilation(
        model,
        controls={'state': controls.Identity(target=core_typing.Prognostic)},
        window=windows.Window({'slow': {'x': K}}),
        cost=costs.Cost(terms),
    )
    return system, targets

  def test_initial_controls_reproduce_the_model_state(self):
    system, _ = self._system()
    values = system.control_values()
    self.assertEqual(list(values), ['state'])
    self.assertEqual(list(values['state']), ['x'])
    np.testing.assert_array_equal(values['state']['x'].data, X_BACKGROUND)
    state = system.state_values()['state']
    self.assertCountEqual(state, ['x', 'time'])

  def test_evaluate_is_pure(self):
    system, targets = self._system()
    first, terms = system.evaluate(targets)
    self.assertEqual(list(terms), ['observations'])
    np.testing.assert_allclose(first, terms['observations'])
    second, _ = system.evaluate(targets)
    np.testing.assert_allclose(first, second)
    # The system's model is untouched by evaluations.
    np.testing.assert_array_equal(system.model.x.get_value().data, X_BACKGROUND)

  def test_truth_has_zero_misfit(self):
    system, targets = self._system()
    total, _ = system.evaluate(
        targets, {'state': {'x': cx.field(jnp.asarray(X_TRUE), K)}}
    )
    self.assertLess(float(total), 1e-8)

  def test_solve_recovers_the_truth(self):
    system, targets = self._system()
    initial, _ = system.evaluate(targets)
    result = system.solve(
        targets, solvers.LBFGS(n_steps=30, tolerance=1e-10)
    )
    self.assertIsNone(result.nonfinite_step)
    self.assertLess(result.costs[-1], 1e-3 * initial)
    np.testing.assert_allclose(
        system.control_values()['state']['x'].data, X_TRUE, atol=1e-2
    )

  def test_adam_decreases_the_cost(self):
    system, targets = self._system(with_background_prior=True)
    solver = solvers.GradientDescent(
        optax.adam(0.05), n_steps=20, record_history=True
    )
    result = system.solve(targets, solver)
    self.assertLess(result.costs[-1], result.costs[0])
    self.assertCountEqual(result.terms, ['observations', 'background'])
    self.assertEqual(list(result.gradient_norms), ['state.x'])

  def test_analysis_applies_controls_without_touching_the_model(self):
    system, targets = self._system()
    initial = system.control_values()
    system.solve(
        targets, solvers.LBFGS(n_steps=10, tolerance=1e-8)
    )
    analysis = system.analysis()
    np.testing.assert_array_equal(
        analysis.x.get_value().data,
        system.control_values()['state']['x'].data,
    )
    np.testing.assert_array_equal(system.model.x.get_value().data, X_BACKGROUND)
    # The background model is recovered from the initial controls.
    background = system.analysis(initial)
    np.testing.assert_array_equal(background.x.get_value().data, X_BACKGROUND)
    # Rolling the analysis out reproduces the predictions of the system.
    expected = system.predict(targets)['slow']['x']
    actual = windows.Window({'slow': {'x': K}}).predict(analysis, targets)
    np.testing.assert_allclose(
        actual['slow']['x'].data, expected.data, atol=1e-6
    )

  def test_predict_with_another_window(self):
    system, targets = self._system()
    window = windows.Window({'slow': {'x': K, 'time': cx.Scalar()}})
    td = coordinates.TimeDelta(np.arange(1, 3) * STEP)
    template = {
        'slow': {
            'x': cx.field(jnp.zeros((2, K.shape[0])), td, K),
            'time': cx.field(jnp.zeros(2), td),
        }
    }
    predictions = system.predict(template, window=window)
    self.assertCountEqual(predictions['slow'], ['x', 'time'])
    self.assertEqual(predictions['slow']['time'].dims, ('timedelta',))
    np.testing.assert_allclose(
        predictions['slow']['x'].data,
        system.predict(targets)['slow']['x'].data[:2],
        atol=1e-6,
    )

  def test_predict_includes_the_initial_time(self):
    system, targets = self._system()
    td = coordinates.TimeDelta(np.arange(0, 3) * STEP)
    targets = {'slow': {'x': cx.field(jnp.zeros((3, K.shape[0])), td, K)}}
    predictions = system.predict(targets)['slow']['x']
    self.assertEqual(predictions.dims, ('timedelta', 'k'))
    np.testing.assert_array_equal(predictions.data[0], X_BACKGROUND)

  def test_requires_a_control_group(self):
    with self.assertRaisesRegex(ValueError, 'at least one control group'):
      variational.VariationalAssimilation(
          _deterministic_model(X_BACKGROUND),
          controls={},
          window=windows.Window({'slow': {'x': K}}),
          cost=costs.Cost({'c': lambda ev: cx.field(0.0)}),
      )

  def test_requires_rng_to_reinitialize_randomness(self):
    with self.assertRaisesRegex(ValueError, 'requires an rng'):
      variational.VariationalAssimilation(
          _deterministic_model(X_BACKGROUND),
          controls={'state': controls.Identity(target=core_typing.Prognostic)},
          window=windows.Window({'slow': {'x': K}}),
          cost=costs.Cost({'c': lambda ev: cx.field(0.0)}),
          reinitialize_randomness=True,
      )

  def test_update_weights_rescales_terms_without_recompiling(self):
    system, targets = self._system(with_background_prior=True)
    _, terms = system.evaluate(targets)
    compiled_before = system._window_fns(targets)
    system.update_weights({'background': 3.0, 'observations': 0.5})
    self.assertEqual(system.weights, {'observations': 0.5, 'background': 3.0})
    total, reweighted = system.evaluate(targets)
    np.testing.assert_allclose(
        reweighted['background'], 3.0 * terms['background'], rtol=1e-6
    )
    np.testing.assert_allclose(
        reweighted['observations'], 0.5 * terms['observations'], rtol=1e-6
    )
    np.testing.assert_allclose(
        total, reweighted['background'] + reweighted['observations'], rtol=1e-6
    )
    # The compiled objective is reused: weights are inputs, not constants.
    self.assertIs(system._window_fns(targets), compiled_before)
    with self.assertRaisesRegex(KeyError, 'do not exist'):
      system.update_weights({'nonexistent': 1.0})

  def test_solver_reuses_the_compiled_step_across_solves(self):
    system, targets = self._system(with_background_prior=True)
    solver = solvers.GradientDescent(optax.adam(0.05), n_steps=2)
    objective = system.objective(targets)
    first = objective.raw_value_and_grad(system.control_values())
    system.solve(targets, solver)
    system.update_weights({'background': 2.0})
    system.solve(targets, solver)
    objective = system.objective(targets)
    second = objective.raw_value_and_grad(system.control_values())
    self.assertIs(first, second)
    self.assertLen(solver._apply, 1)


class WeakConstraintEnsembleTest(absltest.TestCase):
  """Stochastic model, ensemble of noise realizations scored with CRPS."""

  ENSEMBLE = cx.SizedAxis('ensemble', 4)
  BG_ENS = cx.SizedAxis('bg_ens', 8)
  STEPS = 3

  def _system(self):
    targets = _truth(_stochastic_model(X_TRUE, seed=1), steps=self.STEPS)
    background = {
        'x': cx.field(
            X_BACKGROUND
            + 0.3 * jax.random.normal(jax.random.key(2), (8, K.shape[0])),
            self.BG_ENS,
            K,
        )
    }
    model = _stochastic_model(X_BACKGROUND).to_vectorized(
        {core_typing.SimulationVariable: self.ENSEMBLE}
    )
    transform = controls.ScaledIncrement.from_background_ensemble(
        background, dim='bg_ens', target=core_typing.Prognostic
    )
    # Start the model at the background mean, so that increments start at 0.
    x = model.vectorized_model.x
    background = transform.background_values()['x']
    x.set_value(background.broadcast_like(x.get_value()))
    rng = cx.field(
        jax.random.split(jax.random.key(0), self.ENSEMBLE.size), self.ENSEMBLE
    )
    model.initialize_random_processes(rng)
    tape_utils.install_tapes(
        model,
        length=self.STEPS + 1,
        rng=jax.random.key(3),
        vectorize_coord=self.ENSEMBLE,
    )
    crps = evaluators.NestedEvaluators({
        'slow': evaluators.Evaluator(
            {'crps': probabilistic_losses.CRPS()},
            aggregators=aggregation.Aggregator(
                ('ensemble', 'timedelta', 'k'), weight_by=[]
            ),
        )
    })
    system = variational.VariationalAssimilation(
        model,
        controls={
            'state': transform,
            'noise': controls.Identity(
                target=random_processes.RandomnessTape
            ),
        },
        window=windows.Window({'slow': {'x': K}}),
        cost=costs.Cost(
            {
                'observations': costs.ObservationMisfit(crps),
                'background': costs.ControlPrior(groups=['state']),
                'model_error': costs.NoisePrior(),
            },
            weights={'model_error': 0.1},
        ),
        reinitialize_randomness=True,
        rng=rng,
    )
    return system, targets

  def test_controls_start_at_the_background_mean(self):
    system, _ = self._system()
    values = system.control_values()
    self.assertCountEqual(values, ['state', 'noise'])
    # The model holds the background mean, so increments start at zero.
    np.testing.assert_allclose(values['state']['x'].data, 0.0, atol=1e-5)
    self.assertEqual(values['state']['x'].dims, ('k',))  # shared by members.
    (tape,) = values['noise'].values()
    self.assertEqual(tape.dims, ('ensemble', 'tape_idx', 'k'))

  def test_terms_are_finite_scalars(self):
    system, targets = self._system()
    total, terms = system.evaluate(targets)
    self.assertEqual(total.shape, ())
    self.assertCountEqual(terms, ['observations', 'background', 'model_error'])
    for name, value in terms.items():
      self.assertEqual(value.shape, (), msg=name)
      self.assertTrue(np.isfinite(value), msg=name)
    np.testing.assert_allclose(terms['background'], 0.0, atol=1e-8)

  def test_gradients_reach_both_groups_and_cost_decreases(self):
    system, targets = self._system()
    solver = solvers.GradientDescent(
        optax.adam(0.05), n_steps=20, record_history=True
    )
    result = system.solve(targets, solver)
    self.assertIsNone(result.nonfinite_step)
    self.assertLess(result.costs[-1], result.costs[0])
    groups = {name.split('.')[0] for name in result.gradient_norms}
    self.assertEqual(groups, {'state', 'noise'})
    for norms in result.gradient_norms.values():
      self.assertGreater(float(norms[0]), 0.0)

  def test_analysis_reproduces_the_scored_trajectory(self):
    system, targets = self._system()
    system.solve(
        targets,
        solvers.GradientDescent(optax.adam(0.05), n_steps=3),
    )
    expected = system.predict(targets)['slow']['x']
    analysis = system.analysis()
    actual = windows.Window({'slow': {'x': K}}).predict(analysis, targets)
    np.testing.assert_allclose(
        actual['slow']['x'].data, expected.data, atol=1e-5
    )
    # The system's model still holds the background and rewound tapes.
    np.testing.assert_allclose(
        system.model.vectorized_model.x.get_value().data[0],
        system.groups['state'].transform.background_values()['x'].data,
        atol=1e-5,
    )
    for position in tape_utils.tape_positions(system.model).values():
      np.testing.assert_array_equal(position.data, 0)

  def test_validate_tapes_raises_when_too_short(self):
    system, targets = self._system()
    longer = _truth(_stochastic_model(X_TRUE, seed=1), steps=self.STEPS + 2)
    with self.assertRaisesRegex(ValueError, 'too short'):
      system.validate_tapes(longer)
    system.validate_tapes(targets)


class AggregatingWindowTest(absltest.TestCase):
  """An `AggregatingWindow` is a drop-in for `Window` with the same cost."""

  def _systems(self, deterministic: bool, include_t0: bool):
    """Returns (materializing, aggregating) systems for the same problem."""
    steps = 4
    if deterministic:
      targets = _truth(_deterministic_model(X_TRUE), steps=steps)
      make_model = lambda: _deterministic_model(X_BACKGROUND)
      evaluator = _mse_evaluator()
      extra = {}
    else:
      ensemble = cx.SizedAxis('ensemble', 3)
      targets = _truth(_stochastic_model(X_TRUE, seed=1), steps=steps)
      rng = cx.field(
          jax.random.split(jax.random.key(0), ensemble.size), ensemble
      )

      def make_model():
        model = _stochastic_model(X_BACKGROUND).to_vectorized(
            {core_typing.SimulationVariable: ensemble}
        )
        model.initialize_random_processes(rng)
        tape_utils.install_tapes(
            model, length=steps + 1, rng=jax.random.key(3),
            vectorize_coord=ensemble,
        )
        return model

      evaluator = evaluators.NestedEvaluators({
          'slow': evaluators.Evaluator(
              {'crps': probabilistic_losses.CRPS()},
              aggregators=aggregation.Aggregator(
                  ('ensemble', 'timedelta', 'k'), weight_by=[]
              ),
          )
      })
      extra = dict(reinitialize_randomness=True, rng=rng)
    if include_t0:
      x = targets['slow']['x']
      td = cx.coords.extract(x.coordinate, coordinates.TimeDelta)
      new_td = coordinates.TimeDelta(
          np.concatenate([[np.timedelta64(0, 's')], td.deltas])
      )
      x0 = jnp.asarray(X_TRUE)[None]
      targets = {
          'slow': {
              'x': cx.field(jnp.concatenate([x0, x.data], axis=0), new_td, K)
          }
      }
    queries_spec = {'slow': {'x': K}}
    cost = costs.Cost({
        'observations': costs.ObservationMisfit(evaluator),
        'background': costs.ControlPrior(groups=['state']),
    })
    make_system = lambda window: variational.VariationalAssimilation(
        make_model(),
        controls={'state': controls.Identity(target=core_typing.Prognostic)},
        window=window,
        cost=cost,
        **extra,
    )
    materializing = make_system(windows.Window(queries_spec))
    aggregating = make_system(
        windows.AggregatingWindow(queries_spec, evaluator=evaluator)
    )
    return materializing, aggregating, targets

  def test_deterministic_cost_and_gradient_match(self):
    materializing, aggregating, targets = self._systems(
        deterministic=True, include_t0=False
    )
    total_m, terms_m = materializing.evaluate(targets)
    total_a, terms_a = aggregating.evaluate(targets)
    np.testing.assert_allclose(total_a, total_m, rtol=1e-5)
    for name in terms_m:
      np.testing.assert_allclose(terms_a[name], terms_m[name], rtol=1e-5)
    _, _, grad_m = materializing.objective(targets).value_and_grad(
        materializing.control_values()
    )
    _, _, grad_a = aggregating.objective(targets).value_and_grad(
        aggregating.control_values()
    )
    np.testing.assert_allclose(
        grad_a['state']['x'].data, grad_m['state']['x'].data, rtol=1e-4
    )

  def test_ensemble_crps_with_initial_time_matches(self):
    materializing, aggregating, targets = self._systems(
        deterministic=False, include_t0=True
    )
    total_m, _ = materializing.evaluate(targets)
    total_a, _ = aggregating.evaluate(targets)
    np.testing.assert_allclose(total_a, total_m, rtol=1e-5)

  def test_predict_still_materializes(self):
    materializing, aggregating, targets = self._systems(
        deterministic=True, include_t0=True
    )
    expected = materializing.predict(targets)['slow']['x']
    actual = aggregating.predict(targets)['slow']['x']
    self.assertEqual(actual.dims, ('timedelta', 'k'))
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-6)

  def test_solve_matches_the_materializing_window(self):
    materializing, aggregating, targets = self._systems(
        deterministic=True, include_t0=False
    )
    solver = solvers.GradientDescent(optax.adam(0.05), n_steps=5)
    result_m = materializing.solve(targets, solver)
    result_a = aggregating.solve(targets, solver)
    np.testing.assert_allclose(result_a.costs, result_m.costs, rtol=1e-5)


if __name__ == '__main__':
  absltest.main()
