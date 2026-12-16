# Copyright 2025 Google LLC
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

import dataclasses
import functools
from typing import Any
from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
from fiddle.experimental import auto_config
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import api
from terrax.core import coordinates
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import observation_operators
from terrax.core import random_processes
from terrax.core import testing
from terrax.core import transforms as trxt
from terrax.core import typing

map_fields = functools.partial(jax.tree.map, is_leaf=cx.is_field)


@nnx.dataclass
class MockModel(api.Model):
  """A mock model for testing purposes."""

  x: cx.Coordinate
  steady_increment: nnx.Param[jax.Array] = nnx.data(
      default_factory=lambda: nnx.Param(0.0)
  )
  modulation_factor: dynamic_io.DynamicInputSlice | None = None
  random_increment: random_processes.NormalUncorrelated | None = None
  data_key: str = 'prognostics'
  prognostic_var_key: str = 'population'
  dynamic_modulation_key: str = 'modulation'
  operators: dict[str, Any] = nnx.data(default_factory=dict)

  def __post_init__(self):
    self.prognostics = typing.Prognostic({
        'time': cx.field(jdt.Datetime.from_isoformat('2000-01-01')),
        self.prognostic_var_key: cx.field(np.zeros(self.x.shape), self.x),
    })

  @module_utils.ensure_unchanged_state_structure
  def assimilate(self, observations: typing.Observation) -> None:
    data = observations[self.data_key]
    self.prognostics.set_value({
        'time': data['time'],
        self.prognostic_var_key: data[self.prognostic_var_key],
    })

  @module_utils.ensure_unchanged_state_structure
  def advance(self) -> None:
    time = self.prognostics.get_value()['time']
    population = self.prognostics.get_value()[self.prognostic_var_key]
    modulation = 1.0
    if self.modulation_factor is not None:
      modulation = self.modulation_factor(time)[self.dynamic_modulation_key]
    noise = 0.0
    if self.random_increment is not None:
      noise = self.random_increment.state_values(coord=self.x)
      self.random_increment.advance()
    next_population = population * modulation + self.steady_increment + noise
    self.prognostics.set_value({
        'time': time + self.timestep,
        self.prognostic_var_key: next_population,
    })

  @module_utils.ensure_unchanged_state_structure
  def observe(self, queries: typing.Queries) -> typing.Observation:
    prognostic = self.prognostics.get_value()
    result = {}
    operators = {
        self.data_key: observation_operators.DataObservationOperator(prognostic)
    } | self.operators
    for k, q in queries.items():
      if k not in operators:
        raise ValueError(f'No operator for query key: {k}')
      result[k] = operators[k].observe(prognostic, q)
    return result

  @property
  def timestep(self):
    return np.timedelta64(1, 'h')


class AuxiliaryLeakingOperator(observation_operators.ObservationOperatorABC):
  """Operator that violates the `observe` contract by returning all entries."""

  def observe(self, inputs, query):
    del inputs  # unused.
    return {k: cx.field(0.0) for k in query}


@auto_config.auto_config
def construct_mock_model() -> MockModel:
  """Constructs a mock model for testing purposes."""
  x = cx.SizedAxis('x', 3)
  modulation_factor = dynamic_io.DynamicInputSlice(
      keys_to_coords={'modulation': x},
      observation_key='modulation',
  )
  random_increment = random_processes.NormalUncorrelated.construct(
      coord=x,
      mean=0.0,
      std=1.0,
      rngs=nnx.Rngs(0),
  )
  # Adding demo operators with different output types for testing purposes.
  # x_at_0: Selects values at x=0 coordinate.
  x_at_0 = trxt.Sequential([trxt.SelectKeys('population'), trxt.Isel({'x': 0})])
  # below_threshold: Selects values where population < thresholds.
  get_population_thresholds = trxt.Sequential([
      trxt.SelectKeys('thresholds'),
      trxt.RenameKeys({'thresholds': 'population'}),
  ])
  below_threshold = trxt.EntrywiseBinaryOp(
      op='less_than',
      operand_transform=get_population_thresholds,
      inputs_transform=trxt.SelectKeys('population'),
  )

  operators = {
      'x_at_0': observation_operators.TransformObservationOperator(x_at_0),
      'below_threshold': observation_operators.TransformObservationOperator(
          transform=below_threshold,
          requested_fields_from_query=('thresholds',),
      ),
  }
  return MockModel(
      x=x,
      modulation_factor=modulation_factor,
      random_increment=random_increment,
      operators=operators or {},
  )


class ModelApiTest(parameterized.TestCase):
  """Tests Model API methods."""

  def setUp(self):
    super().setUp()
    self.model = construct_mock_model()
    t0 = jdt.Datetime.from_isoformat('2000-01-01')
    self.x = self.model.x
    self.timedelta = coordinates.TimeDelta(
        np.arange(3) * np.timedelta64(1, 'h')
    )
    as_jnp = lambda x: jax.tree.map(jnp.asarray, x)
    self.inputs = as_jnp({
        'prognostics': {
            'population': cx.field(np.ones(self.x.shape), self.x),
            'time': cx.field(t0),
        }
    })
    self.dynamic_inputs = as_jnp({
        'modulation': {
            'modulation': cx.field(
                np.ones(self.timedelta.shape + self.x.shape),
                self.timedelta,
                self.x,
            ),
            'time': cx.field(t0 + self.timedelta.deltas, self.timedelta),
        },
    })
    self.batch_axis = cx.SizedAxis('batch', 5)
    self.ensemble_axis = cx.SizedAxis('ensemble', 3)
    replicate_batch_axis = lambda x: x.broadcast_like(
        cx.coords.compose(self.batch_axis, x.coordinate)
    )
    self.batched_inputs = map_fields(replicate_batch_axis, self.inputs)
    self.rng = cx.field(jax.random.key(0), cx.Scalar())
    self.ensemble_rng = cx.field(
        jax.random.split(jax.random.key(0), self.ensemble_axis.size),
        self.ensemble_axis,
    )
    self.queries = {'prognostics': {'population': self.x}}

  def test_api_methods(self):
    """Tests assimilate, advance, and observe methods."""
    with self.subTest('update_dynamic_inputs'):
      self.model.update_dynamic_inputs(self.dynamic_inputs)

    with self.subTest('initialize_random_processes'):
      self.model.initialize_random_processes(self.rng)

    with self.subTest('assimilate'):
      self.model.assimilate(self.inputs)
      np.testing.assert_allclose(
          self.model.prognostics.get_value()['population'].data,
          self.inputs['prognostics']['population'].data,
      )
    with self.subTest('advance'):
      initial_population = self.model.prognostics.get_value()['population'].data
      self.model.advance()
      final_population = self.model.prognostics.get_value()['population'].data
      self.assertFalse(np.all(initial_population == final_population))

    with self.subTest('observe'):
      obs = self.model.observe(self.queries)
      model_population = self.model.prognostics.get_value()['population'].data
      np.testing.assert_allclose(
          obs['prognostics']['population'].data,
          model_population,
      )
      self.assertEqual(obs['prognostics']['population'].coordinate, self.x)

  @parameterized.named_parameters(
      dict(testcase_name='not_vectorized', vectorized=False),
      dict(testcase_name='ensemble_vectorized', vectorized=True),
  )
  def test_running_model_changes_only_simulation_state(self, vectorized):
    """Tests that parameters and dynamic inputs are unchanged by a run."""
    model, inputs, rng = self.model, self.inputs, self.rng
    model.update_dynamic_inputs(self.dynamic_inputs)
    if vectorized:
      model = model.to_vectorized({
          typing.Prognostic: self.ensemble_axis,
          typing.Randomness: self.ensemble_axis,
      })
      inputs = map_fields(
          lambda x: x.broadcast_like(
              cx.coords.compose(self.ensemble_axis, x.coordinate)
          ),
          inputs,
      )
      rng = self.ensemble_rng

    def run():
      model.reset_diagnostic_state()
      model.initialize_random_processes(rng)
      model.assimilate(inputs)
      for _ in range(2):
        model.advance()
      return model.observe(self.queries)

    observed = testing.assert_only_simulation_state_changes(model, run)
    # The run did change the simulation state: population grew by random steps.
    self.assertFalse(np.any(observed['prognostics']['population'].data == 1.0))

  def test_updating_dynamic_inputs_changes_only_dynamic_inputs(self):
    testing.assert_only_simulation_state_changes(
        self.model,
        lambda: self.model.update_dynamic_inputs(self.dynamic_inputs),
        allowed_to_change=typing.DynamicInput,
    )

  def test_inference_model_observe_rejects_returned_auxiliary_entries(self):
    model = MockModel(x=self.x, operators={'leaky': AuxiliaryLeakingOperator()})
    inference_model = api.InferenceModel.from_model_api(model)
    state = inference_model.assimilate(self.inputs)
    queries = {'leaky': {'a': cx.Scalar(), 'b': typing.Auxiliary(cx.Scalar())}}
    with self.assertRaisesRegex(ValueError, 'must not be returned'):
      inference_model.observe(state, queries)

  def test_batch_vectorized_api_methods(self):
    """Tests vectorized assimilate, advance, and observe methods."""
    self.model.update_dynamic_inputs(self.dynamic_inputs)
    self.model.initialize_random_processes(self.rng)
    v_model = self.model.to_vectorized({typing.Prognostic: self.batch_axis})
    v_model.assimilate(self.batched_inputs)
    v_model.advance()
    obs = v_model.observe(self.queries)
    self.assertEqual(
        obs['prognostics']['population'].coordinate,
        cx.coords.compose(self.batch_axis, self.x),
    )

  def test_ensemble_vectorized_api_methods(self):
    """Tests vectorized assimilate, advance, and observe methods."""
    self.model.update_dynamic_inputs(self.dynamic_inputs)
    v_model = self.model.to_vectorized({
        typing.Prognostic: self.ensemble_axis,
        typing.Randomness: self.ensemble_axis,
    })
    ensemble_inputs = jax.tree.map(
        lambda x: jnp.stack([x] * self.ensemble_axis.size), self.inputs
    )
    # could also call assimilate prior to vectorization for the same effect.
    ensemble_inputs = cx.tag(ensemble_inputs, self.ensemble_axis)
    v_model.initialize_random_processes(self.ensemble_rng)
    v_model.assimilate(ensemble_inputs)
    v_model.advance()
    obs = v_model.observe(self.queries)
    self.assertEqual(
        obs['prognostics']['population'].coordinate,
        cx.coords.compose(self.ensemble_axis, self.x),
    )

  def test_to_vectorized_clone_all(self):
    """Tests that clone_all isolates non-vectorized state and containers."""
    with self.subTest('clone_all_false_shares_non_vectorized_vars'):
      model = construct_mock_model()
      v_model = model.to_vectorized({typing.Prognostic: self.batch_axis})
      self.assertIs(
          v_model.vectorized_model.steady_increment, model.steady_increment
      )
      self.assertIs(
          v_model.vectorized_model.random_increment.core,
          model.random_increment.core,
      )
      self.assertIsNot(
          v_model.vectorized_model.prognostics, model.prognostics
      )

    with self.subTest('clone_all_true_isolates_vars_and_samplers'):
      model = construct_mock_model()
      v_model = model.to_vectorized(
          {typing.Prognostic: self.batch_axis}, clone_all=True
      )
      self.assertIsNot(
          v_model.vectorized_model.steady_increment, model.steady_increment
      )
      self.assertIsNot(
          v_model.vectorized_model.random_increment.core,
          model.random_increment.core,
      )
      self.assertIsNot(
          v_model.vectorized_model.random_increment.samplers,
          model.random_increment.samplers,
      )
      # Mutating samplers in place on vectorized model leaves original intact.
      tape = cx.field(
          jnp.zeros((2, 3)), cx.SizedAxis('tape_idx', 2), self.x
      )
      orig_sampler = model.random_increment.samplers['normal']
      v_model.vectorized_model.random_increment.samplers['normal'] = (
          random_processes.TapeSampler(orig_sampler, tape)
      )
      self.assertIs(model.random_increment.samplers['normal'], orig_sampler)

    with self.subTest('nested_to_vectorized_forwards_clone_all'):
      model = construct_mock_model()
      v1 = model.to_vectorized({typing.Prognostic: self.batch_axis})
      v2 = v1.to_vectorized(
          {typing.Randomness: self.ensemble_axis}, clone_all=True
      )
      self.assertIsNot(
          v2.vectorized_model.steady_increment, model.steady_increment
      )

  def test_vector_axis_for(self):
    """Tests the vectorization coordinates returned for state filters."""
    v_model = self.model.to_vectorized({typing.Prognostic: self.batch_axis})
    v_model = v_model.to_vectorized({typing.Randomness: self.ensemble_axis})
    with self.subTest('vectorized_filter'):
      self.assertEqual(
          v_model.vector_axis_for(typing.Prognostic), self.batch_axis
      )
      self.assertEqual(
          v_model.vector_axis_for(typing.Randomness), self.ensemble_axis
      )
    with self.subTest('remainder'):
      self.assertEqual(v_model.vector_axis_for(typing.Diagnostic), cx.Scalar())
    with self.subTest('ambiguous_filter'):
      with self.assertRaisesRegex(ValueError, 'cannot identify vectorization'):
        v_model.vector_axis_for(nnx.All(typing.Prognostic, typing.Randomness))

  def test_raises_on_pytree_state_change(self):
    """Tests that ensure_unchanged_state_structure raise."""
    with self.subTest('assimilate_with_batched_input'):
      model = construct_mock_model()
      with self.assertRaisesRegex(
          ValueError,
          'change in the pytree structure detected while running "assimilate"',
      ):
        model.assimilate(self.batched_inputs)

    with self.subTest('advance_with_partial_vectorization'):
      model = construct_mock_model()
      model.update_dynamic_inputs(self.dynamic_inputs)
      model.initialize_random_processes(self.rng)
      module_utils.vectorize_module(
          model.random_increment, {typing.Randomness: self.batch_axis}
      )
      with self.assertRaisesRegex(
          ValueError,
          'change in the pytree structure detected while running "advance"',
      ):
        model.advance()


class InferenceModelApiTest(parameterized.TestCase):
  """Tests InferenceModel API."""

  def setUp(self):
    super().setUp()
    self.model_config = construct_mock_model.as_buildable()
    self.inference_model = api.InferenceModel.from_model_api(
        api.Model.from_fiddle_config(self.model_config)
    )
    t0 = jdt.Datetime.from_isoformat('2000-01-01')
    self.x = cx.SizedAxis('x', 3)
    self.timedelta = coordinates.TimeDelta(
        np.arange(3) * np.timedelta64(1, 'h')
    )
    self.inputs = {
        'prognostics': {
            'population': cx.field(np.ones(self.x.shape), self.x),
            'time': cx.field(t0),
        }
    }
    self.dynamic_inputs = {
        'modulation': {
            'modulation': cx.field(
                np.ones(self.timedelta.shape + self.x.shape),
                self.timedelta,
                self.x,
            ),
            'time': cx.field(t0 + self.timedelta.deltas, self.timedelta),
        },
    }
    self.queries = {'prognostics': {'population': self.x}}
    self.rng = cx.field(jax.random.key(0))

  def test_api_methods(self):
    """Tests assimilate, advance, and observe methods."""
    state = self.inference_model.assimilate(
        self.inputs, self.dynamic_inputs, self.rng
    )
    state = self.inference_model.advance(state, self.dynamic_inputs)
    obs = self.inference_model.observe(state, self.queries)
    self.assertEqual(obs['prognostics']['population'].coordinate, self.x)

  def test_model_is_immutable(self):
    """Tests that the InferenceModel itself is immutable."""
    state = self.inference_model.assimilate(
        self.inputs, self.dynamic_inputs, self.rng
    )
    new_state = self.inference_model.advance(state, self.dynamic_inputs)
    self.assertIsNot(state, new_state)
    pop_before = state.prognostics['prognostics']['population'].data
    pop_after = new_state.prognostics['prognostics']['population'].data
    self.assertFalse(np.all(pop_before == pop_after))
    # check that original state is unchanged
    np.testing.assert_allclose(
        state.prognostics['prognostics']['population'].data,
        self.inputs['prognostics']['population'].data,
    )
    second_new_state = self.inference_model.advance(state, self.dynamic_inputs)
    np.testing.assert_allclose(
        new_state.prognostics['prognostics']['population'].data,
        second_new_state.prognostics['prognostics']['population'].data,
    )

  def test_raises_on_insufficient_state(self):
    """Tests that the API raises on insufficient state."""
    with self.assertRaisesRegex(
        TypeError,
        'JAX raised TypeError.* This often indicates uninitialized state',
    ):
      self.inference_model.assimilate(self.inputs, self.dynamic_inputs)

  def test_config_metadata_hash_computed_once(self):
    """Tests that config metadata hash is precomputed once on InferenceModel."""

    class _CountingConfig:

      def __init__(self, label: str):
        self.label = label
        self.str_calls = 0

      def __str__(self) -> str:
        self.str_calls += 1
        return f'CountingConfig({self.label})'

    cfg_a = _CountingConfig('a')
    model_a = dataclasses.replace(self.inference_model, fiddle_config=cfg_a)
    self.assertEqual(cfg_a.str_calls, 1)

    @jax.jit
    def get_param(m: api.InferenceModel):
      return m.model_state

    # Repeated flattens, treedef equality/hash, JIT calls, and state updates
    # must reuse the precomputed metadata without re-stringifying the config.
    for _ in range(3):
      leaves, treedef = jax.tree.flatten(model_a)
      _ = hash(treedef)
      unflattened = jax.tree.unflatten(treedef, leaves)
      self.assertEqual(jax.tree.structure(unflattened), treedef)
      _ = get_param(model_a)
    model_a_same_cfg = dataclasses.replace(
        model_a, model_state=model_a.model_state
    )
    self.assertEqual(
        jax.tree.structure(model_a_same_cfg), jax.tree.structure(model_a)
    )
    self.assertEqual(cfg_a.str_calls, 1)

    with self.subTest('equal_distinct_configs_have_equal_treedef'):
      cfg_a_copy = _CountingConfig('a')
      model_a_copy = dataclasses.replace(
          self.inference_model, fiddle_config=cfg_a_copy
      )
      self.assertEqual(
          jax.tree.structure(model_a_copy), jax.tree.structure(model_a)
      )
      self.assertEqual(
          hash(jax.tree.structure(model_a_copy)),
          hash(jax.tree.structure(model_a)),
      )
      # PyTreeDef.__hash__ omits aux_data; exercise _OpaqueConfigMetadata hash
      # directly so equality and hashing invariants are covered.
      self.assertEqual(
          model_a_copy._config_metadata,  # pylint: disable=protected-access
          model_a._config_metadata,  # pylint: disable=protected-access
      )
      self.assertEqual(
          hash(model_a_copy._config_metadata),  # pylint: disable=protected-access
          hash(model_a._config_metadata),  # pylint: disable=protected-access
      )
      self.assertEqual(cfg_a.str_calls, 1)
      self.assertEqual(cfg_a_copy.str_calls, 1)

    with self.subTest('replacing_fiddle_config_recomputes_metadata'):
      cfg_b = _CountingConfig('b')
      model_b = dataclasses.replace(model_a, fiddle_config=cfg_b)
      self.assertEqual(cfg_b.str_calls, 1)
      self.assertNotEqual(
          jax.tree.structure(model_b), jax.tree.structure(model_a)
      )

    with self.subTest('none_and_string_none_differ'):
      model_none = dataclasses.replace(self.inference_model, fiddle_config=None)
      model_str_none = dataclasses.replace(
          self.inference_model, fiddle_config='None'
      )
      self.assertNotEqual(
          jax.tree.structure(model_none), jax.tree.structure(model_str_none)
      )
      self.assertNotEqual(
          model_none._config_metadata,  # pylint: disable=protected-access
          model_str_none._config_metadata,  # pylint: disable=protected-access
      )

    with self.subTest('config_metadata_is_keyword_only'):
      with self.assertRaises(TypeError):
        api.InferenceModel(
            self.inference_model.model_graph_def,
            self.inference_model.model_state,
            self.inference_model.dummy_simulation_state,
            self.inference_model.fiddle_config,
            None,
        )


class InferenceHelpersTest(parameterized.TestCase):
  """Tests inference helper functions."""

  def setUp(self):
    super().setUp()
    t0 = jdt.Datetime.from_isoformat('2000-01-01')
    x = cx.SizedAxis('x', 3)
    self.x = x
    self.model_config = construct_mock_model.as_buildable()
    self.model = api.InferenceModel.from_model_api(
        api.Model.from_fiddle_config(self.model_config)
    )
    self.inputs = {
        'prognostics': {
            'population': cx.field(np.ones(x.shape), x),
            'time': cx.field(t0),
        }
    }
    td = coordinates.TimeDelta(np.arange(3) * np.timedelta64(1, 'h'))
    self.dynamic_inputs = {
        'modulation': {
            'modulation': cx.field(np.ones(td.shape + x.shape), td, x),
            'time': cx.field(t0 + td.deltas, td),
        },
    }
    self.rng = cx.field(jax.random.key(0))

  @parameterized.parameters(
      (False, False),
      (True, False),
      (False, True),
      (True, True),
  )
  def test_unroll_functions(self, prepend_init, trim_last):
    """Tests unroll_from_advance and forecast_steps."""
    expected_steps = 5
    if prepend_init:
      expected_steps += 1
    if trim_last:
      expected_steps -= 1

    start_idx = 0 if prepend_init else 1
    expected_td = coordinates.TimeDelta(
        np.arange(start_idx, start_idx + expected_steps) * self.model.timestep
    )
    expected_coord = cx.coords.compose(expected_td, self.x)

    with self.subTest('unroll_from_advance'):
      state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
      _, trajectory = api.unroll_from_advance(
          self.model,
          initial_state=state,
          timedelta=self.model.timestep,
          steps=5,
          queries={'prognostics': {'population': self.x}},
          dynamic_inputs=self.dynamic_inputs,
          prepend_init=prepend_init,
          trim_last=trim_last,
      )
      self.assertEqual(
          trajectory['prognostics']['population'].coordinate, expected_coord
      )

    with self.subTest('forecast_steps'):
      _, trajectory = api.forecast_steps(
          self.model,
          inputs=self.inputs,
          timedelta=self.model.timestep,
          steps=5,
          queries={'prognostics': {'population': self.x}},
          dynamic_inputs=self.dynamic_inputs,
          rng=self.rng,
          prepend_init=prepend_init,
          trim_last=trim_last,
      )
      self.assertEqual(
          trajectory['prognostics']['population'].coordinate, expected_coord
      )

    with self.subTest('unroll_observations'):
      state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
      _, expected = api.unroll_from_advance(
          self.model,
          initial_state=state,
          timedelta=self.model.timestep,
          steps=5,
          queries={'prognostics': {'population': self.x}},
          dynamic_inputs=self.dynamic_inputs,
          prepend_init=prepend_init,
          trim_last=trim_last,
      )
      obs_only = api.unroll_observations(
          self.model,
          initial_state=state,
          timedelta=self.model.timestep,
          steps=5,
          queries={'prognostics': {'population': self.x}},
          dynamic_inputs=self.dynamic_inputs,
          prepend_init=prepend_init,
          trim_last=trim_last,
      )
      chex.assert_trees_all_close(obs_only, expected)

    with self.subTest('forecast_observations'):
      _, expected = api.forecast_steps(
          self.model,
          inputs=self.inputs,
          timedelta=self.model.timestep,
          steps=5,
          queries={'prognostics': {'population': self.x}},
          dynamic_inputs=self.dynamic_inputs,
          rng=self.rng,
          prepend_init=prepend_init,
          trim_last=trim_last,
      )
      obs_only = api.forecast_observations(
          self.model,
          inputs=self.inputs,
          timedelta=self.model.timestep,
          steps=5,
          queries={'prognostics': {'population': self.x}},
          dynamic_inputs=self.dynamic_inputs,
          rng=self.rng,
          prepend_init=prepend_init,
          trim_last=trim_last,
      )
      chex.assert_trees_all_close(obs_only, expected)

  def test_observations_wrappers_eliminate_unused_diagnostics(self):
    """Tests that dropping final_state allows DCE of unqueried diagnostics."""

    @nnx.dataclass
    class _ModelWithUnusedDiagnostic(api.Model):
      x: cx.Coordinate
      state: typing.Prognostic = nnx.data(init=False)
      unused_diag: typing.Diagnostic = nnx.data(init=False)

      def __post_init__(self):
        self.state = typing.Prognostic(
            cx.field(jnp.zeros(self.x.shape), self.x)
        )
        self.unused_diag = typing.Diagnostic(
            cx.field(jnp.zeros(self.x.shape), self.x)
        )

      def reset_diagnostic_state(self) -> None:
        self.unused_diag.set_value(cx.field(jnp.zeros(self.x.shape), self.x))

      def assimilate(self, inputs: typing.Observation) -> None:
        self.state.set_value(inputs['state']['x'])

      def advance(self) -> None:
        val = self.state.get_value()
        self.state.set_value(val + 1.0)
        # Distinctive primitive (`cbrt`) used only to update the diagnostic.
        diag_update = cx.cmap(jnp.cbrt)(val + 2.0)
        self.unused_diag.set_value(self.unused_diag.get_value() + diag_update)

      def observe(self, queries: typing.Queries) -> typing.Observation:
        result = {}
        if 'state' in queries:
          result['state'] = {'x': self.state.get_value()}
        if 'diag' in queries:
          result['diag'] = {'d': self.unused_diag.get_value()}
        return result

      @property
      def timestep(self) -> np.timedelta64:
        return np.timedelta64(1, 'h')

    inf_model = api.InferenceModel.from_model_api(
        _ModelWithUnusedDiagnostic(x=self.x)
    )
    inputs = {'state': {'x': cx.field(jnp.ones(self.x.shape), self.x)}}
    state_only_query = {'state': {'x': self.x}}
    both_queries = {'state': {'x': self.x}, 'diag': {'d': self.x}}
    td = np.timedelta64(2, 'h')

    def _lower_text(fn, *args, **kwargs) -> str:
      jitted = next(
          cell.cell_contents
          for cell in fn.__closure__
          if hasattr(cell.cell_contents, 'lower')
      )
      return jitted.lower(*args, **kwargs).as_text()

    with self.subTest('forecast_steps_keeps_unused_diagnostic'):
      hlo = _lower_text(
          api.forecast_steps,
          inf_model,
          inputs=inputs,
          queries=state_only_query,
          timedelta=td,
          steps=2,
      )
      self.assertIn('cbrt', hlo)

    with self.subTest('forecast_observations_eliminates_unused_diagnostic'):
      hlo = _lower_text(
          api.forecast_observations,
          inf_model,
          inputs=inputs,
          queries=state_only_query,
          timedelta=td,
          steps=2,
      )
      self.assertNotIn('cbrt', hlo)

    with self.subTest('unroll_observations_eliminates_unused_diagnostic'):
      init_state = inf_model.assimilate(inputs)
      hlo = _lower_text(
          api.unroll_observations,
          inf_model,
          initial_state=init_state,
          queries=state_only_query,
          timedelta=td,
          steps=2,
      )
      self.assertNotIn('cbrt', hlo)

    with self.subTest('forecast_observations_retains_queried_diagnostic'):
      hlo = _lower_text(
          api.forecast_observations,
          inf_model,
          inputs=inputs,
          queries=both_queries,
          timedelta=td,
          steps=2,
      )
      self.assertIn('cbrt', hlo)
      _, expected = api.forecast_steps(
          inf_model,
          inputs=inputs,
          queries=both_queries,
          timedelta=td,
          steps=2,
      )
      actual = api.forecast_observations(
          inf_model,
          inputs=inputs,
          queries=both_queries,
          timedelta=td,
          steps=2,
      )
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('vmap_over_rng'):
      keys = jax.random.split(jax.random.key(0), 2)
      vmap_fn = jax.vmap(
          lambda k: api.forecast_observations(
              self.model,
              inputs=self.inputs,
              queries={'prognostics': {'population': self.x}},
              timedelta=self.model.timestep,
              steps=3,
              dynamic_inputs=self.dynamic_inputs,
              rng=k,
          )
      )
      traj = vmap_fn(keys)
      self.assertEqual(traj['prognostics']['population'].shape, (2, 3, 3))

  def test_unroll_from_advance_with_nested_timedeltas(self):
    """Tests unroll_from_advance with nested timedeltas."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    inner_dt = self.model.timestep
    inner_query = {'prognostics': {'population': self.x}}
    outer_dt = self.model.timestep * 2
    outer_query = {'x_at_0': {'population': cx.Scalar()}}
    timedeltas = (inner_dt, outer_dt)
    queries = (inner_query, outer_query)

    _, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=timedeltas,
        steps=5,
        queries=queries,
        dynamic_inputs=self.dynamic_inputs,
    )
    # Build expected coordinates.
    prog_td = coordinates.TimeDelta(np.arange(1, 11) * inner_dt)
    x_at_0_td = coordinates.TimeDelta(np.arange(1, 6) * outer_dt)
    expected_coords = {
        'prognostics': {'population': cx.coords.compose(prog_td, self.x)},
        'x_at_0': {'population': x_at_0_td},
    }

    actual_coords = map_fields(cx.get_coordinate, trajectory)
    self.assertEqual(actual_coords, expected_coords)

    with self.subTest('raises_on_unsorted_timedeltas'):
      wrong_order_timedeltas = (outer_dt, inner_dt)
      with self.assertRaises(ValueError):
        api.unroll_from_advance(
            self.model,
            initial_state=state,
            timedelta=wrong_order_timedeltas,
            steps=5,
            queries=(outer_query, inner_query),
            dynamic_inputs=self.dynamic_inputs,
        )

  def test_unroll_from_advance_with_field_query(self):
    """Tests unroll_from_advance with queries containing fields."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    inner_dt = self.model.timestep * 2
    outer_dt = self.model.timestep * 4
    inner_query = {'x_at_0': {'population': cx.Scalar()}}
    outer_query = {
        'below_threshold': {
            'population': self.x,
            'thresholds': cx.field(np.ones(self.x.shape) * 0.5, self.x),
        }
    }

    timedeltas = (self.model.timestep, inner_dt, outer_dt)
    queries = ({}, inner_query, outer_query)

    _, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=timedeltas,
        steps=5,
        queries=queries,
        dynamic_inputs=self.dynamic_inputs,
    )

    # Build expected coordinates.
    td1 = coordinates.TimeDelta(np.arange(1, 11) * inner_dt)
    td2 = coordinates.TimeDelta(np.arange(1, 6) * outer_dt)

    expected_coords = {
        'x_at_0': {'population': td1},
        'below_threshold': {
            'population': cx.coords.compose(td2, self.x),
            'thresholds': cx.coords.compose(td2, self.x),
        },
    }

    actual_coords = map_fields(cx.get_coordinate, trajectory)
    self.assertEqual(actual_coords, expected_coords)

  def test_unroll_from_advance_with_time_varying_field_query(self):
    """Tests unroll_from_advance with queries containing time-varying fields."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)

    # Thresholds vary in time.
    td_outer = coordinates.TimeDelta(np.arange(1, 6) * self.model.timestep * 2)
    thresholds = cx.field(
        np.arange(td_outer.shape[0])[:, None] + np.zeros((1,) + self.x.shape),
        *(td_outer, self.x),
    )

    outer_query = {
        'below_threshold': {'population': self.x, 'thresholds': thresholds}
    }

    timedelta = (self.model.timestep, self.model.timestep * 2)
    queries = ({}, outer_query)

    _, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=timedelta,
        steps=5,
        queries=queries,
        dynamic_inputs=self.dynamic_inputs,
    )

    expected_coords = {
        'below_threshold': {
            'population': cx.coords.compose(td_outer, self.x),
            'thresholds': cx.coords.compose(td_outer, self.x),
        },
    }
    actual_coords = map_fields(cx.get_coordinate, trajectory)
    self.assertEqual(actual_coords, expected_coords)

    with self.subTest('auxiliary_time_varying_field_query'):
      aux_outer_query = {
          'below_threshold': {
              'population': self.x,
              'thresholds': typing.Auxiliary(thresholds),
          }
      }
      _, aux_trajectory = api.unroll_from_advance(
          self.model,
          initial_state=state,
          timedelta=timedelta,
          steps=5,
          queries=({}, aux_outer_query),
          dynamic_inputs=self.dynamic_inputs,
      )
      self.assertEqual(
          map_fields(cx.get_coordinate, aux_trajectory),
          {
              'below_threshold': {
                  'population': cx.coords.compose(td_outer, self.x)
              }
          },
      )
      chex.assert_trees_all_close(
          aux_trajectory['below_threshold']['population'],
          trajectory['below_threshold']['population'],
      )

  def test_unroll_from_advance_with_empty_queries(self):
    """Tests unroll_from_advance works successfully when queries is empty."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    final_state, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=self.model.timestep * 2,
        steps=3,
        queries={},
        dynamic_inputs=self.dynamic_inputs,
    )
    self.assertEqual(trajectory, {})
    self.assertIsNot(state, final_state)

  def test_unroll_from_advance_single_step(self):
    """Tests unroll_from_advance with steps=1 simulating 0h and 6h template."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    td = self.model.timestep * 6
    query = {'prognostics': {'population': self.x}}
    _, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=td,
        steps=1,
        queries=query,
        dynamic_inputs=self.dynamic_inputs,
        prepend_init=True,
    )
    self.assertIn('prognostics', trajectory)

  @parameterized.parameters(False, True)
  def test_unroll_from_advance_with_auxiliary_field_at_two_levels(
      self, prepend_init
  ):
    """Tests that nested queries can share a supporting field."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    location = typing.Auxiliary(cx.field(np.ones(self.x.shape), self.x))
    queries = (
        {'prognostics': {'population': self.x, 'location': location}},
        {'prognostics': {'time': cx.Scalar(), 'location': location}},
    )
    _, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=(self.model.timestep, self.model.timestep * 2),
        steps=2,
        queries=queries,
        dynamic_inputs=self.dynamic_inputs,
        prepend_init=prepend_init,
    )
    self.assertEqual(set(trajectory['prognostics']), {'population', 'time'})

  def test_unroll_from_advance_with_only_auxiliary_entries(self):
    """Tests unrolling a dataset key whose entries are all Auxiliary."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    location = typing.Auxiliary(cx.field(np.ones(self.x.shape), self.x))
    _, trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=self.model.timestep,
        steps=2,
        queries={'prognostics': {'location': location}},
        dynamic_inputs=self.dynamic_inputs,
    )
    self.assertEqual(trajectory, {'prognostics': {}})

  def test_unroll_for_template_returns_expected_coordinates(self):
    """Tests unroll_for_template returns expected coordinates."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)
    t2 = coordinates.TimeDelta(np.arange(1, 3) * np.timedelta64(2, 'h'))

    _, predictions = api.unroll_for_template(
        self.model,
        initial_state=state,
        template={'prognostics': {'population': cx.coords.compose(t2, self.x)}},
        dynamic_inputs=self.dynamic_inputs,
    )
    self.assertEqual(
        predictions['prognostics']['population'].coordinate,
        cx.coords.compose(t2, self.x),
    )

  def test_unroll_for_template_with_time_varying_fields(self):
    """Tests unroll_for_template with template containing time-varying fields."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)

    td_outer = coordinates.TimeDelta(np.arange(1, 3) * self.model.timestep * 2)
    thresholds = cx.field(
        np.ones(td_outer.shape + self.x.shape) * 0.5, td_outer, self.x
    )

    template = {
        'below_threshold': {
            'population': cx.coords.compose(td_outer, self.x),
            'thresholds': thresholds,
        }
    }

    _, predictions = api.unroll_for_template(
        self.model,
        initial_state=state,
        template=template,
        dynamic_inputs=self.dynamic_inputs,
    )

    expected_coords = {
        'below_threshold': {
            'population': cx.coords.compose(td_outer, self.x),
            'thresholds': cx.coords.compose(td_outer, self.x),
        },
    }
    actual_coords = map_fields(cx.get_coordinate, predictions)
    self.assertEqual(actual_coords, expected_coords)

    with self.subTest('auxiliary_time_varying_field_in_template'):
      aux_template = {
          'below_threshold': {
              'population': cx.coords.compose(td_outer, self.x),
              'thresholds': typing.Auxiliary(thresholds),
          }
      }
      _, aux_predictions = api.unroll_for_template(
          self.model,
          initial_state=state,
          template=aux_template,
          dynamic_inputs=self.dynamic_inputs,
      )
      self.assertEqual(
          map_fields(cx.get_coordinate, aux_predictions),
          {
              'below_threshold': {
                  'population': cx.coords.compose(td_outer, self.x)
              }
          },
      )
      chex.assert_trees_all_close(
          aux_predictions['below_threshold']['population'],
          predictions['below_threshold']['population'],
      )

  def test_unroll_for_template_with_time_varying_fields_prepend_init(self):
    """Tests unroll_for_template with time-varying fields and prepend_init."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)

    td_outer = coordinates.TimeDelta(np.arange(0, 3) * self.model.timestep * 2)
    thresholds = cx.field(
        np.ones(td_outer.shape + self.x.shape) * 0.5, td_outer, self.x
    )

    template = {
        'below_threshold': {
            'population': cx.coords.compose(td_outer, self.x),
            'thresholds': thresholds,
        }
    }

    _, predictions = api.unroll_for_template(
        self.model,
        initial_state=state,
        template=template,
        dynamic_inputs=self.dynamic_inputs,
    )

    expected_coords = {
        'below_threshold': {
            'population': cx.coords.compose(td_outer, self.x),
            'thresholds': cx.coords.compose(td_outer, self.x),
        },
    }
    actual_coords = map_fields(cx.get_coordinate, predictions)
    self.assertEqual(actual_coords, expected_coords)

    with self.subTest('auxiliary_time_varying_field_in_template'):
      aux_template = {
          'below_threshold': {
              'population': cx.coords.compose(td_outer, self.x),
              'thresholds': typing.Auxiliary(thresholds),
          }
      }
      _, aux_predictions = api.unroll_for_template(
          self.model,
          initial_state=state,
          template=aux_template,
          dynamic_inputs=self.dynamic_inputs,
      )
      self.assertEqual(
          map_fields(cx.get_coordinate, aux_predictions),
          {
              'below_threshold': {
                  'population': cx.coords.compose(td_outer, self.x)
              }
          },
      )
      chex.assert_trees_all_close(
          aux_predictions['below_threshold']['population'],
          predictions['below_threshold']['population'],
      )

  def test_unroll_for_template_reconstruction(self):
    """Tests that unroll_for_template can reconstruct trajectory."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)

    # Generate a trajectory with unroll_from_advance
    _, expected_trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=self.model.timestep,
        steps=5,
        queries={'prognostics': {'population': self.x}},
        dynamic_inputs=self.dynamic_inputs,
    )

    template = map_fields(cx.get_coordinate, expected_trajectory)

    _, predictions = api.unroll_for_template(
        self.model,
        initial_state=state,
        template=template,
        dynamic_inputs=self.dynamic_inputs,
    )

    chex.assert_trees_all_close(predictions, expected_trajectory)

  def test_unroll_for_template_reconstruction_prepend_init(self):
    """Tests that unroll_for_template can reconstruct trajectory with t0."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)

    _, expected_trajectory = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=self.model.timestep,
        steps=5,
        queries={'prognostics': {'population': self.x}},
        dynamic_inputs=self.dynamic_inputs,
        prepend_init=True,
    )

    template = map_fields(cx.get_coordinate, expected_trajectory)

    _, predictions = api.unroll_for_template(
        self.model,
        initial_state=state,
        template=template,
        dynamic_inputs=self.dynamic_inputs,
    )

    chex.assert_trees_all_close(predictions, expected_trajectory)

  def test_unroll_for_template_reconstruction_nested(self):
    """Tests that unroll_for_template can reconstruct nested trajectory."""
    state = self.model.assimilate(self.inputs, self.dynamic_inputs, self.rng)

    inner_dt = self.model.timestep
    outer_dt = self.model.timestep * 2
    queries = (
        {'prognostics': {'population': self.x}},
        {'x_at_0': {'population': cx.Scalar()}},
    )
    timedeltas = (inner_dt, outer_dt)

    _, expected_unroll = api.unroll_from_advance(
        self.model,
        initial_state=state,
        timedelta=timedeltas,
        steps=5,
        queries=queries,
        dynamic_inputs=self.dynamic_inputs,
    )

    template = map_fields(cx.get_coordinate, expected_unroll)
    _, actual_unroll = api.unroll_for_template(
        self.model,
        initial_state=state,
        template=template,
        dynamic_inputs=self.dynamic_inputs,
    )
    chex.assert_trees_all_close(actual_unroll, expected_unroll, atol=1e-5)


@nnx.dataclass
class MinimalStochasticObsModel(api.Model):
  """Minimal model with a tagged core random process and noisy obs processes."""

  x: cx.Coordinate
  core_noise: random_processes.NormalUncorrelated
  obs_noise: dict[str, random_processes.NormalUncorrelated]
  state: typing.Prognostic = nnx.data(init=False)

  def __post_init__(self):
    self.state = typing.Prognostic(cx.field(jnp.zeros(self.x.shape), self.x))

  @module_utils.ensure_unchanged_state_structure
  def assimilate(self, inputs: typing.Observation) -> None:
    self.state.set_value(inputs['state']['x'])

  @module_utils.ensure_unchanged_state_structure
  def advance(self) -> None:
    self.state.set_value(
        self.state.get_value() + self.core_noise.state_values()
    )
    self.core_noise.advance()
    for rp in self.obs_noise.values():
      rp.advance()

  @module_utils.ensure_unchanged_state_structure
  def observe(self, queries: typing.Queries) -> typing.Observation:
    x = self.state.get_value()
    result = {}
    for key in queries:
      if key == 'state':
        result[key] = {'x': x}
      elif key in self.obs_noise:
        result[key] = {'y': x + self.obs_noise[key].state_values()}
      else:
        raise ValueError(f'Unknown query key: {key!r}')
    return result

  @property
  def timestep(self) -> np.timedelta64:
    return np.timedelta64(1, 'h')


class FractionalVectorizationTest(parameterized.TestCase):
  """Tests fractional vectorization and explicit per-method overrides."""

  def setUp(self):
    super().setUp()
    self.x = cx.SizedAxis('x', 4)
    self.core_filter = nnx.All(typing.Randomness, nnx.WithTag('core'))
    self.obs_a_filter = nnx.All(typing.Randomness, nnx.WithTag('obs_a'))
    self.obs_b_filter = nnx.All(typing.Randomness, nnx.WithTag('obs_b'))
    self.init_inputs = {
        'state': {'x': cx.field(jnp.array([0.2, -0.4, 0.6, -0.8]), self.x)}
    }

  def _make_model(self) -> MinimalStochasticObsModel:
    return MinimalStochasticObsModel(
        x=self.x,
        core_noise=random_processes.NormalUncorrelated.construct(
            coord=self.x, rngs=nnx.Rngs(0), tag='core'
        ),
        obs_noise={
            'obs_a': random_processes.NormalUncorrelated.construct(
                coord=self.x, rngs=nnx.Rngs(1), tag='obs_a'
            ),
            'obs_b': random_processes.NormalUncorrelated.construct(
                coord=self.x, rngs=nnx.Rngs(2), tag='obs_b'
            ),
        },
    )

  def test_single_state_with_vectorized_observation_noise(self):
    """Vectorizes one observation noise process while keeping state shared."""
    obs_draws = cx.SizedAxis('obs_draws', 6)
    model = self._make_model()
    vmodel = model.to_vectorized(
        {self.obs_a_filter: obs_draws},
        clone_all=True,
        advance_vec_axes=obs_draws,
        observe_vec_axes={'obs_a': obs_draws, ...: cx.Scalar()},
        init_randomness_vec_axes={
            self.obs_a_filter: obs_draws,
            ...: cx.Scalar(),
        },
    )
    vmodel.assimilate(self.init_inputs)
    vmodel.initialize_random_processes(cx.field(jax.random.key(0)))

    queries = {
        'state': {'x': self.x},
        'obs_a': {'y': self.x},
        'obs_b': {'y': self.x},
    }
    obs0 = vmodel.observe(queries)
    self.assertEqual(obs0['state']['x'].coordinate, self.x)
    self.assertEqual(
        obs0['obs_a']['y'].coordinate, cx.coords.compose(obs_draws, self.x)
    )
    self.assertEqual(obs0['obs_b']['y'].coordinate, self.x)
    self.assertTrue(
        bool(jnp.all(jnp.std(obs0['obs_a']['y'].data, axis=0) > 1e-3))
    )

    vmodel.advance()
    obs1 = vmodel.observe(queries)
    self.assertFalse(
        np.allclose(obs0['obs_a']['y'].data, obs1['obs_a']['y'].data)
    )
    self.assertEqual(obs1['state']['x'].coordinate, self.x)
    self.assertEqual(
        obs1['obs_a']['y'].coordinate, cx.coords.compose(obs_draws, self.x)
    )

  @parameterized.named_parameters(
      dict(testcase_name='single_call', mode='single'),
      dict(testcase_name='uniform_then_fractional', mode='u_to_f'),
      dict(testcase_name='fractional_then_uniform', mode='f_to_u'),
  )
  def test_chained_uniform_and_fractional_vectorization(self, mode: str):
    """Combines an ensemble axis on state with extra draws on one operator."""
    members = cx.SizedAxis('member', 3)
    obs_draws = cx.SizedAxis('obs_draws', 5)
    m_obs = cx.coords.compose(members, obs_draws)
    model = self._make_model()

    if mode == 'single':
      vmodel = model.to_vectorized(
          {
              typing.Prognostic: members,
              self.core_filter: members,
              self.obs_a_filter: m_obs,
              self.obs_b_filter: members,
          },
          advance_vec_axes=m_obs,
          observe_vec_axes={'obs_a': m_obs, ...: members},
          init_randomness_vec_axes={self.obs_a_filter: m_obs, ...: members},
      )
      expected_obs_a_coord = cx.coords.compose(members, obs_draws, self.x)
    elif mode == 'u_to_f':
      vmodel = model.to_vectorized({typing.SimulationVariable: members})
      vmodel = vmodel.to_vectorized(
          {self.obs_a_filter: obs_draws},
          advance_vec_axes=obs_draws,
          observe_vec_axes={'obs_a': obs_draws, ...: cx.Scalar()},
          init_randomness_vec_axes={
              self.obs_a_filter: obs_draws,
              ...: cx.Scalar(),
          },
      )
      expected_obs_a_coord = cx.coords.compose(obs_draws, members, self.x)
    else:
      v1 = model.to_vectorized(
          {self.obs_a_filter: obs_draws},
          advance_vec_axes=obs_draws,
          observe_vec_axes={'obs_a': obs_draws, ...: cx.Scalar()},
          init_randomness_vec_axes={
              self.obs_a_filter: obs_draws,
              ...: cx.Scalar(),
          },
      )
      vmodel = v1.to_vectorized(
          {typing.SimulationVariable: members},
          advance_vec_axes=members,
          observe_vec_axes=members,
          init_randomness_vec_axes=members,
      )
      expected_obs_a_coord = cx.coords.compose(members, obs_draws, self.x)

    member_inputs = {
        'state': {
            'x': self.init_inputs['state']['x'].broadcast_like(
                cx.coords.compose(members, self.x)
            )
        }
    }
    member_rng = cx.field(
        jax.random.split(jax.random.key(1), members.size), members
    )
    vmodel.assimilate(member_inputs)
    vmodel.initialize_random_processes(member_rng)
    vmodel.advance()

    obs = vmodel.observe({'state': {'x': self.x}, 'obs_a': {'y': self.x}})
    self.assertEqual(
        obs['state']['x'].coordinate, cx.coords.compose(members, self.x)
    )
    self.assertEqual(obs['obs_a']['y'].coordinate, expected_obs_a_coord)
    obs_axis = obs['obs_a']['y'].dims.index('obs_draws')
    self.assertGreater(
        float(jnp.std(obs['obs_a']['y'].data, axis=obs_axis).mean()), 1e-3
    )

  def test_multiple_operators_and_inference_unroll(self):
    """Chains two fractional operators on top of an ensemble and unrolls."""
    members = cx.SizedAxis('member', 2)
    draws_a = cx.SizedAxis('draws_a', 3)
    draws_b = cx.SizedAxis('draws_b', 4)

    vmodel = (
        self._make_model()
        .to_vectorized({typing.SimulationVariable: members})
        .to_vectorized(
            {self.obs_a_filter: draws_a},
            advance_vec_axes=draws_a,
            observe_vec_axes={'obs_a': draws_a, ...: cx.Scalar()},
            init_randomness_vec_axes={
                self.obs_a_filter: draws_a,
                ...: cx.Scalar(),
            },
        )
        .to_vectorized(
            {self.obs_b_filter: draws_b},
            advance_vec_axes=draws_b,
            observe_vec_axes={'obs_b': draws_b, ...: cx.Scalar()},
            init_randomness_vec_axes={
                self.obs_b_filter: draws_b,
                ...: cx.Scalar(),
            },
        )
    )

    inf_model = api.InferenceModel.from_model_api(vmodel)
    member_inputs = {
        'state': {
            'x': self.init_inputs['state']['x'].broadcast_like(
                cx.coords.compose(members, self.x)
            )
        }
    }
    init_state = inf_model.assimilate(member_inputs, rng=jax.random.key(19))
    queries = {
        'state': {'x': self.x},
        'obs_a': {'y': self.x},
        'obs_b': {'y': self.x},
    }
    _, traj = api.unroll_from_advance(
        inf_model,
        initial_state=init_state,
        queries=queries,
        timedelta=vmodel.timestep,
        steps=3,
        prepend_init=True,
    )
    self.assertEqual(traj['state']['x'].dims, ('timedelta', 'member', 'x'))
    self.assertEqual(
        traj['obs_a']['y'].dims, ('timedelta', 'draws_a', 'member', 'x')
    )
    self.assertEqual(
        traj['obs_b']['y'].dims, ('timedelta', 'draws_b', 'member', 'x')
    )

  def test_guardrails_and_validation(self):
    """Tests common fractional-vectorization misspecification errors."""
    obs_draws = cx.SizedAxis('obs_draws', 4)
    members = cx.SizedAxis('member', 3)

    with self.subTest('overlapping_filters_in_single_spec'):
      with self.assertRaisesRegex(ValueError, 'matches multiple filters'):
        self._make_model().to_vectorized({
            typing.Randomness: members,
            self.obs_a_filter: obs_draws,
        })

    with self.subTest('missing_explicit_overrides_on_fractional_model'):
      vmodel = self._make_model().to_vectorized({self.obs_a_filter: obs_draws})
      with self.assertRaisesRegex(ValueError, 'advance_vec_axes'):
        vmodel.advance()
      with self.assertRaisesRegex(ValueError, 'observe_vec_axes'):
        vmodel.observe({'obs_a': {'y': self.x}})
      with self.assertRaisesRegex(ValueError, 'partially overlaps'):
        vmodel.initialize_random_processes(cx.field(jax.random.key(0)))

    with self.subTest('omitting_existing_override_on_chained_to_vectorized'):
      v1 = self._make_model().to_vectorized(
          {self.obs_a_filter: obs_draws},
          advance_vec_axes=obs_draws,
          observe_vec_axes={'obs_a': obs_draws, ...: cx.Scalar()},
          init_randomness_vec_axes={
              self.obs_a_filter: obs_draws,
              ...: cx.Scalar(),
          },
      )
      with self.assertRaisesRegex(ValueError, 'advance_vec_axes'):
        v1.to_vectorized({typing.SimulationVariable: members})

    with self.subTest('stray_vectorization_dims_in_args_or_rng'):
      vmodel = self._make_model().to_vectorized(
          {self.obs_a_filter: obs_draws},
          advance_vec_axes=obs_draws,
          observe_vec_axes={'obs_a': obs_draws, ...: cx.Scalar()},
          init_randomness_vec_axes={
              self.obs_a_filter: obs_draws,
              ...: cx.Scalar(),
          },
      )
      bad_inputs = {
          'state': {
              'x': self.init_inputs['state']['x'].broadcast_like(
                  cx.coords.compose(obs_draws, self.x)
              )
          }
      }
      with self.assertRaisesRegex(ValueError, 'stray vectorization dims'):
        vmodel.assimilate(bad_inputs)
      bad_rng = cx.field(
          jax.random.split(jax.random.key(0), obs_draws.size), obs_draws
      )
      with self.assertRaisesRegex(ValueError, 'axes not in'):
        vmodel.initialize_random_processes(bad_rng)

    with self.subTest('uncovered_query_key_and_unknown_override_axis'):
      v1 = self._make_model().to_vectorized(
          {self.obs_a_filter: obs_draws},
          observe_vec_axes={'obs_a': obs_draws},
      )
      with self.assertRaisesRegex(ValueError, 'not covered'):
        v1.observe({'state': {'x': self.x}})
      with self.assertRaisesRegex(ValueError, 'unknown axis'):
        self._make_model().to_vectorized(
            {self.obs_a_filter: obs_draws},
            advance_vec_axes=members,
        )

    with self.subTest('intrinsic_dim_collision_and_conflicting_chained_axis'):
      with self.assertRaisesRegex(ValueError, 'collides with intrinsic'):
        self._make_model().to_vectorized(
            {self.obs_a_filter: cx.SizedAxis('x', 2)}
        )
      v1 = self._make_model().to_vectorized({self.obs_a_filter: obs_draws})
      with self.assertRaisesRegex(ValueError, 'Conflicting vectorization axis'):
        v1.to_vectorized({typing.Prognostic: cx.SizedAxis('obs_draws', 9)})

    with self.subTest('path_callable_and_true_filter_keys_are_rejected'):
      path_filter = nnx.All(typing.Randomness, nnx.PathContains('obs_a'))
      for bad_filter in [
          nnx.PathContains('obs_a'),
          path_filter,
          lambda path, x: 'obs_a' in path,
      ]:
        with self.assertRaisesRegex(ValueError, '`vectorization_specs` keys'):
          self._make_model().to_vectorized({bad_filter: obs_draws})
      with self.assertRaisesRegex(
          ValueError, '`init_randomness_vec_axes` keys'
      ):
        self._make_model().to_vectorized(
            {self.obs_a_filter: obs_draws},
            init_randomness_vec_axes={path_filter: obs_draws, ...: cx.Scalar()},
        )
      with self.assertRaisesRegex(ValueError, 'instead of `True`'):
        self._make_model().to_vectorized({True: obs_draws})

    with self.subTest('validate_filter_matches_opt_in'):
      typo = nnx.All(typing.Randomness, nnx.WithTag('obs_typo'))
      # Default does not raise on unmatched filters.
      self._make_model().to_vectorized({typo: obs_draws})
      with self.assertRaisesRegex(ValueError, 'matched no variables'):
        self._make_model().to_vectorized(
            {typo: obs_draws}, validate_filter_matches=True
        )
      with self.assertRaisesRegex(ValueError, 'matched no `Randomness`'):
        self._make_model().to_vectorized(
            {self.obs_a_filter: obs_draws},
            init_randomness_vec_axes={typo: obs_draws, ...: cx.Scalar()},
            validate_filter_matches=True,
        )

  def test_jit_and_scan(self):
    """Runs a fractional vectorized model inside `nnx.jit` and `nnx.scan`."""
    obs_draws = cx.SizedAxis('obs_draws', 4)
    vmodel = self._make_model().to_vectorized(
        {self.obs_a_filter: obs_draws},
        advance_vec_axes=obs_draws,
        observe_vec_axes={'obs_a': obs_draws, ...: cx.Scalar()},
        init_randomness_vec_axes={
            self.obs_a_filter: obs_draws,
            ...: cx.Scalar(),
        },
    )
    vmodel.assimilate(self.init_inputs)
    vmodel.initialize_random_processes(cx.field(jax.random.key(31)))

    @nnx.jit
    def rollout_scan(m: api.VectorizedModel):
      def body(m_inner):
        m_inner.advance()
        obs = m_inner.observe({'state': {'x': self.x}, 'obs_a': {'y': self.x}})
        return obs['state']['x'], obs['obs_a']['y']

      scan_axes = nnx.StateAxes(
          {typing.SimulationVariable: nnx.Carry, ...: None}
      )
      return nnx.scan(body, in_axes=(scan_axes,), out_axes=0, length=3)(m)

    xs, ys = rollout_scan(vmodel)
    self.assertEqual(xs.shape, (3, 4))
    self.assertEqual(ys.shape, (3, 4, 4))


if __name__ == '__main__':
  jax.config.update('jax_traceback_filtering', 'off')
  absltest.main()
