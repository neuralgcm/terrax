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
from terrax.core import random_processes
from terrax.core import typing as core_typing
from terrax.data_assimilation import controls
from terrax.toy_model_examples import lorenz96


K = cx.LabeledAxis('k', np.arange(4))


def _make_model(k=K):
  random_proc = random_processes.NormalUncorrelated.construct(
      mean=0.0, std=1.0, coord=k, rngs=nnx.Rngs(0)
  )
  param = lorenz96.StochasticLinearParameterization(random_process=random_proc)
  model = lorenz96.Lorenz96(
      k_axis=k, parameterizations=(param,), forcing=8.0, dt=0.05
  )
  model.x.set_value(cx.field(jnp.linspace(-1.0, 1.0, k.shape[0]), k))
  return model


class StateValuesTest(absltest.TestCase):

  def test_names_leaves_by_last_path_component(self):
    model = _make_model()
    values = controls.state_values(model, core_typing.Prognostic)
    self.assertCountEqual(values, ['x', 'time'])
    self.assertEqual(values['x'].dims, ('k',))

  def test_vectorized_model_keeps_leaf_names(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    values = controls.state_values(model, core_typing.Prognostic)
    self.assertCountEqual(values, ['x', 'time'])
    self.assertEqual(values['x'].dims, ('ensemble', 'k'))

  def test_update_round_trips(self):
    model = _make_model()
    values = controls.state_values(model, core_typing.Prognostic)
    values['x'] = values['x'] + 1.0
    controls.update_state_values(model, core_typing.Prognostic, values)
    np.testing.assert_allclose(
        model.x.get_value().data, np.linspace(-1.0, 1.0, 4) + 1.0, rtol=1e-6
    )

  def test_raises_on_empty_selection(self):
    model = _make_model()
    with self.assertRaisesRegex(ValueError, 'does not select'):
      controls.state_values(model, nnx.Nothing)

  def test_disambiguates_repeated_names_by_path_suffix(self):
    tree = {
        'a': {'x': cx.field(1.0), 'y': cx.field(0.0)},
        'b': {'x': cx.field(2.0)},
    }
    values = controls.named_leaves(tree)
    self.assertCountEqual(values, ['a.x', 'y', 'b.x'])
    self.assertEqual(float(values['b.x'].data), 2.0)
    values['b.x'] = cx.field(5.0)
    replaced = controls.replace_named_leaves(tree, values)
    self.assertEqual(float(replaced['b']['x'].data), 5.0)
    self.assertEqual(float(replaced['a']['x'].data), 1.0)

  def test_rejects_non_field_leaves(self):
    with self.assertRaisesRegex(TypeError, 'cx.Field'):
      controls.named_leaves({'x': jnp.ones(2)})


class IdentityTest(absltest.TestCase):

  def test_controls_only_floating_leaves(self):
    model = _make_model()
    transform = controls.Identity(target=core_typing.Prognostic)
    state = controls.state_values(model, core_typing.Prognostic)
    init = transform.init_controls(state)
    self.assertEqual(list(init), ['x'])  # `time` is a datetime: frozen.

  def test_to_state_passes_frozen_leaves_through(self):
    model = _make_model()
    transform = controls.Identity(target=core_typing.Prognostic)
    template = controls.state_values(model, core_typing.Prognostic)
    new_x = cx.field(jnp.ones(4), K)
    state = transform.to_state({'x': new_x}, template)
    self.assertCountEqual(state, ['x', 'time'])
    np.testing.assert_array_equal(state['x'].data, 1.0)
    self.assertIs(state['time'], template['time'])

  def test_to_state_broadcasts_shared_controls_over_ensemble(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    transform = controls.Identity(target=core_typing.Prognostic)
    template = controls.state_values(model, core_typing.Prognostic)
    state = transform.to_state({'x': cx.field(jnp.arange(4.0), K)}, template)
    self.assertEqual(state['x'].dims, ('ensemble', 'k'))
    expected = np.tile(np.arange(4.0), (3, 1))
    np.testing.assert_array_equal(state['x'].data, expected)

  def test_shared_dims_average_the_state_and_broadcast_back(self):
    ensemble = cx.SizedAxis('ensemble', 2)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    model.vectorized_model.x.set_value(
        cx.field(
            jnp.array([[0.0, 2.0, 4.0, 6.0], [2.0, 4.0, 6.0, 8.0]]), ensemble, K
        )
    )
    transform = controls.Identity(
        target=core_typing.Prognostic, shared_dims=('ensemble',)
    )
    state = controls.state_values(model, core_typing.Prognostic)
    init = transform.init_controls(state)
    self.assertEqual(init['x'].dims, ('k',))
    np.testing.assert_allclose(init['x'].data, [1.0, 3.0, 5.0, 7.0])
    back = transform.to_state(init, state)
    self.assertEqual(back['x'].dims, ('ensemble', 'k'))
    np.testing.assert_allclose(back['x'].data[0], back['x'].data[1])

  def test_names_restricts_controlled_leaves(self):
    values = {'a': cx.field(jnp.ones(2), 'i'), 'b': cx.field(jnp.ones(2), 'i')}
    transform = controls.Identity(target=nnx.Everything, names=['b'])
    self.assertEqual(list(transform.init_controls(values)), ['b'])
    with self.assertRaisesRegex(KeyError, 'not in the target state'):
      controls.Identity(target=nnx.Everything, names=['c']).init_controls(
          values
      )

  def test_to_state_rejects_unknown_values(self):
    transform = controls.Identity(target=nnx.Everything)
    with self.assertRaisesRegex(ValueError, 'not in the target state'):
      transform.to_state({'y': cx.field(1.0)}, {'x': cx.field(0.0)})


class ScaledIncrementTest(absltest.TestCase):

  def _transform(self):
    background = {'x': cx.field(jnp.array([1.0, 2.0, 3.0, 4.0]), K)}
    scale = {'x': cx.field(jnp.array([1.0, 2.0, 0.5, 0.0]), K)}
    return controls.ScaledIncrement(
        background, scale, target=core_typing.Prognostic
    )

  def test_zero_controls_reproduce_background(self):
    transform = self._transform()
    values = transform.to_values({'x': cx.field(jnp.zeros(4), K)})
    np.testing.assert_allclose(values['x'].data, [1.0, 2.0, 3.0, 4.0])

  def test_round_trip_except_pinned_entries(self):
    transform = self._transform()
    x = {'x': cx.field(jnp.array([2.0, 0.0, 4.0, 9.0]), K)}
    v = transform.to_controls(x)
    np.testing.assert_allclose(v['x'].data, [1.0, -1.0, 2.0, 0.0])
    back = transform.to_values(v)
    # The last entry has zero scale and is pinned to the background.
    np.testing.assert_allclose(back['x'].data, [2.0, 0.0, 4.0, 4.0])

  def test_controls_background_keys_only(self):
    model = _make_model()
    transform = self._transform()
    state = controls.state_values(model, core_typing.Prognostic)
    self.assertEqual(list(transform.init_controls(state)), ['x'])

  def test_controls_live_on_the_background_coordinates(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    transform = self._transform()
    state = controls.state_values(model, core_typing.Prognostic)
    init = transform.init_controls(state)
    self.assertEqual(init['x'].dims, ('k',))  # Shared across the ensemble.
    expected = (np.linspace(-1.0, 1.0, 4) - np.array([1.0, 2.0, 3.0, 4.0]))
    expected = expected / np.array([1.0, 2.0, 0.5, 1.0]) * [1.0, 1.0, 1.0, 0.0]
    np.testing.assert_allclose(init['x'].data, expected, rtol=1e-6)
    back = transform.to_state(init, state)
    self.assertEqual(back['x'].dims, ('ensemble', 'k'))

  def test_gradient_is_finite_at_pinned_entries(self):
    transform = self._transform()
    f = lambda x: jnp.sum(transform.to_controls({'x': x})['x'].data)
    grad = jax.grad(f)(cx.field(jnp.array([2.0, 0.0, 4.0, 9.0]), K))
    self.assertTrue(np.all(np.isfinite(grad.data)))

  def test_rejects_mismatched_keys(self):
    with self.assertRaisesRegex(ValueError, 'do not match'):
      controls.ScaledIncrement(
          {'x': cx.field(0.0)}, {'y': cx.field(1.0)}, target=nnx.Everything
      )

  def test_from_background_ensemble(self):
    bg_ens = cx.SizedAxis('bg_ens', 5)
    ensemble = {
        'x': cx.field(
            jax.random.normal(jax.random.key(0), (5, 4)) * 2.0 + 1.0, bg_ens, K
        )
    }
    transform = controls.ScaledIncrement.from_background_ensemble(
        ensemble, dim='bg_ens', target=core_typing.Prognostic
    )
    background = transform.background_values()['x']
    self.assertEqual(background.dims, ('k',))
    np.testing.assert_allclose(
        background.data, np.mean(ensemble['x'].data, axis=0), rtol=1e-6
    )
    np.testing.assert_allclose(
        transform.scale.get_value()['x'].data,
        np.std(ensemble['x'].data, axis=0, ddof=1),
        rtol=1e-6,
    )

  def test_from_background_ensemble_floors_scale(self):
    bg_ens = cx.SizedAxis('bg_ens', 3)
    data = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
    ensemble = {'x': cx.field(data, bg_ens, cx.LabeledAxis('k', [0, 1]))}
    transform = controls.ScaledIncrement.from_background_ensemble(
        ensemble, dim='bg_ens', target=nnx.Everything, min_relative_scale=0.1
    )
    scale = transform.scale.get_value()['x'].data
    np.testing.assert_allclose(scale, [0.1, 1.0])

  def test_from_background_ensemble_pools_the_variance(self):
    bg_ens = cx.SizedAxis('bg_ens', 4)
    level = cx.LabeledAxis('level', [0, 1])
    data = jax.random.normal(jax.random.key(0), (4, 2, 4)) * 3.0
    ensemble = {'x': cx.field(data, bg_ens, level, K)}
    transform = controls.ScaledIncrement.from_background_ensemble(
        ensemble,
        dim='bg_ens',
        target=nnx.Everything,
        min_relative_scale=0.0,
        pool_over=('k',),
    )
    scale = transform.scale.get_value()['x']
    self.assertEqual(scale.dims, ('level', 'k'))
    variance = np.var(np.asarray(data), axis=0, ddof=1)
    expected = np.sqrt(variance.mean(axis=-1, keepdims=True))
    np.testing.assert_allclose(
        scale.data, np.broadcast_to(expected, (2, 4)), rtol=1e-5
    )

  def test_from_background_ensemble_needs_two_members(self):
    bg_ens = cx.SizedAxis('bg_ens', 1)
    ensemble = {'x': cx.field(jnp.zeros((1, 4)), bg_ens, K)}
    with self.assertRaisesRegex(ValueError, 'at least 2 members'):
      controls.ScaledIncrement.from_background_ensemble(
          ensemble, dim='bg_ens', target=nnx.Everything
      )

  def test_shared_increment_on_a_background_ensemble(self):
    """One control moves every member of a per-member background."""
    ensemble = cx.SizedAxis('ensemble', 3)
    model = _make_model().to_vectorized(
        {core_typing.SimulationVariable: ensemble}
    )
    members = jnp.arange(12.0).reshape(3, 4)
    model.vectorized_model.x.set_value(cx.field(members, ensemble, K))
    state = controls.state_values(model, core_typing.Prognostic)
    transform = controls.ScaledIncrement(
        background={'x': cx.field(members, ensemble, K)},
        scale={'x': cx.field(2.0)},
        target=core_typing.Prognostic,
        shared_dims=('ensemble',),
    )
    init = transform.init_controls(state)
    self.assertEqual(init['x'].dims, ('k',))
    np.testing.assert_allclose(init['x'].data, 0.0, atol=1e-6)
    v = {'x': cx.field(jnp.array([1.0, 0.0, -1.0, 0.5]), K)}
    moved = transform.to_state(v, state)['x']
    self.assertEqual(moved.dims, ('ensemble', 'k'))
    np.testing.assert_allclose(
        moved.data, members + 2.0 * np.array([1.0, 0.0, -1.0, 0.5])
    )
    # The inverse averages the per-member increments.
    back = transform.to_controls({'x': moved})
    np.testing.assert_allclose(back['x'].data, v['x'].data, atol=1e-6)


class ControlGroupTest(absltest.TestCase):

  def test_apply_writes_controls_onto_the_model(self):
    model = _make_model()
    transform = controls.Identity(target=core_typing.Prognostic)
    group = controls.ControlGroup(
        transform, controls.state_values(model, core_typing.Prognostic)
    )
    self.assertIsInstance(group.control, core_typing.Control)
    group.control.set_value({'x': cx.field(jnp.full(4, 7.0), K)})
    state = group.apply(model)
    np.testing.assert_array_equal(model.x.get_value().data, 7.0)
    self.assertCountEqual(state, ['x', 'time'])

  def test_raises_on_unknown_shared_dims(self):
    model = _make_model()
    transform = controls.Identity(
        target=core_typing.Prognostic, shared_dims=('ensemble',)
    )
    with self.assertRaisesRegex(ValueError, 'shared dimensions'):
      controls.ControlGroup(
          transform, controls.state_values(model, core_typing.Prognostic)
      )

  def test_controls_are_found_by_filter(self):
    model = _make_model()
    transform = controls.Identity(target=core_typing.Prognostic)
    group = controls.ControlGroup(
        transform, controls.state_values(model, core_typing.Prognostic)
    )
    state = nnx.to_pure_dict(nnx.state(group, core_typing.Control))
    self.assertEqual(list(state), ['control'])
    self.assertEqual(list(state['control']), ['x'])


class EnsembleSpreadTest(absltest.TestCase):

  def test_is_the_unbiased_standard_deviation(self):
    bg_ens = cx.SizedAxis('bg_ens', 5)
    data = jax.random.normal(jax.random.key(0), (5, 4)) * 2.0 + 1.0
    ensemble = {'x': cx.field(data, bg_ens, K)}
    spread = controls.ensemble_spread(ensemble, 'bg_ens')
    self.assertEqual(spread['x'].dims, ('k',))
    np.testing.assert_allclose(
        spread['x'].data, np.std(np.asarray(data), axis=0, ddof=1), rtol=1e-6
    )

  def test_pooling_keeps_the_layout_and_the_coordinates(self):
    bg_ens = cx.SizedAxis('bg_ens', 3)
    level = cx.LabeledAxis('level', [10, 20])
    data = jax.random.normal(jax.random.key(1), (3, 4, 2))
    ensemble = {
        'x': cx.field(data, bg_ens, K, level),
        'y': cx.field(data[:, 0], bg_ens, level),  # Not pooled: has no `k`.
    }
    spreads = controls.ensemble_spread(ensemble, 'bg_ens', pool_over=('k',))
    np.testing.assert_allclose(
        spreads['y'].data, np.std(np.asarray(data[:, 0]), axis=0, ddof=1)
    )
    spread = spreads['x']
    self.assertEqual(spread.dims, ('k', 'level'))
    self.assertEqual(spread.axes['k'], K)
    self.assertEqual(spread.axes['level'], level)
    variance = np.var(np.asarray(data), axis=0, ddof=1)
    expected = np.sqrt(variance.mean(axis=0, keepdims=True))
    np.testing.assert_allclose(
        spread.data, np.broadcast_to(expected, (4, 2)), rtol=1e-5
    )

  def test_raises_on_pooling_over_unknown_dims(self):
    bg_ens = cx.SizedAxis('bg_ens', 3)
    ensemble = {'x': cx.field(jnp.ones((3, 4)), bg_ens, K)}
    with self.assertRaisesRegex(ValueError, 'not_a_dim'):
      controls.ensemble_spread(ensemble, 'bg_ens', pool_over=('not_a_dim',))

  def test_pooling_leaves_out_entries_without_spread(self):
    bg_ens = cx.SizedAxis('bg_ens', 3)
    k = cx.LabeledAxis('k', [0, 1, 2])
    # Entry 0 is identical in all members; entries 1 and 2 have standard
    # deviations 1 and 3.
    data = np.array([[5.0, 0.0, 0.0], [5.0, 1.0, 3.0], [5.0, 2.0, 6.0]])
    ensemble = {'x': cx.field(data, bg_ens, k)}
    pooled = controls.ensemble_spread(ensemble, 'bg_ens', pool_over=('k',))
    np.testing.assert_allclose(
        pooled['x'].data, [0.0, np.sqrt(5.0), np.sqrt(5.0)], rtol=1e-6
    )
    # A positive floor un-pins the entry without spread.
    floored = controls.ensemble_spread(
        ensemble, 'bg_ens', pool_over=('k',), min_relative_scale=0.1
    )
    np.testing.assert_allclose(
        floored['x'].data,
        [0.1 * np.sqrt(5.0), np.sqrt(5.0), np.sqrt(5.0)],
        rtol=1e-6,
    )

  def test_raises_without_fields_or_with_one_member(self):
    with self.assertRaisesRegex(ValueError, 'no fields'):
      controls.ensemble_spread({}, 'bg_ens')
    bg_ens = cx.SizedAxis('bg_ens', 1)
    with self.assertRaisesRegex(ValueError, 'at least 2 members'):
      controls.ensemble_spread(
          {'x': cx.field(jnp.zeros((1, 4)), bg_ens, K)}, 'bg_ens'
      )


if __name__ == '__main__':
  absltest.main()
