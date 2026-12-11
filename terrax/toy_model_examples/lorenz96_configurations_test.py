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

import os

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from fiddle.experimental import serialization
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import api
from terrax.core import checkpointing
from terrax.core import coordinates
from terrax.core import module_utils
from terrax.core import random_processes
from terrax.core import testing
from terrax.core import typing
from terrax.toy_model_examples import lorenz96
from terrax.toy_model_examples import lorenz96_configurations as configs


def _slow_inputs(k: cx.Coordinate) -> dict[str, dict[str, cx.Field]]:
  """Returns initial `slow` inputs with a dummy timedelta axis."""
  timedelta = coordinates.TimeDelta(np.zeros(1) * np.timedelta64(1, 'h'))
  x = np.sin(np.linspace(0, 4 * np.pi, k.shape[0]))
  return {
      'slow': {
          'x': cx.field(x[None, :], timedelta, k),
          'time': cx.field(jdt.to_datetime('2000-01-01')[None], timedelta),
      }
  }


class Lorenz96ConfigurationsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='truth', builder=configs.two_scale_truth, kwargs={}),
      dict(
          testcase_name='one_level', builder=configs.one_level_model, kwargs={}
      ),
      dict(
          testcase_name='parameterized',
          builder=configs.parameterized_model,
          kwargs=dict(noise='temporal'),
      ),
      dict(
          testcase_name='parameterized_deterministic_with_y',
          builder=configs.parameterized_model,
          kwargs=dict(noise=None, y_operator=True, y_noise='spatiotemporal'),
      ),
      dict(
          testcase_name='learned',
          builder=configs.learned_model,
          kwargs=dict(k_size=12, hidden_size=8, y_operator=True),
      ),
  )
  def test_builders_match_configs_and_serialize(self, builder, kwargs):
    direct = builder(**kwargs)
    config = builder.as_buildable(**kwargs)
    json_str = serialization.dump_json(config)
    model = api.Model.from_fiddle_config(serialization.load_json(json_str))
    self.assertIsInstance(model, type(direct))
    direct_params = nnx.to_pure_dict(nnx.state(direct, nnx.Param))
    model_params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    self.assertEqual(
        jax.tree.structure(direct_params), jax.tree.structure(model_params)
    )
    self.assertIsNotNone(model.fiddle_config)

  @parameterized.named_parameters(
      dict(testcase_name='parameterized', builder=configs.parameterized_model),
      dict(testcase_name='learned', builder=configs.learned_model),
  )
  def test_models_run_and_observe_y(self, builder):
    model = builder(k_size=12, y_operator=True)
    k = model.k_axis
    model.initialize_random_processes(cx.field(jax.random.key(0)))
    model.assimilate(_slow_inputs(k))
    x0 = model.x.get_value().data
    model.advance()
    self.assertFalse(np.allclose(model.x.get_value().data, x0))
    j = lorenz96.ring_axis(configs.J_SIZE, 'j')
    observed = model.observe({'fast': {'y': cx.coords.compose(k, j)}})
    y = observed['fast']['y']
    self.assertEqual(y.coordinate, cx.coords.compose(k, j))
    self.assertTrue(np.all(np.isfinite(y.data)))
    # Noise inputs are advanced with the model, so repeated observations differ.
    model.advance()
    y_next = model.observe({'fast': {'y': cx.coords.compose(k, j)}})
    self.assertFalse(np.allclose(y.data, y_next['fast']['y'].data))

  @parameterized.named_parameters(
      dict(
          testcase_name='one_level', builder=configs.one_level_model, kwargs={}
      ),
      dict(
          testcase_name='parameterized_temporal_noise',
          builder=configs.parameterized_model,
          kwargs=dict(noise='temporal'),
      ),
      dict(
          testcase_name='parameterized_with_y',
          builder=configs.parameterized_model,
          kwargs=dict(y_operator=True, y_noise='spatiotemporal'),
      ),
      dict(
          testcase_name='learned_with_y',
          builder=configs.learned_model,
          kwargs=dict(hidden_size=8, y_operator=True),
      ),
  )
  def test_running_model_changes_only_simulation_state(self, builder, kwargs):
    """Tests that parameters are unchanged by eager and compiled model runs."""
    model = builder(k_size=12, **kwargs)
    k = model.k_axis
    queries = {'slow': {'x': k}}
    if 'fast' in model.operators:
      j = lorenz96.ring_axis(configs.J_SIZE, 'j')
      queries['fast'] = {'y': cx.coords.compose(k, j)}
    inputs = _slow_inputs(k)

    def run(model):
      model.reset_diagnostic_state()
      model.initialize_random_processes(cx.field(jax.random.key(0)))
      model.assimilate(inputs)
      for _ in range(2):
        model.advance()
      return model.observe(queries)

    for run_fn in [run, nnx.jit(run)]:
      observed = testing.assert_only_simulation_state_changes(
          model, lambda fn=run_fn: fn(model)
      )
      # The run did change the simulation state.
      self.assertFalse(
          np.array_equal(
              observed['slow']['x'].data, inputs['slow']['x'].data[0]
          )
      )

  def test_with_y_operator_keeps_core_model(self):
    config = configs.parameterized_model.as_buildable(k_size=12)
    extended = configs.with_y_operator(config, j_size=5, noise='temporal')
    self.assertNotIn('fast', config.operators)
    self.assertIn('fast', extended.operators)
    core = api.Model.from_fiddle_config(config)
    model = api.Model.from_fiddle_config(extended)
    core_params = nnx.to_pure_dict(nnx.state(core.parameterizations, nnx.Param))
    params = nnx.to_pure_dict(nnx.state(model.parameterizations, nnx.Param))
    jax.tree.map(np.testing.assert_array_equal, core_params, params)
    k, j = model.k_axis, lorenz96.ring_axis(5, 'j')
    model.initialize_random_processes(cx.field(jax.random.key(0)))
    model.assimilate(_slow_inputs(k))
    observed = model.observe({'fast': {'y': cx.coords.compose(k, j)}})
    self.assertEqual(observed['fast']['y'].coordinate, cx.coords.compose(k, j))
    # Round trip through JSON works for the extended config.
    serialization.load_json(serialization.dump_json(extended))

  def test_with_y_operator_on_config_without_operators(self):
    config = configs.one_level_model.as_buildable(k_size=12)
    self.assertNotIn('operators', config.__arguments__)
    model = api.Model.from_fiddle_config(
        configs.with_y_operator(config, j_size=3, hidden_size=4)
    )
    self.assertEqual(set(model.operators), {'slow', 'fast'})

  def test_pointwise_y_operator(self):
    """Tests the `y` operator with noise fields that are correlated along j."""
    core_config = configs.parameterized_model.as_buildable(k_size=12)
    make_config = lambda **kwargs: configs.with_y_operator(
        core_config,
        operator_fn=configs.pointwise_y_observation_operator,
        j_size=5,
        hidden_size=8,
        noise_fields=('smooth', 'long_waves'),
        **kwargs,
    )
    config = make_config()
    json_str = serialization.dump_json(config)
    model = api.Model.from_fiddle_config(serialization.load_json(json_str))
    k, j = model.k_axis, lorenz96.ring_axis(5, 'j')
    kj = cx.coords.compose(k, j)

    with self.subTest('observes_y'):
      model.initialize_random_processes(cx.field(jax.random.key(0)))
      model.assimilate(_slow_inputs(k))
      y = model.observe({'fast': {'y': kj}})['fast']['y']
      self.assertEqual(y.coordinate, kj)
      self.assertTrue(np.all(np.isfinite(y.data)))
      model.advance()
      y_next = model.observe({'fast': {'y': kj}})['fast']['y']
      self.assertFalse(np.allclose(y.data, y_next.data))

    def count_params(model):
      params = nnx.state(model.operators['fast'], nnx.Param)
      return len(jax.tree.leaves(nnx.to_pure_dict(params)))

    with self.subTest('learnable_noise'):
      # One correlation length per noise field and a wavelength of `long_waves`.
      frozen = api.Model.from_fiddle_config(make_config(learnable_noise=False))
      self.assertEqual(count_params(model), count_params(frozen) + 3)

    with self.subTest('gradients_reach_noise_parameters'):
      operator = model.operators['fast']
      prognostics = model.prognostics

      def neighbor_product(operator):
        y = operator.observe(prognostics, {'y': kj})['y']
        return (y.data * jnp.roll(y.data, 1, axis=-1)).mean()

      grads = nnx.grad(neighbor_product, argnums=nnx.DiffState(0, nnx.Param))(
          operator
      )
      raw_grads = [
          float(grad)
          for path, grad in nnx.to_flat_state(grads)
          if 'raw_parameters' in path
      ]
      self.assertLen(raw_grads, 3)
      self.assertTrue(all(g != 0.0 and np.isfinite(g) for g in raw_grads))

  def test_pointwise_y_operator_defaults(self):
    """Tests the operator with all default noise fields on the default ring."""
    config = configs.with_y_operator(
        configs.parameterized_model.as_buildable(k_size=6, hidden_size=8),
        operator_fn=configs.pointwise_y_observation_operator,
        hidden_size=8,
    )
    model = api.Model.from_fiddle_config(config)
    noises = [
        module
        for _, module in nnx.iter_modules(model.operators['fast'])
        if isinstance(module, lorenz96.CorrelatedNoise)
    ]
    self.assertLen(noises, len(configs.NOISE_FIELD_PRESETS))
    k, j = model.k_axis, lorenz96.ring_axis(configs.J_SIZE, 'j')
    kj = cx.coords.compose(k, j)
    model.initialize_random_processes(cx.field(jax.random.key(0)))
    model.assimilate(_slow_inputs(k))
    y = model.observe({'fast': {'y': kj}})['fast']['y']
    self.assertEqual(y.coordinate, kj)
    self.assertTrue(np.all(np.isfinite(y.data)))

  def test_pointwise_y_operator_validates_noise_fields(self):
    k = lorenz96.ring_axis(6)
    build = configs.pointwise_y_observation_operator
    with self.subTest('string'):
      with self.assertRaisesRegex(TypeError, 'must be a sequence'):
        build(k, noise_fields='smooth')
    with self.subTest('empty'):
      with self.assertRaisesRegex(ValueError, 'at least one noise field'):
        build(k, noise_fields=())

  def test_checkpoint_registry_round_trip(self):
    expected_names = (
        'parameterized_crps',
        'parameterized_crps_y',
        'parameterized_crps_y_waves',
    )
    self.assertContainsSubset(expected_names, configs.checkpoint_names())
    for name in expected_names:
      self.assertEqual(
          configs.PRETRAINED_CHECKPOINTS[name],
          f'gs://neuralgcm/tutorials_data/lorenz96/checkpoints/{name}',
      )
      self.assertEqual(
          configs.LOCAL_CHECKPOINTS[name],
          os.path.join(configs.LOCAL_CHECKPOINT_DIR, name),
      )
    path = os.path.join(self.create_tempdir().full_path, 'ckpt')
    model = api.Model.from_fiddle_config(
        configs.parameterized_model.as_buildable(k_size=12, hidden_size=8)
    )
    checkpointing.save_checkpoint(model, path)
    with absltest.mock.patch.dict(configs.LOCAL_CHECKPOINTS, {'test': path}):
      self.assertIn('test', configs.checkpoint_names())
      loaded = configs.load_checkpoint('test')
    expected = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    actual = nnx.to_pure_dict(nnx.state(loaded, nnx.Param))
    jax.tree.map(np.testing.assert_array_equal, expected, actual)
    with self.assertRaisesRegex(KeyError, 'Unknown checkpoint'):
      configs.checkpoint_path('missing')

  def test_checkpoint_path_prefers_pretrained_with_local_fallback(self):
    root = self.create_tempdir().full_path
    existing_pretrained = os.path.join(root, 'remote_present')
    os.makedirs(existing_pretrained)
    missing_pretrained = os.path.join(root, 'remote_missing')
    local_path = os.path.join(root, 'local_ckpt')

    with (
        absltest.mock.patch.dict(
            configs.PRETRAINED_CHECKPOINTS,
            {
                'present': existing_pretrained,
                'missing': missing_pretrained,
                'remote_only': missing_pretrained,
            },
            clear=True,
        ),
        absltest.mock.patch.dict(
            configs.LOCAL_CHECKPOINTS,
            {'present': local_path, 'missing': local_path},
            clear=True,
        ),
    ):
      self.assertEqual(configs.checkpoint_path('present'), existing_pretrained)
      self.assertEqual(configs.checkpoint_path('missing'), local_path)
      self.assertEqual(
          configs.checkpoint_path('remote_only'), missing_pretrained
      )
      with absltest.mock.patch.object(
          configs.epath, 'Path', side_effect=OSError('network unavailable')
      ):
        self.assertEqual(configs.checkpoint_path('present'), local_path)

  def test_fractional_vectorization_lorenz96_end_to_end(self):
    k_size = 12
    core_filter = nnx.All(typing.Randomness, nnx.WithTag('core'))
    op_filter = nnx.All(typing.Randomness, nnx.WithTag('operator'))

    def _build_tagged():
      m = configs.parameterized_model(
          k_size=k_size,
          hidden_size=8,
          noise='temporal',
          y_operator=True,
          y_noise='temporal',
          seed=0,
      )
      for p in m.parameterizations:
        for rp in module_utils.retrieve_subclass_modules(
            p, random_processes.RandomProcessModule
        ):
          rp.tag = 'core'
          nnx.set_metadata(rp, only=typing.Randomness, tag='core')
      for rp in module_utils.retrieve_subclass_modules(
          m.operators['fast'], random_processes.RandomProcessModule
      ):
        rp.tag = 'operator'
        nnx.set_metadata(rp, only=typing.Randomness, tag='operator')
      return m

    model = _build_tagged()
    k_axis = model.k_axis
    kj_axis = cx.coords.compose(k_axis, lorenz96.ring_axis(configs.J_SIZE, 'j'))
    init_inputs = _slow_inputs(k_axis)

    obs_draws = cx.SizedAxis('obs_draws', 4)
    vmodel = model.to_vectorized(
        {op_filter: obs_draws},
        clone_all=True,
        advance_vec_axes=obs_draws,
        observe_vec_axes={'fast': obs_draws, ...: cx.Scalar()},
        init_randomness_vec_axes={op_filter: obs_draws, ...: cx.Scalar()},
    )
    vmodel.assimilate(init_inputs)
    vmodel.initialize_random_processes(cx.field(jax.random.key(42)))

    queries = {'slow': {'x': k_axis}, 'fast': {'y': kj_axis}}
    obs = vmodel.observe(queries)
    self.assertEqual(obs['slow']['x'].dims, ('k',))
    self.assertEqual(obs['fast']['y'].dims, ('obs_draws', 'k', 'j'))

    inf_model = api.InferenceModel.from_model_api(vmodel)
    st0 = inf_model.assimilate(init_inputs, rng=jax.random.key(42))
    _, traj = api.unroll_from_advance(
        inf_model,
        st0,
        queries,
        timedelta=vmodel.timestep,
        steps=3,
        prepend_init=True,
    )
    self.assertEqual(traj['slow']['x'].dims, ('timedelta', 'k'))
    self.assertEqual(
        traj['fast']['y'].dims, ('timedelta', 'obs_draws', 'k', 'j')
    )

    # Install tagged TapeSampler on each process using vmodel.vector_axes +
    # rp.tag and run an @nnx.jit CRPS gradient step over `(x, core_tape)`.
    steps = 3
    tape_axis = cx.SizedAxis('tape_idx', steps + 1)
    rps = module_utils.retrieve_subclass_modules(
        vmodel.vectorized_model, random_processes.RandomProcessModule
    )
    for rp, key in zip(rps, jax.random.split(jax.random.key(7), len(rps))):
      rp_filter = nnx.All(typing.Randomness, nnx.WithTag(rp.tag))
      rp_vec = next(
          (
              c
              for f, c in vmodel.vector_axes.items()
              if f != ... and module_utils.is_filter_subset(rp_filter, f)
          ),
          vmodel.vector_axes.get(..., cx.Scalar()),
      )
      for sname, base_s in list(rp.samplers.items()):
        t_coord = cx.coords.compose(rp_vec, tape_axis, base_s.sample_coord)
        t_field = cx.field(jax.random.normal(key, t_coord.shape), t_coord)
        t_pos = cx.field(jnp.zeros(rp_vec.shape, jnp.int32), rp_vec)
        rp.samplers[sname] = random_processes.TapeSampler(
            base_s,
            tape=t_field,
            tape_axis=tape_axis,
            tape_position=t_pos,
            tag=rp.tag,
        )

    target_y = cx.field(jnp.zeros(kj_axis.shape), kj_axis)
    x_filter = nnx.All(typing.Prognostic, nnx.PathContains('x'))
    core_tape = nnx.All(random_processes.RandomnessTape, nnx.WithTag('core'))
    diff_state = nnx.DiffState(0, (x_filter, core_tape))

    def _loss(m: api.VectorizedModel) -> jax.Array:
      random_processes.rewind_samplers(m.vectorized_model)
      m.initialize_random_processes(cx.field(jax.random.key(99)))
      total = jnp.array(0.0)
      for _ in range(steps):
        m.advance()
        pred = m.observe({'fast': {'y': kj_axis}})['fast']['y'].untag(
            'obs_draws'
        )
        crps = cx.cmap(
            lambda e, t: jnp.mean(jnp.abs(e - t[None]), axis=0)
            - 0.5 * jnp.mean(jnp.abs(e[:, None] - e[None, :]), axis=(0, 1))
        )(pred, target_y)
        total = total + jnp.mean(crps.data)
      return total

    @nnx.jit
    def _step(m: api.VectorizedModel):
      return nnx.value_and_grad(_loss, argnums=diff_state)(m)

    loss_val, grads = _step(vmodel)
    self.assertTrue(bool(jnp.isfinite(loss_val)))
    for _, gvar in nnx.to_flat_state(grads):
      self.assertNotIn('obs_draws', gvar.get_value().dims)

    # Chained uniform -> fractional (member x obs_draws).
    members = cx.SizedAxis('member', 2)
    v_nested = (
        _build_tagged()
        .to_vectorized({typing.SimulationVariable: members})
        .to_vectorized(
            {op_filter: obs_draws},
            advance_vec_axes=obs_draws,
            observe_vec_axes={'fast': obs_draws, ...: cx.Scalar()},
            init_randomness_vec_axes={op_filter: obs_draws, ...: cx.Scalar()},
        )
    )
    td0 = init_inputs['slow']['x'].coordinate.axes[0]
    m_inputs = {
        'slow': {
            'x': init_inputs['slow']['x'].broadcast_like(
                cx.coords.compose(members, td0, k_axis)
            ),
            'time': init_inputs['slow']['time'].broadcast_like(
                cx.coords.compose(members, td0)
            ),
        }
    }
    v_nested.assimilate(m_inputs)
    v_nested.initialize_random_processes(
        cx.field(jax.random.split(jax.random.key(3), members.size), members)
    )
    v_nested.advance()
    obs_nested = v_nested.observe(queries)
    self.assertEqual(obs_nested['slow']['x'].dims, ('member', 'k'))
    self.assertEqual(
        obs_nested['fast']['y'].dims, ('obs_draws', 'member', 'k', 'j')
    )
    del core_filter


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
