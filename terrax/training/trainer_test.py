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

import importlib.util
import os
import shutil
import tempfile
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
import fiddle as fdl
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import optax
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import observation_operators
from terrax.core import transforms
from terrax.core import typing
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import deterministic_metrics
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.metrics import scaling
from terrax.toy_model_examples import lorenz96
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import train_utils
from terrax.training import trainer
from terrax.training import wandb_tracking


class DampingParameterization(nnx.Module):

  def __init__(self, rate: float = 0.5):
    self.rate = nnx.Param(jnp.array(rate))

  def __call__(self, prognostics: dict[str, cx.Field], dt: float) -> cx.Field:
    return -self.rate.get_value() * prognostics['x'] * dt


class TestLorenz96(lorenz96.Lorenz96):

  pass


@nnx.dataclass
class MultiSliceLorenz96(lorenz96.Lorenz96):
  """Lorenz96 variant that requires two initial time slices `[-4*dt, 0]`."""

  history_weight: nnx.Param = nnx.data(
      default_factory=lambda: nnx.Param(jnp.array(0.0))
  )
  x_prev: typing.Prognostic = nnx.data(init=False)

  def __post_init__(self):
    super().__post_init__()
    self.x_prev = typing.Prognostic(
        cx.field(jnp.zeros(self.k_axis.shape), self.k_axis)
    )

  @property
  def history_deltas(self) -> np.ndarray:
    dt_slow = self.timestep * 4
    return np.arange(-1, 1) * dt_slow

  @property
  def inputs_spec(self):
    cs = {'x': self.x.get_value().coordinate, 'time': cx.Scalar()}
    return {
        'slow': {
            k: data_specs.CoordSpec.with_given_timedelta(v, self.history_deltas)
            for k, v in cs.items()
        }
    }

  def assimilate(self, inputs: dict[str, dict[str, cx.Field]]) -> None:
    expected_td = coordinates.TimeDelta(self.history_deltas)
    actual_td = inputs['slow']['x'].axes['timedelta']
    if actual_td != expected_td:
      raise ValueError(f'Expected {expected_td=}, got {actual_td=}')
    self.x_prev.set_value(inputs['slow']['x'].isel(timedelta=0))
    self.x.set_value(inputs['slow']['x'].isel(timedelta=-1))
    self.time.set_value(inputs['slow']['time'].isel(timedelta=-1))

  def advance(self) -> None:
    x_curr = self.x.get_value()
    x_prev = self.x_prev.get_value()
    super().advance()
    self.x.set_value(
        self.x.get_value() + self.history_weight.get_value() * (x_curr - x_prev)
    )
    self.x_prev.set_value(x_curr)


class TestLorenz96WithTwoScales(lorenz96.Lorenz96WithTwoScales):

  def __post_init__(self):
    super().__post_init__()
    # Add a dummy param to ensure params is not empty
    self.dummy_param = nnx.Param(jnp.array(0.0))


class EncodedLorenz96(TestLorenz96):
  """Lorenz96 with a trainable assimilation parameter and non-sim state."""

  def __post_init__(self):
    super().__post_init__()
    self.encoder_scale = nnx.Param(jnp.array(1.1))
    # Non-SimulationVariable state mutated in assimilate and read in advance.
    self.assimilated_bias = nnx.Variable(jnp.array(0.0))

  def assimilate(self, inputs: dict[str, dict[str, cx.Field]]) -> None:
    super().assimilate(inputs)
    self.x.set_value(self.x.get_value() * self.encoder_scale.get_value())
    self.assimilated_bias.set_value(jnp.array(0.25))

  def advance(self) -> None:
    super().advance()
    self.x.set_value(self.x.get_value() + self.assimilated_bias.get_value())


class DetachingEncodedLorenz96(EncodedLorenz96):
  """Reference model that detaches `x` every `detach_every_steps` advances."""

  def __post_init__(self):
    super().__post_init__()
    self.detach_every_steps = 4
    self.advances = typing.Prognostic(cx.field(jnp.zeros((), jnp.int32)))

  def assimilate(self, inputs: dict[str, dict[str, cx.Field]]) -> None:
    super().assimilate(inputs)
    self.advances.set_value(cx.field(jnp.zeros((), jnp.int32)))

  def advance(self) -> None:
    count = self.advances.get_value().data
    detach = (count > 0) & (count % self.detach_every_steps == 0)
    self.x.set_value(
        jax.tree.map(
            lambda v: jnp.where(detach, jax.lax.stop_gradient(v), v),
            self.x.get_value(),
        )
    )
    super().advance()
    self.advances.set_value(cx.field(count + 1))


class InMemorySaver(trainer.OnlineMetricsSaver):
  """Online metrics saver that stores metrics in memory for testing."""

  def __init__(self):
    self.metrics = []

  def save(self, step, metrics):
    self.metrics.append((step, metrics))


def _construct_spec(supported_spec, timedelta):
  """Construct concrete data specs from inputs spec."""

  # Assumes all supported_spec are CoordSpec with "any" timedelta.
  def _set_timedelta(c):
    assert isinstance(c, data_specs.CoordSpec)
    c = c.coord
    return cx.coords.compose(*[
        timedelta if isinstance(ax, coordinates.TimeDelta) else ax
        for ax in c.axes
    ])

  return jax.tree.map(
      _set_timedelta,
      supported_spec,
      is_leaf=lambda x: isinstance(x, data_specs.CoordSpec),
  )


def _make_coupled_model() -> TestLorenz96:
  """Returns a Lorenz96 model with a `damping` parameterization component."""
  damping = DampingParameterization(rate=0.5)
  model = TestLorenz96(
      k_axis=cx.LabeledAxis('k', np.arange(8)),
      dt=0.01,
      forcing=nnx.Param(jnp.array(8.0)),
      parameterizations=(damping,),
  )
  model.damping = damping
  return model


class TrainerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.mkdtemp()

  def tearDown(self):
    shutil.rmtree(self.test_dir)
    super().tearDown()

  def create_model_and_data(
      self, multiscale: bool = False, add_fixed_point_obs_operator: bool = False
  ):
    k = cx.LabeledAxis('k', np.arange(8))
    t0 = jdt.Datetime.from_isoformat('2000-01-01')
    dummy_dt = coordinates.TimeDelta(np.timedelta64(0, 's') * np.arange(1))
    x_init = jnp.zeros(k.sizes['k'])
    if multiscale:
      j = cx.LabeledAxis('j', np.arange(4))
      kj = cx.coords.compose(k, j)
      model = TestLorenz96WithTwoScales(k, j)
      y_init = jnp.zeros((k.sizes['k'], j.sizes['j']))
      inputs = {
          'slow': {
              'x': cx.field(x_init[None, ...], dummy_dt, k),
              'time': cx.field(t0[None, ...], dummy_dt),
          },
          'fast': {'y': cx.field(y_init[None, ...], dummy_dt, kj)},
      }
    else:
      kj = None  # make pytype happy.
      model = TestLorenz96(k_axis=k, dt=0.01, forcing=nnx.Param(10.0))
      x_init = jnp.zeros(k.sizes['k'])
      inputs = {
          'slow': {
              'x': cx.field(x_init[None, ...], dummy_dt, k),
              'time': cx.field(t0[None, ...], dummy_dt),
          }
      }

    if add_fixed_point_obs_operator:
      sel_point = transforms.Sel({'k': 4})
      point_obs = observation_operators.TransformObservationOperator(sel_point)
      model.operators['fixed_point'] = point_obs

    inference_model = api.InferenceModel.from_model_api(model)
    state = inference_model.assimilate(inputs)

    trajectories = {}
    dt_slow = model.timestep * 4
    n_steps = 400
    _, trajectory = api.unroll_from_advance(
        inference_model,
        initial_state=state,
        timedelta=dt_slow,
        steps=n_steps,
        queries={'slow': {'x': k, 'time': cx.Scalar()}},
        prepend_init=True,
        trim_last=True,
    )
    trajectories.update(trajectory)
    if add_fixed_point_obs_operator:
      dt_fixed_point = dt_slow * 2
      _, trajectory_fixed_point = api.unroll_from_advance(
          inference_model,
          initial_state=state,
          timedelta=dt_fixed_point,
          steps=n_steps // 2,
          queries={'fixed_point': {'x': cx.Scalar(), 'time': cx.Scalar()}},
          prepend_init=True,
          trim_last=True,
      )
      trajectories.update(trajectory_fixed_point)
    if multiscale:
      assert isinstance(kj, cx.Coordinate)
      dt_fast = model.timestep
      _, trajectory_fast = api.unroll_from_advance(
          inference_model,
          initial_state=state,
          timedelta=dt_fast,
          steps=n_steps * 4,
          queries={'fast': {'y': kj, 'time': cx.Scalar()}},
          prepend_init=True,
          trim_last=True,
      )
      trajectories.update(trajectory_fast)

    # Data loaders expect datasets indexed by `time` rather than `timedelta`.
    all_data = xarray_utils.ensure_time_axis(
        xarray_utils.to_xarray(trajectories),
        reference_time=pd.Timestamp('2000-01-01'),
    )
    return model, all_data

  def _create_data_loader(self, all_data):
    spmd_mesh = trainer.create_spmd_mesh(1, 1, 1, 1)
    training_mesh = trainer.create_training_mesh(spmd_mesh, {'horizontal': {}})
    return data_loading.DataLoader(
        all_data=all_data,
        parallelism_mesh=training_mesh,
        loading_partition_schema='horizontal',
    )

  def _create_evaluators(self, dims_to_reduce, scale_by=()):
    aggregator = aggregation.Aggregator(
        dims_to_reduce=dims_to_reduce,
        weight_by=[],
        scale_by=scale_by,
    )
    mse = deterministic_metrics.MSE()
    eval_metrics = evaluators.Evaluator(
        metrics={'mse': mse}, aggregators={'mse': aggregator}
    )
    crps = probabilistic_losses.CRPS()
    loss = evaluators.Evaluator(
        metrics={'crps': crps}, aggregators={'crps': aggregator}
    )
    return eval_metrics, loss

  def _create_queries_specs(
      self, model, add_fixed_point_obs_operator: bool = False
  ):
    remove_timedelta = lambda c: cx.coords.compose(
        *[ax for ax in c.axes if not isinstance(ax, coordinates.TimeDelta)]
    )
    queries_specs = {}
    for data_key, k_spec in model.inputs_spec.items():
      queries_specs[data_key] = {
          k: remove_timedelta(v.coord) for k, v in k_spec.items() if k != 'time'
      }
    if add_fixed_point_obs_operator:
      queries_specs['fixed_point'] = {'x': cx.Scalar()}
    return queries_specs

  @parameterized.named_parameters(
      dict(testcase_name='default', include_initial_loss=False),
      dict(testcase_name='with_initial_loss', include_initial_loss=True),
  )
  def test_trainer(self, include_initial_loss: bool):
    model, all_data = self.create_model_and_data(multiscale=False)
    queries_specs = self._create_queries_specs(model)
    data_loader = self._create_data_loader(all_data)
    time_mask_coord = coordinates.TimeDelta([np.timedelta64(0, 's')])
    masked_t0_scaler = scaling.CoordinateMaskScaler(
        mask_coord=time_mask_coord,
        masked_value=0.5,
        unmasked_value=1.0,
    )
    leadtime_scaler = scaling.LeadTimeScaler(base_squared_error_in_hours=24.0)
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k'),
        scale_by=[masked_t0_scaler, leadtime_scaler],
    )
    eval_metrics = evaluators.FlattenedEvaluator(eval_metrics)
    loss = evaluators.FlattenedEvaluator(loss)
    dt_slow = model.timestep * 4

    optimizer = optax.adam(1e-3)
    opt_config = trainer.OptimizationConfig(optimizer, ema_num_steps=10)

    train_stages = []
    for steps in [2, 5]:
      timedelta = coordinates.TimeDelta(np.arange(steps) * dt_slow)
      inputs_spec = _construct_spec(model.inputs_spec, timedelta)
      dyn_spec = _construct_spec(model.dynamic_inputs_spec, timedelta)
      train_stages.append(
          trainer.TrainStage(
              duration=steps,
              inputs_spec=inputs_spec,
              dynamic_inputs_spec=dyn_spec,
              queries_spec=queries_specs,
              loss=loss,
              time_sample_offset=dt_slow,
              batch_size_per_device=1,
              shuffle_buffer_size=0,
              train_time_slice=None,
              eval_time_slice=None,
          )
      )
    train_schedule = trainer.TrainSchedule(stages=train_stages)

    eval_timedelta = coordinates.TimeDelta(np.arange(10) * dt_slow)
    eval_inputs_spec = _construct_spec(model.inputs_spec, eval_timedelta)
    eval_dyn_spec = _construct_spec(model.dynamic_inputs_spec, eval_timedelta)
    eval_schedule = trainer.EvalSchedule(
        stages=[
            trainer.EvalSchema(
                cadence=2,
                inputs_spec=eval_inputs_spec,
                dynamic_inputs_spec=eval_dyn_spec,
                queries_spec=queries_specs,
                metrics_evaluator=eval_metrics,
                loss_evaluator=loss,
                time_sample_offset=dt_slow,
                batch_size_per_device=1,
                num_batches=1,
                train_time_slice=None,
                eval_time_slice=None,
                name='eval',
            )
        ]
    )

    checkpoint_config = trainer.CheckpointConfig(
        save_interval_steps=2,
        keep_every_n_steps=10,
        model_config_str='{}',
        metadata={},
    )

    auto_restart = trainer.AutoRestartConfig()
    remat = trainer.RematConfig()
    process_obs = transforms.Identity()
    metrics_saver = InMemorySaver()
    rollout_trainer = trainer.RolloutTrainer(
        experiment_dir=self.test_dir,
        model=model,
        data_loader=data_loader,
        process_observations=process_obs,
        calibration_modules=None,
        train_schedule=train_schedule,
        eval_schedule=eval_schedule,
        optimization_config=opt_config,
        initial_checkpoint=None,
        checkpoint_config=checkpoint_config,
        auto_restart_config=auto_restart,
        remat_config=remat,
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=metrics_saver,
        include_initial_loss=include_initial_loss,
    )
    rollout_trainer.run_training()

    self.assertTrue(metrics_saver.metrics)
    self.assertTrue(os.path.exists(os.path.join(self.test_dir, 'checkpoints')))

  @parameterized.named_parameters(
      dict(testcase_name='default', include_initial_loss=False),
      dict(testcase_name='with_initial_loss', include_initial_loss=True),
  )
  def test_trainer_nested(self, include_initial_loss: bool):
    model, all_data = self.create_model_and_data(multiscale=True)
    queries_specs = self._create_queries_specs(model)
    data_loader = self._create_data_loader(all_data)
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k', 'j')
    )
    # Using nested evaluators for nested inputs.
    eval_metrics = evaluators.NestedEvaluators(
        evaluators={'slow': eval_metrics, 'fast': eval_metrics}
    )
    loss = evaluators.NestedEvaluators(evaluators={'slow': loss, 'fast': loss})

    optimizer = optax.adam(1e-3)
    opt_config = trainer.OptimizationConfig(optimizer, ema_num_steps=10)

    # Create train stage with nested data specs
    train_stages = []
    # 2 slow steps = 5 fast steps (0, 1, 2, 3, 4) if dt_slow=4*dt_fast
    slow_steps = 2
    dt_slow = model.timestep * 4
    dt_fast = model.timestep

    fast_steps = (slow_steps - 1) * 4 + 1
    timedelta_slow = coordinates.TimeDelta(np.arange(slow_steps) * dt_slow)
    timedelta_fast = coordinates.TimeDelta(np.arange(fast_steps) * dt_fast)

    # inputs_spec must match model structure
    inputs_spec = {
        'slow': _construct_spec(model.inputs_spec['slow'], timedelta_slow),
        'fast': _construct_spec(model.inputs_spec['fast'], timedelta_fast),
    }
    # Dynamic inputs are empty for this model, so we don't need to set them.
    dyn_spec = {}

    train_stages.append(
        trainer.TrainStage(
            duration=5,
            inputs_spec=inputs_spec,
            dynamic_inputs_spec=dyn_spec,
            queries_spec=queries_specs,
            loss=loss,
            time_sample_offset=dt_slow,
            batch_size_per_device=1,
            shuffle_buffer_size=0,
            train_time_slice=None,
            eval_time_slice=None,
        )
    )
    train_schedule = trainer.TrainSchedule(stages=train_stages)

    eval_slow_steps = 4
    eval_fast_steps = (eval_slow_steps - 1) * 4 + 1
    eval_td_slow = coordinates.TimeDelta(np.arange(eval_slow_steps) * dt_slow)
    eval_td_fast = coordinates.TimeDelta(np.arange(eval_fast_steps) * dt_fast)
    eval_inputs_spec = {
        'slow': _construct_spec(model.inputs_spec['slow'], eval_td_slow),
        'fast': _construct_spec(model.inputs_spec['fast'], eval_td_fast),
    }
    eval_dyn_spec = {}
    eval_schedule = trainer.EvalSchedule(
        stages=[
            trainer.EvalSchema(
                cadence=2,
                inputs_spec=eval_inputs_spec,
                dynamic_inputs_spec=eval_dyn_spec,
                queries_spec=queries_specs,
                metrics_evaluator=eval_metrics,
                loss_evaluator=loss,
                time_sample_offset=dt_slow,
                batch_size_per_device=1,
                num_batches=1,
                train_time_slice=None,
                eval_time_slice=None,
                name='eval',
            )
        ]
    )

    checkpoint_config = trainer.CheckpointConfig(
        save_interval_steps=2,
        keep_every_n_steps=10,
        model_config_str='{}',
        metadata={},
    )

    auto_restart = trainer.AutoRestartConfig()
    remat = trainer.RematConfig()
    process_obs = transforms.Identity()
    metrics_saver = InMemorySaver()
    rollout_trainer = trainer.RolloutTrainer(
        experiment_dir=self.test_dir,
        model=model,
        data_loader=data_loader,
        process_observations=process_obs,
        calibration_modules=None,
        train_schedule=train_schedule,
        eval_schedule=eval_schedule,
        optimization_config=opt_config,
        initial_checkpoint=None,
        checkpoint_config=checkpoint_config,
        auto_restart_config=auto_restart,
        remat_config=remat,
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=metrics_saver,
        include_initial_loss=include_initial_loss,
    )
    rollout_trainer.run_training()

    self.assertTrue(metrics_saver.metrics)
    self.assertTrue(os.path.exists(os.path.join(self.test_dir, 'checkpoints')))

  def test_all_features(self):
    model, all_data = self.create_model_and_data(
        multiscale=True, add_fixed_point_obs_operator=True
    )
    queries_specs = self._create_queries_specs(
        model, add_fixed_point_obs_operator=False
    )
    data_loader = self._create_data_loader(all_data)
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k', 'j')
    )
    # Using nested evaluators for nested inputs.
    fixed_point_eval_metrics, fixed_point_loss = self._create_evaluators(
        ('ensemble', 'batch')
    )
    eval_metrics = evaluators.NestedEvaluators(
        evaluators={
            'slow': eval_metrics,
            'fast': eval_metrics,
            'fixed_point': fixed_point_eval_metrics,
        }
    )
    loss = evaluators.NestedEvaluators(
        evaluators={'slow': loss, 'fast': loss, 'fixed_point': fixed_point_loss}
    )

    optimizer = optax.adam(1e-3)
    opt_config = trainer.OptimizationConfig(optimizer, ema_num_steps=10)

    # Create train stage with nested data specs
    train_stages = []
    # 2 slow steps = 5 fast steps (0, 1, 2, 3, 4) if dt_slow=4*dt_fast
    slow_steps = 2
    dt_slow = model.timestep * 4
    dt_fast = model.timestep

    fast_steps = (slow_steps - 1) * 4 + 1
    timedelta_slow = coordinates.TimeDelta(np.arange(slow_steps) * dt_slow)
    timedelta_fast = coordinates.TimeDelta(np.arange(fast_steps) * dt_fast)

    # inputs_spec must match model structure
    inputs_spec = {
        'slow': _construct_spec(model.inputs_spec['slow'], timedelta_slow),
        'fast': _construct_spec(model.inputs_spec['fast'], timedelta_fast),
    }
    # Dynamic inputs are empty for this model, so we don't need to set them.
    dyn_spec = {}

    train_stages.append(
        trainer.TrainStage(
            duration=5,
            inputs_spec=inputs_spec,
            dynamic_inputs_spec=dyn_spec,
            queries_spec=queries_specs,
            loss=loss,
            time_sample_offset=dt_slow,
            batch_size_per_device=1,
            shuffle_buffer_size=0,
            train_time_slice=None,
            eval_time_slice=None,
        )
    )
    train_schedule = trainer.TrainSchedule(stages=train_stages)

    eval_slow_steps = 4
    eval_fast_steps = (eval_slow_steps - 1) * 4 + 1
    eval_td_slow = coordinates.TimeDelta(np.arange(eval_slow_steps) * dt_slow)
    eval_td_fast = coordinates.TimeDelta(np.arange(eval_fast_steps) * dt_fast)
    eval_inputs_spec = {
        'slow': _construct_spec(model.inputs_spec['slow'], eval_td_slow),
        'fast': _construct_spec(model.inputs_spec['fast'], eval_td_fast),
    }
    eval_dyn_spec = {}
    eval_schedule = trainer.EvalSchedule(
        stages=[
            trainer.EvalSchema(
                cadence=2,
                inputs_spec=eval_inputs_spec,
                dynamic_inputs_spec=eval_dyn_spec,
                queries_spec=queries_specs,
                metrics_evaluator=eval_metrics,
                loss_evaluator=loss,
                time_sample_offset=dt_slow,
                batch_size_per_device=1,
                num_batches=1,
                train_time_slice=None,
                eval_time_slice=None,
                name='eval',
            )
        ]
    )

    checkpoint_config = trainer.CheckpointConfig(
        save_interval_steps=2,
        keep_every_n_steps=10,
        model_config_str='{}',
        metadata={},
    )

    auto_restart = trainer.AutoRestartConfig()
    remat = trainer.RematConfig()
    process_obs = transforms.Identity()
    metrics_saver = InMemorySaver()
    rollout_trainer = trainer.RolloutTrainer(
        experiment_dir=self.test_dir,
        model=model,
        data_loader=data_loader,
        process_observations=process_obs,
        calibration_modules=None,
        train_schedule=train_schedule,
        eval_schedule=eval_schedule,
        optimization_config=opt_config,
        initial_checkpoint=None,
        checkpoint_config=checkpoint_config,
        auto_restart_config=auto_restart,
        remat_config=remat,
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=metrics_saver,
    )
    rollout_trainer.run_training()

    self.assertTrue(metrics_saver.metrics)
    self.assertTrue(os.path.exists(os.path.join(self.test_dir, 'checkpoints')))

  def _create_single_stage_trainer(self, model, all_data, queries_spec, name):
    """Returns a trainer with a single short train stage and no evaluation."""
    _, loss = self._create_evaluators(dims_to_reduce=('ensemble', 'batch', 'k'))
    dt_slow = model.timestep * 4
    timedelta = coordinates.TimeDelta(np.arange(2) * dt_slow)
    stage_kwargs = dict(
        inputs_spec=_construct_spec(model.inputs_spec, timedelta),
        dynamic_inputs_spec=_construct_spec(
            model.dynamic_inputs_spec, timedelta
        ),
        queries_spec=queries_spec,
        time_sample_offset=dt_slow,
        batch_size_per_device=1,
        train_time_slice=None,
        eval_time_slice=None,
    )
    train_stage = trainer.TrainStage(
        duration=1, loss=evaluators.FlattenedEvaluator(loss), **stage_kwargs
    )
    eval_schema = trainer.EvalSchema(
        cadence=1,
        metrics_evaluator=None,
        num_batches=0,
        name='eval',
        **stage_kwargs,
    )
    return trainer.RolloutTrainer(
        experiment_dir=os.path.join(self.test_dir, name),
        model=model,
        data_loader=self._create_data_loader(all_data),
        process_observations=transforms.Identity(),
        calibration_modules=None,
        train_schedule=trainer.TrainSchedule(stages=[train_stage]),
        eval_schedule=trainer.EvalSchedule(stages=[eval_schema]),
        optimization_config=trainer.OptimizationConfig(
            optax.adam(1e-3), ema_num_steps=10
        ),
        initial_checkpoint=None,
        checkpoint_config=trainer.CheckpointConfig(
            save_interval_steps=2,
            keep_every_n_steps=10,
            model_config_str='{}',
            metadata={},
        ),
        auto_restart_config=trainer.AutoRestartConfig(),
        remat_config=trainer.RematConfig(),
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=InMemorySaver(),
    )

  def test_auxiliary_field_in_query_does_not_change_loss(self):
    model, all_data = self.create_model_and_data(multiscale=False)
    base_queries = self._create_queries_specs(model)
    k = cx.LabeledAxis('k', np.arange(8))
    field_in_query = data_specs.FieldInQuerySpec(cx.Scalar())
    optional_time = data_specs.OptionalSpec(field_in_query)
    optional_x_prior = data_specs.OptionalSpec(data_specs.FieldInQuerySpec(k))
    extra_entries = {
        'field_in_query': {'time': field_in_query},
        'auxiliary_field_in_query': {'time': typing.Auxiliary(field_in_query)},
        # 'time' is loaded, so it is taken from data.
        'optional_present': {'time': optional_time},
        # 'x_prior' is not loaded, so it is requested from the model, which
        # ignores it, since it is Auxiliary after rewrapping.
        'optional_missing': {'x_prior': optional_x_prior},
        'auxiliary_coordinate': {'x_request': typing.Auxiliary(k)},
    }
    queries_specs = {'base': base_queries} | {
        name: {'slow': base_queries['slow'] | entries}
        for name, entries in extra_entries.items()
    }
    losses = {}
    for name, queries_spec in queries_specs.items():
      rollout_trainer = self._create_single_stage_trainer(
          model, all_data, queries_spec, name
      )
      _, _, experiment_state = rollout_trainer.initialize_experiment()
      train_iter, train_step_fn, _ = (
          rollout_trainer.build_train_and_eval_iterators(0)
      )
      inputs, dynamic_data = next(train_iter)
      _, loss = train_step_fn(experiment_state, 0, inputs, dynamic_data)
      losses[name] = float(loss)

    for name in extra_entries:
      with self.subTest(name):
        np.testing.assert_allclose(losses[name], losses['base'], rtol=1e-6)

  @parameterized.named_parameters(
      dict(testcase_name='wrap', wrap=True),
      dict(testcase_name='no_wrap', wrap=False),
  )
  def test_standardize_queries_spec(self, wrap: bool):
    k = cx.LabeledAxis('k', np.arange(8))
    td = coordinates.TimeDelta(np.arange(1, 3) * np.timedelta64(1, 'h'))
    field_in_query = data_specs.FieldInQuerySpec(cx.Scalar())
    auxiliary_field_in_query = typing.Auxiliary(data_specs.FieldInQuerySpec(k))
    optional_field_in_query = data_specs.OptionalSpec(
        data_specs.FieldInQuerySpec(k)
    )
    queries_spec = {
        'slow': {
            'x': k,
            'time': field_in_query,
            'location': auxiliary_field_in_query,
            'x_present': optional_field_in_query,
            'x_missing': typing.Auxiliary(optional_field_in_query),
            'x_request': typing.Auxiliary(k),
        }
    }
    k_td = cx.coords.compose(td, k)
    inputs_spec = {
        'slow': {'x': k_td, 'time': td, 'location': k_td, 'x_present': k_td}
    }
    actual = trainer._standardize_queries_spec(
        queries_spec, inputs_spec, wrap_field_in_query_as_auxiliary=wrap
    )
    maybe_auxiliary = typing.Auxiliary if wrap else lambda x: x
    expected = {
        'slow': {
            'x': k,
            'time': maybe_auxiliary(field_in_query),
            'location': auxiliary_field_in_query,
            'x_present': maybe_auxiliary(data_specs.FieldInQuerySpec(k)),
            'x_missing': typing.Auxiliary(k),
            'x_request': typing.Auxiliary(k),
        }
    }
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='field',
          entry=cx.field(np.zeros(8), cx.LabeledAxis('k', np.arange(8))),
          message='Concrete Field',
      ),
      dict(
          testcase_name='missing_target',
          entry=cx.LabeledAxis('k', np.arange(8)),
          message='not in inputs_spec',
      ),
      dict(
          testcase_name='missing_field_in_query',
          entry=typing.Auxiliary(data_specs.FieldInQuerySpec(cx.Scalar())),
          message='not in inputs_spec',
      ),
      dict(
          testcase_name='missing_optional_output',
          entry=data_specs.OptionalSpec(
              data_specs.FieldInQuerySpec(cx.Scalar())
          ),
          message='scored without data',
          wrap=False,
      ),
  )
  def test_standardize_queries_spec_raises(self, entry, message, wrap=True):
    with self.assertRaisesRegex(ValueError, message):
      trainer._standardize_queries_spec(
          {'slow': {'v': entry}},
          {'slow': {}},
          wrap_field_in_query_as_auxiliary=wrap,
      )

  def test_construct_full_queries_spec(self):
    k = cx.LabeledAxis('k', np.arange(8))
    td = coordinates.TimeDelta(np.arange(1, 3) * np.timedelta64(1, 'h'))
    inputs_spec = {'slow': {'x': cx.coords.compose(td, k), 'time': td}}
    auxiliary_time = typing.Auxiliary(data_specs.FieldInQuerySpec(cx.Scalar()))
    queries_spec = {'slow': {'x': k, 'time': auxiliary_time}}
    actual = trainer._construct_full_queries_spec(inputs_spec, queries_spec)
    expected = {
        'slow': {
            'x': cx.coords.compose(td, k),
            'time': typing.Auxiliary(data_specs.FieldInQuerySpec(td)),
        }
    }
    self.assertEqual(actual, expected)

    with self.subTest('inconsistent_auxiliary_entry_raises'):
      j = cx.LabeledAxis('j', np.arange(4))
      bad_spec = {
          'slow': {'x': typing.Auxiliary(data_specs.FieldInQuerySpec(j))}
      }
      with self.assertRaisesRegex(ValueError, 'inconsistent coordinates'):
        trainer._construct_full_queries_spec(inputs_spec, bad_spec)

    with self.subTest('auxiliary_coordinate_uses_timedelta_of_dataset'):
      j = cx.LabeledAxis('j', np.arange(4))
      request = typing.Auxiliary(data_specs.CoordSpec(j))
      request_spec = {'slow': {'x': k, 'request': request}}
      actual = trainer._construct_full_queries_spec(inputs_spec, request_spec)
      self.assertEqual(
          actual['slow']['request'],
          typing.Auxiliary(cx.coords.compose(td, j)),
      )

    with self.subTest('auxiliary_coordinate_without_data_raises'):
      request_only = {'fast': {'request': typing.Auxiliary(k)}}
      with self.assertRaisesRegex(ValueError, 'dataset has none') as cm:
        trainer._construct_full_queries_spec(inputs_spec, request_only)
      self.assertIn('fast/request', ' '.join(cm.exception.__notes__))

  def test_validate_initial_loss_inputs(self):
    k = cx.LabeledAxis('k', np.arange(8))
    hour = np.timedelta64(1, 'h')
    full_td = coordinates.TimeDelta(np.arange(-1, 3) * hour)
    target_only_td = coordinates.TimeDelta(np.arange(1, 3) * hour)
    init_only_td = coordinates.TimeDelta(np.arange(-1, 1) * hour)
    auxiliary_time = typing.Auxiliary(data_specs.FieldInQuerySpec(cx.Scalar()))
    queries_spec = {'slow': {'x': k, 'time': auxiliary_time}}

    with self.subTest('passes_with_t0_entries'):
      inputs_spec = {
          'slow': {
              'x': cx.coords.compose(full_td, k),
              'time': full_td,
              # Variables that are not queried do not need a t=0 entry.
              'history': cx.coords.compose(init_only_td, k),
          }
      }
      trainer._validate_initial_loss_inputs(inputs_spec, queries_spec)

    with self.subTest('raises_for_target_only_query_variable'):
      inputs_spec = {
          'slow': {'x': cx.coords.compose(target_only_td, k), 'time': full_td}
      }
      with self.assertRaisesRegex(ValueError, r"timedelta=0 .*\['slow/x'\]"):
        trainer._validate_initial_loss_inputs(inputs_spec, queries_spec)

    with self.subTest('raises_for_target_only_field_in_query'):
      inputs_spec = {
          'slow': {'x': cx.coords.compose(full_td, k), 'time': target_only_td}
      }
      with self.assertRaisesRegex(
          ValueError, r"timedelta=0 .*\['slow/time'\]"
      ):
        trainer._validate_initial_loss_inputs(inputs_spec, queries_spec)

  def test_create_initial_evaluators(self):
    k = cx.LabeledAxis('k', np.arange(8))
    td = coordinates.TimeDelta(np.arange(1, 5) * np.timedelta64(1, 'h'))
    k_td = cx.coords.compose(td, k)
    target_spec = ({'data': {'x': k_td}},)

    masked_t0_scaler = scaling.CoordinateMaskScaler(
        mask_coord=coordinates.TimeDelta([np.timedelta64(0, 's')]),
        masked_value=0.0,
        unmasked_value=1.0,
    )
    leadtime_scaler = scaling.LeadTimeScaler(base_squared_error_in_hours=24.0)
    aggregator = aggregation.Aggregator(
        dims_to_reduce=('k',),
        scale_by=[masked_t0_scaler, leadtime_scaler],
    )
    mse = deterministic_metrics.MSE()
    evaluator = evaluators.Evaluator(
        metrics={'mse': mse}, aggregators={'mse': aggregator}
    )

    nested_evaluators = trainer.create_nested_evaluators(
        evaluator, target_spec, np.timedelta64(1, 'h')
    )
    (initial_evaluator,) = trainer.create_initial_evaluators_from_nested(
        nested_evaluators
    )
    agg = initial_evaluator.aggregators['mse']
    cx.testing.assert_fields_equal(
        agg.context['timedelta'], cx.field(np.timedelta64(0, 's'))
    )
    cx.testing.assert_fields_equal(
        agg.context['times'], td.fields['timedelta']
    )

    pred = {'x': cx.field(jnp.ones(8), k)}
    target = {'x': cx.field(jnp.zeros(8), k)}
    # masked_t0_scaler sets scale to 0 at t=0, so agg_state should have 0.
    result = initial_evaluator.evaluate(pred, target)
    mse_val = result['mse'].metric_values(mse)
    cx.testing.assert_fields_allclose(mse_val['x'], cx.field(0.0))

  def _create_coupled_model_trainer(
      self,
      model: TestLorenz96,
      data_loader: data_loading.DataLoader,
      experiment_dir: str,
      *,
      freeze_damping: bool = False,
      duration: int = 2,
      initial_checkpoint: trainer.InitialCheckpoint | None = None,
      trainable_parameters_filter: nnx.filterlib.Filter | None = None,
      online_metrics_saver: trainer.OnlineMetricsSaver | None = None,
      evaluate_on_restore: bool = False,
      loss: trainer.EvaluatorLike | None = None,
  ) -> trainer.RolloutTrainer:
    """Returns a trainer for a model created by `_make_coupled_model`."""
    queries_specs = self._create_queries_specs(model)
    eval_metrics, crps_loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k')
    )
    eval_metrics = evaluators.FlattenedEvaluator(eval_metrics)
    if loss is None:
      loss = evaluators.FlattenedEvaluator(crps_loss)
    dt_slow = model.timestep * 4
    timedelta = coordinates.TimeDelta(np.arange(2) * dt_slow)
    inputs_spec = _construct_spec(model.inputs_spec, timedelta)
    dyn_spec = _construct_spec(model.dynamic_inputs_spec, timedelta)
    train_stage = trainer.TrainStage(
        duration=duration,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=dyn_spec,
        queries_spec=queries_specs,
        loss=loss,
        time_sample_offset=dt_slow,
        batch_size_per_device=1,
        shuffle_buffer_size=0,
        train_time_slice=None,
        eval_time_slice=None,
    )
    eval_schedule = trainer.EvalSchedule(
        stages=[
            trainer.EvalSchema(
                cadence=2,
                inputs_spec=inputs_spec,
                dynamic_inputs_spec=dyn_spec,
                queries_spec=queries_specs,
                metrics_evaluator=eval_metrics,
                loss_evaluator=loss,
                time_sample_offset=dt_slow,
                batch_size_per_device=1,
                num_batches=1,
                train_time_slice=None,
                eval_time_slice=None,
                name='eval',
            )
        ]
    )
    calibrators = None
    if freeze_damping:
      calibrators = [
          model_calibrators.SetVariableTags(
              component_key='damping', tag='non_trainable'
          )
      ]
    if trainable_parameters_filter is None:
      # Pass a negated tag filter without wrapping in nnx.All(nnx.Param, ...)
      # to verify RolloutTrainer still restricts trainable parameters to
      # nnx.Param. Without tagged variables, all params are trainable.
      trainable_parameters_filter = nnx.Not(nnx.WithTag('non_trainable'))
    return trainer.RolloutTrainer(
        experiment_dir=experiment_dir,
        model=model,
        data_loader=data_loader,
        process_observations=transforms.Identity(),
        calibration_modules=calibrators,
        train_schedule=trainer.TrainSchedule(stages=[train_stage]),
        eval_schedule=eval_schedule,
        optimization_config=trainer.OptimizationConfig(
            optax.adam(1e-1), ema_num_steps=10
        ),
        initial_checkpoint=initial_checkpoint,
        checkpoint_config=trainer.CheckpointConfig(
            save_interval_steps=2,
            keep_every_n_steps=10,
            model_config_str='{}',
        ),
        auto_restart_config=trainer.AutoRestartConfig(),
        remat_config=trainer.RematConfig(),
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=online_metrics_saver or InMemorySaver(),
        trainable_parameters_filter=trainable_parameters_filter,
        evaluate_on_restore=evaluate_on_restore,
    )

  def test_trainer_with_trainable_parameters_filter(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)
    model = _make_coupled_model()
    rollout_trainer = self._create_coupled_model_trainer(
        model, data_loader, self.test_dir, freeze_damping=True
    )
    rollout_trainer.run_training()

    forcing_after_stage1 = float(model.forcing.get_value())
    self.assertNotAlmostEqual(forcing_after_stage1, 8.0)
    self.assertAlmostEqual(float(model.damping.rate.get_value()), 0.5)

    # Verify saved checkpoint stores distinct ema_params and params, and
    # includes full model parameters (both trainable and non-trainable).
    restore_args = rollout_trainer.get_checkpoint_state(restore=True)
    ckpt = rollout_trainer.checkpoint_manager.restore(2, args=restore_args)
    saved_forcing = float(ckpt.params['forcing'].get_value())
    saved_ema_forcing = float(ckpt.ema_params['forcing'].get_value())
    self.assertAlmostEqual(saved_forcing, forcing_after_stage1)
    self.assertNotAlmostEqual(saved_ema_forcing, saved_forcing)
    self.assertAlmostEqual(
        float(ckpt.params['damping']['rate'].get_value()), 0.5
    )
    self.assertAlmostEqual(
        float(ckpt.ema_params['damping']['rate'].get_value()), 0.5
    )

    # Verify resuming from checkpoint preserves tags and only updates trainable
    # parameters.
    resumed_model = _make_coupled_model()
    resumed_trainer = self._create_coupled_model_trainer(
        resumed_model,
        data_loader,
        self.test_dir,
        freeze_damping=True,
        duration=4,
    )
    resumed_trainer.run_training()

    forcing_after_resume = float(resumed_model.forcing.get_value())
    self.assertNotAlmostEqual(forcing_after_resume, forcing_after_stage1)
    self.assertAlmostEqual(float(resumed_model.damping.rate.get_value()), 0.5)

  def test_trainer_raises_if_no_parameters_are_trainable(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    rollout_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        self._create_data_loader(all_data),
        self.test_dir,
        trainable_parameters_filter=nnx.WithTag('missing_tag'),
    )
    with self.assertRaisesRegex(ValueError, 'No trainable parameters matched'):
      rollout_trainer.run_training()

  def test_new_trainer_restores_checkpoint_with_frozen_parameters(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)
    self._create_coupled_model_trainer(
        _make_coupled_model(), data_loader, self.test_dir, freeze_damping=True
    ).run_training()

    # Tags are set when the trainer is constructed, hence checkpoints with
    # frozen parameters can be restored without initializing the experiment.
    model = _make_coupled_model()
    new_trainer = self._create_coupled_model_trainer(
        model, data_loader, self.test_dir, freeze_damping=True
    )
    self.assertEqual(model.damping.rate.tag, 'non_trainable')
    restore_args = new_trainer.get_checkpoint_state(restore=True)
    ckpt = new_trainer.checkpoint_manager.restore(2, args=restore_args)
    self.assertAlmostEqual(
        float(ckpt.params['damping']['rate'].get_value()), 0.5
    )

  def test_warm_start_with_newly_frozen_parameters(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)
    source_dir = self.create_tempdir().full_path
    source_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(), data_loader, source_dir
    )
    source_trainer.run_training()
    source_ema_params = source_trainer.checkpoint_manager.restore(
        2, args=source_trainer.get_checkpoint_state(restore=True)
    ).ema_params
    source_damping = float(source_ema_params['damping']['rate'].get_value())
    source_forcing = float(source_ema_params['forcing'].get_value())
    self.assertNotAlmostEqual(source_damping, 0.5)  # damping was trained.
    checkpoint_dir = os.path.join(source_dir, 'checkpoints')

    with self.subTest('restoring_optimizer_state_raises'):
      warm_start_trainer = self._create_coupled_model_trainer(
          _make_coupled_model(),
          data_loader,
          self.create_tempdir().full_path,
          freeze_damping=True,
          initial_checkpoint=trainer.InitialCheckpoint(
              checkpoint_dir=checkpoint_dir,
              checkpoint_step=2,
              reset_optimizer_state=False,
          ),
      )
      with self.assertRaisesRegex(ValueError, 'reset_optimizer_state=True'):
        warm_start_trainer.run_training()

    with self.subTest('resetting_optimizer_state_keeps_frozen_parameters'):
      model = _make_coupled_model()
      self._create_coupled_model_trainer(
          model,
          data_loader,
          self.create_tempdir().full_path,
          freeze_damping=True,
          initial_checkpoint=trainer.InitialCheckpoint(
              checkpoint_dir=checkpoint_dir,
              checkpoint_step=2,
              reset_optimizer_state=True,
          ),
      ).run_training()
      self.assertAlmostEqual(
          float(model.damping.rate.get_value()), source_damping
      )
      self.assertNotAlmostEqual(
          float(model.forcing.get_value()), source_forcing
      )

  def test_vectorized_model_has_batch_outside_ensemble(self):
    batch_axis = cx.SizedAxis('batch', 3)
    ensemble_axis = cx.SizedAxis('ensemble', 2)
    k = cx.LabeledAxis('k', np.arange(8))
    model = TestLorenz96(k_axis=k, dt=0.01, forcing=nnx.Param(10.0))
    dummy_dt = coordinates.TimeDelta(np.timedelta64(0, 's') * np.arange(1))
    x = np.random.default_rng(0).normal(size=(3, 1, 8)).astype(np.float32)
    t0 = jdt.Datetime.from_isoformat('2000-01-01')[None]
    times = jax.tree.map(lambda a: jnp.broadcast_to(a, (3, 1)), t0)
    init_slice = {
        'slow': {
            'x': cx.field(x, batch_axis, dummy_dt, k),
            'time': cx.field(times, batch_axis, dummy_dt),
        }
    }
    rng = cx.field(
        train_utils.batch_and_ensemble_parallel_rng_key(3, 2, (0,), None),
        batch_axis,
        ensemble_axis,
    )
    vectorized = trainer.RolloutTrainer._initialize_vectorized_model(
        None, model, rng, init_slice, {}, batch_axis, ensemble_axis
    )
    vectorized.advance()
    fields = jax.tree.leaves(
        nnx.state(vectorized, typing.Prognostic),
        is_leaf=lambda leaf: isinstance(leaf, cx.Field),
    )
    [x_field] = [f for f in fields if 'k' in f.dims]
    # The batch axis, which data parallelism splits, is the outer vmap.
    self.assertEqual(x_field.dims, ('batch', 'ensemble', 'k'))
    for e in range(2):
      np.testing.assert_allclose(
          x_field.data[:, e], x_field.data[:, 0], rtol=1e-6
      )

  def test_ensure_replicated(self):
    mesh = jax.sharding.Mesh(jax.devices()[:1], ('batch',))
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    with self.subTest('replicates_unsharded_leaves'):
      state = {'w': nnx.Param(jnp.ones((2, 2)))}
      replicated = train_utils.ensure_replicated(state, mesh=mesh)
      self.assertEqual(
          replicated['w'].get_value().sharding, replicated_sharding
      )

    with self.subTest('raises_on_sharded_array'):
      sharded_arr = jax.device_put(
          jnp.ones((2, 2)),
          jax.sharding.NamedSharding(
              mesh, jax.sharding.PartitionSpec('batch', None)
          ),
      )
      with self.assertRaisesRegex(
          ValueError, 'Expected unsharded or replicated sharding'
      ):
        train_utils.ensure_replicated({'w': sharded_arr}, mesh=mesh)

    with self.subTest('raises_on_mismatched_named_sharding'):
      other_mesh = jax.sharding.Mesh(jax.devices()[:1], ('other_axis',))
      other_sharding = jax.sharding.NamedSharding(
          other_mesh, jax.sharding.PartitionSpec()
      )
      mismatched_arr = jax.device_put(jnp.ones((2, 2)), other_sharding)
      with self.assertRaisesRegex(
          ValueError, 'Expected unsharded or replicated sharding'
      ):
        train_utils.ensure_replicated({'w': mismatched_arr}, mesh=mesh)

  @parameterized.parameters(True, False)
  def test_evaluate_on_restore(self, evaluate_on_restore):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)

    # Initial run saves checkpoint at step 2.
    first_saver = InMemorySaver()
    first_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        data_loader,
        self.test_dir,
        duration=2,
        online_metrics_saver=first_saver,
    )
    first_trainer.run_training()
    first_steps = [s for s, _ in first_saver.metrics]
    self.assertIn(0, first_steps)
    self.assertIn(2, first_steps)

    # Resume from step 2 to step 4 with cadence=2.
    resumed_saver = InMemorySaver()
    resumed_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        data_loader,
        self.test_dir,
        duration=4,
        online_metrics_saver=resumed_saver,
        evaluate_on_restore=evaluate_on_restore,
    )
    resumed_trainer.run_training()
    resumed_steps = [s for s, _ in resumed_saver.metrics]
    if evaluate_on_restore:
      self.assertIn(2, resumed_steps)
    else:
      self.assertNotIn(2, resumed_steps)
    self.assertIn(3, resumed_steps)
    self.assertIn(4, resumed_steps)

  def test_trainer_logs_metrics_to_wandb(self):
    _skip_without_wandb(self)
    self.enter_context(
        mock.patch.dict(
            os.environ, {'WANDB_MODE': 'offline', 'WANDB_SILENT': 'true'}
        )
    )
    _, all_data = self.create_model_and_data(multiscale=False)
    rollout_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        self._create_data_loader(all_data),
        self.test_dir,
        online_metrics_saver=wandb_tracking.WandbMetricsSaver(),
    )
    with wandb_tracking.start_wandb_run(
        fdl.Config(_make_coupled_model),
        self.test_dir,
        entity='entity',
        project='project',
        name='name',
    ) as run:
      rollout_trainer.run_training()
      self.assertEqual(run.summary[wandb_tracking.WANDB_STEP_KEY], 2)
      logged = set(run.summary.keys())
    self.assertTrue(any(key.startswith('train/') for key in logged))
    self.assertTrue(any(key.startswith('eval/') for key in logged))

  @parameterized.named_parameters(
      dict(testcase_name='nested', nested=True),
      dict(testcase_name='flattened', nested=False),
  )
  def test_debug_terms_are_recorded_for_each_loss_term(self, nested: bool):
    _, all_data = self.create_model_and_data(multiscale=False)
    aggregator = aggregation.Aggregator(
        dims_to_reduce=('ensemble', 'batch', 'k'), weight_by=[]
    )
    # Both terms return debug terms of the same names.
    loss = evaluators.Evaluator(
        metrics={
            'crps': probabilistic_losses.CRPS(),
            'pseudo_huber': probabilistic_losses.CRPS(delta=1.0),
        },
        aggregators=aggregator,
    )
    if nested:
      loss = evaluators.NestedEvaluators(evaluators={'slow': loss})
      dataset_prefix, variable = 'slow_', 'x'
    else:
      loss = evaluators.FlattenedEvaluator(loss)
      dataset_prefix, variable = '', 'slow.x'
    metrics_saver = InMemorySaver()
    rollout_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        self._create_data_loader(all_data),
        self.test_dir,
        online_metrics_saver=metrics_saver,
        loss=loss,
    )
    rollout_trainer.run_training()

    _, online_metrics = metrics_saver.metrics[0]
    # The loss is recorded for the train stage (`loss`) and the `eval` schema.
    expected_keys = []
    for schema in ('loss', 'eval'):
      for term in ('crps', 'pseudo_huber'):
        group = f'{schema}_{dataset_prefix}{term}'
        expected_keys.append(f'{group}/relative_crps_{variable}')
        expected_keys.append(f'{group}/spread_skill_ratio_{variable}')
    self.assertContainsSubset(expected_keys, online_metrics.train)
    self.assertContainsSubset(expected_keys, online_metrics.eval)

  @parameterized.named_parameters(
      dict(
          testcase_name='default',
          include_initial_loss=False,
          use_data_loading_callback=False,
      ),
      dict(
          testcase_name='with_initial_loss',
          include_initial_loss=True,
          use_data_loading_callback=False,
      ),
      dict(
          testcase_name='with_callback',
          include_initial_loss=False,
          use_data_loading_callback=True,
      ),
  )
  def test_trainer_multi_slice_init(
      self, include_initial_loss: bool, use_data_loading_callback: bool
  ):
    _, all_data = self.create_model_and_data(multiscale=False)
    k = cx.LabeledAxis('k', np.arange(8))
    model = MultiSliceLorenz96(k_axis=k, dt=0.01, forcing=nnx.Param(10.0))
    queries_specs = self._create_queries_specs(model)
    data_loader = self._create_data_loader(all_data)
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k')
    )
    eval_metrics = evaluators.FlattenedEvaluator(eval_metrics)
    loss = evaluators.FlattenedEvaluator(loss)
    dt_slow = model.timestep * 4

    optimizer = optax.adam(1e-3)
    opt_config = trainer.OptimizationConfig(optimizer, ema_num_steps=10)

    # Timedeltas start at -dt_slow so assimilation receives [-dt_slow, 0].
    train_td = coordinates.TimeDelta(np.arange(-1, 3) * dt_slow)
    inputs_spec = _construct_spec(model.inputs_spec, train_td)
    dyn_spec = _construct_spec(model.dynamic_inputs_spec, train_td)
    train_stage = trainer.TrainStage(
        duration=2,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=dyn_spec,
        queries_spec=queries_specs,
        loss=loss,
        time_sample_offset=dt_slow,
        batch_size_per_device=1,
        shuffle_buffer_size=0,
        train_time_slice=None,
        eval_time_slice=None,
    )
    eval_td = coordinates.TimeDelta(np.arange(-1, 5) * dt_slow)
    eval_inputs_spec = _construct_spec(model.inputs_spec, eval_td)
    eval_dyn_spec = _construct_spec(model.dynamic_inputs_spec, eval_td)
    eval_schedule = trainer.EvalSchedule(
        stages=[
            trainer.EvalSchema(
                cadence=2,
                inputs_spec=eval_inputs_spec,
                dynamic_inputs_spec=eval_dyn_spec,
                queries_spec=queries_specs,
                metrics_evaluator=eval_metrics,
                loss_evaluator=loss,
                time_sample_offset=dt_slow,
                batch_size_per_device=1,
                num_batches=1,
                train_time_slice=None,
                eval_time_slice=None,
                name='eval',
            )
        ]
    )

    metrics_saver = InMemorySaver()
    rollout_trainer = trainer.RolloutTrainer(
        experiment_dir=self.test_dir,
        model=model,
        data_loader=data_loader,
        process_observations=transforms.Identity(),
        calibration_modules=None,
        train_schedule=trainer.TrainSchedule(stages=[train_stage]),
        eval_schedule=eval_schedule,
        optimization_config=opt_config,
        initial_checkpoint=None,
        checkpoint_config=trainer.CheckpointConfig(
            save_interval_steps=2,
            keep_every_n_steps=10,
            model_config_str='{}',
        ),
        auto_restart_config=trainer.AutoRestartConfig(),
        remat_config=trainer.RematConfig(),
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=metrics_saver,
        include_initial_loss=include_initial_loss,
        use_data_loading_callback=use_data_loading_callback,
    )
    rollout_trainer.run_training()
    self.assertTrue(metrics_saver.metrics)


def _skip_without_wandb(test_case):
  """Skips `test_case` with a warning if wandb is not installed."""
  if importlib.util.find_spec('wandb') is None:
    message = 'wandb is not installed; skipping W&B tracking tests.'
    warnings.warn(message)
    test_case.skipTest(message)


class DetachGradientsTest(parameterized.TestCase):
  """Tests periodic gradient detaching."""

  def setUp(self):
    super().setUp()
    self.test_dir = self.create_tempdir().full_path
    self.k_axis = cx.LabeledAxis('k', np.arange(8))
    helper = TrainerTest()
    _, self.all_data = helper.create_model_and_data(
        multiscale=False, add_fixed_point_obs_operator=True
    )

  def _make_model(self, model_cls=EncodedLorenz96, add_fixed_point=False):
    model = model_cls(
        k_axis=self.k_axis, dt=0.01, forcing=nnx.Param(jnp.array(10.0))
    )
    if add_fixed_point:
      sel_point = transforms.Sel({'k': 4})
      model.operators['fixed_point'] = (
          observation_operators.TransformObservationOperator(sel_point)
      )
    return model

  def _make_trainer(
      self,
      model,
      num_slow_steps: int,
      detach_gradients_every: np.timedelta64 | None = None,
      *,
      add_fixed_point: bool = False,
      include_initial_loss: bool = False,
      use_data_loading_callback: bool = False,
      remat_detached_chunks: bool | None = None,
  ):
    dt_slow = model.timestep * 4
    slow_td = coordinates.TimeDelta(
        np.arange(num_slow_steps + 1) * dt_slow
    )
    inputs_spec = _construct_spec(model.inputs_spec, slow_td)
    queries_spec = {'slow': {'x': data_specs.CoordSpec(self.k_axis)}}
    if add_fixed_point:
      fp_td = coordinates.TimeDelta(
          np.arange(num_slow_steps // 2 + 1) * (dt_slow * 2)
      )
      inputs_spec['fixed_point'] = {
          'x': cx.coords.compose(fp_td),
          'time': cx.coords.compose(fp_td),
      }
      queries_spec['fixed_point'] = {'x': data_specs.CoordSpec(cx.Scalar())}
    dyn_spec = _construct_spec(model.dynamic_inputs_spec, slow_td)

    aggregator = aggregation.Aggregator(
        dims_to_reduce=('ensemble', 'batch', 'k'),
        weight_by=[],
        scale_by=[scaling.LeadTimeScaler(base_squared_error_in_hours=1.0)],
        skip_missing=True,
    )
    loss_eval = evaluators.Evaluator(
        metrics={'crps': probabilistic_losses.CRPS()},
        aggregators=aggregator,
    )
    if add_fixed_point:
      fp_agg = aggregation.Aggregator(
          dims_to_reduce=('ensemble', 'batch'),
          weight_by=[],
          skip_missing=True,
      )
      fp_eval = evaluators.Evaluator(
          metrics={'crps': probabilistic_losses.CRPS()},
          aggregators=fp_agg,
      )
      loss = evaluators.NestedEvaluators(
          evaluators={'slow': loss_eval, 'fixed_point': fp_eval}
      )
    else:
      loss = evaluators.FlattenedEvaluator(loss_eval)

    time_sample_offset = dt_slow * 2 if add_fixed_point else dt_slow
    stage = trainer.TrainStage(
        duration=1,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=dyn_spec,
        queries_spec=queries_spec,
        loss=loss,
        time_sample_offset=time_sample_offset,
        batch_size_per_device=1,
        shuffle_buffer_size=0,
        train_time_slice=None,
        eval_time_slice=None,
        detach_gradients_every=detach_gradients_every,
    )
    eval_schema = trainer.EvalSchema(
        cadence=1,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=dyn_spec,
        queries_spec=queries_spec,
        metrics_evaluator=None,
        loss_evaluator=loss,
        time_sample_offset=time_sample_offset,
        batch_size_per_device=1,
        num_batches=0,
        train_time_slice=None,
        eval_time_slice=None,
        name='eval',
    )
    spmd_mesh = trainer.create_spmd_mesh(1, 1, 1, 1)
    all_data = (
        self.all_data if add_fixed_point else {'slow': self.all_data['slow']}
    )
    data_loader = data_loading.DataLoader(
        all_data=all_data,
        parallelism_mesh=trainer.create_training_mesh(
            spmd_mesh, {'horizontal': {}}
        ),
        loading_partition_schema='horizontal',
    )
    if remat_detached_chunks is None:
      remat_config = trainer.RematConfig()
    else:
      remat_config = trainer.RematConfig(
          remat_detached_chunks=remat_detached_chunks
      )
    return trainer.RolloutTrainer(
        experiment_dir=self.create_tempdir().full_path,
        model=model,
        data_loader=data_loader,
        process_observations=transforms.Identity(),
        calibration_modules=None,
        train_schedule=trainer.TrainSchedule(stages=[stage]),
        eval_schedule=trainer.EvalSchedule(stages=[eval_schema]),
        # SGD with lr=1 makes (before - after) equal the gradient.
        optimization_config=trainer.OptimizationConfig(
            optax.sgd(1.0), ema_num_steps=1
        ),
        initial_checkpoint=None,
        checkpoint_config=trainer.CheckpointConfig(
            save_interval_steps=1,
            keep_every_n_steps=1,
            model_config_str='{}',
        ),
        auto_restart_config=trainer.AutoRestartConfig(),
        remat_config=remat_config,
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=InMemorySaver(),
        include_initial_loss=include_initial_loss,
        use_data_loading_callback=use_data_loading_callback,
    )

  def _loss_and_gradient(self, model, num_slow_steps, detach_every, **kwargs):
    rollout_trainer = self._make_trainer(
        model, num_slow_steps, detach_every, **kwargs
    )
    _, _, state = rollout_trainer.initialize_experiment()
    train_iter, train_step, _ = rollout_trainer.build_train_and_eval_iterators(
        0
    )
    inputs, dynamic_data = next(train_iter)
    updated, loss = train_step(state, 0, inputs, dynamic_data)
    grad = jax.tree.map(
        lambda before, after: np.asarray(before - after),
        state.params,
        updated.params,
    )
    return float(loss), {
        jax.tree_util.keystr(path): leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(grad)
    }

  @parameterized.named_parameters(
      dict(
          testcase_name='existing_cadence_with_initial_loss',
          num_slow_steps=4,
          detach_slow_steps=1,
          include_initial_loss=True,
      ),
      dict(
          testcase_name='coarser_extra_cadence_with_callback',
          num_slow_steps=6,
          detach_slow_steps=2,
          use_data_loading_callback=True,
      ),
      dict(
          testcase_name='inner_cadence_with_coarser_outer_target',
          num_slow_steps=6,
          detach_slow_steps=1,
          add_fixed_point=True,
      ),
      dict(
          testcase_name='without_chunk_remat',
          num_slow_steps=6,
          detach_slow_steps=2,
          remat_detached_chunks=False,
      ),
  )
  def test_detach_gradients_matches_reference(
      self,
      num_slow_steps: int,
      detach_slow_steps: int,
      add_fixed_point: bool = False,
      **kwargs,
  ):
    model = self._make_model(EncodedLorenz96, add_fixed_point=add_fixed_point)
    dt_slow = model.timestep * 4
    loss, detached_grad = self._loss_and_gradient(
        model,
        num_slow_steps,
        dt_slow * detach_slow_steps,
        add_fixed_point=add_fixed_point,
        **kwargs,
    )
    ref_model = self._make_model(
        DetachingEncodedLorenz96, add_fixed_point=add_fixed_point
    )
    ref_model.detach_every_steps = 4 * detach_slow_steps
    ref_loss, ref_grad = self._loss_and_gradient(
        ref_model,
        num_slow_steps,
        None,
        add_fixed_point=add_fixed_point,
        **kwargs,
    )
    whole_model = self._make_model(
        EncodedLorenz96, add_fixed_point=add_fixed_point
    )
    _, whole_grad = self._loss_and_gradient(
        whole_model,
        num_slow_steps,
        None,
        add_fixed_point=add_fixed_point,
        **kwargs,
    )

    np.testing.assert_allclose(loss, ref_loss, rtol=1e-6)
    self.assertEqual(set(detached_grad), set(ref_grad))
    for path, expected in ref_grad.items():
      np.testing.assert_allclose(
          detached_grad[path], expected, rtol=1e-5, err_msg=path
      )
    # Chunk 0 still trains assimilate params, while truncation alters gradients.
    self.assertNotEqual(detached_grad["['encoder_scale'].value"], 0.0)
    forcing = "['forcing'].value"
    self.assertGreater(
        abs(detached_grad[forcing] - whole_grad[forcing]),
        1e-3 * abs(whole_grad[forcing]),
    )

  def test_detach_equal_to_rollout_matches_full_bptt(self):
    model = self._make_model()
    dt_slow = model.timestep * 4
    loss_detach, grad_detach = self._loss_and_gradient(model, 4, dt_slow * 4)
    loss_full, grad_full = self._loss_and_gradient(self._make_model(), 4, None)
    np.testing.assert_allclose(loss_detach, loss_full, rtol=1e-6)
    for path, expected in grad_full.items():
      np.testing.assert_allclose(
          grad_detach[path], expected, rtol=1e-6, err_msg=path
      )

  def test_remat_detached_chunks_applies_only_at_detach_level(self):
    orig_remat, orig_scan = nnx.remat, nnx.scan

    def rematted_scan_lengths(remat_detached_chunks):
      rematted = []
      lengths = []

      def record_remat(fn, *args, **kwargs):
        wrapped = orig_remat(fn, *args, **kwargs)
        rematted.append(wrapped)
        return wrapped

      def record_scan(fn, *args, **kwargs):
        if any(fn is r for r in rematted):
          lengths.append(kwargs['length'])
        return orig_scan(fn, *args, **kwargs)

      model = self._make_model()
      with (
          mock.patch.object(nnx, 'remat', side_effect=record_remat),
          mock.patch.object(nnx, 'scan', side_effect=record_scan),
      ):
        self._loss_and_gradient(
            model,
            num_slow_steps=6,
            detach_every=model.timestep * 8,
            remat_detached_chunks=remat_detached_chunks,
        )
      return lengths

    # nested_steps = (4, 2, 3); detach cadence (8 * dt) is level 2 (length 3).
    self.assertEqual(rematted_scan_lengths(None), [3])
    self.assertEmpty(rematted_scan_lengths(False))

  @parameterized.named_parameters(
      dict(
          testcase_name='smaller_than_timestep',
          fast_steps=0,
          expected_regex='must be at least model.timestep',
      ),
      dict(
          testcase_name='incongruent_with_targets',
          fast_steps=3,
          expected_regex='deltas are not congruent',
      ),
      dict(
          testcase_name='exceeds_rollout',
          fast_steps=32,
          expected_regex='deltas are not congruent',
      ),
  )
  def test_detach_gradients_validates_cadence(
      self, fast_steps: int, expected_regex: str
  ):
    model = self._make_model()
    detach_every = model.timestep * fast_steps
    with self.assertRaisesRegex(ValueError, expected_regex):
      self._make_trainer(
          model, num_slow_steps=4, detach_gradients_every=detach_every
      )


if __name__ == '__main__':
  absltest.main()
