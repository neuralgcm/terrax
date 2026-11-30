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

"""Data generation and training helpers for the Lorenz-96 tutorials.

These helpers package the training setup that the tutorials first build
explicitly, so that later tutorials can focus on what changes between
experiments: the model, the queries and the loss.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import tempfile

import coordax as cx
from fiddle.experimental import serialization
from flax import nnx
import jax
import numpy as np
import optax
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import transforms
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_metrics
from terrax.toy_model_examples import lorenz96
from terrax.toy_model_examples import lorenz96_configurations
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import trainer
import xarray

DataCoords = dict[str, dict[str, cx.Coordinate]]

START_TIME = np.datetime64('2000-01-01')


def simulate_dataset(
    model: lorenz96.Lorenz96WithTwoScales | None = None,
    *,
    steps: int = 3000,
    timedelta: np.timedelta64 = np.timedelta64(6, 'h'),
    seed: int = 0,
    burn_in_steps: int = 400,
    start_time: np.datetime64 = START_TIME,
) -> dict[str, xarray.Dataset]:
  """Simulates a two-scale Lorenz-96 trajectory sampled every `timedelta`.

  Args:
    model: Two-scale model to simulate, defaults to `two_scale_truth()` config.
    steps: Number of samples to return.
    timedelta: Spacing between samples.
    seed: Seed of the random initial condition.
    burn_in_steps: Samples discarded before the first returned sample.
    start_time: Time stamp of the first returned sample.

  Returns:
    `{'slow': dataset with x(time, k), 'fast': dataset with y(time, k, j)}`.
  """
  if model is None:
    model = lorenz96_configurations.two_scale_truth()
  inference_model = api.InferenceModel.from_model_api(model)
  k, j = model.k_axis, model.j_axis
  kj = cx.coords.compose(k, j)
  # Samples are taken after each step, so the clock starts one step earlier.
  t0 = start_time - (burn_in_steps + 1) * timedelta
  inputs = lorenz96.generate_random_state(k, j, jax.random.key(seed), time=t0)
  state = inference_model.assimilate(inputs)
  state, _ = api.unroll_from_advance(  # `timedelta` and `steps` are static.
      inference_model,
      state,
      {'slow': {'x': k}},
      timedelta=timedelta,
      steps=burn_in_steps,
  )
  queries = {
      'slow': {'x': k, 'time': cx.Scalar()},
      'fast': {'y': kj, 'time': cx.Scalar()},
  }
  _, trajectory = api.unroll_from_advance(
      inference_model, state, queries, timedelta=timedelta, steps=steps
  )
  return xarray_utils.ensure_time_axis(xarray_utils.to_xarray(trajectory))


def eval_metrics(
    keys: Sequence[str] = ('slow',),
    reduce_dims: Sequence[str] = ('ensemble', 'batch', 'k', 'j'),
) -> evaluators.NestedEvaluators:
  """Ensemble-mean RMSE and CRPS evaluated in training for datasets `keys`.

  Args:
    keys: Dataset keys to evaluate metrics on.
    reduce_dims: Dimensions averaged over when present; `timedelta` is averaged
      by the trainer, which processes one lead time at a time.

  Returns:
    Nested evaluator computing unbiased ensemble-mean RMSE and CRPS.
  """
  evaluator = evaluators.Evaluator(
      metrics={
          'rmse': probabilistic_metrics.UnbiasedEnsembleMeanRMSE(),
          'crps': probabilistic_metrics.CRPS(),
      },
      aggregators=aggregation.Aggregator(dims_to_reduce=tuple(reduce_dims)),
  )
  return evaluators.NestedEvaluators({key: evaluator for key in keys})


def rollout_inputs_spec(
    init_inputs_spec: DataCoords,
    queries_spec: DataCoords,
    rollout_steps: int,
    timedelta: np.timedelta64,
) -> DataCoords:
  """Spec of the data needed for a training rollout.

  Each sample covers the initial condition and `rollout_steps` target times for
  both `init_inputs_spec` (variables assimilated by the model) and
  `queries_spec` (variables queried and scored).

  Args:
    init_inputs_spec: Coordinates of variables supplied to `model.assimilate`,
      keyed by dataset and name, e.g. `{'slow': {'x': k, 'time': cx.Scalar()}}`.
    queries_spec: Coordinates of variables queried from `model.observe` and
      scored, keyed by dataset and name, e.g. `{'fast': {'y': kj}}`.
    rollout_steps: Number of model steps in the rollout.
    timedelta: Model time step.

  Returns:
    Nested dictionary of coordinates with a leading `timedelta` axis.
  """
  lead_times = coordinates.TimeDelta(np.arange(rollout_steps + 1) * timedelta)
  with_lead_times = lambda c: cx.coords.compose(lead_times, c)
  spec: DataCoords = {
      key: {name: with_lead_times(c) for name, c in coords.items()}
      for key, coords in init_inputs_spec.items()
  }
  for key, coords in queries_spec.items():
    existing = spec.setdefault(key, {})
    for name, coord in coords.items():
      target_coord = with_lead_times(coord)
      if name in existing and existing[name] != target_coord:
        raise ValueError(
            f'Conflicting coordinates for {key!r}/{name!r}: '
            f'{existing[name]} vs {target_coord}.'
        )
      existing[name] = target_coord
  return spec


@dataclasses.dataclass
class InMemoryMetricsSaver(trainer.OnlineMetricsSaver):
  """Keeps online metrics in memory, see `to_dataframe`."""

  records: list[tuple[int, trainer.OnlineEvalMetrics]] = dataclasses.field(
      default_factory=list
  )

  def save(self, step: int, online_metrics: trainer.OnlineEvalMetrics) -> None:
    self.records.append((step, online_metrics))

  def to_dataframe(self) -> pd.DataFrame:
    """Returns metrics as a long table with step, split, metric and value."""
    rows = []
    for step, metrics in self.records:
      for split in ('train', 'eval', 'eval_ema'):
        for metric, value in getattr(metrics, split).items():
          rows.append(dict(step=step, split=split, metric=metric, value=value))
    return pd.DataFrame(rows)


def make_trainer(
    model: api.Model,
    data: dict[str, xarray.Dataset],
    *,
    init_inputs_spec: DataCoords,
    queries_spec: DataCoords,
    loss: evaluators.NestedEvaluators,
    metrics: evaluators.NestedEvaluators | None = None,
    stage_steps: Sequence[int] = (1000, 1000),
    rollout_steps: Sequence[int] = (1, 3),
    eval_rollout_steps: int = 20,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    ensemble_size: int = 2,
    eval_every: int = 250,
    eval_batches: int = 8,
    train_fraction: float = 0.8,
    calibration_modules: (
        Sequence[model_calibrators.ModelCalibrator] | None
    ) = None,
    trainable_parameters_filter: nnx.filterlib.Filter = nnx.Param,
    experiment_dir: str | None = None,
) -> trainer.RolloutTrainer:
  """Builds a `RolloutTrainer` with a multi-stage rollout schedule.

  Args:
    model: Model to train.
    data: Datasets indexed by `time`, keyed by dataset name.
    init_inputs_spec: Coordinates of the variables supplied to
      `model.assimilate`, keyed by dataset and name, e.g.
      `{'slow': {'x': k, 'time': cx.Scalar()}}`.
    queries_spec: Coordinates of the variables queried from `model.observe` and
      scored, keyed by dataset and name, e.g. `{'slow': {'x': k}}`.
    loss: Loss evaluator covering all datasets in `queries_spec`.
    metrics: Metrics evaluated every `eval_every` steps, defaults to
      `eval_metrics(tuple(queries_spec))`.
    stage_steps: Number of optimization steps in each training stage.
    rollout_steps: Length of training rollouts in each stage.
    eval_rollout_steps: Length of evaluation rollouts.
    batch_size: Number of initial conditions per optimization step.
    learning_rate: Adam learning rate.
    ensemble_size: Number of ensemble members per initial condition.
    eval_every: Cadence of evaluations and checkpoints in steps.
    eval_batches: Number of batches averaged in each evaluation.
    train_fraction: Fraction of the time axis used for training.
    calibration_modules: Optional model calibrators run before training.
    trainable_parameters_filter: Selects the parameters that are optimized.
    experiment_dir: Directory for training checkpoints, a temporary directory by
      default.

  Returns:
    A configured `trainer.RolloutTrainer`; call `run_training()` to train.
  """
  timedelta = model.timestep
  if metrics is None:
    metrics = eval_metrics(tuple(queries_spec))
  trainer_queries_spec: data_specs.QueriesSpec = {
      key: dict(coords) for key, coords in queries_spec.items()
  }
  # Lorenz-96 models have no dynamic inputs (forcings) in these tutorials.
  dynamic_inputs_spec: trainer.DataSpec = {}
  times = min((ds['time'].values for ds in data.values()), key=len)
  split = times[int(train_fraction * len(times))]
  shared = dict(
      dynamic_inputs_spec=dynamic_inputs_spec,
      queries_spec=trainer_queries_spec,
      time_sample_offset=timedelta,
      batch_size_per_device=batch_size,
      train_time_slice=(str(times[0]), str(split - timedelta)),
      eval_time_slice=(str(split), str(times[-1])),
  )
  stages = [
      trainer.TrainStage(
          duration=duration,
          inputs_spec=rollout_inputs_spec(
              init_inputs_spec, queries_spec, steps, timedelta
          ),
          loss=loss,
          **shared,
      )
      for duration, steps in zip(stage_steps, rollout_steps, strict=True)
  ]
  eval_stage = trainer.EvalSchema(
      cadence=eval_every,
      inputs_spec=rollout_inputs_spec(
          init_inputs_spec, queries_spec, eval_rollout_steps, timedelta
      ),
      metrics_evaluator=metrics,
      num_batches=eval_batches,
      name='eval',
      **shared,
  )
  if model.fiddle_config is None:
    model_config_str = '{}'
  else:
    model_config_str = serialization.dump_json(model.fiddle_config)
  return trainer.RolloutTrainer(
      experiment_dir=experiment_dir or tempfile.mkdtemp(),
      model=model,
      data_loader=data_loading.DataLoader(all_data=data),
      process_observations=transforms.Identity(),
      calibration_modules=calibration_modules,
      train_schedule=trainer.TrainSchedule(stages=stages),
      eval_schedule=trainer.EvalSchedule(stages=[eval_stage]),
      optimization_config=trainer.OptimizationConfig(
          optax.adam(learning_rate), ema_num_steps=100
      ),
      initial_checkpoint=None,
      checkpoint_config=trainer.CheckpointConfig(
          save_interval_steps=eval_every,
          keep_every_n_steps=sum(stage_steps),
          model_config_str=model_config_str,
      ),
      auto_restart_config=trainer.AutoRestartConfig(),
      remat_config=trainer.RematConfig(),
      ensemble_axis=cx.SizedAxis('ensemble', ensemble_size),
      online_metrics_saver=InMemoryMetricsSaver(),
      trainable_parameters_filter=trainable_parameters_filter,
  )
