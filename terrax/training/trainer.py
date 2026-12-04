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
# pylint: disable=line-too-long
"""Trainer logic for rollout experiment."""

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import json
import logging
import math
import operator
import os.path
import secrets
import tempfile
from typing import Any, NamedTuple, TypeAlias

import coordax as cx
from etils import epath
import fiddle as fdl
from fiddle import daglish
from fiddle import printing
from flax import nnx
import jax
from jax import checkpoint_policies as cp  # pylint: disable=g-importing-member
from jax.ad_checkpoint import checkpoint_name  # pylint: disable=g-importing-member
from jax.experimental import compute_on
from jax.experimental import multihost_utils
import jax.sharding
import numpy as np
import optax
import orbax.checkpoint as ocp
from orbax.checkpoint import checkpoint_managers as ocp_managers
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import pytree_utils
from terrax.core import scan_utils
from terrax.core import typing
from terrax.inference import streaming
from terrax.inference import timing
from terrax.metrics import aggregation
from terrax.metrics import base as metrics_base
from terrax.metrics import evaluators
from terrax.training import checkpointing
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import train_utils
import tqdm
import wandb


# pylint: disable=logging-fstring-interpolation

Params: TypeAlias = typing.Pytree
PyTree: TypeAlias = typing.Pytree

EvaluatorLike: TypeAlias = (
    evaluators.Evaluator
    | evaluators.FlattenedEvaluator
    | evaluators.NestedEvaluators
)

DataSpec: TypeAlias = dict[str, dict[str, cx.Coordinate]]
NestedAggStates: TypeAlias = tuple[aggregation.AggregationState | None, ...]

TrainEvalIteratorTuple = tuple[
    Any,
    train_utils.TrainStepFunction,
    list[tuple[int, Callable[..., Any]]],
]


def is_coordinator() -> bool:
  """Returns `True` on the coordinator host, otherwise `False`."""
  return jax.process_index() == 0


def create_spmd_mesh(
    ensemble_shards: int,
    z_shards: int,
    x_shards: int,
    y_shards: int,
) -> jax.sharding.Mesh:
  """Creates JAX sharding mesh used for training."""
  global_batch = jax.device_count() // (
      ensemble_shards * z_shards * x_shards * y_shards
  )
  if global_batch == 0:
    raise ValueError(
        f'{jax.device_count()=} is insufficient for '
        f'{ensemble_shards=} {z_shards=} {x_shards=} {y_shards=}'
    )
  return train_utils.create_spmd_mesh({
      'batch': global_batch,
      'ensemble': ensemble_shards,
      'z': z_shards,
      'x': x_shards,
      'y': y_shards,
  })


def create_training_mesh(
    spmd_mesh: jax.sharding.Mesh, base_field_partitions: dict[str, Any]
) -> parallelism.Mesh:
  """Creates parallel mesh with batch and ensemble sharding for training."""
  field_partitions = {
      k: v | {'ensemble': 'ensemble', 'batch': 'batch'}
      for k, v in base_field_partitions.items()
  }
  return parallelism.Mesh(
      spmd_mesh=spmd_mesh, field_partitions=field_partitions
  )


def _run_evaluator(evaluator, prediction, target):
  """Helper to run evaluation on the host."""
  # TODO(dkochkov): Consider evaluator default behavior with no targets.
  if not prediction and not target:
    return {}
  return evaluator.evaluate(prediction, target)


def _combine_agg_states(agg_states, new_aggregations):
  """Helper to combine aggregation states."""
  agg_states = jax.tree.map(
      operator.add,
      agg_states,
      new_aggregations,
      is_leaf=lambda x: isinstance(x, aggregation.AggregationState),
  )
  return agg_states


def _merge_agg_states(
    agg_states_a: dict[str, dict[str, aggregation.AggregationState]],
    agg_states_b: dict[str, dict[str, aggregation.AggregationState]],
) -> dict[str, dict[str, aggregation.AggregationState]]:
  """Helper to merge aggregation states."""
  flat_a, empty_keys_a = pytree_utils.flatten_dict(agg_states_a)
  flat_b, empty_keys_b = pytree_utils.flatten_dict(agg_states_b)
  all_keys = set(flat_a.keys()) | set(flat_b.keys())
  combined_flat = {
      k: (
          flat_a.get(k, aggregation.AggregationState.empty())
          + flat_b.get(k, aggregation.AggregationState.empty())
      )
      for k in sorted(all_keys)
  }
  empty_keys = tuple(sorted(set(empty_keys_a + empty_keys_b)))
  return pytree_utils.unflatten_dict(combined_flat, empty_keys)


def _on_host[T: Callable[..., Any]](fn: T) -> T:
  """Wraps `fn` to run on host."""

  @functools.wraps(fn)
  def _fn(*args, **kwargs):
    return compute_on.compute_on(
        lambda *a: fn(*a, **kwargs),
        compute_type='device_host',
        out_memory_spaces=jax.memory.Space.Device,
    )(*args)

  return _fn  # pyrefly: ignore[bad-return]


def _maybe_on_host[T: Callable[..., Any]](fn: T, compute_on_host: bool) -> T:
  if compute_on_host:
    return _on_host(fn)
  return fn


def _is_coord(x: Any) -> bool:
  """Returns True if x is a coordinate."""
  return isinstance(x, cx.Coordinate)


def _remove_timedelta(c: cx.Coordinate | data_specs.CoordSpec) -> cx.Coordinate:
  """Removes TimeDelta axes from a concrete coordinate."""
  # Coordinates in training queries are concrete after
  # `_construct_full_queries_spec` replaces them with those of the inputs.
  assert cx.is_coord(c), c
  return cx.coords.compose(
      *[ax for ax in c.axes if not isinstance(ax, coordinates.TimeDelta)]
  )


def _validate_initial_loss_inputs(
    inputs_spec: DataSpec, queries_spec: data_specs.QueriesSpec
) -> None:
  """Raises if queried variables in `inputs_spec` have no timedelta=0 entry.

  With `include_initial_loss=True` the model state after assimilation is scored
  against t=0 data, see `_compute_initial_observation_agg_states`. This requires
  a t=0 entry for every variable that is used as a target or inserted into
  queries.

  Args:
    inputs_spec: Inputs spec of a train or eval stage.
    queries_spec: Standardized queries spec of the same stage.
  """
  t0 = np.timedelta64(0, 's')
  query_data_spec = data_loading.select_query_data(inputs_spec, queries_spec)
  missing = []
  for data_key, variables in query_data_spec.items():
    for var_name, coord in variables.items():
      timedelta = cx.coords.extract(coord, coordinates.TimeDelta)
      if t0 not in timedelta.deltas:  # pyrefly: ignore[missing-attribute]
        missing.append(f'{data_key}/{var_name}')
  if missing:
    raise ValueError(
        'include_initial_loss=True requires a timedelta=0 entry in inputs_spec'
        f' for all variables used in queries, but {missing} have none.'
    )


def _drop_empty_agg_state(
    in_dict: dict[str, aggregation.AggregationState],
) -> dict[str, aggregation.AggregationState]:
  """Drops empty aggregation state entries from a dicts."""
  return {k: v for k, v in in_dict.items() if jax.tree.leaves(v)}


def _untag_positional(inputs: PyTree, axis: cx.Coordinate) -> PyTree:
  """Untags `axis` from fields in `inputs` even if they have positional axes."""
  # TODO(dkochkov): Consider supporting untag on Fields with positional axes.

  def _untag(f: cx.Field) -> cx.Field:
    tmp_axes = []
    for _ in f.positional_shape:
      name = cx.new_axis_name(f, set(tmp_axes))
      tmp_axes.append(name)
    f = f.tag(*tmp_axes)
    f = f.untag(axis, *tmp_axes)
    return f

  return jax.tree.map(_untag, inputs, is_leaf=cx.is_field)


def _prepare_inputs_and_targets(
    inputs: PyTree,
    model_dt: np.timedelta64,
    retrieve_fns: tuple[Callable[[int], PyTree], ...] | None,
    queries_spec: data_specs.QueriesSpec,
    batch_axis: cx.SizedAxis,
) -> tuple[PyTree, PyTree | None]:
  """Prepares initial slice and targets for training/eval step."""
  if retrieve_fns is not None:
    init_slice = inputs
    rollout_data = None
  else:
    init_slice = data_loading.sel_init_fields(inputs)
    # Select targets starting from t > 0
    rollout_inputs = data_loading.sel_target_fields(inputs)
    # rollout inputs might contain fields that are only used for initialization,
    # so we keep only targets and fields inserted into queries.
    rollout_data = data_loading.select_query_data(rollout_inputs, queries_spec)
    # We use already computed scan_steps and specs here since loaded targets
    # might contain a single timedelta value which is not sufficient to
    # resolve the number of steps.
    rollout_data = scan_utils.nest_data_for_scans(
        rollout_data, model_dt, ref_t0=np.timedelta64(0, 's')
    )
    rollout_data = _untag_positional(rollout_data, batch_axis)
  return init_slice, rollout_data


def _compute_aggregation(
    step_idx: int,
    model: api.Model,
    current_agg_states: tuple[aggregation.AggregationState | None, ...],
    evaluator_slices: tuple[evaluators.Evaluator | None, ...],
    loaded_targets_slice: PyTree | None,
    retrieve_fn: Callable[[int], PyTree] | None,
    query_spec: data_specs.QueriesSpec,
    observe_fn: Callable[..., PyTree],
    process_fn: Callable[..., PyTree],
    process_obs: Any,
    run_evaluator_fn: Callable[..., aggregation.AggregationState],
    combine_agg_states_fn: Callable[..., aggregation.AggregationState],
    training_mesh: parallelism.Mesh,
    batch_axis: cx.SizedAxis,
) -> tuple[aggregation.AggregationState | None, ...]:
  """Computes aggregation state update for one or more evaluators.

  This function computes the predictions from the model, retrieves the targets
  (either from pre-loaded slices or via a callback), computes the metrics using
  the provided evaluators, and updates the aggregation states.

  Args:
    step_idx: The step index representing number of model steps taken so far.
    model: The model to use for making predictions.
    current_agg_states: A tuple of aggregation states to update with
      contributions from predictions and targets. Aggregation states are
      expected to be matched with evaluators in `evaluator_slices`.
    evaluator_slices: A tuple of evaluators to compute aggregation state updates
      with. If entry is None, the corresponding update is skipped.
    loaded_targets_slice: A PyTree containing the targets for the current step.
    retrieve_fn: An optional callable that retrieves targets for a given step
      index. loaded_targets and retrieve_fn are mutually exclusive.
    query_spec: A specification for the model query for this evaluation.
    observe_fn: A function that generates observations from the model and query.
    process_fn: A callable that processes observations and targets.
    process_obs: A module or parameters used by `process_fn`.
    run_evaluator_fn: A callable that computes aggregations.
    combine_agg_states_fn: A callable that combines aggregation states.
    training_mesh: The parallelism mesh used for sharding constraints.
    batch_axis: The axis representing the batch dimension.

  Returns:
    A tuple of updated aggregation states, corresponding to the input
    `current_agg_states`.
  """
  if retrieve_fn is not None:
    targets_slice = retrieve_fn(step_idx)
  else:
    targets_slice = cx.tag(loaded_targets_slice, batch_axis)

  queries = data_specs.construct_query(targets_slice, query_spec)
  targets_only_slice = data_loading.select_targets(targets_slice, query_spec)
  prediction = process_fn(process_obs, observe_fn(model, queries))
  prediction = training_mesh.with_sharding_constraint(prediction, 'horizontal')
  target = process_fn(process_obs, targets_only_slice)
  target = training_mesh.with_sharding_constraint(target, 'horizontal')

  new_agg_states = []
  for current_agg_state, evaluator in zip(current_agg_states, evaluator_slices):
    if evaluator is None:
      new_agg_states.append(None)
      continue

    agg_update = run_evaluator_fn(evaluator, prediction, target)
    updated_agg_state = combine_agg_states_fn(current_agg_state, agg_update)
    new_agg_states.append(updated_agg_state)

  return tuple(new_agg_states)


def create_nested_evaluators(
    evaluator: EvaluatorLike,
    nested_targets_specs: tuple[DataSpec, ...],
    dt: np.timedelta64,
) -> tuple[EvaluatorLike, ...]:
  """Creates a tuple of evaluators with temporal context for nested scans.

  To support calculation of "timedelta"-dependent scaling or weighting,
  evaluators must be provided with context fields that have positional shapes
  compatible with the nested scans used to calculate statistics. This function
  creates "timedelta" and "times" context fields for each scan level defined via
  `nested_targets_specs` and return a evaluators with context fields for each.

  Args:
    evaluator: Evaluator for which to create nested evaluators with context.
    nested_targets_specs: Targets specs for each scan level from inner to outer.
    dt: Model timestep that will be used as most inner step.

  Returns:
    Tuple of nested evaluators with "timedelta" and "times" context fields.
  """
  extract_td = lambda c: cx.coords.extract(c, coordinates.TimeDelta)
  timedelta_replica_name = 'timedelta_replica'

  def _swap_replica(f: cx.Field) -> cx.Field:
    """Swaps dummy axis with TimeDelta."""
    if timedelta_replica_name in f.dims:
      dummy = f.axes[timedelta_replica_name]
      td = coordinates.TimeDelta(dummy.ticks)  # pyrefly: ignore[missing-attribute]
      return cx.field(f.data, cx.coords.replace_axes(f.coordinate, dummy, td))
    return f

  nested_prediction_specs = data_loading.sel_target_timedeltas(
      nested_targets_specs  # TODO(dkochkov): This might not be needed if we pass target fields.
  )
  context_fields = {}
  for nest_level, prediction_spec in enumerate(nested_prediction_specs):
    timedeltas = jax.tree.map(extract_td, prediction_spec, is_leaf=_is_coord)
    timedeltas = jax.tree.leaves(timedeltas, is_leaf=_is_coord)
    timedeltas = set(timedeltas)
    if len(timedeltas) > 1:
      raise ValueError(
          f'Timedeltas must be unique for each scan level, got {timedeltas=}'
      )
    if timedeltas:
      timedelta_coord = timedeltas.pop()
      timedeltas = timedelta_coord.fields['timedelta']
      # add suffix to avoid name collisions, will be removed below.
      context_data = {f'timedelta_{nest_level}': timedeltas}
      replica = cx.LabeledAxis(timedelta_replica_name, timedelta_coord.deltas)
      replicated_coord = cx.coords.compose(timedelta_coord, replica)
      # We retag and broadcast timedeltas. Retag moves replication along the
      # timedelta axis so that scan slices receieve full `timedeltas`.
      replica_timedeltas = timedeltas.untag(timedelta_coord).tag(replica)
      replicated_deltas = replica_timedeltas.broadcast_like(replicated_coord)
      context_data[f'times_{nest_level}'] = replicated_deltas
      context_fields |= context_data

  nested_context_fields = scan_utils.nest_data_for_scans(
      context_fields, dt=dt, ref_t0=np.timedelta64(0, 's')
  )
  nested_context_fields = tuple(
      {k.removesuffix(f'_{i}'): _swap_replica(v) for k, v in d.items()}  # pyrefly: ignore[bad-argument-type]
      for i, d in enumerate(nested_context_fields)
  )
  return tuple(
      evaluator.with_context(fields) for fields in nested_context_fields
  )


def _to_initial_context(
    context: dict[str, cx.Field],
) -> dict[str, cx.Field]:
  """Adjusts context fields for initial (t=0) evaluation."""
  new_context = dict(context)
  new_context['timedelta'] = cx.field(np.timedelta64(0, 's'))
  if 'times' in new_context:
    times = new_context['times']
    if times.positional_shape:
      new_context['times'] = cx.cmap(lambda x: x.reshape((-1,))[0])(times)
  return new_context


def create_initial_evaluators_from_nested(
    nested_evaluators: tuple[EvaluatorLike, ...],
) -> tuple[EvaluatorLike, ...]:
  """Creates evaluators for t=0 loss by updating context."""
  return tuple(
      ev.transform_context(_to_initial_context) for ev in nested_evaluators
  )


class EMAParamsTree(nnx.Module):
  """Captures the exponentially moving average values of a pytree."""

  def __init__(self, pytree: typing.Pytree, num_steps: int):
    # https://en.wikipedia.org/wiki/Moving_average#Relationship_between_SMA_and_EMA
    self.decay_rate = 1 - 2 / (num_steps + 1)
    self.pytree_ema = nnx.Param(pytree)

  def __call__(self, inputs):
    pytree_ema = jax.tree.map(
        lambda ema, x: self.decay_rate * ema + (1 - self.decay_rate) * x,
        self.pytree_ema.get_value(),
        inputs,
    )
    self.pytree_ema.set_value(pytree_ema)
    return pytree_ema


class ExperimentState(NamedTuple):
  """Pytree compatible experiment state for use with JIT-compiled functions.

  Attributes:
    opt_state: State of the Optax optimizer.
    params: Trainable model parameters (`nnx.Param` variables matching
      `RolloutTrainer.trainable_parameters_filter`) optimized by the optimizer.
    ema_params: Exponential moving average of `params`.
    non_params: Persistent model variables not optimized by the optimizer,
      including frozen `nnx.Param`s, normalization statistics, and static
      fields such as orography and land/sea masks.
  """

  opt_state: PyTree
  params: nnx.State
  ema_params: nnx.State
  non_params: nnx.State


def _split_all_params(
    params: nnx.State, non_params: nnx.State
) -> tuple[nnx.State, nnx.State]:
  """Splits `(params, non_params)` into all `nnx.Param`s and other state."""
  return nnx.split_state(nnx.merge_state(params, non_params), nnx.Param, ...)


@dataclasses.dataclass(frozen=True)
class AutoRestart:
  """Status of the auto-restart process after encountering NaN loss."""

  iteration: int = 0
  began_at: int | None = None


@dataclasses.dataclass
class OnlineEvalMetrics:
  train: dict[str, float] = dataclasses.field(default_factory=dict)
  eval: dict[str, float] = dataclasses.field(default_factory=dict)
  eval_ema: dict[str, float] = dataclasses.field(default_factory=dict)
  seconds_per_evaluation: float | None = None
  seconds_per_train_step: float | None = None


class OnlineMetricsSaver(abc.ABC):
  """Abstract base class for saving online metrics."""

  @abc.abstractmethod
  def save(self, step: int, online_metrics: OnlineEvalMetrics) -> None:
    pass


@dataclasses.dataclass
class JsonMetricsSaver(OnlineMetricsSaver):
  """Saves online metrics to JSON files."""

  metrics_dir: str

  def save(self, step: int, online_metrics: OnlineEvalMetrics) -> None:
    online_metrics_dict = dataclasses.asdict(online_metrics)
    output_dir = epath.Path(self.metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'metrics_{step:06d}.json'
    output_path.write_text(json.dumps(online_metrics_dict, indent=4))


# Tracking training runs on Weights & Biases (wandb).
#
# `WandbMetricsSaver` logs the trainer's online metrics to the active wandb
# run, which `start_wandb_run` starts, or resumes, with the trainer's config.
# Each experiment directory keeps its wandb run's id, so a run relaunched into
# its directory continues the same wandb run as it resumes from its
# checkpoint. Metrics are plotted against the trainer's step, logged as
# `WANDB_STEP_KEY`, rather than wandb's own step, so a step logged twice (a run
# resumed from an earlier checkpoint than its last evaluation, or rolled back
# after a NaN loss) is kept as a second point rather than dropped.

# the trainer's step, which every logged metric is plotted against
WANDB_STEP_KEY = 'trainer/step'
# the file in an experiment directory that keeps its wandb run's id
WANDB_RUN_ID_FILE = 'wandb_run_id'
# the file in the wandb run that keeps the trainer's whole fiddle config
WANDB_FIDDLE_CONFIG_FILE = 'fiddle_config.txt'
# the keys of the run's config that `start_wandb_run` fills itself
_WANDB_RESERVED_CONFIG_KEYS = ('experiment_dir', 'trainer')

_WANDB_PRIMITIVES = (bool, int, float, str, type(None))


@dataclasses.dataclass
class WandbMetricsSaver(OnlineMetricsSaver):
  """Logs the trainer's online metrics to the active wandb run.

  Each of the trainer's splits is logged under its own prefix (`train/`,
  `eval/`, `eval_ema/`), its timings under `timing/` when the trainer gives
  them, and the step as `WANDB_STEP_KEY`. The trainer saves on its coordinator
  process only, where the run should be started (`start_wandb_run`).

  Attributes:
    json_metrics_saver: a saver of the same metrics to JSON files, for
      scripts that read them, or None to log to wandb only.
  """

  json_metrics_saver: JsonMetricsSaver | None = None

  def __post_init__(self):
    if self.json_metrics_saver and not self.json_metrics_saver.metrics_dir:
      raise ValueError(
          'the JSON metrics saver has no directory: give it a metrics_dir, or'
          ' leave json_metrics_saver as None to log to wandb only'
      )

  def save(self, step: int, online_metrics: OnlineEvalMetrics) -> None:
    """Logs `online_metrics` at the trainer's `step`, and saves them as JSON.

    Raises:
      RuntimeError: no wandb run is active.
    """
    if wandb.run is None:
      raise RuntimeError(
          'no wandb run is active to log the metrics to: start one on the'
          ' coordinator process with `start_wandb_run` before'
          ' training'
      )
    wandb.run.log(_wandb_metrics_record(step, online_metrics))
    if self.json_metrics_saver:
      self.json_metrics_saver.save(step, online_metrics)


def _wandb_metrics_record(
    step: int, online_metrics: OnlineEvalMetrics
) -> dict[str, float]:
  """The metrics at `step`, keyed as `WandbMetricsSaver` logs them."""
  record = {WANDB_STEP_KEY: step}
  for split in ('train', 'eval', 'eval_ema'):
    for key, value in getattr(online_metrics, split).items():
      record[f'{split}/{key}'] = value
  for timing in ('seconds_per_evaluation', 'seconds_per_train_step'):
    value = getattr(online_metrics, timing)
    if value is not None:
      record[f'timing/{timing}'] = value
  return record


def wandb_config_record(config: fdl.Buildable) -> dict[str, Any]:
  """`config`'s settings, flattened to one entry per setting for wandb.

  Each sub-config shared by several parents (such as the model, which the
  data loader and every stage's specs may also hold) is recorded once, under
  the first path that reaches it. A tuple or list of plain values is kept
  whole, as a list; any other value that is not a plain number, string, bool
  or None is recorded as its `repr`.

  Args:
    config: the trainer's config.

  Returns:
    The settings keyed by their paths in `config`, such as
    `optimization_config.ema_num_steps`.
  """
  record = {}
  kept_whole = []
  # memoizing only the sub-configs, not plain values, which would otherwise
  # be recorded only at the first path to hold an equal value
  for value, path in daglish.iterate(config, memoize_internables=False):
    if any(path[: len(whole)] == whole for whole in kept_whole):
      continue
    key = daglish.path_str(path).removeprefix('.')
    if isinstance(value, _WANDB_PRIMITIVES):
      record[key] = value
    elif isinstance(value, (tuple, list)) and all(
        isinstance(item, _WANDB_PRIMITIVES) for item in value
    ):
      record[key] = list(value)
      kept_whole.append(path)
    elif not isinstance(value, (fdl.Buildable, tuple, list, Mapping)):
      record[key] = repr(value)
  return record


def wandb_directory(experiment_dir: str) -> str:
  """Where wandb keeps the local files of the run in `experiment_dir`.

  They are kept in the experiment directory if it is local, else in
  `WANDB_DIR`, else in a new temporary directory. An online run streams to
  wandb's server and needs no local files once it ends; an offline run's are
  its only copy until `wandb sync` uploads them, so a temporary directory is
  logged as a warning.
  """
  if '://' not in experiment_dir:
    return experiment_dir
  if os.environ.get('WANDB_DIR'):
    return os.environ['WANDB_DIR']
  temporary = tempfile.mkdtemp(prefix='wandb-')
  if os.environ.get('WANDB_MODE') in ('offline', 'dryrun'):
    logging.warning(
        'wandb keeps this offline run only in %s, a temporary directory:'
        ' upload it with `wandb sync` before the directory is removed, or set'
        ' WANDB_DIR to keep it elsewhere',
        temporary,
    )
  return temporary


def _wandb_run_id(experiment_dir: str) -> str:
  """The wandb run id kept in `experiment_dir`, written there if new."""
  path = epath.Path(experiment_dir) / WANDB_RUN_ID_FILE
  if path.exists():
    return path.read_text().strip()
  path.parent.mkdir(parents=True, exist_ok=True)
  # wandb's ids are lowercase letters and digits
  run_id = secrets.token_hex(8)
  path.write_text(run_id)
  return run_id


def _save_wandb_fiddle_config(run: wandb.Run, config: fdl.Buildable) -> None:
  """Saves `config`, as fiddle prints it, in the run's fiddle config file."""
  path = os.path.join(run.dir, WANDB_FIDDLE_CONFIG_FILE)
  with open(path, 'w') as file:
    file.write(printing.as_str_flattened(config))
  run.save(path, base_path=run.dir, policy='now')


def start_wandb_run(
    config: fdl.Buildable,
    experiment_dir: str,
    *,
    entity: str,
    project: str,
    name: str,
    extra_config: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
) -> wandb.Run:
  """Starts, or resumes, the wandb run of the training run in `experiment_dir`.

  Call it on the coordinator process only (`is_coordinator`), where
  the trainer saves its metrics, and use the run as a context manager around
  training, so that it ends marked failed if training raises.

  Args:
    config: the trainer's config, recorded as the run's `trainer` config
      (`wandb_config_record`) and whole, as fiddle prints it, in its
      `WANDB_FIDDLE_CONFIG_FILE`.
    experiment_dir: the training run's directory, which keeps the wandb run's
      id (`WANDB_RUN_ID_FILE`) and, if local, wandb's local files
      (`wandb_directory`).
    entity: the wandb user or team the run is logged to.
    project: the wandb project the run is logged to.
    name: the run's name on wandb.
    extra_config: more entries for the run's config, such as the state of the
      source the run runs; None for none. Its keys may not be those this
      function fills itself, `experiment_dir` and `trainer`.
    tags: the run's tags on wandb.

  Returns:
    The run, which logs against the trainer's step (`WANDB_STEP_KEY`).

  Raises:
    ValueError: `experiment_dir` is empty, or `extra_config` has a key this
      function fills itself.
  """
  if not experiment_dir:
    raise ValueError('the experiment directory is empty: give the run one')
  extra_config = dict(extra_config or {})
  reserved = sorted(set(extra_config) & set(_WANDB_RESERVED_CONFIG_KEYS))
  if reserved:
    raise ValueError(
        f'extra_config has the keys {reserved}, which start_wandb_run fills'
        ' itself: give those entries other names'
    )
  directory = wandb_directory(experiment_dir)
  os.makedirs(directory, exist_ok=True)
  run = wandb.init(
      entity=entity,
      project=project,
      name=name,
      id=_wandb_run_id(experiment_dir),
      resume='allow',
      dir=directory,
      tags=list(tags),
      config={
          'experiment_dir': experiment_dir,
          'trainer': wandb_config_record(config),
          **extra_config,
      },
  )
  run.define_metric(WANDB_STEP_KEY)
  run.define_metric('*', step_metric=WANDB_STEP_KEY)
  _save_wandb_fiddle_config(run, config)
  return run


def _merge_online_metrics(
    metrics_list: Sequence[OnlineEvalMetrics],
) -> OnlineEvalMetrics:
  """Merges a sequence of online metrics into a single OnlineEvalMetrics."""
  if not metrics_list:
    return OnlineEvalMetrics()

  merged_train = {}
  merged_eval = {}
  merged_eval_ema = {}
  total_eval_time = 0.0
  seconds_per_train_step = None

  for m in metrics_list:
    for k, v in m.train.items():
      if k in merged_train:
        raise ValueError(
            f'Metric key collision detected in train: {k}. '
            'Ensure EvalSchemas have unique names.'
        )
      merged_train[k] = v
    for k, v in m.eval.items():
      if k in merged_eval:
        raise ValueError(
            f'Metric key collision detected in eval: {k}. '
            'Ensure EvalSchemas have unique names.'
        )
      merged_eval[k] = v
    for k, v in m.eval_ema.items():
      if k in merged_eval_ema:
        raise ValueError(
            f'Metric key collision detected in eval_ema: {k}. '
            'Ensure EvalSchemas have unique names.'
        )
      merged_eval_ema[k] = v

    if m.seconds_per_evaluation is not None:
      total_eval_time += m.seconds_per_evaluation
    if m.seconds_per_train_step is not None:
      seconds_per_train_step = m.seconds_per_train_step

  return OnlineEvalMetrics(
      train=merged_train,
      eval=merged_eval,
      eval_ema=merged_eval_ema,
      seconds_per_evaluation=total_eval_time,
      seconds_per_train_step=seconds_per_train_step,
  )


def _standardize_queries_spec(
    queries_spec: data_specs.QueriesSpec,
    inputs_spec: DataSpec,
    *,
    wrap_field_in_query_as_auxiliary: bool,
) -> data_specs.QueriesSpec:
  """Validates `queries_spec` for training, rewrapping and resolving entries.

  Training scores the outputs of `observe` against data. Fields inserted into
  queries from data are supporting inputs, so by default they are rewrapped as
  `Auxiliary(FieldInQuerySpec(...))` and excluded from outputs. Otherwise
  `observe` returns them and they are scored against themselves, which adds
  zero loss and can serve as a sanity check.

  Optional entries are resolved once per stage: they are taken from data if
  `inputs_spec` includes them and are requested from the model otherwise, see
  `data_specs.ParsedQuerySpec.resolve_optional`. Such requests must be
  `Auxiliary`, since there is no data to score them against.

  Args:
    queries_spec: Queries spec of a training or evaluation stage.
    inputs_spec: Inputs spec of the same stage, i.e. the data that is loaded.
    wrap_field_in_query_as_auxiliary: Whether to wrap `FieldInQuerySpec`
      entries, including optional ones, in `typing.Auxiliary`.

  Returns:
    The validated queries spec with fields in queries rewrapped if requested
    and without `OptionalSpec` wrappers.

  Raises:
    ValueError: If `queries_spec` contains concrete `cx.Field` entries, or
      entries that are scored or taken from data but are not in `inputs_spec`.
  """
  standardized = {}
  for data_key, specs in queries_spec.items():
    standardized[data_key] = {}
    loaded_vars = inputs_spec.get(data_key, {})
    for var_name, spec in specs.items():
      parsed = data_specs.parse_query_spec(spec)
      value = parsed.value
      if cx.is_field(value):
        raise ValueError(
            'Concrete Field entries in queries specs are not supported in'
            f' training, got one for {data_key}/{var_name}. Use'
            ' FieldInQuerySpec to take it from data instead.'
        )
      if parsed.from_data and wrap_field_in_query_as_auxiliary:
        parsed = dataclasses.replace(parsed, auxiliary=True)
      is_loaded = var_name in loaded_vars
      if parsed.optional and parsed.is_output and not is_loaded:
        raise ValueError(
            f'Optional queries spec entry {data_key}/{var_name} is not in'
            ' inputs_spec, so it would be requested from the model and scored'
            ' without data. Wrap it in Auxiliary to use it only within'
            ' observe.'
        )
      parsed = parsed.resolve_optional(is_loaded)
      if (parsed.is_output or parsed.from_data) and not is_loaded:
        raise ValueError(
            f'Queries spec entry {data_key}/{var_name} is scored or taken from'
            ' data, but it is not in inputs_spec.'
        )
      standardized[data_key][var_name] = parsed.rewrap(value)
  return standardized


def _with_dataset_timedelta(
    coord: cx.Coordinate | data_specs.CoordSpec,
    dataset_inputs_spec: dict[str, cx.Coordinate],
) -> cx.Coordinate:
  """Returns `coord` with the `timedelta` axis of the data in its dataset.

  Nested scans observe each query entry at the lead times of its `timedelta`
  axis, which comes from the loaded data. Requests, i.e.
  `Auxiliary(Coordinate)` entries, are not loaded and have no such axis. This
  gives a request the `timedelta` of the data-backed entries of its dataset, so
  that it is observed in the same `observe` calls as them. For example,
  `Auxiliary(stations)` in a dataset whose targets are loaded at 6h, 12h and
  18h becomes `Auxiliary(compose(TimeDelta([6h, 12h, 18h]), stations))`.

  Args:
    coord: Coordinate or `CoordSpec` of the request.
    dataset_inputs_spec: Coordinates of the data-backed entries of the dataset
      of the request.

  Returns:
    The finalized `coord` with the `timedelta` axis of the dataset prepended.

  Raises:
    ValueError: If the dataset has no data-backed entries or if they do not
      share a single `timedelta` axis.
  """
  timedeltas = {
      cx.coords.extract(c, coordinates.TimeDelta)
      for c in dataset_inputs_spec.values()
  }
  if not timedeltas:
    raise ValueError(
        'Requests are observed alongside the data-backed entries of their'
        ' dataset, but the dataset has none.'
    )
  if len(timedeltas) > 1:
    raise ValueError(
        'Requests are observed at the lead times of the data-backed entries of'
        ' their dataset, which must share a single timedelta, got'
        f' {timedeltas}.'
    )
  timedelta = timedeltas.pop()
  return cx.coords.compose(timedelta, data_specs.finalize_spec(coord, None))


def _construct_full_queries_spec(
    inputs_spec: DataSpec,
    queries_spec: data_specs.QueriesSpec,
) -> data_specs.QueriesSpec:
  """Returns `queries_spec` with coordinates replaced by those of the inputs.

  Input coordinates include the `timedelta` axis, which determines at which
  level of nested scans each entry is observed. Wrappers of query entries are
  preserved. Requests, i.e. `Auxiliary(Coordinate)` entries, have no input
  coordinate and are observed alongside the data of their dataset, see
  `_with_dataset_timedelta`.

  Args:
    inputs_spec: Coordinates of the data for each queried variable.
    queries_spec: Queries spec whose entries are validated against and replaced
      by coordinates in `inputs_spec`.

  Returns:
    Queries spec with the coordinates of `inputs_spec`.
  """
  if not isinstance(queries_spec, dict):
    raise ValueError('queries must be a dictionary.')
  full_queries_spec = {}
  for source, specs in queries_spec.items():
    if specs:
      full_queries_spec[source] = {}
    for var_name, q_spec in specs.items():
      parsed = data_specs.parse_query_spec(q_spec)
      query_coord = parsed.value
      if cx.is_field(query_coord):
        raise ValueError(
            'Concrete Field entries in queries specs are not supported in'
            f' training, got one for {source}/{var_name}.'
        )
      if parsed.auxiliary and not parsed.from_data:
        try:
          full_coord = _with_dataset_timedelta(
              query_coord, inputs_spec.get(source, {})
          )
        except ValueError as e:
          e.add_note(f'Cannot place request {source}/{var_name} in scans.')
          raise
        full_queries_spec[source][var_name] = parsed.rewrap(full_coord)
        continue
      input_coord = inputs_spec[source][var_name]
      if isinstance(query_coord, data_specs.CoordSpec):
        try:
          query_coord.validate_compatible(_remove_timedelta(input_coord))
        except ValueError as e:
          e.add_note(f'Inconsistent query entry {source}/{var_name}.')
          raise
      elif not cx.contains_dims(input_coord, query_coord):
        raise ValueError(
            f'query entry {source}/{var_name} has inconsistent coordinates with'
            f' {input_coord=}.'
        )
      full_queries_spec[source][var_name] = parsed.rewrap(input_coord)
  return full_queries_spec


@dataclasses.dataclass(frozen=True)
class TrainStage:
  """Specifies a single stage of training."""

  duration: int  # Number of training steps to run this stage for.
  inputs_spec: DataSpec
  dynamic_inputs_spec: DataSpec
  queries_spec: data_specs.QueriesSpec
  loss: EvaluatorLike
  time_sample_offset: np.timedelta64
  train_time_slice: tuple[str, str] | list[tuple[str, str]] | None
  eval_time_slice: tuple[str, str] | list[tuple[str, str]] | None
  batch_size_per_device: int = 1
  shuffle_buffer_size: int = 0
  dataset_rng_seed: int = 0
  random_process_rng_seed: int = 0


@dataclasses.dataclass(frozen=True)
class TrainSchedule:
  """Specifies a sequence of training stages."""

  stages: Sequence[TrainStage]


@dataclasses.dataclass(frozen=True)
class EvalSchema:
  """Specifies a single evaluation run."""

  cadence: int  # how frequently to run this eval stage.
  inputs_spec: DataSpec
  dynamic_inputs_spec: DataSpec
  queries_spec: data_specs.QueriesSpec
  metrics_evaluator: EvaluatorLike | None
  batch_size_per_device: int
  num_batches: int
  time_sample_offset: np.timedelta64
  train_time_slice: tuple[str, str] | list[tuple[str, str]] | None
  eval_time_slice: tuple[str, str] | list[tuple[str, str]] | None
  loss_evaluator: EvaluatorLike | None = None
  ensemble_axis: cx.SizedAxis | None = None
  name: str = dataclasses.field(kw_only=True)


@dataclasses.dataclass(frozen=True)
class EvalSchedule:
  """Specifies a sequence of evaluation runs."""

  stages: Sequence[EvalSchema]


@dataclasses.dataclass(frozen=True)
class OptimizationConfig:
  """Configuration for optimization."""

  optimizer: optax.GradientTransformation
  ema_num_steps: int


@dataclasses.dataclass(frozen=True)
class AutoRestartConfig:
  """Configuration for auto-restart on NaN loss."""

  max_nan_restarts: int = 0
  restart_lookback_steps: int = 0
  error_with_nan_loss: bool = True


@dataclasses.dataclass(frozen=True)
class CheckpointConfig:
  """Configuration for checkpointing."""

  save_interval_steps: int
  keep_every_n_steps: int
  model_config_str: str
  metadata: dict[str, Any] | None = None
  timeout_secs: int = 3600


@dataclasses.dataclass(frozen=True)
class InitialCheckpoint:
  """Options for initial checkpoint loading."""

  checkpoint_dir: str | None = None
  checkpoint_step: int | None = None
  reset_optimizer_state: bool = False


@dataclasses.dataclass(frozen=True)
class RematConfig:
  """Options for JAX checkpointing (re-materialization)."""

  step_policy: str | None = None
  observe_policy: str | None = None
  process_policy: str | None = None
  remat_collect_statistics: bool = False


@dataclasses.dataclass
class RolloutTrainer:
  """Trainer logic for rollout experiment."""

  experiment_dir: str
  model: api.Model
  data_loader: data_loading.DataLoader
  process_observations: nnx.Module
  # Calibrators with `run_on_restore=True` run when the trainer is constructed,
  # others only when training starts from scratch, each in the listed order.
  calibration_modules: Sequence[model_calibrators.ModelCalibrator] | None
  train_schedule: TrainSchedule
  eval_schedule: EvalSchedule
  optimization_config: OptimizationConfig
  initial_checkpoint: InitialCheckpoint | None
  checkpoint_config: CheckpointConfig
  auto_restart_config: AutoRestartConfig
  remat_config: RematConfig
  ensemble_axis: cx.SizedAxis
  online_metrics_saver: OnlineMetricsSaver
  # Selects trainable variables among nnx.Param instances. Other params are
  # kept fixed in `ExperimentState.non_params`.
  trainable_parameters_filter: nnx.filterlib.Filter = nnx.Param
  compute_loss_on_host: bool = False
  include_initial_loss: bool = False
  use_data_loading_callback: bool = False
  callback_pinned_host: bool = False
  callback_spatial_dims_layout: tuple[str, ...] = ()
  # Whether `FieldInQuerySpec` entries in queries specs, including optional
  # ones, are treated as `Auxiliary(...)`, i.e. excluded from outputs and
  # targets. If False, they are returned by `observe` and scored against
  # themselves.
  wrap_field_in_query_as_auxiliary: bool = True
  # If False, skips the immediate evaluation at `start_step` when resuming from
  # a checkpoint (`start_step > 0` or `initial_checkpoint` is set).
  evaluate_on_restore: bool = False

  def __post_init__(self):
    if self.use_data_loading_callback and self.spmd_mesh is None:
      raise ValueError(
          'use_data_loading_callback=True requires'
          ' data_loader.parallelism_mesh with an spmd_mesh.'
      )
    if self.include_initial_loss and self.use_data_loading_callback:
      raise NotImplementedError(
          'include_initial_loss is not yet supported with'
          ' use_data_loading_callback=True.'
      )
    self._standardize_queries_specs()
    if self.include_initial_loss:
      for stage in [*self.train_schedule.stages, *self.eval_schedule.stages]:
        _validate_initial_loss_inputs(stage.inputs_spec, stage.queries_spec)
    self.run_evaluator = _maybe_on_host(
        _run_evaluator, self.compute_loss_on_host
    )
    self.combine_agg_states = _maybe_on_host(
        _combine_agg_states, self.compute_loss_on_host
    )

    # Validating compatibility of the data loader with the model.
    assert isinstance(self.model, api.Model)
    self._shard_model_state()
    for stage in self.train_schedule.stages:
      try:
        data_specs.validate_inputs(stage.inputs_spec, self.model.inputs_spec)
      except ValueError as e:
        raise ValueError(
            f'{stage.inputs_spec=} is not compatible with the model'
            f' requirements {self.model.inputs_spec=}. Please check that the '
            ' `train_schedule_config` defines consistent inputs_spec.'
        ) from e
      try:
        data_specs.validate_inputs(
            stage.dynamic_inputs_spec, self.model.dynamic_inputs_spec
        )
      except ValueError as e:
        raise ValueError(
            f'{stage.dynamic_inputs_spec=} is not compatible with the model'
            f' requirements {self.model.dynamic_inputs_spec=}. Please check'
            ' that the `train_schedule_config` defines consistent'
            ' dynamic_inputs_spec.'
        ) from e

    self._checkpoint_dir = os.path.join(self.experiment_dir, 'checkpoints')
    epath.Path(self._checkpoint_dir).mkdir(
        parents=True, exist_ok=True, mode=0o775
    )

    self._train_schedule_boundaries = np.cumsum(
        [s.duration for s in self.train_schedule.stages]
    )
    self._total_train_steps = int(
        self._train_schedule_boundaries[-1]
        if len(self._train_schedule_boundaries) > 0  # pylint: disable=g-explicit-length-test
        else 0
    )
    self.frequent_eval_stage = min(
        self.eval_schedule.stages, key=lambda s: s.cadence
    )

    if not self.eval_schedule.stages:
      raise ValueError('EvalSchedule must have at least one stage.')

    # Track EMA of trainable params; EMAParamsTree wraps the pytree in a single
    # nnx.Param, so its graphdef does not depend on the pytree structure.
    ema_graphdef = nnx.graphdef(
        EMAParamsTree({}, self.optimization_config.ema_num_steps)
    )

    def update_ema(inputs, ema_state):
      ema_module = nnx.merge(ema_graphdef, ema_state)
      ema_params = ema_module(inputs)
      return ema_params, nnx.state(ema_module, nnx.Param)

    def init_ema(rng, inputs):
      del rng  # unused.
      module = EMAParamsTree(inputs, 1)  # num_steps doesn't affect init.
      return inputs, nnx.state(module, nnx.Param)

    self._ema_init = jax.jit(init_ema)
    self._ema_update = jax.jit(update_ema)
    self._eval_components_cache = {}
    # Apply calibrators that configure non-checkpointed metadata (e.g. variable
    # tags) upfront so all trainer methods see the configured model.
    self._run_calibrators(run_on_restore=True)

  def _standardize_queries_specs(self) -> None:
    """Validates and standardizes queries specs of all stages."""
    standardize = functools.partial(
        _standardize_queries_spec,
        wrap_field_in_query_as_auxiliary=self.wrap_field_in_query_as_auxiliary,
    )
    self.train_schedule = dataclasses.replace(
        self.train_schedule,
        stages=[
            dataclasses.replace(
                s, queries_spec=standardize(s.queries_spec, s.inputs_spec)
            )
            for s in self.train_schedule.stages
        ],
    )
    self.eval_schedule = dataclasses.replace(
        self.eval_schedule,
        stages=[
            dataclasses.replace(
                s, queries_spec=standardize(s.queries_spec, s.inputs_spec)
            )
            for s in self.eval_schedule.stages
        ],
    )

  @property
  def training_mesh(self) -> parallelism.Mesh:
    if self.data_loader.parallelism_mesh is None:
      return parallelism.Mesh()
    return self.data_loader.parallelism_mesh

  @property
  def spmd_mesh(self) -> jax.sharding.Mesh | None:
    return self.training_mesh.spmd_mesh

  @functools.cached_property
  def degree_of_model_parallelism(self) -> int:
    """Product of mesh dimensions excluding 'batch'."""
    if self.spmd_mesh is None:
      return 1
    return math.prod(v for k, v in self.spmd_mesh.shape.items() if k != 'batch')

  @functools.cached_property
  def spatial_parallelism(self) -> int:
    """Product of spatial mesh dimensions ('z', 'x', 'y')."""
    if self.spmd_mesh is None:
      return 1
    return math.prod(
        self.spmd_mesh.shape[k] for k in 'zxy' if k in self.spmd_mesh.shape
    )

  def _get_nested_steps_and_specs(
      self, flat_spec: DataSpec
  ) -> tuple[tuple[int, ...], tuple[DataSpec, ...]]:
    """Returns nested steps and specs from `flat_spec` with timedelta coords."""
    dt = self.model.timestep
    t0 = np.timedelta64(0, 's')
    nested_specs = scan_utils.nested_scan_specs(flat_spec, dt=dt, ref_t0=t0)  # pyrefly: ignore[bad-argument-type]
    steps = scan_utils.nested_scan_steps(flat_spec, dt=dt, ref_t0=t0)  # pyrefly: ignore[bad-argument-type]
    return steps, nested_specs  # pyrefly: ignore[bad-return]

  def _setup_callbacks(
      self, stage: EvalSchema | TrainStage
  ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Returns tuples of retrieve_fns and buffers for a given stage."""
    rollout_spec = data_loading.sel_target_timedeltas(stage.inputs_spec)
    data_spec = data_loading.select_query_data(
        rollout_spec, stage.queries_spec
    )
    nested_steps, nested_data_specs = self._get_nested_steps_and_specs(
        data_spec  # pyrefly: ignore[bad-argument-type]
    )
    # idx_steps starts with 1 for most frequent and follows the product of
    # nested step frequencies for each subsequent level.
    idx_steps = [1] + list(map(int, np.cumprod(nested_steps)[:-1]))
    retrieve_fns, buffers = [], []
    for stride, data_spec in zip(idx_steps, nested_data_specs):
      data_slice_struct = self.data_loader.data_slice_struct(
          data_spec, batch_size_per_device=stage.batch_size_per_device
      )  # computes structure of a single time slice at this scan level.
      retrieve_fn, data_buffer = self.data_loader.setup_targets_via_callback(
          data_slice_struct=data_slice_struct,
          callback_pinned_host=self.callback_pinned_host,
          callback_spatial_dims_layout=self.callback_spatial_dims_layout,
          idx_step=stride,
      )
      retrieve_fns.append(retrieve_fn)
      buffers.append(data_buffer)
    return tuple(retrieve_fns), tuple(buffers)

  def _get_eval_components(self, eval_stage: EvalSchema):
    """Returns cached or new evaluation components for a given stage."""
    stage_id = id(eval_stage)
    if stage_id in self._eval_components_cache:
      return self._eval_components_cache[stage_id]

    if self.use_data_loading_callback:
      retrieve_fns, buffers = self._setup_callbacks(eval_stage)
    else:
      retrieve_fns, buffers = None, None

    eval_statistics_fn = self.get_eval_statistics_fn(
        eval_schema=eval_stage,
        seed=0,
        retrieve_fns=retrieve_fns,
    )

    if eval_stage.num_batches:
      eval_data = self.data_loader.build_eval_inputs(
          eval_stage.inputs_spec,
          eval_stage.dynamic_inputs_spec,
          dataset_time_slice=eval_stage.eval_time_slice,
          batch_size_per_device=eval_stage.batch_size_per_device,
          time_sample_offset=eval_stage.time_sample_offset,
          batch_count=eval_stage.num_batches,
          balance_diurnal_cycle=True,
          data_buffer=buffers,
      )
      train_data = self.data_loader.build_eval_inputs(
          eval_stage.inputs_spec,
          eval_stage.dynamic_inputs_spec,
          dataset_time_slice=eval_stage.train_time_slice,
          batch_size_per_device=eval_stage.batch_size_per_device,
          time_sample_offset=eval_stage.time_sample_offset,
          batch_count=eval_stage.num_batches,
          balance_diurnal_cycle=True,
          data_buffer=buffers,
      )
    else:
      eval_data = None
      train_data = None

    components = (
        eval_statistics_fn,
        train_data,
        eval_data,
        retrieve_fns,
        buffers,
    )
    return components

  def build_train_and_eval_iterators(
      self, schedule_idx: int
  ) -> TrainEvalIteratorTuple:
    """Build new iterators for training at schedule_idx."""
    train_stage = self.train_schedule.stages[schedule_idx]

    if self.use_data_loading_callback:
      train_retrieve_fns, train_buffers = self._setup_callbacks(train_stage)
    else:
      train_retrieve_fns, train_buffers = None, None

    evaluation_fns = []
    loss_eval_schema = EvalSchema(
        cadence=self.frequent_eval_stage.cadence,
        inputs_spec=train_stage.inputs_spec,
        dynamic_inputs_spec=train_stage.dynamic_inputs_spec,
        queries_spec=train_stage.queries_spec,
        metrics_evaluator=None,
        loss_evaluator=train_stage.loss,
        time_sample_offset=train_stage.time_sample_offset,
        batch_size_per_device=self.frequent_eval_stage.batch_size_per_device,
        num_batches=self.frequent_eval_stage.num_batches,
        train_time_slice=train_stage.train_time_slice,
        eval_time_slice=train_stage.eval_time_slice,
        name='loss',
    )
    new_eval_components_cache = {}
    stages = [loss_eval_schema] + list(self.eval_schedule.stages)
    for eval_stage in stages:
      components = self._get_eval_components(eval_stage)
      new_eval_components_cache[id(eval_stage)] = components
      eval_statistics_fn, train_data, eval_data, _, _ = components

      if eval_stage.num_batches:
        evaluate_fn = functools.partial(
            self.evaluate,
            eval_statistics_fn=eval_statistics_fn,
            eval_data=eval_data,
            train_data=train_data,
            eval_schema=eval_stage,
        )
      else:
        evaluate_fn = self.dummy_evaluate

      evaluation_fns.append((eval_stage.cadence, evaluate_fn))
    # Reset eval components cache to remove potentially old training stages.
    self._eval_components_cache = new_eval_components_cache

    training_data = self.data_loader.build_train_inputs(
        train_stage.inputs_spec,
        train_stage.dynamic_inputs_spec,
        batch_size_per_device=train_stage.batch_size_per_device,
        shuffle_buffer_size_in_bytes=train_stage.shuffle_buffer_size,
        dataset_rng_seed=train_stage.dataset_rng_seed,
        time_sample_offset=train_stage.time_sample_offset,
        dataset_time_slice=train_stage.train_time_slice,
        data_buffer=train_buffers,
    )

    # TODO(shoyer): consider adding a hook for adding a profiler around
    # train_step_fn.
    train_step_fn = self.get_train_step_fn(
        train_stage=train_stage, retrieve_fns=train_retrieve_fns
    )
    if jax.process_count() > 1:
      multihost_utils.sync_global_devices(
          f'build_train_and_eval_iterators_{schedule_idx}'
      )

    return training_data, train_step_fn, evaluation_fns

  def _make_initial_experiment_state(
      self, init_params, non_params
  ) -> ExperimentState:
    """Makes initial parameters and optimizer state for the experiment."""
    init_params, non_params = train_utils.ensure_replicated(
        (init_params, non_params), mesh=self.spmd_mesh
    )

    @jax.jit
    def init():
      params = init_params
      opt_state = self.optimization_config.optimizer.init(params)
      _, ema_state = self._ema_init(None, params)
      experiment_state = ExperimentState(
          opt_state, params, ema_state, non_params
      )
      experiment_state = train_utils.ensure_replicated(
          experiment_state, mesh=self.spmd_mesh
      )
      return experiment_state

    return init()

  def _predictions_and_targets_structs(
      self,
      eb_model: api.Model,
      process_obs: nnx.Module,
      data_slice_struct: PyTree,
      queries_spec: data_specs.QueriesSpec,
  ) -> tuple[PyTree, PyTree]:
    """Returns shape structs for predictions and targets for aggregators."""
    target_slice_struct = data_loading.select_targets(
        data_slice_struct, queries_spec
    )
    process_fn = lambda proc_module, target_slice: proc_module(target_slice)
    target_struct = nnx.eval_shape(process_fn, process_obs, target_slice_struct)
    queries_struct = data_specs.construct_query(data_slice_struct, queries_spec)
    dummy_observe = lambda model, proc_module, q: proc_module(model.observe(q))
    prediction_struct = nnx.eval_shape(
        dummy_observe, eb_model, process_obs, queries_struct
    )
    return prediction_struct, target_struct

  def _initialize_vectorized_model(
      self,
      model: api.Model,
      rng: PyTree,
      init_slice: PyTree,
      dynamic_data: PyTree,
      batch_axis: cx.SizedAxis,
      ensemble_axis: cx.SizedAxis,
  ) -> api.Model:
    """Initializes a vectorized model for a rollout."""
    b_model = model.to_vectorized({
        typing.SimulationVariable: batch_axis,
        typing.DynamicInput: batch_axis,
    })
    b_model.update_dynamic_inputs(dynamic_data)
    eb_model = b_model.to_vectorized({typing.SimulationVariable: ensemble_axis})
    eb_model.initialize_random_processes(rng)
    eb_model.assimilate(init_slice)
    return eb_model

  def _get_step_observe_process_fns(self):
    """Returns inner step and observe functions with checkpointing policies."""

    def step_fn(model: api.Model) -> None:
      model.advance()
      model_state = nnx.state(model, typing.SimulationVariable)
      model_state = self.training_mesh.with_sharding_constraint(
          model_state, 'horizontal'
      )
      add_name = lambda x: checkpoint_name(x, 'sim_state')
      model_state = jax.tree.map(add_name, model_state)
      nnx.update(model, model_state)

    def observe_fn(model: api.Model, queries: typing.Queries):
      predictions = model.observe(queries)
      data_specs.validate_observation(queries, predictions)
      predictions = self.training_mesh.with_sharding_constraint(
          predictions, 'horizontal'
      )
      add_name = lambda x: checkpoint_name(x, 'predictions')
      predictions = jax.tree.map(add_name, predictions)
      return predictions

    def process_fn(process_module: nnx.Module, inputs: dict[str, cx.Field]):
      processed = process_module(inputs)
      add_name = lambda x: checkpoint_name(x, 'processed')
      processed = jax.tree.map(add_name, processed)
      return processed

    if self.remat_config.step_policy == 'offload':
      step_policy = cp.save_and_offload_only_these_names(
          names_which_can_be_saved=[],  # No values stored on device.
          names_which_can_be_offloaded=['sim_state'],  # Simulation state.
          offload_src='device',  # Move from device memory.
          offload_dst='pinned_host',  # To pinned host memory.
      )
    else:
      step_policy = None

    if self.remat_config.observe_policy == 'offload':
      obs_policy = cp.save_and_offload_only_these_names(
          names_which_can_be_saved=[],  # No values stored on device.
          names_which_can_be_offloaded=['predictions'],  # Predictions.
          offload_src='device',  # Move from device memory.
          offload_dst='pinned_host',  # To pinned host memory.
      )
    else:
      obs_policy = None

    if self.remat_config.process_policy == 'offload':
      process_policy = cp.save_and_offload_only_these_names(
          names_which_can_be_saved=[],  # No values stored on device.
          names_which_can_be_offloaded=['processed'],  # Procsess outputs.
          offload_src='device',  # Move from device memory.
          offload_dst='pinned_host',  # To pinned host memory.
      )
    else:
      process_policy = None

    prevent_cse = False
    if self.remat_config.step_policy is not None:
      step_fn = nnx.remat(step_fn, prevent_cse=prevent_cse, policy=step_policy)

    if self.remat_config.observe_policy is not None:
      observe_fn = nnx.remat(
          observe_fn, prevent_cse=prevent_cse, policy=obs_policy
      )

    if self.remat_config.process_policy is not None:
      process_fn = nnx.remat(
          process_fn, prevent_cse=prevent_cse, policy=process_policy
      )
    return step_fn, observe_fn, process_fn

  def _create_initial_nested_agg_states(
      self,
      evaluator: EvaluatorLike,
      model: api.Model,
      process_obs: nnx.Module,
      nested_specs: tuple[
          DataSpec, ...
      ],  # rollout specs, right? in principle don't need input timedelta here.
      nested_queries_spec: tuple[data_specs.QueriesSpec, ...],
      batch_size_per_device: int | None,
  ) -> tuple[aggregation.AggregationState, ...]:
    """Creates a tuple of initial aggregation states for each nested level."""
    initial_nested_agg_states = []
    for input_spec, query_spec in zip(nested_specs, nested_queries_spec):
      time_slice_struct = self.data_loader.data_slice_struct(
          input_spec, batch_size_per_device
      )  # these are cx.Fields wrapping shaped dtypes.
      prediction_struct, target_struct = self._predictions_and_targets_structs(
          model, process_obs, time_slice_struct, query_spec
      )
      # TODO(dkochkov): Update evaluators to drop the if condition below.
      initial_nested_agg_states.append(
          evaluator.zeros_aggregation_states(prediction_struct, target_struct)
          if prediction_struct and target_struct
          else {}
      )
    return tuple(initial_nested_agg_states)

  def _compute_initial_observation_agg_states(
      self,
      model: api.Model,
      process_obs: nnx.Module,
      init_slice: PyTree,
      nested_queries_specs: tuple[data_specs.QueriesSpec, ...],
      nested_evaluators_groups: tuple[tuple[EvaluatorLike, ...], ...],
      init_agg_states_seq: tuple[tuple[aggregation.AggregationState, ...], ...],
      observe_fn: Callable[..., PyTree],
      process_fn: Callable[..., PyTree],
  ) -> tuple[tuple[aggregation.AggregationState, ...], ...]:
    """Computes t=0 aggregation states by observing the model at initialization.

    After assimilation, the model state represents t=0. This method calls
    observe with queries constructed from the t=0 data, evaluates the
    predictions against t=0 targets, and seeds the initial aggregation states
    with these contributions. This allows accounting for t=0 predictions which
    are otherwise not evaluated due to the nested scan structure.

    Args:
      model: The model after assimilation at t=0.
      process_obs: The observation processing module.
      init_slice: The t=0 data slice (from _prepare_inputs_and_targets).
      nested_queries_specs: Tuple of queries specifications for each nesting
        level (without TimeDelta).
      nested_evaluators_groups: Tuple of tuples of evaluators for each nesting
        level, with one tuple per evaluator group (e.g., loss, metrics).
      init_agg_states_seq: Tuple of initial aggregation state tuples,
        one per evaluator group, each containing one state per nesting level.
      observe_fn: Function to call model.observe with.
      process_fn: Function to process observations/targets.

    Returns:
      Updated init_agg_states_seq with t=0 contributions added to each
      nesting level's aggregation state.
    """
    # Remove the timedelta dimension from t=0 data by selecting the
    # timedelta=0 entry from init_slice and squeezing it out.
    def _squeeze_timedelta(field: cx.Field) -> cx.Field:
      if 'timedelta' in field.axes:
        field = data_loading.sel_timedelta_fields(
            field, np.timedelta64(0, 's')
        )
        return field.isel(timedelta=0)
      return field

    # Compute t=0 predictions and evaluator updates per nesting level.
    # Each level has its own query_spec covering different variables.
    updated_agg_states_seq = [list(states) for states in init_agg_states_seq]
    for level, query_spec in enumerate(nested_queries_specs):
      # Filter init_slice to this level's variables and squeeze timedelta.
      t0_targets = data_loading.select_query_data(init_slice, query_spec)
      if not jax.tree.leaves(t0_targets):
        continue
      t0_targets = jax.tree.map(
          _squeeze_timedelta, t0_targets, is_leaf=cx.is_field
      )

      # Construct queries and compute predictions for this level.
      queries = data_specs.construct_query(t0_targets, query_spec)
      targets_only = data_loading.select_targets(t0_targets, query_spec)
      prediction = process_fn(process_obs, observe_fn(model, queries))
      prediction = self.training_mesh.with_sharding_constraint(
          prediction, 'horizontal'
      )
      target = process_fn(process_obs, targets_only)
      target = self.training_mesh.with_sharding_constraint(target, 'horizontal')

      # Update this level's aggregation state for each evaluator group.
      for group_idx, group_evaluators in enumerate(nested_evaluators_groups):
        evaluator = group_evaluators[level]
        if evaluator is not None:
          agg_update = self.run_evaluator(evaluator, prediction, target)
          updated_agg_states_seq[group_idx][level] = self.combine_agg_states(
              updated_agg_states_seq[group_idx][level], agg_update
          )

    return tuple(tuple(states) for states in updated_agg_states_seq)

  def _recursive_scan(
      self,
      collect_inner: Callable[..., Any],
      in_axes: Any,
      out_axes: Any,
      nest_level: int,
      nested_steps: tuple[int, ...],
      nested_queries_spec: tuple[data_specs.QueriesSpec, ...],
      retrieve_fns: tuple[Callable[[int], PyTree], ...] | None,
      nested_evaluators_groups: tuple[tuple[EvaluatorLike, ...], ...],
      nested_targets: tuple[PyTree, ...] | None,
      observe_fn: Callable[..., PyTree],
      process_fn: Callable[..., PyTree],
      process_obs: nnx.Module,
      batch_axis: cx.Coordinate | None,
  ) -> Callable[..., Any]:
    """Recursively builds a nested scan function for collecting stats."""
    if nest_level == len(nested_steps):
      return collect_inner

    length = nested_steps[nest_level]
    query_spec = nested_queries_spec[nest_level]

    def _collect_stats(
        carry, model, process_obs, loaded_targets_slice, evaluators_tuple
    ):
      # Unpack carry: idx, then tuple of agg_state one per evaluator.
      step_idx, agg_states_tuple = carry

      # Extracting arguments for `fn` by separating current level values for
      # arguments that capture nesting: agg_states, targets, each evaluator tpl.
      inner_scan_aggs_tuple = tuple(states[:-1] for states in agg_states_tuple)
      inner_scan_targets = (
          loaded_targets_slice[:-1] if loaded_targets_slice else ()
      )
      inner_scan_evaluators = tuple(
          evaluators[:-1] for evaluators in evaluators_tuple
      )

      # Invariant signature: (carry, model, targets, evaluators)
      step_idx, inner_scan_agg_results = collect_inner(
          (step_idx, inner_scan_aggs_tuple),
          model,
          process_obs,
          inner_scan_targets,
          inner_scan_evaluators,
      )  # step index is incremented at the lowest level.

      # Compute aggregation updates for the step at current level of nesting.
      current_level_agg_states = tuple(x[-1] for x in agg_states_tuple)
      current_level_evaluators = tuple(x[-1] for x in evaluators_tuple)
      current_level_targets = (
          loaded_targets_slice[-1] if loaded_targets_slice else None
      )
      retrieve_fn = retrieve_fns[nest_level] if retrieve_fns else None

      updated_current_level_aggs = _compute_aggregation(
          step_idx=step_idx,
          model=model,
          current_agg_states=current_level_agg_states,
          evaluator_slices=current_level_evaluators,
          loaded_targets_slice=current_level_targets,
          retrieve_fn=retrieve_fn,
          query_spec=query_spec,
          observe_fn=observe_fn,
          process_fn=process_fn,
          process_obs=process_obs,
          run_evaluator_fn=self.run_evaluator,
          combine_agg_states_fn=self.combine_agg_states,
          training_mesh=self.training_mesh,
          batch_axis=batch_axis,  # pyrefly: ignore[bad-argument-type]
      )

      # Combine inner and current agg states.
      combined_agg_states = []
      for inner_agg_states, agg_state in zip(
          inner_scan_agg_results, updated_current_level_aggs
      ):
        combined_agg_states.append(tuple([*inner_agg_states, agg_state]))

      return (step_idx, tuple(combined_agg_states))

    if self.remat_config.remat_collect_statistics:
      # TODO(dkochkov): Consider adding more granular control for this remat.
      _collect_stats = nnx.remat(_collect_stats)

    collect_stats_scan = nnx.scan(
        _collect_stats, length=length, in_axes=in_axes, out_axes=out_axes
    )
    return self._recursive_scan(
        collect_stats_scan,
        in_axes,
        out_axes,
        nest_level + 1,
        nested_steps,
        nested_queries_spec,
        retrieve_fns,
        nested_evaluators_groups,
        nested_targets,
        observe_fn,
        process_fn,
        process_obs,
        batch_axis,
    )

  @property
  def _effective_trainable_filter(self) -> nnx.filterlib.Filter:
    """Returns filter for trainable `nnx.Param` variables."""
    return nnx.All(nnx.Param, self.trainable_parameters_filter)

  def _split_model_state_for_training(self) -> tuple[nnx.State, nnx.State]:
    """Splits model state into trainable params and other persistent state."""
    # Unlike `core.checkpointing.split_model_state_for_saving`, which groups all
    # `nnx.Param`s into `params`, training keeps frozen `nnx.Param`s in
    # `non_params` so optimizer and EMA states only track trainable weights.
    params, _, non_params = nnx.state(
        self.model,
        self._effective_trainable_filter,
        (typing.SimulationVariable, typing.DynamicInput),
        ...,
    )
    # Models without parameters are supported with the default filter, but a
    # custom filter that matches no parameters is likely a misconfiguration.
    is_custom_filter = self.trainable_parameters_filter is not nnx.Param
    if is_custom_filter and not jax.tree.leaves(params):
      raise ValueError(
          'No trainable parameters matched'
          f' {self.trainable_parameters_filter=}.'
      )
    return params, non_params

  def _split_state_for_training(
      self, params: nnx.State, non_params: nnx.State
  ) -> tuple[nnx.State, nnx.State]:
    """Splits `(params, non_params)` into trainable params and other state."""
    return nnx.split_state(
        nnx.merge_state(params, non_params),
        self._effective_trainable_filter,
        ...,
    )

  def _split_model_and_process_obs(self):
    """Splits model and process_observations for checkpointing/sharding."""
    process_def, process_params = nnx.split(self.process_observations)
    model_def, _, temporaries, _ = nnx.split(
        self.model,
        nnx.Param,  # params.
        (typing.SimulationVariable, typing.DynamicInput),  # temporaries.
        ...,  # non-params.
    )
    return process_def, process_params, model_def, temporaries

  def _merge_model_and_process_obs(
      self,
      process_def,
      process_params,
      model_def,
      params,
      non_params,
      temporaries,
  ) -> tuple[nnx.Module, api.Model]:
    """Merges model and process_observations components."""
    process_obs = nnx.merge(process_def, process_params, copy=True)
    model = nnx.merge(model_def, params, non_params, temporaries, copy=True)
    return process_obs, model

  def get_train_step_fn(
      self,
      train_stage: TrainStage,
      retrieve_fns: tuple[Callable[[int], PyTree], ...] | None = None,
  ) -> train_utils.TrainStepFunction:
    """Makes a function that performs a single training step.

    Args:
      train_stage: Training stage for which to build a training step function.
      retrieve_fns: Functions to retrieve targets via callback.

    Returns:
      train_step_fn: Function that performs a single training step given an
        (experiment state, step, inputs, dynamic_data) tuple and returning
        the updated experiment state and loss.
    """
    loss_evaluator = train_stage.loss
    batch_axis = self.data_loader.make_batch_axis(
        train_stage.batch_size_per_device
    )
    ensemble_axis = self.ensemble_axis
    model_state_scan_axes = nnx.StateAxes(
        {typing.SimulationVariable: nnx.Carry, ...: None}
    )

    inputs_spec = train_stage.inputs_spec
    rollout_spec = data_loading.sel_target_timedeltas(inputs_spec)
    # rollout inputs might contain fields that are only used for initialization,
    # so we keep only targets and fields inserted into queries.
    rollout_spec = data_loading.select_query_data(
        rollout_spec, train_stage.queries_spec
    )
    _, nested_rollout_specs = self._get_nested_steps_and_specs(rollout_spec)  # pyrefly: ignore[bad-argument-type]
    targets_spec = data_loading.select_targets(
        rollout_spec, train_stage.queries_spec
    )
    _, nested_targets_spec = self._get_nested_steps_and_specs(targets_spec)  # pyrefly: ignore[bad-argument-type]
    full_queries_spec = _construct_full_queries_spec(  # include timedelta now.
        rollout_spec, train_stage.queries_spec  # pyrefly: ignore[bad-argument-type]
    )
    nested_steps, nested_timed_queries_specs = self._get_nested_steps_and_specs(
        full_queries_spec  # pyrefly: ignore[bad-argument-type]
    )
    nested_queries_specs = tuple(
        data_specs.map_queries_spec(_remove_timedelta, spec)
        for spec in nested_timed_queries_specs
    )

    # Setting up model components and helper functions.
    (
        process_def,
        process_params,
        model_def,
        temporaries,
    ) = self._split_model_and_process_obs()
    step_fn, observe_fn, process_fn = self._get_step_observe_process_fns()
    include_initial_loss = self.include_initial_loss

    def batched_parameter_loss_fn(
        params, non_params, rng, inputs, dynamic_data
    ):
      """Computes evaluation metrics for a batch of targets."""
      init_slice, loaded_targets = _prepare_inputs_and_targets(
          inputs,
          self.model.timestep,
          retrieve_fns,
          train_stage.queries_spec,
          batch_axis,  # pyrefly: ignore[bad-argument-type]
      )

      # Initializing the model state.
      process_obs, model = self._merge_model_and_process_obs(
          process_def,
          process_params,
          model_def,
          params,
          non_params,
          temporaries,
      )
      eb_model = self._initialize_vectorized_model(
          model,
          rng,
          init_slice,
          dynamic_data,
          batch_axis,  # pyrefly: ignore[bad-argument-type]
          ensemble_axis,
      )
      eb_model_state = nnx.state(eb_model, typing.SimulationVariable)
      eb_model_state = self.training_mesh.with_sharding_constraint(
          eb_model_state, 'horizontal'
      )
      nnx.update(eb_model, eb_model_state)

      nested_evaluators = create_nested_evaluators(
          loss_evaluator,
          nested_targets_spec,
          self.model.timestep,
      )
      init_agg_states = self._create_initial_nested_agg_states(
          loss_evaluator,
          eb_model,
          process_obs,
          nested_rollout_specs,
          nested_queries_specs,
          train_stage.batch_size_per_device,
      )

      if include_initial_loss:
        initial_evaluators = create_initial_evaluators_from_nested(
            nested_evaluators
        )
        (init_agg_states,) = self._compute_initial_observation_agg_states(
            model=eb_model,
            process_obs=process_obs,
            init_slice=init_slice,
            nested_queries_specs=nested_queries_specs,
            nested_evaluators_groups=(initial_evaluators,),
            init_agg_states_seq=(init_agg_states,),
            observe_fn=observe_fn,
            process_fn=process_fn,
        )

      def collect_statistics_step(
          carry, model, process_obs, loaded_targets_slice, evaluator_slice
      ) -> tuple[int, tuple[tuple[aggregation.AggregationState, ...]]]:  # pylint: disable=g-one-element-tuple
        del evaluator_slice, loaded_targets_slice, process_obs
        idx, (agg,) = carry
        step_fn(model)  # advances model by 1 step.
        model_state = nnx.state(model, typing.SimulationVariable)
        model_state = self.training_mesh.with_sharding_constraint(
            model_state, 'horizontal'
        )
        nnx.update(model, model_state)
        return (idx + 1, (agg,))

      scan_fn = self._recursive_scan(
          collect_statistics_step,
          in_axes=(nnx.Carry, model_state_scan_axes, None, 1, 0),
          out_axes=nnx.Carry,
          nest_level=0,
          nested_steps=nested_steps,
          nested_queries_spec=nested_queries_specs,
          retrieve_fns=retrieve_fns,
          nested_evaluators_groups=(nested_evaluators,),
          nested_targets=loaded_targets,
          observe_fn=observe_fn,
          process_fn=process_fn,
          process_obs=process_obs,
          batch_axis=batch_axis,
      )

      _, (loss_agg_state_tuple,) = scan_fn(
          (0, (init_agg_states,)),
          eb_model,
          process_obs,
          loaded_targets if loaded_targets else (None,) * len(nested_steps),
          (nested_evaluators,),
      )
      # Flatten aggregation states from all levels.
      full_agg_state = functools.reduce(
          _merge_agg_states, loss_agg_state_tuple, {}
      )
      loss_value = loss_evaluator.evaluate_total({}, {}, full_agg_state).data  # pyrefly: ignore[bad-argument-type]
      return loss_value

    # We would use donate_argnums here to update experiment_state in-place, but
    # that would mean we could not save the checkpoint in a separable thread.
    # Fortunately experiment_state is usually not too big (~100 MB).
    @train_utils.jit_once
    def train_step(experiment_state, step, inputs, dynamic_data):
      opt_state, params, ema_state, non_params = experiment_state
      rng = train_utils.batch_and_ensemble_parallel_rng_key(
          batch_size=batch_axis.size,  # pyrefly: ignore[missing-attribute]
          ensemble_size=self.ensemble_axis.size,
          seeds=(train_stage.random_process_rng_seed, step),
          mesh=self.spmd_mesh,
      )
      rng = cx.field(rng, batch_axis, self.ensemble_axis)
      loss, grad = jax.value_and_grad(batched_parameter_loss_fn)(
          params, non_params, rng, inputs, dynamic_data
      )

      updates, opt_state = self.optimization_config.optimizer.update(
          grad, opt_state, params
      )
      params = optax.apply_updates(params, updates)
      _, ema_state = self._ema_update(params, ema_state)
      experiment_state = ExperimentState(
          opt_state, params, ema_state, non_params
      )
      experiment_state = train_utils.ensure_replicated(
          experiment_state, mesh=self.spmd_mesh
      )
      return experiment_state, loss

    return train_step

  def get_eval_statistics_fn(
      self,
      eval_schema: EvalSchema,
      seed: int = 0,
      retrieve_fns: tuple[Callable[[int], PyTree], ...] | None = None,
  ) -> Callable[..., Any]:
    """Makes a function that performs a single evaluation pass."""
    batch_axis = self.data_loader.make_batch_axis(
        eval_schema.batch_size_per_device
    )
    ensemble_axis = eval_schema.ensemble_axis or self.ensemble_axis
    model_state_scan_axes = nnx.StateAxes(
        {typing.SimulationVariable: nnx.Carry, ...: None}
    )
    inputs_spec = eval_schema.inputs_spec
    rollout_spec = data_loading.sel_target_timedeltas(inputs_spec)
    # rollout inputs might contain fields that are only used for initialization,
    # so we keep only targets and fields inserted into queries.
    rollout_spec = data_loading.select_query_data(
        rollout_spec, eval_schema.queries_spec
    )
    _, nested_rollout_specs = self._get_nested_steps_and_specs(rollout_spec)  # pyrefly: ignore[bad-argument-type]
    targets_spec = data_loading.select_targets(
        rollout_spec, eval_schema.queries_spec
    )
    _, nested_targets_spec = self._get_nested_steps_and_specs(targets_spec)  # pyrefly: ignore[bad-argument-type]
    full_queries_spec = _construct_full_queries_spec(  # include timedelta now.
        rollout_spec, eval_schema.queries_spec  # pyrefly: ignore[bad-argument-type]
    )
    nested_steps, nested_timed_queries_specs = self._get_nested_steps_and_specs(
        full_queries_spec  # pyrefly: ignore[bad-argument-type]
    )
    nested_queries_specs = tuple(
        data_specs.map_queries_spec(_remove_timedelta, spec)
        for spec in nested_timed_queries_specs
    )

    # Setting up model components and helper functions.
    (
        process_def,
        process_params,
        model_def,
        temporaries,
    ) = self._split_model_and_process_obs()
    step_fn, observe_fn, process_fn = self._get_step_observe_process_fns()
    include_initial_loss = self.include_initial_loss

    @train_utils.jit_once
    def batch_eval_statistics_fn(
        params, non_params, eval_step, inputs, dynamic_data
    ):
      """Computes evaluation statistics for a batch of targets."""
      init_slice, loaded_targets = _prepare_inputs_and_targets(
          inputs,
          self.model.timestep,
          retrieve_fns,
          eval_schema.queries_spec,
          batch_axis,  # pyrefly: ignore[bad-argument-type]
      )

      # Initializing the model state.
      [batch_size], [ensemble_size] = (
          batch_axis.shape,  # pyrefly: ignore[missing-attribute]
          ensemble_axis.shape,
      )
      rng = train_utils.batch_and_ensemble_parallel_rng_key(
          batch_size=batch_size,
          ensemble_size=ensemble_size,
          seeds=(seed, eval_step),
          mesh=self.spmd_mesh,
      )
      rng = cx.field(rng, batch_axis, ensemble_axis)
      process_obs, model = self._merge_model_and_process_obs(
          process_def,
          process_params,
          model_def,
          params,
          non_params,
          temporaries,
      )
      eb_model = self._initialize_vectorized_model(
          model,
          rng,
          init_slice,
          dynamic_data,
          batch_axis,  # pyrefly: ignore[bad-argument-type]
          ensemble_axis,
      )
      evaluators_seq, agg_states_seq = [], []
      if eval_schema.metrics_evaluator:
        nested_metrics = create_nested_evaluators(
            eval_schema.metrics_evaluator,
            nested_targets_spec,
            self.model.timestep,
        )
        init_metrics_agg_states = self._create_initial_nested_agg_states(
            eval_schema.metrics_evaluator,
            eb_model,
            process_obs,
            nested_rollout_specs,
            nested_queries_specs,
            eval_schema.batch_size_per_device,
        )
        evaluators_seq.append(nested_metrics)
        agg_states_seq.append(init_metrics_agg_states)
      if eval_schema.loss_evaluator:
        nested_losses = create_nested_evaluators(
            eval_schema.loss_evaluator,
            nested_targets_spec,
            self.model.timestep,
        )
        init_loss_agg_states = self._create_initial_nested_agg_states(
            eval_schema.loss_evaluator,
            eb_model,
            process_obs,
            nested_rollout_specs,
            nested_queries_specs,
            eval_schema.batch_size_per_device,
        )
        evaluators_seq.append(nested_losses)
        agg_states_seq.append(init_loss_agg_states)

      evaluators_seq = tuple(evaluators_seq)
      agg_states_seq = tuple(agg_states_seq)

      if include_initial_loss:
        initial_evaluators_groups = tuple(
            create_initial_evaluators_from_nested(evs)
            for evs in evaluators_seq
        )
        agg_states_seq = self._compute_initial_observation_agg_states(
            model=eb_model,
            process_obs=process_obs,
            init_slice=init_slice,
            nested_queries_specs=nested_queries_specs,
            nested_evaluators_groups=initial_evaluators_groups,
            init_agg_states_seq=agg_states_seq,
            observe_fn=observe_fn,
            process_fn=process_fn,
        )

      def collect_statistics_step(
          carry,
          model,
          process_obs,
          loaded_targets_slice,
          evaluators_tuple,
      ) -> tuple[int, tuple[NestedAggStates, ...]]:
        del evaluators_tuple, loaded_targets_slice, process_obs
        idx, agg_states_tuples_seq = carry  # aggs here are empty tuples.
        step_fn(model)  # advances model by 1 step.
        return (idx + 1, agg_states_tuples_seq)

      scan_fn = self._recursive_scan(
          collect_statistics_step,
          in_axes=(nnx.Carry, model_state_scan_axes, None, 1, 0),
          out_axes=nnx.Carry,
          nest_level=0,
          nested_steps=nested_steps,
          nested_queries_spec=nested_queries_specs,
          retrieve_fns=retrieve_fns,
          nested_evaluators_groups=evaluators_seq,
          nested_targets=loaded_targets,
          observe_fn=observe_fn,
          process_fn=process_fn,
          process_obs=process_obs,
          batch_axis=batch_axis,
      )

      _, agg_states_tuples_seq = scan_fn(
          (0, agg_states_seq),
          eb_model,
          process_obs,
          loaded_targets if loaded_targets else (None,) * len(nested_steps),
          evaluators_seq,
      )
      n_evaluators = len(evaluators_seq)
      # pylint: disable=unbalanced-tuple-unpacking
      if n_evaluators == 2:  # both metrics and loss evaluators.
        metrics_agg_tuple, loss_agg_tuple = agg_states_tuples_seq
      elif n_evaluators == 1 and eval_schema.metrics_evaluator:  # only metrics.
        (metrics_agg_tuple,) = agg_states_tuples_seq
        loss_agg_tuple = None
      elif n_evaluators == 1 and eval_schema.loss_evaluator:  # only loss.
        metrics_agg_tuple = None
        (loss_agg_tuple,) = agg_states_tuples_seq
      else:
        raise ValueError(
            'At least one of metrics_evaluator or loss_evaluator must be set.'
        )
      # pylint: enable=unbalanced-tuple-unpacking
      full_metrics_agg = (
          functools.reduce(_merge_agg_states, metrics_agg_tuple, {})
          if metrics_agg_tuple
          else None
      )
      full_loss_agg = (
          functools.reduce(_merge_agg_states, loss_agg_tuple, {})
          if loss_agg_tuple
          else None
      )
      return full_metrics_agg, full_loss_agg

    return batch_eval_statistics_fn

  def save_online_metrics(self, step: int, online_metrics: OnlineEvalMetrics):
    # only save from the coordinator process to avoid redundant copies.
    if is_coordinator():
      self.online_metrics_saver.save(step, online_metrics)

  def run_training(self, show_progress_bar: bool = False):
    """Runs the training experiment."""
    restoring = self.checkpoint_manager.latest_step() is not None
    start_step, auto_restart, experiment_state = self.initialize_experiment()
    restoring = restoring or start_step > 0

    if start_step >= self._total_train_steps:
      logging.warning(
          f'Attempting to start training at {start_step=} >='
          f' {self._total_train_steps=}. Will simply return.'
      )
      return

    evaluate_at_start_step = self.evaluate_on_restore or not restoring
    if not evaluate_at_start_step:
      logging.info(
          'Skipping evaluations at step=%s after restoring from checkpoint.',
          start_step,
      )

    def logging_callback(step, schedule_idx, loss, auto_restart):
      loss = float(jax.device_get(loss))
      if step % max(self.frequent_eval_stage.cadence // 100, 1) == 0:
        logging.info(f'{schedule_idx=}, {step=}, {loss=}')
      if (
          self.auto_restart_config.error_with_nan_loss
          and auto_restart.iteration > self.auto_restart_config.max_nan_restarts
      ):
        raise RuntimeError(
            f'NaN loss detected at {step=}, after too many restarts since'
            f' {auto_restart.iteration=} >'
            f' {self.auto_restart_config.max_nan_restarts=}. Aborting.'
        )

    # monitor loss using a separate thread, so it doesn't block execution
    logging_stream = streaming.SingleTaskExecutor(logging_callback)
    logging.info('starting training from step=%s', start_step)
    train_step_timer = timing.Timer()

    prev_loss = loss = 1.0  # initialize with non-NaN value
    schedule_idx = None

    train_step_fn, evaluation_fns, train_iter = None, [], None  # pytype happy.
    step = start_step

    pbar = None
    if show_progress_bar:
      pbar = tqdm.auto.tqdm(total=self._total_train_steps, initial=start_step)

    while step < self._total_train_steps:
      # restart on NaN loss
      if (
          np.isnan(prev_loss)
          # TODO(langmore) This means if config.max_nan_restarts=0 we still have
          # one restart! Instead we should keep track of times_encountered_nan
          # or something like that.
          and auto_restart.iteration
          <= self.auto_restart_config.max_nan_restarts
      ):
        # See also logging_callback, which may raise RuntimeError for NaN loss.
        logging.warning(
            f'NaN loss encountered at {step=}. Re-initializing and incrementing'
            f' auto-restart iteration to {auto_restart.iteration + 1}'
        )
        auto_restart = AutoRestart(
            iteration=auto_restart.iteration + 1,
            began_at=auto_restart.began_at or step,
        )
        lookback = (
            auto_restart.iteration
            * self.auto_restart_config.restart_lookback_steps
        )
        target_step = step - 1 - lookback
        logging_stream.wait()
        step, experiment_state = self.reinitialize_for_nan_restart(target_step)
        # reset loss and prev_loss to non-NaN value to avoid faulty logging.
        prev_loss = loss = 1.0  # pyrefly: ignore[unused-variable]
        if pbar is not None:
          pbar.n = step
          pbar.refresh()

      if (
          auto_restart.iteration
          and step - self.max_lookback_interval > auto_restart.began_at  # pyrefly: ignore[unsupported-operation]
      ):
        logging.info(
            f'Significant progress made since {auto_restart.began_at=}.'
            f' In particular, {step=}. Therefore reset auto_restart.'
        )
        auto_restart = AutoRestart()

      old_schedule_idx = schedule_idx
      schedule_idx = np.sum(  # compute which leg of the schedule we are at.
          step >= np.asarray(self._train_schedule_boundaries)
      )
      if schedule_idx != old_schedule_idx:
        del train_iter, train_step_fn  # let gc pick no longer needed buffers.
        (
            train_iter,
            train_step_fn,
            evaluation_fns,
        ) = self.build_train_and_eval_iterators(schedule_idx)  # pyrefly: ignore[bad-argument-type]

      # save checkpoint
      if start_step == 0 or step > start_step:
        # don't override initial checkpoints
        self.save_checkpoint(step, auto_restart, experiment_state)

      # evaluate
      min_cadence = min(c for c, _ in evaluation_fns)
      training_time = None
      if (step + 1) % min_cadence == 0:
        # We default to timing the training step and min_cadence intervals.
        if step > start_step:
          with train_step_timer:
            # train_step is non-blocking, so we need to block on the output
            # of the previous training step to reliably time it.
            experiment_state = jax.block_until_ready(experiment_state)
          training_time = train_step_timer.total
          logging.info(
              f'training for {min_cadence} steps'
              f' took {training_time:.1f} seconds'
          )
          train_step_timer = timing.Timer()  # reset
        else:
          training_time = None

      current_step_metrics = []
      for cadence, evaluate_fn in evaluation_fns:
        if (step + 1) % cadence == 0 or (
            step == start_step and evaluate_at_start_step
        ):
          online_metrics = evaluate_fn(experiment_state)
          if cadence == min_cadence and step > start_step:
            assert training_time is not None
            online_metrics.seconds_per_train_step = training_time / cadence
          current_step_metrics.append(online_metrics)
          logging.info(
              'evaluation pass for cadence %d took %.1f seconds',
              cadence,
              online_metrics.seconds_per_evaluation,
          )

      if current_step_metrics:
        self.save_online_metrics(
            step, _merge_online_metrics(current_step_metrics)
        )

      # train
      with train_step_timer:
        # go/xprof-instrument-jax
        with jax.profiler.StepTraceAnnotation('train', step_num=step):
          inputs, dynamic_data = next(train_iter)
          if schedule_idx != old_schedule_idx and jax.process_count() > 1:
            multihost_utils.sync_global_devices(
                f'first_train_batch_{schedule_idx}'
            )
          prev_loss = loss
          experiment_state, loss = train_step_fn(
              experiment_state, step, inputs, dynamic_data
          )
          logging_stream.wait()  # don't allow training to run ahead of logging.
          logging_stream.submit(step, schedule_idx, loss, auto_restart)
          if schedule_idx != old_schedule_idx:
            logging_stream.wait()
      step += 1
      if pbar is not None:
        pbar.update(1)
    # End of while step < self.config.num_training_steps:

    logging.info('finished training')
    final_metrics = []
    for _, evaluate_fn in evaluation_fns:
      final_metrics.append(evaluate_fn(experiment_state))

    if final_metrics:
      self.save_online_metrics(
          self._total_train_steps, _merge_online_metrics(final_metrics)
      )
    self.save_checkpoint(
        self._total_train_steps, auto_restart, experiment_state
    )
    self.checkpoint_manager.close()
    # Update the model to the final params after training is complete.
    nnx.update(self.model, experiment_state.params)
    nnx.update(self.model, experiment_state.non_params)

  @functools.cached_property
  def max_lookback_interval(self) -> int:
    """Returns the maximum number of steps to look back for a restart."""
    return (
        self.auto_restart_config.max_nan_restarts
        * self.auto_restart_config.restart_lookback_steps
    )

  @functools.cached_property
  def checkpoint_manager(self) -> ocp.CheckpointManager:
    """Orbax CheckpointManager."""
    ocp.multihost._DEFAULT_BARRIER_TIMEOUT = self.checkpoint_config.timeout_secs  # pylint: disable=protected-access  # pyrefly: ignore[bad-assignment]
    options = ocp.CheckpointManagerOptions(
        file_options=ocp.checkpoint_manager.FileOptions(
            path_permission_mode=0o775,  # world-readable
        ),
        async_options=ocp.AsyncOptions(
            timeout_secs=self.checkpoint_config.timeout_secs
        ),
        cleanup_tmp_directories=True,
        save_interval_steps=self.checkpoint_config.save_interval_steps,
        preservation_policy=ocp_managers.AnyPreservationPolicy([
            checkpointing.LastNSteps(self.max_lookback_interval),
            ocp_managers.EveryNSteps(
                interval_steps=self.checkpoint_config.keep_every_n_steps
            ),
            ocp_managers.CustomSteps(
                steps=list(self._train_schedule_boundaries)
            ),
        ]),
        save_decision_policy=ocp_managers.AnySavePolicy([
            ocp_managers.ContinuousCheckpointingPolicy(
                minimum_interval_secs=1000
            ),
            ocp_managers.PreemptionCheckpointingPolicy(),
            *[
                ocp_managers.FixedIntervalPolicy(interval=s.cadence)
                for s in self.eval_schedule.stages
            ],
            ocp_managers.SpecificStepsPolicy(
                steps=list(self._train_schedule_boundaries)
            ),
        ]),
    )
    return checkpointing.training_manager(
        self._checkpoint_dir,
        options=options,
        model_config_str=self.checkpoint_config.model_config_str,
        metadata=self.checkpoint_config.metadata,
    )

  def _shard_model_state(self) -> None:
    """Applies training sharding constraints to `self.model`."""
    nnx.update(
        self.model,
        parallelism.shard_module_states(
            self.model,
            mesh=self.training_mesh,
            sim_state_partition_schema='horizontal',
            param_partition_spec=jax.sharding.PartitionSpec(),
            check_no_conflict=True,
        ),
    )

  def _run_calibrators(self, *, run_on_restore: bool) -> None:
    """Runs calibrators with matching `run_on_restore` on `self.model`."""
    ran_calibrator = False
    for calibrator in self.calibration_modules or ():
      if calibrator.run_on_restore == run_on_restore:
        self.model = calibrator(  # pyrefly: ignore[bad-assignment]
            self.model, self.data_loader, self.train_schedule
        )
        ran_calibrator = True
    if ran_calibrator:
      self._shard_model_state()

  def _restore_checkpoint(
      self,
      manager: ocp.CheckpointManager,
      step: int | None,
      *,
      restore_optimizer_state: bool = True,
  ) -> Any:
    """Restores checkpoint at `step` from `manager` for the current model."""
    args = self.get_checkpoint_state(
        restore=True, restore_optimizer_state=restore_optimizer_state
    )
    try:
      return manager.restore(step, args=args)
    except ValueError as e:
      if not restore_optimizer_state:
        raise
      if manager is self.checkpoint_manager:  # Resuming this experiment.
        remedy = (
            'start a new `experiment_dir` that initializes from this checkpoint'
            ' via `InitialCheckpoint(..., reset_optimizer_state=True)`'
        )
      else:
        remedy = 'use `InitialCheckpoint(..., reset_optimizer_state=True)`'
      raise ValueError(
          f'Failed to restore checkpoint at {step=} from {manager.directory}.'
          ' A likely cause is that trainable parameters (selected by'
          ' `trainable_parameters_filter` and variable tags set by calibrators)'
          ' differ from those used to save the checkpoint, in which case'
          ' optimizer and EMA states cannot be restored. To train a different'
          f' set of parameters, {remedy}.'
      ) from e

  def initialize_experiment(self) -> tuple[int, AutoRestart, ExperimentState]:
    """Initialize this experiment at the start of the training loop."""
    latest_step = self.checkpoint_manager.latest_step()
    if self.initial_checkpoint is not None:
      initial_dir = self.initial_checkpoint.checkpoint_dir
    else:
      initial_dir = None

    if latest_step is not None:
      logging.info('Resuming training from saved checkpoint')
      ckpt = self._restore_checkpoint(self.checkpoint_manager, latest_step)
      return self._initialize_from_checkpoint(ckpt)

    elif initial_dir is not None:
      logging.info('Starting training with weights from another experiment')
      initial_checkpoint = self.initial_checkpoint
      assert initial_checkpoint is not None
      reset_optimizer_state = initial_checkpoint.reset_optimizer_state
      with checkpointing.read_only_manager(initial_dir) as manager:
        ckpt = self._restore_checkpoint(
            manager,
            initial_checkpoint.checkpoint_step,
            restore_optimizer_state=not reset_optimizer_state,
        )

      if reset_optimizer_state:
        logging.info('Resetting optimizer state, only using EMA params')
        params, non_params = self._split_state_for_training(
            ckpt.ema_params, ckpt.get('non_params', nnx.State({}))
        )
        return self._initialize_for_fresh_start(params, non_params)
      else:
        return self._initialize_from_checkpoint(ckpt)

    else:
      logging.info('Starting training with new weights')
      self._run_calibrators(run_on_restore=False)
      params, non_params = self._split_model_state_for_training()
      return self._initialize_for_fresh_start(params, non_params)

  def _initialize_for_fresh_start(
      self, params: nnx.State, non_params: nnx.State
  ) -> tuple[int, AutoRestart, ExperimentState]:
    """Convert params and non_params into training experiment state."""
    start_step = 0
    auto_restart = AutoRestart()
    exp_state = self._make_initial_experiment_state(params, non_params)
    return (start_step, auto_restart, exp_state)

  def _initialize_from_checkpoint(
      self, ckpt: ocp.args.Composite
  ) -> tuple[int, AutoRestart, ExperimentState]:
    """Convert orbax composite args into training experiment state."""
    start_step = ckpt.metadata['step']
    logging.info(f'Restored experiment from checkpoint at step={start_step}')
    auto_restart = AutoRestart(**ckpt.metadata['auto_restart'])
    params, non_params = self._split_state_for_training(
        ckpt.params, ckpt.get('non_params', nnx.State({}))
    )
    experiment_state = ExperimentState(
        ckpt.opt_state, params, ckpt.ema_state, non_params
    )
    experiment_state = train_utils.ensure_replicated(
        experiment_state, mesh=self.spmd_mesh
    )
    return (start_step, auto_restart, experiment_state)

  def reinitialize_for_nan_restart(
      self, target_step: int | None = None
  ) -> tuple[int, ExperimentState]:
    """Reinitialize this experiment for an auto-restart after NaN loss."""
    all_steps = np.array(self.checkpoint_manager.all_steps())
    logging.info(f'Found buffered checkpoints at steps {all_steps}')
    saved_step = int(all_steps[np.argmin(np.abs(all_steps - target_step))])
    logging.info(
        f'Using buffered checkpoint, which has step={saved_step}. Ideally '
        f'would have used {target_step=}'
    )
    ckpt = self._restore_checkpoint(self.checkpoint_manager, saved_step)
    start_step, _, experiment_state = self._initialize_from_checkpoint(ckpt)
    return (start_step, experiment_state)

  def save_checkpoint(
      self,
      step: int,
      auto_restart: AutoRestart,
      experiment_state: ExperimentState,
  ) -> None:
    """Saves an experiment checkpoint using Orbax."""
    if not self.checkpoint_manager.should_save(step):
      return
    experiment_state = jax.block_until_ready(experiment_state)
    # Orbax requires saving from all Python processes, even with multiple hosts.
    args = self.get_checkpoint_state(
        step, experiment_state, auto_restart=auto_restart, save=True
    )
    self.checkpoint_manager.save(step, args=args, force=True)

  def get_checkpoint_state(
      self,
      step: int | None = None,
      experiment_state: ExperimentState | None = None,
      *,
      auto_restart: AutoRestart | None = None,
      save: bool = False,
      restore: bool = False,
      restore_optimizer_state: bool = True,
  ) -> ocp.args.Composite:
    """Returns a checkpoint state for a given experiment_state."""
    if save and not restore:
      if step is None or experiment_state is None or auto_restart is None:
        raise ValueError(
            'step, experiment_state, and auto_restart must be '
            'provided when saving a checkpoint.'
        )
      wrap_pytree = ocp.args.StandardSave
      metadata = ocp.args.JsonSave({
          'step': int(step),
          'auto_restart': dataclasses.asdict(auto_restart),
      })
    elif restore and not save:
      wrap_pytree = ocp.args.StandardRestore
      metadata = ocp.args.JsonRestore()
    else:
      raise ValueError(f'must either save or restore, got {save=} {restore=}')

    if experiment_state is None:
      assert restore
      params, non_params = self._split_model_state_for_training()
      experiment_state = self._make_initial_experiment_state(params, non_params)

    opt_state, params, ema_state, non_params = experiment_state
    ema_params, _ = self._ema_update(params, ema_state)
    # Training checkpoints store all `nnx.Param`s in `params`/`ema_params` and
    # other persistent variables in `non_params` (matching
    # `core.checkpointing.split_model_state_for_saving`), so checkpoints can be
    # loaded without knowing `trainable_parameters_filter`.
    ckpt_params, ckpt_non_params = _split_all_params(params, non_params)
    ckpt_ema_params, _ = _split_all_params(ema_params, non_params)

    composite_args = {
        'params': wrap_pytree(ckpt_params),
        'ema_params': wrap_pytree(ckpt_ema_params),
        'metadata': metadata,
    }
    if not restore or restore_optimizer_state:
      composite_args['opt_state'] = wrap_pytree(opt_state)
      composite_args['ema_state'] = wrap_pytree(ema_state)
    if jax.tree.leaves(ckpt_non_params):
      composite_args['non_params'] = wrap_pytree(ckpt_non_params)
    ckpt_state = ocp.args.Composite(**composite_args)
    return ckpt_state

  def dummy_evaluate(
      self, experiment_state: ExperimentState
  ) -> OnlineEvalMetrics:
    """Dummy evaluation step, for use with num_eval_batches=0 in unit tests."""
    del experiment_state  # unused
    return OnlineEvalMetrics()

  def _compute_metrics_from_stats(
      self,
      eval_statistics_fn: Callable[..., Any],
      data_iterator: Any,
      eval_schema: EvalSchema,
  ) -> dict[str, float]:
    """Computes metrics from aggregated statistics."""
    total_metrics_agg = None
    total_loss_agg = None
    count = 0
    for step, (inputs, dynamic_data) in enumerate(data_iterator):
      metrics_agg, loss_agg = eval_statistics_fn(step, inputs, dynamic_data)
      if total_metrics_agg is None:
        total_metrics_agg = metrics_agg
      else:
        total_metrics_agg = self.combine_agg_states(
            total_metrics_agg, metrics_agg
        )
      if total_loss_agg is None:
        total_loss_agg = loss_agg
      else:
        total_loss_agg = self.combine_agg_states(total_loss_agg, loss_agg)
      count += 1

    if not count:
      raise RuntimeError('no batches to iterate over')

    # Recording metrics.
    values_to_record = {}
    if eval_schema.metrics_evaluator:
      metric_values = eval_schema.metrics_evaluator.evaluate_metrics(
          {}, {}, total_metrics_agg
      )

      def _flatten_metric_values(values, prefix_list):
        for k in sorted(values.keys()):
          v = values[k]
          if isinstance(v, dict):
            _flatten_metric_values(v, prefix_list + [k])
          else:
            key = '.'.join(prefix_list) + '/' + str(k)
            values_to_record[key] = float(v.data)

      _flatten_metric_values(metric_values, [eval_schema.name])

    # Recording loss.
    if eval_schema.loss_evaluator is not None:
      loss_evaluator = eval_schema.loss_evaluator
      loss_val = float(
          loss_evaluator.evaluate_total({}, {}, total_loss_agg).data  # pyrefly: ignore[bad-argument-type]
      )
      key = '.'.join([eval_schema.name, 'total'])
      values_to_record[key] = loss_val

      def _collect_loss_terms(evaluator, agg_state, current_prefix, weight=1.0):
        if isinstance(evaluator, evaluators.NestedEvaluators):
          # Recursively log terms for each sub-evaluator.
          # Note: agg_state is dict[str, agg_state]
          # Iterate through available results in agg_state.
          evaluator_weights = evaluator.evaluator_weights or {}
          for k in sorted(agg_state.keys()):
            sub_agg = agg_state[k]
            sub_eval = evaluator.evaluators.get(k, evaluator.default_evaluator)
            if sub_eval:
              sub_weight = weight * evaluator_weights.get(k, 1.0)
              prefix = current_prefix + [k]
              _collect_loss_terms(sub_eval, sub_agg, prefix, sub_weight)
          return

        if isinstance(evaluator, evaluators.FlattenedEvaluator):
          evaluator = evaluator.evaluator

        # Base Evaluator case
        data_key = '_'.join(current_prefix)
        for term_key in sorted(evaluator.metrics.keys()):
          term_metric = evaluator.metrics[term_key]
          assert isinstance(term_metric, metrics_base.Loss)
          term_weights = evaluator.term_weights or {}
          w = weight * term_weights.get(term_key, 1.0)
          term_metric_values = agg_state[term_key].metric_values(term_metric)
          relative_value_key = (
              f'{eval_schema.name}_relative_contributions/{data_key}_{term_key}'
          )
          loss_term_value = w * float(
              term_metric.total(term_metric_values).data  # pyrefly: ignore[bad-argument-type]
          )
          if loss_val != 0:
            values_to_record[relative_value_key] = loss_term_value / loss_val
          else:
            values_to_record[relative_value_key] = 0.0

          # Recording debug terms for each loss term. Keys include `term_key`,
          # since different terms can return debug terms of the same names.
          group = '_'.join([eval_schema.name, *current_prefix, term_key])
          mean_stats = agg_state[term_key].mean_statistics()
          debug_terms = term_metric.debug_terms(mean_stats, term_metric_values)
          for debug_term_name in sorted(debug_terms.keys()):
            v = debug_terms[debug_term_name]
            key = f'{group}/{debug_term_name}'
            values_to_record[key] = float(v.data)  # pyrefly: ignore[bad-argument-type]

      _collect_loss_terms(loss_evaluator, total_loss_agg, [])

    return values_to_record

  def evaluate(
      self,
      experiment_state: ExperimentState,
      eval_statistics_fn,
      eval_data,
      train_data,
      eval_schema: EvalSchema,
  ) -> OnlineEvalMetrics:
    """Evaluates the model on train and eval data and writes summaries.

    Args:
      experiment_state: tuple of replicated step, optimizer state and EMA
        (exponentially moving average) state for model parameters.
      eval_statistics_fn: function for computing eval statistics per batch.
      eval_data: iterable that samples data from the evaluation dataset.
      train_data: iterable that samples data from the training dataset.
      eval_schema: the eval schema to use for evaluation.

    Returns:
      Online evaluation metrics.
    """
    with timing.Timer() as eval_timer:
      _, params, ema_state, non_params = experiment_state
      ema_params, _ = self._ema_update(params, ema_state)

      results = {}

      logging.info('evaluating on train dataset')
      results['train'] = self._compute_metrics_from_stats(
          functools.partial(eval_statistics_fn, params, non_params),
          train_data,
          eval_schema,
      )

      logging.info('evaluating on test dataset')
      results['eval'] = self._compute_metrics_from_stats(
          functools.partial(eval_statistics_fn, params, non_params),
          eval_data,
          eval_schema,
      )

      logging.info('evaluating EMA model on test dataset')
      results['eval_ema'] = self._compute_metrics_from_stats(
          functools.partial(eval_statistics_fn, ema_params, non_params),
          eval_data,
          eval_schema,
      )

    return OnlineEvalMetrics(
        train=results['train'],
        eval=results['eval'],
        eval_ema=results['eval_ema'],
        seconds_per_evaluation=eval_timer.total,
    )
