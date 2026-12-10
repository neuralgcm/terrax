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
"""Tracking training runs on Weights & Biases (wandb).

wandb is an optional dependency: install it with `pip install "terrax[wandb]"`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import logging
import os
import secrets
import tempfile
from typing import Any, TYPE_CHECKING

from etils import epath
import fiddle as fdl
from fiddle import daglish
from fiddle import printing
from terrax.training import trainer

if TYPE_CHECKING:
  import wandb  # pylint: disable=g-bad-import-order,g-import-not-at-top


WANDB_STEP_KEY = 'trainer/step'
WANDB_RUN_ID_FILE = 'wandb_run_id'
WANDB_FIDDLE_CONFIG_FILE = 'fiddle_config.txt'
_WANDB_RESERVED_CONFIG_KEYS = ('experiment_dir', 'trainer')
_WANDB_PRIMITIVES = (bool, int, float, str, type(None))


def _import_wandb():
  try:
    import wandb  # pylint: disable=g-import-not-at-top,redefined-outer-name
  except ImportError as e:
    raise ImportError(
        'wandb is required for W&B tracking. '
        'Install it with: pip install "terrax[wandb]"'
    ) from e
  return wandb


@dataclasses.dataclass
class WandbMetricsSaver(trainer.OnlineMetricsSaver):
  """Logs online metrics to the active wandb run, optionally also to JSON."""

  json_metrics_saver: trainer.JsonMetricsSaver | None = None

  def __post_init__(self):
    if self.json_metrics_saver and not self.json_metrics_saver.metrics_dir:
      raise ValueError('json_metrics_saver must have a metrics_dir.')

  def save(self, step: int, online_metrics: trainer.OnlineEvalMetrics) -> None:
    run = _import_wandb().run
    if run is None:
      raise RuntimeError(
          'No active wandb run; call `start_wandb_run` before training.'
      )
    run.log(_wandb_metrics_record(step, online_metrics))
    if self.json_metrics_saver:
      self.json_metrics_saver.save(step, online_metrics)


def _wandb_metrics_record(
    step: int, online_metrics: trainer.OnlineEvalMetrics
) -> dict[str, float]:
  """Flattens `online_metrics` into wandb keys prefixed by split."""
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
  """Flattens `config` into one wandb config entry per setting."""
  record = {}
  kept_whole = []
  # Memoizes sub-configs, so one shared by several parents (e.g. the model) is
  # recorded once at its first path, but not plain values, so equal values at
  # different paths are all recorded.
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
    elif not daglish.is_traversable_type(type(value)):
      record[key] = repr(value)
  return record


def wandb_directory(experiment_dir: str) -> str:
  """Returns the local directory for wandb files of `experiment_dir`'s run."""
  if '://' not in experiment_dir:
    return experiment_dir
  if os.environ.get('WANDB_DIR'):
    return os.environ['WANDB_DIR']
  temporary = tempfile.mkdtemp(prefix='wandb-')
  # An offline run's files are its only copy until `wandb sync` uploads them.
  if os.environ.get('WANDB_MODE') in ('offline', 'dryrun'):
    logging.warning(
        'Offline wandb run is kept only in temporary directory %s; set'
        ' WANDB_DIR to keep it elsewhere.',
        temporary,
    )
  return temporary


def _wandb_run_id(experiment_dir: str) -> str:
  """Returns the wandb run id in `experiment_dir`, made if missing or empty."""
  # Stored so that a run relaunched into `experiment_dir` resumes its wandb run.
  path = epath.Path(experiment_dir) / WANDB_RUN_ID_FILE
  run_id = path.read_text().strip() if path.exists() else ''
  if run_id:
    return run_id
  path.parent.mkdir(parents=True, exist_ok=True)
  run_id = secrets.token_hex(8)
  path.write_text(run_id)
  return run_id


def _save_wandb_fiddle_config(run: wandb.Run, config: fdl.Buildable) -> None:
  """Saves the full printed `config` to the run's files."""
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
) -> contextlib.AbstractContextManager[wandb.Run | None]:
  """Starts or resumes the wandb run for `experiment_dir` on the coordinator.

  Args:
    config: trainer config, recorded in the run's config and files.
    experiment_dir: experiment directory, which stores the wandb run id.
    entity: wandb user or team.
    project: wandb project.
    name: wandb run name.
    extra_config: additional run config entries, other than `experiment_dir`
      and `trainer`.
    tags: wandb run tags.

  Returns:
    A context manager around training: the wandb run on the coordinator, and
    one yielding `None` on other hosts.
  """
  wandb = _import_wandb()  # pylint: disable=redefined-outer-name
  if not experiment_dir:
    raise ValueError('experiment_dir must be non-empty.')
  extra_config = dict(extra_config or {})
  reserved = sorted(set(extra_config) & set(_WANDB_RESERVED_CONFIG_KEYS))
  if reserved:
    raise ValueError(f'extra_config may not contain the keys {reserved}.')
  # Only the coordinator saves online metrics, so only it needs a run.
  if not trainer.is_coordinator():
    return contextlib.nullcontext()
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
  # Finishes the run on failure, since the caller's `with` has not started.
  try:
    # Plots metrics against the trainer's step rather than wandb's, so steps
    # repeated after restoring a checkpoint or a NaN rollback are not dropped.
    run.define_metric(WANDB_STEP_KEY)
    run.define_metric('*', step_metric=WANDB_STEP_KEY)
    # A disabled run has no files directory to save the config to.
    if run.disabled:
      logging.warning('W&B is disabled; this run will not be logged.')
    else:
      _save_wandb_fiddle_config(run, config)
  except BaseException:
    run.finish(exit_code=1)
    raise
  return run
