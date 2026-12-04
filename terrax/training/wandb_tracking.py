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

"""Training runs tracked on Weights & Biases: their metrics and config.

`WandbMetricsSaver` logs the trainer's online metrics to the active wandb
run, which `start_run` starts, or resumes, with the trainer's config.

Each experiment directory keeps its wandb run's id, so a run relaunched into
its directory continues the same wandb run as it resumes from its checkpoint.
Metrics are plotted against the trainer's step, logged as `STEP_KEY`, rather
than wandb's own step, so a step logged twice (a run resumed from an earlier
checkpoint than its last evaluation, or rolled back after a NaN loss) is kept
as a second point rather than dropped.

wandb is an optional dependency of terrax: install it with `terrax[wandb]`.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import logging
import os
import secrets
import tempfile
from typing import Any

from etils import epath
import fiddle as fdl
from fiddle import daglish
from fiddle import printing
from terrax.training import trainer
import wandb

# the trainer's step, which every logged metric is plotted against
STEP_KEY = 'trainer/step'
# the file in an experiment directory that keeps its wandb run's id
RUN_ID_FILE = 'wandb_run_id'
# the file in the wandb run that keeps the trainer's whole fiddle config
FIDDLE_CONFIG_FILE = 'fiddle_config.txt'
# the keys of the run's config that `start_run` fills itself
_RESERVED_CONFIG_KEYS = ('experiment_dir', 'trainer')

_PRIMITIVES = (bool, int, float, str, type(None))


@dataclasses.dataclass
class WandbMetricsSaver(trainer.OnlineMetricsSaver):
  """Logs the trainer's online metrics to the active wandb run.

  Each of the trainer's splits is logged under its own prefix (`train/`,
  `eval/`, `eval_ema/`), its timings under `timing/` when the trainer gives
  them, and the step as `STEP_KEY`. The trainer saves on its coordinator
  process only, where the run should be started (`start_run`).

  Attributes:
    json_metrics_saver: a saver of the same metrics to JSON files, for
      scripts that read them, or None to log to wandb only.
  """

  json_metrics_saver: trainer.JsonMetricsSaver | None = None

  def __post_init__(self):
    if self.json_metrics_saver and not self.json_metrics_saver.metrics_dir:
      raise ValueError(
          'the JSON metrics saver has no directory: give it a metrics_dir, or'
          ' leave json_metrics_saver as None to log to wandb only'
      )

  def save(self, step: int, online_metrics: trainer.OnlineEvalMetrics) -> None:
    """Logs `online_metrics` at the trainer's `step`, and saves them as JSON.

    Raises:
      RuntimeError: no wandb run is active.
    """
    if wandb.run is None:
      raise RuntimeError(
          'no wandb run is active to log the metrics to: start one on the'
          ' coordinator process with `wandb_tracking.start_run` before'
          ' training'
      )
    wandb.run.log(_metrics_record(step, online_metrics))
    if self.json_metrics_saver:
      self.json_metrics_saver.save(step, online_metrics)


def _metrics_record(
    step: int, online_metrics: trainer.OnlineEvalMetrics
) -> dict[str, float]:
  """The metrics at `step`, keyed as `WandbMetricsSaver` logs them."""
  record = {STEP_KEY: step}
  for split in ('train', 'eval', 'eval_ema'):
    for key, value in getattr(online_metrics, split).items():
      record[f'{split}/{key}'] = value
  for timing in ('seconds_per_evaluation', 'seconds_per_train_step'):
    value = getattr(online_metrics, timing)
    if value is not None:
      record[f'timing/{timing}'] = value
  return record


def config_record(config: fdl.Buildable) -> dict[str, Any]:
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
    if isinstance(value, _PRIMITIVES):
      record[key] = value
    elif isinstance(value, (tuple, list)) and all(
        isinstance(item, _PRIMITIVES) for item in value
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


def _run_id(experiment_dir: str) -> str:
  """The wandb run id kept in `experiment_dir`, written there if new."""
  path = epath.Path(experiment_dir) / RUN_ID_FILE
  if path.exists():
    return path.read_text().strip()
  path.parent.mkdir(parents=True, exist_ok=True)
  # wandb's ids are lowercase letters and digits
  run_id = secrets.token_hex(8)
  path.write_text(run_id)
  return run_id


def _save_fiddle_config(run: wandb.Run, config: fdl.Buildable) -> None:
  """Saves `config`, as fiddle prints it, as the run's `FIDDLE_CONFIG_FILE`."""
  path = os.path.join(run.dir, FIDDLE_CONFIG_FILE)
  with open(path, 'w') as file:
    file.write(printing.as_str_flattened(config))
  run.save(path, base_path=run.dir, policy='now')


def start_run(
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

  Call it on the coordinator process only (`trainer.is_coordinator`), where
  the trainer saves its metrics, and use the run as a context manager around
  training, so that it ends marked failed if training raises.

  Args:
    config: the trainer's config, recorded as the run's `trainer` config
      (`config_record`) and whole, as fiddle prints it, in its
      `FIDDLE_CONFIG_FILE`.
    experiment_dir: the training run's directory, which keeps the wandb run's
      id (`RUN_ID_FILE`) and, if local, wandb's local files
      (`wandb_directory`).
    entity: the wandb user or team the run is logged to.
    project: the wandb project the run is logged to.
    name: the run's name on wandb.
    extra_config: more entries for the run's config, such as the state of the
      source the run runs; None for none. Its keys may not be those this
      function fills itself, `experiment_dir` and `trainer`.
    tags: the run's tags on wandb.

  Returns:
    The run, which logs against the trainer's step (`STEP_KEY`).

  Raises:
    ValueError: `experiment_dir` is empty, or `extra_config` has a key this
      function fills itself.
  """
  if not experiment_dir:
    raise ValueError('the experiment directory is empty: give the run one')
  extra_config = dict(extra_config or {})
  reserved = sorted(set(extra_config) & set(_RESERVED_CONFIG_KEYS))
  if reserved:
    raise ValueError(
        f'extra_config has the keys {reserved}, which start_run fills itself:'
        ' give those entries other names'
    )
  directory = wandb_directory(experiment_dir)
  os.makedirs(directory, exist_ok=True)
  run = wandb.init(
      entity=entity,
      project=project,
      name=name,
      id=_run_id(experiment_dir),
      resume='allow',
      dir=directory,
      tags=list(tags),
      config={
          'experiment_dir': experiment_dir,
          'trainer': config_record(config),
          **extra_config,
      },
  )
  run.define_metric(STEP_KEY)
  run.define_metric('*', step_metric=STEP_KEY)
  _save_fiddle_config(run, config)
  return run
