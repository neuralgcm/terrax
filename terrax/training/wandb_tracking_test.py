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

import collections
import importlib.util
import os
import shutil
from unittest import mock
import warnings

from absl.testing import absltest
import fiddle as fdl
import numpy as np
from terrax.training import trainer
from terrax.training import wandb_tracking


def _skip_without_wandb(test_case):
  """Skips `test_case` with a warning if wandb is not installed."""
  if importlib.util.find_spec('wandb') is None:
    message = 'wandb is not installed; skipping W&B tracking tests.'
    warnings.warn(message)
    test_case.skipTest(message)


_WANDB_OFFLINE = {'WANDB_MODE': 'offline', 'WANDB_SILENT': 'true'}


def _shared(dt, names):
  return dt, names


def _components(model, forcing, dt, offset, levels, mesh_shape):
  return model, forcing, dt, offset, levels, mesh_shape


def _wandb_config() -> fdl.Config:
  """Returns a config with a sub-config shared by two parents."""
  shared = fdl.Config(_shared, dt=1800.0, names=('temperature', 'salinity'))
  return fdl.Config(
      _components,
      model=shared,
      forcing=shared,
      dt=1800.0,
      offset=np.timedelta64(1, 'D'),
      levels=((0, 5), (5, 15)),
      mesh_shape=collections.OrderedDict(x=2, y=1),
  )


class WandbTrackingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _skip_without_wandb(self)
    self.enter_context(mock.patch.dict(os.environ, _WANDB_OFFLINE))
    self.experiment_dir = self.create_tempdir().full_path

  def _start(self, experiment_dir=None, **kwargs):
    return wandb_tracking.start_wandb_run(
        _wandb_config(),
        self.experiment_dir if experiment_dir is None else experiment_dir,
        entity='entity',
        project='project',
        name='name',
        **kwargs,
    )

  def test_relaunched_run_resumes_its_wandb_run(self):
    with self._start() as first:
      first_id = first.id
    with self._start() as relaunched:
      self.assertEqual(relaunched.id, first_id)
    with self._start(self.create_tempdir().full_path) as other:
      self.assertNotEqual(other.id, first_id)
    # An empty run id file, as left by an interrupted write, is replaced.
    interrupted = self.create_tempdir()
    run_id_file = interrupted.create_file(
        wandb_tracking.WANDB_RUN_ID_FILE, content=''
    )
    with self._start(interrupted.full_path) as replaced:
      self.assertTrue(replaced.id)
    self.assertEqual(run_id_file.read_text(), replaced.id)

  def test_only_coordinator_starts_a_run(self):
    self.enter_context(
        mock.patch.object(trainer, 'is_coordinator', return_value=False)
    )
    with mock.patch('wandb.init') as init:
      with self._start() as run:
        self.assertIsNone(run)
    init.assert_not_called()
    self.assertFalse(
        os.path.exists(
            os.path.join(self.experiment_dir, wandb_tracking.WANDB_RUN_ID_FILE)
        )
    )

  def test_start_wandb_run(self):
    sources = {'terrax': {'commit': 'b' * 40}}
    with self._start(extra_config={'sources': sources}, tags=['debug']) as run:
      self.assertEqual(run.config['trainer']['dt'], 1800.0)
      self.assertEqual(run.config['sources'], sources)
      self.assertEqual(run.tags, ('debug',))
      fiddle_config_path = os.path.join(
          run.dir, wandb_tracking.WANDB_FIDDLE_CONFIG_FILE
      )
      self.assertTrue(os.path.exists(fiddle_config_path))
    import wandb  # pylint: disable=g-import-not-at-top

    # A run that fails to start is finished rather than left active.
    with mock.patch.object(
        wandb_tracking,
        '_save_wandb_fiddle_config',
        side_effect=RuntimeError('Failed.'),
    ):
      with self.assertRaises(RuntimeError):
        self._start()
    self.assertIsNone(wandb.run)
    # A disabled run has no files directory, so it saves no config file.
    # wandb reads its environment once per session, so restart it around this.
    wandb.teardown()
    self.addCleanup(wandb.teardown)
    with mock.patch.dict(os.environ, {'WANDB_MODE': 'disabled'}):
      with self.assertLogs(level='WARNING'):
        with self._start() as run:
          self.assertTrue(run.disabled)

  def test_metrics_saver_logs_each_split_and_optional_json(self):
    metrics_dir = os.path.join(self.experiment_dir, 'metrics')
    saver = wandb_tracking.WandbMetricsSaver(
        trainer.JsonMetricsSaver(metrics_dir)
    )
    metrics = trainer.OnlineEvalMetrics(
        train={'loss': 0.25},
        eval={'loss': 0.5},
        eval_ema={'loss': 0.375},
        seconds_per_evaluation=3.0,
    )
    with self._start() as run:
      saver.save(99, metrics)
      self.assertEqual(run.summary[wandb_tracking.WANDB_STEP_KEY], 99)
      self.assertEqual(run.summary['train/loss'], 0.25)
      self.assertEqual(run.summary['eval/loss'], 0.5)
      self.assertEqual(run.summary['eval_ema/loss'], 0.375)
      self.assertEqual(run.summary['timing/seconds_per_evaluation'], 3.0)
    self.assertTrue(
        os.path.exists(os.path.join(metrics_dir, 'metrics_000099.json'))
    )

  def test_wandb_directory(self):
    self.assertEqual(
        wandb_tracking.wandb_directory(self.experiment_dir), self.experiment_dir
    )
    with mock.patch.dict(os.environ, {'WANDB_DIR': self.experiment_dir}):
      self.assertEqual(
          wandb_tracking.wandb_directory('gs://bucket/run'), self.experiment_dir
      )
    os.environ.pop('WANDB_DIR', None)
    with self.assertLogs(level='WARNING'):
      temporary = wandb_tracking.wandb_directory('gs://bucket/run')
    self.addCleanup(shutil.rmtree, temporary)

  def test_wandb_config_record(self):
    self.assertEqual(
        wandb_tracking.wandb_config_record(_wandb_config()),
        {
            'model.dt': 1800.0,
            'model.names': ['temperature', 'salinity'],
            # Recorded even though it equals `model.dt`.
            'dt': 1800.0,
            'offset': repr(np.timedelta64(1, 'D')),
            'levels[0]': [0, 5],
            'levels[1]': [5, 15],
            # Not traversed by daglish, unlike a dict.
            'mesh_shape': repr(collections.OrderedDict(x=2, y=1)),
        },
    )


if __name__ == '__main__':
  absltest.main()
