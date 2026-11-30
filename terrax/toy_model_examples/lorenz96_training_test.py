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
import coordax as cx
from flax import nnx
import jax
import numpy as np
from terrax.core import api
from terrax.core import checkpointing
from terrax.core import coordinates
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.toy_model_examples import lorenz96
from terrax.toy_model_examples import lorenz96_configurations
from terrax.toy_model_examples import lorenz96_training
from terrax.training import model_calibrators


class Lorenz96TrainingTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    truth = lorenz96_configurations.two_scale_truth(k_size=8, j_size=4)
    cls.data = lorenz96_training.simulate_dataset(
        truth, steps=48, burn_in_steps=8, seed=1
    )
    cls.k = lorenz96.ring_axis(8)
    cls.kj = cx.coords.compose(cls.k, lorenz96.ring_axis(4, 'j'))
    cls.slow_inputs = {'slow': {'x': cls.k, 'time': cx.Scalar()}}

  def test_simulate_dataset(self):
    data = self.data
    self.assertEqual(set(data), {'slow', 'fast'})
    self.assertEqual(data['slow']['x'].dims, ('time', 'k'))
    self.assertEqual(data['fast']['y'].dims, ('time', 'k', 'j'))
    self.assertEqual(data['slow'].sizes['time'], 48)
    self.assertEqual(data['slow'].time.values[0], lorenz96_training.START_TIME)
    spacing = np.diff(data['slow'].time.values)
    np.testing.assert_array_equal(spacing, np.timedelta64(6, 'h'))
    self.assertTrue(np.all(np.isfinite(data['slow']['x'].values)))
    other = lorenz96_training.simulate_dataset(
        lorenz96_configurations.two_scale_truth(k_size=8, j_size=4),
        steps=4,
        seed=2,
    )
    self.assertFalse(np.allclose(other['slow']['x'][0], data['slow']['x'][0]))

  def test_rollout_inputs_spec(self):
    timedelta = np.timedelta64(6, 'h')
    spec = lorenz96_training.rollout_inputs_spec(
        self.slow_inputs,
        {'slow': {'x': self.k}, 'fast': {'y': self.kj}},
        3,
        timedelta,
    )
    lead_times = coordinates.TimeDelta(np.arange(4) * timedelta)
    self.assertEqual(spec['slow']['x'], cx.coords.compose(lead_times, self.k))
    self.assertEqual(spec['slow']['time'], lead_times)
    self.assertEqual(spec['fast']['y'], cx.coords.compose(lead_times, self.kj))
    with self.assertRaisesRegex(ValueError, 'Conflicting coordinates'):
      lorenz96_training.rollout_inputs_spec(
          self.slow_inputs, {'slow': {'x': self.kj}}, 3, timedelta
      )

  def test_make_trainer_runs(self):
    model = api.Model.from_fiddle_config(
        lorenz96_configurations.parameterized_model.as_buildable(
            k_size=8, hidden_size=8
        )
    )
    before = jax.tree.leaves(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    loss = evaluators.NestedEvaluators({
        'slow': evaluators.Evaluator(
            metrics={'crps': probabilistic_losses.CRPS()},
            aggregators=aggregation.Aggregator(
                dims_to_reduce=('ensemble', 'batch', 'k')
            ),
        )
    })
    rollout_trainer = lorenz96_training.make_trainer(
        model,
        self.data,
        init_inputs_spec=self.slow_inputs,
        queries_spec={'slow': {'x': self.k}},
        loss=loss,
        stage_steps=(2, 2),
        rollout_steps=(1, 2),
        eval_rollout_steps=3,
        batch_size=2,
        eval_every=2,
        eval_batches=1,
        experiment_dir=self.create_tempdir().full_path,
    )
    self.assertIsNone(rollout_trainer.spmd_mesh)
    rollout_trainer.run_training()
    after = jax.tree.leaves(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    self.assertFalse(all(np.allclose(a, b) for a, b in zip(before, after)))
    df = rollout_trainer.online_metrics_saver.to_dataframe()
    self.assertEqual(set(df.columns), {'step', 'split', 'metric', 'value'})
    self.assertIn('eval.slow.rmse/x', set(df.metric))
    self.assertIn('eval.slow.crps/x', set(df.metric))

  def test_fine_tune_y_operator_only(self):
    config = lorenz96_configurations.parameterized_model.as_buildable(
        k_size=8, hidden_size=8
    )
    core = api.Model.from_fiddle_config(config)
    ckpt_path = os.path.join(self.create_tempdir().full_path, 'core')
    checkpointing.save_checkpoint(core, ckpt_path)
    model = api.Model.from_fiddle_config(
        lorenz96_configurations.with_y_operator(
            config, j_size=4, hidden_size=8, noise=None
        )
    )
    loss = evaluators.NestedEvaluators({
        'fast': evaluators.Evaluator(
            metrics={'mse': deterministic_losses.MSE()},
            aggregators=aggregation.Aggregator(
                dims_to_reduce=('ensemble', 'batch', 'k', 'j')
            ),
        )
    })
    rollout_trainer = lorenz96_training.make_trainer(
        model,
        self.data,
        init_inputs_spec=self.slow_inputs,
        queries_spec={'fast': {'y': self.kj}},
        loss=loss,
        stage_steps=(2,),
        rollout_steps=(1,),
        eval_rollout_steps=2,
        batch_size=2,
        eval_every=2,
        eval_batches=1,
        calibration_modules=[
            model_calibrators.SetVariableTags('operators.fast', 'trainable'),
            model_calibrators.LoadModelComponentParams(
                None, ckpt_path, load_subset=True
            ),
        ],
        trainable_parameters_filter=nnx.WithTag('trainable'),
        experiment_dir=self.create_tempdir().full_path,
    )
    rollout_trainer.run_training()
    core_params = nnx.to_pure_dict(nnx.state(core.parameterizations, nnx.Param))
    params = nnx.to_pure_dict(nnx.state(model.parameterizations, nnx.Param))
    jax.tree.map(np.testing.assert_array_equal, core_params, params)
    df = rollout_trainer.online_metrics_saver.to_dataframe()
    self.assertIn('eval.fast.rmse/y', set(df.metric))


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
