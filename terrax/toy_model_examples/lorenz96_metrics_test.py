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
import jax
import numpy as np
from terrax.metrics import aggregation
from terrax.metrics import deterministic_metrics
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_metrics
from terrax.toy_model_examples import lorenz96
from terrax.toy_model_examples import lorenz96_metrics


class Lorenz96MetricsTest(absltest.TestCase):

  def test_rank_histogram_is_flat_for_exchangeable_members(self):
    rng = np.random.RandomState(0)
    samples = rng.normal(size=(5, 4000))
    realization = cx.SizedAxis('realization', 4)
    time = cx.SizedAxis('time', 4000)
    predictions = {'x': cx.field(samples[:4], realization, time)}
    targets = {'x': cx.field(samples[4], time)}
    evaluator = evaluators.Evaluator(
        metrics={
            'hist': lorenz96_metrics.RankHistogram(ensemble_dim='realization')
        },
        aggregators=aggregation.Aggregator(dims_to_reduce=('time',)),
    )
    hist = evaluator.evaluate_metrics(predictions, targets)['hist']['x']
    self.assertEqual(hist.dims, ('rank',))
    np.testing.assert_array_equal(hist.axes['rank'].ticks, np.arange(5))
    np.testing.assert_allclose(float(hist.data.sum()), 1.0, atol=1e-5)
    np.testing.assert_allclose(hist.data, 0.2, atol=0.03)

  def test_rank_histogram_exact_bins_and_preserves_lead_time(self):
    ens = cx.SizedAxis('ensemble', 2)
    lead = cx.LabeledAxis('lead_time', np.array([1, 2]))
    sample = cx.SizedAxis('sample', 3)
    # Ensemble members are [0.0, 1.0] everywhere.
    preds = np.broadcast_to(np.array([0.0, 1.0])[:, None, None], (2, 2, 3))
    # Lead 1 targets: [-1, 0.5, 2] -> ranks [0, 1, 2].
    # Lead 2 targets: [-1, -2, 2]  -> ranks [0, 0, 2].
    targets = np.array([[-1.0, 0.5, 2.0], [-1.0, -2.0, 2.0]])
    evaluator = evaluators.Evaluator(
        metrics={'hist': lorenz96_metrics.RankHistogram()},
        aggregators=aggregation.Aggregator(dims_to_reduce=('sample',)),
    )
    hist = evaluator.evaluate_metrics(
        {'x': cx.field(preds, ens, lead, sample)},
        {'x': cx.field(targets, lead, sample)},
    )['hist']['x']
    self.assertCountEqual(hist.dims, ('lead_time', 'rank'))
    np.testing.assert_allclose(
        hist.sel(lead_time=1).data, [1 / 3, 1 / 3, 1 / 3], atol=1e-6
    )
    np.testing.assert_allclose(
        hist.sel(lead_time=2).data, [2 / 3, 0.0, 1 / 3], atol=1e-6
    )

  def test_rank_histogram_excludes_nans(self):
    ens = cx.SizedAxis('ensemble', 2)
    sample = cx.SizedAxis('sample', 4)
    # Sample 0: valid, rank 2; Sample 1: target is NaN;
    # Sample 2: one ensemble member is NaN; Sample 3: valid, rank 1.
    preds = np.array(
        [[0.0, 0.0, np.nan, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32
    )
    targets = np.array([2.0, np.nan, 2.0, 0.5], dtype=np.float32)
    predictions = {'x': cx.field(preds, ens, sample)}
    target_fields = {'x': cx.field(targets, sample)}
    stat = lorenz96_metrics.RankHistogram()

    with self.subTest('skipna_false_propagates_nan'):
      ev = evaluators.Evaluator(
          metrics={'hist': stat},
          aggregators=aggregation.Aggregator(
              dims_to_reduce=('sample',), skipna=False
          ),
      )
      hist = ev.evaluate_metrics(predictions, target_fields)['hist']['x']
      self.assertTrue(np.all(np.isnan(hist.data)))

    with self.subTest('skipna_true_excludes_invalid_samples'):
      ev = evaluators.Evaluator(
          metrics={'hist': stat},
          aggregators=aggregation.Aggregator(
              dims_to_reduce=('sample',), skipna=True
          ),
      )
      hist = ev.evaluate_metrics(predictions, target_fields)['hist']['x']
      np.testing.assert_allclose(hist.data, [0.0, 0.5, 0.5], atol=1e-6)

  def test_rank_histogram_validates_dims(self):
    ens = cx.SizedAxis('ensemble', 2)
    k = lorenz96.ring_axis(4)
    pred = cx.field(np.zeros((2, 4)), ens, k)
    target = cx.field(np.zeros((4,)), k)
    with self.subTest('missing_ensemble_dim'):
      with self.assertRaisesRegex(ValueError, 'must have'):
        lorenz96_metrics.RankHistogram('realization').compute(
            {'x': pred}, {'x': target}
        )
    with self.subTest('ensemble_dim_on_target'):
      with self.assertRaisesRegex(ValueError, 'must not have'):
        lorenz96_metrics.RankHistogram('ensemble').compute(
            {'x': pred}, {'x': pred}
        )
    with self.subTest('rank_dim_collision'):
      with self.assertRaisesRegex(ValueError, 'already exists'):
        lorenz96_metrics.RankHistogram('ensemble', rank_dim='k').compute(
            {'x': pred}, {'x': target}
        )

  def test_harmonics_power_spectrum_with_product_statistic(self):
    k = lorenz96.ring_axis(16)
    batch = cx.SizedAxis('batch', 3)
    phase = np.arange(3)[:, None]
    x = np.cos(2 * np.pi * 2 * np.arange(16) / 16 + phase)
    fields = {'x': cx.field(x, batch, k)}
    power_stat = deterministic_metrics.ProductStatistic(
        x_is_prediction=True, y_is_target=False, product_dims=('part',)
    )
    evaluator = evaluators.Evaluator(
        metrics={'power': power_stat},
        aggregators=aggregation.Aggregator(dims_to_reduce=('batch',)),
        getters=lorenz96.Harmonics('k'),
    )
    power = evaluator.evaluate_metrics(fields, fields)['power']['x']
    self.assertEqual(power.dims, ('wavenumber',))
    # A unit cosine on N=16 points has power N/4 = 4 at wavenumber 2 (ortho).
    np.testing.assert_allclose(power.sel(wavenumber=2).data, 4.0, rtol=1e-5)
    np.testing.assert_allclose(
        np.delete(power.data, 2), 0.0, atol=1e-5
    )

  def test_patches_as_evaluator_getter(self):
    """Energy score on centered patches sees correlations CRPS is blind to."""
    sample, j = cx.SizedAxis('sample', 4000), lorenz96.ring_axis(6, 'j')
    ensemble = cx.SizedAxis('ensemble', 4)
    rng = np.random.RandomState(0)
    target_data = np.repeat(rng.normal(size=(4000, 1)), 6, axis=1)
    targets = {'y': cx.field(target_data, sample, j)}
    smooth = np.repeat(rng.normal(size=(4000, 4, 1)), 6, axis=2)
    rough = rng.normal(size=(4000, 4, 6))
    evaluator = evaluators.Evaluator(
        metrics={
            'crps': probabilistic_metrics.CRPS(),
            'energy': probabilistic_metrics.EnergyScore(event_dims=('patch',)),
        },
        aggregators=aggregation.Aggregator(dims_to_reduce=('sample', 'j')),
        getters={'crps': None, 'energy': lorenz96.Patches('j', size=3)},
    )
    scores = {}
    for name, data in [('smooth', smooth), ('rough', rough)]:
      predictions = {'y': cx.field(data, sample, ensemble, j)}
      values = evaluator.evaluate_metrics(predictions, targets)
      scores[name] = {k: float(v['y'].data) for k, v in values.items()}
    self.assertAlmostEqual(
        scores['smooth']['crps'], scores['rough']['crps'], delta=0.02
    )
    self.assertGreater(
        scores['rough']['energy'], scores['smooth']['energy'] + 0.03
    )


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
