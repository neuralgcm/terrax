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

"""Evaluation statistics for the Lorenz-96 tutorials."""

from __future__ import annotations

import dataclasses

import coordax as cx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.metrics import base


@dataclasses.dataclass
class RankHistogram(base.PerVariableStatistic):
  """Empirical rank frequency of targets within an ensemble forecast.

  For each sample, computes the rank of the target among the `M` ensemble
  members (from `0`, below all members, to `M`, above all members) as a one-hot
  indicator along `rank_dim` of size `M + 1`. Averaging over sample dimensions
  with `aggregation.Aggregator` yields the normalized rank histogram: uniform
  `1 / (M + 1)` for a calibrated ensemble, U-shaped for underdispersed, and
  dome-shaped for overdispersed.

  Samples where `targets` or any ensemble member of `predictions` is `NaN`
  produce `NaN` across all rank bins so invalid samples are not counted into
  low ranks; pass `skipna=True` to `aggregation.Aggregator` to exclude them.

  Attributes:
    ensemble_dim: Name of the ensemble dimension on `predictions`.
    rank_dim: Name of the output rank axis.
  """

  ensemble_dim: str = 'ensemble'
  rank_dim: str = 'rank'

  @property
  def unique_name(self) -> str:
    return f'RankHistogram_{self.ensemble_dim}_{self.rank_dim}'

  def _compute_per_variable(
      self, predictions: cx.Field, targets: cx.Field
  ) -> cx.Field:
    if self.ensemble_dim not in predictions.dims:
      raise ValueError(
          f'Prediction field must have a {self.ensemble_dim!r} axis, got'
          f' {predictions.dims=}.'
      )
    if self.ensemble_dim in targets.dims:
      raise ValueError(
          f'Target field must not have {self.ensemble_dim!r} axis, got'
          f' {targets.dims=}.'
      )
    if self.rank_dim in predictions.dims or self.rank_dim in targets.dims:
      raise ValueError(
          f'{self.rank_dim!r} already exists in inputs: {predictions.dims=},'
          f' {targets.dims=}.'
      )
    size = predictions.named_shape[self.ensemble_dim]
    rank_axis = cx.LabeledAxis(self.rank_dim, np.arange(size + 1))

    def _one_hot_rank(pred, target):
      valid = ~jnp.isnan(target) & jnp.all(~jnp.isnan(pred))
      rank = jnp.sum(pred < target)
      one_hot = jax.nn.one_hot(rank, size + 1, dtype=jnp.float32)
      return jnp.where(valid, one_hot, jnp.nan)

    return cx.cmap(_one_hot_rank)(
        predictions.untag(self.ensemble_dim), targets
    ).tag(rank_axis)
