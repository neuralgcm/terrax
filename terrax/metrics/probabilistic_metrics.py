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

"""Defines probabilistic metrics."""

from __future__ import annotations
from collections.abc import Sequence
import dataclasses
import functools
import operator
from typing import Literal
import coordax as cx
import jax
import jax.numpy as jnp
from terrax.metrics import base

EventReduction = Literal['sum', 'mean', 'nanmean']
_EVENT_REDUCTIONS = ('sum', 'mean', 'nanmean')


def _validate_ens_dim(predictions: cx.Field, ens_dim: str) -> None:
  if ens_dim not in predictions.dims:
    raise ValueError(f'Prediction field must have an "{ens_dim}" axis.')


def _validate_event_dims(
    field: cx.Field, event_dims: Sequence[str | cx.Coordinate]
) -> None:
  missing = [dim for dim in event_dims if not cx.contains_dims(field, dim)]
  if missing:
    raise ValueError(
        f'Event dims {missing} are not dimensions of a field with'
        f' {field.dims=} and {field.axes=}.'
    )


def _abs_beta(x: cx.Field, beta: float) -> cx.Field:
  if beta >= 1:
    abs_fn = cx.cmap(jnp.abs)
  else:
    abs_fn = cx.cmap(lambda x: base.safe_sqrt(x**2))
  return abs_fn(x) ** beta


def _validate_delta(delta: float) -> None:
  if delta < 0.0:
    raise ValueError(f'delta must be non-negative, got {delta=}')


def _zero_safe_power(x: jax.Array, power: float) -> jax.Array:
  """Computes `x**power` for `x >= 0`, with zero gradient at exactly zero.

  For `power < 1` the derivative of `x**power` is infinite at zero, which turns
  into NaN gradients of norms `sqrt(sum(r**2))` at `r == 0`. Unlike
  `base.safe_sqrt`, which also zeroes gradients for small positive `x`, the
  exact gradient is kept everywhere else, so that norms of small-valued inputs
  still provide a training signal. For kernels `‖r‖^β` with `β < 1` this exact
  gradient is unbounded as `‖r‖` approaches zero.

  Args:
    x: Non-negative values.
    power: Exponent.

  Returns:
    `x**power`.
  """
  is_zero = x == 0
  safe_x = jnp.where(is_zero, 1.0, x)
  return jnp.where(is_zero, 0.0, safe_x**power)


def _reduce_event_sq(
    x_sq: cx.Field,
    event_dims: Sequence[str | cx.Coordinate],
    event_reduction: EventReduction,
    valid_count: cx.Field | None,
) -> cx.Field:
  """Reduces squared errors `x_sq` across `event_dims`."""
  if event_reduction == 'sum':
    return cx.reduce(jnp.sum, x_sq, *event_dims)
  if event_reduction == 'mean':
    return cx.reduce(jnp.mean, x_sq, *event_dims)
  if event_reduction == 'nanmean':
    assert valid_count is not None
    sum_sq = cx.reduce(jnp.sum, x_sq, *event_dims)
    div_safe = lambda s, c: s / jnp.where(c > 0, c, 1).astype(s.dtype)
    return cx.cmap(div_safe, out_axes=sum_sq.dims)(sum_sq, valid_count)
  raise ValueError(f'Unknown {event_reduction=}')


def _prepare_nanmean_field(
    field: cx.Field,
    valid: cx.Field,
) -> cx.Field:
  """Replaces invalid entries (`~valid`) of `field` with zeros safely for AD."""
  zero_invalid = lambda a, v: jnp.where(v, a, jnp.zeros((), a.dtype))
  return cx.cmap(zero_invalid, out_axes=field.dims)(field, valid)


def _mask_empty_events(
    stat: cx.Field,
    valid_count: cx.Field,
) -> cx.Field:
  """Sets `stat` to NaN wherever `valid_count == 0`."""
  mask_empty = lambda s, ok: jnp.where(ok, s, jnp.asarray(jnp.nan, s.dtype))
  return cx.cmap(mask_empty, out_axes=stat.dims)(stat, valid_count > 0)


def _kernel(
    x: cx.Field,
    beta: float,
    delta: float,
    event_dims: Sequence[str | cx.Coordinate],
    event_reduction: EventReduction = 'sum',
    valid_count: cx.Field | None = None,
) -> cx.Field:
  """Computes `(r + δ²)^(β/2) - δ^β` where `r` reduces `x²` over `event_dims`.

  For `event_reduction='sum'`, `r = ‖x‖²` is the squared Euclidean norm of `x`
  over `event_dims` (reducing to `|x|` without event dimensions). For `'mean'`
  and `'nanmean'`, `r` is the mean of `x²` over all or valid event entries, so
  constant errors have scale independent of event size and `delta` stays in
  per-entry units of `x`. For `delta == 0` the kernel is `r^(β/2)`. For
  `delta > 0` and `beta == 1` it is the pseudo-Huber function
  `sqrt(r + δ²) - δ`. For `beta` in `(0, 2]` the kernel is conditionally
  negative definite for any `delta >= 0` (a Bernstein function of `r`), so
  energy-like scores built from it remain proper scoring rules.

  Args:
    x: Input field (already zeroed on invalid entries when
      `event_reduction == 'nanmean'`).
    beta: Power parameter of the kernel.
    delta: Smoothing scale of the kernel, in units of the inputs. Must be
      non-negative.
    event_dims: Dimensions of `x` over which squared values are reduced.
    event_reduction: Reduction across `event_dims` (`'sum'`, `'mean'`, or
      `'nanmean'`).
    valid_count: Count of valid entries per event, required when `event_dims` is
      non-empty and `event_reduction == 'nanmean'`.

  Returns:
    The kernel function applied to the input field, without `event_dims`.
  """
  _validate_delta(delta)
  if delta == 0.0:
    if not event_dims:
      return _abs_beta(x, beta)
    squared_norm = _reduce_event_sq(
        x * x, event_dims, event_reduction, valid_count
    )
    norm_power = functools.partial(_zero_safe_power, power=beta / 2)
    return cx.cmap(norm_power)(squared_norm)

  scaled_squared_norm = (x / delta) ** 2
  if event_dims:
    scaled_squared_norm = _reduce_event_sq(
        scaled_squared_norm, event_dims, event_reduction, valid_count
    )

  def kernel_fn(r):
    # Equivalent to δ^β ((1 + r)^(β/2) - 1) for r = ‖x/δ‖², but without the
    # catastrophic cancellation of the direct form for r << 1 (e.g. in float32).
    return delta**beta * jnp.expm1(0.5 * beta * jnp.log1p(r))

  return cx.cmap(kernel_fn)(scaled_squared_norm)


def _flip_2_ens_spread(
    x: cx.Field,
    ens_dim: str,
    beta: float,
    delta: float = 0.0,
    event_dims: Sequence[str | cx.Coordinate] = (),
    event_reduction: EventReduction = 'sum',
    valid_count: cx.Field | None = None,
) -> cx.Field:
  """Computes spread for exactly 2 ensemble members using jnp.flip."""
  if x.named_shape[ens_dim] != 2:
    raise ValueError(
        '_flip_2_ens_spread requires exactly 2 ensemble members, got'
        f' {x.named_shape[ens_dim]}'
    )
  x_prime = cx.cmap(jnp.flip)(x.untag(ens_dim)).tag(ens_dim)
  kernel = _kernel(
      x - x_prime, beta, delta, event_dims, event_reduction, valid_count
  )
  return cx.cmap(jnp.mean)(kernel.untag(ens_dim))


def _sort_ens_spread(
    x: cx.Field, ens_dim: str, beta: float, delta: float = 0.0
) -> cx.Field:
  """Computes unbiased expected pairwise difference using sorted members."""
  if beta != 1.0 or delta != 0.0:
    raise ValueError(
        f'_sort_ens_spread only supports beta=1.0, delta=0.0, got {beta=},'
        f' {delta=}'
    )
  n = x.named_shape[ens_dim]
  if n < 2:
    raise ValueError('_sort_ens_spread requires at least 2 ensemble members.')

  def fair_spread_fn(arr):
    arr_sorted = jnp.sort(arr)
    i = jnp.arange(1, n + 1, dtype=arr.dtype)
    weights = 2 * i - n - 1
    return jnp.sum(weights * arr_sorted) * 2.0 / (n * (n - 1))

  return cx.cmap(fair_spread_fn)(x.untag(ens_dim))


def _all_pairs_ens_spread(
    x: cx.Field,
    ens_dim: str,
    beta: float,
    delta: float = 0.0,
    event_dims: Sequence[str | cx.Coordinate] = (),
    event_reduction: EventReduction = 'sum',
    valid_count: cx.Field | None = None,
) -> cx.Field:
  """Computes unbiased expected pairwise difference over rolling shifts."""
  n = x.named_shape[ens_dim]
  if n < 2:
    raise ValueError(
        '_all_pairs_ens_spread requires at least 2 ensemble members.'
    )
  roll_m = cx.cmap(lambda arr, m: jnp.roll(arr, m, axis=0))

  def shift_spread(shift):
    x_shifted = roll_m(x.untag(ens_dim), shift).tag(ens_dim)
    kernel = _kernel(
        x - x_shifted, beta, delta, event_dims, event_reduction, valid_count
    )
    return cx.cmap(jnp.mean)(kernel.untag(ens_dim))

  total_spread = functools.reduce(
      operator.add, (shift_spread(s) for s in range(1, n))
  )
  return total_spread * (1.0 / (n - 1))


def _ring_chain_ens_spread(
    x: cx.Field,
    ens_dim: str,
    beta: float,
    delta: float = 0.0,
    event_dims: Sequence[str | cx.Coordinate] = (),
    event_reduction: EventReduction = 'sum',
    valid_count: cx.Field | None = None,
) -> cx.Field:
  """Computes unbiased expected pairwise difference using ring chaining."""
  n = x.named_shape[ens_dim]
  if n < 2:
    raise ValueError(
        '_ring_chain_ens_spread requires at least 2 ensemble members.'
    )
  roll_once = cx.cmap(lambda arr: jnp.roll(arr, 1, axis=0))

  total_spread = None
  curr_x = x
  for _ in range(1, n):
    curr_x = roll_once(curr_x.untag(ens_dim)).tag(ens_dim)
    kernel = _kernel(
        x - curr_x, beta, delta, event_dims, event_reduction, valid_count
    )
    spread_s = cx.cmap(jnp.mean)(kernel.untag(ens_dim))
    if total_spread is None:
      total_spread = spread_s
    else:
      total_spread = total_spread + spread_s

  return total_spread * (1.0 / (n - 1))  # pyrefly: ignore[bad-return, unsupported-operation]


def _kernel_name_suffix(
    beta: float,
    delta: float,
    event_dims: Sequence[str | cx.Coordinate],
    event_reduction: EventReduction = 'sum',
) -> str:
  """Returns the suffix identifying kernel parameters in statistic names."""
  suffix = f'_beta_{beta}'
  if delta != 0.0:
    suffix += f'_delta_{delta}'
  if event_dims:
    if event_reduction != 'sum':
      suffix += f'_{event_reduction}'
    # The norm does not depend on the order of event dimensions.
    suffix += '_event_' + '_'.join(sorted(base.dim_names(event_dims)))
  return suffix


def _as_event_dims(
    event_dims: Sequence[str | cx.Coordinate],
) -> tuple[str | cx.Coordinate, ...]:
  """Returns `event_dims` as a tuple, rejecting a single dimension name."""
  if isinstance(event_dims, str):
    raise TypeError(
        'event_dims must be a sequence of dimension names or coordinates,'
        f' got the string {event_dims!r}.'
    )
  return tuple(event_dims)


def _validate_kernel_args(
    ens_dim: str,
    delta: float,
    event_dims: tuple[str | cx.Coordinate, ...],
    event_reduction: EventReduction = 'sum',
) -> None:
  """Validates kernel smoothing and event dimension parameters."""
  _validate_delta(delta)
  if event_reduction not in _EVENT_REDUCTIONS:
    raise ValueError(
        f'event_reduction must be one of {_EVENT_REDUCTIONS}, got'
        f' {event_reduction!r}'
    )
  names = base.dim_names(event_dims)
  if ens_dim in names:
    raise ValueError(f'{event_dims=} must not include the {ens_dim=}.')
  if len(set(names)) != len(names):
    raise ValueError(f'{event_dims=} must not repeat dimensions.')


@dataclasses.dataclass
class EnergySkill(base.PerVariableStatistic):
  """Statistic for the skill term of an energy-like score: E[ρ(X - Y)].

  With X, X' two i.i.d. predictions and Y the target, the skill is defined as
  the expected error against the target. In a 2-member ensemble setting, this
  is computed as:
    Skill = 0.5 * (ρ(X - Y) + ρ(X' - Y))
  where ρ(r) = (q(r) + δ²)^(β/2) - δ^β and q(r) reduces squared errors over
  `event_dims` via `event_reduction` (`‖r‖²` for `'sum'`, mean squared error for
  `'mean'` and `'nanmean'`; `|r|²` without event dimensions). ρ reduces to
  `q(r)^(β/2)` for δ = 0 and to the pseudo-Huber function `sqrt(q(r) + δ²) - δ`
  for β = 1.

  When β=1, δ=0 and there are no event dimensions, this is the skill term for
  the CRPS. For an energy score based on this statistic to be strictly proper,
  beta must belong to `(0, 2)`.

  Attributes:
    ensemble_dim: Name of the ensemble dimension in predictions.
    beta: Power parameter of the kernel.
    delta: Smoothing scale of the kernel, in units of the inputs. Must be
      non-negative. Zero recovers the ‖r‖^β kernel; positive values make the
      gradient continuous at zero error (behaving like ‖r‖² / (2δ) for ‖r‖ << δ)
      while leaving errors ‖r‖ >> δ essentially unchanged.
    event_dims: Dimensions of predictions and targets that form a single
      (vector-valued) event.
    event_reduction: How squared errors are reduced across `event_dims`:
      - `'sum'`: Sum of squares (Euclidean norm `‖r‖`). Any NaN in an event
        propagates to the whole event.
      - `'mean'`: Mean of squares (`‖r‖ / sqrt(event_size)`), keeping constant
        errors and `delta` commensurate across event sizes.
      - `'nanmean'`: Mean of squares over entries where `targets` is non-NaN,
        returning NaN only when all entries in an event are NaN.
  """

  ensemble_dim: str = 'ensemble'
  beta: float = 1.0
  delta: float = 0.0
  event_dims: Sequence[str | cx.Coordinate] = ()
  event_reduction: EventReduction = 'sum'

  def __post_init__(self):
    self.event_dims = _as_event_dims(self.event_dims)
    _validate_kernel_args(
        self.ensemble_dim, self.delta, self.event_dims, self.event_reduction
    )

  @property
  def unique_name(self) -> str:
    suffix = _kernel_name_suffix(
        self.beta, self.delta, self.event_dims, self.event_reduction
    )
    return f'EnergySkill_{self.ensemble_dim}{suffix}'

  def _compute_per_variable(
      self, predictions: cx.Field, targets: cx.Field
  ) -> cx.Field:
    """Computes E[ρ(prediction - target)] over the ensemble axis."""
    _validate_ens_dim(predictions, self.ensemble_dim)
    _validate_event_dims(predictions, self.event_dims)
    _validate_event_dims(targets, self.event_dims)
    valid_count = None
    if self.event_dims and self.event_reduction == 'nanmean':
      valid = cx.cmap(lambda y: ~jnp.isnan(y))(targets)
      predictions = _prepare_nanmean_field(predictions, valid)
      targets = _prepare_nanmean_field(targets, valid)
      valid_count = cx.reduce(
          jnp.sum, valid.astype(jnp.int32), *self.event_dims
      )
    targets = targets.broadcast_like(predictions)
    err = predictions - targets
    kernel = _kernel(
        err,
        self.beta,
        self.delta,
        self.event_dims,
        event_reduction=self.event_reduction,
        valid_count=valid_count,
    )
    skill = cx.cmap(jnp.mean)(kernel.untag(self.ensemble_dim))
    if valid_count is not None:
      skill = _mask_empty_events(skill, valid_count)
    return skill


@dataclasses.dataclass
class EnergySpread(base.PerVariableStatistic):
  """Statistic for the spread term of an energy-like score: E[ρ(X - X')].

  With X, X' two i.i.d. predictions, the spread is defined as the expected
  difference between predictions under the kernel
  ρ(r) = (q(r) + δ²)^(β/2) - δ^β (see `EnergySkill`).

  Attributes:
    ensemble_dim: Name of the ensemble dimension in predictions.
    beta: Power parameter for the energy spread calculation.
    broadcast_target_nans: If True, ensures computed spread becomes NaN at
      locations where target fields are NaN (masking unobserved targets). With
      `event_dims` and `event_reduction != 'nanmean'`, a NaN anywhere in an
      event masks the whole event; with `'nanmean'`, pairwise differences are
      restricted to entries where `targets` is non-NaN and become NaN only when
      all entries in the event are NaN.
    algorithm: Method used to compute the expected pairwise difference. Options:
      - 'auto': Dynamically selects optimal algorithm ('flip' for n=2; for n>2
        'sort' on CPU if it is supported, 'all_pairs' otherwise).
      - 'all_pairs': Evaluates pairwise differences via sequential shifts.
      - 'ring_chain': Similar to 'all_pairs', but uses sequential ring shifts.
      - 'flip': Evaluates difference with reversed array (for n=2 only).
      - 'sort': Evaluates difference using sorted predictions (beta=1.0,
        delta=0.0 and no event dimensions only).
    delta: Smoothing scale of the kernel (see `EnergySkill`). Must match the
      `delta` of the skill term for the resulting score to be proper.
    event_dims: Dimensions of predictions that form a single event (see
      `EnergySkill`). Must match the `event_dims` of the skill term.
    event_reduction: Reduction across `event_dims` (see `EnergySkill`). Must
      match `event_reduction` of the skill term for properness. `'nanmean'`
      requires `broadcast_target_nans=True`.
  """

  ensemble_dim: str = 'ensemble'
  beta: float = 1.0
  broadcast_target_nans: bool = False
  algorithm: str = 'auto'
  delta: float = 0.0
  event_dims: Sequence[str | cx.Coordinate] = ()
  event_reduction: EventReduction = 'sum'

  def __post_init__(self):
    self.event_dims = _as_event_dims(self.event_dims)
    _validate_kernel_args(
        self.ensemble_dim, self.delta, self.event_dims, self.event_reduction
    )
    if self.event_reduction == 'nanmean' and not self.broadcast_target_nans:
      raise ValueError(
          "EnergySpread with event_reduction='nanmean' requires"
          ' broadcast_target_nans=True.'
      )
    if self.algorithm == 'sort' and not self._supports_sort:
      raise ValueError(
          'sort algorithm only supports beta=1.0, delta=0.0 and no event'
          f' dims, got {self.beta=}, {self.delta=}, {self.event_dims=}'
      )

  @property
  def _supports_sort(self) -> bool:
    return self.beta == 1.0 and self.delta == 0.0 and not self.event_dims

  @property
  def unique_name(self) -> str:
    suffix = _kernel_name_suffix(
        self.beta, self.delta, self.event_dims, self.event_reduction
    )
    return f'EnergySpread_{self.ensemble_dim}{suffix}'

  def _compute_per_variable(
      self, predictions: cx.Field, targets: cx.Field
  ) -> cx.Field:
    """Computes E[ρ(prediction - prediction')] over the ensemble axis."""
    ens_dim = self.ensemble_dim
    beta = self.beta
    delta = self.delta
    event_dims = self.event_dims
    event_reduction = self.event_reduction
    _validate_ens_dim(predictions, ens_dim)
    _validate_event_dims(predictions, event_dims)

    valid_count = None
    if event_dims and event_reduction == 'nanmean':
      _validate_event_dims(targets, event_dims)
      valid = cx.cmap(lambda y: ~jnp.isnan(y))(targets)
      predictions = _prepare_nanmean_field(predictions, valid)
      valid_count = cx.reduce(jnp.sum, valid.astype(jnp.int32), *event_dims)

    spread_kwargs = dict(
        beta=beta,
        delta=delta,
        event_dims=event_dims,
        event_reduction=event_reduction,
        valid_count=valid_count,
    )
    if self.algorithm == 'flip':
      spread = _flip_2_ens_spread(predictions, ens_dim, **spread_kwargs)
    elif self.algorithm == 'sort':
      spread = _sort_ens_spread(predictions, ens_dim, beta, delta)
    elif self.algorithm == 'all_pairs':
      spread = _all_pairs_ens_spread(predictions, ens_dim, **spread_kwargs)
    elif self.algorithm == 'ring_chain':
      spread = _ring_chain_ens_spread(predictions, ens_dim, **spread_kwargs)
    elif self.algorithm == 'auto':
      if predictions.named_shape[ens_dim] == 2:
        spread = _flip_2_ens_spread(predictions, ens_dim, **spread_kwargs)
      elif self._supports_sort:
        default_fn = functools.partial(
            _all_pairs_ens_spread, ens_dim=ens_dim, **spread_kwargs
        )
        cpu_fn = functools.partial(
            _sort_ens_spread, ens_dim=ens_dim, beta=beta, delta=delta
        )
        spread = jax.lax.platform_dependent(
            predictions, cpu=cpu_fn, default=default_fn
        )
      else:
        spread = _all_pairs_ens_spread(predictions, ens_dim, **spread_kwargs)
    else:
      raise ValueError(f'Unknown algorithm: {self.algorithm}')

    if valid_count is not None:
      spread = _mask_empty_events(spread, valid_count)
    elif self.broadcast_target_nans:
      # Ensure spread is nan where targets are nan (anywhere in the event).
      _validate_event_dims(targets, event_dims)
      target_nans = 0.0 * targets
      if event_dims:
        target_nans = cx.reduce(jnp.sum, target_nans, *event_dims)
      spread = spread + target_nans.broadcast_like(spread)
    return spread


@dataclasses.dataclass
class CRPS(base.PerVariableMetric):
  """Continuously Ranked Probability Score.

  CRPS takes the form (with E being expectation over the ensemble):
    CRPS = E[|X - Y|] - spread_term_weight * E[|X - X'|]
  where X, X' are i.i.d. predictions and Y is the target. This corresponds to
  the energy-like score with β=1. It can be thought of as the sum of
  component-wise energy score losses.

  With `delta > 0`, |r| is replaced in both terms by the pseudo-Huber kernel
  sqrt(r² + δ²) - δ, which is quadratic for |r| << δ and recovers |r| - δ for
  |r| >> δ. The resulting score is still proper (and tends to the fair squared
  error of the ensemble mean as δ grows), but has a continuous gradient at zero
  error, avoiding the ±1 gradient jumps of the L1 kernel when predictions
  bracket the target tightly (e.g. for 2-member ensembles). `delta` is in units
  of the inputs, so inputs should be normalized when using a shared value
  across variables.

  A naive implementation computes the total skill and spread as scalars and then
  subtracts them. However, this is unstable if Spread ≈ 2 * Skill. A more
  stable estimate is to compute the difference at each point first, and then
  aggregate:
    CRPS = Mean( E[|X-Y|] - spread_term_weight * E[|X-X'|] )
  The triangle inequality ensures the terms being averaged are non-negative
  when spread_term_weight=0.5 and delta=0. For delta > 0 the per-location
  terms can be slightly negative when predictions bracket the target (bounded
  below by -spread_term_weight * delta), while the expected score remains
  proper.

  This implementation uses separate Statistics for skill and spread, but
  combines them before any spatial aggregation, thus using the stable method.

  Based on formula 21 in [1]; http://shortn/_Lyu0etEy1F

  References:
    [1]: Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
         prediction, and estimation. Journal of the American statistical
         Association, 102(477), 359-378.

  Attributes:
    ensemble_dim: Name of the ensemble dimension in predictions.
    spread_term_weight: Weight of the spread term, 0.5 for the fair CRPS.
    delta: Smoothing scale of the pseudo-Huber kernel, see above.
    spread_algorithm: How the spread term is computed, see the ``algorithm``
      of `EnergySpread`.  All algorithms give the same values; they differ in
      speed and memory, e.g. ``'ring_chain'`` suits ensembles sharded over
      devices.
  """

  ensemble_dim: str = 'ensemble'
  spread_term_weight: float = 0.5
  delta: float = 0.0
  spread_algorithm: str = 'auto'

  def __post_init__(self):
    _validate_delta(self.delta)

  @property
  def statistics(self) -> dict[str, base.Statistic]:
    return {
        'skill': EnergySkill(
            ensemble_dim=self.ensemble_dim, beta=1.0, delta=self.delta
        ),
        'spread': EnergySpread(
            ensemble_dim=self.ensemble_dim,
            beta=1.0,
            broadcast_target_nans=True,
            algorithm=self.spread_algorithm,
            delta=self.delta,
        ),
    }

  def _values_from_mean_statistics_per_variable(
      self, statistic_values: dict[str, cx.Field]
  ) -> cx.Field:
    """Computes CRPS from skill and spread statistics."""
    # With X, X' two i.i.d. predictions,
    #   Skill  = E[|X-Y|^β]
    #   Spread = E[|X-X'|^β]
    # Then CRPS = Skill - spread_term_weight * Spread.
    # This subtraction is performed per-location, before spatial aggregation,
    # which is more numerically stable.
    return (
        statistic_values['skill']
        - self.spread_term_weight * statistic_values['spread']
    )


@dataclasses.dataclass
class EnergyScore(base.PerVariableMetric):
  """Energy score, a generalization of the CRPS to vector-valued events.

  The energy score takes the form (with E being expectation over the ensemble):
    ES = E[‖X - Y‖^β] - spread_term_weight * E[‖X - X'‖^β]
  where X, X' are i.i.d. predictions, Y is the target and ‖·‖ is the Euclidean
  norm over `event_dims`. It is a strictly proper scoring rule for β in (0, 2)
  and `spread_term_weight=0.5`, see formula 22 in [1]. Without event dimensions
  and with β=1 it is the `CRPS`.

  The CRPS scores each point separately and hence only constrains marginal
  distributions: it cannot tell apart ensembles that differ in how values at
  different points depend on each other. The energy score treats all values
  along `event_dims` as a single event, which makes it sensitive to such
  dependence, e.g. to spatial correlations within a patch of grid points. This
  sensitivity is limited and tends to degrade as events get larger [2], so
  events are best kept small, e.g. by scoring local patches that a transform
  stacks along a new dimension. All remaining dimensions are scored
  independently.

  All values of an event enter a single norm, so they should be commensurate,
  e.g. normalized by a transform applied to predictions and targets. The score
  also grows with the number of values in an event (like d^(β/2) for d values
  of similar magnitude), which matters when it is weighted against other terms
  of a loss. `event_dims` are reduced when the statistics are computed,
  hence weights and scales of an `Aggregator` that are defined along these
  dimensions are not applied.

  With `delta > 0`, ‖r‖^β is replaced in both terms by the smooth kernel
  (‖r‖² + δ²)^(β/2) - δ^β (see `CRPS`), which keeps the score proper. This is
  recommended when training with β < 1, for which gradients of ‖r‖^β are
  unbounded at small errors (without event dimensions they are instead set to
  zero below a small threshold, see `base.safe_sqrt`).

  References:
    [1]: Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
         prediction, and estimation. Journal of the American statistical
         Association, 102(477), 359-378.
    [2]: Pinson, P., & Tastu, J. (2013). Discrimination ability of the Energy
         score. Technical University of Denmark.

  Attributes:
    ensemble_dim: Name of the ensemble dimension in predictions.
    event_dims: Dimensions of predictions and targets that form a single event.
      The score is reduced over these dimensions.
    beta: Power parameter of the kernel, in (0, 2].
    spread_term_weight: Weight of the spread term.
    delta: Smoothing scale of the kernel, in units of the inputs. Must be
      non-negative.
    event_reduction: How squared errors are reduced across `event_dims`:
      `'sum'` (default Euclidean norm), `'mean'` (normalized by event size), or
      `'nanmean'` (mean over entries where `targets` is non-NaN, returning NaN
      only when an entire event is NaN; strictly proper on partially observed
      events).
  """

  ensemble_dim: str = 'ensemble'
  event_dims: Sequence[str | cx.Coordinate] = ()
  beta: float = 1.0
  spread_term_weight: float = 0.5
  delta: float = 0.0
  event_reduction: EventReduction = 'sum'

  def __post_init__(self):
    self.event_dims = _as_event_dims(self.event_dims)
    _validate_kernel_args(
        self.ensemble_dim, self.delta, self.event_dims, self.event_reduction
    )
    if not 0 < self.beta <= 2:
      raise ValueError(f'beta must be in (0, 2], got {self.beta=}')

  @property
  def statistics(self) -> dict[str, base.Statistic]:
    return {
        'skill': EnergySkill(
            ensemble_dim=self.ensemble_dim,
            beta=self.beta,
            delta=self.delta,
            event_dims=self.event_dims,
            event_reduction=self.event_reduction,
        ),
        'spread': EnergySpread(
            ensemble_dim=self.ensemble_dim,
            beta=self.beta,
            broadcast_target_nans=True,
            delta=self.delta,
            event_dims=self.event_dims,
            event_reduction=self.event_reduction,
        ),
    }

  def _values_from_mean_statistics_per_variable(
      self, statistic_values: dict[str, cx.Field]
  ) -> cx.Field:
    """Computes the energy score from skill and spread statistics."""
    return (
        statistic_values['skill']
        - self.spread_term_weight * statistic_values['spread']
    )


@dataclasses.dataclass
class EnsembleVariance(base.PerVariableStatistic):
  """Computes unbiased sample variance along the ensemble dimension."""

  ensemble_dim: str = 'ensemble'

  @property
  def unique_name(self) -> str:
    return f'EnsembleVariance_{self.ensemble_dim}'

  def _compute_per_variable(
      self, predictions: cx.Field, targets: cx.Field
  ) -> cx.Field:
    """Computes unbiased variance over the ensemble axis."""
    _validate_ens_dim(predictions, self.ensemble_dim)
    # ddof=1 for unbiased variance
    return cx.cmap(lambda x: jnp.var(x, ddof=1))(
        predictions.untag(self.ensemble_dim)
    )


@dataclasses.dataclass
class UnbiasedEnsembleMeanSquaredError(base.PerVariableStatistic):
  """Computes unbiased ensemble mean squared error."""

  ensemble_dim: str = 'ensemble'

  @property
  def unique_name(self) -> str:
    return f'UnbiasedEnsembleMeanSquaredError_{self.ensemble_dim}'

  def _compute_per_variable(
      self, predictions: cx.Field, targets: cx.Field
  ) -> cx.Field:
    """Computes unbiased ensemble mean squared error."""
    _validate_ens_dim(predictions, self.ensemble_dim)
    n = predictions.named_shape[self.ensemble_dim]
    predictions_mean = cx.cmap(jnp.mean)(predictions.untag(self.ensemble_dim))
    predictions_var = cx.cmap(lambda x: jnp.var(x, ddof=1))(
        predictions.untag(self.ensemble_dim)
    )
    biased_mse = (predictions_mean - targets) ** 2
    return biased_mse - predictions_var / n


@dataclasses.dataclass
class UnbiasedEnsembleMeanRMSE(base.PerVariableMetric):
  """Unbiased ensemble mean root mean squared error."""

  ensemble_dim: str = 'ensemble'

  @property
  def statistics(self) -> dict[str, base.Statistic]:
    return {'unbiased_mse': UnbiasedEnsembleMeanSquaredError(self.ensemble_dim)}

  def _values_from_mean_statistics_per_variable(
      self, statistic_values: dict[str, cx.Field]
  ) -> cx.Field:
    return cx.cmap(jnp.sqrt)(statistic_values['unbiased_mse'])


@dataclasses.dataclass
class UnbiasedSpreadSkillRatio(base.PerVariableMetric):
  """Unbiased spread-skill ratio."""

  ensemble_dim: str = 'ensemble'

  @property
  def statistics(self) -> dict[str, base.Statistic]:
    return {
        'variance': EnsembleVariance(self.ensemble_dim),
        'unbiased_mse': UnbiasedEnsembleMeanSquaredError(self.ensemble_dim),
    }

  def _values_from_mean_statistics_per_variable(
      self, statistic_values: dict[str, cx.Field]
  ) -> cx.Field:
    return cx.cmap(jnp.sqrt)(
        statistic_values['variance'] / statistic_values['unbiased_mse']
    )
