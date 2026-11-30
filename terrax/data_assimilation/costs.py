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
"""Cost terms for variational data assimilation.

The cost ``J`` of a window is the negative log density, up to a constant, of a
Gibbs (generalized Bayes) posterior over the controls ``u = (u_x, u_η)`` of the
model state and of the model noise:

  π_w(u | y) ∝ exp(-J(u)),
  J(u) = J_x(u_x) + J_η(u_η) + Σ_g w_g ℓ_g(u; y_g).

``J_x`` and ``J_η`` are the priors of the state and noise controls, and each
misfit ``ℓ_g`` compares the model's predictions of a group of observations
``y_g`` with the observations.  Misfits are proper scoring rules, which can be
evaluated from samples of the predicted observations without a likelihood, so
observation operators may be stochastic or learned.  With the log score (the
negative log likelihood) and unit weights ``w``, ``π_w`` is the Bayes
posterior.

Terms:

* `ControlPrior`: ``J_x`` or ``J_η`` as ``½‖u‖²``, for standardized controls.
* `NoisePrior`: ``J_η`` as ``-log p(η)`` of the noise tapes under the
  distributions of their samplers.
* `BackgroundMisfit`: ``J_x`` as a proper score of the state at the window
  start against a background ensemble.
* `ObservationMisfit`: ``ℓ_g`` via a ``terrax.metrics`` evaluator.

`Cost` composes named terms with their weights, and every term is a pure
function of a `WindowEvaluation`.  Terms are sums over observations rather than
means, so that a misfit grows with the number of observations as a log
likelihood does.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Mapping, Protocol, Sequence

import coordax as cx
import jax
import jax.numpy as jnp
from terrax.core import api
from terrax.core import pytree_utils
from terrax.core import typing
from terrax.data_assimilation import controls as controls_lib
from terrax.data_assimilation import tape_utils
from terrax.metrics import aggregation
from terrax.metrics import evaluators


Reduction = Literal['sum', 'mean']  # How evaluator outputs are aggregated.


@dataclasses.dataclass(frozen=True)
class WindowEvaluation:
  """Read-only view of one evaluation of the assimilation window.

  Cost terms receive this object and must not mutate anything on it.  `state`
  is the model state at the window start that produced `predictions`, and
  `model` is the model after the rollout (its noise tapes and tape positions
  reflect the draws consumed).

  Attributes:
    groups: Control groups holding the evaluated control values and the
      transforms that map them onto model state.
    state: Model state at the window start, after applying the controls.
    predictions: Model observations over the window, matching `targets`.
      Empty if the window scored the observations itself, see `aggregates`.
    targets: Observations that are assimilated.
    model: The model after the rollout over the window.
    aggregates: Aggregation states of the window's evaluator accumulated along
      the rollout by a ``windows.AggregatingWindow``, keyed like
      ``evaluator.evaluate(predictions, targets)``.  None for windows that
      materialize `predictions`.
  """

  groups: Mapping[str, controls_lib.ControlGroup]  # group name -> group.
  state: typing.NestedFields  # group name -> variable name -> state.
  predictions: typing.NestedFields  # data key -> variable name -> prediction.
  targets: typing.NestedFields  # data key -> variable name -> target.
  model: api.Model
  aggregates: Mapping[str, Any] | None = None

  @property
  def controls(self) -> typing.NestedFields:
    """Control values keyed by group name and variable name."""
    return {name: group.values() for name, group in self.groups.items()}


class Term(Protocol):
  """A term of the cost function.

  Returns a scalar ``cx.Field`` and must not mutate `evaluation`.
  """

  def __call__(self, evaluation: WindowEvaluation) -> cx.Field:
    ...


def _validate_reduction(reduction: str) -> None:
  if reduction not in ('sum', 'mean'):
    raise ValueError(f"reduction must be 'sum' or 'mean', got {reduction!r}")


def _validate_scalar(value: cx.Field, what: str) -> cx.Field:
  if value.shape:
    raise ValueError(
        f'{what} must reduce to a scalar, got a field with dims {value.dims}'
        f' and shape {value.shape}'
    )
  return value


def _as_sums(agg_states):
  """Returns `agg_states` with unit weights, so that means become sums.

  ``AggregationState.mean_statistics`` divides summed weighted statistics by
  summed weights.  Replacing the weights by ones turns every aggregated mean
  into the corresponding (weighted) sum, which is exact for losses that are
  linear in their statistics -- as all proper scoring rule losses in
  ``terrax.metrics`` are.

  Args:
    agg_states: Pytree of aggregation states.

  Returns:
    `agg_states` with all weights set to one.
  """
  is_agg = lambda x: isinstance(x, aggregation.AggregationState)
  ones = cx.cmap(jnp.ones_like)

  def to_sum(state: aggregation.AggregationState):
    return aggregation.AggregationState(
        sum_weighted_statistics=state.sum_weighted_statistics,
        sum_weights=jax.tree.map(ones, state.sum_weights, is_leaf=cx.is_field),
    )

  return jax.tree.map(to_sum, agg_states, is_leaf=is_agg)


def _evaluate_total(
    evaluator: evaluators.EvaluatorLike,
    predictions,
    targets,
    reduction: Reduction,
) -> cx.Field:
  agg_states = evaluator.evaluate(predictions, targets)
  if reduction == 'sum':
    agg_states = _as_sums(agg_states)
  return evaluator.evaluate_total(predictions, targets, agg_states)  # pyrefly: ignore[bad-argument-type]


@dataclasses.dataclass
class ObservationMisfit:
  """Misfit term: scores the model's observations against the targets.

  Attributes:
    evaluator: A ``terrax.metrics`` loss evaluator, e.g. ``NestedEvaluators``
      of ``Evaluator({'crps': CRPS(...)}, aggregators=...)``.  Its aggregators
      must reduce every dimension of the statistics, including any ensemble
      dimension.  With a ``windows.AggregatingWindow`` the window applies its
      evaluator inside the rollout and the term totals the accumulated states
      of `data_keys`, so `evaluator` must total exactly those states.
    reduction: ``'sum'`` (default) turns the weighted means computed by the
      evaluator's aggregators into weighted sums, matching the convention of
      `Cost`; ``'mean'`` keeps the evaluator's output.
    data_keys: Datasets that the term scores, e.g. to split the observations
      of one window into several terms.  None scores all of them.
  """

  evaluator: evaluators.EvaluatorLike
  reduction: Reduction = 'sum'
  data_keys: Sequence[str] | None = None

  def __post_init__(self):
    _validate_reduction(self.reduction)

  def __call__(self, evaluation: WindowEvaluation) -> cx.Field:
    if evaluation.aggregates is not None:
      agg_states = self._select(evaluation.aggregates)
      if self.reduction == 'sum':
        agg_states = _as_sums(agg_states)
      total = self.evaluator.evaluate_total({}, {}, agg_states)  # pyrefly: ignore[bad-argument-type]
      return _validate_scalar(total, 'ObservationMisfit')
    predictions = self._select(evaluation.predictions)
    targets = pytree_utils.select_like(evaluation.targets, predictions)
    total = _evaluate_total(
        self.evaluator, predictions, targets, self.reduction
    )
    return _validate_scalar(total, 'ObservationMisfit')

  def _select(self, tree: Mapping[str, Any]) -> Mapping[str, Any]:
    """Returns the entries of `tree` for `data_keys`."""
    if self.data_keys is None:
      return tree
    missing = set(self.data_keys) - set(tree)
    if missing:
      raise KeyError(f'data keys {sorted(missing)} are not in {sorted(tree)}')
    return {k: tree[k] for k in self.data_keys}


@dataclasses.dataclass
class ControlPrior:
  """Standard normal prior ``½‖u‖²`` on the controls of the selected groups.

  The prior of controls that are a priori independent and standard normal,
  e.g. those of a `controls.ScaledIncrement` scaled by the background spread,
  or the tapes of standard normal samplers.  Summed over all dimensions,
  including an ensemble axis.

  Attributes:
    groups: Names of the control groups to score.  None scores all groups.
  """

  groups: Sequence[str] | None = None

  def __call__(self, evaluation: WindowEvaluation) -> cx.Field:
    names = self.groups if self.groups is not None else evaluation.groups
    missing = [n for n in names if n not in evaluation.groups]
    if missing:
      raise KeyError(
          f'control groups {missing} do not exist, have'
          f' {sorted(evaluation.groups)}'
      )
    total = cx.field(0.0)
    for name in names:
      for value in evaluation.groups[name].values().values():
        total += cx.reduce(jnp.sum, value**2, *value.named_dims)
    return 0.5 * total


@dataclasses.dataclass
class NoisePrior:
  """Noise prior: ``-log p(η)`` of the noise tapes under their samplers.

  Exact for every sampler distribution, including truncated normals, whose
  log-probability is ``-inf`` outside their support: an optimizer step that
  leaves the support makes the cost infinite.  If that happens, constrain the
  updates (e.g. ``solvers.project_onto_interval``) or reduce the learning
  rate.  Only tape entries consumed by the rollout are scored, and the result
  is summed over every remaining dimension (e.g. an ensemble axis).

  Attributes:
    reference: Optional per-sampler fields to center the prior on, keyed as in
      ``tape_utils.tape_samplers``.  Defaults to centering on each
      distribution's own center.  The case this exists for is a window that
      continues a previous one: tape entry 0, which sets the initial state of
      an AR(1) process, is then not unknown but estimated by the previous
      analysis, so its prior belongs centered on that estimate.
  """

  reference: Mapping[str, cx.Field] | None = None

  def __call__(self, evaluation: WindowEvaluation) -> cx.Field:
    log_prob = tape_utils.tape_log_prob(evaluation.model, self.reference)
    return -cx.reduce(jnp.sum, log_prob, *log_prob.named_dims)


@dataclasses.dataclass
class BackgroundMisfit:
  """State prior as a proper score of the initial state against a background.

  Evaluates ``evaluator.evaluate_total(background, state)``, i.e. the
  background plays the role of the prediction and the state at the window
  start that of the target.  This lets a background *ensemble* be scored with
  a proper scoring rule, e.g. ``CRPS(ensemble_dim='bg_ens')``.  For a
  background expressed through a `controls.ScaledIncrement`, `ControlPrior`
  is the simpler choice.

  Attributes:
    evaluator: A flat ``evaluators.Evaluator`` over the controlled variable
      names of `group`.  Its aggregators must reduce every dimension of the
      statistics, including any ensemble dimension of the state.
    background: Background fields keyed by variable name, matching the
      controlled variables of `group`.
    group: Name of the control group whose state is scored.
    reduction: See `ObservationMisfit`.
  """

  evaluator: evaluators.EvaluatorLike
  background: typing.Fields
  group: str
  reduction: Reduction = 'sum'

  def __post_init__(self):
    _validate_reduction(self.reduction)

  def __call__(self, evaluation: WindowEvaluation) -> cx.Field:
    if self.group not in evaluation.state:
      raise KeyError(
          f'control group {self.group!r} does not exist, have'
          f' {sorted(evaluation.state)}'
      )
    state = {
        k: v for k, v in evaluation.state[self.group].items()
        if k in self.background
    }
    total = _evaluate_total(
        self.evaluator, dict(self.background), state, self.reduction
    )
    return _validate_scalar(total, 'BackgroundMisfit')


@dataclasses.dataclass
class Cost:
  """Weighted sum of named terms.

  Typical usage::

    cost = Cost(
        terms={
            'observations': ObservationMisfit(evaluator),
            'background': ControlPrior(groups=['state']),
            'model_error': NoisePrior(),
        },
        weights={'observations': 0.5},
    )
    total, contributions = cost(evaluation)

  Attributes:
    terms: Named terms.  Names label the per-term diagnostics.
    weights: Weight of each term; terms that are not listed have weight 1.
      Weights are traced values of the compiled cost, not constants: pass
      new ones to `__call__` (as ``VariationalAssimilation`` does from its
      fixed inputs) to rebalance the terms without recompiling.
  """

  terms: Mapping[str, Term]
  weights: Mapping[str, float] | None = None

  def __post_init__(self):
    if not self.terms:
      raise ValueError('Cost needs at least one term')
    unknown = set(self.weights or {}) - set(self.terms)
    if unknown:
      raise ValueError(
          f'weights {sorted(unknown)} do not correspond to any term in'
          f' {sorted(self.terms)}'
      )

  def weight(self, name: str) -> float:
    """Returns the weight of term `name`."""
    return (self.weights or {}).get(name, 1.0)

  def all_weights(self) -> dict[str, float]:
    """Returns the weight of every term, in term order."""
    return {name: self.weight(name) for name in self.terms}

  def __call__(
      self,
      evaluation: WindowEvaluation,
      weights: Mapping[str, Any] | None = None,
  ) -> tuple[cx.Field, dict[str, cx.Field]]:
    """Returns the total cost and the weighted contribution of each term.

    Args:
      evaluation: The window evaluation to score.
      weights: Optional weights overriding `weights`, keyed by term name.
        Terms that are not listed keep their configured weight.  May be
        traced arrays.

    Returns:
      A tuple of the total and a dict of per-term contributions (already
      multiplied by their weights, so that they sum to the total), all of
      them scalar fields.
    """
    overrides = dict(weights or {})
    unknown = set(overrides) - set(self.terms)
    if unknown:
      raise ValueError(
          f'weights {sorted(unknown)} do not correspond to any term in'
          f' {sorted(self.terms)}'
      )
    contributions = {}
    for name, term in self.terms.items():
      value = _validate_scalar(term(evaluation), f'term {name!r}')
      contributions[name] = overrides.get(name, self.weight(name)) * value
    total = cx.field(0.0)
    for value in contributions.values():
      total += value
    return total, contributions
