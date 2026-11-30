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
"""Variational data assimilation: model + controls + window + cost.

`VariationalAssimilation` ties together

* a ``Model`` in the state it has at the start of the assimilation window (the
  background, typically set with ``model.assimilate(...)``),
* named *control groups*: ``controls.ControlTransform``s, each mapping a
  ``Control`` variable onto a filtered slice of the model's state,
* a ``windows.Window`` describing how targets map to model observations, and
* a ``costs.Cost`` scoring one evaluation of the window,

into the cost ``J`` as a *pure function* of the control values.  `solve`
minimizes it, i.e. finds the MAP estimate of the posterior ``∝ exp(-J)`` (see
``costs``).  Every evaluation merges a fresh copy of the model from its split
state, applies the controls, optionally re-initializes the random processes
from the noise tapes and rolls the model out over the window.  Nothing is reset
between evaluations because nothing persists: diagnostic accumulators, AR(1)
states and tape positions all restart from the stored state by construction.
The model held by the system is only touched by `analysis`.

Typical usage::

  model.assimilate(background_inputs)            # state at the window start
  tape_utils.install_tapes(model, length=steps + 1, rng=key)  # model noise
  system = VariationalAssimilation(
      model,
      controls={
          'state': controls.ScaledIncrement.from_background_ensemble(
              background, dim='bg_ens', target=typing.Prognostic
          ),
          'noise': controls.Identity(target=random_processes.RandomnessTape),
      },
      window=windows.Window({'era5:surface': {'2m_temperature': grid}}),
      cost=costs.Cost({
          'observations': costs.ObservationMisfit(evaluator),
          'background': costs.ControlPrior(groups=['state']),
          'model_error': costs.NoisePrior(),
      }),
      reinitialize_randomness=True,
      rng=rng,
  )
  result = system.solve(targets, solvers.GradientDescent(optax.adam(0.05), 500))
  analysis = system.analysis()
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from terrax.core import api
from terrax.core import random_processes
from terrax.core import typing as core_typing
from terrax.data_assimilation import controls as controls_lib
from terrax.data_assimilation import costs
from terrax.data_assimilation import solvers
from terrax.data_assimilation import tape_utils
from terrax.data_assimilation import windows


def _as_control_tree(
    values: solvers.ControlValues,
) -> dict[str, dict[str, Any]]:
  """Returns `values` nested like the state of a dict of control groups."""
  return {name: {'control': dict(v)} for name, v in values.items()}


def _targets_signature(targets: core_typing.Observation) -> Any:
  """Returns a hashable description of the structure of `targets`."""
  leaves, treedef = jax.tree.flatten(targets, is_leaf=cx.is_field)
  return treedef, tuple(
      (f.coordinate, f.dtype) if cx.is_field(f) else (type(f), ())
      for f in leaves
  )


@dataclasses.dataclass
class VariationalAssimilation:
  """The variational assimilation problem for one window.

  Attributes:
    model: Model in the state it has at the start of the window.  Its noise
      tapes, if any, are rewound on construction.  Not mutated afterwards; see
      `analysis` for the model with the current controls applied.
    controls: Control transforms keyed by group name.  Each transform selects
      the model variables it controls with its ``target`` filter and is
      initialized so that the current controls reproduce the model state.
    window: What the model observes over the window: a ``windows.Window``,
      or a ``windows.AggregatingWindow`` to score the observations inside the
      rollout instead of materializing them.
    cost: Cost scoring one window evaluation.  Its term weights are the
      initial values of `weights`.
    reinitialize_randomness: Whether every window evaluation starts by calling
      ``model.initialize_random_processes(rng)``.  With noise tapes installed
      this consumes tape entry 0 for the processes that sample at
      initialization, which puts their initial state into the control vector.
    rng: The rng passed to ``initialize_random_processes``.  With tapes
      installed it only seeds draws that are not covered by the tapes, so any
      key does; it must still carry the dimensions the model expects, e.g. an
      ensemble axis.
    groups: Control groups built from `controls`, holding the current control
      values.  Created on construction.
    weights: Current weight of every cost term.  Weights enter the compiled
      objective as traced inputs, so `update_weights` rebalances the terms
      without recompiling anything.
  """

  model: api.Model
  controls: Mapping[str, controls_lib.ControlTransform]
  window: windows.Window | windows.AggregatingWindow
  cost: costs.Cost
  reinitialize_randomness: bool = False
  rng: cx.Field | None = None
  groups: nnx.Dict = dataclasses.field(init=False, repr=False)
  weights: dict[str, float] = dataclasses.field(init=False, repr=False)

  def __post_init__(self):
    if not self.controls:
      raise ValueError(
          'VariationalAssimilation needs at least one control group'
      )
    if self.reinitialize_randomness and self.rng is None:
      raise ValueError('reinitialize_randomness=True requires an rng')
    if self.rng is not None and not isinstance(self.rng, cx.Field):
      self.rng = cx.field(self.rng, cx.Scalar())
    random_processes.rewind_samplers(self.model)
    self.groups = nnx.Dict({
        name: controls_lib.ControlGroup(
            transform, controls_lib.state_values(self.model, transform.target)
        )
        for name, transform in self.controls.items()
    })
    self.weights = self.cost.all_weights()
    self._compiled: dict[
        Any, list[tuple[windows.Window | windows.AggregatingWindow, Any]]
    ] = {}

  # --------------------------------------------------------------------------
  # Control values.
  # --------------------------------------------------------------------------

  def control_values(self) -> solvers.ControlValues:
    """Returns the current control values, keyed by group and variable."""
    return {name: group.values() for name, group in self.groups.items()}

  def update_controls(self, values: solvers.ControlValues) -> None:
    """Sets the control values of the given groups."""
    unknown = set(values) - set(self.groups)
    if unknown:
      raise KeyError(
          f'control groups {sorted(unknown)} do not exist, have'
          f' {sorted(self.groups)}'
      )
    nnx.update(self.groups, _as_control_tree(values))

  def state_values(self) -> solvers.ControlValues:
    """Returns the model state that the current controls map to, by group."""
    return {
        name: group.to_state(
            controls_lib.state_values(self.model, group.transform.target)
        )
        for name, group in self.groups.items()
    }

  def update_weights(self, weights: Mapping[str, float]) -> None:
    """Sets the weights of the given cost terms; the others are kept.

    Weights are inputs of the compiled objective rather than constants, so
    this does not trigger a recompilation: sweeping the balance between the
    observation, background and model error terms costs nothing beyond the
    solves themselves.

    Args:
      weights: New weights keyed by term name.

    Raises:
      KeyError: If `weights` has entries for terms that the cost lacks.
    """
    unknown = set(weights) - set(self.cost.terms)
    if unknown:
      raise KeyError(
          f'cost terms {sorted(unknown)} do not exist, have'
          f' {sorted(self.cost.terms)}'
      )
    self.weights = self.weights | {k: float(v) for k, v in weights.items()}

  # --------------------------------------------------------------------------
  # Functional core.
  # --------------------------------------------------------------------------

  def _fixed(self, targets: core_typing.Observation) -> dict[str, Any]:
    """Returns the fixed inputs of the objective, as a pytree."""
    _, model_state = nnx.split(self.model)
    _, groups_state = nnx.split(self.groups)
    return {
        'model': model_state,
        'groups': groups_state,
        'rng': self.rng,
        'targets': targets,
        'weights': {
            k: jnp.asarray(v, jnp.float32) for k, v in self.weights.items()
        },
    }

  def _window_fns(
      self,
      targets: core_typing.Observation,
      window: windows.Window | windows.AggregatingWindow | None = None,
  ) -> tuple[solvers.Objective, Callable[..., Any]]:
    """Returns the compiled objective and prediction function for `targets`.

    Both close over the graph definitions of the model and the control groups
    and over the window and cost, which are static.  They are cached by the
    structure of `targets` so that repeated calls do not recompile; the fixed
    inputs (model state, targets) are supplied on every call.  Variables are
    copied on merge so that every evaluation owns its state: nothing leaks
    back to the system and tracing under ``jax.grad`` is unaffected.

    Args:
      targets: Observations defining the window.
      window: Window to use; defaults to the system's window.
    """
    window = self.window if window is None else window
    key = _targets_signature(targets)
    for cached_window, fns in self._compiled.get(key, []):
      if cached_window == window:
        return fns
    model_graphdef, _ = nnx.split(self.model)
    groups_graphdef, _ = nnx.split(self.groups)
    cost = self.cost
    reinitialize = self.reinitialize_randomness

    def evaluate_window(
        control_values: solvers.ControlValues,
        fixed: dict[str, Any],
        materialize: bool = False,
    ) -> costs.WindowEvaluation:
      model = nnx.merge(model_graphdef, fixed['model'], copy=True)
      groups = nnx.merge(groups_graphdef, fixed['groups'], copy=True)
      nnx.update(groups, _as_control_tree(control_values))
      state = {name: group.apply(model) for name, group in groups.items()}
      if reinitialize:
        model.initialize_random_processes(fixed['rng'])
      # An aggregating window scores the observations inside the rollout and
      # only hands the accumulated statistics to the cost; `predict` asks for
      # the materialized observations regardless.
      aggregating = isinstance(window, windows.AggregatingWindow)
      if aggregating and not materialize:
        # pyrefly: ignore[attribute-error]
        predictions, aggregates = {}, window.aggregate(model, fixed['targets'])
      else:
        predictions, aggregates = window.predict(model, fixed['targets']), None
      return costs.WindowEvaluation(
          groups=dict(groups.items()),
          state=state,
          predictions=predictions,
          targets=fixed['targets'],
          model=model,
          aggregates=aggregates,
      )

    def objective_fn(control_values, fixed):
      total, terms = cost(
          evaluate_window(control_values, fixed), weights=fixed['weights']
      )
      return total.data, {k: v.data for k, v in terms.items()}

    def predict_fn(control_values, fixed):
      evaluation = evaluate_window(control_values, fixed, materialize=True)
      return evaluation.predictions

    fns = (
        solvers.Objective(objective_fn, fixed=None),
        jax.jit(predict_fn),
    )
    self._compiled.setdefault(key, []).append((window, fns))
    return fns

  def objective(self, targets: core_typing.Observation) -> solvers.Objective:
    """Returns ``J(v)`` for `targets` as a pure function of the controls."""
    objective, _ = self._window_fns(targets)
    return objective.with_fixed(self._fixed(targets))

  def evaluate(
      self,
      targets: core_typing.Observation,
      control_values: solvers.ControlValues | None = None,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Returns the total cost and per-term contributions for `targets`.

    Args:
      targets: Observations to assimilate.
      control_values: Controls to evaluate; defaults to the current ones.

    Returns:
      The scalar total and the weighted contribution of each term.
    """
    if control_values is None:
      control_values = self.control_values()
    return self.objective(targets)(control_values)

  def predict(
      self,
      targets: core_typing.Observation,
      control_values: solvers.ControlValues | None = None,
      *,
      window: windows.Window | windows.AggregatingWindow | None = None,
  ) -> core_typing.Observation:
    """Returns the model's observations over the window of `targets`.

    Args:
      targets: Observations defining the window.  Only their coordinates are
        used, so any template with the right ``timedelta`` axes does.
      control_values: Controls to apply; defaults to the current ones.
      window: Window to observe with; defaults to the system's window.  Useful
        for diagnostics that observe variables the cost does not, e.g. the
        model state along the window.

    Returns:
      Observations matching the targets' lead times.
    """
    if control_values is None:
      control_values = self.control_values()
    _, predict_fn = self._window_fns(targets, window)
    return predict_fn(control_values, self._fixed(targets))

  # --------------------------------------------------------------------------
  # Solving and extracting the analysis.
  # --------------------------------------------------------------------------

  def validate_tapes(self, targets: core_typing.Observation) -> None:
    """Raises if the noise tapes are too short for the window of `targets`."""
    draws = self.window.steps(self.model, targets)
    if self.reinitialize_randomness:
      draws += 1
    tape_utils.validate_tape_lengths(self.model, draws)

  def solve(
      self,
      targets: core_typing.Observation,
      solver: solvers.Solver,
      *,
      callback: solvers.Callback | None = None,
  ) -> solvers.Result:
    """Minimizes the cost over the controls and stores the result.

    Args:
      targets: Observations to assimilate.
      solver: Minimizer to use, e.g. ``solvers.GradientDescent``.
      callback: Optional callback invoked at every step, see
        ``solvers.Callback``.

    Returns:
      The `solvers.Result` of the run.  The optimized controls are also
      written to `groups`, so `analysis` and `predict` use them afterwards.
    """
    self.validate_tapes(targets)
    objective = self.objective(targets)
    result = solver.minimize(
        objective, self.control_values(), callback=callback
    )
    self.update_controls(result.controls)
    return result

  def analysis(
      self, control_values: solvers.ControlValues | None = None
  ) -> api.Model:
    """Returns a copy of the model with controls applied.

    The copy is at the start of the window, exactly as a window evaluation
    sees it: controls applied and, if `reinitialize_randomness` is set, the
    random processes initialized from tape entry 0.  Rolling it out
    reproduces the trajectory that the cost scored.  The system's own model
    is left untouched.

    Args:
      control_values: Controls to apply; defaults to the current ones, i.e.
        the analysis after `solve`.  Pass the controls saved before solving
        to obtain the background model.

    Returns:
      A model at the window start.
    """
    model = nnx.merge(*nnx.split(self.model), copy=True)
    groups = nnx.merge(*nnx.split(self.groups), copy=True)
    if control_values is not None:
      nnx.update(groups, _as_control_tree(control_values))
    for group in groups.values():
      group.apply(model)
    if self.reinitialize_randomness:
      model.initialize_random_processes(self.rng)
    return model
