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
"""Minimizers for variational data assimilation.

A `Solver` minimizes an `Objective` -- the cost ``J`` of a
``VariationalAssimilation`` as a pure function of the control values -- and
returns the optimized controls in a `Result`.  By default solvers record only
the total cost of every step: ``record_history`` adds per-step diagnostics, and
a `Callback` passed to `Solver.minimize` sees every step, e.g. to update a
progress bar.

The objective keeps its fixed inputs (model state, targets) as an explicit
argument rather than closing over them, so that solvers can jit whole update
steps without baking large arrays into the compiled program as constants.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable, Protocol

from absl import logging
import coordax as cx
import jax
import jax.numpy as jnp
import optax
from terrax.core import pytree_utils
from terrax.core import typing


ControlValues = typing.NestedFields  # group name -> variable name -> control.
Terms = dict[str, jax.Array]  # term name -> weighted contribution.
# `(controls, fixed) -> (total, terms)` with array outputs.
ObjectiveFn = Callable[[ControlValues, Any], tuple[jax.Array, Terms]]
# `(step, total, terms)`, called with the cost of every step before its update.
Callback = Callable[[int, jax.Array, Terms], None]


def _signature(tree: Any) -> Any:
  """Returns a hashable key of the structure and coordinates of `tree`."""
  leaves, treedef = jax.tree.flatten(tree, is_leaf=cx.is_field)
  return treedef, tuple(
      (f.coordinate, f.dtype, f.shape) if cx.is_field(f) else (type(f), ())
      for f in leaves
  )


class Objective:
  """The cost ``J`` as a pure, differentiable function of the controls.

  Compiled functions are cached on the objective and shared by the copies
  that `with_fixed` returns, so that repeated solves with new fixed inputs
  (model state, targets, cost weights) reuse them.

  Attributes:
    fn: Pure function ``(controls, fixed) -> (total, terms)``.
    fixed: Fixed inputs of `fn` (model state, targets, ...), a pytree.
  """

  def __init__(self, fn: ObjectiveFn, fixed: Any):
    self.fn = fn
    self.fixed = fixed
    self._value = jax.jit(fn)
    self._value_and_grad = jax.jit(jax.value_and_grad(fn, has_aux=True))
    # Raw-array versions of `fn`, keyed by the structure of the controls.  The
    # dict is shared with the copies made by `with_fixed`.
    self._raw: dict[Any, tuple[Callable[..., Any], Callable[..., Any]]] = {}

  def with_fixed(self, fixed: Any) -> Objective:
    """Returns an objective with the same compiled `fn` and new `fixed`."""
    objective = copy.copy(self)
    objective.fixed = fixed
    return objective

  def __call__(self, controls: ControlValues) -> tuple[jax.Array, Terms]:
    """Returns the total cost and the per-term contributions."""
    return self._value(controls, self.fixed)

  def value_and_grad(
      self, controls: ControlValues
  ) -> tuple[jax.Array, Terms, ControlValues]:
    """Returns the total cost, the per-term contributions and the gradient."""
    (total, terms), grads = self._value_and_grad(controls, self.fixed)
    return total, terms, grads

  def raw_fn(self, like: ControlValues) -> Callable[[Any, Any], Any]:
    """Returns `fn` on raw control arrays, wrapped as fields like `like`.

    Optimizers reduce pytrees to norms and inner products, which a field
    cannot represent, so solvers work on ``pytree_utils.strip_fields(like)``.
    The same function object is returned for controls with the structure and
    coordinates of `like`, so that solvers can key their compiled steps on it.

    Args:
      like: Controls whose structure and coordinates the raw controls have.

    Returns:
      `fn` as a function of raw controls and the fixed inputs.
    """
    return self._raw_fns(like)[0]

  def raw_value_and_grad(self, like: ControlValues) -> Callable[..., Any]:
    """Returns the compiled value-and-gradient of `raw_fn`, cached."""
    return self._raw_fns(like)[1]

  def _raw_fns(self, like: ControlValues):
    key = _signature(like)
    if key not in self._raw:
      raw = lambda controls, fixed: self.fn(
          pytree_utils.as_fields_like(controls, like), fixed
      )
      self._raw[key] = (raw, jax.jit(jax.value_and_grad(raw, has_aux=True)))
    return self._raw[key]


@dataclasses.dataclass
class Result:
  """Outcome of a minimization.

  Attributes:
    controls: Control values at the end of the run.
    costs: Total cost at every step, before that step's update.
    nonfinite_step: Step at which a non-finite cost stopped the run, or None
      if the run completed.
    terms: Contribution of every cost term at every step, recorded with
      ``record_history=True``.
    gradient_norms: L2 norm of the gradient of every control variable at every
      step, keyed by ``'<group>.<variable>'``, recorded with
      ``record_history=True``.
    snapshots: Control values after every ``snapshot_every`` steps, keyed by
      the number of steps taken.
  """

  controls: ControlValues
  costs: list[jax.Array]
  nonfinite_step: int | None = None
  terms: dict[str, list[jax.Array]] = dataclasses.field(default_factory=dict)
  gradient_norms: dict[str, list[jax.Array]] = dataclasses.field(
      default_factory=dict
  )
  snapshots: dict[int, ControlValues] = dataclasses.field(default_factory=dict)


class Solver(Protocol):
  """Minimizes an `Objective` starting from `initial` controls."""

  def minimize(
      self,
      objective: Objective,
      initial: ControlValues,
      *,
      callback: Callback | None = None,
  ) -> Result:
    """Minimizes `objective` starting from `initial`.

    Args:
      objective: The cost to minimize.
      initial: Controls to start from.
      callback: Called with the cost of every step, see `Callback`.

    Returns:
      The optimized controls and the history of the run.
    """
    ...


def _all_finite(*trees: Any) -> bool:
  leaves = jax.tree.leaves(trees)
  return bool(jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in leaves])))


def _record_history(result: Result, terms: Terms, grads: Any) -> None:
  """Appends the terms and the gradient norm of every control to `result`."""
  for name, value in terms.items():
    result.terms.setdefault(name, []).append(value)
  for group, values in grads.items():
    for name, grad in values.items():
      norms = result.gradient_norms.setdefault(f'{group}.{name}', [])
      norms.append(optax.tree.norm(grad))


@dataclasses.dataclass
class GradientDescent:
  """First-order minimization with an optax optimizer.

  Attributes:
    optimizer: Optax optimizer, e.g. ``optax.adam(0.05)``.  Adam's first
      update has magnitude ``learning_rate`` for *every* control entry, so
      the learning rate is only meaningful if the controls are comparably
      scaled (see ``controls.ScaledIncrement``).
    n_steps: Number of optimization steps.
    record_history: Whether to record per-term costs and gradient norms of
      every step in the `Result`.
    stop_on_nonfinite: Whether to stop before applying an update computed from
      a non-finite cost, leaving the last finite controls in the result.
      Costs one host synchronization per step.
    snapshot_every: Keep the controls after every this many steps in
      ``Result.snapshots``, so that the intermediate analyses of one
      continuous run can be verified (as opposed to chaining shorter runs,
      which restarts the optimizer state); 0 keeps none.
  """

  optimizer: optax.GradientTransformation
  n_steps: int
  record_history: bool = False
  stop_on_nonfinite: bool = True
  snapshot_every: int = 0
  _apply: dict[Any, Callable[..., Any]] = dataclasses.field(
      default_factory=dict, init=False, repr=False, compare=False
  )

  def _apply_gradients(self, like: Any) -> Callable[..., Any]:
    """Returns the compiled optimizer update, cached by control structure."""
    key = _signature(like)
    if key not in self._apply:

      @jax.jit
      def apply_gradients(controls, opt_state, grads):
        updates, opt_state = self.optimizer.update(grads, opt_state, controls)
        return optax.apply_updates(controls, updates), opt_state

      self._apply[key] = apply_gradients
    return self._apply[key]

  def minimize(
      self,
      objective: Objective,
      initial: ControlValues,
      *,
      callback: Callback | None = None,
  ) -> Result:
    """See `Solver.minimize`."""
    # Both compiled functions are cached: repeated solves of the same problem
    # (e.g. with other cost weights or targets) do not recompile.
    value_and_grad = objective.raw_value_and_grad(initial)
    apply_gradients = self._apply_gradients(initial)
    controls = pytree_utils.strip_fields(initial)
    opt_state = self.optimizer.init(controls)

    result = Result(controls=initial, costs=[])
    for step in range(self.n_steps):
      (total, terms), grads = value_and_grad(controls, objective.fixed)
      result.costs.append(total)
      if self.record_history:
        _record_history(result, terms, grads)
      if self.stop_on_nonfinite and not _all_finite(total, terms):
        result.nonfinite_step = step
        nonfinite = [k for k, v in terms.items() if not _all_finite(v)]
        logging.warning(
            'Minimization stopped at step %d with non-finite terms %s, the'
            ' controls of the last finite step are returned.',
            step,
            nonfinite,
        )
        break
      if callback is not None:
        callback(step, total, terms)
      controls, opt_state = apply_gradients(controls, opt_state, grads)
      if self.snapshot_every and (step + 1) % self.snapshot_every == 0:
        result.snapshots[step + 1] = pytree_utils.as_fields_like(
            controls, initial
        )
    result.controls = pytree_utils.as_fields_like(controls, initial)
    return result


@dataclasses.dataclass
class LBFGS:
  """Quasi-Newton minimization with optax's L-BFGS and a zoom line search.

  The classical variational DA minimizer.  Each step jits the line search
  together with the objective, so the first step compiles the objective
  several times.  The compiled step is cached by objective and control
  structure.

  Attributes:
    n_steps: Maximum number of L-BFGS iterations.
    memory_size: Number of past updates kept to approximate the Hessian.
    max_linesearch_steps: Maximum number of line search evaluations per step.
    record_history: See `GradientDescent`.
    tolerance: Stop once the gradient norm falls below this value, if set.
  """

  n_steps: int
  memory_size: int = 10
  max_linesearch_steps: int = 20
  record_history: bool = False
  tolerance: float | None = None
  _steps: dict[Any, Callable[..., Any]] = dataclasses.field(
      default_factory=dict, init=False, repr=False, compare=False
  )

  def _optimizer(self) -> optax.GradientTransformationExtraArgs:
    return optax.lbfgs(
        memory_size=self.memory_size,
        linesearch=optax.scale_by_zoom_linesearch(
            max_linesearch_steps=self.max_linesearch_steps
        ),
    )

  def _step(self, objective: Objective, like: ControlValues):
    """Returns the compiled L-BFGS step for `objective`, cached."""
    raw_fn = objective.raw_fn(like)
    key = (raw_fn, self.memory_size, self.max_linesearch_steps)
    if key not in self._steps:
      optimizer = self._optimizer()

      @jax.jit
      def step(controls, opt_state, fixed):
        value_fn = lambda c: raw_fn(c, fixed)[0]
        (value, terms), grad = jax.value_and_grad(raw_fn, has_aux=True)(
            controls, fixed
        )
        updates, opt_state = optimizer.update(
            grad, opt_state, controls, value=value, grad=grad, value_fn=value_fn
        )
        controls = optax.apply_updates(controls, updates)
        return controls, opt_state, value, terms, grad

      self._steps[key] = step
    return self._steps[key]

  def minimize(
      self,
      objective: Objective,
      initial: ControlValues,
      *,
      callback: Callback | None = None,
  ) -> Result:
    """See `Solver.minimize`."""
    step = self._step(objective, initial)
    controls = pytree_utils.strip_fields(initial)
    opt_state = self._optimizer().init(controls)

    result = Result(controls=initial, costs=[])
    for i in range(self.n_steps):
      controls, opt_state, total, terms, grads = step(
          controls, opt_state, objective.fixed
      )
      result.costs.append(total)
      if self.record_history:
        _record_history(result, terms, grads)
      if not _all_finite(total, terms):
        result.nonfinite_step = i
        logging.warning('L-BFGS stopped at step %d: cost is not finite.', i)
        break
      if callback is not None:
        callback(i, total, terms)
      if self.tolerance is not None:
        if float(optax.tree.norm(grads)) < self.tolerance:
          break
    result.controls = pytree_utils.as_fields_like(controls, initial)
    return result


def project_onto_interval(
    lower: float, upper: float
) -> optax.GradientTransformation:
  """Returns a transformation that keeps the updated controls in an interval.

  Chained after an optimizer, e.g. ``optax.chain(optax.adam(lr),
  project_onto_interval(-6.0, 6.0))``, it replaces every update by the one
  that lands on the clipped value, i.e. it turns the optimizer step into a
  projected step.  Meant for controls whose prior has bounded support, such as
  the noise tapes of samplers with a truncated normal distribution, whose
  log-probability is ``-inf`` outside the support (see ``costs.NoisePrior``).

  Args:
    lower: Lower bound of the interval, inclusive.
    upper: Upper bound of the interval, inclusive.

  Returns:
    An optax gradient transformation that requires ``params`` in ``update``.
  """
  if not lower < upper:
    raise ValueError(f'need lower < upper, got {lower=} and {upper=}')

  def init_fn(params):
    del params
    return optax.EmptyState()

  def update_fn(updates, state, params=None):
    if params is None:
      raise ValueError('project_onto_interval requires params in update')
    project = lambda u, p: jnp.clip(p + u, lower, upper) - p
    return jax.tree.map(project, updates, params), state

  return optax.GradientTransformation(init_fn, update_fn)
