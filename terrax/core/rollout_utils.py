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
"""Differentiable rollouts of stateful models through nested scans.

`unroll` advances an `api.Model` in place and returns its observations stacked
along a `timedelta` axis. `unroll_and_aggregate` instead aggregates the
observations with targets within the scans and returns the summed aggregates,
so memory does not grow with the number of observations.

Both run one `nnx.scan` per observation interval, nested from the finest
(innermost) to the coarsest (outermost) interval. They are stateful analogs of
`api.unroll_from_advance`, with the same `queries`, `timedelta` and `steps`
arguments: rather than threading the simulation state of an
`api.InferenceModel`, they advance the model itself, so gradients can be taken
with respect to any of its state, e.g. the noise tapes of its random processes.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import operator
from typing import Any, Callable

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import module_utils
from terrax.core import pytree_utils
from terrax.core import random_processes
from terrax.core import scan_utils
from terrax.core import typing


def unroll(
    model: api.Model,
    queries: typing.Queries | tuple[typing.Queries, ...],
    timedelta: np.timedelta64 | tuple[np.timedelta64, ...],
    steps: int,
    *,
    remat_steps: bool = False,
) -> typing.Observation:
  """Unrolls `model` in place, observing `queries` every `timedelta`.

  Not jitted itself, so call it from within a jitted function. A vectorized
  model is unrolled vectorized over the axis of its prognostic state.

  Args:
    model: Model to advance. On return it holds the state at the end of the
      rollout.
    queries: Single or nested queries, one per entry of `timedelta`.
      Coordinate entries are observed at the lead times of their scan,
      `(1, ..., n) * timedelta`. Fields without a `timedelta` axis are passed
      to `observe` at every step. Fields with one must have the lead times of
      their scan and are passed sliced at the current step. Empty queries
      only advance the model.
    timedelta: Single or nested observation intervals, from finest to
      coarsest, each a multiple of the previous one. If the finest is not
      `model.timestep`, an innermost scan that only advances the model is
      added.
    steps: Number of steps at the coarsest `timedelta`.
    remat_steps: Whether to rematerialize the model step, the observations and
      the body of each scan in the backward pass, trading compute for memory.

  Returns:
    Observations of the non-auxiliary entries of `queries`, with a leading
    `timedelta` axis of the lead times of their scan.
  """
  queries, timedelta = _as_nested(queries, timedelta)
  if isinstance(model, api.VectorizedModel):
    # `nnx.vmap` maps arguments by position, so all are passed positionally.
    return model.run_vectorized(
        _unroll,
        model.vector_axis_for(typing.Prognostic),
        queries,
        timedelta,
        steps,
        remat_steps,
    )
  return _unroll(model, queries, timedelta, steps, remat_steps)


def unroll_and_aggregate(
    model: api.Model,
    queries: typing.Queries | tuple[typing.Queries, ...],
    timedelta: np.timedelta64 | tuple[np.timedelta64, ...],
    steps: int,
    *,
    targets: typing.Observation | tuple[typing.Observation, ...],
    aggregate: Callable[[typing.Observation, typing.Observation], Any],
    remat_steps: bool = False,
) -> tuple[Any, ...]:
  """Unrolls `model` like `unroll`, aggregating observations within the scans.

  At every observation time, `aggregate` is called with the observations of a
  scan and its targets at that time. The results, pytrees of arrays such as
  `terrax.metrics` `AggregationState`s, are summed leaf-wise in the carry of
  the scan, so memory does not grow with the number of observations.

  Args:
    model: See `unroll`. A vectorized model is not dispatched to a vectorized
      rollout: its methods vectorize every step, and `aggregate` sees its
      vectorization axes.
    queries: See `unroll`.
    timedelta: See `unroll`.
    steps: See `unroll`.
    targets: Single or nested targets, one per entry of `queries`, keyed like
      the observations of their scan and with its lead times.
    aggregate: Called as `aggregate(observations, targets)` at one observation
      time.
    remat_steps: See `unroll`.

  Returns:
    The summed results of `aggregate`, one per nested scan from innermost to
    outermost, including the scan of model steps that `unroll` may add. Scans
    without targets have an empty dict.
  """
  queries, timedelta = _as_nested(queries, timedelta)
  targets = targets if isinstance(targets, tuple) else (targets,)
  if len(targets) != len(queries):
    raise ValueError(f'got {len(targets)} targets for {len(queries)} queries')
  plan = _plan_nested_scans(model, queries, timedelta, steps)
  # The scan of model steps, if added, has no targets.
  targets = ({},) * (len(plan.scan_steps) - len(targets)) + targets
  observe = _maybe_remat(remat_steps)(lambda m, q: m.observe(q))

  def body(i, model, carry, xs):
    inputs, scan_targets = xs
    if not jax.tree.leaves(scan_targets):
      return carry, None
    scan_queries = pytree_utils.merge_nested_dicts(plan.queries[i], inputs)
    update = aggregate(observe(model, scan_queries), scan_targets)
    return jax.tree.map(operator.add, carry, update), None

  # Sums start from zeros shaped like the aggregate at the first lead time.
  zeros = tuple(
      _zeros_like_aggregate(
          model,
          pytree_utils.merge_nested_dicts(q, _first_slice(x)),
          _first_slice(t),
          aggregate,
      )
      for q, x, t in zip(plan.queries, plan.inputs, targets)
  )
  xs = tuple(
      zip(
          _nest_for_scans(plan.inputs, plan.scan_steps),
          _nest_for_scans(targets, plan.scan_steps),
      )
  )
  carry, _ = _nested_scan(model, plan.scan_steps, body, zeros, xs, remat_steps)
  return carry


def _unroll(
    model: api.Model,
    queries: tuple[typing.Queries, ...],
    timedelta: tuple[np.timedelta64, ...],
    steps: int,
    remat_steps: bool,
) -> typing.Observation:
  """Implements `unroll` without dispatching vectorized models."""
  plan = _plan_nested_scans(model, queries, timedelta, steps)
  observe = _maybe_remat(remat_steps)(lambda m, q: m.observe(q))

  def body(i, model, carry, inputs):
    if not plan.queries[i]:  # Nothing to observe, e.g. in a scan of steps.
      return carry, {}
    scan_queries = pytree_utils.merge_nested_dicts(plan.queries[i], inputs)
    return carry, observe(model, scan_queries)

  # Observations are stacked by the scans, so there is nothing to carry.
  _, outputs = _nested_scan(
      model,
      plan.scan_steps,
      body,
      (None,) * len(plan.scan_steps),
      _nest_for_scans(plan.inputs, plan.scan_steps),
      remat_steps,
  )
  observations = functools.reduce(pytree_utils.merge_nested_dicts, outputs, {})
  return scan_utils.ravel_data_from_nested_scans(  # pyrefly: ignore[bad-return]
      observations, plan.outputs_spec
  )


# TODO(dkochkov): Share `_nested_scan` with `trainer.py`, which accumulates
# losses in similar nested scans. It additionally needs queries built per step
# from the targets, evaluator context per scan and remat policies beyond a bool.
def _nested_scan(
    model: api.Model,
    scan_steps: tuple[int, ...],
    body_fn: Callable[[int, api.Model, Any, Any], tuple[Any, Any]],
    carry: tuple[Any, ...],
    xs: tuple[Any, ...],
    remat_steps: bool,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
  """Advances `model` through nested `nnx.scan`s, innermost first.

  Scan `i` runs `scan_steps[i]` steps of scan `i - 1`, and scan 0 runs model
  steps. After each of its steps, scan `i` calls `body_fn(i, model, carry[i],
  x)` with the slice `x` of `xs[i]` at that step, which returns the new
  `carry[i]` and the outputs to stack.

  Args:
    model: Model to advance in place.
    scan_steps: Length of each scan, innermost first.
    body_fn: Updates the carry of a scan after each of its steps, see above.
    carry: Initial carry of each scan.
    xs: Inputs of each scan, as returned by `_nest_for_scans`.
    remat_steps: See `unroll`.

  Returns:
    The final carry of each scan and its outputs, with a leading axis per
    enclosing scan, outermost first.
  """
  # The simulation state is carried through every scan, while the rest of the
  # model state, e.g. parameters, is closed over.
  in_axes = (_scan_state_axes(model), nnx.Carry, 0)
  maybe_remat = _maybe_remat(remat_steps)

  @maybe_remat
  def advance(model, carry, xs):
    del xs  # The model step takes no inputs.
    model.advance()
    return carry, ()

  def nest(inner_fn, i: int):
    if i == len(scan_steps):
      return inner_fn

    @maybe_remat
    def body(model, carry, xs):
      # The scan sliced its axis off the inputs of all scans: inputs of this
      # scan are now those of the current step, while inner scans keep one
      # leading axis per scan inside this one.
      inner_carry, inner_outputs = inner_fn(model, carry[:-1], xs[:-1])
      scan_carry, outputs = body_fn(i, model, carry[-1], xs[-1])
      return (*inner_carry, scan_carry), (*inner_outputs, outputs)

    # With remat, the backward pass recomputes the inner scans from the state
    # saved at each step of this one, so memory for `n` model steps observed
    # every `k` steps scales like `n / k + k` states rather than `n`.
    scan = nnx.scan(
        body, length=scan_steps[i], in_axes=in_axes, out_axes=(nnx.Carry, 0)
    )
    return nest(scan, i + 1)

  return nest(advance, 0)(model, carry, xs)


def _scan_state_axes(model: nnx.Module) -> nnx.StateAxes:
  """Returns the `nnx.scan` axes for the state of `model` during a rollout.

  The simulation state is carried, except for noise tapes being replayed: they
  are only read, so they are closed over rather than copied into the carry of
  every scan. Tapes being recorded are written, so they are carried.

  Args:
    model: Model to unroll.

  Returns:
    State axes to pass as `in_axes` of `nnx.scan`.
  """
  processes = module_utils.retrieve_subclass_modules(
      model, random_processes.RandomProcessModule
  )
  samplers = itertools.chain.from_iterable(
      process.samplers.values() for process in processes
  )
  if any(isinstance(s, random_processes.RecordingSampler) for s in samplers):
    return nnx.StateAxes({typing.SimulationVariable: nnx.Carry, ...: None})
  return nnx.StateAxes({
      random_processes.RandomnessTape: None,  # Precedes its supertype below.
      typing.SimulationVariable: nnx.Carry,
      ...: None,
  })


@dataclasses.dataclass(frozen=True)
class _NestedScanPlan:
  """Inputs of nested scans, with one entry per scan, innermost first."""

  scan_steps: tuple[int, ...]  # Length of each scan.
  queries: tuple[typing.Queries, ...]  # Queries closed over by each scan.
  inputs: tuple[typing.Queries, ...]  # Time-varying fields scanned over.
  outputs_spec: dict[str, Any]  # Coordinates of the outputs of all scans.


def _plan_nested_scans(
    model: api.Model,
    queries: tuple[typing.Queries, ...],
    timedelta: tuple[np.timedelta64, ...],
    steps: int,
) -> _NestedScanPlan:
  """Resolves queries observed every `timedelta` into inputs of nested scans.

  Algorithm:

  1. If `timedelta[0]` is not `model.timestep`, prepend a scan of model steps
     without queries.
  2. Compute the length of each scan, such that scan `i` spans one step of
     scan `i + 1` and the outermost scan spans `steps * timedelta[-1]`.
  3. Split the queries of each scan into time-varying fields, whose
     `timedelta` axis is scanned over, and entries closed over by the scan,
     with the `timedelta` axis removed from coordinate requests.
  4. Collect the coordinates of all outputs with the lead times of their
     scan, which ravel the stacked observations.

  Args:
    model: Model to unroll.
    queries: Queries of each scan, see `unroll`.
    timedelta: Observation interval of each scan, see `unroll`.
    steps: Number of steps at the coarsest `timedelta`.

  Returns:
    The inputs of the nested scans.

  Raises:
    ValueError: If the timedeltas are not strictly increasing multiples of
      each other, or if a time-varying field does not have the lead times of
      its scan.
  """
  if timedelta[0] != model.timestep:
    queries, timedelta = ({},) + queries, (model.timestep,) + timedelta
  if np.any(np.diff(np.asarray(timedelta)) <= np.timedelta64(0, 's')):
    raise ValueError(f'timedelta must be strictly increasing, got {timedelta}')
  duration = timedelta[-1] * steps
  # Raises if an interval is not a multiple of the previous one.
  scan_steps = scan_utils.scan_steps_from_timedeltas(timedelta, duration)
  closed_over, inputs, outputs_spec = [], [], {}
  for scan_queries, td in zip(queries, timedelta, strict=True):
    lead_times = coordinates.TimeDelta(np.arange(1, duration // td + 1) * td)
    scan_inputs = data_specs.filter_queries_spec(
        scan_queries, _is_time_varying
    )
    for key, entry in pytree_utils.flatten_dict(scan_inputs)[0].items():
      field, _ = typing.unwrap_auxiliary(entry)
      field_td = cx.coords.extract(field.coordinate, coordinates.TimeDelta)
      if field_td != lead_times:
        raise ValueError(
            f'time-varying field in query {key} must have the lead times of'
            f' its scan {lead_times}, got {field_td}'
        )
    inputs.append(scan_inputs)
    closed_over.append(
        data_specs.map_queries_spec(
            _without_timedelta,
            data_specs.filter_queries_spec(
                scan_queries, lambda p: not _is_time_varying(p)
            ),
        )
    )
    outputs = data_specs.filter_queries_spec(
        scan_queries, lambda p: p.is_output
    )
    outputs_spec = pytree_utils.merge_nested_dicts(
        outputs_spec,
        jax.tree.map(
            functools.partial(_output_coord, lead_times=lead_times),
            outputs,
            is_leaf=lambda x: cx.is_coord(x) or cx.is_field(x),
        ),
    )
  return _NestedScanPlan(
      scan_steps, tuple(closed_over), tuple(inputs), outputs_spec
  )


def _as_nested(
    queries: typing.Queries | tuple[typing.Queries, ...],
    timedelta: np.timedelta64 | tuple[np.timedelta64, ...],
) -> tuple[tuple[typing.Queries, ...], tuple[np.timedelta64, ...]]:
  """Returns `queries` and `timedelta` with one entry per nested scan."""
  if isinstance(queries, tuple) and isinstance(timedelta, tuple):
    return queries, timedelta
  if not isinstance(queries, tuple) and not isinstance(timedelta, tuple):
    return (queries,), (timedelta,)
  raise ValueError('timedelta and query must be both tuples or both not tuples')


def _nest_for_scans(
    per_scan: tuple[Any, ...], scan_steps: tuple[int, ...]
) -> tuple[Any, ...]:
  """Returns fields given per scan with a leading axis per enclosing scan."""
  return scan_utils.nest_data_for_scans(
      functools.reduce(pytree_utils.merge_nested_dicts, per_scan, {}),
      scan_steps=scan_steps,
      scan_specs=tuple(
          jax.tree.map(lambda f: f.coordinate, x, is_leaf=cx.is_field)
          for x in per_scan
      ),
  )


def _maybe_remat(
    remat_steps: bool,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
  if remat_steps:
    return functools.partial(nnx.remat, prevent_cse=False)
  return lambda fn: fn


def _zeros_like_aggregate(
    model: api.Model,
    queries: typing.Queries,
    targets: typing.Observation,
    aggregate: Callable[[typing.Observation, typing.Observation], Any],
) -> Any:
  """Returns zeros shaped like `aggregate(model.observe(queries), targets)`."""
  if not jax.tree.leaves(targets):
    return {}
  graphdef, state = nnx.split(model)
  # Evaluated abstractly on a copy, so the model is neither run nor mutated.
  struct = jax.eval_shape(
      lambda s: aggregate(nnx.merge(graphdef, s).observe(queries), targets),
      state,
  )
  return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), struct)


def _first_slice(tree: Any) -> Any:
  """Returns the fields of `tree` at their first lead time."""
  return jax.tree.map(lambda f: f.isel(timedelta=0), tree, is_leaf=cx.is_field)


def _is_time_varying(entry: data_specs.ParsedQuerySpec) -> bool:
  """Whether a query entry is a field with one slice per observation time."""
  value = entry.value
  return cx.is_field(value) and 'timedelta' in value.dims


def _output_coord(
    entry: cx.Coordinate | cx.Field, lead_times: coordinates.TimeDelta
) -> cx.Coordinate:
  """Returns the coordinate of the observations of a query entry."""
  coord = entry.coordinate if cx.is_field(entry) else entry
  return cx.coords.compose(lead_times, _without_timedelta(coord))


def _without_timedelta(
    coord: cx.Coordinate | data_specs.CoordSpec,
) -> cx.Coordinate:
  """Returns `coord` without its `TimeDelta` axis, if it has one."""
  if isinstance(coord, data_specs.CoordSpec):
    raise TypeError(f'rollout queries must be concrete, got {coord}')
  if 'timedelta' not in coord.dims:
    return coord
  td = cx.coords.extract(coord, coordinates.TimeDelta)
  return cx.coords.replace_axes(coord, td, cx.Scalar())
