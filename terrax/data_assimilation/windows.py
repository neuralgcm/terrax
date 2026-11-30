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
"""Assimilation windows: the forward operator ``H∘M`` defined by the targets.

A `Window` says *how* observations map to model queries (a ``queries_spec``, as
in ``trainer.TrainStage``) and the targets say *when*: the lead times at which
the model is observed are the ``timedelta`` coordinates of the target fields,
as in ``api.unroll_for_template``.  There is no separate notion of window
length or observation frequency to keep in sync with the data.  Supporting
data that the observation operators need, e.g. station locations or reporting
times, travels with the targets too and may vary along the window.

`Window.predict` materializes the model trajectory in observation space.  It
is the engine that cost terms score; see ``rollout_utils.unroll`` for the
nested scans behind it.  `AggregatingWindow` is the drop-in alternative that
scores the observations inside the scan and only returns accumulated
statistics, for windows with more observations than fit in memory.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Any

import coordax as cx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import pytree_utils
from terrax.core import rollout_utils
from terrax.core import typing
from terrax.metrics import aggregation
from terrax.metrics import evaluators


_ZERO = np.timedelta64(0, 's')  # Lead time of the window start.


@dataclasses.dataclass(frozen=True)
class WindowPlan:
  """Queries resolved against concrete targets.

  Attributes:
    initial_queries: Queries observed at the start of the window, i.e. for
      targets with a zero lead time.  Empty if there are none.
    queries_per_timedelta: Queries observed during the rollout, one entry per
      observation interval in `timedeltas`.  Fields in these queries that
      carry a ``timedelta`` axis are time-varying inputs with one slice per
      observation time of their scan, see ``rollout_utils.unroll``.
    timedeltas: Observation intervals of the rollout, from finest to coarsest.
    duration: Length of the rollout; zero if every target is at lead time 0.
  """

  initial_queries: typing.Queries
  queries_per_timedelta: tuple[typing.Queries, ...]
  timedeltas: tuple[np.timedelta64, ...]
  duration: np.timedelta64

  @property
  def steps(self) -> int:
    """Number of steps of the outermost scan of the rollout."""
    return int(self.duration // self.timedeltas[-1]) if self.timedeltas else 0


@dataclasses.dataclass(frozen=True)
class Window:
  """What the model is asked to observe over the assimilation window.

  Attributes:
    queries_spec: Query specs keyed by dataset key and variable name, with the
      conventions of ``data_specs.construct_query``: a coordinate or
      ``CoordSpec`` is observed on the coordinate of the same-named target
      (without its ``timedelta`` axis) at that target's lead times; a
      ``FieldInQuerySpec`` entry is taken from the targets and passed to
      ``observe``; a concrete ``cx.Field`` is passed unchanged; ``Auxiliary``
      entries are used by ``observe`` but not returned, and coordinate
      requests among them are observed at the lead times of the other entries
      of their dataset.  Supporting data of observation operators, e.g.
      station locations, is usually ``Auxiliary(FieldInQuerySpec(...))``:
      ``observe`` echoes non-auxiliary fields, which would then count as
      predictions.  Fields taken from the targets may carry a ``timedelta``
      axis: its lead times must be those of an observed entry of the same
      dataset, and the slice at each observation time is passed to
      ``observe`` (e.g. the reporting time of each station).
    remat_steps: Whether to rematerialize each model step of the rollout, see
      ``rollout_utils.unroll``.
  """

  queries_spec: data_specs.QueriesSpec
  remat_steps: bool = False

  def plan(self, targets: typing.Observation) -> WindowPlan:
    """Resolves the queries spec against `targets`.

    Args:
      targets: Observations to assimilate.  Every non-auxiliary entry of
        `queries_spec` must be present and carry a ``timedelta`` axis.

    Returns:
      The resolved `WindowPlan`.
    """
    # Queries keyed by TimeDelta axis of the targets, then dataset & variable.
    timed: dict[coordinates.TimeDelta, dict[str, dict[str, Any]]] = (
        collections.defaultdict(lambda: collections.defaultdict(dict))
    )
    static: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    requests: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    varying: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for data_key, specs in self.queries_spec.items():
      data = targets.get(data_key, {})
      for var_name, spec in specs.items():
        try:
          parsed = data_specs.parse_query_spec(spec)
        except ValueError as e:
          e.add_note(f'Invalid query spec for {data_key}/{var_name}.')
          raise
        parsed = parsed.resolve_optional(var_name in data)
        value = parsed.value
        if cx.is_field(value) or parsed.from_data:
          if parsed.from_data:
            if var_name not in data:
              raise ValueError(
                  f'{data_key}/{var_name} is taken from the targets by the'
                  f' queries spec, but is not in {sorted(data)}'
              )
            value = data[var_name]
          assert cx.is_field(value)
          entry = typing.Auxiliary(value) if parsed.auxiliary else value
          if 'timedelta' in value.dims:
            varying[data_key][var_name] = entry
          else:
            static[data_key][var_name] = entry
        elif parsed.auxiliary:
          requests[data_key][var_name] = parsed.rewrap(
              data_specs.finalize_spec(value, None)
          )
        else:
          if var_name not in data:
            raise ValueError(
                f'{data_key}/{var_name} is observed by the window, but is not'
                f' in the targets {sorted(data)}'
            )
          target = data[var_name]
          if 'timedelta' not in target.dims:
            raise ValueError(
                f'target {data_key}/{var_name} has no timedelta axis; lead'
                f' times are taken from the targets, got {target.coordinate}'
            )
          td = cx.coords.extract(target.coordinate, coordinates.TimeDelta)
          coord = cx.coords.replace_axes(target.coordinate, td, cx.Scalar())
          _validate_query_coord(
              value, coord, target.coordinate, data_key, var_name
          )
          timed[td][data_key][var_name] = coord

    # Auxiliary requests are observed with the other entries of their dataset.
    for data_key, entries in requests.items():
      axes = [td for td, q in timed.items() if data_key in q]
      if len(axes) != 1:
        raise ValueError(
            f'auxiliary requests {sorted(entries)} of {data_key!r} must be'
            ' observed at the lead times of exactly one other entry of the'
            f' same dataset, found {len(axes)} candidate lead time axes'
        )
      timed[axes[0]][data_key].update(entries)

    # Time-varying fields are sliced at the lead times of their dataset.
    for data_key, entries in varying.items():
      for var_name, entry in entries.items():
        field, _ = typing.unwrap_auxiliary(entry)
        td = cx.coords.extract(field.coordinate, coordinates.TimeDelta)
        if data_key not in timed.get(td, {}):
          raise ValueError(
              f'time-varying field in query {data_key}/{var_name} has lead'
              f' times {td}, which are not the lead times of an observed'
              f' entry of {data_key!r}'
          )
        timed[td][data_key][var_name] = entry

    initial_queries: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    by_step: dict[np.timedelta64, dict[str, dict[str, Any]]] = (
        collections.defaultdict(lambda: collections.defaultdict(dict))
    )
    final_deltas = set()
    for td, queries in timed.items():
      deltas = np.asarray(td.deltas)
      if deltas.size == 0 or np.any(np.diff(deltas) <= _ZERO):
        raise ValueError(f'lead times must be strictly increasing, got {td}')
      if deltas[0] < _ZERO:
        raise ValueError(f'lead times must be non-negative, got {td}')
      if deltas[0] == _ZERO:
        for data_key, entries in queries.items():
          initial_queries[data_key].update(
              {k: _at_lead_time(v, 0) for k, v in entries.items()}
          )
        queries = {
            data_key: {
                k: _at_lead_time(v, slice(1, None)) for k, v in entries.items()
            }
            for data_key, entries in queries.items()
        }
        deltas = deltas[1:]
      if deltas.size == 0:
        continue
      steps = np.unique(np.diff(deltas)) if deltas.size > 1 else deltas[:1]
      if steps.size != 1:
        raise ValueError(f'lead times must be uniformly spaced, got {td}')
      if deltas[0] != steps[0]:
        raise ValueError(f'lead times must be multiples of their spacing: {td}')
      final_deltas.add(deltas[-1])
      for data_key, entries in queries.items():
        by_step[steps[0]][data_key].update(entries)
    if len(final_deltas) > 1:
      raise ValueError(
          'all targets must share the final lead time of the window, got'
          f' {sorted(final_deltas)}'
      )
    duration = final_deltas.pop() if final_deltas else _ZERO

    def with_static(queries):
      return {
          data_key: dict(static.get(data_key, {})) | dict(entries)
          for data_key, entries in queries.items()
      }

    steps = sorted(by_step)
    return WindowPlan(
        initial_queries=with_static(initial_queries),
        queries_per_timedelta=tuple(with_static(by_step[s]) for s in steps),
        timedeltas=tuple(steps),
        duration=duration,
    )

  def duration(self, targets: typing.Observation) -> np.timedelta64:
    """Returns the length of the rollout implied by `targets`."""
    return self.plan(targets).duration

  def steps(self, model: api.Model, targets: typing.Observation) -> int:
    """Returns the number of model steps taken over the window."""
    duration = self.duration(targets)
    if duration == _ZERO:
      return 0
    return api.calculate_sub_steps(model.timestep, duration)

  def predict(
      self, model: api.Model, targets: typing.Observation
  ) -> typing.Observation:
    """Returns the model's observations over the window.

    Args:
      model: Model at the start of the window.  Mutated in place: on return it
        holds the state at the end of the window.
      targets: Observations whose coordinates define what is observed when.

    Returns:
      Observations with a leading ``timedelta`` axis per variable, matching
      the lead times of the corresponding targets.
    """
    plan = self.plan(targets)
    initial = {}
    if any(entries for entries in plan.initial_queries.values()):
      initial = model.observe(plan.initial_queries)
      td0 = coordinates.TimeDelta(np.array([_ZERO]))
      initial = jax.tree.map(
          lambda f: f.broadcast_like(cx.coords.compose(td0, f.coordinate)),
          initial,
          is_leaf=cx.is_field,
      )
    if plan.duration == _ZERO:
      return initial
    observations = rollout_utils.unroll(
        model,
        plan.queries_per_timedelta,
        plan.timedeltas,
        plan.steps,
        remat_steps=self.remat_steps,
    )
    if not initial:
      return observations
    return _concatenate_leading_times(initial, observations)


@dataclasses.dataclass(frozen=True)
class AggregatingWindow:
  """A `Window` that scores the observations inside the rollout.

  `Window.predict` materializes the trajectory in observation space and the
  cost scores it afterwards; this is simple and lets any term look at the
  predictions, but memory grows with the number of observations.  Here the
  `evaluator` of the observation misfit is applied at every observation time
  to the observations of that time and the matching slice of the targets, and
  its ``AggregationState``s are accumulated through the scan, as in the
  trainer.  `aggregate` returns the accumulated states; ``costs.
  ObservationMisfit`` with the same `evaluator` turns them into the misfit.
  `predict` still materializes, for diagnostics.

  Drop-in for `Window` in ``VariationalAssimilation``::

    window = AggregatingWindow(queries_spec, evaluator=obs_evaluator)
    cost = Cost({'observations': ObservationMisfit(obs_evaluator), ...})

  Attributes:
    queries_spec: See `Window`.
    evaluator: The ``terrax.metrics`` loss evaluator of the observation
      misfit.  Its aggregators must reduce every dimension of the statistics
      except ``timedelta``, which is accumulated by the scan; with
      ``skip_missing=True`` (the default) a ``timedelta`` entry in
      ``dims_to_reduce`` is simply ignored on single time slices.
    remat_steps: See `Window`.
  """

  queries_spec: data_specs.QueriesSpec
  evaluator: evaluators.EvaluatorLike
  remat_steps: bool = False

  @property
  def materializing(self) -> Window:
    """The equivalent `Window` that returns predictions."""
    return Window(self.queries_spec, remat_steps=self.remat_steps)

  def plan(self, targets: typing.Observation) -> WindowPlan:
    """See `Window.plan`."""
    return self.materializing.plan(targets)

  def duration(self, targets: typing.Observation) -> np.timedelta64:
    """See `Window.duration`."""
    return self.materializing.duration(targets)

  def steps(self, model: api.Model, targets: typing.Observation) -> int:
    """See `Window.steps`."""
    return self.materializing.steps(model, targets)

  def predict(
      self, model: api.Model, targets: typing.Observation
  ) -> typing.Observation:
    """See `Window.predict`; materializes the observations."""
    return self.materializing.predict(model, targets)

  def aggregate(
      self, model: api.Model, targets: typing.Observation
  ) -> dict[str, Any]:
    """Returns the evaluator's aggregation states over the window.

    Args:
      model: Model at the start of the window.  Mutated in place: on return it
        holds the state at the end of the window.
      targets: Observations to score the model against.

    Returns:
      Aggregation states keyed like ``evaluator.evaluate(predictions,
      targets)`` would be for the materialized trajectory, summed over all
      observation times.
    """
    plan = self.plan(targets)
    aggregate = lambda observations, slice_targets: self.evaluator.evaluate(
        pytree_utils.select_like(observations, slice_targets), slice_targets
    )
    states = {}
    initial_targets = _targets_for(plan.initial_queries, targets, initial=True)
    if jax.tree.leaves(initial_targets):
      states = aggregate(model.observe(plan.initial_queries), initial_targets)
    if plan.duration == _ZERO:
      return states
    states_per_scan = rollout_utils.unroll_and_aggregate(
        model,
        plan.queries_per_timedelta,
        plan.timedeltas,
        plan.steps,
        targets=tuple(
            _targets_for(queries, targets, initial=False)
            for queries in plan.queries_per_timedelta
        ),
        aggregate=aggregate,
        remat_steps=self.remat_steps,
    )
    for scan_states in states_per_scan:
      states = _merge_states(states, scan_states)
    return states


def _targets_for(
    queries: typing.Queries, targets: typing.Observation, initial: bool
) -> typing.Observation:
  """Returns the targets of the coordinate requests in `queries`.

  Args:
    queries: Queries of one observation interval or of the window start.
    targets: Observations of the window.
    initial: Whether to return the slice at lead time zero without its
      ``timedelta`` axis, rather than the lead times of the rollout.

  Returns:
    Targets keyed like the observations of the coordinate requests.
  """
  result = {}
  for data_key, entries in queries.items():
    selected = {}
    for var_name, entry in entries.items():
      inner, is_aux = typing.unwrap_auxiliary(entry)
      if is_aux or not cx.is_coord(inner):
        continue
      target = targets[data_key][var_name]
      td = cx.coords.extract(target.coordinate, coordinates.TimeDelta)
      starts_at_zero = bool(td.deltas[0] == _ZERO)
      if initial:
        index = 0
      else:
        index = slice(1, None) if starts_at_zero else slice(None)
      selected[var_name] = _at_lead_time(target, index)
    if selected:
      result[data_key] = selected
  return result


def _merge_states(a: Any, b: Any) -> Any:
  """Merges nested dicts of accumulators, adding entries present in both.

  Aggregation states of the same variables from different scans (e.g. the
  ``t=0`` slice and the rollout) are added; variables that appear in one scan
  only are kept, so the result covers every observed variable once.

  Args:
    a: Nested dict of accumulators.
    b: Nested dict of accumulators.

  Returns:
    The merged accumulators.
  """
  if isinstance(a, dict) and isinstance(b, dict):
    if not a:
      return b
    if not b:
      return a
    result = dict(a)
    for key, value in b.items():
      result[key] = _merge_states(a[key], value) if key in a else value
    return result
  if isinstance(a, aggregation.AggregationState) and isinstance(
      b, aggregation.AggregationState
  ):
    return aggregation.AggregationState(
        _merge_states(a.sum_weighted_statistics, b.sum_weighted_statistics),
        _merge_states(a.sum_weights, b.sum_weights),
    )
  return a + b  # Fields: accumulated statistics of the same variable.


def _at_lead_time(entry: Any, index: int | slice) -> Any:
  """Returns a time-varying field entry at `index` of its lead times.

  Args:
    entry: Query entry, possibly `typing.Auxiliary`.  Coordinate requests and
      static fields are returned unchanged.
    index: Index into the lead times.  An integer drops the ``timedelta`` axis
      (the entry becomes a static field of the initial queries), a slice
      keeps it.

  Returns:
    The entry at `index`, wrapped like `entry`.
  """
  inner, is_aux = typing.unwrap_auxiliary(entry)
  if not cx.is_field(inner) or 'timedelta' not in inner.dims:
    return entry
  td = cx.coords.extract(inner.coordinate, coordinates.TimeDelta)
  if isinstance(index, int):
    inner = cx.cmap(lambda x: x[index])(inner.untag(td))
  else:
    inner = cx.cpmap(lambda x: x[index])(inner.untag(td)).tag(
        coordinates.TimeDelta(np.asarray(td.deltas)[index])
    )
  return typing.Auxiliary(inner) if is_aux else inner


def _validate_query_coord(
    spec: cx.Coordinate | data_specs.CoordSpec,
    coord: cx.Coordinate,
    full_coord: cx.Coordinate,
    data_key: str,
    var_name: str,
) -> None:
  """Raises if the target coordinate is not compatible with the query spec."""
  try:
    if isinstance(spec, data_specs.CoordSpec):
      candidate = full_coord if 'timedelta' in spec.coord.dims else coord
      spec.validate_compatible(candidate)
    elif not cx.contains_dims(coord, spec):
      raise ValueError(
          f'target coordinate {coord} does not contain the query {spec}'
      )
  except ValueError as e:
    e.add_note(f'Inconsistent query entry {data_key}/{var_name}.')
    raise


def _concatenate_leading_times(
    initial: typing.Observation, observations: typing.Observation
) -> typing.Observation:
  """Prepends the lead time 0 observations to the rollout observations."""
  flat_initial, _ = pytree_utils.flatten_dict(initial)
  flat_rollout, empty = pytree_utils.flatten_dict(observations)
  combined = dict(flat_rollout)
  for key, head in flat_initial.items():
    if key not in flat_rollout:
      combined[key] = head
      continue
    tail = flat_rollout[key]
    head_td = cx.coords.extract(head.coordinate, coordinates.TimeDelta)
    tail_td = cx.coords.extract(tail.coordinate, coordinates.TimeDelta)
    new_td = coordinates.TimeDelta(
        np.concatenate([head_td.deltas, tail_td.deltas])
    )
    head = head.order_as(*tail.dims)
    concat = lambda x, y: jnp.concatenate([x, y], axis=0)
    combined[key] = cx.cpmap(concat)(
        head.untag(head_td), tail.untag(tail_td)
    ).tag(new_td)
  return pytree_utils.unflatten_dict(combined, empty)
