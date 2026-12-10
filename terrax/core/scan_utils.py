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

"""Utilities for nested scan transformations used to rollout models."""

import functools
from typing import Sequence, TypeAlias

import coordax as cx
import jax
import numpy as np
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import pytree_utils
from terrax.core import typing

_ScanSpecEntry: TypeAlias = (
    cx.Coordinate | data_specs.FieldInQuerySpec[cx.Coordinate]
)
# Specs used to set up nested scans: coordinates or `FieldInQuerySpec` with
# concrete coordinates, optionally wrapped in `typing.Auxiliary`.
CoordOrFinalizedQuery: TypeAlias = (
    _ScanSpecEntry | typing.Auxiliary[_ScanSpecEntry]
)
ConcreteSpecs: TypeAlias = (
    dict[str, dict[str, CoordOrFinalizedQuery]]
    | dict[str, CoordOrFinalizedQuery]
)
# A pytree of `cx.Field` that provides data for a nested scan.
InputsLike: TypeAlias = dict[str, dict[str, cx.Field]] | dict[str, cx.Field]


def _get_coord(spec: CoordOrFinalizedQuery) -> cx.Coordinate:
  """Unwraps Auxiliary and FieldInQuerySpec if present."""
  spec, _ = typing.unwrap_auxiliary(spec)
  if isinstance(spec, data_specs.FieldInQuerySpec):
    return spec.spec
  return spec


def _extract_timedelta(
    spec: CoordOrFinalizedQuery,
) -> coordinates.TimeDelta:
  """Extracts TimeDelta axis from a spec or raises if none found."""
  coordinate = _get_coord(spec)
  return cx.coords.extract(coordinate, coordinates.TimeDelta)


def _is_spec_leaf(x) -> bool:
  """Returns True if x is a Coordinate, FieldInQuerySpec, or Auxiliary."""
  return isinstance(
      x, (cx.Coordinate, data_specs.FieldInQuerySpec, typing.Auxiliary)
  )


def _drop_none_from_nested_dict(nested: ConcreteSpecs) -> ConcreteSpecs:
  """Filters out None values from a pytree."""
  flat, _ = pytree_utils.flatten_dict(nested)
  flat = {k: v for k, v in flat.items() if v is not None}
  return pytree_utils.unflatten_dict(flat)


def group_by_timedeltas(
    inputs_spec: ConcreteSpecs,
    dt: np.timedelta64 | None = None,
    ref_t0: np.timedelta64 | None = None,
    extra_dts: Sequence[np.timedelta64] = (),
) -> Sequence[tuple[np.timedelta64, ConcreteSpecs]]:
  """Returns input specs grouped by their dt steps in the increasing order."""
  map_coords = functools.partial(jax.tree.map, is_leaf=_is_spec_leaf)
  td_axes = map_coords(_extract_timedelta, inputs_spec)
  td_axes_flat = jax.tree.leaves(td_axes, is_leaf=_is_spec_leaf)
  unique_timedelta_axes = set(td_axes_flat)

  def _get_step(timedelta_axis: coordinates.TimeDelta):
    steps = np.unique(np.diff(timedelta_axis.deltas))
    if steps.size == 0:
      if ref_t0 is None:
        raise ValueError(
            'Cannot infer step from TimeDelta of size 1 without reference t0.'
        )
      return timedelta_axis.deltas[0] - ref_t0
    elif steps.size == 1:
      return steps[0]
    else:
      raise ValueError(f'Non-uniform TimeDelta found: {timedelta_axis}')

  step_to_axis = {_get_step(td): td for td in unique_timedelta_axes}
  additional_dts = ((dt,) if dt is not None else ()) + tuple(extra_dts)
  for extra_dt in additional_dts:
    if not any(extra_dt == step for step in step_to_axis):
      step_to_axis[extra_dt] = None
  groups = []
  for step, axis in step_to_axis.items():
    # pylint: disable=cell-var-from-loop
    group = map_coords(
        lambda x: x if axis in _get_coord(x).axes else None, inputs_spec
    )
    # pylint: enable=cell-var-from-loop
    group = _drop_none_from_nested_dict(group)
    groups.append((step, group))
  return sorted(tuple(groups), key=lambda x: x[0])


def shared_final_leadtime(inputs_spec: ConcreteSpecs) -> np.timedelta64:
  """Returns the shared end time for all timedeltas in `inputs_spec`."""
  leaves = jax.tree.leaves(inputs_spec, is_leaf=_is_spec_leaf)
  final_deltas = [_extract_timedelta(c).deltas[-1] for c in leaves]
  final_deltas = set(final_deltas)
  if len(final_deltas) == 1:
    [final_delta] = list(final_deltas)
  else:
    raise ValueError(
        f'Expected exactly one shared final delta, found:: {final_deltas}'
    )
  return final_delta


def _compute_steps_and_validate(
    by_td: Sequence[tuple[np.timedelta64, ConcreteSpecs]],
    outer_delta: np.timedelta64,
    ref_t0: np.timedelta64 | None = None,
) -> tuple[int, ...]:
  """Computes scan steps and validates that timedelta axes are congruent."""
  if ref_t0 is not None:
    outer_delta = outer_delta - ref_t0
  steps = []
  for delta, _ in reversed(by_td):
    n_steps, reminder = divmod(outer_delta, delta)
    if reminder:
      raise ValueError(
          f'deltas are not congruent with: {outer_delta=} and {delta=}.'
      )
    steps.append(int(n_steps))
    outer_delta = delta
  return tuple(reversed(steps))


def scan_steps_from_timedeltas(
    timedeltas: Sequence[np.timedelta64],
    outer_delta: np.timedelta64,
    ref_t0: np.timedelta64 | None = None,
) -> tuple[int, ...]:
  """Returns scan steps from a sequence of timedeltas."""
  with_dummy_spec = [(td, {}) for td in timedeltas]
  return _compute_steps_and_validate(with_dummy_spec, outer_delta, ref_t0)


def nested_scan_specs(
    inputs_spec: ConcreteSpecs,
    dt: np.timedelta64 | None = None,
    ref_t0: np.timedelta64 | None = None,
    extra_dts: Sequence[np.timedelta64] = (),
) -> tuple[ConcreteSpecs, ...]:
  """Returns sequence of input spec for `inputs_spec` with nestable timedeltas.

  Partitions single inputs_spec with potentially varying TimeDelta axes into a
  sequence of nested spec objects ordered from most frequently appearing to
  least frequently appearing entries. This can be used to set up a nested scan
  computation with returned specs ordered from the most inner to the most outer
  scan loops. For such partition to work, all timedelta axes must be congruent,
  meaning that all timedelta axes must be uniformly spaced and have steps
  that nest inside one another and share a common final timedelta value. If `dt`
  is provided, it is treated as a smallest step in addition to steps present in
  timedelta axes. Any `extra_dts` not already present are inserted as empty
  levels at their sorted cadence positions.

  Args:
    inputs_spec: Specification of data with timedelta axes to process.
    dt: Optional numpy timedelta defining the inner-most scan step.
    ref_t0: Optional timedelta to use for step inference of TimeDelta of size 1.
    extra_dts: Optional additional scan cadences to include in the nesting.

  Returns:
    A tuple of input specs, one for each level of the nested scan, ordered from
    innermost to outermost.
  """
  dt_and_specs = group_by_timedeltas(
      inputs_spec, dt, ref_t0, extra_dts=extra_dts
  )
  _compute_steps_and_validate(
      dt_and_specs, shared_final_leadtime(inputs_spec), ref_t0
  )
  return tuple(spec for _, spec in dt_and_specs)


def nested_scan_steps(
    inputs_spec: ConcreteSpecs,
    dt: np.timedelta64 | None = None,
    ref_t0: np.timedelta64 | None = None,
    extra_dts: Sequence[np.timedelta64] = (),
) -> tuple[int, ...]:
  """Returns nested scan lengths from innermost to outermost.

  Computes the number of steps for each level of a nested scan based on the
  `inputs_spec` and an optional finest-grained timestep `dt`. The time steps in
  `inputs_spec` must be congruent.

  Args:
    inputs_spec: Specification of data with timedelta axes to process.
    dt: Optional numpy timedelta defining the inner-most scan step.
    ref_t0: Optional timedelta to use for step inference of TimeDelta of size 1.
    extra_dts: Optional additional scan cadences to include in the nesting.

  Returns:
    A tuple of integers representing the number of scan steps for each level,
    from the innermost to the outermost scan.
  """
  dts_and_specs = group_by_timedeltas(
      inputs_spec, dt, ref_t0, extra_dts=extra_dts
  )
  outer_delta = shared_final_leadtime(inputs_spec)
  return _compute_steps_and_validate(dts_and_specs, outer_delta, ref_t0)


def nest_data_for_scans(
    inputs: InputsLike,
    dt: np.timedelta64 | None = None,
    ref_t0: np.timedelta64 | None = None,
    scan_steps: tuple[int, ...] | None = None,
    scan_specs: tuple[ConcreteSpecs, ...] | None = None,
    extra_dts: Sequence[np.timedelta64] = (),
) -> tuple[InputsLike, ...]:
  """Returns `inputs` partitioned into subsets corresponding to scan nesting.

  Args:
    inputs: A pytree of `cx.Field` objects providing data for the scan.
    dt: Optional numpy timedelta defining the inner-most scan step.
    ref_t0: Optional timedelta to use for step inference of TimeDelta of size 1.
    scan_steps: Optional tuple of scan steps for each level. If provided,
      `scan_specs` must also be provided.
    scan_specs: Optional tuple of concrete specs for each level. If provided,
      `scan_steps` must also be provided.
    extra_dts: Optional additional scan cadences to include when inferring
      `scan_steps` and `scan_specs`.

  Returns:
    A tuple of `InputsLike` objects, one for each level of the nested scan.
  """
  in_spec = jax.tree.map(lambda x: x.coordinate, inputs, is_leaf=cx.is_field)
  if scan_steps is None and scan_specs is None:
    scan_steps = nested_scan_steps(in_spec, dt, ref_t0, extra_dts=extra_dts)
    scan_specs = nested_scan_specs(in_spec, dt, ref_t0, extra_dts=extra_dts)
  elif scan_steps is None or scan_specs is None:
    raise ValueError(
        'scan_steps and scan_specs must be either both provided or inferred'
    )

  if len(scan_steps) != len(scan_specs):
    raise ValueError(
        'scan_steps and scan_specs must have the same length, '
        f'got {len(scan_steps)=} and {len(scan_specs)=}.'
    )

  nested_data = []
  for i, spec in enumerate(scan_specs):
    shape = scan_steps[i:][::-1]

    # pylint: disable=cell-var-from-loop
    def _reshape(field: cx.Field):
      td = _extract_timedelta(field.coordinate)
      reshape_fn = lambda tree: jax.tree.map(lambda x: x.reshape(shape), tree)
      # cpmap keeps the nested scan axes at the position of `td`.
      return cx.cpmap(reshape_fn)(field.untag(td))

    fs_for_spec = pytree_utils.replace_with_matching_or_default(
        spec, inputs, None, check_used_all_replace_keys=False
    )
    fs_for_spec = jax.tree.map(_reshape, fs_for_spec, is_leaf=cx.is_field)
    nested_data.append(fs_for_spec)
  return tuple(nested_data)


def ravel_data_from_nested_scans(
    outputs: InputsLike,
    outputs_spec: ConcreteSpecs,
) -> InputsLike:
  """Returns `inputs` raveled and labeled with timedeltas in `outputs_spec`."""

  def _retag(field: cx.Field, coord):
    coord = _get_coord(coord)
    timedelta = cx.coords.extract(coord, coordinates.TimeDelta)
    ravel_fn = lambda tree: jax.tree.map(lambda x: x.ravel(), tree)
    result = cx.cmap(ravel_fn)(field).tag(timedelta)
    if not cx.contains_dims(result.coordinate, coord):
      raise ValueError(
          f'Coordinate mismatch: {result.coordinate} does not contain {coord}'
      )
    return result

  def _is_leaf(x):
    return cx.is_field(x) or _is_spec_leaf(x)

  return jax.tree.map(_retag, outputs, outputs_spec, is_leaf=_is_leaf)
