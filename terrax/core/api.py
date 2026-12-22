# Copyright 2024 Google LLC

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
"""Modeling API."""

from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
import dataclasses
import functools
import hashlib
import types
from typing import Any, Callable

import coordax as cx
import fiddle as fdl
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import fiddle_tags  # pylint: disable=unused-import
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.core import pytree_utils
from terrax.core import random_processes
from terrax.core import scan_utils
from terrax.core import treescope_utils
from terrax.core import typing


def calculate_sub_steps(
    timestep: np.timedelta64, duration: typing.TimedeltaLike
) -> int:
  """Calculate the number of time-steps required to simulate a time interval."""
  duration = pd.Timedelta(duration)
  time_step_ratio = duration / timestep
  if abs(time_step_ratio - round(time_step_ratio)) > 1e-6:
    raise ValueError(
        f'non-integral time-step ratio: {duration=} is not a multiple of '
        f'the internal model timestep {timestep}'
    )
  return round(time_step_ratio)


# Default model state axes specifies which model variables are carried through
# scan iterations and which are closed over.
DEFAULT_MODEL_STATE_AXES = nnx.StateAxes({
    typing.DynamicInput: None,  # close over the dynamic inputs.
    nnx.Param: None,
    ...: nnx.Carry,
})


@nnx.dataclass
class Model(nnx.Module, abc.ABC):
  """Base class for stateful, modular forecast systems.

  Running a model must change only its simulation state: rollouts and
  `InferenceModel` discard changes made to other variables. See
  `typing.SimulationVariable` for the rule, and
  `testing.assert_only_simulation_state_changes` to test a model for it.
  """

  mesh: parallelism.Mesh = nnx.static(
      default_factory=parallelism.default_mesh, kw_only=True
  )
  fiddle_config: fdl.Config[Model] | None = nnx.static(default=None, init=False)

  @abc.abstractmethod
  def assimilate(self, inputs: typing.Observation) -> None:
    """Assimilates inputs into the model state."""
    raise NotImplementedError()

  @abc.abstractmethod
  def advance(self) -> None:
    """Advances the model state by one timestep."""
    raise NotImplementedError()

  @abc.abstractmethod
  def observe(self, queries: typing.Queries) -> typing.Observation:
    """Computes observations specified in `queries` from the model state.

    For each dataset key in `queries`, the result contains exactly the entries
    that are not wrapped in `typing.Auxiliary`: coordinate entries are computed
    on that coordinate and field entries are returned unchanged. See
    `typing.Query` for the meaning of query entries.

    Args:
      queries: Query entries keyed by dataset key and variable name.

    Returns:
      Observations keyed by dataset key and variable name.
    """
    raise NotImplementedError()

  @property
  @abc.abstractmethod
  def timestep(self):
    """Returns the timestep of the model."""
    raise NotImplementedError()

  # TODO(dkochkov): Consider if creating VectorizedModel explicitly is better
  # than having a method that returns a VectorizedModel instance.
  def to_vectorized(
      self,
      vectorization_specs: dict[nnx.filterlib.Filter, cx.Coordinate],
      *,
      clone_all: bool = False,
      validate_filter_matches: bool = False,
      assimilate_vec_axes: cx.Coordinate | None = None,
      advance_vec_axes: cx.Coordinate | None = None,
      observe_vec_axes: ObserveVecAxes | None = None,
      init_randomness_vec_axes: InitRandomnessVecAxes | None = None,
      dynamic_inputs_vec_axes: cx.Coordinate | None = None,
      diagnostics_vec_axes: cx.Coordinate | None = None,
  ) -> VectorizedModel:
    return VectorizedModel.from_model_with_vectorization(
        self,
        vectorization_specs,
        clone_all=clone_all,
        validate_filter_matches=validate_filter_matches,
        assimilate_vec_axes=assimilate_vec_axes,
        advance_vec_axes=advance_vec_axes,
        observe_vec_axes=observe_vec_axes,
        init_randomness_vec_axes=init_randomness_vec_axes,
        dynamic_inputs_vec_axes=dynamic_inputs_vec_axes,
        diagnostics_vec_axes=diagnostics_vec_axes,
    )

  @property
  def simulation_state_filters(
      self,
  ) -> typing.SimulationState[nnx.filterlib.Filter]:
    """Returns SimulationState specs specifying filters for state components."""
    return typing.SimulationState(
        prognostics=typing.Prognostic,
        diagnostics=typing.Diagnostic,
        randomness=typing.Randomness,
        extras={'coupling': typing.Coupling},
    )

  @property
  def simulation_state(self) -> typing.SimulationState:
    """Returns the simulation state of the model."""
    extract_state = lambda k: nnx.clone(nnx.state(self, k))
    return typing.SimulationState(
        prognostics=extract_state(self.simulation_state_filters.prognostics),
        diagnostics=extract_state(self.simulation_state_filters.diagnostics),
        randomness=extract_state(self.simulation_state_filters.randomness),
        extras={
            k: extract_state(v)
            for k, v in self.simulation_state_filters.extras.items()
        },
    )

  def set_simulation_state(self, state: typing.SimulationState) -> None:
    """Sets the simulation state of the model."""
    nnx.update(self, state.prognostics)
    nnx.update(self, state.diagnostics)
    nnx.update(self, state.randomness)
    for v in state.extras.values():
      nnx.update(self, v)

  def update_dynamic_inputs(
      self,
      dynamic_inputs: dict[str, dict[str, cx.Field]],
  ) -> None:
    """Calls update_dynamic_inputs on all DynamicInputModule submodules."""
    for covariate_module in module_utils.retrieve_subclass_modules(
        self, dynamic_io.DynamicInputModule
    ):
      covariate_module.update_dynamic_inputs(dynamic_inputs)

  @module_utils.ensure_unchanged_state_structure
  def initialize_random_processes(self, rng: cx.Field) -> None:
    """Generates new unconditional samples for all random process submodules."""
    modules = module_utils.retrieve_subclass_modules(
        self, random_processes.RandomProcessModule
    )
    split_fn = lambda k: tuple(jax.random.split(k, len(modules)))
    rngs = cx.cmap(split_fn)(rng)
    for random_process, key in zip(modules, rngs):
      random_process.unconditional_sample(key)

  @module_utils.ensure_unchanged_state_structure
  def reset_diagnostic_state(self):
    for diagnostic_module in module_utils.retrieve_subclass_modules(
        self, diagnostics.DiagnosticModule
    ):
      diagnostic_module.reset_diagnostic_state()

  def diagnostic_values(self) -> typing.Pytree:
    outputs = {}
    for diagnostic_module in module_utils.retrieve_subclass_modules(
        self, diagnostics.DiagnosticModule
    ):
      outputs |= diagnostic_module.diagnostic_values()
    return outputs

  @property
  def dynamic_inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns inputs spec for all DynamicInputModule components."""
    dynamic_input_modules = module_utils.retrieve_subclass_modules(
        self, dynamic_io.DynamicInputModule
    )
    all_inputs_spec = {}
    for module in dynamic_input_modules:
      for k, v in module.inputs_spec.items():
        if k not in all_inputs_spec:  # new data key, add all specs.
          all_inputs_spec[k] = v
        else:
          # existing data key, check that all overlapping specs are consistent.
          current = all_inputs_spec[k]
          for var_name, var_spec in v.items():
            if var_name in current and var_spec != current[var_name]:
              raise ValueError(
                  f'Inconsistent specs for {k}/{var_name}: {var_spec} vs'
                  f' {current[var_name]}'
              )
            else:
              all_inputs_spec[k][var_name] = var_spec
    return all_inputs_spec

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns inputs spec supported by this model."""
    raise NotImplementedError()

  @classmethod
  def from_fiddle_config(
      cls,
      config: fdl.Config[Model],
      mesh: parallelism.MeshUpdates = None,
      attrs_to_update: Sequence[str] = ('spmd_mesh',),
      *,
      eager: bool = False,
  ) -> Model:
    """Builds a model from a Fiddle config, optionally overriding its `Mesh`.

    Args:
      config: Fiddle configuration for a `Model` subclass.
      mesh: Optional `parallelism.Mesh` (or mapping from Fiddle tags to `Mesh`
        instances) to apply to `Mesh` nodes in `config` before building. If
        `None`, builds `config` with its existing `Mesh` configuration.
      attrs_to_update: `Mesh` attribute names to copy from `mesh` into `config`
        when `mesh` is provided. Defaults to `('spmd_mesh',)`, which updates the
        device mesh while preserving partition schemas defined in `config`.
      eager: If `True`, builds and shards the model eagerly instead of inside
        `nnx.jit`. Useful when model initialization performs host-side NumPy or
        Python operations on JAX arrays that are incompatible with JIT tracing.

    Returns:
      The constructed `Model` instance with `model.fiddle_config` stripped of
      `spmd_mesh` topology information.
    """
    # TODO(shoyer): Consider moving this method into a dedicated config module
    # (maybe also with some utilities from checkpointing).
    if not issubclass(config.__fn_or_cls__, Model):  # pyrefly: ignore[bad-argument-type]
      raise ValueError(
          f'Fiddle config defines {config.__fn_or_cls__} '
          'which does not inherit from the Model class'
      )
    updated_config = config
    if mesh is not None:
      updated_config = parallelism.update_mesh_properties(
          config, mesh=mesh, attrs_to_update=attrs_to_update
      )

    def build_and_shard():
      with nnx.use_eager_sharding(False):
        model = fdl.build(updated_config)
      nnx.update(
          model,
          parallelism.shard_module_states(model, fallback_mesh=model.mesh),
      )
      return model

    model = build_and_shard() if eager else nnx.jit(build_and_shard)()
    model.fiddle_config = parallelism.update_mesh_properties(
        updated_config, mesh=None
    )
    return model

  def __treescope_root_repr__(self):
    """Returns a treescope rendering that expands shared submodules once."""
    return treescope_utils.render_shared_modules_once(self)

  def __init_subclass__(cls, **kwargs):
    super().__init_subclass__(pytree=False, **kwargs)


ObserveVecAxes = (
    cx.Coordinate | Mapping[str | types.EllipsisType, cx.Coordinate]
)
InitRandomnessVecAxes = (
    cx.Coordinate | Mapping[nnx.filterlib.Filter, cx.Coordinate]
)


@dataclasses.dataclass(frozen=True)
class _MethodVecAxes:
  """Normalized, hashable per-method vectorization overrides."""

  assimilate: cx.Coordinate | None = None
  advance: cx.Coordinate | None = None
  observe: tuple[tuple[str | types.EllipsisType, cx.Coordinate], ...] | None = (
      None
  )
  init_randomness: (
      tuple[tuple[nnx.filterlib.Filter, cx.Coordinate], ...] | None
  ) = None
  dynamic_inputs: cx.Coordinate | None = None
  diagnostics: cx.Coordinate | None = None


def _merge_key_vec_axes(
    head: Mapping[Any, cx.Coordinate],
    tail: Mapping[Any, cx.Coordinate],
) -> dict[Any, cx.Coordinate]:
  """Prepends `head` axes onto `tail` axes key-by-key using `...` fallbacks."""
  h_def, t_def = head.get(...), tail.get(...)
  merged: dict[Any, cx.Coordinate] = {}
  for key in dict.fromkeys((*head, *tail)):
    if key is ...:
      continue
    h, t = head.get(key, h_def), tail.get(key, t_def)
    if h is None or t is None:
      missing_in = 'new' if h is None else 'earlier'
      raise ValueError(
          f'Key {key!r} is missing from the {missing_in} override when '
          f'composing {dict(head)!r} on top of {dict(tail)!r}.'
      )
    merged[key] = cx.coords.compose(h, t)
  if h_def is not None and t_def is not None:
    merged[...] = cx.coords.compose(h_def, t_def)
  return merged


def _compose_method_vec_axes(
    model: Model | VectorizedModel,
    new_overrides: Mapping[str, Any],
) -> _MethodVecAxes:
  """Composes all per-method overrides incrementally on `model`."""
  is_vec = isinstance(model, VectorizedModel)
  # pylint: disable=protected-access
  prev = model._method_vec_axes if is_vec else _MethodVecAxes()
  default_filter = {
      'assimilate': typing.Prognostic,
      'advance': typing.Prognostic,
      'observe': typing.Prognostic,
      'init_randomness': typing.Randomness,
      'dynamic_inputs': typing.DynamicInput,
      'diagnostics': typing.Diagnostic,
  }
  composed: dict[str, Any] = {}
  for name, state_filter in default_filter.items():
    new_val = new_overrides[name]
    prev_val = getattr(prev, name)
    if prev_val is None and new_val is None:
      composed[name] = None
      continue
    if prev_val is not None and new_val is None:
      raise ValueError(
          f'Chaining `to_vectorized` on a model that sets `{name}_vec_axes` '
          f'requires passing the incremental `{name}_vec_axes` added by this '
          'call explicitly (pass `cx.Scalar()` only if this call adds no axes '
          'for this method).'
      )
    if prev_val is not None:
      base = prev_val
    elif isinstance(model, VectorizedModel):
      try:
        base = model.vector_axis_for(state_filter)
      except ValueError as e:
        raise ValueError(
            f'Cannot infer existing `{name}_vec_axes` from the previous '
            f'`to_vectorized` call ({e}); set `{name}_vec_axes` on the call '
            'that introduced the fractional axis.'
        ) from e
    else:
      base = cx.Scalar()
    if name not in ('observe', 'init_randomness'):
      composed[name] = cx.coords.compose(new_val, base)
      continue
    is_coord = isinstance(new_val, cx.Coordinate)
    head: dict[Any, cx.Coordinate] = (
        {...: new_val} if is_coord else dict(new_val)
    )
    tail: dict[Any, cx.Coordinate] = (
        dict(base) if isinstance(base, tuple) else {...: base}
    )
    if name == 'init_randomness':
      merged = module_utils.merge_vectorized_axes(head, tail)
      if is_coord and ... not in tail:
        merged.pop(..., None)
    else:
      merged = _merge_key_vec_axes(head, tail)
    composed[name] = tuple(merged.items())
  # pylint: enable=protected-access
  return _MethodVecAxes(**composed)


def _all_coord_axes(
    axes_map: Mapping[Any, cx.Coordinate],
) -> set[cx.Coordinate]:
  """Returns the set of all 1D axes across values of `axes_map`."""
  result: set[cx.Coordinate] = set()
  for coord in axes_map.values():
    result.update(coord.axes)
  return result


def _validate_filter_keys(
    filters: Mapping[nnx.filterlib.Filter, cx.Coordinate], *, arg_name: str
) -> None:
  """Raises if a filter key is `True` or not a type/tag filter."""
  for f in filters:
    if isinstance(f, bool) and f:
      raise ValueError(
          f'Use `...` instead of `True` as the catch-all key in `{arg_name}`.'
      )
    if not module_utils.is_type_and_tag_filter(f):
      raise ValueError(
          f'`{arg_name}` keys must select variables by type and tag (combined'
          f' with `nnx.Any`, `nnx.All`, `nnx.Not` or `...`), but got {f!r}.'
          ' Path-based filters such as `nnx.PathContains` and custom callables'
          ' are not supported; tag the variables and use e.g.'
          ' `nnx.All(typing.Randomness, nnx.WithTag(tag))` instead.'
      )


def _validate_vectorization_and_overrides(
    model: Model,
    new_specs: Mapping[nnx.filterlib.Filter, cx.Coordinate],
    prev_axes: Mapping[nnx.filterlib.Filter, cx.Coordinate],
    merged_axes: Mapping[nnx.filterlib.Filter, cx.Coordinate],
    method_vec_axes: _MethodVecAxes,
) -> None:
  """Validates vectorization axes consistency, intrinsic dims, and overrides."""
  prev_by_dim = {
      ax.dims[0]: ax
      for ax in _all_coord_axes(prev_axes)
      if ax.dims[0] is not None
  }
  seen_new: dict[str, cx.Coordinate] = {}
  for coord in new_specs.values():
    for ax in coord.axes:
      dim = ax.dims[0]
      if dim is None:
        raise ValueError(f'Vectorization axes must be labeled, got {ax!r}.')
      existing = prev_by_dim.get(dim, seen_new.get(dim))
      if existing is not None and existing != ax:
        raise ValueError(
            f'Conflicting vectorization axis for dim {dim!r}: '
            f'{ax!r} vs {existing!r}.'
        )
      seen_new[dim] = ax

  for leaf in jax.tree.leaves(nnx.state(model), is_leaf=cx.is_field):
    if cx.is_field(leaf):
      for dim in leaf.dims:
        if dim is not None and dim not in prev_by_dim and dim in seen_new:
          raise ValueError(
              f'Vectorization axis dim {dim!r} collides with intrinsic model '
              'state dimension.'
          )

  valid_axes = _all_coord_axes(merged_axes)
  for field in dataclasses.fields(_MethodVecAxes):
    val = getattr(method_vec_axes, field.name)
    if val is None:
      continue
    coords = (val,) if isinstance(val, cx.Coordinate) else (c for _, c in val)
    for coord in coords:
      unknown = [ax for ax in coord.axes if ax not in valid_axes]
      if unknown:
        raise ValueError(
            f'`{field.name}_vec_axes` contains unknown axis {unknown!r} '
            f'(valid: {valid_axes!r}).'
        )


def _validate_arg_vector_axes(
    arg: Any,
    allowed_coord: cx.Coordinate,
    vector_axes: Mapping[nnx.filterlib.Filter, cx.Coordinate],
    context: str,
) -> None:
  """Rejects stray model vectorization dims on call arguments."""
  all_dims = {
      ax.dims[0]
      for ax in _all_coord_axes(vector_axes)
      if ax.dims[0] is not None
  }
  forbidden = all_dims - {
      ax.dims[0] for ax in allowed_coord.axes if ax.dims[0] is not None
  }
  if not forbidden:
    return
  for leaf in jax.tree.leaves(arg, is_leaf=cx.is_field):
    if cx.is_field(leaf):
      stray = [d for d in leaf.dims if d in forbidden]
      if stray:
        raise ValueError(
            f'{context} contains stray vectorization dims {stray} '
            f'(allowed: {allowed_coord!r}).'
        )


def _observe_with_axis_map(
    vmodel: VectorizedModel,
    queries: typing.Queries,
    observe_axes: Mapping[str | types.EllipsisType, cx.Coordinate],
) -> typing.Observation:
  """Groups `queries` by `observe_axes` and observes each group."""
  grouped: dict[cx.Coordinate, typing.Queries] = {}
  for key, query in queries.items():
    coord = observe_axes.get(key, observe_axes.get(...))
    if coord is None:
      raise ValueError(
          f'Query key {key!r} is not covered by `observe_vec_axes` '
          f'{dict(observe_axes)!r}.'
      )
    _validate_arg_vector_axes(
        query, coord, vmodel.vector_axes, context=f'query[{key!r}]'
    )
    grouped.setdefault(coord, {})[key] = query

  results: typing.Observation = {}
  for group_coord, group_queries in grouped.items():
    obs = vmodel.run_vectorized(
        lambda m, q: m.observe(q), group_coord, group_queries
    )
    results.update(obs)
  return {k: results[k] for k in queries}


def _initialize_random_processes_by_spec(
    model: Model,
    vector_axes: dict[nnx.filterlib.Filter, cx.Coordinate],
    init_spec: Mapping[nnx.filterlib.Filter, cx.Coordinate],
    rng: cx.Field,
) -> None:
  """Initializes each `RandomProcessModule` along its `init_spec` axes."""
  rp_modules = module_utils.retrieve_subclass_modules(
      model, random_processes.RandomProcessModule
  )
  if not rp_modules:
    return

  specific = [
      (nnx.filterlib.to_predicate(f), c)
      for f, c in init_spec.items()
      if f is not ...
  ]
  catchall = init_spec.get(...)
  rng_axes = set(rng.coordinate.axes)
  rp_coords: list[cx.Coordinate] = []

  for rp in rp_modules:
    matched: set[cx.Coordinate] = set()
    for path, var in nnx.to_flat_state(nnx.state(rp, typing.Randomness)):
      hits = [c for pred, c in specific if pred(path, var)]
      coord = hits[0] if len(hits) == 1 else (catchall if not hits else None)
      if coord is None:
        raise ValueError(
            f'Randomness at {path!r} must match exactly one entry in '
            f'init_randomness_vec_axes={dict(init_spec)!r}.'
        )
      matched.add(coord)
    if len(matched) > 1:
      raise ValueError(
          f'{type(rp).__name__} matched conflicting coordinates: {matched!r}.'
      )
    rp_coord = next(iter(matched), catchall or cx.Scalar())
    if rng_axes - set(rp_coord.axes):
      raise ValueError(
          f'rng coordinate {rng.coordinate} has axes not in '
          f'{type(rp).__name__} init axes {rp_coord}.'
      )
    rp_coords.append(rp_coord)

  module_rngs = cx.cmap(lambda k: tuple(jax.random.split(k, len(rp_modules))))(
      rng
  )
  for rp, rp_coord, rp_rng in zip(rp_modules, rp_coords, module_rngs):
    missing = tuple(ax for ax in rp_coord.axes if ax not in rng_axes)
    if missing:
      missing_coord = cx.coords.compose(*missing)
      rp_rng = cx.cmap(
          lambda k, shape=missing_coord.shape: jax.random.split(k, shape),
          out_axes=(*rp_rng.dims, ...),
      )(rp_rng).tag(missing_coord)
    sample_fn = module_utils.vectorize_module_fn(
        lambda m, key: m.unconditional_sample(key),
        vector_axes,
        rp_coord,
        mesh=model.mesh,
    )
    sample_fn(rp, rp_rng)


@nnx.dataclass
class VectorizedModel(Model):
  """A wrapper for a vectorized model."""

  vectorized_model: Model
  _vector_axes: tuple[tuple[nnx.filterlib.Filter, cx.Coordinate], ...] = (
      nnx.static(default=(), init=False)
  )
  _method_vec_axes: _MethodVecAxes = nnx.static(
      default_factory=_MethodVecAxes, init=False
  )

  @classmethod
  def from_model_with_vectorization(
      cls,
      model: Model | VectorizedModel,
      vectorization_specs: dict[nnx.filterlib.Filter, cx.Coordinate],
      *,
      clone_all: bool = False,
      validate_filter_matches: bool = False,
      assimilate_vec_axes: cx.Coordinate | None = None,
      advance_vec_axes: cx.Coordinate | None = None,
      observe_vec_axes: ObserveVecAxes | None = None,
      init_randomness_vec_axes: InitRandomnessVecAxes | None = None,
      dynamic_inputs_vec_axes: cx.Coordinate | None = None,
      diagnostics_vec_axes: cx.Coordinate | None = None,
  ) -> VectorizedModel:
    """Returns a vectorized model with the given vectorization specs.

    All `*_vec_axes` overrides specify the incremental axes added by this call
    (prepended to existing axes when chaining on a `VectorizedModel`). Once an
    override is set on a model, subsequent chained `to_vectorized` calls must
    pass that override explicitly.

    Args:
      model: Model or VectorizedModel to vectorize.
      vectorization_specs: Mapping from NNX filters to vectorization axes.
        Filters must select variables by type and tag, e.g. `typing.Prognostic`
        or `nnx.All(typing.Randomness, nnx.WithTag('operator'))`, or `...` for
        the catch-all remainder; `True`, path-based filters such as
        `nnx.PathContains`, and custom callables are rejected.
      clone_all: If True, clone the entire model before vectorizing so
        non-vectorized variables and containers are not aliased with `model`. If
        False (default), only vectorized variables are cloned.
      validate_filter_matches: If True, raise a `ValueError` if any non-`...`
        filter in `vectorization_specs` (or in a mapping
        `init_randomness_vec_axes`) matches no variables on `model`.
      assimilate_vec_axes: Optional explicit incremental vectorization axes for
        `assimilate`.
      advance_vec_axes: Optional explicit incremental vectorization axes for
        `advance`.
      observe_vec_axes: Optional explicit incremental vectorization axes for
        `observe`, as either a `cx.Coordinate` or `{query_key | ...:
        cx.Coordinate}`.
      init_randomness_vec_axes: Optional explicit incremental vectorization axes
        for `initialize_random_processes`, as a `cx.Coordinate` or `{filter |
        ...: cx.Coordinate}`. Filters must select variables by type and tag,
        same as in `vectorization_specs`.
      dynamic_inputs_vec_axes: Optional explicit incremental vectorization axes
        for `update_dynamic_inputs`.
      diagnostics_vec_axes: Optional explicit incremental vectorization axes for
        `reset_diagnostic_state` and `diagnostic_values`.

    Returns:
      A `VectorizedModel` wrapping the vectorized model.
    """
    _validate_filter_keys(vectorization_specs, arg_name='vectorization_specs')
    if isinstance(init_randomness_vec_axes, Mapping):
      _validate_filter_keys(
          init_randomness_vec_axes, arg_name='init_randomness_vec_axes'
      )
    if isinstance(model, VectorizedModel):
      prev_axes = model.vector_axes
      v_axes = module_utils.merge_vectorized_axes(
          vectorization_specs, prev_axes
      )
      model_to_vectorize = model.vectorized_model
    elif isinstance(model, Model):
      prev_axes = {}
      v_axes = vectorization_specs
      model_to_vectorize = model
    else:
      raise ValueError(
          f'Model type must be Model or VectorizedModel, got: {type(model)}'
      )

    method_vec_axes = _compose_method_vec_axes(
        model,
        {
            'assimilate': assimilate_vec_axes,
            'advance': advance_vec_axes,
            'observe': observe_vec_axes,
            'init_randomness': init_randomness_vec_axes,
            'dynamic_inputs': dynamic_inputs_vec_axes,
            'diagnostics': diagnostics_vec_axes,
        },
    )
    _validate_vectorization_and_overrides(
        model_to_vectorize,
        vectorization_specs,
        prev_axes,
        v_axes,
        method_vec_axes,
    )
    if validate_filter_matches and isinstance(
        init_randomness_vec_axes, Mapping
    ):
      rand_state = nnx.state(model_to_vectorize, typing.Randomness)
      unmatched_init = [
          f
          for f in init_randomness_vec_axes
          if f is not ... and not nnx.filter_state(rand_state, f)
      ]
      if unmatched_init:
        raise ValueError(
            'The following filters in `init_randomness_vec_axes` matched no'
            f' `Randomness` variables on {type(model_to_vectorize).__name__}:'
            f' {unmatched_init!r}.'
        )

    if clone_all:
      vectorized_model = nnx.clone(model_to_vectorize)
    else:
      vectorized_filters = tuple(k for k, v in v_axes.items() if v.ndim)
      if vectorized_filters:
        graph_def, state_to_clone, state_to_merge = nnx.split(
            model_to_vectorize, vectorized_filters, ...
        )
        state_to_clone = nnx.clone(state_to_clone)
        vectorized_model = nnx.merge(graph_def, state_to_clone, state_to_merge)
      else:
        vectorized_model = model_to_vectorize
    module_utils.vectorize_module(
        vectorized_model,
        vectorization_specs,
        validate_filter_matches=validate_filter_matches,
    )
    vectorized = VectorizedModel(vectorized_model, mesh=model_to_vectorize.mesh)
    object.__setattr__(vectorized, '_vector_axes', tuple(v_axes.items()))
    object.__setattr__(vectorized, '_method_vec_axes', method_vec_axes)
    return vectorized

  def run_vectorized(
      self,
      fn,
      axes_to_vectorize,
      *args,
      custom_spmd_axis_names: None | str | tuple[str, ...] = None,
      custom_axis_names: None | str | tuple[str, ...] = None,
  ):
    """Runs a `fn(model, *args)` vectorized over `axes_to_vectorize`."""
    custom_names = (
        custom_spmd_axis_names is not None or custom_axis_names is not None
    )
    vectorized_fn = module_utils.vectorize_module_fn(
        fn,
        self.vector_axes,
        axes_to_vectorize,
        custom_spmd_axis_names,
        custom_axis_names,
        None if custom_names else self.vectorized_model.mesh,
    )
    return vectorized_fn(self.vectorized_model, *args)

  @property
  def vector_axes(self) -> dict[nnx.filterlib.Filter, cx.Coordinate]:
    """Dictionary mapping state filters to their vectorization coordinates."""
    axes = dict(self._vector_axes)
    axes[...] = axes.get(..., cx.Scalar())
    return axes

  def to_vectorized(
      self,
      vectorization_specs: dict[nnx.filterlib.Filter, cx.Coordinate],
      *,
      clone_all: bool = False,
      validate_filter_matches: bool = False,
      assimilate_vec_axes: cx.Coordinate | None = None,
      advance_vec_axes: cx.Coordinate | None = None,
      observe_vec_axes: ObserveVecAxes | None = None,
      init_randomness_vec_axes: InitRandomnessVecAxes | None = None,
      dynamic_inputs_vec_axes: cx.Coordinate | None = None,
      diagnostics_vec_axes: cx.Coordinate | None = None,
  ) -> VectorizedModel:
    """Returns a vectorized model with additional vectorization specs."""
    return VectorizedModel.from_model_with_vectorization(
        self,
        vectorization_specs,
        clone_all=clone_all,
        validate_filter_matches=validate_filter_matches,
        assimilate_vec_axes=assimilate_vec_axes,
        advance_vec_axes=advance_vec_axes,
        observe_vec_axes=observe_vec_axes,
        init_randomness_vec_axes=init_randomness_vec_axes,
        dynamic_inputs_vec_axes=dynamic_inputs_vec_axes,
        diagnostics_vec_axes=diagnostics_vec_axes,
    )

  def vector_axis_for(
      self, state_filter: nnx.filterlib.Filter
  ) -> cx.Coordinate:
    """Returns the coordinate along which the state in `state_filter` varies.

    For a model vectorized with `to_vectorized({typing.Prognostic: batch})`,
    `vector_axis_for(typing.Prognostic)` returns `batch`, which is the axis to
    pass to `run_vectorized` to map a function over the prognostic state.

    Args:
      state_filter: Filter selecting the model state, e.g. `typing.Prognostic`.

    Returns:
      The vectorization coordinate of the vectorized filter that `state_filter`
      is a subset of, or that of `...` if it is a subset of none of them.

    Raises:
      ValueError: If `state_filter` is a subset of several vectorized filters.
    """
    candidates = []
    for k, v in self.vector_axes.items():
      if k == ...:
        continue
      if module_utils.is_filter_subset(state_filter, k):
        candidates.append(v)
      elif not module_utils.is_filter_subset(state_filter, nnx.Not(k)):
        raise ValueError(
            f'Filter {state_filter} partially overlaps vectorized filter {k!r}'
            f' in {self.vector_axes=}; pass the corresponding `*_vec_axes`'
            ' override explicitly.'
        )
    if not candidates and ... in self.vector_axes:
      # Handle remainder vectorization separately since ... matches all filters.
      candidates.append(self.vector_axes[...])
    if len(candidates) != 1:
      raise ValueError(
          f'cannot identify vectorization for {state_filter} from'
          f' {self.vector_axes=}'
      )
    return candidates[0]

  def _resolve_method_coord(
      self,
      override: cx.Coordinate | None,
      default_filter: nnx.filterlib.Filter,
      *,
      require_all_state_axes: bool = False,
      override_name: str = '',
  ) -> cx.Coordinate:
    if override is not None:
      return override
    v_axis = self.vector_axis_for(default_filter)
    if require_all_state_axes:
      all_axes = _all_coord_axes(self.vector_axes)
      extra = all_axes - set(v_axis.axes)
      if extra:
        raise ValueError(
            f'Model has vectorized state axes {extra!r} not covered by '
            f'{default_filter!r} ({v_axis!r}); pass `{override_name}` '
            'explicitly to `to_vectorized(...)`.'
        )
    return v_axis

  def assimilate(self, inputs: typing.Observation) -> None:
    """Assimilates observations into the model state."""

    def run_assimilate(model, inputs):
      return model.assimilate(inputs)

    v_axis = self._resolve_method_coord(
        self._method_vec_axes.assimilate, typing.Prognostic
    )
    _validate_arg_vector_axes(
        inputs, v_axis, self.vector_axes, context='assimilate inputs'
    )
    self.run_vectorized(run_assimilate, v_axis, inputs)

  def advance(self) -> None:
    """Advances the model state by one timestep."""

    def run_advance(model):
      return model.advance()

    v_axis = self._resolve_method_coord(
        self._method_vec_axes.advance,
        typing.Prognostic,
        require_all_state_axes=True,
        override_name='advance_vec_axes',
    )
    self.run_vectorized(run_advance, v_axis)

  def observe(self, queries: typing.Queries) -> typing.Observation:
    """Computes observations specified in `queries` from the model state."""

    def run_observe(model, q):
      return model.observe(q)

    if self._method_vec_axes.observe is not None:
      return _observe_with_axis_map(
          self, queries, dict(self._method_vec_axes.observe)
      )
    v_axis = self._resolve_method_coord(
        None,
        typing.Prognostic,
        require_all_state_axes=True,
        override_name='observe_vec_axes',
    )
    _validate_arg_vector_axes(
        queries, v_axis, self.vector_axes, context='queries'
    )
    return self.run_vectorized(run_observe, v_axis, queries)

  @property
  def timestep(self):
    """Returns the timestep of the model."""
    return self.vectorized_model.timestep

  @property
  def simulation_state(self) -> typing.SimulationState:
    """Returns the simulation state of the model."""
    return self.vectorized_model.simulation_state

  def set_simulation_state(self, state: typing.SimulationState) -> None:
    """Sets the simulation state of the model."""
    # This method supports auto-vectorization, so no mapping is necessary.
    # Alternatively, we could inspect `state`` and vmap set_simulation_state.
    self.vectorized_model.set_simulation_state(state)

  def update_dynamic_inputs(
      self,
      dynamic_inputs: dict[str, dict[str, cx.Field]],
  ) -> None:
    """Calls update_dynamic_inputs on all DynamicInputModule submodules."""

    def update_dynamic(model, inputs):
      model.update_dynamic_inputs(inputs)

    v_axis = self._resolve_method_coord(
        self._method_vec_axes.dynamic_inputs, typing.DynamicInput
    )
    _validate_arg_vector_axes(
        dynamic_inputs, v_axis, self.vector_axes, context='dynamic_inputs'
    )
    self.run_vectorized(update_dynamic, v_axis, dynamic_inputs)

  @module_utils.ensure_unchanged_state_structure
  def initialize_random_processes(self, rng: cx.Field) -> None:
    """Generates new unconditional samples for all random process submodules."""
    if self._method_vec_axes.init_randomness is not None:
      _initialize_random_processes_by_spec(
          self.vectorized_model,
          self.vector_axes,
          dict(self._method_vec_axes.init_randomness),
          rng,
      )
      return

    def init_rng(model, inputs):
      model.initialize_random_processes(inputs)

    v_axis = self.vector_axis_for(typing.Randomness)
    self.run_vectorized(init_rng, v_axis, rng)

  @module_utils.ensure_unchanged_state_structure
  def reset_diagnostic_state(self):
    """Resets diagnostic state of the model."""

    def run_reset_diagnostic(model):
      model.reset_diagnostic_state()

    v_axis = self._resolve_method_coord(
        self._method_vec_axes.diagnostics, typing.Diagnostic
    )
    self.run_vectorized(run_reset_diagnostic, v_axis)

  def diagnostic_values(self) -> typing.Pytree:
    """Returns diagnostic values of the model."""

    def run_get_diagnostic_values(model):
      return model.diagnostic_values()

    v_axis = self._resolve_method_coord(
        self._method_vec_axes.diagnostics, typing.Diagnostic
    )
    return self.run_vectorized(run_get_diagnostic_values, v_axis)

  @property
  def dynamic_inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns the required dynamic inputs for the given query."""
    # TODO(dkochkov): Consider returning vectorized specs.
    return self.vectorized_model.dynamic_inputs_spec

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns the required inputs for the given query."""
    # TODO(dkochkov): Consider returning vectorized specs.
    return self.vectorized_model.inputs_spec


def _checked_jit(func=None, *, static_argnums=(), static_argnames=()):
  """Wrapper around jax.jit that adds checks for ShapeDtypeStruct errors."""

  def _find_sds_paths(tree, prefix=''):
    paths = []
    try:
      leaves = jax.tree_util.tree_leaves_with_path(tree)
    except Exception:  # pylint: disable=broad-except
      leaves = []  # tree_leaves_with_path can fail on weird inputs.
    for path, leaf in leaves:
      if isinstance(leaf, jax.ShapeDtypeStruct):
        paths.append(f'{prefix}{jax.tree_util.keystr(path)}')
    return paths

  def decorator(fn):
    jitted_fn = jax.jit(
        fn, static_argnums=static_argnums, static_argnames=static_argnames
    )

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
      try:
        return jitted_fn(*args, **kwargs)
      except TypeError as e:
        if 'ShapeDtypeStruct' in str(e) or 'abstract value' in str(e):
          sds_paths = []
          sds_paths.extend(_find_sds_paths(args, prefix='args'))
          sds_paths.extend(_find_sds_paths(kwargs, prefix='kwargs'))
          try:
            result = fn(*args, **kwargs)
            sds_paths.extend(_find_sds_paths(result, prefix='outputs'))
          except Exception as e_unjitted:  # pylint: disable=broad-except
            sds_paths.append(
                f'Call to unjitted function failed with: {e_unjitted}'
            )

          error_message = (
              f"JAX raised TypeError: '{e}'. This often indicates "
              'uninitialized state (e.g., missing `rng` in assimilate, '
              'or incomplete `simulation_state` in advance/observe).'
          )
          if sds_paths:
            error_message += (
                '\nFurther inspection found ShapeDtypeStruct in:\n  '
                + '\n  '.join(sds_paths)
            )
          raise TypeError(error_message) from e
        raise

    return wrapper

  if func is not None:
    return decorator(func)
  return decorator


# TODO(dkochkov): Consider renaming InferenceModel to ForecastSystem.
@dataclasses.dataclass(frozen=True)
class InferenceModel:
  """Inference wrapper for Model that uses fixed parameters."""

  model_graph_def: nnx.GraphDef
  model_state: typing.Pytree  # this is model parameters which is a pytree;
  dummy_simulation_state: typing.Pytree
  fiddle_config: fdl.Config
  _config_metadata: _OpaqueConfigMetadata | None = dataclasses.field(
      default=None, repr=False, compare=False, kw_only=True
  )

  def __post_init__(self):
    if (
        self._config_metadata is None
        or self._config_metadata.value is not self.fiddle_config
    ):
      object.__setattr__(
          self,
          '_config_metadata',
          _OpaqueConfigMetadata(self.fiddle_config),
      )

  def _dummy_model(self) -> Model:
    return nnx.merge(
        self.model_graph_def,
        self.model_state,
        self.dummy_simulation_state,
        copy=True,
    )

  @functools.cached_property
  def timestep(self) -> typing.Timestep:
    """Time interval of a single `self.advance` step."""
    return self._dummy_model().timestep

  def _prepare_model(
      self,
      simulation_state: typing.SimulationState | None = None,
      dynamic_inputs: dict[str, dict[str, cx.Field]] | None = None,
      rng: cx.Field | None = None,
  ):
    """Initializes a temporary model with given simulation parameters."""
    model = self._dummy_model()
    # TODO(dkochkov): Consider delegating coupling init to Coupler classes.
    coupling_state = nnx.state(model, typing.Coupling)
    zeros_coupling_state = jax.tree.map(jnp.zeros_like, coupling_state)
    nnx.update(model, zeros_coupling_state)
    if dynamic_inputs is not None:
      model.update_dynamic_inputs(dynamic_inputs)
    if simulation_state is not None:
      model.set_simulation_state(simulation_state)
    else:
      model.reset_diagnostic_state()
    if rng is not None:
      model.initialize_random_processes(rng)
    return model

  @_checked_jit
  def assimilate(
      self,
      inputs: dict[str, dict[str, cx.Field]],
      dynamic_inputs: typing.Pytree | None = None,
      rng: cx.Field | typing.PRNGKeyArray | None = None,
      previous_estimate: typing.SimulationState | None = None,
  ) -> typing.SimulationState:
    """Returns simulation state after assimilating inputs."""
    if isinstance(rng, typing.PRNGKeyArray):
      rng = cx.field(rng, cx.Scalar())
    model = self._prepare_model(previous_estimate, dynamic_inputs, rng)
    model.assimilate(inputs)
    sim_state = model.simulation_state
    return sim_state

  @_checked_jit
  def advance(
      self,
      simulation_state: typing.SimulationState,
      dynamic_inputs: typing.Pytree | None = None,
  ) -> typing.SimulationState:
    """Returns simulation state after advancing by one timestep."""
    model = self._prepare_model(simulation_state, dynamic_inputs)
    model.advance()
    return model.simulation_state

  @_checked_jit
  def observe(
      self,
      simulation_state: typing.SimulationState,
      queries: typing.Queries,
      dynamic_inputs: typing.Pytree | None = None,
  ) -> dict[str, dict[str, cx.Field]]:
    """Returns model observations given the simulation state and queries."""
    model = self._prepare_model(simulation_state, dynamic_inputs)
    observation = model.observe(queries)
    data_specs.validate_observation(queries, observation)
    return observation

  @classmethod
  def from_model_api(
      cls, model: Model, fiddle_config: fdl.Config[Model] | None = None
  ) -> InferenceModel:
    """Constructs InferenceModel from Model instance."""
    if fiddle_config is not None:
      fiddle_config = parallelism.update_mesh_properties(
          fiddle_config, mesh=None
      )
    if model.fiddle_config is not None and fiddle_config is not None:
      if model.fiddle_config != fiddle_config:
        raise ValueError(
            'Both model or fiddle_config are provided and are different.'
        )
    if fiddle_config is None:
      fiddle_config = model.fiddle_config
    graph_def, model_sim_state, model_state = nnx.split(
        model, typing.SimulationVariable, ...
    )
    dummy_model_sim_state = pytree_utils.shape_structure(model_sim_state)
    return cls(graph_def, model_state, dummy_model_sim_state, fiddle_config)  # pyrefly: ignore[bad-argument-type]

  @functools.cached_property
  def dynamic_inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns the required dynamic inputs for the given query."""
    return self._dummy_model().dynamic_inputs_spec

  @functools.cached_property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns the required inputs for the given query."""
    return self._dummy_model().inputs_spec


class _OpaqueConfigMetadata:
  """Wrapper that makes any object safely usable as JAX pytree aux_data.

  JAX requires that pytree metadata (aux_data) fields support equality
  checks and hashing. Some objects (e.g., Fiddle configs containing NumPy
  arrays) fail these checks natively, and formatting large Fiddle DAGs via
  `str()` on every JIT dispatch can take seconds. This wrapper precomputes a
  SHA-256 digest once at construction so equality and hashing are O(1).
  """

  def __init__(self, value: Any):
    self.value = value
    payload = f'{type(value).__module__}.{type(value).__qualname__}:{value}'
    self._digest = hashlib.sha256(payload.encode('utf-8')).digest()

  def __eq__(self, other: object) -> bool:
    return (
        isinstance(other, _OpaqueConfigMetadata)
        and self._digest == other._digest
    )

  def __hash__(self) -> int:
    return hash(self._digest)


def _inference_model_flatten(model: InferenceModel):
  """Flattens InferenceModel."""
  children = (model.model_state,)
  dummy_sim_state_leaves, dummy_sim_state_treedef = jax.tree.flatten(
      model.dummy_simulation_state
  )
  aux_data = (
      model.model_graph_def,
      dummy_sim_state_leaves,
      dummy_sim_state_treedef,
      model._config_metadata,  # pylint: disable=protected-access
  )
  return children, aux_data


def _inference_model_unflatten(
    aux_data: tuple[Any, ...], children: tuple[Any, ...]
) -> InferenceModel:
  """Unflattens InferenceModel."""
  (
      model_graph_def,
      dummy_sim_state_leaves,
      dummy_sim_state_treedef,
      opaque_fiddle_config,
  ) = aux_data
  dummy_simulation_state = jax.tree.unflatten(
      dummy_sim_state_treedef, dummy_sim_state_leaves
  )
  (model_state,) = children
  return InferenceModel(
      model_graph_def=model_graph_def,
      model_state=model_state,
      dummy_simulation_state=dummy_simulation_state,
      fiddle_config=opaque_fiddle_config.value,
      _config_metadata=opaque_fiddle_config,
  )


jax.tree_util.register_pytree_node(
    InferenceModel,
    _inference_model_flatten,
    _inference_model_unflatten,
)


def _unroll_for_queries(
    model: InferenceModel,
    initial_state: typing.SimulationState,
    queries: tuple[typing.Queries, ...],
    timedelta: tuple[np.timedelta64, ...],
    final_leadtime: np.timedelta64,
    process_observations_fn: Callable[[typing.Observation], Any] = lambda x: x,
    dynamic_inputs: typing.Pytree | None = None,
    prepend_init: bool = False,
    trim_last: bool = False,
) -> tuple[typing.SimulationState, typing.Pytree]:
  """Unrolls a forecast for given queries supporting nested scans.

  This is a helper function that implements the core nested scan logic.

  Assumptions about `queries` and `timedelta`:
    - `queries`: Must be a tuple of queries, one per nesting level.
    - `timedelta`: Must be a tuple of timedeltas, one per nesting level,
      ordered from finest to coarsest frequency.
    - Leaves in `queries` that are Coordinates must already have a full
      `TimeDelta` coordinate attached, defining the exact lead times at which
      they should be observed.
    - Leaves in `queries` that are Fields must either have a full `TimeDelta`
      coordinate (indicating they are time-varying queries to be scanned over)
      or NO `TimeDelta` coordinate (indicating they apply to that specific
      nesting level and should be closed over in that level' computation).
    - All time-varying leaves must share a unique final lead time.
    - Entries wrapped in `typing.Auxiliary` are passed to `observe` but are not
      included in the outputs. Entries that are closed over may be repeated at
      several nesting levels, but each key can be scanned over at only one.

  Args:
    model: The inference model to unroll.
    initial_state: The starting state for the simulation.
    queries: A tuple of queries, one per nesting level.
    timedelta: A tuple of timedeltas, one per nesting level.
    final_leadtime: The shared final lead time for all queries.
    process_observations_fn: A function to post-process raw observations.
    dynamic_inputs: Optional time-varying inputs for the model.
    prepend_init: If True, includes observations at t=0 in the output.
    trim_last: If True, excludes the last observation from the output.

  Returns:
    A tuple containing:
      - final_state: The state of the simulation after the last step.
      - trajectory: A pytree of collected observations.
  """
  dt = model.timestep
  if dt != timedelta[0]:
    timedelta = (dt,) + timedelta  # pyrefly: ignore[bad-assignment]
    queries = ({},) + queries

  if np.any(np.diff(timedelta) <= np.timedelta64(0, 's')):
    raise ValueError(
        'Timedeltas must be strictly increasing (finest to coarsest).'
    )
  coord_or_field = lambda x: cx.is_field(x) or cx.is_coord(x)  # tree helper.
  timedelta_coords = [  # coordinates for each nesting level.
      coordinates.TimeDelta((1 + np.arange(final_leadtime // td)) * td)
      for td in timedelta
  ]
  # we use nestable timedelta_coords to generate nested scan output spec.
  # This means prepending one if missing or replacing if existing contains t=0.

  def _out_spec(x, td):
    coord = x.coordinate if cx.is_field(x) else x
    if 'timedelta' not in coord.dims:
      coord = cx.coords.compose(td, coord)
    else:
      # this covers the case of scannable queries, which may contain t=0, which
      # is treated separately to ensure compatibility with nested scans.
      orig_td = cx.coords.extract(coord, coordinates.TimeDelta)
      coord = cx.coords.replace_axes(coord, orig_td, td)
    return coord

  outputs_spec = {}  # contains flat coordinates spec for the final outputs.
  # pylint: disable=cell-var-from-loop
  for q, td in zip(queries, timedelta_coords, strict=True):
    # Keeps dataset keys without outputs, matching observations of `observe`.
    outputs = data_specs.filter_queries_spec(q, lambda p: p.is_output)
    spec = jax.tree.map(
        lambda x: _out_spec(x, td), outputs, is_leaf=coord_or_field
    )
    outputs_spec = pytree_utils.merge_nested_dicts(outputs_spec, spec)

  all_steps = scan_utils.scan_steps_from_timedeltas(
      timedelta, final_leadtime, ref_t0=np.timedelta64(0, 's')
  )

  # Timedeltas in queries have been saved in outputs_spec. We can trim them away
  # from coordinates to make them directly compatible with the `observe` call.
  def _remove_td(x):
    if cx.is_field(x):
      return x
    if 'timedelta' in x.dims:
      orig_td = cx.coords.extract(x, coordinates.TimeDelta)
      return cx.coords.replace_axes(x, orig_td, cx.Scalar())
    return x

  queries = tuple(
      jax.tree.map(_remove_td, q, is_leaf=coord_or_field) for q in queries
  )
  # pylint: enable=cell-var-from-loop

  def is_scannable_field(x):
    x, _ = typing.unwrap_auxiliary(x)
    return cx.is_field(x) and 'timedelta' in x.dims

  is_close_over_query = lambda x: not is_scannable_field(x)
  scannable_field_queries_specs = tuple(
      pytree_utils.filter_nested_dict(is_scannable_field, q) for q in queries
  )
  queries_to_close_over = tuple(
      pytree_utils.filter_nested_dict(is_close_over_query, q) for q in queries
  )
  # To nest data for scans we combine scannable fields of all levels and nest
  # them according to the full scan structure. Hence each key can be scanned
  # over at only one nesting level.
  scannable_queries = functools.reduce(
      pytree_utils.merge_nested_dicts, scannable_field_queries_specs, {}
  )
  if prepend_init:  # remove t=0 from scannable queries for nested scan compat.
    scannable_queries = jax.tree.map(
        lambda x: x.isel(timedelta=slice(1, None)),
        scannable_queries,
        is_leaf=cx.is_field,
    )
  fields_in_queries_to_scan_over = scan_utils.nest_data_for_scans(
      scannable_queries,
      scan_steps=all_steps,
      scan_specs=scannable_field_queries_specs,
  )

  # Build and run the nested scan function.
  def build_scan_fn(nest_level: int):
    if nest_level == -1:  # Base case body_fn simply calls advance.

      def _innermost(state, scannable_inputs):
        del scannable_inputs  # unused.
        next_state = model.advance(state, dynamic_inputs)
        return next_state, {}  # no nested sub-timestep observations.

      return _innermost

    length = all_steps[nest_level]
    static_q = queries_to_close_over[nest_level]
    inner_fn = build_scan_fn(nest_level - 1)

    def _with_obs(state, fields_in_q_to_scan):
      # fields_in_q_to_scan is a tuple of pytrees. At the current nest_level,
      # the leaves have a leading dimension of length `length`.
      scanned_q = fields_in_q_to_scan[-1]
      inner_fields_in_q_to_scan = fields_in_q_to_scan[:-1]
      next_state, inner_obs = inner_fn(state, inner_fields_in_q_to_scan)
      in_queries = pytree_utils.merge_nested_dicts(static_q, scanned_q)
      raw_obs = model.observe(next_state, in_queries, dynamic_inputs)
      obs = process_observations_fn(raw_obs)
      merged_obs = pytree_utils.merge_nested_dicts(inner_obs, obs)
      return next_state, merged_obs

    def _scan_level(state, fields_in_q_to_scan):
      return jax.lax.scan(
          _with_obs, state, fields_in_q_to_scan[: nest_level + 1], length=length
      )

    return _scan_level

  scan_fn = build_scan_fn(len(all_steps) - 1)
  final, observations = scan_fn(initial_state, fields_in_queries_to_scan_over)
  unroll = scan_utils.ravel_data_from_nested_scans(observations, outputs_spec)

  if prepend_init:  # prepends t0 observations to raveled result.
    dt0 = np.array([np.timedelta64(0, 's')])
    sel_t0 = lambda x: x.isel(timedelta=0) if 'timedelta' in x.dims else x
    # Levels are observed separately rather than as one merged query, so that
    # closed over entries, e.g. supporting fields, may repeat across levels.
    t0_obs = {}
    for q in queries:
      if not q:
        continue
      t0_query = jax.tree.map(sel_t0, q, is_leaf=coord_or_field)
      t0_raw_obs = model.observe(initial_state, t0_query, dynamic_inputs)
      t0_obs = pytree_utils.merge_nested_dicts(
          t0_obs, process_observations_fn(t0_raw_obs)
      )
    # expand leading dimension. Coordax auto-adds unlabeled dimension.
    t0_obs_expanded = jax.tree.map(lambda x: x[None, ...], t0_obs)
    concat_array_fn = lambda x, y: jnp.concatenate([x, y], axis=0)
    concat_trees_fn = lambda tx, ty: jax.tree.map(concat_array_fn, tx, ty)
    combined = jax.tree.map(
        cx.cpmap(concat_trees_fn),
        t0_obs_expanded,
        cx.untag(unroll, 'timedelta'),
        is_leaf=cx.is_field,
    )

    def _tag_td(f: cx.Field, coord: cx.Coordinate) -> cx.Field:
      orig_td = cx.coords.extract(coord, coordinates.TimeDelta)
      new_td = coordinates.TimeDelta(np.concatenate([dt0, orig_td.deltas]))
      return f.tag(new_td)

    unroll = jax.tree.map(_tag_td, combined, outputs_spec, is_leaf=cx.is_field)

  if trim_last:
    unroll = jax.tree.map(
        lambda x: x.isel(timedelta=slice(None, -1)), unroll, is_leaf=cx.is_field
    )

  return final, unroll


@_checked_jit(
    static_argnames=[
        'timedelta',
        'steps',
        'process_observations_fn',
        'prepend_init',
        'trim_last',
    ],
)
def unroll_from_advance(
    model: InferenceModel,
    initial_state: typing.SimulationState,
    queries: tuple[typing.Queries, ...] | typing.Queries,
    timedelta: tuple[np.timedelta64, ...] | np.timedelta64,
    steps: int,
    *,
    process_observations_fn: Callable[[typing.Observation], Any] = lambda x: x,
    dynamic_inputs: typing.Pytree | None = None,
    prepend_init: bool = False,
    trim_last: bool = False,
) -> tuple[typing.SimulationState, typing.Pytree]:
  """Unrolls a forecast using functional advance and observe calls.

  This function performs a simulation rollout by repeatedly calling `advance`
  on the `model` and collecting observations at specified intervals
  defined by `timedelta` and `query`. It supports nested scan loops for
  collecting observations at different frequencies. When multiple timedeltas are
  requested, they must be ordered from finest to coarsest frequency and must be
  congruent.

  Args:
    model: The inference model to unroll.
    initial_state: The starting state for the simulation.
    queries: Single or nested queries specifying what to observe at each level
      of nesting. If a tuple, it must have the same length as `timedelta`.
      Entries wrapped in `typing.Auxiliary` are used but not returned.
    timedelta: A single timedelta or a tuple of timedeltas specifying the
      observation frequency. If a tuple, it must be ordered from finest to
      coarsest frequency. Timedeltas must be congruent.
    steps: The number of steps to take at the outermost timedelta level.
    process_observations_fn: A function to post-process raw observations.
    dynamic_inputs: Optional time-varying inputs for the model.
    prepend_init: If True, includes observations at t=0 in the output.
    trim_last: If True, excludes the last observation from the output.

  Returns:
    A tuple containing:
      - final_state: The state of the simulation at final lead time.
      - unroll: A trajectory of observations matching the requested queries and
        timedeltas.
  """
  if isinstance(timedelta, tuple) and isinstance(queries, tuple):
    timedeltas = timedelta
    nested_queries = queries
  elif not isinstance(timedelta, tuple) and not isinstance(queries, tuple):
    timedeltas = (timedelta,)
    nested_queries = (queries,)
  else:
    raise ValueError(
        'timedelta and query must be both tuples or both not tuples'
    )

  final_timedelta = timedeltas[-1] * steps
  return _unroll_for_queries(
      model,
      initial_state,
      nested_queries,
      timedeltas,
      final_timedelta,
      process_observations_fn,
      dynamic_inputs,
      prepend_init,
      trim_last,
  )


@_checked_jit(
    static_argnames=[
        'timedelta',
        'steps',
        'process_observations_fn',
        'prepend_init',
        'trim_last',
    ],
)
def unroll_observations(
    model: InferenceModel,
    initial_state: typing.SimulationState,
    queries: tuple[typing.Queries, ...] | typing.Queries,
    timedelta: tuple[np.timedelta64, ...] | np.timedelta64,
    steps: int,
    *,
    process_observations_fn: Callable[[typing.Observation], Any] = lambda x: x,
    dynamic_inputs: typing.Pytree | None = None,
    prepend_init: bool = False,
    trim_last: bool = False,
) -> typing.Pytree:
  """Unrolls a forecast and returns only the observation trajectory.

  Equivalent to `unroll_from_advance(...)[1]`, but drops `final_state` inside
  the JIT boundary so JAX/XLA dead-code elimination can prune diagnostics and
  other state not required for `queries`.

  Args:
    model: The inference model to unroll.
    initial_state: The starting state for the simulation.
    queries: Single or nested queries specifying what to observe at each level
      of nesting. If a tuple, it must have the same length as `timedelta`.
      Entries wrapped in `typing.Auxiliary` are used but not returned.
    timedelta: A single timedelta or a tuple of timedeltas specifying the
      observation frequency. If a tuple, it must be ordered from finest to
      coarsest frequency. Timedeltas must be congruent.
    steps: The number of steps to take at the outermost timedelta level.
    process_observations_fn: A function to post-process raw observations.
    dynamic_inputs: Optional time-varying inputs for the model.
    prepend_init: If True, includes observations at t=0 in the output.
    trim_last: If True, excludes the last observation from the output.

  Returns:
    A trajectory of observations matching the requested queries and timedeltas.
  """
  _, unroll = unroll_from_advance(
      model=model,
      initial_state=initial_state,
      queries=queries,
      timedelta=timedelta,
      steps=steps,
      process_observations_fn=process_observations_fn,
      dynamic_inputs=dynamic_inputs,
      prepend_init=prepend_init,
      trim_last=trim_last,
  )
  return unroll


@_checked_jit(
    static_argnames=[
        'timedelta',
        'steps',
        'process_observations_fn',
        'prepend_init',
        'trim_last',
    ],
)
def forecast_steps(
    model: InferenceModel,
    inputs: dict[str, dict[str, cx.Field]],
    queries: typing.Queries | tuple[typing.Queries, ...],
    timedelta: np.timedelta64 | tuple[np.timedelta64, ...],
    steps: int,
    *,
    dynamic_inputs: typing.Pytree | None = None,
    rng: cx.Field | typing.PRNGKeyArray | None = None,
    prepend_init: bool = False,
    trim_last: bool = False,
    process_observations_fn: Callable[[typing.Observation], Any] = lambda x: x,
) -> tuple[typing.SimulationState, typing.Pytree]:
  """Runs a forecast from inputs for a specified number of steps.

  This function first assimilates the provided `inputs` to create an initial
  simulation state, and then calls `unroll_from_advance` to perform the rollout.

  Args:
    model: The inference model to unroll.
    inputs: Input fields used for assimilation.
    queries: Single or nested queries specifying what to observe at each level
      of nesting. If a tuple, it must have the same length as `timedelta`.
      Entries wrapped in `typing.Auxiliary` are used but not returned.
    timedelta: A single timedelta or a tuple of timedeltas specifying the
      observation frequency. If a tuple, it must be ordered from finest to
      coarsest frequency. Timedeltas must be congruent.
    steps: The number of steps at the outermost level.
    dynamic_inputs: Optional time-varying inputs for the model.
    rng: Optional random number generator state.
    prepend_init: If True, includes observations at t=0 in the output.
    trim_last: If True, excludes the last observation from the output.
    process_observations_fn: A function to post-process raw observations.

  Returns:
    A tuple containing:
      - final_state: The state of the simulation at final lead time.
      - unroll: A trajectory of observations matching the requested queries and
        timedeltas.
  """
  if rng is not None and not isinstance(rng, cx.Field):
    rng = cx.field(rng, cx.Scalar())
  initial_state = model.assimilate(inputs, dynamic_inputs, rng)
  return unroll_from_advance(
      model=model,
      initial_state=initial_state,
      queries=queries,
      timedelta=timedelta,
      steps=steps,
      process_observations_fn=process_observations_fn,
      dynamic_inputs=dynamic_inputs,
      prepend_init=prepend_init,
      trim_last=trim_last,
  )


@_checked_jit(
    static_argnames=[
        'timedelta',
        'steps',
        'process_observations_fn',
        'prepend_init',
        'trim_last',
    ],
)
def forecast_observations(
    model: InferenceModel,
    inputs: dict[str, dict[str, cx.Field]],
    queries: typing.Queries | tuple[typing.Queries, ...],
    timedelta: np.timedelta64 | tuple[np.timedelta64, ...],
    steps: int,
    *,
    dynamic_inputs: typing.Pytree | None = None,
    rng: cx.Field | typing.PRNGKeyArray | None = None,
    prepend_init: bool = False,
    trim_last: bool = False,
    process_observations_fn: Callable[[typing.Observation], Any] = lambda x: x,
) -> typing.Pytree:
  """Runs a forecast from inputs and returns only the observation trajectory.

  Equivalent to `forecast_steps(...)[1]`, but drops `final_state` inside the
  JIT boundary so JAX/XLA dead-code elimination can prune diagnostics and other
  state not required for `queries`.

  Args:
    model: The inference model to unroll.
    inputs: Input fields used for assimilation.
    queries: Single or nested queries specifying what to observe at each level
      of nesting. If a tuple, it must have the same length as `timedelta`.
      Entries wrapped in `typing.Auxiliary` are used but not returned.
    timedelta: A single timedelta or a tuple of timedeltas specifying the
      observation frequency. If a tuple, it must be ordered from finest to
      coarsest frequency. Timedeltas must be congruent.
    steps: The number of steps at the outermost level.
    dynamic_inputs: Optional time-varying inputs for the model.
    rng: Optional random number generator state.
    prepend_init: If True, includes observations at t=0 in the output.
    trim_last: If True, excludes the last observation from the output.
    process_observations_fn: A function to post-process raw observations.

  Returns:
    A trajectory of observations matching the requested queries and timedeltas.
  """
  _, unroll = forecast_steps(
      model=model,
      inputs=inputs,
      queries=queries,
      timedelta=timedelta,
      steps=steps,
      dynamic_inputs=dynamic_inputs,
      rng=rng,
      prepend_init=prepend_init,
      trim_last=trim_last,
      process_observations_fn=process_observations_fn,
  )
  return unroll


def unroll_for_template(
    model: InferenceModel,
    initial_state: typing.SimulationState,
    template: typing.Queries,
    dynamic_inputs: typing.Pytree | None = None,
    process_observations_fn: Callable[[typing.Observation], Any] = lambda x: x,
) -> tuple[typing.SimulationState, typing.Pytree]:
  """Unrolls a forecast based on a template specifying desired outputs.

  This function infers the required observation frequencies and queries from the
  `template` argument. Template is specified as a nested dictionary of
  Fields or Coordinates. Coordinate leaves must have Timedelta axes with
  congruent timedeltas and share a unique final lead time. Field leaves are
  used to specify field in queries components and are also expected to have a
  TimeDelta axis. Leaves wrapped in `typing.Auxiliary` are used for observation
  but are not included in the outputs.

  Args:
    model: The inference model to unroll.
    initial_state: The starting state for the simulation.
    template: A nested dictionary of Fields or Coordinates that defines the
      desired output structure and time coordinates. Coordinate leaves indicate
      the queried fields and Field leaves specify dynamic queries data.
    dynamic_inputs: Optional time-varying inputs for the model.
    process_observations_fn: A function to post-process raw observations.

  Returns:
    A tuple containing:
      - final_state: The state of the simulation at final lead time.
      - unroll: A trajectory of observations matching the template structure.
  """
  dt = model.timestep
  is_query_leaf = lambda x: (
      cx.is_field(x) or cx.is_coord(x) or isinstance(x, typing.Auxiliary)
  )

  def to_coord(x):
    x, _ = typing.unwrap_auxiliary(x)
    return x.coordinate if cx.is_field(x) else x

  combined_coords = jax.tree.map(to_coord, template, is_leaf=is_query_leaf)
  has_t0 = list({
      cx.coords.extract(c, coordinates.TimeDelta).deltas[0]
      == np.timedelta64(0, 's')
      for c in jax.tree.leaves(combined_coords, is_leaf=cx.is_coord)
  })
  if len(has_t0) != 1:
    raise ValueError(
        'Template timedeltas must all include t0 or all exclude t0.'
    )
  [prepend_init] = has_t0

  if prepend_init:
    combined_coords = jax.tree.map(
        lambda x: x.isel(timedelta=slice(1, None)),
        combined_coords,
        is_leaf=cx.is_coord,
    )
  final_leadtime = scan_utils.shared_final_leadtime(combined_coords)

  dt_and_specs = scan_utils.group_by_timedeltas(combined_coords, dt=dt)  # pyrefly: ignore[bad-argument-type]
  # Construct queries and timedeltas replacing coordinates with template values.
  timedeltas = []
  queries = []
  for td, spec in dt_and_specs:
    timedeltas.append(td)
    q = pytree_utils.replace_with_matching_or_default(
        spec, template, check_used_all_replace_keys=False
    )
    queries.append(q)

  return _unroll_for_queries(
      model=model,
      initial_state=initial_state,
      queries=tuple(queries),
      timedelta=tuple(timedeltas),
      final_leadtime=final_leadtime,
      process_observations_fn=process_observations_fn,
      dynamic_inputs=dynamic_inputs,
      prepend_init=prepend_init,
  )
