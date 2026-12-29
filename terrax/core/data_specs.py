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

"""Defines DataSpec objects that parameterize inputs/queries in experiments."""

from collections.abc import Callable, Mapping
import dataclasses
import enum
from typing import Any, Generic, TypeAlias, TypeVar

import coordax as cx
import jax
import numpy as np
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import typing


class AxisMatchRules(enum.Enum):
  """Rules for matching candidate coordinate axes to those in CoordSpec.

  Attributes:
    EXACT: candidate axis must match exactly.
    REPLACED: candidate axis must be replaced when calling `finalize_spec`.
    SUPERSET: candidate axis must be of the same type and contain all values.
    SHAPE: candidate axis must have the same shape.
    TYPE: candidate axis must be of the same type.
    ANY: no checks are performed.
  """

  EXACT = enum.auto()
  REPLACED = enum.auto()
  SUPERSET = enum.auto()
  SHAPE = enum.auto()
  TYPE = enum.auto()
  ANY = enum.auto()


@dataclasses.dataclass
class CoordSpec:
  """Specifies coordinate expectations.

  CoordSpec is used to express flexible data expectations by specifying rules
  for how to validate compatibility with a concrete coordinate on a per-axis
  basis. See examples below for common use-cases and `AxisMatchRules` for all
  available rules. By default sets `AxisMatchRules.EXACT` matching rule for all
  axes not explicitly included in `dim_match_rules`. If all `dim_match_rules`
  are set to `AxisMatchRules.EXACT`, the validation is equivalent to equality
  check with the coordinate that it wraps.

  Examples::

    dummy_delta = coordinates.TimeDelta(np.timedelta64(0, 's')[None])
    levels = coordinates.PressureLevels([100, 500])
    x = cx.LabeledAxis('x', np.linspace(0, np.pi, num=50))
    # expects exact `x`, any TimeDelta type and levels that include [100, 500].
    c_spec = CoordSpec(
        cx.compose_coordinates(dummy_delta, levels, x),
        {'timedelta': AxisMatchRules.TYPE, 'pressure': AxisMatchRules.SUPERSET},
    )
    delta_a = coordinates.TimeDelta(np.timedelta64(1, 's')[None])
    delta_b = coordinates.TimeDelta(np.arange(10) * np.timedelta64(1, 's'))
    good_levels = coordinates.PressureLevels.with_era5_levels()
    bad_levels = coordinates.PressureLevels([400, 500])  # missing 100
    xp = cx.LabeledAxis('x', np.linspace(0, np.pi, num=100))  # not == x.

    # Pass:
    c_spec.validate_compatible(cx.compose_coordinates(delta_a, good_levels, x))
    c_spec.validate_compatible(cx.compose_coordinates(delta_b, good_levels, x))

    # Raise:
    c_spec.validate_compatible(cx.compose_coordinates(delta_a, bad_levels, x))
    c_spec.validate_compatible(cx.compose_coordinates(delta_a, good_levels, xp))
    c_spec.validate_compatible(cx.compose_coordinates(good_levels, x))

  Attributes:
    coord: Coordinate that describes the supported data.
    dim_match_rules: Dictionary mapping dimension name to an axis matching rule.
      Dimensions without set values default to `AxisMatchRules.EXACT`.
    optional_dims: Dimensions of `coord` that may be absent in candidate
      coordinates. If present, they are validated using `dim_match_rules`.
  """

  coord: cx.Coordinate
  dim_match_rules: dict[str, AxisMatchRules] = dataclasses.field(
      default_factory=dict
  )
  optional_dims: tuple[str, ...] = ()

  def __post_init__(self):
    if not set(self.dim_match_rules.keys()).issubset(set(self.coord.dims)):
      raise ValueError(
          f'{self.dim_match_rules=} contains dims not present in {self.coord=}.'
      )
    self.optional_dims = tuple(self.optional_dims)
    if not set(self.optional_dims).issubset(set(self.coord.dims)):
      raise ValueError(
          f'{self.optional_dims=} contains dims not present in {self.coord=}.'
      )
    canonicalized = cx.coords.canonicalize(self.coord)
    selected_axes = [x for x in canonicalized if isinstance(x, cx.SelectedAxis)]
    for ax in selected_axes:
      if ax.dims[0] not in self.dim_match_rules:
        self.dim_match_rules[ax.dims[0]] = AxisMatchRules.REPLACED

  def drop_missing_optional_dims(
      self, dims: tuple[str | None, ...]
  ) -> 'CoordSpec':
    """Returns CoordSpec without optional dimensions that are not in `dims`."""
    to_drop = [d for d in self.optional_dims if d not in dims]
    if not to_drop:
      return self
    axes = [ax for ax in self.coord.axes if ax.dims[0] not in to_drop]
    return CoordSpec(
        coord=cx.coords.compose(*axes),
        dim_match_rules={
            k: v for k, v in self.dim_match_rules.items() if k not in to_drop
        },
        optional_dims=tuple(d for d in self.optional_dims if d not in to_drop),
    )

  def validate_compatible(self, coord: cx.Coordinate):
    """Raises an informative error if not compatible with inferred candidate."""
    spec = self.drop_missing_optional_dims(coord.dims)
    candidate = finalize_spec(spec, coord)
    if candidate.dims != spec.coord.dims:
      raise ValueError(
          f'Coordinate {spec.coord} and {candidate=} have different dimensions'
      )

    for ax, expected_ax in zip(candidate.axes, spec.coord.axes, strict=True):
      [dim] = expected_ax.dims
      if dim is None:
        raise ValueError(
            f'Expected labeled axis in {spec.coord=}, got {expected_ax}'
        )
      match_schema = spec.dim_match_rules.get(dim, AxisMatchRules.EXACT)
      if (
          match_schema == AxisMatchRules.EXACT
          or match_schema == AxisMatchRules.REPLACED
      ):
        if expected_ax != ax:
          raise ValueError(
              f'Coordinate axis {ax} for dimension {dim} does not'
              f' match expected axis {expected_ax}.'
          )
      elif match_schema == AxisMatchRules.TYPE:
        if not isinstance(ax, type(expected_ax)) or dim not in ax.dims:
          raise ValueError(
              f'Coordinate axis {ax} for dimension {dim} is not'
              ' present or not of the expected type'
              f' {expected_ax=}.'
          )
      elif match_schema == AxisMatchRules.SUPERSET:
        if not isinstance(ax, type(expected_ax)):
          raise ValueError(
              f'Coordinate axis {ax} for dimension {dim} is not'
              f' of the expected type {type(expected_ax)}.'
          )
        required_ticks = expected_ax.fields.get(dim)
        present_ticks = ax.fields.get(dim)
        if required_ticks is not None:
          if present_ticks is None or not np.all(
              np.isin(required_ticks.data, present_ticks.data)  # pyrefly: ignore[bad-argument-type, no-matching-overload]
          ):
            raise ValueError(
                f'Coordinate axis {ax} for dimension {dim} does'
                ' not contain all required ticks from'
                f' {expected_ax}.'
            )
        else:  # no ticks, fall back to checking the size.
          if ax.shape < expected_ax.shape:
            raise ValueError(
                f'Coordinate axis {ax} for dimension {dim} has'
                f' shape {ax.shape} which is smaller than the'
                f' expected shape {expected_ax.shape}.'
            )
      elif match_schema == AxisMatchRules.SHAPE:
        if ax.shape != expected_ax.shape:
          raise ValueError(
              f'Coordinate axis {ax} for dimension {dim} has shape'
              f' {ax.shape} which does not match the expected shape'
              f' {expected_ax.shape}.'
          )
      elif match_schema == AxisMatchRules.ANY:
        pass
      else:
        raise NotImplementedError(f'Unknown match schema: {match_schema}')

  @classmethod
  def with_any_timedelta(
      cls,
      coord: cx.Coordinate,
      dim_match_rules: dict[str, AxisMatchRules] | None = None,
      optional_timedelta: bool = False,
  ):
    """Constructs CoordSpec with added timedelta and type match rule.

    Args:
      coord: Coordinate to which the timedelta axis is prepended.
      dim_match_rules: Optional additional dimension match rules.
      optional_timedelta: Whether the timedelta axis may be absent.

    Returns:
      CoordSpec that accepts any TimeDelta axis.
    """
    if dim_match_rules is None:
      dim_match_rules = {}
    dummy_timedelta = coordinates.TimeDelta(np.timedelta64(0, 's')[None])
    delta_dim = dummy_timedelta.dims[0]
    if (
        delta_dim in dim_match_rules
        and dim_match_rules[delta_dim] != AxisMatchRules.TYPE
    ):
      raise ValueError(
          f'with_any_timedelta got {dim_match_rules=} that conflicts with rule '
          f'"{AxisMatchRules.TYPE}" for "{delta_dim}" dimension.'
      )
    dim_match_rules |= {delta_dim: AxisMatchRules.TYPE}
    return cls(
        coord=cx.coords.compose(dummy_timedelta, coord),
        dim_match_rules=dim_match_rules,
        optional_dims=(delta_dim,) if optional_timedelta else (),
    )

  @classmethod
  def with_given_timedelta(
      cls,
      coord: cx.Coordinate,
      timedelta: np.ndarray = np.timedelta64(0, 's')[None],
      dim_match_rules: dict[str, AxisMatchRules] | None = None,
      optional_timedelta: bool = False,
  ):
    """Constructs CoordSpec with added timedelta and superset match rule.

    Args:
      coord: Coordinate to which the timedelta axis is prepended.
      timedelta: Timedelta values that must be present in candidates.
      dim_match_rules: Optional additional dimension match rules.
      optional_timedelta: Whether the timedelta axis may be absent.

    Returns:
      CoordSpec that accepts TimeDelta axes that include `timedelta` values.
    """
    if dim_match_rules is None:
      dim_match_rules = {}
    dummy_timedelta = coordinates.TimeDelta(timedelta)
    delta_dim = dummy_timedelta.dims[0]
    if (
        delta_dim in dim_match_rules
        and dim_match_rules[delta_dim] != AxisMatchRules.SUPERSET
    ):
      raise ValueError(
          f'with_given_timedelta got {dim_match_rules=} that conflicts with'
          f' rule "{AxisMatchRules.SUPERSET}" for "{delta_dim}" dimension.'
      )
    dim_match_rules |= {delta_dim: AxisMatchRules.SUPERSET}
    return cls(
        coord=cx.coords.compose(dummy_timedelta, coord),
        dim_match_rules=dim_match_rules,
        optional_dims=(delta_dim,) if optional_timedelta else (),
    )


T = TypeVar('T')
T_co = TypeVar('T_co', covariant=True)


@dataclasses.dataclass
class OptionalSpec(Generic[T_co]):
  """Wrapper that indicates that a spec is optional.

  In inputs specs, entries wrapped in `OptionalSpec` may be absent from the data
  and are skipped in that case.

  In queries specs, `OptionalSpec` can only wrap a `FieldInQuerySpec`. Such an
  entry is taken from data if it is present and is otherwise requested from the
  model on the coordinate described by the spec, see
  `ParsedQuerySpec.resolve_optional`.
  """

  spec: T_co


@dataclasses.dataclass
class FieldInQuerySpec(Generic[T_co]):
  """Wrapper indicating that a query entry is a `cx.Field` taken from data.

  `construct_query` replaces such entries with the same-named field from the
  data. `spec` describes the coordinate of that field.
  """

  spec: T_co


def finalize_spec(
    coord_spec: CoordSpec | cx.Coordinate,
    source_coord: cx.Coordinate | None,
) -> cx.Coordinate:
  """Returns a concrete coordinate candidate for `coord_spec`.

  If `source_coord` is provided, the result is constructed by replacing axes of
  `source_coord` with axes from `coord_spec` for dimensions with `REPLACED`
  matching rule and equal shapes. In other cases a `source_coord` axis is
  retained. If axis in `coord_spec` is of type `CoordinateShard` and
  corresponding axis in `source_coord` is not, the sharding information is
  included in the output.

  If `source_coord` is `None` and coord_spec is a `CoordSpec`, returns
  `coord_spec.coord` as long as all dimensions are labeled as
  `AxisMatchRules.EXACT`, which conventionally is equivalent to using a
  `coord_spec.coord` directly. Otherwise an error is raised.

  If `coord_spec` is a `cx.Coordinate`, it is treated as `CoordSpec` with
  `AxisMatchRules.EXACT` for all dimensions.

  Dimensions in `coord_spec.optional_dims` that are absent in `source_coord`
  are dropped from the result.

  Args:
    coord_spec: A CoordSpec for which to construct a coordinate candidate.
    source_coord: A coordinate used to build a candidate coordinate from
      `coord_spec`.

  Returns:
    A concrete coordinate candidate for `coord_spec`.
  """
  if isinstance(coord_spec, cx.Coordinate):
    coord_spec = CoordSpec(coord_spec)  # default to exact match for all dims.

  if source_coord is None:
    if any(
        rule != AxisMatchRules.EXACT
        for rule in coord_spec.dim_match_rules.values()
    ):
      raise ValueError('Cannot derive coordinate without reference coord')
    return coord_spec.coord

  coord_spec = coord_spec.drop_missing_optional_dims(source_coord.dims)
  coord_in_spec = coord_spec.coord
  if coord_in_spec.dims != source_coord.dims:
    raise ValueError(
        f'CoordSpec {coord_spec} and ref coordinate {source_coord} have'
        ' different dims'
    )
  coord_axes = []
  dims_and_axes = zip(
      source_coord.dims, coord_in_spec.axes, source_coord.axes, strict=True
  )
  for dim, spec_ax, coord_ax in dims_and_axes:
    if (
        dim is not None
        and spec_ax.shape == coord_ax.shape
        and coord_spec.dim_match_rules.get(dim, AxisMatchRules.EXACT)
        == AxisMatchRules.REPLACED
    ):
      coord_axes.append(spec_ax)
    else:
      if isinstance(spec_ax, parallelism.CoordinateShard) and (
          not isinstance(coord_ax, parallelism.CoordinateShard)
      ):
        spmd_shape = spec_ax.spmd_mesh_shape
        partitions = spec_ax.dimension_partitions
        coord_axes.append(
            parallelism.CoordinateShard(coord_ax, spmd_shape, partitions)
        )
      else:
        coord_axes.append(coord_ax)
  return cx.coords.compose(*coord_axes)


# Type alias for extended Spec objects that are used as InputsSpec.
CoordLikeSpec: TypeAlias = CoordSpec | OptionalSpec[cx.Coordinate | CoordSpec]

# Query specs progress through three stages before `construct_query` fills in
# `FieldInQuerySpec` entries with actual `cx.Field` data to produce runtime
# `typing.Queries` (passed to `Model.observe`). See `parse_query_spec` for valid
# wrapper nesting (`Auxiliary` -> `OptionalSpec` -> `FieldInQuerySpec`).

# Stage 1 (general): unfinalized query spec allowing `CoordSpec` matching rules,
# `OptionalSpec`, `FieldInQuerySpec`, concrete `cx.Field`, and `cx.Coordinate`.
#
# Use case: configurations (training, eval, inference) expressing desired
# outputs and data-backed inputs; may contain `CoordSpec` to match details
# against the data.
_QuerySpecEntry: TypeAlias = (
    cx.Coordinate
    | CoordSpec
    | cx.Field
    | FieldInQuerySpec[cx.Coordinate | CoordSpec]
    | OptionalSpec[FieldInQuerySpec[cx.Coordinate | CoordSpec]]
)
QuerySpecLeaf: TypeAlias = _QuerySpecEntry | typing.Auxiliary[_QuerySpecEntry]
QueriesSpec: TypeAlias = dict[str, dict[str, QuerySpecLeaf]]

# Stage 2 (finalized): `CoordSpec` resolved to concrete `cx.Coordinate` via
# `finalize_query_spec`; `OptionalSpec` and `cx.Field` entries are preserved.
#
# Use case: intermediate representation with fully specified shapes and
# coordinates, e.g. for pre-allocating output schemas before data is loaded.
_FinalizedQuerySpecEntry: TypeAlias = (
    cx.Coordinate
    | cx.Field
    | FieldInQuerySpec[cx.Coordinate]
    | OptionalSpec[FieldInQuerySpec[cx.Coordinate]]
)
FinalizedQuerySpecLeaf: TypeAlias = (
    _FinalizedQuerySpecEntry | typing.Auxiliary[_FinalizedQuerySpecEntry]
)
FinalizedQueriesSpec: TypeAlias = dict[str, dict[str, FinalizedQuerySpecLeaf]]

# Stage 3 (concrete): every leaf backs a concrete `cx.Coordinate` (`CoordSpec`,
# `OptionalSpec`, and `cx.Field` are resolved/excluded; `FieldInQuerySpec` still
# holds a coordinate placeholder rather than loaded `cx.Field` data).
#
# Use case: planning nested-scan rollouts (`scan_utils`) and trainer query
# schedules, where every leaf needs a concrete coordinate with `TimeDelta`.
_ConcreteQuerySpecEntry: TypeAlias = (
    cx.Coordinate | FieldInQuerySpec[cx.Coordinate]
)
ConcreteQuerySpecLeaf: TypeAlias = (
    _ConcreteQuerySpecEntry | typing.Auxiliary[_ConcreteQuerySpecEntry]
)
ConcreteQueriesSpec: TypeAlias = dict[str, dict[str, ConcreteQuerySpecLeaf]]

# Read-only 1- or 2-level mapping of concrete query leaves (`{var: leaf}` or
# `{dataset: {var: leaf}}`).
#
# Use case: `scan_utils` helpers that operate uniformly on flat per-dataset and
# nested multi-dataset concrete specs.
ConcreteSpecMapping: TypeAlias = (
    Mapping[str, Mapping[str, ConcreteQuerySpecLeaf]]
    | Mapping[str, ConcreteQuerySpecLeaf]
)


@dataclasses.dataclass(frozen=True)
class ParsedQuerySpec:
  """A query spec entry split into its innermost value and its wrappers.

  Wrappers nest in a fixed order: `typing.Auxiliary` around `OptionalSpec`
  around `FieldInQuerySpec` around a coordinate or a `CoordSpec`, where
  `OptionalSpec` requires `FieldInQuerySpec`. A concrete `cx.Field` can only be
  wrapped in `typing.Auxiliary`.

  Attributes:
    value: The innermost entry: a coordinate, a `CoordSpec` or a `cx.Field`.
    auxiliary: Whether the entry is excluded from the outputs of `observe`.
    optional: Whether the data for a `FieldInQuerySpec` entry may be missing,
      see `resolve_optional`.
    from_data: Whether the entry is replaced by a `cx.Field` taken from data
      when queries are constructed, i.e. whether it is a `FieldInQuerySpec`.
  """

  value: cx.Coordinate | CoordSpec | cx.Field
  auxiliary: bool = False
  optional: bool = False
  from_data: bool = False

  @property
  def is_output(self) -> bool:
    """Whether `observe` returns this entry."""
    return not self.auxiliary

  def rewrap(self, value: cx.Coordinate | CoordSpec) -> QuerySpecLeaf:
    """Returns coordinate-like `value` wrapped like this entry."""
    entry: _QuerySpecEntry
    if self.optional:
      entry = OptionalSpec(FieldInQuerySpec(value))
    elif self.from_data:
      entry = FieldInQuerySpec(value)
    else:
      entry = value
    return typing.Auxiliary(entry) if self.auxiliary else entry

  def resolve_optional(self, is_present: bool) -> 'ParsedQuerySpec':
    """Returns this entry with `OptionalSpec` resolved given data presence.

    An optional entry is taken from data if the data is present. Otherwise the
    model is requested to compute it on the coordinate of the spec, i.e. the
    entry becomes a coordinate entry. `Auxiliary` is kept in both cases, so
    the outputs of `observe` do not depend on the presence of data. The model
    decides how to handle such a request, e.g. by computing the value with a
    fallback, by forwarding it, by ignoring it, or by raising if it can not
    support it. Entries that are not optional are returned unchanged.

    Args:
      is_present: Whether the data for this entry is present.

    Returns:
      This entry without the `OptionalSpec` wrapper.
    """
    if not self.optional:
      return self
    return dataclasses.replace(self, optional=False, from_data=is_present)


def parse_query_spec(spec: QuerySpecLeaf) -> ParsedQuerySpec:
  """Returns `spec` split into its innermost value and its wrappers.

  Args:
    spec: A query spec entry.

  Returns:
    The innermost value of `spec` and flags indicating its wrappers.

  Raises:
    ValueError: If wrappers in `spec` are nested in an unsupported order or if
      `spec` is of an unsupported type.
  """
  value, auxiliary = typing.unwrap_auxiliary(spec)
  value, optional = unwrap_optional(value)
  from_data = isinstance(value, FieldInQuerySpec)
  if from_data:
    value = value.spec
  if optional and not from_data:
    raise ValueError(
        f'OptionalSpec in queries must wrap a FieldInQuerySpec, got {spec!r}.'
    )
  is_coord_like = cx.is_coord(value) or isinstance(value, CoordSpec)
  if not (is_coord_like or (cx.is_field(value) and not from_data)):
    raise ValueError(
        f'Unsupported query spec {spec!r}. Expected a coordinate, CoordSpec or'
        ' Field, optionally wrapped as'
        ' Auxiliary(OptionalSpec(FieldInQuerySpec(...))), where'
        ' FieldInQuerySpec wraps a coordinate or a CoordSpec.'
    )
  return ParsedQuerySpec(
      value, auxiliary=auxiliary, optional=optional, from_data=from_data
  )


def finalize_query_spec(
    query_spec: QuerySpecLeaf,
    source_coord: cx.Coordinate | None,
) -> FinalizedQuerySpecLeaf:
  """Returns `query_spec` with its `CoordSpec` component finalized.

  Concrete `cx.Field` entries are returned unchanged. Wrappers, including
  `OptionalSpec`, are preserved.

  Args:
    query_spec: A query spec entry.
    source_coord: A coordinate used to finalize the `CoordSpec` component, see
      `finalize_spec`.

  Returns:
    `query_spec` with the same wrappers and a concrete coordinate.
  """
  parsed = parse_query_spec(query_spec)
  value = parsed.value
  entry: _FinalizedQuerySpecEntry
  if cx.is_field(value):
    entry = value
  else:
    coord = finalize_spec(value, source_coord)
    if parsed.optional:
      entry = OptionalSpec(FieldInQuerySpec(coord))
    elif parsed.from_data:
      entry = FieldInQuerySpec(coord)
    else:
      entry = coord
  return typing.Auxiliary(entry) if parsed.auxiliary else entry


def _finalize_nested(
    specs: dict[str, Any],
    sources: dict[str, Any] | None,
    finalize_fn: Callable[[Any, cx.Coordinate | None], Any],
) -> dict[str, Any]:
  """Returns `specs` with leaves finalized by `finalize_fn` using `sources`."""
  if sources is None:
    sources = {}

  finalized = {}
  for key, spec_item in specs.items():
    source_item = sources.get(key, None)
    if isinstance(spec_item, dict):
      finalized[key] = _finalize_nested(spec_item, source_item, finalize_fn)
    else:
      if source_item is not None and cx.is_field(source_item):
        coord_source = source_item.coordinate
      else:
        coord_source = source_item
      finalized[key] = finalize_fn(spec_item, coord_source)
  return finalized


def finalize_nested_queries_spec(
    queries_spec: dict[str, Any],
    sources: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Returns finalized dictionary of queries spec with optional source subsets."""
  return _finalize_nested(queries_spec, sources, finalize_query_spec)


def finalize_nested_spec(
    specs: dict[str, Any],
    sources: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Returns finalized dictionary of specs with optional source subsets."""
  return _finalize_nested(specs, sources, finalize_spec)


def filter_queries_spec(
    queries_spec: Mapping[str, Mapping[str, QuerySpecLeaf]],
    to_keep: Callable[[ParsedQuerySpec], bool],
) -> QueriesSpec:
  """Returns entries of `queries_spec` for which `to_keep` returns True.

  All dataset keys are kept, matching the structure of observations returned by
  `observe`.

  Args:
    queries_spec: Query specs keyed by dataset key and variable name.
    to_keep: Predicate on parsed entries that indicates which entries to keep.

  Returns:
    Queries spec with the same dataset keys and a subset of the entries.
  """
  return {
      data_key: {
          var_name: spec
          for var_name, spec in specs.items()
          if to_keep(parse_query_spec(spec))
      }
      for data_key, specs in queries_spec.items()
  }


def map_queries_spec(
    fn: Callable[[cx.Coordinate | CoordSpec], cx.Coordinate | CoordSpec],
    queries_spec: Mapping[str, Mapping[str, QuerySpecLeaf]],
) -> QueriesSpec:
  """Returns `queries_spec` with `fn` applied to the coordinates of entries.

  `fn` receives the innermost coordinate or `CoordSpec` of each entry and its
  result is wrapped like the original entry. Concrete `cx.Field` entries are
  kept unchanged.

  Args:
    fn: Function that maps a coordinate or `CoordSpec` to a new one.
    queries_spec: Query specs keyed by dataset key and variable name.

  Returns:
    Queries spec with updated coordinates and the same wrappers.
  """

  def map_entry(spec: QuerySpecLeaf) -> QuerySpecLeaf:
    parsed = parse_query_spec(spec)
    value = parsed.value
    if cx.is_field(value):
      return spec
    return parsed.rewrap(fn(value))

  return {
      data_key: {var_name: map_entry(spec) for var_name, spec in specs.items()}
      for data_key, specs in queries_spec.items()
  }


def get_coord_types(
    spec: cx.Coordinate | CoordLikeSpec | QuerySpecLeaf,
) -> tuple[type[cx.Coordinate], ...]:
  """Returns tuple of coordinate types present in an inputs or query `spec`."""
  if isinstance(spec, OptionalSpec):
    spec = spec.spec
  value = parse_query_spec(spec).value
  if cx.is_field(value):
    coordinate = value.coordinate
  elif isinstance(value, CoordSpec):
    coordinate = value.coord
  else:
    coordinate = value

  if isinstance(coordinate, cx.CartesianProduct):
    # using dict.fromkeys to preserve order of appearance.
    types = list(dict.fromkeys(type(x) for x in coordinate.coordinates))
  else:
    types = [type(coordinate)]
  # if LabeledAxis is present, move it to the end of the list to ensure that we
  # try inferring other coordinates first.
  if cx.LabeledAxis in types:
    types.remove(cx.LabeledAxis)
    types.append(cx.LabeledAxis)
  if cx.SelectedAxis in types:
    types.remove(cx.SelectedAxis)
  return tuple(types)


def get_nested_coord_types(
    nested_specs: Any,
) -> list[type[cx.Coordinate]]:
  """Returns list of unique coordinate types present in `nested_specs`."""
  spec_types = (
      cx.Coordinate,
      CoordSpec,
      FieldInQuerySpec,
      OptionalSpec,
      typing.Auxiliary,
  )
  is_spec = lambda x: isinstance(x, spec_types)
  leaves = jax.tree.leaves(nested_specs, is_leaf=is_spec)

  types_dict = {}
  for leaf in leaves:
    if is_spec(leaf):
      for c_type in get_coord_types(leaf):
        types_dict[c_type] = None

  types = list(types_dict.keys())
  if cx.LabeledAxis in types:
    types.remove(cx.LabeledAxis)
    types.append(cx.LabeledAxis)
  return types


def unwrap_optional(spec: T | OptionalSpec[T]) -> tuple[T, bool]:
  """Returns underlying spec and a bool indicating if spec is Optional."""
  is_optional = isinstance(spec, OptionalSpec)
  inner_spec = spec.spec if is_optional else spec
  return inner_spec, is_optional


def validate_inputs(
    inputs: dict[str, dict[str, cx.Coordinate]] | typing.NestedFields,
    in_spec: dict[str, dict[str, cx.Coordinate | CoordLikeSpec]],
):
  """Validates that `inputs` satisfy expectations of `in_spec`."""
  for dataset_key, dataset_spec in in_spec.items():
    if dataset_key not in inputs:
      if all(unwrap_optional(v)[1] for v in dataset_spec.values()):
        continue  # all variables are optional.
      raise ValueError(f'Data key {dataset_key} is missing in {inputs.keys()=}')

    in_data = inputs[dataset_key]
    for var_name, var_spec in dataset_spec.items():
      inner_spec, is_optional = unwrap_optional(var_spec)
      if var_name not in in_data:
        if is_optional:
          continue
        else:
          raise ValueError(
              f'Missing non-optional variable "{var_name}" in "{dataset_key}/"'
          )

      x = in_data[var_name]
      data_coord = x.coordinate if cx.is_field(x) else x
      if isinstance(inner_spec, cx.Coordinate):
        inner_spec = CoordSpec(inner_spec)
      if isinstance(inner_spec, CoordSpec):
        inner_spec.validate_compatible(data_coord)
      else:
        raise ValueError(
            f'Got in_spec entry {var_spec} of unsupported type'
            f' "{type(var_spec)}"'
        )


def construct_query(
    inputs: typing.NestedFields,
    queries_spec: Mapping[str, Mapping[str, QuerySpecLeaf]],
) -> typing.Queries:
  """Constructs queries from `queries_spec`, taking fields from `inputs`.

  Entries of `queries_spec` are converted to query entries as follows:

  * `cx.Coordinate` is used as is.
  * `CoordSpec` is finalized using the coordinate of the same-named field in
    `inputs`, if present, see `finalize_spec`.
  * `FieldInQuerySpec` is replaced by the same-named field from `inputs`.
  * `OptionalSpec(FieldInQuerySpec(spec))` is converted like
    `FieldInQuerySpec(spec)` if the same-named field is present in `inputs`,
    and like `spec` otherwise, see `ParsedQuerySpec.resolve_optional`.
  * `cx.Field` is used as is and must not be present in `inputs`.
  * `typing.Auxiliary(spec)` is converted to `typing.Auxiliary(entry)`, where
    `entry` is constructed from `spec` as above.

  Args:
    inputs: Nested fields from which `FieldInQuerySpec` entries are taken.
    queries_spec: Query specs keyed by dataset key and variable name.

  Returns:
    Queries that can be passed to `Model.observe`.
  """
  queries = {}
  for data_key, query_spec in queries_spec.items():
    queries[data_key] = {}
    in_data = inputs.get(data_key, {})
    for var_name, spec in query_spec.items():
      try:
        parsed = parse_query_spec(spec)
      except ValueError as e:
        e.add_note(f'Invalid query spec for {data_key}/{var_name}.')
        raise
      parsed = parsed.resolve_optional(var_name in in_data)
      value = parsed.value
      if parsed.from_data:
        if var_name not in in_data:
          raise ValueError(
              f'Required data for {data_key}/{var_name} is missing in'
              f' {in_data.keys()=}'
          )
        q_entry = in_data[var_name]
      elif cx.is_field(value):
        if var_name in in_data:
          raise ValueError(
              f'Field in query for {data_key}/{var_name} is specified in'
              ' queries and in the data, which is bug-prone'
          )
        q_entry = value
      elif isinstance(value, CoordSpec):
        x = in_data.get(var_name, None)
        coord = x.coordinate if (x is not None and cx.is_field(x)) else None
        try:
          q_entry = finalize_spec(value, coord)
        except ValueError as e:
          e.add_note(f'Cannot finalize query spec for {data_key}/{var_name}.')
          raise
      else:
        q_entry = value
      queries[data_key][var_name] = (
          typing.Auxiliary(q_entry) if parsed.auxiliary else q_entry
      )
  return queries


def validate_observation(
    queries: typing.Queries,
    observation: typing.Observation,
) -> None:
  """Raises if `observation` does not match the outputs requested by `queries`.

  For each dataset key, `observe` must return exactly the query entries that are
  not wrapped in `typing.Auxiliary`. Coordinate entries must be returned on that
  coordinate and field entries on the coordinate of the field. Returned fields
  may have additional dimensions, e.g. from vectorization.

  Args:
    queries: Queries passed to `observe`.
    observation: Observation returned by `observe`.

  Raises:
    ValueError: If `observation` does not match `queries`.
  """
  if set(observation) != set(queries):
    raise ValueError(
        f'Observation has dataset keys {sorted(observation)}, but queries have'
        f' {sorted(queries)}.'
    )
  for data_key, query in queries.items():
    outputs = observation[data_key]
    requested = {
        var_name: entry
        for var_name, entry in query.items()
        if not isinstance(entry, typing.Auxiliary)
    }
    if set(outputs) != set(requested):
      raise ValueError(
          f'Observation for {data_key!r} has entries {sorted(outputs)}, but'
          f' queries request {sorted(requested)}. Auxiliary query entries must'
          ' not be returned.'
      )
    for var_name, entry in requested.items():
      requested_coord = entry.coordinate if cx.is_field(entry) else entry
      output_coord = outputs[var_name].coordinate
      if not cx.contains_dims(output_coord, requested_coord):
        raise ValueError(
            f'Observation for {data_key}/{var_name} is on {output_coord},'
            f' which does not contain the requested {requested_coord}.'
        )
