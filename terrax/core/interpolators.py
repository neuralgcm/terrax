# Copyright 2024 Google LLC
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

"""Modules that interpolate data from one coordinate system to another."""

import abc
from collections.abc import Mapping
import dataclasses
import functools
import math
from typing import Generic, Literal, Protocol, TypeVar, overload

import coordax as cx
from dinosaur import horizontal_interpolation
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import coordinates
from terrax.core import patch_geometry
from terrax.core import typing


class BaseRegridder(Protocol):
  """Base class for regridders."""

  @overload
  def __call__(self, inputs: cx.Field) -> cx.Field:
    ...

  @overload
  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def __call__(
      self, inputs: cx.Field | dict[str, cx.Field]
  ) -> cx.Field | dict[str, cx.Field]:
    ...


@dataclasses.dataclass(frozen=True)
class SpectralRegridder:
  """Regrid between spherical harmonic grids with truncation or zero padding."""

  target_coords: coordinates.SphericalHarmonicGrid

  def truncate_to_target_wavenumbers(
      self,
      field: cx.Field,
  ) -> cx.Field:
    """Interpolates to lower resolution spherical harmonic by truncation."""
    # TODO(dkochkov) consider using coordinate values to inform truncation.
    target_lon_wavenumbers = self.target_coords.sizes['longitude_wavenumber']
    target_total_wavenumbers = self.target_coords.sizes['total_wavenumber']
    lon_slice = slice(0, target_lon_wavenumbers)
    total_slice = slice(0, target_total_wavenumbers)
    field = field.untag('longitude_wavenumber', 'total_wavenumber')
    result = cx.cpmap(lambda x: x[lon_slice, total_slice])(field)
    return result.tag(self.target_coords)

  def pad_to_target_wavenumbers(
      self,
      field: cx.Field,
  ) -> cx.Field:
    """Interpolates to higher resolution spherical harmonic by zero-padding."""
    # TODO(dkochkov) use `sizes` on coords to carry shape of dims info.
    input_lon_k = field.coord_fields['longitude_wavenumber'].shape[0]
    input_total_k = field.coord_fields['total_wavenumber'].shape[0]
    target_lon_k = self.target_coords.sizes['longitude_wavenumber']
    target_total_k = self.target_coords.sizes['total_wavenumber']
    pad_lon = (0, target_lon_k - input_lon_k)
    pad_total = (0, target_total_k - input_total_k)
    pad_fn = lambda x: jnp.pad(x, pad_width=(pad_lon, pad_total))
    field = field.untag('longitude_wavenumber', 'total_wavenumber')
    result = cx.cpmap(pad_fn)(field)
    return result.tag(self.target_coords)

  def interpolate_field(self, field: cx.Field) -> cx.Field:
    """Interpolates a single field."""
    # TODO(dkochkov) Check that inputs.coords includes SphericalHarmonicGrid.
    input_lon_k = field.coord_fields['longitude_wavenumber'].shape[0]
    input_total_k = field.coord_fields['total_wavenumber'].shape[0]
    target_lon_k = self.target_coords.sizes['longitude_wavenumber']
    target_total_k = self.target_coords.sizes['total_wavenumber']
    if (input_total_k < target_total_k) and (input_lon_k <= target_lon_k):
      return self.pad_to_target_wavenumbers(field)
    elif (input_total_k >= target_total_k) and (input_lon_k >= target_lon_k):
      return self.truncate_to_target_wavenumbers(field)
    else:
      raise ValueError(
          'Incompatible horizontal coordinates with shapes '
          f'{field.dims=} with {field.shape=}, '
          f'{self.target_coords.dims=} with {self.target_coords.shape=}, '
      )

  def __call__(self, inputs: typing.Pytree) -> typing.Pytree:
    """Interpolates fields in `inputs`."""
    is_field = lambda x: isinstance(x, cx.Field)
    return jax.tree.map(
        self.interpolate_field,
        inputs,
        is_leaf=is_field,
    )


@dataclasses.dataclass(frozen=True)
class LonLatRegridder(abc.ABC):
  """Base class for regridders between two LonLatGrids.

  Regridded values are weighted averages of source values along longitude and
  latitude, with weights of shape (target, source) provided by subclasses. The
  weights must only depend on the source and target grids, since they are
  computed once per grid pair and reused across calls.
  """

  target_grid: coordinates.LonLatGrid
  skipna: bool = False

  @abc.abstractmethod
  def lat_weights(self, source_grid: coordinates.LonLatGrid) -> typing.Array:
    """Regridding weights for the latitude dimension."""

  @abc.abstractmethod
  def lon_weights(self, source_grid: coordinates.LonLatGrid) -> typing.Array:
    """Regridding weights for the longitude dimension."""

  def _weighted_mean(
      self, data: jax.Array, source_grid: coordinates.LonLatGrid
  ) -> jax.Array:
    """Applies regridding weights to a 2D (lon, lat) array."""
    lon_w, lat_w = _cached_weights(self, source_grid)
    return jnp.einsum(
        'ab,cd,bd->ac', lon_w, lat_w, data, precision='float32'
    )

  def _regrid_2d(
      self, array: jax.Array, source_grid: coordinates.LonLatGrid
  ) -> jax.Array:
    """Applies horizontal regridding to a 2D (lon, lat) array."""
    not_nulls = jnp.logical_not(jnp.isnan(array))
    mean = self._weighted_mean(jnp.where(not_nulls, array, 0), source_grid)
    not_null_fraction = self._weighted_mean(not_nulls, source_grid)
    if self.skipna:
      is_valid = not_null_fraction > 0.0
    else:
      # The tolerance absorbs float32 round-off in weights of grids with
      # coinciding cell edges, which would otherwise spread NaNs to neighbors.
      is_valid = jnp.isclose(not_null_fraction, 1.0, rtol=1e-3)
    safe_fraction = jnp.where(is_valid, not_null_fraction, 1.0)
    return jnp.where(is_valid, mean / safe_fraction, jnp.nan)

  @overload
  def __call__(self, inputs: cx.Field) -> cx.Field:
    ...

  @overload
  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def __call__(
      self, inputs: cx.Field | dict[str, cx.Field]
  ) -> cx.Field | dict[str, cx.Field]:
    """Regrids a Field or dictionary of fields to the target grid."""
    if isinstance(inputs, dict):
      return {k: self(v) for k, v in inputs.items()}

    source_grid = cx.coords.extract(inputs.coordinate, coordinates.LonLatGrid)
    if (
        source_grid.lon_lat_padding != (0, 0)
        or self.target_grid.lon_lat_padding != (0, 0)
    ):
      raise ValueError(
          'LonLatRegridder requires unpadded source and target grids, got '
          f'{source_grid.lon_lat_padding=} and '
          f'{self.target_grid.lon_lat_padding=}.'
      )
    x = inputs.untag(source_grid)
    regrid_fn = cx.cpmap(self._regrid_2d)
    x = regrid_fn(x, source_grid)
    return x.tag(self.target_grid)


@functools.cache
def _cached_weights(
    regridder: LonLatRegridder, source_grid: coordinates.LonLatGrid
) -> tuple[jax.Array, jax.Array]:
  """Returns (lon, lat) weights of `regridder`, computed once per grid pair.

  Reusing the same weight arrays avoids recomputing them whenever a regridder is
  traced and lets JAX keep a single copy of the weights in programs that regrid
  multiple fields, which reduces compilation time for large grids.

  Args:
    regridder: Regridder that computes the weights.
    source_grid: Grid of the regridded inputs.
  """
  with jax.ensure_compile_time_eval():
    lon_weights = jnp.asarray(regridder.lon_weights(source_grid), jnp.float32)
    lat_weights = jnp.asarray(regridder.lat_weights(source_grid), jnp.float32)
  return lon_weights, lat_weights


def _linear_interp_weights(
    target: np.ndarray, source: np.ndarray, period: float | None = None
) -> np.ndarray:
  """Returns weights `w` such that `w @ f == np.interp(target, source, f)`.

  Weights are computed with NumPy, which avoids compiling interpolation code
  for accelerators when weights are evaluated at trace time.

  Args:
    target: Points at which to interpolate.
    source: Increasing points at which values `f` are given; `np.interp`
      silently returns incorrect values otherwise.
    period: Optional period of a periodic coordinate.

  Returns:
    Weights with shape `(target.size, source.size)`.
  """
  # np.interp is linear in `f`, so interpolating unit vectors yields `w`.
  unit_vectors = np.eye(source.size)
  return np.stack(
      [np.interp(target, source, f, period=period) for f in unit_vectors],
      axis=1,
  )


def _linear_interp_neighbors(
    target: np.ndarray, source: np.ndarray, period: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
  """Returns indices and weights of the source neighbors of `target` points.

  Interpolated values `(f[indices] * weights).sum(-1)` are equal to
  `np.interp(target, source, f, period=period)`, i.e. values are clamped to the
  outermost source points unless `period` is provided.

  Args:
    target: Points at which to interpolate.
    source: Increasing points at which values `f` are given.
    period: Optional period of a periodic coordinate. `source` points must span
      less than one period.

  Returns:
    Integer indices and weights, both with shape `(target.size, 2)`.
  """
  size = source.size
  if period is None:
    target = np.clip(target, source[0], source[-1])
  else:
    # Map targets into [source[0], source[0] + period) and add the first source
    # point shifted by `period` to cover the interval that wraps around.
    target = source[0] + np.mod(target - source[0], period)
    source = np.append(source, source[0] + period)
  upper = np.searchsorted(source, target, side='right')
  upper = np.clip(upper, 1, source.size - 1)
  lower = upper - 1
  upper_weight = (target - source[lower]) / (source[upper] - source[lower])
  indices = np.stack([lower, upper % size], axis=-1)
  weights = np.stack([1 - upper_weight, upper_weight], axis=-1)
  return indices, weights


@functools.cache
def _cached_bilinear_neighbors(
    target_grid: coordinates.LonLatGrid, source_grid: coordinates.LonLatGrid
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Returns neighbor indices and weights along longitude and latitude.

  Like `_cached_weights`, arrays are computed once per grid pair, which lets JAX
  keep a single copy of them in programs that regrid multiple fields.

  Args:
    target_grid: Grid to interpolate to.
    source_grid: Grid of the interpolated inputs.

  Returns:
    Longitude indices and weights with shape `(target_lon, 2)`, followed by
    latitude indices and weights with shape `(target_lat, 2)`.
  """
  degrees = lambda grid, dim: np.asarray(grid.fields[dim].data, np.float64)
  lon_indices, lon_weights = _linear_interp_neighbors(
      degrees(target_grid, 'longitude'),
      degrees(source_grid, 'longitude'),
      period=360.0,
  )
  lat_indices, lat_weights = _linear_interp_neighbors(
      degrees(target_grid, 'latitude'), degrees(source_grid, 'latitude')
  )
  with jax.ensure_compile_time_eval():
    return (
        jnp.asarray(lon_indices, jnp.int32),
        jnp.asarray(lon_weights, jnp.float32),
        jnp.asarray(lat_indices, jnp.int32),
        jnp.asarray(lat_weights, jnp.float32),
    )


@dataclasses.dataclass(frozen=True)
class ConservativeRegridder(LonLatRegridder):
  """Regrids fields between two LonLatGrids using conservative interpolation."""

  def lat_weights(self, source_grid: coordinates.LonLatGrid) -> jax.Array:
    """Conservative regridding weights for the latitude dimension."""
    s_lat = jnp.deg2rad(source_grid.fields['latitude'].data)
    t_lat = jnp.deg2rad(self.target_grid.fields['latitude'].data)
    return horizontal_interpolation.conservative_latitude_weights(s_lat, t_lat)

  def lon_weights(self, source_grid: coordinates.LonLatGrid) -> jax.Array:
    """Conservative regridding weights for the longitude dimension."""
    s_lon = jnp.deg2rad(source_grid.fields['longitude'].data)
    t_lon = jnp.deg2rad(self.target_grid.fields['longitude'].data)
    return horizontal_interpolation.conservative_longitude_weights(s_lon, t_lon)


@dataclasses.dataclass(frozen=True)
class BilinearRegridder(LonLatRegridder):
  """Regrids fields between two LonLatGrids using bilinear interpolation.

  Interpolates periodically in longitude (period 360 degrees) and linearly in
  latitude, clamping values at the northernmost and southernmost source
  latitudes for target latitudes outside the source range (e.g. at the poles
  when regridding from a Gaussian grid to an equiangular grid with poles).

  Attributes:
    method: How interpolation weights are applied. ``'matmul'`` uses dense
      matrix products, which are efficient on TPUs. ``'gather'`` combines the
      two neighboring source values of each target point, which avoids the
      quadratic cost of dense products on CPUs and GPUs. ``'auto'`` selects
      ``'matmul'`` on TPUs and ``'gather'`` on other platforms.
  """

  method: Literal['auto', 'matmul', 'gather'] = 'auto'

  def __post_init__(self):
    if self.method not in ('auto', 'matmul', 'gather'):
      raise ValueError(
          f"Unsupported {self.method=}, expected 'auto', 'matmul' or 'gather'."
      )

  def lat_weights(self, source_grid: coordinates.LonLatGrid) -> np.ndarray:
    """Bilinear regridding weights for the latitude dimension."""
    return _linear_interp_weights(
        self.target_grid.fields['latitude'].data,
        source_grid.fields['latitude'].data,
    )

  def lon_weights(self, source_grid: coordinates.LonLatGrid) -> np.ndarray:
    """Bilinear regridding weights for the longitude dimension."""
    return _linear_interp_weights(
        self.target_grid.fields['longitude'].data,
        source_grid.fields['longitude'].data,
        period=360.0,
    )

  def _weighted_mean(
      self, data: jax.Array, source_grid: coordinates.LonLatGrid
  ) -> jax.Array:
    """Applies bilinear weights using the implementation set by `method`."""
    matmul = functools.partial(super()._weighted_mean, source_grid=source_grid)
    gather = functools.partial(self._gather_mean, source_grid=source_grid)
    if self.method == 'matmul':
      return matmul(data)
    if self.method == 'gather':
      return gather(data)
    # The platform is resolved when the computation is lowered, so that only
    # the implementation for the platform it runs on is compiled.
    return jax.lax.platform_dependent(data, tpu=matmul, default=gather)

  def _gather_mean(
      self, data: jax.Array, source_grid: coordinates.LonLatGrid
  ) -> jax.Array:
    """Applies bilinear weights by gathering neighbors of target points."""
    lon_indices, lon_weights, lat_indices, lat_weights = (
        _cached_bilinear_neighbors(self.target_grid, source_grid)
    )
    data = jnp.sum(lon_weights[:, :, jnp.newaxis] * data[lon_indices], axis=1)
    return jnp.sum(lat_weights * data[:, lat_indices], axis=-1)


def _jnp_linear_interp_neighbors(
    target: jax.Array,
    source: jax.Array,
    period: float | None = None,
    uniform_step: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Returns indices and weights of the source neighbors of `target` points.

  This implements `_linear_interp_neighbors` with JAX primitives to support
  traced queries. Returning neighbors instead of values (as `jnp.interp` does)
  lets callers reuse them across fields and scatter onto the source grid with
  the same weights.

  Args:
    target: Query coordinates of arbitrary shape. Non-finite queries give NaN
      weights, so callers replace them first (see `_grid_neighbors`).
    source: Increasing coordinates of the source nodes.
    period: Optional period of a periodic coordinate (e.g. 360 for longitude).
    uniform_step: Spacing of `source` if its nodes are uniformly spaced, which
      replaces the binary search by `O(1)` arithmetic. With `period`, the nodes
      must cover the full period, i.e. `period == len(source) * uniform_step`.

  Returns:
    Integer indices and weights, both with shape `(*target.shape, 2)`.
  """
  n_src = len(source)
  if n_src == 1:
    # A single node gets the full weight; the second neighbor is a dummy.
    indices = jnp.zeros((*target.shape, 2), dtype=jnp.int32)
    weights = jnp.broadcast_to(
        jnp.array([1.0, 0.0], dtype=target.dtype), (*target.shape, 2)
    )
    return indices, weights

  if uniform_step is not None:
    # Uniform nodes `source[0] + i * uniform_step`: the lower neighbor of the
    # fractional node index `u` is `floor(u)`, so no search is needed.
    origin = source[0]
    if period is not None:
      # Wrap `u` into [0, n_src); the upper neighbor of the last node is node 0.
      u = jnp.mod(target - origin, period) / uniform_step
      lower = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, n_src - 1)
      upper = jnp.mod(lower + 1, n_src)
      upper_weight = jnp.clip(u - lower.astype(u.dtype), 0.0, 1.0)
    else:
      # Clamp `u` to the node range and keep `upper` in range at the last node.
      u = jnp.clip((target - origin) / uniform_step, 0.0, float(n_src - 1))
      lower = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, n_src - 2)
      upper = lower + 1
      upper_weight = jnp.clip(u - lower.astype(u.dtype), 0.0, 1.0)
    indices = jnp.stack([lower, upper], axis=-1)
    weights = jnp.stack([1.0 - upper_weight, upper_weight], axis=-1)
    return indices, weights

  # Non-uniform nodes: binary search for the bracketing interval.
  source = jnp.asarray(source)

  if period is not None:
    # Wrap queries into [source[0], source[0] + period). Queries past
    # `source[-1]` interpolate towards node 0, shifted by one period.
    target = jnp.mod(target - source[0], period) + source[0]
    upper = jnp.searchsorted(source, target, side='right')
    lower = jnp.mod(upper - 1, source.size)
    lower_val = source[lower]
    safe_upper = jnp.minimum(upper, source.size - 1)
    upper_val = jnp.where(
        upper < source.size, source[safe_upper], source[0] + period
    )
    upper = jnp.mod(upper, source.size)
  else:
    # Outside queries use the outermost interval, with `target` clamped to it.
    upper = jnp.clip(
        jnp.searchsorted(source, target, side='right'), 1, source.size - 1
    )
    lower = upper - 1
    lower_val = source[lower]
    upper_val = source[upper]
    target = jnp.clip(target, lower_val, upper_val)

  upper_weight = (target - lower_val) / (upper_val - lower_val)
  indices = jnp.stack([lower, upper], axis=-1)
  weights = jnp.stack([1.0 - upper_weight, upper_weight], axis=-1)
  return indices, weights


_Leaf = TypeVar('_Leaf', jax.Array, cx.Field)


@dataclasses.dataclass(frozen=True)
class _GridNeighbors(Generic[_Leaf]):
  """Linear-interpolation neighbors of query points on a 2D grid.

  Along each grid axis, a query has a lower and an upper neighbor node whose
  linear weights sum to 1 (see `_jnp_linear_interp_neighbors`). Index and
  weight entries have the query shape plus a trailing axis of size 2. Entries
  are arrays inside `cx.cmap` kernels (`_GridNeighbors[jax.Array]`) and
  `cx.Field`s on the query coordinate outside (`_GridNeighbors[cx.Field]`).

  Attributes:
    valid: Whether the query has finite coordinates. Invalid queries still have
      in-range indices and finite weights, so they must be masked by callers.
    x_indices: Lower and upper neighbor indices along the first grid axis
      (longitude or `patch_x`).
    x_weights: Linear weights of `x_indices`.
    y_indices: Lower and upper neighbor indices along the second grid axis
      (latitude or `patch_y`).
    y_weights: Linear weights of `y_indices`.
  """

  valid: _Leaf
  x_indices: _Leaf
  x_weights: _Leaf
  y_indices: _Leaf
  y_weights: _Leaf

  def nearest_indices(
      self: '_GridNeighbors[jax.Array]',
  ) -> tuple[jax.Array, jax.Array]:
    """Returns the indices of the nearest node along each grid axis."""
    # The nearest node is the neighbor with the larger weight; at the midpoint
    # between two nodes (both weights 0.5) the upper neighbor is chosen.
    x = jnp.where(
        self.x_weights[..., 1] >= 0.5,
        self.x_indices[..., 1],
        self.x_indices[..., 0],
    )
    y = jnp.where(
        self.y_weights[..., 1] >= 0.5,
        self.y_indices[..., 1],
        self.y_indices[..., 0],
    )
    return x, y

  def bilinear_weights(self: '_GridNeighbors[jax.Array]') -> jax.Array:
    """Returns the weights of the 4 corner nodes."""
    # Entry `[..., i, j]` weights node `(x_indices[..., i], y_indices[..., j])`
    # and is the product of the linear weights along the two axes.
    return self.x_weights[..., :, None] * self.y_weights[..., None, :]


jax.tree_util.register_dataclass(
    _GridNeighbors,
    data_fields=('valid', 'x_indices', 'x_weights', 'y_indices', 'y_weights'),
    meta_fields=(),
)


def _grid_neighbors(
    x: jax.Array,
    y: jax.Array,
    grid_x: jax.Array,
    grid_y: jax.Array,
    *,
    x_period: float | None = None,
    x_step: float | None = None,
    y_step: float | None = None,
) -> _GridNeighbors[jax.Array]:
  """Locates query points `(x, y)` on the grid with nodes `grid_x x grid_y`.

  Non-finite queries are marked invalid and moved to `(0, 0)` before the
  lookup. This keeps their indices in range and their weights finite, so they
  cannot inject NaNs into gathers, scatter-adds or their gradients.

  Args:
    x: Query coordinates along the first grid axis.
    y: Query coordinates along the second grid axis, with the shape of `x`.
    grid_x: Increasing node coordinates along the first grid axis.
    grid_y: Increasing node coordinates along the second grid axis.
    x_period: Period of the first grid axis if it is periodic, e.g. 360.
    x_step: Spacing of `grid_x` if uniform, which enables the `O(1)` lookup.
    y_step: Spacing of `grid_y` if uniform, which enables the `O(1)` lookup.

  Returns:
    Neighbors of the query points along both grid axes.
  """
  valid = jnp.isfinite(x) & jnp.isfinite(y)
  x_indices, x_weights = _jnp_linear_interp_neighbors(
      jnp.where(valid, x, 0.0), grid_x, period=x_period, uniform_step=x_step
  )
  y_indices, y_weights = _jnp_linear_interp_neighbors(
      jnp.where(valid, y, 0.0), grid_y, uniform_step=y_step
  )
  return _GridNeighbors(valid, x_indices, x_weights, y_indices, y_weights)


def _splat_2d(
    values: jax.Array,
    weights: jax.Array,
    neighbors: _GridNeighbors[jax.Array],
    grid_shape: tuple[int, int],
    method: Literal['bilinear', 'nearest'],
) -> jax.Array:
  """Splats weighted point values onto a 2D grid as normalized averages.

  Each point deposits `weight * value` and `weight` onto its nearest node
  (`'nearest'`, i.e. cell-bin averaging) or onto its 4 corner nodes scaled by
  the bilinear weights (`'bilinear'`, the transpose of bilinear interpolation).
  Dividing the two sums makes each node the weighted average of the points that
  reach it. Nodes that no point reaches are NaN. Points that are invalid, or
  have a non-finite value or a non-positive weight, are skipped.

  Args:
    values: Point values, shape `[num_points]`.
    weights: Point weights such as patch blending weights, shape `[num_points]`.
    neighbors: Neighbors of the points on the target grid.
    grid_shape: Shape of the target grid.
    method: How points are deposited, either `'bilinear'` or `'nearest'`.

  Returns:
    Array with shape `grid_shape`.
  """
  valid = (
      neighbors.valid
      & jnp.isfinite(values)
      & jnp.isfinite(weights)
      & (weights > 0.0)
  )
  # Zero out skipped points so they add nothing, and no NaN gradients either.
  values = jnp.where(valid, values, 0.0)
  weights = jnp.where(valid, weights, 0.0)
  value_sum = jnp.zeros(grid_shape, dtype=values.dtype)
  weight_sum = jnp.zeros(grid_shape, dtype=values.dtype)
  if method == 'nearest':
    x, y = neighbors.nearest_indices()
    value_sum = value_sum.at[x, y].add(weights * values)
    weight_sum = weight_sum.at[x, y].add(weights)
  else:
    corner_weights = weights[:, None, None] * neighbors.bilinear_weights()
    x, y = jnp.broadcast_arrays(
        neighbors.x_indices[:, :, None], neighbors.y_indices[:, None, :]
    )
    value_sum = value_sum.at[x, y].add(values[:, None, None] * corner_weights)
    weight_sum = weight_sum.at[x, y].add(corner_weights)
  reached = weight_sum > 0.0
  safe_weight_sum = jnp.where(reached, weight_sum, 1.0)
  return jnp.where(reached, value_sum / safe_weight_sum, jnp.nan)


def _splat_out_template(
    f: cx.Field,
    patch: coordinates.PatchCoordinate,
    reduction_dims: tuple[str, ...],
    *query_fields: cx.Field,
) -> cx.Coordinate:
  """Returns the `cx.cmap` output template for splatting `f` from `patch`.

  The splat kernel is vectorized over every named dim of `f` and the query
  fields that is not reduced, so the template must list all of them. It is
  `f.coordinate` with `reduction_dims` removed and `patch` replaced by the axes
  that only the queries carry (e.g. a batch of target patch centers), followed
  by two positional slots for the target grid axes.

  Args:
    f: Field to splat, on `patch` and `reduction_dims`.
    patch: Source patch coordinate of `f`.
    reduction_dims: Dimensions composited onto the target grid.
    *query_fields: Query fields of the splat (e.g. footprint coordinates),
      which may carry axes that `f` does not.

  Returns:
    Coordinate whose `dims` is the `out_axes` template of the splat kernel.
  """
  # Ordered union of the query axes; lon and lat queries usually share them.
  query_axes = dict.fromkeys(
      c for q in query_fields  # pylint: disable=g-complex-comprehension
      for c in cx.coords.canonicalize(q.coordinate)
  )
  query_only_axes = [
      c
      for c in query_axes
      if not cx.contains_dims(f, c) and not set(c.dims) & set(reduction_dims)
  ]
  slots = cx.coords.compose(
      *query_only_axes, cx.DummyAxis(None, 1), cx.DummyAxis(None, 1)
  )
  template = cx.coords.replace_axes(f.coordinate, patch, slots)
  for d in reduction_dims:
    template = cx.coords.replace_axes(
        template, cx.get_coordinate_part(f, d), cx.Scalar()
    )
  return template


def _interpolate_patches(
    stacked: jax.Array,
    rows: jax.Array,
    weights: jax.Array,
    valid: jax.Array,
) -> jax.Array:
  """Interpolates rows of `stacked` to queries, one patch of queries at a time.

  Args:
    stacked: Values at the grid nodes, shape `[n_nodes, n_columns]`.
    rows: Rows of the 4 corner nodes of the queries, shape `[n_patches,
      patch_size, 4]`.
    weights: Bilinear weights of the corner nodes, shape of `rows`.
    valid: Whether the queries are valid, shape `[n_patches, patch_size]`.

  Returns:
    Values at the queries, NaN at invalid ones, with shape `[n_patches,
    patch_size, n_columns]`.
  """

  def interpolate_patch(
      patch: tuple[jax.Array, jax.Array, jax.Array],
  ) -> jax.Array:
    patch_rows, patch_weights, patch_valid = patch
    corner_values = stacked[patch_rows]  # [patch_size, 4, n_columns].
    values = jnp.sum(corner_values * patch_weights[..., None], axis=1)
    return jnp.where(patch_valid[:, None], values, jnp.nan)

  return jax.lax.map(interpolate_patch, (rows, weights, valid))


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class LonLatToSwathInterpolator:
  """Interpolates fields from a LonLatGrid onto PatchCoordinate query fields.

  Interpolation gathers from the grid in two steps:

  1. `_precompute_neighbors` locates each query with `_grid_neighbors`: the two
     bracketing nodes along each axis, with longitude periodic (`O(1)` lookup
     on its uniform spacing) and latitude clamped beyond the outermost grid
     latitudes. Neighbors depend only on the grid and the queries, so they are
     computed once per source grid and reused for all fields in a call.
  2. `'bilinear'` combines the 4 corner nodes with the products of the
     per-axis linear weights; `'nearest'` takes the node with the larger weight
     along each axis.

  Queries with a `NaN` longitude or latitude produce `NaN`.

  Attributes:
    method: Interpolation method, either `'bilinear'` or `'nearest'`.
    skipna: If True and `method='bilinear'`, renormalizes bilinear weights over
      non-NaN corner neighbors when a query footprint straddles NaN grid cells.
    skip_missing: If True, returns fields without a `LonLatGrid` unchanged
      instead of raising an error.
    lon_query_key: Key used to extract longitude query field when called on a
      dict without explicit `lon_query`.
    lat_query_key: Key used to extract latitude query field when called on a
      dict without explicit `lat_query`.
    include_query_fields_in_output: Whether to keep `lon_query_key` and
      `lat_query_key` in the returned dict when called on a dict.
  """

  method: Literal['bilinear', 'nearest'] = 'bilinear'
  skipna: bool = False
  skip_missing: bool = False
  lon_query_key: str = 'longitude'
  lat_query_key: str = 'latitude'
  include_query_fields_in_output: bool = False

  def __post_init__(self):
    if self.method not in ('bilinear', 'nearest'):
      raise ValueError(
          f"method must be 'bilinear' or 'nearest', got {self.method=!r}."
      )

  def _validate_queries(
      self, lon_query: cx.Field, lat_query: cx.Field
  ) -> None:
    """Raises if the query fields differ in PatchCoordinate or dims."""
    patch = cx.coords.extract(
        lon_query.coordinate, coordinates.PatchCoordinate
    )
    lat_patch = cx.coords.extract(
        lat_query.coordinate, coordinates.PatchCoordinate
    )
    if patch != lat_patch or lon_query.dims != lat_query.dims:
      raise ValueError(
          'lon_query and lat_query must have matching PatchCoordinate and dims,'
          f' got {lon_query.coordinate=} vs {lat_query.coordinate=}.'
      )

  def _precompute_neighbors(
      self,
      source_grid: coordinates.LonLatGrid,
      lon_query: cx.Field,
      lat_query: cx.Field,
  ) -> _GridNeighbors[cx.Field]:
    """Returns the neighbors of the queries on `source_grid`.

    `LonLatGrid` longitudes are uniform and periodic, so they use the `O(1)`
    lookup, whereas latitudes (e.g. Gaussian) use a binary search.

    Args:
      source_grid: Source `LonLatGrid`.
      lon_query: Query longitudes.
      lat_query: Query latitudes.

    Returns:
      Neighbors as `cx.Field`s on the query coordinate.
    """
    if source_grid.lon_lat_padding != (0, 0):
      raise ValueError(f'Padded source_grid is not supported: {source_grid=}.')
    n_lon = source_grid.shape[0]
    lon_nodes = source_grid.fields['longitude'].data
    lat_nodes = source_grid.fields['latitude'].data

    def _query_neighbors(
        lon: jax.Array, lat: jax.Array
    ) -> _GridNeighbors[jax.Array]:
      return _grid_neighbors(
          lon, lat, lon_nodes, lat_nodes, x_period=360.0, x_step=360.0 / n_lon
      )

    return cx.cmap(_query_neighbors)(lon_query, lat_query)

  def _interpolate_field_with_cache(
      self,
      f: cx.Field,
      lon_query: cx.Field,
      lat_query: cx.Field,
      neighbors_cache: dict[coordinates.LonLatGrid, _GridNeighbors[cx.Field]],
  ) -> cx.Field:
    """Interpolates `f` onto `(lon_query, lat_query)` using cached neighbors."""
    try:
      source_grid = cx.coords.extract(f.coordinate, coordinates.LonLatGrid)
    except ValueError:
      if self.skip_missing:
        return f
      raise
    self._validate_queries(lon_query, lat_query)
    if source_grid not in neighbors_cache:
      neighbors_cache[source_grid] = self._precompute_neighbors(
          source_grid, lon_query, lat_query
      )

    query_axes = [
        ax for ax in lon_query.coordinate.axes if not cx.contains_dims(f, ax)
    ]
    out_coord = cx.coords.replace_axes(
        f.coordinate, source_grid, cx.coords.compose(*query_axes)
    )

    def _gather(
        grid_2d: jax.Array, neighbors: _GridNeighbors[jax.Array]
    ) -> jax.Array:
      grid_2d = jnp.asarray(grid_2d)
      if self.method == 'nearest':
        x, y = neighbors.nearest_indices()
        return jnp.where(neighbors.valid, grid_2d[x, y], jnp.nan)
      corners = grid_2d[neighbors.x_indices[:, None], neighbors.y_indices]
      weights = neighbors.bilinear_weights()
      if self.skipna:
        # Renormalize the weights over the finite corners.
        finite = jnp.isfinite(corners)
        weights = jnp.where(finite, weights, 0.0)
        weight_sum = jnp.sum(weights)
        has_valid = neighbors.valid & (weight_sum > 0.0)
        safe_weight_sum = jnp.where(has_valid, weight_sum, 1.0)
        value = jnp.sum(jnp.where(finite, corners, 0.0) * weights)
        return jnp.where(has_valid, value / safe_weight_sum, jnp.nan)
      return jnp.where(neighbors.valid, jnp.sum(weights * corners), jnp.nan)

    return cx.cmap(_gather, out_axes=out_coord.dims)(
        f.untag(source_grid), neighbors_cache[source_grid]
    )

  def _interpolate_fields_per_field(
      self,
      fields: Mapping[str, cx.Field],
      lon_query: cx.Field,
      lat_query: cx.Field,
  ) -> dict[str, cx.Field]:
    """Interpolates `fields` individually, sharing neighbors per grid."""
    neighbors_cache: dict[coordinates.LonLatGrid, _GridNeighbors[cx.Field]] = {}
    return {
        k: self._interpolate_field_with_cache(
            v, lon_query, lat_query, neighbors_cache
        )
        for k, v in fields.items()
    }

  def _interpolate_stacked(
      self,
      fields: Mapping[str, cx.Field],
      grid: coordinates.LonLatGrid,
      patch: coordinates.PatchCoordinate,
      lon_query: cx.Field,
      lat_query: cx.Field,
  ) -> dict[str, cx.Field]:
    """Interpolates `fields` on `grid` with a common dtype via row gathers.

    Stacks all fields sharing `(grid, dtype)` into a single `[n_nodes,
    n_columns]` matrix so the backward scatter-add operates on whole rows one
    patch at a time, bounding temporary HBM to a single patch on TPU:

    1. Flatten each field's non-grid dimensions into columns and concatenate
       them along the column axis into `[n_nodes, n_columns]`.
    2. Order query fields with `patch` last and compute the 4 flattened corner
       row indices, bilinear weights, and validity mask once for `grid`.
    3. Gather and combine the 4 corner rows one patch at a time with
       `_interpolate_patches`.
    4. Slice the resulting columns back into `cx.Field`s matching each field's
       output coordinates and dimension order.

    Args:
      fields: Eligible `cx.Field`s sharing `grid` and a common dtype, with no
        positional axes or dimensions shared with the query.
      grid: Common source `LonLatGrid` of `fields`.
      patch: `PatchCoordinate` extracted from `lon_query`, used as the unit of
        work for per-patch mapping.
      lon_query: Query longitudes.
      lat_query: Query latitudes.

    Returns:
      Dict mapping each key in `fields` to its interpolated `cx.Field`.
    """
    # 1. Stack all fields' non-grid dimensions into a [n_nodes, n_columns] slab.
    columns = {
        k: cx.get_coordinate_part(
            f, *(d for d in f.named_dims if d not in grid.dims)
        )
        for k, f in fields.items()
    }
    n_nodes = math.prod(grid.shape)
    stacked = jnp.concatenate(
        [
            jnp.asarray(f.order_as(grid, ...).data).reshape(n_nodes, -1)
            for f in fields.values()
        ],
        axis=1,
    )

    # 2. Order queries with `patch` last and precompute flat 4-corner indices.
    lon_patches = lon_query.order_as(..., patch)
    lat_patches = lat_query.order_as(..., patch)
    query_coord = lon_patches.coordinate
    n_lat = grid.shape[1]

    def corners(
        neighbors: _GridNeighbors[jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      rows = neighbors.x_indices[:, None] * n_lat + neighbors.y_indices
      weights = neighbors.bilinear_weights()
      return rows.ravel(), weights.ravel(), neighbors.valid

    corners_fn = cx.cmap(corners, out_axes=(*query_coord.dims, ...))
    rows, weights, valid = corners_fn(
        self._precompute_neighbors(grid, lon_patches, lat_patches)
    )

    # 3. Interpolate whole rows one patch at a time via `jax.lax.map`.
    patches_shape = (-1, math.prod(patch.shape))
    values = _interpolate_patches(
        stacked,
        rows.unwrap(query_coord).reshape(*patches_shape, 4),
        weights.unwrap(query_coord).reshape(*patches_shape, 4),
        valid.unwrap(query_coord).reshape(patches_shape),
    )

    # 4. Unpack column slices back onto each field's target coordinates.
    outputs = {}
    start = 0
    for k, f in fields.items():
      stop = start + math.prod(columns[k].shape)
      field_values = values[..., start:stop].reshape(
          query_coord.shape + columns[k].shape
      )
      out_coord = cx.coords.replace_axes(
          f.coordinate, grid, lon_query.coordinate
      )
      outputs[k] = cx.field(field_values, query_coord, columns[k]).order_as(
          out_coord
      )
      start = stop
    return outputs

  def _interpolate_fields(
      self,
      fields: Mapping[str, cx.Field],
      lon_query: cx.Field,
      lat_query: cx.Field,
  ) -> dict[str, cx.Field]:
    """Interpolates `fields`, using stacked row gathers where eligible.

    Routes eligible bilinear (`skipna=False`) `PatchCoordinate` queries through
    `_interpolate_stacked` grouped by `(LonLatGrid, dtype)`, and falls back to
    `_interpolate_fields_per_field` for unsupported methods, non-patch queries,
    or fields with positional or query-overlapping dimensions.

    Args:
      fields: Mapping of field names to `cx.Field`s to interpolate.
      lon_query: Query longitudes.
      lat_query: Query latitudes.

    Returns:
      Dict mapping each key in `fields` to its interpolated `cx.Field` (or
      original field when `skip_missing=True` and no `LonLatGrid` is present),
      preserving the key order of `fields`.
    """
    # Stacked row gathers only implement standard bilinear interpolation without
    # per-corner NaN weight renormalization.
    if self.method != 'bilinear' or self.skipna:
      return self._interpolate_fields_per_field(fields, lon_query, lat_query)
    # Per-patch `jax.lax.map` chunking requires a `PatchCoordinate` on queries.
    try:
      patch = cx.coords.extract(
          lon_query.coordinate, coordinates.PatchCoordinate
      )
    except ValueError:
      return self._interpolate_fields_per_field(fields, lon_query, lat_query)

    self._validate_queries(lon_query, lat_query)
    query_dims = set(lon_query.dims)
    outputs: dict[str, cx.Field] = {}
    stacked_groups: dict[
        tuple[coordinates.LonLatGrid, typing.Dtype], dict[str, cx.Field]
    ] = {}
    fallback_fields: dict[str, cx.Field] = {}
    for k, f in fields.items():
      try:
        grid = cx.coords.extract(f.coordinate, coordinates.LonLatGrid)
      except ValueError:
        if self.skip_missing:
          outputs[k] = f
          continue
        raise
      column_dims = tuple(d for d in f.named_dims if d not in grid.dims)
      # Fields with unnamed positional axes or dims shared with the query (e.g.
      # a per-patch axis) cannot be stacked as independent columns broadcast
      # against the full query; handle them via the per-field path.
      if f.positional_shape or set(column_dims) & query_dims:
        fallback_fields[k] = f
      else:
        stacked_groups.setdefault((grid, f.dtype), {})[k] = f

    for (grid, _), group in stacked_groups.items():
      outputs |= self._interpolate_stacked(
          group, grid, patch, lon_query, lat_query
      )
    if fallback_fields:
      outputs |= self._interpolate_fields_per_field(
          fallback_fields, lon_query, lat_query
      )
    return {k: outputs[k] for k in fields}

  def interpolate_field(
      self,
      f: cx.Field,
      lon_query: cx.Field,
      lat_query: cx.Field,
  ) -> cx.Field:
    """Interpolates Field `f` on LonLatGrid onto `(lon_query, lat_query)`."""
    return self._interpolate_fields({'f': f}, lon_query, lat_query)['f']

  @overload
  def __call__(
      self,
      inputs: cx.Field,
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
  ) -> cx.Field:
    ...

  @overload
  def __call__(
      self,
      inputs: dict[str, cx.Field],
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
  ) -> dict[str, cx.Field]:
    ...

  def __call__(
      self,
      inputs: cx.Field | dict[str, cx.Field],
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
  ) -> cx.Field | dict[str, cx.Field]:
    if isinstance(inputs, cx.Field):
      if lon_query is None or lat_query is None:
        raise ValueError(
            'lon_query and lat_query must be provided when inputs is a'
            ' cx.Field.'
        )
      return self.interpolate_field(inputs, lon_query, lat_query)

    inputs_copy = inputs.copy()
    lon_q = inputs_copy.pop(self.lon_query_key, None)
    lat_q = inputs_copy.pop(self.lat_query_key, None)
    if lon_query is None:
      lon_query = lon_q
    if lat_query is None:
      lat_query = lat_q
    if lon_query is None or lat_query is None:
      raise ValueError(
          f'Could not find {self.lon_query_key!r} and {self.lat_query_key!r} in'
          ' inputs and lon_query/lat_query were not provided explicitly.'
      )

    outputs = self._interpolate_fields(inputs_copy, lon_query, lat_query)
    if self.include_query_fields_in_output:
      outputs[self.lon_query_key] = lon_query
      outputs[self.lat_query_key] = lat_query
    return outputs


LonLatToPatchInterpolator = LonLatToSwathInterpolator


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class SwathToLonLatInterpolator:
  """Projects (splats) PatchCoordinate fields onto a target LonLatGrid.

  The reverse of `LonLatToSwathInterpolator`, computed as a scatter:

  1. Footprints along the patch dims and `reduction_dims` are flattened into
     one set of points, so that overlapping patches composite onto one grid.
  2. `_grid_neighbors` locates each footprint on `target_grid`, as in
     `LonLatToSwathInterpolator`.
  3. `_splat_2d` deposits `weight * value` and `weight` onto the nearest node
     (`'nearest'`, i.e. cell-bin averaging) or onto the 4 corner nodes scaled
     by the bilinear weights (`'bilinear'`), and divides the two sums, so that
     each node is the weighted average of the footprints that reach it.
     Per-footprint `weights` (e.g. `patch_geometry.patch_blending_weights`)
     let patch interiors dominate where patches overlap.

  Nodes that no valid footprint reaches are `NaN`.

  Attributes:
    target_grid: Target `coordinates.LonLatGrid` to project onto.
    method: Projection method, either `'bilinear'` or `'nearest'`.
    reduction_dims: Optional tuple of dimension names to composite together with
      the 2D patch dimensions onto a single `target_grid`.
    skip_missing: If True, returns fields without a `PatchCoordinate` unchanged
      instead of raising an error.
    lon_query_key: Key used to extract longitude field when called on a dict.
    lat_query_key: Key used to extract latitude field when called on a dict.
    include_query_fields_in_output: Whether to keep `lon_query_key` and
      `lat_query_key` in the returned dict when called on a dict.
  """

  target_grid: coordinates.LonLatGrid
  method: Literal['bilinear', 'nearest'] = 'bilinear'
  reduction_dims: tuple[str, ...] = ()
  skip_missing: bool = False
  lon_query_key: str = 'longitude'
  lat_query_key: str = 'latitude'
  include_query_fields_in_output: bool = False

  def __post_init__(self):
    object.__setattr__(self, 'reduction_dims', tuple(self.reduction_dims))
    if self.target_grid.lon_lat_padding != (0, 0):
      raise ValueError(
          f'Padded target_grid is not supported: {self.target_grid=}.'
      )
    if self.method not in ('bilinear', 'nearest'):
      raise ValueError(
          f"method must be 'bilinear' or 'nearest', got {self.method=!r}."
      )

  def interpolate_field(
      self,
      f: cx.Field,
      lon_query: cx.Field,
      lat_query: cx.Field,
      *,
      weights: cx.Field | None = None,
  ) -> cx.Field:
    """Projects Field `f` on a PatchCoordinate onto `self.target_grid`."""
    try:
      patch = cx.coords.extract(f.coordinate, coordinates.PatchCoordinate)
    except ValueError:
      if self.skip_missing:
        return f
      raise
    lon_patch = cx.coords.extract(
        lon_query.coordinate, coordinates.PatchCoordinate
    )
    lat_patch = cx.coords.extract(
        lat_query.coordinate, coordinates.PatchCoordinate
    )
    if patch != lon_patch or patch != lat_patch:
      raise ValueError(
          'f, lon_query, and lat_query must share the same PatchCoordinate, got'
          f' {patch=}, {lon_patch=}, {lat_patch=}.'
      )

    dims_to_reduce = (*self.reduction_dims, *patch.dims)
    f_u = f.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)
    lon_u = lon_query.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)
    lat_u = lat_query.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)
    if weights is None:
      w_field = cx.field(jnp.ones(patch.shape, dtype=jnp.float32), patch)
    else:
      w_field = weights
    w_bcast = w_field.broadcast_like(lon_query.coordinate)
    w_u = w_bcast.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)

    lon_nodes = self.target_grid.fields['longitude'].data
    lat_nodes = self.target_grid.fields['latitude'].data
    n_lon, n_lat = self.target_grid.shape

    def _splat_to_grid(
        f_vals: jax.Array,
        lon_vals: jax.Array,
        lat_vals: jax.Array,
        w_vals: jax.Array,
    ) -> jax.Array:
      neighbors = _grid_neighbors(
          lon_vals.ravel(),
          lat_vals.ravel(),
          lon_nodes,
          lat_nodes,
          x_period=360.0,
          x_step=360.0 / n_lon,
      )
      return _splat_2d(
          f_vals.ravel(), w_vals.ravel(), neighbors, (n_lon, n_lat), self.method
      )

    out_template = _splat_out_template(
        f, patch, self.reduction_dims, lon_query, lat_query
    )
    return cx.cmap(_splat_to_grid, out_axes=out_template.dims)(
        f_u, lon_u, lat_u, w_u
    ).tag(self.target_grid)

  @overload
  def __call__(
      self,
      inputs: cx.Field,
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
      *,
      weights: cx.Field | None = None,
  ) -> cx.Field:
    ...

  @overload
  def __call__(
      self,
      inputs: dict[str, cx.Field],
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
      *,
      weights: cx.Field | None = None,
  ) -> dict[str, cx.Field]:
    ...

  def __call__(
      self,
      inputs: cx.Field | dict[str, cx.Field],
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
      *,
      weights: cx.Field | None = None,
  ) -> cx.Field | dict[str, cx.Field]:
    if isinstance(inputs, cx.Field):
      if lon_query is None or lat_query is None:
        raise ValueError(
            'lon_query and lat_query must be provided when inputs is a'
            ' cx.Field.'
        )
      return self.interpolate_field(
          inputs, lon_query, lat_query, weights=weights
      )

    inputs_copy = inputs.copy()
    lon_q = inputs_copy.pop(self.lon_query_key, None)
    lat_q = inputs_copy.pop(self.lat_query_key, None)
    if lon_query is None:
      lon_query = lon_q
    if lat_query is None:
      lat_query = lat_q
    if lon_query is None or lat_query is None:
      raise ValueError(
          f'Could not find {self.lon_query_key!r} and {self.lat_query_key!r} in'
          ' inputs and lon_query/lat_query were not provided explicitly.'
      )

    outputs = {
        k: self.interpolate_field(v, lon_query, lat_query, weights=weights)
        for k, v in inputs_copy.items()
    }
    if self.include_query_fields_in_output:
      outputs[self.lon_query_key] = lon_query
      outputs[self.lat_query_key] = lat_query
    return outputs


PatchToLonLatInterpolator = SwathToLonLatInterpolator


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class PatchToLocalPatchInterpolator:
  """Co-projects fields from any source PatchCoordinate onto a `LocalGridPatch`.

  The same scatter as `SwathToLonLatInterpolator`, onto a grid that is uniform
  in its own rotated frame:

  1. `patch_geometry.lon_lat_to_local_patch` rotates the footprint coordinates
     `(lon_query, lat_query)` into the target frame `(patch_x, patch_y)`
     centered at `(center_lon, center_lat)`, the inverse SO(3) rotation of
     `patch_geometry.local_patch_lon_lat`.
  2. Footprints more than half a cell outside the outermost target nodes are
     dropped, so that only footprints inside the target cells contribute.
  3. `_grid_neighbors` (`O(1)` lookup on the uniform nodes) and `_splat_2d`
     average the remaining footprints onto the target nodes.

  Attributes:
    target_patch: Target `coordinates.LocalGridPatch` to project onto.
    method: Projection method, either `'bilinear'` or `'nearest'`.
    reduction_dims: Optional tuple of source dimension names (e.g.
      `('satellite', 'patch_index')`) to composite together onto `target_patch`.
    azimuth_deg: Tangent-plane rotation angle in degrees of `target_patch`.
    skip_missing: If True, returns fields without a `PatchCoordinate` unchanged.
    return_coverage_mask: If True and called on a dict, adds a `'coverage_mask'`
      field (`1.0` where observed, `0.0` where unobserved) to the output dict.
    lon_query_key: Key used to extract source longitude field from a dict.
    lat_query_key: Key used to extract source latitude field from a dict.
  """

  target_patch: coordinates.LocalGridPatch
  method: Literal['bilinear', 'nearest'] = 'bilinear'
  reduction_dims: tuple[str, ...] = ()
  azimuth_deg: float = 0.0
  skip_missing: bool = False
  return_coverage_mask: bool = False
  lon_query_key: str = 'longitude'
  lat_query_key: str = 'latitude'

  def __post_init__(self):
    object.__setattr__(self, 'reduction_dims', tuple(self.reduction_dims))
    if self.method not in ('bilinear', 'nearest'):
      raise ValueError(
          f"method must be 'bilinear' or 'nearest', got {self.method=!r}."
      )

  def _interpolate_field_impl(
      self,
      f: cx.Field,
      lon_query: cx.Field,
      lat_query: cx.Field,
      center_lon: cx.Field,
      center_lat: cx.Field,
      *,
      weights: cx.Field | None = None,
      local_coords: tuple[cx.Field, cx.Field] | None = None,
  ) -> cx.Field:
    """Projects a single field onto `target_patch` using cached local coords."""
    try:
      src_patch = cx.coords.extract(f.coordinate, coordinates.PatchCoordinate)
    except ValueError:
      if self.skip_missing:
        return f
      raise
    lon_patch = cx.coords.extract(
        lon_query.coordinate, coordinates.PatchCoordinate
    )
    lat_patch = cx.coords.extract(
        lat_query.coordinate, coordinates.PatchCoordinate
    )
    if src_patch != lon_patch or src_patch != lat_patch:
      raise ValueError(
          'f, lon_query, and lat_query must share the same PatchCoordinate, got'
          f' {src_patch=}, {lon_patch=}, {lat_patch=}.'
      )

    if local_coords is None:
      xi_deg, eta_deg = patch_geometry.lon_lat_to_local_patch(
          lon_query,
          lat_query,
          center_lon,
          center_lat,
          azimuth_deg=self.azimuth_deg,
      )
    else:
      xi_deg, eta_deg = local_coords

    dims_to_reduce = (*self.reduction_dims, *src_patch.dims)
    f_u = f.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)
    xi_u = xi_deg.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)
    eta_u = eta_deg.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)
    if weights is None:
      ones = jnp.ones(src_patch.shape, dtype=jnp.float32)
      w_field = cx.field(ones, src_patch)
    else:
      w_field = weights
    w_bcast = w_field.broadcast_like(lon_query.coordinate)
    w_u = w_bcast.order_as(..., *dims_to_reduce).untag(*dims_to_reduce)

    x_nodes = jnp.asarray(self.target_patch.fields['patch_x'].data)
    y_nodes = jnp.asarray(self.target_patch.fields['patch_y'].data)
    nx, ny = self.target_patch.shape
    dx = self.target_patch.dx_deg
    dy = self.target_patch.dy_deg

    def _splat_to_local(
        f_vals: jax.Array,
        xi_vals: jax.Array,
        eta_vals: jax.Array,
        w_vals: jax.Array,
    ) -> jax.Array:
      xi = xi_vals.ravel()
      eta = eta_vals.ravel()
      neighbors = _grid_neighbors(
          xi, eta, x_nodes, y_nodes, x_step=dx, y_step=dy
      )
      # Keep footprints inside the target cells, i.e. within half a cell of the
      # outermost nodes; the lookup would clamp the others onto edge nodes.
      in_bounds = (
          (xi >= x_nodes[0] - 0.5 * dx)
          & (xi <= x_nodes[-1] + 0.5 * dx)
          & (eta >= y_nodes[0] - 0.5 * dy)
          & (eta <= y_nodes[-1] + 0.5 * dy)
      )
      neighbors = dataclasses.replace(
          neighbors, valid=neighbors.valid & in_bounds
      )
      return _splat_2d(
          f_vals.ravel(), w_vals.ravel(), neighbors, (nx, ny), self.method
      )

    # `xi_deg` carries the axes of the queries and of both patch centers.
    out_template = _splat_out_template(
        f, src_patch, self.reduction_dims, xi_deg
    )
    return cx.cmap(_splat_to_local, out_axes=out_template.dims)(
        f_u, xi_u, eta_u, w_u
    ).tag(self.target_patch)

  def interpolate_field(
      self,
      f: cx.Field,
      lon_query: cx.Field,
      lat_query: cx.Field,
      center_lon: cx.Field,
      center_lat: cx.Field,
      *,
      weights: cx.Field | None = None,
  ) -> cx.Field:
    """Projects `f` onto `self.target_patch` at `(center_lon, center_lat)`."""
    return self._interpolate_field_impl(
        f, lon_query, lat_query, center_lon, center_lat, weights=weights
    )

  def __call__(
      self,
      inputs: cx.Field | dict[str, cx.Field],
      center_lon: cx.Field,
      center_lat: cx.Field,
      lon_query: cx.Field | None = None,
      lat_query: cx.Field | None = None,
      *,
      weights: cx.Field | None = None,
  ) -> cx.Field | dict[str, cx.Field]:
    if isinstance(inputs, cx.Field):
      if lon_query is None or lat_query is None:
        raise ValueError(
            'lon_query and lat_query must be provided when inputs is a'
            ' cx.Field.'
        )
      return self.interpolate_field(
          inputs,
          lon_query,
          lat_query,
          center_lon,
          center_lat,
          weights=weights,
      )

    inputs_copy = inputs.copy()
    lon_q = inputs_copy.pop(self.lon_query_key, None)
    lat_q = inputs_copy.pop(self.lat_query_key, None)
    if lon_query is None:
      lon_query = lon_q
    if lat_query is None:
      lat_query = lat_q
    if lon_query is None or lat_query is None:
      raise ValueError(
          f'Could not find {self.lon_query_key!r} and {self.lat_query_key!r} in'
          ' inputs and lon_query/lat_query were not provided explicitly.'
      )

    local_coords = patch_geometry.lon_lat_to_local_patch(
        lon_query,
        lat_query,
        center_lon,
        center_lat,
        azimuth_deg=self.azimuth_deg,
    )
    outputs = {
        k: self._interpolate_field_impl(
            v,
            lon_query,
            lat_query,
            center_lon,
            center_lat,
            weights=weights,
            local_coords=local_coords,
        )
        for k, v in inputs_copy.items()
    }
    if self.return_coverage_mask:
      unit_footprint = cx.cmap(
          lambda lon, lat: jnp.where(
              jnp.isfinite(lon) & jnp.isfinite(lat), jnp.float32(1.0), jnp.nan
          )
      )(lon_query, lat_query)
      cov_splat = self._interpolate_field_impl(
          unit_footprint,
          lon_query,
          lat_query,
          center_lon,
          center_lat,
          weights=weights,
          local_coords=local_coords,
      )
      outputs['coverage_mask'] = cx.cmap(
          lambda a: jnp.isfinite(a).astype(jnp.float32)
      )(cov_splat)
    return outputs


SwathToLocalPatchInterpolator = PatchToLocalPatchInterpolator
