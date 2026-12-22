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
"""Defines objects that transform between nodal and modal grids."""

import dataclasses
import functools
from typing import Literal, overload

import coordax as cx
from dinosaur import spherical_harmonic
import jax
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import typing


SphericalHarmonicMethods = Literal['fast', 'real']
TruncationRules = Literal['linear', 'cubic']
FourierMethods = Literal['matmul', 'fft']
Grid = spherical_harmonic.Grid
FastSphericalHarmonics = spherical_harmonic.FastSphericalHarmonics
RealSphericalHarmonics = spherical_harmonic.RealSphericalHarmonics

# fmt: off
cubic_dino_grid_constructors = [
    Grid.T21, Grid.T31, Grid.T42, Grid.T85, Grid.T106, Grid.T119, Grid.T170,
    Grid.T213, Grid.T340, Grid.T425
]
linear_dino_grid_constructors = [
    Grid.TL31, Grid.TL47, Grid.TL63, Grid.TL95, Grid.TL127, Grid.TL159,
    Grid.TL179, Grid.TL255, Grid.TL639, Grid.TL1279
]
# fmt: on


def _equiangular_240x121_grid(**kwargs) -> Grid:
  """Constructs a dinosaur Grid for the 1.5° equiangular_with_poles grid.

  This grid has 240 longitude nodes, 121 latitude nodes (including poles), and
  resolves up to wavenumber 120 (linear truncation). It is used as extension to
  standard linear grids and is routinely used for evaluations.

  Args:
    **kwargs: Additional keyword arguments to pass to the Grid constructor.

  Returns:
    A dinosaur Grid object.
  """
  return Grid(
      longitude_wavenumbers=120,
      total_wavenumbers=121,
      longitude_nodes=240,
      latitude_nodes=121,
      latitude_spacing='equiangular_with_poles',
      **kwargs,
  )


def _equiangular_360x181_grid(**kwargs) -> Grid:
  """Constructs a dinosaur Grid for the 1° equiangular_with_poles grid.

  This grid has 360 longitude nodes, 181 latitude nodes (including poles), and
  resolves up to wavenumber 180 (linear truncation). Its modal representation
  has the same shape as that of `Grid.TL179`.

  Args:
    **kwargs: Additional keyword arguments to pass to the Grid constructor.

  Returns:
    A dinosaur Grid object.
  """
  return Grid(
      longitude_wavenumbers=180,
      total_wavenumbers=181,
      longitude_nodes=360,
      latitude_nodes=181,
      latitude_spacing='equiangular_with_poles',
      **kwargs,
  )


def _equiangular_1440x721_grid(**kwargs) -> Grid:
  """Constructs a dinosaur Grid for the 0.25° equiangular_with_poles grid.

  This grid has 1440 longitude nodes, 721 latitude nodes (including poles), and
  resolves up to wavenumber 720 (linear truncation).

  Args:
    **kwargs: Additional keyword arguments to pass to the Grid constructor.

  Returns:
    A dinosaur Grid object.
  """
  return Grid(
      longitude_wavenumbers=720,
      total_wavenumbers=721,
      longitude_nodes=1440,
      latitude_nodes=721,
      latitude_spacing='equiangular_with_poles',
      **kwargs,
  )


# Additional non-Gaussian linear grids.
equiangular_linear_dino_grid_constructors = [
    _equiangular_240x121_grid,
    _equiangular_360x181_grid,
    _equiangular_1440x721_grid,
]

# Cubic shape-to-cls dicts.
FAST_CUBIC_NODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=FastSphericalHarmonics).nodal_shape: grid
    for grid in cubic_dino_grid_constructors
}
REAL_CUBIC_NODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=RealSphericalHarmonics).nodal_shape: grid
    for grid in cubic_dino_grid_constructors
}
FAST_CUBIC_MODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=FastSphericalHarmonics).modal_shape: grid
    for grid in cubic_dino_grid_constructors
}
REAL_CUBIC_MODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=RealSphericalHarmonics).modal_shape: grid
    for grid in cubic_dino_grid_constructors
}
# Linear shape-to-cls dicts. Standard grids are listed last, so that they take
# precedence over equiangular grids with the same shape (the modal shapes of
# `Grid.TL179` and `_equiangular_360x181_grid` coincide).
_all_linear_constructors = (
    equiangular_linear_dino_grid_constructors + linear_dino_grid_constructors
)
FAST_LINEAR_NODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=FastSphericalHarmonics).nodal_shape: grid
    for grid in _all_linear_constructors
}
REAL_LINEAR_NODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=RealSphericalHarmonics).nodal_shape: grid
    for grid in _all_linear_constructors
}
FAST_LINEAR_MODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=FastSphericalHarmonics).modal_shape: grid
    for grid in _all_linear_constructors
}
REAL_LINEAR_MODAL_SHAPE_TO_GRID = {
    grid(spherical_harmonics_impl=RealSphericalHarmonics).modal_shape: grid
    for grid in _all_linear_constructors
}
NODAL_SHAPE_TO_GRID = {
    'fast': {
        'linear': FAST_LINEAR_NODAL_SHAPE_TO_GRID,
        'cubic': FAST_CUBIC_NODAL_SHAPE_TO_GRID,
    },
    'real': {
        'linear': REAL_LINEAR_NODAL_SHAPE_TO_GRID,
        'cubic': REAL_CUBIC_NODAL_SHAPE_TO_GRID,
    },
}
MODAL_SHAPE_TO_GRID = {
    'fast': {
        'linear': FAST_LINEAR_MODAL_SHAPE_TO_GRID,
        'cubic': FAST_CUBIC_MODAL_SHAPE_TO_GRID,
    },
    'real': {
        'linear': REAL_LINEAR_MODAL_SHAPE_TO_GRID,
        'cubic': REAL_CUBIC_MODAL_SHAPE_TO_GRID,
    },
}


def _validate_fourier_method(
    fourier_method: FourierMethods | None,
    spherical_harmonics_method: SphericalHarmonicMethods,
) -> None:
  """Raises if `fourier_method` is not an option of the spherical harmonics."""
  if fourier_method is None:
    return
  if fourier_method not in ('matmul', 'fft'):
    raise ValueError(
        f"fourier_method must be 'matmul', 'fft' or None, got"
        f' {fourier_method!r}.'
    )
  if spherical_harmonics_method != 'fast':
    raise ValueError(
        "fourier_method is an option of the 'fast' spherical harmonics, got"
        f' {fourier_method=} with {spherical_harmonics_method=}.'
    )


@functools.cache
def _spherical_harmonics_impl(
    spherical_harmonics_method: SphericalHarmonicMethods,
    fourier_method: FourierMethods | None,
) -> spherical_harmonic.SphericalHarmonicsImpl:
  """Returns the implementation of a method, with `fourier_method` if set.

  Cached so that equal arguments give the same object: a `functools.partial`
  compares by identity, and dinosaur grids compare their implementations.
  """
  impl = coordinates.SPHERICAL_HARMONICS_METHODS[spherical_harmonics_method]
  if fourier_method is None:
    return impl
  return functools.partial(impl, fourier_method=fourier_method)


@dataclasses.dataclass(frozen=True)
class FixedYlmMapping:
  """Fixed spherical harmonic transform specified by grids.

  Attributes:
    lon_lat_grid: The nodal (lon-lat) grid.
    ylm_grid: The modal (spherical harmonic) grid.
    mesh: The parallelism mesh used for sharding.
    partition_schema_key: The key specifying the partition schema in the mesh.
    level_key: The dimension name to be used as levels in dinosaur mesh.
    longitude_key: The dimension name to be used as longitudes in dinosaur mesh.
    latitude_key: The dimension name to be used as latitudes in dinosaur mesh.
    radius: The radius of the sphere.
    basis_as_jax_arrays: controls whether the Fourier / Legendre basis matrices
      are stored as ``jax.Array`` (de-duplicated by identity in ``jnp.einsum``)
      or as numpy arrays (eligible for XLA constant-folding). ``None`` (default)
      defers to the subclass default (numpy). Since a ``FixedYlmMapping`` caches
      its ``dinosaur_grid``, setting this to ``True`` is safe: the basis is
      allocated once and shared across all transform operations.
    fourier_method: how the 'fast' spherical harmonics compute their Fourier
      transforms: ``'matmul'`` by an explicit matrix product, or ``'fft'``.
      ``None`` (default) defers to dinosaur's choice, which is ``'fft'`` on GPU
      when ``dinosaur_spmd_mesh`` is ``None`` and ``'matmul'`` otherwise. XLA
      cannot partition an FFT over the devices of a mesh, so pass ``'matmul'``
      to transform arrays whose other dimensions, such as batch or ensemble,
      are sharded. Only for ``ylm_grid.spherical_harmonics_method == 'fast'``.
  """

  lon_lat_grid: coordinates.LonLatGrid
  ylm_grid: coordinates.SphericalHarmonicGrid
  mesh: parallelism.Mesh = dataclasses.field(
      default_factory=parallelism.default_mesh
  )
  partition_schema_key: parallelism.Schema | None = None
  level_key: str = 'level'
  longitude_key: str = 'longitude'
  latitude_key: str = 'latitude'
  radius: float = 1.0
  basis_as_jax_arrays: bool | None = None
  fourier_method: FourierMethods | None = None

  def __post_init__(self):
    _validate_fourier_method(
        self.fourier_method, self.ylm_grid.spherical_harmonics_method
    )

  @property
  def dinosaur_spmd_mesh(self) -> jax.sharding.Mesh | None:
    """Returns the SPMD mesh transformed to Dinosaur convention."""
    dims_to_axes = {
        self.level_key: 'z',
        self.longitude_key: 'x',
        self.latitude_key: 'y',
    }
    return self.mesh.rearrange_spmd_mesh(
        self.partition_schema_key, dims_to_axes
    )

  @functools.cached_property
  def dinosaur_grid(self) -> spherical_harmonic.Grid:
    """Returns the underlying `dinosaur.spherical_harmonic.Grid`."""
    method = _spherical_harmonics_impl(
        self.ylm_grid.spherical_harmonics_method, self.fourier_method
    )
    grid = spherical_harmonic.Grid(
        longitude_wavenumbers=self.ylm_grid.longitude_wavenumbers,
        total_wavenumbers=self.ylm_grid.total_wavenumbers,
        longitude_nodes=self.lon_lat_grid.longitude_nodes,
        latitude_nodes=self.lon_lat_grid.latitude_nodes,
        longitude_offset=self.lon_lat_grid.longitude_offset,
        latitude_spacing=self.lon_lat_grid.latitude_spacing,
        radius=self.radius,
        spherical_harmonics_impl=method,
        spmd_mesh=self.dinosaur_spmd_mesh,
        basis_as_jax_arrays=self.basis_as_jax_arrays,
    )
    if (
        self.lon_lat_grid.lon_lat_padding != grid.nodal_padding
        or self.ylm_grid.wavenumber_padding != grid.modal_padding
    ):
      raise ValueError(
          'Grid padding does not match padding required by'
          f' (mesh, partition_schema_key={self.partition_schema_key!r}):'
          f' got {self.lon_lat_grid.lon_lat_padding=} (expected'
          f' {grid.nodal_padding}) and'
          f' {self.ylm_grid.wavenumber_padding=} (expected'
          f' {grid.modal_padding}). Pass the same `mesh` and'
          ' `partition_schema_key` when constructing `lon_lat_grid` and'
          ' `ylm_grid`.'
      )
    return grid

  def to_modal_array(self, x: typing.Array) -> typing.Array:
    """Converts a nodal array to a modal array."""
    return self.dinosaur_grid.to_modal(x)

  def to_nodal_array(self, x: typing.Array) -> typing.Array:
    """Converts a modal array to a nodal array."""
    return self.dinosaur_grid.to_nodal(x)

  @overload
  def to_modal(self, x: cx.Field) -> cx.Field:
    ...

  @overload
  def to_modal(self, x: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def to_modal(
      self, x: cx.Field | dict[str, cx.Field]
  ) -> cx.Field | dict[str, cx.Field]:
    """Converts a nodal field(s) to a modal field(s)."""
    if isinstance(x, dict):
      return {k: self.to_modal(v) for k, v in x.items()}
    to_modal_fn = self.mesh.cpmap(
        self.to_modal_array, self.partition_schema_key
    )
    modal = to_modal_fn(x.untag(self.lon_lat_grid))
    return modal.tag(self.ylm_grid)

  @overload
  def to_nodal(self, x: cx.Field) -> cx.Field:
    ...

  @overload
  def to_nodal(self, x: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def to_nodal(
      self, x: cx.Field | dict[str, cx.Field]
  ) -> cx.Field | dict[str, cx.Field]:
    """Converts a modal field(s) to a nodal field(s)."""
    if isinstance(x, dict):
      return {k: self.to_nodal(v) for k, v in x.items()}
    to_nodal_fn = self.mesh.cpmap(
        self.to_nodal_array, self.partition_schema_key
    )
    nodal = to_nodal_fn(x.untag(self.ylm_grid))
    return nodal.tag(self.lon_lat_grid)

  def cos_lat(self, x: cx.Field) -> cx.Field:
    """Returns the cos(lat) values verified to be present in `x`."""
    if not all(ax in x.axes.values() for ax in self.lon_lat_grid.axes):
      raise ValueError(f'{self.lon_lat_grid=} was not found on {x=}')
    return self.lon_lat_grid.cos_lat

  def laplacian(self, x: cx.Field) -> cx.Field:
    """Returns the Laplacian of `x`."""
    laplacian_fn = self.mesh.cpmap(
        self.dinosaur_grid.laplacian, self.partition_schema_key
    )
    y = laplacian_fn(x.untag(self.ylm_grid))
    return y.tag(self.ylm_grid)

  def inverse_laplacian(self, x: cx.Field) -> cx.Field:
    """Returns the inverse Laplacian of `x`."""
    inv_laplacian_fn = self.mesh.cpmap(
        self.dinosaur_grid.inverse_laplacian, self.partition_schema_key
    )
    return inv_laplacian_fn(x.untag(self.ylm_grid)).tag(self.ylm_grid)

  def d_dlon(self, x: cx.Field) -> cx.Field:
    """Returns the longitudinal derivative of `x`."""
    d_dlon_fn = self.mesh.cpmap(
        self.dinosaur_grid.d_dlon, self.partition_schema_key
    )
    result = d_dlon_fn(x.untag(self.ylm_grid))
    return result.tag(self.ylm_grid)

  def cos_lat_d_dlat(self, x: cx.Field) -> cx.Field:
    """Returns the cos(lat)-weighted latitudinal derivative of `x`."""
    cos_lat_d_dlat_fn = self.mesh.cpmap(
        self.dinosaur_grid.cos_lat_d_dlat, self.partition_schema_key
    )
    y = cos_lat_d_dlat_fn(x.untag(self.ylm_grid))
    return y.tag(self.ylm_grid)

  def sec_lat_d_dlat_cos2(self, x: cx.Field) -> cx.Field:
    """Returns `secθ ∂/∂θ(cos²θ x)`."""
    sec_lat_fn = self.mesh.cpmap(
        self.dinosaur_grid.sec_lat_d_dlat_cos2, self.partition_schema_key
    )
    y = sec_lat_fn(x.untag(self.ylm_grid))
    return y.tag(self.ylm_grid)

  def clip_wavenumbers(self, x: cx.Field, n: int = 1) -> cx.Field:
    """Zeros out the highest `n` total wavenumbers."""
    return self.ylm_grid.clip_wavenumbers(x, n)

  def cos_lat_grad(
      self, x: cx.Field, clip: bool = True
  ) -> tuple[cx.Field, cx.Field]:
    """Returns the cos(lat) gradient of `x`."""
    grad_fn = lambda x: self.dinosaur_grid.cos_lat_grad(x, clip=clip)
    u, v = self.mesh.cpmap(grad_fn, self.partition_schema_key)(
        x.untag(self.ylm_grid)
    )
    return u.tag(self.ylm_grid), v.tag(self.ylm_grid)

  def k_cross(self, u: cx.Field, v: cx.Field) -> tuple[cx.Field, cx.Field]:
    """Returns the k-cross of `(u, v)`."""
    k_cross_fn = lambda u, v: self.dinosaur_grid.k_cross((u, v))
    out_u, out_v = self.mesh.cpmap(k_cross_fn, self.partition_schema_key)(
        *cx.untag((u, v), self.ylm_grid)
    )
    return out_u.tag(self.ylm_grid), out_v.tag(self.ylm_grid)

  def div_cos_lat(
      self, u: cx.Field, v: cx.Field, clip: bool = True
  ) -> cx.Field:
    """Returns the cos(lat)-weighted divergence of `(u, v)`."""
    div_fn = lambda u, v: self.dinosaur_grid.div_cos_lat((u, v), clip=clip)
    result = self.mesh.cpmap(div_fn, self.partition_schema_key)(
        *cx.untag((u, v), self.ylm_grid)
    )
    return result.tag(self.ylm_grid)

  def curl_cos_lat(
      self, u: cx.Field, v: cx.Field, clip: bool = True
  ) -> cx.Field:
    """Returns the cos(lat)-weighted curl of `(u, v)`."""
    curl_fn = lambda u, v: self.dinosaur_grid.curl_cos_lat((u, v), clip=clip)
    result = self.mesh.cpmap(curl_fn, self.partition_schema_key)(
        *cx.untag((u, v), self.ylm_grid)
    )
    return result.tag(self.ylm_grid)

  def integrate(self, x: cx.Field) -> cx.Field:
    """Returns the integral of `x` over the sphere."""
    integrate_fn = self.mesh.cpmap(
        self.dinosaur_grid.integrate, self.partition_schema_key
    )
    return integrate_fn(x.untag(self.lon_lat_grid))


@dataclasses.dataclass(frozen=True, kw_only=True)
class YlmMapper:
  """Family of spherical harmonic transforms specified by truncation rule.

  This class provides a default way of specifying a collection of spherical
  harmonics transforms specified by a truncation rule, spherical harmonic
  implementation method and relevant parallelism mesh needed to infer paddding.

  Attributes:
    truncation_rule: The truncation rule used to match nodal and modal grids.
    spherical_harmonics_method: Name of the spherical harmonics representations
      implementation. Must be one of `fast` or `real`.
    partition_schema_key: The key specifying the partition schema in the mesh.
    mesh: The parallelism mesh used for sharding.
    level_key: The dimension name to be used as levels in dinosaur mesh.
    longitude_key: The dimension name to be used as longitudes in dinosaur mesh.
    latitude_key: The dimension name to be used as latitudes in dinosaur mesh.
    radius: The radius of the sphere.
    basis_as_jax_arrays: controls whether the Fourier / Legendre basis matrices
      are stored as ``jax.Array`` or as numpy arrays. Passed through to
      ``FixedYlmMapping`` instances created by this mapper. See
      ``FixedYlmMapping.basis_as_jax_arrays`` for details.
    fourier_method: how the 'fast' spherical harmonics compute their Fourier
      transforms, ``'matmul'`` or ``'fft'``. Passed through to
      ``FixedYlmMapping`` instances created by this mapper. See
      ``FixedYlmMapping.fourier_method`` for details.
  """

  truncation_rule: TruncationRules = 'cubic'
  spherical_harmonics_method: SphericalHarmonicMethods = 'fast'
  partition_schema_key: parallelism.Schema | None = None
  mesh: parallelism.Mesh = dataclasses.field(
      default_factory=parallelism.default_mesh
  )
  level_key: str = 'level'
  longitude_key: str = 'longitude'
  latitude_key: str = 'latitude'
  radius: float = 1.0
  basis_as_jax_arrays: bool | None = None
  fourier_method: FourierMethods | None = None

  def __post_init__(self):
    _validate_fourier_method(
        self.fourier_method, self.spherical_harmonics_method
    )

  @property
  def dinosaur_spmd_mesh(self) -> jax.sharding.Mesh | None:
    """Returns the SPMD mesh transformed to Dinosaur convention."""
    dims_to_axes = {
        self.level_key: 'z',
        self.longitude_key: 'x',
        self.latitude_key: 'y',
    }
    return self.mesh.rearrange_spmd_mesh(
        self.partition_schema_key, dims_to_axes
    )

  @functools.lru_cache(maxsize=32)
  def dinosaur_grid(
      self,
      grid: coordinates.LonLatGrid | coordinates.SphericalHarmonicGrid,
  ) -> spherical_harmonic.Grid:
    """Returns a dinosaur grid for `coord` based on the truncation rule."""
    dino_mesh = self.dinosaur_spmd_mesh
    if isinstance(grid, coordinates.LonLatGrid):
      shape = tuple(s - p for s, p in zip(grid.shape, grid.lon_lat_padding))
      constructors = NODAL_SHAPE_TO_GRID[self.spherical_harmonics_method]
      grid_constructor = constructors[self.truncation_rule][shape]
    elif isinstance(grid, coordinates.SphericalHarmonicGrid):
      shape = tuple(s - p for s, p in zip(grid.shape, grid.wavenumber_padding))
      constructors = MODAL_SHAPE_TO_GRID[self.spherical_harmonics_method]
      grid_constructor = constructors[self.truncation_rule][shape]  # pyrefly: ignore[bad-index]
    else:
      raise ValueError(
          f'Unsupported {type(grid)=}, expected LonLatGrid or'
          ' SphericalHarmonicGrid.'
      )
    method = coordinates.SPHERICAL_HARMONICS_METHODS[
        self.spherical_harmonics_method
    ]
    return grid_constructor(
        spmd_mesh=dino_mesh, spherical_harmonics_impl=method
    )

  def modal_grid(
      self, grid: coordinates.LonLatGrid
  ) -> coordinates.SphericalHarmonicGrid:
    dino_grid = self.dinosaur_grid(grid)
    return coordinates.SphericalHarmonicGrid.from_dinosaur_grid(dino_grid)

  def nodal_grid(
      self, ylm_grid: coordinates.SphericalHarmonicGrid
  ) -> coordinates.LonLatGrid:
    dino_grid = self.dinosaur_grid(ylm_grid)
    return coordinates.LonLatGrid.from_dinosaur_grid(dino_grid)

  @functools.lru_cache(maxsize=32)
  def ylm_map(
      self, grid: coordinates.SphericalHarmonicGrid | coordinates.LonLatGrid
  ) -> FixedYlmMapping:
    if isinstance(grid, coordinates.SphericalHarmonicGrid):
      ylm_grid = grid
      nodal_grid = self.nodal_grid(ylm_grid)
    elif isinstance(grid, coordinates.LonLatGrid):
      nodal_grid = grid
      ylm_grid = self.modal_grid(grid)
    else:
      raise ValueError(f'Unsupported {type(grid)=}')
    return FixedYlmMapping(
        nodal_grid,
        ylm_grid,
        mesh=self.mesh,
        partition_schema_key=self.partition_schema_key,
        level_key=self.level_key,
        longitude_key=self.longitude_key,
        latitude_key=self.latitude_key,
        radius=self.radius,
        basis_as_jax_arrays=self.basis_as_jax_arrays,
        fourier_method=self.fourier_method,
    )

  @overload
  def to_modal(self, x: cx.Field) -> cx.Field:
    ...

  @overload
  def to_modal(self, x: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def to_modal(
      self, x: cx.Field | dict[str, cx.Field]
  ) -> cx.Field | dict[str, cx.Field]:
    """Converts `x` to a modal coordinates."""
    if isinstance(x, dict):
      return {k: self.to_modal(v) for k, v in x.items()}

    return self.ylm_map(self._extract_nodal_grid(x)).to_modal(x)

  @overload
  def to_nodal(self, x: cx.Field) -> cx.Field:
    ...

  @overload
  def to_nodal(self, x: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def to_nodal(
      self, x: cx.Field | dict[str, cx.Field]
  ) -> cx.Field | dict[str, cx.Field]:
    """Converts `x` to a nodal coordinates."""
    if isinstance(x, dict):
      return {k: self.to_nodal(v) for k, v in x.items()}

    return self.ylm_map(self._extract_modal_grid(x)).to_nodal(x)

  def _extract_nodal_grid(self, x: cx.Field) -> coordinates.LonLatGrid:
    """Returns LonLatGrid from coordinates of `x`."""
    if 'longitude' in x.axes and 'latitude' in x.axes:
      grid = cx.coords.compose(x.axes['longitude'], x.axes['latitude'])
      assert isinstance(grid, coordinates.LonLatGrid)
      return grid
    else:
      raise ValueError(f'No LonLatGrid in {x.axes=}')

  def _extract_modal_grid(
      self, x: cx.Field
  ) -> coordinates.SphericalHarmonicGrid:
    """Returns SphericalHarmonicGrid from coordinates of `x`."""
    if 'longitude_wavenumber' in x.axes and 'total_wavenumber' in x.axes:
      grid = cx.coords.compose(
          x.axes['longitude_wavenumber'], x.axes['total_wavenumber']
      )
      assert isinstance(grid, coordinates.SphericalHarmonicGrid)
      return grid
    else:
      raise ValueError(f'No SphericalHarmonicGrid in {x.axes=}')

  def cos_lat(self, x: cx.Field) -> cx.Field:
    """Returns the cos(lat) values verified to be present in `x`."""
    return self._extract_nodal_grid(x).cos_lat

  def laplacian(self, x: cx.Field) -> cx.Field:
    """Returns the Laplacian of `x`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.laplacian(x)

  def inverse_laplacian(self, x: cx.Field) -> cx.Field:
    """Returns the inverse Laplacian of `x`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.inverse_laplacian(x)

  def d_dlon(self, x: cx.Field) -> cx.Field:
    """Returns the longitudinal derivative of `x`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.d_dlon(x)

  def cos_lat_d_dlat(self, x: cx.Field) -> cx.Field:
    """Returns the cos(lat)-weighted latitudinal derivative of `x`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.cos_lat_d_dlat(x)

  def sec_lat_d_dlat_cos2(self, x: cx.Field) -> cx.Field:
    """Returns `secθ ∂/∂θ(cos²θ x)`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.sec_lat_d_dlat_cos2(x)

  def clip_wavenumbers(self, x: cx.Field, n: int = 1) -> cx.Field:
    """Zeros out the highest `n` total wavenumbers."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.clip_wavenumbers(x, n)

  def cos_lat_grad(
      self, x: cx.Field, clip: bool = True
  ) -> tuple[cx.Field, cx.Field]:
    """Returns the cos(lat) gradient of `x`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(x))
    return ylm_mapping.cos_lat_grad(x, clip=clip)

  def k_cross(self, u: cx.Field, v: cx.Field) -> tuple[cx.Field, cx.Field]:
    """Returns the k-cross of `(u, v)`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(u))
    return ylm_mapping.k_cross(u, v)

  def div_cos_lat(
      self, u: cx.Field, v: cx.Field, clip: bool = True
  ) -> cx.Field:
    """Returns the cos(lat)-weighted divergence of `(u, v)`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(u))
    return ylm_mapping.div_cos_lat(u, v, clip=clip)

  def curl_cos_lat(
      self, u: cx.Field, v: cx.Field, clip: bool = True
  ) -> cx.Field:
    """Returns the cos(lat)-weighted curl of `(u, v)`."""
    ylm_mapping = self.ylm_map(self._extract_modal_grid(u))
    return ylm_mapping.curl_cos_lat(u, v, clip=clip)

  def integrate(self, x: cx.Field) -> cx.Field:
    """Returns the integral of `x` over the sphere."""
    ylm_mapping = self.ylm_map(self._extract_nodal_grid(x))
    return ylm_mapping.integrate(x)


@jax.named_call
def get_cos_lat_vector(
    vorticity: cx.Field,
    divergence: cx.Field,
    ylm_map: FixedYlmMapping | YlmMapper,
    clip: bool = True,
) -> tuple[cx.Field, cx.Field]:
  """Computes `v cosθ`, where θ denotes latitude."""
  stream_function = ylm_map.inverse_laplacian(vorticity)
  velocity_potential = ylm_map.inverse_laplacian(divergence)
  return tuple(
      x + y
      for x, y in zip(
          ylm_map.cos_lat_grad(velocity_potential, clip=clip),
          ylm_map.k_cross(*ylm_map.cos_lat_grad(stream_function, clip=clip)),
      )
  )


@functools.partial(jax.jit, static_argnames=('ylm_map', 'clip'))
def uv_nodal_to_vor_div_modal(
    u_nodal: cx.Field,
    v_nodal: cx.Field,
    ylm_map: FixedYlmMapping | YlmMapper,
    clip: bool = True,
) -> tuple[cx.Field, cx.Field]:
  """Converts nodal `u, v` vectors to a modal `vort, div` representation."""
  u_over_cos_lat = ylm_map.to_modal(u_nodal / ylm_map.cos_lat(u_nodal))
  v_over_cos_lat = ylm_map.to_modal(v_nodal / ylm_map.cos_lat(v_nodal))
  vorticity = ylm_map.curl_cos_lat(u_over_cos_lat, v_over_cos_lat, clip=clip)
  divergence = ylm_map.div_cos_lat(u_over_cos_lat, v_over_cos_lat, clip=clip)
  return vorticity, divergence


@functools.partial(jax.jit, static_argnames=('ylm_map', 'clip'))
def vor_div_to_uv_nodal(
    vorticity: cx.Field,
    divergence: cx.Field,
    ylm_map: FixedYlmMapping | YlmMapper,
    clip: bool = True,
) -> tuple[cx.Field, cx.Field]:
  """Converts modal `vorticity, divergence` to a nodal `u, v` representation."""
  u_cos_lat, v_cos_lat = get_cos_lat_vector(
      vorticity, divergence, ylm_map, clip=clip
  )
  u_cos_lat = ylm_map.to_nodal(u_cos_lat)
  v_cos_lat = ylm_map.to_nodal(v_cos_lat)
  return (
      u_cos_lat / ylm_map.cos_lat(u_cos_lat),
      v_cos_lat / ylm_map.cos_lat(v_cos_lat),
  )
