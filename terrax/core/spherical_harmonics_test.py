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

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
from dinosaur import spherical_harmonic
import jax
from jax import config  # pylint: disable=g-importing-member
import numpy as np
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import spherical_harmonics
from terrax.core import typing


def _primitives(jaxpr) -> set[str]:
  """Returns the names of the primitives of `jaxpr` and its sub-programs."""
  names = set()
  for eqn in jaxpr.eqns:
    names.add(eqn.primitive.name)
    for param in eqn.params.values():
      for sub in param if isinstance(param, (tuple, list)) else (param,):
        # Sub-programs are closed or open, depending on the primitive.
        sub = getattr(sub, 'jaxpr', sub)
        if hasattr(sub, 'eqns'):
          names |= _primitives(sub)
  return names


class SphericalTransformsTest(parameterized.TestCase):
  """Tests FixedYlmMapping methods."""

  @parameterized.parameters(
      dict(
          modal_input_array=np.arange(44 * 23).reshape((44, 23)),
          ylm_grid=coordinates.SphericalHarmonicGrid.T21(),
          lon_lat_grid=coordinates.LonLatGrid.T21(),
      ),
      dict(
          modal_input_array=np.arange(128 * 65).reshape((128, 65)),
          ylm_grid=coordinates.SphericalHarmonicGrid.TL63(),
          lon_lat_grid=coordinates.LonLatGrid.TL63(),
      ),
      dict(
          modal_input_array=np.arange(128 * 65).reshape((128, 65)),
          ylm_grid=coordinates.SphericalHarmonicGrid.TL63(
              spherical_harmonics_method='fast'
          ),
          lon_lat_grid=coordinates.LonLatGrid.TL63(),
      ),
  )
  def test_array_transforms(
      self,
      modal_input_array: typing.Array,
      ylm_grid: coordinates.SphericalHarmonicGrid,
      lon_lat_grid: coordinates.LonLatGrid,
  ):
    """Tests that FixedYlmMapping is equivalent to dinosaur."""
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=lon_lat_grid,
        ylm_grid=ylm_grid,
    )
    method = coordinates.SPHERICAL_HARMONICS_METHODS[
        ylm_grid.spherical_harmonics_method
    ]
    dinosaur_grid = spherical_harmonic.Grid(
        longitude_wavenumbers=ylm_grid.longitude_wavenumbers,
        total_wavenumbers=ylm_grid.total_wavenumbers,
        longitude_nodes=lon_lat_grid.longitude_nodes,
        latitude_nodes=lon_lat_grid.latitude_nodes,
        longitude_offset=lon_lat_grid.longitude_offset,
        latitude_spacing=lon_lat_grid.latitude_spacing,
        radius=1.0,
        spherical_harmonics_impl=method,
        spmd_mesh=None,
    )
    nodal_array = ylm_map.to_nodal_array(modal_input_array)
    expected_nodal_array = dinosaur_grid.to_nodal(modal_input_array)
    np.testing.assert_allclose(nodal_array, expected_nodal_array)
    # back to modal transform.
    modal_array = ylm_map.to_modal_array(nodal_array)
    expected_modal_array = dinosaur_grid.to_modal(expected_nodal_array)
    np.testing.assert_allclose(modal_array, expected_modal_array)

  def test_require_mesh(self):
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    lon_lat_grid = coordinates.LonLatGrid.T21()

    with self.subTest('outside_context'):
      ylm_map = spherical_harmonics.FixedYlmMapping(lon_lat_grid, ylm_grid)
      self.assertIsInstance(ylm_map.mesh, parallelism.Mesh)
      ylm_mapper = spherical_harmonics.YlmMapper()
      self.assertIsInstance(ylm_mapper.mesh, parallelism.Mesh)

    with self.subTest('inside_context_raises'):
      with parallelism.require_mesh:
        with self.assertRaisesRegex(ValueError, 'Implicit instantiation'):
          spherical_harmonics.FixedYlmMapping(lon_lat_grid, ylm_grid)
        with self.assertRaisesRegex(ValueError, 'Implicit instantiation'):
          spherical_harmonics.YlmMapper()

    with self.subTest('inside_context_explicit_ok'):
      mesh = parallelism.default_mesh()
      with parallelism.require_mesh:
        ylm_map = spherical_harmonics.FixedYlmMapping(
            lon_lat_grid, ylm_grid, mesh=mesh
        )
        self.assertIsInstance(ylm_map.mesh, parallelism.Mesh)
        ylm_mapper = spherical_harmonics.YlmMapper(mesh=mesh)
        self.assertIsInstance(ylm_mapper.mesh, parallelism.Mesh)

  def test_fixed_ylm_mapping_with_padding(self):
    spmd_mesh = jax.sharding.Mesh(
        devices=np.array(jax.devices()).reshape((2, 2, 2)),
        axis_names=['z', 'x', 'y'],
    )
    mesh = parallelism.Mesh(
        spmd_mesh=spmd_mesh,
        field_partitions={
            'spatial': {
                'longitude': 'x',
                'latitude': 'y',
                'longitude_wavenumber': 'x',
                'total_wavenumber': 'y',
                'level': 'z',
            }
        },
    )
    lon_lat_grid = coordinates.LonLatGrid.T21(
        mesh=mesh, partition_schema_key='spatial'
    )
    ylm_grid = coordinates.SphericalHarmonicGrid.T21(
        mesh=mesh, partition_schema_key='spatial'
    )
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid, ylm_grid, mesh=mesh, partition_schema_key='spatial'
    )
    f = cx.field(np.ones(lon_lat_grid.shape), lon_lat_grid)
    modal_f = ylm_map.to_modal(f)
    self.assertEqual(cx.get_coordinate(modal_f), ylm_grid)
    self.assertEqual(cx.get_coordinate(ylm_map.to_nodal(modal_f)), lon_lat_grid)

    with self.assertRaisesRegex(ValueError, 'Grid padding does not match'):
      _ = spherical_harmonics.FixedYlmMapping(
          lon_lat_grid,
          coordinates.SphericalHarmonicGrid.T21(),
          mesh=mesh,
          partition_schema_key='spatial',
      ).dinosaur_grid

  @parameterized.parameters(
      dict(
          f=cx.field(np.ones((64, 32)), coordinates.LonLatGrid.T21()),
          truncation_rule='cubic',
          spherical_harmonics_method='fast',
          expected_modal_shape=(44, 23),
          expected_nodal_shape=(64, 32),
      ),
      dict(
          f=cx.field(np.ones((64, 32)), coordinates.LonLatGrid.T21()),
          truncation_rule='linear',
          spherical_harmonics_method='fast',
          expected_modal_shape=(64, 33),
          expected_nodal_shape=(64, 32),
      ),
      dict(
          f=cx.field(np.ones((64, 32)), coordinates.LonLatGrid.T21()),
          truncation_rule='linear',
          spherical_harmonics_method='real',
          expected_modal_shape=(63, 33),
          expected_nodal_shape=(64, 32),
      ),
  )
  def test_ylm_mapper(
      self,
      f: cx.Field,
      truncation_rule: spherical_harmonics.TruncationRules,
      spherical_harmonics_method: spherical_harmonics.SphericalHarmonicMethods,
      expected_modal_shape: tuple[int, ...],
      expected_nodal_shape: tuple[int, ...],
  ):
    ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule=truncation_rule,
        spherical_harmonics_method=spherical_harmonics_method,
    )
    modal = ylm_mapper.to_modal(f)
    nodal = ylm_mapper.to_nodal(modal)
    self.assertEqual(modal.shape, expected_modal_shape)
    self.assertEqual(nodal.shape, expected_nodal_shape)

  def test_ylm_mapper_with_padding(self):
    spmd_mesh = jax.sharding.Mesh(
        devices=np.array(jax.devices()).reshape((2, 2, 2)),
        axis_names=['z', 'x', 'y'],
    )
    field_partitions = {
        'spatial': {
            'longitude': 'x',
            'longitude_wavenumber': 'x',
            'total_wavenumber': 'y',
            'latitude': 'y',
            'level': 'z',
        }
    }
    mesh = parallelism.Mesh(spmd_mesh, field_partitions=field_partitions)
    with self.subTest('cubic_truncation'):
      with parallelism.require_mesh:
        ylm_mapper = spherical_harmonics.YlmMapper(
            truncation_rule='cubic',
            partition_schema_key='spatial',
            mesh=mesh,
        )
        grid = coordinates.LonLatGrid.T21(
            mesh=mesh, partition_schema_key='spatial'
        )
        f = cx.field(np.ones(grid.shape), grid)
        modal_f = ylm_mapper.to_modal(f)
        restored_nodal_f = ylm_mapper.to_nodal(modal_f)
        expected_modal_grid = coordinates.SphericalHarmonicGrid.T21(
            mesh=mesh, partition_schema_key='spatial'
        )
        self.assertEqual(cx.get_coordinate(modal_f), expected_modal_grid)
        self.assertEqual(cx.get_coordinate(restored_nodal_f), grid)

    with self.subTest('linear_truncation'):
      with parallelism.require_mesh:
        ylm_mapper = spherical_harmonics.YlmMapper(
            truncation_rule='linear',
            partition_schema_key='spatial',
            mesh=mesh,
        )
        grid = coordinates.LonLatGrid.T21(
            mesh=mesh, partition_schema_key='spatial'
        )
        f = cx.field(np.ones(grid.shape), grid)
        modal_f = ylm_mapper.to_modal(f)
        restored_nodal_f = ylm_mapper.to_nodal(modal_f)
        expected_modal_grid = coordinates.SphericalHarmonicGrid.TL31(
            mesh=mesh, partition_schema_key='spatial'
        )
        self.assertEqual(cx.get_coordinate(modal_f), expected_modal_grid)
        self.assertEqual(cx.get_coordinate(restored_nodal_f), grid)


class GeometryMethodsTest(chex.TestCase):
  """Tests other geometric transforms on FixedYlmMapping and YlmMapper."""

  def setUp(self):
    super().setUp()
    self.lon_lat_grid = coordinates.LonLatGrid.T21()
    self.ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    spherical_harmonics_impl = spherical_harmonic.FastSphericalHarmonics
    self.dinosaur_grid = spherical_harmonic.Grid.T21(
        spherical_harmonics_impl=spherical_harmonics_impl
    )
    self.fixed_ylm_mapping = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=self.lon_lat_grid,
        ylm_grid=self.ylm_grid,
    )
    self.ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule='cubic',
    )
    key = jax.random.PRNGKey(42)
    # modal data needs to respect the mask
    mask = self.dinosaur_grid.mask
    modal_data = jax.random.normal(key, self.ylm_grid.shape) * mask
    nodal_data = jax.random.normal(key, self.lon_lat_grid.shape)
    self.modal_field = cx.field(modal_data, self.ylm_grid)
    self.nodal_field = cx.field(nodal_data, self.lon_lat_grid)
    # For vector fields
    u_key, v_key = jax.random.split(key, 2)
    modal_data_u = jax.random.normal(u_key, self.ylm_grid.shape) * mask
    modal_data_v = jax.random.normal(v_key, self.ylm_grid.shape) * mask
    self.modal_field_u = cx.field(modal_data_u, self.ylm_grid)
    self.modal_field_v = cx.field(modal_data_v, self.ylm_grid)
    nodal_data_u = jax.random.normal(u_key, self.lon_lat_grid.shape)
    nodal_data_v = jax.random.normal(v_key, self.lon_lat_grid.shape)
    self.nodal_field_u = cx.field(nodal_data_u, self.lon_lat_grid)
    self.nodal_field_v = cx.field(nodal_data_v, self.lon_lat_grid)

  def test_laplacian(self):
    expected_data = self.dinosaur_grid.laplacian(self.modal_field.data)
    actual_data = self.fixed_ylm_mapping.laplacian(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.laplacian(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_inverse_laplacian(self):
    expected_data = self.dinosaur_grid.inverse_laplacian(self.modal_field.data)
    actual_data = self.fixed_ylm_mapping.inverse_laplacian(
        self.modal_field
    ).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.inverse_laplacian(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_d_dlon(self):
    expected_data = self.dinosaur_grid.d_dlon(self.modal_field.data)
    actual_data = self.fixed_ylm_mapping.d_dlon(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.d_dlon(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_cos_lat_d_dlat(self):
    expected_data = self.dinosaur_grid.cos_lat_d_dlat(self.modal_field.data)
    actual_data = self.fixed_ylm_mapping.cos_lat_d_dlat(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.cos_lat_d_dlat(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_sec_lat_d_dlat_cos2(self):
    expected_data = self.dinosaur_grid.sec_lat_d_dlat_cos2(
        self.modal_field.data
    )
    actual_data = self.fixed_ylm_mapping.sec_lat_d_dlat_cos2(
        self.modal_field
    ).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.sec_lat_d_dlat_cos2(self.modal_field).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_cos_lat_grad(self):
    expected_u, expected_v = self.dinosaur_grid.cos_lat_grad(
        self.modal_field.data
    )
    actual_u, actual_v = (
        x.data for x in self.fixed_ylm_mapping.cos_lat_grad(self.modal_field)
    )
    np.testing.assert_allclose(actual_u, expected_u)
    np.testing.assert_allclose(actual_v, expected_v)
    actual_u, actual_v = (
        x.data for x in self.ylm_mapper.cos_lat_grad(self.modal_field)
    )
    np.testing.assert_allclose(actual_u, expected_u)
    np.testing.assert_allclose(actual_v, expected_v)

  def test_k_cross(self):
    expected_i, expected_j = self.dinosaur_grid.k_cross(
        (self.modal_field_u.data, self.modal_field_v.data)
    )
    actual_i, actual_j = (
        x.data
        for x in self.fixed_ylm_mapping.k_cross(
            self.modal_field_u, self.modal_field_v
        )
    )
    np.testing.assert_allclose(actual_i, expected_i)
    np.testing.assert_allclose(actual_j, expected_j)
    actual_i, actual_j = (
        x.data
        for x in self.ylm_mapper.k_cross(self.modal_field_u, self.modal_field_v)
    )
    np.testing.assert_allclose(actual_i, expected_i)
    np.testing.assert_allclose(actual_j, expected_j)

  def test_div_cos_lat(self):
    expected_data = self.dinosaur_grid.div_cos_lat(
        (self.modal_field_u.data, self.modal_field_v.data)
    )
    actual_data = self.fixed_ylm_mapping.div_cos_lat(
        self.modal_field_u, self.modal_field_v
    ).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.div_cos_lat(
        self.modal_field_u, self.modal_field_v
    ).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_curl_cos_lat(self):
    expected_data = self.dinosaur_grid.curl_cos_lat(
        (self.modal_field_u.data, self.modal_field_v.data)
    )
    actual_data = self.fixed_ylm_mapping.curl_cos_lat(
        self.modal_field_u, self.modal_field_v
    ).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.curl_cos_lat(
        self.modal_field_u, self.modal_field_v
    ).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_integrate(self):
    expected_data = self.dinosaur_grid.integrate(self.nodal_field.data)
    actual_data = self.fixed_ylm_mapping.integrate(self.nodal_field).data
    np.testing.assert_allclose(actual_data, expected_data)
    actual_data = self.ylm_mapper.integrate(self.nodal_field).data
    np.testing.assert_allclose(actual_data, expected_data)

  def test_get_cos_lat_vector(self):
    expected_u, expected_v = spherical_harmonic.get_cos_lat_vector(
        self.modal_field_u.data, self.modal_field_v.data, self.dinosaur_grid
    )
    # With FixedYlmMapping
    actual_u, actual_v = (
        x.data
        for x in spherical_harmonics.get_cos_lat_vector(
            self.modal_field_u, self.modal_field_v, self.fixed_ylm_mapping
        )
    )
    np.testing.assert_allclose(actual_u, expected_u)
    np.testing.assert_allclose(actual_v, expected_v)
    # With YlmMapper
    actual_u, actual_v = (
        x.data
        for x in spherical_harmonics.get_cos_lat_vector(
            self.modal_field_u, self.modal_field_v, self.ylm_mapper
        )
    )
    np.testing.assert_allclose(actual_u, expected_u)
    np.testing.assert_allclose(actual_v, expected_v)

  def test_uv_nodal_to_vor_div_modal(self):
    expected_vort, expected_div = spherical_harmonic.uv_nodal_to_vor_div_modal(
        self.dinosaur_grid, self.nodal_field_u.data, self.nodal_field_v.data
    )
    # With FixedYlmMapping
    actual_vort, actual_div = (
        x.data
        for x in spherical_harmonics.uv_nodal_to_vor_div_modal(
            self.nodal_field_u, self.nodal_field_v, self.fixed_ylm_mapping
        )
    )
    np.testing.assert_allclose(actual_vort, expected_vort)
    np.testing.assert_allclose(actual_div, expected_div)
    # With YlmMapper
    actual_vort, actual_div = (
        x.data
        for x in spherical_harmonics.uv_nodal_to_vor_div_modal(
            self.nodal_field_u, self.nodal_field_v, self.ylm_mapper
        )
    )
    np.testing.assert_allclose(actual_vort, expected_vort)
    np.testing.assert_allclose(actual_div, expected_div)

  def test_vor_div_to_uv_nodal(self):
    expected_u, expected_v = spherical_harmonic.vor_div_to_uv_nodal(
        self.dinosaur_grid, self.modal_field_u.data, self.modal_field_v.data
    )
    # With FixedYlmMapping
    actual_u, actual_v = (
        x.data
        for x in spherical_harmonics.vor_div_to_uv_nodal(
            self.modal_field_u, self.modal_field_v, self.fixed_ylm_mapping
        )
    )
    np.testing.assert_allclose(actual_u, expected_u)
    np.testing.assert_allclose(actual_v, expected_v)
    # With YlmMapper
    actual_u, actual_v = (
        x.data
        for x in spherical_harmonics.vor_div_to_uv_nodal(
            self.modal_field_u, self.modal_field_v, self.ylm_mapper
        )
    )
    np.testing.assert_allclose(actual_u, expected_u)
    np.testing.assert_allclose(actual_v, expected_v)


class EquiangularGridsTest(parameterized.TestCase):
  """Tests that equiangular linear grids are recognized by YlmMapper."""

  @parameterized.parameters(
      dict(longitude_nodes=240, latitude_nodes=121, longitude_wavenumbers=120),
      dict(longitude_nodes=360, latitude_nodes=181, longitude_wavenumbers=180),
      dict(longitude_nodes=1440, latitude_nodes=721, longitude_wavenumbers=720),
  )
  def test_ylm_mapper_resolves_equiangular_linear_grids(
      self,
      longitude_nodes: int,
      latitude_nodes: int,
      longitude_wavenumbers: int,
  ):
    """YlmMapper should resolve equiangular linear grid shapes."""
    grid = coordinates.LonLatGrid(
        longitude_nodes=longitude_nodes,
        latitude_nodes=latitude_nodes,
        latitude_spacing='equiangular_with_poles',
    )
    ylm_mapper = spherical_harmonics.YlmMapper(truncation_rule='linear')
    # This should not raise a KeyError.
    dino_grid = ylm_mapper.dinosaur_grid(grid)
    self.assertEqual(dino_grid.longitude_nodes, longitude_nodes)
    self.assertEqual(dino_grid.latitude_nodes, latitude_nodes)
    modal_grid = ylm_mapper.modal_grid(grid)
    self.assertEqual(modal_grid.longitude_wavenumbers, longitude_wavenumbers)

  @parameterized.parameters('fast', 'real')
  def test_ylm_mapper_roundtrip_equiangular_240x121(self, method):
    """Roundtrip to_modal→to_nodal should preserve the grid coordinate."""
    grid = coordinates.LonLatGrid(
        longitude_nodes=240,
        latitude_nodes=121,
        latitude_spacing='equiangular_with_poles',
    )
    ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule='linear',
        spherical_harmonics_method=method,
    )
    f = cx.field(np.ones(grid.shape), grid)
    modal_f = ylm_mapper.to_modal(f)
    restored_f = ylm_mapper.to_nodal(modal_f)
    self.assertEqual(cx.get_coordinate(restored_f), grid)

  def test_equiangular_240x121_compatible_with_ylm_grid(self):
    """The nodal and modal grids should be compatible for transforms."""
    nodal_grid = coordinates.LonLatGrid(
        longitude_nodes=240,
        latitude_nodes=121,
        latitude_spacing='equiangular_with_poles',
    )
    modal_grid = coordinates.SphericalHarmonicGrid.with_wavenumbers(120)
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=nodal_grid,
        ylm_grid=modal_grid,
    )
    f = cx.field(np.ones(nodal_grid.shape), nodal_grid)
    modal_f = ylm_map.to_modal(f)
    restored_f = ylm_map.to_nodal(modal_f)
    self.assertEqual(cx.get_coordinate(restored_f), nodal_grid)
    np.testing.assert_allclose(restored_f.data, f.data, atol=1e-5)

  @parameterized.parameters('fast', 'real')
  def test_standard_grid_takes_precedence_for_shared_modal_shape(self, method):
    """Modal shape shared by TL179 and EL180 grids resolves to TL179."""
    ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule='linear',
        spherical_harmonics_method=method,
    )
    equiangular_grid = coordinates.LonLatGrid.EL180()
    tl179_ylm_grid = coordinates.SphericalHarmonicGrid.TL179(
        spherical_harmonics_method=method
    )
    self.assertEqual(ylm_mapper.modal_grid(equiangular_grid), tl179_ylm_grid)
    self.assertEqual(
        ylm_mapper.nodal_grid(tl179_ylm_grid), coordinates.LonLatGrid.TL179()
    )

  @parameterized.parameters('fast', 'real')
  def test_el180_transforms_use_nodes_of_inputs(self, method):
    """Data on the EL180 grid is not transformed as if it were on TL179."""
    ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule='linear',
        spherical_harmonics_method=method,
    )
    grid = coordinates.LonLatGrid.EL180()
    tl179_grid = coordinates.LonLatGrid.TL179()

    def smooth_field(lon_lat_grid: coordinates.LonLatGrid) -> cx.Field:
      lon = np.deg2rad(lon_lat_grid.fields['longitude'].data)[:, np.newaxis]
      lat = np.deg2rad(lon_lat_grid.fields['latitude'].data)[np.newaxis, :]
      data = 1 + np.sin(lat) + np.cos(lat) ** 2 * np.cos(2 * lon)
      return cx.field(data, lon_lat_grid)

    ylm_map = ylm_mapper.ylm_map(grid)
    f = smooth_field(grid)
    modal_f = ylm_mapper.to_modal(f)

    with self.subTest('basis_is_evaluated_at_nodes_of_inputs'):
      self.assertEqual(ylm_map.lon_lat_grid, grid)
      dino_grid = ylm_map.dinosaur_grid
      self.assertEqual(dino_grid.latitude_spacing, 'equiangular_with_poles')
      self.assertEqual(dino_grid.nodal_shape, (360, 181))

    with self.subTest('modal_values_match_those_of_same_field_on_tl179'):
      modal_tl179_f = ylm_mapper.to_modal(smooth_field(tl179_grid))
      self.assertEqual(
          cx.get_coordinate(modal_f), cx.get_coordinate(modal_tl179_f)
      )
      np.testing.assert_allclose(modal_f.data, modal_tl179_f.data, atol=1e-4)

    with self.subTest('fixed_mapping_restores_inputs_on_their_grid'):
      restored_f = ylm_map.to_nodal(modal_f)
      self.assertEqual(cx.get_coordinate(restored_f), grid)
      np.testing.assert_allclose(restored_f.data, f.data, atol=1e-4)

    with self.subTest('mapper_restores_modal_values_on_tl179'):
      restored_f = ylm_mapper.to_nodal(modal_f)
      self.assertEqual(cx.get_coordinate(restored_f), tl179_grid)

  def test_ylm_mapper_caches_ylm_map_and_basis(self):
    """YlmMapper should reuse FixedYlmMapping and dinosaur_grid across calls."""
    grid = coordinates.LonLatGrid.T21()
    ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule='cubic',
        basis_as_jax_arrays=True,
    )
    map_1 = ylm_mapper.ylm_map(grid)
    map_2 = ylm_mapper.ylm_map(grid)
    self.assertIs(map_1, map_2)
    self.assertIs(map_1.dinosaur_grid, map_2.dinosaur_grid)
    self.assertIs(
        map_1.dinosaur_grid.spherical_harmonics.basis.p,
        map_2.dinosaur_grid.spherical_harmonics.basis.p,
    )


class FourierMethodTest(parameterized.TestCase):
  """Tests the `fourier_method` option of FixedYlmMapping and YlmMapper."""

  def _ylm_map(self, fourier_method):
    return spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.TL63(),
        ylm_grid=coordinates.SphericalHarmonicGrid.TL63(
            spherical_harmonics_method='fast'
        ),
        fourier_method=fourier_method,
    )

  @parameterized.parameters('matmul', 'fft')
  def test_sets_method_of_transforms(self, fourier_method):
    ylm_map = self._ylm_map(fourier_method)
    harmonics = ylm_map.dinosaur_grid.spherical_harmonics
    self.assertEqual(harmonics.resolved_fourier_method, fourier_method)
    nodal = np.ones(ylm_map.lon_lat_grid.shape, np.float32)
    modal = np.ones(ylm_map.ylm_grid.shape, np.float32)
    for transform, x in [
        (ylm_map.to_modal_array, nodal),
        (ylm_map.to_nodal_array, modal),
    ]:
      # An FFT is the `fft` primitive, which the matrix product does not use.
      primitives = _primitives(jax.make_jaxpr(transform)(x).jaxpr)
      self.assertEqual('fft' in primitives, fourier_method == 'fft')

  def test_methods_agree(self):
    matmul, fft = self._ylm_map('matmul'), self._ylm_map('fft')
    rng = np.random.default_rng(0)
    nodal = rng.standard_normal(matmul.lon_lat_grid.shape).astype(np.float32)
    # The methods differ by float32 rounding: each coefficient sums 128 x 64
    # products of magnitudes of at most 1, so errors are a small multiple of
    # 1e-7 of the largest coefficient, far within 1e-4 of it.
    modal = np.asarray(fft.to_modal_array(nodal))
    np.testing.assert_allclose(
        matmul.to_modal_array(nodal), modal, atol=1e-4 * np.abs(modal).max()
    )
    restored = np.asarray(fft.to_nodal_array(modal))
    np.testing.assert_allclose(
        matmul.to_nodal_array(modal),
        restored,
        atol=1e-4 * np.abs(restored).max(),
    )

  def test_default_defers_to_dinosaur(self):
    harmonics = self._ylm_map(None).dinosaur_grid.spherical_harmonics
    self.assertIsNone(harmonics.fourier_method)

  def test_equal_mappings_have_equal_dinosaur_grids(self):
    self.assertEqual(
        self._ylm_map('matmul').dinosaur_grid,
        self._ylm_map('matmul').dinosaur_grid,
    )

  def test_ylm_mapper_passes_method_to_its_mappings(self):
    ylm_mapper = spherical_harmonics.YlmMapper(
        truncation_rule='linear', fourier_method='matmul'
    )
    grid = coordinates.LonLatGrid.TL63()
    ylm_map = ylm_mapper.ylm_map(grid)
    self.assertEqual(ylm_map.fourier_method, 'matmul')
    self.assertEqual(
        ylm_map.dinosaur_grid.spherical_harmonics.fourier_method, 'matmul'
    )
    # The mapper still matches grids by its truncation rule.
    self.assertEqual(
        ylm_mapper.modal_grid(grid),
        spherical_harmonics.YlmMapper(truncation_rule='linear').modal_grid(
            grid
        ),
    )

  def test_real_spherical_harmonics_have_no_fourier_method(self):
    with self.assertRaisesRegex(ValueError, "option of the 'fast'"):
      spherical_harmonics.FixedYlmMapping(
          lon_lat_grid=coordinates.LonLatGrid.TL63(),
          ylm_grid=coordinates.SphericalHarmonicGrid.TL63(
              spherical_harmonics_method='real'
          ),
          fourier_method='matmul',
      )
    with self.assertRaisesRegex(ValueError, "option of the 'fast'"):
      spherical_harmonics.YlmMapper(
          spherical_harmonics_method='real', fourier_method='matmul'
      )

  def test_unknown_fourier_method_raises(self):
    with self.assertRaisesRegex(ValueError, 'fourier_method must be'):
      self._ylm_map('dft')


if __name__ == '__main__':
  chex.set_n_cpu_devices(8)
  config.update('jax_traceback_filtering', 'off')
  absltest.main()
