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

"""Tests that atmospheric transforms produce outputs with expected structure."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
import jax
import numpy as np
from terrax.atmosphere import transforms as atmos_transforms
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import parallelism
from terrax.core import pytree_utils
from terrax.core import spherical_harmonics
from terrax.core import transforms
from terrax.core import typing


class _FixedValuesSource:
  """Source of diagnostic values that is not a diagnostic module."""

  def __init__(self, values: dict[str, cx.Field]):
    self._values = values

  def diagnostic_values(self) -> dict[str, cx.Field]:
    return self._values


class AtmosphereTransformsTest(parameterized.TestCase):
  """Tests atmospheric transforms."""

  def _test_feature_module(
      self,
      feature_module: typing.Transform,
      inputs: typing.Pytree,
  ):
    features = feature_module(inputs)
    expected = pytree_utils.shape_structure(features)
    input_shapes = pytree_utils.shape_structure(inputs)
    actual = feature_module.output_shapes(input_shapes)
    chex.assert_trees_all_equal(actual, expected)

  def test_velocity_and_prognostics_with_modal_gradients(self):
    sigma = coordinates.SigmaLevels.equidistant(4)
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.T21(),
        ylm_grid=coordinates.SphericalHarmonicGrid.T21(),
    )
    with_gradients_transform = transforms.ToModalWithDerivatives(
        ylm_map,
        attenuations=[2.0],
    )
    features_grads = atmos_transforms.VelocityAndPrognosticsWithModalGradients(
        ylm_map,
        volume_field_names=(
            'u',
            'v',
            'vorticity',
        ),
        surface_field_names=('lsp',),
        compute_gradients_transform=with_gradients_transform,
    )
    modal_grid = ylm_map.ylm_grid
    shape_3d = sigma.shape + modal_grid.shape
    inputs = {
        'u': cx.field(np.ones(shape_3d), sigma, modal_grid),
        'v': cx.field(np.ones(shape_3d), sigma, modal_grid),
        'vorticity': cx.field(np.ones(shape_3d), sigma, modal_grid),
        'divergence': cx.field(np.ones(shape_3d), sigma, modal_grid),
        'lsp': cx.field(np.ones(modal_grid.shape), modal_grid),
    }
    self._test_feature_module(features_grads, inputs)

  def test_prognostics_with_velocity_and_grads(self):
    sigma = coordinates.SigmaLevels.equidistant(4)
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.T21(),
        ylm_grid=coordinates.SphericalHarmonicGrid.T21(),
    )
    diff_tx = transforms.ToModalWithDerivatives(ylm_map, attenuations=[2.0])
    modal_grid = ylm_map.ylm_grid
    nodal_grid = ylm_map.lon_lat_grid
    shape_3d_modal = sigma.shape + modal_grid.shape
    shape_3d_nodal = sigma.shape + nodal_grid.shape

    with self.subTest('modal_velocity_inputs'):
      feature_tx = atmos_transforms.PrognosticsWithVelocityAndGrads(
          ylm_map, diff_tx, u_key='u', v_key='v'
      )
      inputs = {
          'u': cx.field(np.ones(shape_3d_modal), sigma, modal_grid),
          'v': cx.field(np.ones(shape_3d_modal), sigma, modal_grid),
          'vorticity': cx.field(np.ones(shape_3d_modal), sigma, modal_grid),
          'divergence': cx.field(np.ones(shape_3d_modal), sigma, modal_grid),
          'lsp': cx.field(np.ones(modal_grid.shape), modal_grid),
      }
      self._test_feature_module(feature_tx, inputs)

    with self.subTest('div_curl_reconstruction'):
      feature_tx = atmos_transforms.PrognosticsWithVelocityAndGrads(
          ylm_map, diff_tx, u_key='u', v_key='v'
      )
      inputs = {
          'vorticity': cx.field(np.ones(shape_3d_modal), sigma, modal_grid),
          'divergence': cx.field(np.ones(shape_3d_modal), sigma, modal_grid),
          'lsp': cx.field(np.ones(modal_grid.shape), modal_grid),
      }
      self._test_feature_module(feature_tx, inputs)

    with self.subTest('nodal_inputs_no_gradients'):
      features_no_grads = atmos_transforms.PrognosticsWithVelocityAndGrads(
          ylm_map, None, u_key='u', v_key='v'
      )
      inputs = {
          'u': cx.field(np.ones(shape_3d_nodal), sigma, nodal_grid),
          'v': cx.field(np.ones(shape_3d_nodal), sigma, nodal_grid),
          'lsp': cx.field(np.ones(nodal_grid.shape), nodal_grid),
      }
      self._test_feature_module(features_no_grads, inputs)

  def test_to_modal_with_div_curl_sharded(self):
    spmd_mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape((2, 2, 2)), axis_names=['z', 'x', 'y']
    )
    mesh = parallelism.Mesh(
        spmd_mesh=spmd_mesh,
        field_partitions={
            'vertical': {
                'longitude': 'x',
                'latitude': 'y',
                'level': 'z',
                'sigma': 'z',
                'longitude_wavenumber': 'x',
                'total_wavenumber': 'y',
            },
            'horizontal': {
                'longitude': ('x', 'z'),
                'latitude': 'y',
                'level': None,
                'sigma': None,
            },
        },
    )
    nodal_grid = coordinates.LonLatGrid.T21(
        mesh=mesh, partition_schema_key='vertical'
    )
    modal_grid = coordinates.SphericalHarmonicGrid.T21(
        mesh=mesh, partition_schema_key='vertical'
    )
    ylm_map = spherical_harmonics.FixedYlmMapping(
        nodal_grid, modal_grid, mesh=mesh, partition_schema_key='vertical'
    )
    sigma = coordinates.SigmaLevels.equidistant(4)
    shape_3d = sigma.shape + nodal_grid.shape
    inputs = {
        'u': cx.field(np.ones(shape_3d), sigma, nodal_grid),
        'v': cx.field(np.ones(shape_3d), sigma, nodal_grid),
        'temperature': cx.field(np.ones(shape_3d), sigma, nodal_grid),
        'lsp': cx.field(np.ones(nodal_grid.shape), nodal_grid),
    }
    transform = atmos_transforms.ToModalWithDivCurl(
        ylm_map, u_key='u', v_key='v'
    )
    jit_transform = jax.jit(
        lambda x: transform(x)  # pylint: disable=unnecessary-lambda
    )
    for name, fn in [('eager', transform), ('jit', jit_transform)]:
      with self.subTest(name):
        outputs = fn(dict(inputs))
        self.assertCountEqual(
            outputs.keys(), ['divergence', 'vorticity', 'temperature', 'lsp']
        )
        for key in ['divergence', 'vorticity', 'temperature']:
          self.assertEqual(
              cx.get_coordinate(outputs[key]),
              cx.coords.compose(sigma, modal_grid),
          )
          shard_shape = outputs[key].data.sharding.shard_shape(
              outputs[key].shape
          )
          # `sigma` is partitioned over `z`; wavenumbers over `x` and `y`.
          expected_shape = (
              sigma.shape[0] // 2,
              modal_grid.shape[0] // 2,
              modal_grid.shape[1] // 2,
          )
          self.assertEqual(shard_shape, expected_shape)

  def test_pressure_features(self):
    sigma = coordinates.SigmaLevels.equidistant(8)
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.T21(),
        ylm_grid=ylm_grid,
    )
    pressure_features = atmos_transforms.PressureFeatures(
        ylm_map=ylm_map,
        levels=sigma,
    )
    inputs = {
        'log_surface_pressure': cx.wrap(np.ones(ylm_grid.shape), ylm_grid),
    }
    self._test_feature_module(pressure_features, inputs)

  def test_pressure_features_hybrid(self):
    hybrid = coordinates.HybridLevels(
        a_boundaries=np.zeros(9),
        b_boundaries=coordinates.SigmaLevels.equidistant(8).boundaries,
    )
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.T21(),
        ylm_grid=ylm_grid,
    )
    pressure_features = atmos_transforms.PressureFeatures(
        ylm_map=ylm_map,
        levels=hybrid,
    )
    inputs = {
        'log_surface_pressure': cx.field(np.ones(ylm_grid.shape), ylm_grid),
    }
    self._test_feature_module(pressure_features, inputs)

  def test_constrain_precipitation_and_evaporation(self):
    x = cx.SizedAxis('x', 4)
    precip_key = 'precipitation'
    evap_key = 'evaporation'

    with self.subTest('diagnose_precip'):
      p_plus_e_val = cx.field(np.array([-2.0, -1.0, 0.5, 1.0]), x)
      evap_in = cx.field(np.array([-3.0, -0.5, -1.0, 0.2]), x)
      p_plus_e_diag = diagnostics.InstantDiagnostic(
          extract=lambda *args, **kwargs: {
              'precipitation_plus_evaporation_rate': p_plus_e_val
          },
          extract_coords={'precipitation_plus_evaporation_rate': x},
      )
      p_plus_e_diag({}, prognostics={})  # call to compute and store values
      inputs = {evap_key: evap_in}
      transform = atmos_transforms.ConstrainWaterBudget(
          p_plus_e_diagnostic=p_plus_e_diag,
          var_to_constrain=evap_key,
          precipitation_key=precip_key,
          evaporation_key=evap_key,
      )
      actual = transform(inputs)
      # in evap case, result should be min(evap_in, min(p_plus_e, 0))
      # constrained_evap=min([-3,-2],[-0.5,-1],[-1,0],[0.2,0])
      expected_evap_val = np.array([-3.0, -1.0, -1.0, 0.0])
      cx.testing.assert_fields_allclose(
          actual[evap_key], cx.field(expected_evap_val, x)
      )
      # diagnosed precip = p_plus_e - constrained_evap
      expected_precip_val = p_plus_e_val.data - expected_evap_val
      cx.testing.assert_fields_allclose(
          actual[precip_key], cx.field(expected_precip_val, x)
      )

    with self.subTest('diagnose_evap'):
      p_plus_e_val = cx.field(np.array([-1.0, 0.5, 2.0, 3.0]), x)
      precip_in = cx.field(np.array([-2.0, -1.0, 1.0, 4.0]), x)
      p_plus_e_diag = diagnostics.InstantDiagnostic(
          extract=lambda *args, **kwargs: {
              'precipitation_plus_evaporation_rate': p_plus_e_val
          },
          extract_coords={'precipitation_plus_evaporation_rate': x},
      )
      p_plus_e_diag({}, prognostics={})  # call to compute and store values
      inputs = {precip_key: precip_in}
      transform = atmos_transforms.ConstrainWaterBudget(
          p_plus_e_diagnostic=p_plus_e_diag,
          var_to_constrain=precip_key,
          precipitation_key=precip_key,
          evaporation_key=evap_key,
      )
      actual = transform(inputs)
      # in precip case, result should be max(precip_in, max(p_plus_e, 0))
      # constrained_precip = max([-2,0],[-1,0.5],[1,2],[4,3]) = [0, 0.5, 2, 4]
      expected_precip_val = np.array([0.0, 0.5, 2.0, 4.0])
      cx.testing.assert_fields_allclose(
          actual[precip_key], cx.field(expected_precip_val, x)
      )
      expected_evap_val = p_plus_e_val.data - expected_precip_val
      cx.testing.assert_fields_allclose(
          actual[evap_key], cx.field(expected_evap_val, x)
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='constrain_precipitation',
          var_to_constrain='precipitation',
          var_in=[1.0, -1.0, 0.25, 0.5, 8.0],
          # Smallest increase of `var_in` for which precipitation >= 0 and
          # evaporation = p_plus_e - precipitation <= 0.
          expected_precipitation=[1.0, 0.0, 0.25, 1.5, 8.0],
          expected_evaporation=[-5.0, -0.5, -0.25, 0.0, -2.0],
      ),
      dict(
          testcase_name='constrain_evaporation',
          var_to_constrain='evaporation',
          var_in=[-1.0, -2.0, 0.75, -0.5, 1.0],
          # Smallest decrease of `var_in` for which evaporation <= 0 and
          # precipitation = p_plus_e - evaporation >= 0.
          expected_evaporation=[-4.0, -2.0, 0.0, -0.5, 0.0],
          expected_precipitation=[0.0, 1.5, 0.0, 2.0, 6.0],
      ),
  )
  def test_constrain_water_budget_with_non_module_source(
      self,
      var_to_constrain: str,
      var_in: list[float],
      expected_precipitation: list[float],
      expected_evaporation: list[float],
  ):
    x = cx.SizedAxis('x', 5)
    p_plus_e = cx.field(np.array([-4.0, -0.5, 0.0, 1.5, 6.0]), x)
    transform = atmos_transforms.ConstrainWaterBudget(
        p_plus_e_diagnostic=_FixedValuesSource({'p_plus_e': p_plus_e}),
        var_to_constrain=var_to_constrain,
        precipitation_key='precipitation',
        evaporation_key='evaporation',
        p_plus_e_key='p_plus_e',
    )
    other = cx.field(np.arange(5.0), x)
    actual = transform(
        {var_to_constrain: cx.field(np.array(var_in), x), 'other': other}
    )
    # All values are exactly representable and are combined only by min, max
    # and a subtraction with an exactly representable result.
    expected = {
        'precipitation': cx.field(np.array(expected_precipitation), x),
        'evaporation': cx.field(np.array(expected_evaporation), x),
        'other': other,
    }
    self.assertSameElements(actual.keys(), expected.keys())
    for k, v in expected.items():
      cx.testing.assert_fields_equal(actual[k], v)

  @parameterized.parameters('precipitation', 'evaporation')
  def test_constrain_water_budget_is_independent_of_source(
      self, var_to_constrain: str
  ):
    x = cx.SizedAxis('x', 16)
    rng = np.random.default_rng(0)
    p_plus_e = cx.field(rng.normal(size=16), x)
    inputs = {var_to_constrain: cx.field(rng.normal(size=16), x)}
    p_plus_e_key = 'precipitation_plus_evaporation_rate'
    diagnostic = diagnostics.InstantDiagnostic(
        extract=lambda *args, **kwargs: {p_plus_e_key: p_plus_e},
        extract_coords={p_plus_e_key: x},
    )
    diagnostic({}, prognostics={})  # call to compute and store values
    sources = {
        'module': diagnostic,
        'non_module': _FixedValuesSource({p_plus_e_key: p_plus_e}),
    }
    outputs = {}
    for name, source in sources.items():
      # positional, as a `DiagnosticModule` could always be passed.
      transform = atmos_transforms.ConstrainWaterBudget(
          source, var_to_constrain, 'precipitation', 'evaporation'
      )
      outputs[name] = transform(dict(inputs))
    chex.assert_trees_all_equal_structs(
        outputs['module'], outputs['non_module']
    )
    for k, v in outputs['module'].items():
      cx.testing.assert_fields_equal(outputs['non_module'][k], v)


if __name__ == '__main__':
  chex.set_n_cpu_devices(8)
  jax.config.update('jax_traceback_filtering', 'off')
  absltest.main()
