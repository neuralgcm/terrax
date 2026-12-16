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

"""Tests for atmosphere-specific diagnostics modules and utilities."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.atmosphere import fixers
from terrax.core import coordinates
from terrax.core import orographies
from terrax.core import spherical_harmonics
from terrax.core import typing
from terrax.core import units


class EnergyFixersTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.sim_units = units.DEFAULT_UNITS
    self.ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    self.lon_lat_grid = coordinates.LonLatGrid.T21()
    self.sigma_levels = coordinates.SigmaLevels.equidistant(layers=8)
    self.ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=self.lon_lat_grid,
        ylm_grid=self.ylm_grid,
    )
    full_modal = cx.coords.compose(self.sigma_levels, self.ylm_grid)
    ones_like = lambda c: cx.field(jnp.ones(c.shape), c)
    self.prognostics = {
        'divergence': ones_like(full_modal),
        'vorticity': ones_like(full_modal),
        'temperature': ones_like(full_modal),
        'specific_humidity': ones_like(full_modal),
        'specific_cloud_ice_water_content': ones_like(full_modal),
        'specific_cloud_liquid_water_content': ones_like(full_modal),
        'log_surface_pressure': ones_like(self.ylm_grid),
    }
    self.tendencies = {k: 0.1 * v for k, v in self.prognostics.items()}
    self.model_orography = orographies.ModalOrography(
        ylm_map=self.ylm_map, rngs=nnx.Rngs(0)
    )

  def test_temperature_energy_adjustment_shape_and_dtype(self):
    temp_adjustment = fixers.TemperatureAdjustmentForEnergyBalance(
        ylm_map=self.ylm_map,
        levels=self.sigma_levels,
        sim_units=self.sim_units,
    )
    imbalance = {
        'imbalance': cx.field(
            jnp.ones(self.lon_lat_grid.shape), self.lon_lat_grid
        )
    }
    tendencies = jax.tree.map(lambda x: x, self.tendencies)
    adjusted_tendencies = temp_adjustment(
        imbalance, tendencies, prognostics=self.prognostics
    )
    chex.assert_trees_all_equal_shapes_and_dtypes(
        adjusted_tendencies, self.tendencies
    )

  def test_global_energy_fixer_shape_and_dtype(self):
    energy_fixer = fixers.GlobalEnergyFixer(
        ylm_map=self.ylm_map,
        levels=self.sigma_levels,
        sim_units=self.sim_units,
        model_orography=self.model_orography,
    )
    global_energy_prediction = {
        'column_energy_budget': cx.field(
            jnp.ones(self.lon_lat_grid.shape), self.lon_lat_grid
        )
    }
    adjusted_prognostics = energy_fixer(
        global_energy_prediction, self.prognostics
    )
    chex.assert_trees_all_equal_shapes_and_dtypes(
        adjusted_prognostics, self.prognostics
    )

  def test_global_dry_air_mass_fixer_shape_and_dtype(self):
    dry_air_mass_fixer = fixers.GlobalDryAirMassFixer(
        ylm_map=self.ylm_map,
        levels=self.sigma_levels,
        sim_units=self.sim_units,
    )
    dry_air_mass_t0 = {
        'column_dry_air_mass': cx.field(
            jnp.ones(self.lon_lat_grid.shape), self.lon_lat_grid
        )
    }
    adjusted_prognostics = dry_air_mass_fixer(
        dry_air_mass_t0, self.prognostics
    )
    chex.assert_trees_all_equal_shapes_and_dtypes(
        adjusted_prognostics, self.prognostics
    )

  def test_global_dry_air_mass_fixer_with_specific_humidity_only(self):
    # With specific humidity q uniform in space, the dry air mass of a column
    # on sigma levels is p_s * (1 - q) / g, so global dry air mass is the
    # global integral of p_s * (1 - q) / g.
    dry_air_mass_fixer = fixers.GlobalDryAirMassFixer(
        ylm_map=self.ylm_map,
        levels=self.sigma_levels,
        sim_units=self.sim_units,
        moisture_species=('specific_humidity',),
    )
    grid = self.lon_lat_grid
    volume = cx.coords.compose(self.sigma_levels, grid)
    to_modal = self.ylm_map.to_modal
    to_nodal = self.ylm_map.to_nodal
    g = self.sim_units.gravity_acceleration
    p_ref = self.sim_units.nondimensionalize(1e5 * typing.units.Pa)
    lat = np.deg2rad(grid.fields['latitude'].data)
    log_sp_nodal = np.log(p_ref) + 0.05 * np.sin(lat)[None, :] * np.ones(
        grid.shape
    )
    log_sp_t0 = to_modal(cx.field(log_sp_nodal, grid))
    log_sp_t1 = to_modal(cx.field(log_sp_nodal + 0.03, grid))
    q_t0, q_t1 = 0.01, 0.015
    humidity = lambda q: to_modal(cx.field(jnp.full(volume.shape, q), volume))
    prognostics_t1 = {
        'temperature': self.prognostics['temperature'],
        'specific_humidity': humidity(q_t1),
        'log_surface_pressure': log_sp_t1,
    }

    def column_dry_air_mass(log_sp, q):
      return cx.cmap(jnp.exp)(to_nodal(log_sp)) * (1 - q) / g

    def global_dry_air_mass(log_sp, q):
      return grid.integrate(column_dry_air_mass(log_sp, q), radius=1.0).data

    adjusted = dry_air_mass_fixer(
        {'column_dry_air_mass': column_dry_air_mass(log_sp_t0, q_t0)},
        prognostics_t1,
    )

    expected = global_dry_air_mass(log_sp_t0, q_t0)
    unfixed = global_dry_air_mass(log_sp_t1, q_t1)
    fixed = global_dry_air_mass(adjusted['log_surface_pressure'], q_t1)
    # Unfixed, dry air mass grows by a factor exp(0.03) * 0.985 / 0.99.
    np.testing.assert_allclose(
        unfixed / expected, np.exp(0.03) * 0.985 / 0.99, rtol=1e-5
    )
    # Tolerance of a few float32 roundings through spectral transforms and
    # quadrature, far below the 2.5% change corrected.
    np.testing.assert_allclose(fixed, expected, rtol=1e-5)


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
