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

"""Tests that transforms produce outputs with expected structure."""

import dataclasses
import operator
from typing import Callable

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
import fiddle as fdl
from fiddle.experimental import serialization
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import coordinates
from terrax.core import interpolators
from terrax.core import spatial_filters
from terrax.core import spherical_harmonics
from terrax.core import transforms


class TransformsTest(parameterized.TestCase):
  """Tests that transforms work as expected."""

  def test_select(self):
    x = cx.SizedAxis('x', 3)
    inputs = {
        'a': cx.field(np.array([1, 2, 3]), x),
        'b': cx.field(np.array([4, 5, 6]), x),
        'qual_b': cx.field(np.array([10, 11, 12]), x),
        'qual_c': cx.field(np.array([7, 8, 9]), x),
        'qual_d': cx.field(0),
    }
    with self.subTest('match_single_key'):
      select_transform = transforms.SelectKeys('a')
      actual = select_transform(inputs)
      expected = {'a': inputs['a']}
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('match_sequence'):
      select_transform = transforms.SelectKeys(['a', 'qual_d'])
      actual = select_transform(inputs)
      expected = {'a': inputs['a'], 'qual_d': inputs['qual_d']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('match_callable'):
      select_transform = transforms.SelectKeys(lambda x: x.endswith('b'))
      actual = select_transform(inputs)
      expected = {'b': inputs['b'], 'qual_b': inputs['qual_b']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('regex'):
      select_transform = transforms.SelectKeys('qual.*', mode='regex')
      actual = select_transform(inputs)
      expected = {
          'qual_b': inputs['qual_b'],
          'qual_c': inputs['qual_c'],
          'qual_d': inputs['qual_d'],
      }
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('regex_invert'):
      select_transform = transforms.SelectKeys(
          'qual.*', mode='regex', invert=True
      )
      actual = select_transform(inputs)
      expected = {'a': inputs['a'], 'b': inputs['b']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('raises_on_missing_keys'):
      select_transform = transforms.SelectKeys(['a', 'missing'])
      with self.assertRaisesRegex(KeyError, 'Missing keys'):
        select_transform(inputs)

  def test_filter_by_coord(self):
    x = cx.SizedAxis('x', 3)
    special = cx.LabeledAxis('special', np.array([np.e, np.pi]))
    sigma = coordinates.SigmaLevels.equidistant(4)
    pressure = coordinates.PressureLevels.with_13_era5_levels()
    grid = coordinates.LonLatGrid.T21()

    inputs = {
        'field_1': cx.field(np.ones(3), x),
        'field_2': cx.field(np.ones((3, 2)), x, special),
        'field_3': cx.field(np.ones((3, 4)), x, sigma),
        'field_4': cx.field(np.ones((3, 13)), x, pressure),
        'grid_field': cx.field(np.ones(grid.shape), grid),
    }

    with self.subTest('match_coords'):
      filter_transform = transforms.FilterByCoord(coords=special)
      actual = filter_transform(inputs)
      expected = {'field_2': inputs['field_2']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('match_types'):
      filter_transform = transforms.FilterByCoord(
          types=(coordinates.SigmaLevels, coordinates.PressureLevels)
      )
      actual = filter_transform(inputs)
      expected = {'field_3': inputs['field_3'], 'field_4': inputs['field_4']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('match_multidim_types'):
      filter_transform = transforms.FilterByCoord(types=coordinates.LonLatGrid)
      actual = filter_transform(inputs)
      expected = {'grid_field': inputs['grid_field']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('match_both'):
      filter_transform = transforms.FilterByCoord(
          coords=special, types=coordinates.SigmaLevels
      )
      actual = filter_transform(inputs)
      expected = {'field_2': inputs['field_2'], 'field_3': inputs['field_3']}
      chex.assert_trees_all_close(actual, expected)
    with self.subTest('invert'):
      filter_transform = transforms.FilterByCoord(coords=special, invert=True)
      actual = filter_transform(inputs)
      expected = {
          'field_1': inputs['field_1'],
          'field_3': inputs['field_3'],
          'field_4': inputs['field_4'],
          'grid_field': inputs['grid_field'],
      }
      chex.assert_trees_all_close(actual, expected)

  def test_isel(self):
    x = cx.SizedAxis('x', 4)
    y = cx.SizedAxis('y', 3)
    inputs = {
        'field_a': cx.field(np.arange(4), x),
        'field_b': cx.field(np.arange(12).reshape((4, 3)), x, y),
    }

    with self.subTest('valid_indexers'):
      isel_transform = transforms.Isel(indexers={'x': 1})
      actual = isel_transform(inputs)
      expected = {
          'field_a': cx.field(1),
          'field_b': cx.field(np.array([3, 4, 5]), y),
      }
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('unused_indexers'):
      isel_transform = transforms.Isel(indexers={'z': 1})
      with self.assertRaisesRegex(
          ValueError, 'Dimensions .* not found in inputs'
      ):
        isel_transform(inputs)

  def test_sel(self):
    x = cx.LabeledAxis('x', np.array([0.1, 0.5, 1.0, 1.5]))
    y = cx.SizedAxis('y', 3)
    inputs = {
        'field_a': cx.field(np.arange(4) * 10, x),
        'field_b': cx.field(np.arange(12).reshape((4, 3)), x, y),
    }

    with self.subTest('exact_match_no_method'):
      sel_transform = transforms.Sel(indexers={'x': 0.5})
      actual = sel_transform(inputs)
      expected = {
          'field_a': cx.field(10),
          'field_b': cx.field(np.array([3, 4, 5]), y),
      }
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('nearest_match'):
      sel_transform = transforms.Sel(indexers={'x': 0.55}, method='nearest')
      actual = sel_transform(inputs)
      expected = {
          'field_a': cx.field(10.0),
          'field_b': cx.field(np.array([3.0, 4.0, 5.0]), y),
      }
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('unused_indexers_raises'):
      sel_transform = transforms.Sel(indexers={'z': 0.55})
      with self.assertRaisesRegex(
          ValueError, 'Dimensions .* not found in inputs'
      ):
        sel_transform(inputs)

  def test_broadcast(self):
    broadcast_transform = transforms.Broadcast()
    x = cx.SizedAxis('x', 3)
    y = cx.SizedAxis('y', 2)
    inputs = {
        'field_a': cx.field(np.array([1, 2, 3]), x),
        'field_b': cx.field(np.ones((2, 3)), y, x),
    }
    actual = broadcast_transform(inputs)
    expected = {
        'field_a': cx.field(np.array([[1, 2, 3], [1, 2, 3]]), y, x),
        'field_b': cx.field(np.ones((2, 3)), y, x),
    }
    chex.assert_trees_all_close(actual, expected)

  def test_standardize_fields_single_key(self):
    b, x = cx.SizedAxis('batch', 20), cx.SizedAxis('x', 3)
    rng = jax.random.PRNGKey(0)
    data = 0.3 + 0.5 * jax.random.normal(rng, shape=(b.shape + x.shape))
    inputs = {'data': cx.field(data, b, x)}
    normalize = transforms.StandardizeFields(
        shifts=cx.field(np.mean(data)),
        scales=cx.field(np.std(data)),
    )
    out = normalize(inputs)
    np.testing.assert_allclose(np.mean(out['data'].data), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.std(out['data'].data), 1.0, atol=1e-6)
    inverse_normalize = transforms.StandardizeFields(
        shifts=cx.field(np.mean(data)),
        scales=cx.field(np.std(data)),
        from_normalized=True,
    )
    reconstructed = inverse_normalize(out)
    np.testing.assert_allclose(reconstructed['data'].data, data, atol=1e-6)

  def test_standardize_fields_mixed_keys(self):
    b, x = cx.SizedAxis('batch', 20), cx.SizedAxis('x', 3)
    rng_a, rng_c = jax.random.split(jax.random.key(0))
    a = 0.3 + 0.5 * jax.random.normal(rng_a, shape=(b.shape + x.shape))
    c = 0.5 + 0.5 * jax.random.normal(rng_c, shape=(b.shape + x.shape))
    inputs = {'a': cx.field(a, b, x), 'c': cx.field(c, b, x)}
    normalize = transforms.StandardizeFields(
        shifts={
            'a': cx.field(np.mean(a)),
            'c': cx.field(np.mean(c)),
            'unused_ok': cx.field(np.nan),
        },
        scales=cx.field(np.std(a)),  # scale a and c the same.
    )
    out = normalize(inputs)
    np.testing.assert_allclose(np.mean(out['a'].data), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.mean(out['c'].data), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.std(out['a'].data), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        np.std(out['c'].data), np.std(c) / np.std(a), atol=1e-6
    )

  def test_standardize_fields_raises_on_missing_keys(self):
    x = cx.SizedAxis('x', 3)
    inputs = {
        'a': cx.field(np.ones(x.shape), x),
        'b': cx.field(np.ones(x.shape), x),
    }
    normalize = transforms.StandardizeFields(
        shifts={'a': cx.field(np.nan)},  # b is missing.
        scales=cx.field(1.0),
    )
    with self.assertRaises(KeyError):
      normalize(inputs)

  def test_scale_fields_per_key_scales(self):
    x, z = cx.SizedAxis('x', 3), cx.SizedAxis('z', 2)
    inputs = {
        'a': cx.field(np.ones((2, 3)), z, x),
        'b': cx.field(np.ones(x.shape), x),
    }
    scale = transforms.ScaleFields({
        'a': cx.field(np.array([2.0, 0.0]), z),  # per-level, incl. zero mask.
        'b': cx.field(3.0),
        'unused_ok': cx.field(np.nan),
    })
    out = scale(inputs)
    expected = {
        'a': cx.field(np.array([[2.0] * 3, [0.0] * 3]), z, x),
        'b': cx.field(3.0 * np.ones(x.shape), x),
    }
    chex.assert_trees_all_close(out, expected)
    with self.subTest('raises_on_missing_key'):
      with self.assertRaises(KeyError):
        scale({'c': cx.field(np.ones(x.shape), x)})

  def test_stop_gradient(self):
    x = cx.SizedAxis('x', 3)
    stop_grad = transforms.StopGradient()

    def loss_dict(inputs):
      outputs = stop_grad(inputs)
      return jnp.sum(outputs['a'].data)

    inputs_dict = {'a': cx.field(jnp.array([1.0, 2.0, 3.0]), x)}
    grads_dict = jax.grad(loss_dict)(inputs_dict)
    chex.assert_trees_all_close(grads_dict['a'].data, jnp.zeros(3))

    def loss_field(input_field):
      output_field = stop_grad(input_field)
      return jnp.sum(output_field.data)

    input_field = cx.field(jnp.array([1.0, 2.0, 3.0]), x)
    grad_field = jax.grad(loss_field)(input_field)
    chex.assert_trees_all_close(grad_field.data, jnp.zeros(3))

  def test_sequential(self):
    x = cx.SizedAxis('x', 3)

    class AddOne(transforms.TransformABC):

      def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
        return {k: v + 1 for k, v in inputs.items()}

    sequential = transforms.Sequential(
        [transforms.SelectKeys('time', invert=True), AddOne()]
    )
    inputs = {
        'a': cx.field(np.array([1, 2, 3]), x),
        'time': cx.field(np.pi),
    }
    actual = sequential(inputs)
    expected = {'a': cx.field(np.array([2, 3, 4]), x)}
    chex.assert_trees_all_close(actual, expected)

  def test_mean_over_axes(self):
    x, y = cx.SizedAxis('x', 4), cx.SizedAxis('y', 5)
    xy = cx.coords.compose(x, y)
    # Mean of (0+1+2+3)/4 + (0+1+2+3+4)/5 = 1.5 + 2.0 = 3.5
    inputs = {'a': cx.field(np.arange(4)[:, None] + np.arange(5)[None, :], xy)}

    with self.subTest('standard_mean'):
      transform = transforms.ReduceMean(dims=('x', 'y'))
      actual = transform(inputs)
      expected = {'a': cx.field(3.5)}
      chex.assert_trees_all_close(actual, expected)

    grid = coordinates.LonLatGrid.T21()
    lats = np.deg2rad(grid.fields['latitude'].data)
    lons = np.deg2rad(grid.fields['longitude'].data)
    # sin(lat) integrates to 0 over the sphere.
    # sin(lon) integrates to 0 over longitude.
    # 3.0 is the constant offset.
    data = 3.0 + np.sin(lats)[None, :] + np.sin(lons)[:, None]
    inputs_sphere = {'u': cx.field(data, grid)}

    with self.subTest('spherical_mean_lat_lon'):
      transform = transforms.ReduceMean(dims=('latitude', 'longitude'))
      actual = transform(inputs_sphere)
      expected = {'u': cx.field(3.0)}
      chex.assert_trees_all_close(actual, expected, atol=1e-6)

    with self.subTest('spherical_mean_lon'):
      transform = transforms.ReduceMean(dims=('longitude',))
      actual = transform(inputs_sphere)
      # Mean over lon of sin(lon) is 0.
      # Mean over lon of 3.0 + sin(lat) is 3.0 + sin(lat).
      expected_data = 3.0 + np.sin(lats)
      expected = {'u': cx.field(expected_data, grid.axes[1])}
      chex.assert_trees_all_close(actual, expected, atol=1e-6)

    with self.subTest('spherical_mean_lat'):
      transform = transforms.ReduceMean(dims=('latitude',))
      actual = transform(inputs_sphere)
      # Mean over lat of sin(lat) is 0.
      # Mean over lat of 3.0 + sin(lon) is 3.0 + sin(lon).
      expected_data = 3.0 + np.sin(lons)
      expected = {'u': cx.field(expected_data, grid.axes[0])}
      chex.assert_trees_all_close(actual, expected, atol=1e-6)

    with self.subTest('spherical_mean_lat_and_pressure'):
      p = cx.SizedAxis('pressure', 2)
      # Create data that varies along pressure: 1.0 at index 0, 2.0 at index 1.
      data_varying = np.ones(p.shape + grid.shape)
      data_varying[1, ...] = 2.0
      inputs_sphere_p = {'u': cx.field(data_varying, p, grid)}

      # Should average over lat (spatial) then mean over pressure (arithmetic).
      # Spatial mean of a constant field is the constant.
      # Mean of 1.0 and 2.0 is 1.5.
      transform = transforms.ReduceMean(dims=('latitude', 'pressure'))
      actual = transform(inputs_sphere_p)
      expected = {
          'u': cx.field(np.ones(grid.axes[0].shape) * 1.5, grid.axes[0])
      }
      chex.assert_trees_all_close(actual, expected)

  def test_mask_by_threshold(self):
    x = cx.LabeledAxis('x', np.linspace(0, 1, 10))
    inputs = {
        'mask': x.fields['x'],  # will mask by values of x coordinates.
        'u': cx.field(np.ones(x.shape), x),
        'v': cx.field(np.arange(x.shape[0]), x),
    }
    with self.subTest('_below'):
      mask = transforms.ApplyOverMasks(
          compute_masks=transforms.ComputeMasks(
              compute_mask_method='below',
              threshold_value=0.6,
              mask_keys=('mask',),
          ),
          transform=transforms.SelectKeys('mask', invert=True),
          default_mask_key='mask',
          apply_mask_method='zero_multiply',
      )
      actual = mask(inputs)
      expected = {
          'u': inputs['u'] * (x.fields['x'] >= 0.6).astype(np.float32),
          'v': inputs['v'] * (x.fields['x'] >= 0.6).astype(np.float32),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('_above'):
      mask = transforms.ApplyOverMasks(
          compute_masks=transforms.ComputeMasks(
              compute_mask_method='above',
              threshold_value=0.3,
              mask_keys=('mask',),
          ),
          transform=transforms.SelectKeys('mask', invert=True),
          default_mask_key='mask',
          apply_mask_method='zero_multiply',
      )
      actual = mask(inputs)
      expected = {
          'u': inputs['u'] * (x.fields['x'] <= 0.3).astype(np.float32),
          'v': inputs['v'] * (x.fields['x'] <= 0.3).astype(np.float32),
      }
      chex.assert_trees_all_equal(actual, expected)

  def test_mask_explicit_scale(self):
    x = cx.LabeledAxis('x', np.linspace(0, 1, 10))
    inputs = {
        'mask': x.fields['x'] ** 2 < 0.64,
        'u': cx.field(np.ones(x.shape), x),
        'v': cx.field(np.arange(x.shape[0]), x),
    }
    mask = transforms.ApplyOverMasks(
        compute_masks=transforms.ComputeMasks(
            compute_mask_method='as_bool',
            threshold_value=None,
            mask_keys=('mask',),
        ),
        transform=transforms.SelectKeys(
            r'(?!mask).*', mode='regex', strict=False
        ),
        default_mask_key='mask',
        apply_mask_method='zero_multiply',
    )
    actual = mask(inputs)
    expected = {
        'u': inputs['u'] * ~inputs['mask'],
        'v': inputs['v'] * ~inputs['mask'],
    }
    chex.assert_trees_all_equal(actual, expected)

  def test_mask_nan_to_0(self):
    x = cx.LabeledAxis('x', np.linspace(0, 1, 4))
    y = cx.SizedAxis('y', 10)
    xy = cx.coords.compose(x, y)
    mask = cx.field(np.array([0.1, np.nan, 10.4, np.nan]), x)
    one_hot_mask = cx.field(np.array([1.0, np.nan, 1.0, np.nan]), x)
    inputs = {
        'mask': mask,
        'nan_at_mask': one_hot_mask * cx.field(np.ones(xy.shape), xy),
        'no_nans': cx.field(np.arange(x.shape[0]), x),  # no nan in v.
        'all_nans': cx.field(np.ones(x.shape) * np.nan, x),
    }
    mask = transforms.ApplyOverMasks(
        compute_masks=transforms.ComputeMasks(
            compute_mask_method='isnan',
            threshold_value=None,
            mask_keys=('mask',),
        ),
        transform=transforms.SelectKeys(
            r'(?!mask).*', mode='regex', strict=False
        ),
        default_mask_key='mask',
        apply_mask_method='nan_to_0',
    )
    actual = mask(inputs)
    with self.subTest('nans_are_zeros_under_mask'):
      y_zeros = np.zeros(y.shape)
      np.testing.assert_allclose(actual['nan_at_mask'].data[1, :], y_zeros)
      np.testing.assert_allclose(actual['nan_at_mask'].data[3, :], y_zeros)
      np.testing.assert_allclose(actual['all_nans'].data[1], 0.0)
      np.testing.assert_allclose(actual['all_nans'].data[3], 0.0)
    with self.subTest('non_nans_unaffected'):
      np.testing.assert_allclose(actual['no_nans'].data, inputs['no_nans'].data)
    with self.subTest('same_values_outside_of_mask'):
      y_ones = np.ones(y.shape)
      np.testing.assert_allclose(actual['nan_at_mask'].data[0, :], y_ones)
      np.testing.assert_allclose(actual['all_nans'].data[0], np.nan)

  def test_mask_custom_function(self):
    x = cx.LabeledAxis('x', np.linspace(0, 1, 4))
    mask = cx.field(np.array([1.0, 0.0, 1.0, 0.0]), x)
    inputs = {
        'mask': mask,
        'u': cx.field(np.array([1.0, 2.0, 3.0, 4.0]), x),
    }

    def add_ten(x, m):
      # x + 10 over mask m
      return cx.cmap(lambda a, b: jnp.where(b, a + 10.0, a))(x, m)

    mask_transform = transforms.ApplyOverMasks(
        compute_masks=transforms.ComputeMasks(
            compute_mask_method='above',
            threshold_value=0.5,
            mask_keys=('mask',),
        ),
        transform=transforms.SelectKeys(
            r'(?!mask).*', mode='regex', strict=False
        ),
        default_mask_key='mask',
        apply_mask_method=add_ten,
    )
    actual = mask_transform(inputs)
    # Mask is True at indices 0 and 2.
    expected = {'u': cx.field(np.array([11.0, 2.0, 13.0, 4.0]), x)}
    chex.assert_trees_all_equal(actual, expected)

  def test_clip_wavenumbers(self):
    """Tests that ClipWavenumbers works as expected."""
    ylm_grid_21 = coordinates.SphericalHarmonicGrid.T21()
    ylm_grid_31 = coordinates.SphericalHarmonicGrid.TL31()
    ylm_dims = 'longitude_wavenumber', 'total_wavenumber'
    inputs = {
        'u': cx.field(np.ones(ylm_grid_21.shape), ylm_grid_21),
        'v': cx.field(np.ones(ylm_grid_31.shape), ylm_grid_31),
        'skipped': cx.field(np.ones(ylm_grid_21.shape), *ylm_dims),
    }
    ls_21 = ylm_grid_21.fields['total_wavenumber']
    ls_31 = ylm_grid_31.fields['total_wavenumber']
    make_mask = lambda x, n: (np.arange(x.size) <= (x.max() - n)).astype(int)
    make_mask = cx.cmap(make_mask)
    clip_mask_21 = make_mask(ls_21.untag(*ls_21.axes), 3).tag(*ls_21.axes)
    clip_mask_31 = make_mask(ls_31.untag(*ls_31.axes), 5).tag(*ls_31.axes)
    expected = {
        'u': inputs['u'] * clip_mask_21,
        'v': inputs['v'] * clip_mask_31,
        'skipped': inputs['skipped'],
    }
    clip_transform = transforms.ClipWavenumbers(
        wavenumbers_for_grid={ylm_grid_21: 3, ylm_grid_31: 5},
        skip_missing=True,
    )
    actual = clip_transform(inputs)
    chex.assert_trees_all_equal(actual, expected)

    with self.subTest('raises_error_if_no_match'):
      clip_transform = transforms.ClipWavenumbers(
          wavenumbers_for_grid={ylm_grid_21: 3, ylm_grid_31: 5},
          skip_missing=False,
      )
      with self.assertRaisesRegex(ValueError, 'No matching grid for'):
        clip_transform(inputs)

  def test_apply_modal_filter(self):
    nodal_grid = coordinates.LonLatGrid.T21()
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(nodal_grid, ylm_grid)
    f1 = spatial_filters.ExponentialModalFilter(
        ylm_map, attenuation=4.0, order=1
    )
    f2 = spatial_filters.ExponentialModalFilter(
        ylm_map, attenuation=2.0, order=1
    )
    u = cx.field(np.ones(ylm_grid.shape), ylm_grid)
    s = cx.field(1.0)

    with self.subTest('single_filter'):
      tx = transforms.ApplyModalFilter(f1)
      actual = tx({'u': u})
      cx.testing.assert_fields_allclose(actual['u'], f1.filter_modal(u))

    with self.subTest('sequential_modal_filter'):
      sequential_filter = spatial_filters.SequentialModalFilter(
          filters=[f1, f2], ylm_map=ylm_map
      )
      tx = transforms.ApplyModalFilter(sequential_filter)
      actual = tx({'u': u})
      expected_u = f2.filter_modal(f1.filter_modal(u))
      cx.testing.assert_fields_allclose(actual['u'], expected_u)

    with self.subTest('skip_missing_true'):
      tx = transforms.ApplyModalFilter(f1, skip_missing=True)
      actual = tx({'u': u, 's': s})
      cx.testing.assert_fields_allclose(actual['u'], f1.filter_modal(u))
      cx.testing.assert_fields_equal(actual['s'], s)

    with self.subTest('skip_missing_false_raises'):
      tx = transforms.ApplyModalFilter(f1, skip_missing=False)
      with self.assertRaises(ValueError):
        tx({'u': u, 's': s})

    with self.subTest('warns_if_wrapped_filter_skips_missing'):
      skipping_filter = spatial_filters.ExponentialModalFilter(
          ylm_map, skip_missing=True
      )
      with self.assertNoLogs(level='WARNING'):
        transforms.ApplyModalFilter(f1, skip_missing=True)
        transforms.ApplyModalFilter(skipping_filter, skip_missing=True)
      with self.assertLogs(level='WARNING'):
        tx = transforms.ApplyModalFilter(skipping_filter, skip_missing=False)
      cx.testing.assert_fields_equal(tx({'s': s})['s'], s)

  def test_to_modal(self):
    nodal_grid = coordinates.LonLatGrid.T21()
    inputs = {
        'u': cx.field(np.ones(nodal_grid.shape), nodal_grid),
    }
    with self.subTest('fixed_ylm_mapping_cubic'):
      ylm_grid = coordinates.SphericalHarmonicGrid.T21()
      ylm_map = spherical_harmonics.FixedYlmMapping(nodal_grid, ylm_grid)
      to_modal = transforms.ToModal(ylm_map)
      actual_out_grid = cx.get_coordinate(to_modal(inputs)['u'])
      expected_ylm_grid = ylm_grid
      self.assertEqual(actual_out_grid, expected_ylm_grid)

    with self.subTest('fixed_ylm_mapping_linear'):
      ylm_grid = coordinates.SphericalHarmonicGrid.TL31()
      ylm_map = spherical_harmonics.FixedYlmMapping(nodal_grid, ylm_grid)
      to_modal = transforms.ToModal(ylm_map)
      actual_out_grid = cx.get_coordinate(to_modal(inputs)['u'])
      expected_ylm_grid = ylm_grid
      self.assertEqual(actual_out_grid, expected_ylm_grid)

    with self.subTest('ylm_mapper_cubic'):
      ylm_mapper = spherical_harmonics.YlmMapper(truncation_rule='cubic')
      to_modal = transforms.ToModal(ylm_mapper)
      actual_out_grid = cx.get_coordinate(to_modal(inputs)['u'])
      expected_ylm_grid = coordinates.SphericalHarmonicGrid.T21()
      self.assertEqual(actual_out_grid, expected_ylm_grid)

    with self.subTest('ylm_mapper_linear'):
      ylm_mapper = spherical_harmonics.YlmMapper(truncation_rule='linear')
      to_modal = transforms.ToModal(ylm_mapper)
      actual_out_grid = cx.get_coordinate(to_modal(inputs)['u'])
      expected_ylm_grid = coordinates.SphericalHarmonicGrid.TL31()
      self.assertEqual(actual_out_grid, expected_ylm_grid)

  def test_to_nodal(self):
    cubic_ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    linear_ylm_grid = coordinates.SphericalHarmonicGrid.TL31()
    cubic_inputs = {
        'u': cx.field(np.ones(cubic_ylm_grid.shape), cubic_ylm_grid),
    }
    linear_inputs = {
        'u': cx.field(np.ones(linear_ylm_grid.shape), linear_ylm_grid),
    }
    grid = coordinates.LonLatGrid.T21()
    with self.subTest('fixed_ylm_mapping'):
      ylm_map = spherical_harmonics.FixedYlmMapping(grid, cubic_ylm_grid)
      to_nodal = transforms.ToNodal(ylm_map)
      actual_out_grid = cx.get_coordinate(to_nodal(cubic_inputs)['u'])
      self.assertEqual(actual_out_grid, grid)
      # transforming from linear inputs.
      ylm_map = spherical_harmonics.FixedYlmMapping(grid, linear_ylm_grid)
      to_nodal = transforms.ToNodal(ylm_map)
      actual_out_grid = cx.get_coordinate(to_nodal(linear_inputs)['u'])
      self.assertEqual(actual_out_grid, grid)

    with self.subTest('ylm_mapper'):
      ylm_mapper = spherical_harmonics.YlmMapper(truncation_rule='cubic')
      to_nodal = transforms.ToNodal(ylm_mapper)
      actual_out_grid = cx.get_coordinate(to_nodal(cubic_inputs)['u'])
      self.assertEqual(actual_out_grid, grid)
      # transforming from linear inputs.
      ylm_mapper = spherical_harmonics.YlmMapper(truncation_rule='linear')
      to_nodal = transforms.ToNodal(ylm_mapper)
      actual_out_grid = cx.get_coordinate(to_nodal(linear_inputs)['u'])
      self.assertEqual(actual_out_grid, grid)

  def test_nodal_to_modal(self):
    nodal_grid = coordinates.LonLatGrid.T21()
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(nodal_grid, ylm_grid)
    scalar_field = cx.field(1.0)
    inputs = {
        'u': cx.field(np.ones(nodal_grid.shape), nodal_grid),
        's': scalar_field,
    }

    with self.subTest('include_remaining_false'):
      nodal_to_modal = transforms.NodalToModal(ylm_map, include_remaining=False)
      out = nodal_to_modal(inputs)
      self.assertIn('u', out)
      self.assertNotIn('s', out)
      self.assertEqual(cx.get_coordinate(out['u']), ylm_grid)

    with self.subTest('include_remaining_true'):
      nodal_to_modal = transforms.NodalToModal(ylm_map, include_remaining=True)
      out = nodal_to_modal(inputs)
      self.assertIn('u', out)
      self.assertIn('s', out)
      self.assertEqual(cx.get_coordinate(out['u']), ylm_grid)
      self.assertEqual(out['s'], scalar_field)

  def test_modal_to_nodal(self):
    nodal_grid = coordinates.LonLatGrid.T21()
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(nodal_grid, ylm_grid)
    scalar_field = cx.field(1.0)
    inputs = {
        'u': cx.field(np.ones(ylm_grid.shape), ylm_grid),
        's': scalar_field,
    }

    with self.subTest('include_remaining_false'):
      modal_to_nodal = transforms.ModalToNodal(ylm_map, include_remaining=False)
      out = modal_to_nodal(inputs)
      self.assertIn('u', out)
      self.assertNotIn('s', out)
      self.assertEqual(cx.get_coordinate(out['u']), nodal_grid)

    with self.subTest('include_remaining_true'):
      modal_to_nodal = transforms.ModalToNodal(ylm_map, include_remaining=True)
      out = modal_to_nodal(inputs)
      self.assertIn('u', out)
      self.assertIn('s', out)
      self.assertEqual(cx.get_coordinate(out['u']), nodal_grid)
      self.assertEqual(out['s'], scalar_field)

  def test_insert_axis(self):
    x = cx.SizedAxis('x', 3)
    y = cx.SizedAxis('y', 2)
    inputs = {'field_a': cx.field(np.array([1, 2, 3]), x)}

    with self.subTest('insert_by_index'):
      # Insert 'y' at index 0 (before 'x')
      insert_y = transforms.ExpandDims(axis=y, loc=0)
      actual = insert_y(inputs)
      expected = {'field_a': cx.field(np.array([[1, 2, 3], [1, 2, 3]]), y, x)}
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('insert_by_name'):
      # Insert 'y' at loc 'x' (before 'x')
      insert_y = transforms.ExpandDims(axis=y, loc='x')
      actual = insert_y(inputs)
      expected = {'field_a': cx.field(np.array([[1, 2, 3], [1, 2, 3]]), y, x)}
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('insert_at_end'):
      # Insert 'y' at index 1 (after 'x')
      insert_y = transforms.ExpandDims(axis=y, loc=1)
      actual = insert_y(inputs)
      expected = {'field_a': cx.field(np.array([[1, 1], [2, 2], [3, 3]]), x, y)}
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('raises_if_missing'):
      insert_y = transforms.ExpandDims(axis=y, loc='z')
      with self.assertRaisesRegex(ValueError, 'Axis z not present'):
        insert_y(inputs)

  def test_split_axis(self):
    x = cx.SizedAxis('x', 2)
    y = cx.SizedAxis('y', 3)
    inputs = {
        'a': cx.field(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), y, x),
        'b': cx.field(np.array([7.0, 8.0]), x),
        'c': cx.field(np.array([9.0]), cx.SizedAxis('z', 1)),
    }

    with self.subTest('axis_and_specific_keys'):
      tx1 = transforms.SplitAxis(
          axis=x,
          keys=['a', 'b'],
          split_names=['d_0', 'd_1', 'g_0', 'g_1'],
      )
      out1 = tx1(inputs)
      expected_keys = ['d_0', 'd_1', 'g_0', 'g_1']
      self.assertCountEqual(list(out1.keys()), expected_keys)
      cx.testing.assert_fields_allclose(
          out1['d_0'], cx.field(np.array([1.0, 3.0, 5.0]), y)
      )
      cx.testing.assert_fields_allclose(out1['g_0'], cx.field(np.array(7.0)))

    with self.subTest('string_axis_and_default_split_names'):
      tx2 = transforms.SplitAxis(axis='x', keys='a', include_remaining=True)
      out2 = tx2(inputs)
      expected_keys = ['a_0', 'a_1', 'b', 'c']
      self.assertCountEqual(list(out2.keys()), expected_keys)
      cx.testing.assert_fields_allclose(
          out2['a_0'], cx.field(np.array([1.0, 3.0, 5.0]), y)
      )
      cx.testing.assert_fields_allclose(
          out2['a_1'], cx.field(np.array([2.0, 4.0, 6.0]), y)
      )
      cx.testing.assert_fields_allclose(out2['b'], inputs['b'])
      cx.testing.assert_fields_allclose(out2['c'], inputs['c'])

  def test_order_as(self):
    x, y, z = cx.SizedAxis('x', 2), cx.SizedAxis('y', 3), cx.SizedAxis('z', 4)
    f = cx.field(np.zeros((2, 3, 4)), x, y, z)
    for dims_order in [('z', ...), ('z', '...'), (z, '...')]:
      with self.subTest(str(dims_order)):
        actual = transforms.OrderAs(dims_order)({'f': f})['f']
        cx.testing.assert_fields_equal(actual, f.order_as(z, ...))

  def test_order_as_serializes_ellipsis_string(self):
    z = cx.SizedAxis('z', 4)
    z_cfg = fdl.Config(cx.SizedAxis, 'z', 4)
    cfg = fdl.Config(transforms.OrderAs, ('...', z_cfg))
    order_as = fdl.build(serialization.load_json(serialization.dump_json(cfg)))
    f = cx.field(np.zeros((4, 2)), z, 'x')
    self.assertEqual(order_as(f).dims, ('x', 'z'))

  def test_apply_to_keys(self):
    x = cx.SizedAxis('x', 3)
    inputs = {
        'a': cx.field(np.array([1.0, 2.0, 3.0]), x),
        'b': cx.field(np.array([4.0, 5.0, 6.0]), x),
    }
    shift_and_norm = transforms.StandardizeFields(
        shifts=cx.field(1.0), scales=cx.field(2.0)
    )
    apply_to_a = transforms.ApplyToKeys(transform=shift_and_norm, keys=['a'])
    actual = apply_to_a(inputs)
    expected = {
        'a': cx.field(np.array([0.0, 0.5, 1.0]), x),
        'b': inputs['b'],
    }
    chex.assert_trees_all_close(actual, expected)

  def test_apply_to_keys_non_strict(self):
    x = cx.SizedAxis('x', 2)
    a = cx.field(np.array([1.0, 2.0]), x)
    scale_b = transforms.ApplyToKeys(
        transforms.ScaleFields(cx.field(2.0)), 'b', strict=False
    )
    actual = scale_b({'a': a, 'b': a})
    chex.assert_trees_all_close(actual, {'a': a, 'b': 2.0 * a})
    chex.assert_trees_all_close(scale_b({'a': a}), {'a': a})
    # Without selected keys the transform is skipped, not called on `{}`.
    broadcast_b = transforms.ApplyToKeys(
        transforms.Broadcast(), 'b', strict=False
    )
    chex.assert_trees_all_close(broadcast_b({'a': a}), {'a': a})

  def test_apply_with_filter(self):
    x = cx.SizedAxis('x', 3)
    y = cx.SizedAxis('y', 4)
    inputs = {
        'a': cx.field(np.array([1.0, 2.0, 3.0]), x),
        'b': cx.field(np.zeros((3, 4)), x, y),
    }
    shift_and_norm = transforms.StandardizeFields(
        shifts=cx.field(1.0), scales=cx.field(2.0)
    )
    apply_to_x_only = transforms.ApplyToFilteredKeys(
        transform=shift_and_norm, coords=x, invert=False
    )
    # sle t fields that have `x` axis (i.e. both 'a' and 'b').
    actual_all = apply_to_x_only(inputs)
    expected_all = {
        'a': cx.field(np.array([0.0, 0.5, 1.0]), x),
        'b': cx.field(np.full((3, 4), -0.5), x, y),
    }
    chex.assert_trees_all_close(actual_all, expected_all)

    # select only fields that have `y` axis (i.e. 'b').
    apply_to_y = transforms.ApplyToFilteredKeys(shift_and_norm, y)
    actual_y = apply_to_y(inputs)
    expected_y = {
        'a': inputs['a'],
        'b': cx.field(np.full((3, 4), -0.5), x, y),
    }
    chex.assert_trees_all_close(actual_y, expected_y)
    # with invert=True to coords=y, it should apply to 'a' only.
    apply_not_y = transforms.ApplyToFilteredKeys(
        transform=shift_and_norm, coords=y, invert=True
    )
    actual_not_y = apply_not_y(inputs)
    expected_not_y = {
        'a': cx.field(np.array([0.0, 0.5, 1.0]), x),
        'b': inputs['b'],
    }
    chex.assert_trees_all_close(actual_not_y, expected_not_y)

  def test_switch_on_keys(self):
    x = cx.SizedAxis('x', 3)
    a = cx.field(np.array([1.0, 2.0, 3.0]), x)
    b = cx.field(np.array([4.0, 5.0, 6.0]), x)
    default = cx.field(np.zeros(3), x)
    double_a = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.ScaleFields(cx.field(2.0)),
        transforms.RenameKeys({'a': 'out'}),
    ])
    transform = transforms.SwitchOnKeys(
        transform=double_a,
        keys='a',
        otherwise=transforms.PrescribedFields({'out': default}),
    )
    with self.subTest('present'):
      actual = transform({'a': a, 'b': b})
      chex.assert_trees_all_close(actual, {'out': 2.0 * a})
    with self.subTest('missing'):
      actual = transform({'b': b})
      chex.assert_trees_all_close(actual, {'out': default})
    with self.subTest('resolved_at_trace_time'):
      actual = nnx.jit(lambda tx, inputs: tx(inputs))(transform, {'a': a})
      chex.assert_trees_all_close(actual, {'out': 2.0 * a})
    with self.subTest('all_keys_are_required'):
      both = transforms.SwitchOnKeys(transforms.Identity(), keys=('a', 'b'))
      self.assertEqual(set(both({'a': a, 'b': b})), {'a', 'b'})
      # `otherwise` returns an empty dict by default.
      self.assertEqual(both({'a': a}), {})
    with self.subTest('deprecated_alias'):
      self.assertIs(transforms.ApplyIfPresent, transforms.SwitchOnKeys)

  def test_apply_fn_to_keys(self):
    x = cx.SizedAxis('x', 3)
    inputs = {
        'a': cx.field(np.array([1.0, 2.0, 3.0]), x),
        'b': cx.field(np.array([4.0, 5.0, 6.0]), x),
    }
    double_fn = lambda x: x * 2.0
    apply_to_a = transforms.ApplyFnToKeys(double_fn, ['a'])
    actual = apply_to_a(inputs)
    expected = {'a': cx.field(np.array([2.0, 4.0, 6.0]), x)}
    chex.assert_trees_all_close(actual, expected)

    apply_to_b_keep_a = transforms.ApplyFnToKeys(
        double_fn, ['b'], include_remaining=True
    )
    actual = apply_to_b_keep_a(inputs)
    expected = {
        'a': cx.field(np.array([1.0, 2.0, 3.0]), x),
        'b': cx.field(np.array([8.0, 10.0, 12.0]), x),
    }
    chex.assert_trees_all_close(actual, expected)

  def test_apply_over_axis_with_scan(self):
    nodal_grid = coordinates.LonLatGrid.T21()
    modal_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(nodal_grid, modal_grid)
    to_modal = transforms.ToModal(ylm_map)
    time = cx.SizedAxis('time', 5)
    inputs = {
        'u': cx.field(np.ones(time.shape + nodal_grid.shape), time, nodal_grid),
    }
    expected = to_modal(inputs)
    scan_transform = transforms.ScanOverAxis(transform=to_modal, axis='time')
    actual = scan_transform(inputs)
    chex.assert_trees_all_close(actual, expected, atol=1e-6)

  def test_regrid_conservative(self):
    source_grid = coordinates.LonLatGrid.TL63()
    target_grid = coordinates.LonLatGrid.T21()
    inputs = {'u': cx.field(np.ones(source_grid.shape), source_grid)}
    transform = transforms.Regrid(
        regridder=interpolators.ConservativeRegridder(target_grid)
    )
    expected = {'u': cx.field(np.ones(target_grid.shape), target_grid)}
    actual = transform(inputs)
    chex.assert_trees_all_close(actual, expected)

  def test_regrid_supports_lon_lat_to_swath_interpolator_on_dicts(self):
    grid = coordinates.LonLatGrid.T21()
    patch = coordinates.SwathPatch(
        scanlines=3, fov=4, max_scan_angle=30.0, satellite_altitude_km=833.0
    )
    lons = grid.fields['longitude'].broadcast_like(grid)
    lon_q = cx.field(
        np.broadcast_to(np.linspace(10.0, 40.0, 4, dtype=np.float32), (3, 4)),
        patch,
    )
    lat_q = cx.field(
        np.broadcast_to(
            np.linspace(-15.0, 15.0, 3, dtype=np.float32)[:, None], (3, 4)
        ),
        patch,
    )
    regrid_tx = transforms.Regrid(
        interpolators.LonLatToSwathInterpolator(method='bilinear')
    )
    out = regrid_tx({'u': lons, 'longitude': lon_q, 'latitude': lat_q})
    self.assertEqual(list(out.keys()), ['u'])
    self.assertEqual(out['u'].coordinate, patch)
    np.testing.assert_allclose(out['u'].data, lon_q.data, atol=1e-4)

  @parameterized.named_parameters(
      dict(testcase_name='scale_10', scale=10.0, atol_identity=1e-1),
      dict(testcase_name='scale_100', scale=100.0, atol_identity=1),
  )
  def test_tanh_clip(self, scale: float, atol_identity: float):
    x_size = 11
    x = cx.SizedAxis('x', x_size)
    inputs = {
        'in_range': cx.field(np.linspace(-scale * 0.3, scale * 0.3, x_size), x),
        'out_of_range': cx.field(np.linspace(-scale * 2, scale * 2, x_size), x),
    }
    transform_instance = transforms.TanhClip(scale=scale)
    clipped = transform_instance(inputs)

    with self.subTest('valid_range'):
      for k, v in clipped.items():
        np.testing.assert_array_less(v.data, scale, err_msg=f'failed_for_{k=}')
        np.testing.assert_array_less(-v.data, scale, err_msg=f'failed_for_{k=}')

    with self.subTest('near_identity_in_range'):
      np.testing.assert_allclose(
          clipped['in_range'].data, inputs['in_range'].data, atol=atol_identity
      )

  def test_streaming_stats_norm(self):
    batch = cx.SizedAxis('batch', 20)
    level = cx.SizedAxis('level', 5)
    pressure = cx.SizedAxis('pressure', 7)

    rng = jax.random.PRNGKey(42)
    u_data = jax.random.normal(rng, (batch.size, level.size))
    v_data = jax.random.normal(rng, (batch.size, pressure.size)) + 5.0
    inputs = {
        'u': cx.field(u_data, batch, level),
        'v': cx.field(v_data, batch, pressure),
    }

    with self.subTest('explicit_constructor'):
      norm = transforms.StreamNorm(
          norm_coords={'u': level, 'v': pressure},
          update_stats=True,
          epsilon=0.0,
      )
      _ = norm(inputs)
      norm.update_stats = False
      outputs = norm(inputs)

      # Verify u statistics (normalized over batch, independent per level)
      u_out = outputs['u'].data
      np.testing.assert_allclose(np.mean(u_out, axis=0), 0.0, atol=1e-5)
      np.testing.assert_allclose(np.var(u_out, axis=0, ddof=1), 1.0, atol=1e-5)

      # Verify v statistics (normalized over batch, independent per pressure)
      v_out = outputs['v'].data
      np.testing.assert_allclose(np.mean(v_out, axis=0), 0.0, atol=1e-5)
      np.testing.assert_allclose(np.var(v_out, axis=0, ddof=1), 1.0, atol=1e-5)

    with self.subTest('for_inputs_struct'):
      norm = transforms.StreamNorm.for_inputs_struct(
          inputs,
          independent_axes=(level, pressure),
          update_stats=True,
          epsilon=0.0,
      )
      _ = norm(inputs)
      norm.update_stats = False
      outputs = norm(inputs)

      u_out = outputs['u'].data
      np.testing.assert_allclose(np.mean(u_out, axis=0), 0.0, atol=1e-5)
      np.testing.assert_allclose(np.var(u_out, axis=0, ddof=1), 1.0, atol=1e-5)

      v_out = outputs['v'].data
      np.testing.assert_allclose(np.mean(v_out, axis=0), 0.0, atol=1e-5)
      np.testing.assert_allclose(np.var(v_out, axis=0, ddof=1), 1.0, atol=1e-5)

  def test_streaming_stats_norm_with_mask(self):
    rng = np.random.RandomState(42)
    data = rng.normal(size=(10, 4))  # Data with mean 0.
    data[0, 0] = 1e6  # Add an outlier that will be masked out.
    mask_data = np.ones((10, 4), dtype=bool)
    mask_data[0, 0] = False  # Mask must be False to skip data points.
    inputs = {
        'u': cx.field(data, 't', 'x'),
        'outlier_mask': cx.field(mask_data, 't', 'x'),
    }
    make_masks_transform = transforms.SelectKeys('outlier_mask')
    norm = transforms.StreamNorm(
        norm_coords={'u': cx.Scalar()},
        update_stats=True,
        compute_masks=make_masks_transform,
        shared_mask_key='outlier_mask',
        epsilon=0.0,
        skip_unspecified=True,
    )
    outputs = norm(inputs)
    relevant_outputs = outputs['u'].data.ravel()[1:]  # skip the outlier.
    np.testing.assert_allclose(np.mean(relevant_outputs), 0.0, atol=1e-4)
    np.testing.assert_allclose(np.var(relevant_outputs, ddof=1), 1.0, atol=1e-4)

  def test_streaming_stats_norm_with_dict_mask(self):
    rng = np.random.RandomState(42)
    u_data = rng.normal(size=(10, 4))
    v_data = rng.normal(size=(10, 4))
    u_data[0, 0] = 1e6  # outlier
    v_data[1, 1] = 1e6  # outlier

    mask_u = np.ones((10, 4), dtype=bool)
    mask_u[0, 0] = False
    mask_v = np.ones((10, 4), dtype=bool)
    mask_v[1, 1] = False

    inputs = {'u': cx.field(u_data, 't', 'x'), 'v': cx.field(v_data, 't', 'x')}
    compute_masks = transforms.PrescribedFields({
        'u': cx.field(mask_u, 't', 'x'),
        'v': cx.field(mask_v, 't', 'x'),
    })

    norm = transforms.StreamNorm(
        norm_coords={'u': cx.Scalar(), 'v': cx.Scalar()},
        update_stats=True,
        compute_masks=compute_masks,
        epsilon=0.0,
        skip_unspecified=True,
    )
    _ = norm(inputs)  # Update stats.
    means, vars_ = norm.stream_norm.stats(ddof=1)
    expected_mean_u = cx.field(
        np.mean(np.delete(u_data.ravel(), 0)), cx.Scalar()
    )
    expected_var_u = cx.field(
        np.var(np.delete(u_data.ravel(), 0), ddof=1), cx.Scalar()
    )
    cx.testing.assert_fields_allclose(means['u'], expected_mean_u, atol=1e-4)
    cx.testing.assert_fields_allclose(vars_['u'], expected_var_u, atol=1e-4)

    expected_mean_v = cx.field(
        np.mean(np.delete(v_data.ravel(), 5)), cx.Scalar()
    )
    expected_var_v = cx.field(
        np.var(np.delete(v_data.ravel(), 5), ddof=1), cx.Scalar()
    )
    cx.testing.assert_fields_allclose(means['v'], expected_mean_v, atol=1e-4)
    cx.testing.assert_fields_allclose(vars_['v'], expected_var_v, atol=1e-4)

  def test_streaming_stats_norm_with_shared_mask_key(self):
    rng = np.random.RandomState(42)
    u_data = rng.normal(size=(10, 4))
    v_data = rng.normal(size=(10, 4))
    u_data[0, 0] = 1e6  # outlier

    mask_shared = np.ones((10, 4), dtype=bool)
    mask_shared[0, 0] = False

    inputs = {'u': cx.field(u_data, 't', 'x'), 'v': cx.field(v_data, 't', 'x')}

    compute_masks = transforms.PrescribedFields({
        'key_to_use_as_mask': cx.field(mask_shared, 't', 'x'),
        'unused_entry': cx.field(np.ones((10, 4), dtype=bool), 't', 'x'),
    })

    norm = transforms.StreamNorm(
        norm_coords={'u': cx.Scalar(), 'v': cx.Scalar()},
        update_stats=True,
        compute_masks=compute_masks,
        shared_mask_key='key_to_use_as_mask',
        epsilon=0.0,
        skip_unspecified=True,
    )
    _ = norm(inputs)  # Update stats.
    means, vars_ = norm.stream_norm.stats(ddof=1)

    expected_mean_u = cx.field(
        np.mean(np.delete(u_data.ravel(), 0)), cx.Scalar()
    )
    expected_var_u = cx.field(
        np.var(np.delete(u_data.ravel(), 0), ddof=1), cx.Scalar()
    )
    cx.testing.assert_fields_allclose(means['u'], expected_mean_u, atol=1e-4)
    cx.testing.assert_fields_allclose(vars_['u'], expected_var_u, atol=1e-4)

    expected_mean_v = cx.field(
        np.mean(np.delete(v_data.ravel(), 0)), cx.Scalar()
    )
    expected_var_v = cx.field(
        np.var(np.delete(v_data.ravel(), 0), ddof=1), cx.Scalar()
    )
    cx.testing.assert_fields_allclose(means['v'], expected_mean_v, atol=1e-4)
    cx.testing.assert_fields_allclose(vars_['v'], expected_var_v, atol=1e-4)

  def test_scale_to_match_coarse_fields(self):
    hres_grid = coordinates.LonLatGrid.TL63()
    coarse_grid = coordinates.LonLatGrid.T21()
    keys = ['precip', 'temp']
    hres_ones = cx.field(np.ones(hres_grid.shape, dtype=np.float32), hres_grid)
    coarse_twos = cx.field(
        np.ones(coarse_grid.shape, dtype=np.float32) * 2.0, coarse_grid
    )
    inputs = {
        'hres_precip': hres_ones,
        'hres_temp': hres_ones,
        'coarse_precip': coarse_twos,
        'coarse_temp': coarse_twos,
    }
    raw_hres_transform = transforms.Sequential([
        transforms.SelectKeys('hres_.*', mode='regex', strict=False),
        transforms.RenameKeys({'hres_precip': 'precip', 'hres_temp': 'temp'}),
    ])
    ref_coarse_transform = transforms.Sequential([
        transforms.SelectKeys('coarse_.*', mode='regex', strict=False),
        transforms.RenameKeys(
            {'coarse_precip': 'precip', 'coarse_temp': 'temp'}
        ),
    ])

    with self.subTest('conservation_applied'):
      transform = transforms.ConstrainToCoarse(
          raw_hres_transform=raw_hres_transform,
          ref_coarse_transform=ref_coarse_transform,
          coarse_grid=coarse_grid,
          hres_grid=hres_grid,
          keys=keys,
          epsilon=1e-9,
      )
      outputs = transform(inputs)
      regrid_to_coarse = transforms.Regrid(
          regridder=interpolators.ConservativeRegridder(coarse_grid)
      )
      downscaled_conserved_hres = regrid_to_coarse(outputs)
      expected_coarse = {key: coarse_twos for key in keys}
      chex.assert_trees_all_close(
          downscaled_conserved_hres, expected_coarse, atol=1e-5
      )

    with self.subTest('missing_key_raises'):
      inputs_missing = {
          'hres_precip': hres_ones,
          'hres_temp': hres_ones,
          'coarse_precip': coarse_twos,
          # 'coarse_temp' is missing
      }
      transform = transforms.ConstrainToCoarse(
          raw_hres_transform=raw_hres_transform,
          ref_coarse_transform=ref_coarse_transform,
          coarse_grid=coarse_grid,
          hres_grid=hres_grid,
          keys=['precip', 'temp'],
          epsilon=1e-9,
      )
      with self.assertRaisesRegex(ValueError, 'Key temp not found'):
        transform(inputs_missing)

    with self.subTest('empty_keys_skips_coarse_reference'):
      failing_coarse = transforms.WrapFn(
          lambda _: (_ for _ in ()).throw(AssertionError('should not run')),
          out_keys='precip',
      )
      noop_transform = transforms.ConstrainToCoarse(
          raw_hres_transform=raw_hres_transform,
          ref_coarse_transform=failing_coarse,
          coarse_grid=coarse_grid,
          hres_grid=hres_grid,
          keys=(),
      )
      chex.assert_trees_all_close(
          noop_transform(inputs), raw_hres_transform(inputs)
      )

  def test_velocity_div_curl_roundtrip(self):
    ylm_map = spherical_harmonics.YlmMapper(
        truncation_rule='cubic',
    )
    modal_grid = coordinates.SphericalHarmonicGrid.T21()
    nodal_grid = coordinates.LonLatGrid.T21()
    rng = jax.random.PRNGKey(42)
    u_data = jax.random.normal(rng, nodal_grid.shape)
    v_data = jax.random.normal(rng, nodal_grid.shape)
    u = cx.field(u_data, nodal_grid)
    v = cx.field(v_data, nodal_grid)
    nodal_inputs = {'u_component_of_wind': u, 'v_component_of_wind': v}
    to_modal = transforms.ToModal(ylm_map)
    l_ax = modal_grid.axes[1]
    scales = np.exp(-0.5 * np.arange(l_ax.sizes['total_wavenumber']))
    scales = cx.field(scales, l_ax)
    filter_fn = lambda in_dict: {k: v * scales for k, v in in_dict.items()}
    to_nodal = transforms.ToNodal(ylm_map)
    nodal_inputs = to_nodal(filter_fn(to_modal(nodal_inputs)))

    div_curl_to_uv = transforms.VelocityFromDivCurl(ylm_map)
    uv_to_div_curl = transforms.VelocityToDivCurl(ylm_map)

    # test nodal -> modal -> nodal roundtrip
    div_curl_outputs = uv_to_div_curl(nodal_inputs)
    self.assertEqual(
        cx.get_coordinate(div_curl_outputs['divergence']), modal_grid
    )
    self.assertEqual(
        cx.get_coordinate(div_curl_outputs['vorticity']), modal_grid
    )
    uv_recon = div_curl_to_uv(div_curl_outputs)
    chex.assert_trees_all_close(
        uv_recon['u_component_of_wind'],
        nodal_inputs['u_component_of_wind'],
        atol=7.5e-3,
    )
    chex.assert_trees_all_close(
        uv_recon['v_component_of_wind'],
        nodal_inputs['v_component_of_wind'],
        atol=7.5e-3,
    )

  def test_inpaint_mask_for_harmonics(self):
    grid = coordinates.LonLatGrid.T21()
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(grid, ylm_grid)

    # Use a middle latitudinal band as a demo mask.
    mask_data = np.zeros(grid.shape, dtype=bool)
    lat_idx = grid.shape[1] // 2
    mask_data[:, lat_idx] = True  # these values will be inpainted.
    mask = cx.field(mask_data, grid)

    # Corrupt the data under the mask
    u_data = np.ones(grid.shape)
    u_corrupted_data = u_data.copy()
    u_corrupted_data[:, lat_idx] = 100.0  # Large outlier to be inpainted.
    u_corrupted = cx.field(u_corrupted_data, grid)
    inputs = {'u': u_corrupted}

    lowpass = spatial_filters.ExponentialModalFilter(
        ylm_map, attenuation=2.0, order=1
    )
    prescirbed_mask = transforms.PrescribedFields({'u': mask})
    inpaint = transforms.InpaintHarmonics(
        ylm_map=ylm_map,
        compute_masks=prescirbed_mask,
        lowpass_filter=lowpass,
        n_iter=5,
    )
    output = inpaint(inputs)

    non_inpainted = ~mask_data
    np.testing.assert_allclose(
        output['u'].data[non_inpainted], u_corrupted.data[non_inpainted]
    )

    inpainted_values = output['u'].data[mask_data]
    np.testing.assert_array_less(inpainted_values, 50.0)
    np.testing.assert_allclose(inpainted_values, 1.0, atol=1e-5)

  def test_wrap_fn(self):
    inputs = {
        'a': cx.field(jnp.array([1.0, 2.0])),
        'b': cx.field(jnp.array([3.0, 4.0])),
    }

    with self.subTest('single_output'):

      def f_out_fn(inputs, extra=1.0):
        return inputs['a'] + extra

      tx1 = transforms.WrapFn(f_out_fn, out_keys='c', kwargs={'extra': 2.0})
      out1 = tx1(inputs)
      self.assertSameElements(out1.keys(), ['c'])
      np.testing.assert_allclose(out1['c'].data, jnp.array([3.0, 4.0]))

    with self.subTest('dict_output_rename_keys'):

      def dict_out_fn(u, v):
        return {'u': u * 2, 'v': v * 2}

      tx3 = transforms.WrapFn(
          dict_out_fn,
          out_keys={'u': 'new_u', 'v': 'new_v'},
          pass_inputs=False,
          bind_inputs={'u': 'a', 'v': 'b'},
      )
      out3 = tx3(inputs)
      self.assertSameElements(out3.keys(), ['new_u', 'new_v'])
      np.testing.assert_allclose(out3['new_u'].data, jnp.array([2.0, 4.0]))
      np.testing.assert_allclose(out3['new_v'].data, jnp.array([6.0, 8.0]))

    with self.subTest('tuple_output'):

      def tuple_f_out_fn(inputs, v):
        return inputs['a'] * 2, v * 2

      tx4 = transforms.WrapFn(
          tuple_f_out_fn,
          out_keys=('new_a', 'new_b'),
          pass_inputs=True,
          bind_inputs={'v': 'b'},
      )
      out4 = tx4(inputs)
      self.assertSameElements(out4.keys(), ['new_a', 'new_b'])
      np.testing.assert_allclose(out4['new_a'].data, jnp.array([2.0, 4.0]))
      np.testing.assert_allclose(out4['new_b'].data, jnp.array([6.0, 8.0]))

    def pass_as_kwarg(state, factor=1.0):
      return state['a'] * factor

    tx5 = transforms.WrapFn(
        pass_as_kwarg,
        out_keys='scaled_a',
        pass_inputs='state',
        kwargs={'factor': 0.5},
    )
    out5 = tx5(inputs)
    np.testing.assert_allclose(out5['scaled_a'].data, jnp.array([0.5, 1.0]))

  def test_merge_from_source_in_sequential(self):
    """MergeFromSource merges transform(original_inputs) into current state."""
    inputs = {
        'a': cx.field(jnp.ones(2)),
        'b': cx.field(jnp.zeros(2)),
        'c': cx.field(jnp.full(2, 3.0)),
    }
    seq = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.MergeFromSource(transforms.SelectKeys('b')),
    ])
    actual = seq(inputs)
    self.assertEqual(sorted(actual.keys()), ['a', 'b'])
    cx.testing.assert_fields_allclose(actual['a'], inputs['a'])
    cx.testing.assert_fields_allclose(actual['b'], inputs['b'])

  def test_multiple_merge_from_source_in_sequential(self):
    """Multiple MergeFromSource steps each pull from original inputs."""
    inputs = {
        'a': cx.field(jnp.ones(2)),
        'b': cx.field(jnp.zeros(2)),
        'c': cx.field(jnp.full(2, 3.0)),
    }
    seq = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.MergeFromSource(transforms.SelectKeys('b')),
        transforms.MergeFromSource(transforms.SelectKeys('c')),
    ])
    actual = seq(inputs)
    self.assertEqual(sorted(actual.keys()), ['a', 'b', 'c'])

  def test_merge_from_source_key_conflict_raises(self):
    """MergeFromSource raises ValueError on key conflict with current state."""
    inputs = {
        'a': cx.field(jnp.ones(2)),
        'b': cx.field(jnp.zeros(2)),
    }
    seq = transforms.Sequential([
        transforms.SelectKeys(['a', 'b']),
        transforms.MergeFromSource(transforms.SelectKeys('a')),
    ])
    with self.assertRaisesRegex(ValueError, 'MergeFromSource key conflict'):
      seq(inputs)

  def test_merge_from_source_standalone_raises(self):
    """MergeFromSource raises RuntimeError when called outside Sequential."""
    tx = transforms.MergeFromSource(transforms.SelectKeys('a'))
    with self.assertRaises(RuntimeError):
      tx({'a': cx.field(jnp.ones(2))})

  def test_merge_from_source_nested_sequential(self):
    """In nested Sequential, MergeFromSource refers to the inner source."""
    inputs = {
        'a': cx.field(jnp.ones(2)),
        'b': cx.field(jnp.zeros(2)),
        'c': cx.field(jnp.full(2, 3.0)),
    }
    # Inner Sequential: source is {'a', 'b'} (output of SelectKeys(['a', 'b'])).
    # Inner SelectKeys('a') -> {'a'}.
    # MergeFromSource() merges all non-'a' keys from inner source -> {'a', 'b'}.
    inner = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.MergeFromSource(transforms.SelectKeys('a', invert=True)),
    ])
    outer = transforms.Sequential([
        transforms.SelectKeys(['a', 'b']),
        inner,
    ])
    actual = outer(inputs)
    self.assertEqual(sorted(actual.keys()), ['a', 'b'])
    cx.testing.assert_fields_allclose(actual['a'], inputs['a'])
    cx.testing.assert_fields_allclose(actual['b'], inputs['b'])

  def test_merge_from_source_output_shapes(self):
    """output_shapes works correctly with MergeFromSource."""
    inputs = {
        'a': cx.shape_struct_field(cx.Scalar()),
        'b': cx.shape_struct_field(cx.Scalar()),
    }
    seq = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.MergeFromSource(transforms.SelectKeys('b')),
    ])
    actual = seq.output_shapes(inputs)
    self.assertEqual(sorted(actual.keys()), ['a', 'b'])

  def test_to_wind_speed(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        '10m_u': cx.field(jnp.array([3.0, 0.0]), x),
        '10m_v': cx.field(jnp.array([4.0, -5.0]), x),
    }
    tx = transforms.Sequential([
        transforms.Identity(),
        transforms.MergeFromSource(
            transforms.ToWindSpeed('10m_u', '10m_v', 'wind_speed')
        ),
    ])
    actual = tx(inputs)
    expected = {
        '10m_u': inputs['10m_u'],
        '10m_v': inputs['10m_v'],
        'wind_speed': cx.field(jnp.array([5.0, 5.0]), x),
    }
    cx.testing.assert_fields_allclose(
        actual['wind_speed'], expected['wind_speed']
    )
    self.assertEqual(actual.keys(), expected.keys())

  def test_fill_nans(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'a': cx.field(jnp.array([1.0, jnp.nan]), x),
        'b': cx.field(jnp.array([jnp.nan, 2.0]), x),
        'c': cx.field(jnp.array([3.0, 4.0]), x),
    }

    with self.subTest('default_fill_zero_all_keys'):
      transform = transforms.FillNaNs()
      actual = transform(inputs)
      expected = {
          'a': cx.field(jnp.array([1.0, 0.0]), x),
          'b': cx.field(jnp.array([0.0, 2.0]), x),
          'c': cx.field(jnp.array([3.0, 4.0]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('fill_mean_specific_keys'):
      transform = transforms.FillNaNs(keys=['a'], value='mean')
      actual = transform(inputs)
      expected = {
          'a': cx.field(jnp.array([1.0, 1.0]), x),
          'b': cx.field(jnp.array([jnp.nan, 2.0]), x),
          'c': cx.field(jnp.array([3.0, 4.0]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

  def test_full_like(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'longitude': cx.field(jnp.array([10.0, 20.0]), x),
        'other': cx.field(jnp.array([1.0, 2.0]), x),
    }
    with self.subTest('nan_default'):
      transform = transforms.FullLike(keys=['a', 'b'], like='longitude')
      actual = transform(inputs)
      nans = cx.field(jnp.array([jnp.nan, jnp.nan]), x)
      chex.assert_trees_all_equal(actual, {'a': nans, 'b': nans})

    with self.subTest('custom_fill_value'):
      transform = transforms.FullLike(keys=['a'], like='other', fill_value=0.0)
      actual = transform(inputs)
      chex.assert_trees_all_equal(actual, {'a': cx.field(jnp.zeros(2), x)})

  def test_sigmoid_gate(self):
    x = cx.SizedAxis('x', 3)
    inputs = {
        'delta': cx.field(jnp.array([2.0, 2.0, 2.0]), x),
        'gate': cx.field(jnp.array([-100.0, 0.0, 100.0]), x),
        'other': cx.field(jnp.ones(3), x),
    }
    with self.subTest('default_bias'):
      transform = transforms.SigmoidGate('delta', 'gate', out_key='embedding')
      actual = transform(inputs)
      expected = {'embedding': cx.field(jnp.array([0.0, 1.0, 2.0]), x)}
      chex.assert_trees_all_close(actual, expected)

    with self.subTest('bias_shifts_logits_and_include_remaining'):
      transform = transforms.SigmoidGate(
          'delta',
          'gate',
          out_key='embedding',
          gate_bias=-100.0,
          include_remaining=True,
      )
      actual = transform(inputs)
      self.assertEqual(set(actual), {'embedding', 'other'})
      # Shifted logits [-200, -100, 0] give gates [0, 0, 0.5].
      np.testing.assert_allclose(
          actual['embedding'].data, jnp.array([0.0, 0.0, 1.0])
      )
      chex.assert_trees_all_equal(actual['other'], inputs['other'])

  def test_apply_mask(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'mask': cx.field(jnp.array([True, False]), x),
        'a': cx.field(jnp.array([1.0, jnp.nan]), x),
        'b': cx.field(jnp.array([jnp.nan, 4.0]), x),
    }

    with self.subTest('zero_multiply_all_keys'):
      transform = transforms.ApplyMask('mask', apply_method='zero_multiply')
      actual = transform(inputs)
      # Note: zero_multiply does jnp.where(mask, v, 0)
      # expected[b] = [3, 0], expected[a] = [1, 0]
      expected = {
          'mask': inputs['mask'] * cx.field(jnp.array([0.0, 1.0]), x),
          'a': cx.field(jnp.array([0.0, jnp.nan]), x),
          'b': cx.field(jnp.array([jnp.nan, 4.0]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('nan_to_0_specific_key'):
      transform = transforms.ApplyMask(
          'mask', apply_method='nan_to_0', keys=['b']
      )
      actual = transform(inputs)
      expected = {
          'mask': inputs['mask'],
          'a': cx.field(jnp.array([1.0, jnp.nan]), x),
          'b': cx.field(jnp.array([0.0, 4.0]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('nan_to_0_include_remaining_false'):
      transform = transforms.ApplyMask(
          'mask',
          apply_method='nan_to_0',
          keys='mask',
          invert=True,
          include_remaining=False,
      )
      actual = transform(inputs)
      expected = {
          'a': cx.field(jnp.array([1.0, jnp.nan]), x),
          'b': cx.field(jnp.array([0.0, 4.0]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

  def test_where(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'mask': cx.field(jnp.array([True, False]), x),
        'a': cx.field(jnp.array([1.0, 2.0]), x),
    }
    transform_true = transforms.ScaleFields(cx.field(10.0))
    transform_false = transforms.ScaleFields(cx.field(100.0))
    transform = transforms.Where('mask', transform_true, transform_false)
    actual = transform(inputs)
    expected = {'a': cx.field(jnp.array([10.0, 200.0]), x)}
    chex.assert_trees_all_equal(actual, expected)

    with self.subTest('broadcast_true_branch_and_preserve_dims'):
      y = cx.SizedAxis('y', 3)
      broadcast_inputs = {
          'mask': cx.field(jnp.array([True, False]), x),
          'a': cx.field(jnp.ones((3, 2)), y, x),
      }
      true_1d = transforms.PrescribedFields(
          {'a': cx.field(jnp.array([10.0, 20.0, 30.0]), y)}
      )
      false_2d = transforms.SelectKeys('a')
      actual_bcast = transforms.Where('mask', true_1d, false_2d)(
          broadcast_inputs
      )
      expected_bcast = {
          'a': cx.field(
              jnp.array([[10.0, 1.0], [20.0, 1.0], [30.0, 1.0]]), y, x
          )
      }
      chex.assert_trees_all_equal(actual_bcast, expected_bcast)

  def test_compute_masks_combine_and_reduce(self):
    x = cx.SizedAxis('x', 2)
    c = cx.SizedAxis('c', 2)
    inputs = {
        'a': cx.field(jnp.array([[1.0, jnp.nan], [2.0, 3.0]]), x, c),
        'b': cx.field(jnp.array([[jnp.nan, 4.0], [5.0, 6.0]]), x, c),
    }
    with self.subTest('reduce_c'):
      transform = transforms.ComputeMasks(
          'isnan',
          combine_method='any',
          reduce_dims=('c',),
          output_key='master_mask',
      )
      actual = transform(inputs)
      expected = {'master_mask': cx.field(jnp.array([True, False]), x)}
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('reduce_x'):
      transform = transforms.ComputeMasks(
          'isnan',
          combine_method='any',
          reduce_dims=('x',),
          output_key='master_mask',
      )
      actual = transform(inputs)
      expected = {'master_mask': cx.field(jnp.array([True, True]), c)}
      chex.assert_trees_all_equal(actual, expected)

  def test_compute_masks_reduce_dims_follows_de_morgan(self):
    """Dimensional reduction always follows De Morgan, not combine_method.

    The reduce_op used when collapsing `reduce_dims` is determined solely by
    the mask method via De Morgan's law:
      - 'isnan'  → jnp.any  ("flag if *any* element along the dim is NaN")
      - 'notnan' → jnp.all  ("flag only if *all* elements along the dim are ok")
    """
    x = cx.SizedAxis('x', 2)
    c = cx.SizedAxis('c', 2)
    inputs = {
        # x=0: one NaN; x=1: clean
        'a': cx.field(jnp.array([[1.0, jnp.nan], [2.0, 3.0]]), x, c),
        # x=0: one NaN; x=1: all NaN
        'b': cx.field(jnp.array([[jnp.nan, 4.0], [jnp.nan, jnp.nan]]), x, c),
    }

    with self.subTest('isnan_combine_all'):
      transform = transforms.ComputeMasks(
          'isnan',
          combine_method='all',
          reduce_dims=('c',),
          output_key='master_mask',
      )
      actual = transform(inputs)
      # isnan + combine='all': reduce_op should be jnp.any (De Morgan).
      # Per-key masks after reduce: a→[True, False], b→[True, True].
      # combine='all': [True & True, False & True] = [True, False].
      expected = {'master_mask': cx.field(jnp.array([True, False]), x)}
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('notnan_combine_any'):
      transform = transforms.ComputeMasks(
          'notnan',
          combine_method='any',
          reduce_dims=('c',),
          output_key='master_mask',
      )
      actual = transform(inputs)
      # notnan + combine='any': reduce_op should be jnp.all (De Morgan).
      # Per-key masks after reduce: a→[False, True], b→[False, False].
      # combine='any' (logical_or): [F|F, T|F] = [False, True].
      expected = {'master_mask': cx.field(jnp.array([False, True]), x)}
      chex.assert_trees_all_equal(actual, expected)

  def test_where_include_remaining(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'mask': cx.field(jnp.array([True, False]), x),
        'a': cx.field(jnp.array([1.0, 2.0]), x),
        'untouched': cx.field(jnp.array([5.0, 5.0]), x),
    }
    transform_true = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.ScaleFields(cx.field(10.0)),
    ])
    transform_false = transforms.Sequential([
        transforms.SelectKeys('a'),
        transforms.ScaleFields(cx.field(100.0)),
    ])
    transform = transforms.Where(
        'mask', transform_true, transform_false, include_remaining=True
    )
    actual = transform(inputs)
    expected = {
        'a': cx.field(jnp.array([10.0, 200.0]), x),
        'mask': cx.field(jnp.array([True, False]), x),
        'untouched': cx.field(jnp.array([5.0, 5.0]), x),
    }
    chex.assert_trees_all_equal(actual, expected)

  def test_elementwise_binary_op_custom_types(self):

    time = jdt.Datetime.from_isoformat('1993-03-21:03:04:12')
    dt = jdt.Timedelta.from_timedelta64(np.timedelta64(22, 'h'))
    inputs = {'time': cx.field(time)}
    operands = {'time': cx.field(dt)}

    op_transform = transforms.EntrywiseBinaryOp.with_prescribed_fields(
        operator.add, operands
    )
    actual = op_transform(inputs)
    expected_time = time + dt
    expected = {'time': cx.field(expected_time)}
    chex.assert_trees_all_equal(actual, expected)

  def test_elementwise_binary_op(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'a': cx.field(jnp.array([1.0, 2.0]), x),
        'b': cx.field(jnp.array([5.0, 6.0]), x),
        'c': cx.field(jnp.array([7.0, 8.0]), x),
    }
    operands = {
        'a': cx.field(jnp.array([10.0, 11.0]), x),
        'b': cx.field(jnp.array([12.0, 13.0]), x),
    }
    op_transform = transforms.EntrywiseBinaryOp.with_prescribed_fields(
        'add', operands, include_remaining=True
    )
    actual = op_transform(inputs)
    expected = {
        'a': cx.field(jnp.array([11.0, 13.0]), x),
        'b': cx.field(jnp.array([17.0, 19.0]), x),
        'c': cx.field(jnp.array([7.0, 8.0]), x),
    }
    chex.assert_trees_all_equal(actual, expected)

  def test_elementwise_logical_op(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'a': cx.field(jnp.array([1.0, 4.0]), x),
        'b': cx.field(jnp.array([5.0, 2.0]), x),
    }
    operands = {
        'a': cx.field(jnp.array([2.0, 3.0]), x),
        'b': cx.field(jnp.array([2.0, 3.0]), x),
    }

    with self.subTest('less_than'):
      op_transform = transforms.EntrywiseBinaryOp.with_prescribed_fields(
          'less_than', operands
      )
      actual = op_transform(inputs)
      expected = {
          'a': cx.field(jnp.array([True, False]), x),
          'b': cx.field(jnp.array([False, True]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('greater_than'):
      op_transform = transforms.EntrywiseBinaryOp.with_prescribed_fields(
          'greater_than', operands
      )
      actual = op_transform(inputs)
      expected = {
          'a': cx.field(jnp.array([False, True]), x),
          'b': cx.field(jnp.array([True, False]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('less_equal'):
      operands_eq = {
          'a': cx.field(jnp.array([1.0, 3.0]), x),
          'b': cx.field(jnp.array([2.0, 2.0]), x),
      }
      op_transform = transforms.EntrywiseBinaryOp.with_prescribed_fields(
          'less_equal', operands_eq
      )
      actual = op_transform(inputs)
      expected = {
          'a': cx.field(jnp.array([True, False]), x),
          'b': cx.field(jnp.array([False, True]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

    with self.subTest('greater_equal'):
      operands_eq = {
          'a': cx.field(jnp.array([1.0, 3.0]), x),
          'b': cx.field(jnp.array([2.0, 2.0]), x),
      }
      op_transform = transforms.EntrywiseBinaryOp.with_prescribed_fields(
          'greater_equal', operands_eq
      )
      actual = op_transform(inputs)
      expected = {
          'a': cx.field(jnp.array([True, True]), x),
          'b': cx.field(jnp.array([True, True]), x),
      }
      chex.assert_trees_all_equal(actual, expected)

  def test_project_onto_basis(self):
    x = cx.SizedAxis('x', 2)
    y = cx.SizedAxis('y', 3)
    inputs = {
        'a': cx.field(jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), y, x),
        'b': cx.field(jnp.array([-1.0, -2.0]), x),
    }
    basis = {
        'a': cx.field(jnp.ones((3, 2)), y, x),
        'b': cx.field(jnp.array([0.5, 1.0]), x),
    }
    # a dot basis_a over x: [3.0, 7.0, 11.0]
    # b dot basis_b over x: -2.5 (broadcast over y -> [-2.5, -2.5, -2.5])
    # total = [0.5, 4.5, 8.5]
    transform = transforms.ProjectOntoBasis(
        to_basis_transform=transforms.PrescribedFields(basis),
        out_key='proj',
        dims_to_contract=('x',),
    )
    actual = transform(inputs)
    self.assertIn('proj', actual)
    expected_proj = cx.field(jnp.array([0.5, 4.5, 8.5]), y)
    chex.assert_trees_all_close(actual['proj'], expected_proj)

  def test_project_onto_basis_with_missing_dims(self):
    x = cx.SizedAxis('x', 2)
    inputs = {
        'a': cx.field(jnp.array([1.0, 2.0]), x),
        'b': cx.field(10.0),  # scalar field, missing 'x' entirely
    }
    basis = {
        'a': cx.field(jnp.array([0.5, 1.0]), x),
        'b': cx.field(2.0),
    }
    # a dot basis_a over x: 1*0.5 + 2*1.0 = 2.5
    # b dot basis_b over x (which doesn't exist, treats as scalar): 10*2 = 20.0
    # total = 22.5
    transform = transforms.ProjectOntoBasis(
        to_basis_transform=transforms.PrescribedFields(basis),
        out_key='proj',
        dims_to_contract=('x',),
        allow_missing=True,
    )
    actual = transform(inputs)
    self.assertIn('proj', actual)
    chex.assert_trees_all_close(actual['proj'], cx.field(22.5))

  def test_concat_fields(self):
    batch = cx.SizedAxis('batch', 2)
    cell = cx.SizedAxis('cell', 2)
    feat = cx.SizedAxis('features', 3)
    token = cx.SizedAxis('token', 4)
    f_a = cx.field(jnp.arange(12.0).reshape(2, 2, 3), batch, cell, feat)
    f_b = cx.field(jnp.arange(100.0, 112.0).reshape(2, 2, 3), batch, cell, feat)
    f_keep = cx.field(jnp.ones((2, 3)), batch, feat)
    inputs = {'b': f_b, 'a': f_a, 'keep': f_keep}

    with self.subTest('middle_axis_coord_out_axis'):
      actual = transforms.ConcatFields(
          cell,
          out_key='tokens',
          out_axis=token,
          keys=('a', 'b'),
          include_remaining=True,
      )(inputs)
      expected_tokens = cx.field(
          jnp.concatenate([f_a.data, f_b.data], axis=1), batch, token, feat
      )
      self.assertSameElements(actual.keys(), ['tokens', 'keep'])
      cx.testing.assert_fields_allclose(actual['tokens'], expected_tokens)
      cx.testing.assert_fields_allclose(actual['keep'], f_keep)

    with self.subTest('unequal_lengths_str_axis'):
      unequal = {
          'first': cx.field(jnp.ones((2, 2, 3)), batch, 'x', feat),
          'second': cx.field(jnp.zeros((2, 3, 3)), batch, 'x', feat),
      }
      out = transforms.ConcatFields('x', out_key='merged', out_axis='y')(
          unequal
      )
      expected = cx.field(
          jnp.concatenate(
              [unequal['first'].data, unequal['second'].data], axis=1
          ),
          batch,
          'y',
          feat,
      )
      cx.testing.assert_fields_allclose(out['merged'], expected)

    with self.subTest('errors'):
      with self.assertRaisesRegex(ValueError, 'no fields to concatenate'):
        transforms.ConcatFields('cell', out_key='t', out_axis='t', keys=())(
            inputs
        )
      with self.assertRaisesRegex(ValueError, 'collides with an unselected'):
        transforms.ConcatFields(
            cell,
            out_key='keep',
            out_axis='t',
            keys=('a',),
            include_remaining=True,
        )(inputs)
      xy = cx.coords.compose(batch, cell)
      unnamed = cx.DummyAxis(None, 2)
      with self.assertRaisesRegex(
          ValueError, '`axis` must be a named 1D coordinate'
      ):
        transforms.ConcatFields(xy, out_key='t', out_axis='t')
      with self.assertRaisesRegex(
          ValueError, '`axis` must be a named 1D coordinate'
      ):
        transforms.ConcatFields(unnamed, out_key='t', out_axis='t')
      with self.assertRaisesRegex(
          ValueError, '`out_axis` must be a named 1D coordinate'
      ):
        transforms.ConcatFields(cell, out_key='t', out_axis=xy)
      with self.assertRaisesRegex(
          ValueError, '`out_axis` must be a named 1D coordinate'
      ):
        transforms.ConcatFields(cell, out_key='t', out_axis=unnamed)

  def test_patchify_lon_lat_grid(self):
    with self.subTest('middle_axes_jit_and_vmap'):
      src = coordinates.LonLatGrid(8, 6, 'equiangular')
      dst = coordinates.LonLatGrid(2, 3, 'equiangular')
      arr = jnp.arange(2 * 8 * 6 * 3, dtype=jnp.float32).reshape(2, 8, 6, 3)
      f_in = cx.field(arr, 'batch', src, 'level')
      tx = transforms.PatchifyLonLatGrid(dst, patch_dims=('p_lon', 'p_lat'))
      out = nnx.jit(tx)(f_in)
      cx.testing.assert_fields_equal(
          jax.jit(lambda m, x: m(x))(tx, f_in), out
      )
      self.assertEqual(
          out.dims,
          ('batch', 'longitude', 'latitude', 'p_lon', 'p_lat', 'level'),
      )
      self.assertEqual(out.shape, (2, 2, 3, 4, 2, 3))
      self.assertEqual(
          cx.coords.extract(out.coordinate, coordinates.LonLatGrid), dst
      )
      np.testing.assert_array_equal(  # patch size 4x2 at 0, 0 --> 0:4, 0:2.
          out.data[:, 0, 0, :, :, :], arr[:, :4, :2, :]
      )
      np.testing.assert_array_equal(  # patch size 4x2 at 1, 2 --> 4:8, 4:6.
          out.data[:, 1, 2, :, :, :], arr[:, 4:, 4:, :]
      )
      vmapped = jax.vmap(lambda s: tx(cx.field(s, src, 'level')).data)(arr)
      np.testing.assert_array_equal(vmapped, out.data)

    with self.subTest('gauss_grid_and_skip_missing'):
      src = coordinates.LonLatGrid.TL63()
      dst = coordinates.LonLatGrid.T21()
      inputs = {
          'grid_var': cx.field(jnp.full(src.shape, 2.0), src),
          'station_var': cx.field(jnp.ones(5), 'station'),
      }
      out = transforms.PatchifyLonLatGrid(dst, skip_missing=True)(inputs)
      self.assertEqual(out['grid_var'].shape, (64, 32, 2, 2))
      self.assertEqual(
          cx.coords.extract(out['grid_var'].coordinate, coordinates.LonLatGrid),
          dst,
      )
      cx.testing.assert_fields_equal(out['station_var'], inputs['station_var'])

    with self.subTest('regrid_then_patchify'):
      poles_src = coordinates.LonLatGrid(128, 65, 'equiangular_with_poles')
      regrid_then_patchify = transforms.Sequential([
          transforms.Regrid(
              interpolators.ConservativeRegridder(coordinates.LonLatGrid.TL63())
          ),
          transforms.PatchifyLonLatGrid(coordinates.LonLatGrid.T21()),
      ])
      out_tl = regrid_then_patchify(
          {'tp': cx.field(jnp.ones(poles_src.shape), poles_src)}
      )['tp']
      self.assertEqual(out_tl.shape, (64, 32, 2, 2))
      np.testing.assert_allclose(out_tl.data, 1.0, atol=1e-6)

    with self.subTest('errors'):
      padded = coordinates.LonLatGrid(8, 4, lon_lat_padding=(2, 0))
      with self.assertRaisesRegex(ValueError, 'unpadded `target_grid`'):
        transforms.PatchifyLonLatGrid(padded)
      with self.assertRaisesRegex(ValueError, 'distinct non-empty'):
        transforms.PatchifyLonLatGrid(
            coordinates.LonLatGrid.F2(), patch_dims=('p', 'p')
        )
      tx_f2 = transforms.PatchifyLonLatGrid(coordinates.LonLatGrid.F2())
      with self.assertRaisesRegex(ValueError, 'fully labeled'):
        tx_f2(
            cx.field(jnp.zeros((2, 16, 8)), None, coordinates.LonLatGrid.F4())
        )
      with self.assertRaisesRegex(ValueError, 'unpadded source grid'):
        tx_f2(cx.field(jnp.zeros(padded.shape), padded))
      bad_div = coordinates.LonLatGrid(10, 4)
      with self.assertRaisesRegex(ValueError, 'divisible'):
        tx_f2(cx.field(jnp.zeros(bad_div.shape), bad_div))
      poles_grid = coordinates.LonLatGrid(16, 8, 'equiangular_with_poles')
      with self.assertRaisesRegex(ValueError, 'latitude_spacing'):
        transforms.PatchifyLonLatGrid(
            coordinates.LonLatGrid(8, 4, 'equiangular_with_poles')
        )(cx.field(jnp.zeros(poles_grid.shape), poles_grid))
      shifted_dst = coordinates.LonLatGrid.F2(longitude_offset=float(np.pi))
      with self.assertRaisesRegex(ValueError, 'longitude_offset'):
        transforms.PatchifyLonLatGrid(shifted_dst)(
            cx.field(jnp.zeros((16, 8)), coordinates.LonLatGrid.F4())
        )
      with self.assertRaises(ValueError):
        tx_f2(cx.field(jnp.ones(4), 'x'))


class ExtractLocalPatchFromGridTest(parameterized.TestCase):

  def test_nearest_neighbor_on_spherical_grid(self):
    """Verifies that width=1 returns the single nearest value on a TL63 grid."""
    grid = coordinates.LonLatGrid.TL63()
    lons = grid.fields['longitude']
    lats = grid.fields['latitude']
    # Use complex values to encode (longitude, latitude) into a single field.
    field = lons + 1j * lats
    transform = transforms.ExtractLocalPatchFromGrid(width=1)

    with self.subTest('on_grid'):
      lon_idx, lat_idx = 12, 15
      lon_q, lat_q = lons.data[lon_idx], lats.data[lat_idx]
      output = transform({
          'longitude': cx.field(lon_q),
          'latitude': cx.field(lat_q),
          'f': field,
      })
      self.assertEqual(output['f'].data, lon_q + 1j * lat_q)

    with self.subTest('off_grid'):
      lon_idx, lat_idx = 0, 2
      lon_q, lat_q = lons.data[lon_idx], lats.data[lat_idx]
      # delta is smaller than half-spacing, should round to the original.
      lon_off, lat_off = lon_q + 0.1, lat_q + 0.1
      output = transform({
          'longitude': cx.field(lon_off),
          'latitude': cx.field(lat_off),
          'f': field,
      })
      self.assertEqual(output['f'].data, lon_q + 1j * lat_q)

  def test_even_width_patch(self):
    """Verifies even width=2 patch orientation around a query point."""
    lons = np.arange(0, 360, 10)
    lats = np.arange(-90, 100, 10)
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', lons),
        cx.LabeledAxis('latitude', lats),
    )
    field = cx.field(lons[:, None] + 1j * lats[None, :], grid)
    transform = transforms.ExtractLocalPatchFromGrid(width=2)

    # Query point at (15, 15), which is in the center of the 4 grid points:
    # (10, 10), (10, 20), (20, 10), (20, 20).
    output = transform({
        'longitude': cx.field(15.0),
        'latitude': cx.field(15.0),
        'f': field,
    })

    # Expected patch is 2x2 with these 4 values.
    # Orientation in cx.Field is (longitude, latitude).
    expected = [
        [10 + 10j, 10 + 20j],
        [20 + 10j, 20 + 20j],
    ]
    np.testing.assert_array_equal(output['f'].data, expected)

  def test_named_grids_and_arc_length_offsets(self):
    """Offsets of fields on several grids are keyed by name and in arc length."""
    coarse = coordinates.LonLatGrid.TL31()
    fine = coordinates.LonLatGrid.TL63()
    inputs = {
        'longitude': cx.field(15.0),
        'latitude': cx.field(60.0),
        'a': cx.field(np.ones(coarse.shape), coarse),
        'b': cx.field(np.ones(fine.shape), fine),
    }
    transform = transforms.ExtractLocalPatchFromGrid(
        width=2,
        offset_names={'coarse': coarse, 'fine': fine},
        offset_radius=2.0,
    )
    output = transform(inputs)
    self.assertEqual(
        set(output),
        {
            'a', 'b',
            'delta_longitude_coarse', 'delta_latitude_coarse',
            'delta_longitude_fine', 'delta_latitude_fine',
            'delta_x_coarse', 'delta_y_coarse', 'delta_x_fine', 'delta_y_fine',
        },
    )
    for name in ('coarse', 'fine'):
      dlon = output[f'delta_longitude_{name}']
      dlat = output[f'delta_latitude_{name}']
      self.assertEqual(dlon.dims, ('longitude', 'latitude'))
      # Even width patches bracket the query: offsets of both signs.
      self.assertLess(dlon.data.min(), 0.0)
      self.assertGreater(dlon.data.max(), 0.0)
      np.testing.assert_allclose(
          output[f'delta_x_{name}'].data,
          2.0 * np.deg2rad(dlon.data) * np.cos(np.deg2rad(60.0)),
          rtol=1e-6,
      )
      np.testing.assert_allclose(
          output[f'delta_y_{name}'].data, 2.0 * np.deg2rad(dlat.data), rtol=1e-6
      )
    # The finer grid has smaller offsets.
    self.assertLess(
        np.abs(output['delta_x_fine'].data).max(),
        np.abs(output['delta_x_coarse'].data).max(),
    )

    with self.subTest('unnamed_grid_raises'):
      with self.assertRaisesRegex(ValueError, 'not in offset_names'):
        transforms.ExtractLocalPatchFromGrid(
            width=2, offset_names={'coarse': coarse}
        )(inputs)

    with self.subTest('arc_length_without_degrees'):
      output = transforms.ExtractLocalPatchFromGrid(
          width=2,
          include_offset=False,
          offset_names={'coarse': coarse, 'fine': fine},
          offset_radius=1.0,
      )(inputs)
      self.assertEqual(
          set(output),
          {'a', 'b', 'delta_x_coarse', 'delta_y_coarse', 'delta_x_fine',
           'delta_y_fine'},
      )

    with self.subTest('padded_lon_lat_grid_matches'):
      padded_coarse = dataclasses.replace(coarse, lon_lat_padding=(2, 1))
      padded_inputs = inputs | {
          'a': cx.field(np.ones(padded_coarse.shape), padded_coarse),
      }
      padded_out = transform(padded_inputs)
      self.assertIn('delta_x_coarse', padded_out)

  @parameterized.parameters(1, 2, 3, 4)
  def test_interpolation_weights(self, width):
    """Weights interpolate fields that are linear in longitude and latitude."""
    lons = np.arange(0, 360, 10)
    # Non-uniformly spaced latitudes with nodes at the poles.
    lats = np.array([-90, -70, -55, -30, -20, -5, 0, 10, 30, 35, 60, 85, 90])
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', lons),
        cx.LabeledAxis('latitude', lats),
    )
    field = cx.field(2.0 * lons[:, None] - 3.0 * lats[None, :] + 1.0, grid)
    points = cx.SizedAxis('points', 6)
    # Points 2 and 3 are on a grid line and on a grid node, the last two are
    # at the poles.
    lon_q = np.array([13.0, 127.5, 350.0, 240.0, 77.0, 77.0])
    lat_q = np.array([-41.0, 28.0, 3.0, -55.0, 90.0, -90.0])
    transform = transforms.ExtractLocalPatchFromGrid(
        width=width, include_offset=False, include_interpolation_weights=True
    )
    output = transform({
        'longitude': cx.field(lon_q, points),
        'latitude': cx.field(lat_q, points),
        'f': field,
    })
    self.assertEqual(set(output), {'f', 'interpolation_weights_0'})
    weights = output['interpolation_weights_0']
    self.assertEqual(weights.dims, output['f'].dims)
    patch_dims = [d for d in weights.dims if d != 'points']
    total = cx.cmap(jnp.sum)(weights.untag(*patch_dims))
    np.testing.assert_allclose(total.data, np.ones(6), rtol=1e-6)
    self.assertGreaterEqual(weights.data.min(), 0.0)
    if width > 1:
      interpolated = cx.cmap(jnp.sum)(
          (weights * output['f']).untag(*patch_dims)
      )
      np.testing.assert_allclose(
          interpolated.data, 2.0 * lon_q - 3.0 * lat_q + 1.0, rtol=1e-5
      )

    with self.subTest('integer_queries_have_float_weights'):
      int_out = transform({
          'longitude': cx.field(15),
          'latitude': cx.field(5),
          'f': field,
      })
      int_weights = int_out['interpolation_weights_0']
      self.assertTrue(jnp.issubdtype(int_weights.dtype, jnp.floating))
      np.testing.assert_allclose(int_weights.data.sum(), 1.0, rtol=1e-6)
      if width > 1:
        np.testing.assert_allclose(
            (int_weights * int_out['f']).data.sum(),
            2.0 * 15.0 - 3.0 * 5.0 + 1.0,
            rtol=1e-5,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name='beyond_northernmost_latitude',
          width=2,
          lat_q=88.0,
          # Between latitude 85 and its ghost row across the pole at "95".
          lat_weights=[0.7, 0.3],
          lon_weights=[0.75, 0.25],
      ),
      dict(
          testcase_name='beyond_southernmost_latitude',
          width=2,
          lat_q=-88.0,
          lat_weights=[0.3, 0.7],
          lon_weights=[0.75, 0.25],
      ),
      dict(
          testcase_name='next_to_northernmost_latitude',
          width=3,
          lat_q=82.0,
          # Between latitudes 75 and 85; the ghost row is not used.
          lat_weights=[0.3, 0.7, 0.0],
          lon_weights=[0.0, 0.75, 0.25],
      ),
  )
  def test_interpolation_weights_near_poles(
      self, width, lat_q, lat_weights, lon_weights
  ):
    lons = np.arange(0, 360, 60)
    lats = np.arange(-85, 90, 10)
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', lons),
        cx.LabeledAxis('latitude', lats),
    )
    rng = np.random.default_rng(0)
    values = rng.normal(size=grid.shape)
    transform = transforms.ExtractLocalPatchFromGrid(
        width=width, include_offset=False, include_interpolation_weights=True
    )
    output = transform({
        'longitude': cx.field(15.0),
        'latitude': cx.field(lat_q),
        'f': cx.field(values, grid),
    })
    weights = output['interpolation_weights_0']
    self.assertEqual(weights.dims, ('longitude', 'latitude'))
    np.testing.assert_allclose(
        weights.data, np.outer(lon_weights, lat_weights), rtol=1e-5, atol=1e-7
    )
    if width == 2:
      # Ghost cells hold values of the cells across the pole.
      lon_interpolated = 0.75 * values + 0.25 * np.roll(values, -1, axis=0)
      edge = -1 if lat_q > 0 else 0
      across_pole = np.roll(lon_interpolated, 3, axis=0)
      expected = 0.7 * lon_interpolated[0, edge] + 0.3 * across_pole[0, edge]
      np.testing.assert_allclose(
          (weights * output['f']).data.sum(), expected, rtol=1e-5
      )

  def test_interpolation_weights_across_longitude_wrap(self):
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', np.arange(0, 360, 60)),
        cx.LabeledAxis('latitude', np.arange(-20, 30, 10)),
    )
    transform = transforms.ExtractLocalPatchFromGrid(
        width=2, include_offset=False, include_interpolation_weights=True
    )
    # Longitude 345 is a quarter of the way from 0 (i.e. 360) to 300.
    output = transform({
        'longitude': cx.field(345.0),
        'latitude': cx.field(5.0),
        'f': cx.field(np.zeros(grid.shape), grid),
    })
    weights = output['interpolation_weights_0']
    self.assertEqual(weights.dims, ('longitude', 'latitude'))
    np.testing.assert_allclose(
        weights.data, [[0.125, 0.125], [0.375, 0.375]], rtol=1e-6
    )

  def test_odd_width_patch(self):
    """Verifies odd width=3 patch is centered on the nearest neighbor."""
    lons = np.arange(0, 360, 10)
    lats = np.arange(-90, 100, 10)
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', lons),
        cx.LabeledAxis('latitude', lats),
    )
    field = cx.field(lons[:, None] + 1j * lats[None, :], grid)
    transform = transforms.ExtractLocalPatchFromGrid(width=3)

    # Queries within +\-5 of (20, 20) should return the same patch.
    # Width 3 patch should be centered at (20, 20), i.e., indices [1, 2, 3]
    # for both dims, which corresponds to values [10, 20, 30].
    expected = [
        [10 + 10j, 10 + 20j, 10 + 30j],
        [20 + 10j, 20 + 20j, 20 + 30j],
        [30 + 10j, 30 + 20j, 30 + 30j],
    ]
    for lon in [16, 23]:
      for lat in [17, 22]:
        output = transform({
            'longitude': cx.field(lon),
            'latitude': cx.field(lat),
            'f': field,
        })
        np.testing.assert_array_equal(output['f'].data, expected)

  def test_longitude_wrapping_at_equator(self):
    """Tests longitude wrapping at the central band (equator)."""
    lons = np.arange(0, 360, 60)  # [0, 60, 120, 180, 240, 300]
    lats = np.arange(-20, 30, 10)  # [-20, -10, 0, 10, 20] -> 0 is index 2.
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', lons),
        cx.LabeledAxis('latitude', lats),
    )
    field = cx.field(lons[:, None] + 1j * lats[None, :], grid)
    transform = transforms.ExtractLocalPatchFromGrid(width=2)

    # Query at 330 (between 300 and 0) and latitude 5 (between 0 and 10).
    output = transform({
        'longitude': cx.field(330.0),
        'latitude': cx.field(5.0),
        'f': field,
    })
    expected = [
        [300 + 0j, 300 + 10j],
        [0 + 0j, 0 + 10j],
    ]
    np.testing.assert_array_equal(output['f'].data, expected)

  def test_multiple_grids_and_batching(self):
    """Tests handling of fields on different grids and batched queries."""
    # Field 1 on a 10-degree grid.
    grid1 = cx.coords.compose(
        cx.LabeledAxis('longitude', np.arange(0, 40, 10)),
        cx.LabeledAxis('latitude', np.arange(0, 40, 10)),
    )
    field1 = cx.field(np.arange(16).reshape(4, 4), grid1)

    # Field 2 on a shifted by 5-degree grid.
    grid2 = cx.coords.compose(
        cx.LabeledAxis('longitude', np.arange(5, 45, 10)),
        cx.LabeledAxis('latitude', np.arange(5, 45, 10)),
    )
    field2 = cx.field(np.arange(16).reshape(4, 4) + 100, grid2)

    # Batched query:
    sparse = cx.SizedAxis('points', 2)
    inputs = {
        'longitude': cx.field(np.array([8.0, 24.0]), sparse),
        'latitude': cx.field(np.array([9.0, 24.0]), sparse),
        'f1': field1,
        'f2': field2,
    }
    transform = transforms.ExtractLocalPatchFromGrid(width=1)
    output = transform(inputs)

    # For point 0: (8, 9).
    # f1: nearest is (10, 10) at index (1, 1) -> 5.
    # f2: nearest is (5, 5) at index (0, 0) -> 100.
    # For point 1: (24, 24).
    # f1: nearest is (20, 20) at index (2, 2) -> 10.
    # f2: nearest is (25, 25) at index (2, 2) -> 110.
    np.testing.assert_array_equal(output['f1'].data, [5, 10])
    np.testing.assert_array_equal(output['f2'].data, [100, 110])

  def test_extra_dimensions(self):
    """Tests that PointNeighborsFromGrid handles extra dimensions correctly."""
    grid = coordinates.LonLatGrid.T21()
    z_axis = cx.SizedAxis('z', 4)
    f1 = cx.field(np.ones(z_axis.shape + grid.shape), z_axis, grid)
    f2 = cx.field(np.ones(grid.shape), grid)

    sparse = cx.SizedAxis('points', 2)
    inputs = {
        'longitude': cx.field(np.array([10.0, 30.0]), sparse),
        'latitude': cx.field(np.array([5.0, 25.0]), sparse),
        'f1': f1,
        'f2': f2,
    }
    transform = transforms.ExtractLocalPatchFromGrid(
        width=1, include_offset=True
    )
    output = transform(inputs)

    self.assertEqual(output['f1'].dims, ('points', 'z'))
    self.assertEqual(output['f2'].dims, ('points',))
    self.assertIn('delta_longitude_0', output)
    self.assertIn('delta_latitude_0', output)


#
# Sanitize nans transform test with demo transforms.
#


class SimpleScale(transforms.TransformABC):
  """Simple stateless transform that scales input."""

  def __init__(self, scale):
    self.scale = nnx.Param(scale)

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    s = self.scale.get_value()
    return {k: v * s for k, v in inputs.items()}


class IncrementStateAndAdd(transforms.TransformABC):
  """Stateful transform that increments a counter and adds it to input."""

  def __init__(self, init_value: float = 1.0):
    self.a = nnx.Param(init_value)

  def __call__(self, inputs):
    to_add = self.a.get_value()
    self.a.set_value(to_add + 1)
    return {k: v + to_add for k, v in inputs.items()}


class MultiplyStateAndAdd(transforms.TransformABC):
  """Stateful transform that multiplies state and adds it to input."""

  def __init__(self, init_value: float = 1.0, scale: float = 2.0):
    self.a = nnx.Param(init_value)
    self.scale = scale

  def __call__(self, inputs):
    val = self.a.get_value()
    self.a.set_value(val * self.scale)
    return {k: v + val for k, v in inputs.items()}


def mean_squared_a_err(transform, inputs, targets):
  """Computes MSE loss plus state change to track gradients through state."""
  init_param_sum = sum(jax.tree.leaves(nnx.state(transform)))
  prediction = transform(inputs)
  post_param_sum = sum(jax.tree.leaves(nnx.state(transform)))
  a_squared_errors = cx.cpmap(jnp.square)(prediction['a'] - targets['a'])
  # Use nanmean to handle NaNs in forward pass output if any
  return jnp.nanmean(a_squared_errors.data) + post_param_sum - init_param_sum


class RematScaleBias(transforms.TransformABC):
  """Scale-and-bias transform that rematerializes its state with `nnx.remat`."""

  def __init__(self):
    self.scale = nnx.Param(jnp.array(2.0))
    self.bias = nnx.Param(jnp.array(0.5))

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    def scale_and_bias(module, x):
      return x * module.scale.get_value() + module.bias.get_value()

    remat_fn = nnx.remat(cx.cpmap(scale_and_bias, vmap=nnx.vmap))
    return {'a': remat_fn(self, inputs['a'])}


def masked_mean_square(transform, inputs):
  """Mean of the squared outputs over the entries that are not NaN."""
  out = transform(inputs)['a'].data
  valid = ~jnp.isnan(out)
  return jnp.sum(jnp.where(valid, out**2, 0.0)) / jnp.sum(valid)


class SanitizedNanGradTransformTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='stateless_simple',
          transform_factory=lambda: transforms.Sequential([
              SimpleScale(2.0),
              transforms.ApplyFnToKeys(cx.cpmap(jnp.square), ['a']),
          ]),
          inputs={'a': cx.field(np.array([0.0, 1.0, 2.0]), 'x')},
      ),
      dict(
          testcase_name='stateful_increment',
          transform_factory=lambda: transforms.Sequential([
              SimpleScale(2.0),
              IncrementStateAndAdd(0.0),
          ]),
          inputs={'a': cx.field(np.array([0.0, 1.0, 2.0]), 'x')},
      ),
      dict(
          testcase_name='stateful_multiply',
          transform_factory=lambda: transforms.Sequential([
              SimpleScale(2.0),
              MultiplyStateAndAdd(1.0, 3.0),
          ]),
          inputs={'a': cx.field(np.array([0.0, 1.0, 2.0]), 'x')},
      ),
      dict(
          testcase_name='stateful_multiply_chained',
          transform_factory=lambda: transforms.Sequential([
              SimpleScale(2.0),
              MultiplyStateAndAdd(1.0, 3.0),
              MultiplyStateAndAdd(1.0, 3.0),
          ]),
          inputs={'a': cx.field(np.array([0.0, 1.0, 2.0]), 'x')},
      ),
  )
  def test_equivalence_no_nans(
      self,
      transform_factory: Callable[[], transforms.Transform],
      inputs: dict[str, cx.Field],
  ):
    """Verifies sanitized matches original for clean inputs."""
    # Compute targets using throwaway instance to avoid state mutation
    targets = {'a': transform_factory()(inputs)['a'] + 0.5}

    # Reference run
    original = transform_factory()
    out_orig, grads_orig = nnx.value_and_grad(mean_squared_a_err, argnums=0)(
        original, inputs, targets
    )

    # Sanitized run
    sanitized = transforms.SanitizeGradients(transform_factory())
    out_san, grads_san = nnx.value_and_grad(mean_squared_a_err, argnums=0)(
        sanitized, inputs, targets
    )

    np.testing.assert_allclose(out_san, out_orig, err_msg='output mismatch')
    chex.assert_trees_all_close(grads_san['transform'], grads_orig)

  @parameterized.named_parameters(
      dict(
          testcase_name='stateless_simple_nan',
          transform_factory=lambda: transforms.Sequential([
              SimpleScale(2.0),
              transforms.ApplyFnToKeys(cx.cpmap(jnp.square), ['a']),
          ]),
          inputs={'a': cx.field(np.array([0.0, np.nan, 2.0]), 'x')},
          inputs_filtered={'a': cx.field(np.array([0.0, 2.0]), 'x')},
      ),
      dict(
          testcase_name='stateful_multiply_nan',
          transform_factory=lambda: transforms.Sequential([
              SimpleScale(2.0),
              MultiplyStateAndAdd(1.0, 3.0),
          ]),
          inputs={'a': cx.field(np.array([np.nan, 1.0, 2.0]), 'x')},
          inputs_filtered={'a': cx.field(np.array([1.0, 2.0]), 'x')},
      ),
  )
  def test_gradients_with_nans(
      self,
      transform_factory: Callable[[], transforms.Transform],
      inputs: dict[str, cx.Field],
      inputs_filtered: dict[str, cx.Field],
  ):
    """Verifies gradients match reference run on valid data subset."""
    targets_full = {'a': transform_factory()(inputs)['a'] + 0.5}  # with Nans.
    targets_filtered = {'a': transform_factory()(inputs_filtered)['a'] + 0.5}

    # Reference run using filtered data without nans.
    original = transform_factory()
    out_orig, grads_orig = nnx.value_and_grad(mean_squared_a_err, argnums=0)(
        original, inputs_filtered, targets_filtered
    )

    # Sanitized Run (Full with NaNs), should match reference.
    sanitized = transforms.SanitizeGradients(transform_factory())
    out_san, grads_san = nnx.value_and_grad(mean_squared_a_err, argnums=0)(
        sanitized, inputs, targets_full
    )

    # Check finite sanitized gradients.
    grads_san_inner = grads_san['transform']
    leaves_san = jax.tree.leaves(grads_san_inner)
    self.assertTrue(
        all(np.all(np.isfinite(l)) for l in leaves_san),
        msg=f'Gradients contain NaNs: {leaves_san}',
    )

    np.testing.assert_allclose(out_san, out_orig, err_msg='output mismatch')
    chex.assert_trees_all_close(grads_san_inner, grads_orig)

  def test_vmap_multiple_calls_grad(self):
    """Verifies gradients when called multiple times under vmap."""
    inputs = {
        'a': cx.field(
            np.array([[1.0, np.nan, 2.0], [np.nan, 2.0, 3.0]]), 'batch', 'x'
        )
    }
    inputs_filtered = {
        'a': cx.field(np.array([[1.0, 2.0], [2.0, 3.0]]), 'batch', 'x')
    }

    def loss_fn(transform, batch_inputs):
      @nnx.vmap(in_axes=(None, 0))
      def forward_twice(t, x):
        y1 = t(x)['a'].data
        y2 = t(x)['a'].data
        return jnp.nanmean(jnp.square(y1 + y2))

      batched = {'a': batch_inputs['a'].untag('batch')}
      return jnp.mean(forward_twice(transform, batched))

    original = SimpleScale(2.0)
    out_orig, grads_orig = nnx.value_and_grad(loss_fn)(
        original, inputs_filtered
    )

    sanitized = transforms.SanitizeGradients(SimpleScale(2.0))
    out_san, grads_san = nnx.value_and_grad(loss_fn)(sanitized, inputs)

    np.testing.assert_allclose(out_san, out_orig, err_msg='output mismatch')
    chex.assert_trees_all_close(grads_san['transform'], grads_orig)

  def test_excluded_keys_preserve_masked_nans(self):
    """Verifies excluded keys keep semantic NaNs intact in the backward pass."""

    class MaskedLagCorrection(transforms.TransformABC):

      def __init__(self):
        # `nnx.Param`s, which `nnx.grad` differentiates by default.
        self.base_scale = nnx.Param(jnp.array(2.0))
        self.lag_bias = nnx.Param(jnp.array(1.5))

      def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
        base = inputs['a'] * self.base_scale.get_value()
        filled_lag = transforms.FillNaNs(keys='lag', value=0.0)(inputs)['lag']
        lag_update = filled_lag + self.lag_bias.get_value()
        lag_is_nan = transforms.ComputeMasks('isnan')({'lag': inputs['lag']})[
            'lag'
        ]
        masked_update = lag_update * (~lag_is_nan).astype(jnp.float32)
        return {'a': base + masked_update}

    # Index 0 is a padded slot (`a` and `lag` both NaN); index 1 is a valid
    # slot whose optional `lag` is NaN (masked out); index 2 has both valid.
    inputs = {
        'a': cx.field(np.array([np.nan, 1.0, 2.0], np.float32), 'x'),
        'lag': cx.field(np.array([np.nan, np.nan, 3.0], np.float32), 'x'),
    }
    inputs_valid = {
        'a': cx.field(np.array([1.0, 2.0], np.float32), 'x'),
        'lag': cx.field(np.array([np.nan, 3.0], np.float32), 'x'),
    }
    targets = {'a': MaskedLagCorrection()(inputs)['a'] + 0.5}
    targets_valid = {'a': MaskedLagCorrection()(inputs_valid)['a'] + 0.5}

    def loss_fn(model, x, y):
      x_with_int = x | {'step': cx.field(jnp.array(3, jnp.int32))}
      err = (model(x_with_int)['a'] - y['a']).data
      valid = ~jnp.isnan(y['a'].data)
      return jnp.sum(jnp.where(valid, err**2, 0.0)) / jnp.sum(valid)

    ref_model = MaskedLagCorrection()
    out_ref, (grads_ref, in_grads_ref) = nnx.value_and_grad(
        loss_fn, argnums=(0, 1)
    )(ref_model, inputs_valid, targets_valid)

    san_model = transforms.SanitizeGradients(
        MaskedLagCorrection(), keys=('lag',), invert=True
    )
    out_san, (grads_san, in_grads_san) = nnx.value_and_grad(
        loss_fn, argnums=(0, 1)
    )(san_model, inputs, targets)

    np.testing.assert_allclose(out_san, out_ref)
    chex.assert_trees_all_close(grads_san['transform'], grads_ref)
    for leaf in jax.tree.leaves(in_grads_san):
      self.assertTrue(np.all(np.isfinite(leaf)))
    np.testing.assert_allclose(in_grads_san['lag'].data[:2], [0.0, 0.0])
    np.testing.assert_allclose(
        in_grads_san['lag'].data[2:], in_grads_ref['lag'].data[1:]
    )

  def test_invert_without_keys_raises(self):
    sanitized = transforms.SanitizeGradients(SimpleScale(2.0), invert=True)
    inputs = {'a': cx.field(np.array([1.0, 2.0], np.float32), 'x')}
    with self.assertRaisesRegex(ValueError, 'sanitize no inputs'):
      sanitized(inputs)

  def test_transform_backward_nans_are_sanitized(self):
    """NaNs produced by the backward pass of `transform` itself are zeroed."""

    class SqrtScale(transforms.TransformABC):

      def __init__(self):
        self.scale = nnx.Param(jnp.array(2.0))

      def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
        return {'a': cx.cmap(jnp.sqrt)(inputs['a'] * self.scale.get_value())}

    # No NaNs in the inputs, but `d sqrt(a * w) / dw = a / (2 sqrt(a * w))` is
    # `0 / 0 = nan` at `a == 0`, so the parameter cotangent (a sum over the
    # entries) is NaN; the input cotangent `w / (2 sqrt(a * w))` is finite
    # away from `a == 0` and must be left untouched there.
    inputs = {'a': cx.field(np.array([0.0, 1.0, 4.0], np.float32), 'x')}

    def loss_fn(model, x):
      return jnp.sum(model(x)['a'].data)

    out_ref, (grads_ref, in_grads_ref) = nnx.value_and_grad(
        loss_fn, argnums=(0, 1)
    )(SqrtScale(), inputs)
    self.assertTrue(np.all(np.isnan(jax.tree.leaves(grads_ref))))
    out_san, (grads_san, in_grads_san) = nnx.value_and_grad(
        loss_fn, argnums=(0, 1)
    )(transforms.SanitizeGradients(SqrtScale()), inputs)
    np.testing.assert_allclose(out_san, out_ref)
    np.testing.assert_array_equal(jax.tree.leaves(grads_san), [0.0])
    np.testing.assert_allclose(
        in_grads_san['a'].data[1:], in_grads_ref['a'].data[1:]
    )

  def test_remat_transform(self):
    """Verifies gradients of a transform that rematerializes its state."""
    inputs = {'a': cx.field(np.array([np.nan, 1.0, 2.0], np.float32), 'x')}
    valid_inputs = {'a': cx.field(np.array([1.0, 2.0], np.float32), 'x')}
    grad_fn = nnx.value_and_grad(masked_mean_square)
    loss_ref, grads_ref = grad_fn(RematScaleBias(), valid_inputs)
    sanitized = transforms.SanitizeGradients(RematScaleBias())
    loss, grads = grad_fn(sanitized, inputs)
    np.testing.assert_allclose(loss, loss_ref, rtol=1e-6)
    chex.assert_trees_all_close(grads['transform'], grads_ref)

  def test_remat_transform_under_vmap(self):
    """Verifies gradients of a rematerializing transform under `nnx.vmap`."""
    data = np.array([[1.0, np.nan, 2.0], [np.nan, 2.0, 3.0]], np.float32)
    valid_data = np.array([[1.0, 2.0], [2.0, 3.0]], np.float32)

    def loss_fn(transform, batch):
      per_example = nnx.vmap(masked_mean_square, in_axes=(None, 0))
      return jnp.mean(per_example(transform, {'a': cx.field(batch, None, 'x')}))

    grad_fn = nnx.value_and_grad(loss_fn)
    loss_ref, grads_ref = grad_fn(RematScaleBias(), valid_data)
    sanitized = transforms.SanitizeGradients(RematScaleBias())
    loss, grads = grad_fn(sanitized, data)
    np.testing.assert_allclose(loss, loss_ref, rtol=1e-6)
    chex.assert_trees_all_close(grads['transform'], grads_ref)


class NestedTransformTest(parameterized.TestCase):

  def test_single_transform(self):
    """Tests backward compatibility with single transform."""
    transform = transforms.NestedTransform(transforms.Identity())
    inputs = {'a': {'x': cx.field(1.0)}, 'b': {'y': cx.field(2.0)}}
    actual = transform(inputs)
    chex.assert_trees_all_close(actual, inputs)

  def test_dict_transform_specific_keys(self):
    """Tests using a dictionary of transforms."""
    scale_2 = transforms.ScaleFields(cx.field(2.0))
    scale_3 = transforms.ScaleFields(cx.field(3.0))
    transform = transforms.NestedTransform({
        'a': scale_2,
        'b_new': ('b', scale_3),
    })
    inputs = {
        'a': {'val': cx.field(np.array([1.0]), 'x')},
        'b': {'val': cx.field(np.array([1.0]), 'x')},
    }
    actual = transform(inputs)
    expected = {
        'a': {'val': cx.field(np.array([2.0]), 'x')},
        'b_new': {'val': cx.field(np.array([3.0]), 'x')},
    }
    chex.assert_trees_all_close(actual, expected)

  def test_dict_transform_with_ellipsis(self):
    """Tests using Ellipsis as default transform."""
    scale_2 = transforms.ScaleFields(cx.field(2.0))
    scale_10 = transforms.ScaleFields(cx.field(10.0))
    transform = transforms.NestedTransform(
        {'a': scale_2, 'modal_a': ('a', scale_2), ...: scale_10}
    )
    inputs = {
        'a': {'val': cx.field(np.array([1.0]), 'x')},
        'b': {'val': cx.field(np.array([1.0]), 'x')},
        'c': {'val': cx.field(np.array([1.0]), 'x')},
    }
    actual = transform(inputs)
    expected = {
        'a': {'val': cx.field(np.array([2.0]), 'x')},
        'modal_a': {'val': cx.field(np.array([2.0]), 'x')},
        'b': {'val': cx.field(np.array([10.0]), 'x')},
        'c': {'val': cx.field(np.array([10.0]), 'x')},
    }
    chex.assert_trees_all_close(actual, expected)

  def test_dict_transform_missing_key_raises(self):
    """Tests ValueError is raised if a key is missing and no default is set."""
    scale_2 = transforms.ScaleFields(cx.field(2.0))
    transform = transforms.NestedTransform({'a': scale_2})
    inputs = {
        'a': {'val': cx.field(np.array([1.0]), 'x')},
        'missing_key': {'val': cx.field(np.array([1.0]), 'x')},
    }
    with self.assertRaisesRegex(
        ValueError,
        "No default or key-specific transform for in_key='missing_key'",
    ):
      transform(inputs)


if __name__ == '__main__':
  jax.config.update('jax_traceback_filtering', 'off')
  absltest.main()
