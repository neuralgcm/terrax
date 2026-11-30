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

import functools
import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import boundaries
from terrax.core import standard_layers


class StandardLayersTest(parameterized.TestCase):
  """Tests standard layers primitives."""

  @parameterized.parameters(
      dict(
          input_size=11,
          output_size=3,
          hidden_size=6,
          num_hidden_layers=1,
          use_bias=True,
      ),
      dict(
          input_size=2,
          output_size=6,
          hidden_size=6,
          num_hidden_layers=0,
          use_bias=True,
      ),
      dict(
          input_size=8,
          output_size=5,
          hidden_size=13,
          num_hidden_layers=4,
          use_bias=False,
      ),
  )
  def test_mlp_uniform(
      self,
      input_size: int,
      output_size: int,
      hidden_size: int,
      num_hidden_layers: int,
      use_bias: bool,
  ):
    """Tests output_shape, number and initialization of params in MlpUniform."""
    mlp = standard_layers.MlpUniform(
        input_size=input_size,
        output_size=output_size,
        hidden_size=hidden_size,
        n_hidden_layers=num_hidden_layers,
        use_bias=use_bias,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(mlp))
    inputs = np.random.uniform(size=input_size)
    params = nnx.state(mlp, nnx.Param)
    out = mlp(inputs)
    with self.subTest('output_shape'):
      self.assertEqual(out.shape, (output_size,))
    with self.subTest('total_params_count'):
      expected = count_mlp_uniform_params(
          input_size=input_size,
          hidden_size=hidden_size,
          num_hidden_layers=num_hidden_layers,
          output_size=output_size,
          use_bias=use_bias,
      )
      actual = sum([np.prod(x.shape) for x in jax.tree.leaves(params)])
      self.assertEqual(actual, expected)

    if num_hidden_layers > 1:
      with self.subTest('independent_params'):
        for previous_layer, layer in zip(mlp.layers[1:-3], mlp.layers[2:-2]):
          k_diff = previous_layer.kernel.get_value() - layer.kernel.get_value()
          self.assertGreater(jnp.linalg.norm(k_diff), 1e-1)

  def test_sequential(self):
    input_size, latent_size, output_size = 3, 5, 4
    first_mlp = standard_layers.Mlp.uniform(
        input_size=input_size,
        output_size=latent_size,
        hidden_size=latent_size,
        hidden_layers=2,
        rngs=nnx.Rngs(0),
    )
    second_mlp = standard_layers.Mlp.uniform(
        input_size=latent_size,
        output_size=output_size,
        hidden_size=latent_size,
        hidden_layers=1,
        rngs=nnx.Rngs(0),
    )
    sequential = standard_layers.Sequential(
        layers=(first_mlp, jax.nn.gelu, second_mlp),
    )
    inputs = np.ones([input_size])
    out = sequential(inputs)
    self.assertEqual(out.shape, (output_size,))

  @parameterized.parameters(
      dict(
          cell_cls=standard_layers.LSTMCell,
          input_size=10,
          output_size=5,
          batch_size=3,
          param_multiplier=4,
      ),
      dict(
          cell_cls=standard_layers.OptimizedLSTMCell,
          input_size=10,
          output_size=5,
          batch_size=3,
          param_multiplier=4,
      ),
      dict(
          cell_cls=standard_layers.GRUCell,
          input_size=10,
          output_size=5,
          batch_size=3,
          param_multiplier=3,
      ),
      dict(
          cell_cls=standard_layers.SimpleCell,
          input_size=10,
          output_size=5,
          batch_size=3,
          param_multiplier=1,
      ),
  )
  def test_rnn_cell_shapes_and_params(
      self,
      cell_cls,
      input_size: int,
      output_size: int,
      batch_size: int,
      param_multiplier: int,
  ):
    """Tests RNN cell output shapes and parameter count."""
    cell = cell_cls(
        input_size=input_size,
        output_size=output_size,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(cell))
    inputs = jnp.ones((batch_size, input_size))
    carry = cell.initialize_carry(inputs.shape, rngs=nnx.Rngs(1))
    new_carry, output = cell(carry, inputs)

    with self.subTest('output_shape'):
      self.assertEqual(output.shape, (batch_size, output_size))
      if isinstance(new_carry, tuple):
        for c in new_carry:
          self.assertEqual(c.shape, (batch_size, output_size))
      else:
        self.assertEqual(new_carry.shape, (batch_size, output_size))

    with self.subTest('total_params_count'):
      expected = param_multiplier * output_size * (input_size + output_size + 1)
      actual = count_actual_params(cell)
      self.assertEqual(actual, expected)

  @parameterized.parameters(
      dict(
          input_size=8,
          output_size=2,
          kernel_size=3,
      ),
      dict(
          input_size=9,
          output_size=4,
          kernel_size=5,
          use_bias=False,
      ),
      dict(
          input_size=5,
          output_size=11,
          kernel_size=3,
          use_bias=False,
      ),
      dict(
          input_size=2,
          output_size=4,
          kernel_size=1,
      ),
  )
  def test_conv_level(
      self,
      input_size: int,
      output_size: int,
      kernel_size: int,
      use_bias: bool = True,
  ):
    """Tests output_shape and number of params in ConvLevel."""
    level_size = 24
    input_shape = (input_size, level_size)
    inputs = jax.random.uniform(jax.random.key(42), shape=input_shape)
    conv_level_layer = standard_layers.ConvLevel(
        input_size=input_size,
        output_size=output_size,
        kernel_size=kernel_size,
        use_bias=use_bias,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(conv_level_layer))
    params = nnx.state(conv_level_layer, nnx.Param)
    out = conv_level_layer(inputs)
    with self.subTest('output_shape'):
      self.assertEqual(out.shape, (output_size, level_size))
    with self.subTest('total_params_count'):
      expected = count_conv_params(
          input_size=input_size,
          kernel_size=kernel_size,
          output_size=output_size,
          use_bias=use_bias,
      )
      actual = sum([np.prod(x.shape) for x in jax.tree.leaves(params)])
      self.assertEqual(actual, expected)

  @parameterized.parameters(
      dict(
          input_size=8,
          output_size=2,
          channels=(6,),
          kernel_sizes=6,
      ),
      dict(
          input_size=9,
          output_size=4,
          channels=(4, 5),
          kernel_sizes=(3, 3, 3),
          use_bias=False,
      ),
      dict(
          input_size=2,
          output_size=4,
          channels=(7, 3),
          kernel_sizes=(5, 3, 6),
          kernel_dilations=(3, 1, 1),
      ),
  )
  def test_cnn_level_shape(
      self,
      input_size: int,
      output_size: int,
      channels: tuple[int, ...],
      kernel_sizes: int | tuple[int, ...],
      kernel_dilations: int | tuple[int, ...] = 1,
      use_bias: bool = True,
  ):
    """Tests that VerticalConvNet outputs and params have expected shapes."""
    n_levels = 13
    input_shape = (input_size, n_levels)
    inputs = jax.random.uniform(jax.random.key(42), shape=input_shape)
    cnn_level_layer = standard_layers.CnnLevel(
        input_size=input_size,
        output_size=output_size,
        channels=channels,
        kernel_sizes=kernel_sizes,
        use_bias=use_bias,
        kernel_dilations=kernel_dilations,
        rngs=nnx.Rngs(0),
    )
    params = nnx.state(cnn_level_layer, nnx.Param)
    out = cnn_level_layer(inputs)
    with self.subTest('output_shape'):
      actual_shape = out.shape
      expected_shape = (output_size, n_levels)
      self.assertEqual(actual_shape, expected_shape)

    with self.subTest('total_params_count'):
      if isinstance(kernel_sizes, int):
        kernel_sizes = (kernel_sizes,) * (len(channels) + 1)
      in_out_and_kernels = zip(
          (input_size,) + channels,
          channels + (output_size,),
          kernel_sizes,
      )
      expected_by_part = [
          count_conv_params(din, kernel_size, dout, use_bias)
          for din, dout, kernel_size in in_out_and_kernels
      ]
      expected = sum(expected_by_part)
      actual = sum([np.prod(x.shape) for x in jax.tree.leaves(params)])
      self.assertEqual(actual, expected)

  @parameterized.parameters(
      dict(
          input_size=1,
          input_lonlat_shape=(54, 54),
          output_size=1,
          kernel_size=(5, 5),
          dilation=1,
          use_bias=True,
      ),
      dict(
          input_size=2,
          input_lonlat_shape=(54, 27),
          output_size=1,
          kernel_size=(3, 3),
          dilation=4,
          use_bias=False,
      ),
      dict(
          input_size=6,
          input_lonlat_shape=(33, 87),
          output_size=5,
          kernel_size=(3, 3),
          dilation=2,
          use_bias=True,
      ),
      dict(
          input_size=4,
          input_lonlat_shape=(16, 8),
          output_size=3,
          kernel_size=(1, 1),  # no padding required.
          dilation=1,
          use_bias=True,
      ),
  )
  def test_conv_lon_lat(
      self,
      input_size: int,
      input_lonlat_shape: tuple[int, int],
      output_size: int,
      kernel_size: tuple[int, int],
      dilation: int,
      use_bias: bool,
  ):
    conv_layer = standard_layers.ConvLonLat(
        input_size=input_size,
        output_size=output_size,
        kernel_size=kernel_size,
        dilation=dilation,
        use_bias=use_bias,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(conv_layer))
    self.assertEqual(conv_layer.input_size, input_size)
    self.assertEqual(conv_layer.output_size, output_size)
    params = nnx.state(conv_layer, nnx.Param)

    with self.subTest('output_shape'):
      inputs = jnp.ones((input_size,) + input_lonlat_shape)
      outputs = conv_layer(inputs)
      self.assertEqual(outputs.shape, (output_size,) + inputs.shape[1:])

    with self.subTest('total_params_count'):
      expected = count_conv_params(
          input_size, kernel_size, output_size, use_bias
      )
      actual = sum([np.prod(x.shape) for x in jax.tree.leaves(params)])
      np.testing.assert_allclose(actual, expected)
      self.assertEqual(actual, expected)

  @parameterized.parameters(
      dict(
          lon_lat_shape=(10, 10),
      ),
      dict(
          lon_lat_shape=(15, 17),
      ),
  )
  def test_conv_lon_lat_padding(self, lon_lat_shape: tuple[int, int]):
    conv = standard_layers.ConvLonLat(
        input_size=1,
        output_size=1,
        kernel_size=(3, 3),
        dilation=1,
        use_bias=False,
        rngs=nnx.Rngs(0),
    )
    lon_size, lat_size = lon_lat_shape

    test_in_wrap = jnp.broadcast_to(
        jnp.arange(lon_size, dtype=float)[:, jnp.newaxis],
        (1,) + lon_lat_shape,  # arange repeated along longitude.
    )

    test_in_reflect = jnp.broadcast_to(
        jnp.arange(lat_size, dtype=float)[jnp.newaxis, :],
        (1,) + lon_lat_shape,  # arange repeated along latitude.
    )

    with self.subTest('wrap_padding'):
      kernel_select_above = jnp.expand_dims(
          jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
          axis=(-1, -2),
      )
      conv.conv_layer.kernel.set_value(kernel_select_above)
      output = conv(test_in_wrap)
      np.testing.assert_allclose(output[:, 0], test_in_wrap[:, -1])
    with self.subTest('reflect_padding'):
      kernel_select_left = jnp.expand_dims(
          jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
          axis=(-1, -2),
      )
      conv.conv_layer.kernel.set_value(kernel_select_left)
      output = conv(test_in_reflect)
      rotated_on_lon = jnp.roll(test_in_reflect, lon_size // 2, axis=1)
      np.testing.assert_allclose(output[:, :, 0], rotated_on_lon[:, :, 0])

  @parameterized.parameters(
      dict(
          mode='upsample',
          resize_ratio=(2, 2),
          method='bilinear',
      ),
      dict(
          mode='downsample',
          resize_ratio=(2, 2),
          method='bilinear',
      ),
      dict(
          mode='upsample',
          resize_ratio=(3, 3),
          method='bilinear',
      ),
  )
  def test_resize_lon_lat(
      self, resize_ratio: tuple[int, int], mode: str, method: str
  ):
    resize_layer = standard_layers.ResizeLonLat(
        mode=mode,
        resize_ratio=resize_ratio,
        method=method,
    )
    with self.subTest('output_shape'):
      inputs = jnp.ones((1, 128, 256))
      outputs = resize_layer(inputs)
      if mode == 'upsample':
        self.assertEqual(
            outputs.shape,
            (1, 128 * resize_ratio[0], 256 * resize_ratio[1]),
        )
      elif mode == 'downsample':
        self.assertEqual(
            outputs.shape, (1, 128 // resize_ratio[0], 256 // resize_ratio[1])
        )

  def test_cnn_lon_lat(self):
    cnn_lon_lat = standard_layers.CnnLonLat.build_using_factories(
        input_size=3,
        output_size=2,
        hidden_size=1,
        hidden_layers=1,
        kernel_size=(3, 3),
        dilation=1,
        rngs=nnx.Rngs(0),
    )
    self.assertEqual(cnn_lon_lat.input_size, 3)
    self.assertEqual(cnn_lon_lat.output_size, 2)

    with self.subTest('output_shape'):
      inputs = jnp.ones((3, 32, 64))
      outputs = cnn_lon_lat(inputs)
      self.assertEqual(outputs.shape, (2, 32, 64))

    with self.subTest('total_params_count'):
      expected = count_cnn_conv_params(
          input_size=3,
          output_size=2,
          kernel_size=(3, 3),
          hidden_size=1,
          hidden_layers=1,
          use_bias=True,
      )
      actual = count_actual_params(cnn_lon_lat)
      self.assertEqual(actual, expected)

  def test_cnn_lon_lat_pre_norm_and_zero_init_final(self):
    channel_ln = functools.partial(
        nnx.LayerNorm,
        reduction_axes=0,
        feature_axes=0,
        use_fast_variance=False,
    )
    cnn = standard_layers.CnnLonLat.build_using_factories(
        input_size=4,
        output_size=4,
        hidden_size=8,
        hidden_layers=0,
        kernel_size=(3, 3),
        w_init_final=nnx.initializers.zeros_init(),
        pre_normalization_factory=channel_ln,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(cnn))
    expected_params = (
        count_cnn_conv_params(
            input_size=4,
            output_size=4,
            kernel_size=(3, 3),
            hidden_size=8,
            hidden_layers=0,
            use_bias=True,
        )
        + 2 * 4
    )
    self.assertEqual(count_actual_params(cnn), expected_params)

    inputs = 500.0 * jax.random.normal(jax.random.key(0), (4, 8, 5)) + 1e3
    np.testing.assert_allclose(cnn(inputs), 0.0)

    def loss_fn(module, x):
      return jnp.mean(jnp.square(x + module(x) - 1.0))

    grads = nnx.grad(loss_fn)(cnn, inputs)
    final_grad = grads.conv_layers[1].conv_layer.kernel[...]
    self.assertTrue(np.all(np.isfinite(final_grad)))
    self.assertGreater(float(jnp.abs(final_grad).max()), 0.0)

  def test_epd_cnn_pre_ln_deep_bounded_scale_and_gradient_flow(self):
    channel_ln = functools.partial(
        nnx.LayerNorm,
        reduction_axes=0,
        feature_axes=0,
        use_fast_variance=False,
    )
    conv_factory = functools.partial(
        standard_layers.ConvLonLat, kernel_size=(3, 3)
    )
    process_factory = functools.partial(
        standard_layers.CnnLonLat.build_using_factories,
        hidden_size=8,
        hidden_layers=0,
        kernel_size=(3, 3),
        w_init_final=nnx.initializers.zeros_init(),
        pre_normalization_factory=channel_ln,
    )
    epd = standard_layers.Epd.build_using_factories(
        input_size=4,
        output_size=2,
        latent_size=8,
        num_process_blocks=3,
        encode_factory=conv_factory,
        process_factory=process_factory,
        decode_factory=conv_factory,
        pre_decode_normalization_factory=channel_ln,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(epd))
    x_unit = jax.random.normal(jax.random.key(1), (4, 8, 5))
    x_huge = 1e3 * x_unit + 500.0
    out_unit = epd(x_unit)
    out_huge = epd(x_huge)
    self.assertEqual(out_huge.shape, (2, 8, 5))
    # Pre-decode channel LayerNorm keeps outputs O(1) even for 1000x inputs.
    self.assertLess(float(jnp.std(out_huge)), 5.0 * float(jnp.std(out_unit)))

    # Even if a residual block's hidden GELU is pushed deep negative, the
    # linear encode/decode skip stream preserves finite non-zero gradients.
    epd.process_blocks[0].conv_layers[0].conv_layer.bias.set_value(
        jnp.full((8,), -50.0)
    )
    grads = nnx.grad(lambda m, inp: jnp.mean(jnp.square(m(inp) - 1.0)))(
        epd, x_unit
    )
    self.assertGreater(
        float(jnp.abs(grads.encode.conv_layer.kernel[...]).max()), 0.0
    )
    self.assertGreater(
        float(jnp.abs(grads.decode.conv_layer.kernel[...]).max()), 0.0
    )

  def test_epd_layer(self):
    mlp_factory = functools.partial(
        standard_layers.Mlp.uniform,
        hidden_size=8,
        hidden_layers=4,
    )
    epd_layer = standard_layers.Epd.build_using_factories(
        input_size=7,
        output_size=13,
        latent_size=11,
        num_process_blocks=2,
        encode_factory=mlp_factory,
        decode_factory=mlp_factory,
        process_factory=mlp_factory,
        rngs=nnx.Rngs(0),
    )
    with self.subTest('output_shape'):
      inputs = jnp.ones((7,))
      outputs = epd_layer(inputs)
      self.assertEqual(outputs.shape, (13,))

    with self.subTest('total_params_count'):
      count_mlp = functools.partial(
          count_mlp_uniform_params,
          hidden_size=8,
          num_hidden_layers=4,
          use_bias=True,
      )
      expected = (
          count_mlp(input_size=7, output_size=11) +  # encode
          2 * count_mlp(input_size=11, output_size=11) +  # process blocks.
          count_mlp(input_size=11, output_size=13)  # decode
      )
      actual = count_actual_params(epd_layer)
      self.assertEqual(actual, expected)

  def test_epd_layer_pre_decode_norm(self):
    mlp_factory = functools.partial(
        standard_layers.Mlp.uniform,
        hidden_size=8,
        hidden_layers=1,
    )
    build = functools.partial(
        standard_layers.Epd.build_using_factories,
        input_size=7,
        output_size=13,
        latent_size=11,
        num_process_blocks=2,
        encode_factory=mlp_factory,
        decode_factory=nnx.Linear,
        process_factory=mlp_factory,
    )
    epd_layer = build(rngs=nnx.Rngs(0))
    normed_epd_layer = build(
        pre_decode_normalization_factory=nnx.LayerNorm, rngs=nnx.Rngs(0)
    )
    inputs = 1e3 * jnp.arange(7, dtype=jnp.float32)
    with self.subTest('output_shape'):
      self.assertEqual(normed_epd_layer(inputs).shape, (13,))
    with self.subTest('layer_norm_params'):
      self.assertEqual(
          count_actual_params(normed_epd_layer),
          count_actual_params(epd_layer) + 2 * 11,
      )
    with self.subTest('bounded_output_scale'):
      # LayerNorm fixes the scale of the decoded latents, so the output norm is
      # bounded by that of the (identically initialized) decoder weights.
      decode_norm = jnp.linalg.norm(normed_epd_layer.decode.kernel[...])
      outputs = normed_epd_layer(inputs) - normed_epd_layer.decode.bias[...]
      self.assertLess(
          jnp.linalg.norm(outputs), jnp.sqrt(11.0) * decode_norm + 1e-5
      )
      self.assertGreater(
          jnp.linalg.norm(epd_layer(inputs)),
          jnp.linalg.norm(normed_epd_layer(inputs)),
      )

  @parameterized.parameters(
      dict(spatial_shape=(5,), use_bias=True),
      dict(spatial_shape=(4, 3), use_bias=False),
  )
  def test_dense_1x1(self, spatial_shape: tuple[int, ...], use_bias: bool):
    """Tests Dense1x1 shapes, parameters and equivalence with 1x1 ConvLevel."""
    in_c, out_c = 6, 4
    layer = standard_layers.Dense1x1(
        input_size=in_c,
        output_size=out_c,
        use_bias=use_bias,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(layer))
    self.assertEqual((layer.input_size, layer.output_size), (in_c, out_c))
    self.assertEqual(
        count_actual_params(layer), in_c * out_c + (out_c if use_bias else 0)
    )
    x = jax.random.normal(jax.random.key(0), (in_c,) + spatial_shape)
    out = layer(x)
    self.assertEqual(out.shape, (out_c,) + spatial_shape)

    # A 1x1 ConvLevel with the same parameters computes the same function.
    kernel = layer.kernel.get_value()
    bias = layer.bias.get_value() if use_bias else None
    conv = standard_layers.ConvLevel(
        input_size=in_c,
        output_size=out_c,
        kernel_size=1,
        use_bias=use_bias,
        w_init=lambda key, shape, dtype: kernel[jnp.newaxis].astype(dtype),
        b_init=lambda key, shape, dtype: bias[:, jnp.newaxis].astype(dtype),
        rngs=nnx.Rngs(1),
    )
    np.testing.assert_allclose(
        out.reshape(out_c, -1), conv(x.reshape(in_c, -1)), rtol=1e-6, atol=1e-6
    )
    with self.assertRaisesRegex(ValueError, 'leading axis'):
      layer(x[:-1])

    # Gradients batch under nested vmap (the motivation over 1x1 convolutions).
    xs = jax.random.normal(jax.random.key(1), (3, 7, in_c) + spatial_shape)

    def loss(module, inputs):
      return jnp.sum(jnp.square(jax.vmap(jax.vmap(module))(inputs)))

    grads = nnx.grad(loss)(layer, xs)
    grad_leaves = jax.tree.leaves(nnx.state(grads, nnx.Param))
    self.assertLen(grad_leaves, 2 if use_bias else 1)
    for leaf in grad_leaves:
      self.assertTrue(np.all(np.isfinite(leaf)))
      self.assertGreater(float(np.abs(leaf).max()), 0.0)

  def test_standardize_is_python_function_and_normalizes_last_axis(self):
    self.assertIsInstance(standard_layers.standardize, types.FunctionType)
    x = jax.random.normal(jax.random.key(0), (5, 32)) * 12.0 + 1e3
    y = standard_layers.standardize(x)
    np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-4)
    np.testing.assert_allclose(y.var(axis=-1), 1.0, atol=1e-3)

  @parameterized.parameters(
      dict(
          input_size=2,
          patch_shape=(12, 22),
          output_size=3,
          kernel_size=(3, 3),
          dilation=1,
          use_bias=True,
      ),
      dict(
          input_size=4,
          patch_shape=(8, 10),
          output_size=2,
          kernel_size=(3, 5),
          dilation=2,
          use_bias=False,
      ),
      dict(
          input_size=3,
          patch_shape=(6, 9),
          output_size=5,
          kernel_size=(1, 1),
          dilation=1,
          use_bias=True,
      ),
  )
  def test_conv_patch(
      self,
      input_size: int,
      patch_shape: tuple[int, int],
      output_size: int,
      kernel_size: tuple[int, int],
      dilation: int,
      use_bias: bool,
  ):
    conv_layer = standard_layers.ConvPatch(
        input_size=input_size,
        output_size=output_size,
        kernel_size=kernel_size,
        dilation=dilation,
        use_bias=use_bias,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(conv_layer))
    self.assertEqual(conv_layer.input_size, input_size)
    self.assertEqual(conv_layer.output_size, output_size)
    inputs = jnp.ones((input_size,) + patch_shape)
    outputs = conv_layer(inputs)
    self.assertEqual(outputs.shape, (output_size,) + patch_shape)
    expected = count_conv_params(input_size, kernel_size, output_size, use_bias)
    self.assertEqual(count_actual_params(conv_layer), expected)

  def test_conv_patch_edge_padding(self):
    rows = jnp.broadcast_to(jnp.arange(6.0)[:, jnp.newaxis], (1, 6, 8))
    select_row_above = jnp.zeros((3, 3)).at[0, 1].set(1.0)
    outputs = _conv_patch_with_kernel(select_row_above)(rows)
    np.testing.assert_allclose(outputs[:, 0], rows[:, 0])
    np.testing.assert_allclose(outputs[:, 1:], rows[:, :-1])

  def test_conv_patch_constant_padding(self):
    rows = jnp.broadcast_to(jnp.arange(6.0)[:, jnp.newaxis], (1, 6, 8))
    select_row_above = jnp.zeros((3, 3)).at[0, 1].set(1.0)
    bc = boundaries.PatchBoundary(mode='constant', constant_value=-5.0)
    outputs = _conv_patch_with_kernel(select_row_above, bc=bc)(rows)
    np.testing.assert_allclose(outputs[:, 0], -5.0)
    np.testing.assert_allclose(outputs[:, 1:], rows[:, :-1])

  def test_conv_patch_dilated_kernel(self):
    rows = jnp.broadcast_to(jnp.arange(6.0)[:, jnp.newaxis], (1, 6, 8))
    select_row_above = jnp.zeros((3, 3)).at[0, 1].set(1.0)
    bc = boundaries.PatchBoundary(mode='constant', constant_value=-9.0)
    conv = _conv_patch_with_kernel(select_row_above, dilation=2, bc=bc)
    outputs = conv(rows)
    np.testing.assert_allclose(outputs[:, :2], -9.0)
    np.testing.assert_allclose(outputs[:, 2:], rows[:, :-2])

  def test_conv_patch_even_kernel(self):
    rows = jnp.broadcast_to(jnp.arange(6.0)[:, jnp.newaxis], (1, 6, 8))
    select_row_below = jnp.zeros((2, 2)).at[1, 0].set(1.0)
    outputs = _conv_patch_with_kernel(select_row_below)(rows)
    np.testing.assert_allclose(outputs[:, :-1], rows[:, 1:])
    np.testing.assert_allclose(outputs[:, -1], rows[:, -1])

  def test_cnn_patch(self):
    cnn_patch = standard_layers.CnnPatch.build_using_factories(
        input_size=3,
        output_size=4,
        hidden_size=6,
        hidden_layers=1,
        rngs=nnx.Rngs(0),
    )
    self.assertEmpty(nnx.find_duplicates(cnn_patch))
    self.assertEqual((cnn_patch.input_size, cnn_patch.output_size), (3, 4))
    self.assertEqual(cnn_patch(jnp.ones((3, 10, 14))).shape, (4, 10, 14))
    expected_params = count_cnn_conv_params(
        input_size=3,
        output_size=4,
        kernel_size=(3, 3),
        hidden_size=6,
        hidden_layers=1,
        use_bias=True,
    )
    self.assertEqual(count_actual_params(cnn_patch), expected_params)

  def test_epd_default_encode_decode(self):
    epd = standard_layers.Epd.build_using_factories(
        input_size=5,
        output_size=2,
        latent_size=8,
        num_process_blocks=2,
        process_factory=standard_layers.Dense1x1,
        rngs=nnx.Rngs(0),
    )
    self.assertIsInstance(epd.encode, standard_layers.Dense1x1)
    self.assertIsInstance(epd.decode, standard_layers.Dense1x1)
    self.assertEqual(epd(jnp.ones((5, 10, 14))).shape, (2, 10, 14))


def count_actual_params(module: nnx.Module):
  return sum(
      [np.prod(x.shape) for x in jax.tree.leaves(nnx.state(module, nnx.Param))]
  )


def count_mlp_uniform_params(
    input_size: int,
    hidden_size: int,
    num_hidden_layers: int,
    output_size: int,
    use_bias: bool,
):
  """Returns the number of parameters in MlpUniform based on settings."""
  n_input = input_size * hidden_size + hidden_size * use_bias
  n_hidden = hidden_size * hidden_size + hidden_size * use_bias
  n_output = hidden_size * output_size + output_size * use_bias
  return n_input + n_hidden * (num_hidden_layers - 1) + n_output


def count_conv_params(
    input_size: int,
    kernel_size: tuple[int, int],
    output_size: int,
    use_bias: bool,
):
  """Returns the number of parameters in ConvLonLat based on settings."""
  n_w_params = np.prod(kernel_size) * input_size * output_size
  n_b_params = output_size
  return n_w_params + n_b_params * use_bias


def count_cnn_conv_params(
    input_size: int,
    output_size: int,
    kernel_size: tuple[int, int],
    hidden_size: int,
    hidden_layers: int,
    use_bias: bool,
):

  def _count_conv_params(input_size, kernel_size, output_size, use_bias):
    n_w_params = np.prod(kernel_size) * input_size * output_size
    n_b_params = output_size
    return n_w_params + n_b_params * use_bias

  param_count = 0
  param_count += _count_conv_params(
      input_size, kernel_size, hidden_size, use_bias
  )
  for _ in range(hidden_layers):
    param_count += _count_conv_params(
        hidden_size, kernel_size, hidden_size, use_bias
    )
  param_count += _count_conv_params(
      hidden_size, kernel_size, output_size, use_bias
  )
  return param_count


def _conv_patch_with_kernel(
    kernel: jax.Array, **kwargs
) -> standard_layers.ConvPatch:
  """Returns a single-channel `ConvPatch` without bias that applies `kernel`."""
  rows, cols = kernel.shape
  conv = standard_layers.ConvPatch(
      input_size=1,
      output_size=1,
      kernel_size=(rows, cols),
      use_bias=False,
      rngs=nnx.Rngs(0),
      **kwargs,
  )
  conv.conv_layer.kernel.set_value(kernel[:, :, jnp.newaxis, jnp.newaxis])
  return conv


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
