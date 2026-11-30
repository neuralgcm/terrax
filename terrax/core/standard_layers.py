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
"""Modules for standard NN layers: MLP, Convolutions, Pooling, etc."""

from __future__ import annotations

import itertools
from typing import Callable, Literal, Protocol, Sequence

from flax import nnx
from flax import typing as flax_typing
from flax.nnx.nn import recurrent as nnx_recurrent
import jax
import jax.numpy as jnp
from terrax.core import boundaries
from terrax.core import typing

default_w_init = nnx.initializers.lecun_normal()
default_b_init = nnx.initializers.zeros_init()

ResizeMode = Literal['upsample', 'downsample']
ResizeMethod = Literal['bilinear', 'nearest', 'cubic', 'lanczos3', 'lanczos5']


class UnaryLayer(Protocol):
  """Protocol for neural network layers that transform `Array` --> `Array`.

  This is a protocol, so we can use any module that implements the same
  signature without complicating the inheretance hierarchy. Currently input and
  output sizes are assumed to be leading dimensions in layer input/output
  shapes, with the rest of the shapes being preserved.
  """

  def __init__(self, input_size: int, output_size: int, **kwargs):
    ...

  def __call__(self, inputs: jax.Array) -> jax.Array:
    ...

  @property
  def input_size(self) -> int:
    ...

  @property
  def output_size(self) -> int:
    ...


UnaryLayerFactory = Callable[..., UnaryLayer]


class Mlp(nnx.Module):
  """Multi-layer-perceptron."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      intermediate_sizes: Sequence[int],
      activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      use_bias: bool = True,
      w_init_final: nnx.initializers.Initializer | None = None,
      b_init_final: nnx.initializers.Initializer | None = None,
      activate_final: bool = False,
      dtype: typing.Dtype = jnp.float32,
      rngs: nnx.Rngs,
  ):
    """Constructs a MLP layer.

    Args:
      input_size: size of the input array.
      output_size: size of the array returned by the last layer.
      intermediate_sizes: sequence of hidden layer sizes.
      activation: activation function to apply between linear layers.
      w_init: initializer for linear layer kernels.
      b_init: initializer for linear layer biases.
      use_bias: whether to use bias in linear layers.
      w_init_final: initializer for the final linear layer kernel.
      b_init_final: initializer for the final linear layer bias.
      activate_final: whether to activate outputs of the final layer.
      dtype: linear layer param dtype.
      rngs: rngs for linear layers.
    """
    self.input_size = input_size
    self.output_size = output_size
    output_sizes = tuple(intermediate_sizes) + (output_size,)
    if w_init_final is None:
      w_init_final = w_init
    if b_init_final is None:
      b_init_final = b_init
    self.activation = activation
    self.activate_final = activate_final
    output_sizes = tuple(output_sizes)
    input_sizes = (input_size,) + output_sizes[:-1]
    layers = []
    for i, (d_in, d_out) in enumerate(zip(input_sizes, output_sizes)):
      layers.append(
          nnx.Linear(
              in_features=d_in,
              out_features=d_out,
              kernel_init=w_init if i < len(input_sizes) - 1 else w_init_final,
              bias_init=b_init if i < len(input_sizes) - 1 else b_init_final,
              use_bias=use_bias,
              param_dtype=dtype,
              rngs=rngs,
          )
      )
    self.layers = nnx.List(layers)

  def __call__(
      self,
      inputs: jax.Array,
  ) -> jax.Array:
    """Applies Mlp to `inputs`."""
    num_layers = len(self.layers)
    out = inputs
    for i, layer in enumerate(self.layers):
      out = layer(out)
      if i < (num_layers - 1) or self.activate_final:
        out = self.activation(out)
    return out

  # TODO(dkochkov): Deprecate MlpUniform in favor of this classmethod.
  @classmethod
  def uniform(
      cls,
      input_size: int,
      output_size: int,
      *,
      hidden_size: int,
      hidden_layers: int,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.gelu,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      use_bias: bool = True,
      w_init_final: nnx.initializers.Initializer | None = None,
      b_init_final: nnx.initializers.Initializer | None = None,
      activate_final: bool = False,
      dtype: typing.Dtype = jnp.float32,
      rngs: nnx.Rngs,
  ):
    intermediate_sizes = (hidden_size,) * hidden_layers
    return cls(
        input_size=input_size,
        output_size=output_size,
        intermediate_sizes=intermediate_sizes,
        activation=activation,
        w_init=w_init,
        b_init=b_init,
        use_bias=use_bias,
        w_init_final=w_init_final,
        b_init_final=b_init_final,
        activate_final=activate_final,
        dtype=dtype,
        rngs=rngs,
    )


class MlpUniform(Mlp):
  """Multi-layer perceptron module with uniform layer sizes."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      hidden_size: int,
      n_hidden_layers: int,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.gelu,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      use_bias: bool = True,
      w_init_final: nnx.initializers.Initializer | None = None,
      b_init_final: nnx.initializers.Initializer | None = None,
      activate_final: bool = False,
      dtype: typing.Dtype = jnp.float32,
      rngs: nnx.Rngs,
  ):
    intermediate_sizes = (hidden_size,) * n_hidden_layers
    super().__init__(
        input_size=input_size,
        output_size=output_size,
        intermediate_sizes=intermediate_sizes,
        activation=activation,
        w_init=w_init,
        b_init=b_init,
        use_bias=use_bias,
        w_init_final=w_init_final,
        b_init_final=b_init_final,
        activate_final=activate_final,
        dtype=dtype,
        rngs=rngs,
    )


def conv_dilated_ncw(
    inputs,
    kernel,
    strides,
    padding_lax,
    lhs_dilation,
    rhs_dilation,
    dimension_numbers,
    feature_group_count,
    precision,
    out_sharding=None,
):
  """A modified version of conv_general_dilated that uses NCW convention."""
  del dimension_numbers  # unused.
  return jax.lax.conv_general_dilated(
      inputs,
      kernel,
      strides,
      padding_lax,
      lhs_dilation=lhs_dilation,
      rhs_dilation=rhs_dilation,
      dimension_numbers=('NCW', 'WIO', 'NCW'),
      feature_group_count=feature_group_count,
      precision=precision,
      out_sharding=out_sharding,
  )


# TODO(dkochkov) Investigate performance of recurrent layers.


class LSTMCell(nnx_recurrent.LSTMCell):
  """LSTM cell layer."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      rngs: nnx.Rngs,
      **kwargs,
  ):
    super().__init__(
        in_features=input_size,
        hidden_features=output_size,
        rngs=rngs,
        **kwargs,
    )


class OptimizedLSTMCell(nnx_recurrent.OptimizedLSTMCell):
  """Optimized LSTM cell layer."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      rngs: nnx.Rngs,
      **kwargs,
  ):
    super().__init__(
        in_features=input_size,
        hidden_features=output_size,
        rngs=rngs,
        **kwargs,
    )


class GRUCell(nnx_recurrent.GRUCell):
  """GRU cell layer."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      rngs: nnx.Rngs,
      **kwargs,
  ):
    super().__init__(
        in_features=input_size,
        hidden_features=output_size,
        rngs=rngs,
        **kwargs,
    )


class SimpleCell(nnx_recurrent.SimpleCell):
  """Simple cell layer."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      rngs: nnx.Rngs,
      **kwargs,
  ):
    super().__init__(
        in_features=input_size,
        hidden_features=output_size,
        rngs=rngs,
        **kwargs,
    )


class Dense1x1(nnx.Module):
  """Pointwise (`1x1`) channel mixing along the leading axis.

  Maps inputs of shape `[input_size, *spatial]` to `[output_size, *spatial]`
  with one matmul over the channel axis, `out[o, ...] = sum_c kernel[c, o] *
  inputs[c, ...] + bias[o]`, for any number of trailing axes. This is a `1x1`
  convolution (`ConvLevel(kernel_size=1)`, `ConvLonLat(kernel_size=(1, 1))`)
  without the convolution machinery: parameters are a plain `[input_size,
  output_size]` kernel and a `[output_size]` bias, and the einsum has complete
  `vmap` batching rules, whereas the backward pass of `conv_general_dilated`
  (grouped convolutions) is not implemented for batched kernels with unbatched
  inputs under sharding, which nested-`vmap` programs on TPU hit. Prefer it
  over `1x1` convolutions.
  """

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      use_bias: bool = True,
      precision: flax_typing.PrecisionLike = None,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      dtype: typing.Dtype = jnp.float32,
      rngs: nnx.Rngs,
  ):
    """Constructs a Dense1x1 layer.

    Args:
      input_size: Size of the leading (channel) axis of the inputs.
      output_size: Size of the leading (channel) axis of the outputs.
      use_bias: Whether to add a per-output-channel bias.
      precision: Numerical precision of the matmul.
      w_init: Initializer of the `[input_size, output_size]` kernel.
      b_init: Initializer of the `[output_size]` bias.
      dtype: Parameter dtype.
      rngs: Random number generators for parameter initialization.
    """
    self.input_size = input_size
    self.output_size = output_size
    self.precision = precision
    self.kernel = nnx.Param(
        w_init(rngs.params(), (input_size, output_size), dtype)
    )
    self.bias: nnx.Param | None
    if use_bias:
      self.bias = nnx.Param(b_init(rngs.params(), (output_size,), dtype))
    else:
      self.bias = None

  def __call__(self, inputs: jax.Array) -> jax.Array:
    """Mixes the channels of `inputs` of shape `[input_size, *spatial]`."""
    if inputs.shape[0] != self.input_size:
      raise ValueError(
          f'Expected a leading axis of size {self.input_size}, got'
          f' {inputs.shape=}.'
      )
    out = jnp.einsum(
        'c...,co->o...',
        inputs,
        self.kernel.get_value(),
        precision=self.precision,
    )
    if self.bias is not None:
      bias = self.bias.get_value()
      out = out + bias.reshape(bias.shape + (1,) * (out.ndim - 1))
    return out


class ConvLevel(nnx.Conv):
  """1D convolution in the NCW data format that preserves tail axis shape."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      kernel_size: int,
      strides: int | Sequence[int] = 1,
      padding: str = 'SAME',
      input_dilation: int = 1,
      kernel_dilation: int = 1,
      use_bias: bool = True,
      precision: flax_typing.PrecisionLike = None,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      rngs: nnx.Rngs,
  ):
    self.input_size = input_size
    self.output_size = output_size
    # ensures that `bias` broadcasts correctly.
    ncw_b_init = lambda key, shape, dtype: b_init(key, shape + (1,), dtype)
    super().__init__(
        in_features=input_size,
        out_features=output_size,
        kernel_size=kernel_size,
        strides=strides,
        padding=padding,
        input_dilation=input_dilation,
        kernel_dilation=kernel_dilation,
        use_bias=use_bias,
        precision=precision,
        kernel_init=w_init,
        bias_init=ncw_b_init,
        conv_general_dilated=conv_dilated_ncw,
        rngs=rngs,
    )


class CnnLevel(nnx.Module):
  """1D CNN in the NCW data format that preserves tail axis shape."""

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      channels: Sequence[int],
      kernel_sizes: int | Sequence[int],
      strides: int | Sequence[int] = 1,
      padding: str = 'SAME',
      input_dilation: int = 1,
      kernel_dilations: int | Sequence[int] = 1,
      use_bias: bool = True,
      precision: flax_typing.PrecisionLike = None,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      w_init_final: nnx.initializers.Initializer = default_w_init,
      b_init_final: nnx.initializers.Initializer = default_b_init,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.gelu,
      activate_final: bool = False,
      rngs: nnx.Rngs,
  ):
    self.input_size = input_size
    self.output_size = output_size
    n_hidden = len(channels)
    n_total = n_hidden + 1
    if isinstance(kernel_sizes, int):
      kernel_sizes = [kernel_sizes] * n_total
    if isinstance(kernel_dilations, int):
      kernel_dilations = [kernel_dilations] * n_total
    channels = list(channels) + [output_size]
    if len(set([len(channels), len(kernel_sizes), len(kernel_dilations)])) != 1:
      raise ValueError(
          f'Missing kernel | dilation specs for {n_total=} '
          f'layers, got {kernel_sizes=}, {kernel_dilations=}.'
      )
    w_inits = [w_init] * n_hidden + [w_init_final]
    b_inits = [b_init] * n_hidden + [b_init_final]
    params = zip(channels, kernel_sizes, kernel_dilations, w_inits, b_inits)
    layers = []
    din = input_size
    for dout, kernel, dilation, w_init_i, b_init_i in params:
      layers.append(
          ConvLevel(
              input_size=din,
              output_size=dout,
              kernel_size=kernel,
              strides=strides,
              input_dilation=input_dilation,
              kernel_dilation=dilation,
              padding=padding,
              use_bias=use_bias,
              w_init=w_init_i,
              b_init=b_init_i,
              precision=precision,
              rngs=rngs,
          )
      )
      din = dout
    self.layers = nnx.List(layers)
    self.activation = activation
    self.activate_final = activate_final

  def __call__(self, inputs: jax.Array) -> jax.Array:
    out = inputs
    num_layers = len(self.layers)
    for i, layer in enumerate(self.layers):
      out = layer(out)
      if i < (num_layers - 1) or self.activate_final:
        out = self.activation(out)
    return out


class _Conv2dWithBoundary(nnx.Module):
  """2D convolution with a leading channel axis and boundary-condition padding.

  Inputs are padded by `bc` with `(k - 1) * dilation` ghost cells along each
  axis, split as in `'SAME'` padding, and convolved with `'VALID'` padding, so
  outputs keep the spatial shape of the inputs.
  """

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      use_bias: bool = True,
      kernel_size: tuple[int, int] = (3, 3),
      dilation: int = 1,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      bc: boundaries.BoundaryCondition,
      rngs: nnx.Rngs,
  ):
    self.input_size = input_size
    self.output_size = output_size
    self.conv_layer = nnx.Conv(
        in_features=input_size,
        out_features=output_size,
        kernel_size=kernel_size,
        rngs=rngs,
        padding='VALID',
        kernel_dilation=dilation,
        use_bias=use_bias,
        kernel_init=w_init,
        bias_init=b_init,
    )
    self.bc = bc
    totals = [(k - 1) * dilation for k in kernel_size]
    self.pad_width = tuple((t // 2, t - t // 2) for t in totals)

  def __call__(self, inputs: typing.Array) -> jax.Array:
    pad = jax.vmap(self.bc.pad_array, in_axes=(0, None))
    outputs = self.conv_layer(jnp.moveaxis(pad(inputs, self.pad_width), 0, -1))
    return jnp.moveaxis(outputs, -1, 0)


class ConvLonLat(_Conv2dWithBoundary):
  """Two dimensional convolution with lon-lat padding and leading channel axis.

  This module maps inputs of shape [din, lon, lat] -> [dout, lon, lat],
  preserving the tail axes shape.
  """

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      use_bias: bool = True,
      kernel_size: tuple[int, int] = (3, 3),
      dilation: int = 1,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      rngs: nnx.Rngs,
  ):
    super().__init__(
        input_size=input_size,
        output_size=output_size,
        use_bias=use_bias,
        kernel_size=kernel_size,
        dilation=dilation,
        w_init=w_init,
        b_init=b_init,
        bc=boundaries.LonLatBoundary(),
        rngs=rngs,
    )


class ConvPatch(_Conv2dWithBoundary):
  """Two dimensional convolution on patches with leading channel axis.

  Maps inputs of shape `[din, row, col] -> [dout, row, col]`. Values beyond the
  patch edges are filled by `bc` (`PatchBoundary()`, i.e. edge replication, by
  default).
  """

  def __init__(
      self,
      input_size: int,
      output_size: int,
      *,
      use_bias: bool = True,
      kernel_size: tuple[int, int] = (3, 3),
      dilation: int = 1,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      bc: boundaries.BoundaryCondition | None = None,
      rngs: nnx.Rngs,
  ):
    super().__init__(
        input_size=input_size,
        output_size=output_size,
        use_bias=use_bias,
        kernel_size=kernel_size,
        dilation=dilation,
        w_init=w_init,
        b_init=b_init,
        bc=boundaries.PatchBoundary() if bc is None else bc,
        rngs=rngs,
    )


def standardize(inputs: jax.Array, epsilon: float = 1e-5) -> jax.Array:
  """Re-exposes `jax.nn.standardize(axis=-1)` for config serialization."""
  mean = jnp.mean(inputs, axis=-1, keepdims=True)
  # Two-pass variance (`jax.nn.standardize` uses `E[x^2] - E[x]^2`, which loses
  # float32 precision for inputs with a large mean).
  var = jnp.mean(jnp.square(inputs - mean), axis=-1, keepdims=True)
  return (inputs - mean) * jax.lax.rsqrt(var + epsilon)


@nnx.dataclass
class Epd(nnx.Module):
  """EPD layer parameterized by encode/process/decode layers.

  Attributes:
    encode: Layer mapping inputs to the latent representation.
    decode: Layer mapping the latent representation to outputs.
    process_blocks: Layers applied residually to the latents.
    pre_decode_norm: Optional normalization of the latents applied before
      decoding, i.e. the final normalization of pre-norm residual stacks. It is
      applied to the latents as produced by the process blocks (the last axis
      for `nnx.Linear`-based layers).
    post_encode_activation: Optional activation applied after encoding.
    pre_decode_activation: Optional activation applied before decoding (after
      `pre_decode_norm`).
    final_activation: Optional activation applied to the outputs.
  """

  encode: UnaryLayer
  decode: UnaryLayer
  process_blocks: Sequence[UnaryLayer] = nnx.data()
  pre_decode_norm: nnx.Module | None = nnx.data(default=None)
  post_encode_activation: Callable[[jax.Array], jax.Array] | None = None
  pre_decode_activation: Callable[[jax.Array], jax.Array] | None = None
  final_activation: Callable[[jax.Array], jax.Array] | None = None

  @property
  def input_size(self) -> int:
    return self.encode.input_size

  @property
  def output_size(self) -> int:
    return self.decode.output_size

  @classmethod
  def build_using_factories(
      cls,
      input_size: int,
      output_size: int,
      *,
      latent_size: int,
      num_process_blocks: int,
      encode_factory: UnaryLayerFactory = Dense1x1,
      process_factory: UnaryLayerFactory,
      decode_factory: UnaryLayerFactory = Dense1x1,
      pre_decode_normalization_factory: Callable[..., nnx.Module] | None = None,
      post_encode_activation: Callable[[jax.Array], jax.Array] | None = None,
      pre_decode_activation: Callable[[jax.Array], jax.Array] | None = None,
      final_activation: Callable[[jax.Array], jax.Array] | None = None,
      rngs: nnx.Rngs,
  ) -> Epd:
    """Builds an `Epd` layer from layer factories.

    Args:
      input_size: Size of the inputs.
      output_size: Size of the outputs.
      latent_size: Size of the latent representation.
      num_process_blocks: Number of residual process blocks.
      encode_factory: Factory of the encoder layer (`Dense1x1` by default).
      process_factory: Factory of the process blocks.
      decode_factory: Factory of the decoder layer (`Dense1x1` by default).
      pre_decode_normalization_factory: Optional factory called as
        `factory(latent_size, rngs=rngs)` for the normalization applied to the
        latents before decoding, e.g. `nnx.LayerNorm`.
      post_encode_activation: Optional activation applied after encoding.
      pre_decode_activation: Optional activation applied before decoding.
      final_activation: Optional activation applied to the outputs.
      rngs: Random number generators.

    Returns:
      The `Epd` layer.
    """
    encode = encode_factory(input_size, latent_size, rngs=rngs)
    decode = decode_factory(latent_size, output_size, rngs=rngs)
    process_blocks = tuple([
        process_factory(latent_size, latent_size, rngs=rngs)
        for _ in range(num_process_blocks)
    ])
    if pre_decode_normalization_factory is None:
      pre_decode_norm = None
    else:
      pre_decode_norm = pre_decode_normalization_factory(latent_size, rngs=rngs)
    return cls(
        encode=encode,
        decode=decode,
        process_blocks=process_blocks,
        pre_decode_norm=pre_decode_norm,
        post_encode_activation=post_encode_activation,
        pre_decode_activation=pre_decode_activation,
        final_activation=final_activation,
    )

  def __call__(self, inputs: jax.Array) -> jax.Array:
    """Applies all EPD layers to inputs."""
    encoded = self.encode(inputs)
    if self.post_encode_activation is not None:
      encoded = self.post_encode_activation(encoded)
    current = encoded
    for process_block in self.process_blocks:
      current = current + process_block(current)
    if self.pre_decode_norm is not None:
      current = self.pre_decode_norm(current)
    if self.pre_decode_activation is not None:
      current = self.pre_decode_activation(current)
    out = self.decode(current)
    if self.final_activation is not None:
      return self.final_activation(out)
    return out


@nnx.dataclass
class Sequential(nnx.Module, pytree=False):
  """Layer that applies a collection of layers in sequence."""

  layers: Sequence[UnaryLayer] = nnx.data()

  @property
  def input_size(self) -> int:
    return self.layers[0].input_size

  @property
  def output_size(self) -> int:
    return self.layers[-1].output_size

  @classmethod
  def build_using_factories(
      cls,
      input_size: int,
      output_size: int,
      *,
      intermediate_sizes: tuple[int | str, ...],
      layer_factories: Sequence[UnaryLayerFactory],
      rngs: nnx.Rngs,
  ) -> Sequential:
    replace_values = {'input_size': input_size, 'output_size': output_size}
    # Resolve string references in intermediate_sizes to actual values.
    resolved_intermediate_sizes = tuple(
        replace_values[s] if isinstance(s, str) else s
        for s in intermediate_sizes
    )
    in_out_sizes = resolved_intermediate_sizes + (output_size,)
    built_layers = []
    for (d_in, d_out), layer_factory in zip(
        itertools.pairwise(in_out_sizes), layer_factories, strict=True
    ):
      built_layers.append(layer_factory(d_in, d_out, rngs=rngs))
    return cls(layers=tuple(built_layers))

  def __call__(self, inputs: jax.Array) -> jax.Array:
    current = inputs
    for layer in self.layers:
      current = layer(current)
    return current


@nnx.dataclass
class _Cnn2dBase(nnx.Module, pytree=False):
  """Shared multi-layer 2D CNN stack preserving spatial tail shape."""

  conv_layers: Sequence[_Conv2dWithBoundary] = nnx.data()
  activation: Callable[[jax.Array], jax.Array]
  activation_final: Callable[[jax.Array], jax.Array] | None = None
  pre_norm: nnx.Module | None = nnx.data(default=None)

  @property
  def input_size(self) -> int:
    return self.conv_layers[0].input_size

  @property
  def output_size(self) -> int:
    return self.conv_layers[-1].output_size

  def __call__(self, inputs: jax.Array) -> jax.Array:
    if self.pre_norm is not None:
      inputs = self.pre_norm(inputs)
    for i, layer in enumerate(self.conv_layers):
      inputs = layer(inputs)
      if i != len(self.conv_layers) - 1:
        inputs = self.activation(inputs)
    if self.activation_final is not None:
      inputs = self.activation_final(inputs)
    return inputs


@nnx.dataclass
class CnnLonLat(_Cnn2dBase, pytree=False):
  """CNN that uses ConvLonLat layers and preserves tail axis shape."""

  @classmethod
  def build_using_factories(
      cls,
      input_size: int,
      output_size: int,
      *,
      hidden_size: int,
      hidden_layers: int,
      kernel_size: tuple[int, int] = (3, 3),
      dilation: int = 1,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.gelu,
      activation_final: Callable[[jax.Array], jax.Array] | None = None,
      use_bias: bool = True,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      w_init_final: nnx.initializers.Initializer | None = None,
      b_init_final: nnx.initializers.Initializer | None = None,
      pre_normalization_factory: Callable[..., nnx.Module] | None = None,
      rngs: nnx.Rngs,
  ) -> CnnLonLat:
    """Builds a ConvLonLatTower with the given parameters."""
    if w_init_final is None:
      w_init_final = w_init
    if b_init_final is None:
      b_init_final = b_init
    sizes = [input_size] + [hidden_size] * (hidden_layers + 1) + [output_size]
    num_conv_layers = len(sizes) - 1
    layers = []
    for i, (d_in, d_out) in enumerate(itertools.pairwise(sizes)):
      is_final = i == num_conv_layers - 1
      layers.append(
          ConvLonLat(
              input_size=d_in,
              output_size=d_out,
              use_bias=use_bias,
              kernel_size=kernel_size,
              dilation=dilation,
              w_init=w_init_final if is_final else w_init,
              b_init=b_init_final if is_final else b_init,
              rngs=rngs,
          )
      )
    if pre_normalization_factory is None:
      pre_norm = None
    else:
      pre_norm = pre_normalization_factory(input_size, rngs=rngs)
    return cls(
        conv_layers=tuple(layers),
        activation=activation,
        activation_final=activation_final,
        pre_norm=pre_norm,
    )


@nnx.dataclass
class CnnPatch(_Cnn2dBase, pytree=False):
  """CNN that uses `ConvPatch` layers and preserves tail axis shape."""

  @classmethod
  def build_using_factories(
      cls,
      input_size: int,
      output_size: int,
      *,
      hidden_size: int,
      hidden_layers: int,
      kernel_size: tuple[int, int] = (3, 3),
      dilation: int = 1,
      bc_factory: Callable[[], boundaries.BoundaryCondition] = (
          boundaries.PatchBoundary
      ),
      activation: Callable[[jax.Array], jax.Array] = jax.nn.gelu,
      activation_final: Callable[[jax.Array], jax.Array] | None = None,
      use_bias: bool = True,
      w_init: nnx.initializers.Initializer = default_w_init,
      b_init: nnx.initializers.Initializer = default_b_init,
      w_init_final: nnx.initializers.Initializer | None = None,
      b_init_final: nnx.initializers.Initializer | None = None,
      pre_normalization_factory: Callable[..., nnx.Module] | None = None,
      rngs: nnx.Rngs,
  ) -> CnnPatch:
    """Builds a `CnnPatch` stack of `hidden_layers + 2` convolutions.

    Args:
      input_size: Number of input channels.
      output_size: Number of output channels.
      hidden_size: Number of channels between convolutions.
      hidden_layers: Number of hidden-to-hidden convolutions.
      kernel_size: Kernel size of every convolution.
      dilation: Kernel dilation of every convolution.
      bc_factory: Returns the boundary condition of a convolution. It is a
        factory rather than an instance so that each layer owns its
        `BoundaryCondition` module.
      activation: Activation applied between convolutions.
      activation_final: Optional activation applied to the outputs.
      use_bias: Whether the convolutions add a bias.
      w_init: Kernel initializer for non-final convolutions.
      b_init: Bias initializer for non-final convolutions.
      w_init_final: Optional kernel initializer for the final convolution.
      b_init_final: Optional bias initializer for the final convolution.
      pre_normalization_factory: Optional factory called as
        `factory(input_size, rngs=rngs)` for input pre-normalization.
      rngs: Random number generators for parameter initialization.

    Returns:
      The `CnnPatch` stack.
    """
    if w_init_final is None:
      w_init_final = w_init
    if b_init_final is None:
      b_init_final = b_init
    sizes = [input_size] + [hidden_size] * (hidden_layers + 1) + [output_size]
    num_conv_layers = len(sizes) - 1
    layers = []
    for i, (d_in, d_out) in enumerate(itertools.pairwise(sizes)):
      is_final = i == num_conv_layers - 1
      layers.append(
          ConvPatch(
              input_size=d_in,
              output_size=d_out,
              use_bias=use_bias,
              kernel_size=kernel_size,
              dilation=dilation,
              w_init=w_init_final if is_final else w_init,
              b_init=b_init_final if is_final else b_init,
              bc=bc_factory(),
              rngs=rngs,
          )
      )
    if pre_normalization_factory is None:
      pre_norm = None
    else:
      pre_norm = pre_normalization_factory(input_size, rngs=rngs)
    return cls(
        conv_layers=tuple(layers),
        activation=activation,
        activation_final=activation_final,
        pre_norm=pre_norm,
    )


class ResizeLonLat(nnx.Module):
  """Layer to resize array inputs."""

  def __init__(
      self,
      resize_ratio: tuple[int, int] = (2, 2),
      *,
      mode: ResizeMode,
      method: ResizeMethod = 'bilinear',
  ):
    self.resize_ratio = resize_ratio
    self.method = method
    self.mode = mode

  def __call__(self, inputs: typing.Array):

    fixed_shape, lon_lat_shape = inputs.shape[:-2], inputs.shape[-2:]
    if self.mode == 'upsample':
      lon_lat_shape = jax.tree.map(
          lambda x, s: x * s, lon_lat_shape, self.resize_ratio
      )

    elif self.mode == 'downsample':
      div_fn = lambda x, y: divmod(x, y)[0]
      mod_fn = lambda x, y: divmod(x, y)[1]
      lon_lat_shape = jax.tree.map(div_fn, lon_lat_shape, self.resize_ratio)
      remainders = jax.tree.map(mod_fn, lon_lat_shape, self.resize_ratio)
      if remainders != (0, 0):
        raise ValueError(
            f'{lon_lat_shape=} is not divisible by {self.resize_ratio=}'
        )
    else:
      raise ValueError(f'Invalid mode: {self.mode}')
    return jax.image.resize(
        inputs, fixed_shape + lon_lat_shape, method=self.method
    )
