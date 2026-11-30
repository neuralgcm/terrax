# Copyright 2026 Google LLC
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
"""Control variables and the transforms that map them onto model state.

Variational assimilation does not optimize the model state directly: it
optimizes controls ``v`` that a transform maps onto the state.  The textbook
choice is ``x = x_b + σ ⊙ v``, where ``x_b`` is a background state and ``σ``
the typical size of its errors, e.g. the spread of a background ensemble (see
`ScaledIncrement`).  This makes every control O(1), which is what standard
optimizers work best with.

A transform selects the model variables it controls with an nnx filter
(``target``), as ``Model.to_vectorized`` does.  Within the selected state,
leaves are addressed by name: the shortest suffix of their path that identifies
them, usually just the variable name.  Leaves that are not controlled, e.g.
``time``, are passed through unchanged.

Typical usage::

  transform = controls.ScaledIncrement.from_background_ensemble(
      background_ensemble, dim='bg_ens', target=typing.Prognostic
  )
  system = variational.VariationalAssimilation(
      model, controls={'state': transform}, window=..., cost=...
  )
"""

from __future__ import annotations

import abc
import collections
import functools
import math
from typing import Any, Sequence

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from terrax.core import typing


def _unique_suffix_names(paths: Sequence[tuple[str, ...]]) -> list[str]:
  """Returns the shortest path suffix that identifies each path, dotted.

  Leaves are addressed by name, so that transforms read naturally
  (``background={'temperature': ...}``) and do not depend on where a model
  keeps its state.  Variables that repeat structurally, e.g. the ``tape`` of
  every noise process, are told apart by as many leading path components as
  it takes: ``'obs_noise.random_process.samplers.normal.tape'``.

  Args:
    paths: Path components of every leaf.

  Returns:
    The name of every leaf, in the order of `paths`.

  Raises:
    ValueError: If two paths cannot be told apart.
  """
  lengths = [1] * len(paths)
  while True:
    names = ['.'.join(p[-n:]) for p, n in zip(paths, lengths)]
    counts = collections.Counter(names)
    clashing = [i for i, name in enumerate(names) if counts[name] > 1]
    if not clashing:
      return names
    extended = False
    for i in clashing:
      if lengths[i] < len(paths[i]):
        lengths[i] += 1
        extended = True
    if not extended:
      raise ValueError(
          f'leaf paths {[paths[i] for i in clashing]} cannot be told apart'
      )


def _leaf_names(tree: Any) -> list[tuple[str, Any]]:
  """Returns ``(name, leaf)`` pairs for the field leaves of `tree`."""
  leaves = jax.tree.leaves_with_path(tree, is_leaf=cx.is_field)
  paths = []
  for path, leaf in leaves:
    if not path:
      raise ValueError('cannot name a leaf with an empty path')
    if not cx.is_field(leaf):
      raise TypeError(
          f'controlled state must consist of cx.Field values, got {type(leaf)}'
          f' at {jax.tree_util.keystr(path)}'
      )
    paths.append(tuple(jax.tree_util.keystr((k,), simple=True) for k in path))
  names = _unique_suffix_names(paths)
  return [(name, leaf) for name, (_, leaf) in zip(names, leaves)]


def named_leaves(tree: Any) -> typing.Fields:
  """Returns the field leaves of `tree` keyed by name.

  Args:
    tree: Pytree of ``cx.Field`` leaves, e.g. ``nnx.to_pure_dict(state)``.

  Returns:
    Fields keyed by the shortest dotted path suffix that identifies them,
    which is the name of the leaf whenever that is unique.
  """
  return dict(_leaf_names(tree))


def replace_named_leaves(tree: Any, values: typing.Fields) -> Any:
  """Returns `tree` with each field leaf replaced by `values[name]`."""
  names = iter(name for name, _ in _leaf_names(tree))
  return jax.tree.map(
      lambda leaf: values[next(names)], tree, is_leaf=cx.is_field
  )


def state_values(
    model: nnx.Module, target: nnx.filterlib.Filter
) -> typing.Fields:
  """Returns the values of the variables of `model` selected by `target`."""
  values = named_leaves(nnx.to_pure_dict(nnx.state(model, target)))
  if not values:
    raise ValueError(f'{target=} does not select any variables of the model')
  return values


def update_state_values(
    model: nnx.Module, target: nnx.filterlib.Filter, values: typing.Fields
) -> None:
  """Writes `values` onto the variables of `model` selected by `target`."""
  pure = nnx.to_pure_dict(nnx.state(model, target))
  nnx.update(model, replace_named_leaves(pure, values))


def _pool_spread(spread: jax.Array) -> jax.Array:
  """Returns the root mean variance of the non-zero entries, zero elsewhere."""
  used = spread > 0
  variance = jnp.sum(jnp.where(used, spread**2, 0.0))
  variance = variance / jnp.maximum(jnp.sum(used), 1)
  return jnp.where(used, jnp.sqrt(variance), 0.0)


def _floor(field: cx.Field, relative_floor: float) -> cx.Field:
  """Returns `field` clipped from below at `relative_floor * field.max()`."""
  largest = cx.reduce(jnp.max, field, *field.named_dims)
  return cx.cmap(jnp.maximum)(field, relative_floor * largest)


def ensemble_spread(
    ensemble: typing.Fields,
    dim: str | cx.Coordinate,
    *,
    pool_over: Sequence[str] = (),
    min_relative_scale: float = 0.0,
) -> typing.Fields:
  """Returns the standard deviation of `ensemble` along `dim`, per variable.

  This is the scale of `ScaledIncrement.from_background_ensemble`.

  Args:
    ensemble: Ensemble states, one field per variable.  `dim` must be present
      on all entries.
    dim: Ensemble dimension to reduce over.
    pool_over: Dimensions over which the variance is pooled (averaged), so
      that the spread does not depend on them.  A small ensemble gives a noisy
      estimate of the spread of every single entry; pooling over dimensions
      along which the spread is statistically homogeneous removes most of
      that noise.  For spectral coefficients, pooling over the longitudinal
      wavenumber makes the scale a function of level and total wavenumber
      only.  Entries on which all members agree exactly, such as the unused
      coefficients of a spectral truncation, are left out of the pool and get
      zero spread.  Each dimension must be present on some entry of
      `ensemble`; entries without it are not pooled over it.
    min_relative_scale: Floor applied to the spread of each variable, as a
      fraction of that variable's largest spread.  A positive floor also
      applies to entries with zero spread, which un-pins them: keep it at
      zero when such entries are structurally unused.  A floor also raises
      the scale of entries whose spread is far below the largest of their
      variable (specific humidity aloft, for one) to well above that spread;
      observations that do not constrain such entries directly then leave
      them free to take large increments.

  Returns:
    The spread of every variable, without `dim`.

  Raises:
    ValueError: If `ensemble` is empty, has fewer than 2 members or none of
      its entries has a dimension of `pool_over`.
  """
  if not ensemble:
    raise ValueError('cannot estimate background statistics from no fields')
  missing = set(pool_over) - set().union(*(f.dims for f in ensemble.values()))
  if missing:
    raise ValueError(f'{sorted(missing)} of {pool_over=} are not in ensemble')
  # ddof=1 gives the unbiased spread estimate customary in ensemble DA.
  spread_fn = functools.partial(jnp.std, ddof=1)
  result = {}
  for name, field in ensemble.items():
    ensemble_size = math.prod(field.untag(dim).positional_shape)
    if ensemble_size < 2:
      raise ValueError(
          f'need at least 2 members along {dim=} to estimate the background'
          f' spread, got {ensemble_size} for {name!r}'
      )
    spread = cx.reduce(spread_fn, field, dim)
    pooled = [spread.axes.get(d, d) for d in pool_over if d in spread.dims]
    if pooled:
      layout = spread.dims
      spread = cx.cmap(_pool_spread)(spread.untag(*pooled))
      spread = spread.tag(*pooled).order_as(*layout)
    result[name] = _floor(spread, min_relative_scale)
  return result


class ControlTransform(nnx.Module, abc.ABC):
  """Maps the controls of one group onto a filtered slice of model state.

  A (partial) bijection ``U`` between controls and the controlled leaves of the
  target state: ``values = U(controls)`` and ``controls = U⁻¹(values)``.
  Subclasses implement `to_values` and `to_controls` on the controlled leaves;
  the base class selects the leaves, handles shared dimensions and passes the
  other leaves through.

  Attributes:
    target: nnx filter selecting the model variables this transform acts on,
      e.g. ``typing.Prognostic``, ``random_processes.RandomnessTape`` or
      ``nnx.All(typing.Prognostic, nnx.WithTag('da'))``.
    names: Names of the leaves of the target state that are controlled.  None
      controls every floating point leaf.
    shared_dims: Dimensions of the model state along which a single control
      is shared, e.g. the ensemble axis of a vectorized model.  Each must be
      a dimension of some controlled leaf; leaves without it are not shared
      along it.
  """

  def __init__(
      self,
      target: nnx.filterlib.Filter,
      names: Sequence[str] | None = None,
      shared_dims: Sequence[str] = (),
  ):
    self.target = target
    self.names = None if names is None else tuple(names)
    self.shared_dims = tuple(shared_dims)

  def controlled_names(self, state: typing.Fields) -> tuple[str, ...]:
    """Returns the names of the leaves of `state` that are controlled."""
    if self.names is None:
      # `dtype` is None for non-array data, such as datetimes.
      return tuple(
          k
          for k, v in state.items()
          if v.dtype is not None and jnp.issubdtype(v.dtype, jnp.floating)
      )
    missing = [name for name in self.names if name not in state]
    if missing:
      raise KeyError(
          f'controlled {missing} are not in the target state {sorted(state)}'
      )
    return self.names

  @abc.abstractmethod
  def to_controls(self, values: typing.Fields) -> typing.Fields:
    """Returns controls that reproduce the controlled `values`, i.e. U⁻¹."""

  @abc.abstractmethod
  def to_values(self, controls: typing.Fields) -> typing.Fields:
    """Returns model state values for the controlled leaves, i.e. U."""

  def init_controls(self, state: typing.Fields) -> typing.Fields:
    """Returns the controls that reproduce the controlled leaves of `state`.

    When set, `shared_dims` are averaged over prior to converting to controls.

    Args:
      state: Current values of the target state, see `state_values`.

    Returns:
      Control values keyed by controlled leaf name.
    """
    names = self.controlled_names(state)
    if not names:
      raise ValueError(
          f'{type(self).__name__} with {self.target=} controls no leaves of'
          f' the target state {sorted(state)}'
      )
    return self.to_controls({
        k: cx.reduce(jnp.mean, state[k], *self.shared_dims, allow_missing=True)
        for k in names
    })

  def to_state(
      self, controls: typing.Fields, template: typing.Fields
  ) -> typing.Fields:
    """Returns the full target state for `controls`.

    Controlled leaves are mapped through `to_values` and broadcast against the
    corresponding leaf of `template`.  All other leaves are taken from
    `template`.

    Args:
      controls: Control values of this group.
      template: Current values of the target state, see `state_values`.

    Returns:
      Values for every leaf of the target state.
    """
    values = self.to_values(controls)
    unexpected = set(values) - set(template)
    if unexpected:
      raise ValueError(
          f'transform produced values for {sorted(unexpected)}, which are not'
          f' in the target state {sorted(template)}'
      )
    state = dict(template)
    for name, value in values.items():
      state[name] = value.broadcast_like(template[name])
    return state


class Identity(ControlTransform):
  """Optimizes model state values directly, ``x = v``.

  Appropriate when the controlled values are already comparably scaled, e.g.
  the standardized draws of a noise tape or the state of a toy model.  Pass
  ``shared_dims=('ensemble',)`` to share the control across the members of an
  ensemble-vectorized model; by default every member has its own control.
  """

  def to_controls(self, values: typing.Fields) -> typing.Fields:
    return dict(values)

  def to_values(self, controls: typing.Fields) -> typing.Fields:
    return dict(controls)


def _validate_keys(
    values: typing.Fields, reference: typing.Fields, name: str
) -> None:
  unexpected = set(values) - set(reference)
  if unexpected:
    raise ValueError(
        f'{name} keys {sorted(unexpected)} are not known to the transform,'
        f' which was built for {sorted(reference)}'
    )


def _safe_divide(numerator: cx.Field, denominator: cx.Field) -> cx.Field:
  """Returns `numerator / denominator`, or 0 where the denominator is 0."""

  def divide(x: jax.Array, y: jax.Array) -> jax.Array:
    # The denominator is masked twice so that the gradient is finite (rather
    # than NaN) at the locations where the division is skipped.
    is_valid = y != 0
    return jnp.where(is_valid, x / jnp.where(is_valid, y, 1.0), 0.0)

  return cx.cmap(divide)(numerator, denominator)


class ScaledIncrement(ControlTransform):
  """Optimizes dimensionless increments relative to a background state.

  ``values = background + scale * controls``, so ``controls == 0`` reproduces
  the background and a unit control corresponds to a one-``scale``
  perturbation of the state.  The controlled leaves are the keys of
  `background`; see `from_background_ensemble` for building the scale from an
  ensemble.

  Controls live on the coordinates of the background: dimensions of the model
  state that the background does not have (e.g. the ensemble axis of a
  vectorized model) are shared.  Dimensions that the background *does* have
  can be shared too, through `shared_dims`: with a background ensemble and
  ``shared_dims=('ensemble',)`` a single increment moves every member,
  ``x_m = b_m + scale ⊙ v``.  On noise tapes this is a shared model error
  increment on top of each member's own prior draw, which keeps the ensemble
  spread fixed instead of letting a proper score inflate it member by member.

  Attributes:
    background: Background state, one field per controlled leaf.
    scale: Non-negative scale for each leaf, with coordinates that broadcast
      against `background`.  Entries that are zero pin the corresponding
      state value to the background.
  """

  def __init__(
      self,
      background: typing.Fields,
      scale: typing.Fields,
      *,
      target: nnx.filterlib.Filter,
      shared_dims: Sequence[str] = (),
  ):
    if set(background) != set(scale):
      raise ValueError(
          f'background keys {sorted(background)} do not match scale keys'
          f' {sorted(scale)}'
      )
    super().__init__(
        target, names=tuple(background), shared_dims=shared_dims
    )
    self.background = typing.ControlParams(dict(background))
    self.scale = typing.ControlParams(dict(scale))

  @classmethod
  def from_background_ensemble(
      cls,
      ensemble: typing.Fields,
      dim: str | cx.Coordinate,
      *,
      target: nnx.filterlib.Filter,
      min_relative_scale: float = 1e-2,
      shared_dims: Sequence[str] = (),
      pool_over: Sequence[str] = (),
  ) -> ScaledIncrement:
    """Builds a transform whose scale is the spread of a background ensemble.

    Uses the ensemble mean as the background and the ensemble standard
    deviation as the scale, see `ensemble_spread`.

    Args:
      ensemble: Background states, one field per variable.  `dim` must be
        present on all entries.
      dim: Ensemble dimension to reduce over.
      target: Filter selecting the model variables to control.
      min_relative_scale: Floor applied to the standard deviation of each
        variable, as a fraction of that variable's largest standard deviation.
        Without a floor, entries on which the ensemble happens to agree (e.g.
        barely excited spectral modes) would be pinned to the background and
        the problem would be badly conditioned.  With sparse observations the
        floor can do more harm than good, see `ensemble_spread`.
      shared_dims: See `ControlTransform`.
      pool_over: Dimensions over which the ensemble variance is pooled, see
        `ensemble_spread`.

    Returns:
      A `ScaledIncrement` whose controls are O(1).
    """
    scale = ensemble_spread(
        ensemble,
        dim,
        pool_over=pool_over,
        min_relative_scale=min_relative_scale,
    )
    background = {
        k: cx.reduce(jnp.mean, v, dim) for k, v in ensemble.items()
    }
    return cls(background, scale, target=target, shared_dims=shared_dims)

  def background_values(self) -> typing.Fields:
    """Returns the background state, i.e. the values at ``controls == 0``."""
    return dict(self.background.get_value())

  def to_values(self, controls: typing.Fields) -> typing.Fields:
    background = self.background.get_value()
    scale = self.scale.get_value()
    _validate_keys(controls, background, 'control')
    # `background[k]` leads the sum so that the result keeps the dimension
    # order of the background rather than that of the controls.
    return {k: background[k] + scale[k] * v for k, v in controls.items()}

  def to_controls(self, values: typing.Fields) -> typing.Fields:
    background = self.background.get_value()
    scale = self.scale.get_value()
    _validate_keys(values, background, 'value')
    controls = {}
    for k, v in values.items():
      increment = _safe_divide(v - background[k], scale[k])
      # Controls live on the coordinates of the background and scale, minus
      # the shared dimensions: average the increment over any other dimension
      # of the state, e.g. an ensemble axis.
      control_dims = set(background[k].dims) | set(scale[k].dims)
      control_dims -= set(self.shared_dims)
      extra = [d for d in increment.named_dims if d not in control_dims]
      controls[k] = cx.reduce(jnp.mean, increment, *extra)
    return controls

  def init_controls(self, state: typing.Fields) -> typing.Fields:
    # Unlike the base class, the increment is averaged over `shared_dims`
    # rather than the state, so that a background ensemble (one background
    # per member) with a shared increment starts at zero controls.
    names = self.controlled_names(state)
    return self.to_controls({k: state[k] for k in names})


class ControlGroup(nnx.Module):
  """A control transform together with the control variable it acts on.

  Groups are what `variational.VariationalAssimilation` optimizes: the
  optimizer sees ``nnx.state(group, typing.Control)`` and the group knows how
  to turn it back into model state.

  Attributes:
    transform: Transform of this group.
    control: Control values of this group.
  """

  def __init__(self, transform: ControlTransform, state: typing.Fields):
    """Initializes the controls so that they reproduce `state`.

    Args:
      transform: Transform of this group.
      state: Current values of the target state, see `state_values`.

    Raises:
      ValueError: If a shared dimension of `transform` is not a dimension of
        any controlled leaf of `state`.
    """
    names = transform.controlled_names(state)
    dims = set().union(*(state[k].dims for k in names))
    missing = set(transform.shared_dims) - dims
    if missing:
      raise ValueError(
          f'shared dimensions {sorted(missing)} are not dimensions of the'
          f' controlled leaves {sorted(names)}'
      )
    self.transform = transform
    self.control = typing.Control(transform.init_controls(state))

  def values(self) -> typing.Fields:
    """Returns the current control values."""
    return dict(self.control.get_value())

  def state_values(self) -> typing.Fields:
    """Returns the controlled leaves in model state space, ``U(controls)``.

    Unlike `to_state`, the result is not broadcast against the model state,
    so a control shared across an ensemble is returned once.
    """
    return self.transform.to_values(self.values())

  def to_state(self, template: typing.Fields) -> typing.Fields:
    """Returns the target state for the current controls, see `to_state`."""
    return self.transform.to_state(self.values(), template)

  def apply(self, model: nnx.Module) -> typing.Fields:
    """Writes the state for the current controls onto `model`.

    Args:
      model: Model whose target variables are updated in place.

    Returns:
      The values written, keyed by leaf name.
    """
    target = self.transform.target
    state = self.to_state(state_values(model, target))
    update_state_values(model, target, state)
    return state
