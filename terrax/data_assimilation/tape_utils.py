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
"""Noise tapes: the randomness of a stochastic model as control variables.

A terrax random process draws its noise from samplers.  `install_tapes`
replaces every sampler with a ``TapeSampler`` that replays a fixed sequence of
standardized draws held in a ``RandomnessTape`` variable.  A rollout is then a
deterministic function of the model state and the tapes, so a control
transform can target the tapes like any other state, e.g.
``controls.Identity(target=random_processes.RandomnessTape)``.

The utilities here install tapes, fill them with draws indexed by model step so
that overlapping windows replay the same noise (`set_step_tapes`, with
`PROCESS_STATE` selecting the process state to hand from one window to the
next), and inspect and score them.

Gotchas:

* Processes that sample at initialization (e.g. the AR(1) state of a Gaussian
  random field) consume tape entry 0 when ``initialize_random_processes`` is
  called after the tapes are installed, as ``VariationalAssimilation`` does
  with ``reinitialize_randomness=True``.  This puts their initial state into
  the controls.  Processes that do not sample at initialization leave the last
  entry of such a tape unused.
* Draws beyond the end of a tape fall back to the live sampler, which makes
  the cost stochastic; `validate_tape_lengths` guards against it.

`tape_log_prob` scores the consumed tape entries under the distributions of
their samplers, which is the noise prior ``-log p(η)`` of the cost (see
``costs.NoisePrior``).
"""

from __future__ import annotations

import functools
import math
import operator
from typing import cast, Collection, Mapping

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from terrax.core import module_utils
from terrax.core import random_processes
from terrax.data_assimilation import debug_utils


# The state of the random processes themselves (e.g. the AR(1) state of a
# Gaussian random field, or the rng of a sampler that stays live), as opposed
# to the noise tapes and their playback positions.  Handing these variables
# from the end of one rollout to the start of another continues the processes.
PROCESS_STATE = nnx.All(
    random_processes.Randomness,
    nnx.Not(random_processes.RandomnessTape),
    nnx.Not(random_processes.TapePosition),
)


def _as_key(rng: cx.Field | jax.Array) -> jax.Array:
  """Returns the single PRNG key held by `rng`."""
  if isinstance(rng, cx.Field):
    if rng.shape:
      raise ValueError(f'rng must be a single key, got a field of {rng.dims=}')
    return cast(jax.Array, rng.data)
  return rng


def _random_processes(
    model: nnx.Module,
) -> list[random_processes.RandomProcessModule]:
  return module_utils.retrieve_subclass_modules(
      model, random_processes.RandomProcessModule
  )


def install_tapes(
    model: nnx.Module,
    *,
    length: int,
    rng: cx.Field | jax.Array,
    vectorize_coord: cx.Coordinate | None = None,
    tape_axis: str = 'tape_idx',
    allow_broadcasting: bool = False,
    skip_without_sample_coord: bool = False,
) -> list[str]:
  """Replaces the model's samplers with tapes of prior draws, in place.

  Args:
    model: Model whose ``DistributionSampler``s are replaced.  Every sampler
      of every random process must be a ``DistributionSampler``, i.e. tapes
      must not have been installed before.
    length: Number of draws each tape holds.  Must cover every draw a sampler
      makes during a window evaluation: one per model step for most
      processes, plus one if the process samples at initialization and the
      window re-initializes the randomness.  Draws beyond the tape are *not*
      silent: ``TapeSampler`` falls back to the live sampler, which makes the
      cost stochastic and removes those draws from the control vector; use
      `validate_tape_lengths` to guard against it.
    rng: PRNG key (or scalar field holding one) used to sample the tapes.
    vectorize_coord: Coordinate along which the tapes are vectorized, e.g. the
      ensemble axis of a model vectorized with ``to_vectorized``.  Each member
      then has its own tape and tape position.
    tape_axis: Name of the tape dimension.
    allow_broadcasting: Passed to ``TapeSampler``; whether a tape draw may be
      broadcast against the coordinate requested from the sampler.
    skip_without_sample_coord: Whether to leave samplers that have no fixed
      ``sample_coord`` live instead of raising.  Such samplers draw on a
      coordinate that is only known when they are called (e.g. noise attached
      to the query points of an observation operator), so their draws cannot
      be laid out on a tape.  They remain deterministic functions of the
      model's rng state, but they are not part of the control vector.

  Returns:
    The samplers that were left live, as ``'<ProcessType>.<sampler name>'``.

  Raises:
    ValueError: If any sampler is not a ``DistributionSampler``, or has no
      ``sample_coord`` and `skip_without_sample_coord` is not set.
  """
  key = _as_key(rng)
  samplers = []
  for rp in _random_processes(model):
    for name, sampler in rp.samplers.items():
      samplers.append((rp, name, sampler))
  for rp, name, sampler in samplers:
    if not isinstance(sampler, random_processes.DistributionSampler):
      raise ValueError(
          f'sampler {name!r} of {type(rp).__name__} is a'
          f' {type(sampler).__name__}, expected a DistributionSampler; tapes'
          ' can only be installed once'
      )
    if sampler.sample_coord is None and not skip_without_sample_coord:
      raise ValueError(
          f'sampler {name!r} of {type(rp).__name__} has no sample_coord'
      )
  skipped = [
      f'{type(rp).__name__}.{name}'
      for rp, name, sampler in samplers
      if sampler.sample_coord is None
  ]
  samplers = [x for x in samplers if x[2].sample_coord is not None]
  keys = jax.random.split(key, max(len(samplers), 1))  # pyrefly: ignore[bad-argument-type]
  axis = cx.DummyAxis(tape_axis, length)
  for key, (rp, name, sampler) in zip(keys, samplers):
    assert isinstance(sampler, random_processes.DistributionSampler)
    sample_coord = sampler.sample_coord
    assert sample_coord is not None  # Samplers without one were left out.
    components = [axis, sample_coord]
    tape_position = cx.field(0)
    if vectorize_coord is not None:
      components.insert(0, vectorize_coord)
      tape_position = tape_position.broadcast_like(vectorize_coord)
    tape_coord = cx.coords.compose(*components)
    draws = sampler.distribution.sample(seed=key, sample_shape=tape_coord.shape)
    rp.samplers[name] = random_processes.TapeSampler(
        sampler=sampler,
        tape=cx.field(draws, tape_coord),
        tape_axis=axis,
        tape_position=tape_position,
        allow_broadcasting=allow_broadcasting,
    )
  return skipped


def set_step_tapes(
    model: nnx.Module,
    *,
    first_step: int,
    rng: cx.Field | jax.Array,
    shared: Collection[str] = (),
    names: Collection[str] | None = None,
) -> None:
  """Overwrites tapes with the draws of consecutive model steps, in place.

  Entry ``p`` of a tape becomes the draw of step ``first_step + p``.  The draw
  of a step is a function of `rng`, the sampler, the step and, for a
  vectorized tape, the member; it does not depend on `first_step`.  Windows
  that overlap in time therefore replay the same noise over their overlap: a
  window that starts from the state an earlier analysis reached (prognostics
  and `PROCESS_STATE`) continues that analysis exactly, and a cycled run can
  be resumed without storing its tapes.

  This indexing is for windows that do not re-initialize the random processes
  (``reinitialize_randomness=False``).  With re-initialization, tape entry 0
  is consumed by the initialization rather than by the first step.

  Args:
    model: Module holding tape samplers, see `install_tapes`.
    first_step: Non-negative index of the model step whose draw goes into tape
      entry 0.
    rng: PRNG key (or scalar field holding one) identifying the noise
      realization.
    shared: Samplers, keyed as in `tape_samplers`, whose draws are the same
      for every member of a vectorized tape, e.g. to give all members of an
      ensemble the same model noise and hence the same trajectory.
    names: Samplers to overwrite, keyed as in `tape_samplers`; defaults to
      all of them.

  Raises:
    KeyError: If `shared` or `names` name samplers that have no tape.
  """
  key = _as_key(rng)
  samplers = tape_samplers(model)
  unknown = (set(shared) | set(names or ())) - set(samplers)
  if unknown:
    raise KeyError(
        f'samplers {sorted(unknown)} have no tape, have {sorted(samplers)}'
    )
  for index, (name, sampler) in enumerate(samplers.items()):
    if names is not None and name not in names:
      continue
    source = sampler.sampler
    if not isinstance(source, random_processes.DistributionSampler):
      raise TypeError(
          f'tape of {name!r} replays a {type(source).__name__}, expected a'
          ' DistributionSampler'
      )
    distribution = source.distribution
    tape = sampler.tape.get_value()
    tape_axis = cx.get_coordinate_part(tape, sampler.tape_axis)
    axis = tape.dims.index(tape_axis.dims[0])
    batch_shape = tape.shape[:axis]
    sample_shape = tape.shape[axis + 1 :]
    # The sampler index decorrelates the tapes of different samplers; members
    # of a vectorized tape get their own keys unless the sampler is shared.
    member_keys = jax.random.split(
        jax.random.fold_in(key, index), math.prod(batch_shape)
    )
    if name in shared:
      member_keys = member_keys[jnp.zeros(member_keys.shape[0], jnp.int32)]
    steps = first_step + jnp.arange(tape.shape[axis])

    def draw(member_key, step, distribution=distribution, shape=sample_shape):
      return distribution.sample(
          seed=jax.random.fold_in(member_key, step), sample_shape=shape
      )

    draws = jax.vmap(jax.vmap(draw, in_axes=(None, 0)), in_axes=(0, None))(
        member_keys, steps
    )
    sampler.tape.set_value(cx.field(draws.reshape(tape.shape), tape.coordinate))


def tape_samplers(
    model: nnx.Module,
) -> dict[str, random_processes.TapeSampler]:
  """Returns the replay samplers of `model`, keyed by a descriptive name."""
  samplers = {}
  for i, rp in enumerate(_random_processes(model)):
    for name, sampler in rp.samplers.items():
      if isinstance(sampler, random_processes.TapeSampler):
        samplers[f'{type(rp).__name__}_{i}.{name}'] = sampler
  return samplers


def tape_length(sampler: random_processes.TapeSampler) -> int:
  """Returns the number of draws that `sampler` can replay from its tape."""
  tape = sampler.tape.get_value()
  return cx.get_coordinate_part(tape, sampler.tape_axis).shape[0]


def validate_tape_lengths(model: nnx.Module, expected_draws: int) -> None:
  """Raises if any tape is too short to cover `expected_draws` draws.

  Args:
    model: Module holding the tape samplers.
    expected_draws: Number of draws each sampler makes during a window
      evaluation, see `install_tapes`.
  """
  too_short = {
      name: tape_length(sampler)
      for name, sampler in tape_samplers(model).items()
      if tape_length(sampler) < expected_draws
  }
  if too_short:
    raise ValueError(
        f'tapes are too short for {expected_draws} draws: {too_short}'
    )


def tape_positions(model: nnx.Module) -> dict[str, cx.Field]:
  """Returns the playback position of every tape, keyed as `tape_samplers`."""
  return {
      name: sampler.tape_position.get_value()
      for name, sampler in tape_samplers(model).items()
  }


def total_tape_size(model: nnx.Module) -> int:
  """Returns the total number of tape entries, the size of the noise controls.

  Counts every entry of every tape, including those along dimensions the tapes
  are vectorized over (e.g. an ensemble axis), which is what `tape_log_prob`
  sums over once all entries have been consumed.

  Args:
    model: Module holding the tape samplers.

  Returns:
    The number of entries of all tapes.
  """
  return sum(
      math.prod(sampler.tape.get_value().shape)
      for sampler in tape_samplers(model).values()
  )


def tape_stats(model: nnx.Module) -> dict[str, debug_utils.LeafStats]:
  """Returns statistics of every tape, keyed as `tape_samplers`.

  Useful to check that the optimized tapes stay in the range of their prior,
  e.g. within the support of a truncated normal distribution.

  Args:
    model: Module holding the tape samplers.

  Returns:
    `debug_utils.LeafStats` of the tape of every sampler.
  """
  tapes = {k: s.tape.get_value() for k, s in tape_samplers(model).items()}
  return debug_utils.tree_stats(tapes)


def tape_log_prob(
    model: nnx.Module,
    reference: Mapping[str, cx.Field] | None = None,
) -> cx.Field:
  """Returns the log-probability of all tapes under their sampler priors.

  Computes ``Σ_i log p(η_i)`` over the tape entries that have been consumed,
  summed over the tape and sample dimensions of every sampler.  Any remaining
  dimensions (e.g. an ensemble axis) are preserved.  Must be evaluated after
  the rollout, so that tape positions reflect the draws actually taken.

  Args:
    model: Module holding the tape samplers.
    reference: Optional per-sampler fields to score deviations from, keyed as
      in `tape_samplers`.  Samplers without an entry are scored against their
      distribution's own center.  See ``TapeSampler.tape_log_prob``.

  Returns:
    Field holding the total log-probability.

  Raises:
    ValueError: If `model` has no tapes or `reference` has entries for
      samplers without tapes.
  """
  samplers = tape_samplers(model)
  if not samplers:
    raise ValueError('model has no noise tapes, see `install_tapes`')
  reference = reference or {}
  unknown = set(reference) - set(samplers)
  if unknown:
    raise ValueError(
        f'reference has entries {sorted(unknown)} for samplers without tapes,'
        f' have {sorted(samplers)}'
    )
  return functools.reduce(
      operator.add,
      (s.tape_log_prob(reference.get(name)) for name, s in samplers.items()),
  )
