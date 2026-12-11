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

"""Types used by terrax API."""

from __future__ import annotations

import dataclasses
import datetime
import functools
from typing import Any, Callable, Generic, Mapping, Protocol, TypeVar

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from terrax.core import scales

units = scales.units
#
# Generic types.
#
Array = np.ndarray | jax.Array
Dtype = jax.typing.DTypeLike | Any
Numeric = float | int | Array
PRNGKeyArray = jax.Array
ShapeDtypeStruct = jax.ShapeDtypeStruct
Timestep = np.timedelta64 | float
TimedeltaLike = str | np.timedelta64 | pd.Timestamp | datetime.timedelta
ShapeFloatStruct = functools.partial(ShapeDtypeStruct, dtype=jnp.float32)
Quantity = scales.Quantity

T = TypeVar('T')
T_co = TypeVar('T_co', covariant=True)


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass
class Auxiliary(Generic[T_co]):
  """Wrapper marking a query entry that `observe` uses but does not return.

  See `Query` for how `Auxiliary` combines with coordinate and field entries.

  `Auxiliary` is a pytree node, so it is preserved by JAX transformations and
  `jax.tree.map(fn, queries, is_leaf=cx.is_field)` applies `fn` to wrapped
  fields and re-wraps the results. Include `Auxiliary` in `is_leaf` to treat
  wrapped entries as single leaves. Use `unwrap_auxiliary` to access the
  wrapped entry.
  """

  spec: T_co

  def tree_flatten(self):
    return (self.spec,), None

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    del aux_data
    return cls(children[0])


def unwrap_auxiliary(spec: T | Auxiliary[T]) -> tuple[T, bool]:
  """Returns underlying spec and a bool indicating if spec is Auxiliary."""
  is_auxiliary = isinstance(spec, Auxiliary)
  inner = spec.spec if is_auxiliary else spec
  return inner, is_auxiliary


#
# Main structured API types.
#
Fields = dict[str, cx.Field]
NestedFields = dict[str, Fields]
Observation = dict[str, dict[str, cx.Field]]
# A query maps variable names to entries that are either computed by the model
# (a coordinate) or supplied by the caller (a field). `Auxiliary` only controls
# whether an entry is returned by `observe`:
#
# * `Coordinate`: computed on the coordinate and returned.
# * `Auxiliary(Coordinate)`: requests an intermediate on the coordinate that is
#   consumed within `observe`, e.g. by an operator's fallback transform or by
#   query forwarding, and is not returned.
# * `Field`: supporting data, e.g. query locations, that is returned unchanged
#   so that outputs are self-descriptive.
# * `Auxiliary(Field)`: supporting data, e.g. conditioning inputs of
#   observation operators, that is not returned.
Query = Mapping[
    str,
    cx.Coordinate | cx.Field | Auxiliary[cx.Coordinate] | Auxiliary[cx.Field],
]
Queries = dict[str, Query]
InputFields = NestedFields  # Deprecated. Use NestedFields instead.


#
# Generic unstructured input/output types.
#
Pytree = Any
PyTreeState = TypeVar('PyTreeState')


#
# Simulation state types, structs and function signatures.
#


class DynamicInput(nnx.Variable):
  """A class for variables that hold conditioning data for the simulation.

  Their values are set by `update_dynamic_inputs` and are not changed while the
  model is run, see `SimulationVariable`.
  """


class SimulationVariable(nnx.Variable):
  """A base class for variables that capture dynamic simulation state.

  Running a model (`assimilate`, `advance`, `observe`, and the methods that
  initialize random processes or reset diagnostics) changes the values of
  simulation variables only. `DynamicInput` values change only in
  `update_dynamic_inputs`. Variables of all other types (parameters, constants,
  normalization statistics, etc.) keep their values while a model is run; they
  are set by steps that are not a part of a rollout, such as optimizer updates,
  restoring a checkpoint, `update_from_xarray` or calibration.

  Code that runs models relies on this: rollouts carry simulation variables
  (other than noise tapes that are replayed) between the steps of `nnx.scan`
  and close over the rest, `InferenceModel` passes only `SimulationState`
  between calls, and checkpoints store all variables other than simulation
  variables and dynamic inputs. A value written to a variable of another type
  while a model is run is hence silently discarded by rollouts. State that
  evolves with the simulation must be held in a `Prognostic`, `Diagnostic`,
  `Randomness` or `Coupling` variable, which are the types that make up
  `Model.simulation_state`.

  The known exception is `transforms.StreamNorm` with `update_stats=True`, which
  updates its statistics on every call. That transform does not update them by
  default; the mode is meant for calibration (see
  `model_calibrators.CollectNormalizationStats`), which runs the model under
  `nnx.jit` so that all updates are kept.

  `testing.assert_only_simulation_state_changes` checks a module against this
  rule.
  """


class Prognostic(SimulationVariable):
  """Variables that represent the prognostic state of the simulation."""


class Diagnostic(SimulationVariable):
  """Variables that represent the diagnostic state of the simulation."""


class Randomness(SimulationVariable):
  """Variables that represent the random processes state of the simulation."""


class Coupling(SimulationVariable):
  """Variables that represent the coupling state of the simulation."""


class Control(nnx.Variable):
  """Variables that hold control values optimized by data assimilation."""


class ControlParams(nnx.Variable):
  """Variables that hold fixed parameters of data assimilation controls."""


State = TypeVar('State')


@dataclasses.dataclass(frozen=True)
class SimulationState(Generic[State]):
  """Simulation state decomposed into prognostic, diagnostic and randomness.

  Attributes:
    prognostics: Prognostic state of the simulation.
    diagnostics: Optional diagnostic state of the simulation.
    randomness: Optional state of random processes in the simulation.
    extras: Optional additional simulation state variables.
  """

  prognostics: State
  diagnostics: State
  randomness: State
  extras: dict[str, State] = dataclasses.field(default_factory=dict)


jax.tree_util.register_dataclass(
    SimulationState,
    data_fields=('prognostics', 'diagnostics', 'randomness', 'extras'),
    meta_fields=(),
)


StepFn = Callable[[PyTreeState], PyTreeState]


#
# Auxiliary types for intermediate computations.
#
@dataclasses.dataclass(eq=True, order=True, frozen=True)
class KeyWithCosLatFactor:
  """Class describing a key by `name` and an integer `factor_order`."""

  name: str
  factor_order: int


#
# Protocol definitions.
#


class Transform(Protocol):
  """Protocol for pytree transforms."""

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    ...

  def output_shapes(
      self, input_shapes: dict[str, cx.Field]
  ) -> dict[str, cx.Field]:
    ...


class FieldTransform(Protocol):
  """Protocol for elementwise transforms supporting single item delivery."""

  def __call__(self, inputs: cx.Field) -> cx.Field:
    ...


class ObservationOperator(Protocol):
  """Protocol for observation operators."""

  def observe(
      self,
      inputs: dict[str, cx.Field],
      query: Query,
  ) -> dict[str, cx.Field]:
    """Returns observations for `query`.

    The result contains exactly the entries of `query` that are not wrapped in
    `Auxiliary`, see `Query` for the meaning of query entries.

    Args:
      inputs: Fields from which observations are computed.
      query: Entries to observe, keyed by variable name.
    """
    ...


TransformFactory = Callable[..., Transform]
