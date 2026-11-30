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
"""Variational data assimilation for terrax models.

Entry points, in the order a typical assimilation is set up:

* ``controls``: control variables and the transforms (``ScaledIncrement``,
  ``Identity``) that map them onto filtered slices of model state.
* ``tape_utils``: ``install_tapes`` turns the randomness of a stochastic model
  into noise tapes that can be controlled like model state.
* ``windows``: ``Window`` defines what the model observes; the targets define
  when.  ``AggregatingWindow`` scores the observations inside the rollout
  instead of materializing them, for windows with many observations.
* ``costs``: ``Cost`` composes the prior and misfit terms of a Gibbs posterior
  over the controls: ``ControlPrior``, ``NoisePrior``, ``BackgroundMisfit``
  and ``ObservationMisfit``.
* ``variational``: ``VariationalAssimilation`` ties model, controls, window
  and cost into the cost ``J`` and minimizes it with a ``solvers.Solver``.
"""
