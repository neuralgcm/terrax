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
from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import random_processes
from terrax.core import typing as core_typing
from terrax.data_assimilation import tape_utils
from terrax.toy_model_examples import lorenz96


def _make_model(k_size=4):
  k = cx.LabeledAxis('k', np.arange(k_size))
  random_proc = random_processes.NormalUncorrelated.construct(
      mean=0.0, std=1.0, coord=k, rngs=nnx.Rngs(0)
  )
  param = lorenz96.StochasticLinearParameterization(random_process=random_proc)
  model = lorenz96.Lorenz96(
      k_axis=k, parameterizations=(param,), forcing=8.0, dt=0.05
  )
  model.x.set_value(cx.field(jnp.linspace(-1.0, 1.0, k_size), k))
  model.initialize_random_processes(jax.random.key(0))
  return model, k


class _TwoProcesses(nnx.Module):
  """Holds a process with a fixed sample coordinate and one without."""

  def __init__(self, k):
    self.fixed = random_processes.NormalUncorrelated.construct(
        coord=k, rngs=nnx.Rngs(0)
    )
    self.at_query = random_processes.NormalUncorrelated.construct(
        rngs=nnx.Rngs(1)
    )


def _state_paths(state):
  leaves = jax.tree.leaves_with_path(nnx.to_pure_dict(state))
  return {jax.tree_util.keystr(path) for path, _ in leaves}


class InstallTapesTest(absltest.TestCase):

  def test_replaces_distribution_samplers(self):
    model, k = _make_model()
    tape_utils.install_tapes(model, length=5, rng=jax.random.key(1))
    samplers = tape_utils.tape_samplers(model)
    self.assertLen(samplers, 1)
    (sampler,) = samplers.values()
    self.assertIsInstance(sampler, random_processes.TapeSampler)
    self.assertEqual(sampler.tape.get_value().dims, ('tape_idx', 'k'))
    self.assertEqual(sampler.tape.get_value().shape, (5, k.shape[0]))
    self.assertEqual(tape_utils.tape_length(sampler), 5)

  def test_tapes_are_prior_draws(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=1000, rng=jax.random.key(1))
    (sampler,) = tape_utils.tape_samplers(model).values()
    tape = np.asarray(sampler.tape.get_value().data)
    self.assertAlmostEqual(float(tape.mean()), 0.0, delta=0.1)
    self.assertAlmostEqual(float(tape.std()), 1.0, delta=0.1)

  def test_accepts_scalar_field_rng(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=3, rng=cx.field(jax.random.key(1)))
    self.assertLen(tape_utils.tape_samplers(model), 1)

  def test_vectorized_tapes_have_the_vectorized_coord(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    model, _ = _make_model()
    model = model.to_vectorized({core_typing.SimulationVariable: ensemble})
    tape_utils.install_tapes(
        model, length=5, rng=jax.random.key(1), vectorize_coord=ensemble
    )
    (sampler,) = tape_utils.tape_samplers(model).values()
    self.assertEqual(
        sampler.tape.get_value().dims, ('ensemble', 'tape_idx', 'k')
    )
    self.assertEqual(sampler.tape_position.get_value().dims, ('ensemble',))
    # Members have different noise.
    tape = np.asarray(sampler.tape.get_value().data)
    self.assertFalse(np.allclose(tape[0], tape[1]))

  def test_raises_when_installed_twice(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=3, rng=jax.random.key(1))
    with self.assertRaisesRegex(ValueError, 'installed once'):
      tape_utils.install_tapes(model, length=3, rng=jax.random.key(1))

  def test_samplers_without_sample_coord_raise_or_stay_live(self):
    k = cx.LabeledAxis('k', np.arange(4))
    module = _TwoProcesses(k)
    with self.assertRaisesRegex(ValueError, 'no sample_coord'):
      tape_utils.install_tapes(module, length=3, rng=jax.random.key(1))
    # The failed call left the module untouched.
    self.assertEmpty(tape_utils.tape_samplers(module))
    skipped = tape_utils.install_tapes(
        module, length=3, rng=jax.random.key(1), skip_without_sample_coord=True
    )
    self.assertEqual(skipped, ['NormalUncorrelated.normal'])
    self.assertLen(tape_utils.tape_samplers(module), 1)
    self.assertIsInstance(
        module.at_query.sampler, random_processes.DistributionSampler
    )

  def test_returns_no_skipped_samplers_by_default(self):
    model, _ = _make_model()
    self.assertEqual(
        tape_utils.install_tapes(model, length=3, rng=jax.random.key(1)), []
    )

  def test_rollout_is_deterministic_given_the_tape(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    x0 = model.x.get_value()

    def run(model):
      for _ in range(4):
        model.advance()
      return np.asarray(model.x.get_value().data)

    first = run(model)
    model.x.set_value(x0)
    random_processes.rewind_samplers(model)
    second = run(model)
    np.testing.assert_allclose(first, second)
    # Changing the tape changes the trajectory.
    (sampler,) = tape_utils.tape_samplers(model).values()
    sampler.tape.set_value(sampler.tape.get_value() + 1.0)
    model.x.set_value(x0)
    random_processes.rewind_samplers(model)
    self.assertFalse(np.allclose(first, run(model)))


class SetStepTapesTest(absltest.TestCase):

  def test_draw_of_a_step_does_not_depend_on_the_first_step(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=6, rng=jax.random.key(1))
    (sampler,) = tape_utils.tape_samplers(model).values()
    coordinate = sampler.tape.get_value().coordinate
    tape_utils.set_step_tapes(model, first_step=0, rng=jax.random.key(2))
    from_zero = np.asarray(sampler.tape.get_value().data)
    tape_utils.set_step_tapes(model, first_step=2, rng=jax.random.key(2))
    from_two = np.asarray(sampler.tape.get_value().data)
    np.testing.assert_array_equal(from_two[:4], from_zero[2:])
    self.assertEqual(sampler.tape.get_value().coordinate, coordinate)
    # Another key is another realization.
    tape_utils.set_step_tapes(model, first_step=0, rng=jax.random.key(3))
    self.assertFalse(np.allclose(from_zero, sampler.tape.get_value().data))

  def test_draws_follow_the_sampler_distribution(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=1000, rng=jax.random.key(1))
    tape_utils.set_step_tapes(model, first_step=5, rng=jax.random.key(2))
    (sampler,) = tape_utils.tape_samplers(model).values()
    tape = np.asarray(sampler.tape.get_value().data)
    self.assertAlmostEqual(float(tape.mean()), 0.0, delta=0.1)
    self.assertAlmostEqual(float(tape.std()), 1.0, delta=0.1)
    # Steps are independent draws.
    self.assertFalse(np.allclose(tape[0], tape[1]))

  def test_members_differ_unless_shared(self):
    ensemble = cx.SizedAxis('ensemble', 3)
    model, _ = _make_model()
    model = model.to_vectorized({core_typing.SimulationVariable: ensemble})
    tape_utils.install_tapes(
        model, length=5, rng=jax.random.key(1), vectorize_coord=ensemble
    )
    ((name, sampler),) = tape_utils.tape_samplers(model).items()
    tape_utils.set_step_tapes(model, first_step=0, rng=jax.random.key(2))
    tape = np.asarray(sampler.tape.get_value().data)
    self.assertFalse(np.allclose(tape[0], tape[1]))
    tape_utils.set_step_tapes(
        model, first_step=0, rng=jax.random.key(2), shared=[name]
    )
    shared = sampler.tape.get_value()
    self.assertEqual(shared.dims, ('ensemble', 'tape_idx', 'k'))
    np.testing.assert_array_equal(shared.data[0], shared.data[1])
    np.testing.assert_array_equal(shared.data[0], shared.data[2])

  def test_only_named_samplers_are_overwritten(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    ((name, sampler),) = tape_utils.tape_samplers(model).items()
    before = np.asarray(sampler.tape.get_value().data)
    tape_utils.set_step_tapes(
        model, first_step=0, rng=jax.random.key(2), names=[]
    )
    np.testing.assert_array_equal(sampler.tape.get_value().data, before)
    tape_utils.set_step_tapes(
        model, first_step=0, rng=jax.random.key(2), names=[name]
    )
    self.assertFalse(np.allclose(sampler.tape.get_value().data, before))

  def test_raises_on_unknown_sampler_names(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    with self.assertRaisesRegex(KeyError, 'have no tape'):
      tape_utils.set_step_tapes(
          model, first_step=0, rng=jax.random.key(2), shared=['missing']
      )

  def test_window_continues_the_rollout_of_an_earlier_window(self):
    # Six steps in one window against two steps followed by a window that
    # starts at step 2 from the state the first one reached.
    def run(model, n_steps):
      for _ in range(n_steps):
        model.advance()
      return np.asarray(model.x.get_value().data)

    whole, _ = _make_model()
    tape_utils.install_tapes(whole, length=6, rng=jax.random.key(1))
    tape_utils.set_step_tapes(whole, first_step=0, rng=jax.random.key(2))
    expected = run(whole, 6)

    cycled, _ = _make_model()
    tape_utils.install_tapes(cycled, length=4, rng=jax.random.key(1))
    tape_utils.set_step_tapes(cycled, first_step=0, rng=jax.random.key(2))
    run(cycled, 2)
    tape_utils.set_step_tapes(cycled, first_step=2, rng=jax.random.key(2))
    random_processes.rewind_samplers(cycled)
    np.testing.assert_allclose(run(cycled, 4), expected, rtol=1e-6)


class ProcessStateTest(absltest.TestCase):

  def test_selects_process_state_but_not_tapes_or_positions(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    process = _state_paths(nnx.state(model, tape_utils.PROCESS_STATE))
    tapes = _state_paths(nnx.state(model, random_processes.RandomnessTape))
    positions = _state_paths(nnx.state(model, random_processes.TapePosition))
    everything = _state_paths(nnx.state(model, core_typing.Randomness))
    self.assertNotEmpty(process)
    self.assertNotEmpty(tapes)
    self.assertNotEmpty(positions)
    self.assertEqual(process, everything - tapes - positions)


class ValidateTapeLengthsTest(absltest.TestCase):

  def test_passes_when_long_enough(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    tape_utils.validate_tape_lengths(model, 4)

  def test_raises_when_too_short(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    with self.assertRaisesRegex(ValueError, 'too short'):
      tape_utils.validate_tape_lengths(model, 5)

  def test_no_tapes_is_fine(self):
    model, _ = _make_model()
    tape_utils.validate_tape_lengths(model, 100)


class TapeLogProbTest(absltest.TestCase):

  def test_scores_consumed_entries_under_the_normal_prior(self):
    model, k = _make_model()
    tape_utils.install_tapes(model, length=6, rng=jax.random.key(1))
    for _ in range(4):
      model.advance()
    (sampler,) = tape_utils.tape_samplers(model).values()
    tape = np.asarray(sampler.tape.get_value().data)
    expected = np.sum(-0.5 * tape[:4] ** 2 - 0.5 * np.log(2 * np.pi))
    np.testing.assert_allclose(
        float(tape_utils.tape_log_prob(model).data), expected, rtol=1e-5
    )
    self.assertEqual(
        tape_utils.total_tape_size(model), 6 * k.shape[0]
    )

  def test_keeps_ensemble_dimension(self):
    ensemble = cx.SizedAxis('ensemble', 2)
    model, _ = _make_model()
    model = model.to_vectorized({core_typing.SimulationVariable: ensemble})
    tape_utils.install_tapes(
        model, length=4, rng=jax.random.key(1), vectorize_coord=ensemble
    )
    model.advance()
    log_prob = tape_utils.tape_log_prob(model)
    self.assertEqual(log_prob.dims, ('ensemble',))
    positions = tape_utils.tape_positions(model)
    (position,) = positions.values()
    np.testing.assert_array_equal(position.data, 1)
    # Every member has its own tape, so the ensemble counts towards the size.
    self.assertEqual(tape_utils.total_tape_size(model), 2 * 4 * 4)


class TapeLogProbValidationTest(absltest.TestCase):

  def test_raises_without_tapes(self):
    model, _ = _make_model()
    with self.assertRaisesRegex(ValueError, 'no noise tapes'):
      tape_utils.tape_log_prob(model)

  def test_raises_on_reference_for_unknown_sampler(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=4, rng=jax.random.key(1))
    with self.assertRaisesRegex(ValueError, 'samplers without tapes'):
      tape_utils.tape_log_prob(model, {'unknown': cx.field(0.0)})


class TapeStatsTest(absltest.TestCase):

  def test_reports_stats_per_sampler(self):
    model, _ = _make_model()
    tape_utils.install_tapes(model, length=5, rng=jax.random.key(1))
    stats = tape_utils.tape_stats(model)
    self.assertNotEmpty(stats)
    for name, sampler in tape_utils.tape_samplers(model).items():
      self.assertEqual(stats[name].shape, sampler.tape.get_value().shape)
      self.assertEqual(stats[name].nonfinite_count, 0)

  def test_empty_without_tapes(self):
    model, _ = _make_model()
    self.assertEmpty(tape_utils.tape_stats(model))


if __name__ == '__main__':
  absltest.main()
