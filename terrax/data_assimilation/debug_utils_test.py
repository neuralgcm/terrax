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
import jax
import jax.numpy as jnp
import numpy as np
from terrax.data_assimilation import debug_utils


class TreeStatsTest(absltest.TestCase):

  def test_stats_of_known_values(self):
    k = cx.SizedAxis('k', 4)
    tree = {'x': cx.field(jnp.array([-1.0, 0.0, 1.0, 2.0]), k)}
    stats = debug_utils.tree_stats(tree)
    self.assertEqual(list(stats), ['x'])
    self.assertEqual(stats['x'].shape, (4,))
    self.assertEqual(stats['x'].min, -1.0)
    self.assertEqual(stats['x'].max, 2.0)
    self.assertAlmostEqual(stats['x'].rms, np.sqrt(6 / 4), places=5)
    self.assertEqual(stats['x'].nonfinite_count, 0)

  def test_nested_paths(self):
    k = cx.SizedAxis('k', 2)
    tree = {'a': {'b': cx.field(jnp.zeros(2), k)}, 'c': jnp.zeros(3)}
    self.assertCountEqual(debug_utils.tree_stats(tree), ['a.b', 'c'])

  def test_counts_and_excludes_nonfinite_entries(self):
    tree = {'x': jnp.array([1.0, jnp.nan, jnp.inf, -3.0])}
    stats = debug_utils.tree_stats(tree)['x']
    self.assertEqual(stats.nonfinite_count, 2)
    self.assertEqual(stats.min, -3.0)
    self.assertEqual(stats.max, 1.0)
    self.assertTrue(np.isfinite(stats.rms))

  def test_skips_non_floating_leaves(self):
    tree = {'x': jnp.zeros(3), 'key': jax.random.key(0), 'n': jnp.arange(3)}
    self.assertEqual(list(debug_utils.tree_stats(tree)), ['x'])

  def test_format_stats(self):
    tree = {'a': jnp.zeros(2), 'bb': jnp.ones(2)}
    formatted = debug_utils.format_stats(debug_utils.tree_stats(tree))
    self.assertLen(formatted.splitlines(), 2)
    self.assertIn('a ', formatted)
    self.assertIn('bb', formatted)
    self.assertIn('no floating point', debug_utils.format_stats({}))


if __name__ == '__main__':
  absltest.main()
