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

"""Tests for train_utils."""

import dataclasses
from unittest import mock

from absl.testing import absltest
import jax
from terrax.training import train_utils


@dataclasses.dataclass(frozen=True)
class _FakeDevice:
  platform: str
  coords: tuple[int, int, int]


def _fake_devices(platform: str, count: int) -> list[_FakeDevice]:
  return [_FakeDevice(platform, (0, 0, i)) for i in range(count)]


class GetTpuPhysicalMeshShapeTest(absltest.TestCase):

  def test_gpus_are_not_a_tpu_torus(self):
    # GPU devices have `coords` in recent jax; two of them must not be read as
    # a 1x1x2 torus, which create_spmd_mesh has no layout for.
    with mock.patch.object(jax, 'devices', return_value=_fake_devices('gpu', 2)):
      self.assertIsNone(train_utils.get_tpu_physical_mesh_shape())

  def test_tpus_are_read_as_a_torus(self):
    with mock.patch.object(jax, 'devices', return_value=_fake_devices('tpu', 4)):
      self.assertEqual(train_utils.get_tpu_physical_mesh_shape(), (1, 1, 4))

  def test_cpus_have_no_torus(self):
    self.assertEqual(jax.devices()[0].platform, 'cpu')
    self.assertIsNone(train_utils.get_tpu_physical_mesh_shape())


if __name__ == '__main__':
  absltest.main()
