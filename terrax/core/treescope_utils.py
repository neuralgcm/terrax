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
"""Treescope rendering helpers for Terrax models."""

from __future__ import annotations

import sys
from typing import Any

import fiddle as fdl
from flax import nnx
import treescope


# Treescope lays out a rendering with about 27 Python frames of recursion per
# level of nesting, 2-3x more than it then uses to convert it to HTML. Raising
# the recursion limit by this factor during layout lets it reach the nesting
# that the conversion supports under the unchanged limit.
_RECURSION_LIMIT_FACTOR = 3


def _expand_once_hook() -> treescope.renderers.TreescopeCustomWrapperHook:
  """Returns a treescope hook that expands every module at its first path only.

  Later references to a module are rendered as `Type(...)  # shown at <path>`.
  Fiddle configs are never expanded, since their `repr` expands shared configs
  at every reference as well.
  """
  parts = treescope.rendering_parts
  first_paths: dict[int, str | None] = {}

  def hook(node, path, node_renderer):
    del node_renderer  # unused, nodes are either replaced or left as is.
    if isinstance(node, fdl.Buildable):
      fn = fdl.get_callable(node)
      # Fiddle buildables can wrap functools.partial or callable instances
      # without __qualname__/__name__; fall back to a single-line type name
      # because treescope's collapsed Text rejects newlines.
      callable_name = getattr(
          fn, '__qualname__', getattr(fn, '__name__', type(fn).__name__)
      )
      name = f'{type(node).__name__}[{callable_name}]'
      comment = 'config is not expanded'
    elif isinstance(node, nnx.Module):
      node_id = id(node)
      if node_id not in first_paths:
        first_paths[node_id] = path
        return NotImplemented
      first_path = first_paths[node_id]
      if path is not None and path == first_path:
        # Also holds when a fallback handler renders the same path again.
        return NotImplemented
      name = type(node).__name__
      location = 'earlier' if first_path is None else (first_path or 'root')
      comment = f'shown at {location}'
    else:
      return NotImplemented
    annotation = parts.comment_color(parts.text(f'  # {comment}'))
    return parts.build_one_line_tree_node(
        parts.siblings_with_annotations(
            f'{name}(...)', extra_annotations=[annotation]
        ),
        path,
    )

  return hook


def render_shared_modules_once(
    node: Any,
) -> treescope.rendering_parts.RenderableTreePart:
  """Returns a treescope rendering that expands shared submodules only once.

  Intended for `__treescope_root_repr__` on `Model` instances displayed
  directly, e.g. with `nnx.display(model)`. Models are graphs in which
  operators, diagnostics and transforms hold references to shared submodules.
  The default rendering expands a module at every reference, so that its size
  multiplies with every level of sharing and its nesting exceeds what treescope
  can lay out within the recursion limit (about 36 nested modules by default),
  which raises `RecursionError`. Here a module is expanded at its first
  reference only, later ones point to it, and Fiddle configs such as
  `fiddle_config` are not expanded. This does not apply when a component of a
  model, e.g. `model.operators`, is displayed instead of the model itself.

  Args:
    node: Root object to render.

  Returns:
    Foldable treescope rendering with line annotations.
  """
  renderer = treescope.active_renderer.get().extended_with(
      wrapper_hooks=[_expand_once_hook()]
  )
  recursion_limit = sys.getrecursionlimit()
  sys.setrecursionlimit(_RECURSION_LIMIT_FACTOR * recursion_limit)
  try:
    rendering = renderer.to_foldable_representation(
        node, ignore_exceptions=True
    )
    treescope.active_expansion_strategy.get()(rendering.renderable)
  finally:
    sys.setrecursionlimit(recursion_limit)
  return treescope.rendering_parts.build_full_line_with_annotations(rendering)
