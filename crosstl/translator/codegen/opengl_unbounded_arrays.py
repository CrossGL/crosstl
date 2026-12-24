"""Lengths of unsized resource arrays in GLSL output whose index has no bound.

A Vulkan or Direct3D program indexes ``uniform sampler2D tex[];`` with any value: the host decides how many
descriptors it binds. OpenGL GLSL requires a length to index such an array with a run-time value.
:mod:`.resource_array_bounds` proves one for many indices (``tex[i & 3]``). For an index it cannot bound, the array now
takes every texture unit that its stage has left, which is as many textures as an OpenGL host can bind to it:

.. code-block:: glsl

    layout(binding = 0) uniform sampler2D base;
    #ifdef VULKAN
    layout(binding = 1) uniform sampler2D tex[];
    #else
    layout(binding = 1) uniform sampler2D tex[gl_MaxTextureImageUnits - 1];
    #endif

The array holds the units from its binding on, so no other texture may have a higher binding, and a program has one
such array of textures and one of images. OpenGL limits a stage's own units and the units of all stages together
(GLSL 4.60 section 7.3), and the length keeps to both.

A program that uses ray queries or ray tracing is a Vulkan program, since OpenGL has neither. Its unsized arrays,
structured buffers included, stay unsized. A buffer array of any other program is refused as before: GLSL has no
constant for the number of storage buffers.
"""

from __future__ import annotations

import re

from ..ast import ArrayAccessNode, IdentifierNode
from ..stage_utils import normalize_stage_name
from .glsl_vulkan_resources import NONUNIFORM_EXTENSION
from .resource_array_bounds import ResourceArrayIndexUnboundedError

__all__ = ["UnboundedResourceArrays"]

_VULKAN_ONLY = re.compile(
    r"^\s*#\s*extension\s+GL_EXT_ray_(?:query|tracing)\s*:\s*(?:require|enable)\b", re.M
)
# A declaration whose Vulkan and OpenGL branches have become the same.
_SAME_BRANCHES = re.compile(r"^#ifdef VULKAN\n((?!#)[^\n]*\n)#else\n\1#endif\n", re.M)
_STAGES = {
    "vertex": "Vertex",
    "tessellation_control": "TessControl",
    "tessellation_evaluation": "TessEvaluation",
    "geometry": "Geometry",
    "fragment": "Fragment",
    "compute": "Compute",
}


def _stage_limit(stage, namespace):
    name = _STAGES.get(stage)
    if name is None:
        return None
    if namespace == "image":
        return f"gl_Max{name}ImageUniforms"
    # The fragment stage's constant predates the other stages and has no stage in its name.
    return f"gl_Max{'' if name == 'Fragment' else name}TextureImageUnits"


def _smallest(values):
    result = values[0]
    for value in values[1:]:
        result = f"min({result}, {value})"
    return result


class UnboundedResourceArrays:
    """The unsized arrays of one rendering that an index without a bound reaches."""

    def __init__(self, names=(), buffers=(), where=None):
        self.names = sorted(names)
        self.buffers = frozenset(buffers)
        self.where = where or {}

    @staticmethod
    def candidates(codegen, ast, names):
        """The arrays in ``names`` that the program only indexes, so that no parameter needs their length."""
        indexed = set()
        nodes = list(codegen.walk_ast(ast))
        for node in nodes:
            if isinstance(node, ArrayAccessNode) and isinstance(
                node.array_expr, IdentifierNode
            ):
                indexed.add(id(node.array_expr))
        whole = {
            node.name
            for node in nodes
            if isinstance(node, IdentifierNode) and id(node) not in indexed
        }
        return {name for name in names if name not in whole}

    @staticmethod
    def placeholder(name):
        """The length the declaration is rendered with until every binding is known."""
        return f"CROSSGL_UNITS_{name}"

    def sizes(self):
        return {name: self.placeholder(name) for name in self.names}

    def finish(self, codegen, ast, target_stage, code, index):
        """``code`` with the length of each array, and ``index``, the end of its ``#extension`` lines, after it."""
        if not self.names:
            return code, index
        vulkan_only = bool(_VULKAN_ONLY.search(code))
        for name in self.names:
            size = "" if vulkan_only else self._units(codegen, ast, target_stage, name)
            code = re.sub(rf"\b{re.escape(self.placeholder(name))}\b", size, code)
        if not vulkan_only:
            return code, index
        code = _SAME_BRANCHES.sub(r"\1", code)
        if re.search(rf"^\s*#\s*extension\s+{NONUNIFORM_EXTENSION}\b", code, re.M):
            return code, index
        # Outside a ``VULKAN`` branch, unsized arrays need the extension unconditionally.
        extension = f"#extension {NONUNIFORM_EXTENSION} : require\n"
        return code[:index] + extension + code[index:], index + len(extension)

    def _units(self, codegen, ast, target_stage, name):
        records = codegen.glsl_resource_binding_records
        record = next((item for item in records if item["name"] == name), None)
        if (
            name in self.buffers
            or record is None
            or not codegen.current_glsl_resource_binding_layouts_supported
            or codegen.glsl_version_is_es(codegen.current_glsl_version_line)
        ):
            raise self._refusal(name)
        others = [
            item
            for item in records
            if item is not record and item["namespace"] == record["namespace"]
        ]
        binding = record["binding"]
        above = next((item for item in others if item["binding"] >= binding), None)
        if above is not None:
            # A binding cannot help against a second such array, or a uniform that GLSL output adds for a sampler.
            added = {
                pair.get("uniform") for pair in codegen.combined_sampler_pairs or []
            }
            if above["name"] in added or above["name"] in self.names:
                raise self._refusal(name)
            raise self._refusal(
                name,
                f", or give it a higher binding than {above['name']}, so that it can take the units that are left",
            )
        namespace = "image" if record["kind"] == "image" else "texture"
        stages = (
            [target_stage] if target_stage else list(getattr(ast, "stages", None) or {})
        )
        limits = [
            _stage_limit(normalize_stage_name(stage), namespace) for stage in stages
        ]
        if not limits or None in limits:
            raise self._refusal(name)
        limit = _smallest(sorted(set(limits)))
        taken = sum(item["count"] for item in others)
        size = f"{limit} - {taken}" if taken else limit
        if binding == taken and namespace == "texture":
            return size
        total = (
            "gl_MaxImageUnits"
            if namespace == "image"
            else "gl_MaxCombinedTextureImageUnits"
        )
        return (
            f"min({size}, {total} - {binding})" if binding else f"min({size}, {total})"
        )

    def _refusal(self, name, advice=""):
        return ResourceArrayIndexUnboundedError(
            f"the unsized resource array {name} is indexed in {self.where[name]} with a value whose "
            f"range gives the array no size; declare the array with a size{advice}",
            target="opengl",
        )
