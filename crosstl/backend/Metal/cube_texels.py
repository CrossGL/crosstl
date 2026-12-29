"""Texels of Metal cube textures that are addressed by face.

``t.read(coord, face, lod)`` and ``t.write(value, coord, face)`` name a texel of a ``texturecube``, and those of a
``texturecube_array`` also name its cube. Other languages only sample a cube: HLSL's ``TextureCube``, GLSL's
``samplerCube`` and WGSL's ``texture_cube`` have no texel fetch, and SPIR-V's ``OpImageFetch`` refuses the dimension.
All of them, and Metal itself (MSL 4.0 section 2.9), see the same memory as an array of two-dimensional textures, six
layers to a cube in the order of the faces. So a cube texture that a program only reads or writes by face, and never
samples, imports as ``texture2d_array``, which the host binds as an array view of its cube texture::

    texturecube<float> t;         t.read(p, face, 1)        ->  t.read(p, face, 1) of a texture2d_array<float>
    texturecube_array<float> a;   a.write(v, p, face, cube) ->  a.write(v, p, cube * 6 + face)
                                  a.get_array_size()        ->  a.get_array_size() / 6

A texture that is sampled as well keeps its type, and the import refuses the read.
"""

from __future__ import annotations

import re
from typing import Any

from ..common_ast import BinaryOpNode, MethodCallNode, VariableNode
from .reference_arrays import _replace
from .texture_atomics import TEXTURE_ATOMIC_METHODS
from .texture_parameters import TextureParameters, root_variable

__all__ = ["read_cubes_as_arrays"]

_CUBE = re.compile(r"\b(texture|depth)cube(_array)?(?=\s*<)")
# The texel operations, with the place of the coordinate among their arguments.
_TEXELS = {
    "read": 0,
    "sparse_read": 0,
    "write": 1,
    **{method: 0 for method in TEXTURE_ATOMIC_METHODS},
    "atomic_store": 1,
}


def read_cubes_as_arrays(ast: Any) -> None:
    """Make two-dimensional arrays of the cube textures of ``ast`` whose texels are addressed by face alone."""
    textures = TextureParameters(ast)
    cubes = {
        key for key, parameter in textures.of.items() if _CUBE.search(parameter.vtype)
    }
    if not cubes:
        return
    addressed, others, calls = set(), set(), []
    for function in textures.functions:
        nodes = list(textures.nodes(function))
        methods = {}
        for node in nodes:
            variable = isinstance(node, MethodCallNode) and root_variable(node.object)
            if variable:
                methods[id(variable)] = node
        for node in nodes:
            if not isinstance(node, VariableNode):
                continue
            key = (id(function), node.name)
            if key not in cubes:
                continue
            call = methods.get(id(node))
            if call is not None and call.method in _TEXELS:
                addressed.add(key)
                calls.append((key, call))
            elif call is not None and call.method.startswith("get_"):
                calls.append((key, call))
            elif id(node) not in textures.passed and not (
                call is not None and call.method == "fence"
            ):
                others.add(key)
    arrays = textures.spread(addressed) - textures.spread(others)
    counts = {}
    for key, call in calls:
        if key not in arrays or not _is_array(textures.of[key]):
            continue
        if call.method == "get_array_size":
            counts[id(call)] = BinaryOpNode(call, "/", "6u")
        elif call.method in _TEXELS:
            face = _TEXELS[call.method] + 1
            if len(call.args) > face + 1:
                cube = BinaryOpNode(call.args[face + 1], "*", "6u")
                layer = BinaryOpNode(cube, "+", call.args[face])
                call.args[face : face + 2] = [layer]
    if counts:
        for function in textures.functions:
            _replace_calls(function.body, counts)
    for key in arrays:
        parameter = textures.of[key]
        parameter.vtype = _CUBE.sub(r"\g<1>2d_array", parameter.vtype)


def _is_array(parameter):
    return _CUBE.search(parameter.vtype).group(2) is not None


def _replace_calls(body, replaced):
    # The new nodes hold the old ones, so mark those as seen.
    _replace(body, replaced, {id(node) for node in replaced.values()})
