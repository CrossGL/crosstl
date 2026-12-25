"""Rectangle textures of desktop GLSL, as two-dimensional textures for the other targets.

A ``sampler2DRect`` (GLSL 4.60 section 8.9) names a texture of one mipmap level that is sampled with texel
coordinates: ``texture(r, vec2(0.5, 1.5))`` reads the first texel of the second row. Only desktop OpenGL binds such
textures. For the other targets :func:`lower_rectangle_textures` declares a two-dimensional texture, which the host
creates with one level and binds in its place:

- the coordinates and the gradients of a sampling call are divided by the texture's size, ``texture(t, p /
  vec2(textureSize(t, 0)))``. The last component of a projective coordinate, the divisor, stays;
- ``texelFetch`` and ``textureSize``, which take no level of a rectangle texture, take level 0;
- a ``image2DRect`` becomes an ``image2D``, whose operations are the same.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call, clone
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["lower_rectangle_textures"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "opengl", "glsl"})
_TYPES = {
    f"{prefix}{kind}2DRect{shadow}": f"{prefix}{kind}2D{shadow}"
    for prefix in ("", "i", "u")
    for kind, shadow in (("sampler", ""), ("sampler", "Shadow"), ("image", ""))
}
# The arguments of each function that are in texels: the coordinates, then the gradients.
_COORDINATES = {
    "texture": (1,),
    "textureOffset": (1,),
    "textureProj": (1,),
    "textureProjOffset": (1,),
    "textureGather": (1,),
    "textureGatherOffset": (1,),
    "textureGatherOffsets": (1,),
    "textureGatherCompare": (1,),
    "textureGatherCompareOffset": (1,),
    "textureCompare": (1,),
    "textureCompareOffset": (1,),
    "textureCompareProj": (1,),
    "textureCompareProjOffset": (1,),
    "textureGrad": (1, 2, 3),
    "textureGradOffset": (1, 2, 3),
    "textureProjGrad": (1, 2, 3),
    "textureProjGradOffset": (1, 2, 3),
    "textureCompareGrad": (1, 3, 4),
    "textureCompareGradOffset": (1, 3, 4),
}
# The functions that take a level of a two-dimensional texture, and its position among the arguments.
_LEVELS = {"textureSize": 1, "texelFetch": 2, "texelFetchOffset": 2}


def _rectangle(type_node):
    """The type node of the rectangle texture that ``type_node`` is, or is an array of."""
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return type_node if getattr(type_node, "name", None) in _TYPES else None


class _Calls(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        name = call_name(node)
        if name in self.scope.functions:
            return
        texture = node.arguments[0]
        if name not in _COORDINATES and name not in _LEVELS:
            return
        if _rectangle(self.scope.node_type(texture)) is None:
            return
        if name in _LEVELS:
            level = A.LiteralNode(0, A.PrimitiveType("int"))
            node.arguments.insert(_LEVELS[name], level)
            return
        for position in _COORDINATES[name]:
            if position < len(node.arguments):
                node.arguments[position] = self.normalized(
                    texture, node.arguments[position]
                )

    def normalized(self, texture, coordinate):
        level = A.LiteralNode(0, A.PrimitiveType("int"))
        size = call("vec2", [call("textureSize", [clone(texture), level])])
        operand = self.scope.infer(coordinate)
        lanes = getattr(operand, "lanes", 2)
        if lanes > 2:
            ones = [
                A.LiteralNode(1.0, A.PrimitiveType("float")) for _ in range(lanes - 2)
            ]
            size = call(f"vec{lanes}", [size, *ones])
        return A.BinaryOpNode(coordinate, "/", size)


def lower_rectangle_textures(program, target) -> None:
    """Declare the rectangle textures of ``program`` as two-dimensional ones, unless ``target`` has them."""
    if str(target or "").lower() in _KEEPING_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    declarations = list(getattr(program, "global_variables", None) or [])
    functions = list(program.functions or [])
    for stage in program_stages(program):
        declarations += getattr(stage, "local_variables", None) or []
        functions += getattr(stage, "local_functions", None) or []
        functions.append(getattr(stage, "entry_point", None))
    for function in functions:
        declarations += getattr(function, "parameters", None) or []
    found = [_rectangle(parameter_type(declaration)) for declaration in declarations]
    found = {id(node): node for node in found if node is not None}
    if not found:
        return
    _Calls(program).run_program()
    for node in found.values():
        node.name = _TYPES[node.name]
