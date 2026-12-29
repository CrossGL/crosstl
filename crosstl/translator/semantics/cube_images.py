"""Storage images of cubes, as two-dimensional array images for the targets that only sample cubes.

``imageLoad`` and ``imageStore`` take the texel, and the face as the third component of the coordinate, of an
``imageCube``; the faces of a ``imageCubeArray`` are numbered on, six for each cube (GLSL 4.60 section 8.12). Those
are the coordinates of an ``image2DArray``, which HLSL and Metal bind to a cube texture as well. ``imageSize`` differs:
it has no third component for a cube, and counts the cubes of an array, not their faces.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call, clone
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["lower_cube_images"]

# Metal and HLSL output declare the array of an ``imageCube`` themselves.
_CUBES = frozenset({"imageCube", "iimageCube", "uimageCube"})
_ARRAYS = frozenset({"imageCubeArray", "iimageCubeArray", "uimageCubeArray"})
_LOWERED = {
    "directx": (_CUBES | _ARRAYS) - {"imageCube"},
    "metal": (_CUBES | _ARRAYS) - {"imageCube"},
    "hip": _ARRAYS,
    "mojo": _CUBES | _ARRAYS,
    "opencl": _CUBES | _ARRAYS,
}
_LOWERED["hlsl"] = _LOWERED["directx"]


def _image(type_node, names):
    """The type node of the cube image that ``type_node`` is, or is an array of."""
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return type_node if getattr(type_node, "name", None) in names else None


def _images(declarations, names):
    found = [_image(parameter_type(item), names) for item in declarations]
    return {id(node): node for node in found if node is not None}


class _Sizes(ScopedWalker):
    def __init__(self, program, names):
        super().__init__(program)
        self.names = names

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or call_name(node) != "imageSize":
            return
        if len(node.arguments or []) != 1 or "imageSize" in self.scope.functions:
            return
        image = _image(self.scope.node_type(node.arguments[0]), self.names)
        if image is None:
            return
        size = call("imageSize", list(node.arguments))
        parts = [A.MemberAccessNode(size, "xy")]
        node.function = A.IdentifierNode("ivec2")
        if image.name in _ARRAYS:
            faces = A.MemberAccessNode(clone(size), "z")
            parts.append(
                A.BinaryOpNode(faces, "/", A.LiteralNode(6, A.PrimitiveType("int")))
            )
            node.function = A.IdentifierNode("ivec3")
        node.arguments[:] = parts


def lower_cube_images(program, target) -> None:
    """Declare the cube images of ``program`` as array images where ``target`` cannot store to a cube."""
    names = _LOWERED.get(str(target or "").lower())
    if names is None or not isinstance(program, A.ShaderNode):
        return
    declarations = list(getattr(program, "global_variables", None) or [])
    functions = list(program.functions or [])
    for stage in program_stages(program):
        declarations += getattr(stage, "local_variables", None) or []
        functions += getattr(stage, "local_functions", None) or []
        functions.append(getattr(stage, "entry_point", None))
    for function in functions:
        declarations += getattr(function, "parameters", None) or []
    found = _images(declarations, names)
    if not found:
        return
    if "imageCube" not in names and "iimageCube" in names:
        # The generator's own form of a plain cube image would share its overloads with the arrays written here.
        names = names | {"imageCube"}
        found = _images(declarations, names)
    _Sizes(program, names).run_program()
    for node in found.values():
        node.name = f"{node.name.split('image')[0]}image2DArray"
