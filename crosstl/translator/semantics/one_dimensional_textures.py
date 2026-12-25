"""One-dimensional textures and images of GLSL ES and WebGL output, as two-dimensional ones of height one.

GLSL ES has no one-dimensional sampler or image types (ESSL 3.20 section 4.1.7), and OpenGL ES no such textures. The
host binds a 2D texture of height one, or an array of them, which holds the same texels and mipmap levels. SPIRV-Cross
ports the types the same way. :func:`widen_one_dimensional_textures` rewrites the program in place:

* ``sampler1D``, ``texture1DArray``, ``image1D`` and their variants become ``sampler2D``, ``texture2DArray`` and
  ``image2D``;
* a sampling coordinate gets the second component 0.5, the centre of the only row, so that filtering stays within it
  and a border is never blended in: ``texture(t, u)`` becomes ``texture(t, vec2(u, 0.5))``. A gradient and an offset
  get the second component zero;
* a texel coordinate gets the row zero: ``imageLoad(i, x)`` becomes ``imageLoad(i, ivec2(x, 0))``;
* a size loses its height: ``textureSize(t, 0)`` becomes ``textureSize(t, 0).x``, and ``.xz`` for an array.

A coordinate that also carries a layer, a divisor or a comparison reference is evaluated once and swizzled. With an
anisotropic sampler, a 2D texture may select a sharper level than a 1D one, which has no anisotropy.

WGSL has ``texture_1d`` and ``texture_storage_1d`` but no arrays of layers and no depth textures of one dimension, and
WebGPU makes none. :func:`widen_one_dimensional_arrays` widens those for it and leaves the others.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..codegen.image_access_contracts import TEXTURE_IMPLICIT_SAMPLER_INTRINSIC_NAMES
from ..refusals import OpenGLRefusal, WGSLRefusal
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type
from .texture_float_operands import coordinate_position, resource_type_name

__all__ = ["widen_one_dimensional_arrays", "widen_one_dimensional_textures"]

_TYPE = re.compile(
    r"(?:[iu]?(?:sampler|texture|image)|(?:RW)?Texture)1D(?P<array>Array)?(?P<shadow>Shadow)?"
)
_ARRAY_OR_DEPTH = re.compile(rf"(?=.*1D(?:Array|Shadow)){_TYPE.pattern}")
_SIZES = frozenset({"textureSize", "imageSize"})
# The components of a coordinate, for its operation, an array, a shadow texture and its lanes, followed by the
# factors that a projected coordinate is multiplied with. ``w`` or the last component is the appended 0.5.
_SWIZZLES = {
    (False, 2): "xzy",
    (False, 3): "xwz",
    (True, 3): "xwyz",
}


def _named_type(node):
    """The type node under arrays and references that has a name, or ``None``."""
    while node is not None and not isinstance(node, str):
        inner = getattr(node, "element_type", None) or getattr(
            node, "referenced_type", None
        )
        if inner is None:
            return node if isinstance(getattr(node, "name", None), str) else None
        node = inner
    return None


def _widened(name, types):
    return name.replace("1D", "2D") if types.fullmatch(name) else name


def _float(value):
    return A.LiteralNode(value, A.PrimitiveType("float"))


def _zero():
    return A.LiteralNode(0, A.PrimitiveType("int"))


class _Calls(ScopedWalker):
    """Rewrites the operands of the calls that read a one-dimensional resource, while its declared type is in scope."""

    def __init__(self, program, types):
        super().__init__(program)
        self.types = types
        self.sizes = {}

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        name, arguments = call_name(node), node.arguments
        if not name or name in self.scope.functions:
            return
        resource = self.types.fullmatch(str(self._resource_type(arguments[0])))
        if resource is None:
            return
        array, shadow = bool(resource["array"]), bool(resource["shadow"])
        if name in _SIZES:
            size = call(name, list(arguments))
            self.sizes[id(node)] = A.MemberAccessNode(size, "xz" if array else "x")
        elif name.startswith(("texelFetch", "image")) and len(arguments) > 1:
            arguments[1] = self._texel(arguments[1], array)
            if "Offset" in name:
                arguments[3] = call("ivec2", [arguments[3], _zero()])
        elif name in TEXTURE_IMPLICIT_SAMPLER_INTRINSIC_NAMES:
            self._sample(name, arguments, array, shadow)

    def _resource_type(self, resource):
        if isinstance(resource, A.FunctionCallNode):
            # ``sampler1D(t, s)`` combines a texture with a sampler.
            return call_name(resource)
        return resource_type_name(self.scope.node_type(resource))

    def _texel(self, coordinate, array):
        if not array:
            return call("ivec2", [coordinate, _zero()])
        return A.MemberAccessNode(call("ivec3", [coordinate, _zero()]), "xzy")

    def _sample(self, name, arguments, array, shadow):
        position = coordinate_position(self.scope, arguments)
        if position is None or position >= len(arguments):
            return
        arguments[position] = self._coordinate(
            arguments[position], array, shadow, "Proj" in name, "Compare" in name
        )
        position += 1 + ("Compare" in name)
        if "Grad" in name:
            for index in (position, position + 1):
                arguments[index] = call("vec2", [arguments[index], _float(0.0)])
            position += 2
        elif "Lod" in name and "Query" not in name:
            position += 1
        if "Offset" in name:
            arguments[position] = call("ivec2", [arguments[position], _zero()])

    def _coordinate(self, coordinate, array, shadow, projected, compares):
        value = self.scope.infer(coordinate)
        lanes = value.lanes if value is not None else 1 + array + projected
        if projected:
            if lanes == 4 and shadow and not compares:
                swizzle, factors = "xwzw", [1.0, 0.5, 1.0, 1.0]
            else:
                swizzle, factors = (
                    "xww" if lanes == 4 else "xyy",
                    [1.0, 0.5, 1.0],
                )
            return A.BinaryOpNode(
                A.MemberAccessNode(coordinate, swizzle),
                "*",
                call(f"vec{len(factors)}", [_float(factor) for factor in factors]),
            )
        swizzle = _SWIZZLES.get((array and lanes == 3, lanes))
        centred = call(f"vec{lanes + 1}", [coordinate, _float(0.5)])
        return centred if swizzle is None else A.MemberAccessNode(centred, swizzle)


def _signatures(program):
    """The parameter types of each function by its name."""
    signatures = {}
    for function in iter_functions(program):
        parameters = getattr(function, "parameters", None) or []
        types = tuple(str(parameter_type(parameter)) for parameter in parameters)
        signatures.setdefault(function.name, set()).add(types)
    return signatures


def _finish(node, sizes, types):
    """Replace the size queries under ``node`` and widen the types it names."""
    for field in ("var_type", "param_type", "vtype", "const_type"):
        declared = getattr(node, field, None)
        if isinstance(declared, str):
            setattr(node, field, _widened(declared, types))
        elif (named := _named_type(declared)) is not None:
            named.name = _widened(named.name, types)
    if isinstance(node, A.FunctionCallNode):
        callee = node.function
        if isinstance(callee, A.IdentifierNode):
            callee.name = _widened(callee.name, types)
        elif isinstance(callee, str):
            node.function = _widened(callee, types)
    for field, key in list(child_slot_list(node)):
        child = get_child(node, field, key)
        _finish(child, sizes, types)
        size = sizes.get(id(child))
        if size is not None:
            if isinstance(node, A.MemberAccessNode) and size.member == "x":
                # CrossGL reads the only component of a scalar size as ``textureSize(t, 0).x``.
                size = size.object
            set_child(node, field, key, size)
            _finish(size, sizes, types)


def widen_one_dimensional_textures(program) -> None:
    """Make the one-dimensional textures and images of ``program`` two-dimensional, in place."""
    _widen(program, _TYPE, "GLSL ES has no one-dimensional textures", OpenGLRefusal)


def widen_one_dimensional_arrays(program, target) -> None:
    """Make the arrays and the depth textures of one dimension two-dimensional for WGSL, in place."""
    if target == "wgsl":
        missing = "WGSL has no one-dimensional texture arrays or depth textures"
        _widen(program, _ARRAY_OR_DEPTH, missing, WGSLRefusal)


def _widen(program, types, missing, refusal):
    if not isinstance(program, A.ShaderNode):
        return
    before = _signatures(program)
    calls = _Calls(program, types)
    calls.run_program()
    _finish(program, calls.sizes, types)
    for function in iter_functions(program):
        for parameter in getattr(function, "parameters", None) or []:
            _finish(parameter, calls.sizes, types)
    for name, found in _signatures(program).items():
        if len(found) < len(before.get(name, ())):
            raise refusal(
                f"{missing}, and the two-dimensional ones that replace them give two overloads of '{name}' the same "
                "parameters"
            )
