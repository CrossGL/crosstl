"""Samples with a lowest level of detail, for GLSL ES and WebGL 2, which have no clamped sampling functions.

CrossGL's ``textureClamp`` family is HLSL's ``Sample`` with a clamp and MSL's ``min_lod_clamp``. Desktop OpenGL has
GL_ARB_sparse_texture_clamp for it. :func:`lower_es_level_clamps` moves each such sample into a function that works out
the level and limits it:

.. code-block:: glsl

    vec4 cgl_clamp_level(sampler2D image, vec2 place, float least) {
        vec2 right = dFdx(place);
        vec2 below = dFdy(place);
        float level = textureQueryLod(image, place).y;
        if (least <= 0.0 || level - 4.0 >= least) {
            return textureGrad(image, place, right, below);
        }
        return textureLod(image, place, max(level, least));
    }

An anisotropic filter reads up to four levels below the one of the longer derivative, 16 samples being the most that
implementations offer, and only the first branch leaves it that freedom. An isotropic filter gives the same value in
both. A bias is part of the level before the limit (OpenGL ES 3.2 section 8.14.1), and an OpenGL ES sampler has none
of its own. The query is computed by :mod:`.glsl_es_level_queries`.

A sample without such a form is refused: an offset that is not a constant, and a comparison other than with a 2D
texture, which GLSL ES 3.00 cannot make at a given level.
"""

from __future__ import annotations

import functools

from .. import ast as A
from ..codegen.texture_lod_clamp import (
    TEXTURE_LOD_CLAMP_FORMS,
    TextureLodClampUnsupportedError,
    split_texture_lod_clamp_call,
)
from .declared_types import _nodes
from .glsl_es_level_queries import cube_texel_derivatives
from .helpers import HELPER_MARK
from .hub_types import call_name
from .rewrite import clone
from .scoped_walk import ScopedWalker

__all__ = ["level_statements", "lower_es_level_clamps"]

_MARK = "glsl_es_level_clamps"
_NAME = "cgl_clamp_level"
_RESIDENCY = "textureResidency"
# Shape of a texture -> the coordinates of a place in it, and those of them that have derivatives.
_LANES = {"2D": (2, 2), "2DArray": (3, 2), "3D": (3, 3), "Cube": (3, 3)}
_ES_LANES = {**_LANES, "CubeArray": (4, 3)}
_SAMPLERS = frozenset(
    {
        "sampler",
        "samplerShadow",
        "comparison_sampler",
        "SamplerState",
        "SamplerComparisonState",
    }
)


@functools.lru_cache(maxsize=None)
def _parsed(source):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    text = "shader __cgl_level_clamps {\n" + source + "\n}\n"
    (function,) = SOURCE_REGISTRY.get("cgl").parse(text).functions
    return function


def _shape(type_name):
    """The sampled type's prefix and shape, such as ``("i", "2DArray")`` for ``isampler2DArray``."""
    prefix = type_name[0] if type_name[:1] in ("i", "u") else ""
    plain = type_name[len(prefix) :]
    for head in ("sampler", "texture"):
        if plain.startswith(head):
            return prefix, plain[len(head) :].removesuffix("Shadow")
    return prefix, None


def _whole_number(node):
    """The value of an integer constant, or ``None``."""
    if isinstance(node, A.UnaryOpNode) and node.operator in ("-", "+"):
        value = _whole_number(node.operand)
        return -value if value is not None and node.operator == "-" else value
    value = getattr(node, "value", None)
    if isinstance(node, A.LiteralNode) and type(value) is int:
        return value
    return None


def _offset_text(node, lanes):
    """A constant offset as text: GLSL ES takes no other, so it cannot be a parameter of the function."""
    if isinstance(node, A.ConstructorNode):
        values = node.arguments
    elif isinstance(node, A.FunctionCallNode) and call_name(node) == f"ivec{lanes}":
        values = node.arguments
    else:
        values = [node]
    numbers = [_whole_number(value) for value in values or []]
    if None in numbers or len(numbers) not in (1, lanes):
        return None
    numbers = numbers * lanes if len(numbers) == 1 else numbers
    return f"ivec{lanes}({', '.join(map(str, numbers))})"


def level_statements(shape, lanes, varying, query, gradient, bias) -> str:
    """The statements that compute the ``level`` of ``place``, and its derivatives ``right`` and ``below``.

    With ``gradient`` the derivatives are parameters. ``query`` holds the texture operands of a level query, and
    ``bias`` tells whether there is one to add.
    """
    vector = f"vec{varying}" if varying > 1 else "float"
    moving = "place" if lanes == varying else f"place.{'xyz'[:varying]}"
    if gradient:
        size = "textureSize(image, 0)"
        if shape == "Cube":
            lines = [
                f"float size = float({size}.x);",
                cube_texel_derivatives("right", "below").rstrip("\n"),
            ]
        else:
            size += ".xy" if shape == "2DArray" else ""
            lines = [
                f"{vector} size = {vector}({size});",
                f"{vector} across = right * size;",
                f"{vector} down = below * size;",
            ]
        lines.append(
            "float level = 0.5 * log2(max(max(dot(across, across), dot(down, down)), 1e-36));"
        )
    else:
        lines = [
            f"{vector} right = dFdx({moving});",
            f"{vector} below = dFdy({moving});",
            f"float level = textureQueryLod({query}, {moving}).y;",
        ]
    if bias:
        lines += [
            "level += bias;",
            "right *= exp2(bias);",
            "below *= exp2(bias);",
        ]
    return "\n".join(lines) + "\n"


def _source(name, texture, sampler, lanes, varying, form, bias, offset):
    """The function that samples ``texture``, with a separate ``sampler`` unless it is ``None``."""
    prefix, shape = _shape(texture)
    vector = f"vec{varying}"
    parameters = [f"{texture} image"]
    operands = "image"
    if sampler is not None:
        parameters.append(f"{sampler} state")
        operands += ", state"
    parameters.append(f"vec{lanes} place")
    operands += ", place"
    if form.compare:
        parameters.append("float reference")
        operands += ", reference"
    if form.gradient:
        parameters += [f"{vector} right", f"{vector} below"]
    parameters.append("float least")
    if bias:
        parameters.append("float bias")
    query = "image, state" if sampler is not None else "image"
    lines = level_statements(shape, lanes, varying, query, form.gradient, bias)
    operation = "textureCompare" if form.compare else "texture"
    tail = "Offset" if form.offset else ""
    last = f", {offset}" if form.offset else ""
    result = "float" if form.compare else f"{prefix}vec4"
    return (
        f"{result} {name}({', '.join(parameters)}) {{\n"
        + lines
        + "if (least <= 0.0 || level - 4.0 >= least) {\n"
        f"return {operation}Grad{tail}({operands}, right, below{last});\n}}\n"
        f"return {operation}Lod{tail}({operands}, max(level, least){last});\n}}"
    )


class _LevelClamps(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.shapes = _LANES if target == "webgl" else _ES_LANES
        nodes = list(_nodes(program))
        self.taken = {str(getattr(node, "name", None)) for node in nodes}
        self.names = {}
        # Samples whose residency is asked for, which the generator refuses together with the question.
        self.kept = {
            id(node.arguments[0])
            for node in nodes
            if isinstance(node, A.FunctionCallNode)
            and node.arguments
            and call_name(node) == _RESIDENCY
        }
        self.sources = []

    def _type_name(self, expr):
        return str(getattr(self.scope.node_type(expr), "name", None) or "")

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        form = TEXTURE_LOD_CLAMP_FORMS.get(name)
        if form is None or name in self.scope.functions or id(node) in self.kept:
            return
        arguments = list(node.arguments or [])
        sampler = self._type_name(arguments[1]) if len(arguments) > 1 else None
        sampler = sampler if sampler in _SAMPLERS else None
        call = split_texture_lod_clamp_call(
            "GLSL ES", name, arguments, sampler is not None
        )
        key, given = self._function(call, arguments, sampler)
        if key is None:
            raise TextureLodClampUnsupportedError(
                self.target,
                name,
                f"GLSL ES has no clamped sampling functions, and {given}",
                source_location=getattr(node, "source_location", None),
            )
        if key not in self.names:
            self.names[key] = helper = self._helper_name()
            self.sources.append(_source(helper, *key))
        node.function = node.name = A.IdentifierNode(self.names[key])
        node.arguments = node.args = given

    def _function(self, call, arguments, sampler):
        """The key of the function that replaces ``call`` with its arguments, or ``None`` and the reason."""
        form = call.form
        texture = self._type_name(arguments[0])
        shape = _shape(texture)[1]
        lanes, varying = self.shapes.get(shape, (None, None))
        if lanes is None:
            return None, "the level of this texture cannot be computed"
        if form.gradient and shape == "CubeArray":
            return None, "the level of this texture is not computed from gradients"
        if form.compare and shape != "2D":
            return None, "only a 2D texture can be compared at a given level"
        given = list(call.base_arguments)
        bias = [given.pop()] if call.has_bias else []
        offset = None
        if form.offset:
            offset = _offset_text(given.pop(), varying)
            if offset is None:
                return None, "its offsets must be constants"
        key = (texture, sampler, lanes, varying, form, bool(bias), offset)
        return key, [*given, call.clamp, *bias]

    def _helper_name(self):
        name = _NAME
        count = 1
        while name in self.taken:
            count += 1
            name = f"{_NAME}_{count}"
        self.taken.add(name)
        return name


def lower_es_level_clamps(program, target) -> None:
    """Write the samples of ``program`` that have a lowest level of detail for ``target``, ``gles`` or ``webgl``."""
    if not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    clamps = _LevelClamps(program, target)
    clamps.run_program()
    helpers = []
    for source in clamps.sources:
        function = clone(_parsed(source))
        function.annotations[HELPER_MARK] = _MARK
        helpers.append(function)
    program.functions[0:0] = helpers
