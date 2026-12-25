"""Texture gathers for WebGL 2, whose GLSL ES 3.00 has none (``textureGather`` came with GLSL ES 3.10).

A gather returns one component of the four texels that a linear filter would weight at the base level, in the order
``i0_j1``, ``i1_j1``, ``i1_j0``, ``i0_j0`` (GLSL 4.60 section 8.9.4). :func:`lower_webgl_gathers` moves each gather into
a function that samples the same texels one at a time:

.. code-block:: glsl

    vec4 cgl_gather_s(sampler2D image, vec2 place) {
        vec2 size = vec2(textureSize(image, 0));
        vec2 texel = floor(place * size - 0.5) + 0.5;
        return vec4(textureLod(image, (texel + vec2(0.0, 1.0)) / size, 0.0).x, ...);
    }

At the centre of a texel a linear filter gives that texel all of the weight, and sampling, unlike ``texelFetch``,
applies the wrap mode of the texture. A gather with a reference compares each texel, through ``textureLod``, or
through ``textureGrad`` with zero gradients for an array, which has no ``textureLod`` in GLSL ES 3.00.

Gathers of cube maps, whose four texels can lie on several faces, and with a component that is not a constant stay as
they are, and the generator refuses them.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .declared_types import _nodes
from .helpers import HELPER_MARK
from .hub_types import call_name
from .rewrite import clone
from .scoped_walk import ScopedWalker

__all__ = ["lower_webgl_gathers"]

_MARK = "webgl_gathers"
_PREFIX = "cgl_gather_"
# CrossGL operation -> whether it compares, and whether it has an offset.
_FORMS = {
    "textureGather": (False, False),
    "textureGatherOffset": (False, True),
    "textureGatherCompare": (True, False),
    "textureGatherCompareOffset": (True, True),
}
# Texture type -> the number of its coordinates.
_TEXTURES = {"sampler2D": 2, "sampler2DArray": 3, "texture2D": 2, "texture2DArray": 3}
_SHADOWS = {"sampler2DShadow": 2, "sampler2DArrayShadow": 3}
_SAMPLERS = frozenset(
    {
        "sampler",
        "samplerShadow",
        "comparison_sampler",
        "SamplerState",
        "SamplerComparisonState",
    }
)
_CORNERS = ("vec2(0.0, 1.0)", "vec2(1.0, 1.0)", "vec2(1.0, 0.0)", "vec2(0.0, 0.0)")


@functools.lru_cache(maxsize=None)
def _parsed(source):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    text = "shader __cgl_webgl_gathers {\n" + source + "\n}\n"
    (function,) = SOURCE_REGISTRY.get("cgl").parse(text).functions
    return function


def _source(name, texture, sampler, lanes, compared, offset, component):
    """The function that gathers from a ``texture``, used with a separate ``sampler`` unless it is ``None``."""
    parameters = [f"{texture} image"]
    operands = "image"
    if sampler is not None:
        parameters.append(f"{sampler} state")
        operands += ", state"
    parameters.append(f"vec{lanes} place")
    if compared:
        parameters.append("float reference")
    if offset:
        parameters.append("ivec2 offset")
    prefix = texture[0] if texture[0] in "iu" else ""
    texels = []
    for corner in _CORNERS:
        place = f"(texel + {corner}) / size"
        if lanes == 3:
            place = f"vec3({place}, place.z)"
        if not compared:
            texels.append(f"textureLod({operands}, {place}, 0.0).{component}")
        elif lanes == 2:
            texels.append(f"textureCompareLod({operands}, {place}, reference, 0.0)")
        else:
            texels.append(
                f"textureCompareGrad({operands}, {place}, reference, vec2(0.0), vec2(0.0))"
            )
    moved = " + vec2(offset)" if offset else ""
    size = "textureSize(image, 0)" + (".xy" if lanes == 3 else "")
    return (
        f"{prefix}vec4 {name}({', '.join(parameters)}) {{\n"
        f"vec2 size = vec2({size});\n"
        f"vec2 texel = floor(place.xy * size - 0.5) + 0.5{moved};\n"
        f"return {prefix}vec4({', '.join(texels)});\n}}"
    )


class _Gathers(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.taken = {str(getattr(node, "name", None)) for node in _nodes(program)}
        self.names = {}
        self.sources = []

    def _type_name(self, expr):
        return str(getattr(self.scope.node_type(expr), "name", None) or "")

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        form = _FORMS.get(name)
        arguments = list(node.arguments or [])
        if form is None or name in self.scope.functions or len(arguments) < 2:
            return
        compared, offset = form
        texture = self._type_name(arguments[0])
        sampler = self._type_name(arguments[1])
        sampler = sampler if sampler in _SAMPLERS else None
        shapes = _SHADOWS if compared and sampler is None else _TEXTURES
        plain = texture[1:] if texture[:1] in ("i", "u") else texture
        if sampler is not None:
            # A separate depth texture is named by what it holds; its sampler says whether it compares.
            plain = plain.removesuffix("Shadow")
        lanes = shapes.get(plain)
        if lanes is None:
            return
        count = 2 + (sampler is not None) + compared + offset
        component = "x"
        if not compared and len(arguments) == count + 1:
            selected = arguments.pop()
            value = getattr(selected, "value", None)
            if not isinstance(selected, A.LiteralNode) or value not in (0, 1, 2, 3):
                return
            component = "xyzw"[value]
        if len(arguments) != count:
            return
        key = (texture, sampler, lanes, compared, offset, component)
        if key not in self.names:
            self.names[key] = helper = self._helper_name(component, compared)
            self.sources.append(_source(helper, *key))
        node.function = node.name = A.IdentifierNode(self.names[key])
        node.arguments = node.args = arguments

    def _helper_name(self, component, compared):
        base = name = _PREFIX + ("compare" if compared else component)
        count = 1
        while name in self.taken:
            count += 1
            name = f"{base}_{count}"
        self.taken.add(name)
        return name


def lower_webgl_gathers(program, target) -> None:
    """Write the texture gathers of ``program`` as single samples, for WebGL."""
    if str(target or "").lower() != "webgl" or not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    gathers = _Gathers(program)
    gathers.run_program()
    helpers = []
    for source in gathers.sources:
        function = clone(_parsed(source))
        function.annotations[HELPER_MARK] = _MARK
        helpers.append(function)
    program.functions[0:0] = helpers
