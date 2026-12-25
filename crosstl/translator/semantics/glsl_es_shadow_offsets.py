"""Comparisons with a texel offset in a shadow texture array, for GLSL ES and WebGL 2.

``textureOffset`` takes a ``sampler2DArrayShadow`` from GLSL 4.30 (GLSL 4.60 section 8.9.2), and in no version of GLSL
ES (ESSL 3.20 section 8.9.2), which has ``textureGradOffset`` for it. :func:`lower_es_shadow_offsets` writes the
gradients that the plain call takes itself:

.. code-block:: glsl

    textureGradOffset(shadows, vec4(place, reference), dFdx(place.xy), dFdy(place.xy), ivec2(1, 0))

A stage without derivatives samples the base level, which gradients of zero choose. A call that both kinds of stage
reach, or whose place has side effects, is left for the generator, which refuses it. So is a call with a bias, for
which GL_EXT_texture_shadow_lod has ``textureOffset``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .opengl_nonuniform_elements import implicit_gradients
from .rewrite import call, clone, is_pure
from .scoped_walk import ScopedWalker

__all__ = ["lower_es_shadow_offsets"]

_CALL = "textureCompareOffset"
_ARRAYS = frozenset({"sampler2DArrayShadow", "texture2DArrayShadow"})


class _Offsets(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.calls = []
        self.function = None

    def run(self, function, stage):
        self.function = function
        super().run(function, stage)

    def visit(self, node):
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) != _CALL
            or _CALL in self.scope.functions
        ):
            return
        arguments = list(node.arguments or [])
        if not arguments:
            return
        texture = self.scope.node_type(arguments[0])
        if getattr(texture, "name", None) not in _ARRAYS:
            return
        sampler = (
            len(arguments) > 1
            and "sampler" in str(
                getattr(self.scope.node_type(arguments[1]), "name", "")
            ).lower()
        )
        first = 2 if sampler else 1
        if len(arguments) == first + 3 and is_pure(arguments[first]):
            self.calls.append((self.function, node, first))


def _gradient(place, function):
    if function is None:
        return call("vec2", [A.LiteralNode(0.0, A.PrimitiveType("float"))])
    return call(function, [A.MemberAccessNode(clone(place), "xy")])


def lower_es_shadow_offsets(program) -> None:
    """Give the comparisons of ``program`` with an offset in a texture array their gradients."""
    if not isinstance(program, A.ShaderNode):
        return
    walker = _Offsets(program)
    walker.run_program()
    if not walker.calls:
        return
    gradients = implicit_gradients(program)
    for function, node, first in walker.calls:
        reach = gradients.get(id(function), "all")
        if reach == "some":
            continue
        place = node.arguments[first]
        names = ("dFdx", "dFdy") if reach == "all" else (None, None)
        given = list(node.arguments)
        given[first + 2 : first + 2] = [_gradient(place, name) for name in names]
        node.function = node.name = A.IdentifierNode("textureCompareGradOffset")
        node.arguments = node.args = given
