"""Gathers with four offsets as one gather per offset, for targets that have no such operation.

``textureGatherOffsets(s, P, offsets[, comp])`` reads one texel per offset: component ``i`` is texel ``T_i0_j0`` of the
footprint at ``offsets[i]`` (GLSL 4.60 section 8.9.4), which a plain gather returns last. So it is

``vec4(textureGatherOffset(s, P, offsets[0]).w, ..., textureGatherOffset(s, P, offsets[3]).w)``

and ``textureGatherCompareOffsets``, the same gather on a shadow sampler, is written with
``textureGatherCompareOffset``. Only SPIR-V has the operation itself (``ConstOffsets``, constant offsets of a gather
without a comparison in CrossTL's output); the GLSL generators write both forms out themselves, because the offsets of
an old version need their own spelling, except for WebGL (:mod:`.webgl_gathers`), and the Metal, HLSL and Slang generators the one without a comparison.
:func:`legalize_offset_gathers` writes out the rest. It repeats the texture, the coordinate, the reference and the
component, so an operand that may have a side effect is refused.

An array written in the call, ``ivec2[4](a, b, c, d)``, has no declared type for a generator to read, so its four
offsets become operands of their own for every target.

The HLSL methods with four offsets are another operation, which their importers write out: component ``i`` of
``Gather(s, P, o0, o1, o2, o3)`` is component ``i`` of the gather at offset ``i``.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, SourceSpan, TranslationDiagnostic
from .array_values import array_constructor_shape
from .hub_types import call_name, element_type_node, iter_functions
from .rewrite import clone, is_pure, pure_user_function_names
from .scoped_walk import ScopedWalker

__all__ = ["OffsetGatherUnsupportedError", "legalize_offset_gathers"]

_GLSL_TARGETS = frozenset({"opengl", "glsl", "gles", "essl"})
_UNCHANGED_TARGETS = frozenset({"", "cgl", "crossgl"})
# Targets whose generators have no gather with four offsets, with or without a comparison.
_WITHOUT_OFFSET_ARRAYS = frozenset({"wgsl", "webgl"})
# CrossGL operation -> the operation at one offset, and the operands between the coordinate and the offsets.
_COMPARED = {"textureGatherCompareOffsets": ("textureGatherCompareOffset", 1)}
_PLAIN = {"textureGatherOffsets": ("textureGatherOffset", 0)}
_SAMPLERS = frozenset(
    {
        "sampler",
        "samplerShadow",
        "comparison_sampler",
        "SamplerState",
        "SamplerComparisonState",
    }
)


class OffsetGatherUnsupportedError(TranslationDiagnostic):
    """A gather with four offsets whose operands cannot be repeated in one gather per offset."""

    def __init__(self, target, operation, operand, *, source_location=None):
        self.operation = operation
        self.reason_code = "offset-gather-unsupported"
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.{operation}",)
        line = getattr(source_location, "line", None)
        super().__init__(
            f"operation '{operation}' is written as one gather per offset, which would evaluate its {operand} four "
            "times, and that is not known to be free of side effects; assign it to a local variable first",
            span=SourceSpan(None, line, 1) if isinstance(line, int) else None,
            target=target,
            code=f"{CODE_PREFIX}{target}-offset-gather-unsupported",
        )


def legalize_offset_gathers(program, target) -> int:
    """Write out the gathers with four offsets ``target`` does not have; returns how many."""
    target = str(target or "").lower()
    if target in _UNCHANGED_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    forms = {} if target in _GLSL_TARGETS else dict(_COMPARED)
    if target in _WITHOUT_OFFSET_ARRAYS:
        forms.update(_PLAIN)
    walker = _OffsetGathers(program, target, forms)
    walker.run_program()
    return walker.rewritten


def _spread_offsets(node):
    """``textureGatherOffsets(s, P, {a, b, c, d})`` as ``textureGatherOffsets(s, P, a, b, c, d)``."""
    arguments = node.arguments
    for index, argument in enumerate(arguments):
        elements = None
        if isinstance(argument, A.ArrayLiteralNode):
            elements = argument.elements
        elif (array_constructor_shape(argument) or ("", 0))[1] == 4:
            elements = argument.arguments
        if elements is not None and len(elements) == 4:
            arguments[index : index + 1] = elements
            return


class _OffsetGathers(ScopedWalker):
    def __init__(self, program, target, forms):
        super().__init__(program)
        self.target = target
        self.forms = forms
        self.pure_functions = pure_user_function_names(iter_functions(program))
        self.rewritten = 0

    def _type_name(self, expression):
        declared = self.scope.node_type(expression)
        while (element := element_type_node(declared)) is not None:
            declared = element
        return str(getattr(declared, "name", None) or declared or "")

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        operation = call_name(node)
        if operation in _COMPARED or operation in _PLAIN:
            _spread_offsets(node)
        form = self.forms.get(operation)
        arguments = list(node.arguments or [])
        if form is None or len(arguments) < 3:
            return
        name, compared = form
        head = 2 + compared + (self._type_name(arguments[1]) in _SAMPLERS)
        offsets, component = self._offsets(arguments[head:])
        if offsets is None:
            return
        for operand in arguments[:head] + component:
            if not is_pure(operand, self.pure_functions):
                raise OffsetGatherUnsupportedError(
                    self.target,
                    operation,
                    "operands",
                    source_location=getattr(node, "source_location", None),
                )
        texels = [
            A.MemberAccessNode(
                A.FunctionCallNode(
                    A.IdentifierNode(name),
                    [
                        *(clone(operand) for operand in arguments[:head]),
                        offset,
                        *(clone(operand) for operand in component),
                    ],
                ),
                "w",
            )
            for offset in offsets
        ]
        prefix = self._type_name(arguments[0])[:1]
        vector = f"{prefix}vec4" if prefix in ("i", "u") else "vec4"
        node.function = A.IdentifierNode(vector)
        node.name = node.function
        node.arguments = node.args = texels
        self.rewritten += 1

    def _offsets(self, operands):
        """The four offsets among ``operands`` and the component after them, or ``(None, [])`` for another count."""
        if len(operands) in (4, 5):
            return operands[:4], operands[4:]
        if len(operands) not in (1, 2):
            return None, []
        array = operands[0]
        if not isinstance(self.scope.node_type(array), A.ArrayType):
            return None, []
        if isinstance(array, A.ArrayLiteralNode):
            return (
                (list(array.elements), operands[1:])
                if len(array.elements) == 4
                else (None, [])
            )
        integer = A.PrimitiveType("int")
        return [
            A.ArrayAccessNode(clone(array), A.LiteralNode(index, integer))
            for index in range(4)
        ], operands[1:]
