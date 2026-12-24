"""Built-ins of one source language that another function or a constant names in CrossGL.

CUDA's ``__dp4a`` is overloaded: with unsigned operands the bytes are unsigned too. It becomes HLSL's
``dot4add_u8packed`` or ``dot4add_i8packed``, which :mod:`.hlsl_intrinsic_helpers` defines where a target lacks them.
Slang's ``f32tof16_`` is the conversion to half, and Metal's ``infinity()`` the constant ``INFINITY``.

A call whose operand types are not known stays as it is, and so does a function the program defines itself.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import FLOAT32, INT32, UINT32, HubType, call_name
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_packed_functions"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
_BIT_PATTERN_TARGETS = frozenset({"cuda", "hip", "opencl", "mojo", "rust"})


class _PackedFunctions(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode):
                continue
            replacement = self._replacement(child)
            if replacement is not child:
                replacement.source_location = child.source_location
                set_child(node, field, key, replacement)

    def _replacement(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        if name in self.scope.functions:
            return node
        if name == "infinity" and not arguments:
            if self.target not in _BIT_PATTERN_TARGETS:
                return A.IdentifierNode("INFINITY")
            bits = A.LiteralNode(0x7F800000, A.PrimitiveType("uint"))
            return _typed(call("asfloat", [bits]), FLOAT32)
        if name == "f32tof16_" and len(arguments) == 1:
            value = self.scope.infer(arguments[0])
            if value is None:
                return node
            half = "float16_t" if value.lanes == 1 else f"f16vec{value.lanes}"
            return call(half, arguments)
        if name == "__dp4a" and len(arguments) == 3 and self.target != "cuda":
            return self._dot(node, arguments)
        return node

    def _dot(self, node, arguments):
        operands = [self.scope.infer(argument) for argument in arguments]
        if any(value is None for value in operands):
            return node
        unsigned = operands[0].kind == "u" and operands[1].kind == "u"
        result, word = (UINT32, "uint") if unsigned else (INT32, "int")
        wanted = ((UINT32, "uint"), (UINT32, "uint"), (result, word))
        arguments = [
            argument if value == expected else call(spelling, [argument])
            for argument, value, (expected, spelling) in zip(
                arguments, operands, wanted
            )
        ]
        name = "dot4add_u8packed" if unsigned else "dot4add_i8packed"
        return _typed(call(name, arguments), result)


def _typed(node, value: HubType):
    node.annotations["cgl_rule_type"] = value
    return node


def lower_packed_functions(program, target) -> None:
    """Rename or replace these calls of ``program`` in place for ``target``."""
    target = str(target or "").lower()
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _PackedFunctions(program, target).run_program()
