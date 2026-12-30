"""The ``float`` that CrossGL's ``sign`` of a floating-point number returns, for HLSL and Slang.

``sign`` of HLSL and Slang returns an ``int`` for every operand (HLSL intrinsic reference; Slang's core module), and
CrossGL's, like those of GLSL, Metal and WGSL, the type of the operand. ``sign(x) / 2`` would divide integers, and a raw
buffer would store the bits of the integer. :func:`write_sign_results` converts the result, ``float(sign(x)) / 2``.

A result that is converted anyway keeps its short form: the value of a variable, a returned value, the argument of a
constructor and an operand beside another ``float``. A function ``sign`` that the program declares keeps its calls.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, type_from_name
from .lane_reads import type_spelling
from .rewrite import call, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["write_sign_results"]

_TARGETS = frozenset({"directx", "hlsl", "slang"})


class _Signs(ScopedWalker):
    infers_locals = True

    def visit_slots(self, node, slots):
        for field, key in slots:
            child = get_child(node, field, key)
            if not self._is_sign(child) or self._converts(node, field, child):
                continue
            value = self.scope.infer(child)
            if value is not None and value.kind == "f":
                set_child(node, field, key, call(type_spelling(value), [child]))

    def _is_sign(self, node):
        return (
            isinstance(node, A.FunctionCallNode)
            and call_name(node) == "sign"
            and "sign" not in self.scope.functions
        )

    def _converts(self, node, field, child):
        """Whether ``node`` converts the ``child`` it has in ``field`` to a floating-point number."""
        if isinstance(node, (A.VariableNode, A.ReturnNode)):
            return True
        if isinstance(node, A.AssignmentNode):
            return isinstance(node.target, A.IdentifierNode) and node.operator == "="
        if isinstance(node, A.FunctionCallNode):
            return type_from_name(call_name(node)) is not None
        if isinstance(node, A.BinaryOpNode) and field in ("left", "right"):
            other = node.right if child is node.left else node.left
            value = self.scope.infer(other)
            return value is not None and value.kind == "f" and not self._is_sign(other)
        return False


def write_sign_results(program, target) -> None:
    """Convert the ``int`` that ``sign`` of a floating-point number returns in HLSL and Slang."""
    if str(target or "").lower() in _TARGETS and isinstance(program, A.ShaderNode):
        _Signs(program).run_program()
