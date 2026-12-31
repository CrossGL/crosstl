"""Bitwise subgroup operations on ``bool`` operands in Slang output, whose operations take integers alone.

GLSL's ``subgroupAnd``, ``subgroupOr`` and ``subgroupXor`` take ``bool`` vectors (GL_KHR_shader_subgroup), as SPIR-V's
``OpGroupNonUniformLogical*``, OpenCL C's ``sub_group_non_uniform_reduce_logical_*`` and rust-gpu's
``subgroup_logical_*`` do. :func:`write_logical_wave_operations` gives Slang's ``WaveActiveBitAnd`` and its relatives
the integers 0 and 1, whose bitwise operations are the logical ones: ``WaveActiveBitXor(b)`` becomes
``(WaveActiveBitXor(uint(b)) != 0u)``. :mod:`.wave_operation_helpers` does this for CUDA and HIP.
"""

from __future__ import annotations

import re

from .. import ast as A
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["write_logical_wave_operations"]

_OPERATION = re.compile(r"Wave\w*Bit(?:And|Or|Xor)")


def write_logical_wave_operations(program, target) -> None:
    """Give the bitwise subgroup operations of ``program`` integers instead of ``bool`` values, for Slang."""
    if target == "slang" and isinstance(program, A.ShaderNode):
        _Operations(program).run_program()


class _Operations(ScopedWalker):
    infers_locals = True

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.WaveOpNode) and child.arguments:
                made = self.lowered(child.operation, child.arguments)
                if made is not None:
                    set_child(node, field, key, made)

    def visit_declaration(self, node):
        self.visit(node)

    def lowered(self, name, arguments):
        if not _OPERATION.fullmatch(str(name)):
            return None
        value = self.scope.infer(arguments[0])
        if value is None or value.kind != "b":
            return None
        operand, rest = arguments[0], arguments[1:]
        if value.lanes == 1:
            return _tested(name, operand, rest)
        vector = f"uvec{value.lanes}"
        words = A.WaveOpNode(name, [call(vector, [operand]), *rest])
        return call("notEqual", [words, call(vector, [_zero()])])


def _tested(name, operand, rest):
    words = A.WaveOpNode(name, [call("uint", [operand]), *rest])
    return A.BinaryOpNode(words, "!=", _zero())


def _zero():
    return A.LiteralNode(0, A.PrimitiveType("uint"))
