"""Writes through a pointer that the same statement steps: ``*p++ = value;``.

A pointer into a buffer is the buffer and an index in HLSL, GLSL and SPIR-V output. HLSL output steps the index in a
helper function that returns the element, which nothing can be assigned to, and GLSL and SPIR-V output refused
``*p++ += value`` since the compound assignment names its target twice.

:func:`split_stepped_writes` writes the step as a statement of its own: ``*p = value; p += 1;``. The value is computed
before the step then, as C++17 has it ([expr.ass]/1). Where the value reads the pointer, older C++ leaves the order
open, and the statement stays as it is.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import _nodes
from .pointer_places import is_pointer_type
from .scoped_walk import ScopedWalker

__all__ = ["split_stepped_writes"]

_HLSL = frozenset({"directx", "hlsl"})
_COMPOUND_ONLY = frozenset(
    {"opengl", "glsl", "gles", "essl", "webgl", "vulkan", "spirv"}
)
_STEPS = {"++": "+=", "--": "-="}


def split_stepped_writes(program, target) -> None:
    """Move the step of a written pointer out of its statement, for the targets that cannot write both."""
    target = str(target or "").lower()
    if target not in _HLSL | _COMPOUND_ONLY or not isinstance(program, A.ShaderNode):
        return
    writes = [
        node
        for node in _nodes(program)
        if isinstance(node, A.AssignmentNode)
        and _step(node.target) is not None
        and (target in _HLSL or node.operator != "=")
    ]
    if not writes:
        return
    found = _SteppedPointers(program, writes)
    found.run_program()
    if not found.writes:
        return
    for node in _nodes(program):
        statements = getattr(node, "statements", None)
        if isinstance(statements, list):
            statements[:] = [
                part
                for statement in statements
                for part in _split(statement, found.writes)
            ]


def _step(target):
    """The ``p++`` or ``++p`` of ``*p++`` or ``*++p``, or ``None``."""
    if isinstance(target, A.UnaryOpNode) and target.operator == "*":
        step = target.operand
        if (
            isinstance(step, A.UnaryOpNode)
            and step.operator in _STEPS
            and isinstance(step.operand, A.IdentifierNode)
        ):
            return step
    return None


class _SteppedPointers(ScopedWalker):
    """The assignments among ``candidates`` whose target steps a pointer that the value does not read."""

    def __init__(self, program, candidates):
        super().__init__(program)
        self.candidates = {id(node) for node in candidates}
        self.writes = set()

    def visit(self, node):
        if id(node) not in self.candidates:
            return
        pointer = _step(node.target).operand
        reads = any(
            isinstance(part, A.IdentifierNode) and part.name == pointer.name
            for part in _nodes(node.value)
        )
        if not reads and is_pointer_type(self.scope.node_type(pointer)):
            self.writes.add(id(node))


def _split(statement, writes):
    """``statement`` as the statements that replace it."""
    write = statement
    if isinstance(statement, A.ExpressionStatementNode):
        write = statement.expression
    if id(write) not in writes:
        return [statement]
    step = _step(write.target)
    write.target.operand = step.operand
    one = A.LiteralNode(1, A.PrimitiveType("int"))
    moved = A.AssignmentNode(
        A.IdentifierNode(step.operand.name), one, _STEPS[step.operator]
    )
    moved = A.ExpressionStatementNode(moved)
    return [statement, moved] if step.is_postfix else [moved, statement]
