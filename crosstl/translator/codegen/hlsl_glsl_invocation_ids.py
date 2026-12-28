"""Locals of a tessellation control stage that hold ``gl_InvocationID``.

A control stage writes its own element of each per-vertex output, ``out_position[gl_InvocationID]`` (GLSL 4.60 section
4.3.6). The index is often a copy, as in ``uint id = uint(gl_InvocationID);``, and always in a Rust shader, whose
``invocation_id`` is a ``u32``. HLSL output has to know that such an element is the invocation's own.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.hub_types import call_name

__all__ = ["invocation_id_copies", "is_invocation_id"]

_NAME = "gl_InvocationID"
_INTEGERS = frozenset({"int", "asint", "asuint", "uint", "i32", "u32"})
_WRITING = frozenset({"out", "inout"})
# The built-in functions with an integer ``out`` parameter (GLSL 4.60 sections 8.3 and 8.8).
_WRITING_BUILTINS = frozenset(
    {"frexp", "uaddCarry", "usubBorrow", "umulExtended", "imulExtended"}
)


def is_invocation_id(node, copies=frozenset()):
    """Whether ``node`` is ``gl_InvocationID`` or one of the variables ``copies``, converted to an integer or not."""
    while True:
        if isinstance(node, A.FunctionCallNode) and call_name(node) in _INTEGERS:
            operands = node.arguments
        elif (
            isinstance(node, A.ConstructorNode)
            and getattr(node.constructor_type, "name", None) in _INTEGERS
        ):
            operands = node.arguments
        elif (
            isinstance(node, A.CastNode)
            and getattr(node.target_type, "name", None) in _INTEGERS
        ):
            operands = [node.expression]
        else:
            break
        if len(operands) != 1:
            return False
        node = operands[0]
    return isinstance(node, A.IdentifierNode) and (
        node.name == _NAME or node.name in copies
    )


def _changed_names(node, functions):
    """The variables that ``node`` itself writes with something other than an assignment of a whole value."""
    if isinstance(node, A.AssignmentNode) and node.operator != "=":
        return [node.target]
    if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
        return [node.operand]
    if not isinstance(node, A.FunctionCallNode):
        return []
    callee = functions.get(call_name(node))
    if callee is None:
        return list(node.arguments) if call_name(node) in _WRITING_BUILTINS else []
    return [
        argument
        for parameter, argument in zip(callee.parameters or (), node.arguments)
        if {str(q).lower() for q in parameter.qualifiers or ()} & _WRITING
    ]


def invocation_id_copies(body, functions):
    """The names of the integer variables in ``body`` that never hold anything but ``gl_InvocationID``.

    ``functions`` are the program's functions by name.
    """
    declared, values, refused = {}, {}, set()
    for node in body.walk():
        if isinstance(node, A.VariableNode):
            if (
                node.name in declared
                or getattr(node.var_type, "name", None) not in _INTEGERS
            ):
                refused.add(node.name)
            declared[node.name] = node
            if node.initial_value is not None:
                values.setdefault(node.name, []).append(node.initial_value)
        elif isinstance(node, A.AssignmentNode) and node.operator == "=":
            if isinstance(node.target, A.IdentifierNode):
                values.setdefault(node.target.name, []).append(node.value)
        for target in _changed_names(node, functions):
            if isinstance(target, A.IdentifierNode):
                refused.add(target.name)
    copies = {name for name in declared if values.get(name)} - refused
    while True:
        others = {
            name
            for name in copies
            if not all(is_invocation_id(value, copies) for value in values[name])
        }
        if not others:
            return frozenset(copies)
        copies -= others
