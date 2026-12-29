"""Initializers of workgroup variables, which only Metal and one extension of GLSL have.

Workgroup memory holds unspecified values until an invocation writes it, so no other target takes an initializer
there. :func:`settle_workgroup_initializers` decides what becomes of one:

* HLSL source: DXC ignores the initializer of a ``groupshared`` variable ("Initializer of external global will be
  ignored"), so it is left out.
* A zero of a variable of the program, which GLSL writes as ``{}`` with ``GL_EXT_null_initializer``: WGSL's workgroup
  memory is zero at the start of every workgroup, so WGSL output leaves it out, and GLSL output keeps GLSL's form. For the
  other targets each entry point that uses the variable starts with an assignment by the first invocation and a barrier.
* Anything else is refused. Output without the value, or with a private variable in place of the shared one, would
  compile and compute something else.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .device_private_globals import _helper_needs, _reached
from .hub_types import iter_functions, iter_structs
from .rewrite import call, clone
from .scoped_walk import program_stages
from .static_locals import zero_value

__all__ = ["WorkgroupInitializerError", "settle_workgroup_initializers"]

_WORKGROUP = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})
_KEEPS = frozenset({"cgl", "crossgl"})
_HLSL = frozenset({"directx", "hlsl"})
_GLSL = frozenset({"opengl", "glsl"})


class WorkgroupInitializerError(TranslationDiagnostic):
    """A workgroup variable with an initial value, which the target's workgroup memory cannot have."""

    code = CODE_PREFIX + "workgroup-initializer-unsupported"

    def __init__(self, variable, target):
        self.source_location = getattr(variable, "source_location", None)
        super().__init__(
            f"the workgroup variable '{variable.name}' has an initial value, and workgroup memory of {target} has "
            "none; assign it in one invocation and wait at a barrier",
            target=target,
        )


def settle_workgroup_initializers(program, source, target) -> None:
    """Leave out, keep or refuse the initial values of the workgroup variables of ``program``."""
    source, target = (str(name or "").lower() for name in (source, target))
    if target in _KEEPS and source not in _HLSL:
        return
    assigned = {}
    of_the_program = set(map(id, program.global_variables or ()))
    for node in program.walk():
        if not _is_initialized_workgroup_memory(node):
            continue
        zero = id(node) in of_the_program and _is_zero(node.initial_value)
        if source in _HLSL or zero and target == "wgsl":
            node.initial_value = None
        elif zero and source in _GLSL and target in _GLSL:
            node.initial_value = A.ArrayLiteralNode([])
        elif zero and (zeros := _zeros(program, node)) is not None:
            node.initial_value = None
            assigned[node.name] = zeros
        elif target != "metal":
            raise WorkgroupInitializerError(node, target)
    if assigned:
        _assign_at_entry(program, assigned)


def _assign_at_entry(program, assigned) -> None:
    """Let the first invocation of a workgroup run the statements ``assigned`` for each variable its entry point reaches."""
    entries = [
        stage.entry_point
        for stage in program_stages(program)
        if stage.entry_point is not None
    ]
    helpers = [
        function
        for function in iter_functions(program)
        if all(function is not entry for entry in entries)
    ]
    needs = _helper_needs(helpers, set(assigned))
    for entry in entries:
        reached = _reached(entry.body, needs, assigned)
        statements = [
            clone(statement)
            for name, zeros in assigned.items()
            if name in reached
            for statement in zeros
        ]
        if statements:
            first = A.BinaryOpNode(
                A.IdentifierNode("gl_LocalInvocationIndex"), "==", _number(0, "uint")
            )
            entry.body.statements[:0] = [
                A.IfNode(first, A.BlockNode(statements)),
                A.ExpressionStatementNode(call("workgroupBarrier", [])),
            ]


def _zeros(program, variable):
    """The statements that make ``variable`` zero, or ``None`` for a type without a zero here."""
    declared, extents = variable.var_type, []
    place = A.IdentifierNode(variable.name)
    while isinstance(declared, A.ArrayType):
        index = f"cgl_zeroed_{len(extents)}"
        extents.append((index, declared.size))
        place = A.ArrayAccessNode(place, A.IdentifierNode(index))
        declared = declared.element_type
    value = zero_value(declared)
    if value is None:
        name = getattr(declared, "name", None)
        if name not in {node.name for node in iter_structs(program)}:
            return None
        value = call(name, [])
    statement = A.ExpressionStatementNode(A.AssignmentNode(place, value))
    for index, extent in reversed(extents):
        if not isinstance(extent, A.ASTNode):
            return None
        statement = A.ForNode(
            A.VariableNode(index, A.PrimitiveType("int"), _number(0, "int")),
            A.BinaryOpNode(A.IdentifierNode(index), "<", clone(extent)),
            A.UnaryOpNode("++", A.IdentifierNode(index), is_postfix=True),
            A.BlockNode([statement]),
        )
    return [statement]


def _number(value, kind):
    return A.LiteralNode(value, A.PrimitiveType(kind))


def _is_initialized_workgroup_memory(node) -> bool:
    if not isinstance(node, A.VariableNode) or node.initial_value is None:
        return False
    qualifiers = {str(name).lower() for name in node.qualifiers or ()}
    declared = node.var_type
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    if isinstance(declared, (A.PointerType, A.ReferenceType)):
        return False
    return bool(qualifiers & _WORKGROUP) and not str(declared).endswith(("*", "&"))


def _is_zero(value) -> bool:
    if isinstance(value, A.ArrayLiteralNode):
        return all(map(_is_zero, value.elements))
    return isinstance(value, A.LiteralNode) and not value.value
