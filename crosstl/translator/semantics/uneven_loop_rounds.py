"""Loops around a workgroup barrier that some invocations leave earlier than others, for WGSL.

llama.cpp's attention kernels give each SIMD group its own rows, and the SIMD groups synchronize among themselves::

    for (int row = simdgroup; row < rows; row += simdgroups) { ... simdgroup_barrier(...); ... }

WGSL has barriers for the whole workgroup only, and every invocation must provably reach them (WGSL section 15.2,
"Uniformity"). So all invocations run the loop until the last one is done, and the ones that are done only wait::

    bool running = true;
    uint counted = workgroupUniformLoad(uneven_rounds);
    while (true) {
      if (running) { running = row < rows; }
      if (running) { atomicAdd(uneven_rounds, 1); }
      uint count = workgroupUniformLoad(uneven_rounds);
      if (count == counted) break;                          // No invocation goes on.
      counted = count;
      if (running) { ... } workgroupBarrier(); if (running) { ... }
      if (running) { row += simdgroups; }
    }

The count only grows, so one variable serves every loop. A ``break`` clears the flag and a ``continue`` turns the rest
of the round into the other branch. :mod:`.barriers_in_branches` splits the body around its barriers.
"""

from __future__ import annotations

from .. import ast as A
from .exits_before_barriers import ROUNDS, _jumps, _nodes, _statements
from .rewrite import call, clone
from .workgroup_uniform_load import FUNCTION

__all__ = ["declare_rounds", "loop_in_rounds"]


def _flagged(flag, statements):
    return A.IfNode(A.IdentifierNode(flag), A.BlockNode(statements), None)


def _set(name, value):
    return A.ExpressionStatementNode(A.AssignmentNode(A.IdentifierNode(name), value))


def _without_jumps(statements, running):
    """``statements`` of a loop's body with its jumps as branches, or ``None`` where that has no form.

    A ``break`` clears ``running``.
    """
    for index, statement in enumerate(statements):
        if not _jumps(statement):
            continue
        before, rest = statements[:index], statements[index + 1 :]
        if isinstance(statement, A.ContinueNode):
            return before
        if isinstance(statement, A.BreakNode):
            stop = _set(running, A.LiteralNode(False, A.PrimitiveType("bool")))
            return [*before, stop]
        if isinstance(statement, A.BlockNode):
            inner = _without_jumps([*statement.statements, *rest], running)
            return None if inner is None else [*before, *inner]
        if not isinstance(statement, A.IfNode) or statement.else_if_conditions:
            return None
        taken = _statements(statement.then_branch)
        other = _statements(statement.else_branch)
        if rest and not (_always_jumps(taken) or _always_jumps(other)):
            return None
        if not _always_jumps(taken):
            taken = [*taken, *rest]
        if not _always_jumps(other):
            other = [*other, *rest]
        taken, other = _without_jumps(taken, running), _without_jumps(other, running)
        if taken is None or other is None:
            return None
        condition = statement.condition
        if not taken:
            condition, taken, other = A.UnaryOpNode("!", condition), other, []
        if not taken:
            return before
        otherwise = A.BlockNode(other) if other else None
        return [*before, A.IfNode(condition, A.BlockNode(taken), otherwise)]
    return statements


def _always_jumps(statements):
    return bool(statements) and isinstance(
        statements[-1], (A.BreakNode, A.ContinueNode)
    )


def loop_in_rounds(loop, taken, unique, moved, guarded):
    """The statements that run ``loop`` until no invocation goes on, or ``None`` where a jump in it has no form.

    ``taken`` names the flag of the invocations that enter the loop, or is ``None``. ``unique`` makes a name, ``moved``
    gives the assignments of a declaration, and ``guarded`` splits statements around their barriers under a flag.
    """
    running, counted, count = map(unique, ("running", "counted", "count"))
    body = _without_jumps(_statements(loop.body), running)
    if body is None:
        return None
    boolean, unsigned = A.PrimitiveType("bool"), A.PrimitiveType("uint")
    entering = A.IdentifierNode(taken) if taken else A.LiteralNode(True, boolean)
    result = [A.VariableNode(running, boolean, initial_value=entering)]
    first = getattr(loop, "init", None)
    if isinstance(first, A.VariableNode) and taken:
        # The other invocations may read nothing that only these compute.
        assigned = moved(first)
        first = clone(first)
        first.initial_value = None
        result += [first, *([_flagged(taken, assigned)] if assigned else [])]
    elif isinstance(first, A.VariableNode):
        result.append(first)
    elif first is not None:
        statement = (
            first if hasattr(first, "expression") else A.ExpressionStatementNode(first)
        )
        result.append(_flagged(running, [statement]))
    load = call(FUNCTION, [A.IdentifierNode(ROUNDS)])
    result.append(A.VariableNode(counted, unsigned, initial_value=load))
    check = []
    if loop.condition is not None:
        check = [_flagged(running, [_set(running, loop.condition)])]
    add = call("atomicAdd", [A.IdentifierNode(ROUNDS), _one()])
    same = A.BinaryOpNode(A.IdentifierNode(count), "==", A.IdentifierNode(counted))
    late = isinstance(loop, A.DoWhileNode)
    rounds = [
        *([] if late else check),
        _flagged(running, [A.ExpressionStatementNode(add)]),
        A.VariableNode(count, unsigned, initial_value=clone(load)),
        A.IfNode(same, A.BlockNode([A.BreakNode()]), None),
        _set(counted, A.IdentifierNode(count)),
        A.BlockNode(guarded(body, running)),
        *(check if late else []),
    ]
    update = getattr(loop, "update", None)
    if update is not None:
        if not hasattr(update, "expression"):
            update = A.ExpressionStatementNode(update)
        rounds.append(_flagged(running, [update]))
    always = A.LiteralNode(True, boolean)
    result.append(A.WhileNode(always, A.BlockNode(rounds)))
    return result


def _one():
    return A.LiteralNode(1, A.PrimitiveType("uint"))


def declare_rounds(program) -> None:
    """Declare the count of the rounds, if a loop of ``program`` needs it."""
    if not any(
        isinstance(node, A.WhileNode)
        and any(
            isinstance(inner, A.IdentifierNode) and inner.name == ROUNDS
            for inner in _nodes(node)
        )
        for node in program.walk()
    ):
        return
    shared = A.VariableNode(ROUNDS, A.PrimitiveType("uint"), qualifiers=["groupshared"])
    program.global_variables = [*(program.global_variables or []), shared]
