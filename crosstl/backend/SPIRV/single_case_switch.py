"""A ``switch`` with nothing but a ``default``, as plain statements.

SPIR-V has no way out of nested selections but the merge block of a switch or a loop, so compilers wrap a body with
early exits in ``switch (0) { default: ... }``: slangc does so for the body of every loop and for functions with early
returns, glslang for such functions. Only the exits matter: one at the end of the body is dropped, the
statements after ``if (c) { ...; break; }`` become its ``else``, and one that also leaves the loop around the switch
leaves that loop directly.
"""

from .VulkanAst import AssignmentNode, BreakNode, IfNode, VariableNode

__all__ = ["single_default_statements"]

# More nested ``else`` branches than this read worse than the switch.
_DEEPEST = 12


class _KeepSwitch(Exception):
    """The body leaves the switch in a way that plain statements do not have."""


def _mentions(node, name):
    if isinstance(node, (list, tuple)):
        return any(_mentions(child, name) for child in node)
    if isinstance(node, VariableNode) and node.name == name:
        return True
    return hasattr(node, "__dict__") and any(
        _mentions(child, name) for child in vars(node).values()
    )


def _leaves(statements):
    """Whether ``statements`` or an ``if`` among them, at any depth, leave the switch."""
    return any(
        isinstance(statement, BreakNode)
        or isinstance(statement, IfNode)
        and (_leaves(statement.if_body or []) or _leaves(statement.else_body or []))
        for statement in statements
    )


def _without_flag(statements, flag):
    """``statements`` without the assignment of ``flag`` at their end; the flags of outer switches stay."""
    for index in range(len(statements) - 1, -1, -1):
        if not isinstance(statements[index], AssignmentNode):
            return None
        if statements[index].left is flag:
            return [*statements[:index], *statements[index + 1 :]]
    return None


def _unwrapped(statements, flag, append_if, depth=0):
    """``statements``, which end the body of the switch, without the exits of the switch."""
    if depth > _DEEPEST:
        raise _KeepSwitch
    out = []
    for index, statement in enumerate(statements):
        if isinstance(statement, BreakNode):
            leaves_loop = None if flag is None else _without_flag(out, flag)
            return out if leaves_loop is None else [*leaves_loop, statement]
        if not _leaves([statement]):
            out.append(statement)
            continue
        rest = statements[index + 1 :]
        taken, other = statement.if_body, statement.else_body or []
        if rest and (other or not isinstance(taken[-1], BreakNode)):
            raise _KeepSwitch
        taken = _unwrapped(taken, flag, append_if, depth + 1)
        if rest and taken and isinstance(taken[-1], BreakNode):
            # It leaves the loop, so what follows needs no ``else``.
            append_if(statement.condition, taken, [], out)
            continue
        other = _unwrapped(rest or other, flag, append_if, depth + 1)
        append_if(statement.condition, taken, other, out)
        return out
    return out


def single_default_statements(cases, leave, append_if):
    """The statements of a switch's ``cases`` without the switch, or ``None`` when it has to stay.

    ``leave`` is empty or holds the declaration and the name of the flag that says that a ``break`` also leaves the
    loop around the switch. ``append_if(condition, true_arm, false_arm, out)`` adds an ``if`` to ``out``.
    """
    if len(cases) != 1 or cases[0].value is not None:
        return None
    flag = leave[1] if leave else None
    try:
        statements = _unwrapped(cases[0].body, flag, append_if)
    except _KeepSwitch:
        return None
    # A switch inside this one sets the flag too.
    if flag is not None and _mentions(statements, flag.name):
        return None
    return statements
