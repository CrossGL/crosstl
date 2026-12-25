"""Recursion that the guards of its calls end, unrolled for targets that forbid recursion.

Two functions can call each other although no execution returns to the first one::

    float gamma(float x)     { if (x >= 12.0) { return exp(log_gamma(x)); } ... }
    float log_gamma(float x) { float a = abs(x); if (a < 12.0) { return log(abs(gamma(a))); } ... }

The call graph has a cycle, but the ``log_gamma`` that ``gamma`` calls never takes the branch that calls back.
:func:`unroll_guarded_calls` gives such a call its own copy of the callee, in which every ``if`` that the guard
decides is replaced by the branch it takes, so ``gamma`` calls a copy without the call back and the cycle is gone.

What a guard proves is a closed interval for a name, read from comparisons with numeric literals that hold where the
call stands. A comparison that is true also proves that the value is not a NaN; one that is false does not, so an
``else`` branch proves nothing here. Only names that are never written count: parameters and initialized locals that
no assignment, increment, address-of or by-reference argument touches, and that one declaration declares. An interval
is followed through copies, ``abs``, the negation of a value that is not positive, as in ``if (x < 0) { return -f(-x); }``,
and conversions between floating-point types. A conversion rounds monotonically,
so bounds that ``half`` and ``bfloat`` represent exactly hold after it.

The copy differs from the callee only in branches that cannot be taken, so its result is the callee's. Functions
whose guards decide nothing keep their cycle and are refused as before.
"""

from __future__ import annotations

import copy
import math
import struct

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.rewrite import child_slots, get_child

__all__ = ["unroll_guarded_calls"]

_FLOATS = frozenset(
    {"half", "float", "double", "f16", "f32", "f64", "float16", "bfloat", "bfloat16"}
)
_MIRRORED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}
_VALUE_QUALIFIERS = frozenset({"in", "const"})


def unroll_guarded_calls(graph, cycle) -> bool:
    """Give the calls along ``cycle``, function indices of ``graph``, copies of their callees where a guard decides a
    branch of the callee; ``True`` if any call changed."""
    program = graph.program
    for caller, callee in zip(cycle, cycle[1:]):
        source, target = graph.functions[caller], graph.functions[callee]
        if (
            graph.stage_of(callee) is not None
            or getattr(target, "body", None) is None
            or not isinstance(program.functions, list)
        ):
            continue
        changed = False
        for call, facts in _guarded_calls(graph, source):
            if graph.resolutions.get(id(call)) != (callee,):
                continue
            specialized = _specialize(graph, target, call, facts)
            if specialized is None:
                continue
            program.functions.insert(
                next(
                    position
                    for position, function in enumerate(program.functions)
                    if function is target
                ),
                specialized,
            )
            graph.by_name.setdefault(specialized.name, [])
            call.function = A.IdentifierNode(specialized.name)
            changed = True
        if changed:
            return True
    return False


def _walk(node):
    yield node
    for field, key in list(child_slots(node)):
        yield from _walk(get_child(node, field, key))


def _statements(body):
    if isinstance(body, A.BlockNode):
        return body.statements
    return body if isinstance(body, list) else None


# Names whose value never changes ------------------------------------------------------------------------------
def _root_name(node):
    while isinstance(node, (A.MemberAccessNode, A.ArrayAccessNode)):
        node = getattr(node, "object", None) or getattr(node, "array", None)
    return node.name if isinstance(node, A.IdentifierNode) else None


def _by_value(parameter):
    declared = getattr(parameter, "param_type", None)
    return not isinstance(declared, (A.ReferenceType, A.PointerType)) and all(
        str(qualifier).lower() in _VALUE_QUALIFIERS
        for qualifier in getattr(parameter, "qualifiers", None) or []
    )


def _constant_names(graph, function):
    """The parameters and initialized locals of ``function`` that keep the value they start with."""
    declared: dict[str, int] = {}
    changing: set = set()
    for parameter in function.parameters or []:
        declared[parameter.name] = declared.get(parameter.name, 0) + 1
        if not _by_value(parameter):
            changing.add(parameter.name)
    for node in _walk(function.body):
        if isinstance(node, A.VariableNode):
            declared[node.name] = declared.get(node.name, 0) + 1
        elif isinstance(node, A.AssignmentNode):
            changing.add(_root_name(node.target))
        elif isinstance(node, A.UnaryOpNode) and node.operator in {"++", "--", "&"}:
            changing.add(_root_name(node.operand))
        elif isinstance(node, A.FunctionCallNode):
            callees = [
                graph.functions[index]
                for index in graph.resolutions.get(id(node), ())
                if index < len(graph.functions)
            ]
            for position, argument in enumerate(node.arguments or []):
                name = _root_name(argument)
                if name is None:
                    continue
                if callees and any(
                    position >= len(callee.parameters or [])
                    or not _by_value(callee.parameters[position])
                    for callee in callees
                ):
                    changing.add(name)
                elif not callees and call_name(node) not in _READING_BUILTINS:
                    # A library function such as `modf` can write through an argument.
                    changing.add(name)
    return {name for name, count in declared.items() if count == 1} - changing


_READING_BUILTINS = _FLOATS | {
    "abs",
    "ceil",
    "cos",
    "cospi",
    "exp",
    "exp2",
    "fabs",
    "floor",
    "fract",
    "int",
    "isinf",
    "isnan",
    "log",
    "log10",
    "log2",
    "max",
    "min",
    "pow",
    "round",
    "sign",
    "sin",
    "sinpi",
    "sqrt",
    "tan",
    "tanh",
    "trunc",
    "uint",
}


# Intervals ----------------------------------------------------------------------------------------------------
def _number(node):
    if isinstance(node, A.UnaryOpNode) and node.operator == "-":
        value = _number(node.operand)
        return None if value is None else -value
    if not isinstance(node, A.LiteralNode) or isinstance(node.value, (bool, str)):
        return None
    try:
        value = float(node.value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and _exact(value) else None


def _exact(value):
    """Whether ``half`` and ``bfloat``, and so every floating-point type, represent ``value``."""
    if math.isinf(value):
        return True
    try:
        # `bfloat` keeps 8 bits of a significand.
        return (
            struct.unpack("<e", struct.pack("<e", value))[0] == value
            and (math.frexp(value)[0] * 256).is_integer()
        )
    except (OverflowError, struct.error):
        return False


def _interval(graph, node, facts):
    value = _number(node)
    if value is not None:
        return value, value
    if isinstance(node, A.IdentifierNode):
        return facts.get(node.name)
    if isinstance(node, A.UnaryOpNode) and node.operator == "-":
        # An unsigned integer wraps around instead of turning negative. The only one that is not positive is zero.
        inner = _interval(graph, node.operand, facts)
        return (-inner[1], -inner[0]) if inner and inner[1] <= 0 else None
    if (
        isinstance(node, A.FunctionCallNode)
        and len(node.arguments or []) == 1
        and call_name(node) not in graph.by_name
    ):
        inner = _interval(graph, node.arguments[0], facts)
        if inner is None or call_name(node) in _FLOATS:
            return inner
        if call_name(node) == "abs":
            low, high = inner
            if low >= 0:
                return inner
            return (-high, -low) if high <= 0 else (0.0, max(-low, high))
    return None


def _decide(graph, condition, facts):
    """The value ``condition`` has under ``facts``, or ``None``."""
    if isinstance(condition, A.UnaryOpNode) and condition.operator == "!":
        value = _decide(graph, condition.operand, facts)
        return None if value is None else not value
    if not isinstance(condition, A.BinaryOpNode):
        return None
    operator = condition.operator
    if operator in {"&&", "||"}:
        values = [
            _decide(graph, operand, facts)
            for operand in (condition.left, condition.right)
        ]
        absorbing = operator == "||"
        if values[0] is absorbing:
            return absorbing
        return values[1] if values[0] is not None else None
    left = _interval(graph, condition.left, facts)
    right = _interval(graph, condition.right, facts)
    if left is None or right is None:
        return None
    if operator in {">", ">="}:
        left, right, operator = right, left, _MIRRORED[operator]
    if operator == "<":
        return True if left[1] < right[0] else False if left[0] >= right[1] else None
    if operator == "<=":
        return True if left[1] <= right[0] else False if left[0] > right[1] else None
    if operator in {"==", "!="} and (left[1] < right[0] or right[1] < left[0]):
        return operator == "!="
    return None


def _assume(graph, condition, facts, constants):
    """``facts`` with what a true ``condition`` proves."""
    if not isinstance(condition, A.BinaryOpNode):
        return facts
    if condition.operator == "&&":
        return _assume(
            graph,
            condition.right,
            _assume(graph, condition.left, facts, constants),
            constants,
        )
    operator, name, bound = condition.operator, condition.left, condition.right
    if operator not in _MIRRORED:
        return facts
    if not isinstance(name, A.IdentifierNode):
        operator, name, bound = _MIRRORED[operator], bound, name
    interval = _interval(graph, bound, {})
    value = interval[0] if interval and interval[0] == interval[1] else None
    if (
        value is None
        or not isinstance(name, A.IdentifierNode)
        or name.name not in constants
    ):
        return facts
    low, high = facts.get(name.name, (-math.inf, math.inf))
    if operator in {">", ">=", "=="}:
        low = max(low, value)
    if operator in {"<", "<=", "=="}:
        high = min(high, value)
    return {**facts, name.name: (low, high)} if low <= high else facts


# Calls and copies ---------------------------------------------------------------------------------------------
def _guarded_calls(graph, function):
    """``(call, facts)`` for each call of ``function`` that stands where a guard proves something."""
    constants = _constant_names(graph, function)
    found = []

    def visit(node, facts):
        if isinstance(node, A.IfNode) and not node.else_if_conditions:
            visit(node.condition, facts)
            visit(node.then_branch, _assume(graph, node.condition, facts, constants))
            if node.else_branch is not None:
                visit(node.else_branch, facts)
            return
        if isinstance(node, A.BlockNode):
            facts = dict(facts)
        for field, key in list(child_slots(node)):
            visit(get_child(node, field, key), facts)
        if isinstance(node, A.VariableNode) and node.name in constants:
            _record_local(graph, node, facts)
        elif isinstance(node, A.FunctionCallNode) and facts:
            found.append((node, dict(facts)))

    visit(function.body, {})
    return found


def _record_local(graph, node, facts):
    if node.initial_value is None or not _keeps_bounds(node.var_type, ()):
        return
    interval = _interval(graph, node.initial_value, facts)
    if interval is not None:
        facts[node.name] = interval


def _keeps_bounds(declared, generic_names):
    """Whether a value converted to ``declared`` stays within bounds that ``half`` represents."""
    name = declared if isinstance(declared, str) else getattr(declared, "name", None)
    return name in _FLOATS or name in generic_names


def _specialize(graph, function, call, facts):
    """A copy of ``function`` without the branches that the arguments of ``call`` rule out, or ``None``."""
    arguments = list(call.arguments or [])
    parameters = list(function.parameters or [])
    if len(arguments) > len(parameters):
        return None
    generic_names = {
        getattr(parameter, "name", None)
        for parameter in getattr(function, "generic_params", None) or []
    }
    constants = _constant_names(graph, function)
    known = {}
    for parameter, argument in zip(parameters, arguments):
        interval = _interval(graph, argument, facts)
        if (
            interval is not None
            and parameter.name in constants
            and _keeps_bounds(parameter.param_type, generic_names)
        ):
            known[parameter.name] = interval
    if not known:
        return None
    specialized = copy.deepcopy(function)
    declared = [node.name for node in _walk(function.body) if _declares(node)]
    if not _fold_block(
        graph, specialized.body, known, constants, len(set(declared)) == len(declared)
    ):
        return None
    name = f"{function.name}_guarded"
    while name in graph.by_name:
        name += "_"
    specialized.name = name
    return specialized


def _declares(node):
    return isinstance(node, A.VariableNode)


def _fold_block(graph, body, facts, constants, unique_names):
    """Replace the decided ``if`` statements of ``body`` by the branch they take; ``True`` if any was."""
    statements = _statements(body)
    if statements is None:
        return False
    changed = False
    position = 0
    while position < len(statements):
        statement = statements[position]
        if isinstance(statement, A.VariableNode) and statement.name in constants:
            _record_local(graph, statement, facts)
        elif isinstance(statement, A.IfNode) and not statement.else_if_conditions:
            value = _decide(graph, statement.condition, facts)
            taken = statement.then_branch if value else statement.else_branch
            if value is not None and (
                unique_names
                or taken is None
                # Statements of a branch move into the block around it, where their names must not collide.
                or not any(_declares(node) for node in _walk(taken))
            ):
                replacement = [] if taken is None else _statements(taken)
                statements[position : position + 1] = (
                    [taken] if replacement is None else replacement
                )
                changed = True
                continue
            for branch in (statement.then_branch, statement.else_branch):
                changed |= _fold_block(
                    graph, branch, dict(facts), constants, unique_names
                )
        elif isinstance(statement, A.BlockNode):
            changed |= _fold_block(
                graph, statement, dict(facts), constants, unique_names
            )
        position += 1
    return changed
