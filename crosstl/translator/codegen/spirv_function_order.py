"""Where the variables of a function and the copies of its values stand.

SPIR-V 1.6 section 2.4 wants every ``Function`` variable at the start of the first block. A parameter or another value
that turns out to need an address gets such a variable when the generator reaches the expression, which may be inside
one branch or loop. The variable has to hold the value on every path, so its store stands right after the value.
"""

import re

__all__ = ["order_function_bodies"]

_VARIABLE = re.compile(r"%\d+ = OpVariable %\d+ Function\b")
_START = re.compile(r"%\d+ = OpFunction\b")
_LABEL = re.compile(r"%\d+ = OpLabel\b")
_RESULT = re.compile(r"%(\d+) = (\w+)")


def order_function_bodies(lines, copies):
    """``lines`` with the variables of each function first; ``copies`` maps a variable to the value it starts with."""
    ordered, body = [], None
    for line in lines:
        if _START.match(line):
            if body is not None:
                ordered += body
            body = [line]
        elif body is None:
            ordered.append(line)
        else:
            body.append(line)
            if line == "OpFunctionEnd":
                ordered += _ordered_body(body, copies)
                body = None
    return ordered + (body or [])


def _ordered_body(lines, copies):
    variables = [line for line in lines if _VARIABLE.match(line)]
    stores = _stores_of_copies(lines, variables, copies)
    moved = {line for group in stores.values() for line in group}
    # Values from outside the function and its parameters are there from the first block on.
    results = {match.groups() for line in lines if (match := _RESULT.match(line))}
    inside = {result for result, name in results if name != "OpFunctionParameter"}
    first = [
        line for value, group in stores.items() if value not in inside for line in group
    ]
    ordered, opened, waiting = [], False, []
    for line in lines:
        if line in moved:
            # The first one is the copy, a later one with the same text is an assignment.
            moved.discard(line)
            continue
        if _VARIABLE.match(line):
            continue
        result = _RESULT.match(line)
        if waiting and not (result and result.group(2) == "OpPhi"):
            ordered += waiting
            waiting = []
        ordered.append(line)
        if not opened and _LABEL.match(line):
            opened = True
            ordered += variables + first
        elif result and result.group(1) in inside:
            waiting += stores.get(result.group(1), ())
    return ordered


def _stores_of_copies(lines, variables, copies):
    """The stores in ``lines`` that give a variable of ``copies`` its value, by that value."""
    stores, present = {}, set(lines) if copies else ()
    for line in variables:
        variable = _RESULT.match(line).group(1)
        value = copies.get(int(variable))
        store = f"OpStore %{variable} %{value}"
        if value is not None and store in present:
            stores.setdefault(str(value), []).append(store)
    return stores
