"""A narrow case of C++ overload resolution for CUDA and HIP calls on records.

When every overload takes lvalue references of the same constness and a
non-template device function takes exactly the records at a direct call,
that function wins even over a template with the same conversion sequence.
Keep the full overload set for calls that require any ranking of conversions.
"""

from __future__ import annotations

import re

from ..common_ast import ArrayAccessNode, FunctionCallNode
from .function_templates import template_parameters
from .record_types import parameter_type

_REFERENCE = re.compile(r"(const\s+)?([A-Za-z_]\w*(?:\s*<[^&*;{}()\[\]]+>)?)\s*&")
_RECORD = re.compile(r"(const\s+)?([A-Za-z_]\w*)\s*&?")


def _argument(node, caller, types):
    """The named record or array element at this call, if its type is known."""
    levels = 0
    while isinstance(node, ArrayAccessNode):
        node = node.array
        levels += 1
    if not isinstance(node, str) or not node.isidentifier():
        return None
    declared = types.declared_type(node, caller)
    if not declared or declared.count("[") != levels:
        return None
    record = _RECORD.fullmatch(declared.partition("[")[0].strip())
    if record is None or record[2] not in types.members:
        return None
    return record[2], bool(record[1])


def exact_record_overload(call, caller, types):
    """The one ordinary overload with an exact signature, or None."""
    if not isinstance(call, FunctionCallNode) or not isinstance(call.name, str):
        return None
    functions = types.functions.get(call.name, ())
    if len(functions) < 2 or not call.args:
        return None
    actual = [_argument(argument, caller, types) for argument in call.args]
    if None in actual:
        return None
    selected, qualifiers = None, None
    for function in functions:
        if (
            "__device__" not in (function.qualifiers or [])
            or len(function.params or []) != len(actual)
            or any(item.pack for item in template_parameters(function) or ())
        ):
            return None
        signature = [
            _REFERENCE.fullmatch(str(parameter_type(param)).strip())
            for param in function.params
        ]
        if None in signature:
            return None
        const = [bool(part[1]) for part in signature]
        if qualifiers is not None and qualifiers != const:
            return None
        qualifiers = const
        if template_parameters(function):
            continue
        if all(
            part[2] == name and (part[1] or not readonly)
            for part, (name, readonly) in zip(signature, actual)
        ):
            if selected is not None or function.body is None:
                return None
            selected = function
    return selected
