"""Mojo's fixed-size arrays and compile-time values as the CrossGL arrays and constants they hold.

``Array[T, N]`` and ``InlineArray[T, N]`` (the standard library's ``collections.inline_array``) hold ``N`` values of
``T`` in place, as a CrossGL ``T[N]`` does; a list literal initializes either one element by element, as a braced
list initializes a CrossGL array. ``Array[T, N](fill=value)`` sets every element to ``value``, which CrossGL writes
``T[N](value, value, ...)``, since a CrossGL array constructor with fewer values zero-fills the rest.
``materialize[value]()`` (``std.builtin``) makes a run-time copy of the compile-time ``value``, which in CrossGL is
``value`` itself, since a CrossGL constant is read as a value.
"""

from __future__ import annotations

import re

from ..common_ast import ArrayAccessNode, AssignmentNode, CallNode, VariableNode

__all__ = [
    "filled_array",
    "filled_array_type",
    "is_array_type_text",
    "materialized_value",
    "mojo_array_type",
]

_ARRAY = re.compile(r"^(?:Inline)?Array\[(?P<element>.+),\s*(?P<size>\d+)\]$")


def mojo_array_type(generator, mojo_type):
    """The CrossGL ``T[N]`` of a Mojo ``Array[T, N]`` or ``InlineArray[T, N]``, else ``None``."""
    if not isinstance(mojo_type, str):
        return None
    match = _ARRAY.match(mojo_type.strip())
    if match is None:
        return None
    element = generator.map_type(match.group("element").strip())
    return f"{element}[{int(match.group('size'))}]"


def filled_array_type(generator, expr):
    """The CrossGL ``T[N]`` of ``Array[T, N](fill=value)``, else ``None``."""
    array_type = mojo_array_type(generator, getattr(expr, "type_name", None))
    args = getattr(expr, "args", None) or []
    if array_type is None or len(args) != 1:
        return None
    fill = args[0]
    if (
        isinstance(fill, AssignmentNode)
        and fill.operator == "="
        and getattr(fill.left, "name", None) == "fill"
    ):
        return array_type
    return None


def filled_array(generator, expr):
    """The CrossGL form of ``Array[T, N](fill=value)``, a refusal, or ``None`` for another constructor."""
    array_type = filled_array_type(generator, expr)
    if array_type is None:
        return None
    fill = expr.args[0].right
    if not generator.repeatable(fill):
        return generator.refuse_import(
            f"the Mojo array '{expr.type_name}(fill=...)' has no CrossGL form in the importer: its CrossGL form "
            "repeats the fill value once per element, and the value is the result of a call",
            placeholder="0",
        )
    value = generator.generate_expression(fill)
    size = int(array_type[array_type.rindex("[") + 1 : -1])
    return f"{array_type}({', '.join([value] * size)})"


def is_array_type_text(type_text) -> bool:
    """Whether the CrossGL type ``type_text`` is a sized array, such as ``float[3]``."""
    return isinstance(type_text, str) and bool(re.search(r"\[\d+\]$", type_text))


def materialized_value(expr):
    """The value ``materialize[value]()`` copies, else ``None``."""
    callee = getattr(expr, "callee", None)
    if not isinstance(expr, CallNode) or getattr(expr, "args", None):
        return None
    if not isinstance(callee, ArrayAccessNode):
        return None
    function = callee.array
    if isinstance(function, VariableNode) and function.name == "materialize":
        return callee.index
    return None
