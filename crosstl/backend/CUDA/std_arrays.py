"""The member functions of ``std::array`` and ``cuda::std::array``.

CrossGL reads ``std::array<T, N>`` as an array of ``N`` elements, which has no member functions.
:func:`lower_std_arrays` therefore writes what each one stands for ([array.overview]): ``a.size()`` is ``N``,
``a.front()`` is ``a[0]``, ``a.data()`` is ``&a[0]``, and ``a.fill(x)`` is a loop over the elements.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
)
from .keyword_renames import source_identifier_names
from .record_types import type_words, walk
from .std_array_types import array_parts

# How many arguments each member function takes.
_FUNCTIONS = {
    **dict.fromkeys(("size", "max_size", "empty", "front", "back", "data"), 0),
    **dict.fromkeys(("begin", "cbegin", "end", "cend"), 0),
    **dict.fromkeys(("at", "fill"), 1),
}

# A program without any of these words has nothing for :func:`lower_std_arrays`.
ARRAY_WORDS = frozenset({"auto", *_FUNCTIONS})

__all__ = ["ARRAY_WORDS", "lower_std_arrays"]


def lower_std_arrays(program, types) -> None:
    """Write the member functions of the arrays in ``program``; ``types`` reads the types of its expressions."""
    functions = [
        item
        for name in ("functions", "kernels", "statements")
        for item in getattr(program, name, None) or []
        if isinstance(item, FunctionNode)
    ]
    for name in ("structs", "statements"):
        for record in getattr(program, name, None) or []:
            for field in ("methods", "static_methods", "constructors", "members"):
                functions.extend(
                    item
                    for item in getattr(record, field, None) or []
                    if isinstance(item, FunctionNode)
                )
    calls = [
        function
        for function in functions
        if any(
            _declares_auto(node)
            or isinstance(node, FunctionCallNode)
            and isinstance(node.name, MemberAccessNode)
            and str(node.name.member) in _FUNCTIONS
            for node in walk(function.body)
        )
    ]
    if not calls:
        return
    aliases = {
        str(item.name): str(item.alias_type)
        for item in walk(program)
        if isinstance(item, TypeAliasNode)
    }
    used = set(source_identifier_names(program))
    for function in calls:
        _Arrays(types, aliases, function, used).lower(function)


def _declares_auto(node):
    """Whether ``node`` is ``auto b = a;``, which copies a ``std::array`` where it would take another array's address."""
    return isinstance(node, VariableNode) and str(node.vtype).split() in (
        ["auto"],
        ["const", "auto"],
        ["auto", "const"],
    )


class _Statements(list):
    """The statements that stand for one call."""


class _Arrays:
    def __init__(self, types, aliases, function, used):
        self.types, self.aliases = types, aliases
        self.function, self.used = function, used

    def parts(self, text):
        for _level in range(8):
            text = type_words(text)
            if text not in self.aliases:
                break
            text = self.aliases[text]
        return array_parts(text)

    def lower(self, node):
        """Write the calls below ``node``, the innermost first, so that ``rows.front().size()`` finds its array."""
        fields = getattr(node, "__dict__", None)
        if fields is None:
            return
        if _declares_auto(node):
            held = self.types.type_of(node.value, self.function)
            if held is not None and self.parts(held) is not None:
                node.vtype = type_words(held)
        for field, value in list(fields.items()):
            if field == "parent":
                continue
            changed = self.written(value)
            if changed is not value:
                setattr(node, field, changed)

    def written(self, value):
        if isinstance(value, list):
            items = []
            for item in value:
                item = self.written(item)
                items.extend(item if isinstance(item, _Statements) else [item])
            value[:] = items
            return value
        if isinstance(value, tuple):
            return tuple(self.written(item) for item in value)
        if not hasattr(value, "__dict__"):
            return value
        self.lower(value)
        if isinstance(value, FunctionCallNode) and isinstance(
            value.name, MemberAccessNode
        ):
            return self.call(value) or value
        return value

    def call(self, node):
        """What the call ``node`` stands for, or ``None`` when it calls no member function of an array."""
        items, name, given = node.name.object, str(node.name.member), node.args or []
        if name not in _FUNCTIONS or len(given) != _FUNCTIONS[name]:
            return None
        held = self.types.type_of(items, self.function)
        if held is not None and node.name.is_pointer:
            held = re.sub(r"\*\s*(?:const\s*)?$", "", held.strip())
            items = UnaryOpNode("*", items)
        parts = self.parts(held)
        if parts is None:
            return None
        element, count = parts
        if name in ("size", "max_size"):
            # A ``size_t``: unsigned, and 32 bits hold every count.
            return f"{count}u" if count.isdigit() else count
        if name == "empty":
            return BinaryOpNode(count, "==", "0")
        if name == "at":
            return ArrayAccessNode(items, given[0])
        if name == "back":
            last = str(int(count) - 1) if count.isdigit() else None
            return ArrayAccessNode(items, last or BinaryOpNode(count, "-", "1"))
        if name == "fill":
            return self.fill(items, element, count, given[0])
        first = ArrayAccessNode(items, "0")
        if name == "front":
            return first
        first = UnaryOpNode("&", first)
        return BinaryOpNode(first, "+", count) if name in ("end", "cend") else first

    def fill(self, items, element, count, value):
        """The loop that stores ``value``, which is computed once, before the elements change."""
        index, filled = self.fresh("cgl_index"), self.fresh("cgl_filled")
        return _Statements(
            [
                VariableNode(element, filled, value),
                ForNode(
                    VariableNode("int", index, "0"),
                    BinaryOpNode(index, "<", count),
                    UnaryOpNode("++", index),
                    [AssignmentNode(ArrayAccessNode(items, index), filled)],
                ),
            ]
        )

    def fresh(self, stem):
        while stem in self.used:
            stem += "_"
        self.used.add(stem)
        return stem
