"""Arrays of arrays in a buffer that a Metal kernel hands to functions.

``constant float (&weights)[2][3] [[buffer(0)]]`` names six values that follow each other (MSL 4, section 2.12). A
function that takes the array, or one row of it, takes the address::

    float at(constant float (&rows)[2][3], int i, int j) { return rows[i][j]; }
    float first(constant float (&row)[3]) { return row[0]; }
    ... at(weights, i, 2) + first(weights[1])

The same function may also be given a table of constants, whose rows are no part of a buffer. So
:func:`point_nested_arrays` declares the kernel's argument as ``constant float (*weights)[3]``, and calls a copy of the
function that takes the pointers ``constant float (*rows)[3]`` and ``constant float* row``. The original stays for the
other calls. :mod:`.array_pointers`, which runs next, writes such pointers as pointers to the elements, and refuses a
use that has no such form.
"""

from __future__ import annotations

import copy
import re
from typing import Any, NamedTuple

from .array_pointers import MetalArrayPointerError
from .external_functions import iterate_nodes
from .MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    MethodCallNode,
    VariableNode,
)
from .program_contexts import is_variable, replace_nodes

__all__ = ["point_nested_arrays"]

_ENTRIES = frozenset({"vertex", "fragment", "kernel", "mesh", "object"})
_SPACES = frozenset({"constant", "device"})
_ARRAY = re.compile(
    r"\s*(?:(?:::)?\s*metal\s*::\s*)?array\s*<\s*(?P<element>.+)\s*,\s*(?P<count>[\w:]+)\s*>\s*"
)


class _Array(NamedTuple):
    """The element type and the extents of an array."""

    element: str
    extents: tuple

    @property
    def key(self):
        return self.element.replace(" ", ""), tuple(
            re.sub(r"(?<=\d)[uU]$", "", str(extent).replace(" ", ""))
            for extent in self.extents
        )

    def row(self, depth):
        return _Array(self.element, self.extents[depth:])


def _referenced_array(node: Any) -> _Array | None:
    """The array in a buffer that a declaration is a reference to, if it is one."""
    declared = str(getattr(node, "vtype", None) or "").strip()
    if not isinstance(node, VariableNode) or not declared.endswith("&"):
        return None
    if not _SPACES & set(node.qualifiers or []):
        return None
    element, extents = declared[:-1].strip(), list(node.array_sizes or [])
    while (inner := _ARRAY.fullmatch(element)) is not None:
        element = inner["element"].strip()
        extents.append(inner["count"])
    if not extents or any(extent in (None, "") for extent in extents):
        return None
    return _Array(element, tuple(extents))


def _subscripts(node: Any) -> tuple[str | None, int]:
    """The variable that ``node`` names or subscripts, and the number of subscripts."""
    depth = 0
    while isinstance(node, ArrayAccessNode):
        node, depth = node.array, depth + 1
    return (node.name if is_variable(node) else None), depth


def _point(declaration: Any, array: _Array) -> None:
    """Declare a pointer to the first row of ``array``, or to its first element where it has one extent only."""
    rows = list(array.extents[1:])
    declaration.vtype = array.element if rows else f"{array.element}*"
    declaration.array_sizes = rows
    declaration.declarator_type_suffix = "*"
    declaration.declarator_type_suffix_grouped = bool(rows)


class _Program:
    def __init__(self, functions: list[Any]) -> None:
        self.functions = functions
        self.names = {function.name for function in functions}
        self.copies: dict[tuple[int, tuple[int, ...]], Any] = {}

    def run(self) -> None:
        for function in list(self.functions):
            if function.qualifier in _ENTRIES:
                arrays = {
                    parameter.name: array
                    for parameter in function.params or []
                    if (array := _referenced_array(parameter)) is not None
                    and len(array.extents) > 1
                }
                passed = self.passed(function, arrays)
                self.point(
                    function, {name: arrays[name] for name in arrays if name in passed}
                )
        if self.copies:
            self.drop_uncalled({original for original, _positions in self.copies})

    def receivers(self, call: Any, arrays: dict[str, _Array]) -> dict[int, _Array]:
        """The arguments of ``call`` that are one of ``arrays`` or a row, by their position."""
        found = {}
        if isinstance(call, FunctionCallNode) and str(call.name) in self.names:
            for position, argument in enumerate(call.args or []):
                name, depth = _subscripts(argument)
                if name in arrays and depth < len(arrays[name].extents):
                    found[position] = arrays[name].row(depth)
        return found

    def passed(self, function: Any, arrays: dict[str, _Array]) -> set[str]:
        """The names among ``arrays`` that a call in ``function`` passes on, whole or by the row."""
        return {
            _subscripts(call.args[position])[0]
            for call in (iterate_nodes(function.body) if arrays else ())
            for position in self.receivers(call, arrays)
        }

    def point(self, function: Any, arrays: dict[str, _Array]) -> None:
        """Make pointers of the parameters ``arrays`` of ``function``, and of the parameters they are passed to."""
        if not arrays:
            return
        for parameter in function.params:
            if parameter.name in arrays:
                _point(parameter, arrays[parameter.name])
        nodes = list(iterate_nodes(function.body))
        held = dict(arrays)
        for node in nodes:
            # ``constant float (&row)[3] = weights[i];`` is written as a pointer by array_pointers.
            if isinstance(node, AssignmentNode) and _referenced_array(node.left):
                name, depth = _subscripts(node.right)
                if name in held and depth < len(held[name].extents):
                    held[node.left.name] = held[name].row(depth)
        self.write_sizes(function, held)
        for node in nodes:
            given = self.receivers(node, held)
            if given:
                node.name = self.copy_for(function, node, given).name

    @staticmethod
    def write_sizes(function: Any, held: dict[str, _Array]) -> None:
        def size(node):
            if isinstance(node, MethodCallNode) and node.method == "size":
                name, depth = _subscripts(node.object)
                if name in held and depth < len(held[name].extents):
                    return held[name].extents[depth]
            return None

        replace_nodes(function.body, size)

    def copy_for(self, caller: Any, call: Any, given: dict[int, _Array]) -> Any:
        """The copy of the function that ``call`` names whose parameters take the arrays ``given`` as pointers."""
        callees = [
            function
            for function in self.functions
            if function.name == call.name
            and len(function.params or []) == len(call.args)
            and all(
                (array := _referenced_array(function.params[position])) is not None
                and array.key == given[position].key
                for position in given
            )
        ]
        if len(callees) != 1:
            raise MetalArrayPointerError(
                caller.name,
                f"'{call.name}' has {len(callees)} forms that take a reference to such an array",
            )
        original = callees[0]
        key = id(original), tuple(given)
        if key not in self.copies:
            written = copy.deepcopy(original)
            name = f"{original.name}_rows"
            while name in self.names:
                name += "_"
            self.names.add(name)
            written.name = written.qualified_name = name
            self.copies[key] = written
            self.functions.insert(self.functions.index(original) + 1, written)
            self.point(
                written,
                {written.params[position].name: given[position] for position in given},
            )
        return self.copies[key]

    def drop_uncalled(self, originals: set[int]) -> None:
        """Drop the functions that only the calls that now name a copy have called."""
        called = {
            str(node.name)
            for function in self.functions
            for node in iterate_nodes(function.body)
            if isinstance(node, (FunctionCallNode, VariableNode))
        }
        self.functions[:] = [
            function
            for function in self.functions
            if id(function) not in originals or function.name in called
        ]


def point_nested_arrays(ast: Any) -> None:
    """Hand the arrays of arrays in buffers that the entry points of ``ast`` pass on to functions as pointers."""
    _Program(ast.functions).run()
