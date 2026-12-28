"""Arrays that a Metal call passes on as shorter ones.

A kernel for batches reads ``constant array<ulong2, 4>& strides`` and calls the helper that all kernels share, whose
parameter is ``constant array<ulong2, 3>& strides``::

    core(o, reinterpret_cast<constant array<ulong2, 3>&>(strides), i);

The helper then reads the first three elements of the longer array. No target has such a cast, and a copy of the
elements is not in the caller's address space. So the helper is written once more, as ``core_4``, with the longer
parameter: an index means the same element of both. That holds while the helper only indexes the parameter or passes it
on to a helper that does. Any other use, such as ``strides.size()``, raises :class:`MetalArrayPrefixError`.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from .external_functions import iterate_nodes
from .MetalAst import ArrayAccessNode, CastNode, FunctionCallNode, VariableNode

__all__ = ["MetalArrayPrefixError", "pass_longer_arrays"]

_ARRAY = re.compile(
    r"\s*(?:(?:::)?\s*metal\s*::\s*)?array\s*<\s*(?P<element>.+?)\s*,\s*(?P<count>\d+)[uU]?\s*>\s*&\s*"
)


class MetalArrayPrefixError(ValueError):
    """A reference to an array as an array of another type or size that no call parameter can take instead."""

    project_diagnostic_code = "project.translate.metal-array-prefix"
    missing_capabilities = ("metal.array-reference-cast",)

    def __init__(self, function: str, target: str, reason: str) -> None:
        super().__init__(
            f"Metal function '{function}' uses an array as '{target}' in a way that cannot be represented: {reason}"
        )


def _array(vtype: Any) -> tuple[str, int] | None:
    match = _ARRAY.fullmatch(str(vtype))
    if match is None:
        return None
    return re.sub(r"\s+", "", match["element"]), int(match["count"])


def _name(node: Any) -> str | None:
    return node.name if isinstance(node, VariableNode) else None


class _LongerParameters:
    """The helpers of a unit, and their copies for longer arrays."""

    def __init__(self, functions: list[Any]) -> None:
        self.functions = functions
        self.names = {function.name for function in functions}
        self.copies: dict[tuple[int, int, int], Any] = {}

    def lower(self, function: Any) -> None:
        """Replace the array casts among the call arguments of ``function``."""
        parameters = {parameter.name: parameter for parameter in function.params or []}
        nodes = list(iterate_nodes(function.body))
        casts = {
            id(node): node
            for node in nodes
            if isinstance(node, CastNode) and _array(node.target_type)
        }
        for call in nodes if casts else ():
            if not isinstance(call, FunctionCallNode):
                continue
            for index, cast in enumerate(call.args):
                if casts.pop(id(cast), None) is None:
                    continue
                declared = parameters.get(_name(cast.expression))
                given = declared is not None and _array(declared.vtype)
                element, count = _array(cast.target_type)
                if not given or given[0] != element or given[1] < count:
                    raise MetalArrayPrefixError(
                        function.name,
                        cast.target_type,
                        "only a parameter with at least as many elements of that type can be passed so",
                    )
                self.widen(call, index, (element, count), declared, function)
                call.args[index] = cast.expression
        for cast in casts.values():
            raise MetalArrayPrefixError(
                function.name, cast.target_type, "the cast is not a call argument"
            )

    def widen(
        self,
        call: FunctionCallNode,
        index: int,
        wanted: tuple[str, int],
        given: Any,
        function: Any,
    ) -> None:
        """Let ``call`` take the array ``given`` for its parameter ``index`` of the shorter type ``wanted``."""
        count = _array(given.vtype)[1]
        if count == wanted[1]:
            return
        callees = [
            candidate
            for candidate in self.functions
            if candidate.name == call.name
            and len(candidate.params or []) == len(call.args)
            and _array(candidate.params[index].vtype) == wanted
        ]
        if len(callees) != 1:
            raise MetalArrayPrefixError(
                function.name,
                f"array<{wanted[0]}, {wanted[1]}>&",
                f"'{call.name}' has {len(callees)} forms with that parameter",
            )
        call.name = self.copy_for(callees[0], index, count).name

    def copy_for(self, callee: Any, index: int, count: int) -> Any:
        key = (id(callee), index, count)
        if key in self.copies:
            return self.copies[key]
        written = copy.deepcopy(callee)
        name = f"{callee.name}_{count}"
        while name in self.names:
            name += "_"
        self.names.add(name)
        written.name = written.qualified_name = name
        parameter = written.params[index]
        short = _array(parameter.vtype)
        parameter.vtype = f"array<{short[0]},{count}>&"
        self.copies[key] = written
        self.functions.insert(self.functions.index(callee) + 1, written)
        self._pass_on(written, parameter, short)
        return written

    def _pass_on(self, function: Any, parameter: Any, short: tuple[str, int]) -> None:
        nodes = list(iterate_nodes(function.body))
        uses = {
            id(node)
            for node in nodes
            if isinstance(node, VariableNode) and node.name == parameter.name
        }
        for node in nodes:
            if isinstance(node, ArrayAccessNode):
                uses.discard(id(node.array))
            elif isinstance(node, CastNode) and _array(node.target_type):
                uses.discard(id(node.expression))
            elif isinstance(node, FunctionCallNode):
                for index, argument in enumerate(node.args):
                    if id(argument) in uses:
                        self.widen(node, index, short, parameter, function)
                        uses.discard(id(argument))
        if uses:
            raise MetalArrayPrefixError(
                function.name,
                f"array<{short[0]}, {short[1]}>&",
                f"'{parameter.name}' is longer than the function takes it for",
            )


def pass_longer_arrays(ast: Any) -> None:
    """Write the helpers of ``ast`` that take a longer array as a shorter one with a parameter of its size."""
    longer = _LongerParameters(ast.functions)
    pending = list(ast.functions)
    while pending:
        known = len(longer.copies)
        for function in pending:
            longer.lower(function)
        pending = list(longer.copies.values())[known:]
