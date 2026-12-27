"""References to an element whose index a CUDA or HIP function computes in statements.

``T& at(int i, int j) { int k = i * width; return data[k + j]; }`` returns a reference to an element of ``data``. A
function with the same statements returns the index instead, and ``v.at(1, 2) = x`` writes ``v.data[v.at_index(1, 2)]``.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    FunctionCallNode,
    MemberAccessNode,
    ReturnNode,
    UnaryOpNode,
    VariableNode,
)
from .record_types import parameter_name, walk

__all__ = ["ComputedPlaces"]

_INTEGER = re.compile(
    r"(?:const )?(?:unsigned|signed|char|short|int|long|bool|size_t|u?int(?:8|16|32|64)_t)(?: \w+)*"
)


def _names(node):
    """The words that ``node`` uses: names are texts in these trees."""
    if isinstance(node, str):
        return {node}
    return {
        text
        for item in walk(node)
        for value in vars(item).values()
        for text in (value if isinstance(value, (list, tuple)) else [value])
        if isinstance(text, str)
    }


class ComputedPlaces:
    """The functions that return the index of the element another function returns a reference to."""

    def __init__(self, operators):
        self.operators, self.made = operators, {}

    def element(self, function, owner):
        """The element that ``function`` returns, with the call that computes its index, or ``None``."""
        body = function.body
        if not isinstance(body, list) or not body:
            return None
        value = getattr(body[-1], "value", None)
        returns = sum(isinstance(node, ReturnNode) for node in walk(body))
        if (
            returns != 1
            or not isinstance(body[-1], ReturnNode)
            or not isinstance(value, ArrayAccessNode)
        ):
            return None
        declared = {node.name for node in walk(body) if isinstance(node, VariableNode)}
        if _names(value.array) & declared:
            return None
        types = self.operators.types
        kind = types.type_of(value.index, types.scope(function, owner)) or "int"
        if not _INTEGER.fullmatch(kind):
            return None
        if id(function) not in self.made:
            self.made[id(function)] = self.index_function(function, owner, kind)
        name = self.made[id(function)]
        if owner is not None:
            name = MemberAccessNode(UnaryOpNode("*", "this"), name)
        arguments = [parameter_name(item) for item in function.params or []]
        return ArrayAccessNode(
            copy.deepcopy(value.array), FunctionCallNode(name, arguments)
        )

    def index_function(self, function, owner, kind):
        operators = self.operators
        stem = re.sub(r"\W+", "_", str(function.name)).strip("_")
        copied = copy.deepcopy(function)
        copied.name = operators.unused(f"{stem}_index")
        copied.return_type = kind
        copied.body[-1].value = copied.body[-1].value.index
        if owner is None:
            functions = operators.program.functions
            functions.insert(functions.index(function), copied)
            operators.free[copied.name] = [copied]
        else:
            record = operators.types.records[owner]
            record.methods = [*(getattr(record, "methods", None) or []), copied]
            operators.types.methods.setdefault(owner, [])
            if copied not in operators.types.methods[owner]:
                operators.types.methods[owner].append(copied)
            operators.owners.setdefault(copied.name, set()).add(owner)
        operators.enqueue(copied, owner)
        return copied.name
