"""Methods that change their object, called on an object without a name: ``Pass(color, uniforms).run(position)``.

Import turns a method into a function that takes its object by reference (``Pass__run(thread Pass& self, float2 p)``),
which needs a variable. C++ lets a temporary object be changed as well ([over.match.funcs]/5). For each such method that
the program calls on a value, this module adds a function that takes the object by value and calls the method on its
own copy, so the object is still built where the program builds it, also inside ``?:`` or among other arguments::

    float4 Pass__run_on_value(Pass self, float2 p) { return Pass__run(self, p); }
"""

from __future__ import annotations

import copy
from typing import Any

from .array_pointers import _nodes
from .MetalAst import (
    ArrayAccessNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    VariableNode,
)

__all__ = ["add_value_receiver_forms", "value_receiver_form"]

_OTHER_MEMORY = frozenset({"device", "constant", "threadgroup"})


def value_receiver_form(function: Any) -> str | None:
    """The name of the function that calls the method ``function`` on a copy of a value."""
    return getattr(function, "value_receiver_form", None)


def _called_on_values(ast: Any) -> set:
    return {
        str(node.method)
        for node in _nodes(ast)
        if isinstance(node, MethodCallNode)
        and not getattr(node, "is_pointer", False)
        and not isinstance(
            node.object, (ArrayAccessNode, MemberAccessNode, VariableNode)
        )
    }


def _changes_its_object(function: Any) -> bool:
    receiver = next(iter(getattr(function, "params", None) or ()), None)
    if getattr(receiver, "name", None) != "self":
        return False
    qualifiers = set(getattr(receiver, "qualifiers", None) or ())
    return (
        str(receiver.vtype).rstrip().endswith("&")
        and "const" not in qualifiers
        and not qualifiers & _OTHER_MEMORY
    )


def add_value_receiver_forms(ast: Any) -> None:
    """Declare the functions for the methods of ``ast`` that some call needs."""
    functions = getattr(ast, "functions", None)
    if not isinstance(functions, list):
        return
    methods = [function for function in functions if _changes_its_object(function)]
    called = _called_on_values(ast) if methods else set()
    names = {str(getattr(function, "name", "")) for function in functions}
    for function in methods if called else ():
        if str(function.name).rpartition("__")[2] not in called:
            continue
        name = f"{function.name}_on_value"
        while name in names:
            name += "_"
        form = copy.copy(function)
        form.name = name
        form.qualified_name = None
        form.params = [copy.copy(parameter) for parameter in function.params]
        form.params[0].vtype = str(form.params[0].vtype).rstrip().rstrip("&").rstrip()
        form.params[0].qualifiers = []
        call = FunctionCallNode(
            function.name, [VariableNode("", each.name) for each in form.params]
        )
        form.body = [call if function.return_type == "void" else ReturnNode(call)]
        function.value_receiver_form = name
        functions.append(form)
