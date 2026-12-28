"""Which functions of a program give every invocation of a workgroup that passes the same arguments the same result."""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import pure_user_function_names

__all__ = ["uniform_functions"]


def uniform_functions(program, uniform):
    """The pure functions of ``program`` whose result depends on their arguments and the globals ``uniform`` only."""
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(function.name, []).append(function)
    found, calls = set(), {}
    for name in pure_user_function_names(list(iter_functions(program))):
        calls[name] = set()
        for function in functions.get(name, []):
            own = {parameter.name for parameter in function.parameters or []}
            named, called = set(), set()
            for node in function.body.walk():
                if isinstance(node, A.VariableNode):
                    own.add(node.name)
                elif isinstance(node, A.FunctionCallNode):
                    called.add(call_name(node))
                elif isinstance(node, A.IdentifierNode):
                    named.add(node.name)
            if named - own - called - uniform:
                break
            calls[name] |= called & functions.keys()
        else:
            found.add(name)
    while True:
        known = {name for name in found if calls[name] <= found}
        if known == found:
            return found
        found = known
