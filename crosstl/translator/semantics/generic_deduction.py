"""The type arguments of generic calls that the C-family and Mojo generators do not deduce.

``T twice<T>(T x)`` called as ``twice(values[0])`` or ``twice(sin(x))`` has ``T = float``. The CUDA, HIP and Mojo
generators read the type of a name, a literal or an arithmetic expression, but not that of a buffer element or of a
built-in function's result, and refused such a call. :func:`write_generic_arguments` writes the arguments it deduces
into the call, ``twice<float>(values[0])``, which each generator specializes as it does a call that names them.

A call keeps its form when a parameter stays unknown, when two arguments disagree, inside another generic function
(whose own parameters are the types), and when several functions share the name.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .match_statements import _type_of_value, spelling
from .scoped_walk import ScopedWalker

__all__ = ["TARGETS", "write_generic_arguments"]

TARGETS = frozenset({"cuda", "hip", "mojo"})


def write_generic_arguments(program, target) -> int:
    """Write the deduced type arguments of the generic calls of ``program``; returns how many calls changed."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    declared = {}
    for function in iter_functions(program):
        declared.setdefault(function.name, []).append(function)
    generic = {
        name: functions[0]
        for name, functions in declared.items()
        if len(functions) == 1 and getattr(functions[0], "generic_params", None)
    }
    if not generic:
        return 0
    walker = _Deduction(program, generic)
    walker.run_program()
    return walker.changed


class _Deduction(ScopedWalker):
    infers_locals = True

    def __init__(self, program, generic):
        super().__init__(program)
        self.generic = generic
        self.changed = 0

    def run(self, function, stage):
        if not getattr(function, "generic_params", None):
            super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        callee = getattr(node, "function", None)
        function = self.generic.get(getattr(callee, "name", None))
        if function is None or getattr(node, "generic_args", None):
            return
        names = [item.name for item in function.generic_params]
        arguments = node.arguments or []
        if len(arguments) != len(function.parameters or []):
            return
        bound = {}
        for parameter, argument in zip(function.parameters, arguments):
            name = getattr(parameter.param_type, "name", None)
            if name not in names or getattr(parameter.param_type, "generic_args", None):
                continue
            given = _type_of_value(self.scope.infer_certain(argument))
            if given is None or bound.setdefault(name, spelling(given)) != spelling(
                given
            ):
                return
        if len(bound) == len(names):
            spelled = ", ".join(bound[name] for name in names)
            node.function = node.name = A.IdentifierNode(f"{callee.name}<{spelled}>")
            self.changed += 1
