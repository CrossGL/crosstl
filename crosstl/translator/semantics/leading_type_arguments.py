"""Type arguments written as the first arguments of a generic call, ``bump(vec2, w, w)``, moved to ``bump<vec2>(w, w)``.

A call may name every type parameter of a generic function with its first arguments. Each generator read that form
for itself, and only where the function has one overload: ``sel(Foo, f)`` with the overloads ``sel<T>(T a)`` and
``sel<T>(T a, T b)`` called the second one with the type ``Foo`` as a value, which every target compiler rejects.
:func:`name_leading_type_arguments` writes the type arguments in angle brackets, so the generators only read that
form. An overload takes the call when the call has one argument for each of its type parameters and parameters. An
argument names a type only when no value in scope has its name.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_type_names import BUILTIN_TYPE_NAMES
from .declared_types import declared_type_names
from .hub_types import iter_functions
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["name_leading_type_arguments"]


def name_leading_type_arguments(program) -> int:
    """Rewrite the calls in place; returns how many were rewritten."""
    if not isinstance(program, A.ShaderNode):
        return 0
    shapes = {}
    for function in iter_functions(program):
        count = len(getattr(function, "generic_params", None) or [])
        if count:
            shapes.setdefault(function.name, set()).add(
                (count, len(function.parameters or []))
            )
    if not shapes:
        return 0
    walker = _LeadingTypeArguments(program, shapes)
    walker.run_program()
    return walker.rewritten


class _LeadingTypeArguments(ScopedWalker):
    def __init__(self, program, shapes):
        super().__init__(program)
        self.shapes = shapes
        # A constant block's name is no type.
        blocks = list(getattr(program, "cbuffers", None) or [])
        for stage in program_stages(program):
            blocks.extend(getattr(stage, "local_cbuffers", None) or [])
        self.types = declared_type_names(program) - {block.name for block in blocks}
        self.parameters = frozenset()
        self.rewritten = 0

    def run(self, function, stage):
        # A generic function's own type parameters name types in its body.
        self.parameters = frozenset(
            getattr(parameter, "name", parameter)
            for parameter in getattr(function, "generic_params", None) or []
        )
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not isinstance(
            node.function, A.IdentifierNode
        ):
            return
        name, arguments = node.function.name, node.arguments
        for count, parameters in sorted(self.shapes.get(name, ()), reverse=True):
            if len(arguments) != count + parameters:
                continue
            names = [self._type_name(argument) for argument in arguments[:count]]
            if None in names:
                continue
            node.function = node.name = A.IdentifierNode(
                f"{name}<{', '.join(names)}>",
                source_location=node.function.source_location,
            )
            node.arguments = node.args = arguments[count:]
            self.rewritten += 1
            return

    def _type_name(self, argument):
        """The type ``argument`` names, or ``None`` for a value."""
        if not isinstance(argument, A.IdentifierNode):
            return None
        name = argument.name
        if self.scope.is_declared(name):
            return None
        base = name.split("<", 1)[0].strip()
        known = base in self.types or base in self.parameters
        return name if known or base in BUILTIN_TYPE_NAMES else None
