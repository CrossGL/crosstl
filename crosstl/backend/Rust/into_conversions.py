"""``x.into()`` as ``T::from(x)``, where the program writes the type ``T`` that the result takes.

Every ``impl From<U> for T`` gives ``U`` the method ``into`` (Rust's ``core::convert::Into``), whose result type follows
from the place of the call. :func:`write_into_as_from` reads it from a ``let`` with a type, the parameters of the
program's functions, the fields of its structures and the result types of its functions.
"""

from __future__ import annotations

from .RustAst import (
    FunctionCallNode,
    LetNode,
    MemberAccessNode,
    ReturnNode,
    StructInitializationNode,
)

__all__ = ["write_into_as_from"]


class _Conversions:
    def __init__(self, program):
        self.parameters = {
            function.name: [parameter.vtype for parameter in function.params or []]
            for function in program.functions or []
        }
        self.fields = {
            structure.name: {
                member.name: member.vtype
                for member in getattr(structure, "members", None) or []
                if hasattr(member, "vtype")
            }
            for structure in program.structs or []
        }

    def converted(self, value, expected):
        """``value`` with an ``into`` call that gives the type ``expected`` written as ``from``."""
        if (
            isinstance(expected, str)
            and isinstance(value, FunctionCallNode)
            and isinstance(value.name, MemberAccessNode)
            and value.name.member == "into"
            and not value.args
        ):
            return FunctionCallNode(f"{expected.strip()}::from", [value.name.object])
        return value

    def visit(self, node, result, owner=None):
        if isinstance(node, (list, tuple)):
            for item in node:
                self.visit(item, result, owner)
            return
        if not hasattr(node, "__dict__"):
            return
        if isinstance(node, LetNode):
            node.value = self.converted(node.value, node.vtype)
        elif isinstance(node, ReturnNode):
            node.value = self.converted(node.value, result)
        elif isinstance(node, StructInitializationNode):
            name = owner if node.struct_name == "Self" else node.struct_name
            types = self.fields.get(name, {})
            node.fields = [
                (name, self.converted(value, types.get(name)))
                for name, value in node.fields
            ]
        elif isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            types = self.parameters.get(node.name, [])
            node.args = [
                self.converted(value, types[index] if index < len(types) else None)
                for index, value in enumerate(node.args or [])
            ]
        for value in vars(node).values():
            self.visit(value, result, owner)


def write_into_as_from(program) -> None:
    """Write the ``into`` calls of ``program`` whose type the program names as ``from``."""
    conversions = _Conversions(program)
    functions = [(function, None) for function in program.functions or []]
    for block in getattr(program, "impl_blocks", None) or []:
        owner = getattr(block, "struct_name", None)
        functions.extend(
            (item, owner) for item in getattr(block, "functions", None) or []
        )
    for function, owner in functions:
        conversions.visit(function.body, function.return_type, owner)
        if isinstance(function.body, list) and function.body:
            function.body[-1] = conversions.converted(
                function.body[-1], function.return_type
            )
