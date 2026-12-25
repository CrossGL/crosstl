"""The conversion methods Slang's core module gives numbers: ``a.toInt()`` with ``T : IInteger`` is ``int(a)``."""

from __future__ import annotations

from .slang_object_nodes import nodes_below
from .SlangAst import ASTNode, CastNode, MethodCallNode

__all__ = ["convert_number_methods"]

_CONVERSIONS = {
    "toDouble": "double",
    "toFloat": "float",
    "toInt": "int",
    "toInt64": "int64_t",
    "toUInt": "uint",
    "toUInt64": "uint64_t",
}


def convert_number_methods(ast) -> None:
    """Write the calls of these methods in ``ast`` as conversions, where the module declares none of the same name."""
    parts = [
        getattr(ast, field, None) or []
        for field in ("structs", "extensions", "interfaces", "functions", "exports")
    ]
    nodes = list(nodes_below(parts))
    declared = {
        str(method.name)
        for node in nodes
        for method in getattr(node, "methods", None) or []
    }

    def converted(value):
        if (
            isinstance(value, MethodCallNode)
            and not value.args
            and value.method in _CONVERSIONS
            and value.method not in declared
        ):
            return CastNode(_CONVERSIONS[value.method], value.object)
        return value

    for node in nodes:
        for field, value in list(vars(node).items()):
            if isinstance(value, ASTNode):
                setattr(node, field, converted(value))
            elif isinstance(value, list):
                value[:] = [converted(item) for item in value]
