"""The types behind the name of a table of functions, ``visible_function_table<vec3, Light>``."""

from __future__ import annotations

from .. import ast as A

__all__ = ["TABLE", "called_table_result", "is_visible_function", "table_signature"]

TABLE = "visible_function_table"


def is_visible_function(function):
    """Whether the host can put ``function`` into a table: Metal's ``[[visible]]``."""
    return any(
        str(getattr(attribute, "name", "")).lower() == "visible"
        for attribute in function.attributes or []
    )


def table_signature(declared):
    """The types of the functions of a table, the result's first, or ``None`` where ``declared`` does not name them."""
    if not isinstance(declared, A.NamedType) or declared.name != TABLE:
        return None
    named = declared.annotations.get("table_signature")
    if named is not None:
        return named
    types = declared.generic_args or []
    return types if len(types) > 1 else None


def called_table_result(call, node_type):
    """The type that ``call`` returns if it calls a function of a table, whose type ``node_type`` gives."""
    callee = call.function
    if not isinstance(callee, A.ArrayAccessNode):
        return None
    types = table_signature(node_type(callee.array_expr))
    return None if types is None else types[0]
