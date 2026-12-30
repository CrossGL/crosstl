"""The CrossGL type of a ``visible_function_table``, which names the types of its functions.

MSL gives a table the signature of the functions that a host puts there, ``visible_function_table<float3(float3,
thread Payload&)>`` (MSL section 2.18). CrossGL lists the same types behind the table's name, the result first::

    visible_function_table<vec3, vec3, inout thread Payload>

and ``void`` for a function without parameters.
"""

from __future__ import annotations

import re

from .MetalAst import ArrayAccessNode, CallableTypeAliasNode, VariableNode
from .MetalLexer import MetalLexer

__all__ = ["FUNCTION_TABLE", "function_table_type", "table_call_type"]

FUNCTION_TABLE = "visible_function_table"
_PARAMETER = "crosstl_table_parameter"
_ADDRESS_SPACES = {"thread", "device", "constant", "threadgroup", "ray_data"}


def function_table_type(converter, signature: str) -> str:
    """The CrossGL type of a table whose functions have ``signature``, or its bare name where a type has no form."""
    alias = _signature(converter, signature)
    if alias is None or alias.parameters is None:
        return FUNCTION_TABLE
    result = str(alias.return_type).strip()
    if result.endswith(("*", "&")) or alias.array_sizes or alias.indirection == "&":
        return FUNCTION_TABLE
    result = converter.map_type(result)
    parameters = [
        _parameter_type(converter, parameter, index)
        for index, parameter in enumerate(alias.parameters)
    ]
    if None in parameters:
        return FUNCTION_TABLE
    return f"{FUNCTION_TABLE}<{', '.join([result, *(parameters or ['void'])])}>"


def table_call_type(converter, call):
    """The Metal type that ``call``, of a function of a table, returns, or ``None`` for any other call."""
    callee = call.callee
    if not isinstance(callee, ArrayAccessNode):
        return None
    name, signature = converter.generic_type_parts(
        converter.expression_metal_type(callee.array)
    )
    if name != FUNCTION_TABLE or not signature:
        return None
    alias = _signature(converter, ", ".join(signature))
    return None if alias is None else converter.resolve_type_alias(alias.return_type)


def _signature(converter, text):
    """The alias declaration that ``text`` names or, for a signature that is written out, stands for."""
    text = text.strip()
    name = converter.plain_type_alias_reference(text)
    if name is not None:
        return converter.callable_type_aliases.get(name)
    if "(" not in text:
        return None
    from .MetalParser import MetalParser, MetalParserError

    try:
        tokens = MetalLexer(f"using crosstl_signature = {text};").tokenize()
        aliases = MetalParser(tokens).parse().typedefs
    except (MetalParserError, SyntaxError):
        return None
    return next(
        (alias for alias in aliases if isinstance(alias, CallableTypeAliasNode)), None
    )


def _parameter_type(converter, parameter, index):
    """The CrossGL form of one parameter's type, as the reader writes it in a function."""
    vtype = str(parameter.vtype).strip()
    if vtype == "void" and not parameter.name:
        return "void"
    qualifiers = [str(item) for item in parameter.qualifiers or []]
    if vtype.endswith(("*", "&")) and not _ADDRESS_SPACES.intersection(qualifiers):
        return None
    if getattr(parameter, "array_sizes", None):
        return None
    named = VariableNode(vtype, _PARAMETER, qualifiers=qualifiers)
    declaration = converter.format_parameter_decl(named, index)
    spelled, count = re.subn(rf"\s*\b{_PARAMETER}\b", "", declaration)
    return spelled.strip() if count == 1 and "@" not in spelled else None
