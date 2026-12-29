"""Functions of a Metal program that have the name of a CrossGL type.

A shader ported to Metal may keep the constructors of its first language as functions of its own::

    float3 vec3(float x) { return float3(x); }
    float2x2 mat2(float a, float b, float c, float d) { ... }

Metal has no such types. In CrossGL ``vec3(x)`` makes a vector whatever is declared, so the program's function would
never be called. :func:`rename_type_named_functions` writes ``vec3_`` for it. An entry point keeps its name, by which
the host finds it: nothing in the program calls it.
"""

from __future__ import annotations

import re
from typing import Any

from .external_functions import iterate_nodes
from .MetalAst import FunctionCallNode

__all__ = ["rename_type_named_functions"]

_TYPE_NAME = re.compile(
    r"""(?P<scope>(?:(?:\w+)?::)*)(?P<name>
      (?:[iubd]|[iu](?:8|16|64)|[bf]16)?vec[234]
    | (?:d|f16)?mat[234](?:x[234])?
    | u?int(?:8|16|32|64) | b?float(?:16|32|64) | [iuf](?:8|16|32|64) | string
    | [iu]?(?:sampler|image|texture)(?:(?:1D|2D|Cube)(?:Array)?|3D|2DMS(?:Array)?|2DRect|Buffer)(?:Shadow)?
    | [iu]?subpassInput(?:MS)?
    | (?:RasterizerOrdered|RW)?(?:Texture(?:[123]D|Cube)(?:MS)?(?:Array)?|Buffer|StructuredBuffer|ByteAddressBuffer)
    )(?P<arguments><.*)?""",
    re.VERBOSE | re.DOTALL,
)


def _parts(name: Any) -> re.Match | None:
    return _TYPE_NAME.fullmatch(name) if isinstance(name, str) else None


def rename_type_named_functions(ast: Any) -> None:
    """Give the functions of ``ast`` that CrossGL would read as constructors a name of their own."""
    functions = [
        *(getattr(ast, "functions", None) or []),
        *(getattr(ast, "function_declarations", None) or []),
    ]
    named = [
        (function, parts)
        for function in functions
        if (parts := _parts(function.name)) and not getattr(function, "qualifier", None)
    ]
    if not named:
        return
    nodes = list(iterate_nodes(ast))
    taken = {getattr(node, "name", None) for node in nodes}
    names = {}
    for _function, parts in named:
        if parts["name"] not in names:
            given = f"{parts['name']}_"
            while given in taken:
                given += "_"
            taken.add(given)
            names[parts["name"]] = given

    def renamed(name):
        parts = _parts(name)
        if parts is None or parts["name"] not in names:
            return name
        return f"{parts['scope']}{names[parts['name']]}{parts['arguments'] or ''}"

    for function, _found in named:
        function.name = renamed(function.name)
        if getattr(function, "qualified_name", None):
            function.qualified_name = renamed(function.qualified_name)
    for node in nodes:
        if isinstance(node, FunctionCallNode):
            node.name = renamed(node.name)
