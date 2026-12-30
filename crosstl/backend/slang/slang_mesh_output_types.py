"""Slang's own types for the outputs of a mesh shader, as the arrays that HLSL declares.

``OutputVertices<V, 6> v``, ``OutputIndices<uint3, 2> t`` and ``OutputPrimitives<P, 2> p`` mean the same as ``out
vertices V v[6]``, ``out indices uint3 t[2]`` and ``out primitives P p[2]`` (Slang standard library, "Mesh shading").
"""

from __future__ import annotations

import re

from .SlangAst import FunctionNode

__all__ = ["declare_mesh_output_arrays"]

_ROLES = {
    "OutputVertices": "vertices",
    "OutputIndices": "indices",
    "OutputPrimitives": "primitives",
}
_TYPE = re.compile(rf"({'|'.join(_ROLES)})\s*<(.*)>", re.S)


def declare_mesh_output_arrays(ast) -> None:
    """Declare the parameters of these types in all functions of ``ast`` as arrays."""
    functions = [
        *(getattr(ast, "functions", None) or []),
        *(getattr(each, "item", None) for each in getattr(ast, "exports", None) or []),
    ]
    for function in functions:
        if not isinstance(function, FunctionNode):
            continue
        for parameter in function.params or []:
            found = _TYPE.fullmatch(str(parameter.vtype).strip())
            if found is None:
                continue
            element, size = _last_argument(found[2])
            parameter.vtype = element
            parameter.array_sizes = [size]
            parameter.qualifiers = ["out", _ROLES[found[1]]]


def _last_argument(text):
    """``text`` before its last comma outside brackets, and what follows it."""
    depth = 0
    for position in range(len(text) - 1, -1, -1):
        depth += (text[position] in ")>]") - (text[position] in "(<[")
        if text[position] == "," and not depth:
            return text[:position].strip(), text[position + 1 :].strip()
    return text.strip(), None
