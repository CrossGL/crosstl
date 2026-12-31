"""One name for each of HLSL's number types, before anything reads the types of a program.

``unsigned int3`` and ``dword3`` are ``uint3``, and ``float32_t4x4`` is ``float4x4`` (HLSL specification 5.1). The
scalars ``dword``, ``int32_t``, ``uint32_t`` and ``float32_t`` keep their names, which the importer maps itself.
"""

from __future__ import annotations

import re

__all__ = ["canonical_number_types"]

_SHAPED = re.compile(r"(dword|float(?:32|64)_t|u?int32_t)([1-4](?:x[1-4])?)")
_ELEMENTS = {
    "dword": "uint",
    "float32_t": "float",
    "float64_t": "double",
    "int32_t": "int",
    "uint32_t": "uint",
}

_UNSIGNED_KINDS = {
    "INT": "UINT",
    "INT16_T": "UINT16_T",
    "INT32_T": "UINT32_T",
    "INT64_T": "UINT64_T",
    "MIN16INT": "MIN16UINT",
    "IVECTOR": "UVECTOR",
    "MATRIX": "MATRIX",
    # DXC takes `unsigned uint` and `unsigned dword`, which say it twice.
    "UINT": "UINT",
    "UINT16_T": "UINT16_T",
    "UINT32_T": "UINT32_T",
    "UINT64_T": "UINT64_T",
    "MIN16UINT": "MIN16UINT",
    "UVECTOR": "UVECTOR",
    "DWORD": "DWORD",
}


def _unsigned(token):
    """The unsigned type of the integer type ``token``, or ``None`` for another token."""
    kind, name = token[0], str(token[1])
    if kind not in _UNSIGNED_KINDS or not name.startswith(
        ("int", "min16int", "uint", "min16uint", "dword")
    ):
        return None
    if "uint" not in name:
        name = name.replace("int", "uint", 1)
    return (_UNSIGNED_KINDS[kind], name, *token[2:])


def _own_names(tokens):
    """The names that the program defines itself: older programs have ``typedef uint2 uint32_t2;``."""
    names = set()
    for index, token in enumerate(tokens):
        if token[1] == "typedef":
            end = index
            while end + 1 < len(tokens) and tokens[end + 1][1] != ";":
                end += 1
            names.add(tokens[end][1])
        elif token[1] == "using" and index + 1 < len(tokens):
            names.add(tokens[index + 1][1])
    return names


def _shaped(token, own_names):
    """``token`` with the vector or matrix type it names under its usual name."""
    match = _SHAPED.fullmatch(str(token[1]))
    if (
        match is None
        or token[0] not in ("FVECTOR", "IVECTOR", "UVECTOR", "MATRIX")
        or token[1] in own_names
    ):
        return token
    return (token[0], _ELEMENTS[match[1]] + match[2], *token[2:])


def canonical_number_types(tokens):
    """``tokens`` with each vector, matrix and two-word number type under one name.

    ``unsigned`` may stand after its type, ``int unsigned``. Without an integer type beside it, it stays: DXC refuses
    that.
    """
    own_names = _own_names(tokens)
    result = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        following = tokens[index + 1] if index + 1 < len(tokens) else ("EOF", "")
        if token[1] in ("unsigned", "signed") and _unsigned(following):
            token = _unsigned(following) if token[1] == "unsigned" else following
            index += 1
        elif following[1] == "unsigned" and _unsigned(token):
            token = _unsigned(token)
            index += 1
        result.append(_shaped(token, own_names))
        index += 1
    return result
