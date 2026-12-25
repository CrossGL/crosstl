"""Slang reads of signed specialization constants in programs with 8-, 16- or 64-bit integers.

slangc folds the conversion of a constant expression that follows a specialization constant into an
``OpSpecConstantOp``. To convert a signed value to an integer of another width it adds a zero of the wanted type,
and writes that zero with one literal word whatever the width, so the SPIR-V of ``uint64_t(count)`` for
``[vk::constant_id(0)] const int count`` is malformed (slangc 2026.20). The fold also follows the value through
locals and inlined functions. ``asint`` keeps the bits and is not folded, so a function body of such a program reads
the constant as ``asint(uint(count))``. An array size, a constant's initializer and an unsigned constant are compile
time expressions that slangc folds correctly and stay as written.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..semantics.declared_types import _nodes
from ..semantics.storage_blocks import _walk, iter_functions
from .global_specialization_constants import split_global_specialization_constants
from .specialization_constants import (
    declares_specialization_id,
    specialization_dependent_constants,
)

__all__ = ["mark_signed_specialization_reads", "signed_specialization_read"]

_MARK = "slang_signed_specialization_read"
_SIGNED = {
    "int": "asint(uint({}))",
    "int32": "asint(uint({}))",
    "int32_t": "asint(uint({}))",
    "int16": "int16_t(asint(uint({})))",
    "int16_t": "int16_t(asint(uint({})))",
    "short": "int16_t(asint(uint({})))",
}
_OTHER_WIDTH = re.compile(
    r"(?:u?int(?:8|16|64)(?:_t)?|[iu](?:8|16|64)(?:vec[234])?|u?(?:short|long|char)[234]?)(?:<.*>)?"
)


def _has_other_widths(program) -> bool:
    return any(
        isinstance(node, (A.PrimitiveType, A.NamedType, A.IdentifierNode))
        and _OTHER_WIDTH.fullmatch(str(node.name))
        for node in _nodes(program)
    )


def mark_signed_specialization_reads(program) -> None:
    """Mark the reads of signed specialization constants that :func:`signed_specialization_read` writes."""
    constants, _ = split_global_specialization_constants(program)
    dependent = specialization_dependent_constants(
        constants, declares_specialization_id
    )
    forms = {
        constant.name: _SIGNED[name]
        for constant in constants
        if constant.name in dependent
        and (name := getattr(constant.const_type, "name", None)) in _SIGNED
    }
    if not forms or not _has_other_widths(program):
        return
    for function in iter_functions(program):
        nodes = list(_walk(function.body))
        local = {getattr(p, "name", None) for p in function.parameters or []}
        local.update(node.name for node in nodes if isinstance(node, A.VariableNode))
        sized = {
            id(inner)
            for node in nodes
            if isinstance(node, A.ArrayType) and isinstance(node.size, A.ASTNode)
            for inner in _walk(node.size)
        }
        for node in nodes:
            if (
                isinstance(node, A.IdentifierNode)
                and node.name in forms.keys() - local
                and id(node) not in sized
            ):
                node.annotations[_MARK] = forms[node.name]


def signed_specialization_read(node, code: str) -> str:
    """``code``, the Slang name ``node`` reads, as a run-time value when ``node`` is marked."""
    form = node.annotations.get(_MARK)
    return code if form is None else form.format(code)
