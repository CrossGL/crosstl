"""Slang lowering of CrossGL atomics on workgroup-shared variables.

CrossGL, like GLSL, updates a ``shared`` (Slang ``groupshared``) variable with
``atomicAdd(target, value)`` and the other ``atomic*`` built-ins, each of which
returns the value the target held before. Slang has no such functions: it
writes ``InterlockedAdd(target, value, original)``, which stores that value in
an ``original`` output. A statement keeps the call; any other use declares an
``original`` temporary in the enclosing statement's prelude and reads it.

Only ``int``, ``uint`` and ``float`` scalars, wherever arrays and structures hold them, have Slang
``Interlocked*`` operations; atomics on other workgroup values are refused.
"""

from __future__ import annotations

import re

from ..ast import (
    ArrayAccessNode,
    ArrayNode,
    IdentifierNode,
    MemberAccessNode,
    VariableNode,
)
from .ast_walk import walk_ast_values
from .slang_structured_atomics import FLOAT_ATOMICS, INTEGER_ATOMICS, inner_place

__all__ = ["SlangWorkgroupAtomics", "workgroup_variable_names"]

_VECTOR = re.compile(r"(u?int(?:64_t)?)[234]")
_WORKGROUP_QUALIFIERS = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})


def workgroup_variable_names(ast):
    """Names of the variables ``ast`` declares in workgroup-shared storage."""
    names = set()
    for node in walk_ast_values(ast):
        if not isinstance(node, (VariableNode, ArrayNode)):
            continue
        qualifiers = getattr(node, "qualifiers", None) or ()
        if any(
            str(qualifier).lower() in _WORKGROUP_QUALIFIERS for qualifier in qualifiers
        ):
            if isinstance(node.name, str):
                names.add(node.name)
    return names


def _workgroup_root(target):
    """The variable an atomic target names, through any array subscripts and members."""
    while isinstance(target, (ArrayAccessNode, MemberAccessNode)):
        target = inner_place(target)
    if isinstance(target, (IdentifierNode, VariableNode)) and isinstance(
        target.name, str
    ):
        return target.name
    return None


class SlangWorkgroupAtomics:
    """Writes ``Interlocked*`` calls for CrossGL atomics on ``groupshared`` values."""

    def __init__(self, codegen, workgroup_names):
        self.codegen = codegen
        self.workgroup_names = frozenset(workgroup_names)

    def refuse(self, func_name, reason):
        return self.codegen.refuse_lowering(
            f"Slang groupshared atomic: {func_name} {reason}", ""
        )

    def element_type(self, target):
        """The declared element type of the workgroup variable ``target`` reaches."""
        node = target
        while isinstance(node, ArrayAccessNode):
            node = inner_place(node)
        if isinstance(node, MemberAccessNode):
            found = self.codegen.expression_result_type(target)
            return self.codegen.convert_type(found) if found else None
        declared = self.codegen.get_expression_type(target)
        if not isinstance(declared, str):
            return None
        element = declared.split("[", 1)[0].strip()
        depth = 0
        node = target
        while isinstance(node, ArrayAccessNode):
            depth += 1
            node = inner_place(node)
        dimensions = declared.count("[")
        if depth == dimensions + 1:
            # The last subscript selects a component of a vector.
            vector = _VECTOR.fullmatch(self.codegen.convert_type(element) or "")
            return vector and vector.group(1)
        if dimensions and depth != dimensions:
            return None
        return self.codegen.convert_type(element)

    def expression(self, func_name, args, statement_context):
        """``Interlocked*`` text for ``func_name(args)``, ``None`` when no workgroup target."""
        operation = self.codegen.structured_buffer_atomic_operations().get(func_name)
        if operation is None or not args:
            return None
        root = _workgroup_root(args[0])
        if root is None or root not in self.workgroup_names:
            return None
        intrinsic, value_count = operation
        if len(args) != 1 + value_count:
            return self.refuse(
                func_name,
                f"takes a target and {value_count} value(s), not {len(args) - 1}",
            )
        element_type = self.element_type(args[0])
        if element_type not in INTEGER_ATOMICS and not (
            element_type == "float" and func_name in FLOAT_ATOMICS
        ):
            return self.refuse(
                func_name,
                f"needs a 32- or 64-bit integer target, not '{element_type or 'an aggregate'}'",
            )
        codegen = self.codegen
        target = codegen.generate_expression(args[0])
        values = [
            codegen.generate_expression_with_expected(value, element_type)
            for value in args[1:]
        ]
        if statement_context:
            return f"{intrinsic}({', '.join([target, *values])})"
        if not codegen.expression_prelude_active():
            return self.refuse(
                func_name,
                "returns its original value only where a statement can declare it",
            )
        original = codegen.unique_expression_temp_name(f"cgl_{func_name}_original")
        codegen.add_expression_prelude(
            [
                f"{element_type} {original};",
                f"{intrinsic}({', '.join([target, *values, original])});",
            ],
            result_name=original,
        )
        return original
