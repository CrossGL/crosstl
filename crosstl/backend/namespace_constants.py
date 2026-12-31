"""Namespace-scope ``const`` and ``constexpr`` constants of CUDA and HIP sources.

A CUDA or HIP kernel can read a namespace-scope ``constexpr`` variable, and a ``const`` one of arithmetic type
with a constant initializer, without ``__device__`` or ``__constant__``; clang also lets it read a ``const`` array
whose braced initializer is constant (nvcc only the scalars). Importing such a constant as a mutable
CrossGL global (``var N: i32 = 3;``) loses that: the CUDA and HIP outputs then write a plain host variable, which
device code cannot read, and the other targets treat it as writable state. The importers write a CrossGL
``const`` instead, when its initializer is a constant expression. One that calls a ``constexpr`` function of the
program on numbers is one too: ``semantics/constant_calls.py`` evaluates the call. One that calls another function or
reads a variable, such as ``const float S = sqrtf(2.0f);``, is initialized when the program starts, so it stays a
variable.
"""

from __future__ import annotations

import re

from .common_ast import (
    BinaryOpNode,
    CastNode,
    DesignatedInitializerNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
)

# Declarations in another memory space or translation unit keep their own lowering. Nothing can write a
# ``__device__ const`` table with an initializer, so it is a constant.
_NON_CONSTANT_QUALIFIERS = frozenset(
    {"__constant__", "__shared__", "__managed__", "extern", "volatile"}
)
# A number with any suffix, a character or string literal with any prefix, or a boolean.
_LITERAL = re.compile(r"""\.?[0-9]|(u8|u|U|L)?R?["']|(true|false)$""")
# The calls that build a value from their arguments: functional casts and the vector constructors.
_CONSTRUCTOR = re.compile(
    r"(make_)?(u?char|u?short|u?int|u?long|u?longlong|float|double)[1-4]|dim3"
    r"|bool|char|short|int|long|unsigned|float|double|u?int(8|16|32|64)_t|size_t"
)
_CONSTANT_UNARY_OPERATORS = frozenset({"-", "+", "!", "~"})
# The types that ``semantics/constant_calls.py`` computes with.
_EVALUATED_TYPES = frozenset({"bool", "int", "unsigned int", "unsigned", "float"})


def evaluated_functions(functions) -> set:
    """The names in ``functions``, the ``constexpr`` functions of a program by name, that compute with numbers only."""

    def is_number(vtype):
        words = str(vtype or "").split()
        return " ".join(w for w in words if w != "const") in _EVALUATED_TYPES

    return {
        name
        for name, function in functions.items()
        if function is not None
        and is_number(function.return_type)
        and all(
            is_number(p.get("type") if isinstance(p, dict) else p.vtype)
            for p in function.params or []
        )
    }


def is_c_family_namespace_constant(node, constants, functions=frozenset()) -> bool:
    """Return whether a namespace-scope variable declaration is a compile-time constant.

    ``constants`` holds the names of the constants declared before ``node``, and ``functions`` those of the
    :func:`evaluated_functions`. Pointers and references are left alone: ``const char*`` is a pointer to const data,
    not a constant.
    """
    if node.value is None:
        return False
    qualifiers = set(node.qualifiers or [])
    if qualifiers & _NON_CONSTANT_QUALIFIERS:
        return False
    vtype = str(node.vtype or "")
    if "*" in vtype or "&" in vtype:
        return False
    if "[" in vtype and not isinstance(node.value, InitializerListNode):
        return False
    if not {"const", "constexpr"} & (qualifiers | set(vtype.split())):
        return False
    return is_constant_expression(node.value, constants, functions)


def is_constant_expression(value, constants, functions=frozenset()) -> bool:
    """Whether ``value`` is built only from literals, ``constants``, operators, casts, constructors and ``functions``."""

    def constant(part):
        return is_constant_expression(part, constants, functions)

    if isinstance(value, str):
        return value in constants or _LITERAL.match(value) is not None
    if isinstance(value, BinaryOpNode):
        return constant(value.left) and constant(value.right)
    if isinstance(value, UnaryOpNode):
        return value.op in _CONSTANT_UNARY_OPERATORS and constant(value.operand)
    if isinstance(value, TernaryOpNode):
        parts = (value.condition, value.true_expr, value.false_expr)
        return all(constant(part) for part in parts)
    if isinstance(value, CastNode):
        return constant(value.expression)
    if isinstance(value, MemberAccessNode):
        return not value.is_pointer and constant(value.object)
    if isinstance(value, InitializerListNode):
        return all(constant(element) for element in value.elements)
    if isinstance(value, DesignatedInitializerNode):
        return constant(value.value)
    if isinstance(value, FunctionCallNode) and isinstance(value.name, str):
        if value.name == "sizeof":
            return True
        known = value.name in functions or _CONSTRUCTOR.fullmatch(value.name)
        return bool(known) and all(constant(arg) for arg in value.args)
    return False
