"""The numeric trait methods of CrossGL on type parameters: ``T::zero()``, ``T::one()`` and ``a.mul(b)``.

``trait Numeric { fn add(self, other: Self) -> Self; ... fn zero() -> Self; fn one() -> Self; }`` bounds a type
parameter that stands for a number or a vector, so its methods are the operators of the language. This pass writes
them as such, ``a * b`` and ``T(0)``, on the targets in :data:`TARGETS`.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child
from .slang_dynamic_objects import remember_slang_traits

__all__ = ["TARGETS", "lower_numeric_traits"]

TARGETS = frozenset(
    {
        *("directx", "gles", "metal", "opengl"),
        *("slang", "spirv", "vulkan", "wgsl"),
        *("cuda", "hip", "mojo", "opencl", "rust"),
    }
)
_OPERATORS = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_CONSTANTS = {"zero": 0, "one": 1}


def lower_numeric_traits(program, target) -> None:
    """Write the numeric trait methods of ``program`` as operators and conversions, and drop the traits."""
    if target not in TARGETS:
        return
    methods = {
        member.name
        for struct in program.structs or []
        if not getattr(struct, "is_trait", False)
        for member in getattr(struct, "members", None) or []
        if isinstance(member, A.FunctionNode)
    }
    for function in iter_functions(program):
        parameters = {
            item.name for item in getattr(function, "generic_params", None) or []
        }
        body = function.body
        for root in body if isinstance(body, list) else [body]:
            if root is not None:
                _rewrite(root, parameters, methods)
    if target == "slang":
        remember_slang_traits(program)
    # A trait is parsed as a structure of functions. It has no data members.
    program.structs = [
        item for item in program.structs or [] if not getattr(item, "is_trait", False)
    ]


def _rewrite(node, parameters, methods):
    """``node`` with the calls in it rewritten."""
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.ASTNode):
            replacement = _rewrite(child, parameters, methods)
            if replacement is not child:
                set_child(node, field, key, replacement)
    if not isinstance(node, A.FunctionCallNode):
        return node
    callee, arguments = node.function, node.arguments or []
    if isinstance(callee, A.MemberAccessNode):
        operator = _OPERATORS.get(callee.member)
        if operator and len(arguments) == 1 and callee.member not in methods:
            return A.BinaryOpNode(callee.object_expr, operator, arguments[0])
        return node
    parameter, separator, method = str(getattr(callee, "name", "")).partition("::")
    if separator and parameter in parameters and method in _CONSTANTS and not arguments:
        number = A.LiteralNode(_CONSTANTS[method], A.PrimitiveType("int"))
        return A.FunctionCallNode(A.IdentifierNode(parameter), [number])
    return node
