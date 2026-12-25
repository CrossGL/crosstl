"""CrossGL ``out`` and ``inout`` parameters in CUDA and HIP output.

CrossGL follows GLSL 4.60 section 6.1.1: an ``out`` or ``inout`` argument is copied back to the caller when the
callee returns. C++ has no copy-out parameter, so the CUDA and HIP emitters declare such a parameter as an lvalue
reference (C++17 [dcl.init.ref]), which binds the caller's object. The two agree while nothing else reaches that
object during the call. Locals of the caller are reachable only through the parameter, so the one case left is a
call that passes overlapping storage to an ``out`` or ``inout`` parameter and to another parameter that also reaches
the caller's object: another ``out``/``inout`` parameter, or an array parameter, which C++ passes as a pointer.
Copy-in and copy-out keep those apart until the callee returns, whereas a reference writes the shared object as
the callee runs. :func:`overlapping_output_arguments` finds those calls, which
:mod:`crosstl.translator.codegen.cuda_hip_output_copies` copies in and out. A scalar,
vector or structure passed by value is a copy in both languages.

Fixed-size array parameters already pass the caller's elements in C++ ([dcl.fct]/5), so an ``inout`` array is
declared as a reference to the array, ``T (&v)[N]``, which keeps its extent.
"""

from __future__ import annotations

import re

from ..ast import (
    ArrayAccessNode,
    ArrayType,
    IdentifierNode,
    MemberAccessNode,
    PointerType,
    VariableNode,
)
from .spirv_value_result_arguments import REFERENCE_ADDRESS_SPACES

__all__ = [
    "OUTPUT_QUALIFIERS",
    "is_output_parameter",
    "is_pointer_parameter",
    "mismatched_output_arguments",
    "multi_component_swizzle_arguments",
    "output_argument_root",
    "overlapping_output_arguments",
    "reference_declarator",
]

OUTPUT_QUALIFIERS = frozenset({"out", "inout"})


def is_output_parameter(parameter) -> bool:
    """Whether CrossGL ``parameter`` is declared ``out`` or ``inout``."""
    return bool(
        {str(q).lower() for q in getattr(parameter, "qualifiers", []) or []}
        & OUTPUT_QUALIFIERS
    )


def is_pointer_parameter(parameter) -> bool:
    """Whether the type of CrossGL ``parameter`` is a pointer, not a resource that C++ passes as one."""
    parameter_type = getattr(parameter, "param_type", getattr(parameter, "vtype", None))
    return (
        isinstance(parameter_type, PointerType)
        or getattr(parameter_type, "name", None) == "ptr"
    )


def reference_declarator(declarator: str, name: str, pointer: bool = False) -> str:
    """``declarator`` of ``name`` as an lvalue reference: ``float x`` -> ``float& x``, ``float v[2]`` -> ``float (&v)[2]``.

    Returns ``declarator`` unchanged when it already declares a reference, or a pointer that stands for a buffer, or
    does not name it. A parameter whose CrossGL type is a ``pointer`` is a reference to the pointer, ``float*& p``.
    """
    pattern = re.compile(rf"(?<![\w&*])({re.escape(name)})(?=\s*(\[|$))")
    matches = list(pattern.finditer(declarator))
    if not matches:
        return declarator
    match = matches[-1]
    head, tail = declarator[: match.start()], declarator[match.end() :]
    if head.rstrip().endswith("&" if pointer else ("&", "*")):
        return declarator
    if tail.lstrip().startswith("["):
        return f"{head.rstrip()} (&{name}){tail}"
    return f"{head.rstrip()}& {name}{tail}"


def output_argument_root(expression):
    """The variable an lvalue argument names storage in, or ``None`` for an argument that is not an lvalue path."""
    current = expression
    while isinstance(current, (ArrayAccessNode, MemberAccessNode)):
        if isinstance(current, ArrayAccessNode):
            current = getattr(current, "array", getattr(current, "array_expr", None))
        else:
            current = current.object
    if isinstance(current, IdentifierNode):
        return current.name
    if isinstance(current, VariableNode):
        return current.name
    if isinstance(current, str):
        return current
    return None


def _reaches_caller(parameter):
    parameter_type = getattr(parameter, "param_type", getattr(parameter, "vtype", None))
    return is_output_parameter(parameter) or isinstance(parameter_type, ArrayType)


def _are_references(parameters):
    """Whether the output parameters are Metal references, which name the caller's object during the call."""
    outputs = [parameter for parameter in parameters if is_output_parameter(parameter)]
    return bool(outputs) and all(
        REFERENCE_ADDRESS_SPACES
        & {str(q).lower() for q in getattr(parameter, "qualifiers", []) or []}
        for parameter in outputs
    )


def overlapping_output_arguments(parameters, arguments):
    """The argument roots that a call passes to an ``out``/``inout`` parameter and to another caller-reaching one.

    ``parameters`` are the callee's CrossGL parameters and ``arguments`` the call's CrossGL arguments, in order.
    Two paths with one root, such as ``v.x`` and ``v.y`` or ``a[0]`` and ``a[1]``, count as overlapping: whether
    they name one element is not always known when the program is emitted. The references of Metal functions name
    the caller's object on purpose, so theirs do not count.
    """
    if _are_references(parameters):
        return []
    roots = {}
    for parameter, argument in zip(parameters, arguments):
        root = output_argument_root(argument)
        if root is None:
            continue
        roots.setdefault(root, []).append(
            (is_output_parameter(parameter), _reaches_caller(parameter))
        )
    return sorted(
        root
        for root, uses in roots.items()
        if any(output for output, _ in uses) and sum(reach for _, reach in uses) > 1
    )


def multi_component_swizzle_arguments(parameters, arguments, swizzle_components):
    """``(position, swizzle)`` for each argument that passes a swizzle of several components to an ``out``/``inout``.

    CUDA and HIP build a swizzle such as ``v.xy`` as a new vector, which an lvalue reference cannot bind to, so the
    emitters refuse such a call. A swizzle anywhere on the argument's path counts, as in ``v.zw.x``.
    ``swizzle_components`` returns the components of a member access that is a vector swizzle, or ``None``.
    ``position`` counts from 1.
    """
    found = []
    for position, (parameter, argument) in enumerate(
        zip(parameters, arguments), start=1
    ):
        if not is_output_parameter(parameter):
            continue
        current = argument
        while isinstance(current, (ArrayAccessNode, MemberAccessNode)):
            if isinstance(current, MemberAccessNode):
                components = swizzle_components(current)
                if components is not None and len(components) > 1:
                    found.append((position, current.member))
                    break
                current = current.object
            else:
                current = getattr(
                    current, "array", getattr(current, "array_expr", None)
                )
    return found


def mismatched_output_arguments(
    parameters, arguments, parameter_type, argument_type, generic_names=()
):
    """``(position, argument type, parameter type)`` for each ``out``/``inout`` argument of another type.

    GLSL converts such an argument on the way in and out, but an lvalue reference binds only an object of its own
    type, so a ``float`` passed to ``out int`` does not compile. ``parameter_type`` and ``argument_type`` return
    the target spelling of a parameter or argument, or ``None`` when it is not known; unknown types are skipped,
    and so is a parameter whose type is one of the callee's ``generic_names``, such as ``T``, which a call deduces.
    ``position`` counts from 1.
    """
    found = []
    for position, (parameter, argument) in enumerate(
        zip(parameters, arguments), start=1
    ):
        if not is_output_parameter(parameter):
            continue
        if isinstance(
            getattr(parameter, "param_type", getattr(parameter, "vtype", None)),
            ArrayType,
        ):
            continue
        expected = parameter_type(parameter)
        actual = argument_type(argument)
        if expected in generic_names:
            continue
        if is_pointer_parameter(parameter) and str(actual).endswith("[]"):
            # A kernel's buffer argument is a pointer variable.
            continue
        if expected and actual and expected != actual:
            found.append((position, actual, expected))
    return found
