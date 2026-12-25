"""Mojo's ``//`` and ``%`` in CrossGL.

Mojo rounds a quotient towards negative infinity and gives a remainder the sign of the divisor, on integers and on
floating-point values (``SIMD.__floordiv__`` and ``__mod__``, ``stdlib/std/builtin/simd.mojo`` of Mojo 1.2)::

    -7 // 2 == -4     -7 % 2 == 1     7.5 // 2.0 == 3.0

CrossGL divides integers as C does, truncating the quotient, and floating-point values without rounding it (GLSL 4.60
section 5.9). The two agree on operands that are not negative, so the operators stay ``/`` and ``%`` where neither
operand can be: unsigned types, literals, MAX's index values, a ``range`` variable that counts up from such a value,
and sums, products and quotients of these. For other operands the importer writes

- ``a >> k`` and ``a & (d - 1)`` for a literal divisor ``d`` of ``2 ** k``;
- the C quotient and remainder, corrected where the remainder is not zero and its sign is not the divisor's;
- ``floor(a / b)`` and ``a - b * floor(a / b)`` for floating-point operands.

A form that reads an operand twice is refused when the operand calls a function. An index value is an ``Int`` in Mojo
and unsigned in CrossGL, so a difference of index values, which may be negative, is converted to ``int`` first. Mojo gives 0 for an integer
divisor of zero, which CrossGL leaves undefined as its targets do.
"""

from __future__ import annotations

from .mojo_math_functions import floor_quotient, floor_remainder
from .mojo_value_types import (
    INDEX_VALUES,
    SIGNED_SCALARS,
    is_pure_value,
    scalar_and_width,
    vector_type,
)

__all__ = ["floor_division", "floor_division_assignment", "non_negative_names"]

_OPERATORS = {"//": floor_quotient, "%": floor_remainder}
# Conversions that keep the sign of an operand of the 32-bit range.
_SIGNED_TARGETS = {"Int", "Int32", "Int64"}
_MONOTONIC = {"+", "*", "//", "%", ">>", "<<"}
_SAFE_UPDATES = {"+=", "*=", "//=", "%=", ">>=", "&="}


def _walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
        elif hasattr(node, "__dict__"):
            yield node
            stack.extend(vars(node).values())


def _is_range_from_zero(converter, node, names):
    """Whether ``node`` is ``range(...)`` whose values are never negative."""
    arguments = getattr(node, "args", None) or []
    if getattr(node, "name", None) != "range" or not arguments:
        return False
    if len(arguments) == 1:
        return True
    step = converter.compile_time_integer(arguments[2]) if len(arguments) > 2 else 1
    return (
        step is not None
        and step > 0
        and is_non_negative(converter, arguments[0], names)
    )


def non_negative_names(converter, function) -> frozenset:
    """The integer locals of ``function`` that are never negative, judged from every value it gives them."""
    mutable = {
        name
        for name, declared in converter.program_functions.items()
        if any(
            getattr(parameter, "parameter_convention", None) not in {None, "", "var"}
            for parameter in declared.params or []
        )
    }
    values, unknown = {}, set()
    parameters = {parameter.name for parameter in function.params or []}
    for node in _walk(function.body or []):
        kind = type(node).__name__
        if kind == "VariableDeclarationNode":
            if isinstance(node.name, str):
                values.setdefault(node.name, []).append(node.initial_value)
            else:
                unknown.update(
                    getattr(part, "name", None) for part in node.name.elements
                )
        elif kind == "AssignmentNode":
            name = getattr(node.left, "name", None)
            if name is None:
                continue
            values.setdefault(name, []).append(node.right)
            if node.operator != "=" and node.operator not in _SAFE_UPDATES:
                unknown.add(name)
        elif kind == "RangeForNode" and isinstance(node.name, str):
            values.setdefault(node.name, []).append(node.iterable)
        elif kind == "FunctionCallNode" and node.name in mutable:
            unknown.update(
                getattr(argument, "name", None) for argument in node.args or []
            )
        elif kind == "FunctionNode":
            # A nested function's names shadow these.
            unknown.update(values)
    # Start from every candidate and drop those a value contradicts, until none is left to drop.
    names = {
        name
        for name, given in values.items()
        if name not in unknown and name not in parameters and None not in given
    }
    while True:
        kept = {
            name
            for name in names
            if all(
                _is_range_from_zero(converter, value, names)
                or is_non_negative(converter, value, names)
                for value in values[name]
            )
        }
        if kept == names:
            return frozenset(names)
        names = kept


def is_non_negative(converter, node, names) -> bool:
    """Whether the integer expression ``node`` is never negative, given the locals ``names`` that are not."""
    value = converter.compile_time_integer(node)
    if value is not None:
        return value >= 0
    kind = type(node).__name__
    if kind == "VariableNode":
        return node.name in names or converter.library_value(node) is not None
    if kind == "MemberAccessNode":
        return (
            getattr(node.object, "name", None) in INDEX_VALUES
            or converter.library_value(node) is not None
        )
    if kind == "BinaryOpNode":
        sides = [
            is_non_negative(converter, side, names) for side in (node.left, node.right)
        ]
        if node.op == "&":
            return any(sides)
        if node.op == "%":
            # The remainder has the divisor's sign.
            return sides[1]
        return node.op in _MONOTONIC and all(sides)
    if kind == "CastNode":
        return node.target_type in _SIGNED_TARGETS and is_non_negative(
            converter, node.expression, names
        )
    if kind in {"FunctionCallNode", "VectorConstructorNode"}:
        name = node.name if kind == "FunctionCallNode" else node.type_name
        if converter.is_user_defined_function(name):
            return False
        arguments = node.args or []
        if name in {*_SIGNED_TARGETS, "min"}:
            return bool(arguments) and all(
                is_non_negative(converter, argument, names) for argument in arguments
            )
        if name == "max":
            return any(
                is_non_negative(converter, argument, names) for argument in arguments
            )
        return name in {"lane_id", "warp_id", "abs", "len"}
    return False


def _subtracts_index_values(node):
    """Whether ``node`` takes a difference of MAX's index values, which CrossGL computes unsigned."""
    nodes = list(_walk([node]))
    return any(
        type(part).__name__ == "BinaryOpNode" and part.op == "-" for part in nodes
    ) and any(
        getattr(part, "name", None)
        in {*INDEX_VALUES, "WARP_SIZE", "lane_id", "warp_id"}
        for part in nodes
    )


def _divide(converter, operator, left, right):
    """The CrossGL text of ``left operator right``, or ``None`` to write CrossGL's own operator."""
    types = [converter.expression_type(left), converter.expression_type(right)]
    typed = [kind for kind in types if kind not in {"int literal", "float literal"}]
    shapes = [scalar_and_width(kind) for kind in typed or types]
    if None in shapes or len({shape[0] for shape in shapes}) != 1:
        return None
    scalar, width = max(shapes, key=lambda shape: shape[1])
    names = converter.non_negative_locals
    texts = [converter.generate_nested_expression(side) for side in (left, right)]
    if scalar == "uint" and _subtracts_index_values(left):
        scalar, texts = "int", [f"int({text})" for text in texts]
    elif scalar in SIGNED_SCALARS:
        if all(is_non_negative(converter, side, names) for side in (left, right)):
            return None
    elif scalar not in {"half", "float", "double"}:
        return None
    divisor = converter.compile_time_integer(right)
    if (
        scalar in SIGNED_SCALARS
        and divisor
        and divisor > 0
        and not divisor & (divisor - 1)
    ):
        if operator == "//":
            return f"({texts[0]} >> {divisor.bit_length() - 1})"
        return f"({texts[0]} & {divisor - 1})"
    if not is_pure_value(right) or not is_pure_value(left):
        if scalar in SIGNED_SCALARS or operator == "%":
            return converter.refuse_import(
                f"the Mojo operator '{operator}' on operands that may be negative reads each of them more than once "
                "in CrossGL, and one of them calls a function",
                placeholder="0",
            )
    if width > 1:
        kind = vector_type(scalar, width)
        texts = [
            text if (scalar_and_width(given) or ("", 1))[1] > 1 else f"{kind}({text})"
            for text, given in zip(texts, types)
        ]
    return _OPERATORS[operator](*texts, scalar, width)


def floor_division(converter, node):
    """The CrossGL text of the ``//`` or ``%`` expression ``node``, or ``None`` when CrossGL's operator is the same."""
    if node.op not in _OPERATORS or not converter.pointer_kernel_program:
        return None
    return _divide(converter, node.op, node.left, node.right)


def floor_division_assignment(converter, node):
    """``a = a // b`` for ``a //= b``, and likewise for ``%=``, or ``None`` when CrossGL's operator is the same."""
    operator = str(getattr(node, "operator", "=")).removesuffix("=")
    if operator not in _OPERATORS or not converter.pointer_kernel_program:
        return None
    text = _divide(converter, operator, node.left, node.right)
    if text is None:
        return None
    if not is_pure_value(node.left):
        return converter.refuse_import(
            f"the Mojo assignment '{operator}=' to a place that a function call selects reads that place twice in "
            "CrossGL",
            placeholder="",
        )
    return f"{converter.generate_expression(node.left)} = {text}"
