"""The methods of Mojo's ``SIMD`` values in CrossGL.

A ``Scalar`` is a ``SIMD`` of one lane, so ``x.cast[DType.int32]()`` or ``x.lt(y)`` applies to both. CrossGL writes a
scalar comparison as an operator and a vector one as GLSL's componentwise function (GLSL 4.60 section 8.7):

- ``cast[T]()`` converts each lane;
- ``lt``, ``le``, ``gt``, ``ge``, ``eq`` and ``ne`` compare lane by lane and give ``Bool`` lanes;
- ``reduce_and()`` and ``reduce_or()`` of ``Bool`` lanes are ``all`` and ``any``; ``reduce_add``, ``reduce_mul``,
  ``reduce_min``, ``reduce_max`` and the bitwise forms combine the lanes from the first to the last;
- ``mask.select(a, b)`` takes each lane of ``a`` or ``b``;
- ``a.join(b)`` holds the lanes of ``a`` and then those of ``b``, and ``v.slice[2, offset=1]()`` two lanes of ``v``;
- ``v.shuffle[3, 2, 1, 0]()`` holds the lanes its literal numbers name, as the swizzle ``v.wzyx`` does;
- ``a.fma(b, c)`` is ``fma(a, b, c)``, and ``v.clamp(lo, hi)`` is ``clamp(v, lo, hi)``.

A method of a structure of the program, or of a value whose type is not known, is not one of these.
"""

from __future__ import annotations

from .mojo_value_types import FLOAT_SCALARS, scalar_and_width, vector_type

__all__ = ["SIMD_RULES", "bool_vector_not", "whole_vector_comparison"]

_COMPARISONS = {
    "lt": ("<", "lessThan"),
    "le": ("<=", "lessThanEqual"),
    "gt": (">", "greaterThan"),
    "ge": (">=", "greaterThanEqual"),
    "eq": ("==", "equal"),
    "ne": ("!=", "notEqual"),
}


def _receiver(converter, call):
    """``(text, scalar, width)`` of the SIMD value the method is called on, else ``None``."""
    shape = scalar_and_width(converter.expression_type(call.receiver))
    if shape is None:
        return None
    return (converter.generate_expression(call.receiver), *shape)


def _same_width(converter, node, scalar, width):
    """``node`` as an operand of ``width`` lanes: Mojo splats a scalar one."""
    text = converter.generate_expression(node)
    shape = scalar_and_width(converter.expression_type(node))
    if width > 1 and shape is not None and shape[1] == 1:
        return f"{vector_type(scalar, width)}({text})"
    return text


def _cast(converter, call):
    value = _receiver(converter, call)
    if value is None:
        return None
    text, scalar, width = value
    target = converter.compile_time_dtype(call.parameter(0, "target"))
    kind = vector_type(target, width) if target else None
    if kind is None:
        return converter.refuse_library_call(
            call, f"CrossGL has no type for {width} lanes of its target"
        )
    return (text if target == scalar else f"{kind}({text})"), kind


def compare(method, left, right, width):
    operator, function = _COMPARISONS[method]
    return (
        f"{function}({left}, {right})" if width > 1 else f"({left} {operator} {right})"
    )


def _compare(method):
    def rule(converter, call):
        value = _receiver(converter, call)
        if value is None or not call.arguments:
            return None
        text, scalar, width = value
        right = _same_width(converter, call.arguments[0], scalar, width)
        return compare(method, text, right, width), vector_type("bool", width)

    return rule


_REDUCTIONS = {
    "reduce_add": "({} + {})",
    "reduce_mul": "({} * {})",
    "reduce_and": "({} & {})",
    "reduce_or": "({} | {})",
    "reduce_min": "min({}, {})",
    "reduce_max": "max({}, {})",
}


def _reduce(method):
    def rule(converter, call):
        value = _receiver(converter, call)
        if value is None:
            return None
        text, scalar, width = value
        if call.parameters or call.named_parameters:
            return converter.refuse_library_call(
                call, "it reduces to more than one lane"
            )
        if width == 1:
            return text, scalar
        if scalar == "bool":
            function = {"reduce_and": "all", "reduce_or": "any"}.get(method)
            if function is None:
                return converter.refuse_library_call(call, "its lanes are Bool")
            return f"{function}({text})", "bool"
        if not converter.repeatable(call.receiver):
            return converter.refuse_library_call(
                call,
                "its CrossGL form reads the vector once per component, and the vector is the result of a call",
            )
        result = f"{text}.x"
        for component in "yzw"[: width - 1]:
            result = _REDUCTIONS[method].format(result, f"{text}.{component}")
        return result, scalar

    return rule


def _select(converter, call):
    value = _receiver(converter, call)
    if value is None or value[1] != "bool" or len(call.arguments) != 2:
        return None
    text, _, width = value
    kinds = [converter.expression_type(node) for node in call.arguments]
    typed = [kind for kind in kinds if kind not in {"int literal", "float literal"}]
    shape = scalar_and_width((typed or kinds)[0])
    if shape is None:
        return converter.refuse_library_call(
            call, "the type of its operands is not known"
        )
    kind = vector_type(shape[0], width)
    chosen, other = (
        _same_width(converter, node, shape[0], width) for node in call.arguments
    )
    if width == 1:
        return f"({text} ? {chosen} : {other})", kind
    return f"mix({other}, {chosen}, {text})", kind


def _fused(converter, call):
    value = _receiver(converter, call)
    if value is None or value[1] not in FLOAT_SCALARS or len(call.arguments) != 2:
        return None
    text, scalar, width = value
    operands = [_same_width(converter, node, scalar, width) for node in call.arguments]
    return f"fma({', '.join([text, *operands])})", vector_type(scalar, width)


def _clamp(converter, call):
    value = _receiver(converter, call)
    if value is None or len(call.arguments) != 2:
        return None
    text, scalar, width = value
    operands = [_same_width(converter, node, scalar, width) for node in call.arguments]
    return f"clamp({', '.join([text, *operands])})", vector_type(scalar, width)


def _join(converter, call):
    value = _receiver(converter, call)
    if value is None or len(call.arguments) != 1:
        return None
    text, scalar, width = value
    other = scalar_and_width(converter.expression_type(call.arguments[0]))
    kind = vector_type(scalar, width + other[1]) if other else None
    if kind is None or other[0] != scalar:
        return converter.refuse_library_call(
            call, "CrossGL has no vector that holds the lanes of both"
        )
    return f"{kind}({text}, {converter.generate_expression(call.arguments[0])})", kind


def _slice(converter, call):
    value = _receiver(converter, call)
    if value is None or call.arguments:
        return None
    text, scalar, width = value
    count = converter.compile_time_integer(call.parameter(0, "output_width"))
    offset = call.named_parameters.get("offset")
    first = 0 if offset is None else converter.compile_time_integer(offset)
    if count is None or first is None or not 0 < count <= count + first <= width:
        return converter.refuse_library_call(
            call, "it does not name lanes of the vector by literal numbers"
        )
    return f"{text}.{'xyzw'[first : first + count]}", vector_type(scalar, count)


def _shuffle(converter, call):
    value = _receiver(converter, call)
    if value is None:
        return None
    text, scalar, width = value
    if call.arguments or call.named_arguments:
        return converter.refuse_library_call(call, "it takes lanes of two vectors")
    lanes = [converter.compile_time_integer(node) for node in call.parameters]
    if width < 2:
        return converter.refuse_library_call(call, "its value is a scalar")
    if call.named_parameters or not lanes or None in lanes:
        return converter.refuse_library_call(
            call, "it does not name lanes of the vector by literal numbers"
        )
    if len(lanes) > 4:
        return converter.refuse_library_call(
            call, f"CrossGL has no vector of {len(lanes)} lanes"
        )
    outside = [lane for lane in lanes if not 0 <= lane < width]
    if outside:
        return converter.refuse_library_call(
            call, f"lane {outside[0]} is outside a vector of {width} lanes"
        )
    swizzle = "".join("xyzw"[lane] for lane in lanes)
    return f"{text}.{swizzle}", vector_type(scalar, len(lanes))


def bool_vector_not(converter, node):
    """``~mask`` of ``Bool`` lanes, which inverts each; ``None`` for a ``~`` of anything else."""
    shape = scalar_and_width(converter.expression_type(node.operand))
    if node.op != "~" or shape is None or shape[0] != "bool":
        return None
    text = converter.generate_expression(node.operand)
    return f"(!{text})" if shape[1] == 1 else f"not({text})"


def whole_vector_comparison(converter, node):
    """``a == b`` or ``a != b`` of vectors, which Mojo answers with one ``Bool``; ``None`` for other operations."""
    if node.op not in {"==", "!="}:
        return None
    left, right = (
        scalar_and_width(converter.expression_type(side))
        for side in (node.left, node.right)
    )
    if left is None or right is None or max(left[1], right[1]) == 1:
        return None
    scalar, width = left if left[1] > 1 else right
    operands = [
        _same_width(converter, side, scalar, width) for side in (node.left, node.right)
    ]
    if node.op == "==":
        return f"all(equal({operands[0]}, {operands[1]}))"
    return f"any(notEqual({operands[0]}, {operands[1]}))"


SIMD_RULES = {
    ".cast": _cast,
    ".clamp": _clamp,
    ".fma": _fused,
    ".join": _join,
    ".select": _select,
    ".shuffle": _shuffle,
    ".slice": _slice,
    **{f".{name}": _compare(name) for name in _COMPARISONS},
    **{f".{name}": _reduce(name) for name in _REDUCTIONS},
}
