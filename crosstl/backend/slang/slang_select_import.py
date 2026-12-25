"""Slang ``select`` calls in a source that defines its own ``select``.

Slang's built-in ``select(cond, t, f)`` takes the condition first, and CrossGL's ``select(f, t, cond)`` takes it
last. Where the source defines a function named ``select`` too, the importer renames that function (``select_1``,
or the first such name the source does not use), so that a CrossGL ``select`` is always the built-in, and decides
each three-argument call by its argument types: one whose types are a source overload's parameter types calls it,
and one with a ``bool`` condition and two operands of one type calls the built-in. Any other call is refused with
:class:`SlangSelectOverloadError`, as the HLSL importer refuses such a call with ``HLSLSelectOverloadError``.
"""

import re

_SCALAR_TYPES = (
    "bool|int|uint|float|half|double|"
    "int8_t|uint8_t|int16_t|uint16_t|int64_t|uint64_t|float16_t|float64_t"
)
_VECTOR = re.compile(rf"({_SCALAR_TYPES})([1-4])?")
_GENERIC_VECTOR = re.compile(rf"vector\s*<\s*({_SCALAR_TYPES})\s*,\s*([1-4])\s*>")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# The scalar a pair of types joins to is the later one of this list (Slang User's Guide, "Implicit conversions").
_RANKS = {
    name: rank
    for rank, name in enumerate(
        ("bool", "int", "uint", "int64_t", "uint64_t", "half", "float", "double")
    )
}


class SlangSelectOverloadError(ValueError):
    """Reject a Slang select call whose argument types do not settle its overload."""

    project_diagnostic_code = "project.translate.slang-select-overload-unresolved"
    missing_capabilities = ("slang.select-overload-resolution",)

    def __init__(self, call):
        super().__init__(
            f"Cannot tell whether the Slang call {call} is the built-in select "
            "or the select the source defines"
        )
        self.reason = "select-overload-ownership-unresolved"
        self.call = call


def _operand_shape(type_name):
    """``(scalar, width)`` of a scalar or vector type, ``(type, 1)`` for any other type."""
    text = str(type_name).strip()
    match = _VECTOR.fullmatch(text) or _GENERIC_VECTOR.fullmatch(text)
    if match is None:
        return text, 1
    return match.group(1), int(match.group(2) or 1)


def user_select_signatures(functions):
    """The parameter shapes of each function named ``select`` the source defines."""
    return {
        tuple(
            _operand_shape(getattr(param, "vtype", None))
            for param in getattr(func, "params", None) or []
        )
        for func in functions
        if getattr(func, "name", None) == "select"
    }


def _source_names(node, names, seen):
    if isinstance(node, str):
        if _IDENTIFIER.fullmatch(node):
            names.add(node)
        return
    if id(node) in seen:
        return
    if isinstance(node, (list, tuple, set, frozenset)):
        seen.add(id(node))
        for item in node:
            _source_names(item, names, seen)
    elif isinstance(node, dict):
        seen.add(id(node))
        for item in node.values():
            _source_names(item, names, seen)
    elif hasattr(node, "__dict__"):
        seen.add(id(node))
        for item in vars(node).values():
            _source_names(item, names, seen)


def renamed_user_select(ast, used_names):
    """``select_<n>`` for the smallest ``n`` naming nothing in ``ast`` or ``used_names``."""
    names = set(used_names)
    _source_names(ast, names, set())
    index = 1
    while f"select_{index}" in names:
        index += 1
    return f"select_{index}"


def select_call_is_builtin(converter, expr, call):
    """Whether a three-argument ``select`` call in a source defining ``select`` calls the built-in.

    ``call`` is the call as written, for the refusal. A call whose argument types are not all known is refused.
    """
    typed = [converter.matrix_value_type(arg) for arg in expr.args]
    if any(value is None or value[1] for value in typed):
        raise SlangSelectOverloadError(call)
    shapes = tuple(_operand_shape(value[0]) for value in typed)
    if shapes in converter.user_select_signatures:
        return False
    condition, true_shape, false_shape = shapes
    if (
        condition[0] == "bool"
        and true_shape == false_shape
        and condition[1] in (1, true_shape[1])
    ):
        return True
    raise SlangSelectOverloadError(call)


def converted_select_arms(converter, arguments, rendered):
    """The rendered ``cond, t, f`` of a built-in ``select``, with both values in the type Slang joins them to.

    Slang gives ``select(c, 1, 2.5)`` the type ``float``; CrossGL's ``select`` takes two values of one type.
    """
    condition, *values = rendered
    typed = [converter.matrix_value_type(argument) for argument in arguments[1:]]
    if any(value is None or value[1] for value in typed):
        return rendered
    shapes = [_operand_shape(value[0]) for value in typed]
    if shapes[0] == shapes[1] or any(scalar not in _RANKS for scalar, _ in shapes):
        return rendered
    scalar = max((scalar for scalar, _ in shapes), key=_RANKS.get)
    width = max(width for _, width in shapes)
    wanted = converter.map_type(scalar if width == 1 else f"{scalar}{width}")
    return [
        condition,
        *(
            value if shape == (scalar, width) else f"{wanted}({value})"
            for shape, value in zip(shapes, values)
        ),
    ]
