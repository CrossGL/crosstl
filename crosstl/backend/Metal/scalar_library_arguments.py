"""The conversion of a scalar argument beside a vector in calls of Metal library functions.

``min(c, n)`` with a ``half3 c`` and a ``float n`` calls ``half3 min(half3, half3)``: a vector converts to no other
vector type, so the vector argument selects the overload, and the scalar converts to the vector's element type
before it fills the vector (MSL 4.1, sections 2.2.3 and 6.5). CrossGL's functions of the same name compare or
combine the values they are given, so a target would use ``n`` at its own precision. The import writes the
conversion down, ``min(c, float16(n))``, wherever it can change the value.

``max(b, 1e-6f)`` with a ``bfloat b`` calls ``float max(float, float)``: the library has no ``bfloat`` overload of
these functions, and a ``float`` converts to a ``bfloat`` only explicitly. That conversion is written down as well.

Few functions of the other languages take a number beside a vector. For those that do not, such as ``fma(s, v, v)`` and
``atan2(v, 1.0)``, :func:`widen_scalar_library_arguments` writes the vector that Metal makes of the number.
"""

from __future__ import annotations

import struct
from copy import copy
from typing import Any

from .library_overloads import (
    LIBRARY_OVERLOAD_NAMES,
    library_parameter_lists,
    library_type_spelling,
)
from .MetalAst import FunctionCallNode, VectorConstructorNode

__all__ = ["convert_scalar_library_arguments", "widen_scalar_library_arguments"]

# The calls with a number beside vectors that every target writes: the functions, and the places of the numbers.
_WITH_NUMBERS = {
    "max": (0, 1),
    "min": (0, 1),
    "fmax": (0, 1),
    "fmin": (0, 1),
    "fmod": (0, 1),
    "pow": (0, 1),
    "clamp": (1, 2),
    "mix": (0, 1, 2),
    "smoothstep": (0, 1, 2),
    "step": (0,),
}

_INTEGER_BITS = {
    "char": 8,
    "uchar": 8,
    "short": 16,
    "ushort": 16,
    "int": 32,
    "uint": 32,
    "long": 64,
    "ulong": 64,
}
_SIGNED = frozenset({"char", "short", "int", "long"})
# Each floating type's significant bits, which hold every integer of at most that many, and the types that hold all of
# its values.
_FLOATS = {
    "half": (11, ("float", "double")),
    "bfloat": (8, ("float", "double")),
    "float": (24, ("double",)),
    "double": (53, ()),
}


def _keeps_every_value(source: str, element: str) -> bool:
    """Whether converting a ``source`` to ``element`` changes no value, or every target converts it without help."""
    if source == element or "bool" in (source, element):
        return True
    if source in _FLOATS:
        return element in _FLOATS[source][1]
    source_bits = _INTEGER_BITS[source] - (source in _SIGNED)
    if element in _FLOATS:
        # Every target computes with ``float`` when an integer meets a ``float`` vector.
        return element in ("float", "double") or source_bits <= _FLOATS[element][0]
    if source in _SIGNED and element not in _SIGNED:
        return False
    return source_bits <= _INTEGER_BITS[element] - (element in _SIGNED)


def _literal_value(argument: Any) -> int | float | None:
    """The value of a numeric literal, also a negated one."""
    if getattr(argument, "op", None) == "-" and hasattr(argument, "operand"):
        value = _literal_value(argument.operand)
        return None if value is None else -value
    text = str(argument) if isinstance(argument, (str, int, float)) else ""
    if not text[:1].isdigit() and text[:1] != ".":
        return None
    try:
        return int(text.rstrip("uUlL"), 0)
    except ValueError:
        pass
    try:
        return float(text.rstrip("fFhH"))
    except ValueError:
        return None


def _holds(element: str, value: int | float) -> bool:
    """Whether ``element`` represents ``value`` exactly."""
    if element in _INTEGER_BITS:
        if not isinstance(value, int):
            return False
        bits = _INTEGER_BITS[element] - (element in _SIGNED)
        return (-(1 << bits) if element in _SIGNED else 0) <= value < 1 << bits
    if element != "half":
        return element != "bfloat" or value in (0, 1)
    try:
        return struct.unpack("e", struct.pack("e", value))[0] == value
    except (OverflowError, struct.error):
        return False


def _selected_parameters(name, types):
    """The only parameter list of ``name`` whose vector parameters are the vector arguments' types, or ``None``."""
    matching = [
        parameters
        for parameters in library_parameter_lists(name)
        if len(parameters) == len(types)
        and all(
            width == 1 or parameter == library_type_spelling(element, width)
            for parameter, (element, width) in zip(parameters, types)
        )
    ]
    return matching[0] if len(matching) == 1 else None


def _convert_bfloats_to_float(converter, name, expr, types, arguments) -> None:
    """Convert the ``bfloat`` arguments of a call whose other arguments select the library's ``float`` overload.

    CrossGL's ``exp(b)`` is a ``bfloat16``, so the result of a call is converted too.
    """
    elements = {element for element, _width in types}
    if elements != {"bfloat", "float"} or types[0][1] != 1:
        return
    if ("float",) * len(types) not in library_parameter_lists(name):
        return
    for index, (element, _width) in enumerate(types):
        if element == "bfloat" or isinstance(expr.args[index], FunctionCallNode):
            arguments[index] = f"{converter.map_type('float')}({arguments[index]})"


def _argument_types(converter, arguments):
    """``(element type, width)`` of each argument in the library's spelling, or ``None`` if one is unknown."""
    types = []
    for argument in arguments:
        metal_type = converter.expression_metal_type(argument)
        if metal_type is None:
            return None
        element, width = converter.metal_small_vector_type_parts(metal_type) or (
            converter.normalized_metal_type(converter.resolve_type_alias(metal_type)),
            1,
        )
        element = library_type_spelling(element, 1)
        if element is None:
            return None
        types.append((element, width))
    return types


def widen_scalar_library_arguments(converter: Any, name: str | None, expr: Any) -> Any:
    """``expr``, a call of the library function ``name``, with a vector for each number that Metal makes one of."""
    arguments = getattr(expr, "args", None) or []
    if name not in LIBRARY_OVERLOAD_NAMES or len(arguments) < 2:
        return expr
    types = _argument_types(converter, arguments)
    if types is None or len({width for _element, width in types}) == 1:
        return expr
    parameters = _selected_parameters(name, types)
    if parameters is None:
        return expr
    widened = [
        (
            VectorConstructorNode(parameter, [argument])
            if width == 1
            and parameter[-1:].isdigit()
            and index not in _WITH_NUMBERS.get(name, ())
            else argument
        )
        for index, (argument, (_element, width), parameter) in enumerate(
            zip(arguments, types, parameters)
        )
    ]
    if all(new is old for new, old in zip(widened, arguments)):
        return expr
    call = copy(expr)
    call.args = widened
    return call


def convert_scalar_library_arguments(
    converter: Any, name: str | None, expr: Any, arguments: list[str]
) -> None:
    """Convert ``arguments``, the CrossGL of a call of the library function ``name``, where Metal converts them."""
    if name not in LIBRARY_OVERLOAD_NAMES or len(arguments) < 2:
        return
    types = _argument_types(converter, expr.args)
    if types is None:
        return
    if len({width for _element, width in types}) == 1:
        _convert_bfloats_to_float(converter, name, expr, types, arguments)
        return
    parameters = _selected_parameters(name, types)
    if parameters is None:
        return
    for index, ((source, width), parameter) in enumerate(zip(types, parameters)):
        element = parameter.rstrip("0123456789")
        if width != 1 or library_type_spelling(element, 1) is None:
            continue
        value = _literal_value(expr.args[index])
        if _keeps_every_value(source, element) or (
            value is not None and _holds(element, value)
        ):
            continue
        arguments[index] = f"{converter.map_type(element)}({arguments[index]})"
