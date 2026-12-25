"""Arguments of different types for one generic parameter: ``pick(1, 2.5)`` of ``T pick<T>(T a, T b)`` is ``pick<float>``.

Slang joins the types of all arguments a parameter ``T`` receives and converts each argument to the result
(Slang User's Guide, "Implicit conversions"). CrossGL deduces ``T`` from the first argument, so the importer writes
the conversions out.
"""

from __future__ import annotations

from .slang_object_nodes import generic_parameters_of
from .slang_type_names import vector_parts

__all__ = ["generic_joins", "joined_type", "user_function_call"]

# A pair of scalars joins to the later one.
_RANKS = {
    name: rank
    for rank, name in enumerate(
        (
            *("bool", "int8_t", "uint8_t", "int16_t", "uint16_t", "int", "uint"),
            *("int64_t", "uint64_t", "half", "float", "double"),
        )
    )
}
_SPELLINGS = {
    "int32_t": "int",
    "uint32_t": "uint",
    "float16_t": "half",
    "float32_t": "float",
    "float64_t": "double",
}


def _shape(name):
    parts = vector_parts(str(name))
    scalar, size = parts if parts else (str(name), "")
    return scalar if scalar in _RANKS else _SPELLINGS.get(scalar), str(size)


def joined_type(types):
    """The type of numbers and vectors all of ``types`` convert to, ``None`` when there is none or they agree."""
    shapes = {_shape(item) for item in types}
    sizes = {size for _, size in shapes if size}
    if len(shapes) < 2 or len(sizes) > 1:
        return None
    if any(scalar not in _RANKS for scalar, _ in shapes):
        return None
    scalar = max((scalar for scalar, _ in shapes), key=_RANKS.__getitem__)
    size = sizes.pop() if sizes else ""
    if not size:
        return scalar
    return f"{scalar}{size}" if size.isdigit() else f"vector<{scalar}, {size}>"


def generic_joins(functions):
    """``{function: [the positions one type parameter takes, ...]}`` for the parameters more than one argument decides."""
    found, seen = {}, set()
    for function in functions:
        name = function.name
        joins = []
        for item in generic_parameters_of(function):
            places = [
                index
                for index, parameter in enumerate(function.params)
                if str(parameter.vtype) == item.name
                and not getattr(parameter, "array_sizes", None)
                and not {"out", "inout"} & set(parameter.qualifiers or [])
            ]
            if len(places) > 1:
                joins.append(places)
        if name in seen and found.get(name, []) != joins:
            # Overloads differ: which one a call means is not known here.
            found.pop(name, None)
        elif joins:
            found[name] = joins
        seen.add(name)
    return found


def _converted(converter, name, arguments, rendered):
    """The rendered arguments of a call of the function ``name``, converted where one type parameter gets several types."""
    made = list(rendered)
    for places in converter.generic_joins.get(name, ()):
        places = [index for index in places if index < len(arguments)]
        typed = [converter.matrix_value_type(arguments[index]) for index in places]
        if any(value is None or value[1] for value in typed):
            continue
        wanted = joined_type(value[0] for value in typed)
        if wanted is None:
            continue
        for index, value in zip(places, typed):
            if _shape(value[0]) != _shape(wanted):
                made[index] = f"{converter.map_type(wanted)}({made[index]})"
    return made


def user_function_call(converter, call, rendered):
    """The call of a function the source defines, with its arguments converted."""
    arguments = _converted(converter, call.name, call.args, rendered)
    return f"{converter.format_function_name(call.name)}({', '.join(arguments)})"
