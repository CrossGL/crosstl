"""CrossGL forms of the CUDA and HIP functions that convert, reinterpret, split and join values.

- ``__float2int_rn``, ``__double2ull_rz`` and the other conversions to an integer round in the direction their name
  gives and convert the result; ``__float_as_uint`` and its kind keep the bits (CUDA Math API, "Type Casting
  Intrinsics").
- ``__float2half``, ``__floats2half2_rn``, ``__low2half``, ``__lows2half2`` and the others of ``cuda_fp16.h`` convert
  half values and take pairs of them apart ("Half Precision Conversion And Data Movement").
"""

from __future__ import annotations

__all__ = ["format_conversion_call", "format_half_conversion_call"]

_REINTERPRETATIONS = {
    "__double_as_longlong": "doubleBitsToLong",
    "__float_as_int": "floatBitsToInt",
    "__float_as_uint": "floatBitsToUint",
    "__int_as_float": "intBitsToFloat",
    "__longlong_as_double": "longBitsToDouble",
    "__uint_as_float": "uintBitsToFloat",
}
_ROUNDINGS = {"rd": "floor", "rn": "roundEven", "ru": "ceil", "rz": None}
_INTEGER_CONVERSIONS = {
    f"__{source}2{integer}_{mode}": (spelled, function)
    for source in ("float", "double")
    for integer, spelled in (
        ("int", "i32"),
        ("uint", "u32"),
        ("ll", "i64"),
        ("ull", "u64"),
    )
    for mode, function in _ROUNDINGS.items()
}
_HALF_CONVERSIONS = frozenset({"__float2half", "__float2half_rn"})
# Name -> operand count, and the operand and the lane that each lane of the result is.
_HALF_PAIRS = {
    "__float22half2_rn": (1, ((0, "x"), (0, "y"))),
    "__low2half2": (1, ((0, "x"), (0, "x"))),
    "__high2half2": (1, ((0, "y"), (0, "y"))),
    "__lows2half2": (2, ((0, "x"), (1, "x"))),
    "__highs2half2": (2, ((0, "y"), (1, "y"))),
    "__lowhigh2highlow": (1, ((0, "y"), (0, "x"))),
}
_HALF_LANES = {
    "__low2half": ("x", "{}"),
    "__high2half": ("y", "{}"),
    "__low2float": ("x", "f32({})"),
    "__high2float": ("y", "f32({})"),
}


def format_conversion_call(name, args):
    """The CrossGL text of a conversion or reinterpretation, or ``None`` when ``name`` is not one."""
    name = _bare(name)
    if len(args) != 1:
        return None
    if name in _REINTERPRETATIONS:
        return f"{_REINTERPRETATIONS[name]}({args[0]})"
    if name not in _INTEGER_CONVERSIONS:
        return None
    integer, function = _INTEGER_CONVERSIONS[name]
    value = args[0] if function is None else f"{function}({args[0]})"
    return f"{integer}({value})"


def format_half_conversion_call(converter, name, args):
    """The CrossGL text of a conversion or movement of half values, or ``None`` when ``name`` is not one."""
    name = _bare(name)

    def pair(values, element="f16"):
        return converter.format_vector_constructor("vec2", values, element)

    def lane(operand, component):
        return converter.format_vector_component_access(args[operand], component)

    if len(args) == 1:
        if name == "__half2float":
            return f"f32({args[0]})"
        if name in _HALF_CONVERSIONS:
            return f"f16({args[0]})"
        if name in {"__float2half2_rn", "__half2half2"}:
            return pair([args[0], args[0]])
        if name == "__half22float2":
            return pair([lane(0, "x"), lane(0, "y")], "f32")
        if name in _HALF_LANES:
            component, form = _HALF_LANES[name]
            return form.format(lane(0, component))
    if name in {"__floats2half2_rn", "__halves2half2"} and len(args) == 2:
        return pair(args)
    if name in _HALF_PAIRS and _HALF_PAIRS[name][0] == len(args):
        return pair([lane(*source) for source in _HALF_PAIRS[name][1]])
    return None


def _bare(name):
    return name.removeprefix("::") if isinstance(name, str) else name
