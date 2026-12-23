"""HLSL ``f32tof16``, ``f16tof32`` and CrossGL ``infinity()`` in Metal.

HLSL (Shader Model 5) converts each component between ``float`` and the IEEE binary16 bits held in the low 16 bits
of a ``uint``: ``f32tof16(float x)`` returns those bits with the high 16 bits zero, and ``f16tof32(uint x)`` reads
the low 16 bits and ignores the others. Both take and return vectors componentwise. MSL has no such functions, but
it has the ``half`` type itself, so a component converts through it: ``uint(as_type<ushort>(half(x)))`` and
``float(as_type<half>(ushort(u)))`` (MSL 3.2 section 6.10, ``as_type``). A vector converts through one helper per
width and direction, so its operand is evaluated once.

HLSL converts an operand of another numeric type, an ``int`` or a ``half``, to ``float`` or ``uint`` first; MSL
converts neither implicitly in these forms, so the operand is converted explicitly. CrossGL's ``infinity()`` is
positive infinity, which MSL spells with the ``INFINITY`` macro of ``<metal_limits>`` (MSL 3.2 section 6.6.1), the
spelling the generator already writes for the ``INFINITY`` constant.

:func:`metal_half_conversion_call` writes a conversion call and records the helper it needs, and
:func:`emit_metal_half_conversion_helpers` writes the helpers the program used.
"""

from __future__ import annotations

__all__ = [
    "METAL_HALF_CONVERSION_FUNCTIONS",
    "emit_metal_half_conversion_helpers",
    "metal_half_conversion_call",
    "metal_half_conversion_result_type",
    "metal_infinity_call",
]

METAL_HALF_CONVERSION_FUNCTIONS = frozenset({"f32tof16", "f16tof32"})

_COMPONENTS = "xyzw"
_NUMERIC_COMPONENTS = frozenset(
    {"float", "half", "int", "uint", "short", "ushort", "char", "uchar"}
)


def metal_infinity_call(codegen, arguments):
    """``INFINITY`` for CrossGL ``infinity()``; a call with arguments is refused, as CrossGL refuses it."""
    if arguments:
        return codegen.refuse_lowering(
            f"call to 'infinity' with {len(arguments)} arguments: infinity takes none",
            "INFINITY",
        )
    return "INFINITY"


def metal_half_conversion_call(codegen, func_name, arguments):
    """The Metal for a call to HLSL ``f32tof16``/``f16tof32``, or None when ``func_name`` is neither of them.

    A call whose operand is not a numeric scalar or vector of 2 to 4 components is refused, as HLSL refuses it.
    """
    if func_name not in METAL_HALF_CONVERSION_FUNCTIONS:
        return None
    to_half = func_name == "f32tof16"
    result_family = "uint" if to_half else "float"
    if len(arguments) != 1:
        return codegen.refuse_lowering(
            f"call to '{func_name}' with {len(arguments)} arguments: HLSL {func_name} takes one",
            f"{result_family}(0)",
        )
    argument = arguments[0]
    mapped = codegen.map_type(codegen.expression_result_type(argument))
    component = codegen.vector_component_type(mapped) if mapped else None
    width = codegen.vector_value_width(mapped) if mapped else None
    if mapped in _NUMERIC_COMPONENTS:
        component, width = mapped, 1
    if component not in _NUMERIC_COMPONENTS or width not in (1, 2, 3, 4):
        return codegen.refuse_lowering(
            f"call to '{func_name}' whose operand is not a numeric scalar or vector: HLSL {func_name} converts "
            "the components of a float or uint scalar or vector",
            f"{result_family}(0)",
        )
    operand_family = "float" if to_half else "uint"
    operand_type = operand_family if width == 1 else f"{operand_family}{width}"
    operand = codegen.generate_expression(argument)
    if component != operand_family:
        operand = f"{operand_type}({operand})"
    if width == 1:
        return _scalar_conversion(to_half, operand)
    name = f"__crossgl_{func_name}_{operand_type}"
    helpers = codegen.__dict__.setdefault("metal_half_conversion_helpers", {})
    if name not in helpers:
        helpers[name] = _helper_definition(name, to_half, width)
    return f"{name}({operand})"


def metal_half_conversion_result_type(codegen, func_name, arguments):
    """The Metal type of a half-conversion or ``infinity()`` call, or ``None`` for another name.

    The result keeps the operand's width with a ``uint`` component for ``f32tof16`` and a ``float`` one for
    ``f16tof32``; ``infinity()`` is a ``float``.
    """
    if func_name in codegen.user_function_names:
        return None
    if func_name == "infinity":
        return "float" if not arguments else None
    if func_name not in METAL_HALF_CONVERSION_FUNCTIONS or len(arguments or []) != 1:
        return None
    mapped = codegen.map_type(codegen.expression_result_type(arguments[0]))
    width = codegen.vector_value_width(mapped) if mapped else None
    family = "uint" if func_name == "f32tof16" else "float"
    return f"{family}{width}" if width else family


def emit_metal_half_conversion_helpers(codegen) -> str:
    """The ``__crossgl_f32tof16_floatN`` and ``__crossgl_f16tof32_uintN`` helpers the program calls."""
    return "".join(codegen.__dict__.get("metal_half_conversion_helpers", {}).values())


def _scalar_conversion(to_half, operand):
    if to_half:
        return f"uint(as_type<ushort>(half({operand})))"
    return f"float(as_type<half>(ushort({operand})))"


def _helper_definition(name, to_half, width):
    components = ", ".join(
        _scalar_conversion(to_half, f"v.{c}") for c in _COMPONENTS[:width]
    )
    result, parameter = (
        (f"uint{width}", f"float{width}")
        if to_half
        else (f"float{width}", f"uint{width}")
    )
    return (
        f"static inline {result} {name}({parameter} v) {{\n"
        f"    return {result}({components});\n"
        "}\n\n"
    )
