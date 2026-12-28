"""CrossGL debug printing on rust-gpu: spirv-std's ``debug_printf!`` macro.

CrossGL ``printf(format, values...)`` (GL_EXT_debug_printf ``debugPrintfEXT``) is ``spirv_std::debug_printf!``,
which writes the same ``NonSemantic.DebugPrintf`` instruction with SPIR-V inline assembly. The macro checks each value
against its conversion at compile time (spirv-std ``macros/src/debug_printf.rs``): ``%d`` and ``%i`` take an ``i32``,
``%u``, ``%x``, ``%X`` and ``%o`` a ``u32``, ``%lu``, ``%lx`` and ``%ul`` a ``u64``, the floating-point conversions an
``f32``, and ``%v<N><conversion>`` a glam vector of ``N`` of them. A width or a precision must start with a digit;
the macro accepts no flags.

An integer value of the other signedness converts with ``as``, which keeps the bits the validation layers print, as
a C ``printf`` would read them. Any other mismatch, a format that is not a string literal, and a conversion the macro
does not know, are refused.
"""

from __future__ import annotations

import re

from .spirv_debug_printf import DEBUG_PRINTF_FUNCTIONS, decode_format_literal

__all__ = ["add_rust_debug_printf_feature", "generate_rust_debug_printf_call"]

_FLOAT_CONVERSIONS = frozenset("aAeEfFgG")
# A conversion as the macro parses it: digits, then a fraction only after digits, an optional ``v<N>``, the type.
_CONVERSION = re.compile(r"%(?:%|(\d+(?:\.\d*)?)?(v[234])?(lu|lx|ul|.)?)", re.DOTALL)
# Rust type of a conversion -> CrossGL scalar types that print as it unchanged, and those that convert with ``as``.
_SCALARS = {
    "i32": ({"int", "i32"}, {"uint", "u32"}),
    "u32": ({"uint", "u32"}, {"int", "i32"}),
    "u64": (
        {"uint64_t", "u64", "ulong", "uint64"},
        {"int64_t", "i64", "long", "int64"},
    ),
    "f32": ({"float", "f32"}, set()),
}
_VECTOR_COMPONENTS = {"i32": "int", "u32": "uint", "f32": "float"}
_GLAM_VECTORS = {"int": "IVec", "uint": "UVec", "float": "Vec"}


def _conversion_type(conversion):
    if conversion in ("d", "i"):
        return "i32"
    if conversion in ("o", "x", "X", "u"):
        return "u32"
    if conversion in ("lu", "lx", "ul"):
        return "u64"
    if conversion in _FLOAT_CONVERSIONS:
        return "f32"
    return None


def _parse_format(text):
    """The ``(rust type, vector width or None)`` of each conversion in ``text``, or a refusal reason."""
    conversions = []
    for match in _CONVERSION.finditer(text):
        if match.group(0) == "%%":
            continue
        width, vector, conversion = match.groups()
        if conversion is None:
            return f"the format ends inside the conversion '{match.group(0)}'"
        rust_type = _conversion_type(conversion)
        if rust_type is None or (vector is not None and rust_type == "u64"):
            return f"spirv-std's debug_printf! has no conversion '{match.group(0)}'"
        conversions.append((rust_type, int(vector[1]) if vector else None))
    return conversions


def _rust_string_literal(text):
    escaped = []
    for character in text:
        if character in ('"', "\\"):
            escaped.append("\\" + character)
        elif character == "\n":
            escaped.append("\\n")
        elif character == "\t":
            escaped.append("\\t")
        elif character == "\r":
            escaped.append("\\r")
        elif character.isprintable():
            escaped.append(character)
        else:
            escaped.append(f"\\u{{{ord(character):x}}}")
    return '"' + "".join(escaped) + '"'


def _value(generator, arg, rust_type, width):
    """``arg`` as the Rust type its conversion takes, or ``None`` when it does not print as that type."""
    crossgl_type = str(generator.expression_result_type(arg) or "").strip()
    value = generator.generate_expression(arg)
    if width is None:
        same, converted = _SCALARS[rust_type]
        if crossgl_type in same:
            return value
        if crossgl_type in converted:
            return f"({value} as {rust_type})"
        return None
    vector = generator.vector_type_info(crossgl_type)
    if vector is None or vector["size"] != width:
        return None
    component = _VECTOR_COMPONENTS[rust_type]
    if vector["component_type"] == component:
        return value
    if {vector["component_type"], component} == {"int", "uint"}:
        return f"{value}.as_{_GLAM_VECTORS[component].lower()}{width}()"
    return None


def generate_rust_debug_printf_call(generator, func_name, args):
    """``unsafe { spirv_std::debug_printf!(...) }`` for CrossGL ``printf``, ``assert!`` for ``assert``, or ``None``.

    rust-gpu ends an invocation whose assertion fails.
    """
    if func_name == "assert" and len(args or ()) == 1:
        return f"assert!({generator.generate_condition_expression(args[0])})"
    if func_name not in DEBUG_PRINTF_FUNCTIONS:
        return None
    args = list(args or [])
    literal = args[0] if args else None
    literal_type = getattr(getattr(literal, "literal_type", None), "name", None)
    text = getattr(literal, "value", None)
    if literal_type != "string" or not isinstance(text, str):
        return generator.refuse_lowering(
            f"debug printf: '{func_name}' needs a string literal format", "()"
        )
    text = decode_format_literal(text)
    conversions = None if text is None else _parse_format(text)
    if not isinstance(conversions, list):
        reason = conversions or "its format has an escape sequence C does not define"
        return generator.refuse_lowering(f"debug printf: {reason}", "()")
    values = args[1:]
    if len(values) != len(conversions):
        return generator.refuse_lowering(
            f"debug printf: the format has {len(conversions)} conversions; got {len(values)} values",
            "()",
        )
    operands = [_rust_string_literal(text)]
    for index, (arg, (rust_type, width)) in enumerate(zip(values, conversions)):
        value = _value(generator, arg, rust_type, width)
        if value is None:
            expected = (
                rust_type if width is None else f"a {width}-lane vector of {rust_type}"
            )
            return generator.refuse_lowering(
                f"debug printf: value {index + 1} does not print as {expected}", "()"
            )
        operands.append(value)
    return f"unsafe {{ spirv_std::debug_printf!({', '.join(operands)}) }}"


def add_rust_debug_printf_feature(code):
    """``code`` with the crate feature ``debug_printf!``'s inline assembly needs, when it prints."""
    if (
        "spirv_std::debug_printf!(" not in code
        or "#![feature(asm_experimental_arch)]" in code
    ):
        return code
    # The macro writes its instruction with asm!, an experimental architecture on rust-gpu's SPIR-V target.
    return code.replace(
        "#![no_std]\n", "#![no_std]\n#![feature(asm_experimental_arch)]\n", 1
    )
