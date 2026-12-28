"""OpenCL C 3.0 section 6.15.14, literal formats and the native status result."""

from __future__ import annotations

import re

from .opencl_refusals import refuse
from .opencl_types import INT, VOID
from .spirv_debug_printf import decode_format_literal

# OpenCL has no dynamic field width or precision and no positional arguments.
_CONVERSION = re.compile(
    r"%(?P<flags>[-+ #0]*)(?:[1-9][0-9]*)?(?P<precision>\.[0-9]*)?"
    r"(?:v(?P<lanes>16|8|4|3|2))?(?P<size>hh|hl|h|l)?(?P<code>[diouxXfFeEgGaAcsp])"
)
_BITS = {"hh": 8, "h": 16, "hl": 32, "l": 64}
_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t", '"': '\\"', "\\": "\\\\", "?": "\\?"}


def _text(node):
    raw = getattr(node, "value", None)
    if getattr(
        getattr(node, "literal_type", None), "name", None
    ) != "string" or not isinstance(raw, str):
        refuse("printf: a constant string literal is required")
    decoded = decode_format_literal(raw)
    if (
        decoded is None
        or "\x00" in decoded
        or any(ord(c) > 255 and not c.isprintable() for c in decoded)
    ):
        refuse("printf: invalid escape or embedded null in a string literal")
    return decoded


def _quote(text):
    # Requote the decoded text, including control characters and escaped quotes.
    body = "".join(
        _ESCAPES.get(c, c if c.isprintable() else f"\\{ord(c):03o}") for c in text
    )
    return f'"{body}"'


def _conversion(match, t, native):
    code = match["code"]
    size = match["size"]
    lanes = int(match["lanes"] or 1)
    token = match[0]
    if code == "p" and t.kind == "pointer" and not size and lanes == 1:
        return token
    if not t.is_value or t.lanes != lanes:
        refuse(f"printf: the argument of {token} has the wrong type or vector width")
    bits = t.value.bits
    if lanes != 1 and not size:
        # The Vulkan debug format omits OpenCL's mandatory vector length modifier.
        if native or bits != 32:
            refuse(f"printf: {token} needs a vector length modifier")
        size = "hl"
        token = token[:-1] + size + code
    if lanes == 1 and size == "hl":
        refuse("printf: hl is only valid on a vector")
    if code in "fFeEgGaA":
        if t.is_float and (
            (lanes == 1 and size is None) or (lanes > 1 and bits == _BITS[size])
        ):
            return token
    elif code == "c":
        if lanes == 1 and not size and t.is_integer and bits <= 32:
            return token
    elif code in "diouxX" and t.is_integer:
        width = _BITS.get(size, 32)
        if bits == width or (lanes == 1 and width == 32 and bits < 32):
            return token
    refuse(f"printf: the argument of {token} has the wrong type")


def lower_print(gen, name, arguments):
    """Keep native printf's int status distinct from CrossGL's void debug print."""
    if not arguments:
        refuse("printf: missing format string")
    native = name == "opencl_printf"
    fmt = _text(arguments[0])
    parts, values = [], []
    end = 0
    while (start := fmt.find("%", end)) >= 0:
        parts.append(fmt[end:start])
        if fmt.startswith("%%", start):
            parts.append("%%")
            end = start + 2
            continue
        match = _CONVERSION.match(fmt, start)
        if not match:
            refuse("printf: unsupported or incomplete format conversion")
        flags = set(match["flags"])
        code = match["code"]
        if (
            (flags & {"+", " "} and code not in "difFeEgGaA")
            or ("#" in flags and code not in "oxXfFeEgGaA")
            or ("0" in flags and code in "csp")
            or (match["precision"] and code in "cp")
        ):
            refuse(f"printf: invalid flags or precision for {match[0]}")
        if len(values) + 1 >= len(arguments):
            refuse("printf: missing argument for format conversion")
        argument = arguments[len(values) + 1]
        if match["code"] == "s" and not match["lanes"] and not match["size"]:
            value = _quote(_text(argument))
            parts.append(match[0])
        else:
            value, t = gen.expression(argument)
            parts.append(_conversion(match, t, native))
        values.append(value)
        end = match.end()
    if len(values) != len(arguments) - 1:
        refuse("printf: too many arguments for the format")
    parts.append(fmt[end:])
    operands = ", ".join([_quote("".join(parts)), *values])
    return f"printf({operands})", INT if native else VOID
