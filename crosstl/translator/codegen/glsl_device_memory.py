"""Vulkan GLSL output of reads and writes of device memory at a 64-bit address (:mod:`..semantics.device_addresses`).

GLSL output computes with 32-bit numbers where the program names 8- and 16-bit ones, so a block with such members keeps
neither their size nor the offsets after them. A read goes through a block that holds the one value instead::

    layout(buffer_reference, scalar, buffer_reference_align = 1) buffer cgl_memory_uint8_1 { uint8_t value; };
    ... uint(cgl_memory_uint8_1(address).value)
"""

from __future__ import annotations

import re

from ..semantics.device_addresses import DEVICE_CALL
from .glsl_version_requirements import extension_directives_end

__all__ = [
    "declare_device_memory",
    "glsl_device_memory_call",
    "glsl_device_memory_type",
]

_BLOCK = re.compile(r"\bcgl_memory_(volatile_)?(\w+?)_(\d+)\b")
_NARROW = re.compile(r"(?:(u?int|float)|([uif]))(8|16)(?:_t|vec([234]))?")
_WIDE = {"uint": "uint", "int": "int", "float": "float", "u": "uvec", "i": "ivec"}


def _spelling(name):
    """The type of ``name`` in memory and the one the program computes with."""
    match = _NARROW.fullmatch(name)
    if match is None:
        return name, name
    scalar, vector, _, lanes = match.groups()
    if scalar:
        return name.removesuffix("_t") + "_t", _WIDE[scalar]
    return name, f"{_WIDE.get(vector, 'vec')}{lanes}"


def glsl_device_memory_type(name):
    """The type a read of device memory gives, or ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(str(name or ""))
    if match is None or match["verb"] == "store":
        return None
    return _spelling(match["type"])[1]


def glsl_device_memory_call(codegen, name, arguments):
    """The GLSL expression of the device memory function ``name``, or ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(str(name or ""))
    if match is None:
        return None
    stored, computed = _spelling(match["type"])
    address, *rest = (codegen.generate_expression(argument) for argument in arguments)
    atomic = match["verb"].startswith("atomic")
    alignment = (8 if stored.endswith("64_t") else 4) if atomic else arguments[1].value
    block = f"cgl_memory_{match['volatile'] or ''}{match['type']}_{alignment}"
    memory = f"{block}({address}).value"
    if atomic:
        return f"{match['verb']}({', '.join([memory, *rest])})"
    if match["verb"] == "store":
        value = rest[1] if stored == computed else f"{stored}({rest[1]})"
        return f"({memory} = {value})"
    return memory if stored == computed else f"{computed}({memory})"


def declare_device_memory(code):
    """``code`` with the blocks and the extensions its reads and writes of device memory need."""
    blocks = sorted(set(_BLOCK.findall(code)))
    if not blocks:
        return code
    declarations, extensions = [], set()
    for volatile, name, alignment in blocks:
        stored, _ = _spelling(name)
        qualifier = "volatile " if volatile else ""
        declarations.append(
            f"layout(buffer_reference, scalar, buffer_reference_align = {alignment}) {qualifier}buffer "
            f"cgl_memory_{volatile}{name}_{alignment} {{ {stored} value; }};\n"
        )
        narrow = _NARROW.fullmatch(name)
        if narrow is not None:
            extensions.add(f"GL_EXT_shader_{narrow[3]}bit_storage")
    lines = code.splitlines(keepends=True)
    # The location macro contains a conditional #extension for older GLSL.
    # Inserting after that line would hide the blocks on newer profiles.
    at = extension_directives_end(lines)
    added = [f"#extension {name} : require\n" for name in sorted(extensions)]
    return "".join([*lines[:at], *added, *declarations, *lines[at:]])
