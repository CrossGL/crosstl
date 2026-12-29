"""Bytes of a ``ByteAddressBuffer`` in HLSL, whose loads and stores move at least 16 bits.

A block of GLSL may hold ``uint8_t`` and ``int8_t`` members (GL_EXT_shader_8bit_storage). A read takes the byte out of
the word around it. A write must leave the other three bytes to the invocations that write them at the same time, so it
clears the byte with ``InterlockedAnd`` and sets it with ``InterlockedOr``.
"""

from __future__ import annotations

__all__ = ["BYTE_COMPONENTS", "HlslByteMembers"]

BYTE_COMPONENTS = {"uint8_t": "uint", "int8_t": "int"}
_PREFIX = "crossgl_bytes_"


def _vector(scalar, components):
    return scalar if components == 1 else f"{scalar}{components}"


class HlslByteMembers:
    """Writes the accesses to bytes and collects the functions that they call."""

    def __init__(self):
        self.functions = {}

    def code(self):
        return "".join(self.functions[name] for name in sorted(self.functions))

    def load(self, buffer, offset, access):
        """A read of the scalar or vector of bytes at ``offset`` of ``buffer``."""
        scalar, components = (
            BYTE_COMPONENTS[access["component_type"]],
            access["components"],
        )
        parameter = (
            "ByteAddressBuffer" if access.get("readonly") else "RWByteAddressBuffer"
        )
        name = f"{_PREFIX}load_{_vector(scalar, components)}"
        values = [
            f"((buffer.Load((at + {index}u) & ~3u) >> (((at + {index}u) & 3u) * 8u)) & 255u)"
            for index in range(components)
        ]
        if scalar == "int":
            values = [f"(int({value} << 24u) >> 24)" for value in values]
        result = _vector(scalar, components)
        self.functions[name, parameter] = (
            f"{result} {name}({parameter} buffer, uint at) {{\n"
            f"    return {result}({', '.join(values)});\n}}\n\n"
        )
        return f"{name}({buffer}, {offset})"

    def store(self, buffer, offset, value, access):
        """A write of the scalar or vector of bytes ``value`` at ``offset`` of ``buffer``."""
        components = access["components"]
        name = f"{_PREFIX}store_{_vector('uint', components)}"
        lines = []
        for index in range(components):
            part = "value" if components == 1 else f"value.{'xyzw'[index]}"
            place = f"((at + {index}u) & ~3u)"
            shift = f"(((at + {index}u) & 3u) * 8u)"
            lines += [
                f"    buffer.InterlockedAnd({place}, ~(255u << {shift}));\n",
                f"    buffer.InterlockedOr({place}, ({part} & 255u) << {shift});\n",
            ]
        vector = _vector("uint", components)
        self.functions[name, ""] = (
            f"void {name}(RWByteAddressBuffer buffer, uint at, {vector} value) {{\n"
            f"{''.join(lines)}}}\n\n"
        )
        return f"{name}({buffer}, {offset}, {vector}({value}))"
