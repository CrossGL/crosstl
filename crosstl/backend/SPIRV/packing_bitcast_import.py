"""``OpBitcast`` between numbers and vectors of different widths, as CrossGL's packing functions.

``OpBitcast`` keeps the bits of its operand (SPIR-V 1.6, section 3.3.11). The operand and the result may have different
component counts, where the lower-numbered components of one hold the lower-order bits of the other: a ``uint`` becomes
a ``u8vec4`` with its lowest byte in ``x``. That is what the functions of GL_EXT_shader_explicit_arithmetic_types do
(``unpack8``, ``pack32``), which every target has or gets a definition of. A cast is the operand as unsigned components,
those packed in one unsigned integer, that integer unpacked in the result's unsigned components, and those as the
result's own type.
"""

from .VulkanAst import FunctionCallNode, MemberAccessNode

__all__ = [
    "spirv_integer_name",
    "spirv_number_shape",
    "spirv_packing_bitcast_expression",
]

# Component type -> its number kind and bits.
_COMPONENTS = {
    "int": ("i", 32),
    "uint": ("u", 32),
    "i8": ("i", 8),
    "u8": ("u", 8),
    "i16": ("i", 16),
    "u16": ("u", 16),
    "i64": ("i", 64),
    "u64": ("u", 64),
    "float": ("f", 32),
    "half": ("f", 16),
    "double": ("f", 64),
}
_FLOAT_TO_BITS = {
    16: "float16BitsToUint16",
    32: "floatBitsToUint",
    64: "doubleBitsToUint64",
}
_BITS_TO_FLOAT = {
    16: "uint16BitsToFloat16",
    32: "uintBitsToFloat",
    64: "uint64BitsToDouble",
}
# (component bits, components) -> the functions that pack unsigned components and unpack them.
_PACKING = {
    (8, 2): ("pack16", "unpack8"),
    (8, 4): ("pack32", "unpack8"),
    (16, 2): ("pack32", "unpack16"),
    (16, 4): ("pack64", "unpack16"),
    (32, 2): ("packUint2x32", "unpackUint2x32"),
}
_HALVES = {((32, 4), (64, 2)), ((64, 2), (32, 4))}


def spirv_number_shape(type_id, types):
    """``(kind, bits, components)``, with kind ``i``, ``u`` or ``f``, of a number or vector type, or ``None``."""
    info = types.get(type_id) or {}
    count = 1
    if info.get("kind") == "vector":
        count = int(info["component_count"])
        info = types.get(info.get("component_type")) or {}
    component = _COMPONENTS.get(info.get("name"))
    return None if component is None else (*component, count)


def spirv_integer_name(kind, bits, count):
    """CrossGL's name of an integer type or vector: ``kind`` is ``i`` or ``u``."""
    if count == 1:
        name = "int" if bits == 32 else f"int{bits}_t"
        return name if kind == "i" else f"u{name}"
    return f"{kind if bits == 32 else kind + str(bits)}vec{count}"


def _cast_by_halves(value, bits):
    """A ``uvec4`` as a ``u64vec2`` or the reverse: no integer holds all 128 bits, so each half is cast."""
    if bits == 32:
        halves = [MemberAccessNode(value, lanes) for lanes in ("xy", "zw")]
        parts = [FunctionCallNode("packUint2x32", [half]) for half in halves]
        return FunctionCallNode("u64vec2", parts)
    halves = [MemberAccessNode(value, lane) for lane in "xy"]
    return FunctionCallNode(
        "uvec4", [FunctionCallNode("unpackUint2x32", [half]) for half in halves]
    )


def spirv_packing_bitcast_expression(operand, source_type_id, result_type_id, types):
    """The value of ``operand`` cast to the result type, or ``None`` for a cast these functions do not cover."""
    source, result = spirv_number_shape(source_type_id, types), spirv_number_shape(
        result_type_id, types
    )
    if source is None or result is None:
        return None
    kind, bits, count = source
    result_kind, result_bits, result_count = result
    if bits * count != result_bits * result_count:
        return None
    repacks = (bits, count) != (result_bits, result_count)
    by_halves = ((bits, count), (result_bits, result_count)) in _HALVES
    if (
        repacks
        and not by_halves
        and any(
            lanes > 1 and (width, lanes) not in _PACKING
            for width, lanes in ((bits, count), (result_bits, result_count))
        )
    ):
        return None

    value = operand
    if kind == "f":
        value = FunctionCallNode(_FLOAT_TO_BITS[bits], [value])
    elif kind == "i":
        value = FunctionCallNode(spirv_integer_name("u", bits, count), [value])
    if by_halves:
        value = _cast_by_halves(value, bits)
    elif repacks:
        if count > 1:
            value = FunctionCallNode(_PACKING[bits, count][0], [value])
        if result_count > 1:
            value = FunctionCallNode(_PACKING[result_bits, result_count][1], [value])
    if result_kind == "f":
        return FunctionCallNode(_BITS_TO_FLOAT[result_bits], [value])
    if result_kind == "i":
        return FunctionCallNode(
            spirv_integer_name("i", result_bits, result_count), [value]
        )
    return value
