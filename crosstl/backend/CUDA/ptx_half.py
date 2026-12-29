"""CUDA's scalar PTX round-to-nearest float-to-half conversion.

The same instruction and constraints implement __float2half_rn in cuda_fp16.hpp.
An unsigned 16-bit output sees the encoding, which a later CUDA cast can then
convert numerically. Pack the input into the low lane and +0 into the high lane.
PTX rounds ties to even. Match the CUDA header's 0x7fff encoding for NaNs
regardless of the target's choice of sign or payload.
"""

import re

from ..common_ast import ArrayAccessNode, MemberAccessNode

__all__ = ["half_bits_assignment"]

_UNSIGNED_WORD = frozenset({"unsigned short", "uint16_t", "ushort"})


def _word_output(converter, output):
    """A scalar unsigned word or a constant lane of a declared array of them."""
    if converter.is_simple_identifier(output):
        declared = converter.lookup_variable_type(output)
        return (
            declared in _UNSIGNED_WORD
            and converter.resolve_type_alias(declared) in _UNSIGNED_WORD
        )
    if not isinstance(output, ArrayAccessNode) or not isinstance(
        output.array, MemberAccessNode
    ):
        return False
    member = output.array
    if (
        member.is_pointer
        or not converter.is_simple_identifier(member.object)
        or not isinstance(output.index, str)
        or not re.fullmatch(r"0|[1-9][0-9]*", output.index)
    ):
        return False
    # Use the layout already recorded by the CUDA importer, including local anonymous unions.
    record = converter.lookup_variable_type(member.object)
    if not record:
        return False
    layouts = getattr(converter, "emitted_buffer_layouts", None)
    if layouts is None:
        return False
    layout = layouts.structs.get(converter.convert_cuda_record_name_to_crossgl(record))
    if not layout:
        return False
    name = converter.sanitize_identifier_name(member.member)
    types = {kind for kind, field, _ in layout[0] if field == name}
    if len(types) != 1:
        return False
    array = re.fullmatch(r"array<u16, ([0-9]+)>", types.pop())
    return (
        array is not None
        and len(output.index) <= len(array[1])
        and int(output.index) < int(array[1])
    )


def half_bits_assignment(converter, node):
    """Translate one pure conversion with positional registers and no clobbers."""
    if (
        not converter.in_device_code
        or node.clobbers
        or len(node.outputs) != 1
        or len(node.inputs) != 1
        or not isinstance(node.template, str)
        or not node.template.startswith('"')
        or not node.template.endswith('"')
    ):
        return None
    instruction = node.template[1:-1].replace(r"\n", " ").replace(r"\t", " ").strip()
    if instruction.startswith("{") and instruction.endswith("}"):
        instruction = instruction[1:-1].strip()
    if not re.fullmatch(r"cvt\.rn\.f16\.f32\s+%0\s*,\s*%1\s*;", instruction):
        return None
    dst, src = node.outputs[0], node.inputs[0]
    # The source is read by both the bit test and the conversion. A volatile
    # read, function call or update must not be duplicated.
    if (
        dst.constraint != '"=h"'
        or src.constraint != '"f"'
        or dst.symbolic_name is not None
        or src.symbolic_name is not None
        or not converter.is_simple_identifier(src.expression)
        or converter.lookup_variable_type(src.expression)
        not in {"float", "const float"}
        or not _word_output(converter, dst.expression)
        or any(
            name in converter.user_function_names
            or converter.lookup_variable_type(name)
            for name in ("floatBitsToUint", "packHalf2x16")
        )
    ):
        return None
    target = converter.visit(dst.expression)
    value = converter.visit(src.expression)
    return (
        f"{target} = u16(((floatBitsToUint({value}) & 0x7fffffffu) > 0x7f800000u) "
        f"? 0x7fffu : packHalf2x16(vec2<f32>({value}, 0.0)));"
    )
