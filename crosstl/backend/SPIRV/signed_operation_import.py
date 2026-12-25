"""Bit field extractions and integer dot products, whose opcode says how the operands are read.

``OpBitFieldSExtract`` extends the sign of the field and ``OpSDot`` multiplies signed components, whatever signedness the
operands' types have (SPIR-V 1.6, sections 3.3.13 and 3.3.14). CrossGL's ``bitfieldExtract`` and ``dotEXT`` read their
operands by type, so an operand of the other signedness is converted first, which keeps its bits, and the result is
converted to the instruction's type.
"""

import re

from .packing_bitcast_import import spirv_integer_name, spirv_number_shape
from .VulkanAst import FunctionCallNode

__all__ = ["spirv_signed_operation_expression"]

_DOT = re.compile(r"(SU|S|U)Dot(AccSat)?(?:KHR)?")
_FIELDS = {"BitFieldSExtract": "i", "BitFieldUExtract": "u"}
_PACKED_FORMATS = frozenset({"PackedVectorFormat4x8Bit", "PackedVectorFormat4x8BitKHR"})


def spirv_signed_operation_expression(
    operation, result_type_id, operand_ids, arguments, type_of, types
):
    """The call that does ``operation``, or ``None`` for another one and for types this does not cover.

    ``type_of`` gives the type identifier of an operand identifier.
    """

    def read_as(index, kind):
        shape = spirv_number_shape(type_of(operand_ids[index]), types)
        if shape is None or shape[0] == "f":
            return None
        value = arguments[index]
        # CrossGL reads a literal without a suffix as ``int``.
        literal = kind == "u" and isinstance(value, str) and value.isdigit()
        if shape[0] == kind and not literal:
            return value
        return FunctionCallNode(spirv_integer_name(kind, *shape[1:]), [value])

    result = spirv_number_shape(result_type_id, types)
    if result is None or result[0] == "f":
        return None
    if operation in _FIELDS:
        kind = _FIELDS[operation]
        base = read_as(0, kind)
        if base is None:
            return None
        call = FunctionCallNode("bitfieldExtract", [base, *arguments[1:]])
        if result[0] == kind:
            return call
        return FunctionCallNode(spirv_integer_name(*result), [call])
    match = _DOT.fullmatch(operation)
    if match is None or result[1] > 32:
        return None
    saturates = match.group(2) is not None
    packed = len(operand_ids) > 2 + saturates and operand_ids[-1] in _PACKED_FORMATS
    kinds = {"S": "ii", "U": "uu", "SU": "iu"}[match.group(1)]
    operands = [read_as(index, kind) for index, kind in enumerate(kinds)]
    kind = "i" if "i" in kinds else "u"
    if saturates:
        operands.append(read_as(2, kind))
    if None in operands or (saturates and result[1] != 32):
        return None
    name = f"dot{'Packed4x8' if packed else ''}{'AccSat' if saturates else ''}EXT"
    call = FunctionCallNode(name, operands)
    if result == (kind, 32, 1):
        return call
    return FunctionCallNode(spirv_integer_name(*result), [call])
