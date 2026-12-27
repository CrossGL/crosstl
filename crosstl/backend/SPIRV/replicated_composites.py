"""The composites of SPV_EXT_replicated_composites, whose constituents are all one value.

``OpCompositeConstructReplicateEXT %vec4 %x`` is ``OpCompositeConstruct %vec4 %x %x %x %x``, and the constant forms
abbreviate ``OpConstantComposite`` and ``OpSpecConstantComposite`` the same way. The importer writes each with as many
constituents as its type has. A cooperative matrix is made of one value already.
"""

from .cooperative_vector_import import VECTOR_TYPES
from .ray_tracing_import import SpirvInstructionUnsupportedError

__all__ = ["expand_replicated_composites"]

_EXPANDED = {
    "OpCompositeConstructReplicateEXT": "OpCompositeConstruct",
    "OpConstantCompositeReplicateEXT": "OpConstantComposite",
    "OpSpecConstantCompositeReplicateEXT": "OpSpecConstantComposite",
}
_COOPERATIVE = ("OpTypeCooperativeMatrixKHR", "OpTypeCooperativeMatrixNV")


def expand_replicated_composites(instructions):
    """``instructions`` with every replicated composite written with all its constituents."""
    if not any(opcode in _EXPANDED for _, opcode, _, _ in instructions):
        return instructions
    defined = {
        result: (opcode, operands) for result, opcode, operands, _ in instructions
    }
    expanded = []
    for result, opcode, operands, line in instructions:
        if opcode in _EXPANDED:
            count = _constituents(opcode, operands[0], defined)
            operands = [operands[0], *[operands[1]] * count]
            opcode = _EXPANDED[opcode]
        expanded.append((result, opcode, operands, line))
    return expanded


def _constituents(opcode, type_id, defined):
    kind, operands = defined.get(type_id, (None, ()))
    if kind in _COOPERATIVE:
        return 1
    if kind == "OpTypeStruct":
        return len(operands)
    if kind in ("OpTypeVector", "OpTypeMatrix"):
        return int(operands[1])
    if kind == "OpTypeArray" or kind in VECTOR_TYPES:
        length, value = defined.get(operands[1], (None, ()))
        if length == "OpConstant":
            return int(value[1])
    raise SpirvInstructionUnsupportedError(
        opcode, f"makes a value of type {type_id}, whose number of parts is not known"
    )
