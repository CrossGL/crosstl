"""Access chains that start at a pointer to one block of an array of blocks, as chains from the array.

DXC and slangc select the block of a descriptor array with one ``OpAccessChain`` and the member with another one.
The reader names a block by its variable and index together, so the second chain takes over the index of the first:
SPIR-V defines both to give the same pointer (SPIR-V 1.6, section 3.52.8, ``OpAccessChain``).
"""

from __future__ import annotations

__all__ = ["join_block_element_chains"]

_CHAINS = {"OpAccessChain", "OpInBoundsAccessChain"}
_ARRAYS = {"OpTypeArray", "OpTypeRuntimeArray"}
_BLOCKS = {"Block", "BufferBlock"}


def _block_arrays(instructions):
    """The variables that are arrays of blocks."""
    defined, blocks = {}, set()
    for result, opcode, operands, _line in instructions:
        if opcode == "OpDecorate" and _BLOCKS.intersection(operands[1:2]):
            blocks.add(operands[0])
        elif result and (opcode.startswith("OpType") or opcode == "OpVariable"):
            defined[result] = (opcode, operands)
    arrays = set()
    for result, (opcode, operands) in defined.items():
        if opcode != "OpVariable":
            continue
        pointer, pointee = defined.get(operands[0], (None, []))
        if pointer != "OpTypePointer" or len(pointee) < 2:
            continue
        array, element = defined.get(pointee[1], (None, []))
        if array in _ARRAYS and element[0] in blocks:
            arrays.add(result)
    return arrays


def join_block_element_chains(instructions):
    """``instructions`` with every chain from a pointer to an element of a block array written from the array."""
    arrays = _block_arrays(instructions)
    if not arrays:
        return instructions
    elements, joined = {}, []
    for result, opcode, operands, line in instructions:
        if opcode in _CHAINS and len(operands) > 1:
            if operands[1] in elements:
                operands = [operands[0], *elements[operands[1]], *operands[2:]]
            elif operands[1] in arrays and len(operands) == 3:
                elements[result] = operands[1:]
        joined.append((result, opcode, operands, line))
    return joined
