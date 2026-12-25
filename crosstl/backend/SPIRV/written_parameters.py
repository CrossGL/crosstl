"""Which pointer parameters of a SPIR-V module's functions are written through, so that CrossGL declares them ``inout``.

A function writes a parameter with a store or copy to it or to a part of it, with an extended instruction that returns
a second value through a pointer (``Modf`` and ``Frexp``), or by passing it on to a function that writes it.
"""

__all__ = ["written_pointer_parameters"]

# Instructions whose result points into what their pointer operand, the second one, points to.
_DERIVATIONS = frozenset(
    {
        "OpAccessChain",
        "OpInBoundsAccessChain",
        "OpPtrAccessChain",
        "OpInBoundsPtrAccessChain",
        "OpCopyObject",
    }
)
_WRITES = frozenset({"OpStore", "OpCopyMemory", "OpCopyMemorySized", "OpAtomicStore"})


def written_pointer_parameters(instructions, types):
    """The ids of the written parameters of all functions of ``instructions``."""
    parameters, written, calls = {}, set(), []
    function, origins = None, {}
    for result_id, opcode, operands, _line in instructions:
        if opcode == "OpFunction":
            function, origins = result_id, {}
            parameters[function] = []
        elif function is None:
            continue
        elif opcode == "OpFunctionParameter":
            parameters[function].append(result_id)
            if types.get(operands[0], {}).get("kind") == "pointer":
                origins[result_id] = result_id
        elif opcode in _DERIVATIONS and len(operands) >= 2:
            if operands[1] in origins:
                origins[result_id] = origins[operands[1]]
        elif opcode in _WRITES and operands:
            written.add(origins.get(operands[0]))
        elif opcode == "OpExtInst":
            written.update(origins.get(operand) for operand in operands[3:])
        elif opcode == "OpFunctionCall":
            calls.extend(
                (origins[operand], operands[1], index)
                for index, operand in enumerate(operands[2:])
                if operand in origins
            )
    found = True
    while found:
        found = False
        for origin, callee, index in calls:
            passed = parameters.get(callee, ())
            if origin not in written and index < len(passed):
                if passed[index] in written:
                    written.add(origin)
                    found = True
    return written - {None}
