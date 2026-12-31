"""``OpAtomicSMax`` on unsigned memory, and the other atomic extrema whose signedness is not that of their type.

The instruction says how it compares, and its operands may be of either signedness (SPIR-V 1.6 section 3.49.18). HLSL
that compares an ``int`` with a word of a byte-address buffer compiles to ``OpAtomicSMax %uint``. ``atomicMax`` in
CrossGL compares as the type of the memory does, so such an instruction becomes a loop that exchanges the word until
no other invocation has changed it in between.
"""

from .image_texel_atomics import IMAGE_TEXEL_POINTER
from .operation_locals import bind_operation_local
from .ray_tracing_import import SpirvInstructionUnsupportedError
from .VulkanAst import AssignmentNode, BinaryOpNode, FunctionCallNode, WhileNode

__all__ = ["reinterpreted_extremum"]

# opcode -> (the function that compares, the type it compares as).
_EXTREMA = {
    "OpAtomicSMin": ("min", "int"),
    "OpAtomicSMax": ("max", "int"),
    "OpAtomicUMin": ("min", "uint"),
    "OpAtomicUMax": ("max", "uint"),
}
# 64-bit memory compares with the signedness of its type, as 32-bit memory does.
# The signedness that each type of memory has, as the 32-bit type of that signedness.
_SIGNEDNESS = {
    "int": "int",
    "i64": "int",
    "int64_t": "int",
    "uint": "uint",
    "u64": "uint",
    "uint64_t": "uint",
}
_CASTS = {"int": "asint", "uint": "asuint"}


def reinterpreted_extremum(parser, result_id, opcode, type_name, memory, value, state):
    """The previous value of an atomic extremum that compares ``memory`` as another type, or ``None`` for any other.

    ``type_name`` is the type of the memory and of ``value``. The loop goes to the statements of ``state``.
    """
    operation, compared = _EXTREMA.get(opcode, (None, None))
    if operation is None or _SIGNEDNESS.get(type_name) == compared:
        return None
    if type_name not in _CASTS or getattr(memory, "name", None) == IMAGE_TEXEL_POINTER:
        raise SpirvInstructionUnsupportedError(
            opcode, f"compares {type_name} memory with the other signedness"
        )

    def local(role, expression):
        return bind_operation_local(
            parser,
            result_id,
            role,
            type_name,
            expression,
            state["statements"],
            state["names"],
            state["decorations"],
        )

    operand = local("operand", value)
    previous = local("previous", memory)
    extremum = FunctionCallNode(
        operation,
        [
            FunctionCallNode(_CASTS[compared], [previous]),
            FunctionCallNode(_CASTS[compared], [operand]),
        ],
    )
    exchange = FunctionCallNode(
        "atomicCompSwap",
        [memory, previous, FunctionCallNode(_CASTS[type_name], [extremum])],
    )
    found = local("found", exchange)
    state["statements"].append(
        WhileNode(
            BinaryOpNode(found, "!=", previous),
            [AssignmentNode(previous, found), AssignmentNode(found, exchange)],
        )
    )
    return found
