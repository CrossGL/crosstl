"""SPIR-V instructions that read the clock or the helper state, and hints that change no value.

- ``OpReadClockKHR`` is ``clockARB`` at subgroup scope and ``clockRealtimeEXT`` at device scope, and their ``2x32``
  forms where the result is a vector.
- ``OpIsHelperInvocationEXT`` is ``gl_HelperInvocation``, which CrossGL reads as HLSL's ``IsHelperLane``.
- ``OpFmaKHR`` is ``fma``.
- ``OpExpectKHR`` is the value it expects something of, and ``OpAssumeTrueKHR`` says nothing that the translation needs.
"""

from .ray_tracing_import import SpirvInstructionUnsupportedError
from .VulkanAst import FunctionCallNode, VariableNode

__all__ = ["HINT_STATEMENTS", "VALUE_HINTS", "spirv_hint_value"]

HINT_STATEMENTS = frozenset({"OpAssumeTrueKHR"})
VALUE_HINTS = frozenset(
    {"OpReadClockKHR", "OpIsHelperInvocationEXT", "OpExpectKHR", "OpFmaKHR"}
)
_CLOCKS = {
    (1, False): "clockRealtimeEXT",
    (1, True): "clockRealtime2x32EXT",
    (3, False): "clockARB",
    (3, True): "clock2x32ARB",
}


def spirv_hint_value(opcode, operands, types, operand_expression, integer_constant):
    """The CrossGL value of ``opcode``, one of ``VALUE_HINTS``, whose ``operands`` start with the result type."""
    if opcode == "OpReadClockKHR":
        scope = integer_constant(operands[1])
        pair = types.get(operands[0], {}).get("kind") == "vector"
        name = _CLOCKS.get((scope, pair))
        if name is None:
            raise SpirvInstructionUnsupportedError(
                opcode,
                f"reads the clock at scope {scope}, which CrossGL has no name for",
            )
        return FunctionCallNode(name, [])
    if opcode == "OpIsHelperInvocationEXT":
        return VariableNode("", "gl_HelperInvocation")
    if opcode == "OpFmaKHR":
        return FunctionCallNode("fma", [operand_expression(o) for o in operands[1:4]])
    return operand_expression(operands[1])
