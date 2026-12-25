"""SPIR-V's atomic instructions on floats (GL_EXT_shader_atomic_float, GL_EXT_shader_atomic_float2, MSL ``atomic_float``).

``OpAtomicExchange`` takes a float without a capability. Additions need SPV_EXT_shader_atomic_float_add, and minima
and maxima SPV_EXT_shader_atomic_float_min_max, with a capability for each width.
"""

from __future__ import annotations

__all__ = ["float_atomic_instruction"]

_INSTRUCTIONS = {
    "atomicAdd": ("OpAtomicFAddEXT", "Add", "SPV_EXT_shader_atomic_float_add"),
    "atomicMin": ("OpAtomicFMinEXT", "MinMax", "SPV_EXT_shader_atomic_float_min_max"),
    "atomicMax": ("OpAtomicFMaxEXT", "MinMax", "SPV_EXT_shader_atomic_float_min_max"),
}
_BITS = {"float": 32, "double": 64}


def float_atomic_instruction(codegen, function_name, type_name):
    """The instruction for an atomic on a ``float`` or ``double``, whose capability it declares, or ``None``."""
    bits = _BITS.get(type_name)
    if bits is None:
        return None
    if function_name == "atomicExchange":
        return "OpAtomicExchange" if bits == 32 else None
    if function_name not in _INSTRUCTIONS:
        return None
    instruction, kind, extension = _INSTRUCTIONS[function_name]
    codegen.require_capability(f"AtomicFloat{bits}{kind}EXT")
    codegen.require_extension(extension)
    return instruction
