"""SPIR-V output of reads and writes of device memory at a 64-bit address (:mod:`..semantics.device_addresses`).

``device_load_vec4(address, 16)`` turns the address into a pointer in the ``PhysicalStorageBuffer`` storage class with
``OpConvertUToPtr`` and reads it with the memory operand ``Aligned 16``, which the class requires
(SPV_KHR_physical_storage_buffer). The module's addressing model becomes ``PhysicalStorageBuffer64``.
"""

from __future__ import annotations

import re

from ..semantics.device_addresses import DEVICE_CALL
from .spirv_values import SPIRVBuiltinLoweringError

__all__ = [
    "call_spirv_device_memory",
    "is_device_memory_call",
    "physical_memory_model",
]

_CAPABILITY = "PhysicalStorageBufferAddresses"
_ATOMICS = {
    "atomicAdd": "OpAtomicIAdd",
    "atomicAnd": "OpAtomicAnd",
    "atomicOr": "OpAtomicOr",
    "atomicXor": "OpAtomicXor",
    "atomicMin": ("OpAtomicSMin", "OpAtomicUMin"),
    "atomicMax": ("OpAtomicSMax", "OpAtomicUMax"),
    "atomicExchange": "OpAtomicExchange",
    "atomicCompSwap": "OpAtomicCompareExchange",
}
_NARROW = {"8": "StorageBuffer8BitAccess", "16": "StorageBuffer16BitAccess"}


def is_device_memory_call(name) -> bool:
    """Whether ``name`` is a function that :mod:`..semantics.device_addresses` writes."""
    return DEVICE_CALL.fullmatch(str(name or "")) is not None


def physical_memory_model(line, capabilities) -> str:
    """The ``OpMemoryModel`` ``line`` with the addressing model that device addresses need."""
    if _CAPABILITY not in capabilities:
        return line
    return line.replace(" Logical ", " PhysicalStorageBuffer64 ")


def call_spirv_device_memory(codegen, name, args):
    """Emit the read, write or atomic ``name`` of device memory at the address ``args[0]``."""
    match = DEVICE_CALL.fullmatch(name)
    verb, type_name = match["verb"], match["type"]
    if type_name.startswith(("float16", "f16")):
        raise SPIRVBuiltinLoweringError(
            name,
            "SPIR-V output has no 16-bit floating-point type to read device memory as",
            reason="device-memory-type",
        )
    value_type = codegen.map_crossgl_type(type_name)
    stored_type = value_type
    width = re.fullmatch(r"u?i(?:nt)?(8|16)(?:_t)?|[iu](8|16)vec([234])", type_name)
    if width is not None:
        bits = width[1] or width[2]
        codegen.require_capability(_NARROW[bits])
        codegen.require_extension(f"SPV_KHR_{bits}bit_storage")
        stored_type = codegen.register_primitive_type(f"stored_u{bits}")
        if width[3]:
            stored_type = codegen.register_vector_type(stored_type, int(width[3]))
    codegen.require_capability(_CAPABILITY)
    codegen.require_extension("SPV_KHR_physical_storage_buffer")
    pointer_type = codegen.register_pointer_type(stored_type, "PhysicalStorageBuffer")
    address = codegen.convert_value_to_type(
        args[0], codegen.register_primitive_type("uint64_t")
    )
    pointer = codegen.get_id()
    codegen.emit(f"%{pointer} = OpConvertUToPtr %{pointer_type.id} %{address.id}")
    if verb.startswith("atomic"):
        return _atomic(codegen, verb, value_type, type_name, pointer, args[1:])
    operands = f"{'Volatile|' if match['volatile'] else ''}Aligned {codegen.constant_values_by_id[args[1].id]}"
    if verb == "store":
        value = codegen.convert_value_to_type(args[2], value_type)
        if width is not None:
            value = _converted(codegen, "OpUConvert", stored_type, value)
        codegen.emit(f"OpStore %{pointer} %{value.id} {operands}")
        return codegen.register_constant(0, codegen.register_primitive_type("int"))
    result = codegen.get_id()
    codegen.emit(f"%{result} = OpLoad %{stored_type.id} %{pointer} {operands}")
    if width is not None:
        opcode = "OpUConvert" if type_name.startswith("u") else "OpSConvert"
        loaded = type(value_type)(result, stored_type.type)
        return _converted(codegen, opcode, value_type, loaded)
    return type(value_type)(result, value_type.type)


def _converted(codegen, opcode, result_type, value):
    """``value`` between the 32-bit type SPIR-V output computes with and the 8- or 16-bit type of its memory."""
    result = codegen.get_id()
    codegen.emit(f"%{result} = {opcode} %{result_type.id} %{value.id}")
    return type(result_type)(result, result_type.type)


def _atomic(codegen, verb, value_type, type_name, pointer, operands):
    if type_name.endswith("64_t"):
        codegen.require_capability("Int64Atomics")
    instruction = _ATOMICS[verb]
    if isinstance(instruction, tuple):
        instruction = instruction[type_name.startswith("u")]
    uint = codegen.register_primitive_type("uint")
    scope = codegen.spirv_scope_constant("Device")
    relaxed = codegen.register_constant(0, uint)
    values = [codegen.convert_value_to_type(value, value_type) for value in operands]
    semantics = f"%{relaxed.id}"
    if verb == "atomicCompSwap":
        # OpAtomicCompareExchange takes the new value before the compared one.
        semantics += f" %{relaxed.id}"
        values.reverse()
    result = codegen.get_id()
    arguments = " ".join(f"%{value.id}" for value in values)
    codegen.emit(
        f"%{result} = {instruction} %{value_type.id} %{pointer} %{scope.id} {semantics} {arguments}"
    )
    return type(value_type)(result, value_type.type)
