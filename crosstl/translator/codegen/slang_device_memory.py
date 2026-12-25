"""Slang output of reads and writes of device memory at a 64-bit address (:mod:`..semantics.device_addresses`).

A pointer cast from the address reads the memory: ``loadAligned<16>((float4*)(address))``. Slang's plain ``*pointer``
promises the alignment of the type, which a tightly packed block does not have.
"""

from __future__ import annotations

from ..semantics.device_addresses import DEVICE_CALL, DeviceAddressError

__all__ = ["slang_device_memory_call", "slang_device_memory_type"]

_ATOMIC_METHODS = {
    "atomicAdd": "add",
    "atomicAnd": "and",
    "atomicOr": "or",
    "atomicXor": "xor",
    "atomicMin": "min",
    "atomicMax": "max",
    "atomicExchange": "exchange",
    "atomicCompSwap": "compareExchange",
}


def slang_device_memory_type(name):
    """The type a read of device memory gives, or ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(str(name or ""))
    return None if match is None or match["verb"] == "store" else match["type"]


def slang_device_memory_call(codegen, name, arguments):
    """The Slang expression of the device memory function ``name``, or ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(str(name or ""))
    if match is None:
        return None
    if match["volatile"]:
        raise DeviceAddressError(
            "a coherent or volatile buffer reference block has no Slang translation: Slang's pointers have neither",
            target="slang",
        )
    type_name = codegen.convert_type(match["type"])
    address, *rest = (codegen.generate_expression(argument) for argument in arguments)
    method = _ATOMIC_METHODS.get(match["verb"])
    if method is not None:
        return f"((Atomic<{type_name}>*)({address}))->{method}({', '.join(rest)})"
    alignment = arguments[1].value
    values = "".join(f", {value}" for value in rest[1:])
    return f"{match['verb']}Aligned<{alignment}>(({type_name}*)({address}){values})"
