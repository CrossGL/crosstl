"""Reads and writes of device memory at a 64-bit address (:mod:`..semantics.device_addresses`) in C++-like output.

Metal, CUDA and HIP make a pointer from the address: ``*reinterpret_cast<device const float4*>(address)``.
The host stores the address the target's own API gives for the buffer: ``MTLBuffer.gpuAddress``, a ``CUdeviceptr``,
or a HIP device pointer. :mod:`..semantics.device_addresses` splits a vector whose place does not promise the alignment
of the target's vector type, so every pointer here is aligned for its type.
"""

from __future__ import annotations

from ..semantics.device_addresses import DEVICE_CALL, DeviceAddressError

__all__ = ["pointer_device_memory_call", "pointer_device_memory_type"]


_METAL_ATOMICS = {
    "atomicAdd": "atomic_fetch_add_explicit",
    "atomicAnd": "atomic_fetch_and_explicit",
    "atomicOr": "atomic_fetch_or_explicit",
    "atomicXor": "atomic_fetch_xor_explicit",
    "atomicMin": "atomic_fetch_min_explicit",
    "atomicMax": "atomic_fetch_max_explicit",
    "atomicExchange": "atomic_exchange_explicit",
}
_CUDA_ATOMICS = {
    "atomicAdd": "atomicAdd",
    "atomicAnd": "atomicAnd",
    "atomicOr": "atomicOr",
    "atomicXor": "atomicXor",
    "atomicMin": "atomicMin",
    "atomicMax": "atomicMax",
    "atomicExchange": "atomicExch",
    "atomicCompSwap": "atomicCAS",
}


def pointer_device_memory_type(name):
    """The CrossGL type a read of device memory gives, or ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(str(name or ""))
    return None if match is None or match["verb"] == "store" else match["type"]


def pointer_device_memory_call(codegen, name, arguments, metal=False):
    """The Metal, or CUDA and HIP, expression of the device memory function ``name``; ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(str(name or ""))
    if match is None:
        return None
    verb, space = match["verb"], "device " if metal else ""
    type_name = codegen.map_type(match["type"])
    address, *rest = (codegen.generate_expression(argument) for argument in arguments)

    def pointer(pointee):
        return f"reinterpret_cast<{space}{pointee}*>({address})"

    if verb.startswith("atomic"):
        if metal:
            if match["type"].endswith("64_t"):
                raise DeviceAddressError(
                    f"{verb} on 64-bit memory behind a buffer reference has no Metal translation",
                    target="metal",
                )
            if verb == "atomicCompSwap":
                codegen.required_pointer_atomic_compare_helpers.add(
                    ("device", type_name)
                )
                helper = codegen.pointer_atomic_compare_helper_name("device", type_name)
                return f"{helper}({', '.join([pointer(type_name), *rest])})"
            values = ", ".join([pointer(f"atomic_{type_name}"), *rest])
            return f"{_METAL_ATOMICS[verb]}({values}, memory_order_relaxed)"
        return f"{_CUDA_ATOMICS[verb]}({', '.join([pointer(type_name), *rest])})"
    volatile = "volatile " if match["volatile"] else ""
    if verb == "store":
        return f"(*{pointer(volatile + type_name)} = {rest[1]})"
    return f"(*{pointer('const ' + volatile + type_name)})"
