"""OpenCL C output of reads and writes of device memory at a 64-bit address (:mod:`..semantics.device_addresses`).

A pointer cast from the address reads the memory: ``*(__global const float4*)(address)``. OpenCL C has the conversion
(section 6.3.2.3 of C99) on a device whose ``cl_device_address_bits`` is 64; the host stores what
``clGetMemObjectInfo`` gives for ``CL_MEM_DEVICE_ADDRESS_EXT``, or a shared virtual memory pointer.
"""

from __future__ import annotations

from ..semantics.device_addresses import DEVICE_CALL
from ..semantics.hub_types import type_from_name
from .opencl_builtins import convert
from .opencl_refusals import refuse
from .opencl_types import CLType, spell

__all__ = ["opencl_device_memory_call"]

_ATOMICS = {
    "atomicAdd": "atomic_add",
    "atomicAnd": "atomic_and",
    "atomicOr": "atomic_or",
    "atomicXor": "atomic_xor",
    "atomicMin": "atomic_min",
    "atomicMax": "atomic_max",
    "atomicExchange": "atomic_xchg",
    "atomicCompSwap": "atomic_cmpxchg",
}


def opencl_device_memory_call(gen, name, arguments):
    """``(text, type)`` of the device memory function ``name``, or ``None`` for another function."""
    match = DEVICE_CALL.fullmatch(name)
    if match is None:
        return None
    t, verb = CLType("value", type_from_name(match["type"])), match["verb"]
    address = gen.expression(arguments[0])[0]
    if verb == "load":
        volatile = "volatile " if match["volatile"] else ""
        return f"(*(__global const {volatile}{spell(t)}*)({address}))", t
    values = [
        convert(*gen.expression(argument), t)
        for argument in arguments[2 if verb == "store" else 1 :]
    ]
    if verb == "store":
        volatile = "volatile " if match["volatile"] else ""
        return (
            f"(*(__global {volatile}{spell(t)}*)({address}) = {values[0]})",
            CLType("void"),
        )
    if t.value.bits not in (32, 64) or (t.value.bits == 64 and t.is_float):
        refuse(f"function: {verb} of a {spell(t)} value has no OpenCL C atomic")
    pointer = f"(volatile __global {spell(t)}*)({address})"
    function = _ATOMICS[verb]
    if t.value.bits == 64:
        # cl_khr_int64_base_atomics and cl_khr_int64_extended_atomics
        function = function.replace("atomic_", "atom_")
    return f"{function}({', '.join([pointer, *values])})", t
