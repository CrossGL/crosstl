"""Slang output of reads and writes of device memory at a 64-bit address (:mod:`..semantics.device_addresses`).

A pointer cast from the address reads the memory: ``loadAligned<16>((float4*)(address))``. Slang's plain ``*pointer``
promises the alignment of the type, which a tightly packed block does not have.
"""

from __future__ import annotations

from ..semantics.device_addresses import DEVICE_CALL, DeviceAddressError

__all__ = [
    "slang_coherent_load",
    "slang_device_memory_call",
    "slang_device_memory_type",
]

_HALF_ADD_POINTERS = {
    "InterlockedAddF16Emulated": "half",
    "InterlockedAddF16x2": "half2",
}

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
    # A direct Slang import lowers device pointers to uint64_t addresses, while a typed
    # CrossGL pointer can go straight to the native intrinsic. Restore the former at the call.
    text = str(name or "")
    element = _HALF_ADD_POINTERS.get(text)
    if (
        element
        and name not in codegen.user_function_names
        and len(arguments) == 3
        and codegen.expression_result_type(arguments[0]) == "uint64_t"
    ):
        address, value, previous = (
            codegen.generate_expression(arg) for arg in arguments
        )
        return f"{name}(({element}*)({address}), {value}, {previous})"
    match = DEVICE_CALL.fullmatch(text)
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


def slang_coherent_load(codegen, node):
    """Keep a native load and its optional offset and memory scope, evaluating each argument once."""
    vector = node.slang_coherent_vector
    arguments = node.arguments
    element = codegen.convert_type(vector.element)
    values = [codegen.generate_expression(argument) for argument in arguments]
    if arguments and codegen.expression_result_type(arguments[0]) == "uint64_t":
        values[0] = f"({element}*)({values[0]})"
    load = f"coopVecLoadCoherent<{vector.count}, {element}>({', '.join(values)})"
    if getattr(node, "slang_coherent_lane", False):
        return load
    # Other cooperative operations consume the portable array representation.
    name = codegen.helper_function_name(f"cgl_unpack_{vector.struct}")
    codegen.register_helper_function(
        name,
        f"""{vector.struct} {name}(CoopVec<{element}, {vector.count}> value)
{{
    {vector.struct} result;
    for (int i = 0; i < {vector.count}; ++i)
        result.values[i] = value[i];
    return result;
}}""",
    )
    return f"{name}({load})"
