"""Atomic functions on ``float`` that Metal's ``atomic_float`` does not have.

MSL has no atomic minimum and maximum of a ``float``, and ``atomic_fetch_add_explicit`` takes an ``atomic_float`` in
threadgroup memory only from Metal 4.1 on (MSL 4.1 section 6.16.4.5). GLSL has them all (GL_EXT_shader_atomic_float
and GL_EXT_shader_atomic_float2). A helper therefore computes the new value from the one it observed and exchanges the
32-bit word that holds it until no other thread wrote in between. It returns the value it replaced.
"""

from __future__ import annotations

from .metal_buffer_coherence import memory_helper_token

__all__ = ["emit_metal_float_atomic_helpers", "metal_float_atomic_call"]

_UPDATES = {
    "fetch_min": ("min", "min(as_type<float>(word), value)"),
    "fetch_max": ("max", "max(as_type<float>(word), value)"),
    "fetch_add": ("add", "as_type<float>(word) + value"),
}


def metal_float_atomic_call(codegen, operation, address_space, pointer, value):
    """The call that applies ``operation`` to the ``float`` at ``pointer``, or ``None`` when Metal has the function.

    ``address_space`` holds the qualifiers of the memory, such as ``"device"`` or ``"coherent device"``.
    """
    if operation not in _UPDATES:
        return None
    if operation == "fetch_add" and address_space != "threadgroup":
        return None
    codegen.metal_float_atomic_helpers.add((address_space, operation))
    return f"{_helper_name(address_space, operation)}({pointer}, {value})"


def _helper_name(address_space, operation):
    return f"__crossgl_{memory_helper_token(address_space)}atomic_{_UPDATES[operation][0]}_float"


def emit_metal_float_atomic_helpers(codegen):
    """The helpers that the calls written so far need."""
    return "".join(
        f"static float {_helper_name(address_space, operation)}"
        f"({address_space} float* target, float value) {{\n"
        f"    {address_space} atomic_uint* atomicTarget = "
        f"reinterpret_cast<{address_space} atomic_uint*>(target);\n"
        "    uint word = atomic_load_explicit(atomicTarget, memory_order_relaxed);\n"
        "    while (!atomic_compare_exchange_weak_explicit(atomicTarget, &word, "
        f"as_type<uint>({_UPDATES[operation][1]}), "
        "memory_order_relaxed, memory_order_relaxed)) {\n"
        "    }\n"
        "    return as_type<float>(word);\n"
        "}\n\n"
        for address_space, operation in sorted(codegen.metal_float_atomic_helpers)
    )
