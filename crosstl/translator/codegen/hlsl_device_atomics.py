"""Integer atomics on Vulkan physical storage pointers in HLSL output."""

from __future__ import annotations


def hlsl_device_atomic(codegen, operation, element, arguments):
    """Return the old value and evaluate each argument once, including the address."""
    name = f"cgl_device_{operation}_{element}"
    while name in codegen.hlsl_atomic_reserved_names:
        name += "_"
    helpers = codegen.hlsl_byte_address_atomic_helpers
    if name not in helpers:
        compare = operation == "atomicCompSwap"
        method = "CompareExchange" if compare else operation[len("atomic") :]
        parameters = f"{element} compareValue, " if compare else ""
        values = "compareValue, " if compare else ""
        # Atomic scalar addresses must be naturally aligned. Applying the intrinsic
        # to Get() itself keeps DXC from copying the word into a local variable.
        alignment = 8 if element in ("int64_t", "uint64_t") else 4
        pointer = f"vk::BufferPointer<{element}, {alignment}>(address).Get()"
        helpers[name] = (
            f"{element} {name}(uint64_t address, {parameters}{element} value) {{\n"
            f"    {element} original;\n"
            f"    Interlocked{method}({pointer}, {values}value, original);\n"
            "    return original;\n"
            "}\n\n"
        )
    values = ", ".join(codegen.generate_expression(arg) for arg in arguments)
    return f"{name}({values})"
