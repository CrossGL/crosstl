"""Atomics on ``float`` values in OpenCL C 1.2, which only exchanges them (section 6.12.11).

The word that holds the value is compared and exchanged as an ``int`` until no other work-item changed it. A compare
and exchange compares the bits of the values, as HLSL's ``InterlockedCompareExchangeFloatBitwise`` does.
"""

from __future__ import annotations

from .opencl_generic_atomics import atomic_function

__all__ = ["FLOAT_WORD_ATOMICS", "float_atomic"]

_UPDATES = {
    "atomicAdd": "held + operand",
    "atomicSub": "held - operand",
    "atomicMin": "fmin(held, operand)",
    "atomicMax": "fmax(held, operand)",
}
FLOAT_WORD_ATOMICS = frozenset(
    {
        *_UPDATES,
        "atomicLoad",
        "atomicCompSwap",
        "atomicCompareExchangeWeak",
        "atomicCompareExchangeStrong",
    }
)


def float_atomic(gen, name, space):
    """The helper that performs ``name`` on a ``float`` in ``space``, ``__global``, ``__local`` or, for generic memory, empty."""
    return gen.require_built_helper(
        ("float_atomic", name, space),
        lambda: _helper(
            name,
            space,
            atomic_function(gen, "atomic_or", "int", space),
            atomic_function(gen, "atomic_cmpxchg", "int", space),
        ),
    )


def _helper(name, space, combine, exchange):
    function = f"cgl_{name}_{space.strip('_') or 'generic'}_float"
    word = f"(volatile {f'{space} '.lstrip()}int*)object"
    head = f"float {function}(volatile {f'{space} '.lstrip()}float* object"
    if name == "atomicLoad":
        return function, f"{head}) {{\n    return as_float({combine}({word}, 0));\n}}"
    if name == "atomicCompSwap":
        return (
            function,
            f"{head}, float compare, float desired) {{\n"
            f"    return as_float({exchange}({word}, as_int(compare), as_int(desired)));\n}}",
        )
    return (
        function,
        f"{head}, float operand) {{\n"
        f"    int seen = {combine}({word}, 0);\n"
        "    while (true) {\n"
        "        float held = as_float(seen);\n"
        f"        int found = {exchange}({word}, seen, as_int({_UPDATES[name]}));\n"
        "        if (found == seen) {\n"
        "            return held;\n"
        "        }\n"
        "        seen = found;\n"
        "    }\n"
        "}",
    )
