"""MSL's ``unpack_unorm2x16_to_half`` and ``unpack_snorm2x16_to_half``, written as conversions for the other targets.

The functions return the two normalized 16-bit components as ``half`` (MSL 4.1 section 6.16). The smallest non-zero
components, up to 3/65535 and 1/32767, are subnormal in ``half``, and there Apple's GPUs do not return what
``half2(unpack_unorm2x16_to_float(x))`` returns. So CrossGL read from Metal keeps the names, Metal output calls the
library function again, and :func:`lower_metal_half_unpacks` writes the correctly rounded conversion
``f16vec2(unpackUnorm2x16(x))`` for every other target. The forms of 8-bit components have no subnormal values: the
importer writes them as conversions (``backend/Metal/portable_builtins.py``).

A program that defines a function with one of these names keeps its calls.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["METAL_HALF_UNPACKS", "lower_metal_half_unpacks"]

# MSL name -> the CrossGL function that returns the same components as ``float``.
METAL_HALF_UNPACKS = {
    "unpack_unorm2x16_to_half": "unpackUnorm2x16",
    "unpack_snorm2x16_to_half": "unpackSnorm2x16",
}
_KEEPING_TARGETS = frozenset({"metal", "cgl", "crossgl", ""})


def lower_metal_half_unpacks(program, target) -> int:
    """Write ``program``'s calls of the two functions as conversions for ``target``; returns how many there were."""
    if str(target or "").lower() in _KEEPING_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    functions = list(iter_functions(program))
    names = set(METAL_HALF_UNPACKS) - {
        getattr(function, "name", None) for function in functions
    }
    return _rewrite(program, names) if names else 0


def _rewrite(node, names) -> int:
    changed = 0
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        changed += _rewrite(child, names)
        if not isinstance(child, A.FunctionCallNode):
            continue
        name = call_name(child)
        arguments = list(getattr(child, "arguments", None) or [])
        if name in names and len(arguments) == 1:
            unpacked = call(METAL_HALF_UNPACKS[name], arguments)
            set_child(node, field, key, call("f16vec2", [unpacked]))
            changed += 1
    return changed
