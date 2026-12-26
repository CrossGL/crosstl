"""CUDA's and HIP's wrapping counters, ``atomicInc`` and ``atomicDec``, for the targets without such atomics.

``atomicInc(object, limit)`` stores ``object >= limit ? 0 : object + 1`` and ``atomicDec(object, limit)`` stores
``object == 0 || object > limit ? limit : object - 1``; both return the value before (CUDA Programming Guide, "Atomic
Functions"). :func:`lower_wrapping_counters` writes them as a generated function that compares and exchanges the object
until no other thread changed it.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_definitions import parsed_function
from .hub_types import call_name, iter_functions
from .rewrite import clone

__all__ = ["WRAPPING_COUNTERS", "lower_wrapping_counters"]

_KEEPING_TARGETS = frozenset({"cuda", "hip", "cgl", "crossgl", ""})
WRAPPING_COUNTERS = {
    "atomicInc": "(seen >= limit) ? 0u : (seen + 1u)",
    "atomicDec": "((seen == 0u) || (seen > limit)) ? limit : (seen - 1u)",
}
_DEFINITION = """
u32 {name}(ptr<u32> object, u32 limit) {{
    var seen: u32 = atomicAdd(object[0], 0u);
    while (true) {{
        var next: u32 = {next};
        var found: u32 = atomicCompareExchange(object[0], seen, next);
        if (found == seen) {{ return seen; }}
        seen = found;
    }}
    return seen;
}}
"""


def lower_wrapping_counters(program, target) -> int:
    """Rewrite the calls in ``program`` that ``target`` has no function for; returns how many there were."""
    if str(target or "").lower() in _KEEPING_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    functions = list(iter_functions(program))
    own = {function.name for function in functions}
    names, count = {}, 0
    for function in functions:
        for node in function.walk():
            name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
            if name not in WRAPPING_COUNTERS or name in own or len(node.arguments) != 2:
                continue
            made = names.setdefault(name, _fresh(f"cgl_{name}", own))
            place = node.arguments[0]
            node.function = A.IdentifierNode(made)
            node.arguments[0] = A.UnaryOpNode("&", place)
            count += 1
    program.functions[:0] = [
        clone(
            parsed_function(_DEFINITION.format(name=made, next=WRAPPING_COUNTERS[name]))
        )
        for name, made in names.items()
    ]
    return count


def _fresh(name, taken):
    while name in taken:
        name += "_"
    return name
