"""The mathematical functions of ``std::``, ``cuda::std::`` and ``hip::std::`` under the names CUDA declares them.

CUDA and HIP declare the functions of ``<cmath>`` and ``<algorithm>``'s ``min`` and ``max`` for device code at global
scope, with the overloads of the C++ library, so ``std::log2(x)`` there is ``log2(x)``.
"""

from __future__ import annotations

import re

from ..common_ast import CastNode, FunctionCallNode
from .function_templates import _split_top_level
from .record_types import walk

__all__ = ["name_standard_functions"]

_FUNCTIONS = frozenset("""
    abs acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc exp exp2 expm1 fabs fdim floor fma
    fmax fmin fmod frexp hypot ilogb isfinite isinf isnan isnormal ldexp lgamma llrint llround log log10 log1p log2
    logb lrint lround max min modf nearbyint nextafter pow remainder remquo rint round scalbln scalbn signbit sin sinh
    sqrt tan tanh tgamma trunc
    """.split())
_CALLEE = re.compile(
    r"(?:::)?(?P<space>(?:\w+::)*)(?P<name>\w+)\s*(?:<(?P<type>.*)>)?\s*", re.DOTALL
)
_SPACES = frozenset({"std::", "cuda::std::", "hip::std::", "thrust::"})


def _spaces(program):
    """The spellings of a library namespace in ``program``, with its namespace aliases."""
    found = set(_SPACES)
    for alias, target in (getattr(program, "namespace_aliases", None) or {}).items():
        while target.startswith("::"):
            target = target[2:]
        if f"{target}::" in _SPACES:
            found.add(f"{alias}::")
    return found


def name_standard_functions(program):
    """Drop the namespace from the calls of ``program``, but for a function that the program declares too."""
    calls = [
        (node, match)
        for node in walk(program)
        if isinstance(node, FunctionCallNode)
        and isinstance(node.name, str)
        and "::" in node.name
        for match in [_CALLEE.fullmatch(node.name)]
        if match is not None and match["name"] in _FUNCTIONS and match["space"]
    ]
    if not calls:
        return
    spaces = _spaces(program)
    own = {
        str(item.name)
        for field in ("functions", "statements")
        for item in getattr(program, field, None) or []
        if getattr(item, "body", None) is not None and hasattr(item, "name")
    }
    for node, match in calls:
        name = match["name"]
        if match["space"] not in spaces or name in own:
            continue
        if match["type"] is not None:
            # ``std::max<float>(a, b)`` converts its arguments.
            types = _split_top_level(match["type"])
            if name not in ("min", "max") or len(types) != 1:
                continue
            node.args = [CastNode(types[0].strip(), item) for item in node.args or []]
        node.name = name
