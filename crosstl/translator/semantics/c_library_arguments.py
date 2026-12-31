"""CUDA's and HIP's ``abs``, ``min`` and ``max`` of 8- and 16-bit integers.

CUDA declares these functions for ``int``, ``long`` and wider integers only, so C++ promotes a smaller argument, and
the result is an ``int``: ``min(a, b) * 70000`` of two ``unsigned short`` computes with signed numbers, and
``f(abs(a))`` calls ``f(int)``. Metal, OpenCL C, HLSL and CrossGL have such a function for each type.
:func:`promote_c_library_arguments` writes the promotion, ``min(int(a), int(b))``, for every later pass and target.

A ``uint`` beside the small integer selects the function for ``unsigned int``, whose arguments convert as in arithmetic.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["FUNCTIONS", "promote_c_library_arguments"]

FUNCTIONS = {"abs": 1, "min": 2, "max": 2}
_SOURCES = frozenset({"cuda", "hip"})


class _Arguments(ScopedWalker):
    infers_locals = True

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if (
            FUNCTIONS.get(name) != len(node.arguments or [])
            or name in self.scope.functions
        ):
            return
        types = [self.scope.infer(argument) for argument in node.arguments]
        if not all(
            value is not None
            and value.lanes == 1
            and (value.kind in "iu" and value.bits < 32 or value.kind == "i")
            for value in types
        ):
            return
        for index, value in enumerate(types):
            if value.bits < 32:
                node.arguments[index] = call("int", [node.arguments[index]])


def promote_c_library_arguments(program, source) -> None:
    """Convert the small integers that ``abs``, ``min`` and ``max`` of a CUDA or HIP ``program`` take to ``int``."""
    if source in _SOURCES and isinstance(program, A.ShaderNode):
        _Arguments(program).run_program()
