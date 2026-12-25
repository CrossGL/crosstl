"""``dot`` of integer vectors, for targets whose ``dot`` output takes only floating-point vectors.

HLSL and Slang define ``dot`` on integer vectors too (HLSL intrinsic reference, ``dot``: "float or int"), as the sum of
the component products, modulo 2^32. OpenCL C and the SPIR-V, Rust and Mojo generators have no integer form, and the
WGSL generator converted the operands to ``f32``, which rounds products above 2^24.

:func:`lower_integer_dots` makes such a call one of a CrossGL helper that adds the products, computed as unsigned
integers so that no target's rule for signed overflow applies. Operands of two integer types take their common type,
as in ``a * b``, also for the targets whose generators have an integer form (MSL, GLSL, CUDA and HIP). A call whose operand types cannot be inferred, or are not 32- or 64-bit integer vectors of one
length, is left to the generator, and so is a function the program defines itself.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .helpers import HELPER_MARK, _parse
from .hub_types import HubType, arithmetic_result, call_name, iter_functions
from .rewrite import call, clone
from .scoped_walk import ScopedWalker

__all__ = ["PREFIX", "lower_integer_dots"]

PREFIX = "cgl_rule_dot_"
_HELPER_TARGETS = frozenset({"wgsl", "rust", "mojo", "opencl", "vulkan", "spirv"})
# These take the call as it is written.
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "directx", "hlsl", "slang"})
_MARK = "integer_dot"
_TYPES = {
    ("i", 32): ("int", "ivec"),
    ("u", 32): ("uint", "uvec"),
    ("i", 64): ("int64_t", "i64vec"),
    ("u", 64): ("uint64_t", "u64vec"),
}


def lower_integer_dots(program, target) -> int:
    """Rewrite ``dot`` calls on integer vectors for ``target`` in place; returns how many were rewritten."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    walker = _IntegerDots(program, target in _HELPER_TARGETS)
    if "dot" in walker.scope.functions:
        return 0
    walker.run_program()
    defined = {getattr(function, "name", None) for function in iter_functions(program)}
    added = []
    for value in sorted(walker.needed, key=_helper_name):
        if _helper_name(value) not in defined:
            function = clone(_definition(value))
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program.functions[0:0] = added
    return walker.rewritten


def _helper_name(value):
    return f"{PREFIX}{value.kind}{value.bits}x{value.lanes}"


@functools.lru_cache(maxsize=None)
def _definition(value):
    """The parsed helper for vectors of type ``value``."""
    scalar, vector = _TYPES[(value.kind, value.bits)]
    unsigned = _TYPES[("u", value.bits)][0]
    products = " + ".join(
        f"{unsigned}(a.{lane}) * {unsigned}(b.{lane})" for lane in "xyzw"[: value.lanes]
    )
    vector = f"{vector}{value.lanes}"
    (function,) = _parse(
        "shader __cgl_rule_helpers {\n"
        f"{scalar} {_helper_name(value)}({vector} a, {vector} b) "
        f"{{ return {scalar}({products}); }}\n}}\n"
    )
    return function


class _IntegerDots(ScopedWalker):
    def __init__(self, program, uses_helpers):
        super().__init__(program)
        self.uses_helpers = uses_helpers
        self.needed: set[HubType] = set()
        self.rewritten = 0

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or call_name(node) != "dot":
            return
        arguments = list(node.arguments or [])
        types = [self.scope.infer(argument) for argument in arguments]
        if len(types) != 2 or None in types or types[0].lanes != types[1].lanes:
            return
        common = arithmetic_result(*types)
        integers = all((value.kind, value.bits) in _TYPES for value in types)
        if not integers or not 2 <= common.lanes <= 4:
            return
        vector = f"{_TYPES[(common.kind, common.bits)][1]}{common.lanes}"
        for index, value in enumerate(types):
            if value != common:
                # ``arguments`` and its ``args`` alias share one list.
                node.arguments[index] = call(vector, [arguments[index]])
        node.annotations["cgl_rule_type"] = common.scalar
        if self.uses_helpers:
            self.needed.add(common)
            node.function = node.name = A.IdentifierNode(_helper_name(common))
        self.rewritten += 1
