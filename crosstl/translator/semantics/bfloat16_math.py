"""Math functions of bfloat16 operands on the targets whose generators hold the type.

HLSL, GLSL, SPIR-V, WGSL and Slang output keep a bfloat16 value as such and know how to compute some functions on it.
:func:`compute_bfloat16_math` writes the others on the binary32 values: ``clamp(x, y, z)`` becomes
``bfloat16(clamp(float(x), float(y), float(z)))``. The operands convert without a loss and the result rounds once, to
the nearest bfloat16, as in :mod:`.bfloat16_values`, whose types this pass uses.
"""

from __future__ import annotations

from .. import ast as A
from .bfloat16_values import (
    _ARITHMETIC,
    _MATH,
    _MOVES,
    _OPERATIONS,
    _TO_VALUE,
    BFLOAT16_WORD_TARGETS,
    _lanes_of,
    _lanes_of_name,
    _Lowering,
    _marked,
    mentions_bfloat16,
)
from .half import _INTEGER_OPERAND, _SCALAR_RESULT
from .hub_types import BOOL, call_name
from .rewrite import call, set_child

__all__ = ["compute_bfloat16_math"]

# The functions that no generator writes for bfloat16 operands: :mod:`.portable_math` needs a type it knows.
_EVERYWHERE = frozenset({"copysign", "fdim", "sinpi", "cospi", "tanpi"})
# What the HLSL generator computes itself, for scalars and vectors, and for scalars alone.
_HLSL = frozenset(
    "abs acos asin atan ceil cos cosh exp fabs floor fma fmod log log10 log2 max min round rsqrt sin sinh sqrt tan "
    "tanh trunc exp10 powr max3 min3 median3 dot length distance normalize cross".split()
)
_HLSL_SCALAR = frozenset("acosh asinh atanh atan2 pow".split())

_FUNCTIONS = _MATH | _EVERYWHERE | {"select"}


def compute_bfloat16_math(program, target) -> None:
    """Write the calls in ``program`` that ``target`` has no bfloat16 form for on binary32 values, in place."""
    target = str(target or "").lower()
    if target == "metal" or target in BFLOAT16_WORD_TARGETS:
        return
    if mentions_bfloat16(program):
        _FloatMath(program, target).run()


class _FloatMath(_Lowering):
    """The types of :class:`.bfloat16_values._Lowering`, with no other value changed."""

    def check_overloads(self):
        pass

    def retype(self):
        pass

    def step(self, node):
        return None

    def fit(self, value, declared):
        return value

    def rewrite(self, node):
        lanes = 0
        if isinstance(node, A.FunctionCallNode):
            return self.call(node)
        if isinstance(node, A.BinaryOpNode) and node.op in _ARITHMETIC:
            lanes = self.common_lanes([node.left, node.right])
        elif isinstance(node, A.UnaryOpNode) and node.op in ("+", "-"):
            lanes = self.lanes(node.operand)
        elif isinstance(node, A.CastNode):
            lanes = _lanes_of(node.target_type)
        elif isinstance(node, _OPERATIONS) and str(node.operation) in _MOVES:
            lanes = self.lanes((node.arguments or [None])[0])
        return _marked(node, lanes) if lanes else node

    def common_lanes(self, operands):
        """The lanes of the bfloat16 result of ``operands``, integers among them; 0 for a result of another type."""
        lanes = [self.lanes(operand) for operand in operands]
        if not any(lanes):
            return 0
        for index, operand in enumerate(operands):
            if not lanes[index]:
                hub = self.infer(operand)
                if hub is None or hub.kind == "f" or hub == BOOL:
                    return 0
                lanes[index] = hub.lanes
        return max(lanes)

    def call(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        lanes = _lanes_of_name(name) or int(bool(_TO_VALUE.fullmatch(name)))
        if lanes:
            return _marked(node, lanes)
        if name in self.functions:
            return node
        if name == "nextafter" and any(map(self.lanes, arguments)):
            self.refuse("'nextafter'", node)  # The next binary32 value rounds back.
        if name not in _FUNCTIONS:
            return node
        kept = _INTEGER_OPERAND.get(name)
        if name == "select":
            kept = 2
        lanes = self.common_lanes(
            [value for index, value in enumerate(arguments) if index != kept]
        )
        if not lanes:
            return node
        result = 1 if name in _SCALAR_RESULT else lanes
        if not self.computed_in_float(name, lanes):
            return _marked(node, result)
        for index, argument in enumerate(arguments):
            if index == kept:
                continue
            given = self.lanes(argument)
            if not given:
                given = self.infer(argument).lanes
                argument = call(_vector("bfloat16", given), [argument])
            number = call(_vector("float", given), [argument])
            set_child(node, "arguments", index, number)
        if name == "mad":
            left, right, added = node.arguments
            node = A.BinaryOpNode(A.BinaryOpNode(left, "*", right), "+", added)
        return _marked(call(_vector("bfloat16", result), [node]), result)

    def computed_in_float(self, name, lanes):
        if name in _EVERYWHERE:
            return True
        if self.target == "directx":
            return name not in _HLSL and (lanes > 1 or name not in _HLSL_SCALAR)
        return self.target == "vulkan" and name == "mad"


def _vector(scalar, lanes):
    if lanes == 1:
        return scalar
    return f"{'vec' if scalar == 'float' else 'bfloat16vec'}{lanes}"
