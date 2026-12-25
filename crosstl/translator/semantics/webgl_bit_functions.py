"""Bit, packing and exponent functions of GLSL ES 3.10, written as helpers for WebGL 2, which is GLSL ES 3.00.

``bitCount``, ``bitfieldReverse``, ``bitfieldExtract``, ``bitfieldInsert``, ``findLSB``, ``findMSB``, ``uaddCarry``,
``usubBorrow``, ``umulExtended``, ``imulExtended``, ``frexp``, ``ldexp`` and the four ``4x8`` packing functions first
appear in GLSL ES 3.10 (sections 8.3, 8.4 and 8.8). :func:`lower_webgl_bit_functions` rewrites each call for WebGL
into a call of a CrossGL helper that computes the same result from operations of GLSL ES 3.00, and adds the helpers a
program needs once, ahead of its functions. Vectors take the scalar helper lane by lane; the ``offset`` and ``bits``
of a bit field stay scalar.

- A leading bit is the exponent of the value converted to ``float``, taken from 16 bits at a time so that the
  conversion is exact.
- ``ldexp`` multiplies by up to three powers of two, each representable, so the result rounds only when it is
  subnormal. ``frexp`` reads the exponent from the bits; zero, infinities and NaN have exponent 0.

A call of a function the program defines itself, or with an operand whose type cannot be inferred, stays as it is; the
WebGL generator refuses the latter.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from .helpers import HELPER_MARK
from .hub_types import FLOAT32, INT32, UINT32, HubType, call_name, iter_functions
from .rewrite import clone
from .scoped_walk import ScopedWalker

__all__ = ["FUNCTIONS", "PREFIX", "lower_webgl_bit_functions"]

PREFIX = "cgl_es300_"
_MARK = "webgl_bit_functions"
_LANE_NAMES = "xyzw"
_SCALARS = {"i": "int", "u": "uint", "f": "float"}
_VECTORS = {"i": "ivec", "u": "uvec", "f": "vec"}

_LEADING = """int {p}msb(uint v) {{
    uint high = v >> 16u;
    if (v == 0u) {{
        return -1;
    }}
    if (high != 0u) {{
        return int(floatBitsToUint(float(high)) >> 23u) - 111;
    }}
    return int(floatBitsToUint(float(v)) >> 23u) - 127;
}}"""
_POWER = """float {p}power(int e) {{
    return uintBitsToFloat(uint(e + 127) << 23u);
}}"""
_COUNT = """int {n}(T value) {{
    uint v = uint(value);
    v = v - ((v >> 1u) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2u) & 0x33333333u);
    v = (v + (v >> 4u)) & 0x0f0f0f0fu;
    return int((v * 0x01010101u) >> 24u);
}}"""
_REVERSE = """T {n}(T value) {{
    uint v = uint(value);
    v = ((v >> 1u) & 0x55555555u) | ((v & 0x55555555u) << 1u);
    v = ((v >> 2u) & 0x33333333u) | ((v & 0x33333333u) << 2u);
    v = ((v >> 4u) & 0x0f0f0f0fu) | ((v & 0x0f0f0f0fu) << 4u);
    v = ((v >> 8u) & 0x00ff00ffu) | ((v & 0x00ff00ffu) << 8u);
    return T((v >> 16u) | (v << 16u));
}}"""
_EXTRACT = """T {n}(T value, int offset, int bits) {{
    if (bits == 0) {{
        return T(0);
    }}
    return (value << uint(32 - offset - bits)) >> uint(32 - bits);
}}"""
_INSERT = """T {n}(T base, T insert, int offset, int bits) {{
    if (bits == 0) {{
        return base;
    }}
    uint mask = (0xffffffffu >> uint(32 - bits)) << uint(offset);
    return T((uint(base) & ~mask) | ((uint(insert) << uint(offset)) & mask));
}}"""
_FIND_LSB = """int {n}(T value) {{
    uint v = uint(value);
    return {p}msb(v & (~v + 1u));
}}"""
_FIND_MSB_UNSIGNED = """int {n}(uint value) {{
    return {p}msb(value);
}}"""
_FIND_MSB_SIGNED = """int {n}(int value) {{
    return {p}msb(uint(value < 0 ? ~value : value));
}}"""
_ADD_CARRY = """uint {n}(uint x, uint y, out uint carry) {{
    uint total = x + y;
    carry = total < x ? 1u : 0u;
    return total;
}}"""
_SUBTRACT_BORROW = """uint {n}(uint x, uint y, out uint borrow) {{
    borrow = x < y ? 1u : 0u;
    return x - y;
}}"""
_MULTIPLY_HIGH = """uint {p}multiply_high(uint x, uint y) {{
    uint xl = x & 0xffffu;
    uint xh = x >> 16u;
    uint yl = y & 0xffffu;
    uint yh = y >> 16u;
    uint middle = xh * yl + ((xl * yl) >> 16u);
    uint low = xl * yh + (middle & 0xffffu);
    return xh * yh + (middle >> 16u) + (low >> 16u);
}}"""
_MULTIPLY_UNSIGNED = """void {n}(uint x, uint y, out uint msb, out uint lsb) {{
    uint high = {p}multiply_high(x, y);
    lsb = x * y;
    msb = high;
}}"""
_MULTIPLY_SIGNED = """void {n}(int x, int y, out int msb, out int lsb) {{
    uint high = {p}multiply_high(uint(x), uint(y));
    high = high - (x < 0 ? uint(y) : 0u) - (y < 0 ? uint(x) : 0u);
    lsb = int(uint(x) * uint(y));
    msb = int(high);
}}"""
_LDEXP = """float {n}(float x, int e) {{
    int first = clamp(e, -126, 127);
    int second = clamp(e - first, -126, 127);
    int third = clamp(e - first - second, -126, 127);
    return ((x * {p}power(first)) * {p}power(second)) * {p}power(third);
}}"""
_FREXP = """float {n}(float x, out int e) {{
    uint v = floatBitsToUint(x);
    uint exponent = (v >> 23u) & 255u;
    int bias = 126;
    e = 0;
    if (exponent == 255u || (v & 0x7fffffffu) == 0u) {{
        return x;
    }}
    if (exponent == 0u) {{
        v = floatBitsToUint(x * 16777216.0);
        exponent = (v >> 23u) & 255u;
        bias = 150;
        if (exponent == 0u) {{
            return x;
        }}
    }}
    e = int(exponent) - bias;
    return uintBitsToFloat((v & 0x807fffffu) | 0x3f000000u);
}}"""
# HLSL's frexp stores the exponent as a float.
_FREXP_FLOAT = """float {n}(float x, out float e) {{
    int exponent = 0;
    float fraction = {p}frexp(x, exponent);
    e = float(exponent);
    return fraction;
}}"""
_PACK_UNSIGNED = """uint {n}(vec4 v) {{
    uvec4 b = uvec4(round(clamp(v, 0.0, 1.0) * 255.0));
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}}"""
_PACK_SIGNED = """uint {n}(vec4 v) {{
    uvec4 b = uvec4(ivec4(round(clamp(v, -1.0, 1.0) * 127.0)));
    return (b.x & 255u) | ((b.y & 255u) << 8u) | ((b.z & 255u) << 16u) | (b.w << 24u);
}}"""
_UNPACK_UNSIGNED = """vec4 {n}(uint p) {{
    return vec4(float(p & 255u), float((p >> 8u) & 255u), float((p >> 16u) & 255u), float(p >> 24u)) / 255.0;
}}"""
_UNPACK_SIGNED = """vec4 {n}(uint p) {{
    int x = int(p << 24u) >> 24u;
    int y = int(p << 16u) >> 24u;
    int z = int(p << 8u) >> 24u;
    int w = int(p) >> 24u;
    return clamp(vec4(float(x), float(y), float(z), float(w)) / 127.0, -1.0, 1.0);
}}"""


class _Function:
    """One function: its scalar definition per operand kind, and how its operands and result vary with the lanes."""

    def __init__(self, sources, operands, result, *, needs=(), vectors=True):
        self.sources = sources if isinstance(sources, dict) else {"": sources}
        # Per operand: its kind (``T`` for the first operand's), ``!`` when it is written, ``1`` when it stays scalar.
        self.operands = operands.split()
        self.result = result
        self.needs = needs
        self.vectors = vectors


_EITHER = "iu"


def _either(source):
    return dict.fromkeys(_EITHER, source)


FUNCTIONS = {
    "bitCount": _Function(_either(_COUNT), "T", "i"),
    "bitfieldReverse": _Function(_either(_REVERSE), "T", "T"),
    "bitfieldExtract": _Function(_either(_EXTRACT), "T i1 i1", "T"),
    "bitfieldInsert": _Function(_either(_INSERT), "T T i1 i1", "T"),
    "findLSB": _Function(_either(_FIND_LSB), "T", "i", needs=(_LEADING,)),
    "findMSB": _Function(
        {"i": _FIND_MSB_SIGNED, "u": _FIND_MSB_UNSIGNED}, "T", "i", needs=(_LEADING,)
    ),
    "uaddCarry": _Function(_ADD_CARRY, "u u u!", "u"),
    "usubBorrow": _Function(_SUBTRACT_BORROW, "u u u!", "u"),
    "umulExtended": _Function(
        _MULTIPLY_UNSIGNED, "u u u! u!", "", needs=(_MULTIPLY_HIGH,)
    ),
    "imulExtended": _Function(
        _MULTIPLY_SIGNED, "i i i! i!", "", needs=(_MULTIPLY_HIGH,)
    ),
    "ldexp": _Function(_LDEXP, "f i", "f", needs=(_POWER,)),
    "frexp": _Function(_FREXP, "f i!", "f"),
    "frexpFloat": _Function(
        _FREXP_FLOAT, "f f!", "f", needs=(_FREXP.replace("{n}", "{p}frexp"),)
    ),
    "packUnorm4x8": _Function(_PACK_UNSIGNED, "f", "u", vectors=False),
    "packSnorm4x8": _Function(_PACK_SIGNED, "f", "u", vectors=False),
    "unpackUnorm4x8": _Function(_UNPACK_UNSIGNED, "u", "f", vectors=False),
    "unpackSnorm4x8": _Function(_UNPACK_SIGNED, "u", "f", vectors=False),
}
_LANES = {"packUnorm4x8": (4, 1), "packSnorm4x8": (4, 1)}
_LANES |= {"unpackUnorm4x8": (1, 4), "unpackSnorm4x8": (1, 4)}
_SCALAR_TYPES = {"i": INT32, "u": UINT32, "f": FLOAT32}


def _spelled(kind, lanes):
    return _SCALARS[kind] if lanes == 1 else f"{_VECTORS[kind]}{lanes}"


def _helper_name(name, kind, lanes):
    suffix = f"_{kind}" if len(FUNCTIONS[name].sources) > 1 else ""
    return f"{PREFIX}{name}{suffix}" + (f"_v{lanes}" if lanes > 1 else "")


def _scalar_source(name, kind):
    function = FUNCTIONS[name]
    text = function.sources[kind if kind in function.sources else ""]
    text = text.format(n=_helper_name(name, kind, 1), p=PREFIX)
    return re.sub(r"\bT\b", _SCALARS[kind], text)


def _vector_source(name, kind, lanes):
    """The lane-by-lane form of the scalar helper; written operands collect their lanes in locals of their own."""
    function = FUNCTIONS[name]
    parameters, scalar = [], _helper_name(name, kind, 1)
    for index, operand in enumerate(function.operands):
        of = kind if operand[0] == "T" else operand[0]
        spelled = _spelled(of, 1 if operand.endswith("1") else lanes)
        parameters.append(
            ("out " if operand.endswith("!") else "") + f"{spelled} a{index}"
        )
    lines, results = [], []
    for lane in _LANE_NAMES[:lanes]:
        arguments = []
        for index, operand in enumerate(function.operands):
            if operand.endswith("!"):
                lines.append(f"{_SCALARS[operand[0]]} o{index}{lane};")
                arguments.append(f"o{index}{lane}")
            else:
                arguments.append(
                    f"a{index}" + ("" if operand.endswith("1") else f".{lane}")
                )
        value = f"{scalar}({', '.join(arguments)})"
        if function.result:
            result = kind if function.result == "T" else function.result
            lines.append(f"{_SCALARS[result]} r{lane} = {value};")
            results.append(f"r{lane}")
        else:
            lines.append(f"{value};")
    for index, operand in enumerate(function.operands):
        if operand.endswith("!"):
            values = ", ".join(f"o{index}{lane}" for lane in _LANE_NAMES[:lanes])
            lines.append(f"a{index} = {_spelled(operand[0], lanes)}({values});")
    returned = "void"
    if results:
        returned = _spelled(result, lanes)
        lines.append(f"return {returned}({', '.join(results)});")
    body = "\n".join(f"    {line}" for line in lines)
    return (
        f"{returned} {_helper_name(name, kind, lanes)}({', '.join(parameters)}) {{\n"
        f"{body}\n}}"
    )


@functools.lru_cache(maxsize=None)
def _parsed(source):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(
        "shader __cgl_rule_helpers {\n" + source + "\n}\n"
    )
    (function,) = program.functions
    return function


class _Calls(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.sources = []

    def visit(self, node):
        name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
        function = FUNCTIONS.get(name)
        arguments = getattr(node, "arguments", None) or []
        if (
            function is None
            or name in self.scope.functions
            or len(arguments) != len(function.operands)
        ):
            return
        value = self.scope.infer(arguments[0])
        kind = function.operands[0]
        if value is None or (
            value.kind != kind if kind != "T" else value.kind not in _EITHER
        ):
            return
        if value.bits != 32 or value.lanes != _LANES.get(name, (value.lanes,))[0]:
            return
        if name == "frexp":
            exponent = self.scope.infer(arguments[1])
            if exponent is None or exponent.lanes != value.lanes:
                return
            if exponent.kind == "f":
                name, function = "frexpFloat", FUNCTIONS["frexpFloat"]
        kind, lanes = value.kind, value.lanes if function.vectors else 1
        needed = [text.format(p=PREFIX) for text in function.needs]
        needed.append(_scalar_source(name, kind))
        if lanes > 1:
            needed.append(_vector_source(name, kind, lanes))
        self.sources += [source for source in needed if source not in self.sources]
        node.function = node.name = A.IdentifierNode(_helper_name(name, kind, lanes))
        if function.result:
            result = kind if function.result == "T" else function.result
            node.annotations["cgl_rule_type"] = HubType(
                result, 32, _LANES.get(name, (0, lanes))[1]
            )


def lower_webgl_bit_functions(program, target) -> None:
    """Write the GLSL ES 3.10 functions of ``program`` as helpers when ``target`` is WebGL."""
    if str(target or "").lower() != "webgl" or not isinstance(program, A.ShaderNode):
        return
    functions = getattr(program, "functions", None)
    if not isinstance(functions, list) or any(
        str(getattr(function, "name", "")).startswith(PREFIX)
        for function in iter_functions(program)
    ):
        return
    walker = _Calls(program)
    walker.run_program()
    added = [clone(_parsed(source)) for source in walker.sources]
    for function in added:
        function.annotations[HELPER_MARK] = _MARK
    functions[0:0] = added
