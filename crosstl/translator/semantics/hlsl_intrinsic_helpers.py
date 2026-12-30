"""HLSL intrinsics that a target does not define, written as CrossGL helper functions.

HLSL has functions that no other language declares under any name: ``lit``, ``dot2add``, ``msad4``,
``D3DCOLORtoUBYTE4``, the packed byte functions of shader model 6.6 (``pack_u8``, ``unpack_s8s32``,
``dot4add_u8packed`` and so on), and the conversions ``f16tof32``, ``f32tof16`` and ``asdouble``. Some generators
write a few of them with functions of their own target; :data:`_NATIVE` lists those.

:func:`lower_hlsl_intrinsics` turns every other call into a call of a CrossGL helper with the documented result, and
adds the helpers the program needs once, ahead of its functions. An argument of another type is converted to the
parameter's, as HLSL does. A function the program defines itself under one of these names is left alone, and so is a
call whose argument count, or for the functions that take scalars and vectors whose argument type, is not known: the
generator refuses that.

The integer results are exact. ``f32tof16`` rounds to the nearest value, ties to even, where the helper converts the
bits itself, which it does for the targets without ``packHalf2x16``.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from .helpers import HELPER_MARK, _parse, is_helper
from .hub_types import HubType, call_name, iter_functions
from .rewrite import call, clone
from .scoped_walk import ScopedWalker

__all__ = ["PREFIX", "helper_program_source", "lower_hlsl_intrinsics"]

PREFIX = "cgl_rule_hlsl_"
_MARK = "hlsl_intrinsic_helpers"
_BYTES = frozenset(
    {
        "pack_u8", "pack_s8", "pack_clamp_u8", "pack_clamp_s8", "unpack_u8u32", "unpack_s8s32",
        "dot4add_u8packed", "dot4add_i8packed",
    }
)  # fmt: skip
_HALVES = frozenset({"f16tof32", "f32tof16"})
_EVERYTHING = frozenset({None})
# Target -> the functions its generator writes itself, or leaves to a refusal that names the missing type.
_NATIVE = {
    "": _EVERYTHING,
    "cgl": _EVERYTHING,
    "crossgl": _EVERYTHING,
    "directx": _EVERYTHING,
    "hlsl": _EVERYTHING,
    "opengl": _BYTES | _HALVES | {"asdouble"},
    "metal": _BYTES | {"asdouble"},
    "wgsl": _BYTES | _HALVES | {"asdouble"},
    "cuda": frozenset({"asdouble"}),
    "hip": frozenset({"asdouble"}),
    "opencl": frozenset({"asdouble"}),
    "mojo": frozenset({"asdouble"}),
}
_NATIVE["glsl"] = _NATIVE["opengl"]
# GLSL ES 3.00 has packHalf2x16, and packUnorm4x8 only from 3.10.
_NATIVE["webgl"] = _HALVES
# Targets whose generators have no packHalf2x16 and unpackHalf2x16.
_CONVERTS_HALF_BITS = frozenset({"cuda", "hip", "opencl", "mojo"})

_INT = HubType("i", 32)
_UINT = HubType("u", 32)
_FLOAT = HubType("f", 32)
_HALF2 = HubType("f", 16, 2)
_SPELLINGS = {"i": ("int", "ivec"), "u": ("uint", "uvec"), "f": ("float", "vec")}

# Intrinsic -> its parameter types. ``None`` stands for a scalar or vector whose lanes the call fixes.
_PARAMETERS = {
    "lit": (_FLOAT, _FLOAT, _FLOAT),
    "dst": (_FLOAT.with_lanes(4), _FLOAT.with_lanes(4)),
    "dot2add": (_FLOAT.with_lanes(2), _FLOAT.with_lanes(2), _FLOAT),
    "msad4": (_UINT, _UINT.with_lanes(2), _UINT.with_lanes(4)),
    "D3DCOLORtoUBYTE4": (_FLOAT.with_lanes(4),),
    "pack_u8": (_UINT.with_lanes(4),),
    "pack_s8": (_UINT.with_lanes(4),),
    "pack_clamp_u8": (_INT.with_lanes(4),),
    "pack_clamp_s8": (_INT.with_lanes(4),),
    "unpack_u8u32": (_UINT,),
    "unpack_s8s32": (_UINT,),
    "dot4add_u8packed": (_UINT, _UINT, _UINT),
    "dot4add_i8packed": (_UINT, _UINT, _INT),
}
_BY_LANES = {
    "f16tof32": _UINT,
    "f32tof16": _FLOAT,
    "asdouble": _UINT,
    "AddUint64": _UINT,
}
_RESULTS = {
    "f16tof32": _FLOAT,
    "f32tof16": _UINT,
    "asdouble": HubType("f", 64),
    "AddUint64": _UINT,
}
# Slang has no ``AddUint64``, and slangc fails on a call of its own ``dst`` outside HLSL output.
# Its native ``msad4`` on SPIR-V differs from Direct3D on both the mask and the byte windows.
_NATIVE["slang"] = (frozenset(_PARAMETERS) | frozenset(_BY_LANES)) - {
    "AddUint64",
    "dst",
    "msad4",
}
_SLANG_NATIVE = _NATIVE["slang"] | {"msad4"}

# Helper -> the helpers its body calls, and its CrossGL source. ``@`` stands for the reserved prefix.
_SOURCES = {
    # The half vector is 0 for a surface turned away from the light, whatever the exponent.
    "lit": (
        (),
        """vec4 @lit(float l, float h, float m) {
    return vec4(1.0, max(l, 0.0), (l < 0.0 || h < 0.0) ? 0.0 : pow(h, m), 1.0);
}""",
    ),
    # The distance attenuation vector (1, d, d * d, 1 / d) from (_, d * d, d * d, _) and (_, 1 / d, _, 1 / d).
    "dst": (
        (),
        "vec4 @dst(vec4 a, vec4 b) { return vec4(1.0, a.y * b.y, a.z, b.w); }",
    ),
    # Sums of 64-bit integers in pairs of words, the low word first.
    "AddUint642": (
        (),
        """uvec2 @AddUint642(uvec2 a, uvec2 b) {
    uint low = a.x + b.x;
    return uvec2(low, a.y + b.y + (low < a.x ? 1u : 0u));
}""",
    ),
    "AddUint644": (
        ("AddUint642",),
        """uvec4 @AddUint644(uvec4 a, uvec4 b) {
    return uvec4(@AddUint642(a.xy, b.xy), @AddUint642(a.zw, b.zw));
}""",
    ),
    "dot2add": (
        (),
        """float @dot2add(vec2 a, vec2 b, float c) {
    return a.x * b.x + a.y * b.y + c;
}""",
    ),
    # DXC's SPIR-V lowering multiplies two half2 vectors, then widens the
    # products before both additions (DirectXShaderCompiler #7861).
    "dot2add_half": (
        (),
        """float @dot2add_half(f16vec2 a, f16vec2 b, float c) {
    return float(a.x * b.x) + float(a.y * b.y) + c;
}""",
    ),
    # A reference byte of 0 masks its difference out.
    "masked_difference": (
        (),
        """uint @masked_difference(uint reference, uint source) {
    uint r = reference & 255u;
    uint s = source & 255u;
    return r == 0u ? 0u : max(r, s) - min(r, s);
}""",
    ),
    "masked_sum": (
        ("masked_difference",),
        """uint @masked_sum(uint reference, uint source) {
    return @masked_difference(reference, source)
        + @masked_difference(reference >> 8u, source >> 8u)
        + @masked_difference(reference >> 16u, source >> 16u)
        + @masked_difference(reference >> 24u, source >> 24u);
}""",
    ),
    "msad4": (
        ("masked_sum",),
        """uvec4 @msad4(uint reference, uvec2 source, uvec4 sums) {
    return uvec4(
        sums.x + @masked_sum(reference, source.x),
        sums.y + @masked_sum(reference, (source.x >> 8u) | (source.y << 24u)),
        sums.z + @masked_sum(reference, (source.x >> 16u) | (source.y << 16u)),
        sums.w + @masked_sum(reference, (source.x >> 24u) | (source.y << 8u)));
}""",
    ),
    "D3DCOLORtoUBYTE4": (
        (),
        """ivec4 @D3DCOLORtoUBYTE4(vec4 color) {
    return ivec4(
        int(color.z * 255.001953), int(color.y * 255.001953),
        int(color.x * 255.001953), int(color.w * 255.001953));
}""",
    ),
    "pack": (
        (),
        """uint @pack(uint x, uint y, uint z, uint w) {
    return (x & 255u) | ((y & 255u) << 8u) | ((z & 255u) << 16u) | ((w & 255u) << 24u);
}""",
    ),
    "pack_u8": (
        ("pack",),
        "uint @pack_u8(uvec4 v) { return @pack(v.x, v.y, v.z, v.w); }",
    ),
    "pack_s8": (
        ("pack",),
        "uint @pack_s8(uvec4 v) { return @pack(v.x, v.y, v.z, v.w); }",
    ),
    "pack_clamp_u8": (
        ("pack",),
        """uint @pack_clamp_u8(ivec4 v) {
    return @pack(
        uint(min(max(v.x, 0), 255)), uint(min(max(v.y, 0), 255)),
        uint(min(max(v.z, 0), 255)), uint(min(max(v.w, 0), 255)));
}""",
    ),
    "pack_clamp_s8": (
        ("pack",),
        """uint @pack_clamp_s8(ivec4 v) {
    return @pack(
        uint(min(max(v.x, -128), 127)), uint(min(max(v.y, -128), 127)),
        uint(min(max(v.z, -128), 127)), uint(min(max(v.w, -128), 127)));
}""",
    ),
    "unpack_u8u32": (
        (),
        """uvec4 @unpack_u8u32(uint p) {
    return uvec4(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, p >> 24u);
}""",
    ),
    # Subtracting 128 after flipping the sign bit extends the sign of a byte.
    "signed_byte": (
        (),
        "int @signed_byte(uint b) { return int((b & 255u) ^ 128u) - 128; }",
    ),
    "unpack_s8s32": (
        ("signed_byte",),
        """ivec4 @unpack_s8s32(uint p) {
    return ivec4(
        @signed_byte(p), @signed_byte(p >> 8u),
        @signed_byte(p >> 16u), @signed_byte(p >> 24u));
}""",
    ),
    "dot4add_u8packed": (
        (),
        """uint @dot4add_u8packed(uint a, uint b, uint sum) {
    return sum + (a & 255u) * (b & 255u) + ((a >> 8u) & 255u) * ((b >> 8u) & 255u)
        + ((a >> 16u) & 255u) * ((b >> 16u) & 255u) + (a >> 24u) * (b >> 24u);
}""",
    ),
    "dot4add_i8packed": (
        ("signed_byte",),
        """int @dot4add_i8packed(uint a, uint b, int sum) {
    return sum + @signed_byte(a) * @signed_byte(b)
        + @signed_byte(a >> 8u) * @signed_byte(b >> 8u)
        + @signed_byte(a >> 16u) * @signed_byte(b >> 16u)
        + @signed_byte(a >> 24u) * @signed_byte(b >> 24u);
}""",
    ),
    # Mesa's shader compiler removes a binary16 round trip it recognizes, and the rounding with it. The set bit is in
    # the half that is not read and keeps the two conversions apart.
    "f16tof32": (
        (),
        "float @f16tof32(uint h) { return unpackHalf2x16(h | 0x10000u).x; }",
    ),
    "f32tof16": (
        (),
        "uint @f32tof16(float x) { return packHalf2x16(vec2(x, 0.0)); }",
    ),
    "asdouble": (
        (),
        "double @asdouble(uint low, uint high) { return packDouble2x32(uvec2(low, high)); }",
    ),
    "asdouble2": (
        ("asdouble",),
        """dvec2 @asdouble2(uvec2 low, uvec2 high) {
    return dvec2(@asdouble(low.x, high.x), @asdouble(low.y, high.y));
}""",
    ),
}
_BIT_CONVERSIONS = {
    # The exponent bias grows from 15 to 127; a subnormal is its fraction times 2^-24.
    "f16tof32": (
        (),
        """float @f16tof32(uint h) {
    uint sign = (h & 32768u) << 16u;
    uint exponent = (h >> 10u) & 31u;
    uint fraction = h & 1023u;
    if (exponent == 0u) {
        float tiny = float(fraction) * 5.9604644775390625e-8;
        return sign == 0u ? tiny : -tiny;
    }
    if (exponent == 31u) {
        return uintBitsToFloat(sign | 2139095040u | (fraction << 13u));
    }
    return uintBitsToFloat(sign | ((exponent + 112u) << 23u) | (fraction << 13u));
}""",
    ),
    "round_shift": (
        (),
        """uint @round_shift(uint x, uint count) {
    uint quotient = x >> count;
    uint rest = x & ((1u << count) - 1u);
    uint half_way = 1u << (count - 1u);
    bool up = rest > half_way || (rest == half_way && (quotient & 1u) == 1u);
    return up ? quotient + 1u : quotient;
}""",
    ),
    # 65520 and above round to infinity, and a value of at most 2^-25 to zero.
    "f32tof16": (
        ("round_shift",),
        """uint @f32tof16(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 16u) & 32768u;
    uint size = bits & 2147483647u;
    if (size > 2139095040u) {
        return sign | 32256u;
    }
    if (size >= 1199566848u) {
        return sign | 31744u;
    }
    if (size >= 947912704u) {
        return sign | @round_shift(size - 939524096u, 13u);
    }
    if (size <= 855638016u) {
        return sign;
    }
    return sign | @round_shift((size & 8388607u) | 8388608u, 126u - (size >> 23u));
}""",
    ),
}


def helper_program_source(names, converts_bits=False) -> str:
    """The CrossGL definitions of the scalar helpers ``names`` and of every helper they call."""
    keys = _with_dependencies({(name, 1) for name in names}, converts_bits)
    return "\n".join(_source(*key) for key in keys)


def lower_hlsl_intrinsics(program, target, *, source=None) -> int:
    """Rewrite HLSL intrinsics that ``target`` lacks in place; returns how many calls were rewritten."""
    target = str(target or "").lower()
    native = _NATIVE.get(target, frozenset())
    # Slang and unqualified CrossGL calls use the target's own intrinsic.
    # HLSL input needs the Direct3D helper even when the target is Slang.
    if target == "slang" and source in ("slang", "cgl", "crossgl"):
        native = _SLANG_NATIVE
    if native is _EVERYTHING or not isinstance(program, A.ShaderNode):
        return 0
    # Compare these emitters with DXC on Vulkan. DirectX and Slang keep
    # their native intrinsic and its own arithmetic contract.
    half_products = source in ("directx", "hlsl") and target in (
        "rust",
        "vulkan",
        "opengl",
        "wgsl",
    )
    walker = _Intrinsics(program, native, half_products)
    walker.run_program()
    if not walker.needed:
        return 0
    defined = {
        function.name for function in iter_functions(program) if is_helper(function)
    }
    added = []
    for key in _with_dependencies(walker.needed, target in _CONVERTS_HALF_BITS):
        function = clone(_definition(*key))
        if function.name not in defined:
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program.functions[0:0] = added
    return walker.rewritten


def _with_dependencies(needed, converts_bits):
    """``(helper, lanes, converts_bits)`` of every helper in ``needed``, each after the ones it calls."""
    ordered = []

    def require(name, lanes=1):
        sources = _sources(converts_bits)
        if lanes > 1 and name in _HALVES:
            require(name)
        else:
            name = f"{name}{lanes}" if lanes > 1 else name
            lanes = 1
            for dependency in sources[name][0]:
                require(dependency)
        key = (name, lanes, converts_bits)
        if key not in ordered:
            ordered.append(key)

    for name, lanes in sorted(needed):
        require(name, lanes)
    return ordered


def _sources(converts_bits):
    return {**_SOURCES, **_BIT_CONVERSIONS} if converts_bits else _SOURCES


def _source(name, lanes, converts_bits):
    """The CrossGL source of the helper ``name``, or of its lift to ``lanes`` lanes."""
    if lanes == 1:
        source = _sources(converts_bits)[name][1]
    else:
        parameter = _spelling(_BY_LANES[name].with_lanes(lanes))
        result = _spelling((_FLOAT if name == "f16tof32" else _UINT).with_lanes(lanes))
        values = ", ".join(f"@{name}(v.{lane})" for lane in "xyzw"[:lanes])
        source = (
            f"{result} @{name}{lanes}({parameter} v) {{ return {result}({values}); }}"
        )
    return _reserved_names(source).replace("@", PREFIX)


@functools.lru_cache(maxsize=None)
def _definition(name, lanes, converts_bits):
    """The parsed helper."""
    source = _source(name, lanes, converts_bits)
    (function,) = _parse("shader __cgl_rule_helpers {\n" + source + "\n}\n")
    return function


def _reserved_names(source):
    """``source`` with its parameters and variables renamed, so that none hides a resource of the program."""
    names = set(
        re.findall(r"\b(?:uint|int|float|bool|[iu]?vec[234]|f16vec2) (\w+)", source)
    )
    for name in names:
        source = re.sub(rf"(?<![.@])\b{name}\b", f"cgl_{name}", source)
    return source


def _spelling(value):
    scalar, vector = _SPELLINGS[value.kind]
    return scalar if value.lanes == 1 else f"{vector}{value.lanes}"


class _Intrinsics(ScopedWalker):
    def __init__(self, program, native, half_products):
        super().__init__(program)
        self.half_products = half_products
        self.names = (
            (frozenset(_PARAMETERS) | frozenset(_BY_LANES))
            - native
            - frozenset(self.scope.functions)
        )
        self.needed: set[tuple[str, int]] = set()
        self.rewritten = 0

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in self.names:
            return
        arguments = list(node.arguments or [])
        types = [self.scope.infer(argument) for argument in arguments]
        # Legacy HLSL half2 resolves to float2 and keeps its wider products.
        if self.half_products and name == "dot2add" and types[:2] == [_HALF2, _HALF2]:
            name = "dot2add_half"
            parameters, lanes = (_HALF2, _HALF2, _FLOAT), 1
        else:
            parameters, lanes = self._parameters(name, types)
        if parameters is None or len(parameters) != len(arguments):
            return
        for index, (value, parameter) in enumerate(zip(types, parameters)):
            if value != parameter:
                # ``arguments`` and its ``args`` alias share one list.
                node.arguments[index] = call(_spelling(parameter), [arguments[index]])
        if name in _BY_LANES:
            # An enclosing call reads the type of this one.
            node.annotations["cgl_rule_type"] = _RESULTS[name].with_lanes(lanes)
        self.needed.add((name, lanes))
        suffix = "" if lanes == 1 else str(lanes)
        node.function = node.name = A.IdentifierNode(f"{PREFIX}{name}{suffix}")
        self.rewritten += 1

    @staticmethod
    def _parameters(name, types):
        if name in _PARAMETERS:
            return _PARAMETERS[name], 1
        count = 2 if name in {"asdouble", "AddUint64"} else 1
        if len(types) != count or None in types:
            return None, 1
        lanes = max(value.lanes for value in types)
        if lanes > (2 if name == "asdouble" else 4):
            return None, 1
        if name == "AddUint64" and lanes % 2:
            return None, 1
        return (_BY_LANES[name].with_lanes(lanes),) * count, lanes
