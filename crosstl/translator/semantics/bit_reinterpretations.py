"""Bit casts and packing functions of 16- and 64-bit values, written as CrossGL helper functions.

GLSL has functions that keep the bits of a value and change its type or how many lanes hold them:

- ``packInt2x32``, ``doubleBitsToInt64`` and the like (GL_ARB_gpu_shader_int64, GL_AMD_gpu_shader_int16,
  GL_AMD_gpu_shader_half_float), and
- ``pack32``, ``unpack16``, ``halfBitsToUint16`` and the like (GL_EXT_shader_explicit_arithmetic_types), whose
  result depends on the type of the operand.

CUDA, OpenCL C and Rust programs arrive with ``doubleBitsToLong`` and ``longBitsToDouble``. No other language has these
names, and few have the operations, so :func:`lower_bit_reinterpretations` turns a call into a call of a helper that
is written with conversions, shifts, and the packing functions of GLSL 4.60 section 8.4, which every generator
knows. The first lane is the least significant part, as in GLSL. A function the program defines itself under one of
these names keeps its calls. GLSL can define an overload beside the built-in, so its half casts and generic packing
functions also check the argument against the user declarations before the target widens the operands.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from .helpers import HELPER_MARK, _parse, is_helper
from .hub_types import HubType, call_name, iter_functions, type_from_node
from .rewrite import call, child_slots, clone, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = [
    "PREFIX",
    "glsl_bit_reinterpretation",
    "helper_definitions",
    "lower_bit_reinterpretations",
]

PREFIX = "cgl_rule_bits_"
_MARK = "bit_reinterpretations"
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
# Targets whose generators write CrossGL's own two functions.
_WRITES_LONG_BITS = frozenset({"cuda", "hip", "rust"})
_LONG_BITS = {
    "doubleBitsToLong": "doubleBitsToInt64",
    "longBitsToDouble": "int64BitsToDouble",
}
_LETTERS = {"i": "Int", "u": "Uint"}
_SCALARS = {
    ("i", 8): ("int8_t", "i8vec"),
    ("u", 8): ("uint8_t", "u8vec"),
    ("i", 16): ("int16_t", "i16vec"),
    ("u", 16): ("uint16_t", "u16vec"),
    ("f", 16): ("float16_t", "f16vec"),
    ("i", 32): ("int", "ivec"),
    ("u", 32): ("uint", "uvec"),
    ("i", 64): ("int64_t", "i64vec"),
    ("u", 64): ("uint64_t", "u64vec"),
    ("f", 64): ("double", "dvec"),
}


def _type(kind, bits, lanes=1):
    return HubType(kind, bits, lanes)


def _spelling(value):
    scalar, vector = _SCALARS[value.kind, value.bits]
    return scalar if value.lanes == 1 else f"{vector}{value.lanes}"


# Function -> its parameter type, its result type, the helpers it calls, and the returned expression.
# ``@`` stands for the reserved prefix.
_FUNCTIONS = {
    "packUint2x32": (
        _type("u", 32, 2),
        _type("u", 64),
        (),
        "(uint64_t(v.y) << 32u) | uint64_t(v.x)",
    ),
    "unpackUint2x32": (
        _type("u", 64),
        _type("u", 32, 2),
        (),
        "uvec2(uint(v & 4294967295ul), uint(v >> 32u))",
    ),
    "packInt2x32": (
        _type("i", 32, 2),
        _type("i", 64),
        ("packUint2x32",),
        "int64_t(@packUint2x32(uvec2(uint(v.x), uint(v.y))))",
    ),
    "unpackInt2x32": (
        _type("i", 64),
        _type("i", 32, 2),
        ("unpackUint2x32",),
        "ivec2(@unpackUint2x32(uint64_t(v)))",
    ),
    "packUint2x16": (
        _type("u", 16, 2),
        _type("u", 32),
        (),
        "(uint(v.y) << 16u) | uint(v.x)",
    ),
    "packInt2x16": (
        _type("i", 16, 2),
        _type("i", 32),
        (),
        "int((uint(int(v.y)) << 16u) | (uint(int(v.x)) & 65535u))",
    ),
    "unpackUint2x16": (
        _type("u", 32),
        _type("u", 16, 2),
        (),
        "u16vec2(uint16_t(v & 65535u), uint16_t(v >> 16u))",
    ),
    "unpackInt2x16": (
        _type("i", 32),
        _type("i", 16, 2),
        (),
        "i16vec2(int16_t((v << 16) >> 16), int16_t(v >> 16))",
    ),
    "packUint4x16": (
        _type("u", 16, 4),
        _type("u", 64),
        ("packUint2x16", "packUint2x32"),
        "@packUint2x32(uvec2(@packUint2x16(v.xy), @packUint2x16(v.zw)))",
    ),
    "packInt4x16": (
        _type("i", 16, 4),
        _type("i", 64),
        ("packInt2x16", "packInt2x32"),
        "@packInt2x32(ivec2(@packInt2x16(v.xy), @packInt2x16(v.zw)))",
    ),
    "unpackUint4x16": (
        _type("u", 64),
        _type("u", 16, 4),
        ("unpackUint2x32", "unpackUint2x16"),
        "u16vec4(@unpackUint2x16(@unpackUint2x32(v).x), @unpackUint2x16(@unpackUint2x32(v).y))",
    ),
    "unpackInt4x16": (
        _type("i", 64),
        _type("i", 16, 4),
        ("unpackInt2x32", "unpackInt2x16"),
        "i16vec4(@unpackInt2x16(@unpackInt2x32(v).x), @unpackInt2x16(@unpackInt2x32(v).y))",
    ),
    "packUint4x8": (
        _type("u", 8, 4),
        _type("u", 32),
        (),
        "uint(v.x) | (uint(v.y) << 8u) | (uint(v.z) << 16u) | (uint(v.w) << 24u)",
    ),
    "packInt4x8": (
        _type("i", 8, 4),
        _type("i", 32),
        (),
        "(int(v.x) & 255) | ((int(v.y) & 255) << 8) | ((int(v.z) & 255) << 16) | (int(v.w) << 24)",
    ),
    "unpackUint4x8": (
        _type("u", 32),
        _type("u", 8, 4),
        (),
        "u8vec4(uint8_t(v & 255u), uint8_t((v >> 8u) & 255u), uint8_t((v >> 16u) & 255u), uint8_t(v >> 24u))",
    ),
    "unpackInt4x8": (
        _type("i", 32),
        _type("i", 8, 4),
        (),
        "i8vec4(int8_t((v << 24) >> 24), int8_t((v << 16) >> 24), int8_t((v << 8) >> 24), int8_t(v >> 24))",
    ),
    "packUint2x8": (
        _type("u", 8, 2),
        _type("u", 16),
        (),
        "uint16_t(uint(v.x) | (uint(v.y) << 8u))",
    ),
    "packInt2x8": (
        _type("i", 8, 2),
        _type("i", 16),
        (),
        "int16_t((int(v.x) & 255) | (int(v.y) << 8))",
    ),
    "unpackUint2x8": (
        _type("u", 16),
        _type("u", 8, 2),
        (),
        "u8vec2(uint8_t(uint(v) & 255u), uint8_t(uint(v) >> 8u))",
    ),
    "unpackInt2x8": (
        _type("i", 16),
        _type("i", 8, 2),
        (),
        "i8vec2(int8_t((int(v) << 24) >> 24), int8_t(int(v) >> 8))",
    ),
    "packFloat2x16": (
        _type("f", 16, 2),
        _type("u", 32),
        (),
        "packHalf2x16(vec2(float(v.x), float(v.y)))",
    ),
    "unpackFloat2x16": (
        _type("u", 32),
        _type("f", 16, 2),
        (),
        "f16vec2(unpackHalf2x16(v))",
    ),
    "float16BitsToUint16": (
        _type("f", 16),
        _type("u", 16),
        (),
        "uint16_t(packHalf2x16(vec2(float(v), 0.0)))",
    ),
    "float16BitsToInt16": (
        _type("f", 16),
        _type("i", 16),
        (),
        "int16_t((int(packHalf2x16(vec2(float(v), 0.0))) << 16) >> 16)",
    ),
    "uint16BitsToFloat16": (
        _type("u", 16),
        _type("f", 16),
        (),
        "f16(unpackHalf2x16(uint(v)).x)",
    ),
    "int16BitsToFloat16": (
        _type("i", 16),
        _type("f", 16),
        (),
        "f16(unpackHalf2x16(uint(int(v)) & 65535u).x)",
    ),
    "doubleBitsToUint64": (
        _type("f", 64),
        _type("u", 64),
        ("packUint2x32",),
        "@packUint2x32(unpackDouble2x32(v))",
    ),
    "doubleBitsToInt64": (
        _type("f", 64),
        _type("i", 64),
        ("packUint2x32",),
        "int64_t(@packUint2x32(unpackDouble2x32(v)))",
    ),
    "uint64BitsToDouble": (
        _type("u", 64),
        _type("f", 64),
        ("unpackUint2x32",),
        "packDouble2x32(@unpackUint2x32(v))",
    ),
    "int64BitsToDouble": (
        _type("i", 64),
        _type("f", 64),
        ("unpackUint2x32",),
        "packDouble2x32(@unpackUint2x32(uint64_t(v)))",
    ),
}
# The functions that also take a vector and work on each lane.
_LANEWISE = frozenset(name for name in _FUNCTIONS if "BitsTo" in name)
_ALIASES = {
    "halfBitsToInt16": "float16BitsToInt16",
    "halfBitsToUint16": "float16BitsToUint16",
    "int16BitsToHalf": "int16BitsToFloat16",
    "uint16BitsToHalf": "uint16BitsToFloat16",
}
_HALF = frozenset(_ALIASES.values()) | {"packFloat2x16", "unpackFloat2x16"}
# Generic function -> the bits of its result's scalars.
_GENERIC = {
    "pack16": 16,
    "pack32": 32,
    "pack64": 64,
    "unpack8": 8,
    "unpack16": 16,
    "unpack32": 32,
}
_GLSL_HALF_NAMES = {**{name: name for name in _HALF}, **_ALIASES}
_GLSL_OVERLOADS = frozenset(_GLSL_HALF_NAMES).union(_GENERIC)


def _generic_function(name, operand):
    """The function that ``pack32(operand)`` or ``unpack16(operand)`` stands for, or ``None``."""
    bits = _GENERIC[name]
    packs = name.startswith("pack")
    for function, (parameter, result, _, _) in _FUNCTIONS.items():
        if (
            function.startswith(name.rstrip("0123456789"))
            and parameter == operand
            and result.bits == bits
            and (packs or result.kind == operand.kind)
        ):
            return function
    return None


def glsl_bit_reinterpretation(name, operand):
    """The half cast or packing function with this exact GLSL signature, before argument conversions."""
    if name not in _GLSL_OVERLOADS:
        return None
    operand = type_from_node(operand)
    if operand is None:
        return None
    if name in _GENERIC:
        return _generic_function(name, operand)
    name = _GLSL_HALF_NAMES[name]
    parameter = _FUNCTIONS[name][0]
    if name in _LANEWISE:
        parameter = parameter.with_lanes(operand.lanes)
    return name if operand == parameter else None


def _source(name, lanes, cast_half=False):
    parameter, result, _, value = _FUNCTIONS[name]
    if lanes > 1:
        parameter, result = parameter.with_lanes(lanes), result.with_lanes(lanes)
        values = ", ".join(f"@{name}(v.{lane})" for lane in "xyzw"[:lanes])
        value = f"{_spelling(result)}({values})"
        name = f"{name}{lanes}"
    elif cast_half:
        # The lane-bit-cast and half passes preserve all 16 bits. A numeric
        # pack or unpack can change the payload of a NaN.
        value = f"as_type<{_spelling(result)}>(v)"
    # A reserved parameter name hides no resource of the program.
    value = re.sub(r"\bv\b", "cgl_v", value)
    text = f"{_spelling(result)} @{name}({_spelling(parameter)} cgl_v) {{ return {value}; }}"
    return text.replace("@", PREFIX)


@functools.lru_cache(maxsize=None)
def _definition(name, lanes, cast_half=False):
    (function,) = _parse(
        "shader __cgl_rule_helpers {\n" + _source(name, lanes, cast_half) + "\n}\n"
    )
    return function


def _with_dependencies(needed):
    ordered = []

    def require(name, lanes):
        if lanes > 1:
            require(name, 1)
        for dependency in _FUNCTIONS[name][2]:
            require(dependency, 1)
        if (name, lanes) not in ordered:
            ordered.append((name, lanes))

    for key in sorted(needed):
        require(*key)
    return ordered


def _expand_helpers(node):
    """Write the helper calls under ``node`` as the expressions they return: a constant's value calls no function."""
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if not isinstance(child, A.ASTNode):
            continue
        name = call_name(child) if isinstance(child, A.FunctionCallNode) else None
        if name and name.startswith(PREFIX):
            key_of_helper = name.removeprefix(PREFIX)
            lanes = 1
            if key_of_helper not in _FUNCTIONS:
                key_of_helper, lanes = key_of_helper[:-1], int(key_of_helper[-1])
            (returned,) = _definition(key_of_helper, lanes).body.statements
            holder = A.ReturnNode(clone(returned.value))
            _put_operand(holder, child.arguments[0])
            child = holder.value
            set_child(node, field, key, child)
            _expand_helpers(node)
            return
        _expand_helpers(child)


def _put_operand(node, operand):
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode) and child.name == "cgl_v":
            set_child(node, field, key, clone(operand))
        elif isinstance(child, A.ASTNode):
            _put_operand(child, operand)


def helper_definitions(needed) -> str:
    """The CrossGL source of the helpers ``needed``, pairs of a name and a lane count, after the ones they call."""
    return "\n".join(_source(*key) for key in _with_dependencies(needed))


def lower_bit_reinterpretations(program, target, source=None) -> int:
    """Rewrite the functions above in place for ``target``; returns how many calls were rewritten."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    walker = _Reinterpretations(program, target)
    if source in ("opengl", "glsl"):
        walker.include_glsl_overloads()
    walker.run_program()
    if not walker.needed:
        return 0
    defined = {f.name for f in iter_functions(program) if is_helper(f)}
    added = []
    for key in _with_dependencies(walker.needed):
        function = clone(
            _definition(*key, cast_half=walker.uses_half_bitcasts and key[0] in _HALF)
        )
        if function.name not in defined:
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program.functions[0:0] = added
    return walker.rewritten


class _Reinterpretations(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        names = set(_FUNCTIONS) | set(_ALIASES) | set(_GENERIC)
        self.uses_half_bitcasts = target in (
            "vulkan",
            "spirv",
            "wgsl",
            "directx",
            "opengl",
            "metal",
            "slang",
        )
        if target not in _WRITES_LONG_BITS:
            names |= set(_LONG_BITS)
        self.names = names - set(self.scope.functions)
        self.needed: set[tuple[str, int]] = set()
        self.rewritten = 0
        self.overloads = {}

    def include_glsl_overloads(self):
        """GLSL may call a user function and an exact built-in overload in one expression."""
        names = self.scope.functions.keys() & _GLSL_OVERLOADS
        if not names:
            return
        self.names.update(names)
        self.overloads = {name: set() for name in names}
        for function in iter_functions(self.program):
            if function.name in names and len(function.parameters or []) == 1:
                parameter = parameter_type(function.parameters[0])
                # Aggregates can never match the scalar or vector operand.
                # Keep the conservative check for genuinely unknown types.
                if (
                    isinstance(parameter, (A.ArrayType, A.MatrixType))
                    or getattr(parameter, "name", None) in self.scope.structs
                ):
                    continue
                self.overloads[function.name].add(type_from_node(parameter))

    def run_program(self):
        for constant in getattr(self.program, "constants", None) or []:
            before = self.needed
            self.needed = set()
            self._walk(constant.value)
            # A half bit cast may require a function even for a constant.
            # Keep the cast helper for set_computed_constants instead of
            # inlining the numeric packing fallback.
            if self.uses_half_bitcasts and any(
                name in _HALF for name, _ in self.needed
            ):
                before.update(self.needed)
            else:
                _expand_helpers(constant)
            self.needed = before
        variables = list(getattr(self.program, "global_variables", None) or [])
        for stage in program_stages(self.program):
            variables += getattr(stage, "local_variables", None) or []
        for variable in variables:
            self._walk(getattr(variable, "initial_value", None))
        super().run_program()

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in self.names or len(node.arguments or []) != 1:
            return
        operand = self.scope.infer(node.arguments[0])
        # A user definition with the exact signature takes precedence. With
        # another overload present, only claim an exact built-in match.
        overloads = self.overloads.get(name)
        if overloads is not None:
            if None in overloads or operand in overloads:
                return
            name = glsl_bit_reinterpretation(name, operand)
            if name is None:
                return
        elif name in _ALIASES:
            name = _ALIASES[name]
        elif name in _LONG_BITS:
            name = _LONG_BITS[name]
        if operand is None and name not in _GENERIC and name not in _LANEWISE:
            # The function takes one type, so the call says what the operand is.
            operand = _FUNCTIONS[name][0]
        if operand is None:
            return
        if name in _GENERIC:
            name = _generic_function(name, operand)
            if name is None:
                return
        parameter, result, _, _ = _FUNCTIONS[name]
        lanes = operand.lanes if name in _LANEWISE else 1
        parameter = parameter.with_lanes(parameter.lanes * lanes)
        if operand != parameter:
            if operand.lanes != parameter.lanes or operand.kind == "b":
                return
            # ``arguments`` and its ``args`` alias share one list.
            node.arguments[0] = call(_spelling(parameter), [node.arguments[0]])
        # An enclosing call reads the type of this one.
        node.annotations["cgl_rule_type"] = result.with_lanes(result.lanes * lanes)
        self.needed.add((name, lanes))
        suffix = "" if lanes == 1 else str(lanes)
        node.function = node.name = A.IdentifierNode(f"{PREFIX}{name}{suffix}")
        self.rewritten += 1
