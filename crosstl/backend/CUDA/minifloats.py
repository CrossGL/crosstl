"""NVIDIA's 8-bit floating-point types ``__nv_fp8_e4m3`` and ``__nv_fp8_e5m2``, and HIP's, as bytes.

``cuda_fp8.h`` and ``hip_fp8.h`` declare each type as a structure of one byte that has no arithmetic: a program
converts a value to ``float``, computes, and converts the result back (OCP 8-bit Floating Point Specification 1.0).
No shading language has the types, so :func:`lower_minifloats` rewrites a parsed program to use ``unsigned char``:

- ``(float)x``, ``x`` being such a value, calls a function that decodes the byte, and ``__nv_fp8_e4m3(value)`` one
  that encodes it: to the nearest value, ties to even, and to the largest finite value beyond that, as the
  constructors of ``cuda_fp8.hpp`` do. The functions are CUDA source, read with the program.
- ``__nv_cvt_fp8_to_halfraw`` and the ``__nv_cvt_..._to_fp8`` functions call the same ones, with ``__NV_SATFINITE``.
- The byte is the type's only member, so ``x.__x`` is ``x``.

A function overloaded for one of the types and for another gets a name of its own, because ``unsigned char`` may be
the other. The rewrite reads the type of each converted operand, so the templates that take one of the types are
instantiated first (:mod:`.template_instances`).
"""

from __future__ import annotations

import dataclasses
import re

from ..common_ast import (
    CastNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
)

__all__ = ["MINIFLOAT", "lower_minifloats"]

_FORMATS = {
    "__nv_fp8_e4m3": "e4m3",
    "__hip_fp8_e4m3": "e4m3",
    "__nv_fp8_e5m2": "e5m2",
    "__hip_fp8_e5m2": "e5m2",
}
MINIFLOAT = re.compile(rf"\b(?:{'|'.join(_FORMATS)})\b")
_INTERPRETATIONS = {"__NV_E4M3": "e4m3", "__NV_E5M2": "e5m2"}
_BYTE = "unsigned char"
_PROGRAM_LISTS = ("functions", "kernels", "statements")
_QUALIFIERS = re.compile(r"\b(?:const|volatile|__restrict__|__restrict)\b|&")

# The least normal value, the largest finite value, the exponent offset and the unit of the subnormal values of each
# format, and the position of its last mantissa bit in a binary32 value.
_ENCODE = """
static __device__ unsigned char cgl_float_to_fp8_{name}(float value) {{
  unsigned int bits = __float_as_uint(value);
  unsigned int sign = (bits >> 24) & 0x80u;
  unsigned int size = bits & 0x7fffffffu;
  if (size > 0x7f800000u) return (unsigned char)0x7fu;
  if (size > {largest}u) return (unsigned char)(sign | {largest_byte}u);
  if (size < {least}u) return (unsigned char)(sign | (unsigned int)rintf(__uint_as_float(size) * {scale}f));
  size -= {offset}u;
  size += {half}u + ((size >> {shift}) & 1u);
  return (unsigned char)(sign | (size >> {shift}));
}}
"""
_DECODE = """
static __device__ float cgl_fp8_{name}_to_float(unsigned char value) {{
  unsigned int size = (unsigned int)value & 0x7fu;
  unsigned int sign = ((unsigned int)value & 0x80u) << 24;
  if (size >= {special}u) return __uint_as_float({special_bits});
  if (size < {first}u) return __uint_as_float(sign | __float_as_uint((float)size / {scale}f));
  return __uint_as_float(sign | ((size << {shift}) + {offset}u));
}}
"""
# A binary64 value goes through binary32 without a second rounding: an inexact one takes the neighbour with an odd
# last bit, which no 8-bit value and no midpoint of two has.
_ENCODE_DOUBLE = """
static __device__ unsigned char cgl_double_to_fp8_{name}(double value) {{
  float nearest = (float)value;
  unsigned int bits = __float_as_uint(nearest);
  if ((double)nearest != value && (bits & 1u) == 0u && (bits & 0x7fffffffu) <= 0x7f800000u) {{
    bits = fabs((double)nearest) < fabs(value) ? bits + 1u : bits - 1u;
  }}
  return cgl_float_to_fp8_{name}(__uint_as_float(bits));
}}
"""
_CONSTANTS = {
    "e4m3": {
        "largest": "0x43e00000",
        "largest_byte": "0x7e",
        "least": "0x3c800000",
        "offset": "0x3c000000",
        "scale": "512.0",
        "half": "0x7ffff",
        "shift": 20,
        "special": "0x7f",
        "special_bits": "0x7fffffffu",
        "first": 8,
    },
    "e5m2": {
        "largest": "0x47600000",
        "largest_byte": "0x7b",
        "least": "0x38800000",
        "offset": "0x38000000",
        "scale": "65536.0",
        "half": "0xfffff",
        "shift": 21,
        "special": "0x7c",
        "special_bits": "size == 0x7cu ? (sign | 0x7f800000u) : 0x7fffffffu",
        "first": 4,
    },
}


def lower_minifloats(program, type_of, parse) -> None:
    """Rewrite the 8-bit floating-point values of ``program`` as bytes, in place.

    ``type_of(expression, function)`` gives the source type of an expression in ``function``, or ``None``, and
    ``parse(source)`` the functions of a source text.
    """
    if not _mentions(program):
        return
    lowering = _Lowering(program, type_of)
    lowering.run()
    _replace_types(program)
    source = lowering.helper_source()
    if source:
        functions = getattr(program, "functions", None)
        if not isinstance(functions, list):
            functions = program.statements
        first = next(
            (i for i, item in enumerate(functions) if isinstance(item, FunctionNode)),
            len(functions),
        )
        functions[first:first] = parse(source)


def _walk(node):
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        if isinstance(current, (list, tuple)):
            pending.extend(reversed(current))
        elif isinstance(current, dict):
            pending.extend(current.values())
        elif isinstance(current, str):
            yield current
        elif hasattr(current, "__dict__") and id(current) not in seen:
            seen.add(id(current))
            yield current
            pending.extend(reversed(list(vars(current).values())))


def _mentions(node):
    return any(isinstance(item, str) and MINIFLOAT.search(item) for item in _walk(node))


def _format(type_text):
    """``e4m3`` for a value of type ``const __nv_fp8_e4m3 &``, ``None`` for any other type, pointers included."""
    words = _QUALIFIERS.sub(" ", str(type_text or "")).split()
    return _FORMATS.get(words[0]) if len(words) == 1 else None


def _parameter_type(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("type") or "")
    return str(getattr(parameter, "vtype", "") or "")


class _Lowering:
    def __init__(self, program, type_of):
        self.type_of = type_of
        self.used = set()
        self.functions = [
            item
            for name in _PROGRAM_LISTS
            for item in getattr(program, name, None) or []
            if isinstance(item, FunctionNode)
        ]
        self.by_name = {}
        for function in self.functions:
            self.by_name.setdefault(function.name, []).append(function)
        self.renamed = {
            id(function): f"{name}_{'_'.join(sorted(formats))}"
            for name, functions in self.by_name.items()
            if len({len(item.params or []) for item in functions}) < len(functions)
            for function in functions
            for formats in [self.formats_of(function)]
            if formats
        }

    @staticmethod
    def formats_of(function):
        return {
            f"fp8_{_FORMATS[name]}"
            for parameter in function.params or []
            for name in MINIFLOAT.findall(_parameter_type(parameter))
        }

    def run(self):
        for function in self.functions:
            self.function = function
            self.types = {}
            for node in _walk(function.body):
                if not isinstance(node, str):
                    self.types[id(node)] = self.type_of(node, function)
            function.body = self.rewrite(function.body)
        for function in self.functions:
            function.name = self.renamed.get(id(function), function.name)

    def expression_type(self, node):
        if isinstance(node, str):
            return self.type_of(node, self.function)
        return self.types.get(id(node))

    def rewrite(self, node):
        """``node`` with every conversion below it rewritten."""
        if isinstance(node, list):
            node[:] = [self.rewrite(item) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.rewrite(item) for item in node)
        if isinstance(node, str) or not hasattr(node, "__dict__"):
            return node
        replaced = self.conversion(node)
        if replaced is not None:
            return replaced
        if isinstance(node, FunctionCallNode):
            self.name_overload(node)
        for field, value in list(vars(node).items()):
            if isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                setattr(node, field, self.rewrite(value))
        return node

    def conversion(self, node):
        if isinstance(node, MemberAccessNode) and str(node.member) == "__x":
            if _format(self.expression_type(node.object)):
                return self.rewrite(node.object)
            return None
        if isinstance(node, CastNode):
            return self.converted(str(node.target_type), node.expression)
        if not isinstance(node, FunctionCallNode) or not isinstance(node.name, str):
            return None
        arguments = list(node.args or [])
        if node.name in _FORMATS and len(arguments) <= 1:
            return self.converted(node.name, arguments[0]) if arguments else "0"
        if not node.name.startswith("__nv_cvt_"):
            return None
        kind = _INTERPRETATIONS.get(str(arguments[-1]) if arguments else "")
        if kind is None:
            return None
        if node.name == "__nv_cvt_fp8_to_halfraw" and len(arguments) == 2:
            return self.call(f"cgl_fp8_{kind}_to_float", arguments[0])
        match = re.fullmatch(r"__nv_cvt_(float|double|halfraw)_to_fp8", node.name)
        if match and len(arguments) == 3 and arguments[1] == "__NV_SATFINITE":
            source = "double" if match[1] == "double" else "float"
            return self.call(f"cgl_{source}_to_fp8_{kind}", arguments[0])
        return None

    def converted(self, target, operand):
        """``operand`` converted to the type ``target``, or ``None`` when neither is an 8-bit floating-point type."""
        wanted, given = _format(target), _format(self.expression_type(operand))
        if wanted == given:
            return None if wanted is None else self.rewrite(operand)
        if given is not None:
            value = self.call(f"cgl_fp8_{given}_to_float", operand)
            if wanted is None:
                return CastNode(target, value)
            self.used.add(f"cgl_float_to_fp8_{wanted}")
            return FunctionCallNode(f"cgl_float_to_fp8_{wanted}", [value])
        words = _QUALIFIERS.sub(" ", str(self.expression_type(operand) or "")).split()
        source = "double" if words == ["double"] else "float"
        return self.call(f"cgl_{source}_to_fp8_{wanted}", operand)

    def call(self, name, operand):
        self.used.add(name)
        return FunctionCallNode(name, [self.rewrite(operand)])

    def name_overload(self, node):
        """Name the overload that a call takes when it is one that was renamed."""
        functions = [
            item
            for item in self.by_name.get(node.name, ())
            if len(item.params or []) == len(node.args or [])
        ]
        if not any(id(item) in self.renamed for item in functions):
            return
        given = [
            MINIFLOAT.findall(str(self.expression_type(item) or ""))
            for item in node.args
        ]
        for function in functions:
            wanted = [
                MINIFLOAT.findall(_parameter_type(item)) for item in function.params
            ]
            if id(function) in self.renamed and wanted == given:
                node.name = self.renamed[id(function)]
                return

    def helper_source(self):
        parts = []
        for name, constants in _CONSTANTS.items():
            encodes_double = f"cgl_double_to_fp8_{name}" in self.used
            if encodes_double or f"cgl_float_to_fp8_{name}" in self.used:
                parts.append(_ENCODE.format(name=name, **constants))
            if encodes_double:
                parts.append(_ENCODE_DOUBLE.format(name=name))
            if f"cgl_fp8_{name}_to_float" in self.used:
                parts.append(_DECODE.format(name=name, **constants))
        return "".join(parts)


def _replace_types(program):
    """Write ``unsigned char`` for the types in every type, name and expression of ``program``."""

    def replaced(value):
        if isinstance(value, str):
            return MINIFLOAT.sub(_BYTE, value)
        if isinstance(value, list):
            value[:] = [replaced(item) for item in value]
            return value
        if isinstance(value, tuple):
            return tuple(replaced(item) for item in value)
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = replaced(item)
            return value
        if dataclasses.is_dataclass(value) and type(value).__dataclass_params__.frozen:
            fields = {
                item.name: getattr(value, item.name)
                for item in dataclasses.fields(value)
                if item.init
            }
            return dataclasses.replace(
                value, **{key: replaced(item) for key, item in fields.items()}
            )
        if hasattr(value, "__dict__") and id(value) not in seen:
            seen.add(id(value))
            for field, item in vars(value).items():
                setattr(value, field, replaced(item))
        return value

    seen = set()
    replaced(program)
