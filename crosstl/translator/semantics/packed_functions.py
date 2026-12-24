"""Half conversions, packed dot products and ``infinity()`` for the targets whose language lacks them.

HLSL's ``f32tof16`` and ``f16tof32``, GLSL's ``packHalf2x16`` and ``unpackHalf2x16``, HLSL's ``dot4add_i8packed`` and
``dot4add_u8packed`` and CUDA's ``__dp4a`` are functions of a few languages only, and the other outputs refused them.
:func:`lower_packed_functions` makes such a call one of a CrossGL helper that computes the same from bit operations,
or from ``packHalf2x16`` where the target has it. ``__dp4a`` is overloaded: with unsigned operands the bytes are
unsigned too, so it becomes the HLSL function of its operand type. Slang's ``f32tof16_`` is the conversion to half. ``infinity()`` becomes the constant ``INFINITY``.

A call whose operand types are not known stays as it is, and so does a function the program defines itself.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .half_helpers import SCALAR_HELPERS
from .helpers import HELPER_MARK, _parse
from .hub_types import FLOAT32, INT32, UINT32, HubType, call_name, iter_functions
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["PREFIX", "lower_packed_functions"]

PREFIX = "cgl_packed_"
_MARK = "packed_function"
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
_C_TARGETS = frozenset({"cuda", "hip", "opencl", "mojo"})
_PACKS_HALF = frozenset({"vulkan", "spirv", "metal", "rust"})
_WITHOUT = {
    "f32tof16": _C_TARGETS | _PACKS_HALF,
    "f16tof32": _C_TARGETS | _PACKS_HALF,
    "packHalf2x16": _C_TARGETS,
    "unpackHalf2x16": _C_TARGETS,
    "dot4add_i8packed": (_C_TARGETS | _PACKS_HALF) - {"metal"},
    "dot4add_u8packed": (_C_TARGETS | _PACKS_HALF) - {"metal"},
}
_HALF_BITS = ("cgl_half_round", "cgl_half_index", "cgl_half_to_bits")
_HALF_VALUE = ("cgl_half_value", "cgl_half_from_bits")
_VECTOR = {"float": "vec", "uint": "uvec"}

# name -> (operand types, result type, the half helpers it calls, definition)
_TO_BITS = "cgl_half_to_bits(cgl_half_round({}))"
_DEFINITIONS = {
    "f32tof16": (("float",), "uint", _HALF_BITS, f"return {_TO_BITS.format('a')};"),
    "f16tof32": (
        ("uint",),
        "float",
        _HALF_VALUE,
        "return cgl_half_from_bits(a & 0xffffu);",
    ),
    "packHalf2x16": (
        ("vec2",),
        "uint",
        _HALF_BITS,
        f"return {_TO_BITS.format('a.x')} | ({_TO_BITS.format('a.y')} << 16u);",
    ),
    "unpackHalf2x16": (
        ("uint",),
        "vec2",
        _HALF_VALUE,
        "return vec2(cgl_half_from_bits(a & 0xffffu), cgl_half_from_bits(a >> 16u));",
    ),
    "dot4add_i8packed": (
        ("uint", "uint", "int"),
        "int",
        (),
        " ".join(
            f"c = c + (int(a << {shift}u) >> 24u) * (int(b << {shift}u) >> 24u);"
            for shift in (24, 16, 8, 0)
        )
        + " return c;",
    ),
    "dot4add_u8packed": (
        ("uint", "uint", "uint"),
        "uint",
        (),
        " ".join(
            f"c = c + ((a >> {shift}u) & 0xffu) * ((b >> {shift}u) & 0xffu);"
            for shift in (0, 8, 16, 24)
        )
        + " return c;",
    ),
}
# Mesa's shader compiler removes a binary16 round trip it recognizes, and with it the rounding (seen on llvmpipe). The
# set bit is in the half that is not read and keeps the two conversions apart.
_PACKED_DEFINITIONS = {
    "f32tof16": (("float",), "uint", (), "return packHalf2x16(vec2(a, 0.0));"),
    "f16tof32": (("uint",), "float", (), "return unpackHalf2x16(a | 0x10000u).x;"),
}
_TYPES = {
    "float": FLOAT32,
    "int": INT32,
    "uint": UINT32,
    "vec2": FLOAT32.with_lanes(2),
}


@functools.lru_cache(maxsize=None)
def _definition(name, lanes, packs):
    """The helper for ``lanes`` lanes; a vector one calls the scalar one for each."""
    operands, result, _needs, body = _source(name, packs)
    if lanes > 1:
        built = ", ".join(f"{PREFIX}{name}(a.{lane})" for lane in "xyzw"[:lanes])
        operands = tuple(f"{_VECTOR[operand]}{lanes}" for operand in operands)
        result = f"{_VECTOR[result]}{lanes}"
        body = f"return {result}({built});"
    parameters = ", ".join(f"{kind} {word}" for kind, word in zip(operands, "abc"))
    return _parsed(f"{result} {_helper_name(name, lanes)}({parameters}) {{ {body} }}")


@functools.lru_cache(maxsize=None)
def _parsed(text):
    (function,) = _parse(f"shader __cgl_packed_helpers {{ {text} }}")
    return function


def _source(name, packs):
    return (packs and _PACKED_DEFINITIONS.get(name)) or _DEFINITIONS[name]


def _helper_name(name, lanes):
    return f"{PREFIX}{name}" + (str(lanes) if lanes > 1 else "")


class _PackedFunctions(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.needed = {}

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode):
                continue
            replacement = self._replacement(child)
            if replacement is not child:
                replacement.source_location = child.source_location
                set_child(node, field, key, replacement)

    def _replacement(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        if name in self.scope.functions:
            return node
        if name == "infinity" and not arguments:
            if self.target in _C_TARGETS or self.target == "rust":
                bits = A.LiteralNode(0x7F800000, A.PrimitiveType("uint"))
                return self._typed(call("asfloat", [bits]), FLOAT32)
            return A.IdentifierNode("INFINITY")
        if name == "f32tof16_" and len(arguments) == 1:
            value = self.scope.infer(arguments[0])
            if value is None:
                return node
            half = "float16_t" if value.lanes == 1 else f"f16vec{value.lanes}"
            return call(half, arguments)
        if name == "__dp4a" and len(arguments) == 3 and self.target != "cuda":
            operands = [self.scope.infer(argument) for argument in arguments]
            if any(value is None for value in operands):
                return node
            unsigned = operands[0].kind == "u" and operands[1].kind == "u"
            name = "dot4add_u8packed" if unsigned else "dot4add_i8packed"
            wanted = _DEFINITIONS[name][0]
            arguments = [
                argument if value == _TYPES[word] else call(word, [argument])
                for argument, value, word in zip(arguments, operands, wanted)
            ]
            node = self._typed(call(name, arguments), _TYPES[wanted[2]])
        if self.target not in _WITHOUT.get(name, ()):
            return node
        packs = self.target in _PACKS_HALF
        operands, result, needs, _body = _source(name, packs)
        if len(arguments) != len(operands):
            return node
        lanes = 1
        if operands in (("float",), ("uint",)) and name != "unpackHalf2x16":
            value = self.scope.infer(arguments[0])
            if value is None:
                return node
            lanes = value.lanes
        for scalar in {1, lanes}:
            self.needed[name, scalar] = needs
        value = _TYPES[result]
        return self._typed(
            call(_helper_name(name, lanes), arguments),
            value.with_lanes(lanes) if lanes > 1 else value,
        )

    @staticmethod
    def _typed(node, value: HubType):
        node.annotations["cgl_rule_type"] = value
        return node

    def definitions(self):
        packs = self.target in _PACKS_HALF
        half = {helper for needs in self.needed.values() for helper in needs}
        yield from (
            _parsed(SCALAR_HELPERS[name][0]) for name in SCALAR_HELPERS if name in half
        )
        for name, lanes in sorted(self.needed):
            yield _definition(name, lanes, packs)


def lower_packed_functions(program, target) -> None:
    """Write the packed functions of ``program`` that ``target`` lacks as helpers, in place."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    walker = _PackedFunctions(program, target)
    walker.run_program()
    defined = {getattr(function, "name", None) for function in iter_functions(program)}
    added = []
    for definition in walker.definitions():
        if definition.name not in defined:
            function = clone(definition)
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program.functions[0:0] = added
