"""The conversions GLSL makes in calls of its built-in functions and scalar constructors, for other targets.

GLSL 4.60 section 4.1.10 converts ``int`` and ``uint`` operands to ``float`` or ``double``, and ``int`` to ``uint``, to
find an overload: ``sqrt(n)``, ``pow(2, x)``, ``max(n, 0.5)`` and ``mix(1, 3, t)`` compute in ``float``. An integer of
8 or 16 bits takes the type of the wider operand (GL_EXT_shader_explicit_arithmetic_types), so ``min(3 - i, u)`` of an
``int`` and a ``uint16_t`` compares as ``int``. Section 5.4.1 gives a scalar constructor the first component of a
vector: ``int(gl_GlobalInvocationID)``. CrossGL keeps the calls as they are written, and SPIR-V, Rust, CUDA, HIP, Mojo
and OpenCL C have neither form. :func:`write_glsl_conversions` writes them out as ``sqrt(float(n))`` and
``int(gl_GlobalInvocationID.x)``. An operand whose type cannot be inferred, and a call of a function the program
declares, stay as they are.

CrossGL's ``dot`` of integer vectors is an integer, as in HLSL and Slang, so the GLSL importer writes the conversions of
GLSL's ``dot`` itself. HLSL and Slang convert the operands of these functions in the same way ("Type conversion
rules"), but also spread a scalar operand of ``pow`` and ``atan2`` over the lanes of the other one.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .hub_types import (
    FLOAT32,
    INT32,
    UINT32,
    HubType,
    arithmetic_result,
    call_name,
)
from .memory_places import literal_int
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["write_glsl_conversions"]

# CrossGL follows GLSL, and Mojo's ``x ** 3`` is imported as its ``pow``. A Rust literal takes the type of the other
# operand, ``n.min(16)``, which comes to the same.
_SOURCES = frozenset({"opengl", "glsl", "cgl", "crossgl", "mojo", "rust"})
_INTEGER_DOT_SOURCES = frozenset({"directx", "hlsl", "slang"})
_KEEPING_TARGETS = frozenset(
    {"", "cgl", "crossgl", "opengl", "glsl", "webgl", "gles", "essl"}
)
# Functions whose operands are all of one floating-point type (GLSL 4.60 sections 8.1 to 8.5 and 8.14).
_FLOATING = frozenset(
    """radians degrees sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh pow exp log exp2 log2 sqrt
    inversesqrt floor trunc round roundEven ceil fract mod fma step smoothstep length distance dot cross
    normalize faceforward reflect refract dFdx dFdy dFdxFine dFdyFine dFdxCoarse dFdyCoarse fwidth fwidthFine
    fwidthCoarse""".split()
)
# Functions with overloads for floating-point and for integer operands, all of one type.
_NUMERIC = frozenset({"min", "max", "clamp"})
# Functions without a CrossGL form for a scalar operand beside a vector.
_SAME_SHAPE = frozenset({"pow", "atan", "atan2"})
_SCALARS = frozenset({"int", "uint", "float", "double", "bool"})
_CONSTRUCTORS = {
    FLOAT32: ("float", "vec"),
    HubType("f", 64): ("double", "dvec"),
    INT32: ("int", "ivec"),
    UINT32: ("uint", "uvec"),
    HubType("i", 64): ("int64_t", "i64vec"),
    HubType("u", 64): ("uint64_t", "u64vec"),
}
# Targets that find the overloads as GLSL does, but have no 8- and 16-bit integers of their own.
_WIDENING_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})


class _Conversions(ScopedWalker):
    def __init__(self, program, numeric, spreads=False, narrow_only=False):
        super().__init__(program)
        self.numeric = numeric
        self.spreads = spreads
        self.narrow_only = narrow_only

    def run(self, function, stage):
        # The importer gathers a stage's inputs in a parameter of the entry point, and helpers name it too.
        entry = getattr(stage, "entry_point", None)
        self.scope.push()
        for parameter in getattr(entry, "parameters", None) or []:
            self.scope.declare(parameter.name, self.declared_type(parameter))
        super().run(function, stage)
        self.scope.pop()

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name, arguments = call_name(node), node.arguments or []
        if name in self.scope.functions or not arguments:
            return
        if self.narrow_only:
            if name in self.numeric:
                self._narrow_operands(arguments)
        elif name in _SCALARS:
            value = self.scope.infer(arguments[0])
            if len(arguments) == 1 and value is not None and value.lanes > 1:
                # ``arguments`` and its ``args`` alias share one list.
                arguments[0] = A.MemberAccessNode(arguments[0], "x")
        elif name in _FLOATING or name in self.numeric or name == "mix":
            self._operands(name, arguments)

    def _narrow_operands(self, arguments):
        """Convert the operands where an integer of 8 or 16 bits stands beside another type of integer."""
        types = [self.scope.infer(argument) for argument in arguments]
        if any(value is None or value.kind not in "iu" for value in types):
            return
        if any(value.bits < 32 for value in types):
            self._convert(arguments, types, _common_integer(types))

    def _operands(self, name, arguments):
        types = [self.scope.infer(argument) for argument in arguments]
        if name == "mix" and len(types) == 3:
            if types[2] is None or types[2].kind == "b":
                # ``mix(x, y, bvec)`` selects, and has integer overloads.
                return
        elif name == "mix":
            return
        known = [value for value in types if value is not None]
        floats = [value.scalar for value in known if value.kind == "f"]
        if floats:
            common = max(floats, key=lambda value: value.bits)
        elif name not in self.numeric:
            common = FLOAT32
        elif len(known) == len(types) and all(value.kind in "iu" for value in known):
            common = _common_integer(known)
        else:
            return
        self._convert(arguments, types, common)
        lanes = max((value.lanes for value in known), default=1)
        spread = self.spreads and name in _SAME_SHAPE and common in _CONSTRUCTORS
        if spread and lanes > 1:
            _, vector = _CONSTRUCTORS[common]
            for index, value in enumerate(types):
                if value is not None and value.lanes == 1:
                    arguments[index] = call(f"{vector}{lanes}", [arguments[index]])

    @staticmethod
    def _convert(arguments, types, common):
        if common not in _CONSTRUCTORS:
            return
        scalar, vector = _CONSTRUCTORS[common]
        for index, value in enumerate(types):
            if value is None or value.kind not in "iu":
                continue
            if common == FLOAT32 and value.bits == 64:
                # GLSL converts integers of 64 bits to ``double`` only.
                continue
            if value.scalar != common:
                constructor = scalar if value.lanes == 1 else f"{vector}{value.lanes}"
                literal = literal_int(arguments[index])
                if common == FLOAT32 and literal is not None:
                    converted = A.LiteralNode(float(literal), A.PrimitiveType("float"))
                else:
                    converted = call(constructor, [arguments[index]])
                arguments[index] = converted


def _common_integer(types):
    """The type that integers of ``types`` are converted to: their own if they agree, else C's common type."""
    scalars = {value.scalar for value in types}
    if len(scalars) == 1:
        return scalars.pop()
    return functools.reduce(arithmetic_result, scalars)


def write_glsl_conversions(program, source, target) -> None:
    """Write out the implicit conversions of the built-in calls of a GLSL, HLSL or Slang ``source`` for ``target``."""
    source, target = str(source or "").lower(), str(target or "").lower()
    if target in _KEEPING_TARGETS:
        if target in _WIDENING_TARGETS:
            _Conversions(program, _NUMERIC, narrow_only=True).run_program()
        return
    numeric = _NUMERIC | {"dot"}
    if source in _SOURCES:
        _Conversions(program, numeric).run_program()
    elif source in _INTEGER_DOT_SOURCES and target not in _INTEGER_DOT_SOURCES:
        _Conversions(program, numeric, True).run_program()
