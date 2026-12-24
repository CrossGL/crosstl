"""The conversions GLSL makes in calls of its built-in functions and scalar constructors, for other targets.

GLSL 4.60 section 4.1.10 converts ``int`` and ``uint`` operands to ``float`` or ``double``, and ``int`` to ``uint``, to
find an overload: ``sqrt(n)``, ``pow(2, x)``, ``max(n, 0.5)`` and ``mix(1, 3, t)`` compute in ``float``. Section 5.4.1
gives a scalar constructor the first component of a vector: ``int(gl_GlobalInvocationID)``. CrossGL keeps the calls as
they are written, and SPIR-V, Rust, CUDA, HIP, Mojo and OpenCL C have neither form. :func:`write_glsl_conversions`
writes them out as ``sqrt(float(n))`` and ``int(gl_GlobalInvocationID.x)``. An operand whose type cannot be inferred,
and a call of a function the program declares, stay as they are.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import FLOAT32, UINT32, HubType, call_name
from .memory_places import literal_int
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["write_glsl_conversions"]

_SOURCES = frozenset({"opengl", "glsl"})
_KEEPING_TARGETS = frozenset(
    {"", "cgl", "crossgl", "opengl", "glsl", "webgl", "gles", "essl"}
)
# Functions whose operands are all of one floating-point type (GLSL 4.60 sections 8.1 to 8.5 and 8.14).
_FLOATING = frozenset(
    """radians degrees sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh pow exp log exp2 log2 sqrt
    inversesqrt floor trunc round roundEven ceil fract mod step smoothstep length distance dot cross normalize
    faceforward reflect refract dFdx dFdy dFdxFine dFdyFine dFdxCoarse dFdyCoarse fwidth fwidthFine
    fwidthCoarse""".split()
)
# Functions with overloads for floating-point and for integer operands, all of one type.
_NUMERIC = frozenset({"min", "max", "clamp"})
_SCALARS = frozenset({"int", "uint", "float", "double", "bool"})
_CONSTRUCTORS = {
    FLOAT32: ("float", "vec"),
    HubType("f", 64): ("double", "dvec"),
    UINT32: ("uint", "uvec"),
}


class _Conversions(ScopedWalker):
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
        if name in _SCALARS:
            value = self.scope.infer(arguments[0])
            if len(arguments) == 1 and value is not None and value.lanes > 1:
                # ``arguments`` and its ``args`` alias share one list.
                arguments[0] = A.MemberAccessNode(arguments[0], "x")
        elif name in _FLOATING or name in _NUMERIC or name == "mix":
            self._operands(name, arguments)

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
        elif name not in _NUMERIC:
            common = FLOAT32
        elif len(known) == len(types) and any(value.kind == "u" for value in known):
            common = UINT32
        else:
            return
        if common not in _CONSTRUCTORS:
            return
        scalar, vector = _CONSTRUCTORS[common]
        for index, value in enumerate(types):
            if value is None or value.kind not in "iu" or value.bits != 32:
                continue
            if value.scalar != common:
                constructor = scalar if value.lanes == 1 else f"{vector}{value.lanes}"
                literal = literal_int(arguments[index])
                if common == FLOAT32 and literal is not None:
                    converted = A.LiteralNode(float(literal), A.PrimitiveType("float"))
                else:
                    converted = call(constructor, [arguments[index]])
                arguments[index] = converted


def write_glsl_conversions(program, source, target) -> None:
    """Write out the implicit conversions of a GLSL ``source``'s built-in calls for ``target``."""
    if (
        str(source or "").lower() in _SOURCES
        and str(target or "").lower() not in _KEEPING_TARGETS
    ):
        _Conversions(program).run_program()
