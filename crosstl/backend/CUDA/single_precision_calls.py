"""``sinf(M_PI * x)`` in CUDA and HIP source: the argument of a single-precision function is a ``float``.

C++ converts a ``double`` operand to the type of the parameter ([conv.double]). CrossGL has one ``sin`` for every
type, which would compute in ``double`` for it, so :func:`narrow_single_precision_arguments` writes the conversion.
"""

from __future__ import annotations

from ..common_ast import CastNode, FunctionCallNode, FunctionNode
from .arithmetic_types import literal_type
from .record_types import walk

__all__ = ["SINGLE_PRECISION_NAMES", "narrow_single_precision_arguments"]

# The names of the CUDA Math API with an ``f`` for single precision, without it.
_FUNCTIONS = """
acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh cospi erf erfc erfcinv erfcx erfinv exp exp10 exp2
expm1 fabs fdim floor fma fmax fmin fmod frexp hypot ilogb ldexp lgamma llrint llround log log10 log1p log2 logb lrint
lround modf nearbyint nextafter normcdf normcdfinv pow rcbrt remainder remquo rhypot rint round rsqrt scalbn sin sincos
sincospi sinh sinpi sqrt tan tanh tgamma trunc
""".split()
_INTRINSICS = """
__cosf __exp10f __expf __fdividef __log10f __log2f __logf __powf __saturatef __sinf __sincosf __tanf __fadd_rn __fsub_rn
__fmul_rn __fdiv_rn __fmaf_rn __frcp_rn __fsqrt_rn __frsqrt_rn
""".split()
SINGLE_PRECISION_NAMES = frozenset({*(f"{name}f" for name in _FUNCTIONS), *_INTRINSICS})


def narrow_single_precision_arguments(program, types):
    """Convert the ``double`` arguments of single-precision functions in ``program``; ``types`` is a ``TypeReader``."""
    functions = [
        function
        for field in ("functions", "kernels", "statements")
        for function in getattr(program, field, None) or []
    ]
    for struct in getattr(program, "structs", None) or []:
        for field in ("methods", "static_methods", "members"):
            functions += getattr(struct, field, None) or []
    for function in functions:
        if isinstance(function, FunctionNode):
            for node in walk(function.body):
                if (
                    not isinstance(node, FunctionCallNode)
                    or not isinstance(node.name, str)
                    or node.name.removeprefix("::") not in SINGLE_PRECISION_NAMES
                    or node.name in types.functions
                ):
                    continue
                node.args[:] = [
                    (
                        CastNode("float", argument)
                        # CrossGL gives a literal the type of the function.
                        if not (isinstance(argument, str) and literal_type(argument))
                        and types.type_of(argument, function) == "double"
                        else argument
                    ) for argument in node.args
                ]
