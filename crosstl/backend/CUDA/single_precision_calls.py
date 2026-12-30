"""``sinf(M_PI * x)`` in CUDA and HIP source: the argument of a single-precision function is a ``float``.

C++ converts a ``double`` or integer operand to the type of the parameter ([conv.double], [conv.fpint]). CrossGL has
one ``sin`` for every type, which would compute in ``double`` for the first and has no meaning for the second, so
:func:`narrow_single_precision_arguments` writes the conversion.
"""

from __future__ import annotations

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    UnaryOpNode,
)
from .arithmetic_types import literal_type, promoted_type
from .record_types import walk
from .template_instances import _TYPE_NAMES, _parameter, _type_words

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
# Preserve these conversions even when an alias obscures the argument
# type. An exact global overload can still take precedence.
_FLOAT_SIGNATURES = {
    "fabsf": ("float",),
    "floorf": ("float",),
    "ceilf": ("float",),
    "roundf": ("float",),
    "sqrtf": ("float",),
    "__fsqrt_rn": ("float",),
    "fminf": ("float", "float"),
    "fmaxf": ("float", "float"),
}
# Functions whose second parameter is an integer.
_WITH_EXPONENTS = frozenset({"ldexpf", "scalbnf"})
SINGLE_PRECISION_NAMES = frozenset({*(f"{name}f" for name in _FUNCTIONS), *_INTRINSICS})


def narrow_single_precision_arguments(program, types):
    """Convert the ``double`` and integer arguments of single-precision functions in ``program``; ``types`` is a ``TypeReader``."""
    functions = [
        function
        for field in ("functions", "kernels", "statements")
        for function in getattr(program, field, None) or []
    ]
    for struct in getattr(program, "structs", None) or []:
        for field in ("methods", "static_methods", "members"):
            functions += getattr(struct, field, None) or []
    # A nested ::fminf can itself select an overload that returns a
    # different type. Resolve it first, but only in a program that declares
    # such functions. The ordinary library path retains its original walk.
    overloads = any(name in types.functions for name in _FLOAT_SIGNATURES)
    for function in functions:
        if isinstance(function, FunctionNode):
            resolved = set() if overloads else None
            for node in walk(function.body, operands_first=overloads):
                if (
                    not isinstance(node, FunctionCallNode)
                    or not isinstance(node.name, str)
                    or node.name.removeprefix("::") not in SINGLE_PRECISION_NAMES
                    or node.name in types.functions
                ):
                    continue
                name = node.name.removeprefix("::")
                if (
                    resolved is not None
                    and node.name != name
                    and name in _FLOAT_SIGNATURES
                ):
                    selected = _global_overload(
                        types, function, name, node.args, resolved
                    )
                    resolved.add(id(node))
                    if selected:
                        node.name = name
                        continue
                count = 1 if name in _WITH_EXPONENTS else None
                narrow_unknown = name in _FLOAT_SIGNATURES
                for index, argument in enumerate(node.args[:count]):
                    node.args[index] = _converted(
                        argument, types, function, narrow_unknown
                    )


def _converted(argument, types, function, narrow_unknown):
    """``argument`` as the ``float`` that the function takes."""
    if isinstance(argument, UnaryOpNode) and argument.op in ("-", "+"):
        inner = _converted(argument.operand, types, function, narrow_unknown)
        if isinstance(inner, str):
            argument.operand = inner
            return argument
    if isinstance(argument, str) and literal_type(argument):
        # CrossGL gives a literal with a fraction the type of the function.
        return f"{argument}.0f" if argument.isdigit() else argument
    given = types.type_of(argument, function)
    promoted = None if given is None else promoted_type(given)
    # A load through const double* has type const double before conversion.
    if promoted == "float" or (promoted is None and not narrow_unknown):
        return argument
    return CastNode("float", argument)


def _signature_type(text):
    """Compare 32-bit integer aliases without promoting a smaller type."""
    name = " ".join(_type_words(text))
    if name in {"int32_t", "uint32_t", "signed", "unsigned", "signed int", "uint"}:
        return promoted_type(name)
    return name


def _global_overload(types, caller, name, arguments, resolved):
    """Choose a global definition only for an exact scalar signature."""
    named = types.functions.get(name)
    if not named:
        return False
    # A forward declaration makes a later definition visible. A definition
    # alone never applies to an earlier call.
    position = getattr(caller, "namespace_offset", None)
    declarations = set()
    definitions = set()
    for function in named:
        if len(function.params) != len(arguments):
            continue
        signature = tuple(_signature_type(_parameter(p)[1]) for p in function.params)
        if function.body is not None:
            definitions.add(signature)
        offset = getattr(function, "global_lookup_offset", None)
        if offset is not None and position is not None and offset <= position:
            declarations.add(signature)
    if not declarations and position is not None:
        return False

    # A call such as ::fminf(a[i], b[i]) can select a program's int
    # overload instead of the library function taking two floats.
    given = []
    for arg in arguments:
        if not _direct_argument(arg, resolved):
            break
        kind = _signature_type(types.type_of(arg, caller) or "")
        if promoted_type(kind) is None:
            break
        given.append(kind)
    else:
        if tuple(given) in declarations and tuple(given) in definitions:
            return True
        if tuple(given) == _FLOAT_SIGNATURES[name]:
            return False
    raise TranslationDiagnostic(
        f"Cannot choose between a global definition of ::{name} and the float overload",
        code=f"{CODE_PREFIX}global-math-overload-unsupported",
    )


def _direct_argument(arg, resolved):
    """Expressions with a source type independent of another overload choice."""
    if isinstance(arg, ArrayAccessNode):
        return isinstance(arg.array, str)
    if isinstance(arg, FunctionCallNode):
        return id(arg) in resolved or (
            isinstance(arg.name, str) and arg.name in _TYPE_NAMES and len(arg.args) == 1
        )
    if isinstance(arg, UnaryOpNode):
        return arg.op in ("+", "-") and _direct_argument(arg.operand, resolved)
    if isinstance(arg, BinaryOpNode):
        return (
            arg.op in ("+", "-", "*", "/")
            and _direct_argument(arg.left, resolved)
            and _direct_argument(arg.right, resolved)
        )
    return isinstance(arg, (str, CastNode))
