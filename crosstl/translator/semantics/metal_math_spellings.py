"""MSL math functions that the other shading languages spell differently or lack.

CrossGL imported from Metal keeps MSL's math function names, and each generator maps them to its own spelling. Three
groups had no mapping, so the HLSL and GLSL generators emitted them verbatim (an undeclared function) and the
SPIR-V generator refused them. :func:`lower_metal_math_spellings` handles them for every target except Metal:

* ``powr(x, y)`` is ``pow(x, y)``. MSL defines ``powr`` for ``x >= 0`` (MSL 3.2 section 6.5), where ``pow`` of
  GLSL (8.2), HLSL and SPIR-V (GLSL.std.450 ``Pow``) computes the same value.
* ``exp10(x)`` becomes ``exp2(x * log2(10))``, the form GLSL and HLSL themselves give ``pow`` (GLSL 4.60 section 4.7.1
  bounds ``pow`` by ``exp2(y * log2(x))``), within MSL's fast-math bound for ``exp10``. CUDA and HIP keep ``exp10``:
  both math libraries declare ``exp10`` for ``double`` and ``exp10f`` for ``float`` (2 ulp in CUDA), closer than the
  rewrite for large operands.
* ``length_squared(x)`` is ``dot(x, x)`` and ``distance_squared(x, y)`` that of ``x - y`` (MSL 3.2 section 6.9). An
  operand that cannot be evaluated twice goes to a function (:mod:`.builtin_definitions`). Rust keeps both calls: ``glam``
  has the methods.
* ``sinpi``, ``cospi`` and ``tanpi`` reach this pass only where :mod:`.portable_math` does not lower them. They,
  ``asinpi``, ``acospi``, ``atanpi`` and ``atan2pi`` are exact at integers and
  half-integers in MSL (``sinpi(1.0)`` is ``0``), which ``sin(x * pi)`` is not. They are refused with
  :class:`MetalMathFunctionUnsupportedError` until an exact range reduction lowers them. CUDA and HIP keep ``sinpi``
  and ``cospi``: both math libraries declare ``sinpi``/``cospi`` for ``double`` and ``sinpif``/``cospif`` for
  ``float``, exact at integers and half-integers, and their generators pick the spelling for the operand's precision
  and apply it per component to vectors. Neither declares the inverse functions, so those stay refused there too.

OpenCL C keeps every call: it declares ``powr``, ``exp10`` and the seven ``pi`` functions with MSL's meaning
(OpenCL C 3.0 section 6.15.2), so its generator spells them itself.

A program that defines a function with one of these names keeps its calls.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions
from .rewrite import (
    child_slots,
    clone,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)

__all__ = [
    "METAL_MATH_SPELLINGS",
    "MetalMathFunctionUnsupportedError",
    "PI_FUNCTIONS",
    "SQUARED_LENGTHS",
    "lower_metal_math_spellings",
]

# log2(10), rounded to binary64; the product rounds once more to the operand's type.
LOG2_10 = 3.321928094887362
PI_FUNCTIONS = frozenset(
    {"sinpi", "cospi", "tanpi", "asinpi", "acospi", "atanpi", "atan2pi"}
)
_OPENCL_ARITY = {
    "powr": 2,
    "exp10": 1,
    **{name: 1 for name in PI_FUNCTIONS},
    "atan2pi": 2,
}
_SQUARED = {"length_squared": 1, "distance_squared": 2}
_ARITY = {**_OPENCL_ARITY, **_SQUARED}
METAL_MATH_SPELLINGS = frozenset(_ARITY)
SQUARED_LENGTHS = frozenset(_SQUARED)
_CARRYING = frozenset({"metal", "cgl", "crossgl", ""})
# Functions a target's own math library provides, so the call is kept for its generator.
_NATIVE_FUNCTIONS = {
    "cuda": frozenset({"sinpi", "cospi", "exp10"}),
    "hip": frozenset({"sinpi", "cospi", "exp10"}),
    "opencl": frozenset(_OPENCL_ARITY),
    "rust": frozenset(_SQUARED),
}


class MetalMathFunctionUnsupportedError(TranslationDiagnostic):
    """An MSL math function whose exact values the target has no function or lowering for."""

    def __init__(self, target, name):
        self.missing_capabilities = (f"{target}.metal-math-{name}",)
        super().__init__(
            f"{name} is exact at integers and half-integers, which {target} has no function for, and CrossTL "
            "does not lower it with an exact range reduction yet",
            target=target,
            code=f"{CODE_PREFIX}{target}-metal-math-function-unsupported",
        )


def _identifier(name):
    return A.IdentifierNode(name)


def _replacement(node, name, target, pure_functions):
    arguments = list(getattr(node, "arguments", None) or [])
    if len(arguments) != _ARITY[name]:
        return node
    if name in _NATIVE_FUNCTIONS.get(target, ()):
        return node
    if name in PI_FUNCTIONS:
        raise MetalMathFunctionUnsupportedError(target, name)
    if name == "powr":
        return A.FunctionCallNode(_identifier("pow"), arguments)
    if name in _SQUARED:
        if not all(is_pure(argument, pure_functions) for argument in arguments):
            return node
        vector = arguments[0]
        if len(arguments) == 2:
            vector = A.BinaryOpNode(vector, "-", arguments[1])
        return A.FunctionCallNode(_identifier("dot"), [vector, clone(vector)])
    scaled = A.BinaryOpNode(
        arguments[0], "*", A.LiteralNode(LOG2_10, A.PrimitiveType("float"))
    )
    return A.FunctionCallNode(_identifier("exp2"), [scaled])


def _rewrite(node, replace):
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        _rewrite(child, replace)
        replacement = replace(child)
        if replacement is not child:
            set_child(node, field, key, replacement)


def write_squared_lengths(program, target) -> int:
    """Write the squared lengths of operands that can be evaluated twice as dot products; returns how many.

    It runs before :mod:`.builtin_definitions`, which gives the calls that stay a function of their own.
    """
    return lower_metal_math_spellings(program, target, _SQUARED)


def lower_metal_math_spellings(program, target, calls=_ARITY) -> int:
    """Rewrite or refuse ``program``'s MSL-only math ``calls`` for ``target``; returns how many were rewritten."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    functions = list(iter_functions(program))
    names = set(calls) - {getattr(function, "name", None) for function in functions}
    # Two reads of one element in an expression that does not write memory give the same value.
    pure_functions = pure_user_function_names(functions) | {"buffer_load"}
    changed = 0

    def replace(node):
        nonlocal changed
        if not isinstance(node, A.FunctionCallNode):
            return node
        name = call_name(node)
        if name not in names:
            return node
        replacement = _replacement(node, name, target, pure_functions)
        changed += replacement is not node
        return replacement

    for function in functions:
        _rewrite(function, replace)
    return changed
