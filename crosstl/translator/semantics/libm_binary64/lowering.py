"""Calls of the exponential, logarithmic, trigonometric, inverse trigonometric and hyperbolic functions on binary64
values become calls of the helpers.

GLSL declares ``exp``, ``exp2``, ``log``, ``log2``, ``pow``, ``sin``, ``cos``, ``tan``, ``asin``, ``acos``,
``atan``, ``sinh``, ``cosh``, ``tanh``, ``asinh``, ``acosh`` and ``atanh`` for ``genFType`` only (GLSL 4.60 sections
8.1 and 8.2), the matching GLSL.std.450 instructions take 16- and 32-bit floating-point operands only, and HLSL's
take ``float`` (DXC converts a ``double`` operand to ``float``). Slang and Rust declare them for ``double``,
but slangc and rust-gpu write the instruction or intrinsic of the same name. A CrossGL program that calls them on
``double`` values, as CUDA, HIP and OpenCL C programs do, therefore had no correct form on the OpenGL, Vulkan,
DirectX, Slang and Rust targets: GLSL and HLSL output computed in binary32 or failed to compile, SPIR-V and Slang
output was refused, and Rust output compiled to SPIR-V that spirv-val rejects.
:func:`lower_binary64_math` rewrites each such call on those targets into a call of the binary64 helper
(:mod:`.exp_log`, :mod:`.power`, :mod:`.trig`, :mod:`.inverse_trig`, :mod:`.hyperbolic`, :mod:`.error_function`,
:mod:`.roots`), which it adds to the
program once, ahead of the program's functions, with the support functions it calls (:mod:`.bits`, :mod:`.roots`). A
vector operand calls a per-component lift of the helper, and GLSL's two-operand ``atan(y, x)`` is ``atan2(y, x)``.

The helpers are ``precise`` (no contraction or reassociation: GLSL, HLSL and Slang ``precise``, SPIR-V and Rust
``NoContraction``, OpenCL C ``FP_CONTRACT OFF``) and use only binary64 addition, subtraction, multiplication, division, comparison and
conversion, 32-bit integer arithmetic and the exact word access of ``packDouble2x32``/``unpackDouble2x32``. Their
error bound assumes correctly rounded binary64 operations with subnormals.

OpenCL C uses the helpers only for sine and cosine carrying a stricter source accuracy contract.
Targets with native binary64 math (CUDA, HIP, OpenCL C, Mojo) otherwise keep the call. For targets
without ``double`` (Metal, WGSL, GLSL ES) :mod:`..software_doubles` calls :func:`lower_binary64_math` and then computes
the helpers in integers. A call of a function the program defines itself under one of these names is left alone, and a program that defines a function with a helper's reserved name
is refused with :class:`Binary64MathError`.
"""

from __future__ import annotations

import functools
import re

from ... import ast as A
from ...diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..builtin_definitions import PREFIX as BUILTIN_PREFIX
from ..helpers import HELPER_MARK, is_helper
from ..hub_types import HubType, call_name, iter_functions
from ..rewrite import call, clone
from ..rule_table import FP_IEEE
from ..scoped_walk import ScopedWalker
from . import (
    bits,
    error_function,
    exp_log,
    extended,
    fused,
    hyperbolic,
    integer_angles,
    inverse_trig,
    power,
    roots,
    rounding,
    trig,
)

__all__ = [
    "BINARY64_TARGETS",
    "Binary64MathError",
    "FUNCTIONS",
    "SOFTWARE_TARGETS",
    "TARGET_FUNCTIONS",
    "helper_program_source",
    "lower_binary64_math",
]

# Targets whose built-in exponential, logarithmic, inverse trigonometric and hyperbolic functions take binary32
# operands at most.
BINARY64_TARGETS = frozenset({"opengl", "vulkan", "directx", "slang", "rust"})

# Targets without ``double``, for which :mod:`..software_doubles` writes the arithmetic of the helpers with integers.
SOFTWARE_TARGETS = frozenset({"metal", "wgsl", "gles", "webgl"})

# CrossGL built-in -> (helper, arity).
FUNCTIONS = {
    "exp": (exp_log.EXP, 1),
    "log": (exp_log.LOG, 1),
    "pow": (power.POW, 2),
    "exp2": (power.EXP2, 1),
    "log2": (power.LOG2, 1),
    "log10": (exp_log.LOG10, 1),
    "cbrt": (roots.CBRT, 1),
    "hypot": (roots.HYPOT, 2),
    "erf": (error_function.ERF, 1),
    "erfc": (error_function.ERFC, 1),
    "asin": (inverse_trig.ASIN, 1),
    "acos": (inverse_trig.ACOS, 1),
    "atan": (inverse_trig.ATAN, 1),
    "atan2": (inverse_trig.ATAN2, 2),
    "sinh": (hyperbolic.SINH, 1),
    "cosh": (hyperbolic.COSH, 1),
    "tanh": (hyperbolic.TANH, 1),
    "asinh": (hyperbolic.ASINH, 1),
    "acosh": (hyperbolic.ACOSH, 1),
    "atanh": (hyperbolic.ATANH, 1),
    "expm1": (hyperbolic.EXPM1, 1),
    "log1p": (hyperbolic.LOG1P, 1),
    "sin": (trig.SIN, 1),
    "cos": (trig.COS, 1),
    "tan": (trig.TAN, 1),
    # The libm rule family's hub intrinsics (rule_table.py), which lower.py keeps for binary64 operands.
    "__cgl_libm_sin": (trig.SIN, 1),
    "__cgl_libm_cos": (trig.COS, 1),
    # The round_away rule family's hub intrinsic (rule_table.py), which lower.py keeps for binary64 operands.
    "__cgl_round_away": (rounding.ROUND_AWAY, 1),
}
# Functions with target-specific binary64 requirements. HLSL declares them for ``float``, and DXC
# converts a ``double`` operand with a warning at most.
TARGET_FUNCTIONS = {
    # OpenCL C 3.0 Table 68 allows four ulps for double sin and cos. CUDA's libm contract allows two.
    "opencl": {name: FUNCTIONS[name] for name in ("__cgl_libm_sin", "__cgl_libm_cos")},
    "directx": {
        "floor": (rounding.FLOOR, 1),
        "ceil": (rounding.CEIL, 1),
        "trunc": (rounding.TRUNC, 1),
        "round": (rounding.ROUND_EVEN, 1),
        "roundEven": (rounding.ROUND_EVEN, 1),
        "rint": (rounding.ROUND_EVEN, 1),
        "sqrt": (roots.SQRT, 1),
    },
}
# Built-ins with a second form of another arity: (name, arity) -> the FUNCTIONS entry it computes.
_ALTERNATE_FORMS = {("atan", 2): "atan2"}
_LANE_NAMES = "xyzw"
_MARK = "libm_binary64"


class Binary64MathError(TranslationDiagnostic):
    """A binary64 math call the helpers cannot replace."""

    code = CODE_PREFIX + "binary64-math-unsupported"


@functools.lru_cache(maxsize=None)
def _definitions(integer_reduction=False):
    """Every helper and support function, in dependency order: name -> CrossGL definition."""
    return dict(
        bits.support_sources()
        + exp_log.sources()
        + power.sources()
        + roots.sources()
        + extended.sources()
        + error_function.sources()
        + inverse_trig.sources()
        + hyperbolic.sources()
        + rounding.sources()
        + (integer_angles.sources() if integer_reduction else trig.sources())
        + fused.sources()
    )


@functools.lru_cache(maxsize=None)
def _dependencies(name, integer_reduction=False):
    """The reserved functions the definition of ``name`` calls, each before its callers, then ``name``."""
    definitions = _definitions(integer_reduction)
    order = list(definitions)
    needed = set()

    def visit(current):
        if current in needed:
            return
        needed.add(current)
        text = definitions[current]
        for other in order:
            if other != current and re.search(rf"\b{re.escape(other)}\(", text):
                visit(other)

    visit(name)
    return tuple(other for other in order if other in needed)


def _lift_name(helper, lanes):
    return helper if lanes == 1 else f"{helper}_v{lanes}"


def _lift_source(helper, arity, lanes):
    vector = f"dvec{lanes}"
    parameters = ", ".join(f"{vector} x{index}" for index in range(arity))
    per_lane = ", ".join(
        f"{helper}({', '.join(f'x{index}.{lane}' for index in range(arity))})"
        for lane in _LANE_NAMES[:lanes]
    )
    return (
        f"{vector} {_lift_name(helper, lanes)}({parameters}) {{\n"
        f"    return {vector}({per_lane});\n}}"
    )


def helper_program_source(names) -> str:
    """A CrossGL program defining the helpers ``names`` and every function they call."""
    definitions = _definitions()
    needed = []
    for name in names:
        for dependency in _dependencies(name):
            if dependency not in needed:
                needed.append(dependency)
    ordered = [name for name in definitions if name in needed]
    return (
        "shader __cgl_rule_helpers {\n"
        + "\n\n".join(definitions[name] for name in ordered)
        + "\n}\n"
    )


@functools.lru_cache(maxsize=None)
def _parsed(key, portable_top=False, integer_reduction=False):
    """The parsed ``FunctionNode`` of a definition (a name) or of a lift (``(helper, arity, lanes)``)."""
    from ...source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    if portable_top:
        text = (
            integer_angles.scale(portable=True)
            if key == integer_angles.SCALED
            else fused.PORTABLE_TOP
        )
    elif isinstance(key, tuple):
        text = _lift_source(*key)
    else:
        text = _definitions(integer_reduction)[key]
    program = SOURCE_REGISTRY.get("cgl").parse(
        "shader __cgl_rule_helpers {\n" + text + "\n}\n"
    )
    (function,) = program.functions
    return function


class _Calls(ScopedWalker):
    """Rewrites binary64 calls in place and records the helpers they need."""

    def __init__(self, program, target, user_names, source, ieee):
        super().__init__(program)
        self.target = target
        # Only Metal has native 64-bit integers among the software targets.
        self.integer_reduction = target == "metal"
        self.user_names = user_names
        binary32_only = target in BINARY64_TARGETS or target in SOFTWARE_TARGETS
        self.functions = dict(FUNCTIONS) if binary32_only else {}
        if not (target == "directx" and source in ("directx", "hlsl")):
            # A program's own ``sqrt(d)`` in HLSL computes in ``float``.
            self.functions.update(TARGET_FUNCTIONS.get(target, {}))
        if ieee and target in BINARY64_TARGETS:
            self.functions["fma"] = (fused.FMA, 3)
        self.needed = []
        self.count = 0

    def pair_bessel_phase(self, function):
        """Use one reduction for the two calls in the generated Bessel phase."""
        if (
            not is_helper(function)
            or function.annotations[HELPER_MARK] == _MARK
            or "sin" not in self.functions
            or "cos" not in self.functions
            or self.user_names.intersection(("sin", "cos"))
        ):
            return
        # Both definitions have the same signature. Keep the name used by
        # both orders and install only the paired kernel's dependencies.
        phase = trig.BESSEL_PHASE
        function.body = clone(_parsed(phase, False, self.integer_reduction).body)
        function.annotations[HELPER_MARK] = _MARK
        self.needed.extend(_dependencies(phase, self.integer_reduction)[:-1])
        self.count += 2

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in self.functions or name in self.user_names:
            return
        arguments = list(node.arguments or [])
        helper, arity = self.functions[
            _ALTERNATE_FORMS.get((name, len(arguments)), name)
        ]
        if len(arguments) != arity:
            return
        types = [self.scope.infer(argument) for argument in arguments]
        if not any(_is_binary64(value) for value in types):
            return
        lanes = max(value.lanes for value in types if value is not None)
        operands = [
            _as_binary64(argument, value, lanes)
            for argument, value in zip(arguments, types)
        ]
        if lanes not in (1, 2, 3, 4):
            raise Binary64MathError(
                f"{name} on {lanes} binary64 components has no helper for {self.target}",
                target=self.target,
            )
        for key in [
            *_dependencies(helper, self.integer_reduction),
            (helper, arity, lanes),
        ]:
            if key == (helper, arity, 1):
                continue
            if key not in self.needed:
                self.needed.append(key)
        callee = A.IdentifierNode(_lift_name(helper, lanes))
        node.function = node.name = callee
        node.arguments = node.args = operands
        node.annotations["cgl_rule_type"] = HubType("f", 64, lanes)
        self.count += 1


def _is_binary64(value):
    return value is not None and value.kind == "f" and value.bits == 64


def _as_binary64(argument, value, lanes):
    """``argument`` as a binary64 operand of ``lanes`` components.

    A binary64 scalar of a vector call is splat, and an operand of another type is converted, which is exact for
    every binary16, binary32 and 32-bit integer value. A scalar literal keeps its spelling, which the generators
    convert to the parameter's type, and an operand of unknown type is left to them as well.
    """
    if value is None or (isinstance(argument, A.LiteralNode) and lanes == 1):
        return argument
    if _is_binary64(value) and value.lanes == lanes:
        return argument
    if value.lanes not in (1, lanes):
        return argument
    return call("double" if lanes == 1 else f"dvec{lanes}", [argument])


def _order_key(key, order):
    """Definitions in dependency order, then the vector lifts."""
    if isinstance(key, tuple):
        return (1, order.index(key[0]), key[2])
    return (0, order.index(key), 0)


def lower_binary64_math(program, target, source=None, *, families=()) -> int:
    """Rewrite the binary64 calls of the FUNCTIONS built-ins for ``target``; returns their count."""
    target = str(target or "").lower()
    if target not in {*BINARY64_TARGETS, *SOFTWARE_TARGETS, *TARGET_FUNCTIONS}:
        return 0
    functions = list(iter_functions(program))
    existing = {function.name: function for function in functions}
    for function in functions:
        name = getattr(function, "name", None) or ""
        if name.startswith(bits.PREFIX) and not is_helper(function):
            raise Binary64MathError(
                f"the program defines {name}, a name reserved for the binary64 math helpers",
                target=target,
            )
    user_names = set(existing)
    walker = _Calls(program, target, user_names, source, FP_IEEE in families)
    phase = existing.get(BUILTIN_PREFIX + "bessel_phase")
    if phase is not None:
        walker.pair_bessel_phase(phase)
    walker.run_program()
    if not walker.count:
        return 0
    if fused.FMA in walker.needed:
        for builtin in ("packDouble2x32", "unpackDouble2x32"):
            if builtin in user_names:
                raise Binary64MathError(
                    f"binary64 fma requires the built-in {builtin}, which the program redefines",
                    target=target,
                )
    program_functions = getattr(program, "functions", None)
    if not isinstance(program_functions, list):
        raise Binary64MathError(
            f"the program has no function list to receive the binary64 math helpers for {target}",
            target=target,
        )
    order = list(_definitions(walker.integer_reduction))
    added = []
    for key in sorted(walker.needed, key=lambda key: _order_key(key, order)):
        name = _lift_name(key[0], key[2]) if isinstance(key, tuple) else key
        if name in existing:
            continue
        portable_top = (
            key in (fused.TOP, integer_angles.SCALED) and "findMSB" in user_names
        )
        function = clone(_parsed(key, portable_top, walker.integer_reduction))
        function.annotations[HELPER_MARK] = _MARK
        added.append(function)
        existing[name] = function
    program_functions[0:0] = added
    return walker.count
