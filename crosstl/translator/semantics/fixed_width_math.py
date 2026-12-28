"""Metal's and OpenCL C's fixed-width integer functions, for the targets that do not have them.

MSL 3.2 section 6.13 and OpenCL C 3.0 section 6.15.3 define these functions on 8-, 16-, 32- and 64-bit integer
scalars and vectors, signed and unsigned, component by component. CrossGL has them under Metal's names:

- ``addsat(x, y)``, ``subsat(x, y)`` and ``madsat(x, y, z)``: ``x + y``, ``x - y`` and ``x * y + z``, computed
  exactly and clamped to the range of the type.
- ``mulhi(x, y)``: the high half of the exact product, and ``madhi(x, y, z)``: ``mulhi(x, y) + z``, which wraps.
- ``absdiff(x, y)``: ``|x - y|`` without overflow, in the unsigned type of the same width.
- ``hadd(x, y)`` and ``rhadd(x, y)``: ``(x + y) >> 1`` and ``(x + y + 1) >> 1`` without overflow of the sum.
- ``rotate(x, n)``: the bits of ``x`` rotated left by ``n`` modulo the width.
- ``mul24(x, y)`` and ``mad24(x, y, z)``: the product, and the product plus ``z``, of 32-bit operands that hold
  24-bit values, so the 32-bit product is exact.

:func:`lower_fixed_width_math` rewrites a call into a call of a CrossGL helper, which it adds to the program once,
ahead of the program's functions. A helper computes in unsigned arithmetic, which wraps in every target, so that no
target's rule for a signed overflow applies. An 8- or 16-bit operand is computed in 32 bits, which hold every sum
and product of two of them, and the helper is told the width by its name; the result converts back. The high half
of a 32-bit product is taken from a 64-bit one in the targets where every device has 64-bit integers, which their
compilers turn into the one instruction for it, and is put together from 16-bit halves in the others.

``mul24`` and ``mad24`` need no helper: they are the multiplication and the addition.

Metal and OpenCL C output use native functions. A call of a function the program defines itself under one of these names
is left alone, and so is a call whose operand types are unknown or differ, which the target then refuses by name.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .helpers import HELPER_MARK, is_helper
from .hub_types import HubType, call_name, iter_functions
from .integer_types import (
    SCALAR_NAMES,
    VECTOR_PREFIXES,
    converted_operand,
    narrow_vector_type,
    replace_call,
    type_spelling,
)
from .rewrite import call, clone
from .scoped_walk import ScopedWalker

__all__ = ["FUNCTIONS", "FixedWidthMathError", "PREFIX", "lower_fixed_width_math"]

PREFIX = "cgl_rule_fixed_"
# CrossGL function -> the number of its operands.
FUNCTIONS = {
    "absdiff": 2,
    "addsat": 2,
    "hadd": 2,
    "mad24": 3,
    "madhi": 3,
    "madsat": 3,
    "mul24": 2,
    "mulhi": 2,
    "rhadd": 2,
    "rotate": 2,
    "subsat": 2,
}
_PRODUCTS = frozenset({"mul24", "mad24"})
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "metal", "opencl"})
# Every device of these targets has 64-bit integers.
_WIDE_PRODUCT_TARGETS = frozenset({"cuda", "hip", "mojo"})
_MARK = "fixed_width_math"
_LANE_NAMES = "xyzw"

# The helpers in terms of ``U`` and ``S``, the unsigned and the signed type that compute them, of ``$W`` bits, and
# of ``$H``, half of that. ``$N`` is the width of the operands, which is less than ``$W`` for 8 and 16 bits, ``$T``
# is one less, and ``$X`` and ``$M`` are the largest signed and unsigned values of ``$N`` bits.
_LIMITS = {
    "i": "S low = S(U(1) << $Tu);\n    S high = S(~(U(1) << $Tu));",
    "u": "U high = ~U(0);",
}
_FULL_WIDTH = {
    (
        "addsat",
        "u",
    ): (
        """
    U sum = a + b;
    return sum < a ? ~U(0) : sum;"""
    ),
    (
        "addsat",
        "i",
    ): (
        f"""
    {_LIMITS['i']}
    S sum = S(U(a) + U(b));
    if (((a ^ sum) & (b ^ sum)) < S(0)) {{
        return a < S(0) ? low : high;
    }}
    return sum;"""
    ),
    (
        "subsat",
        "u",
    ): (
        """
    return a < b ? U(0) : a - b;"""
    ),
    (
        "subsat",
        "i",
    ): (
        f"""
    {_LIMITS['i']}
    S difference = S(U(a) - U(b));
    if (((a ^ b) & (a ^ difference)) < S(0)) {{
        return a < S(0) ? low : high;
    }}
    return difference;"""
    ),
    (
        "mulhi",
        "u",
    ): (
        """
    U mask = (U(1) << $Hu) - U(1);
    U low = (a & mask) * (b & mask);
    U left = (a & mask) * (b >> $Hu);
    U right = (a >> $Hu) * (b & mask);
    U middle = (low >> $Hu) + (left & mask) + (right & mask);
    return (a >> $Hu) * (b >> $Hu) + (left >> $Hu) + (right >> $Hu) + (middle >> $Hu);"""
    ),
    (
        "mulhi",
        "i",
    ): (
        """
    U high = {p}mulhi_u$N(U(a), U(b));
    high = high - (a < S(0) ? U(b) : U(0));
    return S(high - (b < S(0) ? U(a) : U(0)));"""
    ),
    (
        "madsat",
        "u",
    ): (
        """
    U sum = a * b + c;
    return {p}mulhi_u$N(a, b) != U(0) || sum < c ? ~U(0) : sum;"""
    ),
    (
        "madsat",
        "i",
    ): (
        f"""
    {_LIMITS['i']}
    U product = U(a) * U(b);
    U sum = product + U(c);
    S upper = {{p}}mulhi_i$N(a, b) + (c < S(0) ? S(-1) : S(0));
    upper = upper + (sum < product ? S(1) : S(0));
    if (upper == (S(sum) < S(0) ? S(-1) : S(0))) {{
        return S(sum);
    }}
    return upper < S(0) ? low : high;"""
    ),
    (
        "madhi",
        "u",
    ): (
        """
    return {p}mulhi_u$N(a, b) + c;"""
    ),
    (
        "madhi",
        "i",
    ): (
        """
    return S(U({p}mulhi_i$N(a, b)) + U(c));"""
    ),
    (
        "absdiff",
        "u",
    ): (
        """
    return a < b ? b - a : a - b;"""
    ),
    (
        "absdiff",
        "i",
    ): (
        """
    return a < b ? U(b) - U(a) : U(a) - U(b);"""
    ),
}
_FULL_WIDTH["rotate", "u"] = """
    uint count = uint(b & U($T));
    return (a << count) | (a >> (($Wu - count) & $Tu));"""
_FULL_WIDTH["rotate", "i"] = """
    return S({p}rotate_u$N(U(a), U(b)));"""
for _kind, _type in (("u", "U"), ("i", "S")):
    _FULL_WIDTH["hadd", _kind] = f"""
    return (a >> 1u) + (b >> 1u) + (a & b & {_type}(1));"""
    _FULL_WIDTH["rhadd", _kind] = f"""
    return (a >> 1u) + (b >> 1u) + ((a | b) & {_type}(1));"""
# The high half of a 32-bit product where 64-bit integers are always there; ``L`` and ``M`` are the 64-bit types.
_WIDE_PRODUCT = {
    (
        "mulhi",
        "u",
    ): (
        """
    return U((M(a) * M(b)) >> 32u);"""
    ),
    (
        "mulhi",
        "i",
    ): (
        """
    return S((L(a) * L(b)) >> 32u);"""
    ),
}
# 8- and 16-bit operands as 32-bit values: no sum, difference or product of them overflows.
_NARROW = {
    ("addsat", "u"): "\n    return min(a + b, $Mu);",
    ("addsat", "i"): "\n    return max(min(a + b, $X), -$X - 1);",
    ("subsat", "u"): "\n    return a < b ? 0u : a - b;",
    ("subsat", "i"): "\n    return max(min(a - b, $X), -$X - 1);",
    ("madsat", "u"): "\n    return min(a * b + c, $Mu);",
    ("madsat", "i"): "\n    return max(min(a * b + c, $X), -$X - 1);",
    ("absdiff", "u"): "\n    return a < b ? b - a : a - b;",
    ("absdiff", "i"): "\n    return uint(a < b ? b - a : a - b);",
}
_NARROW["rotate", "u"] = """
    uint count = b & $Tu;
    return ((a << count) | (a >> ($Nu - count))) & $Mu;"""
_NARROW["rotate", "i"] = """
    return int({p}rotate_u$N(uint(a) & $Mu, uint(b)));"""
for _kind in "ui":
    _NARROW["mulhi", _kind] = "\n    return (a * b) >> $Nu;"
    _NARROW["madhi", _kind] = "\n    return ((a * b) >> $Nu) + c;"
    _NARROW["hadd", _kind] = "\n    return (a + b) >> 1u;"
    _NARROW["rhadd", _kind] = (
        f"\n    return (a + b + {'1u' if _kind == 'u' else '1'}) >> 1u;"
    )


class FixedWidthMathError(TranslationDiagnostic):
    """A program that takes the name of a fixed-width integer helper."""

    code = CODE_PREFIX + "fixed-width-math-unsupported"


def _helper_name(function, kind, bits):
    return f"{PREFIX}{function}_{kind}{bits}"


def _result_kind(function, kind):
    return "u" if function == "absdiff" else kind


def _definition(function, kind, bits, is_wide):
    """The CrossGL source of a scalar helper."""
    computed = max(bits, 32)
    if bits < 32:
        body = _NARROW[function, kind]
    elif bits == 32 and is_wide and (function, kind) in _WIDE_PRODUCT:
        body = _WIDE_PRODUCT[function, kind]
    else:
        body = _FULL_WIDTH[function, kind]
    names = {
        "U": SCALAR_NAMES["u", computed],
        "S": SCALAR_NAMES["i", computed],
        "M": SCALAR_NAMES["u", 64],
        "L": SCALAR_NAMES["i", 64],
    }
    operand = SCALAR_NAMES[kind, computed]
    parameters = ", ".join(f"{operand} {name}" for name in "abc"[: FUNCTIONS[function]])
    result = SCALAR_NAMES[_result_kind(function, kind), computed]
    text = (
        f"{result} {_helper_name(function, kind, bits)}({parameters}) {{{body}\n}}"
    ).replace("{p}", PREFIX)
    for mark, value in (
        ("$W", computed),
        ("$H", computed // 2),
        ("$T", bits - 1),
        ("$N", bits),
        ("$X", (1 << bits - 1) - 1),
        ("$M", (1 << bits) - 1),
    ):
        text = text.replace(mark, str(value))
    return re.sub(r"\b[USML]\b", lambda match: names[match[0]], text)


def _lift_definition(function, kind, bits, lanes):
    """The CrossGL source of the helper that applies a scalar one to each lane."""
    computed = max(bits, 32)
    operand = f"{VECTOR_PREFIXES[kind, computed]}{lanes}"
    result = f"{VECTOR_PREFIXES[_result_kind(function, kind), computed]}{lanes}"
    names = "abc"[: FUNCTIONS[function]]
    scalar = _helper_name(function, kind, bits)
    parameters = ", ".join(f"{operand} {name}" for name in names)
    values = ", ".join(
        f"{scalar}({', '.join(f'{name}.{lane}' for name in names)})"
        for lane in _LANE_NAMES[:lanes]
    )
    return f"{result} {scalar}_v{lanes}({parameters}) {{\n    return {result}({values});\n}}"


@functools.lru_cache(maxsize=None)
def _parsed(text):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(
        "shader __cgl_rule_helpers {\n" + text + "\n}\n"
    )
    (function,) = program.functions
    return function


class _Calls(ScopedWalker):
    """Rewrites the calls in place and records the helpers they need, each after the ones it calls."""

    infers_locals = True

    def __init__(self, program, target, user_names):
        super().__init__(program)
        self.user_names = user_names
        self.target = target
        self.is_wide = target in _WIDE_PRODUCT_TARGETS
        self.definitions = {}

    def _operand_type(self, argument):
        value = self.scope.infer(argument)
        if value is not None:
            return value
        if isinstance(argument, A.FunctionCallNode):
            return narrow_vector_type(call_name(argument))
        if isinstance(argument, A.IdentifierNode):
            declared = self.scope.lookup(argument.name)
            return narrow_vector_type(getattr(declared, "name", declared))
        return None

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in FUNCTIONS or name in self.user_names:
            return
        arguments = list(node.arguments or [])
        types = [self._operand_type(argument) for argument in arguments]
        if len(arguments) != FUNCTIONS[name] or len(set(types)) != 1:
            return
        value = types[0]
        if (
            value is None
            or value.kind not in ("i", "u")
            or value.bits not in (8, 16, 32, 64)
            or value.lanes not in (1, 2, 3, 4)
        ):
            return
        if (
            name == "mulhi"
            and self.target == "mojo"
            and (value.bits == 32 or (value.bits == 64 and value.lanes == 1))
        ):
            # Mojo's own product, which its generator writes.
            return
        if name in _PRODUCTS:
            if value.bits == 32:
                self._write_product(node, arguments, value)
            return
        self._write_call(node, name, arguments, value)

    def _write_product(self, node, arguments, value):
        result = A.BinaryOpNode(arguments[0], "*", arguments[1])
        if len(arguments) == 3:
            result = A.BinaryOpNode(result, "+", arguments[2])
        # A constructor of the value's own type stands in for the parentheses.
        replacement = call(type_spelling(value), [result])
        replacement.annotations["cgl_rule_type"] = value
        replace_call(node, replacement)

    def _write_call(self, node, name, arguments, value):
        computed = HubType(value.kind, max(value.bits, 32), value.lanes)
        helper = self._require(name, value.kind, value.bits)
        if value.lanes > 1:
            lift = f"{helper}_v{value.lanes}"
            self.definitions.setdefault(
                lift, _lift_definition(name, value.kind, value.bits, value.lanes)
            )
            helper = lift
        kind = _result_kind(name, value.kind)
        result = HubType(kind, computed.bits, value.lanes)
        replacement = call(
            helper,
            [converted_operand(argument, value, computed) for argument in arguments],
        )
        replacement.annotations["cgl_rule_type"] = result
        if value.bits < 32:
            result = HubType(kind, value.bits, value.lanes)
            replacement = call(type_spelling(result), [replacement])
            replacement.annotations["cgl_rule_type"] = result
        replace_call(node, replacement)

    def _require(self, function, kind, bits):
        name = _helper_name(function, kind, bits)
        if name not in self.definitions:
            text = _definition(function, kind, bits, self.is_wide)
            for called in re.findall(rf"{PREFIX}(\w+)_([iu])\d+\(", text):
                if called != (function, kind):
                    self._require(*called, bits)
            self.definitions[name] = text
        return name


def lower_fixed_width_math(program, target) -> int:
    """Rewrite the calls of :data:`FUNCTIONS` for ``target``; returns the number of helpers added."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS:
        return 0
    functions = list(iter_functions(program))
    names = {getattr(function, "name", None) or "" for function in functions}
    walker = _Calls(program, target, names & set(FUNCTIONS))
    walker.run_program()
    if not walker.definitions:
        return 0
    taken = {
        getattr(function, "name", None): function
        for function in functions
        if not is_helper(function)
    }
    for name in walker.definitions:
        if name in taken:
            raise FixedWidthMathError(
                f"the program defines {name}, a name reserved for the fixed-width integer helpers",
                target=target,
            )
    program_functions = getattr(program, "functions", None)
    if not isinstance(program_functions, list):
        raise FixedWidthMathError(
            f"the program has no function list to receive the fixed-width integer helpers for {target}",
            target=target,
        )
    added = []
    for name, text in walker.definitions.items():
        if name not in names:
            function = clone(_parsed(text))
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program_functions[0:0] = added
    return len(added)
