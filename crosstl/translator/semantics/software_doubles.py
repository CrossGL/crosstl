"""``double`` as its 64 bits, for a target that has no such type.

MSL has no ``double`` (Metal Shading Language Specification, section 2.1), nor have WGSL (section 6.2) and GLSL ES
(ESSL 3.20 section 4.1). This pass gives every ``double`` the type ``uint64_t`` and every ``dvecN`` the type
``u64vecN``. A value keeps its bytes, so buffers and constant blocks keep their layout for the host. Arithmetic,
comparisons and conversions call the functions of :mod:`.software_double_helpers`, which compute in integers and give
the bits that a machine with binary64 gives. In WGSL and GLSL ES :mod:`.wide_integers` then writes the 64-bit integers
as pairs of words.

The functions that languages with ``double`` build in come first, in CrossGL that computes with ``double``: ``dot``,
``mix`` or ``ldexp`` from :mod:`.builtin_definitions`, and ``sin``, ``exp`` or ``pow`` from :mod:`.libm_binary64`.
Matrices of ``double`` become structures of their columns (:mod:`.double_matrices`).

What the pass cannot rewrite is refused with :class:`DoubleUnsupportedError`: atomics on ``double``, a call of a function
that is not known here, and a module constant whose value is not known.
"""

from __future__ import annotations

import math
import struct

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..standard_constants import standard_math_constant
from . import software_double_helpers as H
from .aggregate_equality import lower_aggregate_equality
from .bfloat16 import bfloat16_type
from .builtin_function_names import BUILTIN_FUNCTION_NAMES
from .builtin_input_reads import stage_entries
from .double_literals import type_double_literals
from .double_matrices import hold_double_matrices
from .function_name_collisions import (
    _rename_call,
    rename_functions,
    user_function_names,
)
from .helpers import is_helper
from .hub_types import (
    BOOL,
    FLOAT32,
    INT32,
    UINT32,
    HubType,
    arithmetic_result,
    call_name,
    iter_functions,
    type_from_name,
    type_from_node,
)
from .memory_places import root_name
from .resource_shadows import rename_shadows
from .rewrite import call, clone, is_pure, iter_subtree_nodes, set_child
from .scoped_walk import parameter_type
from .small_float_conversions import write_small_float_conversions
from .static_locals import _declared_names, _fresh_name
from .type_aliases import resolve_type_aliases
from .type_legalizer import BUFFER_CALLS, TypeLegalizer, mentions, nested_type

__all__ = ["DoubleUnsupportedError", "compute_doubles_in_integers"]

SOFTWARE_TARGETS = {
    "metal": (
        "Metal has no double type (Metal Shading Language Specification, section 2.1)"
    ),
    "gles": "GLSL ES 3.20 has no double type (section 4.1)",
    "webgl": "GLSL ES 3.00 has no double type (section 4.1)",
    "wgsl": "WGSL has no 64-bit floating-point type (WGSL section 6.2)",
}

_COMPARISONS = {
    "==": ("eq", False),
    "!=": ("eq", False),
    "<": ("lt", False),
    ">": ("lt", True),
    "<=": ("le", False),
    ">=": ("le", True),
}
_RELATIONS = {
    "equal": "==",
    "notEqual": "!=",
    "lessThan": "<",
    "greaterThan": ">",
    "lessThanEqual": "<=",
    "greaterThanEqual": ">=",
}
_ARITHMETIC = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "fmod"}
_LOGICAL = frozenset({"&&", "||", "^^"})
_STEPS = {"++": "+", "--": "-"}
# Built-in functions of doubles alone: name -> helper.
_FUNCTIONS = {
    "abs": "abs",
    "fabs": "abs",
    "sign": "sign",
    "floor": "floor",
    "ceil": "ceil",
    "trunc": "trunc",
    "round": "rint",
    "roundEven": "rint",
    "rint": "rint",
    "sqrt": "sqrt",
    "isnan": "isnan",
    "isinf": "isinf",
    "min": "min",
    "max": "max",
    "fmin": "min",
    "fmax": "max",
    "fmod": "fmod",
    "copysign": "copysign",
    "fma": "fma",
}
_ATOMIC_PREFIXES = ("atomic", "Interlocked", "imageAtomic")
_VALUE = "cgl_double_value"
# The type that an earlier pass wrote on a call, for :meth:`.hub_types.TypeScope.infer`.
_CARRIED = "cgl_rule_type"


class DoubleUnsupportedError(TranslationDiagnostic):
    """A use of a ``double`` that has no form on its 64 bits."""

    def __init__(self, target, what, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.64-bit-floating-point-type",)
        super().__init__(
            f"{target} output cannot write {what}: {SOFTWARE_TARGETS[target]}",
            target=target,
            code=f"{CODE_PREFIX}{target}-double-unsupported",
        )


def _is_double(value) -> bool:
    return value is not None and value.kind == "f" and value.bits == 64


def _bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _constant(value: float):
    """The literal with the bits of ``value``."""
    literal = A.LiteralNode(_bits(value), A.PrimitiveType("uint64_t"))
    literal.annotations[_VALUE] = value
    return literal


def _binary32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _integer_literal(expr):
    """The type of an integer literal behind any number of signs, or ``None``."""
    while isinstance(expr, A.UnaryOpNode):
        expr = expr.operand
    known = type_from_node(getattr(expr, "literal_type", None))
    return known if known is not None and known.kind in "iu" else None


def _literal_value(expr):
    """The value of a number literal as a double, with or without a sign, or ``None``."""
    if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
        value = _literal_value(expr.operand)
        if value is None or expr.op == "+":
            return value
        known = _integer_literal(expr.operand)
        if known is not None and known.kind == "u":
            return None  # ``-1u`` is 4294967295.
        return 0.0 if known is not None and value == 0 else -value
    if not isinstance(expr, A.LiteralNode) or type(expr.value) not in (int, float):
        return None
    value = float(expr.value)
    if expr.get_annotation(A.FLOAT_LITERAL_SUFFIX) is not None:
        return _binary32(value)
    return value


def _divide(left, right):
    if right:
        return left / right
    if left == 0 or math.isnan(left):
        return math.nan
    return math.copysign(math.inf, math.copysign(1, left) * math.copysign(1, right))


_FOLDS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _divide,
}


def _spelled(value) -> str:
    """The CrossGL name of the type ``value``."""
    scalar, vector = {
        ("f", 16): ("half", "f16vec"),
        ("f", 32): ("float", "vec"),
        ("f", 64): ("double", "dvec"),
        ("i", 8): ("int8_t", "i8vec"),
        ("i", 16): ("int16_t", "i16vec"),
        ("i", 32): ("int", "ivec"),
        ("i", 64): ("int64_t", "i64vec"),
        ("u", 8): ("uint8_t", "u8vec"),
        ("u", 16): ("uint16_t", "u16vec"),
        ("u", 32): ("uint", "uvec"),
        ("u", 64): ("uint64_t", "u64vec"),
    }.get((value.kind, value.bits), ("bool", "bvec"))
    return scalar if value.lanes == 1 else f"{vector}{value.lanes}"


def _word_type(value):
    return A.NamedType("uint64_t" if value.lanes == 1 else f"u64vec{value.lanes}")


def _replaced(node):
    """``node`` with every ``double`` in it replaced by its bits, or ``None`` when it has none."""
    if isinstance(node, str):
        value = type_from_name(node)
        return _word_type(value) if _is_double(value) else None
    if not isinstance(node, A.TypeNode):
        return None
    value = type_from_node(node)
    if _is_double(value) and not isinstance(node, A.ReferenceType):
        return _word_type(value)
    return nested_type(node, _replaced)


class _SoftwareDoubles(TypeLegalizer):
    """Rewrites the doubles of one program."""

    noun = "double"

    def __init__(self, program, target, source):
        super().__init__(program, target)
        self.source = source
        self.contract = False
        self.renamed = {}
        self.reserved = set()
        # The constants and variables of the program whose values only a function computes.
        self.computed = []

    def replaces(self, value):
        return _is_double(value)

    def replaced(self, node):
        return _replaced(node)

    def spelling(self, value):
        return _spelled(value)

    def refuse(self, what, node=None):
        raise DoubleUnsupportedError(
            self.target, what, getattr(node, "source_location", None)
        )

    def known_value(self, expr):
        return expr.annotations.get(_VALUE) if isinstance(expr, A.ASTNode) else None

    def constant(self, value):
        return _constant(value)

    def from_literal(self, expr, wanted):
        value = _literal_value(expr)
        return None if value is None else self.splat(_constant(value), wanted.lanes)

    def computes(self, name):
        return name in self.functions or name.startswith(H.PREFIX)

    def uncomputed(self, node):
        self.computed.append(node)

    def helper(self, name, *arguments, lanes=1):
        self.required.add((name, lanes))
        return call(H.lifted(name, lanes), list(arguments))

    # The program ------------------------------------------------------------------------------------------------
    def run(self):
        self.name_overloads()
        self.rewrite_program()
        for overloads in self.functions.values():
            for function in overloads:
                function.name = self.renamed.get(id(function), function.name)
        self.retype()
        _compute_in_functions(self.program, self.computed, self.target)
        helpers = [H.helper_function(key) for key in H.closure(self.required)]
        self.program.functions[0:0] = helpers
        if self.reserved:
            self.name_helpers(helpers)

    def name_helpers(self, helpers):
        """Keep user variables and buffer bindings, including ones with a helper's name."""
        renamed = {}
        for function in helpers:
            name = function.name
            if name in self.reserved:
                function.name = _fresh_name(f"{name}_fn", self.reserved)
                renamed[name] = function.name
        if renamed:
            for node in self.program.walk():
                if isinstance(node, A.FunctionCallNode):
                    name = call_name(node)
                    if name in renamed:
                        _rename_call(node, name, renamed[name])

    def function(self, function):
        # CUDA and HIP contract a product and sum in the same expression
        # by default. An explicit rounding mode or a bundled math helper
        # fixes its own rounding points.
        self.contract = (
            self.source in {"cuda", "hip"}
            and isinstance(function, A.FunctionNode)
            and not is_helper(function)
            and not any(a.name == "precise" for a in function.attributes or [])
        )
        try:
            super().function(function)
        finally:
            self.contract = False

    def name_overloads(self):
        """``f(double)`` and ``f(ulong)`` have one signature once both take 64 bits."""
        taken = None
        for name, overloads in self.functions.items():
            if len(overloads) < 2:
                continue
            groups = {}
            for function in overloads:
                types = [parameter_type(p) for p in function.parameters or []]
                original = tuple(_plain(t) for t in types)
                lowered = tuple(_plain(_replaced(t) or t) for t in types)
                groups.setdefault(lowered, {}).setdefault(original, []).append(function)
            for lowered, signatures in groups.items():
                if len(signatures) < 2:
                    continue
                # A prototype and its body need the same spelling. Different
                # placements of double can all become the same word signature.
                if taken is None:
                    taken = _declared_names(self.program)
                for original, functions in signatures.items():
                    if original != lowered:
                        fresh = _fresh_name(f"{name}_f64", taken)
                        for function in functions:
                            self.renamed[id(function)] = fresh

    def retype(self):
        super().retype()
        for node in self.program.walk():
            if not isinstance(node, (A.IdentifierNode, A.FunctionCallNode)):
                name = getattr(node, "name", None)
                if isinstance(name, str) and name.startswith(H.PREFIX):
                    self.reserved.add(name)
            known = node.annotations.get(_CARRIED)
            if _is_double(known):
                node.annotations[_CARRIED] = HubType("u", 64, known.lanes)

    # Expressions ------------------------------------------------------------------------------------------------
    def visit(self, node):
        if isinstance(node, A.IdentifierNode) and not self.scope.is_declared(node.name):
            named = standard_math_constant(node.name)
            if named is not None and named.scalar_type == "double":
                return _constant(float(named.decimal))
        return super().visit(node)

    def splat(self, expr, lanes):
        return expr if lanes == 1 else call(f"u64vec{lanes}", [expr])

    def converted(self, expr, known, wanted, node):
        lanes = known.lanes
        if lanes == 1 and wanted.lanes > 1:
            if known != wanted.scalar:
                expr = self.converted(expr, known, wanted.scalar, node)
            if _is_double(wanted):
                return self.splat(expr, wanted.lanes)
            return call(_spelled(wanted), [expr])
        if lanes != wanted.lanes:
            self.refuse("a conversion between vectors of different sizes", node)
        if _is_double(known):
            return self.from_double(expr, wanted, node)
        full = {"f": FLOAT32, "i": INT32, "u": UINT32, "b": UINT32}.get(known.kind)
        if full is None:
            self.refuse("a conversion of a value of this type to double", node)
        if known.kind in "iu" and known.bits == 64:
            name = "from_long" if known.kind == "i" else "from_ulong"
            return self.helper(name, expr, lanes=lanes)
        full = full.with_lanes(lanes)
        value = expr if known == full else call(_spelled(full), [expr])
        name = {"f": "from_float", "i": "from_int", "u": "from_uint"}[full.kind]
        return self.helper(name, value, lanes=lanes)

    def take(self, expr, wanted):
        if _is_double(wanted) and self.scope.infer(expr) is None:
            # A bfloat16, which has no value type of its own, is a float exactly.
            bfloat = bfloat16_type(self.scope.node_type(expr))
            if bfloat is not None:
                value = FLOAT32.with_lanes(bfloat.lanes)
                widened = call(_spelled(value), [self.visit(expr)])
                return self.converted(widened, value, wanted, expr)
        return super().take(expr, wanted)

    def from_double(self, expr, wanted, node):
        """The double ``expr`` as a value of another type with as many components."""
        lanes = wanted.lanes
        value = self.known_value(expr)
        if value is not None and wanted == FLOAT32 and math.isfinite(_binary32(value)):
            return A.LiteralNode(_binary32(value), A.PrimitiveType("float"))
        if wanted.kind == "b":
            return self.helper("truth", expr, lanes=lanes)
        if wanted.kind == "f" and wanted.bits in (16, 32):
            if wanted.bits == 32:
                return self.helper("to_float", expr, lanes=lanes)
            return call(_spelled(wanted), [self.helper("to_half", expr, lanes=lanes)])
        if wanted.kind not in "iu":
            self.refuse("a conversion of a double to a value of this type", node)
        if wanted.bits == 64:
            name = "to_long" if wanted.kind == "i" else "to_ulong"
            return self.helper(name, expr, lanes=lanes)
        name = "to_int" if wanted.kind == "i" else "to_uint"
        result = self.helper(name, expr, lanes=lanes)
        return result if wanted.bits == 32 else call(_spelled(wanted), [result])

    def literal(self, node):
        if _is_double(self.scope.infer(node)):
            value = _literal_value(node)
            if value is None:
                self.refuse(f"the literal '{node.value}'", node)
            return _constant(value)
        return node

    def unary(self, node):
        if (address := _reinterpreted_place(node)) is not None:
            # ``*(long long*)&d`` reads the bits of ``d``.
            known = self.scope.infer(address.operand)
            result = type_from_node(node.operand.target_type.pointee_type)
            if _is_double(known) or _is_double(result):
                return self.same_bytes(node, result, known, address.operand)
        known = self.scope.infer(node.operand)
        if not _is_double(known):
            self.children(node)
            return node
        lanes = known.lanes
        if node.op == "&" and self.target != "wgsl":
            set_child(node, "operand", None, self.visit(node.operand))
            return node
        if node.op in _STEPS:
            if getattr(node, "is_postfix", False):
                size = _constant(1.0 if node.op == "++" else -1.0)
                place = self.visit(node.operand)
                return self.helper("step", place, self.splat(size, lanes), lanes=lanes)
            one = A.LiteralNode(1, A.PrimitiveType("int"))
            step = A.AssignmentNode(node.operand, one, _STEPS[node.op] + "=")
            step.source_location = node.source_location
            return self.assignment(step)
        operand = self.visit(node.operand)
        value = self.known_value(operand)
        if node.op == "!":
            return A.UnaryOpNode("!", self.helper("truth", operand, lanes=lanes))
        if node.op == "+":
            return operand
        if node.op == "-":
            if value is not None:
                return _constant(-value)
            return self.helper("neg", operand, lanes=lanes)
        return self.refuse(f"'{node.op}' on a double", node)

    def binary(self, node):
        left, right = self.scope.infer(node.left), self.scope.infer(node.right)
        if not _is_double(left) and not _is_double(right):
            self.children(node)
            return node
        op = node.op
        if op in _LOGICAL:
            return A.BinaryOpNode(
                self.take(node.left, BOOL), op, self.take(node.right, BOOL)
            )
        common = arithmetic_result(left, right)
        if not _is_double(common):
            self.refuse(f"'{op}' on a double and a value of unknown type", node)
        if op not in _COMPARISONS and op not in _ARITHMETIC:
            self.refuse(f"'{op}' on doubles", node)
        if self.contract and op in {"+", "-"} and common.lanes == 1:
            fused = self.fused(node, common)
            if fused is not None:
                return fused
        a, b = self.take(node.left, common), self.take(node.right, common)
        if op in _COMPARISONS:
            return self.comparison(op, a, b, common.lanes)
        known = self.known_value(a), self.known_value(b)
        if op in _FOLDS and None not in known:
            return _constant(_FOLDS[op](*known))
        return self.helper(_ARITHMETIC[op], a, b, lanes=common.lanes)

    def fused(self, node, common):
        """Contract only a direct, side-effect-free product computed in double."""
        # For a*b + c*d, both compilers round c*d before fusing a*b.
        # A product computed in float must keep its narrower rounding.
        for product, other in ((node.left, node.right), (node.right, node.left)):
            if not (
                isinstance(product, A.BinaryOpNode)
                and product.op == "*"
                and self.scope.infer(product) == common
                and is_pure(node)
            ):
                continue
            a, b = self.take(product.left, common), self.take(product.right, common)
            c = self.take(other, common)
            if node.op == "-":
                if product is node.left:
                    c = self.helper("neg", c)
                else:
                    a = self.helper("neg", a)
            return self.helper("fma", a, b, c)
        return None

    def comparison(self, op, a, b, lanes):
        name, swapped = _COMPARISONS[op]
        result = self.helper(name, *((b, a) if swapped else (a, b)), lanes=lanes)
        if op != "!=":
            return result
        return call("not", [result]) if lanes > 1 else A.UnaryOpNode("!", result)

    def ternary(self, node):
        arms = [self.scope.infer(node.true_expr), self.scope.infer(node.false_expr)]
        result = self.scope.infer(node) if any(map(_is_double, arms)) else None
        if any(map(_is_double, arms)) and not _is_double(result):
            self.refuse("a choice between a double and a value of unknown type", node)
        chosen = self.scope.infer(node.condition)
        if result is not None and chosen is not None and chosen.lanes > 1:
            sides = (self.take(e, result) for e in (node.false_expr, node.true_expr))
            condition = self.take(node.condition, BOOL.with_lanes(chosen.lanes))
            return self.helper("pick", *sides, condition, lanes=result.lanes)
        set_child(node, "condition", None, self.take(node.condition, BOOL))
        for field, arm in zip(("true_expr", "false_expr"), arms):
            wanted = arm if result is None else result
            set_child(node, field, None, self.take(getattr(node, field), wanted))
        return node

    # Calls ------------------------------------------------------------------------------------------------------
    def constructor(self, node):
        result = type_from_node(node.constructor_type)
        types = [self.scope.infer(argument) for argument in node.arguments]
        if result is not None and any(map(_is_double, [result, *types])):
            return self.conversion(node, result, node.arguments, types)
        return super().constructor(node)

    def function_call(self, node):
        name = call_name(node)
        arguments = list(node.arguments or [])
        types = [self.scope.infer(argument) for argument in arguments]
        if name in self.functions:
            return self.program_call(node, name, arguments)
        result = type_from_name(name)
        if result is not None and any(map(_is_double, [result, *types])):
            return self.conversion(node, result, arguments, types)
        if name in self.scope.structs:
            return self.with_arguments(node, self.members(name, arguments))
        if name in BUFFER_CALLS:
            return self.buffer_call(node, name, arguments)
        if name == "packDouble2x32" and len(arguments) == 1:
            return self.helper("from_words", self.visit(arguments[0]))
        if name == "unpackDouble2x32" and len(arguments) == 1:
            return self.helper("words", self.take(arguments[0], HubType("f", 64)))
        if name.startswith("as_type<") and len(arguments) == 1:
            result = type_from_name(name[len("as_type<") : -1])
            return self.same_bytes(node, result, types[0], arguments[0])
        if any(map(_is_double, types)):
            return self.builtin(node, name, arguments, types)
        self.children(node)
        return node

    def same_bytes(self, node, result, known, argument):
        """``as_type`` to and from a double."""
        if not _is_double(result) and not _is_double(known):
            self.children(node)
            return node
        value = self.visit(argument)
        if result is not None and known is not None:
            other = known if _is_double(result) else result
            if other.bits == 64 and result.lanes == known.lanes:
                if other.kind == "i":
                    lanes = result.with_lanes(result.lanes)
                    kind = "u" if _is_double(result) else "i"
                    return call(_spelled(HubType(kind, 64, lanes.lanes)), [value])
                return value
            pair = UINT32.with_lanes(2)
            if other.bits == 32 and other.lanes == 2:
                if _is_double(result) and result.lanes == 1:
                    words = value if other == pair else _words(pair, value, known)
                    return self.helper("from_words", words)
                if _is_double(known) and known.lanes == 1:
                    words = self.helper("words", value)
                    return words if other == pair else _words(other, words, pair)
        written = call_name(node) or f"'{node.op}'"
        return self.refuse(f"'{written}' with this argument", node)

    def conversion(self, node, result, arguments, types):
        """``double(x)``, ``vec2(d)`` or ``dvec3(x, y, z)``, where a double goes in or out."""
        if len(arguments) == 1:
            known = types[0]
            if known is not None and known.lanes > result.lanes:
                # ``dvec2(v)`` and ``float(v)`` take the first components of a longer vector.
                return self.shortened(node, result, arguments[0], known)
            return self.take(arguments[0], result)
        taken = []
        for argument, known in zip(arguments, types):
            if known is None:
                self.refuse(f"'{_name(node)}' with an argument of unknown type", node)
            taken.append(self.take(argument, result.with_lanes(known.lanes)))
        new = _word_type(result).name if _is_double(result) else _spelled(result)
        return call(new, taken)

    def shortened(self, node, result, argument, known):
        value = self.visit(argument)
        lanes = A.MemberAccessNode(value, "xyzw"[: result.lanes])
        first = known.with_lanes(result.lanes)
        if first == result:
            return lanes
        return self.converted(lanes, first, result, node)

    def program_call(self, node, name, arguments):
        types = [self.scope.infer(argument) for argument in arguments]
        callee = self.callee(name, types, node)
        result = super().program_call(node, name, arguments)
        if id(callee) in self.renamed:
            result.function = result.name = A.IdentifierNode(self.renamed[id(callee)])
        return result

    def builtin(self, node, name, arguments, types):
        if name.startswith(_ATOMIC_PREFIXES):
            self.refuse(f"the atomic '{name}' on a double", node)
        if not name:
            self.refuse("a method call with a double", node)
        count = len(arguments)
        if name in ("mix", "select") and count == 3 and types[2] is not None:
            if types[2].kind == "b" and None not in types[:2]:
                common = arithmetic_result(types[0], types[1])
                sides = [self.take(argument, common) for argument in arguments[:2]]
                condition = self.visit(arguments[2])
                if types[2].lanes < common.lanes:
                    condition = call(f"bvec{common.lanes}", [condition])
                return self.helper("pick", *sides, condition, lanes=common.lanes)
        if None in types:
            self.refuse(f"'{name}' on a double and a value of unknown type", node)
        common = types[0]
        for known in types[1:]:
            common = arithmetic_result(common, known)
        lanes = common.lanes
        if name in _RELATIONS and count == 2:
            values = [self.take(argument, common) for argument in arguments]
            return self.comparison(_RELATIONS[name], *values, lanes)
        if name == "clamp" and count == 3:
            value, low, high = (self.take(item, common) for item in arguments)
            least = self.helper("max", value, low, lanes=lanes)
            return self.helper("min", least, high, lanes=lanes)
        helper = _FUNCTIONS.get(name)
        if helper == "abs" and self.source == "cuda":
            # PTX abs.f64 passes a NaN through, including its sign.
            helper = "cuda_abs"
        if helper is None or count != H.arity(helper):
            self.refuse(f"'{name}' on a double", node)
        values = [self.take(argument, common) for argument in arguments]
        return self.helper(helper, *values, lanes=lanes)


def _reinterpreted_place(node):
    """``&x`` of ``*(T*)&x``, or ``None``."""
    cast = node.operand
    if node.op == "*" and isinstance(cast, (A.CastNode, A.PointerReinterpretNode)):
        address = cast.expression
        if isinstance(cast.target_type, A.PointerType) and (
            isinstance(address, A.UnaryOpNode) and address.op == "&"
        ):
            return address
    return None


def _compute_in_functions(program, computed, target):
    """Move the values of the program variables ``computed``, in order, to the functions that need them.

    A constant, and a variable that nothing writes, becomes a constant local of each function that reads it. Another
    variable is set at the start of each entry point. The Metal generator makes a local of it in the entry points,
    which takes any initial value.
    """
    written = _written_names(program) if computed else ()
    constants = {
        node.name: node
        for node in computed
        if _is_constant(node) or node.name not in written
    }
    if target == "metal":
        computed = [node for node in computed if node.name in constants]
    if not computed:
        return
    rename_shadows(program, set(constants))
    moved = {id(node) for node in constants.values()}
    program.constants[:] = [node for node in program.constants if id(node) not in moved]
    program.global_variables[:] = [
        node for node in program.global_variables if id(node) not in moved
    ]
    entries = {id(entry) for _kind, entry, *_rest in stage_entries(program)}
    for function in list(iter_functions(program)):
        if not isinstance(function.body, A.BlockNode):
            continue
        assigned = [
            A.ExpressionStatementNode(
                A.AssignmentNode(
                    A.IdentifierNode(node.name), clone(node.initial_value), "="
                )
            )
            for node in computed
            if node.name not in constants and id(function) in entries
        ]
        needed = _read_names([function.body, *assigned], constants)
        function.body.statements[0:0] = [
            A.VariableNode(
                name,
                clone(getattr(node, "const_type", None) or node.var_type),
                clone(_initial_value(node)),
                qualifiers=["const"],
            )
            for name, node in constants.items()
            if name in needed
        ] + assigned
    for node in computed:
        if node.name not in constants:
            node.initial_value = None


def _written_names(program):
    """The names whose variables a function may change: by an assignment, a step, an argument or an address."""
    writers = {}
    for function in iter_functions(program):
        places = writers.setdefault(function.name, set())
        for index, parameter in enumerate(function.parameters or []):
            words = set(getattr(parameter, "qualifiers", None) or [])
            declared = parameter_type(parameter)
            if words & {"out", "inout"} or isinstance(
                declared, (A.PointerType, A.ReferenceType)
            ):
                places.add(index)
    places = []
    for function in iter_functions(program):
        for node in iter_subtree_nodes(function.body):
            if isinstance(node, A.AssignmentNode):
                places.append(node.target)
            elif isinstance(node, A.UnaryOpNode) and node.op in {"++", "--", "&"}:
                places.append(node.operand)
            elif isinstance(node, A.FunctionCallNode):
                arguments = node.arguments or []
                places += [
                    arguments[index]
                    for index in writers.get(call_name(node), ())
                    if index < len(arguments)
                ]
    return {root_name(place) for place in places}


def _initial_value(node):
    return node.value if isinstance(node, A.ConstantNode) else node.initial_value


def _is_constant(node):
    words = {str(word).lower() for word in getattr(node, "qualifiers", None) or []}
    return isinstance(node, A.ConstantNode) or bool(words & {"const", "constant"})


def _read_names(nodes, constants):
    """The names of ``constants`` that ``nodes`` read, directly or through another one's value."""
    found, pending = set(), list(nodes)
    while pending:
        for node in pending.pop().walk():
            name = getattr(node, "name", None)
            if isinstance(node, A.IdentifierNode) and name in constants:
                if name not in found:
                    found.add(name)
                    pending.append(_initial_value(constants[name]))
    return found


def _name(node):
    if isinstance(node, A.FunctionCallNode):
        return call_name(node)
    return getattr(node.constructor_type, "name", "a constructor")


def _words(wanted, value, known):
    """Two words of another 32-bit type, bit by bit."""
    if "f" not in (wanted.kind, known.kind):
        return call(_spelled(wanted), [value])
    name = {
        ("f", "u"): "uintBitsToFloat",
        ("f", "i"): "intBitsToFloat",
        ("u", "f"): "floatBitsToUint",
        ("i", "f"): "floatBitsToInt",
    }[wanted.kind, known.kind]
    return call(name, [value])


def _plain(node):
    """A type for a comparison of signatures: its value, or its text when it is no scalar and no vector."""
    value = type_from_node(node) if isinstance(node, A.TypeNode) else None
    return value if value is not None else repr(node)


def compute_doubles_in_integers(program, target, source=None) -> bool:
    """Write the doubles of ``program`` as their 64 bits for a target without them; return whether it had any."""
    from .builtin_definitions import SOFTWARE_DOUBLES, define_builtin_functions
    from .libm_binary64 import lower_binary64_math

    if target not in SOFTWARE_TARGETS or not isinstance(program, A.ShaderNode):
        return False
    if not mentions(program, _is_double):
        return False
    # The helpers call the built-in ``max`` and ``findMSB``, not a function of the program with such a name. A call
    # of a function ``f64`` is no conversion.
    hiding = {
        name
        for name in user_function_names(program)
        if name in BUILTIN_FUNCTION_NAMES
        or name.startswith(H.PREFIX)
        or type_from_name(name) is not None
    }
    rename_functions(program, hiding, by_arity=True)
    resolve_type_aliases(program, target, keep=False)
    lower_aggregate_equality(program, target, native=False)
    hold_double_matrices(program, target)
    type_double_literals(program)
    if target == "metal":
        write_small_float_conversions(program, target)
    if source is None:
        # GLSL ES defers this pass until after the shared OpenGL passes.
        source = (program.annotations.get("rule_carrying") or {}).get("source")
    define_builtin_functions(program, SOFTWARE_DOUBLES, source)
    lower_binary64_math(program, target, source)
    _SoftwareDoubles(program, target, source).run()
    return True
