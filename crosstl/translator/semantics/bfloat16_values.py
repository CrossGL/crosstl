"""bfloat16 values on targets without the type: 16-bit words that hold the value, computed on in binary32.

A bfloat16 is the upper half of a binary32 value: a sign, eight exponent and seven fraction bits. CUDA, HIP, OpenCL C,
Rust, Mojo and Slang have no such type that every compiler or device of theirs takes, so :func:`lower_bfloat16_values`
gives each bfloat16 variable, member, parameter and buffer element an unsigned 16-bit integer, which keeps the layout
of the program's memory, and writes each operation on the values it stands for:

- a read widens the word to the binary32 value, which is exact;
- ``+ - * /`` and the math functions compute in binary32 and round the result to the nearest bfloat16, ties to even.
  Binary32 has more than twice the fraction bits of bfloat16 and two more, so for ``+ - * /`` and ``sqrt`` the result
  is the one a single rounding gives. ``cuda_bf16.hpp`` and ``hip_bf16.h`` compute the same way;
- an operation of a bfloat16 and a ``float`` is a ``float`` operation, and an integer operand becomes a bfloat16, as
  in the other targets' output. A conversion from ``double`` or from an integer rounds once;
- a comparison compares the binary32 values, and a copy, a selection or a bit cast moves the word.

An operation whose rounding the pass does not know, such as a subgroup sum, raises
:class:`Bfloat16UnsupportedError`. Matrices are arrays of vectors by then (:mod:`.integer_matrices`).
"""

from __future__ import annotations

import copy
import functools
import math
import re
import struct

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..standard_constants import standard_math_constant
from .builtin_definitions import define_builtin_functions
from .half import _EXACT, _INTEGER_OPERAND, _ROUNDED, _SCALAR_RESULT, _number
from .half_helpers import HALF_HELPER_MARK
from .hub_types import (
    BOOL,
    FLOAT32,
    HubType,
    TypeScope,
    call_name,
    element_type_node,
    iter_functions,
    type_from_node,
)
from .rewrite import (
    call,
    child_slots,
    clone,
    field_slots,
    get_child,
    is_pure,
    set_child,
)
from .scoped_walk import parameter_type, program_stages
from .warp import SHUFFLES

__all__ = [
    "BFLOAT16_WORD_TARGETS",
    "Bfloat16UnsupportedError",
    "lower_bfloat16_values",
    "mentions_bfloat16",
]

BFLOAT16_WORD_TARGETS = frozenset({"cuda", "hip", "opencl", "rust", "mojo", "slang"})
_MARK = "cgl_bfloat16"
_NUMBER = "cgl_bfloat16_number"
_WORD = HubType("u", 16)
_SCALARS = frozenset({"bfloat16", "bfloat16_t", "bfloat"})
_VECTOR = re.compile(
    r"(?:bfloat16vec|bfloat16_t|bfloat16|bfloat)([234])|vec([234])<bfloat(?:16(?:_t)?)?>"
)
_TO_WORD = re.compile(
    r"(?:as_type|bitcast)<(?:ushort|uint16_t|uint16|u16)>|asuint16|float16BitsToUint16"
)
_TO_VALUE = re.compile(r"(?:as_type|bitcast)<bfloat(?:16(?:_t)?)?>")
_PREDICATES = frozenset(
    {
        "isnan",
        "isinf",
        "isfinite",
        "isnormal",
        "signbit",
        "isordered",
        "isunordered",
    }
)
_RELATIONS = {
    "lessThan",
    "lessThanEqual",
    "greaterThan",
    "greaterThanEqual",
    "equal",
    "notEqual",
}
_MATH = _EXACT - {"select"} | _ROUNDED | {"sqrt", "fma", "mad", "fmod"}
# The functions that no generator writes for bfloat16 operands: :mod:`.portable_math` needs a type it knows.
_PORTABLE = frozenset({"copysign", "fdim", "sinpi", "cospi", "tanpi"})
# The C library functions whose ``float`` form has a name of its own: ``erff``, ``lgammaf``.
_LIBRARY = _ROUNDED | {
    "erf",
    "erfc",
    "lgamma",
    "tgamma",
    "expm1",
    "log1p",
    "fabs",
    "normcdf",
    "normcdfinv",
    "erfinv",
    "erfcinv",
    "erfcx",
    "rcbrt",
}
_LIBRARY |= {
    "sqrt",
    "fmod",
    "fmax",
    "fmin",
    "fma",
    "floor",
    "ceil",
    "trunc",
    "round",
    "rint",
}
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})
_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})
_LANES = "xyzw"

_HELPERS = {
    "cgl_bfloat16_to_float": (
        "float",
        "uint16",
        "float cgl_bfloat16_to_float(uint16 x0) { return asfloat(uint(x0) << 16u); }",
        (),
    ),
    # Adding just under half of the kept part's unit, and one more when that part is odd, carries exactly when the
    # value rounds up. A carry out of the fraction raises the exponent, up to infinity.
    "cgl_float_to_bfloat16": (
        "uint16",
        "float",
        """uint16 cgl_float_to_bfloat16(float x0) {
    uint bits = asuint(x0);
    if ((bits & 0x7fffffffu) > 0x7f800000u) { return uint16(0x7fffu); }
    return uint16((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}""",
        (),
    ),
    # An inexact binary32 value takes the neighbour with an odd last bit, which no bfloat16 midpoint has.
    "cgl_double_to_bfloat16": (
        "uint16",
        "double",
        """uint16 cgl_double_to_bfloat16(double x0) {
    float nearest = float(x0);
    uint bits = asuint(nearest);
    if (double(nearest) != x0 && (bits & 1u) == 0u && (bits & 0x7fffffffu) <= 0x7f800000u) {
        bits = abs(double(nearest)) < abs(x0) ? bits + 1u : bits - 1u;
    }
    return cgl_float_to_bfloat16(asfloat(bits));
}""",
        ("cgl_float_to_bfloat16",),
    ),
    # The low bits of an integer that binary32 cannot hold only say on which side of a midpoint the value is.
    "cgl_uint_to_bfloat16": (
        "uint16",
        "uint",
        """uint16 cgl_uint_to_bfloat16(uint x0) {
    uint kept = x0;
    if (kept >= 0x1000000u) { kept = (kept & 0xfffffe00u) | ((kept & 0x1ffu) != 0u ? 0x100u : 0u); }
    return cgl_float_to_bfloat16(float(kept));
}""",
        ("cgl_float_to_bfloat16",),
    ),
    "cgl_int_to_bfloat16": (
        "uint16",
        "int",
        """uint16 cgl_int_to_bfloat16(int x0) {
    if (x0 < 0) { return uint16(uint(cgl_uint_to_bfloat16(0u - uint(x0))) | 0x8000u); }
    return cgl_uint_to_bfloat16(uint(x0));
}""",
        ("cgl_uint_to_bfloat16",),
    ),
    "cgl_uint64_to_bfloat16": (
        "uint16",
        "uint64",
        """uint16 cgl_uint64_to_bfloat16(uint64 x0) {
    uint high = uint(x0 >> 32u);
    uint low = uint(x0 & uint64(0xffffffffu));
    if (high == 0u) { return cgl_uint_to_bfloat16(low); }
    if (high < 0x10000u) {
        uint middle = (high << 16u) | (low >> 16u) | ((low & 0xffffu) != 0u ? 1u : 0u);
        return cgl_float_to_bfloat16(cgl_bfloat16_to_float(cgl_uint_to_bfloat16(middle)) * 65536.0);
    }
    uint top = high | (low != 0u ? 1u : 0u);
    return cgl_float_to_bfloat16(cgl_bfloat16_to_float(cgl_uint_to_bfloat16(top)) * 4294967296.0);
}""",
        ("cgl_float_to_bfloat16", "cgl_bfloat16_to_float", "cgl_uint_to_bfloat16"),
    ),
    "cgl_int64_to_bfloat16": (
        "uint16",
        "int64",
        """uint16 cgl_int64_to_bfloat16(int64 x0) {
    if (x0 < int64(0)) { return uint16(uint(cgl_uint64_to_bfloat16(uint64(0) - uint64(x0))) | 0x8000u); }
    return cgl_uint64_to_bfloat16(uint64(x0));
}""",
        ("cgl_uint64_to_bfloat16",),
    ),
}
_VECTOR_NAMES = {
    "float": "vec",
    "double": "dvec",
    "uint16": "u16vec",
    "uint": "uvec",
    "int": "ivec",
    "uint64": "u64vec",
    "int64": "i64vec",
}


class Bfloat16UnsupportedError(TranslationDiagnostic):
    """A bfloat16 operation that words and binary32 arithmetic do not give."""

    def __init__(self, target, what, node=None):
        self.source_location = getattr(node, "source_location", None)
        self.missing_capabilities = (f"{target}.bfloat16",)
        super().__init__(
            f"{what} on bfloat16 values, which {target} has no type for",
            target=target,
            code=f"{CODE_PREFIX}bfloat16-operation-unsupported",
        )


def lower_bfloat16_values(program, target) -> None:
    """Write the bfloat16 values of ``program`` as 16-bit words, in place, for a target without the type."""
    if target in BFLOAT16_WORD_TARGETS and mentions_bfloat16(program):
        _Lowering(program, target).run()
        # The built-ins of bfloat16 operands have binary32 ones only now.
        define_builtin_functions(program, target)


def mentions_bfloat16(program) -> bool:
    """Whether a declaration, a cast or a constructor of ``program`` names bfloat16 or a vector of it."""
    return any(
        _names_type(node) or any(_holds(node_type) for node_type in _types_of(node))
        for node in program.walk()
    )


# Types ----------------------------------------------------------------------------------------------------------
def _lanes_of_name(name):
    name = str(name or "").replace(" ", "")
    if name in _SCALARS:
        return 1
    match = _VECTOR.fullmatch(name)
    return int(match[1] or match[2]) if match else 0


# The operations with a node class of their own, and the fields that hold their operands.
_OPERATIONS = (A.WaveOpNode, A.AtomicOpNode, A.TextureOpNode, A.CooperativeMatrixOpNode)
_OPERAND_FIELDS = ("arguments", "target", "value", "compare_value", "coordinates")
# The ones that only move a value from one lane to another.
_MOVES = frozenset(
    {
        "WaveReadLaneFirst",
        "WaveReadLaneAt",
        "WaveShuffle",
        "QuadReadLaneAt",
        "QuadReadAcrossX",
        "QuadReadAcrossY",
        "QuadReadAcrossDiagonal",
    }
)


def _lanes_of(node) -> int:
    """The lanes of the bfloat16 value type ``node`` denotes; 0 for any other type."""
    if isinstance(node, str):
        return _lanes_of_name(node)
    if isinstance(node, A.PrimitiveType):
        return _lanes_of_name(node.name)
    if isinstance(node, A.NamedType) and not node.generic_args:
        return _lanes_of_name(node.name)
    if isinstance(node, A.VectorType) and _lanes_of(node.element_type) == 1:
        return int(node.size) if str(node.size).isdigit() else 0
    if isinstance(node, A.ReferenceType):
        return _lanes_of(node.referenced_type)
    return 0


def _types_of(node):
    """The type nodes ``node`` holds, except an expression's inferred type."""
    for value in vars(node).values():
        if isinstance(value, A.TypeNode):
            yield value


def _names_type(node):
    if not isinstance(node, A.FunctionCallNode):
        return False
    name = call_name(node)
    return bool(_lanes_of_name(name) or _TO_VALUE.fullmatch(name))


def _parts(node):
    for field in ("element_type", "pointee_type", "referenced_type"):
        inner = getattr(node, field, None)
        if inner is not None:
            yield field, inner


def _holds(node) -> bool:
    """Whether a type is, or contains, a bfloat16 type."""
    if _lanes_of(node):
        return True
    return any(_holds(inner) for _field, inner in _parts(node)) or any(
        _holds(item) for item in getattr(node, "generic_args", None) or []
    )


def _word_type(lanes):
    word = A.PrimitiveType("u16")
    return word if lanes == 1 else A.VectorType(word, lanes)


def _retyped(node):
    """``node`` with each bfloat16 type in it replaced by the type of its words."""
    lanes = _lanes_of(node)
    if lanes and not isinstance(node, A.ReferenceType):
        return _word_type(lanes)
    if isinstance(node, A.MatrixType):
        return node
    for field, inner in _parts(node):
        setattr(node, field, _retyped(inner))
    arguments = getattr(node, "generic_args", None)
    if arguments:
        node.generic_args = [
            _retyped(item) if isinstance(item, (A.TypeNode, str)) else item
            for item in arguments
        ]
    return node


# Helpers --------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _parsed(base, lanes):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    result, operand, text, _uses = _HELPERS[base]
    if lanes > 1:
        result, operand = (
            f"{_VECTOR_NAMES[item]}{lanes}" for item in (result, operand)
        )
        parts = ", ".join(f"{base}(x0.{lane})" for lane in _LANES[:lanes])
        text = f"{result} {base}_{lanes}({operand} x0) {{ return {result}({parts}); }}"
    program = SOURCE_REGISTRY.get("cgl").parse(
        f"shader __cgl_bfloat16_helpers {{\n{text}\n}}\n"
    )
    return program.functions[0]


def _helper_functions(required):
    needed, pending = set(required), [base for base, _lanes in required]
    while pending:
        base = pending.pop()
        for name in (base, *_HELPERS[base][3]):
            if (name, 1) not in needed:
                needed.add((name, 1))
                pending.append(name)
    order = list(_HELPERS)
    for base, lanes in sorted(
        needed, key=lambda item: (item[1] > 1, order.index(item[0]), item[1])
    ):
        function = clone(_parsed(base, lanes))
        # Rule carrying leaves the bodies of marked helpers alone.
        function.annotations[HALF_HELPER_MARK] = "half"
        yield function


def _pointer(node):
    """``ptr<T>`` as the pointer type it is."""
    if getattr(node, "name", None) == "ptr" and getattr(node, "generic_args", None):
        return A.PointerType(node.generic_args[0])
    return node


class _Scope(TypeScope):
    """A scope whose bfloat16 values have no type, so that no caller takes their words for integers."""

    def __init__(self, program):
        super().__init__(program)
        for members in self.structs.values():
            for name, declared in members.items():
                members[name] = _pointer(declared)

    def declare(self, name, type_node):
        super().declare(name, _pointer(type_node))

    def infer(self, expr):
        if isinstance(expr, A.ASTNode) and expr.annotations.get(_MARK):
            return None
        if isinstance(expr, A.IdentifierNode) and not self.is_declared(expr.name):
            constant = standard_math_constant(expr.name)
            if constant is not None:
                return HubType("f", 64) if constant.scalar_type == "double" else FLOAT32
        return super().infer(expr)


# The pass -------------------------------------------------------------------------------------------------------
class _Lowering:
    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.scope = _Scope(program)
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.required = set()
        self.returned = None

    def refuse(self, what, node=None):
        raise Bfloat16UnsupportedError(self.target, what, node)

    def run(self):
        self.check_overloads()
        program, scope = self.program, self.scope
        for constant in getattr(program, "constants", None) or []:
            scope.declare(constant.name, constant.const_type)
            self.declaration(constant, constant.const_type, "value")
        self.declare_variables(getattr(program, "global_variables", None) or [])
        for cbuffer in getattr(program, "cbuffers", None) or []:
            scope.declare_cbuffer(cbuffer)
        for struct in [n for n in program.walk() if isinstance(n, A.StructNode)]:
            for member in struct.members or []:
                if isinstance(member, A.StructMemberNode):
                    self.declaration(member, member.member_type, "default_value")
        for function in getattr(program, "functions", None) or []:
            self.function(function)
        for stage in program_stages(program):
            scope.push()
            self.declare_variables(getattr(stage, "local_variables", None) or [])
            for cbuffer in getattr(stage, "local_cbuffers", None) or []:
                scope.declare_cbuffer(cbuffer)
            for function in getattr(stage, "local_functions", None) or []:
                self.function(function)
            self.function(getattr(stage, "entry_point", None))
            scope.pop()
        self.retype()
        program.functions[0:0] = _helper_functions(self.required)

    def check_overloads(self):
        """Two functions that differ in a bfloat16 and a 16-bit integer parameter alone would become one."""
        for name, functions in self.functions.items():
            kept = set()
            for function in functions:
                types = tuple(
                    (
                        str(_retyped(copy.deepcopy(parameter_type(item))))
                        if parameter_type(item) is not None
                        else None
                    )
                    for item in function.parameters or []
                )
                if types in kept and any(
                    _holds(parameter_type(item))
                    for other in functions
                    for item in other.parameters or []
                    if parameter_type(item) is not None
                ):
                    self.refuse(
                        f"overloads of '{name}' for 16-bit integers and", function
                    )
                kept.add(types)

    def declare_variables(self, variables):
        for variable in variables:
            if getattr(variable, "name", None) is None:
                continue
            self.scope.declare(variable.name, parameter_type(variable))
            self.scope.declare_block_members(variable)
            self.declaration(variable, parameter_type(variable), "initial_value")

    def declaration(self, node, declared, field):
        value = getattr(node, field, None)
        if isinstance(value, A.ASTNode):
            set_child(node, field, None, self.fit(self.visit(value), declared))

    def retype(self):
        for node in self.program.walk():
            for field, value in list(vars(node).items()):
                if isinstance(value, A.TypeNode):
                    setattr(node, field, _retyped(value))
                elif isinstance(value, str) and field in ("target_type", "return_type"):
                    if _lanes_of(value):
                        setattr(node, field, _word_type(_lanes_of(value)))

    # Traversal --------------------------------------------------------------------------------------------------
    def function(self, function):
        if not isinstance(function, A.FunctionNode) or function.body is None:
            return
        self.scope.push()
        for parameter in function.parameters or []:
            self.scope.declare(parameter.name, parameter_type(parameter))
        previous, self.returned = self.returned, function.return_type
        if isinstance(function.body, list):
            function.body[:] = [self.visit(item) for item in function.body]
        else:
            self.visit(function.body)
        self.returned = previous
        self.scope.pop()

    def visit(self, node):
        """Rewrite ``node`` and what it holds; returns what takes its place."""
        if isinstance(node, (A.FunctionNode, A.StructNode, A.LambdaNode)):
            return node
        if isinstance(node, A.ExpressionStatementNode):
            step = self.step(node.expression)
            if step is not None:
                node.expression = step
                return node
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        slots = list(child_slots(node))
        if isinstance(node, A.ForNode):
            slots = [
                slot
                for field in ("init", "condition", "update", "body")
                for slot in field_slots(node, field)
            ]
        for field, key in slots:
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            replaced = self.step(child) if field == "update" else None
            replaced = self.visit(child) if replaced is None else replaced
            if replaced is not child:
                set_child(node, field, key, replaced)
        if scoped:
            self.scope.pop()
        if isinstance(node, A.VariableNode):
            declared = parameter_type(node)
            if declared is None or getattr(declared, "name", None) == "auto":
                lanes = self.lanes(node.initial_value)
                if lanes:
                    declared = _named_type(lanes)
                    node.var_type = declared
                    if hasattr(node, "vtype"):
                        node.vtype = declared
            self.scope.declare(node.name, declared)
            if node.initial_value is not None:
                fitted = self.fit(node.initial_value, declared)
                if fitted is not node.initial_value:
                    set_child(node, "initial_value", None, fitted)
            return node
        replaced = self.rewrite(node)
        if replaced is not node and getattr(replaced, "source_location", 1) is None:
            replaced.source_location = node.source_location
        return replaced

    def step(self, node):
        """``++x`` as a statement, written as an assignment when ``x`` is a bfloat16."""
        if isinstance(node, A.ExpressionStatementNode):
            step = self.step(node.expression)
            if step is None:
                return None
            node.expression = step
            return node
        if not isinstance(node, A.UnaryOpNode) or node.op not in ("++", "--"):
            return None
        if not self.lanes(node.operand):
            return None
        one = A.LiteralNode(1, A.PrimitiveType("int"))
        return self.visit(A.AssignmentNode(node.operand, one, f"{node.op[0]}="))

    # Values -----------------------------------------------------------------------------------------------------
    def lanes(self, expr) -> int:
        """The lanes of a bfloat16 value; 0 for a value of any other type."""
        if not isinstance(expr, A.ASTNode):
            return 0
        marked = expr.annotations.get(_MARK)
        if marked:
            return marked
        if isinstance(expr, A.TernaryOpNode):
            arms = self.lanes(expr.true_expr), self.lanes(expr.false_expr)
            return max(arms) if all(arms) else 0
        if isinstance(expr, A.AssignmentNode):
            return self.lanes(expr.target)
        if isinstance(expr, A.FunctionCallNode):
            name, arguments = call_name(expr), expr.arguments or []
            if name in self.functions:
                results = {_lanes_of(item.return_type) for item in self.called(expr)}
                return results.pop() if len(results) == 1 else 0
            if name == "buffer_load" and arguments:
                return _lanes_of(element_type_node(self.scope.node_type(arguments[0])))
            return 0
        declared = self.scope.node_type(expr)
        if declared is not None and _lanes_of(declared):
            return _lanes_of(declared)
        if isinstance(expr, A.ArrayAccessNode):
            return int(self.lanes(expr.array_expr) > 1)
        vector, members = None, ""
        if isinstance(expr, A.MemberAccessNode):
            vector, members = expr.object_expr, str(expr.member)
        elif isinstance(expr, A.SwizzleNode):
            vector, members = expr.vector_expr, str(expr.components)
        if vector is not None and self.lanes(vector) > 1 and len(members) <= 4:
            return len(members)
        return 0

    def callees(self, node):
        count = len(node.arguments or [])
        return [
            item
            for item in self.functions.get(call_name(node), ())
            if len(item.parameters or []) == count
        ]

    def called(self, node):
        """The functions ``node`` may call: of several overloads, those whose parameters have the arguments' types."""
        callees = self.callees(node)
        if len(callees) < 2:
            return callees

        def takes(function, converting):
            for parameter, argument in zip(function.parameters or [], node.arguments):
                declared = parameter_type(parameter)
                if self.lanes(argument) != _lanes_of(declared):
                    return False
                given, wanted = self.scope.infer(argument), type_from_node(declared)
                if given is None or wanted is None or given == wanted:
                    continue
                if not converting or given.lanes != wanted.lanes:
                    return False
            return True

        # A literal ``2`` for a ``ushort`` converts, which is worse than an overload that takes an ``int``.
        return [item for item in callees if takes(item, False)] or [
            item for item in callees if takes(item, True)
        ]

    def infer(self, expr):
        """The type of a value that is not a bfloat16, also of a call of an overload or a C library function."""
        hub = self.scope.infer(expr)
        if hub is None and isinstance(expr, A.FunctionCallNode):
            name = call_name(expr)
            results = [type_from_node(item.return_type) for item in self.called(expr)]
            if results and results.count(results[0]) == len(results):
                return results[0]
            if name not in self.functions and name[:-1] in _LIBRARY and name[-1] == "f":
                return FLOAT32
        return hub

    def helper(self, base, lanes, value):
        self.required.add((base, lanes))
        node = call(base if lanes == 1 else f"{base}_{lanes}", [value])
        result = FLOAT32 if _HELPERS[base][0] == "float" else _WORD
        node.annotations["cgl_rule_type"] = result.with_lanes(lanes)
        return node

    def number(self, expr):
        """``expr`` as a binary32 value when it is a bfloat16; any other expression unchanged."""
        lanes = self.lanes(expr)
        if not lanes:
            return expr
        number = expr.annotations.get(_NUMBER)
        if number is not None and math.copysign(1.0, number) > 0:
            return A.LiteralNode(number, A.PrimitiveType("float"))
        return self.helper("cgl_bfloat16_to_float", lanes, expr)

    def word(self, value, lanes):
        """The word of ``value`` rounded to ``lanes`` bfloat16 lanes, a single value repeated."""
        given = self.lanes(value)
        if not given:
            hub = self.infer(value)
            if hub is None:
                self.refuse("a conversion of a value of unknown type", value)
            given = hub.lanes
            if hub.kind == "f":
                source = "double" if hub.bits == 64 else "float"
                if hub.bits == 16:
                    value = _converted("float", given, value)
            elif hub.kind == "b" or hub.bits < 32:
                source, value = "float", _converted("float", given, value)
            else:
                source = ("int" if hub.kind == "i" else "uint") + (
                    "64" if hub.bits == 64 else ""
                )
            literal = _constant(_number(value)[0]) if _number(value) else None
            value = literal or self.helper(f"cgl_{source}_to_bfloat16", given, value)
        if given == 1 and lanes > 1:
            value = call(f"u16vec{lanes}", [value])
        elif given != lanes:
            self.refuse(f"a conversion of {given} lanes to {lanes}", value)
        return _marked(value, lanes)

    def fit(self, value, declared):
        """``value`` as a value of the type ``declared``."""
        if declared is None or not isinstance(value, A.ASTNode):
            return value
        lanes = _lanes_of(declared)
        if isinstance(value, A.ArrayLiteralNode):
            element = element_type_node(declared)
            members = None if element is not None else self.members(declared)
            for index, item in enumerate(value.elements or []):
                kind = element
                if lanes:
                    kind = _named_type(1)
                elif members is not None:
                    kind = members[index] if index < len(members) else None
                value.elements[index] = self.fit(item, kind)
            return value
        given = self.lanes(value)
        if lanes:
            return value if given == lanes else self.word(value, lanes)
        if not given:
            return value
        return self.as_number(value, type_from_node(declared))

    def as_number(self, value, hub):
        value = self.number(value)
        if hub is None or hub.kind == "f" and hub.bits >= 32:
            return value
        name = {"i": "int", "u": "uint", "b": "bool", "f": "half"}[hub.kind]
        return _converted(name, hub.lanes, value)

    def members(self, declared):
        members = self.scope.structs.get(str(getattr(declared, "name", "") or ""))
        return None if members is None else list(members.values())

    # Expressions ------------------------------------------------------------------------------------------------
    def rewrite(self, node):
        if isinstance(node, A.BinaryOpNode):
            return self.binary(node)
        if isinstance(node, A.AssignmentNode):
            return self.assignment(node)
        if isinstance(node, A.FunctionCallNode):
            return self.call(node)
        if isinstance(node, A.ReturnNode):
            if node.value is not None:
                set_child(node, "value", None, self.fit(node.value, self.returned))
            return node
        if isinstance(node, A.CastNode):
            lanes = _lanes_of(node.target_type)
            if lanes:
                return self.word(node.expression, lanes)
            set_child(node, "expression", None, self.number(node.expression))
            return node
        if isinstance(node, _OPERATIONS):
            return self.operation(node)
        if isinstance(node, A.UnaryOpNode) and self.lanes(node.operand):
            lanes = self.lanes(node.operand)
            if node.op == "+":
                return node.operand
            if node.op == "-":
                node.operand = self.number(node.operand)
                return _marked(self.helper("cgl_float_to_bfloat16", lanes, node), lanes)
            if node.op == "!":
                node.operand = self.number(node.operand)
            elif node.op in ("++", "--"):
                self.refuse(f"'{node.op}' used as a value", node)
            return node
        if isinstance(node, A.TernaryOpNode):
            arms = [self.lanes(node.true_expr), self.lanes(node.false_expr)]
            if any(arms) and not all(arms):
                if self.selects_literal(node, arms):
                    return node
                for field, given in zip(("true_expr", "false_expr"), arms):
                    other = node.false_expr if field == "true_expr" else node.true_expr
                    if given and self.integral(other):
                        self.refuse("a selection of an integer or a bfloat16", node)
                    if given:
                        set_child(node, field, None, self.number(getattr(node, field)))
        return node

    def operation(self, node):
        """An operation of its own node class: only one that moves values between lanes takes the words."""
        operands = [getattr(node, field, None) for field in _OPERAND_FIELDS]
        operands = [
            item
            for operand in operands
            for item in (operand if isinstance(operand, list) else [operand])
            if isinstance(item, A.ExpressionNode)
        ]
        given = [self.lanes(item) for item in operands]
        if not any(given):
            return node
        name = str(node.operation)
        if name in _MOVES and given[0] and not any(given[1:]):
            return _marked(node, given[0])
        self.refuse(f"'{name}'", node)

    def selects_literal(self, node, arms):
        """Whether one arm of ``x < 0 ? 0 : x`` is an integer literal, which becomes a bfloat16 here as in Metal."""
        field = "false_expr" if arms[0] else "true_expr"
        other = getattr(node, field)
        value = other.operand if isinstance(other, A.UnaryOpNode) else other
        if not isinstance(value, A.LiteralNode) or type(value.value) is not int:
            return False
        lanes = arms[0] or arms[1]
        set_child(node, field, None, self.word(other, lanes))
        return True

    def integral(self, expr):
        hub = self.infer(expr)
        return hub is None or hub.kind != "f"

    def binary(self, node):
        given = [self.lanes(node.left), self.lanes(node.right)]
        if not any(given):
            return node
        lanes = max(given)
        if node.op in _COMPARISONS or node.op in ("&&", "||", "^^"):
            self.widen(node)
            return node
        if node.op not in _ARITHMETIC:
            # ``&`` and ``<<`` take no floating-point value; ``p + 1`` for a pointer is not a value.
            self.refuse(f"'{node.op}'", node)
        if not all(given):
            other = node.right if given[0] else node.left
            hub = self.infer(other)
            if hub is None:
                self.refuse(f"'{node.op}' with an operand of unknown type", node)
            lanes = max(lanes, hub.lanes)
            if hub.kind == "f":
                self.widen(node)
                return node
            field = "right" if given[0] else "left"
            set_child(node, field, None, self.word(other, hub.lanes))
        self.widen(node)
        if node.op == "%":
            node = call("fmod", [node.left, node.right])
        return _marked(self.helper("cgl_float_to_bfloat16", lanes, node), lanes)

    def widen(self, node):
        for field in ("left", "right"):
            value = getattr(node, field)
            widened = self.number(value)
            if widened is not value:
                set_child(node, field, None, widened)

    def assignment(self, node):
        lanes = self.lanes(node.target)
        if node.operator == "=":
            if lanes:
                fitted = self.fit(node.value, _named_type(lanes))
            else:
                fitted = self.fit(node.value, self.scope.node_type(node.target))
                if self.lanes(fitted):
                    fitted = self.as_number(fitted, self.infer(node.target))
            if fitted is not node.value:
                set_child(node, "value", None, fitted)
            return node
        if not lanes:
            if self.lanes(node.value):
                set_child(node, "value", None, self.number(node.value))
            return node
        operation = node.operator[:-1]
        if operation not in _ARITHMETIC:
            self.refuse(f"'{node.operator}'", node)
        if not is_pure(node.target):
            self.refuse(f"'{node.operator}' of a place with side effects", node)
        value = self.binary(A.BinaryOpNode(clone(node.target), operation, node.value))
        result = A.AssignmentNode(node.target, self.fit(value, _named_type(lanes)))
        result.source_location = node.source_location
        return result

    def call(self, node):
        name = call_name(node)
        arguments = list(node.arguments or [])
        given = [self.lanes(argument) for argument in arguments]
        lanes = _lanes_of_name(name)
        if lanes:
            return self.construct(node, lanes, arguments)
        if _TO_VALUE.fullmatch(name) and len(arguments) == 1:
            return _marked(call("uint16", arguments), 1)
        if name in self.functions:
            return self.fit_arguments(node, arguments)
        members = self.scope.structs.get(name)
        if members is not None:
            for index, declared in enumerate(list(members.values())[: len(arguments)]):
                set_child(
                    node, "arguments", index, self.fit(arguments[index], declared)
                )
            return node
        if name == "buffer_store" and len(arguments) == 3:
            element = element_type_node(self.scope.node_type(arguments[0]))
            set_child(node, "arguments", 2, self.fit(arguments[2], element))
            return node
        if not any(given) or name == "buffer_load":
            return node
        if _TO_WORD.fullmatch(name) and len(arguments) == 1:
            return call("uint16", arguments)
        if name in SHUFFLES and given[1:2] == [1] and not any(given[2:]):
            # A warp shuffle moves the bits from one lane to another.
            set_child(node, "arguments", 1, call("uint", [arguments[1]]))
            return _marked(call("uint16", [node]), 1)
        if name == "select" and len(arguments) == 3 and given[0] and given[1]:
            return _marked(node, max(given))
        if (
            name in _PREDICATES
            or name in _RELATIONS
            or type_from_node(name) is not None
        ):
            for index in range(len(arguments)):
                set_child(node, "arguments", index, self.number(arguments[index]))
            return node
        if name not in _MATH and name not in _PORTABLE:
            self.refuse(f"'{name}'", node)
        return self.math(node, name, arguments, given)

    def math(self, node, name, arguments, given):
        """A built-in of bfloat16 operands: computed in binary32, and rounded unless an operand is a ``float``."""
        lanes, single = max(given), True
        kept = _INTEGER_OPERAND.get(name)
        for index, argument in enumerate(arguments):
            if index == kept:
                continue
            if not given[index]:
                hub = self.infer(argument)
                if hub is None or hub == BOOL:
                    self.refuse(f"'{name}' with an operand of unknown type", node)
                lanes = max(lanes, hub.lanes)
                if hub.kind == "f":
                    single = False
                    continue
                argument = self.word(argument, hub.lanes)
            set_child(node, "arguments", index, self.number(argument))
        if not single:
            return node
        lanes = 1 if name in _SCALAR_RESULT else lanes
        node.annotations["cgl_rule_type"] = FLOAT32.with_lanes(lanes)
        return _marked(self.helper("cgl_float_to_bfloat16", lanes, node), lanes)

    def fit_arguments(self, node, arguments):
        callees = self.callees(node)
        for index, argument in enumerate(arguments):
            declared = [parameter_type(item.parameters[index]) for item in callees]
            if any(getattr(item, "generic_params", None) for item in callees):
                if self.lanes(argument):
                    self.refuse(f"the generic function '{call_name(node)}'", node)
                continue
            wanted = {_lanes_of(item) for item in declared}
            if not self.lanes(argument) and len(callees) != 1:
                continue
            if self.lanes(argument) in wanted:
                continue
            if len(callees) != 1:
                self.refuse(f"the overloads of '{call_name(node)}'", node)
            fitted = self.fit(argument, declared[0])
            if fitted is not argument:
                set_child(node, "arguments", index, fitted)
        return node

    def construct(self, node, lanes, arguments):
        if len(arguments) == 1:
            return self.word(arguments[0], lanes)
        parts = []
        for argument in arguments:
            count = self.lanes(argument)
            if not count:
                hub = self.infer(argument)
                if hub is None:
                    self.refuse("a constructor with an operand of unknown type", node)
                count = hub.lanes
            parts.append(self.word(argument, count))
        return _marked(call(f"u16vec{lanes}", parts), lanes)


def _named_type(lanes):
    scalar = A.PrimitiveType("bfloat16")
    return scalar if lanes == 1 else A.VectorType(scalar, lanes)


def _constant(value, lanes=1):
    """The word of the number ``value``, which the source writes as a literal, or ``None`` when it is too large."""
    try:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        return None
    exact = struct.unpack("<f", struct.pack("<f", value))[0] == value
    if not exact and bits & 0xFFFF in (0x7FFF, 0x8000, 0x8001):
        return None
    word = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16
    number = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    if not math.isfinite(number):
        return None
    node = call("uint16", [A.LiteralNode(word, A.PrimitiveType("uint"))])
    node.annotations[_NUMBER] = number
    return _marked(node, 1)


def _marked(node, lanes):
    node.annotations[_MARK] = lanes
    node.annotations.pop("cgl_rule_type", None)
    return node


def _converted(name, lanes, value):
    if lanes > 1:
        prefix = {"int": "ivec", "uint": "uvec", "bool": "bvec", "half": "f16vec"}
        name = f"{prefix.get(name, 'vec')}{lanes}"
    return call(name, [value])
