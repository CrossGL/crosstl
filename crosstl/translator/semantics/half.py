"""Binary16 legalization: ``half`` values on targets whose emitters compute in binary32 (defect S7).

The SPIR-V emitter has no 16-bit floating-point type, and WGSL's ``f16`` needs the optional ``shader-f16`` feature
(WGSL section 4.1.1, ``enable f16``), so both emitters compute ``half`` in binary32 and never round to binary16
(``half h = 0.1h; h = h * 3.0h`` keeps binary32 precision). This pass, run before rule carrying for those targets,
gives every ``half`` register a ``float`` and keeps the invariant that it holds a binary16 value:

- a value written to a half register (initializer, assignment, compound assignment, increment, argument of a half
  parameter, return from a half function, store to a half buffer) and every conversion to ``half`` is rounded with
  ``cgl_half_round`` (ties to even), unless it is a binary16 value already. A ``double`` would be rounded twice and is
  refused;
- reads need nothing: binary32 represents every binary16 value;
- arithmetic whose result is ``half`` is rounded once per operation, as MSL section 2.1, HLSL with 16-bit types and
  ``GL_EXT_shader_explicit_arithmetic_types_float16`` compute it: ``+``, ``-`` and ``*`` round the binary32 result,
  ``/``, ``%``, ``fmod``, ``sqrt`` and ``fma`` call the exact helpers of :mod:`.half_helpers`, exact built-ins
  (``min``, ``abs``, ``floor`` and the like) need nothing, and the other math built-ins round their binary32 result;
- an operation of a ``half`` and a ``float`` is a ``float`` operation in CrossGL; importers spell a source rule that
  converts the ``float`` operand instead (MSL converts a scalar to a vector's element type) as a conversion. An
  integer operand converts to ``half``. A floating-point literal adopts ``half`` in HLSL and Slang (literal float)
  and is a ``float`` elsewhere; importers spell half literals (``1.5h``, ``1.5hf``) as conversions.

Registers, private and workgroup arrays and struct members become ``float``; half matrices follow the same rules
(:mod:`.half_matrices`). Half pointees in device, constant or unqualified memory, and buffer element types, are left to
the emitters, which lay that storage out one 32-bit word per element (a layout change for the host that the reflection
metadata does not report yet). Constructs the pass cannot keep exact are refused with
:class:`HalfFloatUnsupportedError`: the floored ``mod`` and ``modf``, ``frexp`` and ``remainder`` on half,
a half operation with an operand of unknown type, a half increment used as a value and a compound assignment to an
lvalue with side effects. ``min16float`` is a minimum-precision type that may compute in 32 bits and is not
legalized here.
"""

from __future__ import annotations

import copy
import math
import re
import struct
from dataclasses import dataclass

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from . import half_helpers as H
from .array_constructors import array_constructor
from .constant_calls import program_evaluators
from .half_matrices import (
    MatrixRules,
    column_of,
    mark_matrix,
    matrix_shape,
    widened_matrix,
    widened_storage,
)
from .hub_types import HubType, TypeScope, call_name, element_type_node, type_from_node
from .rewrite import (
    call,
    child_slot_list,
    clone,
    field_slots,
    get_child,
    is_pure,
    set_child,
)

__all__ = [
    "HALF_TARGETS",
    "HalfFloatUnsupportedError",
    "half_from_name",
    "legalize_half_floats",
    "round_to_half",
]

HALF_TARGETS = {
    "vulkan": "the SPIR-V emitter has no 16-bit floating-point type",
    "wgsl": "WGSL f16 needs the optional shader-f16 feature (WGSL section 4.1.1)",
}
# Sources whose floating-point literals adopt the type of a half operand (HLSL literal float). A Slang float literal
# is a ``float``: slangc writes ``half a; a * 2.0`` as ``OpFMul %float`` (an int literal converts to half there).
FLOAT_LITERAL_ADOPTING = frozenset({"directx"})
HALF = HubType("f", 16)

_SCALARS = frozenset({"half", "float16", "float16_t", "f16"})
_VECTOR = re.compile(r"(?:f16vec|half|float16_t|float16)([234])")
_GENERIC_VECTOR = re.compile(r"vec([234])<(?:f16|half|float16_t|float16)>")
_MATRIX = re.compile(
    r"(?:f16mat[234](?:x[234])?|(?:half|float16_t|float16)[234]x[234]|mat[234]x[234]<(?:f16|half)>)"
)
_REGISTER_SPACES = frozenset(
    {"thread", "threadgroup", "workgroup", "private", "function", "shared"}
)
_STAGE_FIELDS = ("var_type", "param_type", "return_type", "member_type", "const_type")
_STEPS = {"++": "+", "--": "-"}
_COMPOUND = {"+=": "+", "-=": "-", "*=": "*", "/=": "/", "%=": "%"}
_STATEMENT_FIELDS = frozenset(
    {
        "statements",
        "body",
        "then_branch",
        "else_branch",
        "if_body",
        "else_body",
        "else_if_bodies",
    }
)
# Built-ins whose result on binary16 operands is a binary16 value: no rounding.
_EXACT = frozenset(
    {
        "abs",
        "fabs",
        "min",
        "max",
        "fmin",
        "fmax",
        "clamp",
        "saturate",
        "floor",
        "ceil",
        "trunc",
        "round",
        "rint",
        "roundEven",
        "sign",
        "select",
        "step",
        "copysign",
    }
)
# Built-ins computed in binary32 and rounded once; their accuracy bound is that of the binary32 function.
_ROUNDED = frozenset(
    {
        "exp",
        "exp2",
        "exp10",
        "log",
        "log2",
        "log10",
        "pow",
        "powr",
        "pown",
        "rootn",
        "ldexp",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "sinpi",
        "cospi",
        "tanpi",
        "rsqrt",
        "inversesqrt",
        "inverseSqrt",
        "rcp",
        "fract",
        "mix",
        "lerp",
        "smoothstep",
        "dot",
        "length",
        "distance",
        "normalize",
        "cross",
        "reflect",
        "refract",
        "faceforward",
        "cbrt",
        "hypot",
        "degrees",
        "radians",
    }
)
_SCALAR_RESULT = frozenset({"dot", "length", "distance"})
_INTEGER_OPERAND = {"ldexp": 1, "pown": 1, "rootn": 1}
_EXACT_HELPERS = {
    "sqrt": "cgl_half_sqrt",
    "fma": "cgl_half_fma",
    "mad": "cgl_half_fma",
    "fmod": "cgl_half_fmod",
}
# GLSL ``mod`` floors the quotient, and its result is not always a binary16 value.
_REFUSED_CALLS = frozenset({"mod", "modf", "frexp", "remainder"})
_TO_BITS = re.compile(
    r"as_type<(?:ushort|short|uint16_t|int16_t|uint16|int16)>|asuint16|asint16"
    r"|float16BitsToUint16|float16BitsToInt16"
)
_FROM_BITS = re.compile(
    r"as_type<(?:half|float16|float16_t)>|asfloat16|uint16BitsToFloat16|int16BitsToFloat16"
)
# Other bit casts: of a half value (to a wider integer or a vector) and to half vectors.
_BIT_CAST = re.compile(
    r"as_type<.*>|bitcast<.*>|asuint|asint|asfloat|floatBitsToUint|floatBitsToInt"
    r"|float16BitsToUint16|float16BitsToInt16|asuint16|asint16"
)
_HALF_BIT_CAST = re.compile(
    r"(?:as_type|bitcast)<(?:(?:half|float16_t|float16|f16vec)[234]|vec[234]<(?:f16|half)>)>"
)


class HalfFloatUnsupportedError(TranslationDiagnostic):
    """A binary16 construct the target cannot compute exactly in binary32."""

    def __init__(self, target, what, *, reason_code, source_location=None):
        self.reason_code = reason_code
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.half-float-{reason_code}",)
        super().__init__(
            f"{what}: {HALF_TARGETS[target]}",
            target=target,
            code=f"{CODE_PREFIX}{target}-half-float-unsupported",
        )


# Types ----------------------------------------------------------------------------------------------------------
def _stage_types(node):
    """Declaration fields that actually hold a type, including those added by earlier passes."""
    for field in _STAGE_FIELDS:
        value = getattr(node, field, None)
        if value is not None:
            yield field, value


def half_from_name(name) -> HubType | None:
    name = str(name or "").replace(" ", "")
    if name in _SCALARS:
        return HALF
    for pattern in (_VECTOR, _GENERIC_VECTOR):
        match = pattern.fullmatch(name)
        if match:
            return HALF.with_lanes(int(match.group(1)))
    return None


def half_of(node) -> HubType | None:
    """The half value type a type node denotes (through references), or ``None``."""
    if isinstance(node, str):
        return half_from_name(node)
    if isinstance(node, A.PrimitiveType):
        return half_from_name(node.name)
    if isinstance(node, A.NamedType) and not node.generic_args:
        return half_from_name(node.name)
    if isinstance(node, A.VectorType):
        element = half_of(node.element_type)
        if element is not None and str(node.size).isdigit():
            return element.with_lanes(int(node.size))
        return None
    if isinstance(node, A.ReferenceType):
        return half_of(node.referenced_type)
    return None


def _is_half_matrix(node, *, unshaped=False) -> bool:
    """Whether ``node`` is or contains a half matrix type (only one without a readable shape when ``unshaped``)."""
    if isinstance(node, str):
        name = node.replace(" ", "")
        return bool(_MATRIX.fullmatch(name)) and not (
            unshaped and matrix_shape(name) is not None
        )
    if isinstance(node, A.MatrixType):
        return half_of(node.element_type) is not None and not (
            unshaped and matrix_shape(node) is not None
        )
    if isinstance(node, A.NamedType) and node.generic_args:
        return any(
            _is_half_matrix(argument, unshaped=unshaped)
            for argument in node.generic_args
        )
    if isinstance(node, (A.PrimitiveType, A.NamedType)):
        return _is_half_matrix(str(node.name), unshaped=unshaped)
    for field in ("element_type", "pointee_type", "referenced_type"):
        inner = getattr(node, field, None)
        if inner is not None:
            return _is_half_matrix(inner, unshaped=unshaped)
    return False


def _float_type(lanes):
    scalar = A.PrimitiveType("float")
    return scalar if lanes == 1 else A.VectorType(scalar, lanes)


def _into_registers(node) -> bool:
    space = str(getattr(node, "address_space", None) or "").lower()
    return space in _REGISTER_SPACES or (
        isinstance(node, A.ReferenceType) and not space
    )


def widened(node, type_of=half_of, widened_matrix=widened_matrix):
    """``node`` with its half scalar, vector or element type replaced by ``float``; ``None`` if nothing is half.

    Arrays and pointers or references into register space are widened through; device, constant and unqualified
    pointees and buffer element types keep their half element, which the emitters lay out as 32-bit words.
    ``type_of`` and ``widened_matrix`` read the types of the format.
    """
    if isinstance(node, str):
        half = type_of(node)
        return _float_type(half.lanes) if half is not None else widened_matrix(node)
    field = {
        A.ArrayType: "element_type",
        A.PointerType: "pointee_type",
        A.ReferenceType: "referenced_type",
    }.get(type(node))
    if field is not None:
        if field != "element_type" and not _into_registers(node):
            return None
        inner = widened(getattr(node, field), type_of, widened_matrix)
        if inner is None:
            return None
        duplicate = copy.copy(node)
        setattr(duplicate, field, inner)
        return duplicate
    if isinstance(node, (A.PrimitiveType, A.NamedType, A.VectorType)):
        half = type_of(node)
        return _float_type(half.lanes) if half is not None else widened_matrix(node)
    if isinstance(node, A.MatrixType):
        return widened_matrix(node)
    return None


# Values ---------------------------------------------------------------------------------------------------------
def round_to_half(value: float) -> float | None:
    """``value`` rounded to binary32 and then to binary16, ties to even; ``None`` when that overflows or is NaN."""
    try:
        single = struct.unpack("<f", struct.pack("<f", value))[0]
        rounded = struct.unpack("<e", struct.pack("<e", single))[0]
    except (OverflowError, struct.error):
        return None
    return rounded if math.isfinite(rounded) else None


def _half_quotient(a: float, b: float) -> float | None:
    """``a / b`` of binary16 values, rounded once (a binary64 quotient is precise enough); ``None`` as above."""
    try:
        rounded = struct.unpack("<e", struct.pack("<e", a / b))[0]
    except (OverflowError, ZeroDivisionError):
        return None
    return rounded if math.isfinite(rounded) else None


# The helpers with a value at translation time, for initializers outside functions.
_HELPER_VALUES = {"cgl_half_round": round_to_half, "cgl_half_div": _half_quotient}


def _number(expr):
    """The numeric value of a literal (or a negated literal) and whether it is floating-point; ``None`` otherwise."""
    negate = False
    if isinstance(expr, A.UnaryOpNode) and expr.op in ("-", "+"):
        negate = expr.op == "-"
        expr = expr.operand
    if not isinstance(expr, A.LiteralNode):
        return None
    value = expr.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    literal_type = str(getattr(expr.literal_type, "name", expr.literal_type) or "")
    is_float = isinstance(value, float) or literal_type in ("float", "double", "half")
    return (-value if negate else value), is_float


def _half_literal(value: float):
    literal = A.LiteralNode(abs(value), A.PrimitiveType("float"))
    result = literal if math.copysign(1.0, value) > 0 else A.UnaryOpNode("-", literal)
    result.annotations["cgl_half"] = HALF
    return result


def _mark(node, lanes):
    node.annotations["cgl_half"] = HALF.with_lanes(lanes)
    return node


@dataclass(frozen=True)
class Kind:
    """An operand's category: ``half``, ``float`` (binary32), ``double``, ``int``, ``bool``, ``literal`` (a
    floating-point literal) or ``int_literal``. A matrix has ``columns`` columns of ``lanes`` rows.
    """

    name: str
    lanes: int = 1
    columns: int = 0


# Annotation: the type of a helper's value that is no binary16 number.
_VALUE_TYPE = "cgl_half_value_type"


class _HalfScope(TypeScope):
    """A type scope that reads the binary16 type the pass carries on the expressions it has rewritten.

    The rewritten operations are calls of helpers the program does not declare yet, so an enclosing expression
    (``cgl_half_round(a + b) * f``, ``max(cgl_half_div(a, b), x)``) would otherwise have an unknown type.
    """

    def infer(self, expr) -> HubType | None:
        if isinstance(expr, A.ASTNode):
            carried = expr.annotations.get("cgl_half")
            if carried is None:
                carried = expr.annotations.get(_VALUE_TYPE)
            if carried is not None:
                return carried
        if isinstance(expr, A.ArrayAccessNode):
            column = column_of(expr.array_expr, self)
            if column is not None:
                return column
        return super().infer(expr)


# The pass -------------------------------------------------------------------------------------------------------
class HalfLegalizer(MatrixRules):
    """The pass for one 16-bit format. :mod:`.bfloat16` replaces the members below for its own."""

    type_of = staticmethod(half_of)
    type_from_name = staticmethod(half_from_name)
    round_value = staticmethod(round_to_half)
    matrix_shape = staticmethod(matrix_shape)
    column_of = staticmethod(column_of)
    is_matrix = staticmethod(_is_half_matrix)
    FROM_BITS, TO_BITS, TO_VECTOR_BITS = _FROM_BITS, _TO_BITS, _HALF_BIT_CAST
    # What an operand of each floating-point width other than the pass's own values is.
    FLOAT_KINDS = {16: "half", 32: "float", 64: "double"}

    @staticmethod
    def widen(node):
        """``node`` with its values, and the matrices it stores, as ``float`` ones; ``None`` if it has none."""
        return widened(node) or widened_storage(node)

    def __init__(self, program, source, target):
        self.program = program
        self.source = source
        self.target = target
        self.literals_adopt = source in FLOAT_LITERAL_ADOPTING
        self.scope = _HalfScope(program)
        self.functions = {}
        for function in _functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.return_type = None
        self.required = set()
        # The evaluator of the shader or stage scope whose declarations are legalized; None inside functions.
        self.evaluator = None

    def run(self):
        if not self._mentions_half():
            return
        self._refuse_matrices()
        reserved = _reserved_names()
        for function in _functions(self.program):
            if function.name in reserved and not H.is_half_helper(function):
                self.refuse(
                    f"the program defines {function.name}, a name reserved for a binary16 helper",
                    "reserved-name",
                    function,
                )
        program, scope = self.program, self.scope
        evaluators = [evaluator for _, evaluator in program_evaluators(program)]
        self.evaluator = evaluators[0]
        for constant in getattr(program, "constants", None) or []:
            scope.declare(constant.name, constant.const_type)
            self._initializer(constant, "const_type", "value")
            self._define(constant, constant.const_type, constant.value, evaluators)
        self._declare_variables(
            getattr(program, "global_variables", None) or [], evaluators
        )
        self.evaluator = None
        for cbuffer in getattr(program, "cbuffers", None) or []:
            scope.declare_cbuffer(cbuffer)
        self._member_initializers()
        for function in getattr(program, "functions", None) or []:
            if isinstance(function, A.FunctionNode):
                self.function(function)
        for stage, evaluator in zip(_stages(program), evaluators[1:]):
            scope.push()
            self.evaluator = evaluator
            self._declare_variables(
                getattr(stage, "local_variables", None) or [], [evaluator]
            )
            self.evaluator = None
            for cbuffer in getattr(stage, "local_cbuffers", None) or []:
                scope.declare_cbuffer(cbuffer)
            for function in list(getattr(stage, "local_functions", None) or []) + [
                getattr(stage, "entry_point", None)
            ]:
                if isinstance(function, A.FunctionNode):
                    self.function(function)
            scope.pop()
        self.retype()
        self.verify()
        self.inject()

    def _mentions_half(self) -> bool:
        # Buffer elements normally keep their storage type. A bit cast can
        # read their encoding, so check for both in either traversal order.
        elements = []
        reads_bits = False
        for node in self.program.walk():
            for field, value in _stage_types(node):
                if self.widen(value) is not None or self.is_matrix(value):
                    return True
                if field in ("var_type", "param_type"):
                    elements.extend(getattr(value, "generic_args", None) or ())
            if isinstance(node, A.FunctionCallNode):
                name = call_name(node)
                if (
                    self.type_from_name(name)
                    or self.is_matrix(name)
                    or self.FROM_BITS.fullmatch(name)
                ):
                    return True
                if self.TO_BITS.fullmatch(name):
                    reads_bits = True
            if (
                isinstance(node, A.CastNode)
                and self.type_of(node.target_type) is not None
            ):
                return True
        return reads_bits and any(
            self.type_of(element) is not None for element in elements
        )

    def _refuse_matrices(self):
        for node in self.program.walk():
            types = [value for _, value in _stage_types(node)]
            if isinstance(node, A.FunctionCallNode):
                types.append(call_name(node))
            if isinstance(node, A.CastNode):
                types.append(node.target_type)
            if any(
                self.is_matrix(value, unshaped=True)
                for value in types
                if value is not None
            ):
                self.refuse(
                    "a half matrix spelled without a column-major shape (f16matCxR)",
                    "matrix",
                    node,
                )

    def _declare_variables(self, variables, evaluators):
        for variable in variables:
            self.scope.declare(variable.name, variable.var_type)
            self.scope.declare_block_members(variable)
            self._initializer(variable, "var_type", "initial_value")
            self._define(
                variable, variable.var_type, variable.initial_value, evaluators
            )

    def _define(self, declaration, declared, value, evaluators):
        """Let the evaluators read a half constant, which the initializers after it may use."""
        if value is None or half_of(declared) != HALF:
            return
        number = self.evaluator.value(value)
        if number is not None:
            for evaluator in evaluators:
                evaluator.define(declaration, float(number))

    def _initializer(self, node, type_field, value_field):
        """A declaration outside a function body: legalize its initializer, then round it to a half type."""
        value = getattr(node, value_field, None)
        if value is not None:
            replacement = self.visit(value)
            if replacement is not value:
                set_child(node, value_field, None, replacement)
        self._normalize_declaration(node, type_field, value_field)

    def _member_initializers(self):
        """Struct member initializers (static members included) sit outside every function body."""
        structs = [
            node for node in self.program.walk() if isinstance(node, A.StructNode)
        ]
        for struct in structs:
            for member in struct.members or []:
                if isinstance(member, A.StructMemberNode):
                    self._initializer(member, "member_type", "default_value")

    def refuse(self, what, reason_code, node=None):
        raise HalfFloatUnsupportedError(
            self.target,
            what,
            reason_code=reason_code,
            source_location=getattr(node, "source_location", None),
        )

    # Traversal --------------------------------------------------------------------------------------------------
    def function(self, function):
        if function.body is None or H.is_half_helper(function):
            return
        self.scope.push()
        for parameter in function.parameters or []:
            self.scope.declare(parameter.name, _parameter_type(parameter))
        previous, self.return_type = self.return_type, function.return_type
        if isinstance(function.body, list):
            function.body[:] = [self.statement(item) for item in function.body]
        else:
            self.visit(function.body)
        self.return_type = previous
        self.scope.pop()

    def visit(self, node):
        """Legalize ``node``'s subtree and return its replacement (``node`` itself if unchanged)."""
        if isinstance(node, (A.FunctionNode, A.StructNode, A.LambdaNode)):
            return node
        if isinstance(node, A.BlockNode):
            self.scope.push()
            node.statements = [self.statement(s) for s in node.statements or []]
            self.scope.pop()
            return node
        if isinstance(node, A.ForNode):
            self.scope.push()
            # ``for (int a = 0, b = 4; ...)`` holds its declarations as a list.
            for slot in field_slots(node, "init"):
                set_child(node, *slot, self.statement(get_child(node, *slot)))
            for field in ("condition", "body"):
                child = getattr(node, field)
                if child is not None:
                    set_child(node, field, None, self.visit(child))
            for slot in field_slots(node, "update"):
                set_child(node, *slot, self.statement(get_child(node, *slot)))
            self.scope.pop()
            return node
        self.visit_children(node)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
            self._normalize_declaration(node, "var_type", "initial_value")
            return node
        return self.rewrite(node)

    def visit_children(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            visit = self.statement if field in _STATEMENT_FIELDS else self.visit
            replacement = visit(child)
            if replacement is not child:
                set_child(node, field, key, replacement)

    def statement(self, node):
        """A statement: a half increment or decrement here becomes an assignment."""
        inner = node.expression if isinstance(node, A.ExpressionStatementNode) else node
        if isinstance(inner, A.UnaryOpNode) and inner.op in _STEPS:
            if self.matrix_value(inner.operand) is not None:
                self.refuse(
                    "a half matrix increment or decrement", "matrix-step", inner
                )
            half = self.half_lvalue(inner.operand)
            if half is not None:
                self.visit_children(inner)
                self._require_pure(inner.operand, inner)
                step = A.BinaryOpNode(
                    clone(inner.operand),
                    _STEPS[inner.op],
                    A.LiteralNode(1, A.PrimitiveType("int")),
                )
                assignment = A.AssignmentNode(
                    inner.operand, self.coerce(self.rewrite_binary(step), half)
                )
                if isinstance(node, A.ExpressionStatementNode):
                    set_child(node, "expression", None, assignment)
                    return node
                return assignment
        return self.visit(node)

    # Rewrites ---------------------------------------------------------------------------------------------------
    def rewrite(self, node):
        if isinstance(node, A.AssignmentNode):
            return self.rewrite_assignment(node)
        if isinstance(node, A.UnaryOpNode):
            if node.op in _STEPS:
                if self.matrix_value(node.operand) is not None:
                    self.refuse(
                        "a half matrix increment or decrement", "matrix-step", node
                    )
                if self.half_lvalue(node.operand) is not None:
                    self.refuse(
                        "a half increment or decrement used as a value",
                        "step-value",
                        node,
                    )
                return node
            shape = self.matrix_value(node.operand)
            if node.op in ("-", "+") and shape is not None:
                return mark_matrix(node, shape)
            half = self.half_value(node.operand)
            if node.op in ("-", "+") and half is not None:
                return _mark(node, half.lanes)
            return node
        if isinstance(node, A.FunctionCallNode):
            return self.rewrite_call(node)
        if isinstance(node, A.CastNode):
            half = self.type_of(node.target_type)
            if half is not None:
                return self.convert(node.expression, half, node)
            shape = self.matrix_shape(node.target_type)
            if shape is not None:
                return self.convert_matrix(node.expression, shape, node)
            return node
        if isinstance(node, A.ReturnNode):
            if node.value is not None:
                set_child(node, "value", None, self.fit(node.value, self.return_type))
            return node
        if isinstance(node, A.BinaryOpNode):
            return self.rewrite_binary(node)
        if isinstance(node, A.TernaryOpNode):
            shapes = {
                self.matrix_value(node.true_expr),
                self.matrix_value(node.false_expr),
            }
            if len(shapes) == 1 and None not in shapes:
                return mark_matrix(node, shapes.pop())
            arms = {
                self.half_value(node.true_expr),
                self.half_value(node.false_expr),
            }
            if len(arms) == 1 and None not in arms:
                return _mark(node, arms.pop().lanes)
        return node

    def rewrite_binary(self, node):
        if node.op not in ("+", "-", "*", "/", "%"):
            return node
        left, right = self.kind(node.left), self.kind(node.right)
        if "half" not in (getattr(left, "name", None), getattr(right, "name", None)):
            return node
        if any(kind is not None and kind.columns for kind in (left, right)):
            return self.rewrite_matrix_binary(node, left, right)
        if not self._half_operation((left, right), node, f"a half '{node.op}'"):
            return node
        for side, kind in (("left", left), ("right", right)):
            if kind.name != "half":
                set_child(node, side, None, self.coerce(getattr(node, side), HALF))
        lanes = max(left.lanes, right.lanes)
        if node.op in ("/", "%"):
            operands = [self._splat(node.left, lanes), self._splat(node.right, lanes)]
            helper = "cgl_half_div" if node.op == "/" else "cgl_half_fmod"
            return self.helper(helper, lanes, operands, node)
        return self.helper("cgl_half_round", lanes, [node], node)

    def _half_operation(self, kinds, node, what) -> bool:
        """Whether operands with ``kinds`` (one of them half) make a half operation; refuse when that is unknown.

        A ``float`` or ``double`` operand makes a binary32 or binary64 operation, and so does a floating-point
        literal in sources where it does not adopt the half type. Integers convert to half.
        """
        for kind in kinds:
            if kind is None:
                self.refuse(
                    f"{what} with an operand of unknown type", "unknown-operand", node
                )
            if kind.name == "bool":
                self.refuse(f"{what} with a bool operand", "bool-operand", node)
        return not any(
            kind.name in ("float", "double")
            or (kind.name == "literal" and not self.literals_adopt)
            for kind in kinds
        )

    def rewrite_assignment(self, node):
        half = self.half_lvalue(node.target)
        shape = self.matrix_value(node.target) if half is None else None
        if half is None and shape is None:
            if node.operator == "=" and isinstance(node.value, A.ArrayLiteralNode):
                self.fit(node.value, self.scope.node_type(node.target))
            return node

        def fit(value):
            if shape is not None:
                return self.coerce_matrix(value, shape)
            return self.coerce(value, half)

        if node.operator == "=":
            set_child(node, "value", None, fit(node.value))
            return node
        operation = _COMPOUND.get(node.operator)
        if operation is None:
            self.refuse(
                f"compound assignment '{node.operator}' to a half value",
                "compound",
                node,
            )
        self._require_pure(node.target, node)
        combined = self.rewrite_binary(
            A.BinaryOpNode(clone(node.target), operation, node.value)
        )
        replacement = A.AssignmentNode(node.target, fit(combined))
        replacement.source_location = node.source_location
        return replacement

    def rewrite_call(self, node):
        name = call_name(node)
        arguments = list(node.arguments or [])
        half = self.type_from_name(name)
        if half is not None:
            return self.construct(half, arguments, node)
        shape = self.matrix_shape(name)
        if shape is not None:
            return self.construct_matrix(shape, arguments, node)
        constructor = self._half_array_constructor(node)
        if constructor is not None:
            return self.construct_array(constructor, node)
        if (
            self.TO_BITS.fullmatch(name)
            and len(arguments) == 1
            and self.half_value(arguments[0]) == HALF
        ):
            bits = self.helper("cgl_half_to_bits", 1, arguments, node, mark=False)
            bits.annotations[_VALUE_TYPE] = HubType("u", 16)
            return bits
        if _BIT_CAST.fullmatch(name) and any(
            self.half_value(argument) is not None for argument in arguments
        ):
            self.refuse(f"the bit cast '{name}' of a half value", "bitcast", node)
        if self.TO_VECTOR_BITS.fullmatch(name):
            self.refuse(f"the bit cast '{name}' to a half vector", "bitcast", node)
        if self.FROM_BITS.fullmatch(name):
            kind = self.kind(arguments[0]) if len(arguments) == 1 else None
            if (
                kind is None
                or kind.name not in ("int", "int_literal")
                or kind.lanes != 1
            ):
                self.refuse(
                    f"the bit cast '{name}' to half from a non-scalar 16-bit integer",
                    "bitcast",
                    node,
                )
            return self.helper("cgl_half_from_bits", 1, [call("uint", arguments)], node)
        callee = self._callee(name, arguments, node)
        if callee is not None:
            for index, parameter in enumerate(callee.parameters or []):
                if index >= len(arguments):
                    break
                declared = _parameter_type(parameter)
                if isinstance(declared, (A.ReferenceType, A.PointerType)):
                    continue
                if set(getattr(parameter, "qualifiers", None) or []) & {"out", "inout"}:
                    continue
                node.arguments[index] = self.fit(arguments[index], declared)
            node.args = node.arguments
            return node
        members = self.scope.structs.get(name)
        if members is not None:
            for index, member in enumerate(list(members.values())[: len(arguments)]):
                node.arguments[index] = self.fit(arguments[index], member)
            node.args = node.arguments
            return node
        if name == "buffer_store" and len(arguments) == 3:
            element = self._element_type(arguments[0])
            node.arguments[2] = self.fit(arguments[2], element)
            node.args = node.arguments
            return node
        if name == "buffer_load" and len(arguments) == 2:
            element = self.type_of(self._element_type(arguments[0]))
            return _mark(node, element.lanes) if element is not None else node
        matrix = self.rewrite_matrix_builtin(name, node)
        if matrix is not None:
            return matrix
        if name in _EXACT or name in _ROUNDED or name in _EXACT_HELPERS:
            return self.rewrite_builtin(name, node)
        if name in _REFUSED_CALLS and any(
            self.half_value(argument) is not None for argument in arguments
        ):
            self.refuse(f"'{name}' on half operands", "remainder", node)
        return node

    def rewrite_builtin(self, name, node):
        arguments = list(node.arguments or [])
        kinds = [self.kind(argument) for argument in arguments]
        if not any(kind is not None and kind.name == "half" for kind in kinds):
            return node
        integer_index = _INTEGER_OPERAND.get(name)
        operands = [
            (index, kind)
            for index, kind in enumerate(kinds)
            if index != integer_index and not (kind is not None and kind.name == "bool")
        ]
        if not self._half_operation([k for _, k in operands], node, f"'{name}'"):
            return node
        lanes = 1
        for index, kind in operands:
            if kind.name != "half":
                node.arguments[index] = self.coerce(arguments[index], HALF)
            lanes = max(lanes, kind.lanes)
        node.args = node.arguments
        if name in _SCALAR_RESULT:
            lanes = 1
        if name in _EXACT_HELPERS:
            values = [
                argument if index == integer_index else self._splat(argument, lanes)
                for index, argument in enumerate(node.arguments)
            ]
            return self.helper(_EXACT_HELPERS[name], lanes, values, node)
        if name in _EXACT:
            return _mark(node, lanes)
        return self.helper("cgl_half_round", lanes, [node], node)

    # Conversions ------------------------------------------------------------------------------------------------
    def construct(self, half, arguments, node):
        """A half constructor: ``half(e)`` rounds, ``f16vec4(h, x, ...)`` rounds every component that is not half."""
        if len(arguments) == 1:
            return self.convert(arguments[0], half, node)
        parts = []
        exact = True
        for argument in arguments:
            kind = self.kind(argument)
            if kind is not None and kind.name == "half":
                parts.append(argument)
                continue
            folded = self._fold(argument)
            if folded is not None:
                parts.append(folded)
                continue
            if kind is not None and kind.name == "double":
                self.refuse("a double converted to half", "double-rounding", argument)
            exact = False
            parts.append(argument)
        vector = call(f"vec{half.lanes}", parts)
        vector.source_location = node.source_location
        if exact:
            return _mark(vector, half.lanes)
        return self.helper("cgl_half_round", half.lanes, [vector], node)

    def _half_array_constructor(self, node):
        """The array constructor that ``node`` calls when its elements hold halves, else ``None``."""
        constructor = array_constructor(node)
        if constructor is None:
            return None
        element = constructor.element
        half = self.type_from_name(element) or self.matrix_shape(element)
        return constructor if half is not None else None

    def construct_array(self, constructor, node):
        """``f16vec2[2](a, b)`` as an array of ``float`` vectors, or of matrices, with each component rounded."""
        element = A.NamedType(constructor.element)
        if constructor.dimensions == 1:
            node.arguments[:] = [self.fit(item, element) for item in node.arguments]
        half = self.type_from_name(constructor.element)
        if half is None:
            name = H.matrix_name(self.matrix_shape(constructor.element))
        else:
            name = "float" if half.lanes == 1 else f"vec{half.lanes}"
        constructor.rename(name)
        return node

    def convert(self, expr, half, node):
        kind = self.kind(expr)
        if kind is not None and kind.name == "half" and kind.lanes in (1, half.lanes):
            if kind.lanes == half.lanes:
                return expr
            return _mark(call(f"vec{half.lanes}", [expr]), half.lanes)
        folded = self._fold(expr)
        if folded is not None:
            if half.lanes == 1:
                return folded
            return _mark(call(f"vec{half.lanes}", [folded]), half.lanes)
        if kind is not None and kind.name == "double":
            self.refuse("a double converted to half", "double-rounding", node)
        lanes = kind.lanes if kind is not None else half.lanes
        value = call("float" if lanes == 1 else f"vec{lanes}", [expr])
        rounded = self.helper("cgl_half_round", lanes, [value], node)
        if lanes != half.lanes:
            return _mark(call(f"vec{half.lanes}", [rounded]), half.lanes)
        return rounded

    def coerce(self, expr, half):
        """``expr`` as a value of ``half``: unchanged when it is a binary16 value already, rounded otherwise."""
        if isinstance(expr, A.ArrayLiteralNode) and half.lanes > 1:
            # A brace list gives the components of a vector, so each of them is rounded.
            expr.elements = [self.coerce(item, half.scalar) for item in expr.elements]
            return expr
        current = self.half_value(expr)
        if current is not None and current.lanes in (1, half.lanes):
            return expr
        return self.convert(expr, half, expr)

    def fit(self, value, declared):
        """``value`` as it is stored in a variable of the type ``declared``, with each half in it rounded.

        The values of a brace list go to the elements of an array or the members of a structure, at any depth.
        """
        half = self.type_of(declared)
        if half is not None:
            return self.coerce(value, half)
        shape = self.matrix_shape(declared)
        if shape is not None:
            return self.coerce_matrix(value, shape)
        if isinstance(value, A.ArrayLiteralNode):
            element = element_type_node(declared)
            if element is not None:
                types = [element] * len(value.elements)
            else:
                types = self.scope.member_types(declared) or []
            for index, (item, item_type) in enumerate(zip(value.elements, types)):
                value.elements[index] = self.fit(item, item_type)
        return value

    def _fold(self, expr):
        """``expr`` as a binary16 literal: a number, or outside functions any scalar the evaluator can compute."""
        number = _number(expr)
        if number is not None:
            value = number[0]
        else:
            value = self.evaluator.value(expr) if self.evaluator is not None else None
        rounded = self.round_value(float(value)) if value is not None else None
        return _half_literal(rounded) if rounded is not None else None

    def _splat(self, expr, lanes):
        value = self.half_value(expr)
        if lanes == 1 or (value is not None and value.lanes == lanes):
            return expr
        return _mark(call(f"vec{lanes}", [expr]), lanes)

    def helper(self, base, lanes, operands, node, *, mark=True):
        if self.evaluator is not None and lanes == 1 and base in _HELPER_VALUES:
            # Targets cannot call a function in a constant, so it gets the value the helper returns.
            values = [self.evaluator.value(operand) for operand in operands]
            if None not in values:
                rounded = _HELPER_VALUES[base](*map(float, values))
                if rounded is not None:
                    return _half_literal(rounded)
        self.required.add((base, lanes))
        result = call(H.helper_name(base, lanes), operands)
        result.source_location = getattr(node, "source_location", None)
        if not mark:
            return result
        if isinstance(lanes, tuple):
            return mark_matrix(result, lanes)
        return _mark(result, lanes)

    def _structure_of(self, expr):
        """The name of the structure that ``expr`` is a value of, or ``None``."""
        if isinstance(expr, A.FunctionCallNode):
            name = call_name(expr)
            if name in self.scope.structs:
                return name
            returned = {
                getattr(function.return_type, "name", None)
                for function in self._overloads(name, expr.arguments or [])
            }
            name = returned.pop() if len(returned) == 1 else None
        else:
            name = getattr(self.scope.node_type(expr), "name", None)
        return name if name in self.scope.structs else None

    def _takes(self, parameter, argument) -> bool:
        """Whether ``parameter`` and ``argument`` are not known to be of different structures, or one of none."""
        wanted = getattr(_parameter_type(parameter), "name", None)
        given = self._structure_of(argument)
        if wanted in self.scope.structs:
            return given == wanted or (
                given is None
                and self.scope.infer(argument) is None
                and self.half_value(argument) is None
            )
        return given is None

    def _overloads(self, name, arguments):
        functions = self.functions.get(name, [])
        if len(functions) < 2:
            return functions
        taking = [
            function
            for function in functions
            if len(function.parameters or []) == len(arguments)
            and all(map(self._takes, function.parameters or [], arguments))
        ]
        if len(taking) < 2:
            return taking
        # The overloads that take the most arguments as they are win over those that convert more of them.
        same = [
            sum(map(self._takes_unchanged, function.parameters or [], arguments))
            for function in taking
        ]
        return [item for item, count in zip(taking, same) if count == max(same)]

    def _takes_unchanged(self, parameter, argument) -> bool:
        declared = _parameter_type(parameter)
        half, wanted = self.half_value(argument), self.type_of(declared)
        if half is not None or wanted is not None:
            return half == wanted
        given = self.scope.infer(argument)
        return given is not None and given == type_from_node(declared)

    def _callee(self, name, arguments, node):
        candidates = [
            function
            for function in self._overloads(name, arguments)
            if len(function.parameters or []) == len(arguments)
        ]
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        signatures = {
            tuple(
                self.type_of(_parameter_type(p))
                or self.matrix_shape(_parameter_type(p))
                for p in function.parameters or []
            )
            for function in candidates
        }
        if len(signatures) > 1 and any(any(s) for s in signatures):
            self.refuse(
                f"the call of overloaded '{name}' with half parameters",
                "overload",
                node,
            )
        return candidates[0]

    def _require_pure(self, target, node):
        if not is_pure(target):
            self.refuse(
                "a half update of an lvalue with side effects", "impure-lvalue", node
            )

    def _normalize_declaration(self, node, type_field, value_field):
        value = getattr(node, value_field, None)
        if value is not None:
            set_child(
                node,
                value_field,
                None,
                self.fit(value, getattr(node, type_field, None)),
            )

    def _element_type(self, buffer):
        declared = self.scope.node_type(buffer)
        return element_type_node(declared) if declared is not None else None

    # Typing of source expressions -------------------------------------------------------------------------------
    def half_lvalue(self, expr):
        if isinstance(expr, A.SwizzleNode):
            base = self.half_lvalue(expr.vector_expr)
            if base is None:
                return None
            return base.with_lanes(len(str(expr.components)))
        if isinstance(expr, A.ArrayAccessNode):
            declared = self.type_of(self.scope.node_type(expr))
            if declared is not None:
                return declared
            # A column of a half matrix, or a lane of a half vector.
            column = self.column_of(expr.array_expr, self.scope)
            if column is not None:
                return column
            base = self.half_lvalue(expr.array_expr)
            return base.scalar if base is not None and base.lanes > 1 else None
        if isinstance(
            expr, (A.IdentifierNode, A.MemberAccessNode, A.PointerAccessNode)
        ) or (isinstance(expr, A.UnaryOpNode) and expr.op == "*"):
            return self.type_of(self.scope.node_type(expr))
        return None

    def half_value(self, expr):
        """The half type of a binary16-valued expression, or ``None``."""
        carried = (
            expr.annotations.get("cgl_half") if isinstance(expr, A.ASTNode) else None
        )
        if carried is not None:
            return carried
        lvalue = self.half_lvalue(expr)
        if lvalue is not None:
            return lvalue
        if isinstance(expr, (A.SwizzleNode, A.MemberAccessNode)):
            base = self.half_value(
                expr.vector_expr
                if isinstance(expr, A.SwizzleNode)
                else expr.object_expr
            )
            components = str(
                expr.components if isinstance(expr, A.SwizzleNode) else expr.member
            )
            if (
                base is not None
                and base.lanes > 1
                and re.fullmatch(r"[xyzw]{1,4}|[rgba]{1,4}", components)
            ):
                return base.with_lanes(len(components))
            return None
        if isinstance(expr, A.ArrayAccessNode):
            column = self.column_of(expr.array_expr, self.scope)
            if column is not None:
                return column
            base = self.half_value(expr.array_expr)
            return base.scalar if base is not None and base.lanes > 1 else None
        if isinstance(expr, A.FunctionCallNode):
            callee = self.functions.get(call_name(expr))
            if callee and len(callee) == 1:
                return self.type_of(callee[0].return_type)
        return None

    def kind(self, expr) -> Kind | None:
        shape = self.matrix_value(expr)
        if shape is not None:
            return Kind("half", shape[1], shape[0])
        half = self.half_value(expr)
        if half is not None:
            return Kind("half", half.lanes)
        number = _number(expr)
        if number is not None:
            return Kind("literal" if number[1] else "int_literal")
        matrix = self.float_matrix_kind(expr)
        if matrix is not None:
            name, (columns, rows) = matrix
            return Kind(name, rows, columns)
        inferred = self.scope.infer(expr)
        if inferred is None:
            operation = self.float_matrix_operation(expr)
            if operation is None:
                return None
            name, shape = operation
            columns, lanes = shape if isinstance(shape, tuple) else (0, shape)
            return Kind(name, lanes, columns)
        if inferred.kind == "f":
            name = self.FLOAT_KINDS.get(inferred.bits)
            return Kind(name, inferred.lanes) if name else None
        if inferred.kind in ("i", "u"):
            return Kind("int", inferred.lanes)
        return Kind("bool", inferred.lanes)

    # Retyping and helpers ---------------------------------------------------------------------------------------
    def retype(self):
        for node in self.program.walk():
            for field, old in _stage_types(node):
                new = self.widen(old)
                if new is None:
                    continue
                for alias in ("vtype",) if field in ("var_type", "param_type") else ():
                    if getattr(node, alias, None) is old:
                        setattr(node, alias, new)
                setattr(node, field, new)

    def verify(self):
        """No half register type or conversion is left; one that remains sits where the pass does not reach."""
        for node in self.program.walk():
            left = any(
                self.widen(value) is not None or self.is_matrix(value)
                for _, value in _stage_types(node)
            )
            if (
                left
                or (
                    isinstance(node, A.FunctionCallNode)
                    and (
                        self.type_from_name(call_name(node))
                        or self.is_matrix(call_name(node))
                        or self._half_array_constructor(node) is not None
                    )
                )
                or (
                    isinstance(node, A.CastNode)
                    and (
                        self.type_of(node.target_type) is not None
                        or self.is_matrix(node.target_type)
                    )
                )
            ):
                self.refuse(
                    f"a half type in {type(node).__name__} the pass cannot legalize",
                    "unlegalized",
                    node,
                )

    def inject(self):
        if not self.required:
            return
        functions = getattr(self.program, "functions", None)
        if not isinstance(functions, list):
            self.refuse(
                "the program has no function list to receive the binary16 helpers",
                "helpers",
            )
        functions[0:0] = [
            H.helper_function(base, lanes) for base, lanes in H.closure(self.required)
        ]


def _parameter_type(parameter):
    declared = getattr(parameter, "param_type", None)
    return declared if declared is not None else getattr(parameter, "var_type", None)


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


def _functions(program):
    yield from (
        f
        for f in getattr(program, "functions", None) or []
        if isinstance(f, A.FunctionNode)
    )
    for stage in _stages(program):
        yield from getattr(stage, "local_functions", None) or []
        if isinstance(getattr(stage, "entry_point", None), A.FunctionNode):
            yield stage.entry_point


def _reserved_names():
    shapes = [(columns, rows) for columns in (2, 3, 4) for rows in (2, 3, 4)]
    return {
        H.helper_name(base, lanes)
        for base in H.SCALAR_HELPERS
        for lanes in (1, 2, 3, 4)
    } | {H.helper_name(base, shape) for base in H.MATRIX_HELPERS for shape in shapes}


def legalize_half_floats(program, source, target) -> bool:
    """Legalize binary16 values in ``program`` for ``target``; return whether the target needs the pass."""
    if target not in HALF_TARGETS or not isinstance(program, A.ShaderNode):
        return False
    HalfLegalizer(program, str(source or ""), target).run()
    return True
