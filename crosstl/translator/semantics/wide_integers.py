"""64-bit integers as pairs of 32-bit words, for a target that has no 64-bit integer type.

WGSL's integers are 32 bits wide (WGSL section 6.2.3). This pass, the last one before WGSL is written, gives every
``int64`` and ``uint64`` scalar the type ``uvec2``: ``x`` holds the low word and ``y`` the high word. The pair has the
size, the alignment and the bytes of the 64-bit integer, so buffers and constant blocks keep their layout for the host.

Each expression is rewritten by the type it had before: arithmetic, shifts and comparisons call the functions of
:mod:`.wide_integer_helpers`, ``&``, ``|`` and ``^`` work on the pair as it is, and a conversion is written wherever
the source has one or implies one. An index into memory uses the low word, because WGSL indexes with 32 bits.
Operations on constants are computed here, which also keeps module constants constant expressions.

A vector of 64-bit integers becomes a structure of pairs, and its operations call lane by lane forms of the same
functions (:mod:`.wide_integer_vectors`).

What the pass cannot rewrite is refused with :class:`WideIntegerUnsupportedError`: atomics on 64-bit integers, vectors
of them as members of a structure, whose alignment WGSL cannot give them, a buffer whose pairs would not keep the bytes
that HLSL gives the integers (:mod:`.wide_integer_places`), and a call or an operand whose type is not known.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from . import wide_integer_helpers as H
from .declared_types import _nodes
from .hub_types import (
    BOOL,
    FLOAT32,
    INT32,
    UINT32,
    HubType,
    TypeScope,
    arithmetic_result,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_name,
    type_from_node,
)
from .overloaded_functions import fitting_overloads
from .rewrite import (
    call,
    child_slots,
    clone,
    field_slots,
    get_child,
    is_pure,
    separate_shared_nodes,
    set_child,
)
from .type_aliases import resolve_type_aliases
from .wide_integer_places import keep_places, placed_words
from .wide_integer_vectors import LANES, STRUCTURE
from .wide_texels import wide_texel_call

__all__ = ["WideIntegerUnsupportedError", "legalize_wide_integers"]

WIDE_TARGETS = {
    "gles": "GLSL ES 3.20 has no 64-bit integer type (section 4.1)",
    "webgl": "GLSL ES 3.00 has no 64-bit integer type (section 4.1)",
    "wgsl": "WGSL has no 64-bit integer type (WGSL section 6.2.3)",
}

_BUILT_VECTORS = frozenset(f"{STRUCTURE}{lanes}" for lanes in (2, 3, 4))
_MASK = (1 << 64) - 1
_SIGNED, _UNSIGNED = HubType("i", 64), HubType("u", 64)

_TYPE_FIELDS = (
    "var_type",
    "param_type",
    "return_type",
    "member_type",
    "const_type",
    "target_type",
    "constructor_type",
)
_ALIASES = {"var_type": "vtype", "param_type": "vtype", "member_type": "vtype"}
_NESTED_TYPES = ("element_type", "pointee_type", "referenced_type")
_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})
_ARITHMETIC = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "rem"}
_BITWISE_NAMES = {"&": "and", "|": "or", "^": "xor"}
_BITWISE = frozenset(_BITWISE_NAMES)
_SHIFTS = frozenset({"<<", ">>"})
_LOGICAL = frozenset({"&&", "||", "^^"})
_STEPS = {"++": "+", "--": "-"}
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
_CONDITION_FIELDS = frozenset({"condition", "if_condition", "else_if_conditions"})
# Memory intrinsics: the position of the index and of the stored value.
_BUFFER_CALLS = {"buffer_load": (1, None), "buffer_store": (1, 2)}
_BIT_POSITIONS = {"findLSB": "lowest_bit", "findMSB": "highest_bit"}
_INT_RESULTS = frozenset({*_BIT_POSITIONS, "bitCount", "countbits", "popcount"})
_SAME_BITS = frozenset({"packUint2x32", "packInt2x32"})
_BACK_TO_BITS = frozenset({"unpackUint2x32", "unpackInt2x32"})
# The C library and CUDA functions that take or return 64-bit integers: name -> (operand type, result type, helper).
_LIBRARY = {
    "llmin": (_SIGNED, _SIGNED, "imin"),
    "llmax": (_SIGNED, _SIGNED, "imax"),
    "ullmin": (_UNSIGNED, _UNSIGNED, "umin"),
    "ullmax": (_UNSIGNED, _UNSIGNED, "umax"),
    "labs": (_SIGNED, _SIGNED, "iabs"),
    "llabs": (_SIGNED, _SIGNED, "iabs"),
    "__mul64hi": (_SIGNED, _SIGNED, "imulhi"),
    "__umul64hi": (_UNSIGNED, _UNSIGNED, "umulhi"),
    "__ll2float_rn": (_SIGNED, FLOAT32, "i_to_float"),
    "__ull2float_rn": (_UNSIGNED, FLOAT32, "u_to_float"),
    "lrintf": (FLOAT32, _SIGNED, "nearest"),
    "llrintf": (FLOAT32, _SIGNED, "nearest"),
    "lroundf": (FLOAT32, _SIGNED, "rounded"),
    "llroundf": (FLOAT32, _SIGNED, "rounded"),
}
_ATOMIC_PREFIXES = ("atomic", "Interlocked", "imageAtomic")


class WideIntegerUnsupportedError(TranslationDiagnostic):
    """A use of a 64-bit integer that has no form on pairs of 32-bit words."""

    def __init__(self, target, what, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.64-bit-integer-type",)
        super().__init__(
            f"{target} output cannot write {what}: {WIDE_TARGETS[target]}",
            target=target,
            code=f"{CODE_PREFIX}{target}-wide-integer-unsupported",
        )


def _is_wide(value) -> bool:
    return value is not None and value.kind in ("i", "u") and value.bits == 64


def _is_wide_scalar(value) -> bool:
    return _is_wide(value) and value.lanes == 1


def _pair_type():
    return A.VectorType(A.PrimitiveType("uint"), 2)


def _paired_value(value):
    if value.lanes == 1:
        return _pair_type()
    return A.NamedType(f"{STRUCTURE}{value.lanes}")


def _paired(node):
    """``node`` with every 64-bit integer in it replaced by its pair or pairs, or ``None`` when it has none."""
    if isinstance(node, str):
        value = type_from_name(node)
        return _paired_value(value) if _is_wide(value) else None
    if not isinstance(node, A.TypeNode):
        return None
    if _is_wide(type_from_node(node)) and not isinstance(node, A.ReferenceType):
        return _paired_value(type_from_node(node))
    changed = {}
    for field in _NESTED_TYPES:
        inner = _paired(getattr(node, field, None))
        if inner is not None:
            changed[field] = inner
    arguments = getattr(node, "generic_args", None)
    if arguments:
        inner = [_paired(argument) for argument in arguments]
        if any(item is not None for item in inner):
            changed["generic_args"] = [
                old if new is None else new for old, new in zip(arguments, inner)
            ]
    if not changed:
        return None
    duplicate = copy.copy(node)
    for field, value in changed.items():
        setattr(duplicate, field, value)
    return duplicate


def _signed(value):
    return value - (1 << 64) if value >> 63 else value


def _constant(expr):
    """The 64-bit value (0 to 2^64 - 1) of a constant pair, or ``None``."""
    return expr.annotations.get("cgl_wide") if isinstance(expr, A.ASTNode) else None


def _vector_name(value):
    """The constructor of a 32-bit value: ``uint``, ``ivec3``, ``bvec2``."""
    scalar, vector = {
        "i": ("int", "ivec"),
        "u": ("uint", "uvec"),
        "b": ("bool", "bvec"),
        "f": ("float", "vec"),
    }[value.kind]
    return scalar if value.lanes == 1 else f"{vector}{value.lanes}"


def _uint_literal(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _pair(value):
    value &= _MASK
    result = call(
        "uvec2", [_uint_literal(value & 0xFFFFFFFF), _uint_literal(value >> 32)]
    )
    result.annotations["cgl_wide"] = value
    return result


def _literal_value(expr):
    """The value of an integer literal, with or without a minus sign, or of an operation on two that ``int`` holds,
    such as the ``48 / 16`` of ``sizeof(table) / sizeof(table[0])``, or ``None``."""
    if isinstance(expr, A.BinaryOpNode) and expr.op in ("+", "-", "*", "/", "%"):
        left, right = _literal_value(expr.left), _literal_value(expr.right)
        if left is None or right is None or (expr.op in "/%" and not right):
            return None
        quotient, rest = _divide(left, right) if right else (0, 0)
        value = {
            "+": left + right,
            "-": left - right,
            "*": left * right,
            "/": quotient,
            "%": rest,
        }[expr.op]
        return value if max(abs(left), abs(right), abs(value)) < 1 << 31 else None
    if isinstance(expr, A.UnaryOpNode) and expr.op == "-":
        value = _literal_value(expr.operand)
        return None if value is None else -value
    if (
        isinstance(expr, A.LiteralNode) and type(expr.value) is int
    ):  # noqa: E721 - not bool
        return expr.value
    return None


def _low(expr, scalar):
    """The low word of a pair, as a 32-bit integer of ``scalar``'s kind."""
    value = _constant(expr)
    if value is not None:
        value &= 0xFFFFFFFF
        if scalar.kind == "u":
            return _uint_literal(value)
        if value < 1 << 31:
            return A.LiteralNode(value, A.PrimitiveType("int"))
    word = A.MemberAccessNode(expr, "x")
    return word if scalar.kind == "u" else call("int", [word])


def _divide(left, right):
    """The quotient truncated toward zero, and its remainder."""
    if right == 0:
        return left, 0
    quotient = abs(left) // abs(right)
    if (left < 0) != (right < 0):
        quotient = -quotient
    return quotient, left - quotient * right


def _component(name):
    """The lanes a swizzle such as ``x`` or ``rgb`` names, spelled with ``xyzw``, or ``None``."""
    name = str(name)
    for letters in (LANES, "rgba", "stpq"):
        if name and all(letter in letters for letter in name):
            return "".join(LANES[letters.index(letter)] for letter in name)
    return None


class _WideScope(TypeScope):
    """Expression types that know the functions on 64-bit integers and the structures that expressions give."""

    def node_type(self, expr):
        known = super().node_type(expr)
        if known is not None:
            return known
        if isinstance(expr, A.FunctionCallNode):
            # ``s.Load<Item>(16).key >> 32`` reads a member of the structure that a function returns.
            return self._returned(expr)
        if isinstance(expr, A.TernaryOpNode):
            return self.node_type(expr.true_expr) or self.node_type(expr.false_expr)
        if isinstance(expr, A.AssignmentNode):
            return self.node_type(expr.target)
        if isinstance(expr, A.CommaExpressionNode):
            return self.node_type(expr.expressions[-1])
        return None

    def _returned(self, expr):
        name = call_name(expr)
        if name not in self.functions:
            return None
        if name not in self.overloads:
            return self.functions[name]
        types = {
            repr(function.return_type): function.return_type
            for function in fitting_overloads(self.overloads[name], expr, self)
        }
        return next(iter(types.values())) if len(types) == 1 else None

    def _infer_call(self, expr):
        name = call_name(expr)
        if name not in self.functions:
            if name in _LIBRARY:
                return _LIBRARY[name][1]
            if name in _INT_RESULTS and len(expr.arguments or []) == 1:
                operand = self.infer(expr.arguments[0])
                return INT32.with_lanes(operand.lanes) if operand else None
        return super()._infer_call(expr)


class WideLegalizer:
    """Rewrites the 64-bit integers of one program."""

    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.scope = _WideScope(program)
        self.functions = {}
        for function in iter_functions(program):
            if isinstance(function, A.FunctionNode):
                self.functions.setdefault(function.name, []).append(function)
        self.return_type = None
        self.required = set()
        # The known 64-bit values of program variables, which the initializers of later ones may read.
        self.initial_values = {}
        self.at_program_scope = False

    def refuse(self, what, node=None):
        raise WideIntegerUnsupportedError(
            self.target, what, getattr(node, "source_location", None)
        )

    def helper(self, name, *arguments, lanes=1, components=()):
        if lanes == 1:
            self.required.add(name)
            return call(H.PREFIX + name, list(arguments))
        key = (name, lanes, *components)
        self.required.add(key)
        return call(H.PREFIX + "_".join(str(part) for part in key), list(arguments))

    # The program ------------------------------------------------------------------------------------------------
    def run(self):
        program, scope = self.program, self.scope
        self.refuse_vector_members()
        for constant in getattr(program, "constants", None) or []:
            scope.declare(constant.name, constant.const_type)
            self.initializer(constant, "const_type", "value", constant=True)
        self.variables(getattr(program, "global_variables", None), constant=True)
        for cbuffer in getattr(program, "cbuffers", None) or []:
            scope.declare_cbuffer(cbuffer)
        for struct in iter_structs(program):
            for member in getattr(struct, "members", None) or []:
                if isinstance(member, A.StructMemberNode):
                    self.initializer(member, "member_type", "default_value")
        for function in getattr(program, "functions", None) or []:
            self.function(function)
        stages = getattr(program, "stages", None) or {}
        for stage in stages.values() if isinstance(stages, dict) else stages:
            scope.push()
            self.variables(getattr(stage, "local_variables", None), constant=True)
            for cbuffer in getattr(stage, "local_cbuffers", None) or []:
                scope.declare_cbuffer(cbuffer)
            for function in getattr(stage, "local_functions", None) or []:
                self.function(function)
            self.function(getattr(stage, "entry_point", None))
            scope.pop()
        self.refuse_equal_signatures()
        self.retype()
        self.program.functions[0:0] = [
            H.helper_function(name) for name in H.closure(self.required)
        ]
        self.declare_vectors()

    def refuse_vector_members(self):
        for node in self.program.walk():
            declared = getattr(node, "member_type", None)
            while isinstance(declared, A.ArrayType):
                declared = declared.element_type
            value = type_from_node(declared) if declared is not None else None
            if _is_wide(value) and value.lanes > 1:
                self.refuse(
                    f"the member '{node.name}', a vector of 64-bit integers in a structure",
                    node,
                )

    def declare_vectors(self):
        """Declare the structure of each vector size the rewritten program names."""
        used = set()
        for node in self.program.walk():
            name = getattr(node, "name", None)
            if isinstance(node, A.FunctionCallNode):
                name = call_name(node)
            for lanes in (2, 3, 4):
                if name == f"{STRUCTURE}{lanes}":
                    used.add(lanes)
        self.program.structs[0:0] = [H.vector_structure(n) for n in sorted(used)]

    def variables(self, variables, constant=False):
        for variable in variables or []:
            self.scope.declare(variable.name, variable.var_type)
            self.scope.declare_block_members(variable)
            self.initializer(variable, "var_type", "initial_value", constant=constant)

    def function(self, function):
        if not isinstance(function, A.FunctionNode) or function.body is None:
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

    def refuse_equal_signatures(self):
        """``f(long)`` and ``f(ulong)`` have one signature once both take a pair."""
        for name, overloads in self.functions.items():
            seen = {}
            for function in overloads:
                types = [_parameter_type(p) for p in function.parameters or []]
                key = repr([_paired(node) or node for node in types])
                if key in seen and seen[key] != repr(types):
                    self.refuse(
                        f"overloads of '{name}' that differ in the sign of a 64-bit integer",
                        function,
                    )
                seen[key] = repr(types)

    def retype(self):
        for node in self.program.walk():
            for field in _TYPE_FIELDS:
                old = getattr(node, field, None)
                new = _paired(old)
                if new is None:
                    continue
                alias = _ALIASES.get(field)
                if alias and getattr(node, alias, None) is old:
                    setattr(node, alias, new)
                setattr(node, field, new)

    # Statements -------------------------------------------------------------------------------------------------
    def statement(self, node):
        """A statement; ``x++`` on its own becomes ``x = x + 1``."""
        inner = node.expression if isinstance(node, A.ExpressionStatementNode) else node
        if isinstance(inner, A.UnaryOpNode) and inner.op in _STEPS:
            if _is_wide(self.scope.infer(inner.operand)):
                one = A.LiteralNode(1, A.PrimitiveType("int"))
                step = A.AssignmentNode(inner.operand, one, _STEPS[inner.op] + "=")
                step.source_location = inner.source_location
                replacement = self.assignment(step)
                if inner is node:
                    return replacement
                set_child(node, "expression", None, replacement)
                return node
        return self.visit(node)

    def initializer(self, node, type_field, value_field, constant=False):
        value = getattr(node, value_field, None)
        if value is None:
            return
        declared = getattr(node, type_field, None)
        self.at_program_scope = constant
        if isinstance(value, A.ArrayLiteralNode):
            self.elements(value, declared)
            replacement = value
        else:
            replacement = self.take(value, type_from_node(declared))
        self.at_program_scope = False
        if constant and _constant(replacement) is not None:
            self.initial_values[node.name] = _constant(replacement)
        if replacement is not value:
            set_child(node, value_field, None, replacement)
        if constant and any(
            isinstance(part, A.FunctionCallNode)
            and call_name(part).startswith(H.PREFIX)
            for part in replacement.walk()
        ):
            self.refuse(
                f"the value of '{node.name}', which is not a constant of known value",
                node,
            )

    def elements(self, literal, declared):
        element = element_type_node(declared) if declared is not None else None
        fields = self.scope.structs.get(str(getattr(declared, "name", "")))
        slots = list(child_slots(literal))
        fields = list(fields.values()) if fields and len(slots) <= len(fields) else []
        for place, slot in enumerate(slots):
            child = get_child(literal, *slot)
            if fields:
                element = fields[place]
            if isinstance(child, A.ArrayLiteralNode):
                self.elements(child, element)
                continue
            set_child(literal, *slot, self.take(child, type_from_node(element)))

    def assignment(self, node):
        if isinstance(node.value, A.ArrayLiteralNode):
            self.elements(node.value, self.scope.node_type(node.target))
            set_child(node, "target", None, self.visit(node.target))
            return node
        target_type = self.scope.infer(node.target)
        value_type = self.scope.infer(node.value)
        if not _is_wide(target_type) and not _is_wide(value_type):
            self.children(node)
            return node
        value = node.value
        if node.operator != "=":
            if not is_pure(node.target):
                self.refuse(
                    "an update of a 64-bit integer whose address has side effects", node
                )
            value = A.BinaryOpNode(clone(node.target), node.operator[:-1], value)
        value = self.take(value, target_type)
        replacement = A.AssignmentNode(self.visit(node.target), value)
        replacement.source_location = node.source_location
        return replacement

    # Expressions ------------------------------------------------------------------------------------------------
    def visit(self, node):
        """Rewrite ``node`` and return its replacement; a 64-bit value becomes a pair."""
        if isinstance(node, (A.FunctionNode, A.StructNode, A.LambdaNode)):
            return node
        if isinstance(node, A.IdentifierNode):
            if self.at_program_scope and node.name in self.initial_values:
                return _pair(self.initial_values[node.name])
            return node
        if isinstance(node, A.BlockNode):
            self.scope.push()
            node.statements = [self.statement(item) for item in node.statements or []]
            self.scope.pop()
            return node
        if isinstance(node, A.ForNode):
            self.scope.push()
            for field in ("init", "condition", "body", "update"):
                for slot in list(field_slots(node, field)):
                    child = get_child(node, *slot)
                    if field == "condition":
                        child = self.take(child, BOOL)
                    elif field == "body":
                        child = self.visit(child)
                    else:
                        child = self.statement(child)
                    set_child(node, *slot, child)
            self.scope.pop()
            return node
        if isinstance(node, A.VariableNode):
            known = self.scope.infer(node.initial_value)
            if getattr(node.var_type, "name", None) == "auto" and _is_wide(known):
                # ``auto n = ulong(address) % 4``, whose value an earlier pass has written with integers.
                if known.lanes == 1:
                    node.var_type = A.NamedType(
                        "int64" if known.kind == "i" else "uint64"
                    )
            self.initializer(node, "var_type", "initial_value")
            self.scope.declare(node.name, node.var_type)
            return node
        if isinstance(node, A.AssignmentNode):
            return self.assignment(node)
        if isinstance(node, A.ReturnNode):
            if isinstance(node.value, A.ArrayLiteralNode):
                self.elements(node.value, self.return_type)
            elif node.value is not None:
                expected = type_from_node(self.return_type)
                set_child(node, "value", None, self.take(node.value, expected))
            return node
        if isinstance(node, A.SwitchNode):
            # A reader gives a label past the range of an int 64 bits, though the selector is a uint.
            selected = self.scope.infer(node.expression)
            for case in node.cases if selected is not None else ():
                if case.value is not None:
                    case.value = self.take(case.value, selected)
        rewrite = {
            A.LiteralNode: self.literal,
            A.UnaryOpNode: self.unary,
            A.BinaryOpNode: self.binary,
            A.TernaryOpNode: self.ternary,
            A.CastNode: self.cast,
            A.ConstructorNode: self.constructor,
            A.FunctionCallNode: self.function_call,
            A.ArrayAccessNode: self.index,
            A.MemberAccessNode: self.component,
            A.SwizzleNode: self.component,
        }.get(type(node))
        if rewrite is not None:
            return rewrite(node)
        self.children(node)
        return node

    def children(self, node):
        """Rewrite the children of a node that has no 64-bit form of its own."""
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if field in _STATEMENT_FIELDS:
                replacement = self.statement(child)
            elif field in _CONDITION_FIELDS:
                replacement = self.take(child, BOOL)
            elif isinstance(node, (A.ExpressionStatementNode, A.CommaExpressionNode)):
                replacement = self.visit(child)
            else:
                replacement = self.take(child, None)
            if replacement is not child:
                set_child(node, field, key, replacement)

    def take(self, expr, wanted):
        """``expr`` rewritten, and converted to ``wanted`` when either of the two is a 64-bit integer."""
        known = self.scope.infer(expr)
        literal = _literal_value(expr)
        if _is_wide(wanted) and literal is not None:
            return self.splat(_pair(literal), wanted.lanes)
        replacement = self.visit(expr)
        if not _is_wide(known) and not _is_wide(wanted):
            return replacement
        if known == wanted:
            return replacement
        if known is None or wanted is None:
            name = call_name(expr)
            self.refuse(
                (
                    f"the 64-bit result of '{name}'"
                    if name.startswith("imageAtomic")
                    else "a 64-bit integer where the type of the value is not known"
                ),
                expr,
            )
        return self.converted(replacement, known, wanted, expr)

    def splat(self, expr, lanes):
        return expr if lanes == 1 else self.helper("splat", expr, lanes=lanes)

    def converted(self, expr, known, wanted, node):
        lanes = known.lanes
        if lanes == 1 and wanted.lanes > 1:
            if known != wanted.scalar:
                expr = self.converted(expr, known, wanted.scalar, node)
            if _is_wide(wanted):
                return self.splat(expr, wanted.lanes)
            return call(_vector_name(wanted), [expr])
        if lanes != wanted.lanes:
            self.refuse("a conversion between vectors of different sizes", node)
        if _is_wide(known):
            if _is_wide(wanted):
                return expr
            if wanted.kind == "b":
                return self.helper("truth", expr, lanes=lanes)
            if wanted.kind == "f":
                return self.helper(f"{known.kind}_to_float", expr, lanes=lanes)
            if lanes == 1:
                return _low(expr, wanted)
            word = self.helper("low", expr, lanes=lanes)
            return word if wanted.kind == "u" else call(_vector_name(wanted), [word])
        if known.kind == "f":
            return self.helper(f"{wanted.kind}_from_float", expr, lanes=lanes)
        signed = known.kind == "i"
        full = (INT32 if signed else UINT32).with_lanes(lanes)
        value = expr if known == full else call(_vector_name(full), [expr])
        if signed:
            return self.helper("from_int", value, lanes=lanes)
        if lanes > 1:
            return self.helper("from_uint", value, lanes=lanes)
        return call("uvec2", [value, _uint_literal(0)])

    def literal(self, node):
        if _is_wide(self.scope.infer(node)):
            value = _literal_value(node)
            if value is None:
                self.refuse(f"the 64-bit literal '{node.value}'", node)
            return _pair(value)
        return node

    def step_value(self, node, lanes):
        """The value of ``x++`` as ``(x = x + 1) - 1``, and of ``++x`` as ``(x = x + 1)``."""
        postfix = getattr(node, "is_postfix", False)
        if postfix and lanes > 1:
            self.refuse(f"the value of '{node.op}' on a 64-bit integer vector", node)
        operator = _STEPS[node.op]
        one = A.LiteralNode(1, A.PrimitiveType("int"))
        step = A.AssignmentNode(node.operand, one, operator + "=")
        step.source_location = node.source_location
        value = self.assignment(step)
        if not postfix:
            return value
        return self.helper("sub" if operator == "+" else "add", value, _pair(1))

    def unary(self, node):
        known = self.scope.infer(node.operand)
        if not _is_wide(known):
            self.children(node)
            return node
        lanes = known.lanes
        if node.op in _STEPS:
            return self.step_value(node, lanes)
        operand = self.visit(node.operand)
        value = _constant(operand)
        if node.op == "!":
            return A.UnaryOpNode("!", self.helper("truth", operand, lanes=lanes))
        if node.op == "+":
            return operand
        if node.op == "-":
            if value is not None:
                return _pair(-value)
            return self.helper("neg", operand, lanes=lanes)
        if node.op == "~":
            if value is not None:
                return _pair(~value)
            if lanes > 1:
                return self.helper("not", operand, lanes=lanes)
            return A.UnaryOpNode("~", operand)
        return self.refuse(f"'{node.op}' on a 64-bit integer", node)

    def binary(self, node):
        left, right = self.scope.infer(node.left), self.scope.infer(node.right)
        if not _is_wide(left) and not _is_wide(right):
            self.children(node)
            return node
        op = node.op
        if op in _LOGICAL:
            return A.BinaryOpNode(
                self.take(node.left, BOOL), op, self.take(node.right, BOOL)
            )
        if op in _SHIFTS:
            return self.shift(node, left)
        common = arithmetic_result(left, right)
        if common is None:
            self.refuse(f"'{op}' on a 64-bit integer and a value of unknown type", node)
        if not _is_wide(common):
            # A floating operand: the operation is a floating one.
            sides = [
                (
                    self.take(side, common.with_lanes(known.lanes))
                    if _is_wide(known)
                    else self.visit(side)
                )
                for side, known in ((node.left, left), (node.right, right))
            ]
            return A.BinaryOpNode(sides[0], op, sides[1])
        a, b = self.take(node.left, common), self.take(node.right, common)
        if op in _COMPARISONS:
            return self.comparison(op, a, b, common)
        if op not in _BITWISE and op not in _ARITHMETIC:
            self.refuse(f"'{op}' on 64-bit integers", node)
        folded = self.folded(op, _constant(a), _constant(b), common)
        if folded is not None:
            return folded
        lanes = common.lanes
        if op in _BITWISE:
            if lanes == 1:
                return A.BinaryOpNode(a, op, b)
            return self.helper(_BITWISE_NAMES[op], a, b, lanes=lanes)
        name = _ARITHMETIC[op]
        name = name if op in "+-*" else common.kind + name
        return self.helper(name, a, b, lanes=lanes)

    def folded(self, op, a, b, common):
        if a is None or b is None:
            return None
        if common.kind == "i":
            a, b = _signed(a), _signed(b)
        results = {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "/": lambda: _divide(a, b)[0],
            "%": lambda: _divide(a, b)[1],
            "&": lambda: a & b,
            "|": lambda: a | b,
            "^": lambda: a ^ b,
        }
        return _pair(results[op]())

    def comparison(self, op, a, b, common):
        if op in ("==", "!="):
            result = self.helper("eq", a, b, lanes=common.lanes)
            return result if op == "==" else A.UnaryOpNode("!", result)
        if op in (">", "<="):
            a, b = b, a
        result = self.helper(f"{common.kind}lt", a, b, lanes=common.lanes)
        return result if op in ("<", ">") else A.UnaryOpNode("!", result)

    def shift(self, node, left):
        if left is None:
            self.refuse(
                f"'{node.op}' of a value of unknown type by a 64-bit integer", node
            )
        right = self.scope.infer(node.right)
        words = UINT32.with_lanes(right.lanes if right is not None else 1)
        count = self.take_word(node.right, words)
        if not _is_wide(left):
            return A.BinaryOpNode(self.visit(node.left), node.op, count)
        if left.lanes > 1 and words.lanes == 1:
            count = call(f"uvec{left.lanes}", [count])
        elif left.lanes != words.lanes:
            self.refuse("a 64-bit integer shifted by a vector", node)
        value = self.visit(node.left)
        amount = _literal_value(count)
        if _constant(value) is not None and amount is not None:
            number = _constant(value)
            if node.op == "<<":
                return _pair(number << (amount & 63))
            return _pair(
                (_signed(number) if left.kind == "i" else number) >> (amount & 63)
            )
        return self.helper(
            "shl" if node.op == "<<" else f"{left.kind}shr",
            value,
            count,
            lanes=left.lanes,
        )

    def take_word(self, expr, wanted):
        """``expr`` as a 32-bit integer of ``wanted``'s kind, whatever integer it is."""
        known = self.scope.infer(expr)
        if _is_wide(known):
            return self.take(expr, wanted)
        literal = _literal_value(expr)
        if literal is not None and literal >= 0 and wanted.kind == "u":
            return _uint_literal(literal)
        replacement = self.visit(expr)
        if known == wanted:
            return replacement
        return call(_vector_name(wanted), [replacement])

    def ternary(self, node):
        result = self.scope.infer(node)
        arms = [self.scope.infer(node.true_expr), self.scope.infer(node.false_expr)]
        wide = any(map(_is_wide, arms))
        if wide and result is None:
            self.refuse(
                "a choice between a 64-bit integer and a value of unknown type", node
            )
        set_child(node, "condition", None, self.take(node.condition, BOOL))
        if wide and _is_wide(result) and result.lanes > 1:
            # WGSL's ``select`` does not take a structure.
            sides = (self.take(e, result) for e in (node.true_expr, node.false_expr))
            return self.helper("choose", node.condition, *sides, lanes=result.lanes)
        for field, arm in zip(("true_expr", "false_expr"), arms):
            child = getattr(node, field)
            wanted = result if wide else arm
            set_child(node, field, None, self.take(child, wanted))
        return node

    def cast(self, node):
        wanted = type_from_node(node.target_type)
        known = self.scope.infer(node.expression)
        if not _is_wide(known) and not _is_wide(wanted):
            self.children(node)
            return node
        return self.take(node.expression, wanted)

    def component(self, node):
        """``v.x`` or ``v.zyx`` of a vector of 64-bit integers; any other member as it is."""
        swizzle = isinstance(node, A.SwizzleNode)
        base = node.vector_expr if swizzle else node.object_expr
        known = self.scope.infer(base)
        if not _is_wide(known) or known.lanes == 1:
            self.children(node)
            return node
        lanes = _component(node.components if swizzle else node.member)
        if lanes is None:
            self.refuse("a method call with a 64-bit integer", node)
        value = self.visit(base)
        if len(lanes) == 1:
            return self.lane(value, lanes)
        return self.helper("swizzle", value, lanes=known.lanes, components=(lanes,))

    @staticmethod
    def lane(value, lane):
        """One pair of a vector of them; of a vector that is built in place, the argument that becomes the pair."""
        if call_name(value) in _BUILT_VECTORS and lane in LANES:
            position = LANES.index(lane)
            others = [a for i, a in enumerate(value.arguments) if i != position]
            if all(map(is_pure, others)):
                return value.arguments[position]
        return A.MemberAccessNode(value, lane)

    def index(self, node):
        known = self.scope.infer(node.array_expr)
        if _is_wide(known) and known.lanes > 1:
            value = self.visit(node.array_expr)
            position = _literal_value(node.index_expr)
            if position is not None and 0 <= position < known.lanes:
                return self.lane(value, LANES[position])
            position = self.take_word(node.index_expr, UINT32)
            return self.helper("at", value, position, lanes=known.lanes)
        set_child(node, "array_expr", None, self.visit(node.array_expr))
        set_child(node, "index_expr", None, self.index_value(node.index_expr))
        return node

    def index_value(self, expr):
        known = self.scope.infer(expr)
        if _is_wide(known):
            return self.take(expr, INT32 if known.kind == "i" else UINT32)
        return self.visit(expr)

    # Calls ------------------------------------------------------------------------------------------------------
    def constructor(self, node):
        name = getattr(node.constructor_type, "name", None)
        if name in self.scope.structs and not node.named_arguments:
            node.arguments[:] = self.members(name, node.arguments)
            return node
        self.children(node)
        return node

    def members(self, name, arguments):
        types = list(self.scope.structs[name].values())
        result = []
        for position, argument in enumerate(arguments):
            declared = types[position] if position < len(types) else None
            if isinstance(argument, A.ArrayLiteralNode):
                self.elements(argument, declared)
                result.append(argument)
            else:
                result.append(self.take(argument, type_from_node(declared)))
        return result

    def function_call(self, node):
        name = call_name(node)
        arguments = list(node.arguments or [])
        types = [self.scope.infer(argument) for argument in arguments]
        if name in self.functions:
            return self.program_call(node, name, arguments)
        texel = wide_texel_call(self, node, f"{STRUCTURE}4", _pair, _UNSIGNED)
        if texel is not None:
            return texel
        if name in _LIBRARY:
            operand, _result, helper = _LIBRARY[name]
            return self.helper(
                helper, *(self.take(item, operand) for item in arguments)
            )
        result = type_from_name(name)
        if _is_wide(result) or (result is not None and any(map(_is_wide, types))):
            return self.conversion(node, result, arguments, types)
        if name in self.scope.structs:
            return self.with_arguments(node, self.members(name, arguments))
        if name in _BUFFER_CALLS:
            return self.buffer_call(node, name, arguments)
        if name in _SAME_BITS and len(arguments) == 1:
            value = self.visit(arguments[0])
            return value if name == "packUint2x32" else call("uvec2", [value])
        if name in _BACK_TO_BITS and len(arguments) == 1:
            value = self.visit(arguments[0])
            return value if name == "unpackUint2x32" else call("ivec2", [value])
        if name.startswith("as_type<") and len(arguments) == 1:
            result = type_from_name(name[len("as_type<") : -1])
            if (value := self.same_bytes(result, types[0], arguments[0])) is not None:
                return value
        if any(map(_is_wide, types)):
            return self.builtin(node, name, arguments, types)
        self.children(node)
        return node

    def same_bytes(self, result, known, argument):
        """``as_type`` between a 64-bit integer and two 32-bit ones, or two 64-bit integers; else ``None``."""
        if result is None or known is None:
            return None
        if _is_wide(result) and _is_wide(known) and result.lanes == known.lanes:
            return self.visit(argument)
        wide, words = (known, result) if _is_wide(known) else (result, known)
        if not (_is_wide(wide) and wide.lanes == 1):
            return None
        if words.kind not in "iu" or words.bits != 32 or words.lanes != 2:
            return None
        # The pair is a ``uvec2``.
        value = self.visit(argument)
        if words.kind == "u":
            return value
        return call("ivec2" if words is result else "uvec2", [value])

    @staticmethod
    def with_arguments(node, arguments):
        node.arguments = arguments
        node.args = arguments
        return node

    def conversion(self, node, result, arguments, types):
        """``ulong(x)``, ``uint(x)`` or ``uvec3(x, y, z)`` where a 64-bit integer goes in or out."""
        if _is_wide(result):
            if len(arguments) == 1:
                return self.take(arguments[0], result)
            return self.built(node, result, arguments, types)
        if len(arguments) == 1:
            return self.take(arguments[0], result)
        return self.with_arguments(
            node,
            [
                (
                    self.take(argument, result.with_lanes(known.lanes))
                    if _is_wide(known)
                    else self.visit(argument)
                )
                for argument, known in zip(arguments, types)
            ],
        )

    def built(self, node, result, arguments, types):
        """``ulong4(a, b.xy, c)``: the pair of each lane."""
        lanes = []
        for argument, known in zip(arguments, types):
            if known is None or (known.lanes > 1 and not is_pure(argument)):
                self.refuse(f"'{call_name(node)}' with this argument", node)
            value = self.take(argument, result.with_lanes(known.lanes))
            if known.lanes == 1:
                lanes.append(value)
            else:
                lanes += [
                    A.MemberAccessNode(clone(value), lane)
                    for lane in LANES[: known.lanes]
                ]
        if len(lanes) != result.lanes:
            self.refuse(f"'{call_name(node)}' with {len(lanes)} components", node)
        if result.lanes == 3:
            lanes.append(_pair(0))
        return call(f"{STRUCTURE}{result.lanes}", lanes)

    def buffer_call(self, node, name, arguments):
        index, stored = _BUFFER_CALLS[name]
        element = element_type_node(self.scope.node_type(arguments[0]))
        for position, argument in enumerate(arguments):
            if position == index:
                arguments[position] = self.index_value(argument)
            elif position == stored:
                arguments[position] = self.take(argument, type_from_node(element))
            else:
                arguments[position] = self.visit(argument)
        return self.with_arguments(node, arguments)

    def program_call(self, node, name, arguments):
        types = [self.scope.infer(argument) for argument in arguments]
        callee = self.callee(name, types, node)
        for position, argument in enumerate(arguments):
            declared = None
            if callee is not None and position < len(callee.parameters or []):
                parameter = callee.parameters[position]
                declared = _parameter_type(parameter)
                writes = set(getattr(parameter, "qualifiers", None) or []) & {
                    "out",
                    "inout",
                }
                if writes or isinstance(declared, (A.ReferenceType, A.PointerType)):
                    arguments[position] = self.visit(argument)
                    continue
            arguments[position] = self.take(argument, type_from_node(declared))
        return self.with_arguments(node, arguments)

    def callee(self, name, types, node):
        candidates = [
            function
            for function in self.functions[name]
            if len(function.parameters or []) == len(types)
        ]
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        signatures = [
            [type_from_node(_parameter_type(p)) for p in function.parameters]
            for function in candidates
        ]
        if not any(_is_wide(t) for t in [*types, *sum(signatures, [])]):
            return None
        exact = [
            c for c, signature in zip(candidates, signatures) if signature == types
        ]
        if len(exact) != 1:
            self.refuse(f"the call of overloaded '{name}' with a 64-bit integer", node)
        return exact[0]

    def builtin(self, node, name, arguments, types):
        if name.startswith(_ATOMIC_PREFIXES):
            self.refuse(f"the 64-bit atomic '{name}'", node)
        if not name:
            self.refuse("a method call with a 64-bit integer", node)
        count = len(arguments)
        if name in ("min", "max", "clamp") and count == (3 if name == "clamp" else 2):
            common = types[0]
            for known in types[1:]:
                common = arithmetic_result(common, known)
            if _is_wide(common):
                lanes = common.lanes
                values = [self.take(argument, common) for argument in arguments]
                if name != "clamp":
                    return self.helper(common.kind + name, *values, lanes=lanes)
                low = self.helper(f"{common.kind}max", *values[:2], lanes=lanes)
                return self.helper(f"{common.kind}min", low, values[2], lanes=lanes)
        if name in ("mix", "select") and count == 3 and types[2] is not None:
            common = arithmetic_result(types[0], types[1])
            if _is_wide(common) and types[2].kind == "b":
                first, second = (
                    self.take(argument, common) for argument in arguments[:2]
                )
                condition = self.visit(arguments[2])
                if common.lanes == 1:
                    return A.TernaryOpNode(condition, second, first)
                if types[2].lanes == 1:
                    condition = call(f"bvec{common.lanes}", [condition])
                return self.helper("pick", first, second, condition, lanes=common.lanes)
        if count == 1:
            lanes, signed = types[0].lanes, types[0].kind == "i"
            if name == "abs":
                value = self.visit(arguments[0])
                return self.helper("iabs", value, lanes=lanes) if signed else value
            if name in ("bitCount", "countbits", "popcount"):
                ones = self.helper("ones", self.visit(arguments[0]), lanes=lanes)
                return call(_vector_name(INT32.with_lanes(lanes)), [ones])
            if name == "findLSB" or (name == "findMSB" and not signed):
                value = self.visit(arguments[0])
                return self.helper(_BIT_POSITIONS[name], value, lanes=lanes)
            if name in ("bitfieldReverse", "reversebits"):
                return self.helper("reversed", self.visit(arguments[0]), lanes=lanes)
        return self.refuse(f"'{name}' on a 64-bit integer", node)


def _parameter_type(parameter):
    declared = getattr(parameter, "param_type", None)
    return declared if declared is not None else getattr(parameter, "var_type", None)


def _mentions(program):
    """Whether ``program`` has 64-bit integers."""
    pending = []
    for node in program.walk():
        for field in (*_TYPE_FIELDS, "literal_type"):
            declared = getattr(node, field, None)
            if declared is not None:
                pending.append(declared)
        if isinstance(node, A.FunctionCallNode):
            pending.append(call_name(node))
    seen = set()
    while pending:
        node = pending.pop()
        if isinstance(node, A.TypeNode):
            if id(node) in seen:
                continue
            seen.add(id(node))
            pending.extend(getattr(node, field, None) for field in _NESTED_TYPES)
            pending.extend(getattr(node, "generic_args", None) or [])
            known = type_from_node(node)
        else:
            known = type_from_name(node) if isinstance(node, str) else None
        if _is_wide(known):
            return True
    return False


def _renamed(program, names) -> None:
    for node in _nodes(program):
        name = getattr(node, "name", None)
        if isinstance(name, str) and name in names:
            node.name = names[name]


def legalize_wide_integers(program, target) -> bool:
    """Write the 64-bit integers of ``program`` as pairs of 32-bit words; return whether it had any."""
    if target not in WIDE_TARGETS or not isinstance(program, A.ShaderNode):
        return False
    # A structure of the program may have the name of a 64-bit type, such as ``long2``. It is another type.
    hidden = {
        struct.name: f"cgl_struct_{struct.name}"
        for struct in iter_structs(program)
        if _is_wide(type_from_name(struct.name))
    }
    if hidden:
        _renamed(program, hidden)
    found = _mentions(program)
    if found:
        for function in iter_functions(program):
            if getattr(function, "body", None) is not None:
                separate_shared_nodes(function.body)
        # The GLSL generators declare aliases themselves, but the scope and the layouts below know only the types.
        resolve_type_aliases(program, target, keep=False)
        places = placed_words(program)
        WideLegalizer(program, target).run()
        moved = keep_places(program, places)
        if moved is not None:
            raise WideIntegerUnsupportedError(
                target,
                f"'{moved.name}', whose 64-bit integers HLSL aligns to 8 bytes and the pairs of words to 4",
                getattr(moved, "source_location", None),
            )
    if hidden:
        _renamed(program, {new: old for old, new in hidden.items()})
    return found
