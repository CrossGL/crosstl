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
of them as members of a structure in a buffer, whose alignment WGSL cannot give them, a buffer whose pairs would not keep the bytes
that HLSL gives the integers (:mod:`.wide_integer_places`), and a call or an operand whose type is not known.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from . import wide_integer_helpers as H
from .converted_reference_arguments import copy_vector_parts
from .declared_types import _nodes
from .function_name_collisions import rename_functions, user_function_names
from .hub_types import (
    BOOL,
    FLOAT32,
    INT32,
    UINT32,
    HubType,
    arithmetic_result,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_name,
    type_from_node,
)
from .rewrite import (
    call,
    child_slots,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    separate_shared_nodes,
    set_child,
)
from .scoped_walk import parameter_type
from .type_aliases import resolve_type_aliases
from .type_legalizer import (
    BUFFER_CALLS,
    LegalizedScope,
    TypeLegalizer,
    mentions,
    nested_type,
)
from .wide_integer_places import (
    interface_structures,
    keep_places,
    placed_words,
)
from .wide_integer_vectors import LANES, SLOT, STRUCTURE
from .wide_texels import wide_texel_call
from .wide_vector_places import pad_wide_vectors

__all__ = ["WideIntegerUnsupportedError", "legalize_wide_integers"]

WIDE_TARGETS = {
    "gles": "GLSL ES 3.20 has no 64-bit integer type (section 4.1)",
    "webgl": "GLSL ES 3.00 has no 64-bit integer type (section 4.1)",
    "wgsl": "WGSL has no 64-bit integer type (WGSL section 6.2.3)",
}

_BUILT_VECTORS = frozenset(f"{STRUCTURE}{lanes}" for lanes in (2, 3, 4))
_MASK = (1 << 64) - 1
_SIGNED, _UNSIGNED = HubType("i", 64), HubType("u", 64)

_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})
_ARITHMETIC = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "rem"}
_BITWISE_NAMES = {"&": "and", "|": "or", "^": "xor"}
_BITWISE = frozenset(_BITWISE_NAMES)
_SHIFTS = frozenset({"<<", ">>"})
_LOGICAL = frozenset({"&&", "||", "^^"})
_STEPS = {"++": "+", "--": "-"}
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
    elements = isinstance(node, A.ArrayType) or getattr(node, "generic_args", None)
    return nested_type(node, _paired_element if elements else _paired)


def _is_slot(node):
    """Whether an array or a buffer keeps its elements of type ``node`` in structures of four pairs."""
    if not isinstance(node, A.TypeNode) or isinstance(node, A.ArrayType):
        return False
    value = type_from_node(node)
    return _is_wide(value) and value.lanes == 3


def _paired_element(node):
    return A.NamedType(SLOT) if _is_slot(node) else _paired(node)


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


# The structures for vectors, in the order of their declarations.
_STRUCTURES = (2, 3, SLOT, 4)


def _structure_name(size):
    return size if size == SLOT else f"{STRUCTURE}{size}"


def _slot(value):
    """The array element that holds the vector ``value``."""
    return call(SLOT, [value, _pair(0)])


def _uint_literal(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _pair(value):
    value &= _MASK
    result = call(
        "uvec2", [_uint_literal(value & 0xFFFFFFFF), _uint_literal(value >> 32)]
    )
    result.annotations["cgl_wide"] = value
    return result


def _has_unsigned_literal(expr):
    """Whether an operand of ``expr`` is an unsigned literal, which makes ``-1u`` and ``3u - 5u`` positive."""
    types = [getattr(node, "literal_type", None) for node in iter_subtree_nodes(expr)]
    return any(
        value is not None and value.kind == "u" for value in map(type_from_node, types)
    )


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
        if max(abs(left), abs(right), abs(value)) >= 1 << 31:
            return None
        return None if value < 0 and _has_unsigned_literal(expr) else value
    if isinstance(expr, A.UnaryOpNode) and expr.op == "-":
        value = _literal_value(expr.operand)
        return None if value is None or _has_unsigned_literal(expr) else -value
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


class _WideScope(LegalizedScope):
    """Expression types that know the functions on 64-bit integers."""

    def _infer_call(self, expr):
        name = call_name(expr)
        if name not in self.functions:
            if name in _LIBRARY:
                return _LIBRARY[name][1]
            if name in _INT_RESULTS and len(expr.arguments or []) == 1:
                operand = self.infer(expr.arguments[0])
                return INT32.with_lanes(operand.lanes) if operand else None
        return super()._infer_call(expr)


class WideLegalizer(TypeLegalizer):
    """Rewrites the 64-bit integers of one program."""

    scope_type = _WideScope
    noun = "64-bit integer"

    def __init__(self, program, target, paddings):
        super().__init__(program, target)
        self.paddings = paddings

    def replaces(self, value):
        return _is_wide(value)

    def replaced(self, node):
        return _paired(node)

    def spelling(self, value):
        return "int64" if value.kind == "i" else "uint64"

    def refuse(self, what, node=None):
        raise WideIntegerUnsupportedError(
            self.target, what, getattr(node, "source_location", None)
        )

    def known_value(self, expr):
        return _constant(expr)

    def constant(self, value):
        return _pair(value)

    def from_literal(self, expr, wanted):
        value = _literal_value(expr)
        return None if value is None else self.splat(_pair(value), wanted.lanes)

    def computes(self, name):
        return name.startswith(H.PREFIX) and not name.startswith((STRUCTURE, SLOT))

    def helper(self, name, *arguments, lanes=1, components=()):
        if lanes == 1:
            self.required.add(name)
            return call(H.PREFIX + name, list(arguments))
        key = (name, lanes, *components)
        self.required.add(key)
        return call(H.PREFIX + "_".join(str(part) for part in key), list(arguments))

    # The program ------------------------------------------------------------------------------------------------
    def run(self):
        self.rewrite_program()
        self.refuse_equal_signatures()
        self.retype()
        self.program.functions[0:0] = [
            H.helper_function(name) for name in H.closure(self.required)
        ]
        self.declare_vectors()

    def declare_vectors(self):
        """Declare the structure of each vector size the rewritten program names."""
        names = set()
        for node in self.program.walk():
            name = getattr(node, "name", None)
            if isinstance(node, A.FunctionCallNode):
                name = call_name(node)
            if isinstance(name, str):
                names.add(name)
        if SLOT in names:
            names.add(f"{STRUCTURE}3")
        used = [size for size in _STRUCTURES if _structure_name(size) in names]
        self.program.structs[0:0] = [H.vector_structure(size) for size in used]

    def refuse_equal_signatures(self):
        """``f(long)`` and ``f(ulong)`` have one signature once both take a pair."""
        for name, overloads in self.functions.items():
            seen = {}
            for function in overloads:
                types = [parameter_type(p) for p in function.parameters or []]
                key = repr([_paired(node) or node for node in types])
                if key in seen and seen[key] != repr(types):
                    self.refuse(
                        f"overloads of '{name}' that differ in the sign of a 64-bit integer",
                        function,
                    )
                seen[key] = repr(types)

    def assignment(self, node):
        """``v.zw = x`` and ``v[i] = x`` set members of a structure, so a helper makes the whole vector."""
        target = node.target
        if isinstance(target, A.ArrayAccessNode):
            known = self.scope.infer(target.array_expr)
            if _is_wide(known) and known.lanes > 1:
                if _literal_value(target.index_expr) is None:
                    return self.lanes_assignment(node, target.array_expr, known, None)
            return super().assignment(node)
        swizzle = isinstance(target, A.SwizzleNode)
        if swizzle or isinstance(target, A.MemberAccessNode):
            base = target.vector_expr if swizzle else target.object_expr
            known = self.scope.infer(base)
            if _is_wide(known) and known.lanes > 1:
                lanes = _component(target.components if swizzle else target.member)
                if lanes is not None and len(lanes) > 1:
                    return self.lanes_assignment(node, base, known, lanes)
        return super().assignment(node)

    def lanes_assignment(self, node, base, known, lanes):
        """The store of ``lanes`` of the vector ``base``, or of the one that an index picks."""
        update = node.operator != "="
        if not is_pure(base) or (update and not is_pure(node.target)):
            self.refuse(
                "a store to components of a vector of 64-bit integers whose address has side effects",
                node,
            )
        value = node.value
        if update:
            value = A.BinaryOpNode(clone(node.target), node.operator[:-1], value)
        value = self.take(value, known.with_lanes(len(lanes) if lanes else 1))
        size = {"lanes": known.lanes}
        if lanes:
            old = self.visit(clone(base))
            whole = self.helper("put", old, value, components=(lanes,), **size)
        else:
            position = self.take_word(node.target.index_expr, UINT32)
            whole = self.helper("set", self.visit(clone(base)), position, value, **size)
        replacement = A.AssignmentNode(self.visit(base), whole)
        replacement.source_location = node.source_location
        return replacement

    # Expressions ------------------------------------------------------------------------------------------------
    def splat(self, expr, lanes):
        if lanes == 1:
            return expr
        value = _constant(expr)
        if value is None:
            return self.helper("splat", expr, lanes=lanes)
        # A structure of constants is a constant, which a call of a helper is not.
        return call(f"{STRUCTURE}{lanes}", [_pair(value) for _ in range(lanes)])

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
        if node.op == "&" and self.target != "wgsl":
            # The GLSL generator reads and writes the variable where the pointer to it is used.
            set_child(node, "operand", None, self.visit(node.operand))
            return node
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

    def offsets(self, node):
        """Rewrite ``pointer + n``, whose offset is an index like that of ``pointer[n]``; whether ``node`` is one."""
        for place, offset in (("left", "right"), ("right", "left")):
            declared = self.scope.node_type(getattr(node, place))
            if declared is None or element_type_node(declared) is None:
                continue
            set_child(node, place, None, self.visit(getattr(node, place)))
            set_child(node, offset, None, self.index_value(getattr(node, offset)))
            return True
        return False

    def binary(self, node):
        left, right = self.scope.infer(node.left), self.scope.infer(node.right)
        if not _is_wide(left) and not _is_wide(right):
            self.children(node)
            return node
        op = node.op
        if op in ("+", "-") and None in (left, right) and self.offsets(node):
            return node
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
        slot = _is_slot(element_type_node(self.scope.node_type(node.array_expr)))
        set_child(node, "array_expr", None, self.visit(node.array_expr))
        set_child(node, "index_expr", None, self.index_value(node.index_expr))
        return A.MemberAccessNode(node, "value") if slot else node

    def elements(self, literal, declared):
        name = getattr(declared, "name", None)
        if name in self.paddings and isinstance(literal.elements, list):
            self.paddings[name].fill(literal.elements)
        super().elements(literal, declared)
        if isinstance(declared, A.ArrayType) and _is_slot(declared.element_type):
            for slot in list(child_slots(literal)):
                set_child(literal, *slot, _slot(get_child(literal, *slot)))

    def buffer_call(self, node, name, arguments):
        held = element_type_node(self.scope.node_type(arguments[0]))
        node = super().buffer_call(node, name, arguments)
        if not _is_slot(held):
            return node
        stored = BUFFER_CALLS[name][1]
        if stored is None:
            return A.MemberAccessNode(node, "value")
        arguments[stored] = _slot(arguments[stored])
        return self.with_arguments(node, arguments)

    def index_value(self, expr):
        known = self.scope.infer(expr)
        if _is_wide(known):
            return self.take(expr, INT32 if known.kind == "i" else UINT32)
        return self.visit(expr)

    # Calls ------------------------------------------------------------------------------------------------------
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
        if name in BUFFER_CALLS:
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
        return call(f"{STRUCTURE}{result.lanes}", lanes)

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


def _renamed(program, names) -> None:
    for node in _nodes(program):
        name = getattr(node, "name", None)
        if isinstance(name, str) and name in names:
            node.name = names[name]


def _is_vector(node):
    """Whether the member type ``node`` is a vector of 64-bit integers, or an array of them."""
    while isinstance(node, A.ArrayType):
        node = node.element_type
    value = type_from_node(node) if node is not None else None
    return _is_wide(value) and value.lanes > 1


def _pad_vectors(program, target):
    """Keep the places of vectors in buffers; the target has no form for one that passes between stages."""

    def refuse(what, node):
        raise WideIntegerUnsupportedError(
            target, what, getattr(node, "source_location", None)
        )

    declared = {_structure_name(size): H.vector_structure(size) for size in _STRUCTURES}
    paddings, reached = pad_wide_vectors(program, _paired, declared, _is_vector, refuse)
    fixed = interface_structures(program) - reached
    for struct in iter_structs(program):
        for member in getattr(struct, "members", None) or []:
            if struct.name in fixed and _is_vector(
                getattr(member, "member_type", None)
            ):
                refuse(
                    f"the member '{member.name}', a vector of 64-bit integers that stages pass on",
                    member,
                )
    return paddings


# The built-ins that the helpers call.
_CALLED = frozenset(
    "abs bitCount bitfieldReverse findLSB findMSB roundEven trunc".split()
)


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
    found = mentions(program, _is_wide)
    if found:
        hiding = {
            name
            for name in user_function_names(program)
            if name in _CALLED
            or name.startswith(H.PREFIX)
            or type_from_name(name) is not None
        }
        rename_functions(program, hiding, by_arity=True)
        for function in iter_functions(program):
            if getattr(function, "body", None) is not None:
                separate_shared_nodes(function.body)
        # The GLSL generators declare aliases themselves, but the scope and the layouts below know only the types.
        resolve_type_aliases(program, target, keep=False)
        copy_vector_parts(program, _is_wide)
        places = placed_words(program)
        paddings = _pad_vectors(program, target)
        WideLegalizer(program, target, paddings).run()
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
