"""Expressions of the OpenCL C emitter: each renders to its OpenCL C text and its :class:`~.opencl_types.CLType`.

OpenCL C keeps C's arithmetic (OpenCL C 3.0 section 6.5): scalars of a narrower type than ``int`` promote to
``int`` before an operation, so the result of an 8- or 16-bit operation is converted back to its CrossGL type; a
vector operand never converts implicitly to another vector type, so a scalar operand of another type is converted
to the vector's element type first; and a comparison of two vectors gives integer lanes, as CrossGL's does. Where a
program needs one truth value, ``==`` and ``!=`` on vectors are reduced with ``all`` and ``any``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .. import ast as A
from ..float_limit_constants import FLOAT_LIMIT_CONSTANTS
from ..semantics.hub_types import type_from_name
from ..semantics.opencl_intrinsics import ENQUEUE_CONSTANTS
from ..semantics.rewrite import is_pure
from ..standard_constants import standard_math_constant
from .buffer_length_arguments import BUFFER_DIMENSIONS
from .generic_pointer_spaces import is_null_pointer
from .opencl_builtins import (
    SUBGROUP_MASKS,
    WORK_ITEM_VALUES,
    common_type,
    convert,
    lower_builtin_call,
    mask,
    work_item_read,
)
from .opencl_conversions import CONVERSION_PREFIXES, explicit_conversion
from .opencl_device_memory import opencl_device_memory_call
from .opencl_layouts import flat_element, pack, slot_element, unpack
from .opencl_matrices import matrix_from_name
from .opencl_refusals import refuse
from .opencl_types import (
    BOOL,
    CLK_EVENT,
    FLOAT,
    NULL,
    QUEUE,
    RESERVE_ID,
    SIZE_T,
    UINT,
    CLType,
    convert_type,
    declaration,
    lane,
    spell,
    value,
)

__all__ = ["Symbol", "OpenCLExpressionMixin"]

_SWIZZLE_SETS = ("xyzw", "rgba", "stpq")
_ARITHMETIC = {"+", "-", "*", "/", "%"}
_BITWISE = {"&", "|", "^"}
_SHIFTS = {"<<", ">>"}
_INT = value("i", 32)
_RELATIONAL = {"<", ">", "<=", ">="}
_EQUALITY = {"==", "!="}
# The operators on pointers, for which an array stands for the address of its first element.
_ON_POINTERS = {"+", "-"} | _RELATIONAL | _EQUALITY
_LOGICAL = {"&&": "&&", "||": "||", "and": "&&", "or": "||"}


@dataclass(frozen=True)
class Symbol:
    """A name in scope: how a read spells it, its type, the address space it lives in and what declared it."""

    text: str
    type: CLType
    space: str = ""
    kind: str = "local"


def _float_literal(text: str, t: CLType) -> str:
    body = text.rstrip("fFhHlL")
    if not any(c in body for c in ".eE") and not body.lower().startswith("0x"):
        body = f"{body}.0"
    if body.startswith("."):
        body = f"0{body}"
    if t.value.bits == 64:
        return body
    if t.value.bits == 16:
        return f"((half){body}f)"
    return f"{body}f"


class OpenCLExpressionMixin:
    """Renders CrossGL expressions as OpenCL C."""

    # Scopes -------------------------------------------------------------------------------------------------------
    def push_scope(self):
        self.scopes.append({})

    def pop_scope(self):
        self.scopes.pop()

    def declare(self, name, symbol):
        if name in self.scopes[-1]:
            refuse(f"declaration: '{name}' is declared twice in one scope")
        self.scopes[-1][name] = symbol

    def declare_symbol(self, name, text, t, space):
        self.declare(name, Symbol(text, t, space))

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    # Entry points -------------------------------------------------------------------------------------------------
    def expression(self, node):
        """The OpenCL C text and type of the CrossGL expression ``node``."""
        handler = getattr(self, f"_expr_{type(node).__name__}", None)
        if handler is None:
            refuse(f"expression: {type(node).__name__} has no OpenCL C lowering")
        return handler(node)

    def typed(self, node, target):
        """``node`` rendered and converted to ``target``."""
        if isinstance(node, A.FunctionCallNode) and _call_name(node).endswith("]"):
            refuse(
                "expression: an array value is only allowed as a declaration's initializer"
            )
        if target.kind == "pointer":
            return self.pointer_as(node, target)
        if target.packed:
            return pack(self.typed(node, replace(target, packed=False)), target)
        if isinstance(node, A.ArrayLiteralNode):
            return self._braced_value(node, target)
        if target == BOOL:
            return self.truth(node)
        text, source = self.expression(node)
        composite = ("struct", "array", "matrix")
        if target.kind in composite or source.kind in composite:
            if source != target:
                refuse(
                    f"expression: a {source.kind} value where a {target.kind} is expected"
                )
            return text
        return convert(text, source, target)

    def lvalue(self, node, qualifiers=None):
        """The text, type and address space of an assignable expression."""
        if isinstance(node, A.IdentifierNode):
            symbol = self.lookup(node.name)
            if symbol is None:
                refuse(f"assignment: '{node.name}' is not a variable")
            if symbol.type.kind == "pipe":
                refuse("assignment: OpenCL pipes are not assignable")
            if symbol.kind in ("uniform", "constant"):
                refuse(f"assignment: '{node.name}' is read-only")
            return symbol.text, symbol.type, symbol.space
        if isinstance(node, A.ArrayAccessNode):
            base, base_type, space = self.lvalue(node.array_expr, qualifiers)
            index = self._index(node.index_expr)
            if base_type.kind == "pointer":
                self.reach_pointer(base_type, qualifiers, "the buffer is read-only")
                space = base_type.space
            if base_type.kind == "matrix":
                return f"{base}.c[{index}]", base_type.element, space
            if base_type.packed:
                scalar = base_type.scalar()
                return (
                    f"(({f'{space} '.lstrip()}{spell(scalar)}*)&{base})[{index}]",
                    scalar,
                    space,
                )
            return f"{base}[{index}]", self._element(base_type), space
        if isinstance(node, A.MemberAccessNode):
            base, base_type, space = self.lvalue(node.object_expr, qualifiers)
            if base_type.kind == "struct":
                member, member_type = self.struct_member(base_type.name, node.member)
                return f"{base}.{member}", member_type, space
            if base_type.is_vector:
                components = self._swizzle(node.member, base_type.lanes)
                if base_type.packed and len(components) > 1:
                    refuse(
                        "assignment: a swizzle of a packed vector has no address of its own"
                    )
                if len(set(components)) != len(components):
                    refuse(
                        "assignment: a swizzle that repeats a component is not assignable"
                    )
                return (
                    f"{base}.{components}",
                    (
                        base_type.with_lanes(len(components))
                        if len(components) > 1
                        else base_type.scalar()
                    ),
                    space,
                )
            refuse(f"assignment: '.{node.member}' of a {base_type.kind} value")
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            text, t, pointer = self.dereference(node.operand)
            self.reach_pointer(pointer, qualifiers, "the pointer's memory is read-only")
            return text, t, pointer.space
        if isinstance(node, A.PointerAccessNode):
            return self.lvalue(
                A.MemberAccessNode(A.UnaryOpNode("*", node.pointer_expr), node.member),
                qualifiers,
            )
        refuse(f"assignment: a {type(node).__name__} is not assignable")

    # Leaves -------------------------------------------------------------------------------------------------------
    def _expr_LiteralNode(self, node):
        literal_type = getattr(node, "literal_type", None)
        t = (
            convert_type(literal_type, self.structs, self.constant_values)
            if literal_type is not None
            else None
        )
        raw = node.value
        if isinstance(raw, bool) or str(raw) in ("True", "False", "true", "false"):
            return ("true" if str(raw).lower() == "true" else "false"), BOOL
        text = str(raw)
        if t is None or not t.is_value:
            refuse(f"literal: {text!r} has no type")
        if t.is_float:
            self.note_type(t)
            return _float_literal(text, t), t
        if t.is_bool:
            return text, t
        digits = text.rstrip("uUlL")
        if t.value.kind == "u":
            suffix = "UL" if t.value.bits == 64 else "u"
        else:
            suffix = "L" if t.value.bits == 64 else ""
        if t.value.bits < 32:
            return f"(({spell(t)}){digits})", t
        return f"{digits}{suffix}", t

    def _expr_IdentifierNode(self, node):
        name = node.name
        symbol = self.lookup(name)
        if symbol is not None:
            return unpack(symbol.text, symbol.type)
        if name in ENQUEUE_CONSTANTS:
            if name == "CLK_NULL_QUEUE":
                return name, QUEUE
            if name == "CLK_NULL_EVENT":
                return name, CLK_EVENT
            return name, _INT
        if name == "CLK_NULL_RESERVE_ID":
            return name, RESERVE_ID
        builtin = self.work_item_builtin(name)
        if builtin is not None:
            return self.work_item(builtin, None)
        enumerator = self.enumerator(name)
        if enumerator is not None:
            return enumerator
        if name in FLOAT_LIMIT_CONSTANTS:
            # OpenCL C 3.0 section 6.15.2 defines the macros of the same names.
            return name, FLOAT
        constant = standard_math_constant(name)
        if constant is not None and constant.scalar_type == "float":
            return f"{constant.decimal}f", FLOAT
        if is_null_pointer(node):
            return "NULL", NULL
        if name in FLOAT_LIMIT_CONSTANTS:
            # OpenCL C 3.0 section 6.15.2 has the macros CrossGL took the names from.
            return name, FLOAT
        refuse(f"identifier: '{node.name}' is not declared for OpenCL C")

    def work_item_builtin(self, name):
        """The work-item built-in an undeclared ``name`` reads, itself or through a stage input, or None."""
        if name in self.work_item_aliases:
            return self.work_item_aliases[name]
        return name if name in WORK_ITEM_VALUES else None

    def work_item(self, name, components):
        if not self.in_compute:
            refuse(f"built-in: {name} outside a compute stage")
        self.note_work_item(name)
        return work_item_read(name, components, self.workgroup_size)

    # Operators ----------------------------------------------------------------------------------------------------
    def _expr_BinaryOpNode(self, node):
        op = node.operator
        left, lt = self.expression(node.left)
        right, rt = self.expression(node.right)
        if (
            op in _EQUALITY
            and QUEUE in (lt, rt)
            and (lt == rt or is_null_pointer(node.left) or is_null_pointer(node.right))
        ):
            return f"({left} {op} {right})", BOOL
        if op in _ON_POINTERS and "array" in (lt.kind, rt.kind):
            # An array operand is the address of its first element (C99 6.3.2.1).
            left, lt = self.array_as_pointer(node.left, left, lt)
            right, rt = self.array_as_pointer(node.right, right, rt)
        if op in _LOGICAL and lt.is_vector and lt == rt and lt.is_bool:
            return f"({left} {_LOGICAL[op]} {right})", lt
        if op in _LOGICAL:
            return (
                f"({self.truth(node.left)} {_LOGICAL[op]} {self.truth(node.right)})",
                BOOL,
            )
        if "matrix" in (lt.kind, rt.kind):
            return self.matrix_binary(op, left, lt, right, rt)
        if {"pointer", "null"} & {lt.kind, rt.kind}:
            return self.pointer_arithmetic(op, left, lt, right, rt)
        if not (lt.is_value and rt.is_value):
            refuse(f"operator: {op} on {lt.kind} and {rt.kind} operands")
        if op in _RELATIONAL | _EQUALITY:
            t = common_type([lt, rt])
            text = f"({convert(left, lt, t)} {op} {convert(right, rt, t)})"
            return (mask(text, t) if t.is_vector else text), BOOL.with_lanes(t.lanes)
        if op in _SHIFTS or (op in _ARITHMETIC and lt.is_bool and rt.is_bool):
            # A scalar truth value takes part in arithmetic as the int 0 or 1.
            if lt.is_bool and lt.is_scalar:
                left, lt = convert(left, lt, _INT), _INT
            if rt.is_bool and rt.is_scalar:
                right, rt = convert(right, rt, _INT), _INT
        if op in _SHIFTS:
            if not (lt.is_integer and rt.is_integer):
                refuse(f"operator: {op} takes integer operands")
            if lt.is_scalar and rt.is_vector:
                refuse(f"operator: {op} of a scalar by a vector")
            count = convert(right, rt, lt if rt.is_vector else lt.scalar())
            return self._narrow(f"({left} {op} {count})", lt), lt
        if op in _ARITHMETIC | _BITWISE:
            t = common_type([lt, rt])
            if t.is_bool:
                if op not in _BITWISE:
                    refuse(f"operator: {op} on bool operands")
                if t.is_vector:
                    return f"({convert(left, lt, t)} {op} {convert(right, rt, t)})", t
                return f"(({left} {op} {right}) != 0)", BOOL
            if op in _BITWISE and not t.is_integer:
                refuse(f"operator: {op} takes integer operands")
            a = convert(left, lt, t if lt.is_vector or t.is_scalar else t.scalar())
            b = convert(right, rt, t if rt.is_vector or t.is_scalar else t.scalar())
            if op == "%" and t.is_float:
                return f"fmod({convert(left, lt, t)}, {convert(right, rt, t)})", t
            if t.is_float:
                self.note_type(t)
            return self._narrow(f"({a} {op} {b})", t), t
        refuse(f"operator: {op} has no OpenCL C lowering")

    def _narrow(self, text, t):
        """A scalar result narrower than ``int`` converted back from C's promoted ``int``."""
        if t.is_scalar and t.is_integer and t.value.bits < 32:
            return f"(({spell(t)}){text})"
        return text

    def truth(self, node):
        """``node`` as a scalar truth value: ``==`` and ``!=`` of whole vectors where one is needed."""
        text, t = self.expression(node)
        if not (t.is_vector and t.is_bool):
            return self._truth(text, t)
        if isinstance(node, A.UnaryOpNode) and node.operator == "!":
            return f"(!{self.truth(node.operand)})"
        if isinstance(node, A.BinaryOpNode) and node.operator in _LOGICAL:
            operator = _LOGICAL[node.operator]
            return f"({self.truth(node.left)} {operator} {self.truth(node.right)})"
        if isinstance(node, A.BinaryOpNode) and node.operator in _EQUALITY:
            return f"({'all' if node.operator == '==' else 'any'}({text}) != 0)"
        return self._truth(text, t)

    def _truth(self, text, t):
        if t.is_bool:
            return text
        if t.is_scalar:
            return f"({text} != 0)"
        if t.kind in ("pointer", "null"):
            return f"({text} != NULL)"
        refuse("operator: a vector used as a truth value")

    def _expr_UnaryOpNode(self, node):
        op = node.operator
        if op in ("++", "--"):
            target, t, _space = self.lvalue(node.operand)
            if not (t.is_value or t.kind == "pointer") or t.is_bool:
                refuse(f"operator: {op} on a {t.kind} value")
            return (f"({target}{op})" if node.is_postfix else f"({op}{target})"), t
        if op == "&":
            return self.address_of(node.operand)
        if op == "*":
            return self.dereference(node.operand)[:2]
        text, t = self.expression(node.operand)
        if op == "!" and t.is_vector and t.is_bool:
            return f"(!{text})", t
        if op == "!":
            return f"(!{self._truth(text, t)})", BOOL
        if t.kind == "matrix" and op == "-":
            return self.matrix_negation(text, t)
        if not t.is_value or t.is_bool:
            refuse(f"operator: {op} on a {t.kind} value")
        if op == "-":
            return self._narrow(f"(-{text})", t), t
        if op == "+":
            return text, t
        if op == "~":
            if not t.is_integer:
                refuse("operator: ~ takes an integer operand")
            return self._narrow(f"(~{text})", t), t
        refuse(f"operator: unary {op} has no OpenCL C lowering")

    def _expr_TernaryOpNode(self, node):
        condition = self.truth(node.condition)
        true_text, tt = self.expression(node.true_expr)
        false_text, ft = self.expression(node.false_expr)
        if {"pointer", "null"} & {tt.kind, ft.kind}:
            return self.either_pointer(condition, node)
        composite = ("struct", "array", "matrix")
        if tt.kind in composite or ft.kind in composite:
            if tt != ft:
                refuse("operator: ?: of values of different types")
            return f"({condition} ? {true_text} : {false_text})", tt
        t = common_type([tt, ft])
        return (
            f"({condition} ? {convert(true_text, tt, t)} : {convert(false_text, ft, t)})",
            t,
        )

    def _expr_AssignmentNode(self, node):
        text, t = self.assignment(node)
        if t == BOOL and self._is_vector_lane(node.target):
            text = f"({text} != 0)"
        return text, t

    def assignment(self, node):
        """The text of an assignment, whose value a component of a ``bvec`` leaves as -1 or 0, and its type."""
        op = node.operator
        rewritten = self._packed_swizzle_assignment(node)
        if rewritten is not None:
            return rewritten
        target, t, _space = self.lvalue(node.target)
        if t.kind == "array":
            refuse("assignment: OpenCL C arrays are not assignable")
        if op == "=" and t == BOOL and self._is_vector_lane(node.target):
            return f"({target} = ({self.typed(node.value, t)} ? -1 : 0))", t
        if op == "=":
            return f"({target} = {self.typed(node.value, t)})", t
        binary = op[:-1]
        if binary not in _ARITHMETIC | _BITWISE | _SHIFTS:
            refuse(f"assignment: {op} has no OpenCL C lowering")
        text, vt = self.expression(node.value)
        if (
            t.packed
            or "matrix" in (t.kind, vt.kind)
            or (t.is_integer and vt.is_float and binary in _ARITHMETIC)
        ):
            return self._recomputed(node, binary, target, t)
        if t.kind == "pointer" and binary in ("+", "-") and vt.is_integer:
            return f"({target} {op} {text})", t
        if t == BOOL and vt.is_value and binary in _BITWISE:
            value, _t = self._expr_BinaryOpNode(
                A.BinaryOpNode(node.target, binary, node.value)
            )
            return f"({target} = {value})", t
        if not (t.is_value and vt.is_value) or t.is_bool:
            refuse(f"assignment: {op} on a {t.kind} value")
        if binary == "%" and t.is_float:
            return f"({target} = fmod({target}, {convert(text, vt, t)}))", t
        operand = convert(text, vt, t if vt.is_vector or t.is_scalar else t.scalar())
        if t.is_vector and vt.is_vector and vt.lanes != t.lanes:
            refuse(f"assignment: {op} of vectors of different sizes")
        return f"({target} {op} {operand})", t

    def _recomputed(self, node, binary, target, t):
        """``a op= b`` as ``a = a op b``, for a value that C has no compound assignment of."""
        if not is_pure(node.target):
            refuse(
                f"assignment: the target of {node.operator} has side effects and is read twice"
            )
        text, result = self._expr_BinaryOpNode(
            A.BinaryOpNode(node.target, binary, node.value)
        )
        plain = replace(t, packed=False)
        if result != plain:
            text = self.converted(text, result, plain)
        return f"({target} = {pack(text, t) if t.packed else text})", t

    def _packed_swizzle_assignment(self, node):
        """``s.a.xy = v`` of a packed vector: the whole vector is read, changed and written back."""
        target = node.target
        if not isinstance(target, A.MemberAccessNode):
            return None
        if not isinstance(target.object_expr, A.MemberAccessNode):
            return None
        whole, t = self.stored_member(target.object_expr)
        if not t.packed or len(target.member) == 1:
            return None
        if not is_pure(target.object_expr):
            refuse(
                "assignment: the packed vector is read and written, with side effects"
            )
        copy = self.temporary(target, "vector", replace(t, packed=False))
        self.push_scope()
        self.declare_symbol("cgl_vector", copy, replace(t, packed=False), "")
        changed, result = self.assignment(
            A.AssignmentNode(
                A.MemberAccessNode(A.IdentifierNode("cgl_vector"), target.member),
                node.value,
                node.operator,
            )
        )
        self.pop_scope()
        written = self.lvalue(target.object_expr)[0]
        value = self.expression(target.object_expr)[0]
        return (
            f"({copy} = {value}, {changed}, {written} = {pack(copy, t)}, {copy}.{target.member})",
            result,
        )

    def converted(self, text, source, target):
        return convert(text, source, target)

    def _is_vector_lane(self, node):
        """Whether the assignable ``node`` is one component of a vector."""
        if isinstance(node, A.MemberAccessNode):
            return self.lvalue(node.object_expr)[1].is_vector
        if isinstance(node, A.ArrayAccessNode):
            return self.lvalue(node.array_expr)[1].is_vector
        return False

    def _expr_CastNode(self, node):
        target = convert_type(node.target_type, self.structs, self.constant_values)
        text, source = self.expression(node.expression)
        self.note_type(target)
        return convert(text, source, target), target

    # Access -------------------------------------------------------------------------------------------------------
    def _swizzle(self, member, lanes):
        for letters in _SWIZZLE_SETS:
            if member and all(c in letters for c in member):
                indices = [letters.index(c) for c in member]
                if max(indices) >= lanes or len(member) > 4:
                    refuse(f"swizzle: .{member} of a {lanes}-lane vector")
                return "".join("xyzw"[i] for i in indices)
        refuse(f"swizzle: .{member} is not a swizzle")

    def _expr_MemberAccessNode(self, node):
        base_node = node.object_expr
        if (
            isinstance(base_node, A.IdentifierNode)
            and self.lookup(base_node.name) is None
            and self.work_item_builtin(base_node.name) is not None
            and self.work_item_builtin(base_node.name) not in SUBGROUP_MASKS
        ):
            return self.work_item(self.work_item_builtin(base_node.name), node.member)
        text, t = self.stored_member(node)
        if t is not None:
            return unpack(text, t)
        text, t = self.stored_member(base_node)
        if t is not None and t.packed:
            components = self._swizzle(node.member, t.lanes)
            if len(components) == 1:
                return f"{text}.{components}", t.scalar()
        text, t = self.expression(base_node)
        if t.is_vector:
            components = self._swizzle(node.member, t.lanes)
            if len(components) == 1:
                return lane(text, components, t)
            return f"{text}.{components}", t.with_lanes(len(components))
        if t.is_scalar:
            components = self._swizzle(node.member, 1)
            if len(components) == 1:
                return text, t
            return convert(text, t, t.with_lanes(len(components))), t.with_lanes(
                len(components)
            )
        refuse(f"member: '.{node.member}' of a {t.kind} value")

    def stored_member(self, node):
        """A structure member as the structure stores it, and its type; the type is None for another expression."""
        if isinstance(node, A.IdentifierNode):
            symbol = self.lookup(node.name)
            if symbol is not None and (symbol.type.packed or symbol.type.flat):
                return symbol.text, symbol.type
        if not isinstance(node, A.MemberAccessNode) or (
            isinstance(node.object_expr, A.IdentifierNode)
            and self.lookup(node.object_expr.name) is None
        ):
            return None, None
        text, t = self.expression(node.object_expr)
        if t.kind != "struct":
            return None, None
        member, member_type = self.struct_member(t.name, node.member)
        return f"{text}.{member}", member_type

    def _expr_PointerAccessNode(self, node):
        return self._expr_MemberAccessNode(
            A.MemberAccessNode(A.UnaryOpNode("*", node.pointer_expr), node.member)
        )

    def _expr_CommaExpressionNode(self, node):
        rendered = [self.expression(item) for item in node.expressions]
        return f"({', '.join(text for text, _ in rendered)})", rendered[-1][1]

    def _element(self, t):
        if t.kind in ("array", "pointer", "matrix"):
            return t.element
        if t.is_vector:
            return t.scalar()
        refuse(f"index: a {t.kind} value is not indexable")

    def _index(self, node):
        text, t = self.expression(node)
        if not (t.is_scalar and t.is_integer):
            refuse("index: an index is not an integer scalar")
        return text

    def _expr_ArrayAccessNode(self, node):
        base_node, index_node = node.array_expr, node.index_expr
        if (
            isinstance(base_node, A.IdentifierNode)
            and self.lookup(base_node.name) is None
        ):
            builtin = self.work_item_builtin(base_node.name)
            constant = self.constant_int(index_node)
            if (
                builtin is not None
                and WORK_ITEM_VALUES[builtin][1] == 3
                and constant in (0, 1, 2)
            ):
                return self.work_item(builtin, "xyz"[constant])
        base, t = self.stored_member(base_node)
        if t is None or not t.flat:
            base, t = self.expression(base_node)
        if t.flat:
            return unpack(*flat_element(base, self._index(index_node), t))
        if t.kind == "matrix":
            return f"{base}.c[{self._index(index_node)}]", t.element
        if t.slots:
            text = slot_element(f"{base}[{self._index(index_node)}]", t.element)
            return unpack(text, t.element)
        if t.kind == "array" and t.element.is_value:
            return unpack(f"{base}[{self._index(index_node)}]", t.element)
        if t.is_vector:
            constant = self.constant_int(index_node)
            if constant is not None:
                if not 0 <= constant < t.lanes:
                    refuse(f"index: lane {constant} of a {t.lanes}-lane vector")
                return lane(base, f"s{constant}", t)
        if t.is_vector and t.is_bool:
            return f"({base}[{self._index(index_node)}] != 0)", BOOL
        return f"{base}[{self._index(index_node)}]", self._element(t)

    def _expr_WaveOpNode(self, node):
        from .opencl_subgroups import lower_wave_operation

        return lower_wave_operation(self, node.operation, list(node.arguments or []))

    # Calls --------------------------------------------------------------------------------------------------------
    def _expr_FunctionCallNode(self, node):
        name = _call_name(node)
        arguments = list(node.arguments or [])
        if getattr(node, "generic_args", None):
            refuse(f"function: the generic call {name} has no OpenCL C lowering")
        if name in self.functions:
            return self.user_call(name, arguments, node)
        if name in self.structs:
            return self._struct_constructor(name, arguments)
        if name.startswith(CONVERSION_PREFIXES):
            return explicit_conversion(self, name, arguments)
        matrix = matrix_from_name(name)
        if matrix is not None:
            return self.matrix_constructor(matrix, arguments)
        read = self.image_call(name, arguments)
        if read is not None:
            return read
        if name == BUFFER_DIMENSIONS and len(arguments) == 4:
            return self.buffer_dimensions(*arguments)
        computed = self.matrix_call(name, arguments)
        if computed is not None:
            return computed
        if name == "size_t":
            # Native OpenCL casts arrive as calls. Keep the device's address width.
            if len(arguments) != 1:
                refuse("constructor: size_t takes one argument")
            text, source = self.expression(arguments[0])
            return convert(text, source, SIZE_T), SIZE_T
        constructed = type_from_name(name)
        if constructed is not None:
            return self._value_constructor(CLType("value", constructed), arguments)
        lowered = opencl_device_memory_call(self, name, arguments)
        if lowered is None:
            lowered = lower_builtin_call(self, name, arguments)
        if lowered is not None:
            return lowered
        refuse(
            f"function: '{name}' is neither a program function nor an OpenCL C built-in"
        )

    def buffer_dimensions(self, buffer, count, stride, length):
        """HLSL's ``GetDimensions``: assignments of the length and of the size of an element."""
        element = self.expression(buffer)[1].element
        size = f"(uint)sizeof({declaration(element, '').strip()})"
        parts = []
        for target, text in ((count, self.expression(length)[0]), (stride, size)):
            place, t, _space = self.lvalue(target)
            parts.append(f"{place} = {self.converted(text, UINT, t)}")
        return f"({', '.join(parts)})", CLType("void")

    def _expr_ConstructorNode(self, node):
        t = convert_type(node.constructor_type, self.structs, self.constant_values)
        named = getattr(node, "named_arguments", None)
        if named:
            if t.kind != "struct" or node.arguments:
                refuse("constructor: only a structure's members can be named")
            return self._named_struct_constructor(t.name, named)
        if t.kind == "struct":
            return self._struct_constructor(t.name, list(node.arguments or []))
        if t.kind == "matrix":
            return self.matrix_constructor(t, list(node.arguments or []))
        if t.is_value:
            return self._value_constructor(t, list(node.arguments or []))
        refuse(
            f"constructor: a {t.kind} value is only allowed as a declaration's initializer"
        )

    def _value_constructor(self, t, arguments):
        self.note_type(t)
        if t.is_vector:
            spell(t)
        if not arguments:
            return f"(({spell(t)})(0))", t
        rendered = [self.expression(argument) for argument in arguments]
        if t.is_scalar:
            if len(rendered) != 1:
                refuse(f"constructor: {spell(t)} takes one argument")
            text, source = rendered[0]
            if source.is_vector:
                text, source = lane(text, "x", source)
            return convert(text, source, t), t
        if len(rendered) == 1 and rendered[0][1].is_scalar:
            text, source = rendered[0]
            return convert(text, source, t), t
        parts, filled = [], 0
        element = t.scalar()
        for position, (text, source) in enumerate(rendered):
            if not source.is_value:
                refuse(f"constructor: a {source.kind} argument of {spell(t)}")
            if filled >= t.lanes:
                refuse(f"constructor: too many arguments for {spell(t)}")
            take = min(source.lanes, t.lanes - filled)
            if source.lanes > take and position != len(rendered) - 1:
                refuse(f"constructor: an argument of {spell(t)} is only partly used")
            if source.is_vector and take < source.lanes:
                if take > 1:
                    text = f"{text}.{'xyzw'[:take]}"
                    source = source.with_lanes(take)
                else:
                    text, source = lane(text, "x", source)
            target = element if source.is_scalar else element.with_lanes(source.lanes)
            text = convert(text, source, target)
            parts.append(f"({text} ? -1 : 0)" if target == BOOL else text)
            filled += take
        if filled != t.lanes:
            refuse(f"constructor: {spell(t)} needs {t.lanes} components, got {filled}")
        return f"(({spell(t)})({', '.join(parts)}))", t

    def _braced_value(self, node, target):
        """``{a, b}`` where a value of type ``target`` is expected."""
        elements = list(node.elements or [])
        if target.kind == "struct":
            return self._struct_constructor(target.name, elements, partial=True)[0]
        if target.kind == "matrix":
            return self.matrix_constructor(target, elements)[0]
        if target.is_vector or not elements:
            return self._value_constructor(target, elements)[0]
        if target.is_scalar and len(elements) == 1:
            return self.typed(elements[0], target)
        refuse(f"expression: a list of {len(elements)} values for a {target.kind}")

    def _struct_constructor(self, name, arguments, partial=False):
        """A C99 compound literal; the members after the last value given are zero (section 6.7.8)."""
        members = self.struct_members(name)
        if not arguments:
            return f"(({self.struct_name(name)}){{0}})", CLType("struct", name=name)
        if name in self.union_layouts:
            if len(arguments) > 1:
                refuse(f"constructor: union '{name}' can initialize only one member")
            return self._union_constructor(name, arguments[0], members[0][1])
        if len(arguments) > len(members) or not (
            partial or len(arguments) == len(members)
        ):
            refuse(
                f"constructor: {name} has {len(members)} members, not {len(arguments)}"
            )
        values = [
            self.initializer(argument, t)
            for argument, (_, t) in zip(arguments, members)
        ]
        if name in self.placed_structs:
            # Padding members take no value.
            values = [f".{cl} = {text}" for (cl, _), text in zip(members, values)]
        return f"(({self.struct_name(name)}){{{', '.join(values)}}})", CLType(
            "struct", name=name
        )

    def _union_constructor(self, name, argument, first):
        """Copy a whole union or initialize its first member."""
        union = CLType("struct", name=name)
        if isinstance(argument, A.ArrayLiteralNode) or (
            isinstance(argument, A.FunctionCallNode)
            and _call_name(argument).endswith("]")
        ):
            text = self.initializer(argument, first)
        else:
            text, source = self.expression(argument)
            if source == union:
                return text, union
            if first.kind == "array":
                text = self.initializer(argument, first)
            else:
                text = convert(text, source, first)
        return f"(({self.struct_name(name)}){{{text}}})", union

    def _named_struct_constructor(self, name, named):
        """A C99 compound literal with designators; members without a value are zero (section 6.7.8)."""
        if name in self.union_layouts and len(named) > 1:
            refuse(f"constructor: union '{name}' can initialize only one member")
        values = []
        for source_name, value in named.items():
            member, t = self.struct_member(name, source_name)
            values.append(f".{member} = {self.initializer(value, t)}")
        return f"(({self.struct_name(name)}){{{', '.join(values)}}})", CLType(
            "struct", name=name
        )

    def constant_int(self, node):
        from .opencl_types import literal_int

        return literal_int(node, self.constant_values)


def _call_name(node):
    function = getattr(node, "function", None)
    if isinstance(function, A.IdentifierNode):
        return function.name
    name = getattr(node, "name", None)
    if isinstance(name, A.IdentifierNode):
        return name.name
    if isinstance(name, str):
        return name
    refuse("function: a call of a computed function value")


def call_name(node):
    return _call_name(node)
