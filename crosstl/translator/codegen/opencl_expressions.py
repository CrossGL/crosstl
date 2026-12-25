"""Expressions of the OpenCL C emitter: each renders to its OpenCL C text and its :class:`~.opencl_types.CLType`.

OpenCL C keeps C's arithmetic (OpenCL C 3.0 section 6.5): scalars of a narrower type than ``int`` promote to
``int`` before an operation, so the result of an 8- or 16-bit operation is converted back to its CrossGL type; a
vector operand never converts implicitly to another vector type, so a scalar operand of another type is converted
to the vector's element type first; and a comparison of two vectors gives integer lanes, so CrossGL's whole-value
``==`` and ``!=`` on vectors reduce them with ``all`` and ``any``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import ast as A
from ..semantics.hub_types import type_from_name
from .opencl_builtins import (
    WORK_ITEM_VALUES,
    common_type,
    convert,
    lower_builtin_call,
    mask,
    work_item_read,
)
from .opencl_refusals import refuse
from .opencl_types import BOOL, CLType, convert_type, lane, spell

__all__ = ["Symbol", "OpenCLExpressionMixin"]

_SWIZZLE_SETS = ("xyzw", "rgba", "stpq")
_ARITHMETIC = {"+", "-", "*", "/", "%"}
_BITWISE = {"&", "|", "^"}
_SHIFTS = {"<<", ">>"}
_RELATIONAL = {"<", ">", "<=", ">="}
_EQUALITY = {"==", "!="}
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
        text, source = self.expression(node)
        if target.kind in ("struct", "array") or source.kind in ("struct", "array"):
            if source != target:
                refuse(
                    f"expression: a {source.kind} value where a {target.kind} is expected"
                )
            return text
        return convert(text, source, target)

    def lvalue(self, node):
        """The text, type and address space of an assignable expression."""
        if isinstance(node, A.IdentifierNode):
            symbol = self.lookup(node.name)
            if symbol is None:
                refuse(f"assignment: '{node.name}' is not a variable")
            if symbol.kind in ("uniform", "constant"):
                refuse(f"assignment: '{node.name}' is read-only")
            return symbol.text, symbol.type, symbol.space
        if isinstance(node, A.ArrayAccessNode):
            base, base_type, space = self.lvalue(node.array_expr)
            index = self._index(node.index_expr)
            if base_type.kind == "pointer":
                if base_type.const:
                    refuse("assignment: the buffer is read-only")
                space = base_type.space
            return f"{base}[{index}]", self._element(base_type), space
        if isinstance(node, A.MemberAccessNode):
            base, base_type, space = self.lvalue(node.object_expr)
            if base_type.kind == "struct":
                member, member_type = self.struct_member(base_type.name, node.member)
                return f"{base}.{member}", member_type, space
            if base_type.is_vector:
                components = self._swizzle(node.member, base_type.lanes)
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
            refuse(
                "assignment: CrossGL pointer dereference has no OpenCL C lowering yet"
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
            return symbol.text, symbol.type
        builtin = self.work_item_builtin(name)
        if builtin is not None:
            return self.work_item(builtin, None)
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
        if op in _LOGICAL and lt.is_vector and lt == rt and lt.is_bool:
            return f"({left} {_LOGICAL[op]} {right})", lt
        if op in _LOGICAL:
            return (
                f"({self._truth(left, lt)} {_LOGICAL[op]} {self._truth(right, rt)})",
                BOOL,
            )
        if not (lt.is_value and rt.is_value):
            refuse(f"operator: {op} on {lt.kind} and {rt.kind} operands")
        if op in _EQUALITY and (lt.is_vector or rt.is_vector):
            t = common_type([lt, rt])
            reduce = "all" if op == "==" else "any"
            return (
                f"({reduce}({convert(left, lt, t)} {op} {convert(right, rt, t)}) != 0)",
                BOOL,
            )
        if op in _RELATIONAL | _EQUALITY:
            t = common_type([lt, rt])
            text = f"({convert(left, lt, t)} {op} {convert(right, rt, t)})"
            return (mask(text, t) if t.is_vector else text), BOOL.with_lanes(t.lanes)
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

    def _truth(self, text, t):
        if t.is_bool:
            return text
        if t.is_scalar:
            return f"({text} != 0)"
        refuse("operator: a vector used as a truth value")

    def _expr_UnaryOpNode(self, node):
        op = node.operator
        if op in ("++", "--"):
            target, t, _space = self.lvalue(node.operand)
            if not t.is_value or t.is_bool:
                refuse(f"operator: {op} on a {t.kind} value")
            return (f"({target}{op})" if node.is_postfix else f"({op}{target})"), t
        text, t = self.expression(node.operand)
        if op == "!" and t.is_vector and t.is_bool:
            return f"(!{text})", t
        if op == "!":
            return f"(!{self._truth(text, t)})", BOOL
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
        condition, ct = self.expression(node.condition)
        if not ct.is_scalar:
            refuse("operator: ?: with a vector condition")
        true_text, tt = self.expression(node.true_expr)
        false_text, ft = self.expression(node.false_expr)
        if tt.kind in ("struct", "array") or ft.kind in ("struct", "array"):
            if tt != ft:
                refuse("operator: ?: of values of different types")
            return f"({self._truth(condition, ct)} ? {true_text} : {false_text})", tt
        t = common_type([tt, ft])
        return (
            f"({self._truth(condition, ct)} ? {convert(true_text, tt, t)} : {convert(false_text, ft, t)})",
            t,
        )

    def _expr_AssignmentNode(self, node):
        text, t = self.assignment(node)
        if t == BOOL and self._is_vector_lane(node.target):
            text = f"({text} != 0)"
        return text, t

    def assignment(self, node):
        """The text of an assignment, whose value a component of a ``bvec`` leaves as -1 or 0, and its type."""
        target, t, _space = self.lvalue(node.target)
        op = node.operator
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
        if not (t.is_value and vt.is_value) or t.is_bool:
            refuse(f"assignment: {op} on a {t.kind} value")
        if binary == "%" and t.is_float:
            return f"({target} = fmod({target}, {convert(text, vt, t)}))", t
        operand = convert(text, vt, t if vt.is_vector or t.is_scalar else t.scalar())
        if t.is_vector and vt.is_vector and vt.lanes != t.lanes:
            refuse(f"assignment: {op} of vectors of different sizes")
        return f"({target} {op} {operand})", t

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
        ):
            return self.work_item(self.work_item_builtin(base_node.name), node.member)
        text, t = self.expression(base_node)
        if t.kind == "struct":
            member, member_type = self.struct_member(t.name, node.member)
            return f"{text}.{member}", member_type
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

    def _element(self, t):
        if t.kind in ("array", "pointer"):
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
        base, t = self.expression(base_node)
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
            return self.user_call(name, arguments)
        if name in self.structs:
            return self._struct_constructor(name, arguments)
        constructed = type_from_name(name)
        if constructed is not None:
            return self._value_constructor(CLType("value", constructed), arguments)
        lowered = lower_builtin_call(self, name, arguments)
        if lowered is not None:
            return lowered
        refuse(
            f"function: '{name}' is neither a program function nor an OpenCL C built-in"
        )

    def _expr_ConstructorNode(self, node):
        t = convert_type(node.constructor_type, self.structs, self.constant_values)
        named = getattr(node, "named_arguments", None)
        if named:
            if t.kind != "struct" or node.arguments:
                refuse("constructor: only a structure's members can be named")
            return self._named_struct_constructor(t.name, named)
        if t.kind == "struct":
            return self._struct_constructor(t.name, list(node.arguments or []))
        if t.is_value:
            return self._value_constructor(t, list(node.arguments or []))
        refuse(
            f"constructor: a {t.kind} value is only allowed as a declaration's initializer"
        )

    def _value_constructor(self, t, arguments):
        if t.is_vector:
            spell(t)
        if not arguments:
            refuse(f"constructor: {spell(t)}() without arguments")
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
        self.note_type(t)
        return f"(({spell(t)})({', '.join(parts)}))", t

    def _struct_constructor(self, name, arguments):
        members = self.struct_members(name)
        if members and not arguments:
            return f"(({self.struct_name(name)}){{0}})", CLType("struct", name=name)
        if len(arguments) != len(members):
            refuse(
                f"constructor: {name} has {len(members)} members, not {len(arguments)}"
            )
        values = [
            self.typed(argument, t) for argument, (_, t) in zip(arguments, members)
        ]
        return f"(({self.struct_name(name)}){{{', '.join(values)}}})", CLType(
            "struct", name=name
        )

    def _named_struct_constructor(self, name, named):
        """A C99 compound literal with designators; members without a value are zero (section 6.7.8)."""
        values = []
        for source_name, value in named.items():
            member, t = self.struct_member(name, source_name)
            values.append(f".{member} = {self.typed(value, t)}")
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
