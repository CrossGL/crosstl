"""Rust's ``const fn`` where a constant is needed: array lengths and the values of ``const`` and ``static`` items.

Rust runs such a function at compile time (Rust reference, "Const evaluation"). No shader language but CUDA's does, so
:func:`evaluate_constant_calls` runs it and writes the value where the call was:

.. code-block:: rust

    const fn tri(n: usize) -> usize { n * (n + 1) / 2 }     const N: usize = 10usize;
    const N: usize = tri(4);

Lookup tables that a function fills, as for a CRC, become the list of their elements. A call that this module cannot
run, such as one of a function on structures, stays a call, which the targets refuse or run themselves.
"""

from __future__ import annotations

import re
import struct
from collections import ChainMap

from ..common_ast import ArrayAccessNode, AssignmentNode, ReturnNode, TernaryOpNode
from .glam_affine import program_words
from .RustAst import (
    ArrayNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    CastNode,
    ConstNode,
    ContinueNode,
    FunctionCallNode,
    IfNode,
    LetNode,
    LoopNode,
    MatchNode,
    MatchOrPatternNode,
    MemberAccessNode,
    RangeNode,
    StaticNode,
    StructInitializationNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)
from .value_types import walk_nodes

__all__ = ["evaluate_constant_calls", "evaluate_repeat_counts"]

# A shader's ``usize`` has 32 bits.
_INTEGERS = {
    "i8": (8, True),
    "i16": (16, True),
    "i32": (32, True),
    "i64": (64, True),
    "isize": (32, True),
    "u8": (8, False),
    "u16": (16, False),
    "u32": (32, False),
    "u64": (64, False),
    "usize": (32, False),
}
_FLOATS = {"f32": "<f", "f64": "<d"}
_LITERAL = re.compile(
    r"(?P<number>0[xX][0-9a-fA-F_]+?|0[bB][01_]+|0[oO][0-7_]+|[0-9][0-9_]*(?P<fraction>\.[0-9_]*)?"
    r"(?P<exponent>[eE][+-]?[0-9_]+)?)(?P<suffix>[iu](?:8|16|32|64|size)|f32|f64)?"
)
_NAME = re.compile(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*")
_CALL = re.compile(r"([A-Za-z_][\w:]*)\s*\(")
_ARRAY_TYPE = re.compile(r"(?P<element>.*)\[(?P<length>[^\[\]]*)\]")
# ``[[f32; 3]; 2]`` is read as ``f32[2][3]``.
_OUTER_LENGTH = re.compile(
    r"(?P<element>[^\[\]]*)\[(?P<length>[^\[\]]*)\](?P<inner>.*)"
)
_TYPE_FIELDS = (
    "vtype",
    "var_type",
    "const_type",
    "static_type",
    "return_type",
    "param_type",
    "member_type",
)
_STEPS = 400_000
_DEPTH = 200


class _NotConstant(Exception):
    """This module cannot give an expression a value."""


class _Break(Exception):
    def __init__(self, value=None):
        self.value = value


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Value:
    """A number, truth value or list of values with its Rust type; a literal without a suffix has the type ``None``."""

    __slots__ = ("kind", "value")

    def __init__(self, kind, value):
        self.kind = kind
        self.value = value

    @property
    def is_integer(self):
        return isinstance(self.value, int) and not isinstance(self.value, bool)


def _wrapped(kind, value):
    bits, signed = _INTEGERS[kind]
    value %= 1 << bits
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def _typed(kind, value):
    """``value`` as ``kind``. An integer that does not fit is an error in Rust, and so has no value here."""
    if kind in _FLOATS and isinstance(value, float):
        try:
            return _Value(kind, struct.unpack(_FLOATS[kind], struct.pack(_FLOATS[kind], value))[0])  # fmt: skip
        except OverflowError:
            raise _NotConstant from None
    if kind in _INTEGERS and isinstance(value, int) and not isinstance(value, bool):
        if _wrapped(kind, value) == value:
            return _Value(kind, value)
    elif kind == "bool" and isinstance(value, bool):
        return _Value(kind, value)
    elif kind is None:
        return _Value(kind, value)
    raise _NotConstant


def _converted(value, kind):
    """``value`` where Rust expects the type ``kind``, which gives a literal its type."""
    if isinstance(value.value, list):
        array = _ARRAY_TYPE.fullmatch(kind or "")
        if array is None:
            return value
        return _Value("array", [_converted(v, array["element"]) for v in value.value])
    if value.kind is not None or kind is None:
        return value
    return _typed(kind, value.value)


def _literal(text):
    match = _LITERAL.fullmatch(text)
    if match is None:
        return None
    number, suffix = match["number"].replace("_", ""), match["suffix"]
    if match["fraction"] is not None or match["exponent"] or suffix in _FLOATS:
        return _typed(suffix, float(number))
    base = {"x": 16, "b": 2, "o": 8}.get(number[1:2].lower(), 10)
    return _typed(suffix, int(number[2:] if base != 10 else number, base))


def _quotient(left, right):
    if right == 0:
        raise _NotConstant
    quotient = abs(left) // abs(right)
    return quotient if (left < 0) == (right < 0) else -quotient


_ARITHMETIC = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
}
_COMPARISONS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}
_BITWISE = {
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
}


def _binary(op, left, right):
    if op in ("<<", ">>"):
        bits = _INTEGERS.get(left.kind, (32, True))[0]
        if not (left.is_integer and right.is_integer and 0 <= right.value < bits):
            raise _NotConstant
        if op == ">>":
            return _Value(left.kind, left.value >> right.value)
        shifted = left.value << right.value
        return _Value(
            left.kind,
            shifted if left.kind is None else _wrapped(left.kind, shifted),
        )
    left, right = _converted(left, right.kind), _converted(right, left.kind)
    if left.kind != right.kind or type(left.value) is not type(right.value):
        raise _NotConstant
    a, b = left.value, right.value
    if op in _COMPARISONS and not isinstance(a, list):
        return _Value("bool", _COMPARISONS[op](a, b))
    if op in _BITWISE and isinstance(a, (bool, int)):
        return _Value(left.kind, _BITWISE[op](a, b))
    if isinstance(a, (bool, list)):
        raise _NotConstant
    if op in _ARITHMETIC:
        return _typed(left.kind, _ARITHMETIC[op](a, b))
    if op in ("/", "%") and left.is_integer:
        quotient = _quotient(a, b)
        return _typed(left.kind, quotient if op == "/" else a - b * quotient)
    if op == "/" and b:
        return _typed(left.kind, a / b)
    raise _NotConstant


def _cast(value, kind):
    number = value.value
    if isinstance(number, list):
        raise _NotConstant
    if kind in _INTEGERS:
        if isinstance(number, float):
            bits, signed = _INTEGERS[kind]
            low = -(1 << (bits - 1)) if signed else 0
            high = (1 << (bits - signed)) - 1
            if number != number:
                return _Value(kind, 0)
            return _Value(kind, int(max(low, min(high, number))))
        return _Value(kind, _wrapped(kind, int(number)))
    if kind in _FLOATS and not isinstance(number, bool):
        return _typed(kind, float(number))
    raise _NotConstant


def _method(name, receiver, arguments):
    """The integer methods that Rust declares ``const``."""
    if name == "len" and isinstance(receiver.value, list):
        return _Value("usize", len(receiver.value))
    kind = receiver.kind or next((a.kind for a in arguments if a.kind), "i32")
    if kind not in _INTEGERS or not receiver.is_integer:
        raise _NotConstant
    bits, signed = _INTEGERS[kind]
    a, pattern = receiver.value, receiver.value % (1 << bits)
    values = [argument.value for argument in arguments]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        raise _NotConstant
    if not values:
        counts = {
            "count_ones": pattern.bit_count(),
            "leading_zeros": bits - pattern.bit_length(),
            "trailing_zeros": (pattern & -pattern).bit_length() - 1 if a else bits,
        }
        if name in counts:
            return _Value("u32", counts[name])
        if name == "ilog2" and a > 0:
            return _Value("u32", a.bit_length() - 1)
        if name == "is_power_of_two" and not signed:
            return _Value("bool", a.bit_count() == 1)
        if name == "next_power_of_two" and not signed:
            return _typed(kind, 1 << max(a - 1, 0).bit_length())
        if name == "abs":
            return _typed(kind, abs(a))
        if name == "reverse_bits":
            return _Value(kind, _wrapped(kind, int(f"{pattern:0{bits}b}"[::-1], 2)))
        raise _NotConstant
    if len(values) != 1:
        raise _NotConstant
    b = values[0]
    way, _, operation = name.partition("_")
    if way in ("wrapping", "saturating") and operation in ("add", "sub", "mul"):
        exact = _ARITHMETIC[{"add": "+", "sub": "-", "mul": "*"}[operation]](a, b)
        if way == "wrapping":
            return _Value(kind, _wrapped(kind, exact))
        low = -(1 << (bits - 1)) if signed else 0
        return _Value(kind, max(low, min((1 << (bits - signed)) - 1, exact)))
    if name in ("rotate_left", "rotate_right") and 0 <= b:
        b = (b if name == "rotate_left" else -b) % bits
        turned = pattern << b | pattern >> (bits - b)
        return _Value(kind, _wrapped(kind, turned))
    if name == "pow" and 0 <= b < 128:
        return _typed(kind, a**b)
    if name == "div_ceil" and not signed and b:
        return _typed(kind, -(-a // b))
    raise _NotConstant


class _Evaluator:
    """Runs the ``const`` functions of a program."""

    def __init__(self, ast, parsed):
        self.parsed = parsed
        self.functions = {}
        self.constants = {}
        self.owners = {}
        self.values = {}
        self.waiting = set()
        self.steps = 0
        self.called = set()
        for function in getattr(ast, "functions", None) or []:
            self.add_function(function.name, function)
        for node in getattr(ast, "global_variables", None) or []:
            if isinstance(node, ConstNode):
                self.constants[node.name] = node
        for impl in getattr(ast, "impl_blocks", None) or []:
            for function in [*(impl.functions or []), *(impl.methods or [])]:
                self.add_function(f"{impl.struct_name}::{function.name}", function)
                self.owners[id(function)] = impl.struct_name
            for node in getattr(impl, "associated_consts", None) or []:
                self.constants[f"{impl.struct_name}::{node.name}"] = node
                self.owners[id(node)] = impl.struct_name

    def add_function(self, name, function):
        if getattr(function, "is_const", False) and function.body is not None:
            self.functions[name] = function

    def path(self, name, owner):
        if owner is not None and name.startswith("Self::"):
            return f"{owner}::{name[6:]}"
        for prefix in ("crate::", "self::", "super::"):
            name = name.removeprefix(prefix)
        return name

    def calls_constant_function(self, node, owner):
        if isinstance(node, str):
            return self.path(node, owner) in self.functions
        return any(
            isinstance(part, FunctionCallNode)
            and isinstance(part.name, str)
            and self.path(part.name, owner) in self.functions
            for part, _ in walk_nodes(node)
        )

    def value_of(self, node, kind=None, constants=(), owner=None):
        """The value of the expression ``node`` where the type ``kind`` is expected, or ``None``."""
        self.steps = 0
        scope = ChainMap({}, dict(constants))
        try:
            return _converted(
                self.expression(node, scope, owner, 0), self.type(kind, owner)
            )
        except (_NotConstant, _Break, _Continue, _Return, RecursionError):
            return None

    def type(self, kind, owner):
        """``kind`` with its name alone, or ``None`` where it says nothing about numbers."""
        if not isinstance(kind, str):
            return None
        kind = kind.strip()
        element = kind.split("[", 1)[0]
        return (
            kind
            if element in _INTEGERS or element in _FLOATS or element == "bool"
            else None
        )

    def constant(self, name, owner):
        name = self.path(name, owner)
        node = self.constants.get(name)
        if node is None or name in self.waiting:
            raise _NotConstant
        if name not in self.values:
            self.waiting.add(name)
            try:
                owner = self.owners.get(id(node))
                value = self.expression(node.value, ChainMap({}), owner, 0)
                self.values[name] = _converted(value, self.type(node.const_type, owner))
            finally:
                self.waiting.discard(name)
        return self.values[name]

    def call(self, name, arguments, depth):
        function = self.functions[name]
        self.called.add(name)
        parameters = function.params or []
        if len(parameters) != len(arguments) or depth > _DEPTH:
            raise _NotConstant
        owner = self.owners.get(id(function))
        scope = ChainMap({})
        for parameter, argument in zip(parameters, arguments):
            if not isinstance(parameter.name, str):
                raise _NotConstant
            scope[parameter.name] = _converted(
                argument, self.type(parameter.vtype, owner)
            )
        try:
            value = self.block(function.body, scope, owner, depth)
        except _Return as result:
            value = result.value
        if value is None:
            raise _NotConstant
        return _converted(value, self.type(function.return_type, owner))

    def block(self, statements, scope, owner, depth):
        """Run ``statements`` in a scope of their own; the value of the last one, or ``None``."""
        if isinstance(statements, BlockNode):
            result = statements.returns_value
            statements = [*statements.statements, *([] if result is None else [result])]
        elif not isinstance(statements, (list, tuple)):
            statements = [statements]
        scope, value = scope.new_child(), None
        for statement in statements:
            value = self.statement(statement, scope, owner, depth)
        return value

    def statement(self, node, scope, owner, depth):
        self.steps += 1
        if self.steps > _STEPS:
            raise _NotConstant
        if isinstance(node, LetNode):
            if not isinstance(node.name, str) or node.else_body is not None:
                raise _NotConstant
            if node.value is not None:
                value = self.expression(node.value, scope, owner, depth)
                scope[node.name] = _converted(value, self.type(node.var_type, owner))
            return None
        if isinstance(node, ConstNode):
            value = self.expression(node.value, scope, owner, depth)
            scope[node.name] = _converted(value, self.type(node.const_type, owner))
            return None
        if isinstance(node, AssignmentNode):
            self.assign(node, scope, owner, depth)
            return None
        if isinstance(node, (WhileNode, LoopNode)):
            return self.loop(node, scope, owner, depth)
        return self.expression(node, scope, owner, depth)

    def assign(self, node, scope, owner, depth):
        value = self.expression(node.right, scope, owner, depth)
        operator = node.operator
        if operator != "=":
            current = self.expression(node.left, scope, owner, depth)
            value = _binary(operator[:-1], current, value)
        target, indices = node.left, []
        while isinstance(target, ArrayAccessNode):
            indices.append(self.expression(target.index, scope, owner, depth).value)
            target = target.array
        name = target.name if isinstance(target, VariableNode) else target
        holder = next((m for m in scope.maps if name in m), None)
        if holder is None:
            # The first value of ``let x;``, whose scope is not known here.
            raise _NotConstant
        if not indices:
            holder[name] = _converted(value, holder[name].kind)
            return
        place = holder[name]
        for index in reversed(indices[1:]):
            place = self.element(place, index)
        old = self.element(place, indices[0])
        place.value[indices[0]] = _converted(value, old.kind)

    @staticmethod
    def element(array, index):
        if not isinstance(array.value, list) or not isinstance(index, int):
            raise _NotConstant
        if not 0 <= index < len(array.value):
            raise _NotConstant
        return array.value[index]

    def loop(self, node, scope, owner, depth):
        if node.label is not None:
            raise _NotConstant
        while True:
            self.steps += 1
            if self.steps > _STEPS:
                raise _NotConstant
            if isinstance(node, WhileNode) and not self.truth(
                node.condition, scope, owner, depth
            ):
                return None
            try:
                self.block(node.body, scope, owner, depth)
            except _Continue:
                continue
            except _Break as stop:
                return stop.value

    def truth(self, node, scope, owner, depth):
        value = self.expression(node, scope, owner, depth).value
        if not isinstance(value, bool):
            raise _NotConstant
        return value

    def matches(self, pattern, value, scope, owner, depth):
        if isinstance(pattern, MatchOrPatternNode):
            return any(
                self.matches(part, value, scope, owner, depth)
                for part in pattern.patterns
            )
        if pattern == "_":
            return True
        if isinstance(pattern, RangeNode):
            bounds = ((pattern.start, ">="), (pattern.end, "<=" if pattern.inclusive else "<"))  # fmt: skip
            return all(
                _binary(
                    op, value, self.expression(bound, scope, owner, depth)
                ).value  # fmt: skip
                for bound, op in bounds
                if bound is not None
            )
        if isinstance(pattern, str) and _NAME.fullmatch(pattern):
            if pattern not in ("true", "false") and (
                self.path(pattern, owner) not in self.constants
            ):
                # A name binds the value.
                raise _NotConstant
        return _binary("==", value, self.expression(pattern, scope, owner, depth)).value

    def match(self, node, scope, owner, depth):
        value = self.expression(node.expression, scope, owner, depth)
        for arm in node.arms:
            if self.matches(arm.pattern, value, scope, owner, depth) and (
                arm.guard is None or self.truth(arm.guard, scope, owner, depth)
            ):
                return self.block(arm.body, scope, owner, depth)
        raise _NotConstant

    def expression(self, node, scope, owner, depth):
        self.steps += 1
        if self.steps > _STEPS:
            raise _NotConstant
        if isinstance(node, VariableNode):
            node = node.name
        if isinstance(node, str):
            return self.name(node, scope, owner)
        if isinstance(node, BinaryOpNode):
            if node.op in ("&&", "||"):
                left = self.truth(node.left, scope, owner, depth)
                if left == (node.op == "||"):
                    return _Value("bool", left)
                return _Value("bool", self.truth(node.right, scope, owner, depth))
            return _binary(
                node.op,
                self.expression(node.left, scope, owner, depth),
                self.expression(node.right, scope, owner, depth),
            )
        if isinstance(node, UnaryOpNode):
            return self.unary(node, scope, owner, depth)
        if isinstance(node, CastNode):
            value = self.expression(node.expression, scope, owner, depth)
            return _cast(value, node.target_type)
        if isinstance(node, TernaryOpNode):
            chosen = self.truth(node.condition, scope, owner, depth)
            branch = node.true_expr if chosen else node.false_expr
            return self.expression(branch, scope, owner, depth)
        if isinstance(node, IfNode):
            chosen = self.truth(node.condition, scope, owner, depth)
            branch = node.if_body if chosen else node.else_body
            return None if branch is None else self.block(branch, scope, owner, depth)
        if isinstance(node, BlockNode):
            return self.block(node, scope, owner, depth)
        if isinstance(node, MatchNode):
            return self.match(node, scope, owner, depth)
        if isinstance(node, (WhileNode, LoopNode)):
            return self.loop(node, scope, owner, depth)
        if isinstance(node, ReturnNode):
            raise _Return(self.expression(node.value, scope, owner, depth))
        if isinstance(node, (BreakNode, ContinueNode)) and node.label is None:
            if isinstance(node, ContinueNode):
                raise _Continue
            value = node.value
            raise _Break(
                None if value is None else self.expression(value, scope, owner, depth)
            )
        if isinstance(node, ArrayNode):
            return self.array(node, scope, owner, depth)
        if isinstance(node, ArrayAccessNode):
            array = self.expression(node.array, scope, owner, depth)
            index = self.expression(node.index, scope, owner, depth)
            return _copied(self.element(array, index.value))
        if isinstance(node, FunctionCallNode):
            arguments = [
                self.expression(argument, scope, owner, depth) for argument in node.args
            ]
            if isinstance(node.name, MemberAccessNode):
                receiver = self.expression(node.name.object, scope, owner, depth)
                return _method(node.name.member, receiver, arguments)
            name = self.path(node.name, owner) if isinstance(node.name, str) else None
            if name in self.functions:
                return self.call(name, arguments, depth + 1)
        raise _NotConstant

    def name(self, text, scope, owner):
        if text in ("true", "false"):
            return _Value("bool", text == "true")
        if text in scope:
            return _copied(scope[text])
        value = _literal(text)
        if value is not None:
            return value
        kind, _, limit = text.rpartition("::")
        if kind in _INTEGERS and limit in ("MIN", "MAX", "BITS"):
            bits, signed = _INTEGERS[kind]
            if limit == "BITS":
                return _Value("u32", bits)
            low = -(1 << (bits - 1)) if signed else 0
            return _Value(kind, low if limit == "MIN" else (1 << (bits - signed)) - 1)
        if not _NAME.fullmatch(text):
            raise _NotConstant
        return _copied(self.constant(text, owner))

    def unary(self, node, scope, owner, depth):
        value = self.expression(node.operand, scope, owner, depth)
        if node.op == "-" and isinstance(value.value, (int, float)):
            if not isinstance(value.value, bool):
                return _typed(value.kind, -value.value)
        if node.op == "!" and isinstance(value.value, bool):
            return _Value("bool", not value.value)
        if node.op == "!" and value.is_integer and value.kind is not None:
            return _Value(value.kind, _wrapped(value.kind, ~value.value))
        raise _NotConstant

    def array(self, node, scope, owner, depth):
        elements = [self.expression(e, scope, owner, depth) for e in node.elements]
        if node.size is None:
            return _Value("array", elements)
        length = self.expression(node.size, scope, owner, depth).value
        if not isinstance(length, int) or length * len(elements) > _STEPS:
            raise _NotConstant
        return _Value("array", [_copied(elements[0]) for _ in range(length)])


def _copied(value):
    if value is not None and isinstance(value.value, list):
        return _Value(value.kind, [_copied(element) for element in value.value])
    return value


def _written(value):
    """The expression that has ``value``, or ``None`` where Rust has no literal for it."""
    if isinstance(value.value, list):
        elements = [_written(element) for element in value.value]
        return None if None in elements else ArrayNode(elements)
    if isinstance(value.value, bool):
        return "true" if value.value else "false"
    if isinstance(value.value, float):
        if value.value != value.value or value.value in (float("inf"), -float("inf")):
            return None
        text = repr(abs(value.value))
        negative = str(value.value).startswith("-")
    else:
        bits, signed = _INTEGERS.get(value.kind, (32, True))
        if signed and value.value == -(1 << (bits - 1)):
            return None
        text, negative = str(abs(value.value)), value.value < 0
    text += value.kind or ""
    return UnaryOpNode("-", text) if negative else text


def evaluate_constant_calls(ast, parsed):
    """Replace the calls of ``const`` functions in constant items and array lengths of ``ast`` by their values.

    ``parsed(text)`` is the expression that ``text`` holds.
    """
    evaluator = _Evaluator(ast, parsed)
    if not evaluator.functions:
        return
    for owner, nodes in _owned_nodes(ast):
        constants = {}
        for node, _ in walk_nodes(nodes):
            _replace_lengths(evaluator, node, constants, owner)
            if not isinstance(node, (ConstNode, StaticNode)):
                continue
            kind = getattr(node, "const_type", None) or getattr(node, "static_type", None)  # fmt: skip
            value = evaluator.value_of(node.value, kind, constants, owner)
            if value is None:
                continue
            if isinstance(node, ConstNode) and node not in nodes:
                constants[node.name] = value
            if evaluator.calls_constant_function(node.value, owner):
                written = _written(value)
                node.value = node.value if written is None else written
    _drop_compile_time_functions(ast, evaluator.called)


def _owned_nodes(ast):
    """The items of ``ast`` in groups, each with the type whose ``impl`` holds it."""
    owners = [(None, getattr(ast, "global_variables", None) or [])]
    owners += [(None, [f]) for f in getattr(ast, "functions", None) or []]
    owners += [(None, [s]) for s in getattr(ast, "structs", None) or []]
    for impl in getattr(ast, "impl_blocks", None) or []:
        parts = [*(impl.functions or []), *(impl.methods or [])]
        parts += getattr(impl, "associated_consts", None) or []
        owners += [(impl.struct_name, [part]) for part in parts]
    return owners


def evaluate_repeat_counts(ast, parsed):
    """Write ``N`` in ``[x; N]`` as a number, since the value is written out once for each element."""
    evaluator = _Evaluator(ast, parsed)
    members = {
        struct.name: {member.name: member.vtype for member in struct.members or []}
        for struct in getattr(ast, "structs", None) or []
    }
    for owner, nodes in _owned_nodes(ast):
        constants = {}
        for node, _ in walk_nodes(nodes):
            if isinstance(node, ConstNode) and node not in nodes:
                value = evaluator.value_of(
                    node.value, node.const_type, constants, owner
                )
                if value is not None:
                    constants[node.name] = value
            elif isinstance(node, StructInitializationNode):
                types = members.get(node.struct_name, {})
                for name, value in node.fields or []:
                    _infer_lengths(value, types.get(name), parsed)
            elif isinstance(node, LetNode):
                _infer_lengths(node.value, node.var_type, parsed)
            elif isinstance(node, ArrayNode) and node.size is not None:
                value = evaluator.value_of(node.size, "usize", constants, owner)
                if value is not None and value.is_integer:
                    node.size = str(value.value)


def _infer_lengths(value, kind, parsed):
    """Give ``[x; _]`` the length of the array type ``kind`` that Rust expects there."""
    array = _OUTER_LENGTH.fullmatch(kind) if isinstance(kind, str) else None
    if array is None or not isinstance(value, ArrayNode):
        return
    if getattr(value.size, "name", value.size) == "_":
        value.size = parsed(array["length"])
    for element in value.elements:
        _infer_lengths(element, array["element"] + array["inner"], parsed)


def _drop_compile_time_functions(ast, called):
    """Remove the functions of ``called`` that the program no longer names: a target may refuse them, as recursion."""
    dropped = True
    while dropped:
        dropped = False
        for function in [f for f in ast.functions if f.name in called]:
            others = [value for key, value in vars(ast).items() if key != "functions"]
            others += [f for f in ast.functions if f is not function]
            if function.name not in program_words(others):
                ast.functions = [f for f in ast.functions if f is not function]
                dropped = True


def _replace_lengths(evaluator, node, constants, owner):
    """Write the array lengths in ``node`` and its types that call ``const`` functions as numbers."""

    def length_of(expression):
        value = evaluator.value_of(expression, "usize", constants, owner)
        return str(value.value) if value is not None and value.is_integer else None

    if isinstance(node, ArrayNode) and node.size is not None:
        if evaluator.calls_constant_function(node.size, owner):
            node.size = length_of(node.size) or node.size

    def replaced(match):
        text = match.group(1)
        if not any(
            evaluator.path(name, owner) in evaluator.functions
            for name in _CALL.findall(text)
        ):
            return match.group(0)
        return f"[{length_of(evaluator.parsed(text)) or text}]"

    for field in _TYPE_FIELDS:
        text = getattr(node, field, None)
        if isinstance(text, str) and "(" in text and "[" in text:
            setattr(node, field, re.sub(r"\[([^\[\]]*)\]", replaced, text))
