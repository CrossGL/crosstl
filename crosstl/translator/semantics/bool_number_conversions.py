"""Implicit conversions between ``bool`` and numbers, written out for targets that have none.

HLSL, Slang, MSL, CUDA, HIP and OpenCL C convert both ways without a cast: ``if (flags & 4)``, ``n ? a : b`` and
``bool set = flags & 4`` read a number as a truth value, and ``count + (x > 1)``, ``lut[x > 1]`` and
``float f = x > 1`` read a ``bool`` as 0 or 1 (HLSL language specification 5 and MSL 3.2 section 2.1, which take C++'s
[conv.bool] and [conv.prom]). CrossGL keeps these expressions as they are written.

WGSL (section 6.1.2, "Conversion Rank"), Rust, Mojo and SPIR-V convert neither way, so their generators would write
an expression that does not compile. :func:`write_bool_number_conversions` inserts the constructor calls instead:

- a number used as a condition of ``if``, ``while``, ``do``, ``for`` or ``?:``, or as an operand of ``!``, ``&&``,
  ``||`` or ``^^``, becomes ``bool(x)``;
- a ``bool`` operand of an arithmetic operator, a shift, ``~``, a comparison with a number, or a bitwise operator
  whose other operand is a number becomes a value of the other operand's type, or an ``int`` where C++ promotes it;
  ``&``, ``|``, ``^``, ``==`` and ``!=`` of two ``bool`` operands stay, since every target has them;
- so do a ``bool`` array index, ``switch`` selector and argument of a numeric built-in function;
- a number used as the condition of ``select`` becomes ``bool(x)``;
- a value stored in, or returned as, the other kind of type is converted to that type.

HLSL, Slang and GLSL output get only the conversions of a ``bool`` index, selector or built-in argument, of a
``select`` condition and of arithmetic on two ``bool`` operands. slangc writes a ``bool`` index or ``min`` operand into SPIR-V, which takes only
integers there; GLSL refuses a ``bool`` index (4.60 section 5.7); and the HLSL generator gives arithmetic on two
``bool`` operands a ``bool`` result. Their other conversions are implicit, or written by the GLSL generator. The HLSL
and GLSL generators write ``min`` and ``max`` of ``bool`` operands as ``&`` and ``|``, so those calls stay for them. An
operand whose type the pass cannot infer is left to the generator.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import (
    BOOL,
    INT32,
    HubType,
    arithmetic_result,
    call_name,
    promote,
    type_from_node,
)
from .rewrite import call, child_slots, get_child, is_pure
from .scoped_walk import ScopedWalker

__all__ = ["write_bool_number_conversions"]

_TARGETS = frozenset({"wgsl", "rust", "mojo", "vulkan", "spirv"})
_OPERAND_TARGETS = frozenset(
    {"directx", "hlsl", "slang", "opengl", "glsl", "webgl", "gles", "essl"}
)
_BOOL_MIN_MAX_TARGETS = _OPERAND_TARGETS - {"slang"}
# DXC writes ``(a < b) < (c < d)`` into SPIR-V as an ordering of booleans, which SPIR-V does not have.
_INTEGER_ORDERINGS = frozenset({"directx", "hlsl"})
_LOGICAL = frozenset({"&&", "||", "^^"})
_BITWISE = frozenset({"&", "|", "^"})
_EQUALITY = frozenset({"==", "!="})
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})
_RELATIONAL = frozenset({"<", "<=", ">", ">="})
_SHIFTS = frozenset({"<<", ">>"})
_NUMERIC_BUILTINS = frozenset({"min", "max", "clamp", "abs", "sign"})
_CONSTRUCTORS = {
    BOOL: ("bool", "bvec"),
    INT32: ("int", "ivec"),
    HubType("u", 32): ("uint", "uvec"),
    HubType("f", 32): ("float", "vec"),
}


def write_bool_number_conversions(program, target) -> int:
    """Insert the conversions ``target`` needs in place; returns how many were inserted."""
    if not isinstance(program, A.ShaderNode):
        return 0
    if target in _TARGETS:
        walker = _BoolNumberConversions(program)
        walker.run_constants()
    elif target in _OPERAND_TARGETS:
        walker = _OperandConversions(program)
        walker.keeps_bool_min_max = target in _BOOL_MIN_MAX_TARGETS
        if target in _INTEGER_ORDERINGS:
            walker.paired = _ARITHMETIC | _RELATIONAL
            walker.converts_mixed = True
        if target == "slang":
            # slangc compares two ``bool`` values with ``OpULessThan``, which SPIR-V defines for integers only.
            walker.paired = _ARITHMETIC | _RELATIONAL
            # slangc computes ``!v`` of an integer vector as ``~v``.
            walker.converts_negated_vectors = True
            # ``FLAG || COUNT`` of specialization constants is no constant for slangc, ``FLAG || bool(COUNT)`` is.
            walker.converts_truth_values = True
            walker.run_constants()
            walker.converts_truth_values = False
    else:
        return 0
    walker.run_program()
    return walker.converted


def _is_bool(value):
    return value is not None and value.kind == "b"


def _is_number(value):
    return value is not None and value.kind != "b"


def _operator(node):
    """The arithmetic operator of a compound assignment operator, or ``None`` for ``=``."""
    operator = str(node.operator or "=")
    return operator[:-1] if operator != "=" and operator.endswith("=") else None


class _OperandConversions(ScopedWalker):
    """Converts ``bool`` indices, selectors, numeric built-in arguments and pairs of arithmetic operands."""

    def __init__(self, program):
        super().__init__(program)
        self.converted = 0
        self.keeps_bool_min_max = False
        self.paired = _ARITHMETIC
        # The HLSL generator gives ``flag + narrow`` the type of its left side.
        self.converts_mixed = False
        self.converts_negated_vectors = False
        self.converts_truth_values = False

    def run_constants(self):
        """Convert inside the values of the program's constants and other module variables."""
        for constant in getattr(self.program, "constants", None) or []:
            if isinstance(constant, A.ConstantNode):
                self._walk(constant)
        for variable in getattr(self.program, "global_variables", None) or []:
            if getattr(variable, "initial_value", None) is not None:
                self._walk(variable)

    def visit(self, node):
        if isinstance(node, A.ArrayAccessNode):
            self._number(node, "index_expr", INT32)
        elif isinstance(node, A.SwitchNode):
            self._selector(node)
        elif isinstance(node, A.BinaryOpNode) and node.op in self.paired:
            types = [self.scope.infer(side) for side in (node.left, node.right)]
            if all(map(_is_bool, types)):
                self._number(node, "left", INT32)
                self._number(node, "right", INT32)
            elif self.converts_mixed and None not in types:
                self._number(node, "left", types[1])
                self._number(node, "right", types[0])
        elif isinstance(node, A.FunctionCallNode):
            self._builtin_arguments(node)
        elif self.converts_truth_values and self._takes_truth_values(node):
            pass
        elif self.converts_negated_vectors and isinstance(node, A.UnaryOpNode):
            value = self.scope.infer(node.operand) if node.op == "!" else None
            if value is not None and value.lanes > 1:
                self._condition(node, "operand")

    def _takes_truth_values(self, node):
        """Convert the operands of a logical operator, ``!`` or ``?:``; whether ``node`` is one."""
        if isinstance(node, A.BinaryOpNode) and node.op in _LOGICAL:
            self._condition(node, "left")
            self._condition(node, "right")
        elif isinstance(node, A.UnaryOpNode) and node.op == "!":
            self._condition(node, "operand")
        elif isinstance(node, A.TernaryOpNode):
            self._condition(node, "condition")
        else:
            return False
        return True

    def _selector(self, node):
        """``switch (flag) { case true: }`` switches on ``int(flag)`` with ``case 1``."""
        self._number(node, "expression", INT32)
        for case in node.cases:
            if isinstance(case.value, A.LiteralNode) and isinstance(
                case.value.value, bool
            ):
                case.value = A.LiteralNode(
                    int(case.value.value), A.PrimitiveType("int")
                )

    def _builtin_arguments(self, node):
        name = call_name(node)
        if name in self.scope.functions:
            return
        arguments = node.arguments or []
        if name == "select" and len(arguments) == 3:
            value = self.scope.infer(arguments[2])
            if _is_number(value):
                condition = BOOL.with_lanes(value.lanes)
                arguments[2] = self._convert(arguments[2], condition)
            return
        if name not in _NUMERIC_BUILTINS:
            return
        types = [self.scope.infer(argument) for argument in arguments]
        if not any(map(_is_bool, types)) or None in types:
            return
        if (
            self.keeps_bool_min_max
            and name in ("min", "max")
            and all(map(_is_bool, types))
        ):
            return
        result = types[0]
        for value in types[1:]:
            result = arithmetic_result(result, value)
        for index, value in enumerate(types):
            if _is_bool(value):
                # ``arguments`` and its ``args`` alias share one list.
                arguments[index] = self._convert(
                    arguments[index], _numeric_type(value, result)
                )

    # Conversions ----------------------------------------------------------------------------------------------
    def _condition(self, node, field):
        expression = getattr(node, field, None)
        value = self.scope.infer(expression)
        if _is_number(value):
            _set(node, field, self._convert(expression, BOOL.with_lanes(value.lanes)))

    def _number(self, node, field, other):
        expression = getattr(node, field, None)
        value = self.scope.infer(expression)
        if _is_bool(value):
            converted = self._convert(expression, _numeric_type(value, other))
            _set(node, field, converted)

    def _convert(self, expression, value):
        scalar, vector = _CONSTRUCTORS[value.scalar]
        name = scalar if value.lanes == 1 else f"{vector}{value.lanes}"
        conversion = call(name, [expression])
        location = getattr(expression, "source_location", None)
        if location is not None:
            conversion.source_location = location
        self.converted += 1
        return conversion


class _BoolNumberConversions(_OperandConversions):
    def __init__(self, program):
        super().__init__(program)
        self.return_type = None

    def run(self, function, stage):
        self.return_type = type_from_node(getattr(function, "return_type", None))
        super().run(function, stage)

    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            # The walker declares a variable instead of visiting it, and its initializer is outside its scope.
            for field, key in list(child_slots(node)):
                self._walk(get_child(node, field, key))
            self._store(node, "initial_value", type_from_node(node.var_type))
            self.scope.declare(node.name, node.var_type)
            return
        super()._walk(node)
        if isinstance(node, A.ConstantNode):
            self._store(node, "value", type_from_node(node.const_type))

    def visit(self, node):
        # Children are visited first, so an operand's own conversions are in place when its type is read.
        if isinstance(node, (A.IfNode, A.WhileNode, A.DoWhileNode, A.ForNode)):
            self._condition(node, "condition")
        elif isinstance(node, A.TernaryOpNode):
            self._condition(node, "condition")
            self._common_type(node, ("true_expr", "false_expr"))
        elif isinstance(node, A.BinaryOpNode):
            self._binary(node)
        elif isinstance(node, A.UnaryOpNode):
            self._unary(node)
        elif isinstance(node, A.AssignmentNode):
            self._assignment(node)
        elif isinstance(node, A.ReturnNode):
            self._store(node, "value", self.return_type)
        else:
            super().visit(node)

    # Expressions ----------------------------------------------------------------------------------------------
    def _binary(self, node):
        operator = node.op
        if operator in _LOGICAL:
            self._condition(node, "left")
            self._condition(node, "right")
            return
        left, right = self.scope.infer(node.left), self.scope.infer(node.right)
        if operator in _SHIFTS:
            self._number(node, "left", INT32)
            self._number(node, "right", INT32)
        elif operator in _ARITHMETIC or operator in _RELATIONAL:
            self._number(node, "left", right)
            self._number(node, "right", left)
        elif operator in _BITWISE or operator in _EQUALITY:
            if _is_bool(left) and _is_number(right):
                self._number(node, "left", right)
            elif _is_number(left) and _is_bool(right):
                self._number(node, "right", left)

    def _unary(self, node):
        if node.op == "!":
            self._condition(node, "operand")
        elif node.op in ("-", "+", "~"):
            self._number(node, "operand", INT32)

    def _common_type(self, node, fields):
        types = [self.scope.infer(getattr(node, field)) for field in fields]
        if any(map(_is_number, types)):
            other = next(value for value in types if _is_number(value))
            for field in fields:
                self._number(node, field, other)

    # Stores ---------------------------------------------------------------------------------------------------
    def _assignment(self, node):
        target = self.scope.infer(node.target)
        operator = _operator(node)
        if operator is None:
            self._store(node, "value", target)
            return
        value = self.scope.infer(node.value)
        if _is_number(target):
            self._number(node, "value", target)
        elif _is_bool(target) and target.lanes == 1 and value is not None:
            if (operator in _BITWISE and _is_bool(value)) or not is_pure(node.target):
                return
            # ``flag += x`` computes in the promoted type and converts the result back to ``bool``.
            operation = A.BinaryOpNode(node.target, operator, node.value)
            self._binary(operation)
            _set(node, "value", self._convert(operation, BOOL))
            node.operator = "="

    def _store(self, node, field, declared):
        value_node = getattr(node, field, None)
        if value_node is None or declared is None:
            return
        value = self.scope.infer(value_node)
        if value is None or _is_bool(value) == _is_bool(declared):
            return
        if value.lanes not in (1, declared.lanes):
            return
        converted = BOOL if _is_bool(declared) else _numeric_type(value, declared)
        _set(node, field, self._convert(value_node, converted.with_lanes(value.lanes)))


def _numeric_type(value, other):
    """The type a ``bool`` of ``value``'s lanes takes next to ``other``: its 32-bit type, or C++'s ``int``."""
    scalar = promote(other.scalar) if other is not None else INT32
    if scalar not in _CONSTRUCTORS:
        scalar = INT32
    return scalar.with_lanes(value.lanes)


def _set(node, field, new):
    """Replace the child ``field`` of ``node``, and every alias attribute that refers to it."""
    old = getattr(node, field)
    for name, attribute in vars(node).items():
        if attribute is old:
            setattr(node, name, new)
