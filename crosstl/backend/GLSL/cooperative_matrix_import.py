"""GLSL's cooperative matrices (GL_KHR_cooperative_matrix, GL_NV_cooperative_matrix) as CrossGL's.

``coopmat<T, scope, R, C, use>`` becomes ``CooperativeMatrix<T, R, C, subgroup>``. CrossGL spells every operation on such
a matrix as a call, so the operators, constructors and functions of the extensions, which need the types of their
operands, are rewritten in the syntax tree before it is written out:

- ``coopMatLoad(m, buf, element, stride, layout)`` is ``cooperative_matrix_load(m, &buf[element], stride)``, with the
  arguments ``0, true`` for a column major layout, and ``coopMatStore`` likewise;
- ``coopMatMulAdd(a, b, c)`` is ``cooperative_matrix_multiply_accumulate(a, b, c)``;
- ``coopmat<...>(s)`` fills a matrix and ``coopmat<...>(m)`` converts one;
- ``a + b``, ``a - b``, ``a * b``, ``a / b``, ``-a`` and ``m * s`` have functions of their own; and
- ``m[i]`` and ``m.length()`` are the elements the invocation holds, ``cooperative_matrix_lane_element(m, i)`` and
  ``cooperative_matrix_lane_length(m)``. Which elements those are is the implementation's choice.

The use of a matrix (A, B or accumulator) only tells a driver what to prepare for and is left out.
"""

from __future__ import annotations

import operator
import re

from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

from .aggregate_equality import GlslExpressionTypes
from .import_exact_lookups import folded_operator
from .OpenglAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    NumberNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["GlslCooperativeMatrixError", "import_cooperative_matrices"]

_SOURCE_TYPE = re.compile(r"^(coopmat|[fiu]coopmatNV)<(.*)>$")
_MATRIX = "CooperativeMatrix<"
_NV_ELEMENTS = {
    "fcoopmatNV": {16: "float16_t", 32: "float", 64: "double"},
    "icoopmatNV": {8: "int8_t", 16: "int16_t", 32: "int", 64: "int64_t"},
    "ucoopmatNV": {8: "uint8_t", 16: "uint16_t", 32: "uint", 64: "uint64_t"},
}
_CONSTANTS = {
    "gl_ScopeDevice": 1,
    "gl_ScopeWorkgroup": 2,
    "gl_ScopeSubgroup": 3,
    "gl_ScopeInvocation": 4,
    "gl_ScopeQueueFamily": 5,
    "gl_CooperativeMatrixLayoutRowMajor": 0,
    "gl_CooperativeMatrixLayoutColumnMajor": 1,
}
_SUBGROUP_SCOPE = 3
_ELEMENTWISE = {
    "+": "cooperative_matrix_add",
    "-": "cooperative_matrix_subtract",
    "*": "cooperative_matrix_elementwise_multiply",
    "/": "cooperative_matrix_divide",
}
_TOKEN = re.compile(r"\s*(\w+|<<|>>|[<>=!]=|&&|\|\||.)")
# The binary operators of a constant expression, the loosest first (GLSL 4.60 section 5.1).
_CONSTANT_OPERATORS = (
    {"||": lambda left, right: bool(left or right)},
    {"&&": lambda left, right: bool(left and right)},
    {"|": operator.or_},
    {"^": operator.xor},
    {"&": operator.and_},
    {"==": operator.eq, "!=": operator.ne},
    {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge},
    {"<<": operator.lshift, ">>": operator.rshift},
    {"+": operator.add, "-": operator.sub},
    {
        "*": operator.mul,
        "/": lambda left, right: int(left / right),
        "%": lambda left, right: left - int(left / right) * right,
    },
)


class GlslCooperativeMatrixError(TranslationDiagnostic):
    """A cooperative matrix of a GLSL shader that has no CrossGL form."""

    code = CODE_PREFIX + "glsl-cooperative-matrix-unsupported"


def import_cooperative_matrices(importer, shader) -> None:
    """Rewrite the cooperative matrices of ``shader`` in place."""
    pass_ = _Import(importer, shader)
    if pass_.convert_types(shader):
        pass_.run()


def _children(node):
    """The attributes of ``node`` that hold syntax, in the order a program declares and uses them."""
    names = [name for name in vars(node) if name not in ("params", "body")]
    if isinstance(node, FunctionNode):
        return ["params", "body"]
    return [*names, "body"] if hasattr(node, "body") else names


class _Import:
    # The three attributes below are what GlslExpressionTypes reads of an importer.

    def __init__(self, importer, shader):
        self.importer, self.shader = importer, shader
        self.structs_by_name = {struct.name: struct for struct in shader.structs}
        self.glsl_function_return_types = {}
        self.scopes = [{}]
        self.constants = dict(_CONSTANTS)
        self.replaced = {}
        self.results = {}
        self.types = GlslExpressionTypes(self)

    def lookup_variable_type(self, name):
        return self.lookup(name)[0]

    def lookup_variable_is_array(self, name):
        return self.lookup(name)[1]

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None, False

    def declare(self, variable):
        name, declared = variable.name, getattr(variable, "vtype", None)
        if name and declared:
            is_array = getattr(variable, "is_array", False) or getattr(
                variable, "array_sizes", None
            )
            self.scopes[-1][name] = (str(declared), bool(is_array))

    # Types

    def convert_types(self, shader):
        """Give every matrix type of ``shader`` its CrossGL name; whether there is one."""
        for variable in [*shader.constant, *shader.global_variables]:
            qualifiers = {str(q) for q in getattr(variable, "qualifiers", None) or []}
            if getattr(variable, "is_const", False) or "const" in qualifiers:
                if getattr(variable, "layout", None):
                    continue
                value = self.constant(getattr(variable, "value", None))
                if value is not None:
                    self.constants[variable.name] = value
        found, seen, pending = False, set(), [shader]
        while pending:
            node = pending.pop()
            if isinstance(node, (list, tuple)):
                pending.extend(node)
                continue
            if isinstance(node, dict):
                pending.extend(node.values())
                continue
            if not isinstance(node, ASTNode) or id(node) in seen:
                continue
            seen.add(id(node))
            for name, value in list(vars(node).items()):
                if isinstance(value, str):
                    converted = self.matrix_type(value)
                    if converted is not None:
                        setattr(node, name, converted)
                        found = True
                else:
                    pending.append(value)
        return found

    def matrix_type(self, text):
        match = _SOURCE_TYPE.match(text.strip())
        if match is None:
            return None
        family, arguments = match.group(1), match.group(2).split(",")
        if len(arguments) != (5 if family == "coopmat" else 4):
            raise GlslCooperativeMatrixError(
                f"the cooperative matrix type '{text}' has {len(arguments)} arguments"
            )
        element, scope, rows, columns = (part.strip() for part in arguments[:4])
        if family != "coopmat":
            bits = self.integer(element, text)
            element = _NV_ELEMENTS[family].get(bits)
            if element is None:
                raise GlslCooperativeMatrixError(
                    f"the cooperative matrix type '{text}' has elements of {bits} bits"
                )
        if self.integer(scope, text) != _SUBGROUP_SCOPE:
            raise GlslCooperativeMatrixError(
                f"the cooperative matrix type '{text}' is not shared by a subgroup"
            )
        rows, columns = self.integer(rows, text), self.integer(columns, text)
        return f"{_MATRIX}{element},{rows},{columns},subgroup>"

    def integer(self, text, owner):
        """The value of the constant expression ``text``, one of the arguments of the type ``owner``."""
        tokens = [token for token in _TOKEN.findall(text) if token.strip()]
        try:
            value, rest = self.conditional(tokens)
        except (LookupError, ValueError, ArithmeticError):
            return self.refuse_size(text, owner)
        return self.refuse_size(text, owner) if rest else int(value)

    def refuse_size(self, text, owner):
        raise GlslCooperativeMatrixError(
            f"'{text.strip()}' in the cooperative matrix type '{owner}' is not a constant this translation knows; a "
            "matrix needs a size that no specialization constant changes"
        )

    # A type's arguments are text, so their constant expressions are evaluated from their tokens. Each method returns
    # the value at the start of ``tokens`` and the tokens after it, and raises where there is none.

    def conditional(self, tokens):
        value, tokens = self.constant_operation(tokens, 0)
        if tokens[:1] != ["?"]:
            return value, tokens
        first, tokens = self.conditional(tokens[1:])
        second, tokens = self.conditional(self.after(":", tokens))
        return (first if value else second), tokens

    @staticmethod
    def after(token, tokens):
        """What follows ``token``, which ``tokens`` start with; a ``KeyError`` otherwise."""
        return {token: tokens[1:]}[tokens[0]]

    def constant_operation(self, tokens, level):
        if level == len(_CONSTANT_OPERATORS):
            return self.primary(tokens)
        left, tokens = self.constant_operation(tokens, level + 1)
        while tokens and tokens[0] in _CONSTANT_OPERATORS[level]:
            operation = _CONSTANT_OPERATORS[level][tokens[0]]
            right, tokens = self.constant_operation(tokens[1:], level + 1)
            left = operation(left, right)
        return left, tokens

    def primary(self, tokens):
        token, rest = tokens[0], tokens[1:]
        if token == "(":
            value, rest = self.conditional(rest)
            return value, self.after(")", rest)
        if token in ("-", "+", "~", "!"):
            value, rest = self.primary(rest)
            return {"-": -value, "+": value, "~": ~value, "!": not value}[token], rest
        if token in self.constants:
            return self.constants[token], rest
        return int(token.rstrip("uU"), 0), rest

    # Expressions

    def run(self):
        shader = self.shader
        for function in shader.functions:
            self.glsl_function_return_types.setdefault(function.name, set()).add(
                function.return_type
            )
        for name in ("uniforms", "constant", "io_variables", "global_variables"):
            for variable in getattr(shader, name, None) or []:
                if isinstance(variable, VariableNode):
                    self.declare(variable)
        for function in shader.functions:
            self.visit(function)

    def visit(self, node):
        """Rewrite everything under ``node`` and return what takes its place."""
        if isinstance(node, list):
            node[:] = [self.visit(item) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.visit(item) for item in node)
        if not isinstance(node, ASTNode):
            return node
        if id(node) not in self.replaced:
            # The old node is kept, so that its id is not used again.
            self.replaced[id(node)] = (node, self.rewritten(node))
        return self.replaced[id(node)][1]

    def rewritten(self, node):
        scoped = isinstance(node, (FunctionNode, ForNode))
        if scoped:
            self.scopes.append({})
        for name in _children(node):
            value = getattr(node, name)
            block = isinstance(value, list) and name not in ("params", "args", "init")
            if block:
                self.scopes.append({})
            if isinstance(value, (list, tuple, ASTNode)):
                setattr(node, name, self.visit(value))
            if block:
                self.scopes.pop()
        if scoped:
            self.scopes.pop()
        if isinstance(node, VariableNode):
            self.declare(node)
        elif isinstance(node, BinaryOpNode):
            return self.binary(node)
        elif isinstance(node, UnaryOpNode):
            return self.unary(node)
        elif isinstance(node, AssignmentNode):
            return self.assignment(node)
        elif isinstance(node, ArrayAccessNode):
            if self.matrix_of(node.array) is not None:
                return self.call("lane_element", [node.array, node.index])
        elif isinstance(node, FunctionCallNode):
            return self.function(node)
        return node

    def matrix_of(self, node):
        """The CrossGL matrix type of the expression ``node``, or ``None``."""
        if id(node) in self.results:
            return self.results[id(node)][1]
        if isinstance(node, TernaryOpNode):
            return self.matrix_of(node.true_expr)
        if isinstance(node, AssignmentNode):
            return self.matrix_of(node.left)
        declared = self.types.type_of(node) or ""
        if declared.startswith(_MATRIX) and declared.endswith(">"):
            return declared
        return None

    def call(self, operation, arguments, result=None):
        """A call of the CrossGL function for ``operation``, whose result is a matrix of the type ``result``."""
        name = f"cooperative_matrix_{operation}"
        node = FunctionCallNode(f"{name}<{result}>" if result else name, arguments)
        if result is not None:
            self.results[id(node)] = (node, result)
        return node

    def operated(self, operator, left, right):
        """``left operator right`` where one of the two is a matrix, or ``None``."""
        first, second = self.matrix_of(left), self.matrix_of(right)
        if first is None and second is None:
            return None
        if operator == "*" and first is None:
            return self.call("scale", [right, left], second)
        if operator == "*" and second is None:
            return self.call("scale", [left, right], first)
        if operator not in _ELEMENTWISE or first != second:
            raise GlslCooperativeMatrixError(
                f"the operator '{operator}' between {first or 'a scalar'} and {second or 'a scalar'}"
            )
        name = _ELEMENTWISE[operator]
        return self.call(name[len("cooperative_matrix_") :], [left, right], first)

    def binary(self, node):
        operator = folded_operator(node.op) or node.op
        if operator == ",":
            return node
        return self.operated(operator, node.left, node.right) or node

    def unary(self, node):
        matrix = self.matrix_of(node.operand)
        if matrix is None:
            return node
        operator = folded_operator(node.op) or node.op
        if operator == "+":
            return node.operand
        if operator != "-":
            raise GlslCooperativeMatrixError(
                f"the operator '{operator}' on a cooperative matrix"
            )
        return self.call("negate", [node.operand], matrix)

    def assignment(self, node):
        operator = getattr(node, "operator", "=")
        if operator != "=" and self.matrix_of(node.left) is not None:
            node.right = self.operated(operator[:-1], node.left, node.right)
            node.operator = "="
        return node

    def function(self, node):
        name = node.name.name if isinstance(node.name, VariableNode) else node.name
        if isinstance(name, MemberAccessNode):
            if name.member == "length" and self.matrix_of(name.object) is not None:
                return self.call("lane_length", [name.object])
            return node
        if not isinstance(name, str):
            return node
        if name.startswith(_MATRIX):
            return self.constructed(name, node.args)
        base = name[:-2] if name.endswith("NV") else name
        if base == "coopMatMulAdd":
            return self.multiplied(node.args)
        if base in ("coopMatLoad", "coopMatStore"):
            return self.transferred(base, node.args)
        if base.startswith("coopMat") and name not in self.glsl_function_return_types:
            raise GlslCooperativeMatrixError(
                f"the cooperative matrix function '{name}'"
            )
        return node

    def constructed(self, matrix, arguments):
        if len(arguments) != 1:
            raise GlslCooperativeMatrixError(
                f"a cooperative matrix constructor with {len(arguments)} arguments"
            )
        source = self.matrix_of(arguments[0])
        if source == matrix:
            return arguments[0]
        operation = "fill" if source is None else "convert"
        return self.call(operation, arguments, matrix)

    def multiplied(self, arguments):
        if len(arguments) == 4 and self.constant(arguments[3]) == 0:
            arguments = arguments[:3]
        if len(arguments) != 3:
            raise GlslCooperativeMatrixError(
                "a cooperative matrix product whose operands or accumulation are not the plain ones, such as a "
                "saturating one"
            )
        result = self.matrix_of(arguments[2])
        return self.call("multiply_accumulate", arguments, result)

    def transferred(self, name, arguments):
        """``cooperative_matrix_load`` or ``cooperative_matrix_store`` for the five arguments of GLSL's function."""
        operation = "load" if name == "coopMatLoad" else "store"
        if len(arguments) != 5:
            raise GlslCooperativeMatrixError(
                f"'{name}' with {len(arguments)} arguments, which gives no stride or has memory operands"
            )
        matrix, memory, first, stride, layout = arguments
        column_major = self.constant(layout)
        if column_major not in (0, 1):
            raise GlslCooperativeMatrixError(
                f"'{name}' with a layout that is neither the row major nor the column major one"
            )
        held = self.matrix_of(matrix)
        stored = self.types.type_of(memory)
        element = None if held is None else held[len(_MATRIX) :].split(",")[0]
        if element is None or stored != f"{element}[]":
            raise GlslCooperativeMatrixError(
                f"'{name}' of {held or 'a matrix'} in an array of the type {stored or 'that is not known here'}, "
                "whose elements are not those of the matrix"
            )
        operands = [UnaryOpNode("&", ArrayAccessNode(memory, first)), stride]
        if column_major:
            operands += [NumberNode("0"), VariableNode("", "true")]
        order = [matrix, operands[0]]
        if operation == "store":
            order.reverse()
        return self.call(operation, [*order, *operands[1:]])

    def constant(self, node):
        """The value of the constant ``node``, a number, a name of the extension or a ``bool``."""
        if isinstance(node, (str, VariableNode)):
            name = getattr(node, "name", node)
            return {"true": 1, "false": 0, **self.constants}.get(name)
        if isinstance(node, BinaryOpNode):
            left, right = self.constant(node.left), self.constant(node.right)
            if left is None or right is None:
                return None
            node = BinaryOpNode(NumberNode(str(left)), node.op, NumberNode(str(right)))
        return self.importer.evaluate_integer_layout_constant(node)
