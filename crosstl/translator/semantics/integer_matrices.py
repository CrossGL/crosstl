"""Integer, boolean and bfloat matrices as arrays of column vectors, for the languages without them.

HLSL and Slang have ``int``, ``uint`` and ``bool`` matrices. CrossGL keeps their names, rows first: ``int2x3`` has two
rows and three columns, ``m[i]`` is column ``i`` as for ``mat3x2``, and a constructor fills whole columns. SPIR-V's
``OpTypeMatrix`` takes columns of floating-point type only (SPIR-V specification, section 3.42.6), as do WGSL's
matrices (section 6.2.7) and those of CUDA's and Rust's helper types. Here each one becomes an array of its columns,

.. code-block:: c

    int2x3 m = int2x3(1, 2, 3, 4, 5, 6);     ->   ivec2 m[3] = {ivec2(1, 2), ivec2(3, 4), ivec2(5, 6)};
    ivec2 v = m * u;                         ->   ivec2 v = cgl_rule_matrix_mul_...(m, u);

which has the bytes of the matrix in every buffer layout, since each layout defines a matrix as an array of its
columns. Operators and functions become calls of helper functions: ``*`` with a vector or a matrix is the product of
linear algebra and every other operator works on each element, as in HLSL. An operand of a floating-point matrix
operation becomes a floating-point matrix first.

WebGL 2 has no arrays of arrays, so an array of these matrices could not be written there: its output holds each one in a
structure (:mod:`~crosstl.translator.codegen.glsl_hlsl_matrix`). HLSL has them.

Metal's ``matrix<bfloat, C, R>`` has ``C`` columns of ``R`` components, as its ``floatCxR``. No other language has such a
matrix, so every target but Metal gets the array, with ``bfloat16`` columns.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .bfloat16 import bfloat16_type
from .helpers import HELPER_MARK
from .hub_types import (
    HubType,
    call_name,
    iter_functions,
    type_from_name,
    type_from_node,
)
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, parameter_type

__all__ = [
    "IntegerMatrixError",
    "MatrixWalker",
    "PREFIX",
    "WHOLE",
    "declare_matrix_helpers",
    "lower_integer_matrices",
    "native_matrix_shape",
    "whole_columns",
]

PREFIX = "cgl_rule_matrix_"
_MARK = "integer_matrices"
_SHAPE = "cgl_matrix"
# Marks a comparison of two matrices that yields one ``bool``; :mod:`.matrix_relations` finds them.
WHOLE = "cgl_whole_matrices"
_BFLOAT_VALUE = "cgl_bfloat_value"
_TARGETS = frozenset(
    {
        "vulkan",
        "spirv",
        "wgsl",
        "webgpu",
        "slang",
        "opengl",
        "cuda",
        "hip",
        "rust",
        "mojo",
    }
)
_HLSL = frozenset({"directx", "hlsl"})
# CrossGL output keeps the names.
_NAMING = frozenset({"cgl", "crossgl", ""})
_NAME = re.compile(r"(int|uint|bool)([2-4])x([2-4])")
_BFLOAT_NAME = re.compile(
    r"bfloat(?:16)?([2-4])x([2-4])|matrix<bfloat(?:16(?:_t)?)?,([2-4]),([2-4])>"
)
_NATIVE = re.compile(r"(d?)mat([2-4])(?:x([2-4]))?|(float|double)([2-4])x([2-4])")
_HALF = re.compile(r"f16mat([2-4])(?:x([2-4]))?|(?:float16|half)([2-4])x([2-4])")
_LOCAL = re.compile(r"(?<![.\w])([a-pr])\b")
_KINDS = {
    "bool": "b",
    "int": "i",
    "uint": "u",
    "bfloat16": "h",
    "float16": "e",
    "float": "f",
    "double": "d",
}
_SCALARS = {kind: scalar for scalar, kind in _KINDS.items()}
_VECTORS = {
    "b": "bvec",
    "i": "ivec",
    "u": "uvec",
    "h": "bfloat16vec",
    "e": "f16vec",
    "f": "vec",
    "d": "dvec",
}
_NATIVE_PREFIXES = {"e": "f16", "f": "", "d": "d"}
_RANK = "biuhefd"
_ARITHMETIC = {
    "+": "add",
    "-": "sub",
    "*": "times",
    "/": "div",
    "%": "mod",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shl",
    ">>": "shr",
}
# Operator -> the name of its helper, and the function some readers write it with.
_COMPARISONS = {
    "==": ("eq", "equal"),
    "!=": ("ne", "notEqual"),
    "<": ("lt", "lessThan"),
    "<=": ("le", "lessThanEqual"),
    ">": ("gt", "greaterThan"),
    ">=": ("ge", "greaterThanEqual"),
}
_UNARY = {"-": "neg", "~": "not", "!": "is_zero"}
_ELEMENTWISE = {"abs": 1, "sign": 1, "min": 2, "max": 2, "clamp": 3}
# Function -> the kind of its result; it reads the bits of an element.
_BITS = {
    "floatBitsToInt": "i",
    "floatBitsToUint": "u",
    "intBitsToFloat": "f",
    "uintBitsToFloat": "f",
    "asint": "i",
    "asuint": "u",
    "asfloat": "f",
}


class IntegerMatrixError(TranslationDiagnostic):
    """An operation on an integer or boolean matrix that has no meaning, or whose operands have unknown types."""

    code = f"{CODE_PREFIX}integer-matrix-unsupported"


class _Shape:
    """A matrix or, with one row and column, a scalar, or with one column a vector."""

    def __init__(self, kind, rows=1, columns=1):
        self.kind, self.rows, self.columns = kind, rows, columns

    @property
    def is_matrix(self):
        return self.columns > 1

    @property
    def is_native(self):
        return self.is_matrix and self.kind in _NATIVE_PREFIXES

    @property
    def column(self):
        """The spelling of one column."""
        return (
            f"{_VECTORS[self.kind]}{self.rows}"
            if self.rows > 1
            else _SCALARS[self.kind]
        )

    @property
    def tag(self):
        return self.kind + (
            f"{self.rows}x{self.columns}"
            if self.is_matrix
            else str(self.rows if self.rows > 1 else "")
        )

    def with_kind(self, kind):
        return type(self)(kind, self.rows, self.columns)

    def scalar(self):
        return type(self)(self.kind)

    def same_size(self, other):
        return (self.rows, self.columns) == (other.rows, other.columns)

    def parameter(self, name):
        if self.is_native:
            return f"{self.native} {name}"
        return f"{self.column} {name}" + (f"[{self.columns}]" if self.is_matrix else "")

    @property
    def native(self):
        return f"{_NATIVE_PREFIXES[self.kind]}mat{self.columns}x{self.rows}"

    @property
    def result(self):
        if self.is_native:
            return self.native
        return self.column + (f"[{self.columns}]" if self.is_matrix else "")

    def at(self, name, column):
        """The text of one column of the matrix ``name``."""
        return f"{name}[{column}]"

    def element(self, name, column, row):
        """The text of one element of the parameter ``name``."""
        text = self.at(name, column) if self.is_matrix else name
        return f"{text}.{'xyzw'[row]}" if self.rows > 1 else text

    def type_node(self):
        column = A.VectorType(A.PrimitiveType(_SCALARS[self.kind]), self.rows)
        node = A.ArrayType(column, A.LiteralNode(self.columns, A.PrimitiveType("int")))
        node.annotations[_SHAPE] = self
        return node


def _lacking(target):
    """The kinds of the matrices that ``target`` has not, or an empty string."""
    if target in _NAMING:
        return ""
    if target == "metal":
        return "biu"
    return "biuh" if target in _TARGETS else "h"


def _named_shape(name, lacking="biuh"):
    """The shape a matrix name stands for, where it is one of the kinds ``lacking`` in the target."""
    name = str(name or "").replace(" ", "")
    match = _BFLOAT_NAME.fullmatch(name) if "h" in lacking else None
    if match is not None:
        columns, rows = match[1] or match[3], match[2] or match[4]
        return _Shape("h", int(rows), int(columns))
    match = _NAME.fullmatch(name) if "i" in lacking else None
    if match is None:
        return None
    return _Shape(_KINDS[match[1]], int(match[2]), int(match[3]))


def native_matrix_shape(name):
    match = _NATIVE.fullmatch(str(name or ""))
    if match is None:
        return None
    if match[4]:
        return _Shape(_KINDS[match[4]], int(match[5]), int(match[6]))
    columns = int(match[2])
    return _Shape("d" if match[1] else "f", int(match[3] or columns), columns)


def _half_matrix_shape(name):
    """The shape of a matrix of 16-bit floats, which only converts from the matrices of this module."""
    match = _HALF.fullmatch(str(name or ""))
    if match is None:
        return None
    if match[3]:
        return _Shape("e", int(match[3]), int(match[4]))
    return _Shape("e", int(match[2] or match[1]), int(match[1]))


def _type_shape(node):
    """The shape of a matrix type, or ``None``."""
    if isinstance(node, A.ReferenceType):
        node = node.referenced_type
    if isinstance(node, A.MatrixType):
        element = type_from_node(node.element_type)
        if element is None or element.kind != "f" or element.bits not in (32, 64):
            return None
        return _Shape("d" if element.bits == 64 else "f", node.rows, node.cols)
    if isinstance(node, A.TypeNode):
        return node.annotations.get(_SHAPE) or native_matrix_shape(
            getattr(node, "name", None)
        )
    return None


def _value_shape(value):
    """The shape of a scalar or vector of a :class:`HubType`."""
    if value is None or value.bits not in (0, 1, 8, 16, 32, 64):
        return None
    kind = "d" if value.kind == "f" and value.bits == 64 else value.kind
    return _Shape(kind, value.lanes)


def _argument_text(argument):
    """A generic argument as its name or its number."""
    if isinstance(argument, A.LiteralNode):
        return str(argument.value)
    return str(getattr(argument, "name", argument))


class _Retype:
    """Gives every declaration of an integer matrix its array type."""

    def __init__(self, lacking):
        self.lacking = lacking
        self.count = 0
        self.seen = set()

    def visit(self, node):
        pending = [node]
        while pending:
            node = pending.pop()
            if id(node) in self.seen:
                continue
            self.seen.add(id(node))
            for field, value in list(vars(node).items()):
                if field in ("parent", "annotations", "source_location"):
                    continue
                if isinstance(value, A.TypeNode):
                    value = self.replaced(value)
                    setattr(node, field, value)
                if isinstance(value, A.ASTNode):
                    pending.append(value)
                elif isinstance(value, list):
                    for index, item in enumerate(value):
                        if isinstance(item, A.TypeNode):
                            item = value[index] = self.replaced(item)
                        if isinstance(item, A.ASTNode):
                            pending.append(item)
                elif isinstance(value, dict):
                    pending.extend(
                        item
                        for held in value.values()
                        for item in (held if isinstance(held, list) else [held])
                        if isinstance(item, A.ASTNode)
                    )

    def replaced(self, node):
        if isinstance(node, A.NamedType):
            name = node.name
            if node.generic_args:
                name = f"{name}<{','.join(map(_argument_text, node.generic_args))}>"
            shape = _named_shape(name, self.lacking)
            if shape is not None:
                self.count += 1
                return shape.type_node()
        return node


class MatrixWalker(ScopedWalker):
    """Walks functions with the shapes of their matrices and writes helper functions for operations on them."""

    infers_locals = True
    #: The class of the shapes, which says how the target holds a matrix.
    Shape = _Shape
    #: The kinds of matrices for which the target has operators.
    native_kinds = "fd"

    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.lacking = _lacking(target)
        self.definitions = {}
        self.parameters = {}
        for function in iter_functions(program):
            known = self.parameters.setdefault(function.name, function.parameters or [])
            if known is not (function.parameters or known):
                self.parameters[function.name] = None
        self.returned = None
        self.own_parameters = frozenset()

    # Walking ----------------------------------------------------------------------------------------------------
    def run(self, function, stage):
        self.returned = self.type_shape(getattr(function, "return_type", None))
        self.own_parameters = {p.name for p in function.parameters or []}
        super().run(function, stage)

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            self._walk(child)
            if isinstance(node, A.ExpressionStatementNode):
                child = self.step(child)
            replacement = self.rewritten(child)
            if isinstance(node, A.ExpressionStatementNode):
                replacement = self.stored(replacement)
            if replacement is not get_child(node, field, key):
                set_child(node, field, key, replacement)
        if isinstance(node, A.VariableNode):
            self.declare(node)
        elif isinstance(node, A.ReturnNode) and self.returned is not None:
            node.value = self.converted(node.value, self.returned)
        if scoped:
            self.scope.pop()

    def step(self, node):
        """The statement ``m++`` as ``m += 1``."""
        if (
            isinstance(node, A.UnaryOpNode)
            and node.op in ("++", "--")
            and self.integer(node.operand)
        ):
            one = A.LiteralNode(1, A.PrimitiveType("int"))
            return A.AssignmentNode(node.operand, one, f"{node.op[0]}=")
        return node

    def stored(self, node):
        """The statement ``m = value`` for a reference ``m``, as a call that stores each column in HLSL.

        The HLSL generator reads the assignment of a parameter that is an array as one of a pointer.
        """
        if (
            self.target not in _HLSL
            or not isinstance(node, A.AssignmentNode)
            or node.operator != "="
            or not isinstance(node.target, A.IdentifierNode)
            or node.target.name not in self.own_parameters
        ):
            return node
        shape = self.matrix(node.target)
        if shape is None or shape.is_native:
            return node
        name = f"{PREFIX}store_{shape.tag}"
        if name not in self.definitions:
            columns = "\n".join(
                f"    cgl_a[{index}] = cgl_b[{index}];"
                for index in range(shape.columns)
            )
            parameters = f"inout {shape.parameter('cgl_a')}, {shape.parameter('cgl_b')}"
            self.definitions[name] = f"void {name}({parameters}) {{\n{columns}\n}}"
        return call(name, [node.target, node.value])

    def declare(self, node):
        wanted = self.type_shape(node.var_type)
        if wanted is not None and node.initial_value is not None:
            value = self.converted(node.initial_value, wanted)
            if value is not node.initial_value:
                set_child(node, "initial_value", None, value)
        declared = node.var_type
        if declared is None or getattr(declared, "name", None) == "auto":
            shape = self.matrix(node.initial_value)
            if shape is not None and not shape.is_native:
                declared = node.var_type = shape.type_node()
            else:
                declared = self.scope.infer(node.initial_value) or declared
        self.scope.declare(node.name, declared)

    def constant(self, declaration, type_field, value_field):
        """Rewrite the initializer of a global declaration, which stays a constant expression."""
        value = getattr(declaration, value_field, None)
        if not isinstance(value, A.ASTNode):
            return
        self._walk(value)
        value = self.rewritten(value)
        wanted = self.type_shape(getattr(declaration, type_field, None))
        if wanted is not None:
            value = self.converted(value, wanted)
        set_child(declaration, value_field, None, value)

    # Shapes -----------------------------------------------------------------------------------------------------
    def type_shape(self, node):
        """The shape of a matrix type, or ``None``."""
        return _type_shape(node)

    def named_shape(self, name):
        """The shape of the matrix that a constructor called ``name`` makes and the target lacks, or ``None``."""
        return _named_shape(name, self.lacking)

    def matrix(self, node):
        """The shape of ``node`` where it is a matrix, or ``None``."""
        if not isinstance(node, A.ASTNode):
            return None
        shape = node.annotations.get(_SHAPE)
        if shape is not None:
            return shape
        shape = self.type_shape(self.scope.node_type(node))
        if shape is not None:
            return shape
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in self.scope.functions:
                return self.type_shape(self.scope.functions[name])
            shape = native_matrix_shape(name)
            if shape is not None:
                return shape
            operands = [self.matrix(argument) for argument in node.arguments or []]
            if name in ("transpose", "inverse") and operands and operands[0]:
                first = operands[0]
                return self.Shape(first.kind, first.columns, first.rows)
            return operands[0] if name == "matrixCompMult" and operands else None
        if isinstance(node, A.UnaryOpNode) and node.op in ("-", "+"):
            return self.matrix(node.operand)
        if isinstance(node, A.TernaryOpNode):
            return self.matrix(node.true_expr) or self.matrix(node.false_expr)
        if isinstance(node, A.BinaryOpNode) and node.op in ("+", "-", "*", "/"):
            left, right = self.matrix(node.left), self.matrix(node.right)
            if left is None or right is None:
                shape, other = (left, node.right) if left else (right, node.left)
                if shape is None or (node.op == "*" and self.lanes(other) != 1):
                    return None
                return shape
            if node.op == "*":
                return self.Shape(left.kind, left.rows, right.columns)
            return left
        return None

    def lanes(self, node):
        value = self.scope.infer(node)
        return value.lanes if value is not None else None

    def shape(self, node, operation):
        shape = self.matrix(node) or self.value(node)
        if shape is None:
            self.refuse(f"the type of an operand of '{operation}' is not known")
        return shape

    def value(self, node):
        """The shape of a scalar or vector, or ``None``."""
        shape = _value_shape(self.scope.infer(node))
        if shape is not None:
            return self.Shape(shape.kind, shape.rows)
        if not isinstance(node, A.ASTNode):
            return None
        held = node.annotations.get(_BFLOAT_VALUE) or bfloat16_type(
            self.scope.node_type(node)
        )
        return self.Shape("h", held.lanes) if held is not None else None

    def refuse(self, reason):
        raise IntegerMatrixError(
            f"cannot write an operation on a bfloat, integer or boolean matrix for {self.target}: {reason}",
            target=self.target,
        )

    # Helpers ----------------------------------------------------------------------------------------------------
    def helper(self, name, result, shapes, columns, arguments, steps=()):
        """A call of the helper that returns ``columns``, the texts of its columns over the parameters a, b, ...

        ``steps`` are the statements in front of them.
        """
        name = PREFIX + "_".join([name, *(shape.tag for shape in shapes)])
        if name not in self.definitions:
            parameters = ", ".join(
                shape.parameter("abcdefghijklmnop"[index])
                for index, shape in enumerate(shapes)
            )
            steps = [f"    {step}" for step in steps]
            if result.is_native:
                value = f"{result.native}({', '.join(columns)})"
                body = "\n".join([*steps, f"    return {value};"])
            elif result.is_matrix:
                lines = [
                    f"    {result.at('r', index)} = {text};"
                    for index, text in enumerate(columns)
                ]
                held = f"    {result.parameter('r')};"
                body = "\n".join([*steps, held, *lines, "    return r;"])
            else:
                body = "\n".join([*steps, f"    return {columns[0]};"])
            text = f"{result.result} {name}({parameters}) {{\n{body}\n}}"
            # Names of the program must not meet those of the parameters in a generator's tables.
            self.definitions[name] = _LOCAL.sub(r"cgl_\1", text)
        made = call(name, arguments)
        if result.is_matrix:
            made.annotations[_SHAPE] = result
            self.scope.functions[name] = (
                A.MatrixType(
                    A.PrimitiveType(_SCALARS[result.kind]), result.rows, result.columns
                )
                if result.is_native
                else result.type_node()
            )
        elif result.kind == "h":
            made.annotations[_BFLOAT_VALUE] = HubType("f", 16, result.rows)
        else:
            made.annotations["cgl_rule_type"] = self.hub_type(result)
        return made

    @staticmethod
    def hub_type(shape):
        kind, bits = ("f", 64) if shape.kind == "d" else (shape.kind, 32)
        if kind == "b":
            return type_from_name("bool").with_lanes(shape.rows)
        return HubType(kind, bits, shape.rows)

    @staticmethod
    def column(shape, name, index, wanted):
        """Column ``index`` of the parameter ``name`` as a ``wanted`` column; a scalar fills it."""
        text = shape.at(name, index) if shape.is_matrix else name
        if shape.kind == wanted.kind and shape.rows == wanted.rows:
            return text
        return f"{wanted.column}({text})"

    @staticmethod
    def lane(shape, name, column, row, kind):
        """One element of the parameter ``name``, or the scalar it is, as a value of ``kind``."""
        text = shape.element(name, column, row) if shape.rows > 1 else name
        return text if shape.kind == kind else f"{_SCALARS[kind]}({text})"

    def converted(self, node, wanted):
        """``node`` as a matrix of the shape ``wanted``, where it is another matrix or a scalar."""
        shape = self.matrix(node)
        if shape is None:
            shape = self.value(node)
            if wanted.is_native or shape is None or shape.rows != 1:
                return node
        elif shape.kind == wanted.kind and shape.same_size(wanted):
            return node
        elif shape.is_native and wanted.is_native:
            return node
        return self.cast(node, shape, wanted)

    def cast(self, node, shape, wanted):
        if shape.is_matrix and (
            shape.rows < wanted.rows or shape.columns < wanted.columns
        ):
            self.refuse(f"a {shape.tag} matrix does not convert to a {wanted.tag} one")
        columns = []
        for index in range(wanted.columns):
            text = shape.at("a", index) if shape.is_matrix else "a"
            if shape.is_matrix and shape.rows > wanted.rows:
                text += "." + "xyzw"[: wanted.rows]
            columns.append(f"{wanted.column}({text})")
        return self.helper(f"to_{wanted.tag}", wanted, [shape], columns, [node])

    # Rewriting --------------------------------------------------------------------------------------------------
    def rewritten(self, node):
        if isinstance(node, A.FunctionCallNode):
            return self.call(node)
        if isinstance(node, A.CastNode):
            wanted = self.type_shape(node.target_type)
            if wanted is None:
                return node
            return self.converted(node.expression, wanted) or node
        if isinstance(node, A.BinaryOpNode):
            return self.binary(node, node.op, node.left, node.right)
        if isinstance(node, A.UnaryOpNode):
            return self.unary(node)
        if isinstance(node, A.TernaryOpNode):
            return self.selection(node)
        if isinstance(node, A.AssignmentNode):
            return self.assignment(node)
        if isinstance(node, A.ArrayAccessNode):
            return self.column_of(node)
        return node

    def column_of(self, node):
        """A column of a constructed matrix. No target indexes a list of columns, so a function returns the matrix."""
        matrix = node.array_expr
        shape = self.matrix(matrix)
        if not isinstance(matrix, A.ArrayLiteralNode) or shape is None:
            return node
        columns = list(matrix.elements)
        index = getattr(node.index_expr, "value", None)
        if str(index).isdigit() and int(str(index)) < len(columns):
            if all(map(is_pure, columns)):
                return columns[int(str(index))]
        vector = _Shape(shape.kind, shape.rows)
        texts = "abcd"[: shape.columns]
        made = self.helper("columns", shape, [vector] * shape.columns, texts, columns)
        set_child(node, "array_expr", None, made)
        return node

    def integer(self, *nodes):
        """Whether one of ``nodes`` is an integer or boolean matrix."""
        shapes = [self.matrix(node) for node in nodes]
        return any(shape is not None and not shape.is_native for shape in shapes)

    def binary(self, node, op, left, right):
        if op in ("&&", "||"):
            if not self.integer(left, right):
                return node
            return self.logic("and" if op == "&&" else "or", left, right)
        ordering = self.relates_matrices(node, op, left, right)
        if not ordering and not self.integer(left, right):
            return node
        if op not in _ARITHMETIC and op not in _COMPARISONS:
            return node
        first, second = self.shape(left, op), self.shape(right, op)
        kind = max(first.kind, second.kind, key=_RANK.index)
        if op in _ARITHMETIC:
            if kind in self.native_kinds:
                # HLSL converts the integer operand; the target's own matrices do the rest.
                left, right = (
                    (
                        self.converted(operand, shape.with_kind(kind))
                        if shape.is_matrix
                        else operand
                    )
                    for operand, shape in ((left, first), (right, second))
                )
                made = A.BinaryOpNode(left, op, right)
                return made
            kind = "i" if kind == "b" else kind
            if op == "*" and first.rows > 1 and second.rows > 1:
                return self.product(left, right, first, second, kind)
        return self.elementwise(op, left, right, first, second)

    def relates_matrices(self, node, op, left, right):
        """Whether ``op`` compares the elements of matrices the target has, and so yields a matrix it lacks."""
        if op in ("==", "!=") and (
            "i" not in self.lacking or (node is not None and WHOLE in node.annotations)
        ):
            return False
        return op in _COMPARISONS and bool(self.matrix(left) or self.matrix(right))

    def elementwise(self, op, left, right, first, second):
        """``op`` between the elements in one place, or an element and a scalar."""
        kind = max(first.kind, second.kind, key=_RANK.index)
        if op in _ARITHMETIC:
            if op in ("<<", ">>"):
                kind = first.kind
            kind = "i" if kind == "b" else kind
        result = self.common_size(op, first, second)
        operand = result.with_kind(kind)
        shift = op in ("<<", ">>") and second.kind != "b"
        second_operand = operand.with_kind(second.kind) if shift else operand
        columns = []
        for index in range(result.columns):
            texts = (
                self.column(first, "a", index, operand),
                self.column(second, "b", index, second_operand),
            )
            if op in _COMPARISONS:
                values = [
                    [
                        self.lane(shape, held, index, row, kind)
                        for row in range(result.rows)
                    ]
                    for shape, held in ((first, "a"), (second, "b"))
                ]
                lanes = ", ".join(f"{a} {op} {b}" for a, b in zip(*values))
                columns.append(f"bvec{result.rows}({lanes})")
            else:
                columns.append(f"{texts[0]} {op} {texts[1]}")
        name = _COMPARISONS[op][0] if op in _COMPARISONS else _ARITHMETIC[op]
        result = result.with_kind("b" if op in _COMPARISONS else kind)
        return self.helper(name, result, [first, second], columns, [left, right])

    def common_size(self, operation, *shapes):
        """The size of a result for each element, of matrices of one size and scalars."""
        matrices = [shape for shape in shapes if shape.is_matrix]
        first = matrices[0]
        for shape in shapes:
            scalar = shape.rows == 1 and not shape.is_matrix
            if not scalar and not shape.same_size(first):
                self.refuse(
                    f"'{operation}' takes operands of the sizes {first.tag} and {shape.tag}"
                )
        return first

    def product(self, left, right, first, second, kind):
        """The product of a matrix with a vector or a matrix; a vector on the left is a row."""
        inner = first.columns if first.is_matrix else first.rows
        if inner != second.rows:
            self.refuse(f"a {first.tag} operand cannot multiply a {second.tag} one")
        rows = first.rows if first.is_matrix else 1
        columns = []
        if first.is_matrix:
            wanted = self.Shape(kind, rows)
            for index in range(second.columns):
                columns.append(
                    " + ".join(
                        f"{self.column(first, 'a', k, wanted)} * "
                        f"{_SCALARS[kind]}({second.element('b', index, k)})"
                        for k in range(inner)
                    )
                )
            result = self.Shape(kind, rows, second.columns)
        else:
            sums = [
                " + ".join(
                    f"{_SCALARS[kind]}({first.element('a', 0, k)}) * "
                    f"{_SCALARS[kind]}({second.element('b', index, k)})"
                    for k in range(inner)
                )
                for index in range(second.columns)
            ]
            result = self.Shape(kind, second.columns)
            columns = [f"{result.column}({', '.join(sums)})"]
        return self.helper("mul", result, [first, second], columns, [left, right])

    def unary(self, node):
        if not self.integer(node.operand):
            return node
        if node.op in ("++", "--"):
            self.refuse(f"the value of '{node.op}' of a matrix")
        if node.op == "+":
            return node.operand
        if node.op not in _UNARY:
            return node
        shape = self.matrix(node.operand)
        kind = "i" if shape.kind == "b" else shape.kind
        if node.op == "!":
            kind = "b"
        result = shape.with_kind(kind)
        columns = [
            (
                f"{result.column}("
                + ", ".join(
                    "!" + self.lane(shape, "a", index, row, "b")
                    for row in range(shape.rows)
                )
                + ")"
                if node.op == "!"
                else f"{node.op}{self.column(shape, 'a', index, result)}"
            )
            for index in range(shape.columns)
        ]
        return self.helper(_UNARY[node.op], result, [shape], columns, [node.operand])

    def selection(self, node):
        condition, first, second = node.condition, node.true_expr, node.false_expr
        if not self.integer(condition, first, second):
            return node
        if self.matrix(condition) is None and not (is_pure(first) and is_pure(second)):
            self.refuse("a selection between matrices one of which has side effects")
        return self.select(condition, first, second)

    def select(self, condition, first, second):
        """``condition ? first : second``, by element where the condition is a matrix."""
        nodes = [condition, first, second]
        mask, *values = shapes = [self.shape(node, "?:") for node in nodes]
        size = self.common_size("?:", *shapes)
        kind = max((shape.kind for shape in values), key=_RANK.index)
        result = size.with_kind(kind)
        columns = []
        for index in range(size.columns):
            lanes = [
                f"{self.lane(mask, 'a', index, row, 'b')} ? {self.lane(values[0], 'b', index, row, kind)} : "
                f"{self.lane(values[1], 'c', index, row, kind)}"
                for row in range(size.rows)
            ]
            columns.append(f"{result.column}({', '.join(lanes)})")
        return self.helper("select", result, shapes, columns, nodes)

    def logic(self, name, left, right):
        nodes = [left, right]
        shapes = [self.shape(node, name) for node in nodes]
        result = self.common_size(name, *shapes).with_kind("b")
        operator = "&&" if name == "and" else "||"
        columns = []
        for index in range(result.columns):
            lanes = [
                f"bool({shapes[0].element('a', index, row)}) {operator} bool({shapes[1].element('b', index, row)})"
                for row in range(result.rows)
            ]
            columns.append(f"{result.column}({', '.join(lanes)})")
        return self.helper(f"both_{name}", result, shapes, columns, nodes)

    def assignment(self, node):
        wanted = self.matrix(node.target)
        if wanted is None:
            return node
        operator = node.operator[:-1]
        if operator:
            if not self.integer(node.target, node.value):
                return node
            if not is_pure(node.target):
                self.refuse(f"the target of '{node.operator}' has side effects")
            value = self.binary(None, operator, clone(node.target), node.value)
            node.operator = "="
            set_child(node, "value", None, value)
        value = self.converted(node.value, wanted)
        if value is not node.value:
            set_child(node, "value", None, value)
        return node

    def call(self, node):
        name = call_name(node)
        arguments = node.arguments or []
        if name in self.scope.functions:
            self.convert_arguments(node, name)
            return node
        shape = self.named_shape(name)
        if shape is not None:
            return self.constructed(shape, arguments)
        ordered = name in _NATIVE_COMPARISONS and any(map(self.matrix, arguments))
        if not ordered and not self.integer(*arguments):
            return node
        native = native_matrix_shape(name) or _half_matrix_shape(name)
        if native is not None and len(arguments) == 1:
            return self.converted(arguments[0], native)
        if name in self.scope.structs or name in _READS_AND_WRITES:
            return node
        shapes = [self.shape(argument, name) for argument in arguments]
        if name in ("any", "all") and len(arguments) == 1:
            (shape,) = shapes
            test = shape.with_kind("b")
            text = (" || " if name == "any" else " && ").join(
                f"{name}({self.column(shape, 'a', index, test)})"
                for index in range(shape.columns)
            )
            return self.helper(name, self.Shape("b"), shapes, [text], arguments)
        if name == "transpose" and len(arguments) == 1:
            (shape,) = shapes
            result = self.Shape(shape.kind, shape.columns, shape.rows)
            columns = [
                f"{result.column}({', '.join(shape.element('a', k, row) for k in range(shape.columns))})"
                for row in range(shape.rows)
            ]
            return self.helper(name, result, shapes, columns, arguments)
        if name in ("and", "or") and len(arguments) == 2:
            return self.logic(name, *arguments)
        if name in ("select", "mix", "lerp") and shapes[-1:][0].kind == "b":
            return self.select(arguments[2], arguments[1], arguments[0])
        if name in _NATIVE_COMPARISONS and len(arguments) == 2:
            return self.binary(node, _NATIVE_COMPARISONS[name], *arguments)
        if name in _BITS and len(arguments) == 1:
            return self.bits(name, shapes[0], arguments)
        if name == "not" and len(arguments) == 1:
            return self.unary(A.UnaryOpNode("!", arguments[0]))
        if name == "matrixCompMult" and len(arguments) == 2:
            return self.elementwise("*", *arguments, *shapes)
        if _ELEMENTWISE.get(name) == len(arguments):
            size = self.common_size(name, *shapes)
            kind = max((shape.kind for shape in shapes), key=_RANK.index)
            result = size.with_kind("i" if kind == "b" else kind)
            columns = [
                f"{name}({', '.join(self.column(shape, 'abc'[k], index, result) for k, shape in enumerate(shapes))})"
                for index in range(size.columns)
            ]
            return self.helper(name, result, shapes, columns, arguments)
        return self.refuse(f"there is no form of '{name}' for it")

    def bits(self, name, shape, arguments):
        """The bits of the elements as another type: ``asfloat(m)`` of an integer matrix."""
        result = shape.with_kind(_BITS[name])
        source = {"i": "int", "u": "uint", "f": "float"}.get(shape.kind)
        wanted = {"i": "Int", "u": "Uint", "f": "Float"}[result.kind]
        if source is None:
            self.refuse(f"'{name}' of a {shape.tag} matrix")
        columns = []
        for index in range(shape.columns):
            if "f" in (shape.kind, result.kind) and shape.kind != result.kind:
                columns.append(f"{source}BitsTo{wanted}({shape.at('a', index)})")
            else:
                columns.append(f"{result.column}({shape.at('a', index)})")
        return self.helper(name, result, [shape], columns, arguments)

    def convert_arguments(self, node, name):
        parameters = self.parameters.get(name)
        if not parameters:
            return
        for index, (parameter, argument) in enumerate(zip(parameters, node.arguments)):
            wanted = self.type_shape(parameter_type(parameter))
            qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", [])}
            if wanted is None or qualifiers & {"out", "inout"}:
                continue
            # ``arguments`` and its ``args`` alias share one list.
            node.arguments[index] = self.converted(argument, wanted)

    def constructed(self, shape, arguments):
        """``int2x3(...)``: the columns in order from scalars and vectors, one value, or another matrix."""
        shapes = [
            self.shape(argument, f"the constructor of {shape.tag}")
            for argument in arguments
        ]
        if len(arguments) == 1 and (shapes[0].is_matrix or shapes[0].rows == 1):
            if shapes[0].is_matrix:
                return self.converted(arguments[0], shape)
            return self.cast(arguments[0], shapes[0], shape)
        if any(held.is_matrix for held in shapes) or (
            sum(held.rows for held in shapes) != shape.rows * shape.columns
        ):
            self.refuse(
                f"a {shape.tag} matrix has {shape.rows * shape.columns} elements"
            )
        columns = whole_columns(shape, arguments, shapes)
        if columns is None:
            return self.from_elements(shape, arguments, shapes)
        literal = A.ArrayLiteralNode(columns)
        literal.annotations[_SHAPE] = shape
        return literal

    def from_elements(self, shape, arguments, shapes):
        """A matrix of ``shape`` from scalars and vectors one of which spans two columns."""
        parts = [
            f"{_SCALARS[shape.kind]}({held.element('abcdefghijklmnop'[index], 0, row)})"
            for index, held in enumerate(shapes)
            for row in range(held.rows)
        ]
        texts = [
            f"{shape.column}({', '.join(parts[start : start + shape.rows])})"
            for start in range(0, len(parts), shape.rows)
        ]
        return self.helper(f"make_{shape.tag}", shape, shapes, texts, arguments)


# The functions some readers write a comparison with.
_NATIVE_COMPARISONS = {
    function: operator for operator, (_name, function) in _COMPARISONS.items()
}
# Calls that move a whole value and change nothing of it.
_READS_AND_WRITES = frozenset({"buffer_load", "buffer_store", "sizeof"})


def whole_columns(shape, arguments, shapes):
    """The column constructors where no operand spans two columns, or ``None``."""
    columns, current, filled = [], [], 0
    for argument, held in zip(arguments, shapes):
        current.append(argument)
        filled += held.rows
        if filled > shape.rows:
            return None
        if filled == shape.rows:
            whole = held.rows == shape.rows and held.kind == shape.kind
            columns.append(argument if whole else call(shape.column, current))
            current, filled = [], 0
    return columns


def _uses(program, lacking):
    """Whether an expression of ``program`` constructs one of these matrices."""
    return any(
        _named_shape(call_name(node), lacking) is not None for node in _calls(program)
    )


def _calls(program):
    pending = [program]
    while pending:
        node = pending.pop()
        if isinstance(node, A.FunctionCallNode):
            yield node
        pending.extend(
            get_child(node, field, key) for field, key in child_slot_list(node)
        )


def lower_integer_matrices(program, target) -> int:
    """Write the matrices ``target`` lacks as arrays of columns; returns the number of helpers."""
    target = str(target or "").lower()
    lacking = _lacking(target)
    if not lacking:
        return 0
    retype = _Retype(lacking)
    retype.visit(program)
    if not retype.count and not _uses(program, lacking):
        return 0
    walker = MatrixWalker(program, target)
    for constant in getattr(program, "constants", None) or []:
        walker.constant(constant, "const_type", "value")
    for variable in getattr(program, "global_variables", None) or []:
        walker.constant(variable, "var_type", "initial_value")
    walker.run_program()
    return declare_matrix_helpers(program, walker)


def declare_matrix_helpers(program, walker) -> int:
    """Put the helper functions that ``walker`` wrote in front of the functions of ``program``; returns their number."""
    # Two passes may need the same helper, such as ``any`` of a matrix of truth values.
    written = {function.name for function in iter_functions(program)}
    definitions = [
        text for name, text in walker.definitions.items() if name not in written
    ]
    if definitions:
        from .helpers import _parse

        text = "\n".join(definitions)
        functions = _parse(f"shader __cgl_rule_helpers {{\n{text}\n}}\n")
        for function in functions:
            function.annotations[HELPER_MARK] = _MARK
        program.functions[0:0] = functions
    return len(definitions)
