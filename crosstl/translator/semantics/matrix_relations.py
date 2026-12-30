"""Relational operators on floating-point matrices, whose result is one ``bool`` or a matrix of ``bool``.

GLSL compares two matrices as whole values, like structures and arrays (GLSL 4.60 section 5.9), and CUDA's and HIP's
helper types do the same. HLSL and Slang compare each element and give a matrix of ``bool``. Metal's library, WGSL,
SPIR-V and Rust's helper types have no such comparison (Skia's Metal output declares its own ``operator==``).

CrossGL's operator depends on where it stands. Inside ``all`` and ``any``, as the condition of ``select``, and where a
matrix of ``bool`` is declared, every relational operator compares each element. Everywhere else ``m == n`` says
whether all elements are equal and ``m != n`` whether one differs, so ``all(m == n)`` and ``m == n`` agree. An HLSL
program that keeps a comparison in a ``bool`` reads its first element, which is HLSL's conversion of a matrix to a
scalar.

The comparisons become calls of helper functions, which evaluate both operands once. For the languages without
matrices of ``bool``, those that yield one are left to :mod:`.integer_matrices`.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import call_name, type_from_node
from .integer_matrices import (
    PREFIX,
    WHOLE,
    MatrixWalker,
    declare_matrix_helpers,
)
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import parameter_type

__all__ = ["lower_matrix_relations"]

# Targets whose ``==`` compares two matrices as whole values.
_WHOLE = frozenset(
    {"opengl", "glsl", "webgl", "gles", "essl", "cgl", "crossgl", "", "cuda", "hip"}
)
# Targets that compare each element and have ``all`` and ``any`` of a matrix.
_ELEMENTWISE = frozenset({"slang"})
_HLSL = frozenset({"directx", "hlsl"})
# Targets whose generators write matrices of ``bool`` themselves.
_BOOL_MATRICES = _HLSL | {"opengl", "glsl", "webgl", "gles", "essl"}
_RELATIONS = {
    "==": "eq",
    "!=": "ne",
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
}
_JOINED = {"all": " && ", "any": " || "}
_BOOL_MATRIX = re.compile(r"bool([2-4])x([2-4])")


class _Relations(MatrixWalker):
    def __init__(self, program, target, source):
        super().__init__(program, target)
        self.whole = target not in _WHOLE
        self.reduces = target not in _ELEMENTWISE
        self.names_matrices = target in _BOOL_MATRICES
        self.first_element = source in _HLSL
        self.return_type = None

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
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
            made = self.written(node, field, key, child)
            if made is not child:
                set_child(node, field, key, made)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()

    def written(self, parent, field, key, node):
        """The form of ``node`` that ``field`` of ``parent`` needs."""
        if isinstance(node, A.FunctionCallNode):
            return self.selected(self.reduced(node))
        if isinstance(parent, A.UnaryOpNode) and parent.op == "!":
            return node  # Its own place decides.
        if isinstance(parent, A.FunctionCallNode) and self.is_reduction(parent):
            return node
        if isinstance(parent, A.ArrayAccessNode) and field != "index_expr":
            return self.columns_of(node)
        wanted = self.wanted_type(parent, field, key)
        if _bool_matrix(wanted) is not None:
            return self.by_element(node)
        return self.truth(node, self.first_element and _is_bool(wanted))

    def wanted_type(self, parent, field, key):
        """The declared type of what ``field`` of ``parent`` holds, or ``None``."""
        if isinstance(parent, A.VariableNode):
            return parent.var_type if field == "initial_value" else None
        if isinstance(parent, A.AssignmentNode):
            return self.scope.node_type(parent.target)
        if isinstance(parent, A.ReturnNode):
            return self.return_type
        if isinstance(parent, A.FunctionCallNode) and field in ("arguments", "args"):
            name = call_name(parent)
            if name == "select" and key == 2 and name not in self.scope.functions:
                return A.NamedType("bool2x2")
            parameters = self.parameters.get(name) or []
            return parameter_type(parameters[key]) if key < len(parameters) else None
        return None

    def compared(self, node):
        """The shapes of the operands of a comparison of two matrices, or of a matrix and a number, or ``None``."""
        if not isinstance(node, A.BinaryOpNode) or node.op not in _RELATIONS:
            return None
        shapes = [self.matrix(node.left), self.matrix(node.right)]
        if shapes == [None, None]:
            return None
        if None in shapes:
            number = shapes.index(None)
            shapes[number] = self.value(node.right if number else node.left)
            if shapes[number] is None or shapes[number].rows > 1:
                return None
            return shapes if shapes[1 - number].is_native else None
        first, second = shapes
        if not (first.is_native and second.is_native and first.same_size(second)):
            return None
        return shapes

    def relations(self, node, shapes, first="a", second="b"):
        """The matrix of a comparison's operands and the texts that compare each of its columns."""
        size = shapes[0] if shapes[0].is_matrix else shapes[1]
        return size, [
            f"{self.column(shapes[0], first, index, size)} {node.op} {self.column(shapes[1], second, index, size)}"
            for index in range(size.columns)
        ]

    def truth(self, node, first_element=False):
        """``node`` as one truth value."""
        if isinstance(node, A.UnaryOpNode) and node.op == "!":
            made = self.truth(node.operand, first_element)
            if made is not node.operand:
                set_child(node, "operand", None, made)
            return node
        shapes = self.compared(node)
        if shapes is None or (node.op not in ("==", "!=") and not first_element):
            return node
        if first_element:
            first, second = (
                f"{name}[0].x" if shape.is_matrix else name
                for name, shape in zip("ab", shapes)
            )
            return self.helper(
                f"first_{_RELATIONS[node.op]}",
                shapes[0].with_kind("b").scalar(),
                shapes,
                [f"{first} {node.op} {second}"],
                [node.left, node.right],
            )
        if not self.whole:
            node.annotations[WHOLE] = True
            return node
        return self.reduction("all" if node.op == "==" else "any", node, shapes)

    def by_element(self, node):
        """``node`` as a matrix of ``bool``."""
        if not self.names_matrices:
            return node
        if isinstance(node, A.UnaryOpNode) and node.op == "!":
            made = self.by_element(node.operand)
            if made is not node.operand:
                set_child(node, "operand", None, made)
            return node
        shapes = self.compared(node)
        if shapes is None:
            return node
        size, columns = self.relations(node, shapes, "cgl_a", "cgl_b")
        result = f"bool{size.rows}x{size.columns}"
        name = f"{PREFIX}{_RELATIONS[node.op]}_{shapes[0].tag}_{shapes[1].tag}"
        types = [shape.result for shape in shapes]
        return self.define(name, result, types, columns, [node.left, node.right])

    def columns_of(self, node):
        """A comparison of which one element is read, ``(m < n)[0][1]``."""
        shapes = self.compared(node)
        if shapes is None or self.names_matrices:
            return self.by_element(node)
        size, columns = self.relations(node, shapes)
        operands = [node.left, node.right]
        name = _RELATIONS[node.op]
        return self.helper(name, size.with_kind("b"), shapes, columns, operands)

    def define(self, name, result, types, columns, arguments):
        """A call of the helper that builds a matrix named ``result`` from ``columns``."""
        parameters = ", ".join(
            f"{type_name} cgl_{'abc'[index]}" for index, type_name in enumerate(types)
        )
        self.definitions[name] = f"{result} {name}({parameters}) {{\n    return {result}({', '.join(columns)});\n}}"
        return call(name, arguments)

    def is_reduction(self, node):
        name = call_name(node)
        return (
            name in ("all", "any")
            and len(node.arguments or []) == 1
            and name not in self.scope.functions
        )

    def reduced(self, node):
        """``all(m < n)`` or ``any(m)`` as a call of one helper."""
        if not self.is_reduction(node):
            return node
        name, operand = call_name(node), node.arguments[0]
        tested = operand.annotations.get("cgl_matrix")
        if not self.reduces and (tested is None or tested.kind != "b"):
            return node
        shapes = self.compared(operand)
        if shapes is not None:
            return self.reduction(name, operand, shapes)
        shape = self.matrix(operand)
        if shape is None or not (shape.is_native or shape.kind == "b"):
            return node
        # The columns of ``isnan(m)`` are truth values already.
        test = f" != {shape.column}(0.0)" if shape.is_native else ""
        text = _JOINED[name].join(
            f"{name}(a[{index}]{test})" for index in range(shape.columns)
        )
        result = shape.with_kind("b").scalar()
        return self.helper(name, result, [shape], [text], [operand])

    def reduction(self, name, node, shapes):
        size, columns = self.relations(node, shapes)
        text = _JOINED[name].join(f"{name}({column})" for column in columns)
        result = size.with_kind("b").scalar()
        helper = f"{name}_{_RELATIONS[node.op]}"
        return self.helper(helper, result, shapes, [text], [node.left, node.right])

    def selected(self, node):
        """``select(m, n, c)`` with a matrix of ``bool``, column by column."""
        if not self.names_matrices or call_name(node) != "select":
            return node
        if len(node.arguments or []) != 3 or "select" in self.scope.functions:
            return node
        first, second = map(self.matrix, node.arguments[:2])
        size = self.bool_matrix(node.arguments[2])
        if size is None or first is None or second is None:
            return node
        if not (first.is_native and second.is_native and first.kind == second.kind):
            return node
        if not size == (first.rows, first.columns) == (second.rows, second.columns):
            return node
        condition = f"bool{size[0]}x{size[1]}"
        columns = [
            f"select(cgl_a[{index}], cgl_b[{index}], cgl_c[{index}])"
            for index in range(size[1])
        ]
        types = [first.native, second.native, condition]
        name = f"{PREFIX}select_{first.tag}"
        made = self.define(name, first.native, types, columns, node.arguments)
        made.annotations["cgl_matrix"] = first
        return made

    def bool_matrix(self, node):
        """Rows and columns of ``node`` where it is a matrix of ``bool``."""
        if isinstance(node, A.UnaryOpNode) and node.op == "!":
            return self.bool_matrix(node.operand)
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            definition = self.definitions.get(name)
            if definition is not None:
                return _bool_matrix(A.NamedType(definition.partition(" ")[0]))
            return _bool_matrix(self.scope.functions.get(name) or A.NamedType(name))
        return _bool_matrix(self.scope.node_type(node))


def _bool_matrix(type_node):
    """Rows and columns of the type ``bool2x3``, or ``None``."""
    match = _BOOL_MATRIX.fullmatch(str(getattr(type_node, "name", None) or ""))
    return (int(match[1]), int(match[2])) if match is not None else None


def _is_bool(type_node):
    value = type_from_node(type_node) if type_node is not None else None
    return value is not None and value.kind == "b" and value.lanes == 1


def lower_matrix_relations(program, target, source=None) -> int:
    """Write the comparisons of matrices that yield one ``bool``; returns the number of helpers."""
    target = str(target or "").lower()
    if target in ("cgl", "crossgl", ""):
        return 0
    walker = _Relations(program, target, str(source or "").lower())
    walker.run_program()
    return declare_matrix_helpers(program, walker)
