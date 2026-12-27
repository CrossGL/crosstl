"""Writes into row-major struct members that take several statements on transposed storage.

:mod:`.row_major_members` stores a row-major member as its transpose, so the components of a column ``s.m[i]`` lie in
different columns of the stored matrix and no single place names them. :func:`split_row_major_writes` writes such
statements out before the uses are rewritten, one component at a time:

* ``s.m[i] = v;`` becomes ``vec3 t = v; int c = i; s.m[c][0] = t.x; s.m[c][1] = t.y; ...``, a swizzle of a column
  writes the components it names, and ``s.m[i] op= v`` stores ``s.m[c] op v``. ``++`` and ``--`` step each component;
* ``f(s.m)`` and ``f(s.m[i])`` with an ``out``, ``inout`` or reference parameter pass a local, which is written back
  after the call. The call may also be the whole value of a declaration or an assignment;
* an index is kept in a local where the statement would otherwise evaluate it more than once.

Each component that the source writes is written once and no other memory is touched. A write inside a larger
expression, such as ``v = s.m[0] = w`` or a loop's update, is left as it is.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import INT32, call_name
from .match_values import type_node
from .rewrite import clone, is_pure
from .statement_split import StatementSplitter, expression_statement

__all__ = ["split_row_major_writes"]

_SWIZZLE_SETS = ("xyzw", "rgba", "stpq")
_VALUE, _INDEX = "row_major_value", "row_major_index"


def split_row_major_writes(program, rewriter, index_types) -> int:
    """Split the statements that write into a transposed member in several places; returns how many there were.

    ``rewriter`` matches the uses of a member, and ``index_types`` holds the inferred types of subscripts by ``id``.
    """
    return _Splitter(program, rewriter, index_types).run()


def _identifier(name):
    return A.IdentifierNode(name)


def _subscript(base, index):
    return A.ArrayAccessNode(base, index)


def _literal(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _component_indices(name):
    """The components a swizzle names, or ``None``; one written twice is no place to store to."""
    for letters in _SWIZZLE_SETS:
        if name and all(letter in letters for letter in name):
            indices = [letters.index(letter) for letter in name]
            return indices if len(set(indices)) == len(indices) else None
    return None


class _Place:
    """A written part of a member: the whole ``matrix``, or ``components`` of its column ``index``."""

    def __init__(self, matrix, info, index=None, components=None):
        self.matrix = matrix
        self.info = info
        self.index = index
        self.components = components

    @property
    def type(self):
        if self.index is None:
            return self.info.matrix_type
        if len(self.components) == 1:
            return self.info.matrix_type.element_type
        return A.VectorType(self.info.matrix_type.element_type, len(self.components))

    def read(self):
        """The place as a value, before the uses of the member are rewritten."""
        if self.index is None:
            return clone(self.matrix)
        column = _subscript(clone(self.matrix), clone(self.index))
        rows = self.info.matrix_type.rows
        if self.components == list(range(rows)):
            return column
        if len(self.components) == 1:
            return _subscript(column, _literal(self.components[0]))
        return A.MemberAccessNode(
            column, "".join("xyzw"[component] for component in self.components)
        )

    def elements(self):
        for component in self.components:
            yield _subscript(
                _subscript(clone(self.matrix), clone(self.index)), _literal(component)
            )


class _Splitter(StatementSplitter):
    def __init__(self, program, rewriter, index_types):
        super().__init__(program)
        self.rewriter = rewriter
        self.index_types = index_types

    def parts(self, statement):
        expression = statement
        if isinstance(statement, A.ExpressionStatementNode):
            if getattr(statement, "is_tail_expression", False):
                return None
            expression = statement.expression
        if isinstance(expression, A.AssignmentNode):
            parts = self.assignment(expression)
            return (
                parts if parts is not None else self.call(expression.value, statement)
            )
        if isinstance(expression, A.UnaryOpNode) and expression.op in ("++", "--"):
            return self.step(expression)
        if type(expression) is A.VariableNode:
            return self.call(expression.initial_value, statement)
        return self.call(expression, statement)

    # Places -------------------------------------------------------------------------------------------------------
    def place(self, node):
        """The :class:`_Place` that ``node`` names, or ``None`` when it is one element or no part of a member."""
        shape = self.rewriter.shape(node)
        components = None
        if shape is None and isinstance(node, (A.MemberAccessNode, A.SwizzleNode)):
            swizzle = isinstance(node, A.SwizzleNode)
            shape = self.rewriter.shape(
                node.vector_expr if swizzle else node.object_expr
            )
            components = _component_indices(
                node.components if swizzle else str(node.member)
            )
            if shape is None or shape[0] != "column" or components is None:
                return None
        if shape is None or shape[0] == "element":
            return None
        info = self.rewriter.member(shape[1])
        if shape[0] == "matrix":
            return _Place(shape[1], info)
        if components is None:
            components = list(range(info.matrix_type.rows))
        return _Place(shape[1], info, shape[2], components)

    def pinned(self, place):
        """Declarations of the indices of ``place`` that are not literals, which then read those locals.

        ``None`` when the object itself cannot be named twice.
        """
        node = place.matrix = _copied_path(place.matrix)
        subscripts = []
        while isinstance(node, (A.ArrayAccessNode, A.MemberAccessNode)):
            if isinstance(node, A.ArrayAccessNode):
                subscripts.append(node)
                node = node.array_expr
            else:
                node = node.object_expr
        if isinstance(node, A.PointerAccessNode):
            node = node.pointer_expr
        if not is_pure(node):
            return None
        declarations = []
        for subscript in reversed(subscripts):
            subscript.index_expr = subscript.index = self.pin(
                subscript.index_expr, declarations
            )
        if place.index is not None:
            place.index = self.pin(place.index, declarations)
        return declarations

    def pin(self, index, declarations):
        if isinstance(index, A.LiteralNode):
            return index
        declaration = self.local(
            _INDEX, type_node(self.index_types.get(id(index)) or INT32), index
        )
        declarations.append(declaration)
        return _identifier(declaration.name)

    # Statements ---------------------------------------------------------------------------------------------------
    def assignment(self, node):
        place = self.place(node.target)
        if place is None:
            return None
        if place.index is None:
            # ``s.m = v`` is one statement on the transposed member, and ``s.m op= v`` is when it can be named twice.
            if node.operator == "=" or is_pure(place.matrix):
                return None
        pure_place = is_pure(place.matrix) and (
            place.index is None or is_pure(place.index)
        )
        if not (pure_place or is_pure(node.value)):
            return None
        indices = self.pinned(place)
        if indices is None:
            return None
        if place.index is None:
            place_node = clone(node)
            place_node.target = place_node.left = place.matrix
            return [*indices, expression_statement(place_node)]
        value = node.value
        if node.operator != "=":
            value = A.BinaryOpNode(place.read(), node.operator[:-1], value)
        stored = self.local(_VALUE, place.type, value)
        return [*indices, stored, *self.stores(place, stored.name)]

    def step(self, node):
        place = self.place(node.operand)
        if place is None or place.index is None:
            return None
        indices = self.pinned(place)
        if indices is None:
            return None
        steps = []
        for element in place.elements():
            step = clone(node)
            step.operand = element
            steps.append(expression_statement(step))
        return [*indices, *steps]

    def call(self, node, statement):
        """``statement`` whose value is the call ``node``, with locals for the parts of members it writes."""
        if not isinstance(node, A.FunctionCallNode):
            return None
        written = self.rewriter.written_parameters(call_name(node))
        arguments = node.arguments or []
        places = {}
        for index in sorted(written):
            if index < len(arguments):
                place = self.place(arguments[index])
                if place is not None:
                    places[index] = place
        if not places:
            return None
        before, after = [], []
        for index, place in places.items():
            indices = self.pinned(place)
            if indices is None:
                return None
            passed = self.local(_VALUE, place.type, place.read())
            before.extend([*indices, passed])
            arguments[index] = _identifier(passed.name)
            after.extend(self.stores(place, passed.name))
        node.args = node.arguments = arguments
        return [*before, statement, *after]

    def stores(self, place, name):
        if place.index is None:
            return [
                expression_statement(
                    A.AssignmentNode(clone(place.matrix), _identifier(name))
                )
            ]
        single = len(place.components) == 1
        return [
            expression_statement(
                A.AssignmentNode(
                    element,
                    (
                        _identifier(name)
                        if single
                        else A.MemberAccessNode(_identifier(name), "xyzw"[position])
                    ),
                )
            )
            for position, element in enumerate(place.elements())
        ]


def _copied_path(matrix):
    """A copy of ``matrix`` that keeps the subscript nodes, whose inferred types are known by ``id``."""
    if isinstance(matrix, A.ArrayAccessNode):
        return _subscript(_copied_path(matrix.array_expr), matrix.index_expr)
    if isinstance(matrix, A.MemberAccessNode):
        return A.MemberAccessNode(_copied_path(matrix.object_expr), matrix.member)
    return clone(matrix)
