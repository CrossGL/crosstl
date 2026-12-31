"""Rows and scattered elements of a matrix as ``out`` and ``inout`` arguments, and as places that a statement writes.

``m[i]`` is a row in HLSL and Slang, and a function may change it: ``swap(m[0], m[2])``, ``offset(m[i++], 2.0)`` or
``flip(m._m00_m11)``. The matrices of the other languages consist of columns, so the readers write such a value as
``transpose(m)[i]`` or ``vec2(m[0][0], m[1][1])``, which is no place that a function could write.
:func:`pass_matrices_of_rows` gives the matrix to a function of its own that copies the elements in and out::

    float offset_rows(inout mat3 m, int row, float x) {
        vec3 v = transpose(m)[row]; float result = offset(v, x);
        m[0][row] = v.x; m[1][row] = v.y; m[2][row] = v.z; return result;
    }

The call stays an expression this way, and each index is evaluated once, in its turn. Two rows of one matrix share the
copy of it. A matrix outside the functions, in a buffer or in group memory, is no argument: another invocation may write
its other rows, so the added function names it and writes the row alone. The pass leaves a call whose arguments may
overlap in another way, which the target refuses.

The built-in functions ``modf`` and ``frexp`` write an argument too, and ``sincos(x, m[0], m[1])`` arrives as two
assignments to rows. Slang's matrices consist of rows, so a column is what these two cannot write there.
"""

from __future__ import annotations

import re

from .. import ast as A
from .builtin_definitions import value_spelling
from .compute_entry_values import _global_names, _unique
from .hub_types import INT32, HubType, call_name, type_from_name, type_from_node
from .match_values import type_node
from .overloaded_functions import fitting_overloads
from .rewrite import call, clone, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["pass_matrices_of_rows"]

_LANES = "xyzw"
_COLORS = "rgba"
_INDEX = "index"
_BUILTINS = frozenset({"modf", "frexp"})
# Matrices of halves are named by their columns and rows, those of integers and Booleans by their rows and columns.
_NAMED = re.compile(r"f16mat([2-4])(?:x([2-4]))?|(int|uint|bool)([2-4])x([2-4])")
_ELEMENTS = {
    "int": INT32,
    "uint": HubType("u", 32),
    "bool": HubType("b", 1),
}


def pass_matrices_of_rows(program, target) -> int:
    """Rewrite the calls of ``program`` that write rows of matrices; returns how many functions were added."""
    if not isinstance(program, A.ShaderNode):
        return 0
    walker = _Rows(program, str(target or "").lower() == "slang")
    walker.run_program()
    for functions, callee, added in reversed(walker.added):
        # Built-in functions are in no list.
        functions.insert(
            functions.index(callee) + 1 if callee in functions else 0, added
        )
    return len(walker.added)


class _Value:
    """A vector gathered from ``matrix``: the column and the row of each lane, numbers or places in ``indices``.

    A place in ``indices``, the expressions of computed columns and rows, is written ``(_INDEX, position)``.
    """

    def __init__(self, matrix, places, indices=(), scalar=False):
        self.matrix, self.places, self.indices = matrix, places, list(indices)
        self.scalar = scalar


class _Rows(ScopedWalker):
    infers_locals = True

    def __init__(self, program, has_rows):
        super().__init__(program)
        self.has_rows = has_rows
        self.functions = {}
        for functions in (
            program.functions or [],
            *(stage.local_functions or [] for stage in program_stages(program)),
        ):
            for function in functions:
                found = self.functions.setdefault(function.name, [])
                found.append((functions, function))
        self.names = _global_names(program)
        self.names.update(self.functions)
        self.wrappers = {}
        self.added = []
        self.stage = None

    def run(self, function, stage):
        self.stage = stage
        super().run(function, stage)

    def visit(self, node):
        if isinstance(node, A.ExpressionStatementNode):
            if isinstance(node.expression, A.AssignmentNode):
                self.store(node, node.expression)
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in self.functions:
                if any(self.gathered(argument) for argument in node.arguments):
                    self.call(node, self.functions[name])
            elif name in _BUILTINS and len(node.arguments) == 2:
                self.call_builtin(node, name)

    def store(self, statement, node):
        """Write ``transpose(m)[i] = v`` as a call. The value is evaluated first, as HLSL and Slang do."""
        value = self.gathered(node.target)
        if value is None:
            return
        declared = self.vector_type(value)
        row = A.ParameterNode("v", declared, qualifiers=["inout"])
        operand = A.ParameterNode("x", clone(declared))
        change = A.AssignmentNode(
            A.IdentifierNode("v"), A.IdentifierNode("x"), node.operator
        )
        if node.operator == "=":
            row.qualifiers = ["out"]
        callee = A.FunctionNode(
            "store",
            A.PrimitiveType("void"),
            [operand, row],
        )
        call = A.FunctionCallNode(A.IdentifierNode("store"), [node.value, node.target])
        statement.expression = call
        self.pass_matrices(
            call,
            self.program.functions,
            callee,
            [None, value],
            node.operator,
            change,
        )

    def vector_type(self, value):
        element = self.shape(value.matrix)[2]
        return A.VectorType(clone(element), len(value.places))

    def shape(self, node):
        """The columns, the rows and the element type of the matrix ``node``, or ``None``."""
        declared = self.scope.node_type(node)
        if isinstance(declared, A.MatrixType):
            return declared.cols, declared.rows, declared.element_type
        named = _NAMED.fullmatch(str(getattr(declared, "name", "")))
        if named is None:
            return None
        if named[3]:
            element = type_node(_ELEMENTS[named[3]])
            return int(named[5]), int(named[4]), element
        element = type_node(HubType("f", 16))
        return int(named[1]), int(named[2] or named[1]), element

    def call(self, node, overloads):
        fits = fitting_overloads([item for _, item in overloads], node, self.scope)
        if len(fits) != 1 or fits[0].generic_params or fits[0].body is None:
            return
        callee = fits[0]
        values = [
            self.gathered(argument) if _is_written(parameter) else None
            for argument, parameter in zip(node.arguments, callee.parameters)
        ]
        if not any(values):
            return
        matrices = {_place(value.matrix) for value in values if value}
        for position, parameter in enumerate(callee.parameters):
            if values[position] is None and _is_written(parameter):
                element = self.element(node.arguments[position])
                if element is not None and _place(element.matrix) in matrices:
                    values[position] = element
        if not self.settle(node.arguments, callee, values):
            return
        functions = next(items for items, item in overloads if item is callee)
        self.pass_matrices(node, functions, callee, values, id(callee))

    def call_builtin(self, node, name):
        """``modf(x, transpose(m)[i])`` and ``frexp``."""
        value = self.gathered(node.arguments[1])
        if value is None and self.has_rows:
            value = self.gathered(node.arguments[1], columns=True)
        if value is None:
            return
        operand = self.scope.infer(node.arguments[0])
        written = self.vector_type(value)
        # A product with a matrix may have no known type. Both arguments have the same one then.
        known = type_node(operand) if isinstance(operand, HubType) else clone(written)
        if isinstance(operand, HubType) and operand.lanes != len(value.places):
            return
        callee = A.FunctionNode(
            name,
            known,
            [
                A.ParameterNode("x", clone(known)),
                A.ParameterNode("v", written, qualifiers=["out"]),
            ],
        )
        self.pass_matrices(
            node, self.program.functions, callee, [None, value], (name, operand)
        )

    # The values -------------------------------------------------------------------------------------------------
    def gathered(self, node, columns=False):
        """The :class:`_Value` that ``node`` stands for, else ``None``: a row, or with ``columns`` a column."""
        if isinstance(node, (A.MemberAccessNode, A.SwizzleNode)):
            lanes = getattr(node, "member", None) or getattr(node, "components", None)
            value = self.gathered(
                getattr(node, "object_expr", None)
                or getattr(node, "vector_expr", None),
                columns,
            )
            chosen = _lanes(lanes, len(value.places)) if value is not None else None
            if chosen is None or len(set(chosen)) != len(chosen):
                return None
            places = [value.places[lane] for lane in chosen]
            return _Value(value.matrix, places, value.indices)
        if isinstance(node, A.ArrayAccessNode):
            matrix = node.array_expr if columns else self.transposed(node.array_expr)
            shape = self.shape(matrix) if matrix is not None else None
            if shape is None or _place(matrix) is None:
                return None
            row, indices = _number(node.index_expr), []
            if row is None:
                row, indices = (_INDEX, 0), [node.index_expr]
            places = [(column, row) for column in range(shape[0])]
            if columns:
                places = [(row, line) for line in range(shape[1])]
            return _Value(matrix, places, indices)
        return self.elements(node)

    def element(self, node):
        """The :class:`_Value` of the matrix element ``m[column][row]``, or ``None``."""
        column = getattr(node, "array_expr", None)
        matrix = getattr(column, "array_expr", None)
        if matrix is None or _place(matrix) is None:
            return None
        if self.shape(matrix) is None:
            return None
        place, indices = [], []
        for index in (column.index_expr, node.index_expr):
            place.append(_number(index))
            if place[-1] is None:
                place[-1] = (_INDEX, len(indices))
                indices.append(index)
        if len(indices) > 1 and not all(map(is_pure, indices)):
            return None
        return _Value(matrix, [tuple(place)], indices, scalar=True)

    def transposed(self, node):
        if (
            isinstance(node, A.FunctionCallNode)
            and call_name(node) == "transpose"
            and len(node.arguments) == 1
            and "transpose" not in self.functions
        ):
            return node.arguments[0]
        return None

    def elements(self, node):
        """The value of ``vec2(m[0][0], m[1][1])``."""
        if isinstance(node, A.ConstructorNode):
            built = isinstance(node.constructor_type, A.VectorType)
        else:
            built = isinstance(node, A.FunctionCallNode)
            built = built and type_from_name(call_name(node)) is not None
        if not built or len(node.arguments) < 2:
            return None
        places, matrix = [], None
        for argument in node.arguments:
            column = getattr(argument, "array_expr", None)
            if not isinstance(column, A.ArrayAccessNode):
                return None
            owner = column.array_expr
            place = _number(column.index_expr), _number(argument.index_expr)
            if None in place or _place(owner) in (None, ()):
                return None
            if matrix is None:
                matrix = owner
                if self.shape(owner) is None:
                    return None
            elif _place(owner) != _place(matrix) or not _is_fixed(owner):
                return None
            places.append(place)
        if len(set(places)) != len(places):
            return None
        return _Value(matrix, places)

    # The calls --------------------------------------------------------------------------------------------------
    def settle(self, arguments, callee, values):
        """Whether the matrices of ``values`` and the other places that ``callee`` writes are apart or the same."""
        written = [
            (value.matrix if value else argument, value)
            for argument, parameter, value in zip(arguments, callee.parameters, values)
            if _is_written(parameter)
        ]
        for position, (place, value) in enumerate(written):
            for other, other_value in written[position + 1 :]:
                first, second = _place(place), _place(other)
                if first is None or second is None:
                    return False
                if first == second:
                    if not (value and other_value and _is_fixed(place)):
                        return False
                elif _may_overlap(first, second):
                    return False
        return True

    def owner(self, matrix):
        """The functions that see the variable of ``matrix`` when it is declared outside of them, else ``None``."""
        frames, name = self.scope._frames, _place(matrix)[0]
        if any(name in frame for frame in frames[2:]):
            return None
        if self.stage is not None and name in frames[1]:
            return self.stage.local_functions
        return self.program.functions if name in frames[0] else None

    def pass_matrices(self, node, functions, callee, values, identity, change=None):
        """Make ``node`` call the function that copies the elements of ``values``, one for each ``identity`` of
        ``callee`` and form of the values. The assignment ``change`` takes the place of a call of ``callee``.
        """
        matrices, arguments, key, parts = {}, [], [identity], []
        for argument, value in zip(node.arguments, values):
            if value is None:
                arguments.append(argument)
                key.append(None)
                parts.append(None)
                continue
            outside, matrix, indices = self.owner(value.matrix), None, []
            shape = self.scope.node_type(value.matrix)
            if outside is not None:
                functions = (
                    outside if functions is self.program.functions else functions
                )
                matrix = clone(value.matrix)
                indices = _take_indices(matrix)
                number = None
            else:
                place = _place(value.matrix)
                if place not in matrices:
                    matrices[place] = len(matrices)
                    arguments.append(value.matrix)
                number = matrices[place]
            inner = len(indices)
            indices += value.indices
            arguments += indices
            types = [self.scope.infer(index) for index in indices]
            types = [kind if isinstance(kind, HubType) else INT32 for kind in types]
            parts.append((number, matrix, inner, types, value, shape))
            path = _place(matrix) if matrix is not None else None
            key.append((number, path, repr(shape), tuple(value.places), tuple(types)))
        name = self.wrappers.get(tuple(key))
        if name is None:
            name = _unique(f"{callee.name}_rows", self.names)
            self.wrappers[tuple(key)] = name
            added = self.wrapper(name, callee, parts, change)
            self.added.append((functions, callee, added))
        node.arguments[:] = arguments
        node.function = A.IdentifierNode(name)
        node.name = node.function

    def wrapper(self, name, callee, parts, change):
        """The function ``name`` that calls ``callee`` with copies of elements."""
        used = {parameter.name for parameter in callee.parameters} | self.names
        parameters, passed, before, after, matrices = [], [], [], [], {}
        for parameter, part in zip(callee.parameters, parts):
            passed.append(A.IdentifierNode(parameter.name))
            if part is None:
                parameters.append(clone(parameter))
                continue
            number, matrix, inner, types, value, shape = part
            if matrix is None and number not in matrices:
                matrices[number] = _unique("rows", used)
                parameters.append(
                    A.ParameterNode(
                        matrices[number], clone(shape), qualifiers=["inout"]
                    )
                )
            rows = [_unique("row", used) for _ in types]
            for row, kind in zip(rows, types):
                parameters.append(A.ParameterNode(row, type_node(kind)))
            if matrix is None:
                matrix = A.IdentifierNode(matrices[number])
            else:
                _take_indices(matrix, rows[:inner])
            elements = [_element(matrix, place, rows[inner:]) for place in value.places]
            declared = parameter.param_type
            initial = None
            if "inout" in _qualifiers(parameter):
                initial = elements[0] if value.scalar else _vector(declared, elements)
                initial = clone(initial)
            before.append(A.VariableNode(parameter.name, clone(declared), initial))
            for lane, element in enumerate(elements):
                stored = A.IdentifierNode(parameter.name)
                if not value.scalar:
                    stored = A.MemberAccessNode(stored, _LANES[lane])
                store = A.AssignmentNode(clone(element), stored, "=")
                after.append(A.ExpressionStatementNode(store))
        call = A.FunctionCallNode(A.IdentifierNode(callee.name), passed)
        call = A.ExpressionStatementNode(change or call)
        returned = callee.return_type
        if str(getattr(returned, "name", None)) == "void":
            body = [*before, call, *after]
        else:
            result = _unique("result", used)
            body = [
                *before,
                A.VariableNode(result, clone(returned), call.expression),
                *after,
                A.ReturnNode(A.IdentifierNode(result)),
            ]
        return A.FunctionNode(name, clone(returned), parameters, A.BlockNode(body))


def _qualifiers(parameter):
    return {str(item).lower() for item in parameter.qualifiers or []}


def _is_written(parameter):
    return bool(_qualifiers(parameter) & {"inout", "out"})


def _number(node):
    value = getattr(node, "value", None) if isinstance(node, A.LiteralNode) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _lanes(member, count):
    """The lanes that the swizzle ``member`` names, or ``None``."""
    member = str(member or "")
    for letters in (_LANES, _COLORS):
        if member and all(letter in letters[:count] for letter in member):
            return [letters.index(letter) for letter in member]
    return None


def _place(node):
    """The path of a variable, its members and elements, or ``None``; an element with a computed index has ``None``
    in its place."""
    if isinstance(node, A.IdentifierNode):
        return (node.name,)
    if isinstance(node, A.MemberAccessNode):
        owner = _place(node.object_expr)
        return None if owner is None else (*owner, node.member)
    if isinstance(node, A.ArrayAccessNode):
        owner = _place(node.array_expr)
        index = node.index_expr
        if isinstance(index, A.IdentifierNode):
            step = (index.name,)
        else:
            step = _number(index)
        return None if owner is None else (*owner, step)
    return None


def _is_fixed(node):
    """Whether two places with the path of ``node`` are the same one."""
    return all(step is not None for step in _place(node))


def _may_overlap(first, second):
    for one, other in zip(first, second):
        if one != other:
            named = isinstance(one, str) and isinstance(other, str)
            numbers = isinstance(one, int) and isinstance(other, int)
            return not (named or numbers)
    return True


def _take_indices(place, names=None):
    """The computed indices in ``place``, outer variables first; with ``names`` these replace them, in order."""
    owner = getattr(place, "object_expr", None) or getattr(place, "array_expr", None)
    if owner is None:
        return []
    found = _take_indices(owner, names)
    index = getattr(place, "index_expr", None)
    if index is not None and _number(index) is None:
        if names is not None:
            set_child(place, "index_expr", None, A.IdentifierNode(names[len(found)]))
        found.append(index)
    return found


def _element(matrix, place, indices):
    """The element of ``matrix`` at the column and row ``place``, with the names of the computed ``indices``."""
    for step in place:
        step = (
            A.IdentifierNode(indices[step[1]])
            if isinstance(step, tuple)
            else _literal(step)
        )
        matrix = A.ArrayAccessNode(clone(matrix), step)
    return matrix


def _literal(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _vector(declared, elements):
    name = value_spelling(type_from_node(declared))
    return call(name, [clone(item) for item in elements])
