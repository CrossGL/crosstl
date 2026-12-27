"""Write part of a matrix by its components (HLSL and Slang import).

HLSL and Slang name a matrix row (``m[i] = v``), components of a row (``m[3].xyz = v``) and free elements
(``m._m00_m11 = v``) as assignment targets. CrossGL's ``m[c]`` is a column (ADR 0004), so none of these is one CrossGL
lvalue. As a statement, such an assignment becomes a block that evaluates its right side once and then writes only
the components it names::

    m[i].xz = v;    ->    { vec2 cgl_matrix_value = v; m[0][i] = cgl_matrix_value.x; m[2][i] = cgl_matrix_value.y; }

Only the named components are written, as in the source: other invocations may write the other rows of a matrix in a
buffer or in groupshared memory at the same time, and a write-only or row-major matrix is never read or passed on.

An index on the way to those components (``bones[k].world[i]``) that calls a function, or that reads memory the writes
could change, is evaluated once, too. :func:`matrix_component_write` returns ``None`` for every other assignment.
"""

from __future__ import annotations

import copy

from .common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    PostfixOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["identifier_names", "matrix_component_write", "matrix_step_assignment"]

_ARITHMETIC_OPERATORS = frozenset({"+", "-", "*", "/", "%"})

_COMPONENTS = ("xyzw", "rgba")
_VALUE = "cgl_matrix_value"
_INDEX = "cgl_matrix_index"
# Intrinsics that write one of their arguments; Interlocked functions are recognised by their prefix.
_WRITING_INTRINSICS = frozenset({"asuint", "frexp", "modf", "sincos"})


def _nodes(root):
    """Every AST node below ``root``, with ``root``."""
    pending, seen = [root], set()
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
        elif isinstance(node, dict):
            pending.extend(node.values())
        elif isinstance(node, ASTNode) and id(node) not in seen:
            seen.add(id(node))
            yield node
            pending.extend(vars(node).values())


def identifier_names(root):
    """Every ``name`` of a node below the source AST ``root``."""
    names = (getattr(node, "name", None) for node in _nodes(root))
    return {name for name in names if isinstance(name, str)}


def _swizzle_columns(member, columns):
    """The columns that a swizzle of a matrix row names, or ``None`` when it is no writable swizzle."""
    for names in _COMPONENTS:
        lanes = [names.find(character) for character in str(member)]
        if lanes and -1 not in lanes:
            distinct = len(set(lanes)) == len(lanes)
            return lanes if distinct and max(lanes) < columns else None
    return None


def _written_elements(importer, target, shape_of):
    """``(matrix, row, [(row, column), ...])`` for a target that names two or more components of one matrix.

    ``row`` is the row expression that the ``None`` rows of the elements stand for.
    """
    access = importer.matrix_row_access(target)
    if access is not None:
        matrix, row = access
        columns = range(shape_of(matrix)[2])
        return matrix, row, [(None, column) for column in columns]
    if not isinstance(target, MemberAccessNode):
        return None
    access = importer.matrix_row_access(target.object)
    if access is not None:
        matrix, row = access
        columns = _swizzle_columns(target.member, shape_of(matrix)[2])
        return columns and (matrix, row, [(None, column) for column in columns])
    shape = shape_of(target.object)
    elements = importer.matrix_element_members(target.member) if shape else None
    if (
        not elements
        or len(set(elements)) != len(elements)
        or len(elements) > 4
        or any(row >= shape[1] or column >= shape[2] for row, column in elements)
    ):
        return None
    return target.object, None, elements


def matrix_step_assignment(importer, node, *, shape_of, rows_are_columns=False):
    """``m[i] += 1`` for ``++`` and ``m[i] -= 1`` for ``--`` of a matrix row or several elements, or ``None``.

    The row is no CrossGL lvalue, so the step would change a copy of it.
    """
    operator = str(getattr(node.op, "value", node.op))
    if operator not in {"++", "--"}:
        return None
    if importer.matrix_row_access(node.operand) is None:
        written = _written_elements(importer, node.operand, shape_of)
        if not written or len(written[2]) < 2:
            return None
        row = written[1]
    else:
        row = node.operand
    if rows_are_columns and row is not None:
        return None
    return AssignmentNode(node.operand, 1, f"{operator[0]}=")


def _converted(type_name, value):
    """``type_name(value)``, or ``value`` when it is already a constructor call of that type."""
    if value.startswith(f"{type_name}(") and value.endswith(")"):
        depth = 0
        for position, character in enumerate(value):
            depth += (character == "(") - (character == ")")
            if character == ")" and depth == 0:
                if position == len(value) - 1:
                    return value
                break
    return f"{type_name}({value})"


def _is_stable(importer, node, shape_of):
    """Whether no write to a matrix component can change the value of ``node``: it reads names and members only."""
    if isinstance(node, (bool, int, float, str, VariableNode)):
        return True
    if isinstance(node, MemberAccessNode):
        return shape_of(node.object) is None and _is_stable(
            importer, node.object, shape_of
        )
    if isinstance(node, BinaryOpNode):
        return _is_stable(importer, node.left, shape_of) and _is_stable(
            importer, node.right, shape_of
        )
    if isinstance(node, UnaryOpNode):
        return str(node.op).lower() in {"+", "-", "~", "plus", "minus"} and _is_stable(
            importer, node.operand, shape_of
        )
    if isinstance(node, CastNode):
        return _is_stable(importer, node.expression, shape_of)
    return False


def _may_change_variables(node, function_names):
    """Whether evaluating ``node`` may assign a variable: by an assignment, ``++``, or a function with side effects."""
    for part in _nodes(node):
        if isinstance(part, (AssignmentNode, PostfixOpNode)):
            return True
        if isinstance(part, UnaryOpNode):
            operator = str(part.op)
            if operator in {"++", "--"} or operator.endswith(("CREMENT", "crement")):
                return True
        elif isinstance(part, FunctionCallNode):
            name = part.name
            if (
                not isinstance(name, str)
                or name in function_names
                or name in _WRITING_INTRINSICS
                or name.startswith("Interlocked")
            ):
                return True
    return False


class _Indices:
    """The subscripts of one assignment target, each moved to a variable where its value could change."""

    def __init__(self, importer, shape_of, render, prefix, pin_all):
        self.importer = importer
        self.shape_of = shape_of
        self.render = render
        self.prefix = prefix
        self.pin_all = pin_all
        self.lines = []

    def pinned(self, index):
        """``index``, or a variable that holds its value."""
        literal = isinstance(index, (bool, int, float)) or str(index).isdigit()
        if literal or (
            not self.pin_all and _is_stable(self.importer, index, self.shape_of)
        ):
            return index
        name = f"{self.prefix}{len(self.lines) or ''}"
        self.lines.append(f"int {name} = {_converted('int', self.render(index))};")
        return VariableNode("", name)

    def path(self, node):
        """``node``, a chain of members and subscripts of a variable or a pointer, with its subscripts pinned; else ``None``."""
        if isinstance(node, (str, VariableNode)):
            return node
        address = getattr(self.importer, "device_place_address", lambda _: None)(node)
        if address is not None and _is_stable(self.importer, address, self.shape_of):
            return node
        if not isinstance(node, (ArrayAccessNode, MemberAccessNode)):
            return None
        field = "array" if isinstance(node, ArrayAccessNode) else "object"
        base = self.path(getattr(node, field))
        if base is None:
            return None
        result = copy.copy(node)
        setattr(result, field, base)
        if isinstance(node, ArrayAccessNode):
            result.index = self.pinned(node.index)
        return result


def matrix_component_write(
    importer,
    node,
    indent,
    is_main,
    *,
    shape_of,
    vector_type,
    reserved,
    function_names,
    index_first=False,
    index_text=None,
    rows_are_columns=False,
):
    """The CrossGL block for the assignment statement ``node``, without its first indentation, or ``None``.

    ``shape_of(expression)`` is a matrix expression's ``(scalar, rows, columns)``, ``vector_type(scalar, width)`` the
    CrossGL spelling of a vector, ``reserved`` the identifiers of the source, ``function_names`` those of its functions
    and ``index_text(index, is_main)`` renders a subscript. ``index_first`` says that the source language evaluates
    the target's indices before the right side (slangc), not after it (DXC). ``rows_are_columns`` says that the
    CrossGL matrix holds the source's rows as its columns, so that only free elements need this form.
    """
    operator = str(getattr(node, "operator", "="))
    if operator != "=" and operator[:-1] not in _ARITHMETIC_OPERATORS:
        return None
    written = _written_elements(importer, node.left, shape_of)
    if not written or len(written[2]) < 2:
        return None
    matrix, row, elements = written
    if rows_are_columns and row is not None:
        return None
    value_name, index_name = _VALUE, _INDEX
    while any(name.startswith((value_name, index_name)) for name in reserved):
        value_name, index_name = f"{value_name}_", f"{index_name}_"

    def render_index(index):
        return (index_text or importer.generate_expression)(index, is_main)

    indices = _Indices(
        importer,
        shape_of,
        render_index,
        index_name,
        index_first and _may_change_variables(node.right, function_names),
    )
    value = importer.generate_expression(node.right, is_main)
    value_type = vector_type(shape_of(matrix)[0], len(elements))
    matrix = indices.path(matrix)
    if matrix is None:
        return None
    row_text = None if row is None else render_index(indices.pinned(row))
    value_line = f"{value_type} {value_name} = {_converted(value_type, value)};"
    lines = (
        [*indices.lines, value_line] if index_first else [value_line, *indices.lines]
    )
    matrix_text = importer.generate_expression(matrix, is_main)
    for lane, (element_row, column) in enumerate(elements):
        element = row_text if element_row is None else element_row
        first, second = (element, column) if rows_are_columns else (column, element)
        lines.append(
            f"{matrix_text}[{first}][{second}] {operator} {value_name}.{'xyzw'[lane]};"
        )
    pad = "    " * indent
    body = "".join(f"{pad}    {line}\n" for line in lines)
    return f"{{\n{body}{pad}}}\n"
